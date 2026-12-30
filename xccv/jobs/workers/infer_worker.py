"""推理子进程（协议 v1 会话态 + 一次性复盘）。

会话态：
    python -m xccv.jobs.workers.infer_worker
    hello 行之后进入请求循环——stdin 每行一个 JSON 请求，stdout 每个请求
    回一行结果事件：
        请求  {"cmd": "load"|"predict"|"predict_raw"|"batch"|"set_flow"|"unload",
               "id": <任意值>, ...参数}
        结果  {"event": "result", "id": <同请求>, "ok": true, "data": {...}}
              {"event": "result", "id": <同请求>, "ok": false, "error": {...}}
        进度  {"event": "progress", "id": <同请求>, "frac": 0~1,
               "text": <文件名>, "done": n, "total": n}
    裸 "stop" 行 = 优雅停止：批量在当前图片后中止并回结果，随后进程退出。
    快速连续切图时只处理最新一条 predict，排队中的旧请求回 superseded。
    stdin 关闭（父进程退出/管道断开）即自行退出，不残留占用显存的孤儿进程。

一次性复盘：
    python -m xccv.jobs.workers.infer_worker --review-weights <权重>
        --review-dataset <数据集目录> --review-project-dir <项目输出目录>
        [--conf 0.25] [--iou 0.2]
    标准作业事件：hello → progress → done(metrics={results, stats,
    classes, weights})。

torch / TensorRT / OpenVINO 全部在本进程加载——界面壳层与 Web 页宿主
零推理内存。
"""

import argparse
import logging
import os
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path

from ._common import emit, engine_env_text
from .control import ControlReader

log = logging.getLogger(__name__)

_JSON_FORMATS = ("xcv", "labelme", "coco")
_IDLE_POLL_SEC = 0.5
_EMPTY = object()       # 队列暂空且管道仍在（继续等）
_FLOW_FILE = "检出流程.json"


class _Session:
    """会话状态：已加载模型 + 检出流程。请求逐个处理（GPU 串行）。"""

    def __init__(self):
        self.model = None
        self.classes: list = []
        self.task = ""
        self.flow = None          # 检出过滤链（流程包内嵌或项目「检出流程」）
        self.flow_base = None     # 检出流程所在目录（阈值应用的默认落点）
        self.name = ""            # 展示用权重名
        self.path = ""
        self.score_semantics: dict = {}
        self.stop_event = threading.Event()

    # ---- 加载 / 卸载 ----
    def load(self, req: dict) -> dict:
        from ...engine.models import load_model

        path = Path(str(req.get("path") or ""))
        if not path.is_file():
            raise RuntimeError(f"权重文件不存在：{path}")
        if path.suffix.lower() == ".json":
            raise RuntimeError(
                "JSON 文件不是模型权重；链式检出流程会在加载所属项目的"
                "模型时自动应用，无需单独加载")
        load_path, tmp, flow = path, None, None
        if path.suffix.lower() == ".xvap":
            load_path, tmp, flow = _materialize_xvap(path)
        t0 = time.perf_counter()
        try:
            # 先加载后置换：新权重加载失败时保留原模型，界面不丢已加载状态
            model = load_model(load_path, device=str(req.get("device") or "auto"))
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)   # 权重已进内存，临时文件即清
        classes = list(model.classes or [])
        task = getattr(model, "task", None)
        task_v = task.value if task is not None else ""
        flow_base, flow_path = None, None
        if flow is None:
            flow, flow_base, flow_path = _resolve_flow(path)
        mismatch = []
        if flow:
            from ...engine import detection_flow as df

            mismatch = [str(m) for m in (df.flow_class_mismatch(flow, classes) or [])]
        old, self.model = self.model, model
        del old
        self.classes, self.task, self.flow = classes, task_v, flow
        self.flow_base = flow_base
        self.name, self.path = path.name, str(path)
        self.score_semantics = dict(getattr(model, "score_semantics", None) or {})
        log.info("模型已加载: %s 任务=%s 类别数=%s 设备=%s 检出流程=%s 耗时 %.1fs",
                 path.name, task_v, len(classes), getattr(model, "device", ""),
                 "有" if flow else "无", time.perf_counter() - t0)
        build_cc = getattr(model, "_meta_cc_build", None)
        model_arch = str(getattr(model, "arch", "")
                         or getattr(model, "name", "") or "")
        return {
            "path": str(path),
            "name": path.name,
            "model_name": model_arch,
            "task": task_v,
            "task_label": task.label if task is not None else "",
            "classes": classes,
            "device": str(getattr(model, "device", "")),
            "score_semantics": dict(self.score_semantics),
            # 推理形态：trt=TensorRT 引擎 / ov=OpenVINO 模型 / onnx=CPU ONNX / pt=常规权重
            "form": {".engine": "trt", ".ovir": "ov",
                     ".onnx": "onnx"}.get(load_path.suffix.lower(), "pt"),
            "build_cc": [int(build_cc[0]), int(build_cc[1])] if build_cc else None,
            "flow": {"path": str(flow_path or ""),
                     "base": str(flow_base or ""),
                     "mismatch": mismatch},
            "engine_env": engine_env_text(),
            "load_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def unload(self, release_vram: bool = True) -> dict:
        old, self.model = self.model, None
        del old
        self.classes, self.flow, self.name, self.path = [], None, "", ""
        self.score_semantics = {}
        if release_vram and "torch" in sys.modules:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                log.debug("显存回收跳过")
        return {}

    # ---- 检出流程热替换 ----
    def set_flow(self, req: dict) -> dict:
        """替换当前会话的检出过滤链（阈值面板「应用到检出流程」后立即生效，
        无需重新加载模型）。"""
        from ...engine import detection_flow as df

        flow = req.get("flow") or None
        mismatch = []
        if flow:
            mismatch = [str(m) for m in (df.flow_class_mismatch(flow, self.classes or [])
                                         or [])]
        self.flow = flow
        return {"flow": {"path": str(req.get("path") or ""),
                         "base": str(req.get("base") or ""),
                         "mismatch": mismatch}}

    # ---- 单图推理 ----
    def predict(self, req: dict) -> dict:
        from ...engine.io_utils import imread_unicode

        self._require_model()
        path = Path(str(req.get("path") or ""))
        image = imread_unicode(path)
        if image is None:
            raise RuntimeError(f"无法读取图片：{path.name}")
        return self.infer_image(image, path.name, str(path),
                                float(req.get("conf", 0.25)),
                                float(req.get("iou", 0.20)),
                                bool(req.get("tiled")), with_rings=True)

    def predict_raw(self, req: dict) -> dict:
        """裸预测（流程画布 AI 算子的远程模型客户端）。

        与 predict 的区别：不做检出流程过滤、不做结果 JSON 化，原样返回
        模型输出数组（掩码 packbits+base64，客户端按 shape 还原 bool）。
        图像来自 image_png（base64 PNG，BGR/灰度）或 path（磁盘文件）。
        """
        import base64

        import cv2
        import numpy as np

        self._require_model()
        image: np.ndarray | None
        if req.get("image_png"):
            buf = np.frombuffer(base64.b64decode(req["image_png"]),
                                dtype=np.uint8)
            image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError("无法解码远程预测请求的图像")
        else:
            path = Path(str(req.get("path") or ""))
            from ...engine.io_utils import imread_unicode

            image = imread_unicode(path)
            if image is None:
                raise RuntimeError(f"无法读取图片：{path.name}")
        pred = self._run_model(image, float(req.get("conf", 0.25)),
                               float(req.get("iou", 0.20)), False)
        masks = getattr(pred, "masks", None)
        packed = None
        if masks is not None:
            packed = []
            for m in masks:
                arr = np.ascontiguousarray(np.asarray(m, dtype=bool))
                packed.append({
                    "h": int(arr.shape[0]), "w": int(arr.shape[1]),
                    "b64": base64.b64encode(
                        np.packbits(arr, bitorder="big").tobytes()
                    ).decode("ascii")})
        probs = getattr(pred, "probs", None)
        texts = getattr(pred, "texts", None)
        return {
            "task": self.task,
            "classes": list(self.classes or []),
            "boxes": [[float(v) for v in b] for b in (pred.boxes or [])],
            "scores": [float(s) for s in (pred.scores or [])],
            "labels": [int(v) for v in (pred.labels or [])],
            "probs": ([float(p) for p in probs] if probs is not None else None),
            # OCR 逐框识别文本（additive；远程模型链路同进程内链路同构）
            "texts": ([str(v) for v in texts] if texts is not None else None),
            "masks": packed,
        }

    def _require_model(self) -> None:
        if self.model is None:
            raise RuntimeError("未加载模型")

    def _run_model(self, image, conf: float, iou: float, tiled: bool):
        from ...engine.tiled_infer import run_inference

        return run_inference(self.model, image, task=self.task, conf=conf,
                             iou=iou, tiled=tiled)

    def infer_image(self, image, name: str, path: str, conf: float, iou: float,
                    tiled: bool, with_rings: bool) -> dict:
        """单图推理（含检出流程）→ 统一结果 JSON。

        with_rings：分割结果附带掩码轮廓环（画布叠加显示用）。flow_error
        标出检出流程应用失败——此时结果未过滤，界面提示而不中断。
        """
        from ...engine.flow.legacy_adapter import apply_flow_safe
        from ...engine.result_json import build_result_json

        h, w = image.shape[:2]
        t0 = time.perf_counter()
        pred = self._run_model(image, conf, iou, tiled)
        cost_ms = (time.perf_counter() - t0) * 1000.0
        raw_count = len(list(getattr(pred, "boxes", None) or []))
        flow_info, flow_error = None, False
        if self.flow and self.task != "classification":
            try:
                pred, flow_info = apply_flow_safe(
                    pred, (w, h), self.flow, classes=self.classes or None)
            except Exception:
                log.exception("检出流程应用失败，已跳过过滤")
                flow_error = True
        payload = build_result_json(
            task=self.task,
            source={"file": name, "path": path, "width": w, "height": h},
            model={"file": self.name},
            inference={"conf": conf, "iou": iou},
            prediction=pred, classes=self.classes, flow_info=flow_info,
            score_semantics=self.score_semantics or None)
        payload["cost_ms"] = round(cost_ms, 1)
        payload["raw_count"] = raw_count
        if flow_error:
            payload["flow_error"] = True
        probs = list(getattr(pred, "probs", None) or [])
        if probs:
            payload["probs"] = [round(float(p), 4) for p in probs]
        if with_rings:
            masks = getattr(pred, "masks", None)
            for i, row in enumerate(payload.get("detections") or []):
                if masks is not None and i < len(masks):
                    row["rings"] = _mask_rings(masks[i])
        return payload

    # ---- 批量 ----
    def batch(self, req: dict) -> dict:
        from ...engine.io_utils import imread_unicode, list_images
        from ...engine.metrics.batch_match import collect_match_stats
        from ...engine.result_json import batch_summary

        self._require_model()
        paths = [Path(p) for p in (req.get("paths") or [])]
        folder = req.get("folder")
        if folder and not paths:
            paths = list_images(Path(folder))
        if not paths:
            raise RuntimeError("没有可推理的图片")
        root = Path(req["root"]) if req.get("root") else (
            Path(folder) if folder else None)
        conf = float(req.get("conf", 0.25))
        iou = float(req.get("iou", 0.20))
        tiled = bool(req.get("tiled"))
        save_json = bool(req.get("save_json", True))
        json_format = str(req.get("json_format") or "xcv")
        if json_format not in _JSON_FORMATS:
            raise RuntimeError(f"未知的检出 JSON 格式：{json_format}")
        save_images = bool(req.get("save_images", False))
        jpg_quality = int(req.get("jpg_quality", 95))
        out_dir = Path(req["out_dir"]) if req.get("out_dir") else None
        if out_dir is not None and (save_json or save_images):
            if save_images:
                (out_dir / "可视化").mkdir(parents=True, exist_ok=True)
            if save_json:
                (out_dir / "检出结果").mkdir(parents=True, exist_ok=True)
        rid = req.get("id")
        self.stop_event.clear()
        total = len(paths)
        self._warm_up(paths[0], conf, iou, tiled)
        results: list = []
        costs: list = []
        coco_payloads: list = []
        unreadable = []
        stopped = False
        for i, p in enumerate(paths, start=1):
            if self.stop_event.is_set():
                stopped = True
                break
            _t0 = time.perf_counter()
            img = imread_unicode(p)
            if img is None:
                # 坏图显式化——不再静默跳过（此前 results 无条目，
                # 产出数与输入数对不上且用户无感知）
                unreadable.append({"file": p.name, "path": str(p),
                                   "note": "解码失败（损坏或非图像）"})
                emit(event="progress", id=rid, frac=i / total, text=p.name)
                continue
            h, w = img.shape[:2]
            pred = self._run_model(img, conf, iou, tiled)
            flow_info = None
            # 分类任务跳过过滤链（与单图 predict 同口径：检出为空，过滤无意义）
            if self.flow and self.task != "classification":
                from ...engine.flow.legacy_adapter import apply_flow_safe

                pred, flow_info = apply_flow_safe(
                    pred, (w, h), self.flow, classes=self.classes or None)
            result = self.image_result(p, img, pred, w, h)
            payload = None
            if save_json and out_dir is not None:
                payload = self._result_payload(p, img, pred, conf, iou, flow_info)
                self._save_json(p, payload, json_format, out_dir, root,
                                coco_payloads)
            if save_images and out_dir is not None:
                self._save_rendered(p, img, pred, out_dir, root, jpg_quality)
            results.append(result)
            _cost = time.perf_counter() - _t0
            costs.append(round(_cost * 1000, 1))
            if _cost > 5.0:
                log.warning("批量单图耗时 %.1f 秒: %s", _cost, p.name)
            emit(event="progress", id=rid, frac=i / total, text=p.name,
                 done=i, total=total)
        if save_json and out_dir is not None and json_format == "coco":
            self._save_coco(coco_payloads, out_dir)
        summary = batch_summary(results, costs)
        if unreadable:
            # 摘要单列坏图计数与清单（不混入指标统计）
            summary["unreadable"] = {"count": len(unreadable),
                                     "files": unreadable}
        try:
            summary["match_stats"] = collect_match_stats(
                results, iou_thr=_eval_iou(), task=self.task,
                score_semantics=self.score_semantics or None)
            summary["eval_iou"] = _eval_iou()
        except Exception:
            log.warning("批量 GT 匹配统计失败", exc_info=True)
        summary.update(_vram_usage())
        if save_json and out_dir is not None:
            from ...engine.result_json import save_result_json

            save_result_json(out_dir / "检出结果" / "摘要.json", summary)
        # 回传瘦身：results 无消费方；match_stats 只留摘要字段（per_image/
        # dims/green 等逐检出数组是单行 JSON 的主要体积，页面只用 per_class）。
        wire_summary = dict(summary)
        ms = wire_summary.get("match_stats")
        if isinstance(ms, dict):
            wire_summary["match_stats"] = {
                k: ms.get(k) for k in (
                    "task", "gt_available", "gt_total", "n_gt_images",
                    "n_ok_images", "gt_skipped_shapes", "score_semantics",
                    "gt_unreadable", "eval_iou") if k in ms}
        results.clear()
        return {"summary": wire_summary,
                "out_dir": str(out_dir) if out_dir is not None else "",
                "stopped": stopped}

    def _warm_up(self, path: Path, conf: float, iou: float, tiled: bool) -> None:
        """首图预热一次不计入统计（暖 CUDA 上下文与引擎缓存）；失败不阻塞。"""
        from ...engine.io_utils import imread_unicode

        try:
            img = imread_unicode(path)
            if img is not None:
                self._run_model(img, conf, iou, tiled)
                log.info("批量预热完成（不计入耗时统计）: %s", path.name)
        except Exception:
            log.warning("批量预热失败（忽略）", exc_info=True)

    def image_result(self, path: Path, img, pred, w: int, h: int) -> dict:
        """批量/复盘的逐图结果（GT 匹配统计的输入形态）。"""
        import cv2

        from ...engine.flow.ops.det_filters import box_image_dims

        boxes = list(getattr(pred, "boxes", None) or [])
        labels = list(getattr(pred, "labels", None) or [])
        scores = list(getattr(pred, "scores", None) or [])
        masks = getattr(pred, "masks", None)
        detections = []
        # 灰度图是前景占比/灰度差维度的计算底图；仅检测/分割任务计算
        gray = None
        if self.task in ("detection", "segmentation"):
            gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for j, box in enumerate(boxes):
            x1, y1, x2, y2 = (float(v) for v in box)
            label_id = int(labels[j]) if j < len(labels) else -1
            label = (self.classes[label_id] if 0 <= label_id < len(self.classes)
                     else str(label_id))
            det = {"label": label, "label_id": label_id,
                   "score": round(float(scores[j]), 4) if j < len(scores) else 0.0,
                   "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                   "bbox_area": round((x2 - x1) * (y2 - y1))}
            if masks is not None and j < len(masks):
                det["mask_area"] = int(masks[j].sum())
            if gray is not None:
                det["_dims"] = box_image_dims(gray, [x1, y1, x2, y2])
            detections.append(det)
        result = {"file": path.name, "path": str(path),
                  "width": w, "height": h, "detections": detections}
        probs = list(getattr(pred, "probs", None) or [])
        if self.task == "anomaly" and probs:
            result["image_score"] = round(float(probs[0]), 4)
        if self.task == "classification" and labels and not boxes:
            lid = int(labels[0])
            result["classifications"] = [{
                "label": (self.classes[lid] if 0 <= lid < len(self.classes)
                          else str(lid)),
                "score": (round(float(scores[0]), 4) if scores else 0.0)}]
        return result

    def _result_payload(self, path: Path, img, pred, conf: float, iou: float,
                        flow_info) -> dict:
        from ...engine.result_json import build_result_json

        h, w = img.shape[:2]
        return build_result_json(
            task=self.task,
            source={"file": path.name, "path": str(path), "width": w, "height": h},
            model={"file": self.name},
            inference={"conf": conf, "iou": iou},
            prediction=pred, classes=self.classes, flow_info=flow_info,
            score_semantics=self.score_semantics or None)

    def _rel_target(self, path: Path, sub_dir: str, suffix: str,
                    out_dir: Path, root) -> Path:
        """输出路径镜像输入的相对目录结构（不同子文件夹的同名图互不覆盖）。"""
        rel = path.relative_to(root) if root is not None else Path(path.name)
        out = out_dir / sub_dir / rel.with_suffix(suffix)
        out.parent.mkdir(parents=True, exist_ok=True)
        return out

    def _save_json(self, path: Path, payload: dict, json_format: str,
                   out_dir: Path, root, coco_payloads: list) -> None:
        """每张图片一个同名 .json（统一检出结果契约）。单张失败不中断批量。"""
        from ...engine.result_json import save_result_json, to_labelme

        try:
            out = self._rel_target(path, "检出结果", ".json", out_dir, root)
            if json_format == "labelme":
                save_result_json(out, to_labelme(payload))
            elif json_format == "coco":
                coco_payloads.append(payload)   # COCO 为汇总格式，循环后合并落盘
            else:
                save_result_json(out, payload)
        except Exception as e:
            log.exception("批量检出 JSON 保存失败 %s: %s", path.name, e)

    def _save_coco(self, payloads: list, out_dir: Path) -> None:
        from ...engine.result_json import save_result_json, to_coco

        try:
            out = out_dir / "检出结果" / "results_coco.json"
            save_result_json(out, to_coco(payloads, classes=self.classes))
            log.info("COCO 汇总已保存: %s（%d 图）", out, len(payloads))
        except Exception as e:
            log.exception("COCO 汇总保存失败: %s", e)

    def _save_rendered(self, path: Path, img, pred, out_dir: Path, root,
                       jpg_quality: int) -> None:
        """渲染图与 JSON 同名对应：可视化/<相对路径>/<文件名>.jpg。"""
        import cv2

        from ...testing.render import draw_predictions

        try:
            rendered = draw_predictions(
                img, pred, self.classes, self.task, show_labels=True,
                show_masks=(self.task in ("segmentation", "anomaly")))
            out = self._rel_target(path, "可视化", ".jpg", out_dir, root)
            # 中文路径下 cv2.imwrite 静默失败，走 imencode + tofile
            ok, buf = cv2.imencode(
                ".jpg", rendered, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)])
            if ok:
                buf.tofile(str(out))
        except Exception as e:
            log.exception("批量渲染图保存失败 %s: %s", path.name, e)


def _mask_rings(mask) -> list:
    """掩码 → 轮廓环列表（原图像素坐标的扁平数组 [x0,y0,x1,y1,...]）。

    外轮廓与内孔分列，画布按奇偶填充规则还原带孔区域；顶点按 0.5px 精度
    简化（显示无损，数据量降至数分之一）。
    """
    import cv2
    import numpy as np

    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.size == 0:
        return []
    contours, _ = cv2.findContours(arr.astype(np.uint8), cv2.RETR_CCOMP,
                                   cv2.CHAIN_APPROX_SIMPLE)
    rings = []
    for cnt in contours:
        approx = cv2.approxPolyDP(cnt, 0.5, True)
        if len(approx) < 3:
            approx = cnt
        if len(approx) >= 3:
            rings.append([int(v) for v in approx.reshape(-1)])
    return rings


def _materialize_xvap(path: Path) -> tuple:
    """解包流程包：内嵌模型落临时文件供加载，流程图转检出过滤链。"""
    from ...engine import flow_package as fp
    from ...engine.detection_flow import graph_to_chain

    flow, models = fp.load_xvap(path)
    has_legacy = any(str(n.get("type", "")).startswith(
        ("model/", "xccv/model", "post/", "xccv/post_"))
        for n in flow.get("nodes", []))
    if not has_legacy:
        raise RuntimeError(
            "该流程包为纯传统算子流程（不含 AI 模型），测试平台无法运行。\n"
            "请在主界面左侧导航「流程图」页打开并运行"
            "（支持批量运行并导出统一 JSON 结果）。")
    model_name = next(
        (Path((n.get("properties") or n.get("params") or {}).get("model_file")
              or "").name
         for n in flow.get("nodes", [])
         if str(n["type"]).startswith(("model/", "xccv/model"))), None)
    if not model_name or model_name not in models:
        raise RuntimeError("流程包中缺少模型节点或模型文件")
    fd, tmp = tempfile.mkstemp(suffix=Path(model_name).suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(models[model_name])
    tmp_path = Path(tmp)
    try:
        chain = graph_to_chain(flow)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise
    return tmp_path, tmp_path, chain


def _resolve_flow(weights: Path) -> tuple:
    """探测权重所属项目的检出过滤流程：模型储存目录与其上级各找一次。

    返回 (流程链或 None, 阈值应用落点目录, 流程文件路径或 None)；无流程
    文件时落点取模型储存目录。
    """
    from ...engine import detection_flow as df

    for base in (weights.parent.parent, weights.parent):
        candidate = base / _FLOW_FILE
        flow = df.load_flow(candidate)
        if flow:
            return flow, base, candidate
    return None, weights.parent.parent, None


def run_review(weights: Path, dataset: Path, project_dir: Path,
               conf: float, iou: float) -> dict:
    """项目复盘批量：加载权重 → 逐图预测（含检出流程）→ GT 匹配统计。"""
    from ...engine.detection_flow import load_flow
    from ...engine.flow.legacy_adapter import apply_flow_safe
    from ...engine.io_utils import imread_unicode, list_images
    from ...engine.metrics.batch_match import collect_match_stats
    from ...engine.models import load_model

    model = load_model(weights)
    classes = list(model.classes or [])
    task = getattr(model, "task", None)
    task_v = str(getattr(task, "value", task) or "") if task is not None else ""
    # 异常检测/分类按数据集目录当弱 GT——类别目录名集合由数据集扫描得出
    weak_classes = None
    if task_v in ("anomaly", "classification"):
        try:
            from ...engine.dataset.reader import scan_classification_dataset

            _samples, weak_classes = scan_classification_dataset(dataset)
        except Exception:  # noqa: BLE001
            weak_classes = None
    flow_path = project_dir / _FLOW_FILE
    flow = load_flow(flow_path) if flow_path.is_file() else None
    files = list_images(dataset)
    if not files:
        raise RuntimeError(f"数据集无图片：{dataset}")
    session = _Session()
    session.model, session.classes, session.task, session.flow = (
        model, classes, task_v, flow)
    session.name = weights.name
    session.score_semantics = dict(getattr(model, "score_semantics", None) or {})
    session._warm_up(files[0], conf, iou, False)
    results, costs = [], []
    unreadable = []
    total = len(files)
    for i, p in enumerate(files, start=1):
        t0 = time.perf_counter()
        img = imread_unicode(p)
        if img is None:
            # 坏图显式化（复盘批量同口径）
            unreadable.append({"file": p.name, "path": str(p),
                               "note": "解码失败（损坏或非图像）"})
            emit(event="progress", frac=i / total, text=p.name, done=i, total=total)
            continue
        h, w = img.shape[:2]
        pred = model.predict(img, conf=conf, iou=iou)
        # 分类任务跳过过滤链（与批量/单图同口径）
        if flow and task_v != "classification":
            pred, _info = apply_flow_safe(pred, (w, h), flow,
                                          classes=classes or None)
        entry = session.image_result(p, img, pred, w, h)
        results.append(entry)
        # 逐图流式回传（bridge 侧累积）：避免 done 单行 JSON 整包序列化，
        # 大集下 dict+str+行缓冲+json.loads 的数倍内存峰值。
        emit(event="review_image", data=entry)
        costs.append(round((time.perf_counter() - t0) * 1000, 1))
        emit(event="progress", frac=i / total, text=p.name, done=i, total=total)
    stats = collect_match_stats(
        results, iou_thr=_eval_iou(), task=task,
        score_semantics=getattr(model, "score_semantics", None),
        weak_classes=weak_classes)
    results.clear()   # 统计已算完：释放整批明细，只留逐图事件/统计行
    per_image = stats.get("per_image") or []
    has_dets = any(row.get("dets") for row in per_image)
    for row in per_image:
        # 逐图统计行（含 dets 记录）：bridge 拼回 stats["per_image"]
        emit(event="review_stats_row", data=row)
    stats.pop("per_image", None)
    if has_dets:
        # 逐检出记录已在 per_image：dims/green/red 数组是同一批值的重复
        # 编码（约 5 维 × 3 桶），不下发；无检出时保留空数组兼容回退口径。
        for key in ("dims", "dims_missed", "green", "red_defect", "red_ok"):
            stats.pop(key, None)
    out = {"stats": stats, "classes": classes,
           "weights": str(weights), "conf": conf, "iou": iou,
           "eval_iou": _eval_iou()}
    if unreadable:
        # 坏图计数单列（不混入指标统计）
        out["unreadable"] = {"count": len(unreadable), "files": unreadable}
    return out


def _eval_iou() -> float:
    """GT 匹配评估口径（固定 IoU，测试平台标准页与复盘页同一常量）。"""
    from ...engine.metrics.batch_match import EVAL_IOU

    return float(EVAL_IOU)


def _vram_usage() -> dict:
    """显存水位（GPU 环境才给；无 CUDA 返回空表）。"""
    try:
        import torch

        if not torch.cuda.is_available():
            return {}
        free_b, total_b = torch.cuda.mem_get_info()
        return {"vram_mb": {"used": int((total_b - free_b) / 1048576),
                            "total": int(total_b / 1048576)}}
    except Exception:  # noqa: BLE001
        return {}


def _handle(session: _Session, cmd: str, req: dict, selftest: bool) -> dict:
    if cmd == "ping":
        return {"pong": True, "echo": req.get("echo"), "pid": os.getpid()}
    if selftest:
        raise RuntimeError("自检模式不加载模型")
    if cmd == "load":
        return session.load(req)
    if cmd == "unload":
        return session.unload()
    if cmd == "predict":
        return session.predict(req)
    if cmd == "predict_raw":
        return session.predict_raw(req)
    if cmd == "set_flow":
        return session.set_flow(req)
    if cmd == "batch":
        return session.batch(req)
    raise RuntimeError(f"未知请求：{cmd}")


def _next_request(requests: "queue.Queue", reader: ControlReader):
    """取下一条请求；管道断开返回 None。

    每段连续排队的 predict 折叠为最后一条，更早的立即回 superseded——
    快速切图时只推理最新一张（旧实现方向写反：执行最旧请求、最新请求
    回队尾）。非 predict 请求保持原顺序穿过。
    """
    try:
        req = requests.get(timeout=_IDLE_POLL_SEC)
    except queue.Empty:
        return None if not reader.alive else _EMPTY
    if req.get("cmd") != "predict":
        return req
    batch = [req]
    while True:
        try:
            batch.append(requests.get_nowait())
        except queue.Empty:
            break

    def _supersede(stale) -> None:
        emit(event="result", id=stale.get("id"), ok=False,
             error={"type": "superseded",
                    "message": "已被更新的切图请求取代"})

    collapsed: list = []
    run: list = []
    for item in batch:
        if item.get("cmd") == "predict":
            run.append(item)
            continue
        for stale in run[:-1]:
            _supersede(stale)
        if run:
            collapsed.append(run[-1])
        run = []
        collapsed.append(item)
    for stale in run[:-1]:
        _supersede(stale)
    if run:
        collapsed.append(run[-1])
    for item in collapsed[1:]:
        requests.put(item)
    return collapsed[0]


def _preload() -> None:
    """引擎重型导入先于控制行读线程启动：导入期间起线程会与主线程的
    加载器锁形成锁序倒挂死锁。启动前到达的请求滞留管道缓冲不丢失。"""
    import cv2  # noqa: F401
    import torch  # noqa: F401

    from ...engine import detection_flow, result_json  # noqa: F401
    from ...engine.flow.legacy_adapter import apply_flow_safe  # noqa: F401
    from ...engine.flow.ops import det_filters  # noqa: F401
    from ...engine.io_utils import imread_unicode  # noqa: F401
    from ...engine.metrics import batch_match  # noqa: F401
    from ...engine.models import load_model  # noqa: F401
    from ...engine.tiled_infer import tiled_predict  # noqa: F401


def _serve(selftest: bool) -> int:
    session = _Session()
    requests: queue.Queue = queue.Queue()

    def _on_line(obj: dict) -> None:
        if obj.get("cmd") == "stop":
            # 读线程直达：批量进行中主线程腾不出手，停止须即时生效
            session.stop_event.set()
        requests.put(obj)

    reader = ControlReader(_on_line)
    if not selftest:
        _preload()
    reader.start()
    try:
        while True:
            req = _next_request(requests, reader)
            if req is None:
                break              # 父进程关闭 stdin：自行退出
            if req is _EMPTY:
                continue
            if req.get("cmd") == "stop":
                emit(event="done", ok=True, message="stopped", metrics={})
                return 0
            cmd = str(req.get("cmd") or "")
            try:
                data = _handle(session, cmd, req, selftest)
            except Exception as e:
                log.exception("推理请求失败 cmd=%s: %s", cmd, e)
                emit(event="result", id=req.get("id"), ok=False,
                     error={"type": type(e).__name__, "message": str(e)})
                continue
            emit(event="result", id=req.get("id"), ok=True, data=data)
    finally:
        session.unload(release_vram=False)   # 进程退出，显存随进程释放
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="xccv.jobs.workers.infer_worker")
    ap.add_argument("--review-weights", default="",
                    help="一次性复盘：权重文件（.pt/.engine/.ovir）")
    ap.add_argument("--review-dataset", default="",
                    help="一次性复盘：数据集目录")
    ap.add_argument("--review-project-dir", default="",
                    help="一次性复盘：项目输出目录（检出流程所在）")
    ap.add_argument("--conf", default="0.25")
    ap.add_argument("--iou", default="0.2")
    ap.add_argument("--selftest", action="store_true",
                    help="控制链路自检：hello → ping 请求-响应 → stop 退出"
                         "（不加载 torch，供门禁快速回归）")
    args = ap.parse_args(argv)

    one_shot = bool(args.review_weights)
    emit(event="hello", protocol_version=1,
         task_kind="review" if one_shot else "infer", pid=os.getpid())
    if one_shot:
        if not (args.review_weights and args.review_dataset
                and args.review_project_dir):
            emit(event="error", message="复盘模式需要同时给出权重、数据集目录"
                                        "与项目输出目录")
            return 2
        try:
            data = run_review(Path(args.review_weights), Path(args.review_dataset),
                              Path(args.review_project_dir),
                              float(args.conf), float(args.iou))
        except Exception as e:
            log.exception("复盘批量失败: %s", e)
            message = f"{type(e).__name__}: {e}"
            emit(event="error", message=message)
            emit(event="done", ok=False, message=message, metrics={})
            return 0
        emit(event="done", ok=True, message="", metrics=data)
        return 0
    return _serve(selftest=args.selftest)


if __name__ == "__main__":
    sys.exit(main())

