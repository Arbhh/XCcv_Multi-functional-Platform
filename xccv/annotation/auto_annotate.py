"""AI 批量预标注：对文件夹逐图跑检测/分割模型 → labelme JSON。

- 模型走 engine.models.registry.load_model 唯一入口（.pt/.engine；GPU 可用自动用）；
- 形状映射：检出框→rectangle；分割掩码→多边形（cv2.findContours + approxPolyDP，
  eps 控制简化程度）；每图一个 JSON（不内嵌 imageData，与瘦身一致）；
- 跳过已有同名 JSON 的图（可关）；进度/取消由调用方（窗口 QThread）驱动；
- 输出可被 labelme.label_file.load 直接打开（旧 JSON 兼容加载已验）。
"""

import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def list_images(folder: str) -> list:
    p = Path(folder)
    if not p.is_dir():
        raise ValueError(f"文件夹不存在：{folder}")
    return sorted(q for q in p.iterdir()
                  if q.is_file() and q.suffix.lower() in IMG_EXTS)


def mask_to_polygons(mask: np.ndarray, eps_ratio: float = 0.002) -> list:
    """bool 掩码 → 多边形顶点列表（[[x,y],...]；取最大轮廓 + 简化）。"""
    import cv2

    m = np.ascontiguousarray(mask.astype(np.uint8))
    contours, _hier = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    c = max(contours, key=cv2.contourArea)
    eps = max(1.0, eps_ratio * cv2.arcLength(c, True))
    poly = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
    if len(poly) < 3:
        x, y, w, h = cv2.boundingRect(c)
        poly = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    return [[float(x), float(y)] for x, y in poly]


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component of a boolean mask."""
    import cv2

    m = np.asarray(mask, dtype=np.uint8)
    n, labels, stats, _centers = cv2.connectedComponentsWithStats(
        m, connectivity=8)
    if n <= 2:
        return mask.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + int(np.argmax(areas))
    return labels == keep


def simplify_polygon(points, max_points: int = 100,
                     tolerance: float = 0.004) -> list:
    """Adaptive vertex-cap simplification matching the annotator helper."""
    import cv2

    arr = np.asarray(points, dtype=np.float32)
    if len(arr) == 0:
        return []
    pts = arr.reshape(-1, 1, 2)
    span = float(np.ptp(arr, axis=0).max()) or 1.0
    eps = max(0.3, span * float(tolerance))
    out = pts
    for _ in range(8):
        if len(out) <= int(max_points):
            break
        out = cv2.approxPolyDP(pts, eps, True)
        eps *= 1.5
    return [[float(x), float(y)] for x, y in out.reshape(-1, 2)]


def mask_to_polygons_ai(mask: np.ndarray, largest_only: bool = True,
                        max_points: int = 100, tolerance: float = 0.004,
                        eps_ratio: float = 0.002) -> list:
    """Boolean mask -> simplified polygons sorted by area (largest first)."""
    import cv2

    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    if largest_only:
        m = largest_component(m)
    contours, _hier = cv2.findContours(
        np.ascontiguousarray(m.astype(np.uint8)), cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    out = []
    for c in contours:
        if len(contours) > 1 and cv2.contourArea(c) < 4.0:
            continue
        eps = max(1.0, eps_ratio * cv2.arcLength(c, True))
        poly = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(poly) < 3:
            x, y, w, h = cv2.boundingRect(c)
            poly = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
        pts = simplify_polygon(poly, max_points, tolerance)
        if len(pts) < 3:
            pts = [[float(x), float(y)] for x, y in poly]
        out.append(pts)
    return out


def prediction_to_shapes(pred, classes: list, eps_ratio: float = 0.002) -> list:
    """Prediction（boxes/masks/labels/scores）→ labelme shapes 列表。"""
    shapes = []
    labels = [] if pred.labels is None else list(pred.labels)
    scores = [] if pred.scores is None else list(pred.scores)
    masks = getattr(pred, "masks", None)
    masks = [] if masks is None else list(masks)   # 不用真值判空
    for i, box in enumerate([] if pred.boxes is None else pred.boxes):
        x1, y1, x2, y2 = (float(v) for v in box)
        lid = int(labels[i]) if i < len(labels) else 0
        label = classes[lid] if 0 <= lid < len(classes) else str(lid)
        m = masks[i] if i < len(masks) else None
        if m is not None and np.asarray(m).size and np.asarray(m).any():
            pts = mask_to_polygons(np.asarray(m).astype(bool), eps_ratio)
            if len(pts) >= 3:
                shapes.append({"label": label, "points": pts, "group_id": None,
                               "shape_type": "polygon",
                               "flags": {}, "description": "",
                               "score": round(float(scores[i]), 4)
                               if i < len(scores) else None})
                continue
        shapes.append({"label": label,
                       "points": [[x1, y1], [x2, y2]],
                       "group_id": None, "shape_type": "rectangle",
                       "flags": {}, "description": "",
                       "score": round(float(scores[i]), 4)
                       if i < len(scores) else None})
    return shapes


def payload_to_shapes(payload: dict, eps_ratio: float = 0.002) -> list:
    """infer_worker predict_raw payload -> labelme shapes list."""
    import base64

    packed = payload.get("masks")
    masks = None
    if isinstance(packed, list):
        masks = []
        for item in packed:
            h = int(item.get("h") or 0)
            w = int(item.get("w") or 0)
            if h <= 0 or w <= 0:
                masks.append(None)
                continue
            raw = np.frombuffer(base64.b64decode(str(item.get("b64") or "")),
                                dtype=np.uint8)
            bits = np.unpackbits(raw, bitorder="big")[: h * w]
            masks.append(bits.reshape((h, w)).astype(bool))
    from ..engine.models.prediction import Prediction

    pred = Prediction(
        boxes=list(payload.get("boxes") or []),
        scores=list(payload.get("scores") or []),
        labels=list(payload.get("labels") or []),
        masks=masks,
    )
    return prediction_to_shapes(pred, list(payload.get("classes") or []),
                                eps_ratio)


def validate_shapes(shapes: list) -> None:
    """落盘前形状合法性校验：rectangle=2 点、polygon≥3 顶点，违者报错。"""
    for i, s in enumerate(shapes):
        st = s.get("shape_type") or ""
        pts = s.get("points") or []
        if st == "rectangle" and len(pts) != 2:
            raise ValueError(
                f"形状 #{i}（{s.get('label')}）rectangle 须为 2 角点，得到 {len(pts)}")
        if st == "polygon" and len(pts) < 3:
            raise ValueError(
                f"形状 #{i}（{s.get('label')}）polygon 须 ≥3 顶点，得到 {len(pts)}")


def write_labelme_json(path: Path, image_path: Path, shapes: list) -> None:
    """labelme JSON（不内嵌 imageData；label_file.load 按 imagePath 回读）。"""
    validate_shapes(shapes)
    from PIL import Image

    with Image.open(image_path) as im:
        w, h = im.size
    data = {"version": "5.8.1", "flags": {}, "shapes": shapes,
            "imagePath": image_path.name, "imageData": None,
            "imageHeight": int(h), "imageWidth": int(w)}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def annotate_folder(model_path: str, folder: str, conf: float = 0.25,
                    iou: float = 0.20, device: str = "auto",
                    skip_annotated: bool = True, eps_ratio: float = 0.002,
                    progress_cb=None, cancel=None, model=None) -> dict:
    """批量预标注主流程（窗口线程调用）。progress_cb(done, total, name)；
    cancel: callable() 返回 True 时中止。返回摘要 dict。
    model：已加载模型（引擎子进程 worker 传入缓存模型，免重复加载）。"""
    images = list_images(folder)
    total = len(images)
    if total == 0:
        raise ValueError("文件夹里没有可标注的图片")
    if model is None:
        from ..engine.models.registry import load_model

        model = load_model(model_path, device=device)
    classes = list(getattr(model, "classes", None) or [])
    task = getattr(getattr(model, "task", None), "value", "")
    if task not in ("detection", "segmentation"):
        raise ValueError(f"批量预标注需要检测/分割模型，所选模型任务为「{task}」")
    done = skipped = annotated = 0
    per_image: list = []
    for img_path in images:
        if cancel is not None and cancel():
            break
        out_json = img_path.with_suffix(".json")
        if skip_annotated and out_json.is_file():
            skipped += 1
            done += 1
            if progress_cb is not None:
                progress_cb(done, total, img_path.name)
            continue
        try:
            from ..engine.io_utils import imread_unicode

            mat = imread_unicode(str(img_path))
            if mat is None:
                raise ValueError("无法读取图片")
            pred = model.predict(mat, conf=float(conf), iou=float(iou))
            shapes = prediction_to_shapes(pred, classes, eps_ratio)
            write_labelme_json(out_json, img_path, shapes)
            annotated += 1
            per_image.append({"image": img_path.name, "shapes": len(shapes),
                              "error": ""})
        except Exception as e:  # 单图失败不拖垮整批
            log.debug("auto annotate failed on %s", img_path, exc_info=True)
            per_image.append({"image": img_path.name, "shapes": 0,
                              "error": str(e)})
        done += 1
        if progress_cb is not None:
            progress_cb(done, total, img_path.name)
    return {"total": total, "annotated": annotated, "skipped": skipped,
            "cancelled": bool(cancel is not None and cancel()),
            "failed": sum(1 for r in per_image if r["error"]),
            "images": per_image}


def annotate_runner():
    """按 ML 承载选择批量预标注入口。

    torch 可导入（引擎进程/自带 torch 的冻结态）→ 进程内 annotate_folder；
    无 torch 的壳层 → annotate_folder_worker（引擎子进程，jobs 托管）。
    """
    import importlib.util

    if importlib.util.find_spec("torch") is not None:
        return annotate_folder
    return annotate_folder_worker


def annotate_folder_worker(model_path: str, folder: str, conf: float = 0.25,
                           iou: float = 0.20, device: str = "auto",
                           skip_annotated: bool = True,
                           eps_ratio: float = 0.002,
                           progress_cb=None, cancel=None) -> dict:
    """批量预标注 worker 路由：模型加载与逐图推理在引擎子进程执行
    （jobs 托管 anno_worker），本进程零 torch。签名与 annotate_folder
    完全一致（窗口线程无感切换）；批量结束回收引擎子进程。"""
    import threading

    from ..jobs import JobRejected
    from ..sessions.infer import SessionError
    from .anno_session import anno_session

    images = list_images(folder)
    if not images:
        raise ValueError("文件夹里没有可标注的图片")
    ses = anno_session()
    box: dict = {}
    done = threading.Event()

    def _on_done(data, error):
        box["data"], box["error"] = data, error
        done.set()

    ses.send("annotate", model_path=model_path, folder=folder,
             conf=float(conf), iou=float(iou), device=device,
             skip_annotated=bool(skip_annotated), eps_ratio=float(eps_ratio),
             on_done=_on_done,
             on_progress=lambda d, t, text, frac: (
                 progress_cb(d, t, text) if progress_cb is not None else None))

    def _watch_cancel():
        # 客户端取消 → jobs stop 行 → worker 当前图完成后中止并退出
        while not done.is_set():
            if cancel is not None and cancel():
                try:
                    ses.stop(graceful=True, grace_sec=60.0)
                except Exception:  # 取消失败由等待与超时兜底
                    log.debug("批量预标注取消信号发送失败", exc_info=True)
                return
            done.wait(0.4)

    threading.Thread(target=_watch_cancel, daemon=True,
                     name="anno-cancel-watch").start()
    try:
        if not done.wait(timeout=6 * 3600.0):
            raise SessionError("批量预标注超时", code="timeout")
        if box.get("error") is not None:
            raise box["error"]
        return box.get("data") or {}
    except JobRejected as e:
        raise SessionError(str(e), code="busy") from e
    finally:
        # 批量结束回收引擎子进程（空闲零引擎进程纪律）；取消路径同
        try:
            ses.stop(graceful=True, grace_sec=5.0)
        except Exception:
            log.debug("批量预标注引擎子进程回收失败", exc_info=True)


