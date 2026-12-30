"""模型工具命令：剪枝/加速导出作业 + 数据工具预览/执行。

剪枝与导出都在 jobs 运行器托管的引擎子进程内执行（协议 v1 的 phase/
progress/done/error → tools.progress/done/failed 桥事件），桥进程零 torch；
数据工具复用 engine.dataops 的 plan_*/apply_* 纯函数：预览只读，执行必须
显式 apply 动作且使用最近一次预览的计划，防误改。
"""

import logging
import threading
from dataclasses import asdict
from pathlib import Path

from ...engine.dataops import (
    FramePlan,
    apply_delete,
    apply_move,
    apply_replace,
    export_frames,
    export_tiles,
    plan_delete,
    plan_estimate,
    plan_move,
    plan_replace,
    plan_tiles,
    scan_pairs,
)
from ...jobs import JobRejected
from ..catalog import command
from ..errors import BridgeError

log = logging.getLogger(__name__)

PRUNE_WORKER = "xccv.engine.prune_worker"
EXPORT_WORKER = "xccv.jobs.workers.export_worker"
_ORIGINAL_WEIGHTS = ("best.pt",)
_TOOLS = ("label_replace", "label_delete", "dataset_move", "tiling_export",
          "video_frames")
_PHASE_LABELS = {
    "start": "开始剪枝", "scan": "扫描数据集类别", "load": "加载模型权重",
    "trace": "追踪依赖图", "apply": "执行结构化剪枝",
    "cleanup": "回收内存", "save": "保存剪枝结果",
    "watchdog": "内存看门狗",
}
_state_lock = threading.Lock()
_start_lock = threading.Lock()


class _ToolsJob:
    """单个模型工具作业：协议事件 → 桥事件 + 状态快照。"""

    def __init__(self, be, kind: str):
        self.be = be
        self.kind = kind
        self.handle = None
        self.frac = None
        self.text = ""
        self.result = ""
        self.error = ""
        self.cancelled = False

    def start(self, cmd: list) -> None:
        from ...app_paths import app_root

        self.handle = self.be.runner.spawn(
            self.kind, cmd, cwd=str(app_root()),
            on_event=self._on_event, on_exit=self._on_exit, name=self.kind)

    @property
    def running(self) -> bool:
        return self.handle is not None and not self.handle.exited.is_set()

    def cancel(self) -> None:
        self.cancelled = True
        if self.running:
            self.be.runner.cancel(self.handle, graceful=False)

    def _progress(self, frac, text: str) -> None:
        # frac<0 = 引擎层的"不确定时长"哨兵（TensorRT 构建阶段），
        # 契约里统一转 None（无百分比/构建中），不能原样下发让前端 clamp 成 0%
        value = None if frac is None else float(frac)
        self.frac = None if value is None or value < 0 else value
        self.text = str(text or "")
        self.be.publish("tools.progress", {
            "kind": self.kind, "frac": self.frac, "text": self.text})

    def _on_event(self, obj: dict) -> None:
        ev = obj.get("event")
        if self.cancelled and ev in ("done", "error"):
            return
        if ev in ("progress", "status"):
            self._progress(obj.get("frac"), str(obj.get("text") or ""))
        elif ev == "phase":
            name = str(obj.get("name") or "")
            detail = str(obj.get("detail") or "")
            label = _PHASE_LABELS.get(name, name)
            self._progress(self.frac, f"{label} {detail}".strip())
        elif ev == "done":
            ok = bool(obj.get("ok"))
            metrics = obj.get("metrics") or {}
            message = str(obj.get("message") or "")
            if ok:
                status = str(metrics.get("status") or "")
                result_map = {"applied": "剪枝完成，模型已生成",
                              "skipped": "剪枝完成，结构无需处理"}
                self.result = result_map.get(
                    status, result_map.get(message, message or json_short(metrics)))
                if metrics.get("dst"):
                    self.result += f"：{metrics['dst']}"
                self.be.publish("tools.done", {"kind": self.kind,
                                               "result": self.result})
            else:
                self.error = message or f"{self.kind} 作业失败"
                self.be.publish("tools.failed", {"kind": self.kind,
                                                 "message": self.error})
        elif ev == "error":
            self.error = str(obj.get("message") or f"{self.kind} 作业异常")
            self.be.publish("tools.failed", {"kind": self.kind,
                                             "message": self.error})

    def _on_exit(self, code: int) -> None:
        if self.cancelled:
            if getattr(self.be, "_tools_job", None) is self:
                self.be._tools_job = None
            return
        if code != 0 and not self.error:
            tail = list(getattr(self.handle, "stderr_tail", []))[-6:]
            log.error("模型工具子进程异常退出（%s，代码 %s）：%s",
                      self.kind, code, tail)
            self.error = f"{self.kind} 进程异常退出（代码 {code}）"
            self.be.publish("tools.failed", {"kind": self.kind,
                                             "message": self.error})
        else:
            self.be._tools_last = {
                "kind": self.kind, "frac": self.frac, "text": self.text,
                "result": self.result, "error": self.error}
        if getattr(self.be, "_tools_job", None) is self:
            self.be._tools_job = None


def json_short(data) -> str:
    """结果摘要（事件载荷保持纯字符串，避免大字典随事件下发）。"""
    import json

    if not data:
        return ""
    text = json.dumps(data, ensure_ascii=False, default=str)
    return text[:400]


def _job(be) -> _ToolsJob | None:
    job = getattr(be, "_tools_job", None)
    return job if job is not None and job.running else None


def _start(be, kind: str, cmd: list) -> dict:
    with _start_lock:
        if _job(be) is not None:
            raise BridgeError("busy", "已有模型工具作业在运行（同类互斥），请等待结束")
        job = _ToolsJob(be, kind)
        # 先登记后启动：瞬时退出时 _on_exit 可按身份清理并留痕
        be._tools_job = job
        try:
            job.start(cmd)
        except JobRejected as e:
            if getattr(be, "_tools_job", None) is job:
                be._tools_job = None
            raise BridgeError("busy", str(e)) from e
        except OSError as e:
            if getattr(be, "_tools_job", None) is job:
                be._tools_job = None
            raise BridgeError("internal", f"{kind} 子进程启动失败：{e}") from e
        except Exception as e:
            if getattr(be, "_tools_job", None) is job:
                be._tools_job = None
            raise BridgeError("internal", f"{kind} 子进程启动失败：{e}") from e
        return {"started": True, "message": f"{kind} 作业已启动（PID {job.handle.pid}）"}


def _cmd(worker: str, *args: str) -> list:
    from ...app_paths import engine_python

    return [engine_python(), "-m", worker, *args]


@command("tools.state", desc="模型工具作业状态快照（进度/文案/结果/错误）")
def tools_state(be, args):
    job = _job(be)
    if job is not None:
        return {"running": True, "kind": job.kind, "frac": job.frac,
                "text": job.text, "result": job.result, "error": job.error}
    last = getattr(be, "_tools_last", None)
    if last:
        return {"running": False, **last}
    return {"running": False, "kind": "", "frac": None, "text": "",
            "result": "", "error": ""}


def _ratio(value) -> float:
    try:
        ratio = float(value)
    except (TypeError, ValueError) as e:
        raise BridgeError("bad_args", f"剪枝比例不合法：{value}") from e
    if not 0 < ratio < 1:
        raise BridgeError("bad_args", "剪枝比例须在 0~1 之间")
    return ratio


@command("tools.prune", required=("mode", "ratio"),
         optional=("project", "run_dir", "model_name"),
         desc="剪枝作业（pre/post；prune_worker 子进程，事件 tools.progress/done/failed）")
def tools_prune(be, args):
    from ...training.project import PRUNED_DIR_NAME, load_project

    mode = str(args.get("mode") or "").strip()
    if mode not in ("pre", "post"):
        raise BridgeError("bad_args", "剪枝模式须为 pre 或 post")
    ratio = _ratio(args.get("ratio"))
    if mode == "pre":
        project = None
        try:
            project = load_project(str(args.get("project") or ""))
        except Exception as e:
            raise BridgeError("not_found", f"项目读取失败：{e}") from e
        dataset = Path(project.dataset_dir)
        if not dataset.is_dir():
            raise BridgeError("bad_args", f"数据集目录不存在：{dataset}")
        model_name = str(args.get("model_name") or project.model_name or "").strip()
        if not model_name:
            raise BridgeError("bad_args", "请先选择模型架构")
        # 前置校验：无监督异常检测与 OCR 不支持通道剪枝；maskrcnn18 与未开
        # 开关的 YOLO 同样提前拦截，避免白启子进程后才报错
        import os as _os

        from ...i18n import tr as _tr

        task_v = str(getattr(project, "task", "") or "")
        if task_v in ("anomaly", "ocr"):
            raise BridgeError(
                "bad_args",
                _tr("当前任务类型不支持通道剪枝（仅支持图像分类与 Faster/Mask R-CNN）"))
        if model_name == "maskrcnn18":
            raise BridgeError(
                "bad_args",
                _tr("maskrcnn18 暂不支持通道剪枝（支持图像分类与 Faster/Mask R-CNN）"))
        if model_name.startswith("yolo") and _os.environ.get("XCCV_YOLO_PRUNE") != "1":
            raise BridgeError(
                "bad_args",
                _tr("YOLO 通道剪枝默认关闭（仅支持图像分类与 Faster/Mask R-CNN）"))
        resize = (getattr(project, "augment_ops", None) or {}).get("resize") or {}
        out_dir = Path(project.model_dir) / PRUNED_DIR_NAME
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / f"{model_name}_pruned{round(ratio * 100)}.pt"
        cmd = _cmd(PRUNE_WORKER, "--mode", "pre",
                   "--dataset-dir", str(dataset),
                   "--task", str(getattr(project, "task", "")),
                   "--model-name", model_name,
                   "--width", str(int(resize.get("width") or 0)),
                   "--height", str(int(resize.get("height") or 0)),
                   "--ratio", repr(ratio), "--dst", str(dst))
    else:
        run_dir = Path(str(args.get("run_dir") or ""))
        src = next((p for p in (run_dir / n for n in _ORIGINAL_WEIGHTS)
                    if p.is_file()), None)
        if src is None and args.get("project"):
            try:
                project = load_project(str(args["project"]))
                src = next((p for p in (Path(project.model_dir) / n
                                        for n in _ORIGINAL_WEIGHTS) if p.is_file()), None)
            except Exception as e:  # noqa: BLE001   项目回退失败仍按缺权重处理
                log.debug("剪枝项目回退失败：%s", e)
        if src is None:
            raise BridgeError("not_found", "未找到原始权重（best.pt），请先选择训练记录")
        dst = Path(str(args.get("dst") or "")) if args.get("dst") else run_dir / "best_pruned.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        cmd = _cmd(PRUNE_WORKER, "--mode", "post", "--src", str(src),
                   "--dst", str(dst), "--ratio", repr(ratio))
    return _start(be, "prune", cmd)


@command("tools.export", required=("backend", "src", "dst", "imgsz"),
         optional=("half",),
         desc="加速导出作业（engine/ovir/onnx → worker trt/ov/onnx；事件 tools.progress/done/failed）")
def tools_export(be, args):
    backend = str(args.get("backend") or "").strip().lower()
    mapped = {"engine": "trt", "trt": "trt", "ovir": "ov", "ov": "ov",
              "onnx": "onnx"}.get(backend)
    if mapped is None:
        raise BridgeError("bad_args", "导出后端须为 engine、ovir 或 onnx")
    src, dst = Path(str(args.get("src") or "")), Path(str(args.get("dst") or ""))
    if not src.is_file():
        raise BridgeError("not_found", f"权重文件不存在：{src}")
    if not str(dst) or str(dst) == ".":
        dst = src.with_suffix({"trt": ".engine", "ov": ".ovir",
                               "onnx": ".onnx"}[mapped])
    if not dst.parent.is_dir():
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise BridgeError("internal", f"输出目录创建失败：{e}") from e
    imgsz = str(args.get("imgsz") or "").strip()
    if not imgsz:
        raise BridgeError("bad_args", "请输入输入尺寸（如 640 或 586x1920）")
    from ...jobs.workers.export_worker import _parse_imgsz

    if _parse_imgsz(imgsz) is None:
        raise BridgeError("bad_args", "输入尺寸格式为 640 或 高x宽（32~2048）")
    half = "1" if args.get("half", True) else "0"
    cmd = _cmd(EXPORT_WORKER, "--backend", mapped, "--src", str(src),
               "--dst", str(dst), "--imgsz", imgsz, "--half", half)
    return _start(be, "export", cmd)


@command("tools.cancel", required=("kind",), desc="取消模型工具作业（prune|export）")
def tools_cancel(be, args):
    kind = str(args.get("kind") or "")
    job = _job(be)
    if job is None or job.kind != kind:
        return {"cancelled": False}
    job.cancel()
    be._tools_last = {"kind": kind, "frac": job.frac, "text": job.text,
                      "result": "", "error": "已取消"}
    be._tools_job = None
    return {"cancelled": True}


def _path(args: dict, *keys: str) -> Path:
    for key in keys:
        value = args.get(key)
        if value:
            return Path(str(value))
    return Path()


def _plain(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _rows(items: list) -> list:
    out = []
    for item in items:
        if hasattr(item, "__dataclass_fields__"):
            rows = asdict(item)
        elif isinstance(item, dict):
            rows = dict(item)
        else:
            rows = {"value": item}
        out.append({str(k): _plain(v) for k, v in rows.items()})
    return out


def _labels(args: dict) -> list:
    value = args.get("labels") or []
    if isinstance(value, str):
        return [x.strip() for x in value.split(",") if x.strip()]
    return [str(x) for x in value]


def _plan(tool: str, args: dict):
    """按工具生成只读计划（预览/执行共用，避免两套口径）。"""
    root = _path(args, "src", "dataset_dir", "root", "dir")
    if tool == "label_replace":
        pairs = scan_pairs(root)
        return plan_replace(pairs, old=str(args.get("old") or ""),
                            new=str(args.get("new") or ""),
                            regex=bool(args.get("regex", False)))
    if tool == "label_delete":
        pairs = scan_pairs(root)
        return plan_delete(pairs, labels=_labels(args),
                           mode="images" if args.get("mode") == "images" else "shapes")
    if tool == "dataset_move":
        pairs = scan_pairs(root)
        return plan_move(pairs, labels=_labels(args),
                         keyword=str(args.get("keyword") or ""),
                         include_unlabeled=bool(args.get("include_unlabeled", True)))
    if tool == "tiling_export":
        pairs = scan_pairs(root)
        return plan_tiles(
            pairs, tile=int(args.get("tile") or 640),
            overlap=float(args.get("overlap", 0.2)),
            bg_tile_keep=float(args.get("bg_tile_keep", 0.1)),
            min_visibility=float(args.get("min_visibility", 0.2)),
            seed=int(args.get("seed") or 42),
            export_full=bool(args.get("export_full", False)), root=root)
    video = _path(args, "video", "src")
    return FramePlan(
        video=video, dst=_path(args, "dst"),
        interval=int(args.get("interval") or 30),
        target_fps=float(args.get("fps") or args.get("target_fps") or 0),
        max_duration_s=float(args.get("max_duration_s") or 0),
        max_frames=int(args.get("max_frames") or 0),
        dedup=bool(args.get("dedup", False)),
        dedup_threshold=int(args.get("dedup_threshold") or 4))


def _cached_plans(be) -> dict:
    plans = getattr(be, "_dataop_plans", None)
    if plans is None:
        plans = {}
        with _state_lock:
            if getattr(be, "_dataop_plans", None) is None:
                be._dataop_plans = plans
    return plans


@command("tools.dataop", required=("tool", "action"), optional=("args",),
         desc="数据工具（label_replace/label_delete/dataset_move/tiling_export/"
              "video_frames）：preview/scan 只读预览，apply/execute 显式执行")
def tools_dataop(be, args):
    tool = str(args.get("tool") or "")
    action = str(args.get("action") or "").strip().lower()
    action = {"scan": "preview", "execute": "apply"}.get(action, action)
    if tool not in _TOOLS:
        raise BridgeError("bad_args", f"未知数据工具：{tool}")
    if action not in ("preview", "apply", "estimate"):
        raise BridgeError("bad_args", "action 须为 preview/apply/estimate")
    body = args.get("args") if isinstance(args.get("args"), dict) else {}
    root = _path(body, "src", "dataset_dir", "root", "dir", "video")
    if not str(root) or not root.exists():
        raise BridgeError("bad_args", f"源路径不存在：{root}")
    plans = _cached_plans(be)
    if action == "preview":
        plan = _plan(tool, body)
        plans[tool] = plan
        rows = _rows(plan if isinstance(plan, list) else [plan])
        return {"ok": True,
                "message": f"预览完成：{len(rows)} 条（未修改文件）",
                "rows": rows, "count": len(rows)}
    if action == "estimate":
        plan = _plan(tool, body)
        if isinstance(plan, FramePlan):
            result = plan_estimate(plan)
        else:
            result = {"count": len(plan)}
        if not result.get("ok", True):
            return {"ok": False, "message": str(result.get("error") or "估算失败"),
                    "result": _plain(result), "rows": []}
        rows = _rows([result])
        return {"ok": True, "message": "估算完成（只读）",
                "count": int(result.get("estimate") or result.get("count") or 0),
                "result": _plain(result), "rows": rows}
    if body.get("confirm") is not True:
        raise BridgeError("bad_args", "未确认执行，已取消（须显式传 confirm=true）")
    plan = plans.pop(tool, None)
    if plan is None:
        plan = _plan(tool, body)
    try:
        if tool == "label_replace":
            result = apply_replace(plan)
        elif tool == "label_delete":
            backup = body.get("backup")
            backup_path = None
            if backup is True:
                explicit = str(body.get("backup_dir") or "").strip()
                backup_path = (Path(explicit) if explicit
                               else _path(body, "dst") / "backup")
            elif isinstance(backup, str) and backup:
                backup_path = Path(backup)
            result = apply_delete(plan, backup_dir=backup_path)
        elif tool == "dataset_move":
            dst = _path(body, "dst")
            if not str(dst):
                raise BridgeError("bad_args", "请指定目标目录 dst")
            result = apply_move(plan, dst)
        elif tool == "tiling_export":
            dst = _path(body, "dst")
            if not str(dst):
                raise BridgeError("bad_args", "请指定输出目录 dst")
            result = export_tiles(plan, dst)
        else:
            result = asdict(export_frames(plan))
    except BridgeError:
        raise
    except Exception as e:
        log.warning("数据工具执行失败：%s %s", tool, e, exc_info=True)
        return {"ok": False, "message": f"{type(e).__name__}: {e}"}
    return {"ok": True, "message": "执行完成", "result": _plain(result)}


@command("tools.open_window", required=("tool",), gui=True,
         desc="模型工具子窗（prune/accel/toolbox/toolbox:<工具>/defectgen），由宿主界面钩子实现")
def tools_open_window(be, args):
    raise BridgeError("unsupported", "当前宿主不支持模型工具子窗")
