"""AI 批量预标注子进程（协议 v1 一次性命令）。

    python -m xccv.annotation.anno_worker
    hello 行之后进入请求循环——stdin 每行一个 JSON 请求：
        请求  {"cmd": "ping"|"annotate", "id": <任意值>, ...参数}
        结果  {"event": "result", "id": ..., "ok": true, "data": {...}}
        进度  {"event": "progress", "id": ..., "done": n, "total": n,
               "text": <文件名>}
    裸 "stop" 行 = 请求当前图完成后中止批量并回摘要，随后进程退出。

annotate 语义与 xccv.annotation.auto_annotate.annotate_folder 完全同源
（本模块只做协议装配与模型缓存，不复制算法）；模型加载与逐图推理都在
本进程（引擎 venv）执行——标注平台壳层零 torch。
"""

import argparse
import logging
import os
import queue
import sys
import threading
from pathlib import Path

from ..jobs.workers._common import emit
from ..jobs.workers.control import ControlReader

log = logging.getLogger(__name__)


class _State:
    """批量预标注会话状态：按路径缓存已加载模型（同会话重复批量免重载）。"""

    def __init__(self):
        self.model = None
        self.model_path = ""
        self.stop_event = threading.Event()


def _get_model(state: _State, path: str, device: str):
    from ..engine.models.registry import load_model

    if state.model is not None and state.model_path == path:
        return state.model
    emit(event="progress", id=None, text="正在加载模型…", frac=None,
         done=0, total=0)
    model = load_model(path, device=device)
    state.model, state.model_path = model, path
    return model


def _annotate(state: _State, req: dict) -> dict:
    from . import auto_annotate

    model_path = str(req.get("model_path") or "")
    if not model_path or not Path(model_path).is_file():
        raise RuntimeError(f"权重文件不存在：{model_path}")
    folder = str(req.get("folder") or "")
    model = _get_model(state, model_path, str(req.get("device") or "auto"))
    return auto_annotate.annotate_folder(
        model_path=model_path, folder=folder,
        conf=float(req.get("conf", 0.25)), iou=float(req.get("iou", 0.20)),
        device=str(req.get("device") or "auto"),
        skip_annotated=bool(req.get("skip_annotated", True)),
        eps_ratio=float(req.get("eps_ratio", 0.002)),
        progress_cb=lambda d, t, n: emit(event="progress", id=req.get("id"),
                                         done=d, total=t, text=n, frac=None),
        cancel=lambda: state.stop_event.is_set(),
        model=model)


def _handle(state: _State, cmd: str, req: dict, selftest: bool) -> dict:
    if cmd == "ping":
        return {"pong": True, "echo": req.get("echo"), "pid": os.getpid()}
    if selftest:
        raise RuntimeError("自检模式不加载模型")
    if cmd == "annotate":
        return _annotate(state, req)
    raise RuntimeError(f"未知请求：{cmd}")


def _preload() -> None:
    """引擎重型导入先于控制行读线程启动（锁序倒挂死锁纪律）。"""
    import cv2  # noqa: F401
    import torch  # noqa: F401

    from ..engine.io_utils import imread_unicode  # noqa: F401
    from ..engine.models.registry import load_model  # noqa: F401
    from . import auto_annotate  # noqa: F401


def _serve(selftest: bool) -> int:
    state = _State()
    requests: queue.Queue = queue.Queue()

    def _on_line(obj: dict) -> None:
        if obj.get("cmd") == "stop":
            # 读线程直达：批量进行中主线程腾不出手，取消须即时生效
            state.stop_event.set()
        requests.put(obj)

    reader = ControlReader(_on_line)
    if not selftest:
        _preload()
    reader.start()
    while True:
        try:
            req = requests.get(timeout=0.5)
        except queue.Empty:
            if not reader.alive:
                break                  # 父进程关闭 stdin：自行退出
            continue
        if req.get("cmd") == "stop":
            emit(event="done", ok=True, message="stopped", metrics={})
            return 0
        cmd = str(req.get("cmd") or "")
        try:
            data = _handle(state, cmd, req, selftest)
        except Exception as e:
            log.exception("批量预标注请求失败 cmd=%s: %s", cmd, e)
            emit(event="result", id=req.get("id"), ok=False,
                 error={"type": type(e).__name__, "message": str(e)})
            continue
        emit(event="result", id=req.get("id"), ok=True, data=data)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="xccv.annotation.anno_worker")
    ap.add_argument("--selftest", action="store_true",
                    help="控制链路自检：hello → ping → stop 退出（不加载 torch）")
    args = ap.parse_args(argv)
    emit(event="hello", protocol_version=1, task_kind="annotate",
         pid=os.getpid())
    return _serve(selftest=args.selftest)


if __name__ == "__main__":
    sys.exit(main())
