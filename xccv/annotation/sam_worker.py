"""SAM 智能标注引擎子进程（协议 v1 会话态）。

    python -m xccv.annotation.sam_worker
    hello 行之后进入请求循环——stdin 每行一个 JSON 请求：
        请求  {"cmd": "ping"|"set_params"|"load"|"encode"|"decode"|"encdec",
               "id": <任意值>, ...参数}
        结果  {"event": "result", "id": ..., "ok": true, "data": {...}}
        进度  {"event": "progress", "id": ..., "text": <阶段文案>}
    裸 "stop" 行 / stdin 关闭 = 退出。

命令语义：
- set_params：客户端参数全量同步（与客户端不一致时才应用，设备/半精度
  变更由 ai_assist.set_params 处置预测器与裁剪缓存）；
- load {name}：按档位名建引擎（权重必须已就绪——缺失补齐由客户端的
  统一下载器完成）并预热（CUDA 内核初始化挪出首次点击）；
- encode {image_png}：编码一张图（PNG base64，RGB），返回嵌入序号——
  嵌入（特征张量）留在本进程按序号缓存（LRU 上限 _EMB_KEEP）；
- decode {seq, points, labels, multimask}：点提示解码 → 掩码 PNG base64
  + 外接框 + 分数；
- encdec {image_png, points, ...}：一次编码+一次解码（批量预标注/悬停
  预览的合并入口，不留嵌入缓存）。

torch/ultralytics/onnxruntime 全部在本进程加载——标注平台壳层零 ML。
SAM 推理逻辑与进程内模式同源（xccv.annotation.ai_assist 引擎类），本
模块只做协议装配，不复制算法。
"""

import argparse
import base64
import logging
import os
import queue
import sys
import threading
import time
from collections import OrderedDict

import cv2
import numpy as np

from ..jobs.workers._common import emit
from ..jobs.workers.control import ControlReader

log = logging.getLogger(__name__)

_EMB_KEEP = 12          # 嵌入缓存上限（客户端画布按图缓存 3 张，留足余量）


class _State:
    """SAM 会话状态：已建引擎 + 编码嵌入缓存（请求逐个处理）。

    gen = 本进程代次标识（pid + 启动时刻）：worker 重启后旧客户端缓存的
    seq 会与新进程的缓存序号重合——decode 携带 gen 不符即拒绝（旧缺陷：
    旧嵌入可能解码到别的图）。
    """

    def __init__(self):
        self.engines: dict = {}
        self.embs: OrderedDict[int, tuple] = OrderedDict()
        self.seq = 0
        self.gen = f"{os.getpid()}-{time.time_ns()}"
        self.params: dict | None = None
        self.stop_event = threading.Event()


def _decode_png(image_png: str) -> np.ndarray:
    buf = np.frombuffer(base64.b64decode(image_png), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError("无法解码请求图像")
    if img.ndim == 3 and img.shape[-1] == 4:
        img = img[..., :3]              # RGBA -> RGB（画布 QImage 路径）
    return img


def _to_rgb(img: np.ndarray) -> np.ndarray:
    """解码产物 BGR -> RGB（引擎 encode_image 契约；灰度原样）。"""
    if img.ndim == 3 and img.shape[-1] == 3:
        return np.ascontiguousarray(img[..., ::-1])
    return img


def _sync_params(state: _State, req: dict) -> None:
    """客户端参数全量同步：仅在内容变化时应用（避免无谓清空裁剪缓存）。"""
    params = req.get("params")
    if not isinstance(params, dict) or params == state.params:
        return
    from .ai_assist import set_params

    set_params(**params)
    state.params = dict(params)


def _engine_of(state: _State, name: str):
    eng = state.engines.get(name)
    if eng is None:
        from .ai_assist import _engine_by_name

        eng = _engine_by_name(name)
        if eng is None:
            raise RuntimeError(
                f"AI 模型「{name}」不可用：权重缺失（由客户端统一下载器补齐）")
        state.engines[name] = eng
    return eng


def _handle(state: _State, cmd: str, req: dict, selftest: bool) -> dict:
    if cmd == "ping":
        return {"pong": True, "echo": req.get("echo"), "pid": os.getpid()}
    if selftest:
        raise RuntimeError("自检模式不加载模型")
    if cmd == "set_params":
        _sync_params(state, req)
        return {}
    if cmd == "load":
        from .ai_assist import _engine_by_name

        name = str(req.get("name") or "")
        _sync_params(state, req)
        eng = _engine_by_name(name)
        if eng is None:
            raise RuntimeError(f"AI 模型「{name}」不可用：权重缺失")
        emit(event="progress", id=req.get("id"), text="权重就绪，正在加载 AI 模型…",
             frac=None, done=0, total=0)
        eng.warmup()
        emit(event="progress", id=req.get("id"), text="AI 模型加载完成",
             frac=1.0, done=1, total=1)
        state.engines[name] = eng
        return {"name": name, "engine_env": _engine_env_text()}
    if cmd == "encode":
        from .ai_assist import ImageEmbedding

        _sync_params(state, req)
        eng = _engine_of(state, str(req.get("name") or ""))
        emb = eng.encode_image(_to_rgb(_decode_png(str(req.get("image_png") or ""))))
        if not isinstance(emb, ImageEmbedding):
            raise RuntimeError("编码返回了非契约嵌入")
        state.seq += 1
        params_snapshot = dict(state.params or {})
        state.embs[state.seq] = (str(req.get("name") or ""), emb, params_snapshot)
        state.embs.move_to_end(state.seq)
        while len(state.embs) > _EMB_KEEP:
            state.embs.popitem(last=False)
        return {"seq": state.seq, "name": str(req.get("name") or ""),
                "gen": state.gen}
    if cmd == "decode":
        entry = state.embs.get(int(req.get("seq") or 0))
        if entry is None:
            raise RuntimeError("编码缓存已回收（请切换一次图片重新编码）")
        want_gen = str(req.get("gen") or "")
        if want_gen and want_gen != state.gen:
            raise RuntimeError(
                "引擎已重启（嵌入代次不符）——请切换一次图片重新编码后再试")
        name, emb, enc_params = entry
        # 解码沿用编码时的参数快照：编码后客户端改参数不得改变本次嵌入的解码口径
        if enc_params is not None and enc_params != state.params:
            from .ai_assist import set_params

            set_params(**enc_params)
            state.params = dict(enc_params)
        eng = _engine_of(state, name)
        ann = eng.decode(emb,
                         np.asarray(req.get("points") or [], dtype=float),
                         [int(v) for v in (req.get("labels") or [])],
                         multimask=bool(req.get("multimask", True)))
        return _annotation_payload(ann)
    if cmd == "encdec":
        _sync_params(state, req)
        eng = _engine_of(state, str(req.get("name") or ""))
        emb = eng.encode_image(
            _to_rgb(_decode_png(str(req.get("image_png") or ""))))
        ann = eng.decode(emb,
                         np.asarray(req.get("points") or [], dtype=float),
                         [int(v) for v in (req.get("labels") or [])],
                         multimask=bool(req.get("multimask", True)))
        return _annotation_payload(ann)
    raise RuntimeError(f"未知请求：{cmd}")


def _annotation_payload(ann) -> dict:
    """Annotation → JSON 行载荷（掩码 PNG base64 + 外接框 + 分数）。"""
    if ann is None:
        return {"annotations": []}
    mask = np.ascontiguousarray(np.asarray(ann.mask, dtype=np.uint8) * 255)
    ok, buf = cv2.imencode(".png", mask)
    if not ok:
        raise RuntimeError("掩码 PNG 编码失败")
    bb = ann.bounding_box
    return {"annotations": [{
        "mask_png": base64.b64encode(buf.tobytes()).decode("ascii"),
        "bbox": ([float(bb.ymin), float(bb.xmin), float(bb.ymax),
                  float(bb.xmax)] if bb is not None else None),
        "score": float(getattr(ann, "score", 0.0) or 0.0),
    }]}


def _engine_env_text() -> str:
    try:
        from ..jobs.workers._common import engine_env_text

        return engine_env_text()
    except Exception:  # noqa: BLE001
        return ""


def _preload() -> None:
    """引擎重型导入先于控制行读线程启动（锁序倒挂死锁纪律）。"""
    import torch  # noqa: F401
    import ultralytics  # noqa: F401

    from . import ai_assist  # noqa: F401


def _serve(selftest: bool) -> int:
    state = _State()
    requests: queue.Queue = queue.Queue()

    def _on_line(obj: dict) -> None:
        if obj.get("cmd") == "stop":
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
            log.exception("SAM 请求失败 cmd=%s: %s", cmd, e)
            emit(event="result", id=req.get("id"), ok=False,
                 error={"type": type(e).__name__, "message": str(e)})
            continue
        emit(event="result", id=req.get("id"), ok=True, data=data)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="xccv.annotation.sam_worker")
    ap.add_argument("--selftest", action="store_true",
                    help="控制链路自检：hello → ping → stop 退出（不加载 torch）")
    args = ap.parse_args(argv)
    emit(event="hello", protocol_version=1, task_kind="sam", pid=os.getpid())
    return _serve(selftest=args.selftest)


if __name__ == "__main__":
    sys.exit(main())
