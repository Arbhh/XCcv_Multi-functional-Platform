"""SAM 标注会话客户端（引擎子进程承载推理）。

- SamSession：jobs 托管 sam_worker 的请求-响应客户端（懒启动，空闲零
  引擎子进程）；
- _RemoteSam：osam.types.Model 形状的远程引擎包装（canvas 直接消费，
  与进程内引擎同接口：.name / encode_image / decode）；
- annotation_from_payload / remote_encode_decode：掩码载荷还原与
  「编码+解码」合并入口（批量预标注/悬停预览）。

路由由 ai_assist._backend_mode() 决定：worker（壳层无 torch 的缺省）经
本模块；direct（torch 可导入的引擎进程/冻结态，或 XCCV_SAM_BACKEND=direct）
保持进程内引擎——延迟对照基准用。
"""

import base64
import logging
import threading

import cv2
import numpy as np

from ..sessions.infer import InferSession
from .ai_assist import _PARAMS, Annotation, BoundingBox, ImageEmbedding

log = logging.getLogger(__name__)


class SamSession(InferSession):
    """SAM 会话（独立并发闸 task_kind="sam"，与推理/训练互不挤占）。"""

    task_kind = "sam"
    worker_module = "xccv.annotation.sam_worker"

    def __init__(self):
        super().__init__(name="sam")


_SESSION = None
_SESSION_LOCK = threading.Lock()


def sam_session() -> SamSession:
    """进程级 SAM 会话单例（标注平台各入口共用一个引擎子进程）。"""
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            _SESSION = SamSession()
        return _SESSION


def shutdown_sam_session() -> None:
    """回收引擎子进程（标注平台窗口关闭时调用，释放显存/内存）。"""
    global _SESSION
    with _SESSION_LOCK:
        ses, _SESSION = _SESSION, None
    if ses is not None:
        try:
            ses.stop(graceful=True, grace_sec=3.0)
        except Exception:  # 收尾失败不影响退出
            log.debug("SAM 会话回收失败", exc_info=True)

def _png_b64(image) -> str:
    # Callers pass RGB(A) uint8; cv2 encodes BGR order, and the worker flips
    # the decoded BGR array back to RGB for the engine.
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        arr = arr[..., :3][..., ::-1]
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(arr))
    if not ok:
        raise RuntimeError("SAM 请求图像 PNG 编码失败")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def annotation_from_payload(data: dict) -> Annotation | None:
    """worker 掩码载荷 → Annotation（PNG 还原 bool，外接框/分数透传）。"""
    anns = data.get("annotations") or []
    if not anns:
        return None
    a = anns[0]
    buf = np.frombuffer(base64.b64decode(a["mask_png"]), dtype=np.uint8)
    mask = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise RuntimeError("SAM 掩码解码失败")
    if mask.ndim == 3:
        mask = mask[..., 0]
    bb = a.get("bbox")
    return Annotation(
        mask=mask > 127,
        bounding_box=(BoundingBox(ymin=float(bb[0]), xmin=float(bb[1]),
                                  ymax=float(bb[2]), xmax=float(bb[3]))
                      if bb is not None else None),
        score=float(a.get("score") or 0.0))


class _RemoteSam:
    """osam.types.Model 形状的远程引擎包装（canvas.initializeAiModel 直接消费）。"""

    def __init__(self, name: str, session: SamSession):
        self.name = name
        self._session = session

    def encode_image(self, image) -> ImageEmbedding:
        """编码一张图（RGB(A) uint8）；嵌入留在引擎子进程按序号缓存。"""
        data = self._session.call("encode", name=self.name,
                                  image_png=_png_b64(image),
                                  params=dict(_PARAMS), timeout=600.0)
        seq = int(data["seq"])
        # gen = worker 进程代次（重启后旧 seq 会与新缓存序号重合，decode
        # 携带不符即被拒绝）；旧 worker 无 gen 时退回客户端会话代次
        gen = str(data.get("gen") or self._session.gen)
        return ImageEmbedding(weights=self.name, key=str(seq).encode("ascii"),
                              meta={"seq": seq, "gen": gen})

    def decode(self, embedding: ImageEmbedding, points, labels,
               multimask: bool = True) -> Annotation | None:
        if points is None or len(points) == 0:   # ndarray 禁真值判断
            return None
        meta = getattr(embedding, "meta", None) or {}
        data = self._session.call(
            "decode", seq=int(meta.get("seq", -1)),
            gen=str(meta.get("gen", "")),
            points=[[float(p[0]), float(p[1])] for p in points],
            labels=[int(v) for v in labels], multimask=bool(multimask),
            params=dict(_PARAMS), timeout=600.0)
        return annotation_from_payload(data)

    def warmup(self) -> None:
        """load 请求已完成预热（CUDA 内核初始化挪出首次点击）。"""


def remote_load_model(name: str, notify=None) -> _RemoteSam:
    """建引擎 + 预热（进度经 notify(text, frac) 上报；调用线程阻塞至就绪）。"""
    cb = notify or (lambda text, frac=None: None)
    ses = sam_session()
    ses.call("load", name=name, params=dict(_PARAMS), timeout=900.0,
             on_progress=lambda d, t, text, frac: cb(text, frac))
    return _RemoteSam(name, ses)


def remote_encode_image(name: str, image) -> ImageEmbedding:
    return _RemoteSam(name, sam_session()).encode_image(image)


def remote_encode_decode(name: str, image_rgb, points, labels,
                         multimask: bool = True) -> Annotation | None:
    """一次编码+一次解码（decode_points/decode_best 的合并入口）。"""
    ses = sam_session()
    data = ses.call(
        "encdec", name=name, image_png=_png_b64(image_rgb),
        points=[[float(p[0]), float(p[1])] for p in points],
        labels=[int(v) for v in labels], multimask=bool(multimask),
        params=dict(_PARAMS), timeout=600.0)
    return annotation_from_payload(data)
