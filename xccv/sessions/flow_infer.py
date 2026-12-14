"""流程 AI 算子远程模型客户端（壳层去 torch 后的模型会话）。

流程画布/工作台/流程页的 AI 算子（model_detection 等）在无 torch 的
壳层进程里经 app_bridge 注入工厂取得本模块的远程模型包装：模型加载与
推理都发给引擎 venv 的 infer_worker（jobs 托管、协议 v1 predict_raw），
预测结果按原始数组还原为 Prediction（掩码 packbits 还原 bool）。

路由策略由应用层工厂决定：torch 可导入（引擎进程/自带 torch 的冻结态）
时工厂返回 None，ai_bridge 保持进程内 load_model 唯一入口。
"""

import base64
import threading

import cv2
import numpy as np

from ..engine.dataset.base import TaskType
from ..engine.models.prediction import Prediction
from .infer import InferSession, SessionError


class FlowInferSession(InferSession):
    """流程 AI 算子的模型会话（复用 infer_worker，独立并发闸 task_kind）。"""

    task_kind = "flowinfer"
    worker_module = "xccv.jobs.workers.infer_worker"

    def __init__(self):
        super().__init__(name="flowinfer")


_SESSION = None
_SESSION_LOCK = threading.Lock()


def flow_infer_session() -> FlowInferSession:
    """进程级会话单例：流程画布/工作台/批量线程共用一个模型 worker。"""
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            _SESSION = FlowInferSession()
        return _SESSION


def _png_b64(image) -> str:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("远程预测请求的图像 PNG 编码失败")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _unpack_masks(items) -> list | None:
    if not items:
        return None
    masks = []
    for it in items:
        raw = np.unpackbits(
            np.frombuffer(base64.b64decode(it["b64"]), dtype=np.uint8),
            bitorder="big")
        h, w = int(it["h"]), int(it["w"])
        masks.append(raw[: h * w].reshape(h, w).astype(bool))
    return masks


def _same_path(a: str, b: str) -> bool:
    """权重路径等同判定（分隔符/大小写归一；worker 回传的是 Path 归一后的串）。

    归一不依赖平台语义：os.path.normcase 只在 Windows 生效，Linux/CI 上
    原样返回会让分隔符差异被误判为换模型——这里显式统一分隔符与小写，
    Windows 与非 Windows 行为一致。
    """
    import os

    try:
        na = os.path.normpath(str(a)).replace("\\", "/").lower()
        nb = os.path.normpath(str(b)).replace("\\", "/").lower()
        return na == nb
    except (TypeError, ValueError):
        return str(a) == str(b)


class RemoteFlowModel:
    """进程内模型接口的远程替身（ai_bridge 按鸭子类型消费）。

    属性面与 engine 模型一致：task（TaskType）/classes/score_semantics/
    predict(image_bgr, conf, iou) -> Prediction。worker 重建（崩溃/停止）
    后按会话代数自动重新加载；「未加载模型」报错兜底重载一次。

    会话同一时刻只持有一个模型：同会话存在多个模型实例时，后加载者会
    顶掉先加载者——每次推理前核对 worker 内当前权重路径，不是自己的
    就先重载（否则静默用别的模型出结果）。
    """

    def __init__(self, path: str, device: str = "auto", session=None):
        self.path = str(path)
        self.device = str(device or "auto")
        # session 缺省为进程级共享会话；一次性用途（如一致性自检）传入
        # 独立会话，用完即停，不干扰共享会话里已加载的模型
        self.session = session or flow_infer_session()
        self.info: dict | None = None
        self._gen = -1
        self.classes: list = []
        self.task: TaskType | None = None
        self.score_semantics: dict = {}

    def _ensure_loaded(self) -> None:
        if (self._gen == self.session.gen and self.info is not None
                and _same_path(getattr(self.session, "loaded_path", ""),
                               self.path)):
            return
        self.info = self.session.call("load", path=self.path,
                                      device=self.device)
        self._gen = self.session.gen
        self.classes = list(self.info.get("classes") or [])
        task_v = str(self.info.get("task") or "")
        self.task = TaskType(task_v) if task_v in TaskType._value2member_map_ \
            else None
        self.score_semantics = dict(self.info.get("score_semantics") or {})

    def predict(self, image_bgr, conf: float = 0.25, iou: float = 0.45) -> Prediction:
        self._ensure_loaded()
        try:
            data = self.session.call(
                "predict_raw", image_png=_png_b64(image_bgr),
                conf=float(conf), iou=float(iou))
        except SessionError as e:
            if "未加载模型" in str(e):
                self._gen = -1        # 会话被重建过：重载后重试一次
                self._ensure_loaded()
                data = self.session.call(
                    "predict_raw", image_png=_png_b64(image_bgr),
                    conf=float(conf), iou=float(iou))
            else:
                raise
        return Prediction(
            labels=[int(v) for v in data.get("labels") or []],
            scores=[float(v) for v in data.get("scores") or []],
            boxes=[[float(v) for v in b] for b in data.get("boxes") or []],
            masks=_unpack_masks(data.get("masks")),
            probs=data.get("probs"),
            texts=(list(data.get("texts") or []) or None)
            if data.get("texts") is not None else None)
