"""OpenVINO 推理运行时：加载 .ovir 容器（OpenVINO 导出 IR）做产线推理。

- 容器：XCVE 元数据头 + zip(model.xml + model.bin)，与 .engine 同构的单文件
  自包含形态（见 model_export.py）；
- _OvFeatureEngine：OpenVINO 编译模型的特征段提供者，与 TrtEngine 的消费面
  同构（input_shape / input_names / infer(feed)），使 R-CNN 特征段加速适配类
  （TrtRcnnModel / TrtClassifierModel）可直接复用——predict 契约零改动；
- YOLO IR 由 ultralytics 原生 OpenVINO 后端加载（临时目录桥接），不走本模块；
- OpenVINO 为可选依赖：未安装时 OvUnavailableError（中文指引，平台按预期
  情况处理不弹堆栈）。
"""

import logging
import sys
import zipfile
from io import BytesIO

import numpy as np
import torch

from .dataset.base import TaskType
from .trt_runtime import TrtClassifierModel, TrtRcnnModel

log = logging.getLogger(__name__)


class OvUnavailableError(RuntimeError):
    """当前环境未安装 openvino 运行库，无法加载 .ovir 加速模型。

    平台侧按"已知预期情况"处理：只给中文指引文案+日志 INFO，不弹裸堆栈。
    """


_OV_UNAVAILABLE_MSG = (
    "该模型为 OpenVINO 加速模型（.ovir）：加载与推理需要 openvino 运行库"
    "（pip install openvino）。当前环境未安装，请先安装后重试，或改用未加速的"
    "模型文件（.pt）。")

# 导出口径（源是普通权重，不存在"改用 .pt"退路；补齐入口是安装器）
_OV_EXPORT_UNAVAILABLE_MSG = (
    "导出 OpenVINO 模型需要 openvino 运行库，当前环境未安装"
    "（pip install openvino，或重跑 install.bat 补齐引擎依赖组）。")


def with_current_env(message: str) -> str:
    """导出侧缺运行库指引附带当前解释器路径。

    导出子进程与界面进程分属不同环境（双 venv），运行库装进哪个环境
    以本行路径为准。
    """
    return f"{message}（当前环境：{sys.executable}）"


def openvino_available() -> bool:
    """openvino Python 运行库是否可用。"""
    try:
        import openvino  # noqa: F401

        return True
    except Exception as e:  # noqa: BLE001
        log.info("OpenVINO 不可用: %s", e)
        return False


def unpack_ovir_zip(blob: bytes) -> tuple[bytes, bytes, bytes]:
    """容器引擎段（zip）→ (model.xml, model.bin, metadata.yaml 字节)。

    metadata.yaml 为 YOLO 档随包成员（ultralytics 加载强依赖）；
    旧容器无该成员时返回空字节。"""
    with zipfile.ZipFile(BytesIO(blob)) as z:
        try:
            xml = z.read("model.xml")
            bin_ = z.read("model.bin")
        except KeyError as e:
            raise ValueError(
                "OpenVINO 容器缺少 model.xml/model.bin，文件疑似损坏，"
                "请重新导出模型") from e
        try:
            meta_yaml = z.read("metadata.yaml")
        except KeyError:
            meta_yaml = b""
        return xml, bin_, meta_yaml


class _OvFeatureEngine:
    """OpenVINO 编译模型封装：与 TrtEngine 消费面同构的推理提供者。

    infer(feed) 返回 {输出名: float32 numpy}；gpu=True 且本机有 CUDA 时
    返回 torch CUDA 张量（供 R-CNN torch 侧检测头直接消费）。
    """

    def __init__(self, xml_bytes: bytes, bin_bytes: bytes, device: str = "AUTO"):
        try:
            import openvino as ov
        except ModuleNotFoundError as e:
            raise OvUnavailableError(_OV_UNAVAILABLE_MSG) from e
        core = ov.Core()
        model = core.read_model(xml_bytes, bin_bytes)
        self._compiled = core.compile_model(model, device)
        self.input_names = [t.any_name for t in model.inputs]
        self.output_names = [t.any_name for t in model.outputs]
        # 动态维分级处理。注意 openvino 2026 对动态输入访问 `.shape`
        # 属性即抛 "to_shape was called on a dynamic shape"（属性 getter
        # 内部强制 to_shape）——必须走 `.partial_shape`（PartialShape 安
        # 全视图），逐维按 Dimension.is_static 提取：动态维记 -1，静态维
        # 才可 int()。空间维动态（-1）加载期拒绝——下游 infer 按固定帧
        # 组装 feed，动态空间维必然失配；batch 维动态（OpenVINO 档
        # dynamic_batch）合法，按 1 记录（推理 feed 恒为 batch=1，
        # OpenVINO 自动适配）。
        try:
            ps = model.inputs[0].partial_shape
        except AttributeError:
            ps = None
        if ps is not None:
            # 2026 版 Dimension 不可 int() 直转——静态维取 get_length()
            dims = [int(d.get_length()) if getattr(d, "is_static", True)
                    else -1 for d in ps]
        else:
            # 兼容分支：仅限无 partial_shape 属性的旧版 openvino（其静态输入
            # 场景）——旧版若遇动态输入仍会裸抛 to_shape（原症状）；
            # 当前依赖 2026.5.x 恒走上方 partial_shape 分支
            dims = [int(d) for d in model.inputs[0].shape]
        for i, d in enumerate(dims[1:], start=1):
            if d < 0:
                raise OvUnavailableError(
                    f"该 .ovir 模型使用动态输入尺寸（第 {i} 维 {d}），无法按"
                    "固定帧推理——请在导出时固定输入尺寸后重新生成（模型工具"
                    " → 模型加速）")
        if dims and dims[0] < 0:
            dims[0] = 1   # 动态 batch → 按 1 记录
        self.input_shape = tuple(dims)
        log.info("OpenVINO 模型就绪: device=%s, 输入 %s, 输出 %s",
                 device, self.input_shape, self.output_names)

    def infer(self, feed: dict, gpu: bool = False) -> dict:
        """执行一次同步推理。gpu=True 且本机有 CUDA 时返回 torch CUDA
        张量（供 R-CNN torch 侧检测头直接消费）；默认返回 float32 numpy。"""
        req = self._compiled.create_infer_request()
        ordered = [np.ascontiguousarray(feed[n], dtype=np.float32)
                   for n in self.input_names]
        result = req.infer(ordered)
        outs: dict = {}
        # CompiledModel 直接暴露 inputs/outputs（openvino 2026 起无 .model 属性）
        for i, t in enumerate(self._compiled.outputs):
            name = self.output_names[i]
            arr = np.asarray(result[t])
            if gpu and torch.cuda.is_available():
                outs[name] = torch.from_numpy(
                    np.ascontiguousarray(arr)).float().cuda()
            else:
                outs[name] = arr.astype(np.float32)
        return outs


class OvClassifierModel(TrtClassifierModel):
    """分类 OpenVINO 模型：对外接口与 ClassifierModel 一致
    （predict / classes / task）；预处理与 TRT 档完全复用。"""

    family = "ov-classifier"
    supported_tasks = (TaskType.CLASSIFICATION,)

    def load_engine(self, engine) -> None:
        """engine = (model.xml 字节, model.bin 字节)。"""
        if not isinstance(engine, tuple):
            raise RuntimeError("OpenVINO 分类模型需要 (xml, bin) 字节二元组")  # noqa: TRY004 - 平台预期错误口径
        self._engine = _OvFeatureEngine(engine[0], engine[1])
        log.info("分类 OpenVINO 模型就绪: 输入 %s, %d 类, 输出 %s",
                 self._engine.input_shape, self.num_classes,
                 self._engine.output_names)

    def fit(self, data, cfg, reporter) -> dict:  # pragma: no cover - 不可训练
        raise RuntimeError("OpenVINO 加速模型为只读推理产物，不支持训练")


class OvRcnnModel(TrtRcnnModel):
    """R-CNN（检测/分割）OpenVINO 模型：特征段由 OpenVINO 执行，
    RPN/RoI 头仍在 torch 侧消费（predict 契约与 TRT 档一致）。"""

    family = "ov-rcnn"

    def load_engine(self, engine, heads_ckpt: bytes | None = None) -> None:
        if not isinstance(engine, tuple):
            raise RuntimeError("OpenVINO R-CNN 模型需要 (xml, bin) 字节二元组")  # noqa: TRY004 - 平台预期错误口径
        self._engine = _OvFeatureEngine(engine[0], engine[1])
        log.info("R-CNN 特征段（OpenVINO）就绪: 输入 %s, 特征 %s, 任务=%s, %d 类",
                 self._engine.input_shape, self._engine.output_names,
                 self.task.value, self.num_classes)
        if heads_ckpt:
            self._load_heads(heads_ckpt)

    def fit(self, data, cfg, reporter) -> dict:  # pragma: no cover - 不可训练
        raise RuntimeError("OpenVINO 加速模型为只读推理产物，不支持训练")
