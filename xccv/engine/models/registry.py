"""模型注册表：平台可选模型的创建/加载入口。

模型清单（名称/任务/说明/训练形态元数据）的单一事实源在 catalog.py
（零 torch，壳层可直接读取）；本模块在目录之上挂各模型的创建工厂。
"""

import atexit
import functools
import logging
import os
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import torch

from ..dataset.base import TaskType
from .anomaly import AnomalyModel
from .base import BaseModel
from .catalog import MODEL_CATALOG, MODEL_META, list_models  # noqa: F401  目录单一事实源；本模块再导出
from .cif import CifModel
from .classifier import ClassifierModel
from .ocr import OcrModel
from .rcnn import RCNNModel
from .subspacead import SubspaceAdModel
from .yolo import YoloModel

log = logging.getLogger(__name__)

# 旧版加密容器魔数（历史版本曾把权重封为 .xva/.xcs）。本版本只支持明文
# 权重，加载到该魔数时给出明确指引而不是抛出晦涩的解析错误。
_LEGACY_MAGIC = b"XCVA"

ENGINE_SUFFIX = ".engine"  # TensorRT 导出引擎（明文，含元数据头）
OVIR_SUFFIX = ".ovir"  # OpenVINO 导出 IR 容器（明文，含元数据头）
ONNX_SUFFIX = ".onnx"  # ONNX Runtime CPU 后端模型（元数据/sidecar/插件清单）


def _unlink_quiet(path: str) -> None:
    """atexit 清理：进程结束时删除 .engine 桥接临时文件（缺删不报错）。"""
    try:
        os.unlink(path)
    except OSError:
        pass


def _rmtree_quiet(path: str) -> None:
    """atexit 清理：进程结束时删除 .ovir 桥接临时目录（缺删不报错）。"""
    import shutil

    shutil.rmtree(path, ignore_errors=True)


def _is_legacy_container(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(len(_LEGACY_MAGIC)) == _LEGACY_MAGIC
    except OSError:
        return False


def _looks_like_torch_pickle(path: Path) -> bool:
    """torch/ultralytics 权重容器识别（YOLO 回退路径的放行闸门）。

    PyTorch ≥1.6 权重为 zip 容器（含 data.pkl/model.pkl 记录）；旧版为
    pickle 流（0x80 协议魔数开头）。只有确为 torch pickle 容器的文件才
    允许走 weights_only=False 的 YOLO 重试，其余（损坏包/任意数据改名/
    其他格式）一律拒绝——被安全加载器拒绝的文件不得再进完整反序列化。
    """
    try:
        with zipfile.ZipFile(path) as zf:
            return any(n.endswith(".pkl") for n in zf.namelist())
    except zipfile.BadZipFile:
        pass
    except OSError:
        return False
    except Exception:  # noqa: BLE001 — 非常规容器按拒绝处理
        return False
    try:
        with open(path, "rb") as f:
            return f.read(1) == b"\x80"
    except OSError:
        return False


# name -> 创建函数(task, num_classes, device, pretrained)；任务与说明取自
# catalog.MODEL_CATALOG（目录缺名或工厂缺名都在导入期暴露）
_FACTORIES: dict = {
    "resnet18": lambda task, n, dev, pre: ClassifierModel("resnet18", n, dev, pre),
    "resnet50": lambda task, n, dev, pre: ClassifierModel("resnet50", n, dev, pre),
    "mobilenet_v3_small": lambda task, n, dev, pre: ClassifierModel("mobilenet_v3_small", n, dev, pre),
    "yolo11n": lambda task, n, dev, pre: YoloModel("yolo11n", task, n, dev, pre),
    "yolo11s": lambda task, n, dev, pre: YoloModel("yolo11s", task, n, dev, pre),
    "yolo11n-seg": lambda task, n, dev, pre: YoloModel("yolo11n", TaskType.SEGMENTATION, n, dev, pre),
    "yolo11s-seg": lambda task, n, dev, pre: YoloModel("yolo11s", TaskType.SEGMENTATION, n, dev, pre),
    "fasterrcnn": lambda task, n, dev, pre: RCNNModel("fasterrcnn", TaskType.DETECTION, n, dev, pre),
    "maskrcnn": lambda task, n, dev, pre: RCNNModel("maskrcnn", TaskType.SEGMENTATION, n, dev, pre),
    "maskrcnn18": lambda task, n, dev, pre: RCNNModel("maskrcnn18", TaskType.SEGMENTATION, n, dev, pre),
    # 无监督异常检测（OK 图训练 + 热力图/连通域检出）
    "patchcore": lambda task, n, dev, pre: AnomalyModel(n, dev, pre),
    # CIF 少样本异常检测（DINO 特征 + 模糊超图，RGB 分支）
    "cif": lambda task, n, dev, pre: CifModel(n, dev, pre),
    # SubspaceAD 少样本异常检测（DINOv2 PCA 子空间）
    "subspacead": lambda task, n, dev, pre: SubspaceAdModel(n, dev, pre),
    # OCR 字符识别（CRNN+CTC；rectangle 标注、label=文本内容）
    "crnn": lambda task, n, dev, pre: OcrModel(n, dev, pre),
}

# name -> (支持的任务, 中文说明, 创建函数(task, num_classes, device, pretrained))
MODEL_SPECS: dict[str, tuple] = {
    name: (*MODEL_CATALOG[name], factory) for name, factory in _FACTORIES.items()}


def create_model(name: str, task: TaskType | str, num_classes: int,
                 device: str = "auto", use_pretrained: bool = True) -> BaseModel:
    task = TaskType(task)
    if name not in MODEL_SPECS:
        raise ValueError(f"未知模型: {name}，可选: {', '.join(MODEL_SPECS)}")
    supported, _, factory = MODEL_SPECS[name]
    if task not in (supported,):
        raise ValueError(f"模型 {name} 不支持任务 {task.label}（仅支持 {supported.label}）")
    return factory(task, num_classes, device, use_pretrained)


def load_model(weights_path: Path | str, device: str = "auto") -> BaseModel:
    """按权重文件自动识别模型类型并加载（测试平台入口）。

    平台自有格式（xccv-classifier / xccv-rcnn / xccv-anomaly / xccv-cif /
    xccv-subspacead / xccv-ocr）按 ckpt format 直接重建；
    否则按 ultralytics YOLO 权重处理。
    .engine 为 TensorRT 导出引擎（加载需 GPU + TensorRT），按内嵌元数据路由。
    """
    path = Path(weights_path)
    if _is_legacy_container(path):
        raise ValueError(
            f"{path.name}：检测到旧版加密权重容器（.xva/.xcs）。"
            "当前版本只支持明文 .pt / .engine 权重，请重新训练或重新导出。")
    if path.suffix.lower() == ONNX_SUFFIX:
        from ..onnx_runtime import load_onnx_model

        return load_onnx_model(path, device=device)
    if path.suffix.lower() == ENGINE_SUFFIX and not torch.cuda.is_available():
        # TensorRT 引擎必须有 CUDA 设备；装了 tensorrt 但无 GPU 时
        # trt.Runtime 构造会以 pybind11 TypeError 失败，先验设备再加载。
        from ..trt_runtime import _TRT_UNAVAILABLE_MSG, TrtUnavailableError

        log.info("跳过 .engine 加载：当前环境无可用 CUDA 设备（%s）", path.name)
        raise TrtUnavailableError(_TRT_UNAVAILABLE_MSG)
    t0 = time.perf_counter()
    log.info("加载权重: %s (%.1f MB)", path, path.stat().st_size / 1e6)
    # 工厂/容器路由：同一变量按分支承接不同模型类，显式宽泛类型（零行为变化）
    m: Any
    model: Any
    _safe_load_error: Exception | None = None

    # TensorRT 导出引擎：元数据/检测头权重内嵌容器（XCVE 元数据头），按 kind
    # 路由；YOLO 引擎经临时文件由 ultralytics 原生加载；无元数据的引擎按
    # YOLO 处理
    if path.suffix.lower() == ENGINE_SUFFIX:
        from ..model_export import unpack_engine_blob
        from ..trt_runtime import (
            TrtComputeMismatchError,
            engine_compute_mismatch,
        )

        meta, engine_bytes, extra = unpack_engine_blob(path.read_bytes())
        if meta:  # 元数据含生成时算力：跨显卡不匹配加载前即拦
            pre = engine_compute_mismatch(meta)
            if pre:
                log.info("跳过 .engine 加载：生成显卡与本机算力不同（%s）", path.name)
                raise TrtComputeMismatchError(pre)
        if meta and meta.get("kind") == "classifier":
            from ..trt_runtime import TrtClassifierModel

            m = TrtClassifierModel(meta["classes"], meta.get("image_size", 160), device)
            m.color_mode = str(meta.get("color_mode") or "color")
            m.load_engine(engine_bytes)
            log.info("格式: TensorRT 分类引擎 (arch=%s, %d 类, 加载耗时 %.1fs)",
                     meta.get("arch"), len(meta["classes"]), time.perf_counter() - t0)
            return m
        if meta and meta.get("kind") == "rcnn":
            from ..trt_runtime import TrtRcnnModel

            m = TrtRcnnModel(meta, device)
            m.color_mode = str(meta.get("color_mode") or "color")
            m.load_engine(engine_bytes, heads_ckpt=extra or None)
            log.info("格式: TensorRT R-CNN 引擎 (arch=%s, 任务=%s, %d 类, 加载耗时 %.1fs)",
                     meta.get("arch"), meta.get("task"), len(meta["classes"]),
                     time.perf_counter() - t0)
            return m
        log.info("格式: TensorRT YOLO 引擎（ultralytics 原生加载）")
        # YOLO 需要真实文件路径：用剥离元数据后的引擎字节桥接。ultralytics
        # 在 predict 时才惰性读取引擎文件（AutoBackend 重新 open），临时文件
        # 必须保留到进程退出（加载后立即 unlink 会让推理找不到文件）
        fd, tmp = tempfile.mkstemp(suffix=".engine")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(engine_bytes)
            model = YoloModel("yolo11n", TaskType.DETECTION, 1, device,
                              use_pretrained=False)
            model.load_weights(Path(tmp))
            model.apply_engine_meta(meta)  # 容器头 task/classes/imgsz 回填
        except Exception as e:
            # 旧版引擎无算力记录：从 ultralytics 的 TRT 报错文本里识别
            # 跨显卡不匹配并转译
            from ..trt_runtime import compute_mismatch_from_text

            msg = compute_mismatch_from_text(str(e))
            os.unlink(tmp)  # 失败路径无后续推理，立即可删
            if msg:
                raise TrtComputeMismatchError(msg) from e
            raise
        atexit.register(functools.partial(_unlink_quiet, tmp))
        return model

    # OpenVINO 导出 IR 容器：按 kind 路由（与 .engine 分支同构）；
    # 加载只需 openvino 运行库，CPU 即可用（无 GPU 先验拦截）。
    if path.suffix.lower() == OVIR_SUFFIX:
        from ..model_export import unpack_engine_blob, yolo_ovir_metadata_fallback
        from ..ov_runtime import _OV_UNAVAILABLE_MSG, OvUnavailableError

        meta, blob, extra = unpack_engine_blob(path.read_bytes())
        if not meta or meta.get("backend") != "openvino":
            raise ValueError(
                f"{path.name}：.ovir 容器元数据缺失或非 OpenVINO 产物，"
                "文件可能损坏（请用「模型工具 → 模型加速」重新导出）")
        try:
            from ..ov_runtime import unpack_ovir_zip

            xml_bytes, bin_bytes, meta_yaml = unpack_ovir_zip(blob)
            payload = (xml_bytes, bin_bytes)
            if meta.get("kind") == "classifier":
                from ..ov_runtime import OvClassifierModel

                m = OvClassifierModel(meta["classes"],
                                      meta.get("image_size", 160), device)
                m.color_mode = str(meta.get("color_mode") or "color")
                m.load_engine(payload)
                log.info("格式: OpenVINO 分类模型 (arch=%s, %d 类, 加载耗时 %.1fs)",
                         meta.get("arch"), len(meta["classes"]),
                         time.perf_counter() - t0)
                return m
            if meta.get("kind") == "rcnn":
                from ..ov_runtime import OvRcnnModel

                m = OvRcnnModel(meta, device)
                m.color_mode = str(meta.get("color_mode") or "color")
                m.load_engine(payload, heads_ckpt=extra or None)
                log.info("格式: OpenVINO R-CNN 模型 (arch=%s, 任务=%s, %d 类,"
                         " 加载耗时 %.1fs)",
                         meta.get("arch"), meta.get("task"),
                         len(meta["classes"]), time.perf_counter() - t0)
                return m
            log.info("格式: OpenVINO YOLO 模型（ultralytics 原生加载）")
            # YOLO 需要目录形态（model.xml/bin）：解包到临时目录由
            # ultralytics OpenVINO 后端消费，保留到进程退出。
            # 目录名必须以 _openvino_model 结尾——ultralytics 仅按目录名
            # 含 _openvino_model 判定 OpenVINO 格式（AutoBackend）；
            # metadata.yaml 与 xml 同目录强依赖（batch/stride/names 必读，
            # 缺失抛 UnboundLocalError），容器未随包时按容器头合成
            tmpdir = tempfile.mkdtemp(suffix="_openvino_model")
            try:
                (Path(tmpdir) / "model.xml").write_bytes(xml_bytes)
                (Path(tmpdir) / "model.bin").write_bytes(bin_bytes)
                (Path(tmpdir) / "metadata.yaml").write_bytes(
                    meta_yaml or yolo_ovir_metadata_fallback(meta))
                model = YoloModel("yolo11n", TaskType.DETECTION, 1, device,
                                  use_pretrained=False)
                model.load_weights(Path(tmpdir))
                model.apply_engine_meta(meta)  # 容器头 task/classes/imgsz 回填
            except Exception:
                # 加载失败立即清理临时目录（长驻服务反复加载失败不再累积）
                _rmtree_quiet(tmpdir)
                raise
            atexit.register(functools.partial(_rmtree_quiet, tmpdir))
            return model
        except ModuleNotFoundError as e:
            if "openvino" not in str(e):
                raise
            raise OvUnavailableError(_OV_UNAVAILABLE_MSG) from e

    try:
        from ..ckpt_safe import load_ckpt

        ckpt = load_ckpt(path)
    except Exception as e:
        # 自有格式被拒（旧剪枝产物/来源不明）或非自有格式（ultralytics 上游
        # ckpt 含整网对象）。仅当文件确为 torch pickle 容器（ultralytics
        # 权重形态）才允许转 YOLO 重试——该路径 weights_only=False 完整
        # 反序列化，其余文件（损坏包/改名数据/未知格式）一律拒绝并给出
        # 安全指引，不得因任何加载异常就回落反序列化（旧缺陷）。
        if not _looks_like_torch_pickle(path):
            raise ValueError(
                f"权重文件无法加载（安全加载拒绝，且文件不是 torch 权重容器）：{path}\n"
                "平台仅支持平台训练产物（best.pt 等）与官方预训练权重；"
                "外部来源权重请先核实来源可信，或转换为受支持的格式。") from e
        log.warning("权重文件安全加载失败，按 ultralytics YOLO 权重重试", exc_info=True)
        ckpt = None
        _safe_load_error = e
    else:
        _safe_load_error = None
    if isinstance(ckpt, dict) and ckpt.get("format") == "xccv-classifier":
        log.info("格式: xccv-classifier (arch=%s, %s 类, 加载耗时 %.1fs)",
                 ckpt.get("arch"), len(ckpt.get("classes") or []), time.perf_counter() - t0)
        model = ClassifierModel("resnet18", 2, device, use_pretrained=False)  # 占位，load_weights 会重建
        model.load_weights(path)
        return model
    if isinstance(ckpt, dict) and ckpt.get("format") == "xccv-rcnn":
        log.info("格式: xccv-rcnn (arch=%s, task=%s, 加载耗时 %.1fs)",
                 ckpt.get("arch"), ckpt.get("task"), time.perf_counter() - t0)
        model = RCNNModel("fasterrcnn", TaskType.DETECTION, 1, device, use_pretrained=False)
        model.load_weights(path)
        return model
    if isinstance(ckpt, dict) and ckpt.get("format") == "xccv-anomaly":
        log.info("格式: xccv-anomaly (记忆库 %s patch, 加载耗时 %.1fs)",
                 getattr(ckpt.get("memory"), "shape", "?"), time.perf_counter() - t0)
        model = AnomalyModel(1, device, use_pretrained=False)
        model.load_weights(path)
        return model
    if isinstance(ckpt, dict) and ckpt.get("format") == "xccv-cif":
        log.info("格式: xccv-cif (记忆库 %s 节点, 加载耗时 %.1fs)",
                 getattr(ckpt.get("memory"), "shape", "?"), time.perf_counter() - t0)
        model = CifModel(1, device, use_pretrained=False)
        model.load_weights(path)
        return model
    if isinstance(ckpt, dict) and ckpt.get("format") == "xccv-subspacead":
        log.info("格式: xccv-subspacead (PCA 子空间 k=%s, 加载耗时 %.1fs)",
                 ckpt.get("params", {}).get("k_components", "?"),
                 time.perf_counter() - t0)
        model = SubspaceAdModel(1, device, use_pretrained=False)
        model.load_weights(path)
        return model
    if isinstance(ckpt, dict) and ckpt.get("format") == "xccv-ocr":
        log.info("格式: xccv-ocr (字符集 %d, 加载耗时 %.1fs)",
                 len(ckpt.get("charset") or []), time.perf_counter() - t0)
        model = OcrModel(1, device, use_pretrained=False)
        model.load_weights(path)
        return model
    log.info("格式: ultralytics YOLO (加载耗时 %.1fs)", time.perf_counter() - t0)
    model = YoloModel("yolo11n", TaskType.DETECTION, 1, device, use_pretrained=False)
    try:
        model.load_weights(path)
    except Exception as yolo_err:
        if _safe_load_error is not None:
            raise ValueError(
                f"权重文件无法加载（安全加载与 YOLO 加载均失败）：{path}\n"
                f"YOLO 加载错误：{yolo_err}\n"
                "若是旧格式剪枝产物（内含整网对象），请在模型工具中重新剪枝"
                "生成新格式；若是外部来源权重，请核实来源可信。") from yolo_err
        raise
    return model

