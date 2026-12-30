"""模型加速导出：把训练/剪枝产物编译为产线推理后端产物。

- TensorRT 档（.engine）：YOLO 走 ultralytics 原生 export(format="engine")；
  分类 / R-CNN：torch.onnx.export 到内存缓冲 → TensorRT 解析构建 → engine；
- OpenVINO 档（.ovir）：YOLO 走 ultralytics 原生 export(format="openvino")；
  分类 / R-CNN：内存 ONNX → OpenVINO 导入 → IR 序列化（CPU 可用，无需
  NVIDIA GPU）；
- 产物均为明文单文件自包含容器（XCVE 元数据头；.ovir 的引擎段为
  zip(model.xml + model.bin)），测试平台可直接加载预测；
- TensorRT 构建需要 NVIDIA GPU + TensorRT 运行库；OpenVINO 只需 openvino
  运行库。依赖缺失时抛出带指引的 RuntimeError，日志记录完整过程。
"""

import io
import json
import logging
import os
import shutil
import struct
import sys
import time
import zipfile
from pathlib import Path
from typing import cast

import torch

from .models.base import resolve_device
from .models.registry import load_model

log = logging.getLogger(__name__)

# 引擎容器 payload 格式：b"XCVE" + <I 元数据长> + <I 附加数据长> + JSON + 附加 + 引擎。
# 元数据：模型类型/类别/输入尺寸/生成环境等；附加数据：R-CNN 方案下为 torch 侧
# RPN/RoI 头权重。单文件自包含；旧版无头 payload 自动回退按 YOLO 引擎处理。
_META_MAGIC = b"XCVE"

ENGINE_SUFFIX = ".engine"
OVIR_SUFFIX = ".ovir"   # OpenVINO IR 容器（引擎段 = zip(model.xml + model.bin)）


def pack_engine_blob(meta: dict, engine: bytes, extra: bytes = b"") -> bytes:
    """把元数据 JSON、附加数据与引擎字节打包为单一 blob。"""
    meta_b = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    return (_META_MAGIC + struct.pack("<II", len(meta_b), len(extra))
            + meta_b + extra + engine)


# 容器尺寸护栏：魔数+长度头本身 12 字节；元数据/附加区各设合理上界
# （元数据是 JSON 声明，几百字节量级；附加数据留 4 MiB 余量），
# 超界视为坏容器而非"无头引擎"——防止长度字段被改写出天文数字切片
_BLOB_MIN = len(b"XCVE") + 8 + 2      # 至少要装得下 {…} 一字节元数据
_META_MAX = 1 * 1024 * 1024
_EXTRA_MAX = 4 * 1024 * 1024


def unpack_engine_blob(payload: bytes) -> tuple[dict | None, bytes, bytes]:
    """解析引擎 blob：返回 (元数据 or None, 引擎字节, 附加数据)。

    旧版（无 XCVE 魔数）payload 视为纯引擎字节；带魔数但结构不合法
    （过短/长度字段越界）抛 ValueError 给中文指引。
    """
    meta = None
    if not payload.startswith(_META_MAGIC):
        return None, payload, b""
    if len(payload) < _BLOB_MIN:
        raise ValueError(
            f"引擎容器过短（{len(payload)} 字节，不足 {_BLOB_MIN}）——文件"
            "疑似损坏或不完整，请重新导出引擎")
    n_meta, n_extra = struct.unpack_from("<II", payload, len(_META_MAGIC))
    if not (0 < n_meta <= _META_MAX):
        raise ValueError(
            f"引擎容器元数据长度异常（{n_meta} 字节，上界 {_META_MAX}）——"
            "文件疑似损坏，请重新导出引擎")
    if n_extra > _EXTRA_MAX:
        raise ValueError(
            f"引擎容器附加区长度异常（{n_extra} 字节，上界 {_EXTRA_MAX}）——"
            "文件疑似损坏，请重新导出引擎")
    off = len(_META_MAGIC) + 8
    if off + n_meta + n_extra > len(payload):
        raise ValueError(
            "引擎容器声明长度超出文件实际大小——文件疑似截断，"
            "请重新导出引擎")
    try:
        meta = json.loads(payload[off:off + n_meta].decode("utf-8"))
    except Exception:
        log.warning("引擎容器元数据解析失败（跳过元数据头按无头引擎处理）",
                    exc_info=True)
    if not isinstance(meta, dict) or "kind" not in meta:
        # 元数据损坏/缺字段时仍须跳过完整的 XCVE 头，否则引擎段会把
        # 12 字节头一起交给运行时导致误报"引擎损坏"
        return None, payload[off + n_meta + n_extra:], b""
    off += n_meta
    extra = payload[off:off + n_extra]
    return meta, payload[off + n_extra:], extra

_TRT_DLL_READY = False


def _ensure_trt_dll_search_path() -> None:
    """Put the TensorRT runtime library directory on the loader search path.

    Windows: TENSORRT_DIR -> <weights>/tensorrt -> <venv>/bin (nvinfer_10.dll).
    POSIX: TENSORRT_DIR -> <weights>/tensorrt -> <venv>/bin -> the tensorrt_libs
    package directory (libnvinfer.so, preloaded with ctypes). Only this
    process's search path is extended; nothing outside is modified.
    """
    global _TRT_DLL_READY
    if _TRT_DLL_READY:
        return
    candidates = []
    env_dir = os.environ.get("TENSORRT_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    try:
        from .offline import WEIGHTS_DIR

        candidates.append(Path(WEIGHTS_DIR) / "tensorrt")
    except Exception:  # noqa: BLE001  探测面：无 weights 目录等常态
        log.debug("TensorRT 候选目录探测失败")
    candidates.append(Path(sys.prefix) / "bin")
    is_windows = sys.platform.startswith("win")
    if is_windows:
        for d in candidates:
            if (d / "nvinfer_10.dll").is_file():
                os.environ["PATH"] = f"{d}{os.pathsep}{os.environ.get('PATH', '')}"
                try:
                    os.add_dll_directory(str(d))
                except Exception:  # noqa: BLE001  老 OS 不支持 add_dll_directory
                    log.debug("TensorRT 运行库目录注册失败")
                log.info("TensorRT 运行库目录: %s", d)
                break
    else:
        # TensorRT pip wheels ship libnvinfer.so inside the tensorrt_libs package.
        try:
            import importlib.util

            spec = importlib.util.find_spec("tensorrt_libs")
            if spec and spec.submodule_search_locations:
                candidates.extend(Path(p) for p in spec.submodule_search_locations)
        except Exception:  # noqa: BLE001  tensorrt_libs 未安装属常态
            log.debug("tensorrt_libs 探测失败")
        for d in candidates:
            if not d.is_dir():
                continue
            libs = sorted(d.glob("libnvinfer.so*"))
            if not libs:
                continue
            os.environ["LD_LIBRARY_PATH"] = (
                f"{d}{os.pathsep}{os.environ.get('LD_LIBRARY_PATH', '')}")
            # 运行期改 LD_LIBRARY_PATH 对当前进程 dlopen 无效，须显式预载；
            # 先 nvinfer 再 plugin / onnxparser（后者依赖前者符号）
            loaded_ok = False
            try:
                import ctypes

                for pattern in ("libnvinfer.so*", "libnvinfer_plugin.so*",
                                "libnvonnxparser.so*"):
                    for lib in sorted(d.glob(pattern))[:1]:
                        ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                        if pattern == "libnvinfer.so*":
                            loaded_ok = True
            except OSError:
                log.debug("TensorRT 运行库预加载失败: %s", libs[0])
                continue
            if not loaded_ok:
                continue
            log.info("TensorRT 运行库目录: %s", d)
            break
    _TRT_DLL_READY = True


def tensorrt_available() -> bool:
    """TensorRT Python 运行库是否可用。"""
    _ensure_trt_dll_search_path()
    try:
        import tensorrt  # noqa: F401

        return True
    except Exception as e:  # noqa: BLE001  可用性探测：库缺失属常态
        log.info("TensorRT 不可用: %s", e)
        return False


def _require_tensorrt():
    if not tensorrt_available():
        lib_hint = ("nvinfer_10.dll" if sys.platform.startswith("win")
                    else "libnvinfer.so")
        raise RuntimeError(
            "未检测到 TensorRT 运行库。请在当前环境安装与 CUDA 版本匹配的"
            " TensorRT（pip install tensorrt），或设置 TENSORRT_DIR 指向含"
            f" {lib_hint} 的目录（当前环境：{sys.executable}）")


def _resolve_gpu_device(device: str) -> str:
    """TensorRT 构建必须在 GPU 上进行：auto 解析为 cuda，否则报错。"""
    resolved = resolve_device(device)
    if resolved != "cuda":
        raise RuntimeError(
            "TensorRT 引擎构建需要 NVIDIA GPU（当前解析设备为 CPU）。"
            "请在带 GPU 的目标部署机上执行模型加速")
    return resolved


def _ovir_zip(xml_bytes: bytes, bin_bytes: bytes,
              meta_yaml_bytes: bytes = b"") -> bytes:
    """OpenVINO IR 两件套 → zip 容器字节（.ovir 的引擎段）。

    YOLO 档另附 ultralytics 导出的 metadata.yaml（加载侧强依赖）。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("model.xml", xml_bytes)
        z.writestr("model.bin", bin_bytes)
        if meta_yaml_bytes:
            z.writestr("metadata.yaml", meta_yaml_bytes)
    return buf.getvalue()


def yolo_ovir_metadata_fallback(meta: dict) -> bytes:
    """容器头元数据 → 最小 metadata.yaml 字节（容器未随包 metadata 时用）。

    ultralytics OpenVINO 分支强依赖 xml 同目录 metadata.yaml（batch/stride/
    names 必读，缺失抛 UnboundLocalError），旧容器按此补齐。"""
    task = {"detection": "detect", "segmentation": "segment",
            "classification": "classify"}.get(str(meta.get("task")),
                                              "detect")
    classes = meta.get("classes") or []
    imgsz = meta.get("imgsz") or [640, 640]
    lines = [f"task: {task}", "batch: 1", f"imgsz: {[int(v) for v in imgsz]}",
             "stride: 32", "names:",
             *(f"  {i}: {c!r}" for i, c in enumerate(classes))]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _write_ovir(blob: bytes, dst: Path, meta: dict, extra: bytes = b"") -> None:
    """IR 容器字节 → 明文 .ovir 落盘（XCVE 元数据头；R-CNN 附加段带头权重）。"""
    payload = pack_engine_blob(meta, blob, extra)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(payload)
    if not dst.is_file() or dst.stat().st_size <= 0:
        raise RuntimeError(f"OpenVINO 容器落盘校验失败（文件缺失或为空）: {dst}")


def export_ov_model(src, dst, imgsz: int | tuple[int, int] | None = None,
                    progress=None) -> dict:
    """把权重文件导出为 OpenVINO IR 容器（.ovir；CPU 可用，无需 NVIDIA GPU）。

    - YOLO 家族：ultralytics 原生 export(format="openvino")（官方优化路径）；
    - 分类 / R-CNN：内存 ONNX → OpenVINO 导入 → IR 序列化（FP32 精度）；
    - R-CNN 与 TensorRT 档同构：特征段（归一化+Backbone+FPN）进 IR，
      RPN/RoI 头权重打包在容器附加段、加载后由 torch 侧执行。

    返回 {"dst": 路径, "seconds": 耗时, "kind": yolo/torch}。
    progress: 可选回调 (frac, text)；frac<0 表示忙碌指示。
    """
    from .ov_runtime import (
        _OV_EXPORT_UNAVAILABLE_MSG,
        openvino_available,
        with_current_env,
    )

    if not openvino_available():
        raise RuntimeError(with_current_env(_OV_EXPORT_UNAVAILABLE_MSG))
    src, dst = Path(src), Path(dst)
    if dst.suffix != OVIR_SUFFIX:
        dst = dst.with_suffix(OVIR_SUFFIX)
    t0 = time.perf_counter()
    log.info("OpenVINO 导出开始: src=%s (%.1f MB) dst=%s",
             src, src.stat().st_size / 1e6, dst)

    _safe_progress(progress, 0.02, "读取并加载源权重…")
    model = load_model(src)  # 统一入口：自动识别格式（含日志）
    _safe_progress(progress, 0.10, "权重已加载，准备导出…")
    from .models.classifier import ClassifierModel
    from .models.rcnn import RCNNModel
    from .models.yolo import YoloModel

    if isinstance(model, YoloModel):
        kind = "yolo"
        _export_yolo_openvino(
            src, dst, imgsz,
            meta={"kind": "yolo", "task": model.task.value,
                  "classes": model.classes or []},
            progress=progress)
    elif isinstance(model, ClassifierModel):
        kind = "torch"
        size = model._input_size
        h, w = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
        log.info("分类模型 ONNX 导出（OpenVINO）: 输入 %dx%d, arch=%s", w, h, model.arch)
        _torch_to_ov(model.net.cpu().eval(), (1, 3, h, w), dst, batched=True,
                     meta={"kind": "classifier", "arch": model.arch,
                           "classes": model.classes, "image_size": size},
                     progress=progress)
    elif isinstance(model, RCNNModel):
        kind = "torch"
        log.info("R-CNN 特征提取段导出（OpenVINO）: arch=%s", model.arch)
        seg_net, seg_shape, out_names, seg_meta, heads_blob = \
            _rcnn_export_payload(model, _rcnn_structure_flags(src))
        _torch_to_ov(seg_net, seg_shape, dst, batched=True,
                     output_names=out_names, meta=seg_meta, extra=heads_blob,
                     progress=progress)
    else:
        raise RuntimeError(f"暂不支持该模型家族的 OpenVINO 导出: {type(model).__name__}")  # noqa: TRY004 - 平台预期错误口径

    seconds = time.perf_counter() - t0
    log.info("OpenVINO 导出完成: %s (%.1f MB, %.1fs)", dst,
             dst.stat().st_size / 1e6, seconds)
    return {"dst": str(dst), "seconds": round(seconds, 1), "kind": kind}


def _export_yolo_openvino(src: Path, dst: Path, imgsz, meta: dict | None = None,
                          progress=None):
    """YOLO：ultralytics 原生 openvino 导出 → .ovir 容器打包。

    ultralytics 在权重同目录产出 <stem>_openvino_model/ 目录，IR 按权重
    主干命名（<stem>.xml/<stem>.bin，另有 metadata.yaml）；打包前按目录
    实际产物取 IR 对，打包后清理该中间目录（落点在目录内时保留）。"""
    from ultralytics import YOLO

    _safe_progress(progress, -1, "YOLO OpenVINO 导出中（ultralytics，1~5 分钟）…")
    y = YOLO(str(src))
    imgsz = _resolve_yolo_imgsz(imgsz, y)
    out = y.export(format="openvino", imgsz=imgsz, verbose=False)
    odir = Path(out)
    _safe_progress(progress, 0.90, "导出完成，打包容器…")
    try:
        xmls = sorted(odir.glob("*.xml"))
        bins = sorted(odir.glob("*.bin"))
        if len(xmls) != 1 or len(bins) != 1:
            raise RuntimeError(
                f"OpenVINO 导出产物异常（应为恰好一对 .xml/.bin）: {odir}，"
                f"实测 xml {len(xmls)} 个、bin {len(bins)} 个，"
                "请重试导出或检查磁盘空间")
        meta_yaml = b""
        ymls = list(odir.glob("metadata.yaml"))
        if ymls:
            meta_yaml = ymls[0].read_bytes()
        meta = dict(meta or {})
        meta.setdefault("backend", "openvino")
        meta["imgsz"] = ([imgsz, imgsz] if isinstance(imgsz, int)
                         else [int(imgsz[0]), int(imgsz[1])])
        _write_ovir(_ovir_zip(xmls[0].read_bytes(), bins[0].read_bytes(),
                              meta_yaml), dst, meta)
    finally:
        if odir.resolve() != dst.resolve() and odir.is_dir():
            shutil.rmtree(odir, ignore_errors=True)
    if not dst.is_file():
        raise RuntimeError(f"OpenVINO 导出产物缺失（导出中断或被清理）: {dst}")


def _torch_to_ov(net: torch.nn.Module, input_shape: tuple, dst: Path,
                 batched: bool = True, meta: dict | None = None,
                 output_names: list[str] | None = None, extra: bytes = b"",
                 progress=None):
    """torch 模块 → 内存 ONNX → OpenVINO 导入 → IR 序列化 → .ovir 落盘。

    ONNX 中间产物全程在内存/临时目录中，不落盘到仓库。
    """
    import tempfile

    import openvino as ov

    _safe_progress(progress, 0.18, "导出 ONNX…")
    onnx_bytes = _torch_to_onnx_bytes(net, input_shape, batched=batched,
                                      output_names=output_names,
                                      dynamic_batch=True)   # IR 档支持变 batch
    _safe_progress(progress, 0.45, "OpenVINO 导入并转换 IR…")
    with tempfile.TemporaryDirectory() as td:
        onnx_path = Path(td) / "model.onnx"
        onnx_path.write_bytes(onnx_bytes)
        ov_model = ov.Core().read_model(str(onnx_path))
        xml_path = Path(td) / "model.xml"
        bin_path = Path(td) / "model.bin"
        try:
            ov.serialize(ov_model, str(xml_path), str(bin_path))
        except AttributeError:  # 旧版 API 在 runtime 子模块
            from openvino.runtime import serialize

            serialize(ov_model, str(xml_path), str(bin_path))
        _safe_progress(progress, 0.90, "导出完成，打包容器…")
        meta = dict(meta or {})
        meta.setdefault("backend", "openvino")
        _write_ovir(_ovir_zip(xml_path.read_bytes(), bin_path.read_bytes()),
                    dst, meta, extra=extra)


class _FpnFeatures(torch.nn.Module):
    """特征段 = 预处理归一化 + Backbone + FPN（纯卷积、静态 shape）。

    RPN/RoI 头含动态 NMS 与 RoiAlign（加速后端无对应原生层/插件），留在
    torch 侧直接消费特征段输出（显存零拷贝）。TensorRT 与 OpenVINO 两档共用。
    """

    def __init__(self, g):
        super().__init__()
        self.g = g

    def forward(self, x):
        images, _ = self.g.transform([x], None)
        return self.g.backbone(images.tensors)


# 随头权重封入容器的 R-CNN 结构开关（加载侧按同口径重建 RPN/RoI 头）
_RCNN_STRUCTURE_KEYS = ("industrial_opt", "mask_head_light", "slim_head",
                        "anchor_base")


def _rcnn_structure_flags(src) -> dict:
    """源权重里的 R-CNN 结构开关。

    模型对象加载后只保留 industrial / mask_head_light 两个属性；slim_head
    （FPN64 + 256 维 FC 头）与 anchor_base（小目标锚框）只存在于权重文件，
    不随容器携带时加载侧按默认头重建，必然 shape mismatch。读不到（非标准
    权重形态）返回空字典，按默认结构导出。
    """
    try:
        from .ckpt_safe import load_ckpt

        ckpt = load_ckpt(src)
    except Exception:  # noqa: BLE001  开关读取失败不阻断导出
        log.debug("R-CNN 结构开关读取失败（按默认结构导出）")
        return {}
    if not isinstance(ckpt, dict):
        return {}
    return {k: ckpt[k] for k in _RCNN_STRUCTURE_KEYS if k in ckpt}


def _rcnn_export_payload(model, structure: dict | None = None):
    """R-CNN 加速导出公共段（TensorRT / OpenVINO 共用）：
    返回 (特征段网络, 输入形状, 输出名, 容器元数据, 头权重 blob)。

    structure: 源权重的结构开关（_rcnn_structure_flags），随头权重封入容器。
    """
    min_size = int(model._min_size)
    max_size = int(min_size * 1333 / 800)
    net = model.net.cpu().eval()
    keys = list(net.backbone(torch.zeros(1, 3, min_size, max_size)).keys())
    # torch 侧检测头权重只打包 RPN + RoI 头键（结构开关一并携带）。
    # 骨干与 FPN 在特征段里已有一份，整网 state_dict 重复封入会让容器
    # 体积接近"特征段+整模型"之和，比源权重还大
    heads = {k: v for k, v in net.state_dict().items()
             if k.startswith(("rpn.", "roi_heads."))}
    flags = {"industrial_opt": model.industrial,
             "mask_head_light": getattr(model, "mask_head_light", False)}
    flags.update(structure or {})
    heads_buf = io.BytesIO()
    torch.save({"format": "xcve-heads-v2", "state_dict": heads, **flags},
               heads_buf)
    meta = {"kind": "rcnn", "arch": model.arch,
            "task": model.task.value, "classes": model.classes,
            "min_size": min_size, "max_size": max_size,
            "feat_keys": keys,
            # 灰度训练的模型随容器携带颜色模式，加载侧按同一预处理推理
            # （此前恒记 rgb，灰度模型加速后预处理不一致）
            "color_mode": str(getattr(model, "color_mode", "") or "color")}
    return (_FpnFeatures(net), (3, min_size, max_size),
            [f"feat_{k}" for k in keys], meta, heads_buf.getvalue())


def export_engine(src, dst, imgsz: int | tuple[int, int] | None = None,
                  device: str = "auto",
                  half: bool = True, progress=None) -> dict:
    """把权重文件导出为 TensorRT 引擎（.engine，按格式自动选择导出路径）。

    imgsz 支持 640 或 (高, 宽) 矩形（YOLO）；None 时 YOLO 回源权重训练尺寸
    （矩形训练的模型自动按矩形导出）。分类/R-CNN 按训练尺寸自动确定，
    不受此参数影响。实际导出形状会记录进引擎容器头 meta["imgsz"]，加载侧
    据此复原推理几何。
    half=True 构建 FP16 引擎（体积约减半、推理更快，检出分数可能有小数级
    漂移）；False 为 FP32 全精度（精度优先）。
    返回 {"dst": 引擎路径, "seconds": 耗时, "kind": yolo/torch}。

    progress: 可选回调 (frac: float, text: str)。frac∈[0,1] 为阶段进度；
    frac<0 表示该阶段拿不到真实百分比（TRT 构建期），界面切忙碌指示。
    """
    _require_tensorrt()
    gpu = _resolve_gpu_device(device)
    src, dst = Path(src), Path(dst)
    if dst.suffix != ENGINE_SUFFIX:
        dst = dst.with_suffix(ENGINE_SUFFIX)
    t0 = time.perf_counter()
    log.info("TensorRT 导出开始: src=%s (%.1f MB) dst=%s device=%s",
             src, src.stat().st_size / 1e6, dst, gpu)

    _safe_progress(progress, 0.02, "读取并加载源权重…")
    model = load_model(src)  # 统一入口：自动识别格式（含日志）
    _safe_progress(progress, 0.10, "权重已加载，准备导出…")
    from .models.classifier import ClassifierModel
    from .models.rcnn import RCNNModel
    from .models.yolo import YoloModel

    if isinstance(model, YoloModel):
        kind = "yolo"
        _export_yolo_engine(src, dst, imgsz, gpu, half=half,
                            meta={"kind": "yolo", "task": model.task.value,
                                  "classes": model.classes or []},
                            progress=progress)
    elif isinstance(model, ClassifierModel):
        kind = "torch"
        size = model._input_size
        h, w = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
        log.info("分类模型 ONNX 导出: 输入 %dx%d, arch=%s, %s",
                 w, h, model.arch, "FP16" if half else "FP32")
        _torch_to_engine(model.net.cpu().eval(), (1, 3, h, w), dst, half=half,
                         meta={"kind": "classifier", "arch": model.arch,
                               "classes": model.classes, "image_size": size,
                               "color_mode": str(getattr(model, "color_mode", "")
                                                 or "color")},
                         progress=progress)
    elif isinstance(model, RCNNModel):
        kind = "torch"
        min_size = int(model._min_size)
        max_size = int(min_size * 1333 / 800)
        log.info("R-CNN 特征提取段导出: 输入 %dx%d, arch=%s, %s",
                 max_size, min_size, model.arch, "FP16 半精度" if half else "FP32")
        seg_net, seg_shape, out_names, seg_meta, heads_blob = \
            _rcnn_export_payload(model, _rcnn_structure_flags(src))
        _torch_to_engine(seg_net, seg_shape, dst,
                         batched=True, half=half,
                         output_names=out_names, meta=seg_meta,
                         extra=heads_blob,
                         progress=progress)
    else:
        raise RuntimeError(f"暂不支持该模型家族的 TensorRT 导出: {type(model).__name__}")  # noqa: TRY004 - 平台预期错误口径

    seconds = time.perf_counter() - t0
    log.info("TensorRT 导出完成: %s (%.1f MB, %.1fs)", dst,
             dst.stat().st_size / 1e6, seconds)
    return {"dst": str(dst), "seconds": round(seconds, 1), "kind": kind}


def _write_engine(engine_bytes: bytes, dst: Path,
                  meta: dict | None = None, extra: bytes = b"") -> None:
    """引擎字节（可携带元数据头）→ 明文 .engine 落盘。

    meta 记录生成时显卡算力（cc_build）与 TensorRT 版本（trt_build）：加载侧
    据此在反序列化前预检跨显卡不匹配并给出指引。记录失败不阻塞导出
    （best-effort）。
    """
    if meta is not None:
        meta = dict(meta)
        try:
            from .trt_runtime import local_compute_capability

            cc = local_compute_capability()
            if cc:
                meta.setdefault("cc_build", [cc[0], cc[1]])
            # DLL 路径先布置再 import：裸 import 在 DLL 不在系统 PATH 的
            # 机器上会 FileNotFoundError，导致 trt_build 静默缺失
            _ensure_trt_dll_search_path()
            import tensorrt as _trt

            meta.setdefault("trt_build", str(_trt.__version__))
        except Exception:
            log.warning("TensorRT 元数据记录失败（trt_build 缺失）", exc_info=True)
        engine_bytes = pack_engine_blob(meta, engine_bytes, extra)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(engine_bytes)
    if not dst.is_file() or dst.stat().st_size <= 0:
        raise RuntimeError(f"引擎落盘校验失败（文件缺失或为空）: {dst}")


def _safe_progress(progress, frac: float, text: str) -> None:
    """进度回调安全包装：回调失败绝不阻塞导出主流程。"""
    if progress is not None:
        try:
            progress(frac, text)
        except Exception:  # noqa: BLE001
            log.debug("导出进度回调失败")


def _engine_input_hw(engine_bytes: bytes) -> list[int] | None:
    """读 TensorRT 引擎的真实输入 H/W（导出请求的 imgsz 可能被 stride 取整）。

    ultralytics 导出的 .engine 文件头部是 [4 字节元数据长度][JSON 元数据]，
    跳过该头后才是可反序列化的 plan。反序列化只读 shape，秒级完成；
    失败返回 None（best-effort，退回请求尺寸）。
    """
    try:
        import json as _json

        import tensorrt as trt

        blob = engine_bytes
        try:
            meta_len = int.from_bytes(blob[:4], byteorder="little")
            _json.loads(blob[4:4 + meta_len].decode("utf-8"))
            blob = blob[4 + meta_len:]  # 跳过 ultralytics 元数据头
        except Exception:  # noqa: BLE001  无头引擎：整段交给 runtime
            log.debug("无元数据头引擎（整段交运行时）")
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        eng = rt.deserialize_cuda_engine(blob)
        try:
            for i in range(eng.num_io_tensors):
                name = eng.get_tensor_name(i)
                if eng.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    shape = eng.get_tensor_shape(name)
                    if len(shape) == 4:
                        return [int(shape[2]), int(shape[3])]
        finally:
            del eng
    except Exception:  # noqa: BLE001
        return None
    return None


def _cleanup_export_sidecar(engine: Path, dst: Path) -> None:
    """清理 ultralytics 构建中间产物；落点与目标同路径时保留。

    ultralytics 把引擎写在权重同目录（同主干 .engine）——落点与 dst 相同
    时 unlink 会删掉刚写入的产物（导出自删缺陷）。
    """
    if engine.resolve() != dst.resolve():
        engine.unlink(missing_ok=True)


def _export_yolo_engine(src: Path, dst: Path, imgsz, device: str, half: bool = False,
                        meta: dict | None = None, progress=None):
    """YOLO：ultralytics 原生 engine 导出。

    imgsz 支持 640 或 (高, 宽) 矩形；None 时回源权重训练尺寸（矩形训练模型
    自动按矩形导出）。引擎真实输入形状写进 meta["imgsz"]。
    """
    from ultralytics import YOLO

    _safe_progress(progress, -1, "YOLO 引擎构建中（ultralytics，1~10 分钟）…")
    y = YOLO(str(src))
    imgsz = _resolve_yolo_imgsz(imgsz, y)
    out = y.export(format="engine", imgsz=imgsz, device=device,
                   simplify=True, half=half, verbose=False, workspace=4)
    engine = Path(out)
    _safe_progress(progress, 0.90, "构建完成，保存引擎…")
    try:
        if meta is not None:
            hw = _engine_input_hw(engine.read_bytes())
            if hw is None:  # 反序列化读不到形状：退回请求尺寸（已对齐 stride）
                hw = ([imgsz, imgsz] if isinstance(imgsz, int)
                      else [int(imgsz[0]), int(imgsz[1])])
            meta["imgsz"] = hw
        _write_engine(engine.read_bytes(), dst, meta=meta)
    finally:
        _cleanup_export_sidecar(engine, dst)
    if not dst.is_file():
        raise RuntimeError(f"TensorRT 导出产物缺失（导出中断或被清理）: {dst}")


def _resolve_yolo_imgsz(imgsz, y) -> "int | list[int]":
    """导出尺寸归一：显式参数优先；缺省回源权重训练尺寸（矩形保留）。"""
    if imgsz is not None:
        return imgsz
    v = (getattr(y, "overrides", None) or {}).get("imgsz")
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return [int(v[0]), int(v[1])]
    if isinstance(v, (int, float)) and int(v) >= 32:
        return int(v)
    return 640


def _torch_to_engine(net: torch.nn.Module, input_shape: tuple, dst: Path,
                     batched: bool = True, meta: dict | None = None,
                     output_names: list[str] | None = None, extra: bytes = b"",
                     half: bool = False, progress=None):
    """torch 模块 → 内存 ONNX → TensorRT 构建（ONNX 中间产物不落盘）。

    half=True 时引擎内部以 FP16 精度执行（I/O 保持 FP32），引擎体积约减半、
    推理在 RT 系显卡上更快；仅用于体积/耗时敏感的特征段加速。
    """
    _safe_progress(progress, 0.18, "导出 ONNX…")
    onnx_bytes = _torch_to_onnx_bytes(net, input_shape, batched=batched,
                                      output_names=output_names)
    _safe_progress(progress, 0.25, "开始构建 TensorRT 引擎…")
    _build_engine_from_onnx(onnx_bytes, dst, meta=meta, extra=extra, half=half,
                            progress=progress)


def _torch_to_onnx_bytes(net: torch.nn.Module, input_shape: tuple,
                         batched: bool = True,
                         output_names: list[str] | None = None,
                         dynamic_batch: bool = False) -> bytes:
    """torch 模块 → 内存 ONNX 字节（TensorRT 与 OpenVINO 两档共用）。

    工业优化 DCN 无 ONNX 算子：导出期间切换为等价的 GridSample 实现。
    dynamic_batch=True（OpenVINO 档）把 batch 维导出为动态——IR 可按请求
    batch 直推；TRT 档保持静态（构建期按固定 shape 建 profile，与运行时
    输入帧严格一致）。
    """
    dummy = torch.randn(*input_shape)
    args = (dummy,) if batched else ([dummy],)
    names = ["images", "boxes", "labels", "scores", "masks"] if not batched \
        else ["images", "outputs"]
    dyn = None
    if dynamic_batch and batched:
        dyn = {names[0]: {0: "batch"}}
        for out in (output_names or names[1:]):
            dyn[out] = {0: "batch"}
    from .models.modules import set_dcn_export_mode

    set_dcn_export_mode(True)
    buf = io.BytesIO()
    try:
        # torch.onnx.export 第三参类型 stub 只收 str/PathLike，BytesIO 为
        # 官方支持的 file-like 目标（运行时行为）——cast 适配 stub。
        # dynamo=False：torch 2.9 起默认改走新导出器（依赖 onnxscript，
        # 图语义与既有 TensorRT/OpenVINO 验证基线不同）——显式钉回
        # TorchScript 导出器，产线 IR 与历史版本行为一致。
        torch.onnx.export(
            net, args, cast("os.PathLike", buf), opset_version=17,
            input_names=names[:1],
            output_names=output_names or names[1:],
            dynamic_axes=dyn,
            do_constant_folding=True,
            dynamo=False,
        )
    finally:
        set_dcn_export_mode(False)
    log.info("ONNX 序列化完成（内存）: %.1f MB（dynamic_batch=%s）",
             buf.getbuffer().nbytes / 1e6, dynamic_batch)
    return buf.getvalue()


def _build_engine_from_onnx(onnx_bytes: bytes, dst: Path, meta: dict | None = None,
                            extra: bytes = b"", half: bool = False, progress=None):
    """TensorRT 从内存 ONNX 字节构建引擎 → 明文 .engine 落盘（含元数据头）。"""
    import tensorrt as trt

    trt_logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, trt_logger)
    _safe_progress(progress, 0.30, "解析 ONNX…")
    if not parser.parse(onnx_bytes):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        log.error("ONNX 解析失败: %s", "; ".join(errs[:8]))
        raise RuntimeError("TensorRT 解析 ONNX 失败：\n" + "\n".join(errs[:8]))
    log.info("TensorRT ONNX 解析成功，开始构建引擎（视模型规模约需 1~10 分钟）…")

    config = builder.create_builder_config()
    try:
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    except AttributeError:  # 老 TensorRT API 回退
        config.max_workspace_size = 4 << 30
    try:  # 禁用 TF32：TF32 卷积的数值偏差经深层传播会被放大，影响与
        # torch 权重推理的一致性（检出分数在阈值边缘会翻转）
        config.clear_flag(trt.BuilderFlag.TF32)
    except Exception:  # noqa: BLE001  老 TensorRT 无此标志，保持默认
        log.debug("TF32 标志清除失败（保持默认）")
    if half:
        # FP16 半精度：引擎内部卷积/矩阵乘以 FP16 执行（I/O 仍为 ONNX 的
        # FP32 dtype），权重体积约减半；不支持 FP16 的层自动回退 FP32
        config.set_flag(trt.BuilderFlag.FP16)
    _safe_progress(progress, -1,
                   "TensorRT 引擎构建中（1~10 分钟，取决于模型规模）…")
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT 引擎构建失败（详见日志输出）")
    _safe_progress(progress, 0.92, "构建完成，保存引擎…")
    _write_engine(bytes(engine), dst, meta=meta, extra=extra)

