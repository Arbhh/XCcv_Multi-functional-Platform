"""安全 ckpt 加载入口（weights_only=True + numpy 类型白名单）。

平台自有格式（xccv-* / xcve-heads-v2 / epoch 轮次存档）的内容面经实测均为
纯张量+标量容器（实测探针确认），
统一经本入口加载以杜绝 pickle 代码执行面。numpy 白名单为保险性注册：
真实产物实测无 numpy 嵌入，防训练侧未来产出 numpy 边缘值时回归。

两类对象会被本入口拒绝（属预期）：
- 旧格式剪枝产物（ckpt 内嵌整个 nn.Module）：请用模型工具重新剪枝生成
  新格式，或按 SECURITY.md 权重信任边界口径核实来源；
- ultralytics 上游原生 ckpt：由 YOLO 加载路径自行处理（不走本入口）。
"""

import logging
from typing import Any

import numpy as np
import torch
from torch.serialization import add_safe_globals

log = logging.getLogger(__name__)

_REGISTERED = False


def _register_safe_types() -> None:
    """numpy 数组/标量 pickle 机器注册（幂等）：weights_only 白名单保险。

    numpy 2.x 的 unpickle 全局在 numpy._core（scalar/_reconstruct）与
    numpy.dtypes（dtype 类型）——须连同 np.ndarray 一起放行。"""
    global _REGISTERED
    if _REGISTERED:
        return
    try:
        # ndarray/dtype 是类型、scalar/_reconstruct 是函数——add_safe_globals
        # 白名单两类混装，静态类型只能用 Any 承载
        entries: list[Any] = [np.ndarray, np.dtype]
        try:
            from numpy._core.multiarray import _reconstruct, scalar
        except ImportError:
            from numpy.core.multiarray import _reconstruct, scalar  # type: ignore[no-redef]
        entries += [scalar, _reconstruct]
        dtypes = getattr(np, "dtypes", None)
        if dtypes is not None:
            entries += [getattr(dtypes, name) for name in
                        ("BoolDType", "Int8DType", "Int16DType", "Int32DType",
                         "Int64DType", "UInt8DType", "UInt16DType",
                         "UInt32DType", "UInt64DType", "Float16DType",
                         "Float32DType", "Float64DType", "Complex64DType",
                         "Complex128DType")
                        if hasattr(dtypes, name)]
        add_safe_globals(entries)
    except Exception:
        log.debug("numpy 安全类型注册失败（无碍：真实产物实测无 numpy）",
                  exc_info=True)
    _REGISTERED = True


def load_ckpt(path, map_location: str = "cpu"):
    """以 weights_only=True 加载平台自有格式 ckpt。

    拒绝含任意代码执行面的对象（整网 pickle / Namespace 等）并给中文
    指引；格式不符等普通错误原样上抛由调用方处理。
    """
    _register_safe_types()
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as e:
        if "Weights only load failed" in str(e):
            raise ValueError(
                "权重文件包含不可信任的对象，已拒绝加载。常见原因：\n"
                "1) 旧格式剪枝产物（内含整网对象）——请在模型工具中重新剪枝，"
                "生成新格式后再使用；\n"
                "2) 来源不明的权重文件——请核实来源可信后再使用。") from e
        raise
