"""模型子包：统一接口的三大家族封装与注册表。

PEP 562 惰性出口：base/registry 模块级导入 torch，包级导入不得牵引——
壳层无 torch 时导入 torch-free 的 prediction 纯契约必须可行（拆分；
与 engine 包级惰性转发同一先例）。
"""

from .prediction import Prediction  # torch-free 纯数据契约，包级直出

_LAZY = {
    "BaseModel": ".base",
    "TrainConfig": ".base",
    "TrainReporter": ".base",
    "resolve_device": ".base",
    "create_model": ".registry",
    "list_models": ".registry",
    "load_model": ".registry",
}

__all__ = [
    "Prediction", "BaseModel", "TrainConfig", "TrainReporter",
    "resolve_device", "create_model", "list_models", "load_model",
]


def __getattr__(name):
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name], __package__),
                       name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
