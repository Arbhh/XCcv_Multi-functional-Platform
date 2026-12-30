"""Public API of the XCcv algorithm engine.

Importing this package stays torch-free: model APIs are exposed lazily through
PEP 562 ``__getattr__`` so shell/bridge processes can import ``xccv.engine``
without loading PyTorch.
"""

from .offline import setup_offline_weights

setup_offline_weights()  # prefer bundled offline weights when present

from .dataset import AUGMENT_OPS, Sample, Shape
from .dataset.base import TaskType


def _package_version() -> str:
    try:
        from .. import __version__ as _app_version

        return str(_app_version)
    except Exception:  # noqa: BLE001 - namespace fallback
        return "0.0.0"


__version__ = _package_version()

# torch 延迟导入：models 子包经 registry→rcnn/yolo 牵引 torch，而引擎包
# 被全部平台窗口在模块级导入——包本身必须保持轻量，模型 API 走 PEP 562 惰性转发
#（from ..engine import load_model 与 xccv.engine.load_model 两种写法都照常工作）。
_LAZY_MODELS = ("Prediction", "TrainConfig", "TrainReporter",
                "create_model", "list_models", "load_model")

__all__ = [
    "AUGMENT_OPS",
    "Prediction",
    "Sample",
    "Shape",
    "TaskType",
    "TrainConfig",
    "TrainReporter",
    "create_model",
    "list_models",
    "load_model",
]


def __getattr__(name):
    if name in _LAZY_MODELS:
        from . import models as _models

        return getattr(_models, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_MODELS))

