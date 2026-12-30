"""XC视觉多功能平台（XCcv Multi-functional Platform）—— 全量开源。"""

# 版本单源必须最先定义：本包 __init__ 经 app_paths 接线引擎层（engine 包
# 导入时的版本回退链 `from .. import __version__` 依赖它已就位）。
__version__ = "0.9.0"

import os as _os

# 解码炸弹前置护栏：OpenCV 默认 2^30 像素（约 3.2GB RGB）远超业务上限；
# 收紧到统一像素上限（env 可覆盖），与 xccv.engine.image_limits 同口径。
_os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS",
                       _os.environ.get("XCCV_MAX_IMAGE_PIXELS", "50000000"))

# 引擎层路径注入（依赖倒置）：app_paths 导入时向 engine.app_bridge 单向
# 注册应用根/权重目录工厂——任何引擎子进程（训练/剪枝/服务）都经本包
# __init__ 完成接线，无需各自 import 应用壳层。
from . import app_paths as _app_paths_wire  # noqa: F401
