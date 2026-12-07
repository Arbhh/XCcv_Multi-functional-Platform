"""XCcv Multi-functional Platform —— 多功能深度学习视觉平台（全量开源）。"""

# VC++ 运行库预载必须先于任何 PyQt5 导入（wheel 自带旧版运行库占坑会导致
# 延迟 import torch 时 c10.dll 初始化失败）；幂等全兜底，非 Windows 跳过。
from .vc_runtime import preload as _vc_preload

_vc_preload()

# 引擎层路径注入（依赖倒置）：app_paths 导入时向 engine.app_bridge 单向
# 注册应用根/权重目录工厂——任何引擎子进程（训练/剪枝/服务）都经本包
# __init__ 完成接线，无需各自 import 应用壳层。
from . import app_paths as _app_paths_wire  # noqa: F401

__version__ = "0.8.7"
