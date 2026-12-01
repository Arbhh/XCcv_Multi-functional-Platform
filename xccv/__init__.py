"""XCcv Multi-functional Platform —— 多功能深度学习视觉平台（全量开源）。"""

# VC++ 运行库预载必须先于任何 PyQt5 导入（wheel 自带旧版运行库占坑会导致
# 延迟 import torch 时 c10.dll 初始化失败）；幂等全兜底，非 Windows 跳过。
from .vc_runtime import preload as _vc_preload

_vc_preload()

__version__ = "0.8.5"
