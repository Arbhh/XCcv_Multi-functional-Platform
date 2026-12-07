"""预测结果契约（纯数据，零 torch）。

从 models.base 拆出的原因：流程画布的检出过滤算子、旧链适配层与远程
模型客户端需要在「无 torch 的壳层进程」里构造 Prediction——base.py
模块级导入 torch（训练基类），拆出后这些入口保持轻导入纪律。
base.py 再导出本符号，既有 `from .models.base import Prediction` 写法
不受影响。
"""

from dataclasses import dataclass, field


@dataclass
class Prediction:
    """单张图预测结果。

    分类任务填 labels/scores/probs；检测任务填 boxes/scores/labels；
    分割任务再填 masks（与 boxes 一一对应的布尔掩码）。
    OCR 任务（A2，V0.7）填 boxes/scores + texts（与 boxes 一一对应的
    识别文本；additive 契约，统一 JSON detections 同名透出）。
    """

    labels: list[int] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    boxes: list[list[float]] = field(default_factory=list)  # xyxy 像素坐标
    masks: list | None = None           # list[np.ndarray(H, W) bool]
    probs: list[float] | None = None    # 分类任务：全部类别概率
    texts: list[str] | None = None      # OCR 任务：逐框识别文本
