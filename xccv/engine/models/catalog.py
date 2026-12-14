"""模型目录（零 torch）：名称、任务、说明与训练形态元数据。

registry 在目录之上挂各模型的创建工厂；目录数据独立成模块，无 torch
的壳层进程（Web 承载壳/桥后端）可只读模型清单而不牵引模型链——与
prediction.py 同属包级 torch-free 模块。
"""

from __future__ import annotations

from ..dataset.base import TaskType

# name -> (支持的任务, 中文说明)
MODEL_CATALOG: dict[str, tuple] = {
    "resnet18": (TaskType.CLASSIFICATION, "ResNet18 分类"),
    "resnet50": (TaskType.CLASSIFICATION, "ResNet50 分类"),
    "mobilenet_v3_small": (TaskType.CLASSIFICATION, "MobileNetV3-Small 分类（轻量）"),
    "yolo11n": (TaskType.DETECTION, "YOLO11n 检测（轻量）"),
    "yolo11s": (TaskType.DETECTION, "YOLO11s 检测"),
    "yolo11n-seg": (TaskType.SEGMENTATION, "YOLO11n 分割（轻量）"),
    "yolo11s-seg": (TaskType.SEGMENTATION, "YOLO11s 分割"),
    "fasterrcnn": (TaskType.DETECTION, "Faster R-CNN 检测"),
    "maskrcnn": (TaskType.SEGMENTATION, "Mask R-CNN 实例分割"),
    "maskrcnn18": (TaskType.SEGMENTATION, "Mask R-CNN 实例分割（ResNet18 轻量）"),
    # 无监督异常检测（OK 图训练 + 热力图/连通域检出）
    "patchcore": (TaskType.ANOMALY, "PatchCore 异常检测（无监督，OK 图训练）"),
    # CIF 少样本异常检测（DINO 特征 + 模糊超图，RGB 分支）
    "cif": (TaskType.ANOMALY, "CIF 异常检测（少样本超图，DINO 特征）"),
    # SubspaceAD 少样本异常检测（DINOv2 PCA 子空间）
    "subspacead": (TaskType.ANOMALY, "SubspaceAD 异常检测（少样本 PCA 子空间）"),
    # OCR 字符识别（CRNN+CTC；rectangle 标注、label=文本内容）
    "crnn": (TaskType.OCR, "CRNN 字符识别（OCR，行文本）"),
}

# 模型元数据：train_mode 声明训练形态（UI 适配：free=免训练范式，隐藏轮次类
# 参数、阶段化进度、Loss 区口径切换）；support_k_shot=支持集张数参数
# （k-shot 可调 1~12）。未列出的模型按 "epoch" 处理。
MODEL_META: dict[str, dict] = {
    "patchcore": {"train_mode": "free"},
    "cif": {"train_mode": "free"},
    "subspacead": {"train_mode": "free", "support_k_shot": True},
}


def list_models(task: TaskType | str | None = None) -> list[dict]:
    """列出可选模型；task 给定时只列出支持该任务的。

    附带 MODEL_META 元数据（train_mode/support_k_shot），训练平台按此做
    免训练范式 UI 适配。"""
    if task is not None:
        task = TaskType(task)
    return [
        {"name": name, "task": info[0].value, "desc": info[1],
         "train_mode": str(MODEL_META.get(name, {}).get("train_mode")
                            or "epoch"),
         "support_k_shot": bool(MODEL_META.get(name, {}).get(
             "support_k_shot", False))}
        for name, info in MODEL_CATALOG.items()
        if task is None or info[0] is task
    ]
