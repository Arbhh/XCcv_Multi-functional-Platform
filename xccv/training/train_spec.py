"""训练任务装配（TrainThread 与训练子进程共用）。

从 trainer_thread.py 提炼的纯装配逻辑：数据集校验 → 迁移权重解析 → 模型
装配 → TrainConfig 构造。两个执行载体（进程内 QThread / 训练子进程）共用
同一装配路径，保证语义一致。
"""

import logging
import time
from pathlib import Path

from ..engine.dataset.base import TaskType
from .dataset_stats import collect_stats
from .project import PRUNED_DIR_NAME, Project

log = logging.getLogger(__name__)


def resolve_resume_model(project: Project):
    """解析迁移学习起始权重，返回其路径（无迁移时返回 None）。

    优先级：项目 transfer_file（界面"迁移学习"文件选择，支持 .pt/.engine）>
    旧版模型名前缀引用（"pruned:<文件名>" / "run:<记录目录>/<权重文件>"）。
    路径越界（../ 等）一律拒绝。
    """
    transfer = (getattr(project, "transfer_file", "") or "").strip()
    if transfer:
        path = Path(transfer)
        if not path.is_file():
            raise FileNotFoundError(f"迁移学习权重文件不存在：{path}")
        return path
    name = project.model_name or ""
    if name.startswith("pruned:"):
        fn = name.split(":", 1)[1]
        # 显式分隔符校验：pruned: 引用只允许"前缀+纯文件名"——
        # 文件名里再出现冒号（Windows 盘符语义）或路径分隔符一律拒绝，
        # 防止引用被构造成越界路径
        if not fn or ":" in fn or "/" in fn or "\\" in fn:
            raise ValueError(f"模型引用不合法：{name}（pruned: 后必须是纯文件名）")
        path = (Path(project.model_dir) / PRUNED_DIR_NAME / fn)
    elif name.startswith("run:"):
        rel = name.split(":", 1)[1]
        if "/" not in rel and "\\" not in rel:
            raise ValueError(f"模型引用不合法：{name}")
        path = Path(project.model_dir) / rel
    else:
        return None
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"模型权重文件不存在：{path}")
    # 安全校验：引用必须落在项目模型储存路径之内
    try:
        path.resolve().relative_to(Path(project.model_dir).resolve())
    except ValueError:
        raise ValueError(f"模型引用越出项目文件夹，已拒绝：{name}")
    return path


def prepare_training(project: Project, run_dir) -> tuple:
    """装配一次训练：返回 (model, cfg)。

    校验数据集（空集/无类别明确报错）、解析迁移权重并做类别一致性校验、
    按 P2 头能力开关装配模型、把项目参数映射为 TrainConfig。
    """
    task = project.task_type
    from ..engine.models import TrainConfig, create_model  # torch 延迟导入

    stats = collect_stats(task, project.dataset_dir)
    if stats.n_images == 0:
        raise ValueError("数据集中没有图片，请检查数据集路径")
    if not stats.classes:
        raise ValueError("数据集中未发现类别，请先完成标注或检查数据集路径")
    resume_path = resolve_resume_model(project)
    if resume_path is not None:
        # 项目自有权重（剪枝模型或训练记录产物）：直接作为起始模型
        from ..engine.models import load_model

        model = load_model(resume_path, device=project.device)
        model.resume_weights = True
        # A1/异常检测/OCR 模型的 classes 恒为内置占位，
        # 不做数据集类别一致性校验（记忆库/字符集与类别无关）
        if task not in (TaskType.ANOMALY, TaskType.OCR) and \
                list(model.classes or []) != list(stats.classes):
            raise ValueError(
                f"所选模型的类别（{model.classes or []}）与当前数据集"
                f"（{stats.classes}）不一致，无法直接继续训练；"
                "请在模型工具中重新生成剪枝模型，或检查数据集类别设置")
        log.info("从已有模型权重恢复训练: %s", resume_path)
    else:
        model = create_model(
            project.model_name, task, len(stats.classes),
            device=project.device, use_pretrained=project.use_pretrained,
        )
        if getattr(project, "p2_head", False):
            # P2 小目标检测头仅 YOLO 家族有效，其他家族无该能力即忽略
            enable_p2 = getattr(model, "enable_p2", None)
            if enable_p2 is not None:
                enable_p2()
                log.info("已启用 P2 小目标检测头: %s", project.model_name)
            else:
                log.info("P2 小目标检测头仅对 YOLO 家族生效，%s 忽略该选项",
                         project.model_name)
    resize = (project.augment_ops or {}).get("resize") or {}
    resize_w, resize_h = int(resize.get("width", 0) or 0), int(resize.get("height", 0) or 0)
    cfg = TrainConfig(
        task=task,
        dataset_dir=Path(project.dataset_dir),
        output_dir=Path(run_dir),
        model_name=project.model_name,
        epochs=project.epochs,
        batch_size=project.batch_size,
        learning_rate=project.learning_rate,
        weight_decay=project.weight_decay,
        val_ratio=project.val_ratio,
        train_ratio=getattr(project, "train_ratio", 0.0),
        eval_interval=project.eval_interval,
        multiply_factor=project.multiply_factor,
        augment_ops=dict(project.augment_ops),
        augment_probs=dict(getattr(project, "augment_probs", None) or {}),
        color_mode=getattr(project, "color_mode", "color"),
        deterministic=bool(getattr(project, "deterministic", False)),
        # 训练输入尺寸与增强 resize 统一（归一化）；未启用 resize 时走模型默认
        image_width=resize_w,
        image_height=resize_h,
        device=project.device,
        workers=project.workers,
        use_pretrained=project.use_pretrained,
        industrial_opt=project.industrial_opt,
        patience=project.patience,
        freeze_backbone=project.freeze_backbone,
        rpn_reduced=project.rpn_reduced,
        use_amp=project.use_amp,
        mask_head_light=project.mask_head_light,
        slim_head=getattr(project, "slim_head", False),
        anchor_small=getattr(project, "anchor_small", False),
        rcnn_optimizer=getattr(project, "rcnn_optimizer", "adamw"),
        rcnn_learning_rate=getattr(project, "rcnn_learning_rate", 0.0),
        rcnn_weight_decay=getattr(project, "rcnn_weight_decay", 0.05),
        tf32=project.tf32,
        train_input=getattr(project, "train_input", 0),
        tiling=bool(getattr(project, "tiling", False)),
        tile_size=int(getattr(project, "tile_size", 640) or 640),
        use_negatives=bool(getattr(project, "use_negatives", True)),
        group_split=bool(getattr(project, "group_split", False)),
        p2_head=bool(getattr(project, "p2_head", False)
                     and getattr(model, "p2", False)),
        save_epoch_weights=getattr(project, "save_epoch_weights", True),
        resume_from_pruned=resume_path is not None,
        # 免训练范式自有参数（k-shot/增强样本数；轮次式范式忽略）
        model_params={
            "k_shot": int(getattr(project, "k_shot", 4) or 4),
            "aug_count": int(getattr(project, "aug_count", 30) or 30),
        },
    )
    return model, cfg


def training_start_log(project: Project, run_dir) -> None:
    log.info("训练开始: 项目=%s 模型=%s 输出=%s", project.name,
             project.model_name, run_dir)


def training_done_log(project: Project, run_dir, t0: float) -> None:
    log.info("训练完成: 项目=%s 输出=%s 耗时=%.0fs", project.name,
             run_dir, time.time() - t0)
