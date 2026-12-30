"""训练任务装配（训练执行链与训练子进程共用）。

纯装配逻辑：数据集校验 → 迁移权重解析 → 模型装配 → TrainConfig 构造。
执行载体（调用方线程 / 训练子进程）共用同一装配路径，保证语义一致。
"""

import logging
import time
from pathlib import Path

from ..engine.dataset.base import TaskType
from ..engine.dataset.stats import collect_stats
from .project import PRUNED_DIR_NAME, Project

log = logging.getLogger(__name__)


def resolve_resume_model(project: Project):
    """解析迁移学习起始权重，返回其路径（无迁移时返回 None）。

    优先级：项目 transfer_file（界面"迁移学习"文件选择，支持 .pt/.engine）>
    旧版模型名前缀引用（"pruned:<文件名>" / "run:<记录目录>/<权重文件>"）。
    transfer_file 为用户显式选择的本地文件，不做目录包含性校验；
    仅 pruned: / run: 引用须为纯文件名/相对路径并落在项目模型储存路径内。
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

    stats = collect_stats(task, Path(project.dataset_dir))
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
        # 需求：异常检测与 OCR 模型的 classes 恒为内置占位，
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
    if project.p2_head:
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
        train_ratio=project.train_ratio,
        eval_interval=project.eval_interval,
        multiply_factor=project.multiply_factor,
        augment_ops=dict(project.augment_ops),
        augment_probs=dict(project.augment_probs),
        color_mode=project.color_mode,
        deterministic=project.deterministic,
        # 训练输入尺寸与增强 resize 统一（归一化）；未启用 resize 时走模型默认
        image_width=resize_w,
        image_height=resize_h,
        device=project.device,
        workers=project.workers,
        use_pretrained=project.use_pretrained,
        industrial_opt=project.industrial_opt,
        patience=project.patience,
        freeze_backbone=project.freeze_backbone,
        use_amp=project.use_amp,
        tf32=project.tf32,
        use_negatives=project.use_negatives,
        save_epoch_weights=project.save_epoch_weights,
        resume_from_pruned=resume_path is not None,
        # TrainConfig 瘦身：家族专属参数收进 model_params（主配置留
        # 通用项）；Project 字段保持顶层，project.json 格式不变=旧项目零
        # 迁移。k_shot/aug_count 为免训练范式自有参数（轮次式范式忽略）
        model_params={
            "k_shot": int(project.k_shot or 4),
            "aug_count": int(project.aug_count or 30),
            # R-CNN 家族
            "rpn_reduced": bool(project.rpn_reduced),
            "anchor_small": bool(project.anchor_small),
            "rcnn_optimizer": str(project.rcnn_optimizer),
            "rcnn_learning_rate": float(project.rcnn_learning_rate),
            "rcnn_weight_decay": float(project.rcnn_weight_decay),
            "train_input": int(project.train_input or 0),
            # Mask R-CNN / maskrcnn18
            "mask_head_light": bool(project.mask_head_light),
            "slim_head": bool(project.slim_head),
            # YOLO 家族（模型无 P2 能力时忽略）
            "p2_head": bool(project.p2_head and getattr(model, "p2", False)),
            # 切图训练 + 划分口径
            "tiling": bool(project.tiling),
            "tile_size": int(project.tile_size or 640),
            "group_split": bool(project.group_split),
        },
    )
    return model, cfg


def training_start_log(project: Project, run_dir) -> None:
    log.info("训练开始: 项目=%s 模型=%s 输出=%s", project.name,
             project.model_name, run_dir)


def training_done_log(project: Project, run_dir, t0: float) -> None:
    log.info("训练完成: 项目=%s 输出=%s 耗时=%.0fs", project.name,
             run_dir, time.time() - t0)
