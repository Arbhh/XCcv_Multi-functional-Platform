"""训练前预检：参数层面的「提示 / 警告」两档建议 + 智能推荐配置（纯逻辑）。

设计规则（To2.3）：尽量少弹窗——预检结果由训练窗口汇总为一个对话框，
且只有存在「警告」级条目时才弹窗，仅有「提示」时状态栏一句话放行；
必须提供折叠区查看「一键应用」修改了哪些参数。
阻止训练的硬规则只有 rotate90 守卫（To2.1 明确要求，见
training_window.rotate_guard_decision），本模块的所有条目都不阻止训练。
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from ..i18n import tr
from .data_health import LEVEL_INFO, LEVEL_WARN

# 各模型建议默认学习率：训练表单带入学习率的单一来源（Qt 面板与桥命令
# project.create 都从这里取，不在界面模块各留一份）
DEFAULT_LR = {
    "resnet18": 0.001, "resnet50": 0.001, "mobilenet_v3_small": 0.001,
    "yolo11n": 0.01, "yolo11s": 0.01,
    "yolo11n-seg": 0.01, "yolo11s-seg": 0.01,
    "fasterrcnn": 0.005, "maskrcnn": 0.005, "maskrcnn18": 0.005,
    "crnn": 0.001,
}
_RECOMMEND_LR = DEFAULT_LR   # 兼容旧名
_FAMILY_LR_FALLBACK = (
    ("yolo", 0.01), ("maskrcnn", 0.005), ("fasterrcnn", 0.005),
    ("resnet", 0.001), ("mobilenet", 0.001), ("crnn", 0.001),
)


def _suggest_lr(model_name: str) -> float | None:
    """建议学习率：精确表优先，未见模型按家族前缀回退（新增模型不静默漏告警）。"""
    name = str(model_name or "")
    if name in DEFAULT_LR:
        return DEFAULT_LR[name]
    for prefix, lr in _FAMILY_LR_FALLBACK:
        if name.startswith(prefix):
            return lr
    return None


_RCNN_MODELS = {"fasterrcnn", "maskrcnn", "maskrcnn18"}


def _is_free_model(model_name: str, task: str) -> bool:
    """Return True when the model uses the training-free paradigm (torch-free)."""
    if task == "anomaly":
        return True
    from ..engine.models.catalog import MODEL_META

    return str(MODEL_META.get(model_name or "", {}).get("train_mode") or "") == "free"


def cuda_available() -> bool:
    """引擎环境是否具备 CUDA（零 torch 判定，预检/智能推荐用）。

    壳层进程不装 torch，判定不得导入 torch：本机 nvidia-smi 可查（有
    NVIDIA 显卡驱动）且引擎 venv 的 torch 为 CUDA 构建（torch/version.py
    的 cuda 标记）即视为可用。构建标记读不到（引擎环境缺失/布局未知）时
    只看显卡——预检只提示不阻断，宁可少报一条「无 GPU」提示，也不误报。
    """
    from ..app_paths import engine_python
    from ..gpu_monitor import query_gpu

    if query_gpu(timeout=2.0) is None:
        return False
    return _torch_cuda_build(Path(engine_python())) is not False


def _torch_cuda_build(engine_py: Path) -> bool | None:
    """引擎 venv 内 torch 是否为 CUDA 构建；读不到构建标记返回 None。"""
    venv = Path(engine_py).parent.parent
    candidates = [venv / "Lib" / "site-packages" / "torch" / "version.py",
                  *venv.glob("lib*/site-packages/torch/version.py")]
    for version_py in candidates:
        try:
            text = version_py.read_text(encoding="utf-8")
        except OSError:
            continue
        cuda = re.search(r"^cuda\s*=\s*['\"]([^'\"]+)['\"]", text, re.MULTILINE)
        return cuda is not None
    return None


def scan_project_dataset(project) -> tuple:
    """按项目任务扫描数据集 → (samples, classes, scan)。

    scan 为 run_health_check 的 scan 入参（免二次扫描）；分类/无监督
    异常检测按 OK/NG 子目录扫描，其余按 labelme 标注扫描。
    """
    from ..engine.dataset.base import TaskType
    from ..engine.dataset.reader import (
        scan_classification_dataset,
        scan_labelme_dataset,
    )

    dataset = Path(project.dataset_dir)
    if TaskType(project.task) in (TaskType.CLASSIFICATION, TaskType.ANOMALY):
        samples, classes = scan_classification_dataset(dataset)
        return samples, classes, (samples, classes)
    samples, classes, _from_file = scan_labelme_dataset(dataset)
    return samples, classes, (samples, classes, False)


def project_health_issues(project, opt=None) -> tuple:
    """项目数据体检（报告模式：只提示/警告不阻止训练）+ 缩放后过小实例校验。

    返回 (HealthIssue 列表, 体检报告, samples)。桥命令 dataset.health 与
    Qt 预检线程共用同一实现。
    """
    from ..engine.dataset.base import TaskType
    from .data_health import LEVEL_WARN, HealthIssue, run_health_check
    from .dev_options import load_options
    from .scale_guard import scale_issue, scale_issue_text

    samples, _classes, scan = scan_project_dataset(project)
    task = TaskType(project.task)
    dataset = Path(project.dataset_dir)
    report = run_health_check(
        task, dataset, opt or load_options(),
        val_ratio=float(project.val_ratio), seed=42,
        train_ratio=float(project.train_ratio) or None, scan=scan)
    issues = list(report.issues)
    # 无监督异常检测：数据集须含 OK/良品命名目录（记忆库只收 OK 图）；
    # 缺失时引擎会静默回退"全部图当 OK 建库"（NG 混入误检升高）——体检期
    # 先行提示目录命名约定
    if task is TaskType.ANOMALY:
        from ..engine.dataset.reader import is_negative_dir_name

        if not any(is_negative_dir_name(c) for c in (_classes or [])):
            issues.append(HealthIssue(
                LEVEL_WARN, "anomaly_no_ok_dir",
                tr("数据集中未发现 OK/良品目录"),
                tr("异常检测只用 OK 目录（OK/良品/正常/合格…）中的图片建记忆库；"
                   "未发现此类目录时将回退用全部训练图建库，缺陷图混入会显著抬高"
                   "误检。"),
                tr("把正常样本放入 OK 目录、缺陷样本放入 NG 等目录后重新体检")))
    # 缩放后实例像素尺寸校验（YOLO=letterbox、R-CNN=stretch）
    if task in (TaskType.DETECTION, TaskType.SEGMENTATION):
        resize = (project.augment_ops or {}).get("resize") or {}
        w = int(resize.get("width", 0) or 0)
        h = int(resize.get("height", 0) or 0)
        if str(project.model_name or "").startswith("yolo"):
            mode = "letterbox"   # YOLO 忽略 resize 增强只取长边
            w = h = (max(w, h) or 640)
        else:
            mode = "stretch"
        stat = scale_issue(samples, mode, w, h)
        txt = scale_issue_text(stat) if stat else None
        if txt:
            issues.append(HealthIssue(
                LEVEL_WARN, "small_instance",
                "缩放后过小实例占比偏高", txt[0], txt[1]))
    return issues, report, samples


@dataclass
class Finding:
    """一条预检建议。field/value 给出"一键应用"的目标与值（可为空）。"""

    level: str
    code: str
    message: str
    field: str = ""        # 训练窗口控件键（patience / learning_rate / batch_size / device）
    value: object = None   # 一键应用值
    apply_text: str = ""   # 应用按钮文案；空 = 无一键应用

    @property
    def is_warning(self) -> bool:
        return self.level == LEVEL_WARN


@dataclass
class DatasetFacts:
    """预检/推荐用的轻量数据集事实（训练窗口从样本元信息汇总，不解码图片）。"""

    class_counts: dict = field(default_factory=dict)
    n_images: int = 0
    aspect_ratio: float = 1.0   # max(w/h) / min(w/h)；样本不足时为 1.0
    max_dim_p90: float = 0.0    # P90 图像最长边（大图判据；0=未知）


def dataset_facts(samples) -> DatasetFacts:
    """从扫描得到的样本元信息汇总 DatasetFacts（分类样本带 label，
    labelme 样本统计 shapes）。"""
    counts: dict = {}
    aspects: list = []
    for s in samples:
        if getattr(s, "width", 0) > 0 and getattr(s, "height", 0) > 0:
            aspects.append(s.width / s.height)
        labels = ([s.label] if getattr(s, "label", None)
                  else [sh.label for sh in (s.shapes or [])])
        for lb in labels:
            counts[lb] = counts.get(lb, 0) + 1
    ratio = (max(aspects) / min(aspects)) if aspects and min(aspects) > 0 else 1.0
    dims = sorted(max(int(getattr(s, "width", 0) or 0),
                      int(getattr(s, "height", 0) or 0))
                  for s in samples if getattr(s, "width", 0) > 0)
    p90 = float(dims[int(0.9 * (len(dims) - 1))]) if dims else 0.0
    return DatasetFacts(class_counts=counts, n_images=len(samples),
                        aspect_ratio=round(ratio, 3), max_dim_p90=p90)


def param_findings(project, facts: DatasetFacts | None = None,
                   cuda_available: bool = True) -> list:
    """参数合法性/合理性检查。返回 list[Finding]，全部为 提示/警告 两档。"""
    findings: list[Finding] = []
    name = str(project.model_name or "")
    task = str(getattr(project, "task", ""))
    is_free = _is_free_model(name, task)
    is_ocr = task == "ocr"
    epochs = int(project.epochs)

    # 免训练范式（无监督异常检测）：只做对其有意义的预检（设备/验证集/支持集），
    # 跳过所有轮次/早停/学习率/批量/切图/AMP/倍增检查
    if is_free:
        if float(getattr(project, "val_ratio", 0.0)) <= 0:
            findings.append(Finding(
                LEVEL_INFO, "val_zero", tr(
                    "验证集比例为 0：验证集复用训练集，指标曲线可能偏乐观。")))
        if not cuda_available and str(project.device) == "cuda":
            findings.append(Finding(
                LEVEL_WARN, "device_no_cuda", tr(
                    "训练设备指定为 GPU，但未检测到 NVIDIA GPU，训练将失败"
                    "或回退 CPU。"),
                field="device", value="auto", apply_text=tr("改回自动")))
        from ..engine.dataset.reader import is_negative_dir_name
        from ..engine.models.catalog import MODEL_META

        if facts is not None and MODEL_META.get(name, {}).get("support_k_shot"):
            ok_total = sum(v for k, v in facts.class_counts.items()
                           if is_negative_dir_name(k)) or facts.n_images
            k_shot = int(getattr(project, "k_shot", 4) or 4)
            if 0 < ok_total < k_shot:
                findings.append(Finding(
                    LEVEL_INFO, "k_shot_exceeds_ok", tr(
                        "支持集张数（{k}）大于可用 OK 样本数（{n}），训练时将按全部可用样本建库。").format(
                        k=k_shot, n=ok_total)))
        return findings

    # 大图判据：R-CNN 家族 + 大图占比高 + 未启用切图 → 提示（不阻止）
    if (facts is not None and facts.max_dim_p90 >= 2000
            and project.model_name in _RCNN_MODELS
            and not project.tiling):
        findings.append(Finding(
            LEVEL_INFO, "tiling", tr(
                "数据集大图占比高（P90 最长边 {n:.0f}px）：整图口径下小目标"
                "占比过小易漏检，可考虑启用「切图训练」（数据与验证分区），"
                "推理侧配合测试平台「4K 大图分块推理」或服务 tiled=true。").format(
                n=facts.max_dim_p90)))

    if project.patience and project.patience >= epochs > 1:
        findings.append(Finding(
            LEVEL_WARN, "patience",
            tr("早停耐心（{p} 轮）不小于训练轮次（{e} 轮），早停不会触发，"
               "等同关闭。").format(p=project.patience, e=epochs),
            field="patience", value=max(1, epochs // 3),
            apply_text=tr("设为 {n} 轮").format(n=max(1, epochs // 3))))

    if project.p2_head:
        if name.startswith("yolo"):
            findings.append(Finding(
                LEVEL_INFO, "p2_vram", tr(
                    "已启用 P2 小目标检测头：新增 stride 4 检测层，显存占用约为"
                    "普通模型的 2 倍以上（实测 1920 输入下 yolo11n-seg + P2 "
                    "batch4 约 13 GiB）——显存不足时优先减小批量或输入尺寸；"
                    "新增分支从零学，建议适当增加训练轮次。")))
        elif not is_ocr and task in ("detection", "segmentation"):
            findings.append(Finding(
                LEVEL_INFO, "p2_not_yolo", tr(
                    "P2 小目标检测头仅对 YOLO 家族生效，当前模型 {name} "
                    "不受影响。").format(name=name)))

    rec_lr = _suggest_lr(project.model_name)
    if rec_lr and epochs > 0:
        lr = float(project.learning_rate)
        if lr > 0 and (lr >= rec_lr * 10 or lr <= rec_lr / 10):
            findings.append(Finding(
                LEVEL_WARN, "learning_rate", tr(
                    "学习率 {lr:g} 与模型推荐值 {rec:g} 相差 10 倍以上"
                    "（迁移学习时可刻意调低；从零训练时易不收敛或发散）。").format(
                    lr=lr, rec=rec_lr),
                field="learning_rate", value=rec_lr,
                apply_text=tr("恢复推荐值 {v:g}").format(v=rec_lr)))

    if float(getattr(project, "val_ratio", 0.0)) <= 0:
        findings.append(Finding(
            LEVEL_INFO, "val_zero", tr(
                "验证集比例为 0：验证集复用训练集，指标曲线可能偏乐观。")))

    if task == "classification" and project.batch_size < 8:
        findings.append(Finding(
            LEVEL_INFO, "batch_small", tr(
                "批量大小 {n} 对分类任务偏小，建议 16~32。").format(
                n=project.batch_size),
            field="batch_size", value=16, apply_text=tr("设为 16")))
    if task in ("detection", "segmentation") and project.batch_size > 16:
        findings.append(Finding(
            LEVEL_INFO, "batch_large", tr(
                "批量大小 {n} 对检测/分割偏大，大分辨率下显存压力大"
                "（平台会自动降批量，但训练变慢）。").format(n=project.batch_size),
            field="batch_size", value=8, apply_text=tr("设为 8")))

    if 0 < epochs < 5:
        findings.append(Finding(
            LEVEL_INFO, "epochs_few", tr(
                "训练轮次仅 {n} 轮，模型可能欠拟合；小数据集建议 12~30 轮。").format(
                n=epochs)))

    resize_on = bool((getattr(project, "augment_ops", None) or {}).get("resize"))
    if not resize_on and facts is not None and facts.aspect_ratio > 1.5 \
            and task in ("detection", "segmentation"):
        findings.append(Finding(
            LEVEL_INFO, "resize_off", tr(
                "数据集图片长宽比差异较大（约 {r:g}×）且未启用「调整图像大小」："
                "各图保持原生比例进入训练，建议启用 resize 统一输入。").format(
                r=facts.aspect_ratio),
            field="resize", value=(640, 640), apply_text=tr("启用 640×640")))

    if not cuda_available:
        if str(project.device) == "cuda":
            findings.append(Finding(
                LEVEL_WARN, "device_no_cuda", tr(
                    "训练设备指定为 GPU，但未检测到 NVIDIA GPU，训练将失败"
                    "或回退 CPU。"),
                field="device", value="auto", apply_text=tr("改回自动")))
        if not is_ocr and getattr(project, "use_amp", True):
            findings.append(Finding(
                LEVEL_INFO, "amp_cpu", tr(
                    "当前无 GPU：AMP 混合精度会自动关闭（CPU 训练不受影响）。")))

    if not is_ocr and int(getattr(project, "multiply_factor", 1)) > 10:
        findings.append(Finding(
            LEVEL_INFO, "multiply_high", tr(
                "数据倍增倍数 {n} 较大：训练时间近似线性增加，小数据集建议 "
                "2~5 配合增强策略。").format(n=project.multiply_factor)))

    return findings


def recommend_settings(project, facts: DatasetFacts | None,
                       cuda_available: bool) -> list:
    """智能推荐配置（宁可不推荐也不能推荐错）。

    返回 [(参数键, 值, 理由), ...]；键与训练窗口控件映射，由界面层应用
    并以 toast（状态栏消息）展示理由。
    """
    recs: list[tuple[str, object, str]] = []
    task = str(getattr(project, "task", ""))
    name = str(getattr(project, "model_name", "") or "")
    # 免训练范式（无监督异常检测）：无骨干冻结/工业损失/增强概率/轮次概念
    if _is_free_model(name, task):
        return recs
    # OCR（CRNN）：无预训练骨干冻结、无工业优化模块、不消费通用增强算子
    if task == "ocr":
        return recs
    max_count = max((facts or DatasetFacts()).class_counts.values(), default=0)
    if 0 < max_count < 500:
        if not getattr(project, "freeze_backbone", False):
            recs.append(("freeze_backbone", True, tr(
                "最大类别样本仅 {n}（<500）：冻结骨干可降低过拟合"
                "并提速 40~60%").format(n=max_count)))
        if not getattr(project, "industrial_opt", True):
            recs.append(("industrial_opt", True, tr(
                "小样本工业场景建议开启工业优化（注意力 + 改进损失）")))
        recs.append(("augment_probs", 0.7, tr(
            "小样本场景建议把已启用增强算子的概率提高到 0.7 增加样本多样性")))
    # 轮次智能推荐——**保守口径**：只在小数据且当前轮次明显
    # 不足（<20）时升级到 60（早停耐心兜底）。不做"大档推荐"：预设
    # （如 quality=300 轮）是用户的显式选择，推荐不与之打架
    # （无条件 epochs 推荐会覆盖预设/污染保守断言）。
    if task in ("detection", "segmentation") and 0 < max_count < 300 \
            and 0 < int(getattr(project, "epochs", 0)) < 20:
        recs.append(("epochs", 60, tr(
            "最大类别样本 {n}（<300）且当前仅 {cur} 轮：建议 60 轮"
            "（小样本收敛慢，早停耐心兜底防过训）").format(
            n=max_count, cur=int(project.epochs))))
    if task in ("detection", "segmentation") \
            and project.model_name in _RCNN_MODELS \
            and not project.rpn_reduced:
        recs.append(("rpn_reduced", True, tr(
            "R-CNN 家族建议削减 RPN 候选框（工业单图目标少，"
            "几乎无精度损失且更快更省显存）")))
    if not cuda_available and getattr(project, "use_amp", True):
        recs.append(("use_amp", False, tr(
            "无 GPU：关闭 AMP 混合精度（CPU 下本不生效）")))
    return recs

