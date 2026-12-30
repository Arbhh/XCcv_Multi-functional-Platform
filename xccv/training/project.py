"""训练项目管理：项目信息与配置的持久化。

每个项目对应 platform_data/projects/<项目名>/project.json。
"""

import re
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from ..app_paths import app_root
from ..engine.dataset.base import TaskType
from ..engine.io_utils import read_json, save_json

# 平台数据根目录：随运行根（安装态=安装根 / 开发态=仓库根）
PLATFORM_ROOT = app_root() / "platform_data"
PROJECTS_DIR = PLATFORM_ROOT / "projects"

# 项目自有的剪枝预训练模型目录（模型工具"训练前剪枝"的输出，训练平台可读取）
PRUNED_DIR_NAME = "pruned"

_NAME_PATTERN = re.compile(r'^[^\\/:*?"<>|]{1,64}$')


@dataclass
class Project:
    """一个训练项目的全部设置。"""

    name: str
    dataset_dir: str
    model_dir: str                 # 训练模型储存路径（各次训练输出到其子目录）
    task: str                      # TaskType.value
    model_name: str = ""
    augment_ops: dict = field(default_factory=dict)  # resize 宽高即训练输入尺寸（归一化）
    augment_probs: dict = field(default_factory=dict)  # 每算子启用概率；旧项目缺失按 0.5
    val_ratio: float = 0.2
    train_ratio: float = 0.8     # 训练集占比（与 val_ratio 之和可 >1：重叠抽样）
    multiply_factor: int = 1
    batch_size: int = 8
    epochs: int = 50
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    eval_interval: int = 1
    device: str = "auto"
    workers: int = 4              # 数据加载线程数
    use_pretrained: bool = True   # 是否使用预训练权重
    industrial_opt: bool = True   # 工业场景优化（注意力 + 改进损失）
    transfer_file: str = ""       # 迁移学习：指定起始权重文件（.pt/.engine；空=不迁移）
    patience: int = 10            # 早停耐心（0 关闭）
    # ---- 训练加速（默认关闭；GPU 工控机上按需开启）----
    freeze_backbone: bool = False  # 冻结预训练骨干（快速迁移模式）
    rpn_reduced: bool = False      # R-CNN 系列：削减 RPN 候选框（其他家族忽略）
    use_amp: bool = True           # AMP 混合精度（仅 GPU 生效，CPU 自动关闭）
    mask_head_light: bool = False  # Mask R-CNN：轻量掩码头（其他家族忽略）
    slim_head: bool = False        # slim 头（仅 maskrcnn18）：FPN64 轻量结构
    anchor_small: bool = False     # 小目标锚框自适应（R-CNN 家族，默认关）
    # R-CNN 优化器（默认 AdamW 1e-4，可回退 SGD）
    rcnn_optimizer: str = "adamw"
    rcnn_learning_rate: float = 0.0   # 0=自动
    rcnn_weight_decay: float = 0.05
    train_input: int = 0           # 两段式缩放（R-CNN 家族 opt-in，0=跟随画布）
    tiling: bool = False           # 切图训练（大图小目标；推理需配分块推理）
    tile_size: int = 640           # 切图训练 tile 边长
    group_split: bool = False      # 按原图分组划分（外部切图数据集防同图泄漏）
    use_negatives: bool = True     # 负样本：OK/良品 等文件夹内未标注图作背景训练（压误检）
    p2_head: bool = False          # P2 小目标检测头（YOLO 家族，默认关；其他家族忽略）
    color_mode: str = "color"      # 训练颜色模式 color/gray（灰度防颜色干扰）
    deterministic: bool = False    # 确定性训练 opt-in（同机同种子可复现；有性能损失）
    tf32: bool = True              # GPU 提速：TF32 + cuDNN 自动调优（仅 GPU 生效）
    save_epoch_weights: bool = True  # 逐轮保存权重到共用 epoch_weights 文件夹（覆盖式）
    # 免训练范式自有参数（仅 SubspaceAD 等声明 support_k_shot
    # 的模型消费；k-shot 上限 12，既定口径——避免脱离免训练范畴）
    k_shot: int = 4
    aug_count: int = 30
    created_at: str = ""

    @property
    def task_type(self) -> TaskType:
        return TaskType(self.task)

    @property
    def project_dir(self) -> Path:
        return PROJECTS_DIR / self.name

    def save(self) -> None:
        save_json(self.project_dir / "project.json", asdict(self))


def validate_name(name: str) -> str:
    """校验项目名；不合法时抛 ValueError（信息面向用户）。"""
    name = (name or "").strip()
    if not _NAME_PATTERN.match(name) or name in (".", "..") \
            or name.endswith((".", " ")):
        raise ValueError("项目名称不能为空，且不能包含 \\/:*?\"<>| 等字符（长度≤64）")
    return name


def _project_dir(name: str) -> Path:
    """项目目录（名字经校验且解析后必须落在 PROJECTS_DIR 内）。"""
    safe = validate_name(name)
    base = PROJECTS_DIR.resolve()
    target = (base / safe).resolve()
    if target.parent != base:
        raise ValueError("项目名称不合法")
    return PROJECTS_DIR / safe


def _project_touch_time(d: Path) -> float:
    """项目最近更新时间：project.json 与各次训练 metrics.json 的最新 mtime。"""
    t = 0.0
    try:
        t = (d / "project.json").stat().st_mtime
    except OSError:
        pass
    models = d / "models"
    try:
        if models.is_dir():
            for sub in models.iterdir():
                m = sub / "metrics.json"
                if m.is_file():
                    t = max(t, m.stat().st_mtime)
    except OSError:
        pass
    return t


def list_projects() -> list[str]:
    """项目名列表，按最近更新时间倒序（更新越近越靠前，要求）。"""
    if not PROJECTS_DIR.is_dir():
        return []
    dirs = [d for d in PROJECTS_DIR.iterdir()
            if d.is_dir() and (d / "project.json").is_file()]
    dirs.sort(key=lambda d: d.name)
    dirs.sort(key=_project_touch_time, reverse=True)
    return [d.name for d in dirs]


def load_project_file(path) -> Project:
    """从任意 project.json 路径装载项目（含旧版字段迁移）——训练子进程
    用它按父进程给定的确切路径装载（PROJECTS_DIR 可能被运行态重定向，
    项目名解析会走错目录）。

    损坏/空文件抛出带路径的可读 ValueError；旧版 image_size 非数值按未设置
    处理（不因旧脏字段阻断加载）。
    """
    src = Path(path)
    try:
        data = read_json(src)
    except Exception as e:
        raise ValueError(
            f"项目文件损坏或为空：{src}（{type(e).__name__}: {e}）") from e
    if not isinstance(data, dict):  # 非对象 JSON 按损坏文件口径统一 ValueError
        raise ValueError(f"项目文件格式非法（应为 JSON 对象）：{src}")  # noqa: TRY004
    fields = Project.__dataclass_fields__
    if "image_size" in data:  # 旧版迁移：方形输入尺寸 → 增强策略 resize（宽高一致）
        try:
            old = int(data.pop("image_size") or 0)
        except (TypeError, ValueError):
            old = 0
        if old > 0 and not data.get("augment_ops"):
            data["augment_ops"] = {"resize": {"width": old, "height": old}}
    if "train_ratio" not in data:  # 旧版迁移：只有验证集比例 → 训练集 = 1 - 验证集
        try:
            val = float(data.get("val_ratio", 0.2))
        except (TypeError, ValueError):
            val = 0.2
        data["train_ratio"] = round(1.0 - val, 4)
    # 兼容旧版本项目文件：缺失的新字段走 dataclass 默认值
    return Project(**{k: v for k, v in data.items() if k in fields})


def load_project(name: str) -> Project:
    return load_project_file(_project_dir(name) / "project.json")


def create_project(name: str, dataset_dir: str, model_dir: str, task: str) -> Project:
    """创建项目；数据集目录必须存在，项目名不允许重复。"""
    name = validate_name(name)
    if not Path(dataset_dir).is_dir():
        raise ValueError(f"数据集路径不存在：{dataset_dir}")
    if name in list_projects():
        raise ValueError(f"项目「{name}」已存在")
    project = Project(
        name=name,
        dataset_dir=str(Path(dataset_dir).resolve()),
        model_dir=str(Path(model_dir).resolve() if model_dir else PROJECTS_DIR / name / "models"),
        task=TaskType(task).value,
        # 图像增强的 resize 尺寸默认开启，同时作为训练输入尺寸（归一化）
        augment_ops={"resize": {"width": 640, "height": 640}},
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    project.save()
    return project


def save_project(project: Project, old_name: str | None = None) -> None:
    """保存项目修改；old_name 与当前名不同时视为重命名（迁移目录）。

    目标目录不存在时整体 rename；已存在（同名旧目录/残缺目录）时逐子项
    迁移合并（同名冲突保留目标侧），绝不嵌套出 <新>/<旧> 目录。迁移后
    project.json 内指向旧目录的 model_dir/dataset_dir 同步改写到新目录。
    """
    name = validate_name(project.name)
    old_dir = _project_dir(old_name) if old_name and old_name != name else None
    if old_dir is None and name not in list_projects() and old_name is None:
        raise ValueError(f"项目「{name}」不存在")
    new_dir = project.project_dir
    moved = False
    if old_dir is not None and old_dir.is_dir():
        if new_dir.exists():
            _merge_dir(old_dir, new_dir)
            # 合并到已有目录时旧 project.json 已由新位置接管；清除旧描述符与
            # 空目录，防止旧项目名作为僵尸条目残留在 list_projects() 中
            stale_meta = old_dir / "project.json"
            if stale_meta.is_file():
                try:
                    stale_meta.unlink()
                except OSError:
                    pass
            _prune_empty_dirs(old_dir)
        else:
            shutil.move(str(old_dir), str(new_dir))
        moved = True
    if moved and old_dir is not None:
        _rewrite_project_paths(project, old_dir, new_dir)
    project.save()


def _prune_empty_dirs(root: Path) -> None:
    """自底向上清理空目录（保留任何仍有冲突文件的子目录，不删用户数据）。"""
    try:
        for child in list(root.iterdir()):
            if child.is_dir():
                _prune_empty_dirs(child)
        root.rmdir()
    except OSError:
        pass


def _merge_dir(src: Path, dst: Path) -> None:
    """目录合并迁移：目标不存在的子项移入；同名子目录递归合并；同名文件
    保留目标侧；移动中途失败保留旧目录现场（重命名可重试不丢数据）。"""
    for child in src.iterdir():
        target = dst / child.name
        if child.is_dir():
            if target.is_dir():
                _merge_dir(child, target)
            elif not target.exists():
                shutil.move(str(child), str(target))
        elif not target.exists():
            try:
                shutil.move(str(child), str(target))
            except shutil.Error:
                pass   # 同名同名（目标侧刚生成）：保留目标侧


def _rewrite_project_paths(project: Project, old_dir: Path, new_dir: Path) -> None:
    """重命名迁移后：路径字段中指向旧项目目录的前缀改写到新目录。"""
    old_prefix = str(old_dir)
    new_prefix = str(new_dir)

    def _fix(v: str) -> str:
        if v and (v == old_prefix or v.startswith(old_prefix + "\\")
                  or v.startswith(old_prefix + "/")):
            return new_prefix + v[len(old_prefix):]
        return v

    project.model_dir = _fix(project.model_dir)
    project.dataset_dir = _fix(project.dataset_dir)
    project.transfer_file = _fix(project.transfer_file)


def delete_project(name: str) -> None:
    """删除项目目录；删除失败（文件占用/权限）不静默成功。"""
    path = _project_dir(name)
    if not path.exists():
        return
    try:
        shutil.rmtree(path)
    except OSError as e:
        raise RuntimeError(
            f"删除项目失败（文件可能被占用或无权限）：{path}（{e}）") from e


def list_pruned_models(project: Project) -> list[Path]:
    """列出项目文件夹下可用的剪枝预训练模型（.pt，按名称排序）。"""
    d = Path(project.model_dir) / PRUNED_DIR_NAME
    return sorted(d.glob("*.pt")) if d.is_dir() else []


