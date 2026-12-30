"""把磁盘上的数据集扫描为内部标准格式。

- 检测/分割任务（labelme 结构）：图片与同名 .json 同目录，可选 classes.txt 声明类别。
- 分类任务（文件夹结构）：数据集目录下的子目录名即类别名。
"""

import logging
from pathlib import Path

from ..io_utils import read_json
from .base import IMAGE_EXTS, Sample, Shape, image_size
from .ignore import IGNORE_LABEL

log = logging.getLogger(__name__)

# labelme 中参与本平台任务的形状，其余（line/point 等）忽略
SUPPORTED_SHAPE_TYPES = {"rectangle", "polygon"}


def read_labelme_json(json_path: Path, dataset_dir: Path | None = None) -> Sample:
    """读取单个 labelme json。"""
    data = read_json(json_path)
    shapes = [
        Shape(
            label=str(s["label"]),
            shape_type=str(s["shape_type"]),
            points=[[float(x), float(y)] for x, y in s["points"]],
        )
        for s in data.get("shapes", [])
        if s.get("shape_type") in SUPPORTED_SHAPE_TYPES and s.get("label")
    ]
    image_path = _resolve_image(
        json_path, str(data.get("imagePath", "")), dataset_dir)
    width = int(data.get("imageWidth") or 0)
    height = int(data.get("imageHeight") or 0)
    if width <= 0 or height <= 0:
        width, height = image_size(image_path)
    return Sample(image_path=image_path, width=width, height=height, shapes=shapes)


def _resolve_image(json_path: Path, image_path_field: str,
                   dataset_dir: Path | None = None) -> Path:
    """labelme 的 imagePath 通常是同目录文件名；缺失时按同名图片猜测。

    imagePath 须为数据集根目录（未给出时为 json 同目录）内的图片文件——
    绝对路径 / ../ 越界指向数据集外时忽略该字段并告警，回退同名图片猜测。
    """
    json_path = Path(json_path)
    boundary = Path(dataset_dir) if dataset_dir is not None else json_path.parent
    root = boundary.resolve()
    if image_path_field:
        cand = Path(image_path_field)
        if not cand.is_absolute():
            p = json_path.parent / cand
            try:
                inside = p.resolve().is_relative_to(root)
            except (OSError, ValueError):
                inside = False
            if inside and p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                return p
            if p.exists():
                log.warning("labelme imagePath 越出数据集或非图片，已忽略: %s", image_path_field)
        else:
            log.warning("labelme imagePath 为绝对路径，已忽略: %s", image_path_field)
    for ext in (".jpg", ".png", ".jpeg", ".bmp", ".webp"):
        p = json_path.with_suffix(ext)
        if p.exists():
            return p
    raise FileNotFoundError(f"找不到 {json_path.name} 对应的图片文件")


def scan_labelme_dataset(dataset_dir: Path) -> tuple[list[Sample], list[str], bool]:
    """扫描检测/分割数据集（递归含子文件夹），返回 (样本列表, 类别列表, classes.txt是否已存在)。

    类别优先读数据集根目录的 classes.txt（每行一个类名）；文件不存在时由全部标注汇总。
    单个坏标注（损坏 JSON / 非成对坐标等）记日志跳过，不中断整个数据集扫描。
    """
    dataset_dir = Path(dataset_dir)
    samples: list[Sample] = []
    for img in sorted(dataset_dir.rglob("*")):
        if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = img.relative_to(dataset_dir)
        if any(part.startswith(".") for part in rel.parts[:-1]):
            continue  # 跳过隐藏目录
        json_path = img.with_suffix(".json")
        if json_path.exists():
            try:
                sample = read_labelme_json(json_path, dataset_dir)
            except Exception as e:  # noqa: BLE001  坏标注不拖垮整数据集
                log.warning("跳过无法读取的标注 %s: %s", json_path.name, e)
                continue
            sample.image_path = img  # 以实际图片文件为准
            samples.append(sample)

    classes_file = dataset_dir / "classes.txt"
    if classes_file.exists():
        classes = [
            line.strip()
            for line in classes_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and line.strip() != IGNORE_LABEL
        ]
        from_file = True
    else:
        # `__ignore__` 是忽略区域标记不是类别，永不进类别表
        classes = sorted({s.label for sample in samples for s in sample.shapes
                          if s.label != IGNORE_LABEL})
        from_file = False
    return samples, classes, from_file


# 负样本文件夹名（不区分大小写）：其中【未标注】的图片作纯背景样本参与训练。
# 只认显式命名的文件夹——缺陷目录里尚未标注的图可能含真实缺陷，当负样本
# 会教模型把缺陷当背景。
NEGATIVE_DIR_NAMES = frozenset({
    "ok", "good", "良品", "正常", "合格", "负样本", "背景",
    "negative", "negatives", "background", "bg",
})


def is_negative_dir_name(name: str) -> bool:
    return name.strip().lower() in NEGATIVE_DIR_NAMES


def scan_negative_images(dataset_dir: Path) -> list[Sample]:
    """负样本（OK 图）：负样本文件夹内无同名 .json 的图片 → 空标注样本。

    遍历规则与 scan_labelme_dataset 一致（递归、跳过隐藏目录）；文件夹在
    数据集内任一层级命名为 NEGATIVE_DIR_NAMES 之一即可。已有 json 的图
    （含 shapes 为空的「已审无缺陷」标注）始终由 scan_labelme_dataset 收录。
    """
    dataset_dir = Path(dataset_dir)
    samples: list[Sample] = []
    for img in sorted(dataset_dir.rglob("*")):
        if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
            continue
        dirs = img.relative_to(dataset_dir).parts[:-1]
        if any(part.startswith(".") for part in dirs):
            continue
        if not any(is_negative_dir_name(part) for part in dirs):
            continue
        if img.with_suffix(".json").exists():
            continue
        try:
            width, height = image_size(img)
        except Exception:
            logging.getLogger(__name__).debug(
                "skip unreadable dataset image: %s", img, exc_info=True)
            continue
        samples.append(Sample(image_path=img, width=width, height=height, shapes=[]))
    return samples


def scan_classification_dataset(dataset_dir: Path) -> tuple[list[Sample], list[str]]:
    """扫描分类数据集（含异常检测 OK/NG 目录式数据集），返回 (样本列表, 类别列表)。

    与 labelme 扫描同防线的两条容错（此前缺失）：
    - 隐藏目录（.ipynb_checkpoints 等）不作为类别、不入样本——此前一个
      隐藏目录就会变成幻影类别；
    - 单张损坏图片跳过并记日志，不再让整个数据集扫描崩溃。
    """
    dataset_dir = Path(dataset_dir)
    classes = sorted(d.name for d in dataset_dir.iterdir()
                     if d.is_dir() and not d.name.startswith("."))
    samples: list[Sample] = []
    for cls in classes:
        for img in sorted((dataset_dir / cls).iterdir()):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                w, h = image_size(img)
            except Exception:
                logging.getLogger(__name__).debug(
                    "skip unreadable dataset image: %s", img, exc_info=True)
                continue
            samples.append(Sample(image_path=img, width=w, height=h, label=cls))
    return samples, classes

