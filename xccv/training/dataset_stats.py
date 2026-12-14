"""数据集统计：类别分布与图像尺寸分布，供训练平台可视化。

资产统计增强：补 目标覆盖（缺陷占比口径）与标注质量
（shape 总数/小目标占比/多边形顶点数直方图）——字段全部向后兼容追加，
既有消费方（train_spec 体检/info_page/剪枝）零影响。
"""

from dataclasses import dataclass, field
from pathlib import Path

from ..engine.dataset.base import TaskType
from ..engine.dataset.ignore import IGNORE_LABEL
from ..engine.dataset.reader import (
    scan_classification_dataset,
    scan_labelme_dataset,
    scan_negative_images,
)

# 小目标口径：bbox 最小边 < 32px（COCO small 量级，工业小件同量级）
SMALL_SIDE_PX = 32
# 顶点数直方图桶（矩形=2 点单列；≥3 为多边形精细度观察区）
VERTEX_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("2", 0, 2), ("3-4", 3, 4), ("5-6", 5, 6),
    ("7-8", 7, 8), ("9-12", 9, 12), ("13+", 13, 10 ** 9),
)


@dataclass
class DatasetStats:
    classes: list[str] = field(default_factory=list)
    class_counts: dict[str, int] = field(default_factory=dict)
    n_images: int = 0
    n_labeled: int = 0          # 分类任务等于 n_images
    n_ok: int = 0               # OK 负样本图数（检测/分割）
    n_ignore: int = 0           # `__ignore__` 忽略区域数
    widths: list[int] = field(default_factory=list)
    heights: list[int] = field(default_factory=list)
    # ---- 资产统计增强 ----
    n_annotated: int = 0        # 有目标（≥1 非 ignore shape）的图数
    n_shapes: int = 0           # 非 ignore 标注框总数
    n_small_shapes: int = 0     # 小目标数（bbox 最小边 < SMALL_SIDE_PX）
    vertex_hist: dict[str, int] = field(default_factory=dict)   # 顶点数直方图
    vertex_avg: float = 0.0     # 平均顶点数（多边形精细度参考）


def shape_quality(shapes) -> tuple[int, int, dict[str, int], float]:
    """标注质量聚合：非 ignore shape 逐个统计 bbox 最小边与顶点数。

    入参为 labelme Shape 序列（.label/.points）；返回
    (shape 数, 小目标数, 顶点数直方图, 平均顶点数)。
    """
    n = 0
    small = 0
    hist: dict[str, int] = {k: 0 for k, _, _ in VERTEX_BUCKETS}
    verts = 0
    for shape in shapes:
        pts = getattr(shape, "points", None) or []
        if not pts:
            continue
        n += 1
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if min(max(xs) - min(xs), max(ys) - min(ys)) < SMALL_SIDE_PX:
            small += 1
        nv = len(pts)
        verts += nv
        for key, lo, hi in VERTEX_BUCKETS:
            if lo <= nv <= hi:
                hist[key] += 1
                break
    return n, small, hist, round(verts / n, 2) if n else 0.0


def collect_stats(task: TaskType | str, dataset_dir: Path) -> DatasetStats:
    """统计一个数据集的类别分布与尺寸分布。"""
    task = TaskType(task)
    dataset_dir = Path(dataset_dir)
    stats = DatasetStats()

    if task is TaskType.CLASSIFICATION:
        samples, classes = scan_classification_dataset(dataset_dir)
        stats.classes = classes
        stats.class_counts = {c: 0 for c in classes}
        for s in samples:
            stats.class_counts[s.label] += 1
            stats.widths.append(s.width)
            stats.heights.append(s.height)
        stats.n_images = len(samples)
        stats.n_labeled = len(samples)
        stats.n_annotated = len(samples)    # 分类全图有标签（覆盖口径）
        return stats

    if task is TaskType.ANOMALY:
        # A1/异常检测数据集 = OK/NG 子目录纯图（无标注），
        # 与 run_health_check 的 is_anomaly 分支同口径走分类式扫描；
        # trainer_thread 依赖 n_images/classes 判空，缺此分支 UI 训练链
        # 会对合法数据报"数据集中没有图片"。
        samples, classes = scan_classification_dataset(dataset_dir)
        stats.classes = classes
        stats.class_counts = {c: 0 for c in classes}
        for s in samples:
            stats.class_counts[s.label] += 1
            stats.widths.append(s.width)
            stats.heights.append(s.height)
        stats.n_images = len(samples)
        stats.n_labeled = 0                      # 无标注语义
        stats.n_ok = len(scan_negative_images(dataset_dir))
        return stats

    samples, classes, _from_file = scan_labelme_dataset(dataset_dir)
    stats.classes = classes
    stats.class_counts = {c: 0 for c in classes}
    all_shapes: list = []
    for s in samples:
        stats.widths.append(s.width)
        stats.heights.append(s.height)
        kept = [sh for sh in s.shapes if sh.label != IGNORE_LABEL]
        if kept:
            stats.n_annotated += 1
        all_shapes.extend(kept)
        for shape in s.shapes:
            if shape.label == IGNORE_LABEL:   # 忽略区域单独计数
                stats.n_ignore += 1
                continue
            if shape.label in stats.class_counts:
                stats.class_counts[shape.label] += 1
            else:
                stats.class_counts[shape.label] = 1
    stats.n_images = len(samples)
    stats.n_labeled = len(samples)
    # OK 负样本数量与训练侧同源口径（NEGATIVE_DIR_NAMES）
    stats.n_ok = len(scan_negative_images(dataset_dir))
    # 标注质量聚合（shape 数/小目标/顶点直方图）
    stats.n_shapes, stats.n_small_shapes, stats.vertex_hist, stats.vertex_avg = \
        shape_quality(all_shapes)
    return stats

