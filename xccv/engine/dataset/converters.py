"""数据集划分与标注转换的纯函数工具（无任何磁盘写入）。

训练数据零落盘后，本模块只保留：
- split_samples：训练/验证划分（分层抽样支持）；
- YOLO 归一化标注行构造（yolo_data 内存标签使用）；
- COCO 目标构造（rcnn 内存元数据与训练目标使用）。
"""

import logging
import random
import re
from pathlib import Path

from .base import Sample, Shape

# 外部切图导出（dataops.tiling_export）产物命名：<原图名>__full / <原图名>__x{x}_y{y}
_TILE_SUFFIX_RE = re.compile(r"__(?:full|x\d+_y\d+)$")


def _group_key(sample: Sample) -> str:
    """样本的原图分组键：剥离外部切图命名后缀，同原图的 tile 归为一组。"""
    stem = getattr(sample, "image_path", None)
    stem = Path(stem).stem if stem is not None else ""
    return _TILE_SUFFIX_RE.sub("", stem)


def split_samples(samples: list[Sample], val_ratio: float, seed: int = 42,
                  stratify: bool = False, train_ratio: float | None = None,
                  stratify_labels: bool = False, group_split: bool = False):
    """随机划分训练/验证集。

    stratify=True 时按 sample.label 分层抽样，保证小数据集下每个类别都进验证集。
    stratify_labels=True（检测/分割，图含多类别标注）按「图的类别组合」分层——
    稀有类别所在图按同比例进验证集，避免验证集缺类导致该类 AP 恒为空
    。
    val_ratio=0 时验证集直接复用训练集，保证指标曲线可用。样本过少致独立
    验证集为空时同样回退复用（记警告日志）；按组划分（group_split）组数
    不足则显式报错（防同图 tile 泄漏静默失效）。
    train_ratio：训练集占比（0~1）；None 时 = 1-val_ratio（旧口径，划分结果
    与历史版本完全一致）。train_ratio + val_ratio > 1 时允许重叠——验证集
    先从全集抽出，训练集再从全集抽出，支持稀缺类别场景的
    "训练集 100% + 验证集 20%"（验证集为训练集子集）。
    group_split=True（按原图分组划分）：先剥离外部切图命名后缀
    （<原图名>__full / __x.._y..，dataops 裁图导出口径）得到原图分组，
    再按组做纯随机划分——同一原图的 tile 不会同时落入训练与验证集
    （防同图泄漏）；开启时忽略分层参数。
    """
    rng = random.Random(seed)
    if train_ratio is None:
        train_ratio = 1.0 - val_ratio
    train_ratio = min(max(float(train_ratio), 0.0), 1.0)
    # 重叠模式：训练+验证占比超过全集；否则互斥（验证只从训练之外的剩余里取，
    # 剩余内抽取比例按 val_ratio/(1-train_ratio) 折算，保证验证量仍是全集的 val_ratio）
    overlap = train_ratio + val_ratio > 1.0 + 1e-9

    def _split_pool(items: list) -> tuple[list, list]:
        tr, va = [], []
        if overlap:
            n_val = round(len(items) * val_ratio) if val_ratio > 0 else 0
            va = items[:n_val]
            n_train = round(len(items) * train_ratio)
            tr = items[:n_train]
        else:
            n_train = round(len(items) * train_ratio)
            tr = items[:n_train]
            rest = items[n_train:]
            frac = val_ratio / (1.0 - train_ratio) if train_ratio < 1.0 else 0.0
            n_val = round(len(rest) * frac) if val_ratio > 0 else 0
            va = rest[:n_val]
        return tr, va

    if group_split:
        # 按原图分组：组间随机划分后整组落边——互斥口径下同图 tile 绝不跨
        # train/val；重叠口径（自评估）下验证组为训练组子集（与样本级同语义）
        groups: dict[str, list[Sample]] = {}
        for s in samples:
            groups.setdefault(_group_key(s), []).append(s)
        keys = list(groups)
        rng.shuffle(keys)
        train_groups, val_groups = _split_pool(keys)
        train = [s for k in train_groups for s in groups[k]]
        val = [s for k in val_groups for s in groups[k]]
        if not val and train:
            if not overlap and val_ratio > 0:
                # 互斥口径下组数不足（组全落训练侧）时拒绝静默复用训练集
                # 当验证集——防泄漏失效、指标失真（旧缺陷）
                raise ValueError(
                    f"分组划分不足以产出验证集（共 {len(keys)} 组，验证比例 "
                    f"{val_ratio:.2f}）：请增加数据组数或调大验证比例/调小"
                    "训练比例")
            val = list(train)
        return train, val

    if stratify:
        groups = {}  # 类型承自上方 group_split 分支声明（str 键）
        for s in samples:
            groups.setdefault(s.label, []).append(s)
        train, val = [], []
        for cls in sorted(groups):
            items = groups[cls][:]
            rng.shuffle(items)
            tr, va = _split_pool(items)
            train += tr
            val += va
    elif stratify_labels:
        # 键为「图内标签集合」的 frozenset（互斥于上方 str 键 groups——
        # 命名区分避免同函数同名异型绑定）
        label_groups: dict[frozenset[str], list[Sample]] = {}
        for s in samples:
            key = frozenset(sh.label for sh in s.shapes if sh.label) \
                or frozenset({""})
            label_groups.setdefault(key, []).append(s)
        train, val = [], []
        for key in sorted(label_groups, key=lambda k: sorted(k)):
            items = label_groups[key][:]
            rng.shuffle(items)
            tr, va = _split_pool(items)
            train += tr
            val += va
        # 稀有类兜底：某类别在验证集完全缺席（组内图太少、20% 取整为 0）
        # 时，把训练集中含该类的一张图移入验证集——否则该类 AP 恒为空，
        # 收敛指标失去参照。
        val_cls = {sh.label for s in val for sh in s.shapes if sh.label}
        all_cls = set()
        for k in label_groups:
            all_cls |= set(k)
        for cls in sorted(all_cls):
            if not cls or cls in val_cls:
                continue
            for s in list(train):
                if cls in {sh.label for sh in s.shapes}:
                    train.remove(s)
                    val.append(s)
                    break
    else:
        idx = list(range(len(samples)))
        rng.shuffle(idx)
        shuffled = [samples[i] for i in idx]
        train, val = _split_pool(shuffled)
    if not val:
        # 样本级划分不足（样本过少）：沿用回退语义（小数据集可用性——
        # 健康体检/2 图演示数据集照常可跑），但显式告警不再无声
        logging.getLogger(__name__).warning(
            "样本划分不足以产出独立验证集（共 %d 张，验证比例 %.2f）——"
            "验证集复用训练集，该划分下验证指标偏乐观",
            len(samples), val_ratio)
        val = list(train)
    return train, val


def split_counts(n: int, val_ratio: float,
                 train_ratio: float | None = None) -> tuple[int, int]:
    """与 split_samples 完全同口径的数量推算（不抽样，仅算个数）。

    → (n_train, n_val)。训练平台划分环状图按当前参数实时推算用；
    n=0 或比例越界时返回 (0, 0) 兜底。
    """
    if n <= 0:
        return 0, 0
    if train_ratio is None:
        train_ratio = 1.0 - val_ratio
    train_ratio = min(max(float(train_ratio), 0.0), 1.0)
    val_ratio = min(max(float(val_ratio), 0.0), 1.0)
    overlap = train_ratio + val_ratio > 1.0 + 1e-9
    if overlap:
        n_val = round(n * val_ratio) if val_ratio > 0 else 0
        n_train = round(n * train_ratio)
    else:
        n_train = round(n * train_ratio)
        rest = n - n_train
        frac = val_ratio / (1.0 - train_ratio) if train_ratio < 1.0 else 0.0
        n_val = round(rest * frac) if val_ratio > 0 else 0
    if val_ratio <= 0:
        n_val = n_train   # 与 split_samples 同口径：验证集复用训练集
    return n_train, n_val


def _class_index(classes: list[str], label: str) -> int:
    return classes.index(label) if label in classes else -1


def _rect_corners(shape: Shape) -> list[list[float]]:
    x1, y1, x2, y2 = shape.bbox()
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _clipped_bbox(shape: Shape, w: int, h: int) -> tuple[float, float, float, float] | None:
    """裁剪到图幅内的外接框，退化（宽或高<=1px）返回 None。"""
    x1, y1, x2, y2 = shape.bbox()
    x1, x2 = sorted((min(max(x1, 0), w), min(max(x2, 0), w)))
    y1, y2 = sorted((min(max(y1, 0), h), min(max(y2, 0), h)))
    if x2 - x1 <= 1 or y2 - y1 <= 1:
        return None
    return x1, y1, x2, y2


def _clip_points(shape: Shape, w: int, h: int) -> list[list[float]]:
    return [[min(max(x, 0), w), min(max(y, 0), h)] for x, y in shape.points]


def _seg_points(shape: Shape, w: int, h: int) -> list[list[float]] | None:
    """分割任务的轮廓顶点：多边形取顶点，矩形按矩形掩码转四角点。"""
    pts = _clip_points(shape, w, h)
    if shape.shape_type == "rectangle":
        pts = _clip_points(Shape(shape.label, "polygon", _rect_corners(shape)), w, h)
    return pts if len(pts) >= 3 else None


def shift_shapes(shapes: list[Shape], dx: float, dy: float) -> list[Shape]:
    """整组标注平移到新坐标系（切图训练：原坐标 → tile 本地坐标）。"""
    return [Shape(s.label, s.shape_type,
                  [[x + dx, y + dy] for x, y in s.points]) for s in shapes]


def _yolo_det_line(shape: Shape, w: int, h: int, cls: int) -> str | None:
    bbox = _clipped_bbox(shape, w, h)
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    return f"{cls} {(x1 + bw / 2) / w:.6f} {(y1 + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"


def _yolo_seg_line(shape: Shape, w: int, h: int, cls: int) -> str | None:
    """分割任务：多边形取轮廓顶点；矩形按矩形掩码处理（转为四角点）。"""
    pts = _seg_points(shape, w, h)
    if pts is None:
        return None
    coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in pts)
    return f"{cls} {coords}"

