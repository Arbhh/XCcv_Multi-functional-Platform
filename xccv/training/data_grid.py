"""数据网格纯逻辑（缩略图墙元数据）。

- 扫描线程只产出 GridEntry 列表（路径/标注状态/标签/OK 目录/忽略区域数）；
- 筛选：按标签 / 只看 OK / 只看未标注 / 含忽略区域；角标：[OK] 绿、⊘N
  琥珀（忽略区域数）、未标注灰字。
- 缩略图像素由页面按路径懒加载（桥命令 dataset.grid 只回元数据）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..engine.dataset.base import IMAGE_EXTS
from ..engine.dataset.reader import is_negative_dir_name

_STATE_NAMES = {"labeled": "已标注", "clean": "已审无缺陷", "unlabeled": "未标注"}


@dataclass
class GridEntry:
    """网格单元元数据（不含像素）。state：labeled / clean / unlabeled。"""

    path: str
    has_json: bool = False
    labels: tuple = ()
    is_ok_dir: bool = False
    n_ignore: int = 0

    @property
    def state(self) -> str:
        if self.labels:
            return "labeled"
        if self.has_json:
            return "clean"      # 已审无缺陷（json 存在但无实例标注）
        return "unlabeled"


def scan_grid_entries(dataset_dir, task: str = "") -> list:
    """扫描数据集目录 → GridEntry 列表（后台线程调用；只读盘不解码像素）。

    与 scan_labelme_dataset 相同的遍历规则：递归、跳过隐藏目录；json 最小化
    解析（只取 shapes 的 label），损坏 json 按"无标注"降级不中断扫描。
    分类/无监督异常检测目录结构（子目录名即类别/OK-NG）按 task 启用目录
    标签：一级子目录名作为 labels，不再全量误标为"未标注"。
    """
    from ..engine.dataset.ignore import IGNORE_LABEL

    folder_task = str(task or "").strip() in ("classification", "anomaly")
    root = Path(dataset_dir)
    out: list = []
    for img in sorted(root.rglob("*")):
        if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = img.relative_to(root)
        dirs = rel.parts[:-1]
        if any(part.startswith(".") for part in dirs):
            continue
        labels: list = []
        n_ignore = 0
        jp = img.with_suffix(".json")
        has_json = jp.is_file()
        if folder_task:
            if dirs:
                labels = [dirs[0]]
        elif has_json:
            try:
                data = json.loads(jp.read_text(encoding="utf-8"))
                for sh in data.get("shapes") or []:
                    lab = str(sh.get("label", "")).strip()
                    if not lab:
                        continue
                    if lab == IGNORE_LABEL:
                        n_ignore += 1
                    else:
                        labels.append(lab)
            except Exception:  # noqa: BLE001  损坏 json 按"未标注"降级
                labels, n_ignore, has_json = [], 0, False
        out.append(GridEntry(
            path=str(img), has_json=has_json, labels=tuple(labels),
            is_ok_dir=any(is_negative_dir_name(p) for p in dirs),
            n_ignore=n_ignore))
    return out


def filter_grid_entries(entries: list, label: str = "",
                        only_ok: bool = False, only_unlabeled: bool = False,
                        only_ignore: bool = False) -> list:
    """按标签 / OK / 未标注 / 含忽略区域筛选（全为叠加条件）。"""
    out = []
    for e in entries:
        if only_ok and not e.is_ok_dir:
            continue
        if only_unlabeled and e.state != "unlabeled":
            continue
        if only_ignore and e.n_ignore <= 0:
            continue
        if label and label not in e.labels:
            continue
        out.append(e)
    return out


def distinct_labels(entries: list) -> list:
    """条目集合中出现过的实例标签（排序去重）。"""
    seen: set = set()
    for e in entries:
        seen.update(e.labels)
    return sorted(seen)


def badge_text(entry: GridEntry) -> str:
    """列表项后缀角标文本（颜色由页面层按 state 着色）。"""
    parts = []
    if entry.is_ok_dir or entry.state == "clean":
        parts.append("[OK]")
    if entry.n_ignore:
        parts.append(f"⊘{entry.n_ignore}")
    return " ".join(parts)
