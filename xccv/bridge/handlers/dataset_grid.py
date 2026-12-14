"""数据网格命令：复用 training.data_grid 的纯扫描/筛选/角标口径。

Qt 类在 data_grid 内是惰性构建的，本文件只用扫描与筛选纯函数，桥进程不
触碰 QImage/QPixmap；缩略图由 Web 页面 image.load 懒加载。
"""

from pathlib import Path

from ...training.data_grid import (
    badge_text,
    distinct_labels,
    filter_grid_entries,
    scan_grid_entries,
)
from ..catalog import command
from ..errors import BridgeError


@command("dataset.grid", required=("dataset_dir",),
         optional=("label", "only_ok", "only_unlabeled", "only_ignore", "task"),
         desc="数据集缩略图墙元数据（路径/状态/标签/角标/忽略区域数 + 筛选）")
def dataset_grid(be, args):
    raw = str(args.get("dataset_dir") or "").strip()
    if not raw:
        raise BridgeError("bad_args", "请指定数据集目录")
    root = Path(raw)
    result = {
        "dataset_dir": str(root),
        "entries": [],
        "labels": [],
        "total": 0,
        "visible": 0,
    }
    if not root.is_dir():
        result["error"] = f"数据集目录不存在：{root}"
        return result
    try:
        entries = scan_grid_entries(root, task=str(args.get("task") or ""))
        visible = filter_grid_entries(
            entries,
            label=str(args.get("label") or ""),
            only_ok=bool(args.get("only_ok", False)),
            only_unlabeled=bool(args.get("only_unlabeled", False)),
            only_ignore=bool(args.get("only_ignore", False)))
    except Exception as e:  # noqa: BLE001   扫描失败以 error 字段回页面，不中断桥
        result["error"] = f"数据集扫描失败：{type(e).__name__}: {e}"
        return result
    result["entries"] = [{
        "path": str(e.path),
        "file": Path(e.path).name,
        "state": e.state,
        "badge": badge_text(e),
        "labels": list(e.labels),
        "n_ignore": int(e.n_ignore),
        "is_ok": bool(e.is_ok_dir),
    } for e in visible]
    result["labels"] = distinct_labels(entries)
    result["total"] = len(entries)
    result["visible"] = len(visible)
    return result
