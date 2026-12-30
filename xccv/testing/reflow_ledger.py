"""主动学习回流台账：防重复回流 + 批次记录。

台账落在数据集「待标注/reflow_ledger.json」：
- ``images``: ``{<源图 sha1>: {batch, time, status}}``——防重复回流索引；
- ``batches``: ``[{batch, time, group, images: [...]}]``——回流批次记录。

防重复口径 = 源图内容 sha1（同图改名/重复选择可识别）；sha1 为空（文件
不可读）不参与去重。
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

LEDGER_NAME = "reflow_ledger.json"


def ledger_path(dst_dir: Path) -> Path:
    return Path(dst_dir) / LEDGER_NAME


def load_ledger(dst_dir: Path) -> dict:
    """读台账（缺失/损坏回空账；损坏不阻断回流主流程）。"""
    p = ledger_path(dst_dir)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict):
            images = d.get("images")
            batches = d.get("batches")
            d["images"] = images if isinstance(images, dict) else {}
            d["batches"] = batches if isinstance(batches, list) else []
            return d
    except (OSError, ValueError):
        pass
    return {"images": {}, "batches": []}


def save_ledger(dst_dir: Path, ledger: dict) -> None:
    """写台账（原子落盘——台账是防重复回流的唯一依据，半截即失效）。"""
    from ..engine.io_utils import save_text_atomic

    save_text_atomic(ledger_path(dst_dir),
                     json.dumps(ledger, ensure_ascii=False, indent=2))


def file_sha1(path: Path, chunk: int = 1 << 20) -> str:
    """流式 sha1（大图不整载）；不可读返回空串（不参与去重）。"""
    h = hashlib.sha1()
    try:
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(chunk), b""):
                h.update(block)
    except OSError:
        return ""
    return h.hexdigest()


def filter_new(ledger: dict, items: list[dict]) -> tuple[list[dict], list[dict]]:
    """按台账筛新图：返回 (新增 items, 跳过 items)。

    item 形如 ``{path, sha1, status}``；跳过项附加首流 ``batch`` 号。
    """
    fresh: list[dict] = []
    skipped: list[dict] = []
    seen = ledger.get("images", {})
    for it in items:
        rec = seen.get(str(it.get("sha1") or ""))
        if rec is not None:
            skipped.append({**it, "batch": str(rec.get("batch", ""))})
        else:
            fresh.append(it)
    return fresh, skipped


def record_batch(dst_dir: Path, ledger: dict, items: list[dict], group: str) -> str:
    """登记一个回流批次（images 索引 + batches 追加）；返回批次号。

    items 形如 ``{path, sha1, status, used_prediction}``——只登记实际
    复制成功的图（由调用方按落盘结果过滤）。
    """
    now = datetime.now()
    batch = now.strftime("B%Y%m%d_%H%M%S")
    iso = now.isoformat(timespec="seconds")
    for it in items:
        sha = str(it.get("sha1") or "")
        if sha:
            ledger["images"][sha] = {"batch": batch, "time": iso,
                                     "status": str(it.get("status") or group or "手动")}
    ledger["batches"].append({
        "batch": batch, "time": iso, "group": str(group or "手动"),
        "images": [{"path": str(it.get("path", "")), "sha1": str(it.get("sha1", "")),
                    "used_prediction": bool(it.get("used_prediction"))} for it in items],
    })
    return batch
