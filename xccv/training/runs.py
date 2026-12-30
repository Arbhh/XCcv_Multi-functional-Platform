"""训练历史记录：扫描项目模型储存目录，还原各次训练的时间与状态。

每次训练输出到独立子目录（时间戳_模型名），训练完成后引擎会写入
metrics.json（含开始/结束时间、时长、状态与参数快照）；
据此在界面上还原历史记录列表与单次训练的详情。
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..engine.epoch_weights import EPOCH_DIR_NAME
from ..engine.io_utils import read_json
from .project import PRUNED_DIR_NAME

# 模型储存目录下的保留子目录（有产出但不是训练记录，扫描时跳过）：
# - epoch_weights：轮次权重共用文件夹（EPOCH_DIR_NAME）
# - flow：流程图模板目录（阈值面板/复盘「生成流程图模板」落盘
#   <模型存放文件夹>/flow/<时间>_<模型名>.json，见 threshold_flow）
# - pruned：训练前/后剪枝输出（PRUNED_DIR_NAME）——未列入保留名单时
#   会被 scan_runs 判为 failed 训练记录混入训练列表
RESERVED_DIR_NAMES = frozenset({EPOCH_DIR_NAME, "flow", PRUNED_DIR_NAME})

STATUS_TEXT = {
    "completed": "已完成",
    "interrupted": "已中断",
    "failed": "失败",
    "running": "训练中",
    "unknown": "未知",
}

# 状态在列表中的显示颜色（浅色主题）
STATUS_COLOR = {
    "completed": "#2e8b57",
    "running": "#11809c",
    "interrupted": "#e8853d",
    "failed": "#e45756",
    "unknown": "#64748b",
}


@dataclass
class RunRecord:
    """一次训练的历史条目（对应模型储存目录下的一个子目录）。"""

    run_dir: Path
    status: str = "unknown"
    start_time: str = ""
    end_time: str = ""
    duration_sec: int | None = None
    epochs_done: int = 0
    epochs_planned: int = 0
    metrics: dict = field(default_factory=dict)  # metrics.json 原文（缺失时为空）

    @property
    def progress(self) -> float:
        if self.status == "completed":
            return 1.0
        if self.epochs_planned > 0:
            return min(1.0, self.epochs_done / self.epochs_planned)
        return 0.0

    @property
    def status_text(self) -> str:
        from ..i18n import tr

        return tr(STATUS_TEXT.get(self.status, self.status))

    @property
    def model_name(self) -> str:
        """从目录名后缀还原模型名（20260904_102300_yolo11n → yolo11n）。"""
        parts = self.run_dir.name.split("_", 2)
        return parts[2] if len(parts) == 3 else ""


def _time_from_dirname(name: str) -> str:
    try:
        return datetime.strptime(name[:15], "%Y%m%d_%H%M%S").strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return ""


def load_run(run_dir: Path) -> RunRecord | None:
    """读取一次训练记录；非训练记录目录（无 metrics.json）返回 None。

    白名单口径：metrics.json 是训练记录的唯一标识——模型储存目录下的
    其他产出文件夹（检出结果/对比数据等）一律不进训练列表，与删除
    防呆（handlers/training.py 的 metrics.json 标识判定）同源；
    指标文件存在但损坏仍按失败留档。
    """
    run_dir = Path(run_dir)
    rec = RunRecord(run_dir=run_dir, start_time=_time_from_dirname(run_dir.name))
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        return None
    try:
        m = read_json(metrics_path)
    except Exception:
        logging.getLogger(__name__).debug(
            "metrics.json read failed: %s", metrics_path, exc_info=True)
        m = None  # 指标文件损坏：按失败留档
    if m is None:
        rec.status = "failed"
        return rec
    rec.metrics = m
    rec.status = m.get("status", "completed")
    rec.start_time = m.get("start_time") or rec.start_time
    rec.end_time = m.get("end_time", "")
    rec.duration_sec = m.get("duration_sec")
    history = m.get("history") or []
    if isinstance(history, list):
        if history and isinstance(history[-1], dict):
            try:
                rec.epochs_done = int(history[-1].get("epoch", len(history)))
            except (TypeError, ValueError):
                rec.epochs_done = len(history)
        else:
            rec.epochs_done = len(history)
    else:
        rec.epochs_done = 0
    rec.epochs_planned = m.get("epochs_planned") or (m.get("config") or {}).get("epochs", 0)
    return rec


def scan_runs(model_dir) -> list[RunRecord]:
    """按时间倒序（目录名含时间戳前缀）列出全部训练记录。

    白名单机制：仅列含 metrics.json 的目录（load_run 判定），跳过保留
    子目录（RESERVED_DIR_NAMES：轮次权重/流程图模板/剪枝输出，非训练
    记录）、隐藏目录与模型储存目录下的其他产出文件夹。
    """
    root = Path(model_dir)
    if not root.is_dir():
        return []
    runs = []
    for d in root.iterdir():
        if (d.is_dir() and not d.name.startswith(".")
                and d.name not in RESERVED_DIR_NAMES):
            rec = load_run(d)
            if rec is not None:
                runs.append(rec)
    return sorted(runs, key=lambda r: r.run_dir.name, reverse=True)


def format_duration(seconds: float | None) -> str:
    """时长展示：x时x分x秒 / x分x秒。"""
    if seconds is None:
        return "—"
    total = round(seconds)
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    return f"{h}时{m:02d}分{s:02d}秒" if h else f"{m}分{s:02d}秒"

