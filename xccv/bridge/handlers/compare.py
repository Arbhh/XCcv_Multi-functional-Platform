"""实验对比命令：训练记录参数/指标/曲线/混淆矩阵的数据投影。

compare_window.py 的展示层依赖 Qt/Matplotlib，本文件只复用 runs.load_run、
dataset_fingerprint 与其只读的指纹告警/标题口径；页面自行绘制曲线和矩阵。
"""

from pathlib import Path

from ...engine.dataset.prepare import dataset_fingerprint
from ...training.project import load_project
from ...training.runs import format_duration, load_run
from ..catalog import command
from ..errors import BridgeError

_RUN_COLORS = ["#11809c", "#e8853d", "#2e8b57"]
_FP_V2_PREFIX = "v2:"


def _caption(rec) -> str:
    model = (rec.metrics.get("config") or {}).get("model_name") or rec.model_name
    return f"{rec.start_time or rec.run_dir.name[:15]} {model}".strip()


def _fingerprint_warnings(records, current_fp: str | None) -> list:
    """与 CompareWindow.fingerprint_warnings 同口径（v2/non-v2 不精确比对）。"""
    warnings = []
    fps = {}
    for rec in records:
        fp = rec.metrics.get("dataset_fingerprint")
        label = rec.start_time or rec.run_dir.name
        if fp:
            fps[rec.run_dir.name] = fp
        if not fp or not current_fp:
            continue
        if not str(fp).startswith(_FP_V2_PREFIX) \
                or not str(current_fp).startswith(_FP_V2_PREFIX):
            warnings.append(
                f"ℹ 记录「{label}」使用旧口径数据指纹（不含修改时间），"
                "无法与当前数据精确比对。")
            continue
        if fp != current_fp:
            warnings.append(
                f"⚠ 记录「{label}」训练完成后数据集已修改，"
                "其指标可能与当前数据不对应。")
    if len(set(fps.values())) > 1:
        warnings.append("⚠ 所选记录使用了不同版本的数据集，曲线与指标对比仅供参考。")
    return warnings


@command("compare.data", required=("project", "run_dirs"),
         desc="实验对比数据（参数/最终指标/逐轮曲线/混淆矩阵/类别/指纹告警）")
def compare_data(be, args):
    name = str(args.get("project") or "").strip()
    try:
        project = load_project(name)
    except Exception as e:
        raise BridgeError("not_found", f"项目读取失败：{e}") from e
    raw_dirs = args.get("run_dirs")
    if isinstance(raw_dirs, str):
        raw_dirs = [raw_dirs]
    if not isinstance(raw_dirs, (list, tuple)) or not raw_dirs:
        raise BridgeError("bad_args", "请至少选择一条训练记录")
    try:
        current_fp = dataset_fingerprint(Path(project.dataset_dir))
    except Exception:  # noqa: BLE001   指纹读取失败只影响告警，不阻断对比
        current_fp = None
    records, warnings, loaded = [], [], []
    for raw in raw_dirs:
        run_dir = Path(str(raw or ""))
        rec = load_run(run_dir)
        if rec is None:
            warnings.append(f"⚠ 训练记录不存在或目录为空：{run_dir}")
            continue
        loaded.append(rec)
        metrics = rec.metrics
        final = dict(metrics.get("final") or {})
        for top_k in ("final_val_top1", "best_val_top1", "final_val_top5"):
            if metrics.get(top_k) is not None and top_k not in final:
                final[top_k] = metrics[top_k]
        cfg = dict(metrics.get("config") or {})
        mp = cfg.get("model_params")
        if isinstance(mp, dict):
            for k, v in mp.items():
                cfg.setdefault(k, v)
        records.append({
            "caption": _caption(rec),
            "run_dir": str(run_dir),
            "color": _RUN_COLORS[len(records) % len(_RUN_COLORS)],
            "config": cfg,
            "final": final,
            "history": list(metrics.get("history") or []),
            "confusion_matrix": metrics.get("confusion_matrix"),
            "classes": list(metrics.get("classes") or []),
            "duration_text": format_duration(rec.duration_sec),
            "status": rec.status,
            "status_text": rec.status_text,
        })
    warnings.extend(_fingerprint_warnings(loaded, current_fp))
    return {"project": name, "records": records, "warnings": warnings}


@command("training.open_compare_window", required=("project", "run_dirs"), gui=True,
         desc="实验对比独立窗（由宿主界面钩子实现，可多开）")
def training_open_compare_window(be, args):
    raise BridgeError("unsupported", "当前宿主不支持实验对比窗")
