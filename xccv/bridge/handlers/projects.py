"""项目与训练记录命令（训练平台/测试平台/复盘页共用的只读查询）。"""

from pathlib import Path

from ...engine.dataset.base import TaskType
from ...training.project import list_projects, load_project
from ...training.runs import scan_runs
from ..catalog import command
from ..errors import BridgeError


def _project_dict(p) -> dict:
    task = str(getattr(p, "task", "") or "")
    try:
        task_label = TaskType(task).label
    except ValueError:
        task_label = task
    from ...training.project import _project_touch_time

    d = Path(p.project_dir)
    return {"name": p.name, "task": task, "task_label": task_label,
            "dataset_dir": str(p.dataset_dir), "model_dir": str(p.model_dir),
            "model_name": getattr(p, "model_name", "") or "",
            "created_at": str(getattr(p, "created_at", "") or ""),
            "updated_at": int(_project_touch_time(d))}


def _run_dict(rec) -> dict:
    return {"name": rec.run_dir.name,
            "run_dir": str(rec.run_dir),
            "status": rec.status,
            "status_text": rec.status_text,
            "start_time": rec.start_time,
            "end_time": rec.end_time,
            "duration_sec": rec.duration_sec,
            "epochs_done": rec.epochs_done,
            "epochs_planned": rec.epochs_planned,
            "progress": rec.progress,
            "model_name": rec.model_name,
            "has_best": (rec.run_dir / "best.pt").is_file()}


@command("project.list", desc="项目列表（按最近更新倒序）")
def project_list(be, args):
    projects = []
    for name in list_projects():
        try:
            projects.append(_project_dict(load_project(name)))
        except Exception:  # noqa: BLE001
            projects.append({"name": name, "task": "", "task_label": "",
                             "dataset_dir": "", "model_dir": "", "model_name": "",
                             "created_at": "", "updated_at": 0,
                             "broken": True})
    return {"projects": projects}


@command("project.get", required=("name",), desc="项目详情 + 训练记录列表 + 全量参数（训练信息页表单数据源）")
def project_get(be, args):
    name = str(args.get("name") or "")
    try:
        p = load_project(name)
    except ValueError as e:
        raise BridgeError("bad_args", str(e)) from e
    except Exception as e:
        raise BridgeError("not_found", f"项目读取失败：{e}") from e
    from dataclasses import asdict

    model_dir = Path(p.model_dir)
    return {"project": _project_dict(p),
            "params": asdict(p),
            "runs": [_run_dict(r) for r in scan_runs(model_dir)],
            "has_flow": (model_dir / "检出流程.json").is_file()}

