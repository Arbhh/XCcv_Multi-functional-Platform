"""系统命令：宿主自举、界面偏好（语言/主题）、文件选择与系统打开。"""

import json
import logging
import os
import sys
from pathlib import Path

from ...app_paths import app_root, engine_python
from ...i18n import tr
from ..catalog import all_specs, command
from ..errors import BridgeError

log = logging.getLogger(__name__)

_LANG_FILE = ("platform_data", "ui_lang.json")
_PREFS_FILE = ("platform_data", "ui_prefs.json")


def _read_json(*parts) -> dict:
    try:
        data = json.loads(app_root().joinpath(*parts).read_text(encoding="utf-8"))
    except Exception:
        log.debug("read_json failed: %s", parts, exc_info=True)
        return {}
    return data if isinstance(data, dict) else {}


def read_lang() -> str:
    """界面语言偏好（全平台共享文件；直读不缓存，其他进程的切换即时可见）。"""
    v = _read_json(*_LANG_FILE).get("lang")
    return v if v in ("zh", "en") else "zh"


def read_theme() -> str:
    """界面主题：环境变量钉死优先，其次偏好文件，缺省浅色。"""
    env = os.environ.get("XCCV_THEME")
    if env in ("light", "dark"):
        return env
    t = _read_json(*_PREFS_FILE).get("theme")
    return t if t in ("light", "dark") else "light"


def _write_prefs(key: str, value) -> None:
    path = app_root().joinpath(*_PREFS_FILE)
    merged = _read_json(*_PREFS_FILE)
    merged[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(merged, ensure_ascii=False, indent=2),
                    encoding="utf-8")


@command("system.bootstrap", desc="宿主自举：语言/主题/版本/宿主形态/命令清单")
def system_bootstrap(be, args):
    from ... import __version__

    engine = engine_python()
    return {
        "lang": read_lang(),
        "theme": read_theme(),
        "version": __version__,
        "host": be.host,
        "app_root": str(app_root()),
        "engine_python": engine,
        "engine_ready": Path(engine).is_file(),
        "platform": sys.platform,
        "commands": [s.name for s in all_specs()],
    }


@command("system.set_lang", required=("lang",), desc="切换界面语言（全平台共享偏好）")
def system_set_lang(be, args):
    lang = args.get("lang")
    if lang not in ("zh", "en"):
        raise BridgeError("bad_args", "语言须为 zh 或 en")
    from ...i18n import set_lang

    set_lang(lang)
    be.publish("system.language", {"lang": lang})
    return {"lang": lang}


@command("system.set_theme", required=("theme",), desc="切换界面主题（全平台共享偏好）")
def system_set_theme(be, args):
    theme = args.get("theme")
    if theme not in ("light", "dark"):
        raise BridgeError("bad_args", "主题须为 light 或 dark")
    _write_prefs("theme", theme)   # 桌面端各窗口经偏好文件监听同步切换
    be.publish("system.theme", {"theme": theme})
    return {"theme": theme}


# 可由桌面壳持久化的界面偏好键（灵动岛开关与位置，沿用 Qt 版同名键；
# 其余偏好键由后端各模块自管，不开放写入口）
_SHELL_PREF_KEYS = ("island_enabled", "island_pos")


@command("system.set_prefs", required=("key", "value"),
         desc="Persist a shell UI preference (island_enabled / island_pos)")
def system_set_prefs(be, args):
    key = args.get("key")
    if key not in _SHELL_PREF_KEYS:
        raise BridgeError("bad_args", tr("不支持的偏好键"))
    _write_prefs(key, args.get("value"))
    return {"key": key, "value": args.get("value")}


@command("system.pick_dir", optional=("title", "path"), gui=True,
         desc="选择文件夹（界面线程，由宿主提供对话框）")
def system_pick_dir(be, args):
    raise BridgeError("unsupported", "当前宿主不支持选择文件夹")


@command("system.pick_file", optional=("kind", "path"), gui=True,
         desc="选择文件：kind=weights 权重/流程包 | image 图片 | flow 流程文件")
def system_pick_file(be, args):
    raise BridgeError("unsupported", "当前宿主不支持选择文件")


@command("system.open_path", required=("path",), gui=True,
         desc="用系统默认程序打开文件/文件夹")
def system_open_path(be, args):
    raise BridgeError("unsupported", "当前宿主不支持该操作")


@command("system.reveal_path", required=("path",), gui=True,
         desc="在系统文件管理器中定位文件（打开文件所在位置）")
def system_reveal_path(be, args):
    raise BridgeError("unsupported", "当前宿主不支持该操作")


@command("system.launch_annotation", optional=("dataset",), gui=True,
         desc="拉起标注平台并定位到数据集目录（数据体检「去标注平台处理」"
              "闭环；对齐 Qt launcher.launch_platform 透传）")
def system_launch_annotation(be, args):
    raise BridgeError("unsupported", "当前宿主不支持拉起其他平台")


@command("system.launch_platform", required=("key",), optional=("arg",), gui=True,
         desc="拉起平台独立进程（主界面分发枢纽；key=launcher 平台键，"
              "arg 为可选定位参数，对齐 Qt 主界面卡片 launch_platform）")
def system_launch_platform(be, args):
    raise BridgeError("unsupported", "当前宿主不支持拉起其他平台")


def recent_projects(limit: int = 4) -> list[dict]:
    """最近项目（按 project.json 修改时间倒序；镜像 Qt app.recent_projects）。

    主界面轻量直读 JSON（项目名=目录名，task 来自 project.json，
    mtime 供前端格式化相对时间），零 Qt 依赖。
    """
    base = app_root() / "platform_data" / "projects"
    rows = []
    if base.is_dir():
        for d in base.iterdir():
            pf = d / "project.json"
            if not (d.is_dir() and pf.is_file()):
                continue
            try:
                data = json.loads(pf.read_text(encoding="utf-8"))
                mtime = pf.stat().st_mtime
            except (OSError, ValueError):
                continue
            rows.append({"name": d.name, "task": str(data.get("task") or ""),
                         "mtime": mtime})
    rows.sort(key=lambda r: -r["mtime"])
    return rows[:limit]


@command("home.recent_projects", optional=("limit",),
         desc="主界面最近项目（platform_data/projects 按 project.json "
              "mtime 倒序；对齐 Qt HomeWindow.recent_projects）")
def home_recent_projects(be, args):
    limit = args.get("limit")
    n = int(limit) if limit else 4
    return {"projects": recent_projects(max(1, min(n, 12)))}

