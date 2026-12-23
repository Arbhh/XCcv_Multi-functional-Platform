"""Desktop-side gui hooks for headless bridge hosts (zero Qt).

Window-bound capabilities (file dialogs, opening windows) stay in the desktop
shell; this module only carries what needs no window, so any host without Qt
(the WebSocket bridge host) can serve them: opening paths with the system
default app, revealing them in the file manager, and launching platforms.
"""

import logging

from .. import launcher
from ..i18n import tr
from ..platform_win import open_path as _open_os_path
from ..platform_win import reveal_path as _reveal_os_path

log = logging.getLogger(__name__)


def open_path(args: dict) -> dict:
    """system.open_path: open a file or folder with the system default app."""
    raw = str(args.get("path") or "")
    if not raw:
        return {"opened": False, "error": tr("空路径")}
    if _open_os_path(raw):
        return {"opened": True}
    return {"opened": False, "error": "OSError"}


def reveal_path(args: dict) -> dict:
    """system.reveal_path: locate a file or folder in the file manager."""
    raw = str(args.get("path") or "")
    if not raw:
        return {"opened": False}
    return {"opened": bool(_reveal_os_path(raw))}


def launch_platform(args: dict, *, key: str | None = None,
                    arg_field: str = "arg") -> dict:
    """Launch another platform as its own process (launcher pass-through).

    ``key`` defaults to ``args["key"]`` (system.launch_platform); the optional
    locator argument (project name, dataset directory) is forwarded. Failures
    come back as a structured error the page can show.
    """
    plat_key = key or str(args.get("key") or "").strip()
    arg = str(args.get(arg_field) or "").strip() or None
    try:
        launcher.launch_platform(plat_key, arg)
        return {"opened": True}
    except Exception as exc:  # noqa: BLE001 - 拉起失败回传页面可见错误
        log.warning("平台 %s 拉起失败: %s (%s)", plat_key, arg, exc)
        return {"opened": False, "error": str(exc)}


def launch_annotation(args: dict) -> dict:
    """system.launch_annotation: open the annotation platform on a dataset."""
    return launch_platform(args, key="annotation", arg_field="dataset")


def install_host_gui(backend) -> None:
    """Register the window-free gui hooks on a bridge backend."""
    backend.install_gui({
        "system.open_path": open_path,
        "system.reveal_path": reveal_path,
        "system.launch_platform": launch_platform,
        "system.launch_annotation": launch_annotation,
    })
