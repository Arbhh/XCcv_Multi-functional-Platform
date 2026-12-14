"""多窗口 Web 平台的共享壳基建（部署/模型工具/训练对比窗等独立子窗）。

各平台壳只依赖本模块与 web_shell，不互相导入——不同平台可独立维护、
独立进程运行。本模块提供：独立顶级 Web 子窗（共享同一 BridgeBackend）、
文件对话框等系统能力的界面线程钩子、窗口注册表的"已开激活"语义。
单窗骨架（视图 + 页面纪律 + 桥通道装配）在 web_shell.WebShellMixin。
"""

import logging
import os
import sys
import urllib.parse
from pathlib import Path

from PyQt5.QtCore import QUrl
from PyQt5.QtWidgets import QFileDialog, QMainWindow

from ..i18n import tr
from ..ui_widgets import window_icon
from .backend import BridgeBackend
from .web_shell import WebShellMixin

log = logging.getLogger(__name__)


class WebSubWindow(WebShellMixin, QMainWindow):
    """平台内独立顶级 Web 子窗：与列表窗同进程共享 BridgeBackend。

    对齐 Qt 的多窗口模型（每个服务/工具/对比一个窗口），页面以
    `?route=<域>&view=<视图>` 锚定，只渲染本窗口的内容——与列表窗解耦。
    """

    def __init__(self, backend: BridgeBackend, title: str, icon: str,
                 route: str, view: str, parent=None, on_closed=None,
                 size=(980, 640), query: dict | None = None):
        super().__init__(parent)
        self.view_name = view
        self.on_closed = on_closed
        self.setWindowTitle(title)
        self.setWindowIcon(window_icon(icon))
        self.resize(*size)
        parts = [f"route={urllib.parse.quote(route)}", f"view={urllib.parse.quote(view)}"]
        for key, value in (query or {}).items():
            parts.append(f"{urllib.parse.quote(str(key))}={urllib.parse.quote(str(value))}")
        # 页面 window.close() 关闭本窗
        self._init_web_shell(backend, "&".join(parts), close_on_page_close=True)

    def closeEvent(self, event):
        try:
            self.host.close()
        except Exception:
            log.warning("子窗桥宿主关闭降级", exc_info=True)
        if self.on_closed is not None:
            try:
                self.on_closed(self.view_name)
            except Exception:
                log.warning("子窗关闭回调降级", exc_info=True)
        super().closeEvent(event)


def activate_or_open(registry: dict, key: str, factory):
    """已开窗口激活既有，否则新建并登记（对齐 Qt 多窗行为）。"""
    existing = registry.get(key)
    if existing is not None:
        existing.showNormal()
        existing.raise_()
        existing.activateWindow()
        return {"opened": True, "already": True}
    try:
        window = factory()
    except Exception as exc:  # noqa: BLE001  打开失败回传页面可见错误
        log.warning("Web 子窗打开失败：%s (%s)", key, exc)
        return {"opened": False, "error": type(exc).__name__}
    registry[key] = window
    window.show()
    return {"opened": True, "already": False}


def launch_annotation_hook(args: dict) -> dict:
    """数据体检「去标注平台处理」闭环：拉起标注平台并定位数据集目录。

    不依赖宿主窗口（launcher 单实例转发），任何壳/子窗通用；
    对齐 Qt InfoPage._goto_annotation 的 launcher 透传。
    """
    return launch_platform_hook(args, key="annotation", arg_field="dataset")


def launch_platform_hook(args: dict, *, key: str | None = None,
                         arg_field: str = "arg") -> dict:
    """拉起平台独立进程（launcher 透传；不依赖宿主窗口，全壳通用）。

    key 缺省时取 args["key"]（system.launch_platform 主界面分发枢纽）；
    拉起失败回结构化错误供页面提示。"""
    from .. import launcher

    plat_key = key or str(args.get("key") or "").strip()
    arg = str(args.get(arg_field) or "").strip() or None
    try:
        launcher.launch_platform(plat_key, arg)
        return {"opened": True}
    except Exception as exc:  # noqa: BLE001  拉起失败回传页面可见错误
        log.warning("平台 %s 拉起失败: %s (%s)", plat_key, arg, exc)
        return {"opened": False, "error": str(exc)}


def install_common_gui(backend: BridgeBackend, owner) -> None:
    """安装文件选择/系统打开等平台通用 gui 钩子（界面线程执行）。"""

    def pick_dir(args: dict) -> dict:
        title = tr(str(args.get("title") or "选择文件夹"))
        start = str(args.get("path") or "")
        path = QFileDialog.getExistingDirectory(owner, title, start)
        return {"path": path or ""}

    def pick_file(args: dict) -> dict:
        kind = str(args.get("kind") or "weights")
        start = str(args.get("path") or "")
        if kind == "image":
            flt = f"{tr('图片')} (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)"
        elif kind == "flow":
            flt = f"{tr('流程文件')} (*.json)"
        elif kind == "xcvop":
            flt = f"{tr('自定义算子包')} (*.xcvop)"
        else:
            flt = f"{tr('模型与流程包')} (*.pt *.pth *.engine *.ovir *.xvap *.onnx)"
        path, _ = QFileDialog.getOpenFileName(owner, tr("选择文件"), start, flt)
        return {"path": path or ""}

    def open_path(args: dict) -> dict:
        raw = str(args.get("path") or "")
        if not raw:
            return {"opened": False, "error": "空路径"}
        if sys.platform.startswith("win"):
            try:
                os.startfile(raw)
                return {"opened": True}
            except OSError as exc:
                log.warning("startfile 打开失败：%s (%s)", raw, exc)
                return {"opened": False, "error": type(exc).__name__}
        from PyQt5.QtGui import QDesktopServices

        ok = QDesktopServices.openUrl(QUrl.fromLocalFile(raw))
        return {"opened": bool(ok)}

    def reveal_path(args: dict) -> dict:
        raw = str(args.get("path") or "")
        if not raw:
            return {"opened": False}
        target = Path(raw)
        if sys.platform.startswith("win"):
            import subprocess

            subprocess.Popen(["explorer", "/select,", str(target)])
            return {"opened": True}
        from PyQt5.QtGui import QDesktopServices

        parent = target.parent if target.is_file() else target
        return {"opened": bool(QDesktopServices.openUrl(QUrl.fromLocalFile(str(parent))))}

    backend.install_gui({
        "system.pick_dir": pick_dir,
        "system.pick_file": pick_file,
        "system.open_path": open_path,
        "system.reveal_path": reveal_path,
        "system.launch_annotation": launch_annotation_hook,
        "system.launch_platform": launch_platform_hook,
    })
