"""模型工具 Web 承载窗口：卡片墙 + 剪枝/加速/百宝箱独立子窗。

对齐 Qt ModelToolsWindow 的多窗口模型；缺陷生成仍走既有独立平台进程。
"""

if __name__ == "__main__":  # -m 直启先亮加载中界面，再做模块级导入
    from xccv.platform_entry import early_splash

    early_splash("tools", "XCcv 模型工具", heavy=True)

import logging
import os
import sys

os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu")
from PyQt5.QtCore import QCoreApplication, QTimer
from PyQt5.QtWidgets import QMainWindow

# 应用名按壳分离（QtWebEngine 数据目录随应用名隔离，多平台并发不抢单例锁）
QCoreApplication.setApplicationName("XCcv-tools-web")
from ..bridge.backend import BridgeBackend
from ..bridge.web_platform import WebSubWindow, activate_or_open, install_common_gui
from ..bridge.web_shell import WebShellMixin
from ..i18n import tr
from ..ui_widgets import window_icon

log = logging.getLogger(__name__)

_VIEWS = {
    "prune": ("模型剪枝  -  XCcv 模型工具", "prune.png", (880, 640)),
    "accel": ("模型加速（TensorRT / OpenVINO）  -  XCcv 模型工具", "accelerate.png", (880, 640)),
    "toolbox": ("百宝箱  -  XCcv 模型工具", "toolbox.png", (1080, 600)),
}

# 百宝箱子工具：对齐 Qt 每工具独立顶级窗、可并行互不干涉。
_TOOLBOX_VIEWS = {
    "label_replace": ("一键替换标签  -  XCcv 百宝箱", (880, 720)),
    "label_delete": ("删除指定标签  -  XCcv 百宝箱", (880, 720)),
    "dataset_move": ("移动标注数据  -  XCcv 百宝箱", (880, 720)),
    "tiling_export": ("滑窗裁图  -  XCcv 百宝箱", (880, 720)),
    "video_frames": ("视频切分图片  -  XCcv 百宝箱", (880, 720)),
}


class ModelToolsWebWindow(WebShellMixin, QMainWindow):
    """模型工具卡片窗（对齐 Qt：四张卡 + 三个独立工具窗）。

    窗口骨架与通用 gui 钩子在共享件里；本壳只承载模型工具子窗与缺陷生成
    拉起，未承载的其他平台窗口类命令由桥后端统一回「不支持」。
    """

    def __init__(self, backend: BridgeBackend | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("XCcv 模型工具"))
        self.setWindowIcon(window_icon("tools.png"))
        self.resize(1180, 540)
        self.backend = backend or BridgeBackend()
        install_common_gui(self.backend, self)
        self.backend.install_gui({"tools.open_window": self._open_window})
        self.windows: dict[str, WebSubWindow] = {}
        self._init_web_shell(self.backend, "route=tools")

    def _open_window(self, args: dict) -> dict:
        tool = str(args.get("tool") or "")
        if tool == "defectgen":
            # 缺陷生成为既有独立平台（Qt 版同为 launch_platform 独立进程）；
            # 拉起失败回结构化错误供页面提示（不弹含糊 toast）
            from ..launcher import launch_platform

            try:
                launch_platform("defectgen")
            except Exception as exc:
                log.warning("缺陷生成平台拉起失败: %s", exc, exc_info=True)
                return {"opened": False, "error": str(exc)}
            return {"opened": True}
        if tool.startswith("toolbox:"):
            key = tool.split(":", 1)[1]
            spec = _TOOLBOX_VIEWS.get(key)
            if spec is None:
                return {"opened": False, "error": "未知数据工具"}
            title, size = spec
            registry_key = f"toolbox:{key}"

            def factory():
                return WebSubWindow(
                    backend=self.backend, title=title, icon="toolbox.png",
                    # 无 parent：顶级窗才有任务栏独立条目（对齐 Qt _ToolWindow）
                    route="tools", view="toolbox",
                    on_closed=lambda _k: self.windows.pop(registry_key, None),
                    size=size, query={"tool": key})

            return activate_or_open(self.windows, registry_key, factory)
        if tool not in _VIEWS:
            return {"opened": False, "error": "未知工具视图"}
        title, icon, size = _VIEWS[tool]

        def factory():
            return WebSubWindow(
                backend=self.backend, title=title, icon=icon,
                route="tools", view=tool,
                on_closed=lambda _key: self.windows.pop(tool, None), size=size)

        return activate_or_open(self.windows, tool, factory)

    def on_platform_message(self, args: list) -> None:
        tool = str(args[0]).strip() if args else ""
        if tool:
            self._open_window({"tool": tool})
            return
        self.show()
        self.raise_()
        self.activateWindow()

    def i18n_rebuild_blocked(self) -> bool:
        return bool(self.windows)

    def closeEvent(self, event):
        if self.windows:
            event.ignore()
            self.hide()
            return
        try:
            self.host.close()
        except Exception:
            log.warning("桥宿主关闭降级", exc_info=True)
        try:
            self.backend.shutdown()
        except Exception:
            log.warning("桥后端收尾降级", exc_info=True)
        super().closeEvent(event)


def main() -> None:
    from ..platform_entry import run_platform

    tool = sys.argv[1] if len(sys.argv) > 1 and (
        sys.argv[1] in _VIEWS
        or sys.argv[1] in ("toolbox:" + k for k in _TOOLBOX_VIEWS)
        or sys.argv[1] == "defectgen") else ""

    def build():
        window = ModelToolsWebWindow()
        if tool:
            QTimer.singleShot(0, lambda: window._open_window({"tool": tool}))
        return window

    run_platform("tools", "XCcv 模型工具", build, heavy=True)


if __name__ == "__main__":
    main()
