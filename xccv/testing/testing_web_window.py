"""测试平台 Web 承载窗口：以 QtWebEngine 内嵌承载 Web 版测试平台。

测试平台的界面由 `webapp/` 构建产物（`webapp/dist/`）提供，本窗口只做三件事：

- 以 QWebEngineView 承载 `webapp/dist/index.html?route=testing`；
- 注册 QWebChannel 桥宿主（页面经 `xccvBridge` 上行 invoke、下行收 response/event）；
- 提供界面线程的 gui 钩子（选择文件夹/文件、系统打开），供桥后端调用。

推理不在本进程执行：页面经桥命令落到常驻推理会话（`xccv/sessions`），
由 jobs 运行器托管的引擎子进程完成——壳层进程不装载 torch 全家。

运行：python -m xccv.testing.testing_web_window
"""

if __name__ == "__main__":  # -m 直启先亮加载中界面，再做下方模块级导入
    from xccv.platform_entry import early_splash

    early_splash("testing", "测试平台")

import logging
import os
from pathlib import Path

# QtWebEngine 必须在 QApplication 创建前导入/初始化；
# 禁用 GPU 进程与沙箱，规避工控机 WDDM 下的初始化崩溃
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu")
from PyQt5.QtCore import Qt as _Qt
from PyQt5.QtWidgets import QApplication as _QApp

if _QApp.instance() is None:
    _QApp.setAttribute(_Qt.AA_ShareOpenGLContexts, True)
from PyQt5.QtCore import QUrl
from PyQt5.QtWebChannel import QWebChannel
from PyQt5.QtWebEngineWidgets import QWebEnginePage, QWebEngineView
from PyQt5.QtWidgets import (
    QFileDialog,
    QMainWindow,
    QVBoxLayout,
    QWidget,
)

from ..app_paths import app_root
from ..bridge.backend import BridgeBackend
from ..bridge.qt_host import BridgeHost
from ..i18n import tr
from ..ui_widgets import window_icon

log = logging.getLogger(__name__)

_WEB_INDEX = ("webapp", "dist", "index.html")


def web_index_path() -> Path:
    """Web 构建产物入口（缺失时由调用方给出构建指引）。"""
    return app_root().joinpath(*_WEB_INDEX)


class _Page(QWebEnginePage):
    """页面控制台输出转平台日志（便于桌面端排障）；壳内导航纪律。"""

    def javaScriptConsoleMessage(self, level, message, line, source):
        if level >= QWebEnginePage.ErrorMessageLevel:
            log.error("Web 页面错误: %s (%s:%s)", message, source, line)
        elif level >= QWebEnginePage.WarningMessageLevel:
            log.warning("Web 页面警告: %s (%s:%s)", message, source, line)
        else:
            log.debug("Web 页面: %s", message)

    def acceptNavigationRequest(self, url, nav_type, is_main_frame):
        # 浏览器式历史导航（右键菜单 Back / Alt+← / 鼠标侧键）一律拒绝：
        # 壳内路由由 ?route= 锚定，退回历史会在壳内露出域导航卡片页等
        # 与平台无关的内容。刷新与首次加载不受限。
        if nav_type == QWebEnginePage.NavigationTypeBackForward:
            log.info("已拦截壳内历史导航（Back/Forward）: %s", url.toString())
            return False
        return super().acceptNavigationRequest(url, nav_type, is_main_frame)


class TestingWebWindow(QMainWindow):
    """测试平台 Web 版承载窗口。"""

    def __init__(self, backend: BridgeBackend | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("XCcv 测试平台"))
        self.setWindowIcon(window_icon("testing.png"))
        self.resize(1520, 940)

        self.backend = backend or BridgeBackend()
        self.backend.install_gui({
            "system.pick_dir": self._pick_dir,
            "system.pick_file": self._pick_file,
            "system.open_path": self._open_path,
            "system.reveal_path": self._reveal_path,
        })

        self.view = QWebEngineView(self)
        # 壳内禁用 QtWebEngine 默认右键菜单（Back/Reload/Save page 等浏览器
        # 项与平台无关；刷新走页面自身入口）——web 化平台不得出现无关内容
        self.view.setContextMenuPolicy(_Qt.NoContextMenu)
        self.page = _Page(self.view)
        self.view.setPage(self.page)
        self.channel = QWebChannel(self.page)
        self.host = BridgeHost(self.backend, self)
        self.channel.registerObject("xccvBridge", self.host)
        # 关键：把通道挂到页面上，页面才拿得到 window.qt.webChannelTransport
        # 与 qrc:///qtwebchannel/qwebchannel.js；漏了这步页面侧桥永远握手失败
        self.page.setWebChannel(self.channel)

        central = QWidget(self)
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.view)
        self.setCentralWidget(central)

        index = web_index_path()
        if not index.is_file():
            raise FileNotFoundError(
                "未找到 Web 构建产物："
                f"{index}\n请先在 webapp 目录执行 pnpm build")
        # file:// 承载：构建产物为相对路径的单文件经典脚本（见 vite.config.ts）
        url = QUrl.fromLocalFile(str(index))
        url.setQuery("route=testing")
        self.view.load(url)

    # ---- 界面线程钩子（桥后端 gui 命令：callable(args) -> dict） ----
    def _pick_dir(self, args: dict) -> dict:
        title = tr(str(args.get("title") or "选择文件夹"))
        start = str(args.get("path") or "")
        path = QFileDialog.getExistingDirectory(self, title, start)
        return {"path": path or ""}

    def _pick_file(self, args: dict) -> dict:
        kind = str(args.get("kind") or "weights")
        start = str(args.get("path") or "")
        if kind == "image":
            flt = f"{tr('图片')} (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)"
        elif kind == "flow":
            flt = f"{tr('流程文件')} (*.json)"
        else:
            flt = (f"{tr('模型与流程包')} "
                   "(*.pt *.pth *.engine *.ovir *.xvap *.onnx)")
        path, _ = QFileDialog.getOpenFileName(self, tr("选择文件"), start, flt)
        return {"path": path or ""}

    def _open_path(self, args: dict) -> dict:
        """用系统默认程序打开文件（右键「使用系统看图打开」）。

        os.startfile 是 Windows「ShellExecute 打开」语义（与资源管理器
        双击一致，按文件关联选程序），比 QDesktopServices.openUrl 少一层
        file:// URL 规范化，中文路径与无关联扩展名的失败面更小；失败时把
        异常类名回传前端（message.error 可见），不再静默。
        """
        raw = str(args.get("path") or "")
        if not raw:
            return {"opened": False, "error": "空路径"}
        import os as _os
        import sys as _sys

        if _sys.platform.startswith("win"):
            try:
                _os.startfile(raw)
                return {"opened": True}
            except OSError as exc:
                log.warning("startfile 打开失败: %s (%s)", raw, exc)
                return {"opened": False, "error": type(exc).__name__}
        from PyQt5.QtGui import QDesktopServices

        ok = QDesktopServices.openUrl(QUrl.fromLocalFile(raw))
        return {"opened": bool(ok)}

    def _reveal_path(self, args: dict) -> dict:
        """在文件管理器中定位文件（explorer /select；跨平台降级为打开父目录）。"""
        raw = str(args.get("path") or "")
        if not raw:
            return {"opened": False}
        import subprocess
        import sys

        from PyQt5.QtGui import QDesktopServices

        target = Path(raw)
        if sys.platform.startswith("win"):
            subprocess.Popen(["explorer", "/select,", str(target)])
            return {"opened": True}
        parent = target.parent if target.is_file() else target
        ok = QDesktopServices.openUrl(QUrl.fromLocalFile(str(parent)))
        return {"opened": bool(ok)}

    # ---- 生命周期 ----
    def i18n_rebuild_blocked(self) -> bool:
        """批量/复盘/比对在途时重建会撕毁在途请求：语言重开窗口后生效。"""
        return bool(self.backend.batch_alive() or self.backend.review_alive()
                    or self.backend.compare_alive())

    def closeEvent(self, event):
        try:
            self.host.close()
        except Exception:   # 关闭幂等：重复关闭不抛
            log.warning("桥宿主关闭降级", exc_info=True)
        try:
            self.backend.shutdown()
        except Exception:
            log.warning("桥后端收尾降级", exc_info=True)
        super().closeEvent(event)


def main() -> None:
    from ..platform_entry import run_platform

    def build():
        return TestingWebWindow()

    run_platform("testing", "测试平台", build, heavy=False)


if __name__ == "__main__":
    main()
