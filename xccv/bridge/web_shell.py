"""Web 承载壳共享基建：窗口骨架、页面纪律与构建产物定位（各域承载壳与子窗共用）。

各域的 Web 承载窗口（QWebEngineView + QWebChannel 桥宿主）在此收敛公共件，
域壳之间不得互相导入——任一平台的模块损坏不得影响其他平台拉起
（launcher：任何平台出错都不影响主界面与其他平台）。

分层：本模块管「一个窗口怎么装」；多窗口与系统能力（独立子窗、已开激活、
平台拉起、通用 gui 钩子）在 bridge/web_platform.py。
"""

import logging
from pathlib import Path

# 导入方（各域承载壳）都在模块级先完成 QtWebEngine 初始化
# （QTWEBENGINE_CHROMIUM_FLAGS + AA_ShareOpenGLContexts），此处导入安全。
from PyQt5.QtCore import Qt, QUrl
from PyQt5.QtWebChannel import QWebChannel
from PyQt5.QtWebEngineWidgets import QWebEnginePage, QWebEngineView
from PyQt5.QtWidgets import QVBoxLayout, QWidget

from .qt_host import BridgeHost

log = logging.getLogger(__name__)

_WEB_INDEX = ("webapp", "dist", "index.html")


def web_index_path() -> Path:
    """Web 构建产物入口（缺失时由调用方给出构建指引）。

    包内相对 ``xccv/webapp/dist`` 优先（源码树/安装态同布局）；旧版根级
    ``webapp/dist`` 存在时回退兼容，二者均缺失时返回包内默认路径。
    """
    here = Path(__file__).resolve()
    packaged = here.parents[1].joinpath(*_WEB_INDEX)
    if packaged.is_file():
        return packaged
    from ..app_paths import app_root

    legacy = app_root().joinpath(*_WEB_INDEX)
    if legacy.is_file():
        return legacy
    return packaged


class WebShellPage(QWebEnginePage):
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


class WebShellMixin:
    """Web 承载窗口公共骨架：视图 + 页面纪律 + 桥通道装配 + 产物加载。

    承载窗（QMainWindow 子类）建好 backend 后调用一次
    ``_init_web_shell(backend, query)`` 即完成装配，属性面固定为
    backend / view / page / channel / host；壳只需再安装自己承载的 gui 钩子，
    未承载的 gui 命令由桥后端统一回「不支持」。
    """

    def _init_web_shell(self, backend, query: str, *,
                        close_on_page_close: bool = False) -> None:
        """装配承载视图并加载构建产物（缺失时抛 FileNotFoundError）。"""
        index = web_index_path()
        if not index.is_file():
            raise FileNotFoundError(
                f"未找到 Web 构建产物：{index}\n请先在 xccv\\webapp 目录执行 pnpm build")
        self.backend = backend
        # 壳内禁用 QtWebEngine 默认右键菜单（Back/Reload/Save page 等浏览器
        # 项与平台无关；刷新走页面自身入口）——web 化平台不得出现无关内容
        self.view = QWebEngineView(self)
        self.view.setContextMenuPolicy(Qt.NoContextMenu)
        self.page = WebShellPage(self.view)
        self.view.setPage(self.page)
        self.channel = QWebChannel(self.page)
        self.host = BridgeHost(backend, self)
        self.channel.registerObject("xccvBridge", self.host)
        # 必须把通道挂到页面上，页面才拿得到 window.qt.webChannelTransport
        # 与 qrc:///qtwebchannel/qwebchannel.js；漏了这步页面侧桥永远握手失败
        self.page.setWebChannel(self.channel)

        central = QWidget(self)
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.view)
        self.setCentralWidget(central)

        # file:// 承载：构建产物为相对路径的单文件经典脚本（见 vite.config.ts）
        url = QUrl.fromLocalFile(str(index))
        url.setQuery(query)
        self.view.load(url)
        # 页面加载成败进平台日志（空白页/渲染引擎异常的排障锚点）
        self.view.loadFinished.connect(self._on_web_load_finished)
        if close_on_page_close:
            # 页面 window.close() 关闭本窗（Qt 5.15 信号在 QWebEnginePage 上）
            self.page.windowCloseRequested.connect(self.close)

    def _on_web_load_finished(self, ok: bool) -> None:
        (log.info if ok else log.error)(
            "Web 页面加载%s：%s", "完成" if ok else "失败", self.view.url().toString())
