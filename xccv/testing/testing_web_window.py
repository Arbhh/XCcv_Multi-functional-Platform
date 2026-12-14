"""测试平台 Web 承载窗口：以 QtWebEngine 内嵌承载 Web 版测试平台。

测试平台的界面由 `xccv/webapp/` 构建产物（`xccv/webapp/dist/`）提供，本窗口只做三件事：

- 以 QWebEngineView 承载 `xccv/webapp/dist/index.html?route=testing`；
- 注册 QWebChannel 桥宿主（页面经 `xccvBridge` 上行 invoke、下行收 response/event）；
- 提供界面线程的 gui 钩子（选择文件夹/文件、系统打开），供桥后端调用。

窗口骨架（视图 + 页面纪律 + 桥通道装配）与通用 gui 钩子都在共享件里
（bridge/web_shell.WebShellMixin、bridge/web_platform.install_common_gui），
本壳只声明自己的路由；未承载的其他平台窗口类 gui 命令由桥后端统一回
「不支持」。

推理不在本进程执行：页面经桥命令落到常驻推理会话（`xccv/sessions`），
由 jobs 运行器托管的引擎子进程完成——壳层进程不装载 torch 全家。

运行：python -m xccv.testing.testing_web_window
"""

if __name__ == "__main__":  # -m 直启先亮加载中界面，再做模块级导入
    from xccv.platform_entry import early_splash

    early_splash("testing", "测试平台")

import logging
import os

# QtWebEngine 必须在 QApplication 创建前导入/初始化；
# 禁用 GPU 进程与沙箱，规避工控机 WDDM 下的初始化崩溃
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu")
from PyQt5.QtCore import QCoreApplication
from PyQt5.QtCore import Qt as _Qt
from PyQt5.QtWidgets import QApplication as _QApp

# 应用名按壳显式分离：QtWebEngine 数据目录随应用名隔离——多平台并发时
# 各用各的渲染引擎数据（默认同为 pythonw.exe 会共享目录，Chromium 单例
# 锁冲突导致并发实例白屏卡加载）
QCoreApplication.setApplicationName("XCcv-testing-web")
if _QApp.instance() is None:
    _QApp.setAttribute(_Qt.AA_ShareOpenGLContexts, True)
from PyQt5.QtWidgets import QMainWindow

from ..bridge.backend import BridgeBackend
from ..bridge.web_platform import install_common_gui
from ..bridge.web_shell import WebShellMixin
from ..i18n import tr
from ..ui_widgets import window_icon

log = logging.getLogger(__name__)


class TestingWebWindow(WebShellMixin, QMainWindow):
    """测试平台 Web 版承载窗口。"""

    def __init__(self, backend: BridgeBackend | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("XCcv 测试平台"))
        self.setWindowIcon(window_icon("testing.png"))
        self.resize(1520, 940)
        self.backend = backend or BridgeBackend()
        install_common_gui(self.backend, self)
        self._init_web_shell(self.backend, "route=testing")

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
