# -*- coding: utf-8 -*-
"""DefectAugmentStudio 缺陷生成窗口：creat_seg 移植的 Qt 壳。

- 后端：`xccv/defectgen/backend/app.py`（FastAPI，create_app）经 **uvicorn 子线程**
  托管，端口=动态分配（port=0 由 OS 分派），窗口关闭即 `should_exit` 停服——
  不驻留后台、不写死端口（与流程图编辑器同时打开无冲突）；
- 前端：QtWebEngine 内嵌 `http://127.0.0.1:<port>/`（本机回环；**不用
  webbrowser.open**）；
- QtWebEngine 必须在 QApplication 建立前导入（AA_ShareOpenGLContexts），
  与流程图 web 窗口同一纪律；关窗先销毁页面再退出（段错误防线）。
"""

import logging
log = logging.getLogger(__name__)
import os
import secrets
import threading

# QtWebEngine 初始化纪律（同 flowgraph_web_window）
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu")
from PyQt5.QtCore import Qt as _Qt  # noqa: E402
from PyQt5.QtWidgets import QApplication as _QApp  # noqa: E402

if _QApp.instance() is None:
    _QApp.setAttribute(_Qt.AA_ShareOpenGLContexts, True)
from PyQt5.QtCore import QTimer, QUrl  # noqa: E402
from PyQt5.QtWebEngineWidgets import QWebEnginePage, QWebEngineView  # noqa: E402,E501
from PyQt5.QtWidgets import QLabel, QMainWindow  # noqa: E402

from ..i18n import lang, localize_widget_tree, tr  # 壳层双语（web 层走 URL ?lang=en）


class _Page(QWebEnginePage):
    """页面：JS 报错进日志（内嵌浏览器无开发者工具，否则前端异常无从排查）。"""

    def javaScriptConsoleMessage(self, level, message, line, source):
        if level >= QWebEnginePage.WarningMessageLevel:
            from loguru import logger

            logger.warning("defectgen JS: {} ({}:{})", message, source, line)


# 固定优先端口：资产/历史存于浏览器 IndexedDB，按 origin（host:port）
# 分区——端口每次启动漂移会让 origin 变化，资产表现成"每次重进都为空"
#。优先绑定固定端口保持 origin 稳定；被占用时向后
# 顺延，全部失败才回退 OS 动态分配（该会话资产暂不可见，不影响功能）。
_DEFECTGEN_PORT_PREFERRED = 39771
# 本进程已分出、服务尚未退出的端口：探测绑定后立即释放，服务线程稍后才
# 真正监听——同进程连开两个窗口时第二个会探到同一端口（绑定失败）
_CLAIMED: set = set()
_CLAIM_LOCK = threading.Lock()


def _pick_port() -> int:
    import socket

    with _CLAIM_LOCK:
        for p in range(_DEFECTGEN_PORT_PREFERRED,
                       _DEFECTGEN_PORT_PREFERRED + 48):
            if p in _CLAIMED:
                continue
            s = socket.socket()
            try:
                s.bind(("127.0.0.1", p))
            except OSError:
                continue
            finally:
                s.close()
            _CLAIMED.add(p)
            return p
    return 0


def _release_port(port: int) -> None:
    with _CLAIM_LOCK:
        _CLAIMED.discard(port)


class _UvicornThread(threading.Thread):
    """uvicorn 服务线程：优先固定端口（资产持久化），失败回退动态端口；
    daemon=True 不阻退出。token=每会话令牌，None 关闭校验。"""

    def __init__(self, token: str | None = None):
        super().__init__(daemon=True, name="defectgen-uvicorn")
        self._token = token
        self._port = _pick_port()
        self.server = self._make_server(self._port, token)

    @staticmethod
    def _make_server(port: int, token: str | None = None):
        import uvicorn

        from .backend import app as backend_app

        # 令牌在监听开始前注入（监听后注入会有未授权窗口期）
        backend_app.set_session_token(token)
        return uvicorn.Server(uvicorn.Config(
            backend_app.create_app(), host="127.0.0.1", port=port,
            log_level="warning"))

    def run(self):
        try:
            try:
                self.server.run()
            except SystemExit:
                # 探测后、监听前被其它进程抢占（uvicorn 绑定失败即 sys.exit）：
                # 回退 OS 动态分配 port=0，服务照常可用
                if self._port and not self.server.should_exit:
                    _release_port(self._port)
                    self._port = 0
                    self.server = self._make_server(0, self._token)
                    self.server.run()
        finally:
            _release_port(self._port)

    def actual_port(self) -> int | None:
        """服务启动后取 OS 实际分派的端口（未就绪/已停返回 None）。"""
        try:
            servers = getattr(self.server, "servers", None)
            if servers:
                return int(servers[0].sockets[0].getsockname()[1])
        except Exception:  # noqa: BLE001
            return None
        return None


class DefectGenWindow(QMainWindow):
    """缺陷生成主窗口（QtWebEngine 内嵌本地服务）。"""

    tool_key = "defectgen"
    tool_title = "缺陷生成"

    def __init__(self, on_closed=None):
        super().__init__()
        self.on_closed = on_closed
        from PyQt5.QtGui import QIcon

        from ..ui_style import icon_path

        self.setWindowTitle(f"{tr(self.tool_title)}  -  XCcv DefectAugmentStudio")
        self.setWindowIcon(QIcon(str(icon_path("defectgen.png"))))
        self.resize(1360, 860)

        from .backend.app import session_token_enabled

        # 每会话令牌：默认开启，config.json session_token=false 可关闭
        self._token = secrets.token_urlsafe(24) if session_token_enabled() else None
        self._server = _UvicornThread(self._token)
        self._server.start()

        self.page = _Page(self)
        # 内嵌浏览器无下载栏：不接此信号 <a download> 导出会静默丢失
        self.page.profile().downloadRequested.connect(self._on_download)
        view = QWebEngineView(self)
        view.setPage(self.page)
        view.setContextMenuPolicy(_Qt.NoContextMenu)
        self.setCentralWidget(view)

        self.status = QLabel(tr("正在启动缺陷生成服务…"))
        self.status.setStyleSheet("padding:4px 10px; color:#64748b;")
        self.statusBar().addWidget(self.status, 1)

        # 轮询动态端口（uvicorn 启动完成回填 URL；200ms × 最多 150 次=30s）
        self._poll = QTimer(self)
        self._poll.timeout.connect(self._poll_port)
        self._poll.start(200)
        localize_widget_tree(self)  # 独立进程窗口自本地化

    # ---------- 端口回填 ----------
    def _poll_port(self):
        port = self._server.actual_port()
        if port is None:
            return
        self._poll.stop()
        self.port = port
        self.status.setText(
            f"{tr('服务已就绪：')}127.0.0.1:{port}{tr('（关闭窗口即停止）')}")
        # EN 模式经 URL 参数传语言（web 层脚本加载期即生效，早于 ES 模块）；
        # 会话令牌走 URL 片段——不进服务端日志，前端读取一次后自行清除
        lang_q = "?lang=en" if lang() == "en" else ""
        url = f"http://127.0.0.1:{port}/{lang_q}"
        if self._token:
            url += f"#token={self._token}"
        self.page.setUrl(QUrl(url))

    # ---------- 导出保存 ----------
    def _on_download(self, item):
        if item.page() is not self.page:
            return
        from PyQt5.QtWidgets import QFileDialog

        path, _ = QFileDialog.getSaveFileName(self, tr("保存文件"), item.path())
        if not path:
            item.cancel()
            return
        item.setPath(path)
        item.accept()
        self.status.setText(f"{tr('已保存：')}{path}")

    # ---------- 生命周期 ----------
    def closeEvent(self, ev):
        if self.on_closed:
            self.on_closed(self.tool_key)
        try:
            self.page.profile().downloadRequested.disconnect(self._on_download)
        except (TypeError, RuntimeError):
            pass
        # 停服（uvicorn 子线程随窗口结束，不驻留）
        try:
            self._server.server.should_exit = True
        except Exception:  # noqa: BLE001
            log.warning("缺陷样本服务停止信号发送失败", exc_info=True)
        # QtWebEngine 页面先于应用退出销毁（段错误防线，同 flowgraph_web_window）；
        # closeEvent 可能二次触发（窗口重复 close），已删对象静默跳过
        try:
            self.page.deleteLater()
        except RuntimeError:  # noqa: BLE001  页面已随视图销毁
            pass
        central = self.centralWidget()
        if central is not None:
            central.deleteLater()
        super().closeEvent(ev)


def build_window(on_closed=None):
    """主界面/launcher 工厂。"""
    return DefectGenWindow(on_closed=on_closed)


def main():
    import sys

    from ..platform_entry import run_platform

    run_platform("defectgen", "缺陷生成", build_window, heavy=False,
                 enable_logging=False)


if __name__ == "__main__":
    from ..platform_entry import early_splash

    early_splash("defectgen", "缺陷生成")
    main()



