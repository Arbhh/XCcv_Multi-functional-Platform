"""推理服务 Web 子窗宿主：灵动岛 + 托盘最小化（对齐 Qt ServiceWindow）。

行为基准 = deploy_platform.ServiceWindow（deploy_qt 路径）：
- 灵动岛（island.ServiceIsland）挂在服务子窗宿主，开关持久化
  platform_data/ui_prefs.json 的 island_enabled（与 deploy.status
  下发的同源布尔一致）；
- 窗口关闭 = 缩到托盘 + 气泡提示（推理服务继续运行）；托盘菜单 =
  显示 / 灵动岛开关 / 停止推理服务 / 退出（退出前同步停服）；
- 停止服务走桥 deploy.stop 同链路（状态反馈、宽限轮询与 terminate
  兜底全部在后端生效）。

零 ML 纪律：只依赖桥后端 / island / service_health，不 import torch。
"""

if __name__ == "__main__":  # -m 直启先亮加载中界面，再做模块级导入
    from xccv.platform_entry import early_splash

    early_splash("deploy", "XCcv 推理服务")

import json
import logging

from PyQt5.QtCore import QCoreApplication
from PyQt5.QtWidgets import (
    QAction,
    QMenu,
    QSystemTrayIcon,
)

# 应用名按壳分离：QtWebEngine 数据目录随应用名隔离，多平台并发不抢单例锁
QCoreApplication.setApplicationName("XCcv-service-web")

from ..app_paths import app_root
from ..bridge.web_platform import WebSubWindow
from ..i18n import tr
from ..ui_widgets import window_icon

log = logging.getLogger(__name__)

_PREFS_PATH = app_root() / "platform_data" / "ui_prefs.json"


def island_enabled_pref() -> bool:
    try:
        return bool(json.loads(_PREFS_PATH.read_text(encoding="utf-8"))
                    .get("island_enabled", True))
    except (OSError, ValueError):
        return True


def save_island_pref(enabled: bool) -> None:
    try:
        prefs = (json.loads(_PREFS_PATH.read_text(encoding="utf-8"))
                 if _PREFS_PATH.is_file() else {})
    except (OSError, ValueError):
        prefs = {}
    prefs["island_enabled"] = bool(enabled)
    try:
        _PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
        _PREFS_PATH.write_text(
            json.dumps(prefs, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        log.warning("灵动岛开关持久化失败", exc_info=True)


class ServiceWebWindow(WebSubWindow):
    """推理服务子窗（宿主=主界面 Web 壳）：承载灵动岛与托盘最小化。"""

    def __init__(self, backend, poller, parent=None, on_closed=None):
        super().__init__(
            backend, title=tr("XCcv 推理服务"), icon="deploy.png",
            route="deploy", view="service", parent=parent,
            on_closed=on_closed, size=(1080, 720))
        self._poller = poller
        self._force_quit = False
        self._tray = None
        self._island = None
        self._build_tray()
        self._sync_island(island_enabled_pref())

    # ---- 灵动岛 ----
    def island_on(self) -> bool:
        return self._island is not None

    def _destroy_island_runtime(self) -> None:
        """销毁运行时悬浮窗实例，不写用户开关偏好。"""
        if self._island is None:
            return
        island, self._island = self._island, None
        try:
            island.close()
        finally:
            island.deleteLater()

    def _sync_island(self, enabled: bool) -> None:
        if enabled and self._island is None:
            from ..island import ServiceIsland

            self._island = ServiceIsland(self._poller, parent=self)
            # 「部署平台」按钮 → 激活本窗并让页面回到部署卡片墙（原主窗跳转语义）
            self._island.open_deploy_requested.connect(self._open_deploy)
            self._island.show()
        elif not enabled:
            self._destroy_island_runtime()
        save_island_pref(enabled)
        self._sync_island_action()

    def _open_deploy(self) -> None:
        try:
            self.backend.publish("system.navigate", {"route": "deploy"})
        except Exception:
            log.warning("部署页导航广播失败", exc_info=True)
        self._restore()

    # ---- 停止服务（桥同链路；_real_quit 前同步停服）----
    def _stop_service(self, *_args) -> None:
        from ..bridge.handlers import deploy as deploy_cmd

        try:
            deploy_cmd.deploy_stop(self.backend, {})
        except Exception:
            log.warning("停止推理服务失败", exc_info=True)

    def _real_quit(self, *_args) -> None:
        # QAction.triggered(bool) 会传 checked 参数——槽必须兼容（否则
        # PyQt 静默丢信号，"退出"点击无反应）
        self._stop_service()
        self._force_quit = True
        # 悬浮窗必须随服务窗一起退出：Qt.Tool|StaysOnTopHint 的顶层子窗
        # 不会随父窗 close 自动销毁（实测：退出后胶囊仍在）；
        # 只销毁运行时实例，不写用户开关偏好
        self._destroy_island_runtime()
        if self._tray is not None:
            self._tray.hide()
        self.close()

    # ---- 托盘 ----
    def _build_tray(self) -> None:
        icon = window_icon("deploy.png")
        self._tray = QSystemTrayIcon(icon, self)
        self._tray.setToolTip(tr("XCcv 推理服务（服务继续运行）"))
        # 菜单必须挂在实例上：QSystemTrayIcon 不接管所有权，局部变量退出
        # _build_tray 后被回收 → triggered 信号失效（退出点击无反应）
        menu = QMenu(self)
        self._tray_menu = menu
        self._act_show = QAction(menu)
        self._act_show.triggered.connect(self._restore)
        self._act_island = QAction(menu)
        self._act_island.triggered.connect(self._toggle_island_from_tray)
        self._act_stop = QAction(menu)
        self._act_stop.triggered.connect(self._stop_service)
        self._act_quit = QAction(menu)
        self._act_quit.triggered.connect(self._real_quit)
        menu.addAction(self._act_show)
        menu.addAction(self._act_island)
        menu.addSeparator()
        menu.addAction(self._act_stop)
        menu.addAction(self._act_quit)
        # 菜单每次弹出都按当前语言重设全部文本（语言切换后不再残留旧语言）；
        # 只重设灵动岛一项是不够的（实测漏项）
        menu.aboutToShow.connect(self._refresh_tray_texts)
        self._refresh_tray_texts()
        self._tray.setContextMenu(menu)
        self._tray.activated.connect(self._on_tray_activated)
        self._tray.show()

    def _refresh_tray_texts(self) -> None:
        """托盘四项+提示按运行时语言刷新（QAction 文本不在创建时冻结）。"""
        self._tray.setToolTip(tr("XCcv 推理服务（服务继续运行）"))
        self._act_show.setText(tr("显示推理服务窗"))
        self._act_stop.setText(tr("停止推理服务"))
        self._act_quit.setText(tr("退出推理服务窗（服务同步停止）"))
        self._sync_island_action()

    def _toggle_island_from_tray(self, *_args) -> None:
        self._sync_island(not self.island_on())

    def _on_tray_activated(self, reason) -> None:
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self._restore()

    def _restore(self, *_args) -> None:
        from PyQt5.QtCore import Qt as _Qt

        self.setWindowState((self.windowState() & ~_Qt.WindowMinimized)
                            | _Qt.WindowActive)
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _sync_island_action(self) -> None:
        self._act_island.setText(
            tr("显示灵动岛") if not self.island_on() else tr("隐藏灵动岛"))

    def closeEvent(self, event):
        from PyQt5.QtWidgets import QSystemTrayIcon as _STI

        tray_ok = self._tray is not None and _STI.isSystemTrayAvailable()
        if self._force_quit or not tray_ok:
            if not self._force_quit:
                self._stop_service()   # 无托盘环境的直接关闭：补停服
            self._destroy_island_runtime()   # 兜底：任何真关窗路径都清悬浮窗
            # 必须走 WebSubWindow.closeEvent：关桥宿主 + 清理宿主的 windows
            # 注册表（之前 force-quit 直接 event.accept() 绕过 on_closed，
            # 留下"已退出但仍被当作存活实例"的僵尸绑定）
            super().closeEvent(event)
            return
        # 默认行为：关闭 = 缩到托盘（推理服务与灵动岛继续运行）
        event.ignore()
        self.hide()
        self._tray.showMessage(
            tr("XCcv 推理服务"),
            tr("已最小化到系统托盘，推理服务继续运行。\n双击托盘图标恢复窗口。"),
            _STI.Information, 3000)


def main() -> None:
    """独立入口（run.py service 键仍指向无头服务；本入口供调试直启）。"""
    from PyQt5.QtWidgets import QMainWindow, QVBoxLayout, QWidget

    from ..bridge.backend import BridgeBackend
    from ..platform_entry import run_platform
    from ..service_health import ServiceHealthPoller

    def build():
        host = QMainWindow()
        host.setWindowTitle(tr("XCcv 推理服务"))
        host.setWindowIcon(window_icon("deploy.png"))
        host.resize(1080, 720)
        backend = BridgeBackend()
        poller = ServiceHealthPoller(host)
        poller.start()
        win = ServiceWebWindow(backend, poller, parent=None, on_closed=None)
        central = QWidget(host)
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        host.setCentralWidget(central)
        win.show()
        return host

    run_platform("service_window", "XCcv 推理服务", build, heavy=False)


if __name__ == "__main__":
    main()
