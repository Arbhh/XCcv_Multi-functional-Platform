"""主界面 Web 承载窗口：全平台分发枢纽 + 部署平台页内嵌。

对齐 Qt 主界面（xccv/app.py HomeWindow）的窗口模型：
- route 空：AI 分发页（卡片 → system.launch_platform 拉起各平台
  独立进程）；部署平台页 route=deploy 页内嵌入主窗（部署不再单独
  开 Web 窗，十九轮口径）；service/models/csharp 子窗仍为独立顶级窗。
- 单实例钩子 on_platform_message：流程文件 → 流程图页；部署视图名 →
  直开对应子窗；其余 → 激活主窗。
- 主窗关闭仅隐藏（子窗仍在跑时），避免单实例复活成"桥已死"僵尸窗。
"""

if __name__ == "__main__":  # -m 直启先亮加载中界面，再做模块级导入
    from xccv.platform_entry import early_splash

    early_splash("main", "主界面")

import logging
import os
import sys
from pathlib import Path

# QtWebEngine 须在 QApplication 创建前初始化；禁用 GPU/沙箱规避工控机崩溃
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu")
from PyQt5.QtCore import QCoreApplication
from PyQt5.QtWidgets import QMainWindow

# 应用名按壳分离：QtWebEngine 数据目录随应用名隔离，多平台并发不抢单例锁
QCoreApplication.setApplicationName("XCcv-main-web")
from .bridge.backend import BridgeBackend
from .bridge.web_platform import (
    WebSubWindow,
    activate_or_open,
    install_common_gui,
)
from .bridge.web_shell import WebShellMixin
from .i18n import tr
from .ui_widgets import window_icon

log = logging.getLogger(__name__)

_DEPLOY_VIEWS = {
    "service": ("XCcv 推理服务", "deploy.png", (1080, 720)),
    "models": ("XCcv 模型加载", "model_load.png", (980, 640)),
    "csharp": ("XCcv C# 测试", "csharp_demo.png", (760, 520)),
}
_FLOW_SUFFIXES = (".json", ".xvap")


class MainWebWindow(WebShellMixin, QMainWindow):
    """主界面 Web 壳（分发枢纽）：home 卡片分发 + 部署页内嵌。

    窗口骨架与通用 gui 钩子在共享件里；本壳只承载部署子窗/灵动岛与
    流程画布窗，未承载的其他平台窗口类命令由桥后端统一回「不支持」。
    """

    def __init__(self, backend: BridgeBackend | None = None, route: str = "",
                 view: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("XC视觉多功能平台"))
        self.setWindowIcon(window_icon("app.png"))
        self.resize(1280, 780)
        self.backend = backend or BridgeBackend()
        install_common_gui(self.backend, self)
        self.backend.install_gui({
            "deploy.open_window": self._open_deploy_window,
            "deploy.island": self._toggle_island,
            # 流程画布窗：主窗壳真实现（「编辑流程」入口）
            "flow.open_canvas": self._open_canvas,
        })
        self.windows: dict[str, WebSubWindow] = {}
        self._poller = None   # ServiceHealthPoller（服务子窗灵动岛共享）

        query = f"route={route}"
        if view:
            query += f"&view={view}"
        self._init_web_shell(self.backend, query)

    # ---- 部署子窗（service 子窗带灵动岛 + 托盘）----
    def _ensure_poller(self):
        if self._poller is None:
            from .service_health import ServiceHealthPoller

            self._poller = ServiceHealthPoller(self)
            self._poller.start()
        return self._poller

    def _open_deploy_window(self, args: dict) -> dict:
        view = str(args.get("view") or "")
        log.info("deploy.open_window 钩子：view=%s", view)
        if view not in _DEPLOY_VIEWS:
            return {"opened": False, "error": "未知部署视图"}
        title, icon, size = _DEPLOY_VIEWS[view]

        def factory():
            if view == "service":
                from .deploy.service_window import ServiceWebWindow

                # 无 parent：顶级窗才在任务栏有独立条目（对齐 Qt 子窗口径）
                return ServiceWebWindow(
                    self.backend, self._ensure_poller(),
                    on_closed=lambda _key: self.windows.pop(view, None))
            return WebSubWindow(
                backend=self.backend, title=title, icon=icon,
                route="deploy", view=view,
                on_closed=lambda _key: self.windows.pop(view, None), size=size)

        return activate_or_open(self.windows, view, factory)

    def _toggle_island(self, args: dict) -> dict:
        enabled = bool(args.get("enabled"))
        win = self.windows.get("service")
        if win is not None and hasattr(win, "_sync_island"):
            win._sync_island(enabled)
        else:
            from .deploy.service_window import save_island_pref

            save_island_pref(enabled)
        return {"ok": True, "enabled": enabled}

    def _open_canvas(self, args: dict) -> dict:
        """flow.open_canvas 钩子：打开/复用 HTML 流程画布窗。

        镜像 flow_platform._edit_flow：惰性 FlowGraphWebWindow（QtWebEngine），
        读流程 JSON（.xvap 先物化）载入画布，窗口经 self.windows 复用。
        """
        p = Path(str(args.get("flow_path") or ""))
        if not p.is_file():
            return {"opened": False, "error": "流程文件不存在"}
        from .modeltools.flow_web import load_flow_any

        try:
            path, flow = load_flow_any(p)
        except Exception as e:  # noqa: BLE001  打开失败回传页面可见错误
            log.warning("流程载入失败：%s (%s)", p, e)
            return {"opened": False, "error": f"流程读取失败：{e}"}
        win = self.windows.get("canvas")
        if win is None:
            from .modeltools.flowgraph_web_window import FlowGraphWebWindow

            win = FlowGraphWebWindow(
                on_closed=lambda _key: self.windows.pop("canvas", None))
            self.windows["canvas"] = win
        win.current_path = path
        win.load_flow_payload(flow, path.name)
        win.show()
        win.raise_()
        win.activateWindow()
        return {"opened": True, "already": self.windows.get("canvas") is win}

    # ---- 单实例跳转落点 ----
    def on_platform_message(self, args: list) -> None:
        for a in args or []:
            s = str(a).strip()
            if s == "deploy":
                self.backend.publish("system.navigate", {"route": "deploy"})
                continue
            if s in _DEPLOY_VIEWS:
                self._open_deploy_window({"view": s})
                continue
            p = Path(s)
            if p.suffix.lower() in _FLOW_SUFFIXES and p.is_file():
                # 流程文件 → 流程图页载入（批次 3 页承接 payload）
                self.backend.publish(
                    "system.navigate", {"route": "flow", "flow": s})
                continue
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
    from .platform_entry import run_platform

    # argv 解析（run.py/launcher 直达参数）：空=AI 分发页（webapp 主路由
    # 为空串）；deploy=部署页；视图名=部署页并直开对应子窗；流程文件路径
    # 由单实例转发链路承接。
    route, view = "", ""
    if len(sys.argv) > 1:
        first = sys.argv[1].strip()
        if first == "deploy":
            route = "deploy"
        elif first in _DEPLOY_VIEWS:
            route, view = "deploy", first

    def build():
        return MainWebWindow(route=route, view=view)

    # 主界面单实例（跳转落点）：already_running/register 由 run_platform
    # 统一承担（key=main 与 Qt 主窗 app.main 同口径）。
    run_platform("main", tr("XC视觉多功能平台"), build, heavy=True)


if __name__ == "__main__":
    main()
