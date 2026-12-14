"""训练平台 Web 承载窗口：以 QtWebEngine 内嵌承载 Web 版训练平台。

与测试平台 Web 承载同构（见 testing/testing_web_window.py）：

- 以 QWebEngineView 承载 `xccv/webapp/dist/index.html?route=training`；
- 注册 QWebChannel 桥宿主（页面经 `xccvBridge` 上行 invoke、下行收 response/event）；
- 提供界面线程的 gui 钩子（选择文件夹/文件、系统打开），供桥后端调用。

窗口骨架与通用 gui 钩子在共享件里（bridge/web_shell.WebShellMixin、
bridge/web_platform.install_common_gui），本壳只声明训练平台自己承载的
窗口类 gui 命令（项目窗/实验对比窗）；未承载的其他平台命令由桥后端统一
回「不支持」。

训练不在本进程执行：页面经桥命令 training.start 落到 jobs 运行器托管的
引擎子进程（xccv.training.train_worker，协议 v1）——壳层进程不装载 torch。

运行：python -m xccv.training.training_web_window [项目名]
（主界面「最近项目」直达时经 argv 透传项目名，页面自动打开该项目窗。）
"""

if __name__ == "__main__":  # -m 直启先亮加载中界面，再做模块级导入
    from xccv.platform_entry import early_splash

    early_splash("training", "训练平台")

import logging
import os
import sys
import urllib.parse

# QtWebEngine 必须在 QApplication 创建前导入/初始化；
# 禁用 GPU 进程与沙箱，规避工控机 WDDM 下的初始化崩溃
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu")
from PyQt5.QtCore import QCoreApplication
from PyQt5.QtCore import Qt as _Qt
from PyQt5.QtWidgets import QApplication as _QApp

# 应用名按壳显式分离：QtWebEngine 数据目录随应用名隔离——多平台并发时
# 各用各的渲染引擎数据（默认同为 pythonw.exe 会共享目录，Chromium 单例
# 锁冲突导致并发实例白屏卡加载）
QCoreApplication.setApplicationName("XCcv-training-web")
if _QApp.instance() is None:
    _QApp.setAttribute(_Qt.AA_ShareOpenGLContexts, True)
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QMainWindow

from ..bridge.backend import BridgeBackend
from ..bridge.web_platform import WebSubWindow, activate_or_open, install_common_gui
from ..bridge.web_shell import WebShellMixin
from ..i18n import tr
from ..ui_widgets import window_icon

log = logging.getLogger(__name__)


class ProjectWebWindow(WebShellMixin, QMainWindow):
    """项目窗：每个项目一个独立顶级窗口（对齐 Qt ProjectWindow，可多开）。

    与列表窗（TrainingWebWindow）同进程，共享同一 BridgeBackend（桥命令、
    jobs 运行器与推理会话同源——Qt 版同为进程内共享）；页面按
    ?route=training&project=<名>&view=project 直接渲染项目视图。
    """

    def __init__(self, backend: BridgeBackend, project_name: str,
                 on_closed=None, parent=None):
        super().__init__(parent)
        self.project_name = project_name
        self.on_closed = on_closed    # (项目名,)：关闭时通知列表窗刷新
        self.setWindowTitle(f"{project_name}  -  {tr('训练平台')}")
        self.setWindowIcon(window_icon("training.png"))
        self.resize(1520, 940)
        # 项目窗页面的 window.close()（返回列表）→ 关闭本窗
        self._init_web_shell(
            backend,
            f"route=training&project={urllib.parse.quote(project_name)}&view=project",
            close_on_page_close=True)

    def closeEvent(self, event):
        try:
            self.host.close()   # 本窗通道收尾（backend 列表窗持有，此处不动）
        except Exception:
            log.warning("桥宿主关闭降级", exc_info=True)
        if self.on_closed is not None:
            try:
                self.on_closed(self.project_name)
            except Exception:
                log.warning("项目窗关闭回调降级", exc_info=True)
        super().closeEvent(event)


class TrainingWebWindow(WebShellMixin, QMainWindow):
    """训练平台 Web 版承载窗口。"""

    def __init__(self, backend: BridgeBackend | None = None,
                 project_name: str | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("XCcv 训练平台"))
        self.setWindowIcon(window_icon("training.png"))
        self.resize(1520, 940)
        self.project_name = (project_name or "").strip()
        self.project_windows: dict[str, ProjectWebWindow] = {}
        self.compare_windows: dict[str, WebSubWindow] = {}

        self.backend = backend or BridgeBackend()
        install_common_gui(self.backend, self)
        self.backend.install_gui({
            "training.open_project_window": self._open_project_window,
            "training.open_compare_window": self._open_compare_window,
        })
        self._init_web_shell(self.backend, "route=training")
        # 主界面「最近项目」直达（argv 项目名）：列表窗保持 + 另开独立项目窗
        # ——对齐 Qt TrainingWindow 的单实例直达（页内切换会使列表窗消失，
        # 与"项目窗与列表窗解耦分离互不干涉"的用户纪律相悖）
        if self.project_name:
            QTimer.singleShot(
                0, lambda: self._open_project_window({"name": self.project_name}))

    # ---- 项目窗（对齐 Qt：列表窗保持，每项目独立顶级窗可多开） ----
    def _open_project_window(self, args: dict) -> dict:
        """桥 gui 钩子：另开独立项目窗；已开则激活既有窗。"""
        name = str(args.get("name") or "").strip()
        if not name:
            return {"opened": False, "error": "项目名为空"}
        return activate_or_open(
            self.project_windows, name,
            lambda: ProjectWebWindow(
                backend=self.backend, project_name=name,
                on_closed=self._on_project_window_closed))

    def _on_project_window_closed(self, name: str) -> None:
        """项目窗关闭：摘除登记并广播刷新（列表窗页面据此重读项目列表）。"""
        self.project_windows.pop(name, None)
        try:
            self.backend.publish("training.projects_changed", {"name": name})
        except Exception:
            log.debug("项目窗关闭广播降级", exc_info=True)

    def _open_compare_window(self, args: dict) -> dict:
        """对比所选 → 独立实验对比窗（对齐 Qt CompareWindow，可多开）。"""
        project = str(args.get("project") or "").strip()
        dirs = [str(p) for p in (args.get("run_dirs") or []) if p]
        log.info("training.open_compare_window 钩子：project=%s runs=%s", project, len(dirs))
        if not project or len(dirs) < 2:
            return {"opened": False, "error": "需选择 2~3 条训练记录"}
        key = f"{project}|{','.join(dirs)}"

        def factory():
            return WebSubWindow(
                backend=self.backend,
                title=f"{tr('实验对比')}（{len(dirs)} {tr('条记录')}） - {tr('训练平台')}",
                # 无 parent：顶级窗才在任务栏有独立条目（对齐 Qt CompareWindow）
                icon="training.png", route="training", view="compare",
                on_closed=lambda _key: self.compare_windows.pop(key, None),
                size=(1200, 860),
                query={"project": project, "runs": ",".join(dirs)})

        result = activate_or_open(self.compare_windows, key, factory)
        log.info("training.open_compare_window 结果：%s windows=%s", result,
                 list(self.compare_windows))
        return result

    # ---- 单实例消息（主界面重复点击训练平台 / 最近项目直达转发） ----
    def on_platform_message(self, args: list) -> None:
        """对齐 Qt TrainingWindow：项目名 → 另开/激活项目窗；空 → 激活列表窗。

        本进程已活（列表窗或项目窗在跑）时，主界面的再次启动经
        single_instance 转发到这里——缺此钩子时点击表现为"无反应"。
        """
        name = str(args[0]).strip() if args else ""
        if name:
            self._open_project_window({"name": name})
            return
        self._show_list_window()

    def _show_list_window(self) -> None:
        """列表窗复活显示（被关闭后仅隐藏而非销毁，通道仍活着）。"""
        self.show()
        self.raise_()
        self.activateWindow()
        try:
            self.backend.publish("training.projects_changed", {"name": ""})
        except Exception:
            log.debug("列表复活广播降级", exc_info=True)

    # ---- 生命周期 ----
    def i18n_rebuild_blocked(self) -> bool:
        """项目窗开着（含训练在途）时重建列表窗会撕毁共享 backend：
        语言重开窗口后生效。"""
        return bool(self.project_windows or self.compare_windows) or self.backend.training_alive()

    def closeEvent(self, event):
        if self.project_windows or self.compare_windows:
            # 子窗开着时列表窗仅隐藏（不关通道不收尾）：单实例激活
            # 复活的是同一窗口对象——若在此 close 通道，复活后列表窗
            # 页面桥已死（僵尸窗，页面无响应）。对齐 Qt：close 不销毁。
            event.ignore()
            self.hide()
            return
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

    # argv[1] = 项目名（主界面「最近项目」直达透传；常规卡片启动无 argv）
    project_name = sys.argv[1] if len(sys.argv) > 1 else None

    def build():
        return TrainingWebWindow(project_name=project_name)

    run_platform("training", "训练平台", build, heavy=False)


if __name__ == "__main__":
    main()
