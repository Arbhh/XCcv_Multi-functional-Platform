"""测试平台 Web 承载窗口：入口形态与壳层零 ML 的契约。

本用例不导入 QtWebEngine（offscreen 下 QtWebEngineView 构建即挂起），
只锁静态事实：

- 入口映射：testing 走 Web 承载窗口，Qt 版为降级冻结的回退入口；
- 承载窗口不引入任何引擎模型链（推理全在 jobs 托管的引擎子进程里）；
- 界面线程钩子的域归属：通用 system.* 由共享件统一安装，窗口类 gui 命令
  只由所属壳承载，未承载的由桥后端统一回「不支持」。
"""

import os
import sys
import unittest
from pathlib import Path
from typing import ClassVar

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

_SHELLS = ("testing/testing_web_window.py",
           "training/training_web_window.py",
           "annotation/annotator_web_window.py",
           "main_web_window.py",
           "modeltools/modeltools_web_window.py")


class TestingEntryTest(unittest.TestCase):
    """入口形态：testing = Web 承载；testing_qt = 降级冻结回退。"""

    def test_run_py_entry_points_to_web_host(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("xccv_run", REPO / "run.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(mod.PLATFORMS["testing"],
                         "xccv.testing.testing_web_window")
        self.assertEqual(mod.PLATFORMS["testing_qt"],
                         "xccv.testing.testing_window")

    def test_launcher_entry_points_to_web_host(self):
        from xccv.launcher import PLATFORMS

        self.assertEqual(PLATFORMS["testing"][1],
                         "xccv.testing.testing_web_window")
        self.assertEqual(PLATFORMS["testing_qt"][1],
                         "xccv.testing.testing_window")

    def test_web_index_path_resolves_under_app_root(self):
        from xccv.app_paths import app_root
        from xccv.bridge.web_shell import web_index_path

        self.assertEqual(web_index_path(),
                         app_root() / "xccv" / "webapp" / "dist" / "index.html")


class ShellNoMlTest(unittest.TestCase):
    """壳层零 ML：承载窗口不得引入引擎模型链。"""

    _FORBIDDEN = (
        "from ..engine.models import",
        "from ..engine import models",
        "import torch",
        "from ..engine.tiled_infer import",
        "from ..engine.ov_runtime import",
        "from ..engine.trt_runtime import",
    )

    def test_web_window_imports_no_model_chain(self):
        src = (REPO / "xccv" / "testing" / "testing_web_window.py").read_text(
            encoding="utf-8")
        for frag in self._FORBIDDEN:
            self.assertNotIn(frag, src, f"承载窗口不应引入模型链：{frag}")

    def test_web_window_uses_session_via_bridge(self):
        """推理经桥后端落到常驻推理会话（jobs 托管的引擎子进程）；
        视图 + 桥通道装配统一走共享骨架（bridge/web_shell.WebShellMixin）。"""
        src = (REPO / "xccv" / "testing" / "testing_web_window.py").read_text(
            encoding="utf-8")
        self.assertIn("BridgeBackend", src)
        self.assertIn("WebShellMixin", src)
        self.assertIn('self._init_web_shell(self.backend, "route=testing")', src)


class GuiHooksTest(unittest.TestCase):
    """界面线程钩子的域归属（各域承载壳逐一检查）。

    - 通用 system.* 钩子由共享件 install_common_gui 统一安装，壳内不得
      另留私有副本；
    - 窗口类 gui 命令只由所属壳承载；宿主未承载的 gui 命令由桥后端回退
      到登记函数的「不支持」应答——壳不必再逐条改写别家域的命令。
    """

    _COMMON: ClassVar[set] = {"system.pick_dir", "system.pick_file",
                              "system.open_path", "system.reveal_path",
                              "system.launch_annotation", "system.launch_platform"}
    _OWNED: ClassVar[dict] = {
        "testing/testing_web_window.py": set(),
        "training/training_web_window.py": {"training.open_project_window",
                                            "training.open_compare_window"},
        "main_web_window.py": {"deploy.open_window", "deploy.island",
                               "flow.open_canvas"},
        "modeltools/modeltools_web_window.py": {"tools.open_window"},
    }

    @classmethod
    def _installed(cls, rel: str) -> set:
        """AST 静态读取壳内安装的 gui 钩子键（install_gui 字典键 +
        install_common_gui 代表的通用 system.* 六键）。"""
        import ast

        src = (REPO / "xccv" / rel).read_text(encoding="utf-8")
        installed: set = set()
        for node in ast.walk(ast.parse(src)):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "install_gui":
                for arg in node.args:
                    if isinstance(arg, ast.Dict):
                        installed.update(k.value for k in arg.keys
                                         if isinstance(k, ast.Constant))
            elif ((isinstance(func, ast.Attribute)
                   and func.attr == "install_common_gui")
                  or (isinstance(func, ast.Name)
                      and func.id == "install_common_gui")):
                installed.update(cls._COMMON)
        return installed

    def test_each_shell_hosts_exactly_its_own_hooks(self):
        for shell, owned in self._OWNED.items():
            self.assertEqual(self._installed(shell), owned | self._COMMON, shell)

    def test_every_window_opener_is_owned_by_a_shell(self):
        from xccv.bridge import catalog

        gui_cmds = {s.name for s in catalog.all_specs() if s.gui}
        hosted = set().union(*self._OWNED.values())
        self.assertEqual(gui_cmds - self._COMMON - hosted, set(),
                         "存在没有任何壳承载的窗口类 gui 命令")
        self.assertEqual(hosted - gui_cmds, set(),
                         "壳安装了桥目录里不存在的 gui 命令")

    def test_shells_keep_no_private_common_hooks(self):
        for shell in self._OWNED:
            src = (REPO / "xccv" / shell).read_text(encoding="utf-8")
            for frag in ("def _pick_dir", "def _pick_file", "def _open_path",
                         "def _reveal_path", "_unsupported_window"):
                self.assertNotIn(
                    frag, src, f"{shell} 不得另留通用钩子/不支持改写副本：{frag}")

    def test_backend_falls_back_for_unhosted_gui_command(self):
        """未承载的 gui 命令：桥后端回登记函数的不支持应答（带该命令族文案）。"""
        import threading

        from xccv.bridge import BridgeBackend
        from xccv.jobs import JobRunner

        session = type("_S", (), {
            "add_status_listener": staticmethod(lambda fn: (lambda: None)),
            "info": None, "active": False})()
        be = BridgeBackend(runner=JobRunner(mem_limit_mb=0), session=session)
        try:
            box, done = {}, threading.Event()

            def respond(env, box=box, done=done):
                box["env"] = env
                done.set()

            be.handle("r", "training.open_project_window", {"name": "p"}, respond)
            self.assertTrue(done.wait(5))
            self.assertFalse(box["env"]["ok"])
            self.assertEqual(box["env"]["error"]["code"], "unsupported")
            self.assertIn("项目窗", box["env"]["error"]["message"])
        finally:
            be.shutdown()


class ShellNavDisciplineTest(unittest.TestCase):
    """壳内导航纪律：web 化平台不得出现平台无关内容。"""

    def test_shell_disables_browser_context_menu(self):
        """QtWebEngine 默认右键菜单（Back/Reload/Save page 等）在壳内禁用——
        实现收敛于共享骨架 bridge/web_shell.py，各域承载壳经骨架装配。"""
        shell = (REPO / "xccv" / "bridge" / "web_shell.py").read_text(encoding="utf-8")
        self.assertIn("setContextMenuPolicy(Qt.NoContextMenu)", shell)
        for name in _SHELLS:
            src = (REPO / "xccv" / name).read_text(encoding="utf-8")
            self.assertIn("WebShellMixin", src, name)
            self.assertIn("_init_web_shell(", src, name)

    def test_shell_rejects_back_forward_navigation(self):
        """历史导航（右键 Back / Alt+← / 鼠标侧键）在页面层拒绝——
        防止壳内露出域导航卡片页等无关内容。页面纪律实现收敛于
        bridge/web_shell.py（各域承载壳共用，域壳间互不依赖）。"""
        shell = (REPO / "xccv" / "bridge" / "web_shell.py").read_text(encoding="utf-8")
        self.assertIn("NavigationTypeBackForward", shell)
        self.assertIn("acceptNavigationRequest", shell)

    def test_webapp_locks_route_inside_shell(self):
        """webapp 壳内路由锁：非本壳域路由一律原地校正回本壳主域（?route=
        锚定——training 壳回 training / testing 壳回 testing；主窗壳放开
        主界面路由集）；浏览器开发态不受影响。（二十轮主界面重做后平台
        壳按 initialRoute 单域锁死，主窗壳=isMainShell 放行 mainRoutes。）"""
        app = (REPO / "xccv" / "webapp" / "src" / "App.tsx").read_text(encoding="utf-8")
        self.assertIn("routeForRender", app)
        self.assertIn("navigate(homeRoute, true)", app)
        # 主窗壳路由集与平台壳单域锁同时在场
        self.assertIn("mainRoutes = ['', 'deploy', 'workbench', 'flow']", app)
        self.assertIn("isMainShell ? mainRoutes : inShell ? [initialRoute ?? '']", app)

    def test_bridge_core_self_heals(self):
        """桥核心自愈：invoke 超时 + 非 ready 触发重连（复盘双击失效教训）。"""
        core = (REPO / "xccv" / "webapp" / "src" / "bridge" / "core.ts").read_text(
            encoding="utf-8")
        self.assertIn("INVOKE_TIMEOUT_MS", core)
        self.assertIn("reconnect()", core)
        qt = (REPO / "xccv" / "webapp" / "src" / "bridge" / "qt.ts").read_text(
            encoding="utf-8")
        self.assertIn("this.hooks = hooks", qt)


if __name__ == "__main__":
    unittest.main()
