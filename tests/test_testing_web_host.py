"""测试平台 Web 承载窗口：入口形态与壳层零 ML 的契约。

本用例不导入 QtWebEngine（offscreen 下 QtWebEngineView 构建即挂起），
只锁三项静态事实：

- 入口映射：testing 走 Web 承载窗口，Qt 版为降级冻结的回退入口；
- 承载窗口不引入任何引擎模型链（推理全在 jobs 托管的引擎子进程里）；
- 承载窗口的界面线程钩子覆盖桥目录里全部 gui 命令。
"""

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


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
        from xccv.testing.testing_web_window import web_index_path

        self.assertEqual(web_index_path(),
                         app_root() / "webapp" / "dist" / "index.html")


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
        """推理经桥后端落到常驻推理会话（jobs 托管的引擎子进程）。"""
        src = (REPO / "xccv" / "testing" / "testing_web_window.py").read_text(
            encoding="utf-8")
        self.assertIn("BridgeBackend", src)
        self.assertIn("BridgeHost", src)
        self.assertIn("QWebChannel", src)


class GuiHooksTest(unittest.TestCase):
    """界面线程钩子须覆盖桥目录里全部 gui 命令。"""

    def test_hooks_cover_all_gui_commands(self):
        import ast

        from xccv.bridge import catalog  # 导入即登记命令

        gui_cmds = {s.name for s in catalog.all_specs() if s.gui}
        self.assertTrue(gui_cmds, "桥目录应有 gui 命令")

        src = (REPO / "xccv" / "testing" / "testing_web_window.py").read_text(
            encoding="utf-8")
        tree = ast.parse(src)
        installed: set = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not (isinstance(node.func, ast.Attribute)
                    and node.func.attr == "install_gui"):
                continue
            for arg in node.args:
                if isinstance(arg, ast.Dict):
                    for key in arg.keys:
                        if isinstance(key, ast.Constant):
                            installed.add(key.value)
        missing = gui_cmds - installed
        self.assertEqual(missing, set(), f"gui 命令缺少界面线程钩子：{missing}")


class ShellNavDisciplineTest(unittest.TestCase):
    """壳内导航纪律：web 化平台不得出现平台无关内容。"""

    def test_shell_disables_browser_context_menu(self):
        """QtWebEngine 默认右键菜单（Back/Reload/Save page 等）在壳内禁用。"""
        src = (REPO / "xccv" / "testing" / "testing_web_window.py").read_text(
            encoding="utf-8")
        self.assertIn("setContextMenuPolicy(_Qt.NoContextMenu)", src)

    def test_shell_rejects_back_forward_navigation(self):
        """历史导航（右键 Back / Alt+← / 鼠标侧键）在页面层拒绝——
        防止壳内露出域导航卡片页等无关内容。"""
        src = (REPO / "xccv" / "testing" / "testing_web_window.py").read_text(
            encoding="utf-8")
        self.assertIn("NavigationTypeBackForward", src)
        self.assertIn("acceptNavigationRequest", src)

    def test_webapp_locks_route_inside_shell(self):
        """webapp 壳内路由锁：非 testing 路由一律原地校正回 testing，
        域导航卡片页（Home）在壳内不可达；浏览器开发态不受影响。"""
        app = (REPO / "webapp" / "src" / "App.tsx").read_text(encoding="utf-8")
        self.assertIn("routeForRender", app)
        self.assertIn("navigate('testing', true)", app)

    def test_bridge_core_self_heals(self):
        """桥核心自愈：invoke 超时 + 非 ready 触发重连（复盘双击失效教训）。"""
        core = (REPO / "webapp" / "src" / "bridge" / "core.ts").read_text(
            encoding="utf-8")
        self.assertIn("INVOKE_TIMEOUT_MS", core)
        self.assertIn("reconnect()", core)
        qt = (REPO / "webapp" / "src" / "bridge" / "qt.ts").read_text(
            encoding="utf-8")
        self.assertIn("this.hooks = hooks", qt)


if __name__ == "__main__":
    unittest.main()
