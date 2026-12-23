"""测试平台入口与 gui 命令承载契约（桌面壳形态）。

只锁静态事实与后端行为，不启动任何窗口：

- 入口映射：testing 由桌面壳承载（run.py SHELL_PLATFORMS / launcher.SHELL_KEYS），
  无头服务（service）是唯一解释器回退键；
- gui 命令承载完备：每个窗口类命令要么由桌面壳前端承接（shell/tauriGui.ts），
  要么由无头桥宿主承接（bridge/host_gui.py），未承载的由桥后端统一回
  「不支持」；
- webapp 壳内路由锁与桥核心自愈的静态事实。
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load_run_py():
    import importlib.util

    spec = importlib.util.spec_from_file_location("xccv_run", REPO / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestingEntryTest(unittest.TestCase):
    """入口形态：testing 由桌面壳承载；无头服务是唯一解释器回退键。"""

    def test_run_py_entry_points_to_shell(self):
        mod = _load_run_py()
        self.assertEqual(mod.SHELL_PLATFORMS["testing"], "testing")
        self.assertEqual(mod.PLATFORMS, {"service": "xccv.service.main"})
        self.assertNotIn("testing", mod.PLATFORMS)

    def test_launcher_entry_points_to_shell(self):
        from xccv.launcher import PLATFORM_DEFAULT_ARGS, SHELL_KEYS

        self.assertIn("testing", SHELL_KEYS)
        self.assertIn("deploy", PLATFORM_DEFAULT_ARGS)
        self.assertEqual(PLATFORM_DEFAULT_ARGS["model_load"],
                         ["deploy", "models"])


class GuiHooksTest(unittest.TestCase):
    """gui 命令承载完备性：桌面壳前端与无头桥宿主二选一承接。

    - 桌面壳承接需要原生窗口/对话框的命令（shell/tauriGui.ts 的
      SHELL_COMMANDS）；
    - 无头宿主承接不依赖窗口的命令（bridge/host_gui.py 的 install_host_gui）；
    - 未承载的 gui 命令由桥后端回登记函数的「不支持」应答（带该命令族文案）。
    """

    def _shell_command_keys(self) -> set:
        import re

        src = (REPO / "xccv" / "webapp" / "src" / "shell" / "tauriGui.ts").read_text(
            encoding="utf-8")
        block = src.split("const SHELL_COMMANDS", 1)[-1].split("\n}", 1)[0]
        return set(re.findall(r"'([a-z]+\.[a-z_]+)':", block))

    def _host_gui_keys(self) -> set:
        src = (REPO / "xccv" / "bridge" / "host_gui.py").read_text(encoding="utf-8")
        installed = set()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "install_gui":
                for arg in node.args:
                    if isinstance(arg, ast.Dict):
                        installed.update(k.value for k in arg.keys
                                         if isinstance(k, ast.Constant))
        return installed

    def test_every_gui_command_is_hosted(self):
        from xccv.bridge import catalog

        gui_cmds = {s.name for s in catalog.all_specs() if s.gui}
        hosted = self._shell_command_keys() | self._host_gui_keys()
        self.assertEqual(gui_cmds - hosted, set(),
                         "存在没有任何宿主承接的 gui 命令")
        self.assertEqual(hosted - gui_cmds, set(),
                         "宿主安装了桥目录里不存在的 gui 命令")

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
            self.assertTrue(any(word in box["env"]["error"]["message"]
                                for word in ("项目窗", "project window")))
        finally:
            be.shutdown()


class ShellNavDisciplineTest(unittest.TestCase):
    """壳内导航纪律与桥核心自愈（webapp 静态事实）。"""

    def test_webapp_locks_route_inside_shell(self):
        """webapp 壳内路由锁：非本壳域路由一律原地校正回本壳主域（?route=
        锚定——平台壳单域锁死，主窗壳=isMainShell 放行 mainRoutes）。"""
        app = (REPO / "xccv" / "webapp" / "src" / "App.tsx").read_text(encoding="utf-8")
        self.assertIn("routeForRender", app)
        self.assertIn("navigate(homeRoute, true)", app)
        self.assertIn("mainRoutes = ['', 'deploy', 'workbench', 'flow']", app)
        self.assertIn("isMainShell ? mainRoutes : inShell ? [initialRoute ?? '']", app)

    def test_bridge_core_self_heals(self):
        """桥核心自愈：invoke 超时 + 非 ready 触发重连（复盘双击失效教训）。"""
        core = (REPO / "xccv" / "webapp" / "src" / "bridge" / "core.ts").read_text(
            encoding="utf-8")
        self.assertIn("INVOKE_TIMEOUT_MS", core)
        self.assertIn("reconnect()", core)


if __name__ == "__main__":
    unittest.main()
