"""主窗 Web 壳回归锁：壳承载 + 部署入口并入 + 推理服务状态轮询。

覆盖：入口键表（run.py/launcher）、platform 直达缺省参数、
system.launch_platform 钩子、deploy 状态轮询线程的翻转广播、
灵动岛偏好读写。全部纯逻辑（不构造 QtWebEngine 窗口）。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load_run_py():
    spec = importlib.util.spec_from_file_location("xccv_run", REPO / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class EntryKeysTest(unittest.TestCase):
    """主界面/部署族入口并入 Web 主窗；Qt 版保留 *_qt 回退键。"""

    def test_run_py_main_and_deploy_point_to_main_web_window(self):
        mod = _load_run_py()
        self.assertEqual(mod.PLATFORMS["main"], "xccv.main_web_window")
        self.assertEqual(mod.PLATFORMS["main_qt"], "xccv.app")
        self.assertEqual(mod.PLATFORMS["deploy"], "xccv.main_web_window")
        self.assertEqual(mod.PLATFORMS["deploy_qt"], "xccv.deploy_platform")

    def test_run_py_deploy_default_args(self):
        mod = _load_run_py()
        self.assertEqual(mod.DEFAULT_PLATFORM_ARGS["deploy"], ["deploy"])

    def test_launcher_deploy_family_and_main_qt(self):
        from xccv.launcher import PLATFORM_DEFAULT_ARGS, PLATFORMS

        self.assertEqual(PLATFORMS["main"][1], "xccv.main_web_window")
        self.assertEqual(PLATFORMS["main_qt"][1], "xccv.app")
        self.assertEqual(PLATFORMS["deploy"][1], "xccv.main_web_window")
        self.assertEqual(PLATFORMS["model_load"][1], "xccv.main_web_window")
        self.assertEqual(PLATFORM_DEFAULT_ARGS["deploy"], ["deploy"])
        self.assertEqual(PLATFORM_DEFAULT_ARGS["model_load"], ["deploy", "models"])

    def test_deploy_web_window_retired(self):
        """独立部署 Web 壳已退役删除（摘键+删文件）。"""
        self.assertFalse(
            (REPO / "xccv" / "deploy" / "deploy_web_window.py").is_file())


class LaunchPlatformHookTest(unittest.TestCase):
    """system.launch_platform 钩子：launcher 透传 + 失败回结构化错误。"""

    def test_hook_launches_platform(self):
        from xccv.bridge.web_platform import launch_platform_hook

        with mock.patch("xccv.launcher.launch_platform") as lp:
            out = launch_platform_hook({"key": "testing"})
        self.assertEqual(out, {"opened": True})
        lp.assert_called_once_with("testing", None)

    def test_hook_forwards_arg(self):
        from xccv.bridge.web_platform import launch_platform_hook

        with mock.patch("xccv.launcher.launch_platform") as lp:
            out = launch_platform_hook({"key": "annotation", "arg": "E:/ds"})
        self.assertEqual(out, {"opened": True})
        lp.assert_called_once_with("annotation", "E:/ds")

    def test_hook_reports_failure(self):
        from xccv.bridge.web_platform import launch_platform_hook

        with mock.patch("xccv.launcher.launch_platform",
                        side_effect=KeyError("nope")):
            out = launch_platform_hook({"key": "nope"})
        self.assertFalse(out["opened"])
        self.assertTrue(out["error"])


class DeployStatusPollerTest(unittest.TestCase):
    """状态轮询守护线程：三态翻转即广播 deploy.status_changed。"""

    def _fake_backend(self):
        from xccv.bridge.events import EventHub

        class FakeBE:
            hub = EventHub()
            _deploy_state = None

            def publish(self, event, data):
                self.hub.publish(event, data)

        return FakeBE()

    def test_poller_publishes_transitions(self):
        from xccv.bridge.handlers import deploy as deploy_cmd
        from xccv.service.config import ServiceConfig

        be = self._fake_backend()
        cfg = ServiceConfig()
        _states = iter(["ok", "ok", "fail", "fail"])
        # 探活序列：第 1 周期 ok（stopped→running? 初始 _classify：探活 ok
        # 即 running），随后 fail 回 stopped → 两次翻转两次广播
        probe_seq = iter([(True, {"loaded_models": 1}), (True, {}),
                          (False, None), (False, None), (False, None),
                          (False, None), (False, None), (False, None),
                          (False, None), (False, None), (False, None),
                          (False, None), (False, None), (False, None),
                          (False, None), (False, None), (False, None),
                          (False, None), (False, None), (False, None),
                          (False, None), (False, None), (False, None),
                          (False, None), (False, None), (False, None)])

        def fake_probe(cfg_, timeout=1.2):
            try:
                return next(probe_seq)
            except StopIteration:
                return False, None

        events: list = []
        be.hub.subscribe(lambda name, data: events.append((name, data["status"]))
                         if name == "deploy.status_changed" else None)
        with mock.patch.object(deploy_cmd, "_probe_health", fake_probe), \
                mock.patch.object(deploy_cmd, "_load_cfg",
                                  return_value=(cfg, "")), \
                mock.patch.object(deploy_cmd, "_POLL_INTERVAL_S", 0.01):
            deploy_cmd._ensure_status_poller(be)
            thread = deploy_cmd._poller_thread
            self.assertIsNotNone(thread)
            deadline = time.monotonic() + 10
            while thread.is_alive() and time.monotonic() < deadline:
                time.sleep(0.05)
        statuses = [s for _n, s in events]
        self.assertIn("running", statuses)
        self.assertEqual(statuses[-1], "stopped")
        # 稳态退出：线程不再存活（下次 start/status 重新拉起）
        self.assertFalse(thread.is_alive())
        with deploy_cmd._poller_lock:
            self.assertIsNone(deploy_cmd._poller_thread)

    def test_poller_publishes_gpu_updates_while_running(self):
        from xccv.bridge.handlers import deploy as deploy_cmd
        from xccv.service.config import ServiceConfig

        be = self._fake_backend()
        cfg = ServiceConfig()
        ticks = [0]

        def fake_probe(cfg_, timeout=1.2):
            ticks[0] += 1
            return ((True, {"loaded_models": 1}) if ticks[0] <= 4
                    else (False, None))

        gpu_seq = iter([("GPU：P0", 10, "80 / 100 MB"),
                        ("GPU：P0", 10, "80 / 100 MB"),
                        ("GPU：P0", 12, "70 / 100 MB"),
                        ("GPU：P0", 12, "70 / 100 MB")])

        def fake_gpu(running, health):
            try:
                return next(gpu_seq)
            except StopIteration:
                return "", None, "—"

        events: list = []
        be.hub.subscribe(lambda name, data: events.append(data["gpu_text"])
                         if name == "deploy.status_changed" else None)
        with mock.patch.object(deploy_cmd, "_probe_health", fake_probe), \
                mock.patch.object(deploy_cmd, "_gpu_fields", fake_gpu), \
                mock.patch.object(deploy_cmd, "_load_cfg",
                                  return_value=(cfg, "")), \
                mock.patch.object(deploy_cmd, "_POLL_INTERVAL_S", 0.01):
            deploy_cmd._ensure_status_poller(be)
            thread = deploy_cmd._poller_thread
            deadline = time.monotonic() + 10
            while thread.is_alive() and time.monotonic() < deadline:
                time.sleep(0.05)
        self.assertIn("80 / 100 MB", events)
        self.assertIn("70 / 100 MB", events)
        self.assertLess(events.index("80 / 100 MB"), events.index("70 / 100 MB"))

    def test_gpu_fields_cached_and_memory_text(self):
        from xccv.bridge.handlers import deploy as deploy_cmd

        deploy_cmd._gpu_cache = None
        info = {"pstate": "P0", "temp_c": 45, "power_w": 60,
                "util_pct": 12, "sm_mhz": 1500}
        try:
            with mock.patch("xccv.gpu_monitor.query_gpu",
                            return_value=info) as q:
                line, pct, text = deploy_cmd._gpu_fields(
                    True, {"gpu": {"free_mb": 20, "total_mb": 100}})
                deploy_cmd._gpu_fields(
                    True, {"gpu": {"free_mb": 10, "total_mb": 100}})
                self.assertEqual(q.call_count, 1)
            self.assertEqual(pct, 12)
            self.assertIn("GPU：", line)
            self.assertEqual(text, "80 / 100 MB")
            with mock.patch("xccv.gpu_monitor.query_gpu",
                            return_value=info) as q, \
                    mock.patch.object(deploy_cmd, "_GPU_LINE_TTL_S", 0):
                deploy_cmd._gpu_fields(
                    True, {"gpu": {"free_mb": 10, "total_mb": 100}})
                self.assertEqual(q.call_count, 1)
        finally:
            deploy_cmd._gpu_cache = None


class IslandPrefTest(unittest.TestCase):
    """灵动岛开关持久化（ui_prefs.json 的 island_enabled）。"""

    def test_pref_roundtrip(self):
        import tempfile

        from xccv.deploy import service_window as sw

        with tempfile.TemporaryDirectory() as td:
            prefs = Path(td) / "ui_prefs.json"
            with mock.patch.object(sw, "_PREFS_PATH", prefs):
                self.assertTrue(sw.island_enabled_pref())   # 缺省 True
                sw.save_island_pref(False)
                self.assertFalse(sw.island_enabled_pref())
                self.assertEqual(
                    json.loads(prefs.read_text(encoding="utf-8"))["island_enabled"],
                    False)
                sw.save_island_pref(True)
                self.assertTrue(sw.island_enabled_pref())


class DeployIslandCommandTest(unittest.TestCase):
    """deploy.island：gui 命令登记 + 缺宿主钩子时显式不支持。"""

    def test_registered_as_gui(self):
        from xccv.bridge import catalog
        from xccv.bridge.errors import BridgeError
        from xccv.bridge.handlers import deploy as deploy_cmd

        spec = next(s for s in catalog.all_specs() if s.name == "deploy.island")
        self.assertTrue(spec.gui)
        self.assertEqual(spec.required, ("enabled",))
        be = mock.Mock()
        be.gui = {}
        with self.assertRaises(BridgeError):
            deploy_cmd.deploy_island(be, {"enabled": True})


class WebLanguageLiveTest(unittest.TestCase):
    """Web 承载壳语言切换不重建窗口：宿主下发页面全局钩子。"""

    def test_web_shells_opt_out_of_rebuild(self):
        src = (REPO / "xccv" / "platform_entry.py").read_text(encoding="utf-8")
        self.assertIn(
            '_WEB_SHELL_KEYS = ("main", "training", "testing", "tools", "annotation")', src)
        self.assertIn("_apply_web_language", src)
        self.assertIn("window.__xccvSetLang", src)
        self.assertIn("view.page().runJavaScript", src)

    def test_webapp_exposes_language_hook(self):
        app = (REPO / "xccv" / "webapp" / "src" / "App.tsx").read_text(
            encoding="utf-8")
        self.assertIn("__xccvSetLang", app)
        self.assertIn("applyRemoteLang(lang === 'en' ? 'en' : 'zh')", app)


if __name__ == "__main__":
    unittest.main()
