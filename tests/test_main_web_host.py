"""主界面/部署链路回归锁：入口键表 + 推理服务状态轮询 + 壳偏好读写。

覆盖：入口键表（run.py/launcher）、platform 直达缺省参数、
deploy 状态轮询线程的翻转广播、灵动岛偏好读写（system.set_prefs /
deploy.status）、C# 测试入口的命令登记。全部纯逻辑（不构造窗口）。
"""

from __future__ import annotations

import importlib.util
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
    """默认键由桌面壳承载；无头服务是唯一解释器回退键。"""

    def test_run_py_main_and_deploy_point_to_shell(self):
        mod = _load_run_py()
        self.assertEqual(mod.SHELL_PLATFORMS["main"], "main")
        self.assertEqual(mod.SHELL_PLATFORMS["deploy"], "deploy")
        self.assertEqual(mod.SHELL_PLATFORMS["modeltools"], "tools")
        self.assertEqual(mod.PLATFORMS, {"service": "xccv.service.main"})

    def test_run_py_deploy_default_args(self):
        mod = _load_run_py()
        self.assertEqual(mod.DEFAULT_PLATFORM_ARGS["deploy"], ["deploy"])

    def test_launcher_shell_keys_and_default_args(self):
        from xccv.launcher import PLATFORM_DEFAULT_ARGS, SHELL_KEYS

        for key in ("main", "deploy", "annotation", "training", "testing",
                    "tools", "defectgen"):
            self.assertIn(key, SHELL_KEYS)
        self.assertEqual(PLATFORM_DEFAULT_ARGS["deploy"], ["deploy"])
        self.assertEqual(PLATFORM_DEFAULT_ARGS["model_load"], ["deploy", "models"])

    def test_launch_platform_requires_shell(self):
        """壳不可用：拉起失败并给出指引（平台窗口只由桌面壳承载）。"""
        from xccv import launcher

        with mock.patch.object(launcher, "shell_exe", return_value=""), \
                self.assertRaises(RuntimeError) as ctx:
            launcher.launch_platform("deploy")
        self.assertIn("XCCV_SHELL_EXE", str(ctx.exception))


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


class ShellPrefsTest(unittest.TestCase):
    """壳界面偏好：system.set_prefs 写入 + deploy 侧读取（island 键）。"""

    def test_island_prefs_roundtrip(self):
        import json
        import tempfile

        from xccv.bridge.handlers import deploy as deploy_cmd
        from xccv.bridge.handlers import system as system_cmd

        be = mock.Mock()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with mock.patch.object(system_cmd, "app_root", return_value=root), \
                    mock.patch.object(deploy_cmd, "app_root", return_value=root):
                system_cmd.system_set_prefs(be, {"key": "island_enabled",
                                                 "value": False})
                system_cmd.system_set_prefs(be, {"key": "island_pos",
                                                 "value": [10, 20]})
                raw = json.loads(
                    (root / "platform_data" / "ui_prefs.json").read_text(
                        encoding="utf-8"))
                self.assertEqual(raw["island_enabled"], False)
                self.assertEqual(raw["island_pos"], [10, 20])
                self.assertFalse(deploy_cmd._island_enabled())
                self.assertEqual(deploy_cmd._shell_prefs().get("island_pos"),
                                 [10, 20])

    def test_set_prefs_rejects_unknown_key(self):
        from xccv.bridge.errors import BridgeError
        from xccv.bridge.handlers import system as system_cmd

        with self.assertRaises(BridgeError) as ctx:
            system_cmd.system_set_prefs(mock.Mock(), {"key": "nope", "value": 1})
        self.assertEqual(ctx.exception.code, "bad_args")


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
    """webapp 页面暴露语言钩子（桌面壳/E2E 切换入口）。"""

    def test_webapp_exposes_language_hook(self):
        app = (REPO / "xccv" / "webapp" / "src" / "App.tsx").read_text(
            encoding="utf-8")
        self.assertIn("__xccvSetLang", app)
        self.assertIn("applyRemoteLang(lang === 'en' ? 'en' : 'zh')", app)


class BridgeTextLocalizationTest(unittest.TestCase):
    """桥响应/事件出口按当前语言翻译动态文案（逐平台弹窗同源）。"""

    def test_dynamic_payload_and_errors_are_localized(self):
        import os

        from xccv import i18n

        old = os.environ.get("XCCV_UI_LANG")
        try:
            with mock.patch.dict(os.environ, {"XCCV_UI_LANG": "en"}):
                i18n.refresh_lang()
                self.assertEqual(i18n.localize_text("服务未运行"),
                                 "The service is not running")
                data = i18n.localize_payload({
                    "message": "数据路径不存在：E:/data", "path": "E:/data"})
                self.assertIn("not found", data["message"])
                self.assertEqual(data["path"], "E:/data")
        finally:
            if old is None:
                os.environ.pop("XCCV_UI_LANG", None)
            else:
                os.environ["XCCV_UI_LANG"] = old
            i18n.refresh_lang()


if __name__ == "__main__":
    unittest.main()
