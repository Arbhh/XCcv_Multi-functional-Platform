"""模型工具回归：加速缺省路径 / 剪枝中文事件 / 缺陷生成独立平台 /
百宝箱每工具独立窗 / 桥状态徽章。

纯逻辑与静态契约：不启动 Qt 窗口、不加载 torch、不跑真实作业。
"""

import ast
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from xccv.bridge import catalog
from xccv.bridge.handlers import modeltools as tools_cmd
from xccv.modeltools import modeltools_web_window as web_host

_SNAPSHOT = REPO / "xccv" / "webapp" / "src" / "bridge" / "commands.json"
_MODELTOOLS_PAGE = REPO / "xccv" / "webapp" / "src" / "pages" / "modeltools" / "ToolsPage.tsx"
_TOOLBOX_PAGE = REPO / "xccv" / "webapp" / "src" / "pages" / "modeltools" / "ToolboxView.tsx"
_ZH_LOCALE = REPO / "xccv" / "webapp" / "locales" / "zh" / "modeltools.json"
_EN_LOCALE = REPO / "xccv" / "webapp" / "locales" / "en" / "modeltools.json"


class _Be:
    def __init__(self):
        self.runner = mock.Mock()
        self.events = []

    def publish(self, name, data):
        self.events.append((name, data))


class ExportTest(unittest.TestCase):
    def test_empty_dst_derives_sibling_engine_or_ovir(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "best.pt"
            src.write_bytes(b"x")
            be = _Be()
            be.runner.spawn.return_value = SimpleNamespace(
                pid=11, exited=threading.Event())
            with mock.patch("xccv.app_paths.engine_python", return_value="python"):
                tools_cmd.tools_export(be, {"backend": "engine", "src": str(src),
                                            "dst": "", "imgsz": 640})
            cmd = be.runner.spawn.call_args.args[1]
            dst = cmd[cmd.index("--dst") + 1]
            self.assertEqual(dst, str(src.with_suffix(".engine")))

            be._tools_job.handle.exited.set()
            tools_cmd.tools_export(be, {"backend": "ovir", "src": str(src),
                                        "dst": "", "imgsz": "640"})
            cmd = be.runner.spawn.call_args.args[1]
            dst = cmd[cmd.index("--dst") + 1]
            self.assertEqual(dst, str(src.with_suffix(".ovir")))


class PruneEventsTest(unittest.TestCase):
    def test_phase_labels_and_done_message_are_chinese(self):
        be = _Be()
        job = tools_cmd._ToolsJob(be, "prune")
        job._on_event({"event": "phase", "name": "apply", "detail": "扫描依赖"})
        self.assertIn("执行结构化剪枝", job.text)
        self.assertIn("扫描依赖", job.text)
        job._on_event({"event": "done", "ok": True, "message": "applied",
                       "metrics": {"status": "applied", "dst": "D:/m.pt"}})
        self.assertIn("剪枝完成", job.result)
        self.assertIn("D:/m.pt", job.result)
        self.assertEqual(be.events[-1][0], "tools.done")

    def test_indeterminate_frac_is_normalized_to_none(self):
        """TRT 构建哨兵 frac=-1 必须转 None（UI 显示"构建中"而非 0%）。"""
        be = _Be()
        job = tools_cmd._ToolsJob(be, "export")
        job._on_event({"event": "progress", "frac": -1,
                       "text": "TensorRT 引擎构建中（1~10 分钟）…"})
        self.assertIsNone(job.frac)
        sent = [e for e in be.events if e[0] == "tools.progress"][-1]
        self.assertIsNone(sent[1]["frac"])
        self.assertIn("构建中", sent[1]["text"])
        # 正常进度原样透传（不破坏既有 0~1 语义）
        job._on_event({"event": "progress", "frac": 0.3, "text": "解析 ONNX"})
        self.assertEqual(job.frac, 0.3)

    def test_worker_stdout_is_forced_utf8(self):
        path = REPO / "xccv" / "engine" / "prune_worker.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        funcs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        self.assertIn("main", funcs)
        self.assertIn('"utf-8"', path.read_text(encoding="utf-8"))

    def test_runner_sets_utf8_for_children(self):
        text = (REPO / "xccv" / "jobs" / "runner.py").read_text(encoding="utf-8")
        self.assertIn("PYTHONIOENCODING", text)


class CommandContractTest(unittest.TestCase):
    def test_open_window_snapshot_covers_new_tools(self):
        text = _SNAPSHOT.read_text(encoding="utf-8")
        self.assertIn("toolbox:<工具>", text)
        self.assertIn("defectgen", text)
        spec = catalog.get("tools.open_window")
        self.assertTrue(spec.gui)


class HostWindowTest(unittest.TestCase):
    def test_toolbox_children_registered_as_independent_windows(self):
        self.assertEqual(len(web_host._TOOLBOX_VIEWS), 5)
        self.assertTrue(set(web_host._TOOLBOX_VIEWS).issuperset({
            "label_replace", "label_delete", "dataset_move",
            "tiling_export", "video_frames"}))

    def test_unknown_tool_is_rejected(self):
        out = web_host.ModelToolsWebWindow._open_window(
            SimpleNamespace(), {"tool": "toolbox:unknown"})
        self.assertFalse(out["opened"])


class FrontendContractTest(unittest.TestCase):
    def test_tools_page_has_bridge_status_badge(self):
        text = _MODELTOOLS_PAGE.read_text(encoding="utf-8")
        self.assertIn("BridgeStatusBar", text)
        self.assertIn("tools-bridge-status", text)

    def test_defectgen_hint_no_longer_points_to_testing(self):
        for path in (_ZH_LOCALE, _EN_LOCALE):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("测试平台的缺陷生成页", text)
            self.assertNotIn("Testing page", text)
            self.assertIn("defectgenHint", text)

    def test_toolbox_page_supports_independent_tool_windows(self):
        page = _TOOLBOX_PAGE.read_text(encoding="utf-8")
        self.assertIn("initialTool", page)
        self.assertIn("toolbox:${key}", page)
        self.assertIn("mask={false}", page)
        self.assertIn("data-testid=\"toolbox-tool-view\"", page)

    def test_locale_keys_for_completion_hints(self):
        zh = _ZH_LOCALE.read_text(encoding="utf-8")
        en = _EN_LOCALE.read_text(encoding="utf-8")
        for key in ('"done"', '"failed"', '"epochs"'):
            self.assertIn(key, zh)
            self.assertIn(key, en)


if __name__ == "__main__":
    unittest.main()
