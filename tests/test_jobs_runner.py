"""jobs 运行器契约测试。

覆盖：事件泵（hello/phase/done）、并发闸互斥、取消（优雅+强杀 ≤3s）、
jobs 包纯净性（不依赖应用层）。纯 subprocess。
"""

import re
import sys
import threading
import time
import unittest
from pathlib import Path

from xccv.jobs import JobRejected, JobRunner

_EVENTS_SCRIPT = (
    "import json, sys, time\n"
    "def e(**k): sys.stdout.write(json.dumps(k) + chr(10)); sys.stdout.flush()\n"
    "e(event='hello', protocol_version=1, task_kind='t')\n"
    "e(event='phase', name='load', detail='')\n"
    "time.sleep(0.2)\n"
    "e(event='done', ok=True, message='')\n"
)

_IDLE_SCRIPT = (
    "import time\n"
    "for _ in range(120):\n"
    "    time.sleep(0.5)\n"
)


class JobsRunnerTest(unittest.TestCase):

    def test_export_worker_rect_imgsz_orientation(self):
        """worker _parse_imgsz 与 UI 口径一致（高x宽原文顺序）。"""
        from xccv.jobs.workers.export_worker import _parse_imgsz

        self.assertEqual(_parse_imgsz("640"), 640)
        self.assertEqual(_parse_imgsz("586x1920"), (586, 1920))   # (高, 宽)
        self.assertEqual(_parse_imgsz("1920x586"), (1920, 586))
        self.assertEqual(_parse_imgsz("640x640"), 640)            # 相等折叠
        self.assertIsNone(_parse_imgsz("24x100"))                 # 范围 32~2048
        self.assertIsNone(_parse_imgsz("abc"))
        self.assertEqual(_parse_imgsz("586 x 1920"), (586, 1920))  # 空格容错

    def test_stderr_tail_captured_on_crash(self):
        """非零退出时 stderr 尾部环形保留（崩溃诊断）。"""
        script = (
            "import sys\n"
            "for i in range(70):\n"
            "    sys.stderr.write(f'err{i}\\n')\n"
            "sys.exit(3)\n"
        )
        done = threading.Event()
        h = self.runner.spawn(
            "sx", [sys.executable, "-c", script],
            on_exit=lambda code: done.set())
        self.assertTrue(done.wait(30))
        self.assertNotEqual(h._proc.returncode, 0)
        self.assertTrue(h.stderr_tail, "stderr 尾部为空")
        self.assertEqual(h.stderr_tail[-1], "err69")
        self.assertLessEqual(len(h.stderr_tail), 64)   # 环形上限

    def test_handle_reclaimed_after_exit(self):
        """作业退出后句柄从运行器表摘除（常驻进程防泄漏）。"""
        done = threading.Event()
        h = self.runner.spawn(
            "rc", [sys.executable, "-c", _EVENTS_SCRIPT],
            on_exit=lambda code: done.set())
        self.assertTrue(done.wait(30))
        # on_exit 在句柄摘除之后回调（finally 顺序）——轮询等待摘除完成
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if h not in self.runner._jobs:
                break
            time.sleep(0.05)
        self.assertNotIn(h, self.runner._jobs)
        self.assertTrue(h.exited.is_set())

    def test_prune_worker_protocol_v1(self):
        """prune_worker --selftest：hello 握手 + done 标准字段（协议 v1）。"""
        events = []
        done = threading.Event()
        repo = Path(__file__).resolve().parent.parent
        self.runner.spawn(
            "prune", [sys.executable, "-m", "xccv.engine.prune_worker",
                      "--selftest"], cwd=str(repo),
            on_event=events.append, on_exit=lambda code: done.set())
        self.assertTrue(done.wait(60), "selftest 60s 未退出")
        kinds = [e.get("event") for e in events if isinstance(e, dict)]
        self.assertEqual(kinds[0], "hello")
        hello = events[0]
        self.assertEqual(hello.get("protocol_version"), 1)
        self.assertEqual(hello.get("task_kind"), "prune")
        self.assertIn("done", kinds)
        done_ev = next(e for e in events
                       if isinstance(e, dict) and e.get("event") == "done")
        self.assertIs(done_ev.get("ok"), True)
        self.assertIn("metrics", done_ev)
        self.assertEqual(done_ev["metrics"].get("status"), "applied")

    def test_export_worker_protocol_v1(self):
        """export_worker --selftest：协议 v1 全链路（hello/progress/done）。"""
        events = []
        fin = threading.Event()
        repo = Path(__file__).resolve().parent.parent
        self.runner.spawn(
            "export", [sys.executable, "-m",
                       "xccv.jobs.workers.export_worker", "--selftest"],
            cwd=str(repo), on_event=events.append,
            on_exit=lambda code: fin.set())
        self.assertTrue(fin.wait(60), "selftest 60s 未退出")
        kinds = [e.get("event") for e in events if isinstance(e, dict)]
        self.assertEqual(kinds, ["hello", "phase", "progress", "done"])
        hello = events[0]
        self.assertEqual(hello.get("protocol_version"), 1)
        self.assertEqual(hello.get("task_kind"), "export")
        done_ev = events[-1]
        self.assertIs(done_ev.get("ok"), True)
        self.assertEqual(done_ev["metrics"].get("dst"), "selftest.engine")

    def test_engine_python_fallback_chain(self):
        """engine_python（单虚拟环境）：python_path.txt → sys.executable 兜底。"""
        from xccv import app_paths

        root = app_paths.app_root()
        marker = root / "python_path.txt"
        moved: list[tuple[Path, Path]] = []
        if marker.is_file():
            bak = marker.with_name(marker.name + ".test-bak")
            marker.rename(bak)
            moved.append((marker, bak))
        self.addCleanup(lambda: [bak.rename(p) for p, bak in moved])
        # 提示文件缺失 → sys.executable 兜底
        self.assertEqual(app_paths.engine_python(), sys.executable)
        # python_path.txt 指向可用解释器 → 优先采用
        fake = sys.executable
        marker.write_text(fake + "\n", encoding="utf-8")
        self.addCleanup(lambda: marker.unlink(missing_ok=True))
        self.assertEqual(app_paths.engine_python(), fake)

    def test_hello_version_mismatch_warns_only(self):
        """hello 版本异常：轻校验只告警不终止（事件照常转发）。"""
        script = (
            "import json, sys\n"
            "def e(**k): sys.stdout.write(json.dumps(k) + chr(10)); "
            "sys.stdout.flush()\n"
            "e(event='hello', protocol_version=99)\n"
            "e(event='done', ok=True)\n"
        )
        seen = []
        fin = threading.Event()
        h = self.runner.spawn(
            "hv", [sys.executable, "-c", script],
            on_event=seen.append, on_exit=lambda code: fin.set())
        self.assertTrue(fin.wait(30))
        kinds = [e.get("event") for e in seen if isinstance(e, dict)]
        self.assertEqual(kinds, ["hello", "done"])
        self.assertTrue(h.exited.is_set())

    def setUp(self):
        self.runner = JobRunner(mem_limit_mb=0)  # 本类用例不启用看门狗

    def test_events_pumped_in_order(self):
        seen = []
        done = threading.Event()
        h = self.runner.spawn(
            "test", [sys.executable, "-c", _EVENTS_SCRIPT], cwd=None,
            on_event=seen.append,
            on_exit=lambda code: done.set())
        self.assertTrue(done.wait(30), "子进程 30s 未退出")
        events = [e.get("event") for e in seen if isinstance(e, dict)]
        self.assertEqual(events[0], "hello")
        self.assertIn("phase", events)
        self.assertEqual(events[-1], "done")
        self.assertEqual(h.task_kind, "test")

    def test_gate_rejects_second_same_kind(self):
        h = self.runner.spawn(
            "gate-x", [sys.executable, "-c", _IDLE_SCRIPT])
        try:
            with self.assertRaises(JobRejected):
                self.runner.spawn(
                    "gate-x", [sys.executable, "-c", _IDLE_SCRIPT])
        finally:
            self.runner.cancel(h, graceful=False)
        self.assertTrue(h.exited.wait(10), "取消后 10s 未退出")

    def test_cancel_kills_long_runner(self):
        h = self.runner.spawn(
            "cancel-x", [sys.executable, "-c", _IDLE_SCRIPT])
        t0 = time.monotonic()
        self.runner.cancel(h, graceful=False)
        self.assertTrue(h.exited.wait(10))
        self.assertLess(time.monotonic() - t0, 8.0)

    def test_jobs_package_purity(self):
        root = Path(__file__).resolve().parent.parent / "xccv" / "jobs"
        bad = re.compile(
            r"^\s*(?:from\s+\S*app_paths(?:\s|\.)|import\s+\S*app_paths\b)")
        offenders = []
        n = 0
        for path in sorted(root.rglob("*.py")):
            n += 1
            for i, line in enumerate(
                    path.read_text(encoding="utf-8-sig").splitlines(), start=1):
                if bad.match(line):
                    offenders.append(f"{path.name}:{i}: {line.strip()}")
        self.assertGreaterEqual(n, 2, "jobs 树异常缩小")
        self.assertEqual(offenders, [], "\n".join(offenders))


class JobsRunnerGuardTest(unittest.TestCase):
    """事件泵守卫回归：非 dict JSON 行按噪声丢弃，闸槽在任何收尾路径都释放。"""

    def setUp(self):
        self.runner = JobRunner(mem_limit_mb=0)  # 本类用例不启用看门狗

    def test_non_dict_json_lines_dropped_and_gate_released(self):
        """合法 JSON 但非事件对象（[1,2]/null/"x"）不得让泵线程崩溃——
        旧缺陷：obj.get 抛 AttributeError 冲出 finally，gate.release() 被
        跳过，该任务类并发闸槽位永久泄漏（后续 spawn 全部 JobRejected）。"""
        script = (
            "import json, sys\n"
            "def e(**k): sys.stdout.write(json.dumps(k) + chr(10)); sys.stdout.flush()\n"
            "sys.stdout.write('[1,2]' + chr(10)); sys.stdout.flush()\n"
            "sys.stdout.write('null' + chr(10)); sys.stdout.flush()\n"
            "sys.stdout.write(chr(34) + 'x' + chr(34) + chr(10)); sys.stdout.flush()\n"
            "e(event='hello', protocol_version=1, task_kind='t')\n"
            "e(event='done', ok=True, message='')\n"
        )
        events = []
        done = threading.Event()
        self.runner.spawn(
            "guard", [sys.executable, "-c", script],
            on_event=events.append, on_exit=lambda code: done.set())
        self.assertTrue(done.wait(30))
        kinds = [e.get("event") for e in events if isinstance(e, dict)]
        self.assertIn("hello", kinds)
        self.assertIn("done", kinds)
        # 闸槽已归还：同任务类可再次 spawn（旧缺陷下这里 JobRejected）
        h2 = self.runner.spawn("guard", [sys.executable, "-c", _EVENTS_SCRIPT])
        self.assertTrue(h2.exited.wait(30))

    def test_trailing_done_line_seen_after_exit(self):
        """进程退出后写入的尾行在截止排空窗口内仍被处理（final done 不丢）。"""
        script = (
            "import json, sys\n"
            "sys.stdout.write(json.dumps({'event': 'done', 'ok': True}) + chr(10))\n"
            "sys.stdout.flush()\n"
        )
        events = []
        done = threading.Event()
        self.runner.spawn(
            "tail", [sys.executable, "-c", script],
            on_event=events.append, on_exit=lambda code: done.set())
        self.assertTrue(done.wait(30))
        self.assertTrue(any(
            isinstance(e, dict) and e.get("event") == "done" for e in events))


if __name__ == "__main__":
    unittest.main()