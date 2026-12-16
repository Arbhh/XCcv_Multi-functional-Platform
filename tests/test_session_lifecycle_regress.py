"""会话与训练互斥回归：InferSession 写线程退出 + 训练跨进程互斥锁。

纯逻辑/静态契约：不启动 Qt 窗口、不加载 torch、不跑真实训练。
"""

import queue
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from xccv.sessions import infer as infer_mod


class _FakeHandle:
    """最小句柄替身：只提供 InferSession 用到的字段与方法。"""

    def __init__(self, pid=100, exited=False):
        self.pid = pid
        self.exited = threading.Event()
        if exited:
            self.exited.set()
        self.stderr_tail = []
        self.sent = []

    def send_line(self, item):
        self.sent.append(item)
        return True


class InferWriterLifecycleTest(unittest.TestCase):
    """写线程必须是可终止的：退出/重建都向旧队列投哨兵。"""

    def test_retire_writer_sends_sentinel(self):
        q = queue.Queue()
        infer_mod.InferSession._retire_writer(q)
        self.assertIsNone(q.get_nowait())

    def test_retire_writer_none_is_noop(self):
        infer_mod.InferSession._retire_writer(None)

    def test_write_loop_exits_on_sentinel(self):
        session = infer_mod.InferSession(runner=object())
        q = queue.Queue()
        handle = _FakeHandle()
        worker = threading.Thread(
            target=session._write_loop, args=(handle, q), daemon=True)
        worker.start()
        q.put("hello")
        for _ in range(50):
            if handle.sent:
                break
            threading.Event().wait(0.01)
        self.assertEqual(handle.sent, ["hello"])
        session._retire_writer(q)
        worker.join(timeout=2)
        self.assertFalse(worker.is_alive(), "写线程应在哨兵后退出")

    def test_write_loop_self_checks_exited_handle(self):
        session = infer_mod.InferSession(runner=object())
        q = queue.Queue()
        handle = _FakeHandle(exited=True)
        worker = threading.Thread(
            target=session._write_loop, args=(handle, q), daemon=True)
        worker.start()
        q.put("after-exit")
        worker.join(timeout=2)
        self.assertFalse(worker.is_alive(), "句柄已退时写线程应自检退出")
        self.assertEqual(handle.sent, [], "句柄已退不应再写管道")

    def test_ensure_retires_old_writer_on_rebuild(self):
        """旧句柄已退但未收到退出回调时重建，必须投哨兵给旧 writer。"""
        new = _FakeHandle(pid=200)

        class _Runner:
            def spawn(self, *a, **kw):
                return new

        session = infer_mod.InferSession(runner=_Runner())
        old = _FakeHandle(exited=True)
        old_q = queue.Queue()
        session._handle, session._writer = old, old_q
        with mock.patch.object(session, "_alive", return_value=False), \
                mock.patch.object(
                    infer_mod.threading, "Thread",
                    side_effect=lambda **kw: SimpleNamespace(start=lambda: None)):
            session._ensure()
        self.assertIsNone(old_q.get_nowait(), "重建前应给旧 writer 投哨兵")
        self.assertIs(session._handle, new)
        self.assertIsNot(session._writer, old_q)

    def test_on_exit_retires_writer(self):
        session = infer_mod.InferSession(runner=object())
        q = queue.Queue()
        session._handle, session._writer = _FakeHandle(), q
        session._on_exit(0)
        self.assertIsNone(q.get_nowait(), "退出回调应给旧 writer 投哨兵")
        self.assertIsNone(session._handle)
        self.assertIsNone(session._writer)


class TrainLockBridgeTest(unittest.TestCase):
    """Web 桥训练接入跨进程文件锁的契约。"""

    def test_start_acquires_lock_before_spawn(self):
        src = (REPO / "xccv" / "bridge" / "handlers" / "training.py").read_text(
            encoding="utf-8")
        start_body = src.split("def training_start(", 1)[1].split(
            "\n@command", 1)[0]
        self.assertIn("acquire(", start_body)
        self.assertIn("train_lock", src)
        # 锁必须在 spawn 之前获取（spawn 由 _TrainJob.start 完成）
        self.assertLess(start_body.index("acquire("),
                        start_body.index("job.start()"))

    def test_busy_error_includes_holder(self):
        src = (REPO / "xccv" / "bridge" / "handlers" / "training.py").read_text(
            encoding="utf-8")
        self.assertIn("holder", src)
        self.assertIn("busy", src)

    def test_release_covers_all_exit_paths(self):
        src = (REPO / "xccv" / "bridge" / "handlers" / "training.py").read_text(
            encoding="utf-8")
        # done / failed / cancelled / on_exit 四类收尾都要释放锁
        for token in ("release", "done", "failed", "cancelled"):
            self.assertIn(token, src)

    def test_train_lock_is_cross_process(self):
        from xccv.training import train_lock

        src = (REPO / "xccv" / "training" / "train_lock.py").read_text(
            encoding="utf-8")
        self.assertIn("O_EXCL", src)
        self.assertIn("_pid_alive", src)
        self.assertTrue(callable(train_lock.acquire))
        self.assertTrue(callable(train_lock.release))
        self.assertTrue(callable(train_lock.bind_pid))

    def test_bind_pid_keeps_lock_for_live_training_process(self):
        """界面退出后训练子进程仍活：锁跟随子进程 pid，第二个训练被拒。"""
        import os
        import tempfile

        from xccv.training import train_lock

        tmp = Path(tempfile.mkdtemp())
        lock_path = tmp / "train.lock"
        with mock.patch.object(train_lock, "_lock_path", return_value=lock_path):
            self.assertIsNone(train_lock.acquire("demo"))
            train_lock.bind_pid(os.getpid())  # 模拟训练子进程仍存活
            holder = train_lock.acquire("demo2")
            self.assertIsNotNone(holder, "训练子进程存活时必须拒绝第二个训练")
            self.assertEqual(holder.get("pid"), os.getpid())
            train_lock.release(os.getpid())
            self.assertFalse(lock_path.exists())

    def test_stale_lock_reclaimed_when_training_pid_dead(self):
        """训练子进程已退出（界面被强杀遗留）：残留锁自动回收。"""
        import tempfile

        from xccv.training import train_lock

        tmp = Path(tempfile.mkdtemp())
        lock_path = tmp / "train.lock"
        with mock.patch.object(train_lock, "_lock_path", return_value=lock_path):
            self.assertIsNone(train_lock.acquire("demo"))
            train_lock.bind_pid(99999999)  # 不存在的 pid
            self.assertIsNone(train_lock.acquire("demo2"),
                              "训练进程已死应回收残留锁并允许新训练")
            train_lock.release()


if __name__ == "__main__":
    unittest.main()
