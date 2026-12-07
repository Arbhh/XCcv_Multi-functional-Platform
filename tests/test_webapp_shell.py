"""桥宿主（Qt 侧）：QWebChannel 桥的槽/信号契约。

承载方（各平台 Web 版接入时的宿主窗口/壳）下轮接入方案定案后接线；
本用例只锁桥宿主本体（上行槽 invoke / 下行信号 response·event）的形态。
"""

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from xccv.bridge.backend import BridgeBackend
from xccv.jobs import JobRunner


class _FakeSession:
    def add_status_listener(self, fn):
        return lambda: None


class BridgeHostTest(unittest.TestCase):
    """QWebChannel 桥宿主：上行槽 invoke → 下行信号 response。"""

    def test_invoke_roundtrip(self):
        import time as _time

        from PyQt5.QtCore import QCoreApplication, QTimer

        from xccv.bridge.qt_host import BridgeHost

        app = QCoreApplication.instance() or QCoreApplication([])
        backend = BridgeBackend(runner=JobRunner(mem_limit_mb=0),
                                session=_FakeSession())
        host = BridgeHost(backend)
        self.assertEqual(backend.host, "qt")
        seen = []
        host.response.connect(lambda rid, ok, payload: seen.append((rid, ok, payload)))

        def _ask():
            host.invoke("q1", "system.bootstrap", "{}")
            host.invoke("q2", "no.such", "{}")

        QTimer.singleShot(0, _ask)
        deadline = _time.time() + 10.0
        while len(seen) < 2 and _time.time() < deadline:
            app.processEvents()
            QCoreApplication.processEvents()
            _time.sleep(0.01)
        self.assertEqual(len(seen), 2)
        by_id = {rid: (ok, payload) for rid, ok, payload in seen}
        ok_q1, payload_q1 = by_id["q1"]
        self.assertTrue(ok_q1)
        self.assertIn('"host"', payload_q1)
        self.assertIn('"qt"', payload_q1)   # 桥宿主标注宿主形态
        self.assertIn("commands", payload_q1)
        ok_q2, payload_q2 = by_id["q2"]
        self.assertFalse(ok_q2)
        self.assertIn("unknown_command", payload_q2)
        backend.shutdown()
        host.close()


if __name__ == "__main__":
    unittest.main()
