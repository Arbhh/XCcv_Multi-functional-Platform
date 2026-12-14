"""测试平台 Web 承载窗口的端到端契约（Windows 桌面平台，QtWebEngine）。

QtWebEngine 窗口不能 offscreen 自动化（构建即挂起），本用例仅在桌面会话
可用时执行；会话不可用时跳过，不影响其余门禁。

锁三项此前踩过的真实缺陷：
1. 宿主必须 `page.setWebChannel(channel)`——漏了页面侧拿不到
   `window.qt.webChannelTransport`，桥永远握手失败；
2. 构建产物必须按壳层内核（Chromium 83）降级语法——含 `??=` / `||=`
   时页面直接 SyntaxError 白屏；
3. 经典脚本必须带 `defer`——放在 `<head>` 同步执行时 `#root` 尚未解析
   （React #299）。
"""

import os
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_DIST = REPO / "xccv" / "webapp" / "dist"


def _session_available() -> bool:
    """桌面会话不可用（锁屏/断开 RDP）时 GDI 截屏即抛 OSError。"""
    try:
        from PIL import ImageGrab

        ImageGrab.grab(bbox=(0, 0, 8, 8))
        return True
    except Exception:  # noqa: BLE001  会话探测失败一律按不可用处理
        return False


@unittest.skipUnless(
    (_DIST / "index.html").is_file(),
    "xccv/webapp/dist 未构建（源码检出/CI 无前端构建）；web job 的 Playwright E2E 已覆盖产物形态")
class BuildArtifactTest(unittest.TestCase):
    """构建产物形态（纯静态，不需桌面会话）。"""

    def test_dist_exists(self):
        self.assertTrue((_DIST / "index.html").is_file(),
                        "缺 xccv/webapp/dist 产物（先跑 pnpm build）")

    def test_classic_script_is_deferred(self):
        html = (_DIST / "index.html").read_text(encoding="utf-8")
        m = re.search(r'<script[^>]*src="(\./assets/[^"]+)"[^>]*>', html)
        self.assertIsNotNone(m, "未找到构建产物脚本标签")
        tag = m.group(0)
        self.assertNotIn('type="module"', tag, "file:// 承载须用经典脚本")
        self.assertIn("defer", tag,
                      "经典脚本放 head 须带 defer，否则 #root 未就绪（React #299）")

    def test_qwebchannel_client_is_static_tag(self):
        """qrc 资源必须静态引入：file:// 下动态 createElement 加载会被拦。"""
        html = (_DIST / "index.html").read_text(encoding="utf-8")
        self.assertIn('<script src="qrc:///qtwebchannel/qwebchannel.js">', html)

    def test_artifact_has_no_es2021_logical_assignment(self):
        """壳层内核 Chromium 83 不认 ??= / ||=（85+ 才支持）。"""
        for js in sorted(_DIST.glob("assets/*.js")):
            code = js.read_text(encoding="utf-8")
            for op in ("??=", "||=", "&&="):
                self.assertEqual(
                    code.count(op), 0,
                    f"{js.name} 含 {op}：壳层 Chromium 83 会 SyntaxError 白屏")


class HostWiringTest(unittest.TestCase):
    """宿主接线（静态）：视图 + 桥通道装配收敛于共享骨架，各域承载壳经骨架装配。"""

    def test_host_binds_web_channel_to_page(self):
        shell = (REPO / "xccv" / "bridge" / "web_shell.py").read_text(encoding="utf-8")
        self.assertIn("setWebChannel", shell,
                      "漏了 setWebChannel：页面拿不到 window.qt.webChannelTransport")
        self.assertIn('registerObject("xccvBridge"', shell)
        self.assertIn("windowCloseRequested.connect(self.close)", shell,
                      "子窗/项目窗依赖页面 window.close() 关闭本窗")
        for name in ("testing/testing_web_window.py",
                     "training/training_web_window.py",
                     "main_web_window.py",
                     "modeltools/modeltools_web_window.py"):
            src = (REPO / "xccv" / name).read_text(encoding="utf-8")
            self.assertNotIn("setWebChannel", src,
                             f"{name} 不得另手搭通道副本（应走 WebShellMixin）")
            self.assertIn("_init_web_shell(", src, name)


@unittest.skipUnless(
    _session_available() and (_DIST / "index.html").is_file(),
    "桌面会话不可用或 xccv/webapp/dist 未构建，跳过 QtWebEngine 端到端用例")
class LiveBridgeTest(unittest.TestCase):
    """窗口构建 → 页面加载 → 桥握手 → 命令往返。"""

    def test_page_loads_and_bridge_responds(self):
        os.environ["QT_QPA_PLATFORM"] = "windows"
        from PyQt5.QtWidgets import QApplication

        from xccv.testing.testing_web_window import TestingWebWindow

        app = QApplication.instance() or QApplication([])
        win = TestingWebWindow()
        win.show()
        state = {"loaded": None, "boot": None}

        win.view.loadFinished.connect(
            lambda ok: (state.__setitem__("loaded", bool(ok)),
                        win.host.invoke("live-1", "system.bootstrap", "{}")))
        win.host.response.connect(
            lambda rid, ok, payload: state.__setitem__("boot", (ok, payload))
            if rid == "live-1" else None)

        import time

        t0 = time.time()
        while time.time() - t0 < 60:
            app.processEvents()
            time.sleep(0.05)
            if state["loaded"] and state["boot"] is not None:
                break
        self.assertTrue(state["loaded"], "页面加载失败")
        self.assertIsNotNone(state["boot"], "桥未在超时内回包（握手失败）")
        ok, payload = state["boot"]
        self.assertTrue(ok, f"system.bootstrap 失败：{payload}")
        self.assertIn('"host": "qt"', payload)
        self.assertIn('"version"', payload)
        win.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
