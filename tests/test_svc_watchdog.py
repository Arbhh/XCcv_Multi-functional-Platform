"""部署服务测试：4 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_v06_freeze_watchdog
- test_v06_batch4_fixes
- test_offline
- test_trn_service_misc（拆并）
"""

# == 来源模块：test_v06_freeze_watchdog ==
"""主线程卡顿看门狗 + auto_cleanup_thread。

- 人为阻塞主线程 → freeze_watchdog.log 出现"卡顿开始+栈顶"；
- 事件循环恢复 → 补记"卡顿结束：持续 Xs"；
- stop() 卸载后不再记录；
- 产品式调用（丢弃返回值）心跳不得被 GC；
- 启动期（事件循环未运转）阻塞不计卡顿（布防=连续 3 次准时心跳后）；
- auto_cleanup_thread：finished 后引用置 None + deleteLater。
"""

import os
import time
import unittest
from pathlib import Path
from typing import ClassVar

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication

from xccv.gui_utils import auto_cleanup_thread, install_freeze_watchdog
from xccv.splash import LoadingSplash  # noqa: F401  确保 xccv 包可导入

_APP = None


def _app():
    global _APP
    if _APP is None:
        _APP = QApplication.instance() or QApplication([])
    return _APP


def _pump(ms: int):
    """泵事件循环 ms 毫秒（喂心跳）。"""
    from PyQt5.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec_()


def _pump_until(cond, timeout_ms: int = 15000, step_ms: int = 20):
    """泵事件循环直到条件成立或超时（负载鲁棒：固定 pump 时长在重载套件下不稳）。"""
    import time as _t

    from PyQt5.QtCore import QEventLoop, QTimer

    deadline = _t.monotonic() + timeout_ms / 1000.0
    while _t.monotonic() < deadline:
        loop = QEventLoop()
        QTimer.singleShot(step_ms, loop.quit)
        loop.exec_()
        try:
            if cond():
                return True
        except Exception:  # noqa: BLE001, S110 - 探测失败按未命中处理
            pass
    return False


class FreezeWatchdogTest(unittest.TestCase):
    def test_freeze_detected_and_recovered(self):
        _app()
        Path(os.environ.get("TEMP", "/tmp")) / "xccv_wd_test" / "freeze_watchdog.log"
        # 用独立日志目录：crash_log_path() 依赖 app_root，这里直接测行为
        import tempfile

        import xccv.gui_utils as gu

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        real_crash = gu.crash_log_path
        gu.crash_log_path = lambda: Path(tmp.name) / "crash.log"
        try:
            stop = install_freeze_watchdog(threshold_ms=120, heartbeat_ms=30)
            entry = gu._WATCHDOG_KEEPALIVE[-1]
            self.assertTrue(_pump_until(lambda: entry[2]["armed"], 15000), "看门狗未布防")
            marker = 0  # 主线程将在此处被阻塞——栈顶应含本测试文件名
            time.sleep(0.5)  # 人为卡顿：QTimer 心跳停摆
            log_file = Path(tmp.name) / "freeze_watchdog.log"

            def _read_log():
                return log_file.read_text("utf-8") if log_file.exists() else ""

            # 恢复事件循环：心跳恢复 → 补记结束（负载鲁棒：泵到出现为止）
            _pump_until(lambda: "卡顿结束" in _read_log(), 15000)
            stop()
            text = _read_log()
            self.assertIn("卡顿开始", text)
            self.assertIn("卡顿结束", text)
            self.assertIn(os.path.basename(__file__), text)  # 栈顶留痕
            self.assertIn("主线程栈顶", text)
            del marker
        finally:
            gu.crash_log_path = real_crash

    def test_stop_disables_detection(self):
        import tempfile

        import xccv.gui_utils as gu

        _app()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        real_crash = gu.crash_log_path
        gu.crash_log_path = lambda: Path(tmp.name) / "crash.log"
        try:
            stop = install_freeze_watchdog(threshold_ms=100, heartbeat_ms=30)
            _pump(100)
            stop()
            time.sleep(0.4)  # 卸载后再卡顿不应记录
            _pump(150)
            log_file = Path(tmp.name) / "freeze_watchdog.log"
            text = log_file.read_text("utf-8") if log_file.exists() else ""
            self.assertNotIn("卡顿开始", text)
        finally:
            gu.crash_log_path = real_crash


class WatchdogLifetimeTest(unittest.TestCase):
    """产品入口丢弃返回值时，心跳 QTimer 必须存活、看门狗持续有效。"""

    def setUp(self):
        import tempfile

        import xccv.gui_utils as gu

        _app()
        self.gu = gu
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        real_crash = gu.crash_log_path
        gu.crash_log_path = lambda: Path(self.tmp.name) / "crash.log"
        self.addCleanup(setattr, gu, "crash_log_path", real_crash)
        self.log_file = Path(self.tmp.name) / "freeze_watchdog.log"

    def _read(self):
        return self.log_file.read_text("utf-8") if self.log_file.exists() else ""

    def _dispose(self, entry):
        timer, _thread, state = entry
        state["stop"] = True
        timer.stop()
        if entry in self.gu._WATCHDOG_KEEPALIVE:
            self.gu._WATCHDOG_KEEPALIVE.remove(entry)

    def test_discarded_return_value_keeps_heartbeat(self):
        import gc

        install_freeze_watchdog(threshold_ms=120, heartbeat_ms=30)  # 同产品：丢弃返回值
        entry = self.gu._WATCHDOG_KEEPALIVE[-1]
        self.addCleanup(self._dispose, entry)
        gc.collect()
        self.assertTrue(_pump_until(lambda: entry[2]["armed"], 15000),
                        "心跳 QTimer 被回收：看门狗无法布防")
        time.sleep(0.45)  # 布防后的真实卡顿
        self.assertTrue(_pump_until(lambda: "卡顿结束" in self._read(), 15000),
                        "卡顿结束未记录：心跳在卡顿后未恢复")
        self.assertIn("卡顿开始", self._read())

    def test_startup_block_before_event_loop_not_logged(self):
        install_freeze_watchdog(threshold_ms=120, heartbeat_ms=30)
        entry = self.gu._WATCHDOG_KEEPALIVE[-1]
        self.addCleanup(self._dispose, entry)
        time.sleep(0.45)  # 模拟 exec_ 前的窗口构建（无事件循环）
        self.assertTrue(_pump_until(lambda: entry[2]["armed"], 15000))
        _pump(150)
        self.assertNotIn("卡顿开始", self._read(),
                         "启动期（未布防）阻塞不应计为卡顿")


class AutoCleanupThreadTest(unittest.TestCase):
    def test_thread_cleanup_sets_none_and_deletes(self):
        from PyQt5.QtCore import QObject, QThread

        _app()

        class _Dummy(QThread):
            pass

        class _Holder(QObject):
            pass

        holder = _Holder()
        t = _Dummy()
        holder.worker = t
        auto_cleanup_thread(holder, "worker", t)
        t.start()
        t.quit()
        t.wait(2000)
        self.assertTrue(_pump_until(lambda: holder.worker is None, 15000),
                        "finished 队列投递未在超时内到达主线程")
        self.assertIsNone(holder.worker)

    def test_cleanup_identity_guard(self):
        """引用已被换成新线程时不误清新线程。"""
        from PyQt5.QtCore import QObject, QThread

        _app()

        class _Dummy(QThread):
            pass

        class _Holder(QObject):
            pass

        holder = _Holder()
        old = _Dummy()
        new = _Dummy()
        holder.worker = old
        auto_cleanup_thread(holder, "worker", old)
        holder.worker = new  # finished 触发前引用已换
        old.start()
        old.quit()
        old.wait(2000)
        _pump(200)
        self.assertIs(holder.worker, new)  # 新引用保持

# == 来源模块：test_v06_batch4_fixes ==
"""回归锁：打包阶段反馈的 bug 修复。

覆盖：单实例业务参数转发（训练项目直达）、推理服务编译态启动命令、
模型加载窗口真实服务探测、流程图空运行守卫顺序、AI 等待横幅判定。
"""

import os
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PyQt5 import QtWidgets
from PyQt5.QtNetwork import QLocalServer

_APP__v06_batch4_fixes = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class SingleInstanceForwardTest(unittest.TestCase):
    """单实例激活消息携带业务参数（训练平台已开时直达项目）。"""

    def test_payload_forwarded_to_registered_window(self):
        from xccv.single_instance import already_running, register

        received = []

        class Win(QtWidgets.QWidget):
            def on_platform_message(self, args):
                received.append(list(args))

        win = Win()
        win.show()
        register("b4test1", win)
        self.addCleanup(QLocalServer.removeServer, "xccv-b4test1")
        self.assertTrue(already_running("b4test1", ["冒烟项目"]))
        deadline = __import__("time").monotonic() + 3
        while not received and __import__("time").monotonic() < deadline:
            _APP__v06_batch4_fixes.processEvents()
        self.assertEqual(received, [["冒烟项目"]])

    def test_plain_activate_still_works(self):
        from xccv.single_instance import already_running, register

        received = []

        class Win(QtWidgets.QWidget):
            def on_platform_message(self, args):
                received.append(list(args))

        win = Win()
        win.show()
        register("b4test2", win)
        self.addCleanup(QLocalServer.removeServer, "xccv-b4test2")
        self.assertTrue(already_running("b4test2"))   # 无 payload：仅激活
        self.assertFalse(received)   # 无参数时不应触发业务钩子


class ServiceStartCommandTest(unittest.TestCase):
    """编译安装态推理服务必须走 importlib（-m 在 .pyd 下秒退）。"""

    def test_importlib_start_and_log_redirect(self):
        """真实启动路径：命令为 importlib 直调（无 -m 形态），stdio 重定向到
        platform_data/logs/service.log（日志目录自动创建，导入期崩溃也留痕）。"""
        import socket
        import subprocess

        from xccv.deploy_platform import ServicePanel, app_root

        _app()
        blocker = socket.socket()
        blocker.bind(("127.0.0.1", 0))
        free_port = blocker.getsockname()[1]
        blocker.close()
        page = ServicePanel()
        self.addCleanup(page.deleteLater)
        page.host_combo.setCurrentText("127.0.0.1")
        page.port_spin.setValue(free_port)
        page._service_ok = False
        with mock.patch("xccv.deploy_platform._service_exe_frozen",
                        return_value=None), \
                mock.patch("xccv.deploy_platform._save_service_cfg"), \
                mock.patch("xccv.gpu_monitor.query_gpu", return_value=None), \
                mock.patch("xccv.deploy_platform.subprocess.Popen") as mp:
            mp.return_value.poll.return_value = None   # 看门狗视角进程存活
            page._start_service()
        self.assertIsNotNone(page._proc)
        (cmd,), kwargs = mp.call_args
        self.assertNotIn("-m", cmd)
        self.assertIn("importlib.import_module('xccv.service.main').main()",
                      cmd[cmd.index("-c") + 1])
        logf = kwargs["stdout"]
        try:
            self.assertEqual(Path(logf.name).name, "service.log")
            self.assertEqual(kwargs["stderr"], subprocess.STDOUT)
            self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        finally:
            logf.close()
        self.assertTrue((app_root() / "platform_data" / "logs").is_dir())


class ModelLoadProbeTest(unittest.TestCase):
    """模型加载窗口独立模式不得写死"运行中"。"""

    def test_probe_returns_false_when_port_closed(self):
        from xccv.deploy_platform import ModelServiceWindow

        w = ModelServiceWindow.__new__(ModelServiceWindow)
        w._page = None
        from unittest import mock

        with mock.patch.object(ModelServiceWindow, "base_url",
                               return_value="http://127.0.0.1:59999"):
            self.assertFalse(w.service_state()[0])


class FlowRunGuardTest(unittest.TestCase):
    """流程图空运行——选图守卫必须先于模型加载。

    用 MagicMock 作 self 调未绑定方法（同 test_ann_shell.FlowPageXcvRunTest
    口径：不构造真实 FlowPage，避免测试进程析构原生崩溃）。
    """

    _LEGACY_FLOW: ClassVar[dict] = {"last_node_id": 0, "last_link_id": 0,
                    "nodes": [], "links": []}   # 无 xccv2/ 节点 → 旧链分支

    def test_no_image_selected_skips_model_load(self):
        """未选图：弹选图对话框兜底，模型加载绝不发生（守卫先于加载）。"""
        from xccv.flow_platform import FlowPage

        page = mock.MagicMock()
        page._require_flow.return_value = Path("f.json")
        page._read_flow.return_value = self._LEGACY_FLOW
        page._selected_image.return_value = None
        page._pick_image_dialog.return_value = None   # 用户取消也不加载
        with mock.patch("xccv.flow_platform.QMessageBox.question",
                        return_value=QtWidgets.QMessageBox.Yes):
            FlowPage._run_flow(page)
        page._pick_image_dialog.assert_called_once()
        page._resolve_model.assert_not_called()

    def test_selected_image_resolves_model(self):
        """已选图：正常走到模型加载（守卫不误拦）。"""
        from xccv.flow_platform import FlowPage

        page = mock.MagicMock()
        page._require_flow.return_value = Path("f.json")
        page._read_flow.return_value = self._LEGACY_FLOW
        page._is_xcv_flow.return_value = False   # 旧链分支
        page._selected_image.return_value = Path("img.png")
        with mock.patch("xccv.flow_platform.imread_unicode", return_value=None):
            FlowPage._run_flow(page)
        page._resolve_model.assert_called_once()


class AiBannerTest(unittest.TestCase):
    """AI 等待横幅——加载中显示、就绪/失败/普通消息收起。

    用最小 QMainWindow 宿主真调 MainWindow._on_ai_banner（不构造完整
    标注窗口：重模块导入顺序会改变 sip 托管，测试进程退出期原生崩溃）。
    """

    @classmethod
    def setUpClass(cls):
        _app()

    def _host(self):
        host = QtWidgets.QMainWindow()
        host._ai_banner = None
        self.addCleanup(host.close)
        return host

    def test_wait_words_shown_and_ready_hides(self):
        from labelme.app import MainWindow

        host = self._host()
        MainWindow._on_ai_banner(host, "AI 模型加载中…", None)
        banner = host._ai_banner
        self.assertIsNotNone(banner)
        self.assertEqual(banner.objectName(), "aiWaitBanner")
        self.assertTrue(banner.isVisibleTo(host))
        self.assertIn("加载中", banner.text())
        MainWindow._on_ai_banner(host, None, None)   # 就绪路径收起
        self.assertFalse(banner.isVisibleTo(host))

    def test_plain_and_failure_messages_hide_banner(self):
        from labelme.app import MainWindow

        host = self._host()
        MainWindow._on_ai_banner(host, "AI 模型加载中…", None)
        self.assertTrue(host._ai_banner.isVisibleTo(host))
        # 普通消息不属等待词：横幅收起
        MainWindow._on_ai_banner(host, "普通提示", None)
        self.assertFalse(host._ai_banner.isVisibleTo(host))
        # 失败文本：横幅保持收起且走状态栏展示
        sb = mock.MagicMock()
        with mock.patch.object(host, "statusBar", return_value=sb):
            MainWindow._on_ai_banner(host, None, "AI 模型加载失败：boom")
        self.assertFalse(host._ai_banner.isVisibleTo(host))
        sb.showMessage.assert_called_once()


class PlatformMessageHookTest(unittest.TestCase):
    """training_window 必须实现单实例业务钩子。"""

    def test_training_window_has_hook(self):
        from xccv.training.training_window import TrainingWindow

        self.assertTrue(hasattr(TrainingWindow, "on_platform_message"))

# == 来源模块：test_offline ==
"""离线权重：随包基准权重优先、完全离线训练的配置断言。

基准权重不随仓库分发（体积与许可各异），本地可选放置；对应断言在权重缺失时跳过。
"""

import os
import unittest
from pathlib import Path

from xccv.engine.dataset.base import TaskType
from xccv.engine.models.yolo import YoloModel
from xccv.engine.offline import WEIGHTS_DIR, setup_offline_weights

_HAS_YOLO11N = (WEIGHTS_DIR / "ultralytics" / "yolo11n.pt").is_file()
_HAS_YOLO11S_SEG = (WEIGHTS_DIR / "ultralytics" / "yolo11s-seg.pt").is_file()


class OfflineWeightsTest(unittest.TestCase):
    def test_setup_redirects_torch_home(self):
        """随包 torch 权重目录存在时才重定向 TORCH_HOME（无权重仓库不指向空目录）。"""
        setup_offline_weights()
        expected = str(Path(__file__).resolve().parents[1]
                        / "xccv" / "engine" / "weights" / "torch")
        if Path(expected).is_dir():
            self.assertEqual(os.environ.get("TORCH_HOME"), expected)
        else:
            self.assertNotEqual(os.environ.get("TORCH_HOME"), expected)

    def test_weights_dir_points_inside_package(self):
        self.assertTrue(str(WEIGHTS_DIR).endswith(str(Path("engine") / "weights")))

    def test_yolo_pretrained_path_points_at_bundled_dir(self):
        """随包权重在位 → 指向随包目录；缺失 → 回退裸名（运行期可见下载）。"""
        m = YoloModel("yolo11n", TaskType.DETECTION, 2, use_pretrained=True)
        if _HAS_YOLO11N:
            self.assertEqual(Path(m.init_weight),
                             WEIGHTS_DIR / "ultralytics" / "yolo11n.pt")
        else:
            self.assertEqual(Path(m.init_weight), Path("yolo11n.pt"))

    @unittest.skipUnless(_HAS_YOLO11N, "未放置基准权重 yolo11n.pt（可选）")
    def test_yolo_uses_bundled_pretrained(self):
        m = YoloModel("yolo11n", TaskType.DETECTION, 2, use_pretrained=True)
        self.assertTrue(Path(m.init_weight).is_file())

    @unittest.skipUnless(_HAS_YOLO11S_SEG, "未放置基准权重 yolo11s-seg.pt（可选）")
    def test_yolo_seg_uses_bundled_pretrained(self):
        m = YoloModel("yolo11s", TaskType.SEGMENTATION, 2, use_pretrained=True)
        self.assertTrue(Path(m.init_weight).is_file())
        self.assertIn("yolo11s-seg.pt", str(m.init_weight))

    def test_yolo_no_pretrained_still_yaml(self):
        m = YoloModel("yolo11n", TaskType.DETECTION, 2, use_pretrained=False)
        self.assertEqual(m.init_weight, "yolo11n.yaml")

if __name__ == '__main__':
    unittest.main()

# == 来源模块：test_trn_service_misc（拆并） ==
import sys
from unittest import mock


class WinQosTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "仅 Windows")
    def test_opt_out_sets_high_qos(self):
        from xccv.win_qos import opt_out_power_throttling, power_throttling_state

        self.assertTrue(opt_out_power_throttling())
        state = power_throttling_state()
        if state is None:
            self.skipTest("系统不支持查询进程节流状态")
        control, st = state
        self.assertTrue(control & 0x1, "EXECUTION_SPEED 位应被显式接管")
        self.assertEqual(st & 0x1, 0, "StateMask=0 即 HighQoS（不节流）")

    def test_opt_out_idempotent_and_safe(self):
        from xccv.win_qos import opt_out_power_throttling

        first = opt_out_power_throttling()
        self.assertEqual(opt_out_power_throttling(), first)

    def test_run_platform_opts_out(self):
        """所有平台进程入口（run_platform）都声明 HighQoS。"""
        from PyQt5.QtWidgets import QApplication, QWidget

        from xccv import platform_entry

        _ = QApplication.instance() or QApplication([])
        with mock.patch("xccv.win_qos.opt_out_power_throttling",
                        return_value=True) as m, \
                mock.patch.object(sys, "argv", ["x", "--selftest"]), \
                mock.patch("xccv.taskbar.set_process_app_user_model_id"):
            platform_entry.run_platform("unit_qos", "单测", lambda: QWidget(),
                                        enable_logging=False)
        m.assert_called_once()

    def test_main_and_service_entries_opt_out(self):
        """主界面与推理服务入口同样声明 HighQoS（真实调用入口函数验证）。

        app.main 以「已有实例转发后退出」路径驱动（opt_out 之后的重活全部
        不会发生）；service.main 打桩 uvicorn.Server（不真起服务）。
        """
        from xccv import app as app_mod
        from xccv.service import main as svc_main
        from xccv.service.config import ServiceConfig

        _ = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        with mock.patch("sys.argv", ["x"]), \
                mock.patch("xccv.taskbar.set_process_app_user_model_id"), \
                mock.patch("xccv.win_qos.opt_out_power_throttling",
                           return_value=True) as m_app, \
                mock.patch("xccv.logsetup.setup_logging"), \
                mock.patch("xccv.app.install_excepthook"), \
                mock.patch("xccv.single_instance.already_running",
                           return_value=True), self.assertRaises(SystemExit):
            app_mod.main()
        m_app.assert_called_once()

        cfg = ServiceConfig(api_key="unit-test-key",
                            metrics_key="unit-test-metrics")
        with mock.patch("xccv.service.main.load_config", return_value=cfg), \
                mock.patch("xccv.service.main.setup_logging"), \
                mock.patch("xccv.win_qos.opt_out_power_throttling",
                           return_value=True) as m_svc, \
                mock.patch("xccv.gui_utils.install_excepthook"), \
                mock.patch("uvicorn.Server"):
            svc_main.main([])
        m_svc.assert_called_once()

if __name__ == '__main__':
    unittest.main()
