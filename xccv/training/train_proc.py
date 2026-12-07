"""训练子进程父侧托管：jobs 运行器 + JSON 行协议 + 停止升级。

对 UI 暴露与 TrainThread 相同的四个信号（epoch_changed / batch_progress /
train_finished / status_message）——训练页切换执行载体零改动；额外提供
isRunning()（语言重建忙判定 / 关窗保护共用判定），与 finished（内部生命周期
信号，供 auto_cleanup 收尾）。

执行载体：xccv/jobs/ 运行器（subprocess + 事件泵线程 + 进程树
终止）替代原 QProcess——与剪枝/批量任务统一托管语义（docs/job_protocol_v1.md）。
事件回调在工作线程执行，Qt 信号 emit 为跨线程队列投递，槽在 UI 线程收。

停止语义：先写 "stop" 行走优雅路径（分类/R-CNN 轮末保存；YOLO 经
trainer.stop 优雅退出并完成最终落盘）；宽限期（默认 150 秒，覆盖 YOLO
最终验证+瘦身落盘）未退出则进程树强杀。崩溃隔离：子进程异常退出（含崩溃）
上报错误，UI 进程不受影响。
"""

import logging
from pathlib import Path

from PyQt5.QtCore import QObject, QTimer, pyqtSignal

from ..jobs import JobRejected, job_runner
from .train_lock import release as release_lock

log = logging.getLogger(__name__)

_STOP_GRACE_SEC = 150   # 优雅停止宽限：覆盖 YOLO 最终验证/瘦身落盘/指标写出


class TrainProc(QObject):
    """一次训练任务的子进程托管（接口与 TrainThread 对齐）。"""

    epoch_changed = pyqtSignal(int, dict)
    batch_progress = pyqtSignal(int, int, int)     # (epoch, 批序, 批总数)
    train_finished = pyqtSignal(bool, str, dict)   # (成功, 错误信息, 最终指标)
    status_message = pyqtSignal(str, float)        # (文本, 进度0~1；<0 = 不确定)
    finished = pyqtSignal()                        # 进程收尾（auto_cleanup 用）
    _cleanupUi = pyqtSignal()                      # 泵线程 → UI 线程收尾投递

    def __init__(self, project, run_dir, parent=None):
        super().__init__(parent)
        self.project = project
        self.run_dir = Path(run_dir)
        self._handle = None            # jobs.JobHandle
        self._result: tuple | None = None      # (ok, message, metrics)
        self._done_emitted = False
        self._grace_timer: QTimer | None = None
        self._cleanupUi.connect(self._stop_grace_timer)

    # ---- 生命周期 ----
    def start(self) -> None:
        from ..app_paths import app_root, engine_python

        try:
            self._handle = job_runner().spawn(
                "train",
                [engine_python(), "-m", "xccv.training.train_worker",
                 "--project-file",
                 str(Path(self.project.project_dir) / "project.json"),
                 "--run-dir", str(self.run_dir)],
                cwd=str(app_root()),
                on_event=self._dispatch, on_exit=self._on_finished,
                name=f"train-{self.project.name}")
        except JobRejected as exc:
            log.error("训练子进程被并发闸拒绝: %s", exc)
            self._finish_failure(
                "已有训练任务在运行（并发互斥），请等待其结束后再开始。")
            return
        except Exception:  # log.exception 已留痕（启动失败立即错误收尾）
            log.exception("训练子进程启动失败")
            self._finish_failure("训练子进程启动失败——详情见 "
                                 "platform_data/logs/training.log")
            return
        log.info("启动训练子进程: 项目=%s 输出=%s 引擎环境=%s",
                self.project.name, self.run_dir, engine_python())

    def stop(self) -> None:
        """请求停止：先优雅（stdin "stop"），宽限期后强杀。"""
        handle = self._handle
        if handle is None or handle.exited.is_set():
            return
        log.info("训练停止请求已发送（优雅路径）")
        if not handle.send_stop():
            log.debug("停止请求写入 stdin 失败（走宽限期强杀兜底）")
        if self._grace_timer is None:
            self._grace_timer = QTimer(self)
            self._grace_timer.setSingleShot(True)
            self._grace_timer.timeout.connect(self._force_kill)
            self._grace_timer.start(_STOP_GRACE_SEC * 1000)

    def _force_kill(self) -> None:
        handle = self._handle
        if handle is None or handle.exited.is_set():
            return
        log.warning("训练子进程未在宽限期 %ss 内退出，强制终止（PID %s）",
                    _STOP_GRACE_SEC, handle.pid)
        job_runner().cancel(handle, graceful=False)

    def isRunning(self) -> bool:
        """与 QThread.isRunning 同名兼容：关窗保护/语言重建忙判定共用。"""
        return self._handle is not None and not self._handle.exited.is_set()

    # ---- 协议 ----
    def _dispatch(self, ev: dict) -> None:
        """事件分发（jobs 事件泵线程执行；Qt 信号跨线程队列投递）。"""
        kind = ev.get("event")
        if kind == "hello":
            ver = ev.get("protocol_version")
            if ver != 1:
                log.warning("训练子进程协议版本异常: %s（期望 1）", ver)
        elif kind == "epoch":
            self.epoch_changed.emit(int(ev.get("epoch", 0)),
                                    dict(ev.get("logs") or {}))
        elif kind == "batch":
            self.batch_progress.emit(int(ev.get("epoch", 0)),
                                     int(ev.get("batch", 0)),
                                     int(ev.get("total", 0)))
        elif kind == "status":
            frac = ev.get("frac")
            self.status_message.emit(str(ev.get("text", "")),
                                     -1.0 if frac is None else float(frac))
        elif kind == "done":
            ok = bool(ev.get("ok"))
            self._result = (ok, str(ev.get("message") or ""),
                            dict(ev.get("metrics") or {}))

    def _finish_failure(self, message: str) -> None:
        """启动失败/异常收尾：错误上报 + 锁释放 + finished（防 UI 悬挂）。"""
        if self._done_emitted:
            return
        self._done_emitted = True
        try:
            release_lock()
        finally:
            self.train_finished.emit(False, message, {})
            self._handle = None
            self.finished.emit()

    def _stop_grace_timer(self) -> None:
        """UI 线程槽：停宽限计时器（QTimer 禁止跨线程操作）。"""
        if self._grace_timer is not None:
            self._grace_timer.stop()
            self._grace_timer = None

    def _on_finished(self, code: int) -> None:
        """进程退出（jobs 事件泵线程；on_exit 回调）。

        本回调在事件泵线程执行——禁止直接操作 QTimer 等 UI 线程对象；
        宽限计时器的停止经 _cleanupUi 信号队列投递回 UI 线程（宽限到期
        的 _force_kill 已有 handle.exited 守卫，正常退出不会误杀）。
        """
        self._cleanupUi.emit()
        if not self._done_emitted:
            self._done_emitted = True
            if self._result is not None:
                ok, message, metrics = self._result
                if ok:
                    log.info("训练子进程收尾: 成功")
                else:
                    log.warning("训练子进程收尾: 失败（%s）", message)
                self.train_finished.emit(ok, message, metrics)
            else:
                log.error("训练子进程异常退出（代码 %s）", code)
                self.train_finished.emit(
                    False, f"训练进程异常退出（代码 {code}）——"
                           "详情见 platform_data/logs/training.log", {})
        try:
            release_lock()
        finally:
            self._handle = None
            self.finished.emit()
