"""训练子进程父侧托管：QProcess + JSON 行协议解析 + 停止升级。

对 UI 暴露与 TrainThread 相同的四个信号（epoch_changed / batch_progress /
train_finished / status_message）——训练页切换执行载体零改动；额外提供
isRunning()（语言重建忙判定 / 关窗保护共用判定），与 finished（内部生命周期
信号，供 auto_cleanup 收尾）。

停止语义：先写 "stop" 行走优雅路径（分类/R-CNN 轮末保存；YOLO 经
trainer.stop 优雅退出并完成最终落盘）；宽限期（默认 150 秒，覆盖 YOLO
最终验证+瘦身落盘）未退出则 taskkill /T /F 强杀。崩溃隔离：子进程异常
退出（含崩溃）上报错误，UI 进程不受影响。
"""

import json
import logging
import subprocess
import sys
from pathlib import Path

from PyQt5.QtCore import QObject, QProcess, QTimer, pyqtSignal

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

    def __init__(self, project, run_dir, parent=None):
        super().__init__(parent)
        self.project = project
        self.run_dir = Path(run_dir)
        self._proc: QProcess | None = None
        self._buf = ""
        self._result: tuple | None = None      # (ok, message, metrics)
        self._done_emitted = False
        self._grace_timer: QTimer | None = None

    # ---- 生命周期 ----
    def start(self) -> None:
        from ..app_paths import app_root

        proc = QProcess(self)
        proc.setProgram(sys.executable)
        proc.setArguments(["-m", "xccv.training.train_worker",
                           "--project-file",
                           str(Path(self.project.project_dir) / "project.json"),
                           "--run-dir", str(self.run_dir)])
        proc.setWorkingDirectory(str(app_root()))
        proc.setProcessChannelMode(QProcess.SeparateChannels)
        proc.readyReadStandardOutput.connect(self._drain)
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(self._on_error)
        self._proc = proc
        log.info("启动训练子进程: 项目=%s 输出=%s", self.project.name, self.run_dir)
        proc.start()

    def stop(self) -> None:
        """请求停止：先优雅（stdin "stop"），宽限期后强杀。"""
        if self._proc is None or not self.isRunning():
            return
        log.info("训练停止请求已发送（优雅路径）")
        try:
            self._proc.write(b"stop\n")
        except Exception as exc:  # noqa: BLE001  写失败走宽限期强杀兜底
            log.debug("停止请求写入 stdin 失败: %s", exc)
        if self._grace_timer is None:
            self._grace_timer = QTimer(self)
            self._grace_timer.setSingleShot(True)
            self._grace_timer.timeout.connect(self._force_kill)
            self._grace_timer.start(_STOP_GRACE_SEC * 1000)

    def _force_kill(self) -> None:
        proc = self._proc
        if proc is None or proc.state() == QProcess.NotRunning:
            return
        log.warning("训练子进程未在宽限期 %ss 内退出，强制终止（PID %s）",
                    _STOP_GRACE_SEC, proc.processId())
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID",
                            str(proc.processId())],
                           capture_output=True, timeout=15, check=False)
        except Exception as exc:  # noqa: BLE001  taskkill 失败仍有 QProcess.kill
            log.debug("taskkill 强制终止失败: %s", exc)
        proc.kill()

    def isRunning(self) -> bool:
        """与 QThread.isRunning 同名兼容：关窗保护/语言重建忙判定共用。"""
        return (self._proc is not None
                and self._proc.state() != QProcess.NotRunning)

    # ---- 协议 ----
    def _drain(self) -> None:
        proc = self._proc
        if proc is None:
            return
        self._buf += bytes(proc.readAllStandardOutput()).decode(
            "utf-8", "replace")
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                log.debug("训练子进程非协议行: %.120s", line)
                continue
            self._dispatch(ev)

    def _dispatch(self, ev: dict) -> None:
        kind = ev.get("event")
        if kind == "epoch":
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

    def _on_error(self, error) -> None:
        # FailedToStart：QProcess 不会再发 finished——兜底收尾防 UI 悬挂"训练中"
        if self._proc is not None \
                and self._proc.state() == QProcess.NotRunning \
                and not self._done_emitted:
            log.error("训练子进程启动失败: %s", error)
            self._done_emitted = True
            try:
                release_lock()
            finally:
                self.train_finished.emit(
                    False, "训练子进程启动失败——详情见 "
                           "platform_data/logs/training.log", {})
                self._proc = None
                self.finished.emit()

    def _on_finished(self, *_) -> None:
        if self._grace_timer is not None:
            self._grace_timer.stop()
            self._grace_timer = None
        if self._proc is not None:
            self._drain()   # 收尾排水（done 行常滞留缓冲）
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
                code = self._proc.exitCode() if self._proc is not None else -1
                log.error("训练子进程异常退出（代码 %s）", code)
                self.train_finished.emit(
                    False, f"训练进程异常退出（代码 {code}）——"
                           "详情见 platform_data/logs/training.log", {})
        try:
            release_lock()
        finally:
            self._proc = None
            self.finished.emit()
