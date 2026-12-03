"""训练线程：后台跑引擎训练，通过 Qt 信号把进度发给界面。"""

import logging
import time
from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal

from .project import Project

log = logging.getLogger(__name__)


def _make_reporter(thread: "TrainThread"):
    """创建把引擎回调转成线程信号的 reporter（torch 延迟导入：
    基类 TrainReporter 来自 engine.models，类定义必须后置到训练启动时）。"""
    from ..engine.models import TrainReporter

    class _QtReporter(TrainReporter):
        """把引擎回调转成线程信号；同时承载界面发来的停止请求。"""

        def __init__(self, thread_: "TrainThread"):
            super().__init__()
            self._thread = thread_

        def on_epoch(self, epoch: int, logs: dict) -> None:
            self._thread.epoch_changed.emit(epoch, dict(logs))

        def on_train_progress(self, epoch: int, batch_index: int, batch_total: int) -> None:
            self._thread.batch_progress.emit(epoch, batch_index, batch_total)

        def on_message(self, text: str, frac: float | None = None) -> None:
            self._thread.status_message.emit(
                text, -1.0 if frac is None else float(frac))

    return _QtReporter(thread)


class TrainThread(QThread):
    """一次训练任务。界面只与信号交互，不直接调用引擎。"""

    epoch_changed = pyqtSignal(int, dict)
    batch_progress = pyqtSignal(int, int, int)  # (epoch, 批序, 批总数)：轮内进度
    train_finished = pyqtSignal(bool, str, dict)  # (成功, 错误信息, 最终指标)
    status_message = pyqtSignal(str, float)  # (文本, 进度0~1；<0 = 不确定)

    def __init__(self, project: Project, run_dir, parent=None):
        super().__init__(parent)
        self.project = project
        self.run_dir = Path(run_dir)
        self._reporter = _make_reporter(self)
        self._t0 = time.time()

    def stop(self) -> None:
        """请求停止：分类/R-CNN 家族当前轮结束后生效。"""
        self._reporter.stop_requested = True

    def _resume_model_path(self):
        """解析迁移学习起始权重（装配逻辑见 train_spec；兼容旧调用点）。"""
        from .train_spec import resolve_resume_model

        return resolve_resume_model(self.project)

    def run(self) -> None:
        try:
            from .train_spec import (prepare_training, training_done_log,
                                     training_start_log)

            training_start_log(self.project, self.run_dir)
            model, cfg = prepare_training(self.project, self.run_dir)
            metrics = model.train(cfg, self._reporter)
            training_done_log(self.project, self.run_dir, self._t0)
            self.train_finished.emit(True, "", metrics)
        except Exception as e:  # 任何失败都要把原因带回界面
            log.error("训练失败: %s: %s", type(e).__name__, e, exc_info=True)
            self.train_finished.emit(False, f"{type(e).__name__}: {e}", {})

