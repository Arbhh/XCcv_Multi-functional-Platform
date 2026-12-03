"""训练子进程入口：训练执行与 UI 进程隔离（崩溃不拖垮界面、全局态互不污染）。

复用剪枝子进程先例（JSON 行协议 + 独立进程 + 父侧托管）：

    python -m xccv.training.train_worker --project <项目名> --run-dir <目录>

stdout 行协议（每行一个 JSON，写后即 flush）：
    {"event": "status", "text": ..., "frac": number|null}
    {"event": "batch",  "epoch": n, "batch": i, "total": t}
    {"event": "epoch",  "epoch": n, "logs": {...}}
    {"event": "done",   "ok": true|false, "message": "...", "metrics": {...}}
退出码：0 = 正常收尾（done 已发）；1 = 异常（error 已发或崩溃）。

停止语义：stdin 收到 "stop" 行 →
- 分类/R-CNN/OCR 家族：reporter.stop_requested（当前轮结束后保存最优退出）；
- YOLO 家族（ultralytics）：置 trainer.stop——训练循环优雅退出后，
  最终验证/最优权重瘦身落盘/指标与历史照常执行（停止键语义）。
"""

import argparse
import json
import logging
import sys
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="XCcv 训练子进程")
    ap.add_argument("--project-file", required=True,
                    help="project.json 确切路径（父进程按运行态 PROJECTS_DIR 定位）")
    ap.add_argument("--run-dir", required=True, help="本次训练输出目录")
    args = ap.parse_args(argv)

    stop_flag = threading.Event()
    done_flag = threading.Event()

    def _watch_stdin() -> None:
        """父进程写 "stop" 行即触发停止请求（进程无控制台输入时阻塞返回）。"""
        try:
            for line in sys.stdin:
                if line.strip().lower() == "stop":
                    stop_flag.set()
                    return
        except Exception as exc:  # noqa: BLE001  stdin 异常不影响训练本体（父进程仍有强杀兜底）
            log.debug("stdin 监视线程退出: %s", exc)

    try:
        from ..engine.models import TrainReporter
        from .project import load_project_file
        from .train_spec import prepare_training, training_done_log, training_start_log

        class _JsonReporter(TrainReporter):
            """引擎回调 → JSON 行协议（与 TrainThread 的 Qt 信号同形）。"""

            def on_epoch(self, epoch: int, logs: dict) -> None:
                _emit({"event": "epoch", "epoch": int(epoch),
                       "logs": dict(logs or {})})

            def on_train_progress(self, epoch: int, batch_index: int,
                                  batch_total: int) -> None:
                _emit({"event": "batch", "epoch": int(epoch),
                       "batch": int(batch_index), "total": int(batch_total)})

            def on_message(self, text: str, frac=None) -> None:
                _emit({"event": "status", "text": str(text),
                       "frac": None if frac is None else float(frac)})

        project = load_project_file(args.project_file)
        training_start_log(project, args.run_dir)
        model, cfg = prepare_training(project, Path(args.run_dir))

        def _stop_bridge() -> None:
            """停止请求落地：置 stop_requested；YOLO（ultralytics trainer 在位）
            额外置 trainer.stop 优雅退出——最终验证与落盘照常执行。"""
            while not done_flag.is_set():
                if stop_flag.is_set():
                    reporter.stop_requested = True
                    trainer = getattr(model, "trainer", None)
                    if trainer is not None:
                        try:
                            trainer.stop = True
                        except Exception as exc:  # noqa: BLE001  属性置位失败不终止训练
                            log.debug("trainer.stop 置位失败: %s", exc)
                    return
                time.sleep(0.5)

        reporter = _JsonReporter()
        # stdin 监视线程必须在重型导入（torch/numpy DLL 装载）完成之后启动：
        # 导入期间启动 Python 线程会与主线程的加载器锁形成 CRT 锁序倒挂
        # 死锁（Windows 实测：子进程卡死在 numpy 扩展装载）。启动前到达的
        # "stop" 行滞留管道缓冲，线程启动后立即读到，不丢失。
        threading.Thread(target=_watch_stdin, daemon=True).start()
        threading.Thread(target=_stop_bridge, daemon=True).start()
        metrics = model.train(cfg, reporter)
        done_flag.set()
        training_done_log(project, args.run_dir, time.time())
        _emit({"event": "done", "ok": True, "message": "",
               "metrics": dict(metrics or {})})
        return 0
    except Exception as e:  # noqa: BLE001   失败原因必须带回界面
        done_flag.set()
        try:
            _emit({"event": "done", "ok": False,
                   "message": f"{type(e).__name__}: {e}", "metrics": {}})
        except Exception as exc:  # noqa: BLE001  上报通道断裂只降级记录
            log.debug("失败原因上报失败（缓冲断裂）: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
