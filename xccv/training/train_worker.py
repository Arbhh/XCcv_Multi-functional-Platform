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
import os
import sys
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()


def _engine_env_text() -> str:
    """引擎环境自报：环境目录 · torch 版本 · 计算设备。

    引擎 venv 在 Windows 上由启动器转交基础解释器执行，进程映像是
    基础解释器路径而非 venv 路径——任务管理器无法据此判断环境归属，
    以本行的 torch 版本/设备为准。
    """
    import torch

    if torch.cuda.is_available():
        device = f"CUDA（{torch.cuda.get_device_name(0)}）"
    else:
        device = "CPU"
    return f"{Path(sys.prefix).name} · torch {torch.__version__} · {device}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="XCcv 训练子进程")
    ap.add_argument("--project-file", required=True,
                    help="project.json 确切路径（父进程按运行态 PROJECTS_DIR 定位）")
    ap.add_argument("--run-dir", required=True, help="本次训练输出目录")
    args = ap.parse_args(argv)

    _emit({"event": "hello", "protocol_version": 1, "task_kind": "train",
           "pid": os.getpid()})

    stop_flag = threading.Event()
    done_flag = threading.Event()

    def _watch_stdin() -> None:
        """父进程写 "stop" 行即触发停止请求（管道关闭即退出）。

        Windows 下禁止用同步 ReadFile 阻塞在本管道上：训练家族的
        DataLoader worker 由 multiprocessing spawn 派生，父进程存在
        阻塞读 stdin 管道的线程时，spawn 握手会死锁（孙进程卡死在
        解释器原生启动阶段）——改用 PeekNamedPipe 轮询，空闲期不阻塞。
        """
        if os.name == "nt":
            _watch_stdin_nt()
            return
        try:
            for line in sys.stdin:
                if line.strip().lower() == "stop":
                    stop_flag.set()
                    return
            stop_flag.set()   # stdin EOF：父进程退出，按停止请求收尾
        except Exception as exc:  # noqa: BLE001  stdin 异常不影响训练本体（父进程仍有强杀兜底）
            log.debug("stdin 监视线程退出: %s", exc)

    def _watch_stdin_nt() -> None:
        """PeekNamedPipe 轮询版停止监听（语义与阻塞读一致）。"""
        import ctypes
        import msvcrt

        try:
            handle = msvcrt.get_osfhandle(sys.stdin.fileno())
        except (OSError, ValueError):
            return
        k32 = ctypes.windll.kernel32
        buf = ctypes.create_string_buffer(4096)
        got = ctypes.c_ulong()
        avail = ctypes.c_ulong()
        leftover = b""
        while True:
            ok = k32.PeekNamedPipe(handle, buf, 4096, ctypes.byref(got),
                                   ctypes.byref(avail), None)
            if not ok:
                stop_flag.set()  # 管道断开（父进程退出）→ 按停止请求收尾
                return
            if avail.value:
                chunk = os.read(sys.stdin.fileno(),
                                min(int(avail.value), 4096))
                if not chunk:
                    stop_flag.set()
                    return
                leftover += chunk
                while b"\n" in leftover:
                    line, leftover = leftover.split(b"\n", 1)
                    if line.strip().lower() == b"stop":
                        stop_flag.set()
                        return
            time.sleep(0.3)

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
        try:
            _emit({"event": "status", "text": _engine_env_text(), "frac": None})
        except Exception:  # noqa: BLE001  环境自报失败不影响训练本体
            log.debug("引擎环境自报失败")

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
