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
- 分类/R-CNN/OCR 家族：reporter.stop_requested（逐批检查：当前批结束后保存最优退出）；
- YOLO 家族（ultralytics）：置 trainer.stop——训练循环优雅退出后，
  最终验证/最优权重瘦身落盘/指标与历史照常执行（停止键语义）。

stdin 监听（Windows 用 PeekNamedPipe 轮询；POSIX 用 select + os.read 读原始
fd）：Linux 上 DataLoader 以 fork 派生工作进程，子进程启动时会
sys.stdin.close()——父进程若有线程阻塞在缓冲读 sys.stdin 上，缓冲锁随 fork
被继承且无人释放，子进程会卡死在 close 处；直接读原始 fd 不持有缓冲锁。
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


def _watch_stdin_posix(stop_flag: threading.Event, fd: int | None = None) -> None:
    """POSIX 停止监听：select + os.read 读原始 fd。

    不能在 Linux 上阻塞读缓冲对象 sys.stdin：DataLoader 以 fork 派生工作
    进程，multiprocessing 子进程启动时会 sys.stdin.close()；父进程若有线程
    正阻塞在 sys.stdin 缓冲读上，缓冲锁随 fork 被继承且无人释放，子进程
    卡死在 close 处（训练停在首个批次）。直接读原始 fd 不触碰缓冲对象。
    """
    import select

    if fd is None:
        try:
            fd = sys.stdin.fileno()
        except (OSError, ValueError):
            stop_flag.set()
            return
    buf = b""
    while True:
        try:
            ready, _, _ = select.select([fd], [], [], 0.5)
        except (OSError, ValueError) as exc:
            log.debug("stdin 监视线程退出: %s", exc)
            stop_flag.set()
            return
        if not ready:
            continue
        try:
            chunk = os.read(fd, 4096)
        except OSError as exc:
            log.debug("stdin 监视线程退出: %s", exc)
            stop_flag.set()
            return
        if not chunk:
            stop_flag.set()   # stdin EOF：父进程退出，按停止请求收尾
            return
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            if line.strip().lower() == b"stop":
                stop_flag.set()
                return


def _watch_stdin_nt(stop_flag: threading.Event) -> None:
    """PeekNamedPipe 轮询版停止监听（语义与阻塞读一致）。

    Windows 下禁止用同步 ReadFile 阻塞在本管道上：训练家族的 DataLoader
    worker 由 multiprocessing spawn 派生，父进程存在阻塞读 stdin 管道的线程
    时，spawn 握手会死锁（孙进程卡死在解释器原生启动阶段）——改用
    PeekNamedPipe 轮询，空闲期不阻塞。
    """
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


def _watch_stdin(stop_flag: threading.Event) -> None:
    """父进程写 "stop" 行即触发停止请求（管道关闭即退出）。"""
    try:
        if os.name == "nt":
            _watch_stdin_nt(stop_flag)
        else:
            _watch_stdin_posix(stop_flag)
    except Exception as exc:  # noqa: BLE001  stdin 异常不影响训练本体（父进程仍有强杀兜底）
        log.debug("stdin 监视线程退出: %s", exc)


def _resolve_trainer(model):
    """定位 ultralytics trainer：YOLO 家族的 trainer 挂在 YOLO 对象上
    （model.model.trainer），其他家族没有 trainer 属性。"""
    trainer = getattr(model, "trainer", None)
    if trainer is None:
        trainer = getattr(getattr(model, "model", None), "trainer", None)
    return trainer


def _request_trainer_stop(model) -> bool:
    """把停止请求落到 ultralytics trainer（YOLO）：置 stop 并触发批级定时停止。

    ultralytics 只在轮末检查 trainer.stop；CPU 长轮次会拖过停止宽限被强杀。
    置极小 time 走其「定时停止」路径，在当前优化步后跳出批循环，随后照常
    验证/保存最优/上报指标（status=interrupted）。
    """
    trainer = _resolve_trainer(model)
    if trainer is None:
        return False
    try:
        trainer.stop = True
        args = getattr(trainer, "args", None)
        if args is not None and not getattr(args, "time", None):
            args.time = 1e-6
    except Exception as exc:  # noqa: BLE001  属性置位失败不终止训练
        log.debug("trainer.stop 置位失败: %s", exc)
        return False
    return True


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

    # 训练子进程日志落 platform_data/logs/training.log（与桥宿主同文件追加）：
    # stdout 是 JSON 行协议，日志只写文件不写 stdout；未捕获异常进 crash.log。
    from .. import __version__
    from ..gui_utils import install_excepthook
    from ..logsetup import setup_logging

    setup_logging("training", console=False,
                  banner=f"===== XCcv training 训练子进程启动  v{__version__} =====")
    install_excepthook("XCcv 训练子进程")
    log.info("训练子进程启动: pid=%d project_file=%s run_dir=%s",
             os.getpid(), args.project_file, args.run_dir)

    _emit({"event": "hello", "protocol_version": 1, "task_kind": "train",
           "pid": os.getpid()})

    stop_flag = threading.Event()
    done_flag = threading.Event()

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
            额外置 trainer.stop 并触发批级定时停止——训练循环在当前批结束后
            优雅退出，最终验证与落盘照常执行。"""
            while not done_flag.is_set():
                if stop_flag.is_set():
                    reporter.stop_requested = True
                    if _request_trainer_stop(model):
                        return
                    if getattr(model, "family", "") != "yolo":
                        return
                    # YOLO trainer 尚未装配完成（仍在加载权重/建网）：继续轮询，
                    # 就绪后立即置位（否则停止请求落空）
                time.sleep(0.5)

        reporter = _JsonReporter()
        # stdin 监视线程必须在重型导入（torch/numpy DLL 装载）完成之后启动：
        # 导入期间启动 Python 线程会与主线程的加载器锁形成 CRT 锁序倒挂
        # 死锁（Windows 实测：子进程卡死在 numpy 扩展装载）。启动前到达的
        # "stop" 行滞留管道缓冲，线程启动后立即读到，不丢失。
        threading.Thread(target=_watch_stdin, args=(stop_flag,),
                         daemon=True).start()
        threading.Thread(target=_stop_bridge, daemon=True).start()
        metrics = model.train(cfg, reporter)
        done_flag.set()
        training_done_log(project, args.run_dir, time.time())
        _emit({"event": "done", "ok": True, "message": "",
               "metrics": dict(metrics or {})})
        return 0
    except Exception as e:    # 失败原因必须带回界面
        done_flag.set()
        log.exception("训练子进程异常终止: %s: %s", type(e).__name__, e)
        message = f"{type(e).__name__}: {e}"
        try:
            _emit({"event": "error", "message": message})
            _emit({"event": "done", "ok": False,
                   "message": message, "metrics": {}})
        except Exception as exc:  # noqa: BLE001  上报通道断裂只降级记录
            log.debug("失败原因上报失败（缓冲断裂）: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
