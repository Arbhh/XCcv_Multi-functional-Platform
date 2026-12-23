"""进程运行辅助（零 Qt）。

用 pythonw（无控制台）启动时，sys.stdout / sys.stderr 是 None，任何库往里
写内容都会抛 AttributeError；服务入口统一先调用 ensure_console_streams()
兜底重定向。crash_log_path / install_excepthook 提供崩溃留痕。
"""

import logging
import os
import sys
import threading
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)


def ensure_console_streams() -> None:
    """兜底重定向 stdout/stderr：None（pythonw 正常态）或继承自无控制台
    父进程的无效句柄都统一指向 devnull。"""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8",  # noqa: SIM115 - 进程生命周期标准流句柄
                                    errors="replace"))
            continue
        try:
            stream.flush()
        except Exception:  # noqa: BLE001  控制台流兜底：pythonw 环境差异属预期
            log.debug("控制台流兜底失败（pythonw 环境差异，不影响运行）")
            try:
                setattr(sys, name, open(os.devnull, "w", encoding="utf-8",  # noqa: SIM115 - 进程生命周期标准流句柄
                                        errors="replace"))
            except OSError:
                pass


def crash_log_path() -> Path:
    """崩溃日志位置：运行根（app_paths.app_root）旁的 platform_data/logs，
    不可写则回退临时目录。"""
    from .app_paths import app_root

    candidates = [app_root() / "platform_data" / "logs",
                  Path(os.environ.get("TEMP", str(app_root()))) / "xccv"]
    for d in candidates:
        try:
            d.mkdir(parents=True, exist_ok=True)
            probe = d / ".write_probe"
            probe.write_text("", encoding="utf-8")
            probe.unlink()
            return d / "crash.log"
        except Exception:  # noqa: BLE001  探测面：候选目录不可写即跳过
            log.debug("崩溃日志候选目录探测失败（跳过该候选）")
            continue
    return candidates[-1] / "crash.log"


def install_excepthook(context: str) -> None:
    """未捕获异常写入 crash.log 与平台日志，避免进程静默失败。"""

    def _hook(tp, val, tb):
        import traceback

        text = "".join(traceback.format_exception(tp, val, tb))
        try:
            logging.getLogger("xccv.crash").critical(
                f"未捕获异常（{context}，线程={threading.current_thread().name}）\n{text}")
        except Exception:  # noqa: BLE001, S110 - 崩溃上报自身失败不得再抛（防递归）
            pass
        path = crash_log_path()
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] {context}\n{text}")
        except Exception:  # noqa: BLE001, S110 - 崩溃日志写失败已由后续路径兜底
            pass

    sys.excepthook = _hook
    if hasattr(threading, "excepthook"):
        def _thread_hook(args):
            _hook(args.exc_type, args.exc_value, args.exc_traceback)

        threading.excepthook = _thread_hook
