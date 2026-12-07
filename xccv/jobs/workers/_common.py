"""worker 公用件：stdout 事件行原子写出、引擎环境自报。"""

import json
import sys
import threading
from pathlib import Path

_EMIT_LOCK = threading.Lock()   # 进度回调与主流程共写 stdout——整行原子


def emit(**kw) -> None:
    """写一行事件（协议 v1：UTF-8 JSON、写后即 flush、持锁整行原子）。"""
    line = json.dumps(kw, ensure_ascii=False, default=str)
    with _EMIT_LOCK:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def engine_env_text() -> str:
    """引擎环境自报：环境目录 · torch 版本 · 计算设备。

    引擎 venv 在 Windows 上由启动器转交基础解释器执行，进程映像是
    基础解释器路径而非 venv 路径——以本行的 torch 版本/设备为准。
    """
    import torch

    if torch.cuda.is_available():
        device = f"CUDA（{torch.cuda.get_device_name(0)}）"
    else:
        device = "CPU"
    return f"{Path(sys.prefix).name} · torch {torch.__version__} · {device}"
