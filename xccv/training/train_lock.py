"""训练互斥硬闸：进程级"同时只允许一个训练"。

训练独占 GPU 显存与数据集窗口；全局态（TF32/种子/确定性算法/RCNN 损失
补丁）已随子进程化天然隔离，但平台单实例多窗口仍可同时开多个训练
——本闸保证全局同时最多一个训练任务：第二个窗口开始训练时明确提示
"等待当前训练结束或先停止"（不做自动排队）。

实现：锁文件 platform_data/train.lock（O_CREAT|O_EXCL 原子创建），内容 =
{pid, project, started}。持有进程退出即 pid 失活，下次获取自动回收残留锁
（崩溃/断电兜底）。锁的释放点 = 训练子进程收尾（成败皆释放）。
"""

import json
import logging
import os
import time
from pathlib import Path

from ..app_paths import app_root

log = logging.getLogger(__name__)

LOCK_FILENAME = "train.lock"


def _lock_path() -> Path:
    return app_root() / "platform_data" / LOCK_FILENAME


def _pid_alive(pid: int) -> bool:
    try:
        import psutil

        return psutil.pid_exists(int(pid))
    except ImportError:
        # psutil 不可用时保守判定存活（宁可误拒也不误放行）
        try:
            os.kill(int(pid), 0)
            return True
        except OSError:
            return False
    except Exception as exc:  # noqa: BLE001  psutil 异常同样保守判定
        log.debug("psutil pid_exists 异常，改用 os.kill 探测: %s", exc)
        try:
            os.kill(int(pid), 0)
            return True
        except OSError:
            return False


def acquire(project_name: str) -> dict | None:
    """尝试获取训练闸。成功返回 None 并持有锁；失败返回持有者信息 dict。

    残留锁（持有 pid 已死）自动回收后重试一次。
    """
    path = _lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"pid": os.getpid(), "project": str(project_name),
               "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    for attempt in (1, 2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            finally:
                os.close(fd)
            return None
        except FileExistsError:
            holder = _read_holder(path)
            if holder and not _pid_alive(holder.get("pid", 0)):
                log.warning("训练闸残留锁自动回收（持有 pid %s 已退出）: %s",
                            holder.get("pid"), holder.get("project"))
                try:
                    path.unlink()
                except OSError:
                    return holder
                continue
            return holder or {"project": "?", "pid": 0,
                              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    return {"project": "?", "pid": 0, "started": time.strftime("%Y-%m-%d %H:%M:%S")}


def _read_holder(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:   # 缺失/半截锁文件：按无持有者处理
        log.debug("锁文件读取失败（按无持有者处理）: %s: %s", path, exc)
        return None


def release() -> None:
    """释放训练闸（仅当锁内容指向本进程时删除——防误删他窗的锁）。"""
    path = _lock_path()
    holder = _read_holder(path)
    if holder and holder.get("pid") == os.getpid():
        try:
            path.unlink()
        except OSError:
            pass
