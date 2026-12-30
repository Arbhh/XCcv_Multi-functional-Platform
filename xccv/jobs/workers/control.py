"""worker 控制行读取（协议 v1 会话态）。

父进程经 stdin 下发的控制行有两种形态：裸 ``stop``（优雅停止请求）与
JSON 对象（会话请求，至少含 cmd/id）。本模块起一个守护线程逐行读取并
逐行回调，未写完整的行不回调。

Windows 下必须 PeekNamedPipe 轮询，不能同步 ReadFile 阻塞在本管道上：
子进程内存在阻塞读 stdin 管道的线程时，multiprocessing spawn 派生的
孙进程会卡死在解释器原生启动阶段（握手互斥）；轮询空闲期不持管道。
POSIX 下用 select + os.read 读原始 fd：Linux 的 fork 子进程启动时会
sys.stdin.close()，若父进程有线程阻塞在 sys.stdin 缓冲读上，缓冲锁随
fork 被继承且无人释放，子进程会卡死在 close 处；直接读原始 fd 不触碰
缓冲对象。

读线程必须在重型导入（torch/numpy 扩展装载）完成之后启动：导入期间
启动线程会与主线程的加载器锁形成锁序倒挂死锁。启动前到达的请求行
滞留管道缓冲，线程启动后立即读到，不丢失。
"""

import json
import logging
import os
import sys
import threading
import time

log = logging.getLogger(__name__)

_POLL_SEC = 0.015     # 轮询间隔：请求-响应会话对延迟敏感，取短周期
_CHUNK = 4096


class ControlReader:
    """stdin 控制行读线程。

    on_line(dict)：每个合法控制行回调一次（裸 stop 回 {"cmd": "stop"}）；
    非法行（半截 JSON/缺 cmd）丢弃不回调。alive 在管道断开（父进程
    关闭 stdin 或退出）后转 False，调用方据此自行退出。
    """

    def __init__(self, on_line):
        self._on_line = on_line
        self.alive = True
        self._thread = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="control-reader")
        self._thread.start()

    def _run(self) -> None:
        try:
            if os.name == "nt":
                self._run_windows()
            else:
                self._run_posix()
        except Exception as e:  # noqa: BLE001  读线程异常等同管道断开
            log.debug("控制行读线程结束: %s", e)
        finally:
            self.alive = False

    def _run_posix(self) -> None:
        import select

        fd = sys.stdin.fileno()
        leftover = b""
        while True:
            ready, _, _ = select.select([fd], [], [], 0.5)
            if not ready:
                continue
            chunk = os.read(fd, _CHUNK)
            if not chunk:
                return
            leftover += chunk
            while b"\n" in leftover:
                line, leftover = leftover.split(b"\n", 1)
                text = line.decode("utf-8", "replace").strip()
                if text:
                    self._dispatch(text)

    def _run_windows(self) -> None:
        import ctypes
        import msvcrt

        try:
            handle = msvcrt.get_osfhandle(sys.stdin.fileno())
        except (OSError, ValueError):
            return
        k32 = ctypes.windll.kernel32
        # 托管路径恒以 PIPE 启动子进程；若 stdin 是文件/控制台（非管道），
        # PeekNamedPipe 立即失败会误判管道断开导致 worker 很快退出——
        # 非管道形态降级为阻塞行读（等待 EOF/控制行进）
        if k32.GetFileType(handle) != 2:   # FILE_TYPE_PIPE = 2
            log.info("stdin 非管道，Windows 控制监听降级为阻塞行读")
            try:
                for line in sys.stdin:
                    text = line.strip()
                    if text:
                        self._dispatch(text)
            except Exception:
                log.debug("stdin 行读结束", exc_info=True)
            return
        buf = ctypes.create_string_buffer(_CHUNK)
        got = ctypes.c_ulong()
        avail = ctypes.c_ulong()
        leftover = b""
        fd = sys.stdin.fileno()
        while True:
            ok = k32.PeekNamedPipe(handle, buf, _CHUNK, ctypes.byref(got),
                                   ctypes.byref(avail), None)
            if not ok:
                return          # 管道断开（父侧收尾/强杀兜底路径）
            if avail.value:
                chunk = os.read(fd, min(int(avail.value), _CHUNK))
                if not chunk:
                    return
                leftover += chunk
                while b"\n" in leftover:
                    line, leftover = leftover.split(b"\n", 1)
                    line = line.decode("utf-8", "replace").strip()
                    if line:
                        self._dispatch(line)
            time.sleep(_POLL_SEC)

    def _dispatch(self, line: str) -> None:
        if line.lower() == "stop":
            self._on_line({"cmd": "stop"})
            return
        try:
            obj = json.loads(line)
        except ValueError:
            log.debug("控制行不是合法 JSON（已丢弃）")
            return
        if isinstance(obj, dict) and obj.get("cmd"):
            self._on_line(obj)
        else:
            log.debug("控制行缺少 cmd（已丢弃）")
