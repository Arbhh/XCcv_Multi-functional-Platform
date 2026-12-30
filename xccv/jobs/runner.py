"""任务运行器：spawn / cancel / 状态订阅 / 并发闸 / 水位看门狗。

协议见 docs/job_protocol_v1.md（JSON 行事件 + hello 握手 + stop 控制行 +
退出码语义）。本模块为纯逻辑层：零 Qt、零应用层依赖。

并发闸语义：训练类（task_kind="train"）全局互斥（与 train_lock 对齐）；
其他任务类各自 <=1。闸满 spawn 抛 JobRejected（不排队阻塞调用方）。

水位看门狗：psutil 采样子进程树 RSS，超限即树终止并上报（上限默认
16384MB，XCCV_PRUNE_MEM_LIMIT_MB 可覆盖——大图训练/验证阶段存在合法的
瞬时内存峰值，水位需覆盖峰值而非均值）。
"""

import json
import logging
import os
import queue
import subprocess
import threading
import time

log = logging.getLogger(__name__)

from ..platform_win import NO_WINDOW_FLAGS as _SPAWN_FLAGS

try:
    import psutil
except Exception:  # noqa: BLE001
    psutil = None

_TRAIN_KIND = "train"
_DEFAULT_MEM_LIMIT_MB = 16384
_STOP_GRACE_SEC = 3.0
_WATCHDOG_INTERVAL_SEC = 2.0


class JobRejected(RuntimeError):
    """并发闸满（同类任务已在运行），调用方应提示而非排队。"""


class JobHandle:
    """单个托管子进程：句柄信息 + 取消入口。"""

    def __init__(self, name: str, task_kind: str, proc: subprocess.Popen):
        self.name = name
        self.task_kind = task_kind
        self._proc = proc
        self._stdin_lock = threading.Lock()
        self._out_q: queue.Queue = queue.Queue()
        self._close_lock = threading.Lock()
        self._closing = False
        self.exited = threading.Event()
        self.stderr_tail: list[str] = []   # stderr 尾部环形保留（崩溃诊断）

    @property
    def pid(self):
        return self._proc.pid

    def _start_writer(self) -> None:
        """Dedicated stdin writer thread: send_line never blocks the caller."""
        def _write() -> None:
            while True:
                item = self._out_q.get()
                if item is None:
                    return
                try:
                    with self._stdin_lock:
                        stdin = self._proc.stdin
                        if stdin is None:
                            return
                        stdin.write(item.rstrip("\n") + "\n")
                        stdin.flush()
                except Exception:  # noqa: BLE001
                    return

        threading.Thread(target=_write, daemon=True,
                         name=f"job-stdin-{self.name}").start()

    def send_line(self, text: str) -> bool:
        """写一行控制内容（裸 stop 或会话请求 JSON 行）；管道不可用返回 False。

        入队即返回，由写线程异步落管道——子进程不读 stdin 时不会卡住 UI。
        """
        if self.exited.is_set():
            return False
        self._out_q.put(text)
        return True

    def send_stop(self) -> bool:
        """写 stop 控制行（优雅停止请求）；管道不可用返回 False。"""
        return self.send_line("stop")

    def _close_pipes(self) -> None:
        """异步关闭 stdio 管道（防阻塞泵线程/ResourceWarning）。

        reader/drain 线程可能仍阻塞在管道读上（孙进程继承管道句柄时），
        同步 close 会被文件锁拖到孙进程退出——故关闭动作放后台线程。
        """
        with self._close_lock:
            if self._closing:
                return
            self._closing = True
        self._out_q.put(None)

        def _close() -> None:
            for attr in ("stdin", "stdout", "stderr"):
                try:
                    getattr(self._proc, attr).close()
                except Exception:  # noqa: BLE001
                    log.debug("作业托管降级路径（不影响主流程）")

        threading.Thread(target=_close, daemon=True,
                         name=f"job-close-{self.name}").start()

    def _kill_tree(self) -> None:
        """进程树终止（psutil 后代遍历；Windows 父杀子不传递）。"""
        if psutil is None:
            try:
                self._proc.kill()
            except Exception:  # noqa: BLE001
                log.debug("作业托管降级路径（不影响主流程）")
            return
        try:
            parent = psutil.Process(self._proc.pid)
            procs = [parent] + parent.children(recursive=True)
            for p in procs:
                try:
                    p.terminate()
                except Exception:  # noqa: BLE001
                    log.debug("作业托管降级路径（不影响主流程）")
            _, alive = psutil.wait_procs(procs, timeout=_STOP_GRACE_SEC)
            for p in alive:
                try:
                    p.kill()
                except Exception:  # noqa: BLE001
                    log.debug("作业托管降级路径（不影响主流程）")
        except Exception:  # noqa: BLE001
            try:
                self._proc.kill()
            except Exception:  # noqa: BLE001
                log.debug("作业托管降级路径（不影响主流程）")


class JobRunner:
    """任务运行器：闸 + spawn + 事件泵 + 看门狗。"""

    def __init__(self, mem_limit_mb: int | None = None):
        if mem_limit_mb is None:
            try:
                mem_limit_mb = int(
                    os.environ.get("XCCV_PRUNE_MEM_LIMIT_MB",
                                   _DEFAULT_MEM_LIMIT_MB))
            except ValueError:
                mem_limit_mb = _DEFAULT_MEM_LIMIT_MB
        self._mem_limit_mb = mem_limit_mb
        self._gates: dict = {}
        self._gates_lock = threading.Lock()
        self._jobs: list = []

    def _gate(self, task_kind: str) -> threading.BoundedSemaphore:
        with self._gates_lock:
            if task_kind not in self._gates:
                self._gates[task_kind] = threading.BoundedSemaphore(1)
            return self._gates[task_kind]
    def spawn(self, task_kind: str, cmd: list, cwd: str | None = None,
              on_event=None, on_exit=None, name: str = "") -> JobHandle:
        """拉起托管子进程；闸满抛 JobRejected。

        cmd 形如 [python, "-m", "xccv.training.train_worker", ...]；
        on_event(dict) 收每个合法 JSON 事件行；on_exit(code) 收退出码。
        """
        gate = self._gate(task_kind)
        if not gate.acquire(blocking=False):
            raise JobRejected(f"任务类 {task_kind} 已有运行中的作业（并发闸互斥）")
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            if os.name != "nt":
                # POSIX: own process group so killpg only hits the job tree
                proc = subprocess.Popen(
                    cmd, cwd=cwd, env=env,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, creationflags=_SPAWN_FLAGS,
                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                    start_new_session=True)
            else:
                proc = subprocess.Popen(
                    cmd, cwd=cwd, env=env,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, creationflags=_SPAWN_FLAGS,
                    text=True, encoding="utf-8", errors="replace", bufsize=1)
        except Exception:
            gate.release()
            raise
        handle = JobHandle(name or "job", task_kind, proc)
        handle._start_writer()
        self._jobs.append(handle)
        self._start_pump(handle, on_event, on_exit)
        return handle

    def _start_pump(self, handle: JobHandle, on_event, on_exit) -> None:
        gate = self._gate(handle.task_kind)

        def _handle_line(line: str) -> None:
            line = line.strip()
            if not line:
                return
            try:
                obj = json.loads(line)
            except Exception:  # noqa: BLE001
                log.debug("作业托管降级路径（不影响主流程）")
                return  # 半行/非 JSON 噪声丢弃
            if not isinstance(obj, dict):
                return  # 合法 JSON 但非事件对象（[1,2]/null/"x"）按噪声丢弃
            if obj.get("event") == "hello" \
                    and obj.get("protocol_version") != 1:
                # 协议 v1 轻校验：版本不符只告警不终止（防新旧壳
                # 错配静默，docs/job_protocol_v1.md）。
                log.warning("作业 %s 协议版本异常: %s（期望 1）",
                            handle.name, obj.get("protocol_version"))
            if on_event is not None:
                try:
                    on_event(obj)
                except Exception:  # log.exception 已留痕（回调异常不上抛）
                    log.exception("事件回调异常（作业 %s）", handle.name)

        def _pump() -> None:
            proc = handle._proc
            stdout = proc.stdout
            if stdout is None:
                log.warning("作业 stdout 管道缺失（pump 线程退出）")
                try:
                    handle._close_pipes()
                finally:
                    gate.release()
                    handle.exited.set()
                return
            lines: queue.Queue = queue.Queue(maxsize=4096)

            def _reader() -> None:
                try:
                    for raw in stdout:
                        lines.put(raw)
                except Exception:  # noqa: BLE001
                    log.debug("作业 stdout 读取结束（管道关闭）")
                finally:
                    lines.put(None)

            threading.Thread(target=_reader, daemon=True,
                             name=f"job-stdout-{handle.name}").start()
            eof = False
            try:
                while True:
                    try:
                        line = lines.get(timeout=0.1)
                    except queue.Empty:
                        if proc.poll() is None:
                            continue
                        # 进程已退出：短暂等待 reader 吐完尾行与 EOF 哨兵
                        # （带截止兜底）；孙进程继承管道未关也不得拖住闸/
                        # 收尾（旧缺陷，泵须在退出后亚秒级收尾）——正常管道
                        # 毫秒级排空，截止只为极端残留。
                        deadline = time.monotonic() + 0.5
                        while time.monotonic() < deadline:
                            try:
                                line = lines.get(timeout=0.1)
                            except queue.Empty:
                                continue
                            if line is None:
                                eof = True
                                break
                            _handle_line(line)
                        break
                    if line is None:
                        eof = True
                        break
                    _handle_line(line)
            except Exception:
                log.exception("作业 %s 事件泵异常", handle.name)
            finally:
                # 收尾任何一步异常都不得跳过闸释放与退出通知（否则该任务
                # 类并发闸槽位永久泄漏，后续 spawn 全部 JobRejected）。
                code = -1
                try:
                    if not eof:
                        while True:
                            try:
                                line = lines.get_nowait()
                            except queue.Empty:
                                break
                            if line is not None:
                                _handle_line(line)
                    code = proc.wait()
                    handle._close_pipes()
                    try:
                        self._jobs.remove(handle)   # 常驻 UI 进程句柄表回收
                    except ValueError:
                        pass
                except Exception:
                    log.exception("作业 %s 收尾异常", handle.name)
                finally:
                    gate.release()
                    handle.exited.set()
                if code != 0 and handle.stderr_tail:
                    # 崩溃诊断（协议 v1 §三口径）：stderr 尾部落平台日志
                    log.error("作业 %s 异常退出（代码 %s）——stderr 尾部=%s",
                              handle.name, code, handle.stderr_tail[-16:])
                if on_exit is not None:
                    try:
                        on_exit(code)
                    except Exception:  # noqa: BLE001
                        log.debug("作业托管降级路径（不影响主流程）")

        threading.Thread(target=_pump, daemon=True,
                         name=f"job-pump-{handle.name}").start()
        self._start_stderr_drain(handle)
        self._start_watchdog(handle)

    def _start_stderr_drain(self, handle: JobHandle) -> None:
        """stderr 尾部环形保留（≤64 行，崩溃诊断；协议 v1 §四.1）。"""
        proc = handle._proc

        def _drain() -> None:
            stderr = proc.stderr
            if stderr is None:
                return
            try:
                for line in stderr:
                    handle.stderr_tail.append(line.rstrip("\r\n"))
                    if len(handle.stderr_tail) > 64:
                        del handle.stderr_tail[0]
            except Exception:  # noqa: BLE001
                log.debug("stderr 排水结束（管道关闭）")

        threading.Thread(target=_drain, daemon=True,
                         name=f"job-stderr-{handle.name}").start()

    def _start_watchdog(self, handle: JobHandle) -> None:
        if psutil is None or self._mem_limit_mb <= 0:
            return

        def _watch() -> None:
            limit = self._mem_limit_mb * 1024 * 1024
            expected_ct = None
            while not handle.exited.is_set():
                time.sleep(_WATCHDOG_INTERVAL_SEC)
                if handle.exited.is_set() or handle._proc.poll() is not None:
                    return
                try:
                    parent = psutil.Process(handle._proc.pid)
                    if expected_ct is None:
                        expected_ct = parent.create_time()
                    elif abs(parent.create_time() - expected_ct) > 1e-3:
                        return   # PID 已复用：不是本作业进程，不得采样/终止
                    total = parent.memory_info().rss
                    for ch in parent.children(recursive=True):
                        try:
                            total += ch.memory_info().rss
                        except Exception:  # noqa: BLE001
                            log.debug("作业托管降级路径（不影响主流程）")
                except Exception as exc:  # noqa: BLE001
                    if psutil is not None and isinstance(
                            exc, (psutil.NoSuchProcess, psutil.ZombieProcess)):
                        return
                    log.debug("作业托管降级路径（不影响主流程）")
                    continue  # 进程已退出
                if total > limit:
                    # 终止前二次确认原进程仍在跑（防 PID 复用误杀无关进程）
                    if handle._proc.poll() is not None:
                        return
                    try:
                        if expected_ct is not None and abs(
                                psutil.Process(handle._proc.pid).create_time()
                                - expected_ct) > 1e-3:
                            return
                    except Exception:  # noqa: BLE001
                        return
                    handle._kill_tree()
                    return

        threading.Thread(target=_watch, daemon=True,
                         name=f"job-watchdog-{handle.name}").start()

    def cancel(self, handle: JobHandle, graceful: bool = True,
               grace_sec: float | None = None) -> None:
        """取消：先优雅（stop 行）后强杀（进程树）。

        grace_sec 自定义优雅宽限（训练=150s 覆盖 YOLO 最终验证落盘；
        默认 _STOP_GRACE_SEC=3s）。
        """
        grace = _STOP_GRACE_SEC if grace_sec is None else float(grace_sec)
        if handle.exited.is_set():
            return
        if not (graceful and handle.send_stop()
                and handle.exited.wait(grace)):
            handle._kill_tree()
            handle.exited.wait(_STOP_GRACE_SEC)
        handle._close_pipes()

    def active_jobs(self) -> list:
        return [h for h in self._jobs if not h.exited.is_set()]


_runner = None
_runner_lock = threading.Lock()


def job_runner() -> JobRunner:
    """进程级单例运行器（无 Qt 对象，丢弃返回值不会让设施失效）。"""
    global _runner
    with _runner_lock:
        if _runner is None:
            _runner = JobRunner()
        return _runner
