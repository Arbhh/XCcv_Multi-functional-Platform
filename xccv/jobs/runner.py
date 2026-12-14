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
import subprocess
import threading
import time

log = logging.getLogger(__name__)

try:
    import psutil
except Exception:  # noqa: BLE001
    psutil = None

_TRAIN_KIND = "train"
# Windows 子进程不弹控制台窗口：界面层经 pythonw 拉起时无控制台可继承，
# 控制台程序默认各新建一张可见窗口。CREATE_NO_WINDOW 改发隐藏控制台，
# 孙进程（DataLoader 工作进程等）随之继承，整棵进程树无窗口。
_SPAWN_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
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
        self.exited = threading.Event()
        self.stderr_tail: list[str] = []   # stderr 尾部环形保留（崩溃诊断）

    @property
    def pid(self):
        return self._proc.pid

    def send_line(self, text: str) -> bool:
        """写一行控制内容（裸 stop 或会话请求 JSON 行）；管道不可用返回 False。"""
        try:
            with self._stdin_lock:
                stdin = self._proc.stdin
                if stdin is None:
                    return False
                stdin.write(text.rstrip("\n") + "\n")
                stdin.flush()
            return True
        except Exception:  # noqa: BLE001
            return False

    def send_stop(self) -> bool:
        """写 stop 控制行（优雅停止请求）；管道不可用返回 False。"""
        return self.send_line("stop")

    def _close_pipes(self) -> None:
        """关闭 stdio 管道（防 ResourceWarning；子进程退出后调用）。"""
        for attr in ("stdin", "stdout", "stderr"):
            try:
                getattr(self._proc, attr).close()
            except Exception:  # noqa: BLE001
                log.debug("作业托管降级路径（不影响主流程）")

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
            proc = subprocess.Popen(
                cmd, cwd=cwd, env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, creationflags=_SPAWN_FLAGS,
                text=True, encoding="utf-8", errors="replace", bufsize=1)
        except Exception:
            gate.release()
            raise
        handle = JobHandle(name or "job", task_kind, proc)
        self._jobs.append(handle)
        self._start_pump(handle, on_event, on_exit)
        return handle

    def _start_pump(self, handle: JobHandle, on_event, on_exit) -> None:
        gate = self._gate(handle.task_kind)

        def _pump() -> None:
            proc = handle._proc
            stdout = proc.stdout
            if stdout is None:
                log.warning("作业 stdout 管道缺失（pump 线程退出）")
                return
            try:
                for line in stdout:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:  # noqa: BLE001
                        log.debug("作业托管降级路径（不影响主流程）")
                        continue  # 半行/非 JSON 噪声丢弃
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
            finally:
                code = proc.wait()
                handle.exited.set()
                handle._close_pipes()
                if code != 0 and handle.stderr_tail:
                    # 崩溃诊断（协议 v1 §三口径）：stderr 尾部落平台日志
                    log.error("作业 %s 异常退出（代码 %s）——stderr 尾部=%s",
                              handle.name, code, handle.stderr_tail[-16:])
                try:
                    self._jobs.remove(handle)   # 常驻 UI 进程句柄表回收
                except ValueError:
                    pass
                gate.release()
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
            while not handle.exited.is_set():
                time.sleep(_WATCHDOG_INTERVAL_SEC)
                if handle.exited.is_set():
                    return
                try:
                    parent = psutil.Process(handle._proc.pid)
                    total = parent.memory_info().rss
                    for ch in parent.children(recursive=True):
                        try:
                            total += ch.memory_info().rss
                        except Exception:  # noqa: BLE001
                            log.debug("作业托管降级路径（不影响主流程）")
                except Exception:  # noqa: BLE001
                    log.debug("作业托管降级路径（不影响主流程）")
                    continue  # 进程已退出
                if total > limit:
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
