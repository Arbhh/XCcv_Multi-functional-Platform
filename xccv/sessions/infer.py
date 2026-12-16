"""常驻引擎会话：界面层/桥层与常驻引擎子进程之间的请求-响应客户端。

会话托管在 jobs 运行器上（协议 v1 会话态）：首次请求才拉起 worker（空闲
时零引擎子进程）；请求行写入与结果读取都在后台线程完成，调用线程不会
阻塞在管道上。回调在工作线程触发——界面层须自行转回界面线程。

会话内同一时刻只处理一个请求；同一通道的连续请求只保留最新一条（旧
请求作废）。stop / 管道断开 / 进程崩溃都会让在途请求以 SessionError 结束。
"""

import json
import logging
import queue
import threading
import uuid

from ..app_paths import app_root, engine_python
from ..jobs import JobRejected, job_runner

log = logging.getLogger(__name__)

WORKER_MODULE = "xccv.jobs.workers.infer_worker"
_DEFAULT_TIMEOUT_SEC = 600.0


class SessionError(RuntimeError):
    """请求未完成：子进程回 error / 进程退出 / 超时 / 并发闸拒绝。

    code：engine（子进程报错）、exit（进程退出）、timeout、busy（同类
    作业已在运行）、done（进程正常收尾）。
    """

    def __init__(self, message: str, code: str = "engine"):
        super().__init__(message)
        self.code = code


class SupersededError(SessionError):
    """请求被同通道更新的请求取代（连续切图）。"""

    def __init__(self, message: str = "已被更新的请求取代"):
        super().__init__(message, code="superseded")


class _Pending:
    __slots__ = ("rid", "cmd", "channel", "data", "error",
                 "on_done", "on_progress", "timer")

    def __init__(self, rid: str, cmd: str, channel, on_done, on_progress):
        self.rid = rid
        self.cmd = cmd
        self.channel = channel
        self.data = None
        self.error = None
        self.on_done = on_done
        self.on_progress = on_progress
        self.timer: threading.Timer | None = None


class InferSession:
    """推理会话客户端（load / predict / batch / unload）。

    子类可覆盖 task_kind / worker_module 复用同一套请求-响应管道承载
    不同 worker 模块（流程 AI 算子远程模型、SAM 标注引擎等）。
    """

    task_kind = "infer"
    worker_module: str = WORKER_MODULE
    worker_args: tuple = ()     # 追加给 worker 的启动参数（自检等）

    def __init__(self, runner=None, name: str = "infer"):
        self._runner = runner or job_runner()
        self._name = name
        self._lock = threading.Lock()
        self._spawn_lock = threading.Lock()
        self._pending: dict = {}
        self._handle = None
        self._writer: queue.Queue | None = None
        self._status_listeners: list = []
        self._gen = 0             # worker 每次拉起递增（客户端据此识别重建）
        # 最近一次加载的模型信息；进程重启（崩溃/停止/空闲回收）后清空
        self.info: dict | None = None
        # worker 内当前已加载的权重路径（同会话多模型实例据此判断是否
        # 需要重载——会话同一时刻只持有一个模型，后加载者会顶掉先加载者）
        self.loaded_path: str = ""

    @property
    def gen(self) -> int:
        """worker 拉起代数：重启（崩溃/停止/空闲回收）后客户端句柄失效。"""
        return self._gen

    # ---- 状态 ----
    @property
    def active(self) -> bool:
        """推理子进程是否存活。"""
        h = self._handle
        return h is not None and not h.exited.is_set()

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def busy(self) -> bool:
        """是否有批量类请求在途。"""
        with self._lock:
            return any(p.cmd in ("batch", "review") for p in self._pending.values())

    def add_status_listener(self, fn):
        """订阅子进程人话状态（text, frac）；返回退订函数。"""
        with self._lock:
            self._status_listeners.append(fn)

        def _off():
            with self._lock:
                if fn in self._status_listeners:
                    self._status_listeners.remove(fn)
        return _off

    # ---- 请求 ----
    def send(self, cmd: str, *, on_done=None, on_progress=None, channel=None,
             timeout: float | None = None, **args) -> str:
        """异步请求：立即返回请求 id。

        on_done(data, error)：完成回调（工作线程）——成功时 data 为结果
        字典、error 为 None；失败时 data 为 None、error 为 SessionError。
        on_progress(done, total, text, frac)：批量进度回调（可空）。
        channel：同通道作废语义——发新请求前先作废同通道在途请求。
        timeout：秒；超时按失败回调。返回的请求 id 可供 cancel()。
        """
        if channel:
            self.cancel_channel(channel)
        rid = uuid.uuid4().hex[:12]
        pend = _Pending(rid, cmd, channel, on_done, on_progress)
        try:
            handle, writer = self._ensure()
        except JobRejected as e:
            raise SessionError(str(e), code="busy") from e
        with self._lock:
            self._pending[rid] = pend
        if handle.exited.is_set():
            # 拉起即退（引擎环境缺依赖等）：不让请求悬空到超时
            self._fail(rid, SessionError("推理进程启动后即退出", code="exit"))
            return rid
        if timeout is not None:
            pend.timer = threading.Timer(timeout, self._on_timeout, args=(rid,))
            pend.timer.daemon = True
            pend.timer.start()
        writer.put(json.dumps({"cmd": cmd, "id": rid, **args},
                              ensure_ascii=False, default=str))
        return rid

    def call(self, cmd: str, timeout: float | None = None, **args) -> dict:
        """同步请求（供工作线程调用）：返回结果字典，失败抛 SessionError。"""
        box: dict = {}
        done = threading.Event()

        def _cb(data, error):
            box["data"], box["error"] = data, error
            done.set()

        rid = self.send(cmd, on_done=_cb, **args)
        if not done.wait(timeout or _DEFAULT_TIMEOUT_SEC):
            self.cancel(rid)
            raise SessionError(f"推理请求超时：{cmd}", code="timeout")
        if box.get("error") is not None:
            raise box["error"]
        return box.get("data") or {}

    def cancel(self, rid: str) -> None:
        """作废在途请求（结果到达即丢弃，不触发回调）。"""
        with self._lock:
            pend = self._pending.pop(rid, None)
        if pend is not None and pend.timer is not None:
            pend.timer.cancel()

    def cancel_channel(self, channel: str) -> int:
        """作废同通道全部在途请求（回调收 SupersededError）；返回作废数。"""
        with self._lock:
            hits = [p for p in self._pending.values() if p.channel == channel]
            for p in hits:
                self._pending.pop(p.rid, None)
        for p in hits:
            if p.timer is not None:
                p.timer.cancel()
            p.error = SupersededError()
            self._finish(p)
        return len(hits)

    def stop(self, graceful: bool = True, grace_sec: float | None = None) -> None:
        """结束会话：stop 行（批量在当前图后收尾）→ 宽限 → 进程树终止。"""
        h = self._handle
        if h is None or h.exited.is_set():
            return
        self._runner.cancel(h, graceful=graceful, grace_sec=grace_sec)

    close = stop

    # ---- 内部：进程生命周期 ----
    def _ensure(self):
        """取存活的会话句柄与写队列；未拉起或已退出则重新拉起。

        拉起串行化（并发首请求不得重复 spawn——同类并发闸会拒绝第二个），
        但不持状态锁 spawn：泵线程的事件回调要进同一把锁。
        """
        with self._lock:
            handle, writer = self._handle, self._writer
        if self._alive(handle, writer):
            return handle, writer
        with self._spawn_lock:
            with self._lock:
                handle, writer = self._handle, self._writer
            if self._alive(handle, writer):
                return handle, writer
            ref = {"handle": None}
            handle = self._runner.spawn(
                self.task_kind,
                [engine_python(), "-m", self.worker_module, *self.worker_args],
                cwd=str(app_root()),
                on_event=lambda obj, r=ref: self._on_event(obj, r["handle"]),
                on_exit=lambda code, r=ref: self._on_exit(r["handle"], code),
                name=self._name)
            ref["handle"] = handle
            log.info("推理子进程已启动: pid=%s 解释器=%s", handle.pid,
                     engine_python())
            writer = queue.Queue()
            threading.Thread(target=self._write_loop, args=(handle, writer),
                             daemon=True,
                             name=f"infer-writer-{handle.pid}").start()
            with self._lock:
                old_writer = self._writer
                self._handle, self._writer = handle, writer
                self._gen += 1
                self.info = None      # 新进程无已加载模型
                self.loaded_path = ""
            if handle.exited.is_set():
                # 进程在回调登记前已退出：写线程立即退休，避免遗留句柄
                self._retire_writer(writer)
            if old_writer is not None and old_writer is not writer:
                # 旧进程已退但退出回调尚未送达时重建：先给旧写队列投哨兵，
                # 避免旧写线程永久阻塞在 get() 上遗留句柄。
                self._retire_writer(old_writer)
            return handle, writer

    @staticmethod
    def _alive(handle, writer) -> bool:
        return handle is not None and writer is not None \
            and not handle.exited.is_set()

    @staticmethod
    def _retire_writer(writer: "queue.Queue | None") -> None:
        """向写队列投 None 哨兵，令写线程退出（幂等，重复投無害）。"""
        if writer is not None:
            writer.put(None)

    def _write_loop(self, handle, writer: "queue.Queue") -> None:
        while True:
            item = writer.get()
            if item is None:
                return
            if handle.exited.is_set():
                # 进程已退出：写入管道已无意义，线程自检退出兜底
                return
            if not handle.send_line(item):
                # 管道断开：在途请求由 on_exit 统一收尾
                return

    # ---- 内部：事件（jobs 运行器泵线程） ----
    def _on_event(self, obj: dict, handle=None) -> None:
        if handle is not None:
            with self._lock:
                current = self._handle
            if current is not handle:
                return              # 旧进程迟到事件不得污染新会话
        ev = obj.get("event")
        if ev == "result":
            with self._lock:
                pend = self._pending.pop(obj.get("id"), None)
            if pend is None:
                return              # 已作废/已超时
            if pend.timer is not None:
                pend.timer.cancel()
            if obj.get("ok"):
                pend.data = dict(obj.get("data") or {})
                if pend.cmd == "load":
                    self.info = pend.data
                    self.loaded_path = str(pend.data.get("path") or "")
                elif pend.cmd == "unload":
                    self.info = None
                    self.loaded_path = ""
            else:
                err = obj.get("error") or {}
                pend.error = SessionError(
                    str(err.get("message") or "推理请求失败"),
                    code=str(err.get("type") or "engine"))
            self._finish(pend)
        elif ev == "progress":
            with self._lock:
                pend = self._pending.get(obj.get("id"))
            if pend is not None and pend.on_progress is not None:
                try:
                    pend.on_progress(int(obj.get("done") or 0),
                                     int(obj.get("total") or 0),
                                     str(obj.get("text") or ""),
                                     obj.get("frac"))
                except Exception:
                    log.exception("推理进度回调异常")
        elif ev == "done":
            self._fail_all(SessionError(
                str(obj.get("message") or "推理进程已结束"), code="done"))
        elif ev == "error":
            self._emit_status(str(obj.get("message") or ""), None)
        elif ev in ("status", "phase", "log"):
            self._emit_status(str(obj.get("text") or obj.get("detail") or ""),
                              obj.get("frac"))
        # hello 等握手事件不进状态流

    def _on_exit(self, handle, code: int | None = None) -> None:
        # 兼容旧调用形态 _on_exit(code)：此时以当前句柄为准
        if code is None:
            code, handle = handle, None
        with self._lock:
            # handle=None 表示回调登记前进程已退出/旧测试直调：按当前句柄处理
            stale = handle is not None and self._handle is not handle
            if stale:
                old_handle, writer = handle, None
                pending = []
            else:
                pending = list(self._pending.values())
                self._pending.clear()
                old_handle = self._handle
                writer = self._writer
                self._handle, self._writer = None, None
        if stale:
            stale_tail: list = getattr(old_handle, "stderr_tail", [])[-6:]
            log.info("旧推理子进程退出（代码 %s，已被新会话取代）stderr 尾部=%s",
                     code, stale_tail)
            return
        # 退出即投哨兵：唤醒旧写线程，防每次 worker 重启遗留 daemon 线程与句柄
        self._retire_writer(writer)
        self.info = None
        self.loaded_path = ""
        tail: list = getattr(old_handle, "stderr_tail", [])[-6:] if old_handle else []
        if code != 0:
            log.error("推理子进程退出（代码 %s）stderr 尾部=%s", code, tail)
        for pend in pending:
            if pend.timer is not None:
                pend.timer.cancel()
            pend.error = SessionError(f"推理进程已退出（代码 {code}）",
                                      code="exit")
            self._finish(pend)

    def _on_timeout(self, rid: str) -> None:
        self._fail(rid, SessionError("推理请求超时", code="timeout"))

    def _fail(self, rid: str, error: SessionError) -> None:
        with self._lock:
            pend = self._pending.pop(rid, None)
        if pend is None:
            return
        if pend.timer is not None:
            pend.timer.cancel()
        pend.error = error
        self._finish(pend)

    def _fail_all(self, error: SessionError) -> None:
        with self._lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for pend in pending:
            if pend.timer is not None:
                pend.timer.cancel()
            pend.error = error
            self._finish(pend)

    def _finish(self, pend: _Pending) -> None:
        if pend.on_done is None:
            return
        try:
            pend.on_done(pend.data, pend.error)
        except Exception:
            log.exception("推理请求完成回调异常")

    def _emit_status(self, text: str, frac) -> None:
        with self._lock:
            listeners = list(self._status_listeners)
        for fn in listeners:
            try:
                fn(text, frac)
            except Exception:
                log.exception("推理状态回调异常")


_SESSION = None
_SESSION_LOCK = threading.Lock()


def infer_session() -> InferSession:
    """进程级会话（同一时刻只允许一个推理子进程；各窗口共用）。"""
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            _SESSION = InferSession()
        return _SESSION
