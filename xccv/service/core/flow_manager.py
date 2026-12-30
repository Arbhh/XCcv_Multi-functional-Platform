"""已加载流程池：.xvap/.json 流程包常驻为可寻址 API（flow_id）。

与 ModelManager 对称：加载（解包/改写模型引用到持久目录）→ 运行（逐流程
串行，FlowSession 常驻使流程内 AI 模型仅加载一次）→ 卸载清理。LRU 驻留
上限同模型池。安全：加载路径走白名单；流程内嵌模型引用运行前同样校验。
"""

import itertools
import json
import logging
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

log = logging.getLogger(__name__)

_FLOW_DATA_DIR = None   # 惰性初始化（app_root 依赖，测试可重定向）


def _data_dir() -> Path:
    global _FLOW_DATA_DIR
    if _FLOW_DATA_DIR is None:
        from ...app_paths import app_root

        _FLOW_DATA_DIR = app_root() / "platform_data" / "service" / "flow_pkgs"
    return _FLOW_DATA_DIR


_ALIAS_BAD_CHARS = re.compile(r"[^0-9A-Za-z_\-\u4e00-\u9fff.]+")


def _safe_alias(alias: str, fallback: str) -> str:
    """Sanitize an alias into a single safe path segment."""
    raw = str(alias or fallback or "flow")
    safe = _ALIAS_BAD_CHARS.sub("_", raw).strip(" ._-")
    return safe[:32] or "flow"


class FlowNotFound(Exception):
    """flow_id 不存在（→ 404）。"""


class FlowBusy(RuntimeError):
    """同流程 GPU 串行锁等待超时（→ 429 + Retry-After）。"""


@dataclass
class FlowEntry:
    flow_id: str
    alias: str
    path: str                 # 持久化后的 .xvap/.json（服务生命周期内有效）
    flow: dict                # 模型引用已改写为持久绝对路径
    session: object
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    last_used: float = 0.0
    loaded_at: float = 0.0
    retired: bool = False
    notices: list = field(default_factory=list)   # 导入提示（内嵌 pickle 模型来源可信性）


class FlowManager:
    def __init__(self, max_loaded: int = 3, lock_wait_s: float = 30.0):
        self._max = max(1, int(max_loaded))
        self._lock_wait = max(0.0, float(lock_wait_s))
        self._lock = threading.RLock()
        self._entries: dict[str, FlowEntry] = {}
        self._seq = itertools.count(1)
        self._loading: dict[str, threading.Lock] = {}  # per-path 单飞锁（与模型池同语义）
        self._load_lock = threading.Lock()  # 全局加载串行（约束并发加载峰值资源）

    def list(self) -> list[dict]:
        with self._lock:
            items = sorted(self._entries.values(), key=lambda e: e.last_used)
            # 路径脱敏：对外只回文件名（服务端目录结构不出网）
            return [{"flow_id": e.flow_id, "alias": e.alias,
                     "path": PureWindowsPath(e.path).name,
                     "loaded_at": e.loaded_at, "last_used": e.last_used,
                     "notices": list(e.notices)}
                    for e in items]

    def get(self, flow_id: str) -> FlowEntry:
        with self._lock:
            entry = self._entries.get(flow_id)
        if entry is None or entry.retired:
            raise FlowNotFound(f"流程未加载或已卸载: {flow_id}")
        return entry

    def load(self, path: Path, alias: str, cfg) -> FlowEntry:
        """加载流程（全局加载串行，并发加载不叠加峰值资源；等待超时 429）。"""
        if not self._load_lock.acquire(timeout=self._lock_wait):
            raise FlowBusy(f"流程加载繁忙（等待超过 {self._lock_wait:g}s），请稍后重试")
        try:
            return self._load_impl(path, alias, cfg)
        finally:
            self._load_lock.release()

    def _load_impl(self, path: Path, alias: str, cfg) -> FlowEntry:
        """加载 .xvap/.json 为常驻流程（同路径幂等；LRU 淘汰最久未用）。

        cfg 用于 .json 流程内模型引用的白名单校验（.xvap 内嵌模型解包到
        服务数据目录，天然在受控范围内，无需再校验）。
        """
        from ...engine import flow_package as fp
        from ...modeltools.flow_session import FlowSession

        path = Path(path)
        key = str(path.resolve())
        with self._lock:
            for e in self._entries.values():
                if e.path == key:
                    e.last_used = time.time()
                    return e
            path_gate = self._loading.setdefault(key, threading.Lock())
        try:
            with path_gate:
                with self._lock:
                    # 等锁期间他人可能已完成加载——单飞复用出口
                    for e in self._entries.values():
                        if e.path == key:
                            e.last_used = time.time()
                            return e
                safe = _safe_alias(alias, path.stem)
                flow_id = f"flow-{next(self._seq)}-{safe}"[:64]
                # 持久化到服务数据目录（解包出的模型在服务生命周期内保持有效）
                base_dir = _data_dir().resolve()
                pkg_dir = (base_dir / flow_id).resolve()
                if pkg_dir.parent != base_dir:
                    raise ValueError("流程别名不合法")
                pkg_dir.mkdir(parents=True, exist_ok=True)
                notices: list = []
                try:
                    if path.suffix.lower() == ".xvap":
                        local_pkg = pkg_dir / path.name
                        shutil.copyfile(path, local_pkg)
                        flow, _model_dir, notices = fp.unpack_to_dir_with_notices(local_pkg)
                        # 解包后的模型引用必须落在本次解包目录内（白名单内收口）
                        pkg_root = pkg_dir.resolve()
                        for n in flow.get("nodes") or []:
                            for _key, ref in fp.model_refs(n):
                                try:
                                    Path(ref).resolve().relative_to(pkg_root)
                                except (OSError, ValueError) as exc:
                                    raise ValueError(
                                        f"流程包模型引用越出解包目录：{ref}") from exc
                        if notices:
                            log.warning("流程 %s 导入提示：%s", path.name,
                                        "；".join(notices))
                    elif path.suffix.lower() == ".json":
                        flow = json.loads(path.read_text(encoding="utf-8"))
                        _check_flow_model_paths(flow, cfg)
                    else:
                        raise ValueError("流程文件仅支持 .json / .xvap")
                except Exception:
                    shutil.rmtree(pkg_dir, ignore_errors=True)
                    raise
                with self._lock:
                    # LRU：超上限先摘最久未用的注册（锁内只摘表）——
                    # rmtree 重 IO 清理移到锁外
                    evicted = []
                    while len(self._entries) >= self._max:
                        oldest = min(self._entries.values(), key=lambda e: e.last_used)
                        log.info("LRU 卸载流程 %s：超过驻留上限 %d",
                                 oldest.flow_id, self._max)
                        evicted.append(self._pop(oldest.flow_id))
                    now = time.time()
                    entry = FlowEntry(flow_id=flow_id, alias=alias or path.stem,
                                      path=key, flow=flow,
                                      session=FlowSession(), loaded_at=now,
                                      last_used=now, notices=list(notices))
                    self._entries[flow_id] = entry
                for old in evicted:
                    self._release_entry(old)
                log.info("流程已加载: %s（%s，%d 节点）", flow_id, path.name,
                         len(flow.get("nodes") or []))
                return entry
        finally:
            with self._lock:
                if self._loading.get(key) is path_gate:
                    self._loading.pop(key, None)

    def run(self, flow_id: str, image_path: Path, source_name: str,
            flow_name: str = "", show_paths: bool = False):
        """运行已加载流程（逐流程串行；返回 (payload, session, base_image)）。

        show_paths 透传 run_flow_payload（路径脱敏开关）。
        """
        from ..api.routes_flow import run_flow_payload

        entry = self.get(flow_id)
        # GPU 准入（与请求准入分离）：同流程串行锁有界等待，超时 429。
        if not entry.lock.acquire(timeout=self._lock_wait):
            raise FlowBusy(f"流程 {flow_id} 正在运行，请稍后重试")
        try:
            with self._lock:
                if entry.retired or self._entries.get(flow_id) is not entry:
                    raise FlowNotFound(f"流程未加载或已卸载: {flow_id}")
            payload, session, base = run_flow_payload(
                entry.flow, flow_name or entry.alias, image_path, source_name,
                session=entry.session, show_paths=show_paths)
            entry.last_used = time.time()   # 锁内更新（与 LRU 淘汰互斥）
        finally:
            entry.lock.release()
        return payload, session, base

    def _pop(self, flow_id: str):
        entry = self._entries.pop(flow_id, None)
        if entry is not None:
            entry.retired = True
        return entry

    def unload(self, flow_id: str) -> bool:
        with self._lock:
            entry = self._pop(flow_id)   # 锁内只摘表
        if entry is None:
            return False
        self._release_entry(entry)                     # IO 清理移到锁外
        return True

    def _release_entry(self, entry) -> None:
        """锁外：与运行互斥的重清理（entry.lock 被 in-flight 运行持有时
        延迟到其结束——rmtree 秒级 IO 不再阻塞并发的 /v1/flows/*）。"""
        if entry is None:
            return
        with entry.lock:
            pkg_dir = _data_dir() / entry.flow_id
            shutil.rmtree(pkg_dir, ignore_errors=True)
        log.info("流程已卸载: %s", entry.flow_id)


def _check_flow_model_paths(flow: dict, cfg) -> None:
    """.json 流程直接引用的本机模型路径白名单校验（防绕过模型白名单）。"""
    from ...engine import flow_package as fp
    from ..security import ensure_path_allowed

    for n in flow.get("nodes") or []:
        for _key, ref in fp.model_refs(n):
            ensure_path_allowed(ref, cfg)

