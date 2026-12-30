"""Bridge host service: pages reach the local bridge over loopback WebSocket
(zero Qt; shared by the desktop shell and browser development).

    python -m xccv.bridge.ws_server [--key main] [--port 8766]
                                    [--state-file PATH] [--no-log]
                                    [--exit-on-stdin-eof] [--allow-origin ORIGIN]

- WS  /__bridge/ws?token=...   upstream {"id","cmd","args"} -> downstream
                              response envelope {"id","ok",...}; pushed events
                              arrive as {"event","data"}
- GET /__bridge/health         liveness probe (no token needed)

Each window holds one connection carrying requests, responses and events, so
there is no per-origin HTTP/1.1 connection limit. The token is random per run
unless the desktop shell provides one, and lands in the state file (default
platform_data/bridge_dev.json): the development server proxy reads it to
inject the request header, the desktop shell hands it to the page over its
own IPC. Binds 127.0.0.1 only; the handshake checks the Origin (local
development servers and the desktop shell origin) and the token.
"""

import argparse
import asyncio
import contextlib
import json
import logging
import os
import secrets
import socket
import sys
import threading
import time
from pathlib import Path

from ..i18n import tr
from . import handlers  # noqa: F401  导入即登记命令
from .backend import BridgeBackend
from .catalog import all_specs
from .host_gui import install_host_gui
from .pref_watch import PrefWatcher

log = logging.getLogger(__name__)

PREFIX = "/__bridge"
STATE_FILE = ("platform_data", "bridge_dev.json")
_MAX_QUEUE = 1000
# 页面来源白名单：本地回环开发源与桌面壳自定义协议源（主机名精确匹配）
_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
_SHELL_HOSTS = ("tauri.localhost", "localhost")
# 平台收尾钩子：宿主退出前需要额外关闭的进程级会话
_SESSION_SHUTDOWNS = {
    "annotation": (
        "xccv.annotation.sam_session.shutdown_sam_session",
        "xccv.annotation.anno_session.shutdown_anno_session",
    ),
}


def _dumps(data) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


def _state_path(state_file: str | None) -> Path:
    if state_file:
        return Path(state_file)
    from ..app_paths import app_root

    return app_root().joinpath(*STATE_FILE)


def _write_state(path: Path, port: int, token: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 原子落盘：半截状态文件会让壳读不到端口/令牌而启动失败。临时文件
    # 以 O_EXCL + 0600 创建（旧实现先按 umask 0644 创建再 chmod，存在
    # 短暂可读窗口）；名称带随机段防并发/预置冲突。
    import uuid

    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.part")
    fd = None
    try:
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = None
            fh.write(json.dumps({"port": port, "token": token,
                                 "pid": os.getpid(),
                                 "started": time.strftime("%Y-%m-%d %H:%M:%S")}))
        os.replace(tmp, path)
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    try:
        os.chmod(path, 0o600)
    except OSError:
        log.debug("state file permission tighten skipped", exc_info=True)


def _clear_state(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _origin_allowed(origin: str, extra=()) -> bool:
    """Exact Origin check: loopback development origins (http only), the
    desktop shell origins, or an opaque "null" origin (WebKitGTK may
    serialize custom-scheme pages as opaque); look-alike hostnames never
    pass. The per-run token stays the admission gate either way."""
    from urllib.parse import urlsplit

    origin = origin.strip()
    if origin in extra:
        return True
    if origin == "null":
        # 自定义协议页（Linux WebKitGTK）可能上报不透明来源；令牌校验仍是闸门
        return True
    try:
        parts = urlsplit(origin)
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    if parts.scheme == "http" and host in _LOOPBACK_HOSTS:
        return True
    return host in _SHELL_HOSTS and (
        (parts.scheme == "tauri" and host == "localhost")
        or (parts.scheme in ("http", "https") and host == "tauri.localhost"))


def _check_handshake(headers, params, token: str, extra=()) -> str | None:
    """Handshake admission: the Origin must be a local development origin or
    a desktop shell origin (non-browser clients may send none) and the token
    must match. Returns a rejection reason or None."""
    origin = headers.get("origin")
    if origin and not _origin_allowed(origin, extra):
        return "origin-not-allowed"
    provided = headers.get("authorization", "")
    provided = provided.removeprefix("Bearer ")
    if not provided:
        provided = params.get("token", "")
    if not secrets.compare_digest(provided.encode("utf-8"), token.encode("utf-8")):
        return "unauthorized"
    return None


def create_app(backend=None, token: str | None = None, extra_origins=()):
    """Build the bridge host application; returns (app, token)."""
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect

    be = backend or BridgeBackend()
    be.host = "ws"
    install_host_gui(be)
    tok = token or secrets.token_urlsafe(24)
    extra = tuple(extra_origins)
    app = FastAPI(title="xccv bridge", docs_url=None, redoc_url=None,
                  openapi_url=None)
    app.state.backend = be

    @app.get(PREFIX + "/health")
    async def health():
        return {"ok": True, "pid": os.getpid(), "host": be.host,
                "commands": len(all_specs())}

    @app.websocket(PREFIX + "/ws")
    async def bridge_ws(websocket: WebSocket):
        origin = websocket.headers.get("origin")
        bad = _check_handshake(websocket.headers, websocket.query_params,
                               tok, extra)
        if bad:
            # 记录实际来源：握手被拒时页面只能看到连接关闭（1006），
            # 排障依赖本日志区分「来源/令牌不符」与「网络层不可达」。
            log.warning("bridge handshake rejected: %s (origin=%r)", bad, origin)
            await websocket.close(code=4403, reason=bad)
            return
        await websocket.accept()
        log.info("bridge websocket connected (origin=%r)", origin)
        queue: asyncio.Queue = asyncio.Queue(maxsize=_MAX_QUEUE)
        loop = asyncio.get_running_loop()
        dropped_responses: list = []   # 被丢弃响应的 id（sender 循环补发补偿）

        def _put(payload) -> None:
            def _is_terminal_event(item) -> bool:
                if not (isinstance(item, dict) and "event" in item
                        and "id" not in item):
                    return False
                name = str(item.get("event") or "")
                return name.endswith(("_done", "_failed")) or name in (
                    "done", "failed")

            def _go() -> None:
                try:
                    if queue.full():
                        # 有界下行队列背压：优先丢弃最旧的非终态事件（进度/
                        # 状态属瞬时信息）；终态事件（*_done/*_failed）尽量
                        # 保留；只剩响应时丢弃最旧响应并由 sender 循环补发
                        # 补偿错误——请求不静默悬挂。EOF 哨兵（None）原样保留。
                        items = []
                        while not queue.empty():
                            items.append(queue.get_nowait())
                        victim_idx = next(
                            (i for i, it in enumerate(items)
                             if isinstance(it, dict) and "event" in it
                             and "id" not in it and not _is_terminal_event(it)),
                            None)
                        if victim_idx is None:
                            victim_idx = next(
                                (i for i, it in enumerate(items)
                                 if _is_terminal_event(it)), None)
                        if victim_idx is None:
                            victim_idx = next(
                                (i for i, it in enumerate(items)
                                 if isinstance(it, dict)
                                 and it.get("id") is not None), None)
                        victim = None
                        if victim_idx is not None:
                            victim = items.pop(victim_idx)
                            if isinstance(victim, dict) \
                                    and "id" in victim \
                                    and victim.get("id") is not None:
                                dropped_responses.append(victim["id"])
                        for item in items:
                            queue.put_nowait(item)
                        if queue.full():
                            # 队列里只剩哨兵/不可丢弃项：本次 payload 放弃
                            log.warning("bridge downstream queue overflow: "
                                        "payload dropped (only sentinels left)")
                            return
                        if victim is not None:
                            log.warning(
                                "bridge downstream queue overflow: dropped %s",
                                "event" if isinstance(victim, dict)
                                and "event" in victim else "response")
                    queue.put_nowait(payload)
                except Exception:
                    log.warning("bridge downstream enqueue failed",
                                exc_info=True)
            loop.call_soon_threadsafe(_go)

        off = be.hub.subscribe(
            lambda event, data: _put({"event": event, "data": data}))

        async def _reader() -> None:
            try:
                while True:
                    raw = await websocket.receive_text()
                    try:
                        body = json.loads(raw)
                    except ValueError:
                        await websocket.send_text(_dumps({
                            "id": None, "ok": False,
                            "error": {"code": "bad_args",
                                      "message": tr("请求不是合法 JSON")}}))
                        continue
                    if not isinstance(body, dict) or not body.get("cmd"):
                        await websocket.send_text(_dumps({
                            "id": body.get("id") if isinstance(body, dict) else None,
                            "ok": False,
                            "error": {"code": "bad_args",
                                      "message": tr("缺少命令")}}))
                        continue
                    be.handle(body.get("id"), str(body.get("cmd")),
                              body.get("args"), _put)
            except WebSocketDisconnect:
                pass
            finally:
                # 读循环结束（对端断开）即唤醒发送循环收尾
                if queue.full():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        queue.get_nowait()
                queue.put_nowait(None)

        async def _send(obj) -> bool:
            try:
                await websocket.send_text(_dumps(obj))
                return True
            except (WebSocketDisconnect, RuntimeError):
                return False

        task = asyncio.create_task(_reader())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if not await _send(item):
                    break
                # 被丢弃响应的补偿（同一条连接顺序补发，避免并发写帧）
                while dropped_responses:
                    rid = dropped_responses.pop(0)
                    if not await _send({
                            "id": rid, "ok": False,
                            "error": {"code": "bridge_overflow",
                                      "message": tr("服务繁忙：该请求响应被"
                                                    "丢弃，请重试")}}):
                        return
        finally:
            task.cancel()
            off()

    return app, tok


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_session_shutdowns(dotted: tuple) -> None:
    import importlib

    for name in dotted:
        try:
            module, func = name.rsplit(".", 1)
            getattr(importlib.import_module(module), func)()
        except Exception:  # 收尾降级不阻断退出
            log.warning("session shutdown degraded: %s", name, exc_info=True)


def _watch_stdin(on_eof) -> None:
    """Trigger teardown once stdin closes (desktop shell exit or broken pipe)."""

    def _run() -> None:
        try:
            stream = sys.stdin.buffer if hasattr(sys.stdin, "buffer") else sys.stdin
            while stream.read(4096):
                pass
        except Exception:  # 任何读失败均视同关闭
            log.debug("stdin watch ended", exc_info=True)
        on_eof()

    threading.Thread(target=_run, name="stdin-watch", daemon=True).start()


def _start_pref_watch(be) -> PrefWatcher:
    """Cross-process theme/language sync: republish bridge events when the
    shared preference files change."""
    from ..app_paths import app_root
    from ..i18n import refresh_lang
    from .handlers.system import read_lang, read_theme

    prefs = app_root() / "platform_data"

    def _on_change(kind: str) -> None:
        try:
            if kind == "language":
                # 每个平台一个桥宿主进程：偏好文件变化后必须刷新本进程的
                # 语言缓存，否则后端 tr()/动态文案会一直停留在旧语言。
                refresh_lang()
                be.publish("system.language", {"lang": read_lang()})
            else:
                be.publish("system.theme", {"theme": read_theme()})
        except Exception:  # 发布失败不影响后续轮询
            log.debug("preference change publish failed: %s", kind, exc_info=True)

    watcher = PrefWatcher(_on_change, prefs / "ui_lang.json",
                          prefs / "ui_prefs.json")
    watcher.start()
    return watcher


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="xccv.bridge.ws_server")
    ap.add_argument("--key", default="",
                    help="platform key: selects the log file and teardown hooks")
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("XCCV_BRIDGE_PORT", "8766")))
    ap.add_argument("--state-file", default="",
                    help="file holding port and token (default platform_data/bridge_dev.json)")
    ap.add_argument("--no-log", action="store_true",
                    help="skip the per-platform log file")
    ap.add_argument("--exit-on-stdin-eof", action="store_true",
                    help="tear down and exit once stdin closes (desktop shell supervision)")
    ap.add_argument("--allow-origin", action="append", default=[],
                    help="extra page Origin to accept (repeatable)")
    args = ap.parse_args(argv)
    key = (args.key or "").strip()

    if key and not args.no_log:
        from ..logsetup import setup_logging

        setup_logging(key)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import uvicorn

    app, tok = create_app(extra_origins=args.allow_origin)
    be = app.state.backend
    port = args.port or _free_port()
    state = _state_path(args.state_file or None)
    _write_state(state, port, tok)
    log.info("bridge host: ws://127.0.0.1:%d%s/ws (state file %s)", port, PREFIX, state)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    stopping = threading.Event()
    watcher = _start_pref_watch(be)

    def _shutdown(reason: str) -> None:
        if stopping.is_set():
            return
        stopping.set()
        log.info("bridge host shutdown: %s", reason)
        _run_session_shutdowns(_SESSION_SHUTDOWNS.get(key, ()))
        try:
            be.shutdown()
        except Exception:  # 收尾降级
            log.warning("桥后端收尾降级", exc_info=True)
        watcher.stop()
        server.should_exit = True

    if args.exit_on_stdin_eof:
        _watch_stdin(lambda: _shutdown("stdin closed"))
    try:
        server.run()
    finally:
        _shutdown("server exit")
        _clear_state(state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
