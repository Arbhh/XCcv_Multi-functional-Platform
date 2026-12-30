"""Headless launcher for the defect synthesis workbench.

Serves the FastAPI backend on a loopback port for a desktop shell window and
reports the endpoint through a state file, so no browser toolkit is needed on
the Python side.

- Port: the preferred port keeps the page origin stable, because browser
  storage (assets, history) is partitioned per origin. When it is taken the
  launcher walks up a short range and finally falls back to an OS-assigned
  port. The socket is bound here and handed to the server, so the probed port
  is the port that serves.
- Token: a per-session token guards the data API; the page receives it in the
  URL fragment (see the backend's ``session_guard``). The studio configuration
  can switch the token off.
- Lifecycle: with ``--exit-on-stdin-eof`` the server stops once stdin closes
  (desktop shell supervision).
"""

import argparse
import json
import logging
import os
import secrets
import socket
import sys
import threading
from pathlib import Path

log = logging.getLogger(__name__)

BIND_HOST = "127.0.0.1"
PREFERRED_PORT = 39771
PORT_SPAN = 48


def _bind(port: int) -> socket.socket:
    """Bind one loopback port without address reuse: on Windows SO_REUSEADDR
    would let two listeners share a port, which defeats the probe."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((BIND_HOST, port))
    except OSError:
        sock.close()
        raise
    return sock


def pick_port(preferred: int | None = None) -> socket.socket:
    """Bound loopback socket: preferred port, the short range after it, then
    an OS-assigned port."""
    start = PREFERRED_PORT if not preferred else int(preferred)
    for port in range(start, start + PORT_SPAN):
        try:
            return _bind(port)
        except OSError:
            continue
    return _bind(0)


def _write_state(path: Path, port: int, token: str | None) -> None:
    """Publish the endpoint for the shell (a disabled token is an empty string)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # 原子落盘：半截状态文件会让壳读不到端口/令牌而启动失败。临时文件
    # 以 O_EXCL + 0600 创建（旧实现先按 umask 创建再 chmod，存在短暂可读窗口）。
    import uuid

    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.part")
    fd = None
    try:
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = None
            fh.write(json.dumps({"port": int(port), "token": token or ""}))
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


def _watch_stdin(on_eof) -> None:
    """Trigger shutdown once stdin closes (desktop shell exit or broken pipe)."""

    def _run() -> None:
        try:
            stream = sys.stdin.buffer if hasattr(sys.stdin, "buffer") else sys.stdin
            while stream.read(4096):
                pass
        except Exception:  # any read failure counts as closed
            log.debug("stdin watch ended", exc_info=True)
        on_eof()

    threading.Thread(target=_run, name="stdin-watch", daemon=True).start()


def _session_token(requested: str) -> str | None:
    if requested == "none":
        return None
    from .backend.app import session_token_enabled

    if not session_token_enabled():
        return None
    return requested or secrets.token_urlsafe(24)


def serve(sock: socket.socket, token: str | None, state_file: Path,
          exit_on_stdin_eof: bool = False) -> int:
    """Run the backend on an already bound socket until asked to stop."""
    import uvicorn

    from .backend import app as backend_app

    # The token is injected before the server starts listening.
    backend_app.set_session_token(token)
    port = sock.getsockname()[1]
    _write_state(state_file, port, token)
    log.info("defect synthesis service: http://%s:%d (state file %s)", BIND_HOST, port, state_file)

    config = uvicorn.Config(backend_app.create_app(), host=BIND_HOST, port=port,
                            log_level="warning")
    server = uvicorn.Server(config)
    stopping = threading.Event()

    def _shutdown(reason: str) -> None:
        if stopping.is_set():
            return
        stopping.set()
        log.info("defect synthesis service shutdown: %s", reason)
        server.should_exit = True

    if exit_on_stdin_eof:
        _watch_stdin(lambda: _shutdown("stdin closed"))
    try:
        server.run(sockets=[sock])
    finally:
        _shutdown("server exit")
        _clear_state(state_file)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="xccv.defectgen.server")
    ap.add_argument("--state-file", required=True,
                    help="file receiving the port and the session token")
    ap.add_argument("--port", type=int, default=0,
                    help="preferred port (0 = built-in preferred range, then OS-assigned)")
    ap.add_argument("--exit-on-stdin-eof", action="store_true",
                    help="stop the server once stdin closes (desktop shell supervision)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    sock = pick_port(args.port or None)
    try:
        # 令牌由本进程自生成并只经状态文件发布（不上命令行——同机任意进程可读）
        return serve(sock, _session_token(None), Path(args.state_file),
                     exit_on_stdin_eof=args.exit_on_stdin_eof)
    finally:
        sock.close()


if __name__ == "__main__":
    sys.exit(main())
