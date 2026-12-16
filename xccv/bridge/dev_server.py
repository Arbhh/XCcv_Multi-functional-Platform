"""开发态桥服务：浏览器开发服务器经代理触达本地桥（仅回环）。

    python -m xccv.bridge.dev_server [--port 8766]

- POST /__bridge/invoke   请求信封 → 响应信封（须 application/json + 令牌）
- GET  /__bridge/events   推送事件流（SSE，令牌经请求头或 query）
- GET  /__bridge/health   存活探测

令牌每次启动随机生成，落在 platform_data/bridge_dev.json——开发服务器的
代理配置据此注入请求头，页面侧不接触令牌。仅绑定 127.0.0.1；内容类型
非 JSON 的请求与来源非本地开发源的请求一律拒绝（浏览器侧的跨站简单
请求无法伪造内容类型，令牌为第二道闸）。
"""

import argparse
import asyncio
import json
import logging
import os
import secrets
import socket
import sys
import time
from pathlib import Path

from . import handlers  # noqa: F401  导入即登记命令
from .backend import BridgeBackend
from .catalog import all_specs

log = logging.getLogger(__name__)

PREFIX = "/__bridge"
STATE_FILE = ("platform_data", "bridge_dev.json")
_MAX_EVENT_QUEUE = 1000
_INVOKE_WAIT_SEC = 660.0      # 同步命令最长等待（模型加载上限 600s 之上）
_ALLOWED_ORIGIN_HOSTS = ("127.0.0.1", "localhost", "::1")


def _state_path() -> Path:
    from ..app_paths import app_root

    return app_root().joinpath(*STATE_FILE)


def _write_state(port: int, token: str) -> None:
    path = _state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"port": port, "token": token, "pid": os.getpid(),
                                "started": time.strftime("%Y-%m-%d %H:%M:%S")}),
                    encoding="utf-8")


def _clear_state() -> None:
    try:
        _state_path().unlink()
    except OSError:
        pass


def _origin_allowed(origin: str) -> bool:
    """Origin 精确校验：仅 http 且主机名恰为本地回环（不接受前缀伪装的域名）。"""
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(origin)
    except ValueError:
        return False
    return parts.scheme == "http" and (parts.hostname or "") in _ALLOWED_ORIGIN_HOSTS


def _check_request(request, token: str) -> str | None:
    """请求准入：来源须为本地开发源或非浏览器客户端；令牌须匹配。"""
    origin = request.headers.get("origin")
    if origin and not _origin_allowed(origin):
        return "origin-not-allowed"
    provided = request.headers.get("authorization", "")
    provided = provided.removeprefix("Bearer ")
    if not provided:
        provided = request.query_params.get("token", "")
    if provided != token:
        return "unauthorized"
    return None


def create_app(backend=None, token: str | None = None):
    """构建开发态桥应用；返回 (app, token)。"""
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, StreamingResponse

    be = backend or BridgeBackend()
    tok = token or secrets.token_urlsafe(24)
    app = FastAPI(title="xccv bridge (dev)", docs_url=None, redoc_url=None,
                  openapi_url=None)

    def _reject(reason: str, status: int):
        return JSONResponse({"error": reason}, status_code=status)

    @app.get(PREFIX + "/health")
    async def health():
        return {"ok": True, "pid": os.getpid(), "host": "dev",
                "commands": len(all_specs())}

    @app.post(PREFIX + "/invoke")
    async def invoke(request: Request):
        ctype = (request.headers.get("content-type") or "").split(";")[0].strip()
        if ctype != "application/json":
            return _reject("content-type-must-be-json", 415)
        bad = _check_request(request, tok)
        if bad:
            return _reject(bad, 403)
        try:
            body = await request.json()
        except Exception:
            log.debug("dev server invalid json body", exc_info=True)
            return _reject("invalid-json", 400)
        if not isinstance(body, dict) or not body.get("cmd"):
            return _reject("bad-envelope", 400)
        box: dict = {}
        done = asyncio.Event()
        loop = asyncio.get_running_loop()

        def _respond(envelope: dict) -> None:
            box["env"] = envelope
            loop.call_soon_threadsafe(done.set)

        be.handle(body.get("id"), str(body.get("cmd")), body.get("args"), _respond)
        try:
            await asyncio.wait_for(done.wait(), timeout=_INVOKE_WAIT_SEC)
        except asyncio.TimeoutError:
            return JSONResponse({"id": body.get("id"), "ok": False,
                                 "error": {"code": "timeout",
                                           "message": "桥命令执行超时"}})
        return JSONResponse(box["env"])

    @app.get(PREFIX + "/events")
    async def events(request: Request):
        bad = _check_request(request, tok)
        if bad:
            return _reject(bad, 403)
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _on(event: str, data: dict) -> None:
            def _put() -> None:
                if queue.qsize() < _MAX_EVENT_QUEUE:
                    queue.put_nowait((event, data))
            loop.call_soon_threadsafe(_put)

        off = be.hub.subscribe(_on)

        async def _gen():
            try:
                yield b": connected\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event, data = await asyncio.wait_for(queue.get(), 15.0)
                    except asyncio.TimeoutError:
                        yield b": keep-alive\n\n"   # 维持代理链路
                        continue
                    payload = json.dumps(data, ensure_ascii=False, default=str)
                    yield f"event: {event}\ndata: {payload}\n\n".encode("utf-8")
            finally:
                off()

        return StreamingResponse(
            _gen(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app, tok


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="xccv.bridge.dev_server")
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("XCCV_BRIDGE_PORT", "8766")))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn

    app, tok = create_app()
    port = args.port or _free_port()
    _write_state(port, tok)
    log.info("开发态桥服务: http://127.0.0.1:%d%s（状态文件 %s）",
             port, PREFIX, _state_path())
    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    finally:
        _clear_state()
    return 0


if __name__ == "__main__":
    sys.exit(main())

