"""WebSocket 二进制推理通道：/v1/ws/infer。

协议（与 HTTP /v1/infer/image 同口径：同 manager/gate/result_json）：
- 连接后**首帧 JSON 文本头**：{"api_key": "...", "model_id": "…",
  "conf": 0.25, "iou": 0.20}（conf/iou 缺省走服务配置）；
- 鉴权失败 → close(4401)；头部就绪后回一帧 {"ok": true, "model_id": ...}；
- 此后**每帧二进制 = 一张图片**（jpg/png 原始字节）→ 回一帧 JSON 文本
  （统一检出 JSON schema_version=1）；队列满回 {"code":429,...}；
- 单帧体积超限 → close(1009)，帧率超限 → close(1013)（先回一帧说明再断）；
- 客户端断开即结束（无粘性状态，重连重发头部即可）。

C# SDK：XccvClient.InferImageWsAsync（ClientWebSocket，C#5 语法）；
gRPC 是否实现留待后续版本（默认仅 WebSocket）。
"""

import asyncio
import json
import logging
import time
from collections import deque

from fastapi import APIRouter, WebSocket
from starlette.concurrency import run_in_threadpool

from ..security import sanitize_error, verify_key
from .deps import get_config, is_loopback_client, release_gate
from .routes_infer import _infer_one, decode_image

log = logging.getLogger(__name__)
router = APIRouter(tags=["inference"])

_RATE_WINDOW_S = 1.0


async def _deny(ws: WebSocket, code: int, message: str) -> None:
    """违规帧先回一帧说明再按语义码断连（1009 帧超限 / 1013 帧率超限）。"""
    m = getattr(ws.app.state, "metrics", None)
    if m is not None:
        m.inc("rejected_total", (("reason", f"ws_{code}"),))
    try:
        await ws.send_text(json.dumps({"code": code, "message": message},
                                      ensure_ascii=False))
        await asyncio.sleep(0.05)   # 给发送缓冲一点落盘窗口
    except Exception:
        log.debug("ws close frame failed", exc_info=True)
    await ws.close(code=code)


_MAX_WS_CONNECTIONS = 16
_HANDSHAKE_TIMEOUT_S = 10.0


def _origin_allowed(origin: str) -> bool:
    """Browser Origin allowlist: loopback origins only (non-browser clients omit Origin)."""
    from urllib.parse import urlparse

    try:
        host = (urlparse(origin).hostname or "").lower()
    except ValueError:
        return False
    return host in ("localhost", "127.0.0.1", "::1")


@router.websocket("/v1/ws/infer")
async def ws_infer(ws: WebSocket):
    origin = ws.headers.get("origin")
    if origin and not _origin_allowed(origin):
        await ws.close(code=1008)
        return
    await ws.accept()
    cfg = get_config(ws)
    active = int(getattr(ws.app.state, "ws_active", 0) or 0)
    if active >= _MAX_WS_CONNECTIONS:
        try:
            await ws.send_text(json.dumps(
                {"code": 1013, "message": "WebSocket 连接数已达上限"},
                ensure_ascii=False))
            await asyncio.sleep(0.05)
        except Exception:
            log.debug("ws busy frame failed", exc_info=True)
        await ws.close(code=1013)
        return
    ws.app.state.ws_active = active + 1
    try:
        try:
            # 首帧限时：未鉴权连接占满 16 槽后不发首帧会让合法客户端持续 1013
            header = json.loads(await asyncio.wait_for(
                ws.receive_text(), timeout=_HANDSHAKE_TIMEOUT_S))
        except Exception:
            log.debug("WebSocket 握手异常（已按 1008 关闭）", exc_info=True)
            await ws.close(code=1008)
            return
        if not isinstance(header, dict):
            await ws.close(code=1008)
            return
        if not verify_key(str(header.get("api_key") or ""), cfg.api_key):
            await ws.close(code=4401)
            return
        model_id = str(header.get("model_id") or "")
        conf = header.get("conf")
        iou = header.get("iou")
        max_frame_b = int(max(0.0, float(cfg.ws_max_frame_mb)) * 1024 * 1024)
        rate = max(0, int(cfg.ws_rate_limit))
        frames: deque[float] = deque()
        loopback = is_loopback_client(ws)
        await ws.send_text(json.dumps({"ok": True, "model_id": model_id},
                                      ensure_ascii=False))
        try:
            while True:
                data = await ws.receive_bytes()
                if max_frame_b and len(data) > max_frame_b:
                    await _deny(ws, 1009,
                                f"单帧超过上限 {cfg.ws_max_frame_mb:g} MB"
                                "（ws_max_frame_mb），请压缩图片或降低分辨率")
                    return
                now = time.monotonic()
                while frames and now - frames[0] > _RATE_WINDOW_S:
                    frames.popleft()
                if rate and len(frames) >= rate:
                    await _deny(ws, 1013,
                                f"帧率超过上限 {rate} 帧/秒（ws_rate_limit）")
                    return
                frames.append(now)
                gate = ws.app.state.gate
                wait_s = max(0.0, float(
                    getattr(ws.app.state, "queue_wait_s", 0.0) or 0.0))
                # 有界等待放线程池执行——不阻塞事件循环（否则拖慢全部连接）
                acquired = await asyncio.to_thread(
                    gate.acquire, True, wait_s)
                if not acquired:
                    m = getattr(ws.app.state, "metrics", None)
                    if m is not None:
                        m.inc("rejected_total", (("reason", "queue_full"),))
                    await ws.send_text(json.dumps(
                        {"code": 429, "message": "推理队列已满，请稍后重试",
                         "retry_after": 1}))
                    continue
                try:
                    t0 = time.perf_counter()
                    # 解码同样在线程池执行（旧缺陷在事件循环内同步解码，大图
                    # 会拖慢全部并发连接）
                    img = await run_in_threadpool(
                        decode_image, data, "ws", cfg.max_pixels)
                    # 同步推理在线程池执行——不阻塞事件循环（否则拖慢全部连接）
                    payload, _entry, _pred = await run_in_threadpool(
                        _infer_one, ws, img, "ws", model_id, conf, iou)
                    m = getattr(ws.app.state, "metrics", None)
                    if m is not None:
                        m.observe("infer_seconds", (("endpoint", "ws"),),
                                  time.perf_counter() - t0)
                    await ws.send_text(json.dumps(payload, ensure_ascii=False))
                except Exception as e:
                    log.warning("WS 推理失败: %s", e, exc_info=True)
                    msg = f"{type(e).__name__}: {e}"
                    if not loopback:
                        msg = sanitize_error(msg)
                    await ws.send_text(json.dumps({"error": msg},
                                                  ensure_ascii=False))
                finally:
                    release_gate(ws)
        except Exception:
            log.debug("WS 连接结束（客户端断开）", exc_info=True)
    finally:
        ws.app.state.ws_active = max(
            0, int(getattr(ws.app.state, "ws_active", 1) or 0) - 1)



