"""路由依赖：Key 认证、配置/模型池注入、推理准入闸。"""

import threading

from fastapi import Depends, Header, HTTPException, Query, Request
from fastapi.security import APIKeyHeader

from ..config import _LOOPBACK_HOSTS
from ..security import verify_key

# APIKeyHeader：进入 OpenAPI schema → /docs 出现「Authorize」按钮，
# 浏览器里即可带 Key 试调（此前 Key 只能靠手工构造请求头）
_api_key_header = APIKeyHeader(name="X-XCcv-Key", auto_error=False)


def get_config(request: Request):
    return request.app.state.config


def get_manager(request: Request):
    return request.app.state.manager


def make_gate(queue_size: int) -> threading.BoundedSemaphore:
    """推理并发准入闸：非阻塞获取，满即 429（不排队阻塞连接）。"""
    return threading.BoundedSemaphore(max(1, int(queue_size)))


async def require_key(
    request: Request,
    x_xccv_key: str | None = Depends(_api_key_header),
    api_key_q: str | None = Query(default=None, alias="api_key"),
) -> None:
    """/v1/health 以外的全部端点挂本依赖（路由级 dependencies）。

    ?api_key= 查询串仅回环放行（浏览器直开 /docs 试调用）；
    跨机部署一律走请求头（查询串易进日志/代理缓存）。
    """
    cfg = request.app.state.config
    key = x_xccv_key
    if not key and api_key_q and is_loopback_client(request):
        key = api_key_q
    if not verify_key(key, cfg.api_key):
        raise HTTPException(status_code=401, detail="API Key 无效或缺失"
                            "（请求头 X-XCcv-Key；可在 /docs 右上角 Authorize 填入）")


async def require_read_key(
    request: Request,
    x_xccv_key: str | None = Depends(_api_key_header),
    api_key_q: str | None = Query(default=None, alias="api_key"),
    authorization: str | None = Header(default=None),
) -> None:
    """/metrics 等只读端点凭据：metrics 只读 Key 或主 Key 均可（监控方
    只需拿到只读 Key，不授予推理/管理权限）。

    凭据通道：请求头 X-XCcv-Key、Authorization: Bearer <key>（Prometheus/
    Grafana 生态默认形态）、查询串 api_key=（仅回环放行）。"""
    cfg = request.app.state.config
    key = x_xccv_key
    if not key and authorization and authorization.lower().startswith("bearer "):
        key = authorization[7:].strip()
    if not key and api_key_q and is_loopback_client(request):
        key = api_key_q
    if cfg.metrics_key and verify_key(key, cfg.metrics_key):
        return
    if verify_key(key, cfg.api_key):
        return
    raise HTTPException(status_code=401,
                        detail="只读凭据无效或缺失（请求头 X-XCcv-Key）")


def is_loopback_client(request: Request) -> bool:
    """请求来源是否回环（分级响应/脱敏的判定口径；测试客户端按非回环处理）。"""
    client = request.client
    return bool(client) and client.host in _LOOPBACK_HOSTS


def acquire_gate(request: Request) -> None:
    """推理类端点入口调用；队列满直接 429（GPU 串行不积压）。"""
    gate = request.app.state.gate
    if not gate.acquire(blocking=False):
        m = getattr(request.app.state, "metrics", None)
        if m is not None:
            m.inc("rejected_total", (("reason", "queue_full"),))
        raise HTTPException(status_code=429, detail="推理队列已满，请稍后重试")


def release_gate(request: Request) -> None:
    try:
        request.app.state.gate.release()
    except ValueError:
        pass

