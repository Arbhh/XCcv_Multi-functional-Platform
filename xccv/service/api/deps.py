"""路由依赖：Key 认证、配置/模型池注入、推理准入闸、实际客户端判定。"""

import ipaddress
import logging
import threading

from fastapi import Depends, Header, HTTPException, Query, Request
from fastapi.security import APIKeyHeader

from ..config import _LOOPBACK_HOSTS
from ..security import verify_key

log = logging.getLogger(__name__)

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


def _ip_in_trusted(ip: str, cidrs: list[str]) -> bool:
    """IP 是否命中可信代理 CIDR（非法条目跳过并记日志）。"""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    for c in cidrs or []:
        try:
            if addr in ipaddress.ip_network(c, strict=False):
                return True
        except ValueError:
            log.warning("trusted_proxies 含非法 CIDR 条目，已忽略: %r", c)
    return False


def _valid_ip(host: str) -> str | None:
    """Return the normalized IP text, or None when not a valid IP literal."""
    try:
        return str(ipaddress.ip_address((host or "").strip()))
    except ValueError:
        return None


def actual_client_ip(request: Request) -> str:
    """实际客户端 IP（反代信任链）。

    仅当 TCP 对端命中 trusted_proxies 时才采信 X-Forwarded-For（从右往左
    剥离可信代理，取首个不可信跳点）；否则对端即实际客户端——不可信来源
    伪造的 XFF 不会改变判定。测试客户端（无真实对端）按非回环处理。
    跳点必须是合法 IP 字面量，非 IP 跳点一律视为不可信来源并终止剥离。
    """
    peer = request.client.host if request.client else ""
    cfg = getattr(request.app.state, "config", None)
    xff = request.headers.get("x-forwarded-for")
    if not xff or cfg is None or not _ip_in_trusted(peer, cfg.trusted_proxies):
        return peer
    cur = peer
    for hop in reversed([h.strip() for h in xff.split(",") if h.strip()]):
        if _ip_in_trusted(cur, cfg.trusted_proxies):
            ip = _valid_ip(hop)
            if ip is None:
                # 非法跳点（如被改写成主机名）：停止剥离，交由下方判定为不可信
                return hop
            cur = ip
        else:
            break
    return cur


def is_loopback_client(request: Request) -> bool:
    """实际客户端是否回环（分级响应/脱敏/?api_key= 的统一判定口径）。

    反代信任链：nginx 同机反代下对端恒为 127.0.0.1——必须经 trusted_proxies
    剥离 XFF 后按实际客户端判定，远端流量不再被误判为本机。
    """
    host = actual_client_ip(request)
    addr = _valid_ip(host)
    if addr is not None:
        return ipaddress.ip_address(addr).is_loopback
    # 非 IP 文本仅在未经 XFF 改写（即 TCP 对端本身）时按本地主机名兼容
    peer = request.client.host if request.client else ""
    return host == peer and host in _LOOPBACK_HOSTS


def acquire_gate(request: Request, timeout: float | None = None) -> None:
    """请求准入（有界等待）：超时 429 + Retry-After（GPU 串行另由模型锁承担）。"""
    gate = request.app.state.gate
    if timeout is None:
        timeout = float(getattr(request.app.state, "queue_wait_s", 0.0) or 0.0)
    if not gate.acquire(timeout=max(0.0, float(timeout))):
        m = getattr(request.app.state, "metrics", None)
        if m is not None:
            m.inc("rejected_total", (("reason", "queue_full"),))
        raise HTTPException(status_code=429, detail="推理队列已满，请稍后重试",
                            headers={"Retry-After": "1"})


def release_gate(request: Request) -> None:
    try:
        request.app.state.gate.release()
    except ValueError:
        pass

