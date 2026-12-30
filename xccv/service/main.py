"""推理服务入口：uvicorn 启动（无头服务，不依赖界面库）。

开发态：`python -m xccv.service.main --port 8600`
服务态：Windows 由 install_service.bat 注册为系统服务（NSSM）；
Linux 由 install_service.sh 注册为 systemd 单元（xccv-inference.service）。
"""

import argparse
import ipaddress
import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from .. import __version__
from ..logsetup import setup_logging
from .api.deps import is_loopback_client, make_gate, require_key, require_read_key
from .api.schemas import error_envelope
from .config import _LOOPBACK_HOSTS, load_config
from .core.metrics import Registry
from .core.model_manager import ModelManager
from .security import sanitize_error

log = logging.getLogger(__name__)


def body_over_limit(content_length: str | None, limit_mb: float) -> bool:
    """Content-Length 声明体积是否超限（无声明/非法值不拦，由像素上限兜底）。"""
    if not content_length or not content_length.isdigit():
        return False
    return int(content_length) > int(max(1.0, float(limit_mb)) * 1024 * 1024)


class _BodyLimitExceeded(Exception):
    """Raised from the wrapped ASGI receive when streamed body exceeds limit."""


class _BodyLimitMiddleware:
    """ASGI 请求体上限：声明长度预检 + 分块流式计数（chunked 同样受限）。"""

    def __init__(self, app, limit_mb: float = 100.0):
        self.app = app
        self.limit_mb = float(limit_mb)

    async def _reject(self, scope, receive, send) -> None:
        resp = JSONResponse(status_code=413, content=error_envelope(
            "error_413",
            f"请求体超过上限 {self.limit_mb:g} MB（max_upload_mb），"
            "请压缩图片或分批调用"))
        await resp(scope, receive, send)

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        cl = headers.get(b"content-length", b"").decode("latin-1")
        if body_over_limit(cl, self.limit_mb):
            await self._reject(scope, receive, send)
            return
        limit = int(max(1.0, float(self.limit_mb)) * 1024 * 1024)
        state = {"total": 0, "exceeded": False}

        async def limited_receive():
            msg = await receive()
            if msg.get("type") == "http.request":
                state["total"] += len(msg.get("body") or b"")
                if state["total"] > limit:
                    state["exceeded"] = True
                    raise _BodyLimitExceeded()
            return msg

        async def limited_send(message):
            if state["exceeded"]:
                return
            await send(message)

        try:
            await self.app(scope, limited_receive, limited_send)
        except _BodyLimitExceeded:
            pass
        except Exception:
            if not state["exceeded"]:
                raise
        if state["exceeded"]:
            await self._reject(scope, receive, send)


def enforce_bind_security(cfg, host: str) -> None:
    """按最终绑定地址强制安全口径：allow_any_path 仅回环绑定语义。

    CLI --host 覆盖发生在 ServiceConfig.__post_init__（按配置文件 host 判定）
    之后——0.0.0.0 命令行启动会把跨机可见服务留在"任意本地路径可加载"态，
    此处按解析后的绑定地址二次收口（跨机加载一律走 model_dirs 白名单）。
    """
    if host not in _LOOPBACK_HOSTS and cfg.allow_any_path:
        cfg.allow_any_path = False
        log.warning("非回环绑定 %s：已强制关闭 allow_any_path"
                    "（跨机加载走 model_dirs 白名单）", host)


def create_app(config=None) -> FastAPI:
    """应用组装（config 可注入便于测试；生产走 load_config()）。"""
    cfg = config or load_config()
    # 解码炸弹护栏由 xccv.engine.image_limits + 全局 OpenCV 上限（xccv/__init__
    # 统一设置）承担；服务端点的 max_pixels 是逐请求显式检查，不在此改写
    # 进程级 env——否则测试/多实例注入的小上限会泄漏到后续图像读取。
    if not cfg.api_key:
        from .config import generate_api_key, save_config

        cfg.api_key = generate_api_key()
        save_config(cfg)
    if not cfg.metrics_key:
        # 只读凭据兜底：load_config 已持久化，此处仅覆盖测试/编程注入形态（不落盘）
        from .config import generate_api_key

        cfg.metrics_key = generate_api_key()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log.info("===== XCcv 推理服务启动 v%s（%s:%s，白名单=%s）=====",
                 __version__, cfg.host, cfg.port,
                 "任意本地路径（回环）" if cfg.allow_any_path else cfg.model_dirs)
        if cfg.min_loaded_models:
            app.state.manager.preload(cfg.min_loaded_models, warmup=False)
            log.info("已按配置预载模型 %d 个", len(cfg.min_loaded_models))
        yield
        log.info("===== XCcv 推理服务停止 =====")

    app = FastAPI(
        title="XCcv Inference Service",
        version=__version__,
        lifespan=lifespan,
        docs_url=None, redoc_url=None,   # 自托管静态资源（离线环境 CDN 不可达）
        openapi_url=None,                # /openapi.json 改自托管并挂鉴权
        description="XCcv 模型推理 HTTP 接口（响应=统一检出 JSON schema_version=1，"
                    "字段说明见 docs/result_schema.md）",
    )

    # ---- 请求体体积护栏：multipart 先整包落盘再进端点，超大请求会耗尽
    #      内存/磁盘（声明长度即拒 + 分块流式累计超限即拒） ----
    app.add_middleware(_BodyLimitMiddleware,
                       limit_mb=float(getattr(cfg, "max_upload_mb", 100.0)))

    # ---- 请求计数（/metrics 数据源；413/401 等同样计入） ----
    @app.middleware("http")
    async def _count_requests(request: Request, call_next):
        response = await call_next(request)
        route = request.scope.get("route")
        # 未匹配路由一律归一为 unmatched：原始路径进标签会让未鉴权请求
        # 逐路径撑爆指标基数（旧缺陷，Registry 侧另有序列数上限兜底）
        endpoint = getattr(route, "path", None) or "unmatched"
        request.app.state.metrics.inc(
            "requests_total",
            (("endpoint", endpoint), ("method", request.method),
             ("code", str(response.status_code))))
        return response

    # ---- 反代拓扑收口：allow_any_path 是回环单用户语义，经可信代理到达
    #      的非回环实际客户端一旦出现即整体关闭（nginx 同机反代下服务仍绑
    #      127.0.0.1，仅按绑定地址收口拦不住远端持 Key 客户端加载任意本地
    #      路径——旧缺陷） ----
    @app.middleware("http")
    async def _proxy_topology_guard(request: Request, call_next):
        if cfg.allow_any_path:
            from .api.deps import actual_client_ip

            ip = actual_client_ip(request)
            try:
                remote = ip is not None and not ipaddress.ip_address(ip).is_loopback
            except ValueError:
                remote = False
            if remote:
                cfg.allow_any_path = False
                log.warning("检测到经可信代理的非回环客户端（%s）：已强制关闭 "
                            "allow_any_path（跨机加载走 model_dirs 白名单）", ip)
        return await call_next(request)

    # ---- /docs 自托管（需求：默认 swagger 资源走 CDN，离线环境会空白） ----
    from pathlib import Path as _Path

    from fastapi.openapi.docs import get_swagger_ui_html
    from fastapi.staticfiles import StaticFiles

    _static_dir = _Path(__file__).resolve().parent / "api" / "static"
    if _static_dir.is_dir():
        app.mount("/docs-static",
                  StaticFiles(directory=str(_static_dir)), name="docs-static")

    @app.get("/openapi.json", include_in_schema=False,
             dependencies=[Depends(require_key)])
    def openapi_spec():
        """契约原文（挂 Key——接口面即攻击面信息，不下发未认证方）。"""
        return JSONResponse(app.openapi())

    @app.get("/docs", include_in_schema=False,
             dependencies=[Depends(require_key)])
    def swagger_docs():
        if not (_static_dir / "swagger-ui-bundle.js").is_file():
            from fastapi.responses import HTMLResponse

            return HTMLResponse(
                "<h3>接口文档静态资源缺失</h3><p>离线文档未随包："
                f"缺少 {_static_dir / 'swagger-ui-bundle.js'}。"
                "可直接阅读 <a href='/openapi.json'>/openapi.json</a> 契约原文，"
                "或使用部署平台随带的 C# 测试程序。</p>", status_code=200)
        return get_swagger_ui_html(
            openapi_url="/openapi.json",
            title=app.title + " - Docs",
            oauth2_redirect_url=None,
            swagger_js_url="/docs-static/swagger-ui-bundle.js",
            swagger_css_url="/docs-static/swagger-ui.css",
        )

    @app.get("/docs-lite", include_in_schema=False,
             dependencies=[Depends(require_key)])
    def docs_lite():
        """自包含接口一览页（服务端渲染，无 JS 依赖——浏览器必定非空）。"""
        import html as _html

        spec = app.openapi()
        rows = []
        for path, methods in sorted((spec.get("paths") or {}).items()):
            for verb, op in sorted(methods.items()):
                summary = _html.escape(str((op or {}).get("summary", "")))
                tag = _html.escape(
                    "、".join(str(t) for t in (op or {}).get("tags", [])))
                rows.append(
                    f"<tr><td><b>{verb.upper()}</b></td>"
                    f"<td><code>{_html.escape(path)}</code></td>"
                    f"<td>{summary}</td><td>{tag}</td></tr>")
        style = ("body{font-family:'Microsoft YaHei',sans-serif;margin:24px;"
                 "color:#1f2937}table{border-collapse:collapse;width:100%}"
                 "td,th{border:1px solid #d7e3ef;padding:7px 10px;"
                 "font-size:14px;text-align:left}th{background:#eaf3f8}"
                 "code{background:#f1f5f9;padding:2px 6px;border-radius:4px}"
                 "h1{font-size:22px}p{color:#5f7086;font-size:14px}")
        head = _html.escape(str(app.title))
        ver = _html.escape(str(app.version if hasattr(app, "version") else ""))
        return HTMLResponse(
            f"<html><head><meta charset='utf-8'><title>{head} 接口一览</title>"
            f"<style>{style}</style></head><body>"
            f"<h1>{head} · 接口一览</h1>"
            f"<p>鉴权：请求头 <code>X-XCcv-Key</code>（同机浏览器可用 "
            f"<code>?api_key=…</code>） · "
            f"完整调试版：<a href='/docs'>/docs</a> · "
            f"契约原文：<a href='/openapi.json'>/openapi.json</a>"
            f"{(' · 版本 ' + ver) if ver else ''}</p>"
            f"<table><tr><th>方法</th><th>路径</th><th>说明</th>"
            f"<th>分组</th></tr>{''.join(rows)}</table></body></html>")
    app.state.config = cfg
    app.state.started = time.time()
    # ---- 运行指标（/metrics；进程内自采集，仪表惰性现取现报） ----
    metrics = Registry()
    app.state.metrics = metrics
    metrics.describe("requests_total", "counter", "HTTP 请求计数")
    metrics.describe("infer_seconds", "histogram", "推理耗时（秒）")
    metrics.describe("model_load_seconds", "histogram", "模型加载耗时（秒）")
    metrics.describe("rejected_total", "counter", "推理准入拒绝计数")

    def _gpu_mb(kind: str):
        def _v():
            try:
                import torch

                if torch.cuda.is_available():
                    free, total = torch.cuda.mem_get_info()
                    return round((total - free if kind == "used" else total)
                                 / 2**20, 1)
            except Exception:
                log.debug("gpu memory probe failed", exc_info=True)
            return None
        return _v

    metrics.gauge("models_loaded", lambda: len(app.state.manager.list()),
                  "当前已加载模型数")
    metrics.gauge("models_max_loaded", lambda: cfg.max_loaded_models,
                  "模型池驻留上限")
    metrics.gauge("gpu_memory_used_mb", _gpu_mb("used"),
                  "GPU 显存占用 MB")
    metrics.gauge("gpu_memory_total_mb", _gpu_mb("total"), "GPU 显存总量 MB")
    metrics.gauge("uptime_seconds",
                  lambda: round(time.time() - app.state.started, 1), "服务运行时长秒")
    app.state.manager = ModelManager(max_loaded=cfg.max_loaded_models,
                                     metrics=metrics,
                                     lock_wait_s=cfg.infer_wait_s)
    app.state.gate = make_gate(cfg.queue_size)
    app.state.queue_wait_s = float(cfg.queue_wait_s)
    from .core.flow_manager import FlowManager

    app.state.flow_manager = FlowManager(max_loaded=cfg.max_loaded_models,
                                         lock_wait_s=cfg.infer_wait_s)

    # ---- health（免 Key 供服务监控/探活；health_require_key 可整体上锁） ----
    from .api.deps import get_manager

    @app.get("/v1/health", tags=["health"],
             dependencies=([Depends(require_read_key)]
                           if cfg.health_require_key else []))
    def health(request: Request):
        """详情分级：auto=回环全量/跨机剥离，full/minimal 强制口径。

        剥离形态仅保留存活信号与版本（探活兼容），
        GPU 详情与模型池规模不下发跨机。
        """
        cfg_ = request.app.state.config
        full = (cfg_.health_detail == "full"
                or (cfg_.health_detail != "minimal"
                    and is_loopback_client(request)))
        info = {"status": "ok", "version": __version__, "api_version": 1,
                "uptime_s": round(time.time() - request.app.state.started, 1),
                "detail": "full" if full else "minimal"}
        if full:
            gpu = {}
            try:
                import torch

                if torch.cuda.is_available():
                    free, total = torch.cuda.mem_get_info()
                    gpu = {"free_mb": round(free / 2**20, 1),
                           "total_mb": round(total / 2**20, 1)}
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                # torch 未随装（xccv[torch] 按需安装），健康探针不得因此 500
                device = "cpu"
            info["device"] = device
            info["gpu"] = gpu
            info["loaded_models"] = len(get_manager(request).list())
        return info

    @app.get("/metrics", tags=["health"],
             dependencies=[Depends(require_read_key)])
    def prometheus_metrics():
        """Prometheus 文本格式运行指标：请求计数/429/推理耗时直方图/
        模型池与显存/加载耗时；metrics 只读 Key 或主 Key 皆可访问。"""
        return PlainTextResponse(app.state.metrics.render(),
                                 media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.get("/v1/config", tags=["health"], dependencies=[Depends(require_key)])
    def get_runtime_config(request: Request):
        """运行时配置（字段白名单：凭据/文件系统布局不下发——
        api_key、model_dirs、allow_any_path 均不返回）。"""
        cfg_ = request.app.state.config
        return {"host": cfg_.host, "port": cfg_.port,
                "max_loaded_models": cfg_.max_loaded_models,
                "queue_size": cfg_.queue_size,
                "infer_conf": cfg_.infer_conf, "infer_iou": cfg_.infer_iou,
                "max_batch": cfg_.max_batch,
                "max_pixels": cfg_.max_pixels,
                "max_upload_mb": cfg_.max_upload_mb}

    # ---- 业务路由 ----
    from .api.routes_flow import router as flow_router
    from .api.routes_flows import router as flows_router
    from .api.routes_infer import router as infer_router
    from .api.routes_models import router as models_router
    from .api.routes_ws import router as ws_router

    app.include_router(models_router)
    app.include_router(infer_router)
    app.include_router(flow_router)
    app.include_router(flows_router)
    app.include_router(ws_router)

    # ---- 管理端点（停服务；部署平台「停止服务」按钮使用） ----
    from pydantic import BaseModel as _BM

    class _ShutdownReq(_BM):
        confirm: bool = False

    @app.post("/v1/admin/shutdown", tags=["health"],
              dependencies=[Depends(require_key)])
    async def admin_shutdown(request: Request, req: _ShutdownReq):
        if not req.confirm:
            raise HTTPException(status_code=400, detail="confirm 必须为 true")
        server = getattr(request.app.state, "server", None)

        import threading

        if server is not None:
            threading.Timer(0.2, setattr,
                            args=(server, "should_exit", True)).start()
        return {"ok": True}

    # ---- 统一错误信封（SDK 映射 XccvException；跨机响应脱敏） ----
    @app.exception_handler(HTTPException)
    async def _http_exc(request: Request, exc: HTTPException):
        msg = str(exc.detail)
        if not is_loopback_client(request):
            msg = sanitize_error(msg)   # 白名单目录等服务端内部路径不外泄
        return JSONResponse(status_code=exc.status_code, content=error_envelope(
            f"error_{exc.status_code}", msg),
            headers=getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        log.error("服务内部错误: %s", exc, exc_info=exc)
        msg = f"{type(exc).__name__}: {exc}"
        if not is_loopback_client(request):
            msg = sanitize_error(msg)   # 回环保留原文便于排障
        return JSONResponse(status_code=500, content=error_envelope(
            "internal_error", msg))
    return app


def main(argv=None) -> None:
    # 必须最先兜底 stdio：从 GUI 主界面 Popen（无重定向）拉起时继承无效
    # 句柄，任何库写 stderr 即异常退出
    from ..gui_utils import ensure_console_streams

    ensure_console_streams()
    setup_logging("service")
    from ..win_qos import opt_out_power_throttling

    # 推理服务是纯后台进程（无前台窗口）——最易被系统 EcoQoS 节流（实测推理 2.6× 变慢）
    log.info("进程 QoS：%s", "HighQoS（已退出系统 EcoQoS 节流）"
             if opt_out_power_throttling() else "系统默认（未能设置）")
    # 未捕获异常必须留痕（pythonw stderr=devnull，此前进程"无痕退出"无法排障）
    try:
        from ..gui_utils import install_excepthook

        install_excepthook("XCcv 推理服务")
    except Exception:
        log.warning("崩溃钩子安装失败", exc_info=True)
    parser = argparse.ArgumentParser(description="XCcv 推理服务")
    parser.add_argument("--host", default=None, help="默认读配置（127.0.0.1）")
    parser.add_argument("--port", type=int, default=None, help="默认读配置（8600）")
    args = parser.parse_args(argv)

    import uvicorn

    cfg = load_config()
    host = args.host or cfg.host
    port = args.port or cfg.port
    enforce_bind_security(cfg, host)
    app = create_app(cfg)
    # 单进程单 worker：多 worker 会各自初始化 CUDA context（显存翻倍/冲突）；
    # 自持 Server 实例以支持 /v1/admin/shutdown 优雅退出
    try:
        import httptools  # noqa: F401

        http_impl = "httptools"
    except Exception:
        log.debug("HTTP 实现探测失败（回退 auto）", exc_info=True)
        http_impl = "auto"
    server = uvicorn.Server(uvicorn.Config(
        app, host=host, port=port, workers=1, http=http_impl,
        access_log=cfg.access_log, log_level=cfg.log_level))
    app.state.server = server
    # uvicorn.Config 构造时 dictConfig 会禁用既有 logger（注意：配置必须在
    # 其之后，否则被 disable_existing_loggers 覆盖、错误依旧不落盘）——
    # 显式把 uvicorn 错误接入平台日志文件（bind 失败等必可见）
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers.clear()
        lg.propagate = True
        lg.setLevel(logging.INFO)
        lg.disabled = False
    server.run()


if __name__ == "__main__":
    main()


