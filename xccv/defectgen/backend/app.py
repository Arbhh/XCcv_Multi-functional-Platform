"""Defect Augment Studio 后端 — FastAPI。

接口一览：
  GET  /                     前端页面（web/ 静态托管）
  GET  /api/health           健康检查
  GET  /api/sam_status       SAM 引擎可用性（GrabCut 恒可用）
  POST /api/extract          抠图：GrabCut（默认）/ FastSAM（吞吐）/ MobileSAM（精度）
  POST /api/poisson_preview  编辑器内 Poisson 融合预览（代理分辨率）
  POST /api/composite        单张全分辨率合成导出（PNG/JPEG/TIFF）
  POST /api/batch/start      背景池批量合成作业（服务器目录或上传文件）
  GET  /api/batch/status/{jid}  批量进度与摘要报告
  POST /api/batch/cancel/{jid}   取消批量作业
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)
import base64
import hmac
import importlib.util
import json
import math
import mimetypes
import os
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ...engine import image_limits
from ...engine.image_limits import ImageLimitError
from .composite import (
    b64_to_img,
    encode_image,
    img_to_b64,
    jitter_instances,
    materialize_instances,
    render_scene,
    to_bgr,
    to_bgra,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# MIME 兜底：Windows 注册表可能把 .js 的 Content Type 劫持为 text/plain
#（Python mimetypes 读 HKCR\.js），Chromium 严格校验会拒载 module script，
# 表现为"界面正常但所有按钮无反应"（前端 JS 完全没执行）。显式注册覆盖之。
for _ext, _mt in ((".js", "text/javascript"), (".mjs", "text/javascript"),
                  (".css", "text/css"), (".wasm", "application/wasm"),
                  (".json", "application/json"), (".svg", "image/svg+xml")):
    mimetypes.add_type(_mt, _ext)
# XCcv：SAM 权重与主项目共用引擎权重目录（offline.WEIGHTS_DIR）下的 sam/
try:
    from ...engine.offline import WEIGHTS_DIR as _XCCV_WEIGHTS_DIR

    WEIGHTS_DIR = str(_XCCV_WEIGHTS_DIR / "sam")
except Exception:  # 包上下文异常时按源码布局回推引擎权重目录
    logging.getLogger(__name__).debug(
        "defectgen weights dir fallback to source layout", exc_info=True)
    WEIGHTS_DIR = os.path.join(os.path.dirname(ROOT), "engine", "weights",
                               "sam")
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

# 上传护栏（对齐推理服务口径的可配置上限；更大图集走目录模式）
_DEFECT_MAX_FILES = int(os.environ.get("XCCV_DEFECTGEN_MAX_FILES", "1000"))
_DEFECT_MAX_PIXELS = int(os.environ.get("XCCV_DEFECTGEN_MAX_PIXELS", "50000000"))
_DEFECT_MAX_TOTAL_MB = int(os.environ.get("XCCV_DEFECTGEN_MAX_TOTAL_MB", "2048"))

app = FastAPI(title="Defect Augment Studio", version="1.1")


@app.exception_handler(ImageLimitError)
async def _image_limit_handler(request: Request, exc: ImageLimitError):
    """解码前像素/体积超限：统一 413（前端按错误提示展示）。"""
    return JSONResponse(status_code=413,
                        content={"ok": False, "message": str(exc)})


@app.middleware("http")
async def no_cache_ui(request, call_next):
    """HTML/JS/CSS 强制协商缓存（no-cache）：改版后浏览器必须回源验证，
    杜绝"旧 index.html + 新 js"的版本错配（曾导致 boot 找不到新按钮直接中断）。
    静态资源带 ETag，未变化时回 304，无带宽代价。"""
    resp = await call_next(request)
    p = request.url.path
    if p == "/" or p.endswith((".html", ".js", ".mjs", ".css")):
        resp.headers["Cache-Control"] = "no-cache, must-revalidate"
    return resp


# ---------------------------------------------------------------- 请求体上限
_DEFECT_MAX_BODY_MB = int(os.environ.get("XCCV_DEFECTGEN_MAX_BODY_MB", "200"))


class _BodyLimitExceeded(Exception):
    """Streamed body exceeded the limit (raised from wrapped receive)."""


class _BodyLimitMiddleware:
    """ASGI 请求体上限：声明长度预检 + 分块流式计数（chunked 同样受限）。

    旧缺陷：body 读取阶段无上限，超大请求在 image_limits 解码检查前就
    耗尽内存/带宽（口径对齐推理服务 main._BodyLimitMiddleware）。"""

    def __init__(self, app, limit_mb: float = 200.0):
        self.app = app
        self.limit_mb = float(limit_mb)

    async def _reject(self, scope, receive, send) -> None:
        resp = JSONResponse(status_code=413, content={
            "ok": False,
            "message": f"请求体超过上限 {self.limit_mb:g} MB，请压缩图片"})
        await resp(scope, receive, send)

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        cl = headers.get(b"content-length", b"").decode("latin-1")
        if cl.isdigit() and int(cl) > int(max(1.0, self.limit_mb)) * 1024 * 1024:
            await self._reject(scope, receive, send)
            return
        limit = int(max(1.0, self.limit_mb)) * 1024 * 1024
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


app.add_middleware(_BodyLimitMiddleware, limit_mb=_DEFECT_MAX_BODY_MB)

_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()
JOB_TTL_S = 2 * 3600        # 已完成作业保留时长（过期在下次启动作业时清理）
JOB_TABLE_CAP = 100         # 作业表条目上限（超出先丢最旧的已完成作业）
MAX_RUNNING_JOBS = 2        # 并发批量作业上限（超出 429）


# ---------------------------------------------------------------- 会话令牌
# 本地合成工作台的数据接口防误触：壳每次开窗生成一次性令牌，经 URL 片段
# 注入页面，前端全部 /api 请求带头 X-XCcv-Session；令牌仅经 0600 状态文件
# 发布给壳（不写日志、不上命令行），窗口关闭即失效。
# 同机其它进程/页面拿不到片段值，无法调用数据接口。platform_data/defectgen/
# config.json 的 session_token=false 可整体关闭（默认开）。

_SESSION_TOKEN: str | None = None   # None=未启用


def set_session_token(token: str | None) -> None:
    """Qt 壳在服务开始监听前注入；None 关闭校验。"""
    global _SESSION_TOKEN
    _SESSION_TOKEN = token


def _read_studio_config() -> dict:
    """工作台配置：platform_data/defectgen/config.json，缺字段走默认。"""
    try:
        from ...app_paths import app_root

        p = app_root() / "platform_data" / "defectgen" / "config.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def session_token_enabled() -> bool:
    return bool(_read_studio_config().get("session_token", True))


@app.middleware("http")
async def session_guard(request, call_next):
    """/api 数据接口会话校验；/api/health 与静态页面保持开放（探活/加载 UI）。"""
    if _SESSION_TOKEN and request.url.path.startswith("/api/") \
            and request.url.path != "/api/health":
        provided = request.headers.get("X-XCcv-Session", "")
        if not hmac.compare_digest(provided, _SESSION_TOKEN):
            return JSONResponse({"detail": "会话令牌缺失或无效，请从平台窗口打开"},
                                status_code=401)
    return await call_next(request)


# ---------------------------------------------------------------- SAM 三档引擎

def _engine_available(kind: str) -> bool:
    if kind == "fastsam":
        if importlib.util.find_spec("ultralytics") is None:
            return False
        return os.path.exists(os.path.join(WEIGHTS_DIR, "FastSAM-s.pt"))
    if kind == "mobilesam":
        if importlib.util.find_spec("ultralytics") is None:
            return False
        return os.path.exists(os.path.join(WEIGHTS_DIR, "mobile_sam.pt"))
    return True


_SAM_CACHE: dict = {}
_SAM_LOCK = threading.Lock()


def _segment_with_sam(kind: str, img_bgr: np.ndarray, box_xyxy) -> np.ndarray:
    """返回 0/255 uint8 掩码。box prompt 来自用户选区外接框。

    缓存读-判-写与推理整体加锁：端点在线程池并发后，ultralytics 模型
    对象非线程安全，并发 miss 还会双载模型（CPU/内存翻倍）。
    """
    with _SAM_LOCK:
        return _segment_with_sam_locked(kind, img_bgr, box_xyxy)


def _segment_with_sam_locked(kind: str, img_bgr: np.ndarray, box_xyxy) -> np.ndarray:
    if kind == "fastsam":
        from ultralytics import FASTSAM
        model_path = os.path.join(WEIGHTS_DIR, "FastSAM-s.pt")
        model = _SAM_CACHE.get(model_path)
        if model is None:
            model = FASTSAM(model_path)
            _SAM_CACHE[model_path] = model
        results = model(img_bgr, device="cpu", retina_masks=True,
                        bboxes=[float(v) for v in box_xyxy], verbose=False)
        masks = results[0].masks
        if masks is None or len(masks.data) == 0:
            raise RuntimeError("FastSAM 未在选区内产生掩码")
        m = masks.data.cpu().numpy().max(axis=0)
        return (m > 0.5).astype(np.uint8) * 255
    if kind == "mobilesam":
        # XCcv：环境无 mobile_sam 包，经 ultralytics 加载同一权重
        from ultralytics import SAM
        ckpt = os.path.join(WEIGHTS_DIR, "mobile_sam.pt")
        model = _SAM_CACHE.get("mobilesam")
        if model is None:
            model = _SAM_CACHE["mobilesam"] = SAM(ckpt)
        results = model(img_bgr, bboxes=[[float(v) for v in box_xyxy]],
                        verbose=False)
        masks = results[0].masks
        if masks is None or len(masks.data) == 0:
            raise RuntimeError("MobileSAM 未在选区内产生掩码")
        m = masks.data.cpu().numpy().max(axis=0)
        return (m > 0.5).astype(np.uint8) * 255
    raise ValueError("未知引擎: " + kind)


# ---------------------------------------------------------------- 抠图

def _shape_mask(shape: str, geometry, w: int, h: int) -> np.ndarray:
    """用户选区（多边形/矩形/椭圆，图像像素坐标）→ PR_FGD 区域。"""
    m = np.zeros((h, w), np.uint8)
    pts = np.asarray(json.loads(geometry), np.float32)
    if shape in ("polygon", "poly"):
        cv2.fillPoly(m, [pts.astype(np.int32)], 1)
    elif shape == "rect":
        x, y, x2, y2 = [int(v) for v in pts.flatten()[:4]]
        cv2.rectangle(m, (min(x, x2), min(y, y2)), (max(x, x2), max(y, y2)), 1, -1)
    elif shape == "ellipse":
        x, y, x2, y2 = [float(v) for v in pts.flatten()[:4]]
        cv2.ellipse(m, (int((x + x2) / 2), int((y + y2) / 2)),
                    (int(abs(x2 - x) / 2), int(abs(y2 - y) / 2)), 0, 0, 360, 1, -1)
    else:
        raise ValueError("未知选区类型: " + shape)
    return m


def _grabcut(img_bgr: np.ndarray, sel: np.ndarray, iters: int,
             shrink: int, feather: float, notes: list) -> np.ndarray:
    """GrabCut：选区内部 PR_FGD（核心 FGD），外扩环带 PR_BGD，更外侧 BGD。"""
    h, w = sel.shape[:2]
    mask = np.full((h, w), cv2.GC_BGD, np.uint8)
    ring = cv2.dilate(sel, np.ones((15, 15), np.uint8)) > 0
    mask[ring & (sel == 0)] = cv2.GC_PR_BGD
    mask[sel > 0] = cv2.GC_PR_FGD
    core = cv2.erode(sel, np.ones((9, 9), np.uint8)) > 0
    if int(core.sum()) >= 50:
        mask[core] = cv2.GC_FGD
    if int((sel > 0).sum()) < 30:
        notes.append("选区过小（<30px），请圈更大的范围")
        return np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img_bgr, mask, None, bgd, fgd, max(1, min(8, iters)),
                    cv2.GC_INIT_WITH_MASK)
    except cv2.error as e:
        log.warning("GrabCut 失败: %s", e, exc_info=True)
        notes.append(f"GrabCut 失败({type(e).__name__})")
        return np.zeros((h, w), np.uint8)
    out = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8) * 255

    # GrabCut 退化检测：结果≈整个选区（前景/背景颜色模型接近时发生）
    sel_area = int((sel > 0).sum())
    out_area = int((out > 0).sum())
    if sel_area and out_area >= 0.95 * sel_area:
        selm = sel > 0
        # 兜底1：彩色鲁棒Z离群点（逐通道中位数+MAD 距离）。对拉丝纹理噪声免疫，
        # 适合细高对比缺陷（划痕等）；呈细长状（PCA 伸长比≥5）时才采纳。
        f = img_bgr.astype(np.float32)
        med = np.median(f[selm], axis=0)
        mad = np.median(np.abs(f[selm] - med), axis=0) * 1.4826 + 1e-6
        dist = np.sqrt((((f - med) / mad) ** 2).sum(-1))
        zmap = ((dist > 3.5) & selm).astype(np.uint8) * 255
        zmap = cv2.morphologyEx(zmap, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, labels, stats, _cents = cv2.connectedComponentsWithStats(zmap, 8)
        if n > 1:
            big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            pts_ij = np.column_stack(np.nonzero(labels == big)).astype(np.float32)  # (y,x)
            mu = pts_ij - pts_ij.mean(0)
            cov = (mu.T @ mu) / len(mu)
            eig = np.sort(np.linalg.eigvalsh(cov))[::-1]
            elong = float(np.sqrt(max(eig[0], 1e-6) / max(eig[1], 1e-6)))
            if 30 < (zmap > 0).sum() < 0.4 * sel_area and elong >= 5.0:
                cand = cv2.dilate(zmap, np.ones((3, 3), np.uint8))
                cand = _clean_mask(cand, img_bgr, shrink, feather)
                notes.append("GrabCut 未分离，已按细线缺陷用彩色离群点分割"
                             "（松散选区建议贴合缺陷，或部署 FastSAM/MobileSAM）")
                return cand
        # 兜底2：大缺陷（凹坑/锈斑等填满选区的形态）→ 腐蚀核心，配合笔刷修正
        k = max(9, (int(np.sqrt(sel_area)) // 6) | 1)
        core = cv2.erode(sel, np.ones((k, k), np.uint8))
        if int((core > 0).sum()) >= 50:
            notes.append("GrabCut 未分离，已回退为选区腐蚀核心；建议用笔刷修正边缘或改用 SAM 引擎")
            return _clean_mask(core, img_bgr, shrink, feather)
        # 兜底3：保留选区
        notes.append("GrabCut 未分离，已保留选区作为掩码；请用笔刷修正")
    return _clean_mask(out, img_bgr, shrink, feather)


def _clean_mask(m: np.ndarray, img_bgr: np.ndarray, shrink: int, feather: float) -> np.ndarray:
    """形态学清理 + 去微小斑点 + 可选边缘收缩/羽化。"""
    if m.max() == 0:
        return m
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 30:
            m[labels == i] = 0
    if shrink > 0:
        m = cv2.erode(m, np.ones((shrink * 2 + 1, shrink * 2 + 1), np.uint8))
    elif shrink < 0:
        m = cv2.dilate(m, np.ones((-shrink * 2 + 1, -shrink * 2 + 1), np.uint8))
    if feather > 0:
        m = cv2.GaussianBlur(m, (0, 0), feather)
    return m


def _mask_payload_b64(m: np.ndarray) -> str:
    """掩码以 RGBA PNG 返回：RGB=白，alpha=掩码值。前端 drawImage 后天然带透明度语义。"""
    rgba = np.zeros((m.shape[0], m.shape[1], 4), np.uint8)
    rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = 255
    rgba[..., 3] = m
    return img_to_b64(rgba)


def _extract_sync(data: bytes, engine: str, iters: int, shape: str,
                  geometry: str, shrink: int, feather: float) -> dict:
    """抠图全链（解码/选区/SAM/GrabCut/编码均为重 CPU）——同步函数，
    由端点放入线程池执行。"""
    image_limits.check_bytes(data, max_pixels=_DEFECT_MAX_PIXELS)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "图像解码失败")
    notes: list = []
    sel = _shape_mask(shape, geometry, img.shape[1], img.shape[0])
    engine_used, note = engine, ""
    if engine != "grabcut":
        if not _engine_available(engine):
            hint = ("缺少 {}".format(os.path.join(
                WEIGHTS_DIR, "FastSAM-s.pt" if engine == "fastsam"
                else "mobile_sam.pt")))
            note = "{} 未部署（{}），已回退 GrabCut".format(engine.upper(), hint)  # noqa: UP032 - 单字面量保持 i18n 统计
            engine_used = "grabcut"
        else:
            try:
                ys, xs = np.where(sel > 0)
                box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
                m = _segment_with_sam(engine, img, box)
                m = _clean_mask(m, img, shrink, feather)
                ys, xs = np.where(m > 0)
                bbox = ([int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1),
                         int(ys.max() - ys.min() + 1)] if len(xs) else [0, 0, 0, 0])
                return {"mask_b64": _mask_payload_b64(m), "engine_used": engine,
                        "bbox": bbox, "note": note, "notes": notes}
            except Exception as e:  # 权重加载/推理失败 → 降级
                log.warning("%s 推理失败，回退 GrabCut: %s", engine.upper(), e,
                            exc_info=True)
                note = "{} 推理失败（{}），已回退 GrabCut".format(engine.upper(), type(e).__name__)  # noqa: UP032 - 单字面量保持 i18n 统计
                engine_used = "grabcut"
    m = _grabcut(img, sel, iters, shrink, feather, notes)
    ys, xs = np.where(m > 0)
    bbox = ([int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1),
             int(ys.max() - ys.min() + 1)] if len(xs) else [0, 0, 0, 0])
    return {"mask_b64": _mask_payload_b64(m), "engine_used": engine_used,
            "bbox": bbox, "note": note, "notes": notes}


@app.post("/api/extract")
async def api_extract(file: UploadFile = File(...),  # noqa: B008 - FastAPI 文件参数声明
                      engine: str = Form("grabcut"),
                      iters: int = Form(4),
                      shape: str = Form("polygon"),
                      geometry: str = Form(...),
                      shrink: int = Form(0),
                      feather: float = Form(0.0)):
    data = await file.read()
    # 重活在线程池执行（旧缺陷：GrabCut/SAM 在事件循环内同步跑，单请求
    # 拖慢整窗页面与全部并发连接）
    payload = await run_in_threadpool(
        _extract_sync, data, engine, int(iters), shape, geometry,
        int(shrink), float(feather))
    return JSONResponse(payload)


def _decode_convert_sync(data: bytes) -> bytes:
    """TIFF/16 位等转 8 位 PNG（重 CPU 同步函数，线程池执行）。"""
    image_limits.check_bytes(data, max_pixels=_DEFECT_MAX_PIXELS)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(400, "图像解码失败")
    if img.dtype != np.uint8:
        lo, hi = float(img.min()), float(img.max())
        img = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255.0,
                      0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise HTTPException(500, "PNG 编码失败")
    return buf.tobytes()


@app.post("/api/decode_image")
async def api_decode_image(request: Request):
    """浏览器解不了的格式（TIFF/16 位等）转 8 位 PNG。"""
    data = await request.body()
    buf = await run_in_threadpool(_decode_convert_sync, data)
    return Response(content=buf, media_type="image/png")


@app.get("/api/sam_status")
async def api_sam_status():
    return {
        "grabcut": True,
        "fastsam": _engine_available("fastsam"),
        "mobilesam": _engine_available("mobilesam"),
        "weights_dir": WEIGHTS_DIR,
    }


# ---------------------------------------------------------------- Poisson 预览

class PoissonPreviewReq(BaseModel):
    target_b64: str
    layer_b64: str          # RGBA patch（外观增强后）
    origin: list[int]       # patch 在目标图中的左上角
    blend_flag: str = "normal"
    feather_radius: float = 4.0
    opacity: float = 1.0
    harmonize: str = "off"
    harmonize_strength: float = 0.8
    harmonize_ring: int = 10


@app.post("/api/poisson_preview")
def api_poisson_preview(req: PoissonPreviewReq):
    target = to_bgr(b64_to_img(req.target_b64))   # 灰度/16 位统一归一
    layer = to_bgra(b64_to_img(req.layer_b64))
    inst = {"blend": "poisson", "blend_flag": req.blend_flag,
            "feather_radius": req.feather_radius, "opacity": req.opacity,
            "harmonize": req.harmonize, "harmonize_strength": req.harmonize_strength,
            "harmonize_ring": req.harmonize_ring,
            "_origin": [int(req.origin[0]), int(req.origin[1])]}
    notes: list = []
    from .composite import blend_direct_or_feather, blend_poisson, harmonize_layer
    if inst["harmonize"] != "off":
        harmonize_layer(target, layer, inst)   # 预览同样先协调后融合
    canvas = target.astype(np.float32)
    canvas_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
    ok = blend_poisson(canvas_u8, layer, inst, notes)
    if not ok:
        blend_direct_or_feather(canvas, layer, inst)
        canvas_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
    return JSONResponse({"result_b64": img_to_b64(canvas_u8),
                         "used": "poisson" if ok else "feather", "notes": notes})


class PaintDefectReq(BaseModel):
    base_b64: str = ""       # 目标图 patch（BGR，PNG）；与 base_raw_b64 二选一
    mask_b64: str = ""       # 白=缺陷，alpha 承载笔迹软硬
    base_raw_b64: str = ""   # 原始像素 BGR（绕开浏览器 PNG 编码器，前端烘焙主路径）
    mask_raw_b64: str = ""   # 原始单通道 α
    raw_w: int = 0
    raw_h: int = 0
    kind: str = "spot_bright"  # spot_bright | spot_dark | scratch | stain | dent | plain
    strength: float = 0.7
    grain: float = 0.3
    seed: int = 7
    tint_rgb: list[int] | None = None   # 自定义颜色 RGB（三色盘/吸管），None=按类型自动明暗
    warp: dict | None = None            # 凹坑/划伤内陷扭曲 {strength, falloff, radius}


class RawEncodeReq(BaseModel):
    raw_b64: str             # BGR 原始像素（前端画布直读，绕开 convertToBlob 挂起）
    w: int
    h: int
    fmt: str = ".png"        # ".png" | ".jpg"（jpg 质量 95）


@app.get("/favicon.ico")
async def api_favicon():
    return Response(status_code=204)


@app.post("/api/raw_encode")
def api_raw_encode(req: RawEncodeReq):
    """原始像素 → 编码图像（绘制模式"直接导出图像"用，全分辨率无损保存）。"""
    if req.w <= 0 or req.h <= 0 or req.w * req.h * 3 != len(base64.b64decode(req.raw_b64)):
        raise HTTPException(400, "raw 尺寸与数据不匹配")
    img = np.frombuffer(base64.b64decode(req.raw_b64), np.uint8).reshape(req.h, req.w, 3)
    ext = ".png" if req.fmt not in (".png", ".jpg") else req.fmt
    if ext == ".jpg":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise HTTPException(500, "JPEG 编码失败")
        return JSONResponse({"img_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
                             "mime": "image/jpeg", "ext": ".jpg"})
    return JSONResponse({"img_b64": img_to_b64(img), "mime": "image/png", "ext": ".png"})


@app.post("/api/paint_defect")
def api_paint_defect(req: PaintDefectReq):
    """程序化缺陷绘制：把笔迹掩码着色为缺陷形貌层（RGBA），颜色继承底层纹理。"""
    from .composite import paint_defect_layer
    if req.base_raw_b64 and req.mask_raw_b64 and req.raw_w > 0 and req.raw_h > 0:
        if req.raw_w * req.raw_h > _DEFECT_MAX_PIXELS:
            raise HTTPException(400, "raw 尺寸超过像素上限")
        base_raw = base64.b64decode(req.base_raw_b64)
        mask_raw = base64.b64decode(req.mask_raw_b64)
        if len(base_raw) != req.raw_w * req.raw_h * 3 or \
                len(mask_raw) != req.raw_w * req.raw_h:
            raise HTTPException(400, "raw 尺寸与数据不匹配")
        base = np.frombuffer(base_raw, np.uint8).reshape(
            req.raw_h, req.raw_w, 3)                     # BGR
        mask = np.frombuffer(mask_raw, np.uint8).reshape(
            req.raw_h, req.raw_w)                        # 单通道 α
    else:
        base = b64_to_img(req.base_b64)
        if base.ndim == 3 and base.shape[2] == 4:
            base = cv2.cvtColor(base, cv2.COLOR_BGRA2BGR)
        mask_img = b64_to_img(req.mask_b64)
        if mask_img.ndim == 3:
            mask = mask_img[:, :, 3] if mask_img.shape[2] == 4 else cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
        else:
            mask = mask_img
    if mask.shape[:2] != base.shape[:2]:
        mask = cv2.resize(mask, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_NEAREST)
    tint_bgr = None
    if req.tint_rgb and len(req.tint_rgb) == 3:
        tint_bgr = [float(req.tint_rgb[2]), float(req.tint_rgb[1]), float(req.tint_rgb[0])]  # RGB→BGR
    warp = None
    if req.warp:
        try:
            # v1.4 语义：depth 坑缘最大弯移 px / falloff 衰减指数 / radius 影响带×r_in。
            # 前端只发这三个键；strength 为 v1.3 旧键，保留兼容
            warp = {}
            for k in ("depth", "falloff", "radius", "core", "shade", "swirl", "strength"):
                if req.warp.get(k) is not None:
                    v = float(req.warp[k])
                    if math.isfinite(v):
                        warp[k] = v
            if not warp:
                warp = None
        except (TypeError, ValueError):
            warp = None
    layer = paint_defect_layer(base, mask, req.kind, req.strength, req.grain, req.seed,
                               tint_bgr=tint_bgr, warp=warp)
    # 原始 RGBA 直传：前端用 ImageData 重建（data:URL fetch + createImageBitmap
    # 在部分环境偶发永久挂起，曾导致形貌预览层整体不渲染）
    rgba = np.ascontiguousarray(np.dstack([layer[..., 2], layer[..., 1], layer[..., 0], layer[..., 3]]))
    return JSONResponse({
        "layer_b64": img_to_b64(layer),
        "layer_raw_b64": base64.b64encode(rgba.tobytes()).decode("ascii"),
        "w": int(layer.shape[1]), "h": int(layer.shape[0]),
    })


# ---------------------------------------------------------------- 放置适宜度热力图

class PlacementReq(BaseModel):
    target_b64: str
    top_k: int = 12


class InstancePreviewReq(BaseModel):
    target_b64: str            # 代理全图（imdecode 可解码）
    rgba_raw_b64: str          # 实例层原始像素 RGBA（前端 getImageData 直传，零编码风险）
    w: int
    h: int
    instance: dict             # 与 InstancePayload 同构（position 为 [x,y] 数组）


@app.post("/api/instance_preview")
def api_instance_preview(req: InstancePreviewReq):
    """单实例预览——与导出共用 render_scene（融合顺序/羽化/协调完全一致）。

    旧 /api/poisson_preview 自行拼装融合流程，与 render_scene 存在顺序差异，
    预览与实际导出会不符；此端点内联资产走同一权威路径，所见即所得。"""
    exp_len = req.w * req.h * 4
    if req.w <= 0 or req.h <= 0 or exp_len != len(base64.b64decode(req.rgba_raw_b64)):
        raise HTTPException(400, "rgba 尺寸与数据不匹配")
    target = to_bgr(b64_to_img(req.target_b64))   # 灰度/16 位统一归一
    rgba = np.frombuffer(base64.b64decode(req.rgba_raw_b64), np.uint8).reshape(
        req.h, req.w, 4)[:, :, [2, 1, 0, 3]]           # RGBA → BGRA
    inst = dict(req.instance)
    inst["asset_id"] = "inline"
    notes: list = []
    out = render_scene(target, {"inline": np.ascontiguousarray(rgba)}, [inst], notes)
    return JSONResponse({"result_b64": img_to_b64(out), "notes": notes})


class SceneItem(BaseModel):
    rgba_raw_b64: str
    w: int
    h: int
    instance: dict


class ScenePreviewReq(BaseModel):
    target_b64: str
    items: list[SceneItem] = []


@app.post("/api/scene_preview")
def api_scene_preview(req: ScenePreviewReq):
    """整场景预览：所有实例一次性交给 render_scene（与导出同一权威路径）。

    逐实例补丁预览只把该实例合成到原背景上，补丁矩形内会覆盖掉其它实例，
    多缺陷场景下"预览与导出不符"。整场景预览把全部实例一起合成，结果与
    导出（view 分辨率）逐像素一致。"""
    target = to_bgr(b64_to_img(req.target_b64))   # 灰度/16 位统一归一
    assets: dict = {}
    instances: list = []
    for i, it in enumerate(req.items):
        n = it.w * it.h * 4
        if it.w <= 0 or it.h <= 0 or n != len(base64.b64decode(it.rgba_raw_b64)):
            raise HTTPException(400, "rgba 尺寸与数据不匹配")
        rgba = np.frombuffer(base64.b64decode(it.rgba_raw_b64), np.uint8).reshape(
            it.h, it.w, 4)[:, :, [2, 1, 0, 3]]              # RGBA → BGRA
        aid = f"i{i}"
        assets[aid] = np.ascontiguousarray(rgba)
        inst = dict(it.instance)
        inst["asset_id"] = aid
        instances.append(inst)
    notes: list = []
    out = render_scene(target, assets, instances, notes)
    # 只回原始 RGBA（预览用不上 PNG 编码，省一半传输与编码开销）
    raw = np.ascontiguousarray(np.dstack([out[..., 2], out[..., 1], out[..., 0],
                                          np.full(out.shape[:2], 255, np.uint8)]))
    return JSONResponse({
        "result_raw_b64": base64.b64encode(raw.tobytes()).decode("ascii"),
        "w": int(out.shape[1]), "h": int(out.shape[0]), "notes": notes,
    })


@app.post("/api/placement_map")
def api_placement_map(req: PlacementReq):
    """放置适宜度：梯度能量低（表面平滑）处适合贴缺陷。

    参考图像合成领域的物体放置评估思想（OPA 等，见 bcmi/Awesome-Image-Composition / Libcom），
    确定性实现：Sobel 梯度能量 → 高斯平滑 → 归一化反转 → jet 热力图 + 平滑热点 top-K。
    """
    target = to_bgr(b64_to_img(req.target_b64))   # 灰度/16 位统一归一
    th, tw = target.shape[:2]
    scale = min(1.0, 256.0 / max(th, tw))
    small = cv2.resize(target, (int(tw * scale), int(th * scale)),
                       interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 6.0)
    lo, hi = float(energy.min()), float(np.percentile(energy, 99))
    suit = 1.0 - np.clip((energy - lo) / max(hi - lo, 1e-6), 0, 1)
    heat_u8 = (suit * 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    heat_b64 = img_to_b64(heat_color)

    # top-K 平滑热点：膨胀式非极大值抑制
    spots = []
    k = max(8, int(min(heat_u8.shape) * 0.08))
    work = suit.copy()
    for _ in range(max(1, min(24, int(req.top_k)))):
        _, _, _, mx = cv2.minMaxLoc(work)   # 取最大适宜度位置
        if mx is None or mx[0] < 0:
            break
        score = float(work[mx[1], mx[0]])
        if score <= 0.05:
            break
        spots.append({"x": int((mx[0] + 0.5) / scale), "y": int((mx[1] + 0.5) / scale),
                      "score": round(score, 3)})
        cv2.circle(work, mx, k, 0.0, -1)
    return JSONResponse({"heat_b64": heat_b64, "w": tw, "h": th,
                         "map_w": int(tw * scale), "map_h": int(th * scale),
                         "spots": spots})


# ---------------------------------------------------------------- 合成请求模型

class AssetPayload(BaseModel):
    rgba_b64: str
    mask_b64: str | None = None


class InstancePayload(BaseModel):
    asset_id: str
    position: list[float] | dict = [0, 0]      # 兼容 [x,y] 与 {x,y}
    affine: dict = Field(default_factory=dict)
    perspective_h: list | None = None
    mesh: dict | None = None
    appearance: dict = Field(default_factory=dict)
    blend: str = "poisson"
    blend_flag: str = "normal"
    feather_radius: float = 0.0
    edge_blur: float = 0.0                     # 边缘模糊 px（v1.4）
    opacity: float = 1.0
    noise_seed: int = 0
    harmonize: str = "off"                     # 光照协调: off | ring
    harmonize_strength: float = 0.8
    harmonize_ring: int = 10
    rel_position: list[float] | None = None    # 批量用：位置占目标图宽高比例
    scale_anchor: float | None = None          # 批量用：缩放锚定的源短边像素数


class CompositeReq(BaseModel):
    target_b64: str
    assets: dict[str, AssetPayload]
    instances: list[InstancePayload]
    format: str = "png"
    quality: int = 95
    filename: str = "composite"


@app.post("/api/composite")
def api_composite(req: CompositeReq):
    target = to_bgr(b64_to_img(req.target_b64))   # 灰度/16 位统一归一
    assets = {aid: to_bgra(b64_to_img(a.rgba_b64)) for aid, a in req.assets.items()}
    notes: list = []
    out = render_scene(target, assets, [i.model_dump() for i in req.instances], notes)
    data, ext, media = encode_image(out, req.format, req.quality)
    name = (req.filename or "composite") + ext
    safe_name = name.replace("\\", "_").replace("/", "_").replace('"', "'")
    ascii_fallback = safe_name.encode("ascii", "ignore").decode("ascii").strip() \
        or f"composite{ext}"
    from urllib.parse import quote

    disposition = (f'attachment; filename="{ascii_fallback}"; '
                   f"filename*=UTF-8''{quote(safe_name, safe='')}")
    return Response(data, media_type=media,
                    headers={"Content-Disposition": disposition,
                             "X-Composite-Notes": json.dumps(
                                 notes, ensure_ascii=True)})


# ---------------------------------------------------------------- 目录白名单
# 批量作业的 background.dir / output_dir 是服务器侧的目录读写入口，只放行
# platform_data（默认根）与显式登记的授权目录；越界请求一律 400。
# 授权登记持久化于 platform_data/defectgen/allowed_dirs.json（界面在用户
# 确认后调用 POST /api/allow_dir 登记）。

_REG_OVERRIDE: str | None = None   # 测试重定向注册表路径（生产恒为 None）


class AllowDirReq(BaseModel):
    dir: str
    confirm: bool = False   # 显式二次确认（UI 确认弹窗产生）


def _platform_data_dir() -> Path:
    from ...app_paths import app_root

    return app_root() / "platform_data"


def _registry_path() -> Path:
    if _REG_OVERRIDE:
        return Path(_REG_OVERRIDE)
    return _platform_data_dir() / "defectgen" / "allowed_dirs.json"


def _load_allowed_extras() -> list[Path]:
    try:
        data = json.loads(_registry_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out: list[Path] = []
    if isinstance(data, list):
        for d in data:
            try:
                p = Path(str(d)).resolve()
            except OSError:
                continue
            if p.is_dir() and p not in out:
                out.append(p)
    return out


def _save_allowed_extras(extras: list[Path]) -> None:
    from ...engine.io_utils import save_json

    p = _registry_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    save_json(p, [str(r) for r in extras])


def _allowed_roots() -> list[Path]:
    roots = [_platform_data_dir().resolve()]
    roots.extend(r for r in _load_allowed_extras() if r not in roots)
    return roots


def _is_under(child: Path, root: Path) -> bool:
    try:
        child.relative_to(root)
        return True
    except ValueError:
        return False


def _resolve_user_dir(d: str) -> Path:
    """相对路径按 platform_data 解析（界面默认落点语义不变）。"""
    p = Path(d)
    return p if p.is_absolute() else _platform_data_dir() / p


def _dir_in_whitelist(rp: Path) -> bool:
    return any(_is_under(rp, r) for r in _allowed_roots())


def _ensure_dir_allowed(d: str) -> Path:
    """背景目录：必须存在且在白名单内（白名单前置于存在性检查，
    未授权方无法借响应差异探测目录是否存在）。

    信任边界：缺陷合成后端仅由 Qt 壳以 127.0.0.1 回环拉起，路径来自本机
    界面；解析后的路径必须先过 `_dir_in_whitelist`，白名单外一律 400——
    CodeQL 的 path-injection 告警按此白名单语义评审。"""
    rp = _resolve_user_dir(d).resolve()
    if not _dir_in_whitelist(rp):
        raise HTTPException(
            400, f"目录不在授权白名单内（platform_data 或已登记的授权目录）: {d}；"
                 "请先通过 POST /api/allow_dir 登记后再发起批量作业")
    if not rp.is_dir():
        raise HTTPException(400, f"目录不存在: {d}")
    return rp


def _ensure_out_dir_allowed(d: str) -> Path:
    """输出目录：允许尚不存在（作业期创建），但必须在白名单内。

    信任边界同 `_ensure_dir_allowed`：回环限定 + 白名单前置。"""
    rp = _resolve_user_dir(d).resolve()
    if not _dir_in_whitelist(rp):
        raise HTTPException(
            400, f"输出目录不在授权白名单内（platform_data 或已登记的授权目录）: {d}；"
                 "请先通过 POST /api/allow_dir 登记后再发起批量作业")
    return rp


@app.get("/api/allowed_dirs")
async def api_allowed_dirs():
    return {"platform_data": str(_platform_data_dir().resolve()),
            "allowed": [str(r) for r in _allowed_roots()]}


@app.post("/api/allow_dir")
async def api_allow_dir(req: AllowDirReq):
    # 目录登记要求显式确认（confirm=true，由界面确认弹窗产生）：
    # 该标志是界面层的二次确认护栏，不是安全边界——持有会话令牌的调用方
    # 可自行传 confirm=true 扩展授权目录（服务仅监听回环，会话令牌仍是主闸门；
    # 登记后读写仍受图片后缀与 _synth 命名限制）。信任边界：本接口是唯一
    # 登记入口；路径先 resolve 再做 is_dir 探测属登记语义，随后写入注册表。
    if not req.confirm:
        raise HTTPException(
            403, "目录登记需要用户在界面上显式确认（confirm=true）。"
                 "直接调用此接口无法登记授权目录——请通过缺陷合成页面的"
                 "「登记授权目录」弹窗操作")
    rp = _resolve_user_dir(req.dir).resolve()
    if not rp.is_dir():
        raise HTTPException(400, f"目录不存在: {req.dir}")
    if not _dir_in_whitelist(rp):
        extras = _load_allowed_extras()
        if rp not in extras:
            extras.append(rp)
            _save_allowed_extras(extras)
    return {"ok": True, "allowed": [str(r) for r in _allowed_roots()]}


# ---------------------------------------------------------------- 批量作业

class BatchReq(BaseModel):
    assets: dict[str, AssetPayload]
    instances: list[InstancePayload]
    background: dict                      # {mode:'dir', dir} | {mode:'files', files:[{name,b64}]}
    output_dir: str
    format: str = "png"
    quality: int = 95
    jitter: dict | None = None            # {pos_pct, rot_deg, brightness}
    seed: int = 42


def _purge_jobs_locked() -> None:
    """作业表治理：TTL 清理已完成作业 + 表容量兜底（调用方须持 _JOBS_LOCK）。"""
    now = time.time()
    stale = [k for k, v in _JOBS.items()
             if v.get("done") and now - v.get("t0", now) > JOB_TTL_S]
    for k in stale:
        _JOBS.pop(k, None)
    while len(_JOBS) >= JOB_TABLE_CAP:
        done_keys = [k for k, v in _JOBS.items() if v.get("done")]
        if not done_keys:
            break
        oldest = min(done_keys, key=lambda k: _JOBS[k].get("t0", 0))
        _JOBS.pop(oldest, None)


def _sanitize_upload_name(name) -> str:
    """files 模式上传文件名净化：剥掉路径成分（防穿越写盘），缺名给默认值。"""
    s = os.path.basename(str(name or "").replace("\\", "/")).strip()
    if not s or s in (".", ".."):
        s = "bg.png"
    return s


def _run_batch(job_id: str, req: BatchReq):
    job = _JOBS[job_id]
    try:
        assets = {aid: to_bgra(b64_to_img(a.rgba_b64)) for aid, a in req.assets.items()}
        if req.background.get("mode") == "dir":
            d = req.background["dir"]
            dpath = Path(d)
            paths = sorted(
                str(p) for p in dpath.iterdir()
                if p.is_file() and p.name.lower().endswith(IMG_EXTS))
            if not paths:
                job["error"] = f"背景目录中未找到图像文件: {d}"
                job["done"] = True
                return

            def load(idx, _paths=paths):
                p = _paths[idx]
                image_limits.check_file(p, max_pixels=_DEFECT_MAX_PIXELS)
                return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR), os.path.basename(p)
        else:
            # 惰性解码——此前全部前置 b64_to_img（500 张 4K 解码态
            # 12GB+ 常驻）；逐张解码，处理完即释放，峰值仅单图
            items = [(f.get("b64") or "", _sanitize_upload_name(f.get("name")))
                     for f in req.background.get("files", [])]
            paths = [b for _b64, b in items]

            def load(idx, _items=items):
                img = b64_to_img(_items[idx][0])
                return img, _items[idx][1]
        os.makedirs(req.output_dir, exist_ok=True)
        job["total"] = len(paths)
        base_instances = [i.model_dump() for i in req.instances]
        ok = fail = skip = 0
        for i, path in enumerate(paths):
            if job["cancel"]:
                job["cancelled"] = True
                break
            t0 = time.time()
            name = os.path.basename(path)
            try:
                img, bname = load(i)
                if img is None:
                    raise ValueError("解码失败")
                px = int(img.shape[0]) * int(img.shape[1])
                if px > _DEFECT_MAX_PIXELS:
                    raise ValueError(
                        f"图像像素 {px} 超单图上限 {_DEFECT_MAX_PIXELS}")
                if img.ndim == 3 and img.shape[2] == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                insts = jitter_instances(
                    materialize_instances(base_instances, img.shape[1], img.shape[0]),
                    img.shape[1], img.shape[0], req.jitter, i, req.seed)
                if not insts:
                    skip += 1
                    job["results"].append({"name": bname, "status": "skipped",
                                           "note": "无实例", "ms": 0})
                    job["done_count"] = i + 1
                    continue
                notes: list = []
                out = render_scene(img, assets, insts, notes)
                stem = os.path.splitext(bname)[0] or "bg"   # bname 已净化无路径成分
                data, ext, _ = encode_image(out, req.format, req.quality)
                out_path = os.path.join(req.output_dir, stem + "_synth" + ext)
                with open(out_path, "wb") as f:
                    f.write(data)
                ok += 1
                job["results"].append({"name": bname, "status": "ok",
                                       "note": "；".join(notes) if notes else "",
                                       "ms": int((time.time() - t0) * 1000)})
            except Exception as e:
                log.warning("单图生成失败（计入 fail）: %s", e, exc_info=True)
                fail += 1
                job["results"].append({"name": name, "status": "failed",
                                       "note": type(e).__name__,
                                       "ms": int((time.time() - t0) * 1000)})
            job["done_count"] = i + 1
        job["summary"] = {"ok": ok, "failed": fail, "skipped": skip,
                          "total_ms": int((time.time() - job["t0"]) * 1000)}
    except Exception as e:
        log.warning("批次执行失败（细节与堆栈见日志）: %s", e, exc_info=True)
        job["error"] = type(e).__name__
    finally:
        job["done"] = True


@app.post("/api/batch/start")
async def api_batch_start(req: BatchReq):
    bg = req.background or {}
    if bg.get("mode") == "dir":
        # 目录白名单校验（越界 400）；相对路径归一化为 platform_data 绝对路径
        bg["dir"] = str(_ensure_dir_allowed(str(bg.get("dir", ""))))
    elif bg.get("mode") != "files" or not bg.get("files"):
        raise HTTPException(400, "background 需为 {mode:'dir',dir} 或 {mode:'files',files:[...]}")
    else:
        # 上传护栏（对齐推理服务口径的可配置上限；更大图集走目录模式）
        files = bg.get("files") or []
        if len(files) > _DEFECT_MAX_FILES:
            raise HTTPException(400,
                                f"单批文件数 {len(files)} 超上限 {_DEFECT_MAX_FILES}"
                                "——请分批或改用目录模式")
        total_mb = sum(len(f.get("b64") or "") for f in files) / 1048576.0
        if total_mb > _DEFECT_MAX_TOTAL_MB:
            raise HTTPException(400,
                                f"上传总量 {total_mb:.0f} MB 超上限 "
                                f"{_DEFECT_MAX_TOTAL_MB} MB——请分批或改用目录模式")
    req.output_dir = str(_ensure_out_dir_allowed(req.output_dir))
    jid = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        _purge_jobs_locked()
        if sum(1 for v in _JOBS.values() if not v.get("done")) >= MAX_RUNNING_JOBS:
            raise HTTPException(429, f"并发批量作业已达上限 {MAX_RUNNING_JOBS}，"
                                "请等待完成或取消现有作业")
        _JOBS[jid] = {"total": 0, "done_count": 0, "results": [], "done": False,
                      "cancel": False, "cancelled": False, "error": None,
                      "summary": None, "t0": time.time()}
    th = threading.Thread(target=_run_batch, args=(jid, req), daemon=True)
    th.start()
    return {"job_id": jid}


@app.get("/api/batch/status/{jid}")
async def api_batch_status(jid: str):
    job = _JOBS.get(jid)
    if job is None:
        raise HTTPException(404, "作业不存在")
    return job


@app.post("/api/batch/cancel/{jid}")
async def api_batch_cancel(jid: str):
    job = _JOBS.get(jid)
    if job is None:
        raise HTTPException(404, "作业不存在")
    job["cancel"] = True
    return {"ok": True}


@app.get("/api/health")
async def health():
    return {"ok": True}


@app.get("/api/session")
async def api_session():
    """会话握手：令牌校验通过即 200（前端启动期确认数据通道就绪）。"""
    return {"ok": True, "token_required": bool(_SESSION_TOKEN)}


# ---------------------------------------------------------------- 静态前端（必须最后挂载，避免遮蔽 /api 路由）

if os.path.isdir(os.path.join(ROOT, "testdata")):
    app.mount("/testdata", StaticFiles(directory=os.path.join(ROOT, "testdata")), name="testdata")
app.mount("/", StaticFiles(directory=os.path.join(ROOT, "web"), html=True), name="web")


def create_app() -> FastAPI:
    """应用工厂：供 Qt 壳窗口在子线程 uvicorn 中托管；路由/挂载在 import 期
    构建，工厂返回同一实例，端口由调用方以 port=0 动态分配。"""
    return app

