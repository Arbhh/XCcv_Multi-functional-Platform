"""服务硬化契约：metrics 只读凭据 / health 分级 / WS 限帧限速 /
跨机脱敏 / config ACL / defectgen 会话令牌 / C# Demo Key 不走命令行。

全部离线 CPU（假模型直插 manager 池），不依赖真实权重与 GPU。
"""

import os
import threading
import time
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient

from xccv.service.api import deps
from xccv.service.config import ServiceConfig, tighten_file_acl
from xccv.service.core.model_manager import ModelEntry
from xccv.service.main import create_app
from xccv.service.security import sanitize_error

_KEY = "harden-key"
_MKEY = "metrics-readonly-key"
_LOOPBACK = {"127.0.0.1", "localhost", "::1", "testclient"}


class _FakeModel:
    task = "detection"

    def predict(self, image, conf=0.25, iou=0.45):
        from xccv.engine.models.base import Prediction

        h, w = image.shape[:2]
        return Prediction(labels=[1], scores=[0.9],
                          boxes=[[w * 0.25, h * 0.25, w * 0.5, h * 0.5]],
                          masks=None)


def _cfg(**kw) -> ServiceConfig:
    kw.setdefault("api_key", _KEY)
    kw.setdefault("metrics_key", _MKEY)
    return ServiceConfig(**kw)


def _register(app, model_id="t-1") -> None:
    app.state.manager._entries[model_id] = ModelEntry(
        model_id=model_id, alias="t", path="fake.pt", model=_FakeModel(),
        task="detection", classes=["a"], device="cpu", loaded_at=time.time())


def _png_bytes(w=32, h=32) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".png", np.zeros((h, w, 3), np.uint8))
    assert ok
    return buf.tobytes()


class MetricsEndpointTest(unittest.TestCase):
    """/metrics：只读凭据保护 + Prometheus 文本契约。"""

    def setUp(self):
        self.app = create_app(_cfg())
        _register(self.app)
        self.c = TestClient(self.app)

    def test_auth(self):
        r = self.c.get("/metrics")
        self.assertEqual(r.status_code, 401)
        r = self.c.get("/metrics", headers={"X-XCcv-Key": "wrong"})
        self.assertEqual(r.status_code, 401)
        self.assertEqual(self.c.get(
            "/metrics", headers={"X-XCcv-Key": _MKEY}).status_code, 200)
        # 主 Key 亦可读（运维便利），但只读 Key 不能反过来调业务端点
        self.assertEqual(self.c.get(
            "/metrics", headers={"X-XCcv-Key": _KEY}).status_code, 200)
        r = self.c.get("/v1/models/status", headers={"X-XCcv-Key": _MKEY})
        self.assertEqual(r.status_code, 401)

    def test_bearer_authorization(self):
        """Prometheus/Grafana 生态默认的 Authorization: Bearer 通道。"""
        r = self.c.get("/metrics",
                       headers={"Authorization": f"Bearer {_MKEY}"})
        self.assertEqual(r.status_code, 200)
        r = self.c.get("/metrics", headers={"Authorization": "Bearer wrong"})
        self.assertEqual(r.status_code, 401)

    def test_prometheus_text_shape(self):
        self.c.get("/v1/health")
        body = self.c.get("/metrics", headers={"X-XCcv-Key": _MKEY}).text
        self.assertIn("# TYPE xccv_requests_total counter", body)
        self.assertIn('xccv_requests_total{endpoint="/v1/health"', body)
        self.assertIn("# TYPE xccv_models_loaded gauge", body)
        self.assertIn("xccv_models_loaded 1", body)
        self.assertIn("uptime_seconds", body)

    def test_infer_histogram_recorded(self):
        r = self.c.post("/v1/infer/image", headers={"X-XCcv-Key": _KEY},
                        files={"image": ("a.png", _png_bytes(), "image/png")},
                        data={"model_id": "t-1"})
        self.assertEqual(r.status_code, 200)
        body = self.c.get("/metrics", headers={"X-XCcv-Key": _MKEY}).text
        self.assertIn("# TYPE xccv_infer_seconds histogram", body)
        self.assertIn('xccv_infer_seconds_count{endpoint="image"} 1', body)
        self.assertIn("# TYPE xccv_model_load_seconds histogram", body)

    def test_reject_counter(self):
        self.app.state.gate = threading.BoundedSemaphore(1)
        self.app.state.queue_wait_s = 0
        self.app.state.gate.acquire()   # 占满单槽闸门（模拟推理执行中）
        try:
            r = self.c.post("/v1/infer/image", headers={"X-XCcv-Key": _KEY},
                            files={"image": ("a.png", _png_bytes(), "image/png")},
                            data={"model_id": "t-1"})
            self.assertEqual(r.status_code, 429)
            self.assertEqual(r.headers.get("retry-after"), "1")
        finally:
            self.app.state.gate.release()
        body = self.c.get("/metrics", headers={"X-XCcv-Key": _MKEY}).text
        self.assertIn('xccv_rejected_total{reason="queue_full"}', body)


class GpuAdmissionTimeoutTest(unittest.TestCase):
    """GPU 准入与请求准入分离：模型/流程串行锁有界等待，超时 429 语义。"""

    def test_model_lock_timeout_raises_busy(self):
        from xccv.service.core.model_manager import ModelBusy, ModelManager

        mgr = ModelManager(lock_wait_s=0)
        entry = ModelEntry(
            model_id="m-timeout", alias="t", path="fake.pt",
            model=_FakeModel(), task="detection", classes=["a"],
            device="cpu", loaded_at=time.time())
        mgr._entries[entry.model_id] = entry
        entry.lock.acquire()
        try:
            with self.assertRaises(ModelBusy):
                mgr.infer(entry.model_id, np.zeros((8, 8, 3), np.uint8),
                          0.25, 0.2)
        finally:
            entry.lock.release()

    def test_flow_lock_timeout_raises_busy(self):
        from xccv.service.core.flow_manager import FlowBusy, FlowEntry, FlowManager

        mgr = FlowManager(lock_wait_s=0)
        entry = FlowEntry(flow_id="f-timeout", alias="t", path="f.json",
                          flow={"nodes": [], "links": []}, session=None,
                          loaded_at=time.time())
        mgr._entries[entry.flow_id] = entry
        entry.lock.acquire()
        try:
            with self.assertRaises(FlowBusy):
                mgr.run(entry.flow_id, Path("x.png"), "x.png")
        finally:
            entry.lock.release()


class HealthTierTest(unittest.TestCase):
    """/v1/health 详情分级：回环全量 / 跨机剥离 / 可选整体上锁。"""

    def _client(self, cfg):
        app = create_app(cfg)
        _register(app)
        return TestClient(app)

    def test_auto_strips_for_remote(self):
        h = self._client(_cfg()).get("/v1/health").json()
        self.assertEqual(h["detail"], "minimal")
        self.assertNotIn("gpu", h)
        self.assertNotIn("device", h)
        # 探活兼容：存活信号与版本恒在
        self.assertEqual(h["status"], "ok")
        self.assertEqual(h["api_version"], 1)
        self.assertTrue(h["version"])

    def test_auto_full_for_loopback(self):
        app = create_app(_cfg())
        _register(app)
        c = TestClient(app)
        with mock.patch.object(deps, "_LOOPBACK_HOSTS", _LOOPBACK):
            h = c.get("/v1/health").json()
        self.assertEqual(h["detail"], "full")
        self.assertIn("device", h)
        self.assertIn("loaded_models", h)

    def test_forced_modes(self):
        h = self._client(_cfg(health_detail="full")).get("/v1/health").json()
        self.assertEqual(h["detail"], "full")
        self.assertIn("gpu", h)
        app = create_app(_cfg(health_detail="minimal"))
        c = TestClient(app)
        with mock.patch.object(deps, "_LOOPBACK_HOSTS", _LOOPBACK):
            h = c.get("/v1/health").json()
        self.assertEqual(h["detail"], "minimal")
        self.assertNotIn("gpu", h)

    def test_require_key_mode(self):
        app = create_app(_cfg(health_require_key=True))
        c = TestClient(app)
        self.assertEqual(c.get("/v1/health").status_code, 401)
        self.assertEqual(c.get(
            "/v1/health", headers={"X-XCcv-Key": _MKEY}).status_code, 200)
        self.assertEqual(c.get(
            "/v1/health", headers={"X-XCcv-Key": _KEY}).status_code, 200)

    def test_config_defaults(self):
        d = asdict(ServiceConfig())
        for k in ("metrics_key", "health_detail", "health_require_key",
                  "ws_max_frame_mb", "ws_rate_limit"):
            self.assertIn(k, d)
        self.assertEqual(d["health_detail"], "auto")
        self.assertFalse(d["health_require_key"])


class SanitizeErrorTest(unittest.TestCase):
    """跨机脱敏：绝对路径不外泄，回环原文保留。"""

    def test_masks_paths(self):
        self.assertNotIn("E:", sanitize_error(
            "路径不在白名单内：E:\\secret\\dir（允许目录：D:\\models）"))
        self.assertNotIn("C:", sanitize_error("open failed: C:/fox/a.pt"))
        self.assertNotIn("\\\\server", sanitize_error("unc \\\\server\\share\\m.pt"))
        self.assertNotIn("/home", sanitize_error("missing /home/user/weights.pt"))
        self.assertNotIn("/usr", sanitize_error("missing /usr/local/lib/x.pt"))
        self.assertNotIn("Program Files", sanitize_error(
            "无法读取 C:\\Program Files\\XCcv\\weights\\best.pt"))
        self.assertIn("<path>", sanitize_error("加载失败: D:\\x\\y.pt 不存在"))

    def test_keeps_plain_text(self):
        self.assertEqual(sanitize_error("模型未加载或已卸载: t-1"),
                         "模型未加载或已卸载: t-1")

    def test_unhandled_sanitized_for_remote(self):
        app = create_app(_cfg(model_dirs=[r"D:\models"], allow_any_path=False))
        c = TestClient(app)
        r = c.post("/v1/models/load", headers={"X-XCcv-Key": _KEY},
                   json={"path": r"E:\其他目录\ghost.pt"})
        self.assertEqual(r.status_code, 403)
        self.assertNotIn(":", r.json()["message"].replace("<path>", ""))
        # 白名单目录本身也不下发
        self.assertNotIn("D:\\models", r.json()["message"])


class WsHardeningTest(unittest.TestCase):
    """WS 通道：帧体积/帧率超限按语义码断连；gate 释放不抛裸异常。"""

    def _connect(self, cfg, **limits):
        app = create_app(_cfg(**limits))
        _register(app)
        return TestClient(app)

    def test_oversize_frame_closed_1009(self):
        c = self._connect(_cfg, ws_max_frame_mb=0.001)
        with c.websocket_connect("/v1/ws/infer") as ws:
            ws.send_text(f'{{"api_key": "{_KEY}", "model_id": "t-1"}}')
            self.assertTrue(ws.receive_json().get("ok"))
            ws.send_bytes(b"x" * 4096)
            denial = ws.receive_json()
            self.assertEqual(denial.get("code"), 1009)
            with self.assertRaises(Exception) as ctx:
                while True:
                    ws.receive_json()
            self.assertEqual(getattr(ctx.exception, "code", None), 1009)

    def test_rate_limit_closed_1013(self):
        c = self._connect(_cfg, ws_rate_limit=2)
        with c.websocket_connect("/v1/ws/infer") as ws:
            ws.send_text(f'{{"api_key": "{_KEY}", "model_id": "t-1"}}')
            self.assertTrue(ws.receive_json().get("ok"))
            for _ in range(2):   # 前两帧走正常路径（假图失败也计数入窗）
                ws.send_bytes(b"not-an-image")
                self.assertIsNone(ws.receive_json().get("code"))
            ws.send_bytes(b"third")
            denial = ws.receive_json()
            self.assertEqual(denial.get("code"), 1013)
            with self.assertRaises(Exception) as ctx:
                while True:
                    ws.receive_json()
            self.assertEqual(getattr(ctx.exception, "code", None), 1013)

    def test_unlimited_when_zero(self):
        c = self._connect(_cfg, ws_rate_limit=0, ws_max_frame_mb=0)
        with c.websocket_connect("/v1/ws/infer") as ws:
            ws.send_text(f'{{"api_key": "{_KEY}", "model_id": "t-1"}}')
            self.assertTrue(ws.receive_json().get("ok"))
            # 无上限：不因体积断连（解码失败仅回错误帧）
            ws.send_bytes(b"x" * 8192)
            self.assertIsNotNone(ws.receive_json())

    def test_non_dict_header_closed_1008(self):
        c = self._connect(_cfg)
        with c.websocket_connect("/v1/ws/infer") as ws:
            ws.send_text("[]")
            with self.assertRaises(Exception) as ctx:
                ws.receive_json()
            self.assertEqual(getattr(ctx.exception, "code", None), 1008)

    def test_evil_origin_rejected(self):
        c = self._connect(_cfg)
        with self.assertRaises(Exception) as ctx, c.websocket_connect(
                "/v1/ws/infer",
                headers={"origin": "http://evil.example"}) as ws:
            ws.receive_json()
        self.assertEqual(getattr(ctx.exception, "code", None), 1008)

    def test_connection_limit_closed_1013(self):
        from xccv.service.api import routes_ws

        c = self._connect(_cfg)
        c.app.state.ws_active = routes_ws._MAX_WS_CONNECTIONS
        with c.websocket_connect("/v1/ws/infer") as ws:
            denial = ws.receive_json()
            self.assertEqual(denial.get("code"), 1013)


class ConfigAclTest(unittest.TestCase):
    """密钥落盘文件权限收紧：Windows 走 icacls，POSIX 降级 chmod 0600。"""

    def test_atomic_write_no_leftover_tmp(self):
        import tempfile

        from xccv.service import config as cfg_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with mock.patch.object(cfg_mod, "SERVICE_DATA_DIR", root), \
                    mock.patch.object(cfg_mod, "CONFIG_PATH", root / "config.json"):
                cfg_mod.save_config(_cfg())
            self.assertTrue((root / "config.json").is_file())
            self.assertEqual(list(root.glob("*.tmp")), [])

    def test_tighten_best_effort(self):
        import stat
        import tempfile

        p = Path(tempfile.gettempdir()) / "xccv_acl_probe.json"
        p.write_text('{"k": "v"}', encoding="utf-8")
        try:
            ok = tighten_file_acl(p)
            if os.name == "nt":
                self.assertTrue(ok)
                self.assertEqual(p.read_text(encoding="utf-8"), '{"k": "v"}')
            elif os.name == "posix":
                self.assertTrue(ok)
                self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)
            else:
                self.assertFalse(ok)
        finally:
            p.unlink(missing_ok=True)


class DefectgenTokenTest(unittest.TestCase):
    """缺陷生成工作台会话令牌：默认开启，握手确认，/api/health 恒开放。"""

    @classmethod
    def setUpClass(cls):
        import xccv.defectgen.backend.app as dg

        cls.dg = dg
        cls.c = TestClient(dg.app)

    def test_token_enforced_and_handshake(self):
        self.dg.set_session_token("sess-tok")
        try:
            r = self.c.get("/api/sam_status")
            self.assertEqual(r.status_code, 401)
            r = self.c.get("/api/sam_status",
                           headers={"X-XCcv-Session": "wrong"})
            self.assertEqual(r.status_code, 401)
            r = self.c.get("/api/sam_status",
                           headers={"X-XCcv-Session": "sess-tok"})
            self.assertEqual(r.status_code, 200)
            # 探活恒开放；握手端点带令牌返回 200
            self.assertEqual(self.c.get("/api/health").status_code, 200)
            r = self.c.get("/api/session",
                           headers={"X-XCcv-Session": "sess-tok"})
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json()["token_required"])
        finally:
            self.dg.set_session_token(None)

    def test_token_disabled_open(self):
        self.dg.set_session_token(None)
        r = self.c.get("/api/sam_status")
        self.assertEqual(r.status_code, 200)
        self.assertFalse(self.c.get("/api/session").json()["token_required"])

    def test_raw_reshape_validated_and_header_encoding_safe(self):
        import base64

        self.dg.set_session_token("sess-tok")
        try:
            headers = {"X-XCcv-Session": "sess-tok"}
            r = self.c.post("/api/paint_defect", headers=headers, json={
                "base_raw_b64": base64.b64encode(b"abc").decode(),
                "mask_raw_b64": base64.b64encode(b"d").decode(),
                "raw_w": 4, "raw_h": 4})
            self.assertEqual(r.status_code, 400)
            r = self.c.post("/api/composite", headers=headers, json={
                "target_b64": base64.b64encode(_png_bytes()).decode(),
                "assets": {}, "instances": [],
                "format": "png", "filename": "缺陷图"})
            self.assertEqual(r.status_code, 200)
            cd = r.headers.get("content-disposition", "")
            self.assertIn("filename*=UTF-8''", cd)
            r.headers.get("x-composite-notes", "").encode("latin-1")
        finally:
            self.dg.set_session_token(None)


class BindSecurityTest(unittest.TestCase):
    """非回环绑定二次收口：CLI --host 覆盖在 __post_init__ 之后，
    最终绑定地址必须重新判定 allow_any_path。"""

    def test_loopback_keeps_semantics(self):
        from xccv.service.main import enforce_bind_security

        cfg = _cfg(allow_any_path=True)
        enforce_bind_security(cfg, "127.0.0.1")
        self.assertTrue(cfg.allow_any_path)

    def test_non_loopback_forces_whitelist(self):
        from xccv.service.main import enforce_bind_security

        cfg = _cfg(allow_any_path=True, model_dirs=[])
        enforce_bind_security(cfg, "0.0.0.0")
        self.assertFalse(cfg.allow_any_path)
        # 显式白名单语义不受影响
        cfg2 = _cfg(allow_any_path=True, model_dirs=["D:\\pub"])
        enforce_bind_security(cfg2, "0.0.0.0")
        self.assertFalse(cfg2.allow_any_path)

    def test_main_calls_guard(self):
        """main() 启动即按绑定地址二次收口（行为锁：uvicorn 前生效）。"""
        import json as _json
        import tempfile
        from types import SimpleNamespace

        import xccv.service.config as svc_config
        from xccv.service import main as svc_main

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.json"
            cfg_path.write_text(_json.dumps({
                "host": "127.0.0.1", "port": 8601, "api_key": "k",
                "metrics_key": "m", "model_dirs": [], "allow_any_path": True,
                "access_log": False, "log_level": "info",
            }), encoding="utf-8")
            real_guard = svc_main.enforce_bind_security
            calls = []

            def guard_spy(cfg, host):
                calls.append((cfg, host))
                real_guard(cfg, host)

            class _StubServer:
                def __init__(self, config):
                    self.config = config

                def run(self):
                    raise RuntimeError("stop")

            with mock.patch.object(svc_config, "CONFIG_PATH", cfg_path), \
                    mock.patch.object(svc_main, "create_app",
                                      lambda cfg: SimpleNamespace(
                                          state=SimpleNamespace())), \
                    mock.patch.object(svc_main, "enforce_bind_security",
                                      guard_spy), \
                    mock.patch("uvicorn.Server", _StubServer), self.assertRaises(RuntimeError):
                svc_main.main(["--host", "0.0.0.0", "--port", "8601"])
        self.assertEqual(calls[-1][1], "0.0.0.0")
        self.assertFalse(calls[-1][0].allow_any_path)


class DemoKeyDispatchTest(unittest.TestCase):
    """Demo 密钥只走环境变量/stdin；命令行不透传由 tools/policy_lint.py
    全仓守卫（XCcvDemo.cs + 桥侧启动器）。"""

    def test_launch_env_helper(self):
        src = (Path(__file__).resolve().parents[1] / "xccv" / "bridge" / "handlers"
               / "deploy.py").read_text(encoding="utf-8")
        self.assertIn('env["XCCV_API_KEY"]', src)
        self.assertNotIn('"--key"', src)


class MetricsSeriesCapTest(unittest.TestCase):
    """指标序列护栏：单指标标签组合超上限并入 overflow 桶，内存有界。"""

    def test_inc_series_capped(self):
        from xccv.service.core.metrics import Registry

        r = Registry()
        for i in range(600):
            r.inc("requests_total", (("endpoint", f"/p{i}"), ("method", "GET")))
        with r._lock:
            row = r._counters["xccv_requests_total"]
        self.assertLessEqual(len(row), Registry._MAX_SERIES + 1)
        self.assertIn((("series", "overflow"),), row)
        self.assertEqual(row[(("series", "overflow"),)],
                         600 - Registry._MAX_SERIES)

    def test_observe_series_capped(self):
        from xccv.service.core.metrics import Registry

        r = Registry()
        for i in range(600):
            r.observe("infer_seconds", (("endpoint", f"/p{i}"),), 0.1)
        with r._lock:
            cells = r._histos["xccv_infer_seconds"][1]
        self.assertLessEqual(len(cells), Registry._MAX_SERIES + 1)
        self.assertIn((("series", "overflow"),), cells)


class UnmatchedRouteMetricTest(unittest.TestCase):
    """未匹配路由的指标标签归一：原始路径不得进 endpoint 标签（旧缺陷：
    未鉴权请求逐路径撑爆指标基数）。"""

    def test_unmatched_normalized(self):
        app = create_app(_cfg())
        c = TestClient(app)
        c.get("/v1/health")
        c.get("/no/such/route-xyz")
        body = c.get("/metrics", headers={"X-XCcv-Key": _MKEY}).text
        self.assertNotIn("/no/such/route-xyz", body)
        self.assertIn('endpoint="unmatched"', body)


class FlowUploadOutputPathRejectTest(unittest.TestCase):
    """上传流程携带 out_dir/save_dir 一律 403（封堵服务端任意路径写文件的
    远程注入面）；本地流程文件（运维自置）不受此限。"""

    def setUp(self):
        self.c = TestClient(create_app(_cfg()))

    def _post(self, flow: dict):
        import json as _json

        return self.c.post(
            "/v1/flow/run", headers={"X-XCcv-Key": _KEY},
            files={"flow": ("f.json", _json.dumps(flow).encode("utf-8"),
                            "application/json")})

    def test_out_dir_rejected_with_403(self):
        flow = {"version": 2, "nodes": [
            {"type": "xccv2/result_output", "id": 2, "properties": {"out_dir": "D:/tmp"}},
        ], "links": []}
        r = self._post(flow)
        self.assertEqual(r.status_code, 403)
        self.assertIn("out_dir", r.json()["message"])

    def test_save_dir_rejected_with_403(self):
        flow = {"version": 2, "nodes": [
            {"type": "xccv2/crop_save", "id": 3, "properties": {"save_dir": "D:/tmp"}},
        ], "links": []}
        r = self._post(flow)
        self.assertEqual(r.status_code, 403)
        self.assertIn("save_dir", r.json()["message"])

    def test_csv_out_path_and_read_path_rejected(self):
        flow = {"version": 2, "nodes": [
            {"type": "xccv2/csv_sink", "id": 4,
             "properties": {"out_path": "C:/tmp/x.csv"}},
        ], "links": []}
        r = self._post(flow)
        self.assertEqual(r.status_code, 403)
        self.assertIn("out_path", r.json()["message"])
        flow2 = {"version": 2, "nodes": [
            {"type": "xccv2/flat_field_corr", "id": 5,
             "properties": {"flat_path": "C:/secret/a.png"}},
        ], "links": []}
        r2 = self._post(flow2)
        self.assertEqual(r2.status_code, 403)
        self.assertIn("flat_path", r2.json()["message"])

    def test_image_loader_path_allowed_for_upload(self):
        """image_loader.path 由本次请求图片覆盖，不属于本地路径注入面。"""
        flow = {"version": 2, "nodes": [
            {"type": "xccv2/image_loader", "id": 1,
             "properties": {"path": "C:/whatever.png"}},
        ], "links": []}
        from xccv.service.api.routes_flow import _reject_remote_output_paths

        _reject_remote_output_paths(flow)


if __name__ == "__main__":
    unittest.main()
