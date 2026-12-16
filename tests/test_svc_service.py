"""部署服务测试：3 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_v050_service
- test_v06_p10_service
- test_v081_hotfix
"""

# == 来源模块：test_v050_service ==
"""v0.5 推理服务测试：健康检查 / Key 认证 / 模型加载推理（真实小模型权重）/
统一 JSON 契约（schema_version=1 + verdict）/ 流程运行 / 429 准入 / 白名单 / LRU。

模型夹具：create_model 随机初始化（不训练）→ 明文 .pt 落盘，
走 registry.load_model 完整加载链路（与生产同语义）。
"""

import json
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np

from xccv.service.config import ServiceConfig
from xccv.service.main import create_app

_KEY = "test-key-050"


def _cfg(tmp: Path, **kw) -> ServiceConfig:
    """测试专用配置：注入临时白名单目录，绝不读/写真实 platform_data 配置。"""
    return ServiceConfig(host="127.0.0.1", port=8600, api_key=_KEY,
                         model_dirs=[str(tmp)], allow_any_path=False,
                         max_loaded_models=kw.pop("max_loaded_models", 3),
                         queue_size=kw.pop("queue_size", 4), **kw)


def _make_pt(dir_: Path, classes: list) -> Path:
    """随机初始化 resnet18 → 明文 .pt 权重夹具。"""
    import torch

    from xccv.engine.dataset.base import TaskType
    from xccv.engine.models.registry import create_model

    m = create_model("resnet18", TaskType.CLASSIFICATION, len(classes),
                     device="cpu", use_pretrained=False)
    ckpt = {"format": "xccv-classifier", "arch": "resnet18",
            "task": "classification", "classes": classes,
            "industrial_opt": False, "image_size": 160,
            "state_dict": {k: v.detach().cpu() for k, v in m.net.state_dict().items()}}
    p = dir_ / f"cls{len(classes)}.pt"
    torch.save(ckpt, p)
    return p


def _client(cfg: ServiceConfig):
    from fastapi.testclient import TestClient

    return TestClient(create_app(cfg)), cfg


_H = {"X-XCcv-Key": _KEY}


class ServiceHealthAuthTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.client, _ = _client(_cfg(Path(self._tmp.name)))

    def test_health_open_without_key(self):
        r = self.client.get("/v1/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")
        self.assertEqual(r.json()["api_version"], 1)

    def test_business_requires_key(self):
        r = self.client.get("/v1/models/status")
        self.assertEqual(r.status_code, 401)
        self.assertEqual(r.json()["code"], "error_401")
        r = self.client.get("/v1/models/status", headers={"X-XCcv-Key": "wrong"})
        self.assertEqual(r.status_code, 401)
        r = self.client.get("/v1/models/status", headers=_H)
        self.assertEqual(r.status_code, 200)

    def test_error_envelope_shape(self):
        r = self.client.post("/v1/models/unload", headers=_H,
                             json={"model_id": "nope-1"})
        self.assertEqual(r.status_code, 404)
        body = r.json()
        # 错误信封可附 hint（错误提示可操作化，向后兼容的附加键）：
        # code/message/detail 恒在，hint 仅命中提示目录时出现
        self.assertTrue({"code", "message", "detail"} <= set(body))
        self.assertTrue(set(body) <= {"code", "message", "detail", "hint"})


class ServiceInferContractTest(unittest.TestCase):
    """真实小模型：加载 → 推理 → 统一 JSON 契约（verdict 键恒存在）。"""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.pt = _make_pt(cls.root, ["OK", "NG"])
        cls.client, _ = _client(_cfg(cls.root))
        r = cls.client.post("/v1/models/load", headers=_H,
                            json={"path": str(cls.pt), "device": "cpu",
                                  "alias": "演示模型", "warmup": True})
        assert r.status_code == 200, r.text
        cls.model_id = r.json()["model_id"]
        cls.task = r.json()["task"]
        # 测试图：纯色 64x64（分类输出任意，契约才是断言点）
        cls.png = cv2.imencode(".png", np.full((64, 64, 3), 128, np.uint8))[1].tobytes()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_load_response_shape(self):
        r = self.client.get("/v1/models/status", headers=_H)
        models = r.json()["models"]
        self.assertEqual(len(models), 1)
        m = models[0]
        self.assertEqual(m["task"], "classification")
        self.assertEqual(m["alias"], "演示模型")
        self.assertTrue(m["model_id"])

    def test_infer_unified_json(self):
        r = self.client.post("/v1/infer/image", headers=_H,
                             files={"image": ("测试图.png", self.png, "image/png")},
                             data={"model_id": self.model_id, "conf": "0.1"})
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        # 统一契约：schema/键集/verdict 恒存在
        self.assertEqual(j["schema_version"], 1)
        self.assertEqual(j["task"], "classification")
        self.assertIn("verdict", j)
        self.assertIsNone(j["verdict"])          # 无判定流程 → null
        self.assertEqual(j["source"]["file"], "测试图.png")
        self.assertEqual(j["model"]["name"], "演示模型")
        self.assertIn("detections", j)
        self.assertIn("classifications", j)      # 分类 Top-K 有输出
        self.assertGreaterEqual(len(j["classifications"]), 1)
        c = j["classifications"][0]
        self.assertEqual(set(c), {"label", "label_id", "score"})
        self.assertIn(c["label"], ("OK", "NG"))

    def test_infer_wrong_model_404(self):
        r = self.client.post("/v1/infer/image", headers=_H,
                             files={"image": ("a.png", self.png, "image/png")},
                             data={"model_id": "ghost-9"})
        self.assertEqual(r.status_code, 404)

    def test_bad_image_400(self):
        r = self.client.post("/v1/infer/image", headers=_H,
                             files={"image": ("a.png", b"not-an-image", "image/png")},
                             data={"model_id": self.model_id})
        self.assertEqual(r.status_code, 400)

    def test_render_overlay_png(self):
        r = self.client.post("/v1/render/overlay", headers=_H,
                             files={"image": ("a.png", self.png, "image/png")},
                             data={"model_id": self.model_id})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["content-type"], "image/png")
        self.assertEqual(r.content[:8], b"\x89PNG\r\n\x1a\n")

    def test_unload_then_404(self):
        r = self.client.post("/v1/models/unload", headers=_H,
                             json={"model_id": self.model_id})
        self.assertTrue(r.json()["ok"])
        r = self.client.post("/v1/infer/image", headers=_H,
                             files={"image": ("a.png", self.png, "image/png")},
                             data={"model_id": self.model_id})
        self.assertEqual(r.status_code, 404)


class ServiceFlowRunTest(unittest.TestCase):
    """/v1/flow/run：上传流程+图片跑全流程（blob→数量判定 verdict=passed）。"""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        img = np.zeros((60, 80, 3), np.uint8)
        cv2.circle(img, (40, 30), 12, 255, -1)
        from xccv.engine.io_utils import imwrite_unicode

        imwrite_unicode(cls.root / "样本.png", img)
        cls.img_bytes = (cls.root / "样本.png").read_bytes()
        cls.flow = {"schema": 3, "nodes": [   # 程序内新建图必须 stamp 当前代数
            {"id": 1, "type": "xccv2/image_loader", "properties": {}},
            {"id": 2, "type": "xccv2/blob_analysis",
             "properties": {"threshold_mode": "otsu", "thresh": 128,
                            "invert": False, "min_area": 10, "max_area": 0,
                            "circularity": 0.0, "label_name": "缺陷"}},
            {"id": 3, "type": "xccv2/filter_count_check",
             "properties": {"min": 1, "max": 0}}],
            "links": [[1, 1, 0, 2, 0], [2, 2, 1, 3, 1]]}   # 图像在上，result 槽 1
        cls.client, _ = _client(_cfg(cls.root))
        (cls.root / "流程.json").write_text(
            json.dumps(cls.flow, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_flow_run_upload_with_verdict(self):
        r = self.client.post(
            "/v1/flow/run", headers=_H,
            files={"flow": ("流程.json",
                            json.dumps(self.flow, ensure_ascii=False).encode(),
                            "application/json"),
                   "image": ("样本.png", self.img_bytes, "image/png")})
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        self.assertEqual(j["schema_version"], 1)
        self.assertEqual(j["task"], "flow")
        self.assertGreaterEqual(len(j["detections"]), 1)
        self.assertEqual(j["detections"][0]["label"], "缺陷")
        # verdict：filter_count_check(min=1, 实际 1) → 判定通过
        self.assertIsNotNone(j["verdict"])
        self.assertTrue(j["verdict"]["passed"])
        self.assertEqual(j["verdict"]["source"], "count_check")

    def test_flow_run_file_path_mode(self):
        r = self.client.post("/v1/flow/run/file", headers=_H,
                             data={"flow_path": str(self.root / "流程.json"),
                                   "image_path": str(self.root / "样本.png")})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["task"], "flow")

    def test_flow_missing_loader_400(self):
        bad = {"nodes": [{"id": 1, "type": "xccv2/blob_analysis",
                          "properties": {}}], "links": []}
        r = self.client.post(
            "/v1/flow/run", headers=_H,
            files={"flow": ("bad.json", json.dumps(bad).encode(),
                            "application/json"),
                   "image": ("a.png", self.img_bytes, "image/png")})
        self.assertEqual(r.status_code, 400)

    def test_flow_run_render_png(self):
        r = self.client.post(
            "/v1/flow/run", headers=_H,
            files={"flow": ("流程.json",
                            json.dumps(self.flow, ensure_ascii=False).encode(),
                            "application/json"),
                   "image": ("样本.png", self.img_bytes, "image/png")},
            data={"render": "true"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["content-type"], "image/png")

    def test_path_whitelist_403(self):
        r = self.client.post("/v1/flow/run/file", headers=_H,
                             data={"flow_path": r"E:\其他目录\流程.json",
                                   "image_path": str(self.root / "样本.png")})
        self.assertEqual(r.status_code, 403)


class Gate429Test(unittest.TestCase):
    """推理准入闸：有界等待超时 429 + Retry-After（不阻塞连接）。"""

    def test_infer_429_when_gate_full(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        client, _test_cfg = _client(
            _cfg(Path(self._tmp.name), queue_wait_s=0))
        # 占满闸门（模拟正在执行的 GPU 推理）
        gate = threading.BoundedSemaphore(1)
        gate.acquire()
        client.app.state.gate = gate
        r = client.post("/v1/infer/image", headers=_H,
                        files={"image": ("a.png", b"x", "image/png")},
                        data={"model_id": "m-1"})
        self.assertEqual(r.status_code, 429)
        self.assertEqual(r.json()["code"], "error_429")
        self.assertEqual(r.headers.get("retry-after"), "1")

    def test_batch_acquires_gate_per_frame(self):
        """批量按帧占/放准入槽：N 张 = N 次 acquire（整批持匣回归锁）。"""
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        client, _test_cfg = _client(
            _cfg(Path(self._tmp.name), queue_wait_s=0))
        counted = _CountingGate()

        class _Mgr:
            def get(self, _model_id):
                raise AssertionError("本用例不应触达模型管理器")

        client.app.state.gate = counted
        client.app.state.manager = _Mgr()
        from unittest import mock

        from xccv.service.api import routes_infer

        with mock.patch.object(routes_infer, "_infer_one",
                               return_value=({"ok": True}, None, None)):
            r = client.post(
                "/v1/infer/batch", headers=_H,
                files=[("images", ("a.png", _png_bytes(), "image/png")),
                       ("images", ("b.png", _png_bytes(), "image/png"))],
                data={"model_id": "m-1"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(counted.acquires, 2)   # 按帧占槽，不是整批一次
        self.assertEqual(counted.balance, 0)    # 每帧都已释放


class _CountingGate:
    """计数准入闸：acquire 恒成功，记录占用/释放次数。"""

    def __init__(self):
        self.acquires = 0
        self.balance = 0

    def acquire(self, timeout=None):
        self.acquires += 1
        self.balance += 1
        return True

    def release(self):
        self.balance = max(0, self.balance - 1)


class LruEvictionTest(unittest.TestCase):
    """模型池 LRU：超过驻留上限自动卸载最久未用。"""

    def test_evicts_oldest(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        a, b, c = (_make_pt(root, n) for n in (["A"], ["B", "C"], ["D", "E", "F"]))
        client, _ = _client(_cfg(root, max_loaded_models=2))
        ids = [client.post("/v1/models/load", headers=_H,
                           json={"path": str(p), "device": "cpu"}).json()["model_id"]
               for p in (a, b, c)]
        status = client.get("/v1/models/status", headers=_H).json()["models"]
        live = {m["model_id"] for m in status}
        self.assertEqual(len(live), 2)
        self.assertNotIn(ids[0], live)      # 最先加载的被 LRU 淘汰
        self.assertIn(ids[2], live)


class DocsAndAuthSchemeTest(unittest.TestCase):
    """docs 页离线自托管 + API Key 进 OpenAPI（Swagger Authorize）+ docs 族鉴权。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.client, self._cfg = _client(_cfg(Path(self._tmp.name)))

    def _h(self):
        return {"X-XCcv-Key": self._cfg.api_key}

    def test_docs_served_with_local_assets(self):
        r = self.client.get("/docs", headers=self._h())
        self.assertEqual(r.status_code, 200)
        self.assertIn("/docs-static/swagger-ui-bundle.js", r.text)
        a = self.client.get("/docs-static/swagger-ui-bundle.js")
        self.assertEqual(a.status_code, 200)
        self.assertGreater(len(a.content), 100000)
        c = self.client.get("/docs-static/swagger-ui.css")
        self.assertEqual(c.status_code, 200)

    def test_docs_family_requires_key(self):
        """openapi.json / docs / docs-lite 未带 Key 一律 401（静态资源除外）。"""
        for path in ("/openapi.json", "/docs", "/docs-lite"):
            self.assertEqual(self.client.get(path).status_code, 401, path)
            self.assertEqual(
                self.client.get(path, headers=self._h()).status_code, 200,
                path)
        a = self.client.get("/docs-static/swagger-ui.css")
        self.assertEqual(a.status_code, 200)   # 静态资源不挂 Key

    def test_api_key_in_openapi_security_schemes(self):
        r = self.client.get("/openapi.json", headers=self._h())
        self.assertEqual(r.status_code, 200)
        spec = r.json()
        self.assertIn("securitySchemes", spec["components"])
        schemes = spec["components"]["securitySchemes"]
        self.assertTrue(any("X-XCcv-Key" in str(s) for s in schemes.values()))


class FlowManagerApiTest(unittest.TestCase):
    """流程包常驻 API（load → run by id → status → unload）。"""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        img = np.zeros((60, 80, 3), np.uint8)
        cv2.circle(img, (40, 30), 12, 255, -1)
        cls.img_path = cls.root / "样本.png"
        from xccv.engine.io_utils import imwrite_unicode

        imwrite_unicode(cls.img_path, img)
        cls.flow = {"schema": 3, "nodes": [   # 程序内新建图必须 stamp 当前代数
            {"id": 1, "type": "xccv2/image_loader", "properties": {}},
            {"id": 2, "type": "xccv2/blob_analysis",
             "properties": {"threshold_mode": "otsu", "thresh": 128,
                            "invert": False, "min_area": 10, "max_area": 0,
                            "circularity": 0.0, "label_name": "缺陷"}},
            {"id": 3, "type": "xccv2/filter_count_check",
             "properties": {"min": 1, "max": 0}}],
            "links": [[1, 1, 0, 2, 0], [2, 2, 1, 3, 1]]}   # 图像在上，result 槽 1
        (cls.root / "检测流程.json").write_text(
            json.dumps(cls.flow, ensure_ascii=False), encoding="utf-8")
        cls.client, _ = _client(_cfg(cls.root))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_flow_lifecycle(self):
        # load
        r = self.client.post("/v1/flows/load", headers=_H,
                             json={"path": str(self.root / "检测流程.json"),
                                   "alias": "斑点检测"})
        self.assertEqual(r.status_code, 200, r.text)
        fid = r.json()["flow_id"]
        self.assertTrue(fid.startswith("flow-"))
        # run by id（multipart 上传图）
        r = self.client.post("/v1/flows/run", headers=_H,
                             data={"flow_id": fid},
                             files={"image": ("样本.png", self.img_path.read_bytes())})
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        self.assertEqual(j["task"], "flow")
        self.assertGreaterEqual(len(j["detections"]), 1)
        self.assertTrue(j["verdict"]["passed"])
        # run by id（本地图路径 + render PNG）
        r = self.client.post("/v1/flows/run", headers=_H,
                             data={"flow_id": fid,
                                   "image_path": str(self.img_path),
                                   "render": "true"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["content-type"], "image/png")
        # status
        r = self.client.get("/v1/flows/status", headers=_H)
        self.assertEqual(len(r.json()["flows"]), 1)
        # 幂等：同路径再 load 不新增
        self.client.post("/v1/flows/load", headers=_H,
                         json={"path": str(self.root / "检测流程.json")})
        r = self.client.get("/v1/flows/status", headers=_H)
        self.assertEqual(len(r.json()["flows"]), 1)
        # unload
        r = self.client.post("/v1/flows/unload", headers=_H,
                             json={"model_id": fid})
        self.assertTrue(r.json()["ok"])
        r = self.client.post("/v1/flows/run", headers=_H,
                             data={"flow_id": fid},
                             files={"image": ("样本.png", self.img_path.read_bytes())})
        self.assertEqual(r.status_code, 404)

    def test_flow_load_missing_404_and_bad_suffix_400(self):
        r = self.client.post("/v1/flows/load", headers=_H,
                             json={"path": str(self.root / "无.json")})
        self.assertEqual(r.status_code, 404)
        bad = self.root / "x.txt"
        bad.write_text("x", encoding="utf-8")
        r = self.client.post("/v1/flows/load", headers=_H,
                             json={"path": str(bad)})
        self.assertEqual(r.status_code, 400)

    def test_flow_run_without_image_400(self):
        r = self.client.post("/v1/flows/load", headers=_H,
                             json={"path": str(self.root / "检测流程.json")})
        fid = r.json()["flow_id"]
        r = self.client.post("/v1/flows/run", headers=_H,
                             data={"flow_id": fid})
        self.assertEqual(r.status_code, 400)


class FlowsRunUploadGuardTest(unittest.TestCase):
    """/v1/flows/run 上传护栏统一：体积超限 413、像素超限 413（与其余上传路径同口径）。"""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        img = np.zeros((60, 80, 3), np.uint8)
        from xccv.engine.io_utils import imwrite_unicode

        cls.img_path = cls.root / "样本.png"
        imwrite_unicode(cls.img_path, img)
        flow = {"schema": 3, "nodes": [
            {"id": 1, "type": "xccv2/image_loader", "properties": {}},
            {"id": 2, "type": "xccv2/blob_analysis",
             "properties": {"threshold_mode": "otsu", "thresh": 128,
                            "invert": False, "min_area": 10, "max_area": 0,
                            "circularity": 0.0, "label_name": "缺陷"}}],
            "links": [[1, 1, 0, 2, 0]]}
        (cls.root / "检测流程.json").write_text(
            json.dumps(flow, ensure_ascii=False), encoding="utf-8")
        cls.client, _ = _client(_cfg(cls.root, max_upload_mb=0.0001))
        r = cls.client.post("/v1/flows/load", headers=_H,
                            json={"path": str(cls.root / "检测流程.json")})
        assert r.status_code == 200, r.text
        cls.flow_id = r.json()["flow_id"]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_oversize_image_413(self):
        r = self.client.post("/v1/flows/run", headers=_H,
                             data={"flow_id": self.flow_id},
                             files={"image": ("样本.png",
                                              self.img_path.read_bytes())})
        self.assertEqual(r.status_code, 413, r.text)

    def test_over_pixels_image_413(self):
        """大尺寸低压缩图（零值 PNG 字节极小但像素超限）→ 413。"""
        big = np.zeros((8000, 8000, 3), np.uint8)   # 64M 像素 > 默认 50M 上限
        ok, buf = cv2.imencode(".png", big)
        self.assertTrue(ok)
        client, _ = _client(_cfg(self.root))
        r = client.post("/v1/flows/load", headers=_H,
                        json={"path": str(self.root / "检测流程.json")})
        fid = r.json()["flow_id"]
        r = client.post("/v1/flows/run", headers=_H,
                        data={"flow_id": fid},
                        files={"image": ("大图.png", buf.tobytes())})
        self.assertEqual(r.status_code, 413, r.text)


class ConfigCorruptGuardTest(unittest.TestCase):
    """坏配置防覆写：解析失败备份原文件并拒绝启动；坏字段逐项回退默认；
    缺 Key 只追加密钥字段不整体覆写。"""

    def setUp(self):
        from unittest import mock

        import xccv.service.config as cfgmod

        self.cfgmod = cfgmod
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "config.json"
        p = mock.patch.object(cfgmod, "CONFIG_PATH", self.path)
        p.start()
        self.addCleanup(p.stop)

    def test_corrupt_json_refuses_and_backs_up(self):
        self.path.write_text("{broken json", encoding="utf-8")
        with self.assertRaises(RuntimeError) as cm:
            self.cfgmod.load_config()
        self.assertIn("已拒绝启动", str(cm.exception))
        backups = list(Path(self._tmp.name).glob("config.json.corrupt-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(encoding="utf-8"), "{broken json")
        self.assertEqual(len(list(Path(self._tmp.name).glob("*.tmp"))), 0)

    def test_bad_fields_fall_back_to_defaults(self):
        self.path.write_text(json.dumps({
            "port": "not-a-number", "max_upload_mb": -5.0,
            "health_detail": "loud", "infer_conf": 7.0,
            "allow_any_path": "yes", "host": "127.0.0.1"}),
            encoding="utf-8")
        cfg = self.cfgmod.load_config()
        self.assertEqual(cfg.port, self.cfgmod.DEFAULT_PORT)
        self.assertEqual(cfg.max_upload_mb, 100.0)
        self.assertEqual(cfg.health_detail, "auto")
        self.assertEqual(cfg.infer_conf, 0.25)
        self.assertIs(cfg.allow_any_path, True)   # 布尔坏值回退默认
        self.assertEqual(cfg.host, "127.0.0.1")   # 合法字段照常生效

    def test_missing_keys_only_append_key_fields(self):
        self.path.write_text(json.dumps({"host": "0.0.0.0", "port": 8700}),
                             encoding="utf-8")
        cfg = self.cfgmod.load_config()
        self.assertTrue(cfg.api_key)
        self.assertTrue(cfg.metrics_key)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(data["port"], 8700)
        self.assertEqual(data["host"], "0.0.0.0")
        self.assertNotIn("max_pixels", data)      # 未整体覆写：无的键不新增
        self.assertIn("api_key", data)

    def test_valid_config_loads_as_is(self):
        self.path.write_text(json.dumps({"host": "127.0.0.1", "port": 8602,
                                         "api_key": "k1", "metrics_key": "k2"}),
                             encoding="utf-8")
        cfg = self.cfgmod.load_config()
        self.assertEqual(cfg.port, 8602)
        self.assertEqual(cfg.api_key, "k1")
        self.assertEqual(cfg.metrics_key, "k2")

    def test_valid_health_detail_string_accepted(self):
        """合法 health_detail 字符串值必须原样生效（不被数值分支误拒回退）。"""
        self.path.write_text(json.dumps({"health_detail": "full",
                                         "log_level": "warning"}),
                             encoding="utf-8")
        cfg = self.cfgmod.load_config()
        self.assertEqual(cfg.health_detail, "full")
        self.assertEqual(cfg.log_level, "warning")


class MetricsRegistryTest(unittest.TestCase):
    """指标注册表：标签归一（str→endpoint 对）/ 畸形标签拒绝 / 渲染快照化
    （gauge 在锁外执行，仪表内可即时取锁不互卡）。"""

    def test_string_label_normalized_to_endpoint(self):
        from xccv.service.core.metrics import Registry

        r = Registry()
        r.inc("requests_total", "ws")
        self.assertIn('xccv_requests_total{endpoint="ws"} 1', r.render())

    def test_malformed_labels_rejected(self):
        from xccv.service.core.metrics import Registry

        r = Registry()
        with self.assertRaises(ValueError):
            r.inc("requests_total", ("ws",))   # 旧畸形形态（非成对）
        with self.assertRaises(ValueError):
            r.observe("infer_seconds", (("endpoint",),), 0.1)

    def test_render_executes_gauges_outside_lock(self):
        from xccv.service.core.metrics import Registry

        r = Registry()
        acquired = {"ok": False}

        def gauge():
            acquired["ok"] = r._lock.acquire(blocking=False)
            if acquired["ok"]:
                r._lock.release()
            return 1.0

        r.gauge("models_loaded", gauge)
        text = r.render()
        self.assertIn("xccv_models_loaded 1", text)
        self.assertTrue(acquired["ok"])

    def test_histo_render_after_snapshot(self):
        from xccv.service.core.metrics import Registry

        r = Registry()
        r.observe("infer_seconds", (("endpoint", "ws"),), 0.01)
        text = r.render()
        self.assertIn("xccv_infer_seconds_count", text)
        self.assertIn('endpoint="ws"', text)


class VerdictHelperTest(unittest.TestCase):
    """verdict 工具：count_check 信息与节点结果两条路径。"""

    def test_from_count_check(self):
        from xccv.engine.result_json import verdict_from_count_check

        self.assertIsNone(verdict_from_count_check({}))
        self.assertIsNone(verdict_from_count_check({"count_check": None}))
        v = verdict_from_count_check({"count_check": "NG"})
        self.assertEqual(v, {"passed": False, "source": "count_check",
                             "detail": "数量判定 NG"})

    def test_auto_fill_in_build_result_json(self):
        from xccv.engine.result_json import build_result_json

        j = build_result_json(task="detection",
                              source={"file": "a.png", "path": ""},
                              flow_info={"removed": 1, "count_check": "OK"})
        self.assertTrue(j["verdict"]["passed"])
        j2 = build_result_json(task="detection", source={"file": "a.png", "path": ""})
        self.assertIsNone(j2["verdict"])

    def test_from_node_results_and_gate(self):
        from xccv.engine.flow.executor import Executor
        from xccv.engine.flow.node_base import RunContext
        from xccv.engine.result_json import verdict_from_node_results

        g = {"nodes": [
            {"id": 1, "type": "image_loader", "properties": {}},
            {"id": 2, "type": "blob_analysis",
             "properties": {"threshold_mode": "otsu", "thresh": 128,
                            "invert": False, "min_area": 10, "max_area": 0,
                            "circularity": 0.0, "label_name": "缺陷"}},
            {"id": 3, "type": "filter_count_check",
             "properties": {"min": 1, "max": 0}}],
            "links": [[1, 1, 0, 2, 0], [2, 2, 1, 3, 1]]}   # 图像在上，result 槽 1
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "in.png"
            cv2.imwrite(str(p), np.full((30, 30), 60, np.uint8))
            g["nodes"][0]["properties"] = {"path": str(p)}
            ctx = RunContext()
            results = Executor(g, ctx).run()
        v = verdict_from_node_results(results)
        self.assertIsNotNone(v)
        self.assertTrue(v["passed"])
        # 无判定节点 → None
        self.assertIsNone(verdict_from_node_results({}))

# == 来源模块：test_v06_p10_service ==
"""部署性能阶段回归：计时头/尺寸策略/双模式 Key/预载/WS。

全部离线 CPU 跑（假模型直插 manager 池），不依赖真实权重与 GPU。
"""

import inspect
import os
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fastapi.testclient import TestClient

from xccv.service.api import deps
from xccv.service.api.routes_flow import flow_run
from xccv.service.config import ServiceConfig
from xccv.service.core.model_manager import ModelEntry

_KEY__v06_p10_service = "p10testkey"
_LOOPBACK = {"127.0.0.1", "localhost", "::1", "testclient"}


class _FakeModel:
    task = "detection"

    def __init__(self, train_input=0):
        self.train_input = train_input
        self.last_image_hw = None

    def predict(self, image, conf=0.25, iou=0.45):
        self.last_image_hw = image.shape[:2]
        h, w = image.shape[:2]
        from xccv.engine.models.base import Prediction

        return Prediction(labels=[1], scores=[0.9],
                          boxes=[[w * 0.25, h * 0.25, w * 0.5, h * 0.5]],
                          masks=None)


def _png_bytes(w=64, h=64):
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _register(app, model=None, model_id="t-1"):
    m = model or _FakeModel()
    app.state.manager._entries[model_id] = ModelEntry(
        model_id=model_id, alias="t", path="fake.pt", model=m,
        task="detection", classes=["a"], device="cpu",
        loaded_at=time.time(), train_input=int(getattr(m, "train_input", 0) or 0))
    return m


class TimingHeaderTest(unittest.TestCase):
    """X-XCcv-Timing 计时头三态。"""

    def _client(self, cfg):
        app = create_app(cfg)
        _register(app)
        return app, TestClient(app)

    def test_header_present_by_default(self):
        _app, c = self._client(ServiceConfig(api_key=_KEY__v06_p10_service))
        with mock.patch.object(deps, "_LOOPBACK_HOSTS", _LOOPBACK):
            r = c.post("/v1/infer/image?api_key=" + _KEY__v06_p10_service,
                       files={"image": ("a.png", _png_bytes(), "image/png")},
                       data={"model_id": "t-1"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("X-XCcv-Timing", r.headers)
        self.assertIn("infer=", r.headers["X-XCcv-Timing"])
        self.assertIn("total=", r.headers["X-XCcv-Timing"])

    def test_header_absent_when_disabled(self):
        _app, c = self._client(ServiceConfig(api_key=_KEY__v06_p10_service, timing_enabled=False))
        with mock.patch.object(deps, "_LOOPBACK_HOSTS", _LOOPBACK):
            r = c.post("/v1/infer/image?api_key=" + _KEY__v06_p10_service,
                       files={"image": ("a.png", _png_bytes(), "image/png")},
                       data={"model_id": "t-1"})
        self.assertEqual(r.status_code, 200)
        self.assertNotIn("X-XCcv-Timing", r.headers)


class QueryKeyTest(unittest.TestCase):
    """?api_key= 查询串仅回环放行。"""

    def setUp(self):
        self.app = create_app(ServiceConfig(api_key=_KEY__v06_p10_service))
        self.c = TestClient(self.app)

    def test_query_key_loopback_allowed(self):
        with mock.patch.object(deps, "_LOOPBACK_HOSTS", _LOOPBACK):
            r = self.c.get("/v1/config?api_key=" + _KEY__v06_p10_service)
        self.assertEqual(r.status_code, 200)

    def test_query_key_wrong_rejected(self):
        with mock.patch.object(deps, "_LOOPBACK_HOSTS", _LOOPBACK):
            r = self.c.get("/v1/config?api_key=wrong")
        self.assertEqual(r.status_code, 401)

    def test_query_key_non_loopback_rejected(self):
        r = self.c.get("/v1/config?api_key=" + _KEY__v06_p10_service)   # testclient 不在回环集合
        self.assertEqual(r.status_code, 401)

    def test_header_key_always_works(self):
        r = self.c.get("/v1/config", headers={"X-XCcv-Key": _KEY__v06_p10_service})
        self.assertEqual(r.status_code, 200)


class FlowRunSyncTest(unittest.TestCase):
    """/v1/flow/run 必须是同步 def（推理在线程池，不阻事件循环）。"""

    def test_flow_run_not_coroutine(self):
        self.assertFalse(inspect.iscoroutinefunction(flow_run))


class MaxSideTest(unittest.TestCase):
    """降采样推理+坐标还原。"""

    def test_downscale_and_restore(self):
        app = create_app(ServiceConfig(api_key=_KEY__v06_p10_service))
        m = _register(app, _FakeModel())
        big = np.zeros((480, 640, 3), np.uint8)
        pred, _entry = app.state.manager.infer("t-1", big, 0.25, 0.45,
                                              max_side=320)
        self.assertEqual(max(m.last_image_hw), 320, "应降采样到 320")
        x1, _, x2, _ = pred.boxes[0]
        self.assertAlmostEqual(x1, 640 * 0.25, places=0)
        self.assertAlmostEqual(x2, 640 * 0.5, places=0)

    def test_meta_train_input_automatic(self):
        app = create_app(ServiceConfig(api_key=_KEY__v06_p10_service))
        m = _register(app, _FakeModel(train_input=160))
        big = np.zeros((480, 640, 3), np.uint8)
        app.state.manager.infer("t-1", big, 0.25, 0.45)
        self.assertEqual(max(m.last_image_hw), 160, "meta.train_input 生效")

    def test_small_image_no_scaling(self):
        app = create_app(ServiceConfig(api_key=_KEY__v06_p10_service))
        m = _register(app, _FakeModel(train_input=1024))
        small = np.zeros((64, 64, 3), np.uint8)
        app.state.manager.infer("t-1", small, 0.25, 0.45)
        self.assertEqual(m.last_image_hw, (64, 64), "小图不缩放")


class PreloadTest(unittest.TestCase):
    """min_loaded_models 预载（失败不阻断服务）。"""

    def test_preload_failure_tolerated(self):
        cfg = ServiceConfig(api_key=_KEY__v06_p10_service,
                            min_loaded_models=["no_such_model.pt"])
        app = create_app(cfg)
        with TestClient(app) as c:   # with 触发 lifespan（含预载）
            r = c.get("/v1/health")
        self.assertEqual(r.status_code, 200)

    def test_config_defaults(self):
        cfg = ServiceConfig()
        self.assertTrue(cfg.timing_enabled)
        self.assertEqual(cfg.max_infer_side, 0)
        self.assertEqual(cfg.min_loaded_models, [])
        self.assertFalse(cfg.access_log)
        self.assertEqual(cfg.log_level, "info")


class WsInferTest(unittest.TestCase):
    """WebSocket 二进制通道往返与 HTTP 同结果。"""

    def test_ws_roundtrip_matches_http(self):
        app = create_app(ServiceConfig(api_key=_KEY__v06_p10_service))
        _register(app)
        c = TestClient(app)
        png = _png_bytes()
        with mock.patch.object(deps, "_LOOPBACK_HOSTS", _LOOPBACK), \
                c.websocket_connect("/v1/ws/infer") as ws:
            ws.send_text(f'{{"api_key": "{_KEY__v06_p10_service}", "model_id": "t-1"}}')
            ack = ws.receive_json()
            self.assertTrue(ack.get("ok"))
            ws.send_bytes(png)
            msg = ws.receive_json()
        self.assertIsNone(msg.get("error"))
        r = c.post("/v1/infer/image", files={"image": ("a.png", png,
                                                       "image/png")},
                   data={"model_id": "t-1"},
                   headers={"X-XCcv-Key": _KEY__v06_p10_service})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(msg.get("detections", [])),
                         len(r.json().get("detections", [])))

    def test_ws_bad_key_closed(self):
        app = create_app(ServiceConfig(api_key=_KEY__v06_p10_service))
        c = TestClient(app)
        with c.websocket_connect("/v1/ws/infer") as ws:
            ws.send_text('{"api_key": "bad"}')
            with self.assertRaises(Exception):  # noqa: B017 - 协议层关闭异常类型由服务端决定
                ws.receive_json()

if __name__ == '__main__':
    unittest.main()

# == 来源模块：test_v081_hotfix ==
"""部署服务测试：1 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_v081_hotfix
"""


# == 来源模块：test_v081_hotfix ==
# -*- coding: utf-8 -*-
"""止血批契约测试：鉴权 / 配置字段白名单 / 上传限额 / conf-iou 回显 /
params_mb / 降采样 OCR texts / 模型池并发 / 评估 NMS 口径 / defectgen 目录白名单。

口径：不启动真实服务器（TestClient 进程内）、不依赖 GPU 与真实权重、
不读写真实 platform_data 配置（defectgen 注册表重定向临时目录）。
"""

import unittest
from pathlib import Path
from types import SimpleNamespace


def _hf_cfg(**over):
    from xccv.service.config import ServiceConfig

    base = {"host": "127.0.0.1", "port": 8601, "api_key": "v081-key",
                "model_dirs": [], "allow_any_path": False, "max_loaded_models": 2,
                "queue_size": 2}
    base.update(over)
    return ServiceConfig(**base)


def _hf_client(cfg=None):
    from fastapi.testclient import TestClient

    from xccv.service.main import create_app

    app = create_app(cfg or _hf_cfg())
    app.state.server = None      # 测试态无真实 uvicorn server 可停
    return TestClient(app)


def _hf_key(client):
    return client.get("/v1/models/status", headers={"X-XCcv-Key": "v081-key"})


class ShutdownAuthTest(unittest.TestCase):
    """/v1/admin/shutdown 必须挂 Key 依赖；confirm 语义不变。"""

    @classmethod
    def setUpClass(cls):
        cls.client = _hf_client()

    def test_no_key_rejected(self):
        r = self.client.post("/v1/admin/shutdown", json={"confirm": True})
        self.assertEqual(r.status_code, 401, "停服端点无 Key 必须拒绝")

    def test_wrong_key_rejected(self):
        r = self.client.post("/v1/admin/shutdown", json={"confirm": True},
                             headers={"X-XCcv-Key": "wrong"})
        self.assertEqual(r.status_code, 401)

    def test_confirm_false_is_400(self):
        r = self.client.post("/v1/admin/shutdown", json={"confirm": False},
                             headers={"X-XCcv-Key": "v081-key"})
        self.assertEqual(r.status_code, 400)

    def test_confirm_with_key_ok(self):
        r = self.client.post("/v1/admin/shutdown", json={"confirm": True},
                             headers={"X-XCcv-Key": "v081-key"})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json().get("ok"))


class ConfigWhitelistTest(unittest.TestCase):
    """/v1/config 字段白名单：凭据与文件系统布局不下发。"""

    @classmethod
    def setUpClass(cls):
        cls.client = _hf_client(_hf_cfg(model_dirs=[r"E:\models"], allow_any_path=True))

    def test_sensitive_fields_absent(self):
        r = self.client.get("/v1/config", headers={"X-XCcv-Key": "v081-key"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        for leak in ("api_key", "model_dirs", "allow_any_path"):
            self.assertNotIn(leak, body, f"{leak} 不应出现在 /v1/config")
        for keep in ("host", "port", "max_loaded_models", "queue_size",
                     "infer_conf", "infer_iou", "max_batch", "max_pixels",
                     "max_upload_mb"):
            self.assertIn(keep, body)

    def test_still_requires_key(self):
        r = self.client.get("/v1/config")
        self.assertEqual(r.status_code, 401)


class UploadLimitTest(unittest.TestCase):
    """批量张数 / 单图像素 / 请求体体积三重护栏。"""

    def test_body_over_limit_helper(self):
        from xccv.service.main import body_over_limit

        self.assertFalse(body_over_limit(None, 100.0))
        self.assertFalse(body_over_limit("", 100.0))
        self.assertFalse(body_over_limit("abc", 100.0))
        self.assertFalse(body_over_limit(str(100 * 1024 * 1024), 100.0))
        self.assertTrue(body_over_limit(str(100 * 1024 * 1024 + 1), 100.0))

    def test_decode_image_pixel_cap(self):
        import cv2
        import numpy as np
        from fastapi import HTTPException

        from xccv.service.api.routes_infer import decode_image

        ok, buf = cv2.imencode(".png", np.zeros((20, 20, 3), np.uint8))
        assert ok
        data = buf.tobytes()
        img = decode_image(data, max_pixels=1_000_000)
        self.assertEqual(img.shape[:2], (20, 20))
        with self.assertRaises(HTTPException) as ctx:
            decode_image(data, max_pixels=100)
        self.assertEqual(ctx.exception.status_code, 413)

    def test_batch_count_cap(self):
        import cv2
        import numpy as np

        client = _hf_client(_hf_cfg(max_batch=2))
        ok, buf = cv2.imencode(".png", np.zeros((4, 4, 3), np.uint8))
        assert ok
        data = buf.tobytes()
        files = [("images", (f"a{i}.png", data, "image/png")) for i in range(3)]
        r = client.post("/v1/infer/batch", files=files,
                        data={"model_id": "m"},
                        headers={"X-XCcv-Key": "v081-key"})
        self.assertEqual(r.status_code, 400, "超过 max_batch 必须 400")
        self.assertIn("max_batch", r.json()["message"])

    def test_single_image_pixel_413(self):
        import cv2
        import numpy as np

        client = _hf_client(_hf_cfg(max_pixels=100))
        ok, buf = cv2.imencode(".png", np.zeros((20, 20, 3), np.uint8))
        assert ok
        r = client.post("/v1/infer/image",
                        files={"image": ("a.png", buf.tobytes(), "image/png")},
                        data={"model_id": "m"},
                        headers={"X-XCcv-Key": "v081-key"})
        self.assertEqual(r.status_code, 413)


class ConfIouEchoTest(unittest.TestCase):
    """结果 JSON 的 conf/iou 回显实际生效值（未传参=默认值补齐）。"""

    @classmethod
    def setUpClass(cls):
        cls.client = _hf_client(_hf_cfg(infer_conf=0.25, infer_iou=0.20))

    @staticmethod
    def _install_stub(app):
        entry = SimpleNamespace(model_id="m", alias="stub", path="stub.pt",
                                task="detection", classes=["A"],
                                model=SimpleNamespace(score_semantics={}),
                                train_input=0)
        pred = SimpleNamespace(labels=[], scores=[], boxes=[],
                               masks=None, probs=None, texts=None)
        mgr = SimpleNamespace(infer=lambda mid, img, conf, iou, max_side=0:
                              (pred, entry))
        app.state.manager = mgr
        return mgr

    def _post(self, **data):
        import cv2
        import numpy as np

        ok, buf = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))
        assert ok
        return self.client.post(
            "/v1/infer/image",
            files={"image": ("a.png", buf.tobytes(), "image/png")},
            data={"model_id": "m", **data},
            headers={"X-XCcv-Key": "v081-key"})

    def test_defaults_are_echoed(self):
        app = self.client.app
        self._install_stub(app)
        r = self._post()
        self.assertEqual(r.status_code, 200)
        inf = r.json()["inference"]
        self.assertAlmostEqual(inf["conf"], 0.25)
        self.assertAlmostEqual(inf["iou"], 0.20)

    def test_explicit_params_are_echoed(self):
        self._install_stub(self.client.app)
        r = self._post(conf=0.5, iou=0.7)
        self.assertEqual(r.status_code, 200)
        inf = r.json()["inference"]
        self.assertAlmostEqual(inf["conf"], 0.5)
        self.assertAlmostEqual(inf["iou"], 0.7)


class ParamsMbTest(unittest.TestCase):
    """_estimate_params_mb：包装类解包取真实参数量，state_dict 兜底。"""

    def test_unwrap_chain(self):
        import torch

        from xccv.service.core.model_manager import _estimate_params_mb

        class Core(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(1024, 512)

        class Mid:                       # 无 parameters 的中间包装（net 属性）
            def __init__(self, core):
                self.net = core

        class Wrap:                      # 平台包装（model 属性，parameters 抛错）
            def __init__(self, mid):
                self.model = mid

            def parameters(self):
                raise AttributeError("wrapped")

        n = (1024 * 512 + 512) * 4 / 1e6
        self.assertAlmostEqual(_estimate_params_mb(Wrap(Mid(Core()))),
                               round(n, 1), places=1)

    def test_state_dict_fallback(self):
        import torch

        from xccv.service.core.model_manager import _estimate_params_mb

        class OnlySD:
            def parameters(self):
                raise AttributeError("no")

            def state_dict(self):
                return {"w": torch.zeros(1_000_000)}

        self.assertAlmostEqual(_estimate_params_mb(OnlySD()), 4.0, places=1)

    def test_failure_returns_zero(self):
        from xccv.service.core.model_manager import _estimate_params_mb

        class Nada:
            pass

        self.assertEqual(_estimate_params_mb(Nada()), 0.0)


class RestoreTextsTest(unittest.TestCase):
    """降采样推理结果还原必须透传 OCR texts。"""

    def test_scaled_path_keeps_texts(self):
        import numpy as np

        from xccv.service.core.model_manager import _restore_prediction

        orig = np.zeros((20, 10, 3), np.uint8)
        scaled = np.zeros((10, 5, 3), np.uint8)
        pred = SimpleNamespace(labels=[0], scores=[0.9],
                               boxes=[[1.0, 1.0, 3.0, 3.0]], masks=None,
                               probs=None, texts=["hello"])
        out = _restore_prediction(pred, orig, scaled)
        self.assertEqual(out.texts, ["hello"], "texts 不能在还原时丢失")
        self.assertEqual(out.boxes, [[2.0, 2.0, 6.0, 6.0]], "框按 2x 线性还原")

    def test_same_size_passthrough(self):
        import numpy as np

        from xccv.service.core.model_manager import _restore_prediction

        img = np.zeros((6, 6, 3), np.uint8)
        pred = SimpleNamespace(labels=[], scores=[], boxes=[], masks=None,
                               probs=None, texts=["x"])
        self.assertIs(_restore_prediction(pred, img, img), pred)


class _StubModelHF:
    task = None
    classes = None
    train_input = 0

    def __init__(self, predict_s: float = 0.0):
        self._predict_s = predict_s
        self.predict_calls = 0
        self._call_lock = threading.Lock()

    def predict(self, img, conf=0.25, iou=0.45):
        with self._call_lock:
            self.predict_calls += 1
        if self._predict_s:
            time.sleep(self._predict_s)
        return SimpleNamespace(labels=[], scores=[], boxes=[], masks=None,
                               probs=None, texts=None)


class PoolConcurrencyTest(unittest.TestCase):
    """模型池并发三修：per-path 单飞 / 卸载与推理互斥 / last_used 锁内更新。"""

    def test_same_path_single_flight(self):
        from xccv.service.core.model_manager import ModelManager

        calls = []
        lock = threading.Lock()

        def fake_load(path, device="auto"):
            with lock:
                calls.append(str(path))
            time.sleep(0.2)
            return _StubModelHF()

        mgr = ModelManager(max_loaded=4)
        with mock.patch("xccv.engine.models.registry.load_model", fake_load):
            results = []
            errors = []

            def worker():
                try:
                    results.append(mgr.load(Path("m.pt"), device="cpu"))
                except Exception as e:  # noqa: BLE001
                    errors.append(e)

            t1 = threading.Thread(target=worker)
            t1.start()
            time.sleep(0.05)         # 让 t1 进入真实加载
            t2 = threading.Thread(target=worker)
            t2.start()
            t1.join(5)
            t2.join(5)
        self.assertEqual(errors, [])
        self.assertEqual(len(calls), 1, "同路径并发加载必须单飞（只 load 一次）")
        self.assertEqual(len(results), 2)
        self.assertIs(results[0], results[1], "并发方应复用同一句柄")

    def test_unload_waits_for_inflight_infer(self):
        import numpy as np

        from xccv.service.core.model_manager import ModelManager

        stub = _StubModelHF(predict_s=0.25)
        mgr = ModelManager(max_loaded=4)
        with mock.patch("xccv.engine.models.registry.load_model",
                        lambda path, device="auto": stub):
            entry = mgr.load(Path("m.pt"), device="cpu")
        infer_err = []

        def infer_worker():
            try:
                mgr.infer(entry.model_id, np.zeros((8, 8, 3), np.uint8),
                          0.25, 0.2)
            except Exception as e:  # noqa: BLE001
                infer_err.append(e)

        t1 = threading.Thread(target=infer_worker)
        t1.start()
        time.sleep(0.05)             # 推理已持有 entry.lock
        done = mgr.unload(entry.model_id)
        t1.join(5)
        self.assertEqual(infer_err, [], "卸载不得打断 in-flight 推理")
        self.assertTrue(done)
        self.assertEqual(mgr.list(), [], "推理结束后模型应已卸载")


class EvalNmsGuardTest(unittest.TestCase):
    """评估 NMS 口径：覆写 roi_heads.nms_thresh（非 box_nms_thresh）且进出恢复。"""

    def test_guard_overwrites_and_restores(self):
        from xccv.engine.models.rcnn import eval_nms_guard

        net = SimpleNamespace(roi_heads=SimpleNamespace(nms_thresh=0.7))
        with eval_nms_guard(net, 0.2):
            self.assertAlmostEqual(net.roi_heads.nms_thresh, 0.2)
        self.assertAlmostEqual(net.roi_heads.nms_thresh, 0.7, "退出必须恢复原值")
        self.assertFalse(hasattr(net.roi_heads, "box_nms_thresh"),
                         "不得再写入无效属性 box_nms_thresh")

    def test_guard_restores_when_body_raises(self):
        from xccv.engine.models.rcnn import eval_nms_guard

        net = SimpleNamespace(roi_heads=SimpleNamespace(nms_thresh=0.45))
        with self.assertRaises(RuntimeError), eval_nms_guard(net, 0.2):
            raise RuntimeError("boom")
        self.assertAlmostEqual(net.roi_heads.nms_thresh, 0.45)


class DefectgenWhitelistTest(unittest.TestCase):
    """defectgen 批量作业目录白名单 + 作业表治理。"""

    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient

        import xccv.defectgen.backend.app as dg

        cls.dg = dg
        cls.tmp = Path(tempfile.mkdtemp(prefix="dg_allow_"))
        dg._REG_OVERRIDE = str(cls.tmp / "allowed_dirs.json")
        # 相对输出根重定向临时目录（含后台线程写盘），不触真实 platform_data
        cls._orig_pd = dg._platform_data_dir
        dg._platform_data_dir = lambda: cls.tmp / "platform_data"
        cls.client = TestClient(dg.app)

    @classmethod
    def tearDownClass(cls):
        cls.dg._REG_OVERRIDE = None
        cls.dg._platform_data_dir = cls._orig_pd
        time.sleep(1.0)   # 后台作业收尾后再清理
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _batch_payload(self, output_dir, background=None):
        return {"assets": {}, "instances": [],
                "background": background or {"mode": "files",
                                             "files": [{"name": "a.png",
                                                        "b64": "AAAA"}]},
                "output_dir": output_dir, "format": "png"}

    def _outside_dir(self) -> str:
        """平台无关的「存在且在白名单外」目录。

        白名单默认根是仓库内 platform_data；系统临时目录根在其外且恒存在。
        不用 E:\\ 这类平台字面路径——POSIX 上它不是绝对路径，会被相对解析
        进白名单根，语义漂移（ubuntu CI 实测）。
        """
        return tempfile.gettempdir()

    def test_output_outside_whitelist_rejected(self):
        r = self.client.post("/api/batch/start",
                             json=self._batch_payload(self._outside_dir()))
        self.assertEqual(r.status_code, 400)
        self.assertIn("授权白名单", r.json()["detail"])

    def test_background_dir_outside_whitelist_rejected(self):
        r = self.client.post("/api/batch/start", json=self._batch_payload(
            "output", background={"mode": "dir", "dir": self._outside_dir()}))
        self.assertEqual(r.status_code, 400)
        self.assertIn("授权白名单", r.json()["detail"])

    def test_allow_dir_then_start_ok(self):
        allowed = self.tmp / "work"
        allowed.mkdir()
        # 收口：登记必须携带显式确认（无 confirm → 403）
        r0 = self.client.post("/api/allow_dir", json={"dir": str(allowed)})
        self.assertEqual(r0.status_code, 403)
        r = self.client.post("/api/allow_dir",
                             json={"dir": str(allowed), "confirm": True})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["ok"])
        r2 = self.client.post("/api/batch/start",
                              json=self._batch_payload(str(allowed / "out")))
        self.assertEqual(r2.status_code, 200)
        self.assertIn("job_id", r2.json())

    def test_allow_nonexistent_dir_rejected(self):
        # 先过 confirm 关（403），再验证不存在目录的 400
        r0 = self.client.post("/api/allow_dir",
                              json={"dir": str(self.tmp / "no_such_dir")})
        self.assertEqual(r0.status_code, 403)
        r = self.client.post("/api/allow_dir",
                             json={"dir": str(self.tmp / "no_such_dir"),
                                   "confirm": True})
        self.assertEqual(r.status_code, 400)

    def test_platform_data_default_allowed(self):
        import cv2
        import numpy as np

        # platform_data 默认根无需登记即可作输出目录（相对路径语义不变）
        ok, _buf = cv2.imencode(".png", np.zeros((4, 4, 3), np.uint8))
        assert ok
        r = self.client.post("/api/batch/start", json=self._batch_payload(
            "t081_probe_out",
            background={"mode": "files",
                        "files": [{"name": "a.png",
                                   "b64": "iVBORw0KGgoAAAANSUhEUg=="}]}))
        self.assertEqual(r.status_code, 200)

    def test_running_cap(self):
        with mock.patch.object(self.dg, "MAX_RUNNING_JOBS", 0):
            r = self.client.post("/api/batch/start",
                                 json=self._batch_payload("output"))
        self.assertEqual(r.status_code, 429)

    def test_ttl_purge(self):
        jid = "t" + "0" * 11
        with self.dg._JOBS_LOCK:
            self.dg._JOBS[jid] = {"total": 0, "done_count": 0, "results": [],
                                  "done": True, "cancel": False,
                                  "cancelled": False, "error": None,
                                  "summary": None,
                                  "t0": time.time() - 3 * 3600}
            self.dg._purge_jobs_locked()
            self.assertNotIn(jid, self.dg._JOBS, "超 TTL 已完成作业应被清理")


# == 反代信任链 / 路径脱敏 / 产物哈希 / 容器护栏 ==
from unittest.mock import MagicMock


def _fake_request(peer, xff, trusted, has_config=True):
    """构造 deps.actual_client_ip 所需的最小 request 替身。"""
    r = MagicMock()
    r.client.host = peer
    hdrs = {}
    if xff is not None:
        hdrs["x-forwarded-for"] = xff
    r.headers.get = lambda k, d=None: hdrs.get(k, d)
    if has_config:
        cfg = MagicMock()
        cfg.trusted_proxies = trusted
        r.app.state.config = cfg
    else:
        r.app.state = MagicMock(spec=[])
    return r


class ProxyTrustChainTest(unittest.TestCase):
    """仅可信代理才采信 X-Forwarded-For；判定按实际客户端。"""

    def test_untrusted_peer_ignores_xff(self):
        """对端不可信（远端直连）：伪造 XFF 声称回环不改变判定。"""
        from xccv.service.api.deps import actual_client_ip

        r = _fake_request("203.0.113.7", "127.0.0.1",
                          ["127.0.0.1/32", "::1/128"])
        self.assertEqual(actual_client_ip(r), "203.0.113.7")

    def test_trusted_proxy_xff_peeled(self):
        """同机 nginx（127.0.0.1）+ XFF=远端：实际客户端=远端。"""
        from xccv.service.api.deps import actual_client_ip

        r = _fake_request("127.0.0.1", "203.0.113.7",
                          ["127.0.0.1/32", "::1/128"])
        self.assertEqual(actual_client_ip(r), "203.0.113.7")

    def test_trusted_proxy_no_xff_is_loopback(self):
        """代理直访（无 XFF）：对端即实际客户端（本机排障口径保留）。"""
        from xccv.service.api.deps import actual_client_ip

        r = _fake_request("127.0.0.1", None, ["127.0.0.1/32", "::1/128"])
        self.assertEqual(actual_client_ip(r), "127.0.0.1")

    def test_chained_proxies_peel_right_to_left(self):
        """多级可信代理链：从右往左剥离到首个不可信跳点。"""
        from xccv.service.api.deps import actual_client_ip

        r = _fake_request(
            "10.0.0.2", "203.0.113.7, 10.0.0.1",
            ["127.0.0.1/32", "::1/128", "10.0.0.0/24"])
        self.assertEqual(actual_client_ip(r), "203.0.113.7")

    def test_loopback_client_prefers_loopback_network(self):
        from xccv.service.api.deps import is_loopback_client

        r = _fake_request("127.0.0.1", None, ["127.0.0.1/32", "::1/128"])
        self.assertTrue(is_loopback_client(r))
        r2 = _fake_request("127.0.0.1", "127.0.0.2",
                           ["127.0.0.1/32", "::1/128"])
        self.assertTrue(is_loopback_client(r2))   # 实际客户端仍在回环网

    def test_non_loopback_remote(self):
        from xccv.service.api.deps import is_loopback_client

        r = _fake_request("127.0.0.1", "203.0.113.7",
                          ["127.0.0.1/32", "::1/128"])
        self.assertFalse(is_loopback_client(r))


class PathDesensitizeTest(unittest.TestCase):
    """对外状态列表只回文件名；流程结果 source.path 远端置空。"""

    def test_model_list_returns_filename_only(self):
        from unittest.mock import patch

        from xccv.service.core.model_manager import ModelManager

        mm = ModelManager(max_loaded=2)
        entry = MagicMock()
        entry.model_id = "m1"
        entry.alias = "a"
        entry.task = "detection"
        entry.device = "cpu"
        entry.path = r"D:\weights\secret_dir\best.pt"
        entry.params_mb = 1.0
        entry.loaded_at = 1.0
        entry.last_used = 1.0
        entry.model.score_semantics = {}
        with patch.object(mm, "_entries", {"m1": entry}):
            item = mm.list()[0]
        self.assertEqual(item["path"], "best.pt")
        self.assertNotIn("secret_dir", str(item))

    def test_flow_list_returns_filename_only(self):
        from unittest.mock import patch

        from xccv.service.core.flow_manager import FlowManager

        fm = FlowManager()
        entry = MagicMock()
        entry.flow_id = "f1"
        entry.alias = "a"
        entry.path = r"E:\flows\internal\检测流程.json"
        entry.loaded_at = 1.0
        entry.last_used = 1.0
        with patch.object(fm, "_entries", {"f1": entry}):
            item = fm.list()[0]
        self.assertEqual(item["path"], "检测流程.json")
        self.assertNotIn("internal", str(item))


class WeightHashGuardTest(unittest.TestCase):
    """下载产物哈希强校验；无哈希条目只许官方域。"""

    def _entry(self, sha256="", urls=("https://example.com/a.pt",)):
        from xccv.engine.weights.ensure_family_weights import WeightEntry

        return WeightEntry("sam", "a.pt", subpath="sam", urls=urls,
                           sha256=sha256, min_bytes=1)

    def test_sha_mismatch_deletes_and_raises(self):
        from xccv.engine.weights import ensure_family_weights as efw

        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "a.pt"
            f.write_bytes(b"tampered")
            entry = self._entry(
                sha256="3c1e81ca9b037dd39d70a014ddb9a813d6c4c4e"
                       "12555420db7eaff31689bd4e3")
            with self.assertRaises(RuntimeError) as cm:
                efw.verify_entry_hash(entry, f)
            self.assertIn("SHA-256 不匹配", str(cm.exception))
            self.assertFalse(f.exists(), "校验失败产物应删除")

    def test_sha_match_passes(self):
        import hashlib

        from xccv.engine.weights import ensure_family_weights as efw

        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "a.pt"
            f.write_bytes(b"official-bytes")
            digest = hashlib.sha256(b"official-bytes").hexdigest()
            entry = self._entry(sha256=digest)
            efw.verify_entry_hash(entry, f)   # 不抛即通过
            self.assertTrue(f.exists())

    def test_no_hash_entries_only_official_domains(self):
        from xccv.engine.weights.ensure_family_weights import WeightEntry, _is_official_url

        e = WeightEntry("sam", "x.pt",
                        urls=("https://ghfast.top/https://github.com/o/x.pt",
                              "https://github.com/o/x.pt"),
                        sha256="")   # 无指纹
        self.assertEqual(e.effective_urls,
                         ("https://github.com/o/x.pt",),
                         "无哈希条目必须剔除加速镜像")
        self.assertFalse(
            _is_official_url("https://ghfast.top/https://github.com/o/x.pt"))
        self.assertTrue(
            _is_official_url("https://dl.fbaipublicfiles.com/dino/a.pth"))

    def test_registry_all_url_entries_have_hash(self):
        """注册表契约：url 条目全部带官方指纹（CI check_weight_hashes 同口径）。"""
        from xccv.engine.weights.ensure_family_weights import entries_for

        for family in ("sam", "dino", "rcnn"):
            for e in entries_for(family):
                if e.kind == "url":
                    self.assertTrue(e.sha256,
                                    f"{family}/{e.key or e.label} 缺 sha256")


class BlobGuardTest(unittest.TestCase):
    """引擎容器坏结构拒绝（中文指引）；混淆矩阵错位拒绝。"""

    def test_short_blob_rejected(self):
        from xccv.engine.model_export import unpack_engine_blob

        with self.assertRaises(ValueError) as cm:
            unpack_engine_blob(b"XCVE\x01\x02")
        self.assertIn("重新导出", str(cm.exception))

    def test_oversized_meta_rejected(self):
        import struct as st

        from xccv.engine.model_export import unpack_engine_blob

        payload = b"XCVE" + st.pack("<II", 99 * 1024 * 1024, 0) + b"{}"
        with self.assertRaises(ValueError) as cm:
            unpack_engine_blob(payload)
        self.assertIn("元数据长度异常", str(cm.exception))

    def test_confusion_matrix_misaligned_rejected(self):
        from xccv.engine.metrics.detection import detection_confusion_matrix

        gt = [{"boxes": [[0, 0, 10, 10]], "labels": [0]}]
        pred = [{"boxes": [[0, 0, 10, 10]], "labels": [0]},
                {"boxes": [[1, 1, 9, 9]], "labels": [0]}]
        with self.assertRaises(ValueError) as cm:
            detection_confusion_matrix(gt, pred, 2)
        self.assertIn("错位", str(cm.exception))

    def test_model_refs_public_api(self):
        from xccv.engine.flow_package import MODEL_PARAM_KEYS, model_refs

        node = {"properties": {MODEL_PARAM_KEYS[0]: r"D:\a\b.pt"}}
        self.assertEqual(model_refs(node), [(MODEL_PARAM_KEYS[0], r"D:\a\b.pt")])


# == 并发治理 / 崩溃自愈 ==
class LruOffLockTest(unittest.TestCase):
    """LRU 淘汰 = 锁内摘表 + 锁外重清理（池锁不再被秒级 gc 阻塞）。"""

    def test_unload_releases_outside_pool_lock(self):
        from unittest.mock import patch

        from xccv.service.core.model_manager import ModelManager

        mm = ModelManager(max_loaded=4)
        entry = MagicMock()   # dataclass 字段不在类 dir，不能用 spec
        entry.model_id = "m1"
        entry.model = object()
        entry.lock = threading.Lock()
        with patch.object(mm, "_entries", {"m1": entry}):
            released = []
            with patch.object(mm, "_release_entry",
                              side_effect=lambda e: released.append(e.model_id)):
                ok = mm.unload("m1")
        self.assertTrue(ok)
        self.assertEqual(released, ["m1"], "重清理应在锁外执行")
        self.assertEqual(mm._entries, {})

    def test_load_lru_eviction_two_phase(self):
        """驻留满后 load：旧条目锁内摘表、锁外清理（两段式）。"""
        from unittest.mock import MagicMock, patch

        from xccv.service.core import model_manager as mm_mod
        from xccv.service.core.model_manager import ModelManager

        mm = ModelManager(max_loaded=1)
        old = MagicMock()   # dataclass 字段不在类 dir，不能用 spec
        old.model_id = "old"
        old.path = str(Path("old.pt").resolve())
        old.last_used = 1.0
        old.lock = threading.Lock()
        with patch.object(mm, "_entries", {"old": old}), \
                patch("xccv.engine.models.registry.load_model") as reg:
            reg.return_value = MagicMock(
                task=MagicMock(value="detection"), classes=[], device="cpu",
                meta={}, train_input=0)
            calls_during_lock = []

            def spy(e):
                if mm._lock._is_owned():   # RLock：仅当前线程持有视为"锁内"
                    calls_during_lock.append(e.model_id)

            with patch.object(mm, "_release_entry", side_effect=spy), \
                    patch.object(mm_mod, "_estimate_params_mb",
                                 return_value=1.0), \
                    patch.object(mm_mod, "_vram_line", return_value=""):
                mm.load("x.pt", device="cpu")
            self.assertEqual(calls_during_lock, [],
                             "重清理不得发生在池锁内")
            self.assertNotIn("old", mm._entries, "旧条目已摘表")


class RunContextRevisionCacheTest(unittest.TestCase):
    """revision 治理：共享键值变化 → 代数 +1 且缓存代清（杜绝死键滞留）。"""

    def test_revision_bump_clears_stale_cache(self):
        from xccv.engine.flow.node_base import RunContext

        ctx = RunContext()
        ctx.cache_set(("a", 0), {"x": 1})
        self.assertIsNotNone(ctx.cache_get(("a", 0)))
        ctx.set("k", "v1")                     # 新键：代 +1，缓存清
        self.assertIsNone(ctx.cache_get(("a", 0)),
                          "代更后旧代条目必须清空（不滞留死键）")
        # 幂等写入：代不变、缓存保留
        ctx.cache_set(("b", 0), {"y": 2})
        ctx.set("k", "v1")
        self.assertIsNotNone(ctx.cache_get(("b", 0)))


class RuntimeCrashRecoveryTest(unittest.TestCase):
    """运行期崩溃自愈——计数自动重启，超限停止并人工指引。"""

    def _page(self):
        from PyQt5.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        self.addCleanup(app.processEvents)
        from xccv.deploy_platform import ServicePanel

        page = ServicePanel()
        self.addCleanup(page.deleteLater)
        return page

    def test_crash_counts_and_restarts_with_limit(self):
        from unittest.mock import MagicMock, patch

        page = self._page()
        dead = MagicMock()
        dead.poll.return_value = 1   # 进程已退出
        with patch.object(page, "_start_service") as restart, \
                patch("xccv.deploy_platform._service_log_tail",
                      return_value="(log tail)"):
            page._proc = dead
            page._apply_poll(False, True)
            self.assertEqual(page._crash_count, 1)
            self.assertEqual(restart.call_count, 1, "第 1 次崩溃应自动重启")
            self.assertIn("已自动重启", page.tip_label.text())
            for _ in range(2):   # 第 2、3 次仍自愈
                page._proc = dead
                page._apply_poll(False, True)
            self.assertEqual(restart.call_count, 3)
            # 第 4 次：超限不再重启，转人工指引
            page._proc = dead
            page._apply_poll(False, True)
            self.assertEqual(restart.call_count, 3)
            self.assertIn("已停止自动重启", page.tip_label.text())
        # 服务恢复运行 → 计数清零
        page._crash_count = 2
        page._proc = None
        page._apply_poll(True, False)
        self.assertEqual(page._crash_count, 0)

    def test_stopping_or_starting_not_counted(self):
        from unittest.mock import MagicMock, patch

        page = self._page()
        dead = MagicMock()
        dead.poll.return_value = 1
        with patch.object(page, "_start_service") as restart:
            page._proc = dead
            page._service_stopping = True
            page._apply_poll(False, True)
            self.assertEqual(page._crash_count, 0, "主动停止不算崩溃")
            self.assertEqual(restart.call_count, 0)
            page._service_stopping = False
            page._watchdog_left = 5   # 启动看门狗期（首启未就绪）
            page._apply_poll(False, True)
            self.assertEqual(page._crash_count, 0, "启动期不算运行期崩溃")
            self.assertEqual(restart.call_count, 0)


if __name__ == '__main__':
    unittest.main()
