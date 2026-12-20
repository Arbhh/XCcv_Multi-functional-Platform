"""架构收口回归：修复锁 + ML 迁出新契约（纯逻辑，零 torch）。

- detection_flow.load_flow 坏 JSON 分支返回 None（不再 UnboundLocalError）；
- dataset/tiling._boxes_of 的 bbox 取值不再被无条件覆盖；
- infer_worker 排队合并回小写 "superseded"（与 bridge 判定一致）；
- platform_entry 语言重建排除表键名 csharp_test；
- ML 迁出：掩码 packbits 往返、SAM 掩码载荷往返、会话 worker 归属、
  requirements 壳层组零 ML、setup_env 壳层缺省与服务引擎解释器拉起、
  冻结页基线在位且守卫通过。
"""

from __future__ import annotations

import base64
import json
import queue as qmod
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


class LoadFlowBadJsonTest(unittest.TestCase):
    """坏 JSON 流程文件按「未配置」处理返回 None，不再崩溃。"""

    def test_bad_json_returns_none(self):
        from xccv.engine.detection_flow import load_flow

        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "检出流程.json"
            bad.write_text("{这不是合法 JSON", encoding="utf-8")
            self.assertIsNone(load_flow(bad))

    def test_missing_file_returns_none(self):
        from xccv.engine.detection_flow import load_flow

        self.assertIsNone(load_flow(Path("Z:/不存在的目录/检出流程.json")))


class TilingBboxTest(unittest.TestCase):
    """bbox-only 形状（无 points）按 bbox 推框——调试残留覆盖已移除。"""

    def test_bbox_only_shape_used(self):
        from xccv.engine.dataset.tiling import _boxes_of

        shape = type("S", (), {"bbox": (10.0, 20.0, 30.0, 40.0)})()
        sample = type("Sample", (), {"shapes": [shape]})()
        boxes = _boxes_of(sample)
        self.assertEqual(len(boxes), 1)
        x1, y1, x2, y2 = boxes[0]
        self.assertAlmostEqual(x1, 10.0)
        self.assertAlmostEqual(y1, 20.0)
        self.assertAlmostEqual(x2, 30.0)
        self.assertAlmostEqual(y2, 40.0)

    def test_points_fallback_still_works(self):
        from xccv.engine.dataset.tiling import _boxes_of

        shape = type("S", (), {"points": [(1, 2), (8, 9)]})()
        sample = type("Sample", (), {"shapes": [shape]})()
        boxes = _boxes_of(sample)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(tuple(boxes[0]), (1.0, 2.0, 8.0, 9.0))


class SupersededCaseTest(unittest.TestCase):
    """worker 侧排队合并的作废类型与 bridge 判定同为小写 superseded。"""

    def test_merge_emits_lowercase_superseded(self):
        from xccv.jobs.workers import infer_worker as iw
        from xccv.jobs.workers.control import ControlReader

        q = qmod.Queue()
        for rid in ("a", "b"):
            q.put({"cmd": "predict", "id": rid})
        events: list = []
        orig = iw.emit
        iw.emit = lambda **kw: events.append(kw)
        try:
            got = iw._next_request(q, ControlReader(lambda o: None))
        finally:
            iw.emit = orig
        self.assertEqual(got.get("id"), "a")
        types = [e.get("error", {}).get("type")
                 for e in events if not e.get("ok")]
        self.assertIn("superseded", types)
        self.assertNotIn("Superseded", types)

    def test_source_level_case_lock(self):
        worker = (REPO / "xccv" / "jobs" / "workers" / "infer_worker.py"
                  ).read_text(encoding="utf-8")
        self.assertIn('"type": "superseded"', worker)
        self.assertNotIn('"type": "Superseded"', worker)
        bridge = (REPO / "xccv" / "bridge" / "handlers" / "testing.py"
                  ).read_text(encoding="utf-8")
        self.assertIn('"superseded"', bridge)


class PlatformKeyTest(unittest.TestCase):
    """语言重建排除表与部署族实际单实例键一致（csharp_test）。"""

    def test_exclusion_list_uses_real_key(self):
        src = (REPO / "xccv" / "platform_entry.py").read_text(encoding="utf-8")
        self.assertIn('("deploy", "model_load", "csharp_test", "defectgen")',
                      src)
        launcher = (REPO / "xccv" / "launcher.py").read_text(encoding="utf-8")
        self.assertIn('"csharp_test"', launcher)


class RemoteContractTest(unittest.TestCase):
    """ML 迁出通道的纯逻辑契约。"""

    def test_flow_infer_mask_packbits_roundtrip(self):
        from xccv.sessions.flow_infer import _unpack_masks

        mask = np.zeros((37, 51), dtype=bool)
        mask[5:20, 7:40] = True
        packed = {
            "h": mask.shape[0], "w": mask.shape[1],
            "b64": base64.b64encode(
                np.packbits(mask, bitorder="big").tobytes()).decode("ascii")}
        out = _unpack_masks([packed])
        self.assertIsNotNone(out)
        self.assertTrue(np.array_equal(out[0], mask))

    def test_sam_annotation_payload_roundtrip(self):
        import cv2

        from xccv.annotation.sam_session import annotation_from_payload

        mask = np.zeros((24, 32), dtype=bool)
        mask[4:16, 6:28] = True
        ok, buf = cv2.imencode(".png",
                               np.ascontiguousarray(mask.astype(np.uint8) * 255))
        self.assertTrue(ok)
        ann = annotation_from_payload({"annotations": [{
            "mask_png": base64.b64encode(buf.tobytes()).decode("ascii"),
            "bbox": [4.0, 6.0, 15.0, 27.0], "score": 0.8731}]})
        self.assertIsNotNone(ann)
        self.assertTrue(np.array_equal(ann.mask, mask))
        self.assertEqual((ann.bounding_box.ymin, ann.bounding_box.xmin,
                          ann.bounding_box.ymax, ann.bounding_box.xmax),
                         (4.0, 6.0, 15.0, 27.0))
        self.assertAlmostEqual(ann.score, 0.8731)

    def test_worker_sessions_routing(self):
        from xccv.annotation.anno_session import AnnoSession
        from xccv.annotation.sam_session import SamSession
        from xccv.sessions.flow_infer import FlowInferSession
        from xccv.sessions.infer import InferSession

        for cls, kind, mod in (
                (SamSession, "sam", "xccv.annotation.sam_worker"),
                (AnnoSession, "annotate", "xccv.annotation.anno_worker"),
                (FlowInferSession, "flowinfer",
                 "xccv.jobs.workers.infer_worker")):
            self.assertTrue(issubclass(cls, InferSession))
            self.assertEqual(cls.task_kind, kind)
            self.assertEqual(cls.worker_module, mod)
        self.assertTrue(hasattr(InferSession, "gen"))


class ShellNoTorchSetupTest(unittest.TestCase):
    """壳层去 torch 的安装与接线口径。"""

    def test_requirements_shell_group_has_no_ml(self):
        req = (REPO / "requirements.txt").read_text(encoding="utf-8")
        import re

        for pkg in ("torch", "torchvision", "ultralytics", "onnxruntime",
                    "torch-pruning", "timm", "anomalib", "transformers",
                    "scikit-learn", "scikit-image"):
            self.assertIsNone(
                re.search(rf"(?m)^\s*{re.escape(pkg)}\s*[=<>~!]", req),
                f"壳层组不应包含 {pkg}")
        eng = (REPO / "requirements-engine.txt").read_text(encoding="utf-8")
        self.assertIn("ultralytics==8.4.7", eng)
        self.assertIn("torch==2.7.1", eng)
        self.assertIn("torchvision==0.22.1", eng)

    def test_setup_env_defaults_and_service_spawn(self):
        setup = (REPO / "tools" / "setup_env.py").read_text(encoding="utf-8")
        self.assertIn('default="venv-shell"', setup)
        self.assertIn("with_torch=False", setup)
        deploy = (REPO / "xccv" / "deploy_platform.py").read_text(
            encoding="utf-8")
        self.assertIn("engine_python(), \"-c\"", deploy)

    def test_us023_frozen_pages_registry_valid(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "policy_lint", REPO / "tools" / "policy_lint.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        reg = json.loads((REPO / "tools" / "frozen_pages.json")
                         .read_text(encoding="utf-8"))
        pages = reg.get("pages") or {}
        self.assertIn("xccv/testing/testing_window.py", pages)
        self.assertIn("xccv/annotation/annotator_window.py", pages)
        self.assertEqual(mod.check_frozen_pages(), [])


if __name__ == "__main__":
    unittest.main()
