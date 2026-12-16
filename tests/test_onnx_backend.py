"""ONNX CPU 后端回归：分类精度对齐、元数据校验、检测插件解码。

覆盖 ONNX Runtime 分类后端（含精度对齐）与通用 ONNX 检测插件：
- 分类：真实分类权重导出的 .onnx 与 torch 原生推理逐类概率对齐（≤1e-4）；
- 元数据：内嵌 xccv.* / sidecar / 缺元数据错误 / onnxruntime 缺失降级；
- 插件：清单校验、三种输出格式解码、letterbox 坐标还原、NMS、自动发现。
"""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

try:
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
    import torch
    _HAS_ONNX = True
except Exception:  # noqa: BLE001 - optional deps missing → skip module
    _HAS_ONNX = False


def _write_const_onnx(path: Path, values: np.ndarray, *, out_name: str = "output",
                      input_shape=(1, 3, 64, 64)) -> None:
    """写一个忽略输入的常量输出 ONNX 模型（用于确定性解码测试）。"""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    arr = np.asarray(values, dtype=np.float32)
    inp = helper.make_tensor_value_info(
        "images", TensorProto.FLOAT, list(input_shape))
    out = helper.make_tensor_value_info(
        out_name, TensorProto.FLOAT, list(arr.shape))
    aux = helper.make_tensor_value_info("aux", TensorProto.FLOAT, [1])
    tensor = numpy_helper.from_array(arr, name="const_out")
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["aux"], axes=[1, 2, 3],
                         keepdims=0),
        helper.make_node("Constant", [], [out_name], value=tensor),
    ]
    graph = helper.make_graph(nodes, "test_graph", [inp], [out, aux])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))


def _plugin_sidecar(onnx_path: Path, spec: dict) -> Path:
    path = onnx_path.with_name(onnx_path.name + ".json")
    path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    return path


@unittest.skipUnless(_HAS_ONNX, "需要 onnx / onnxruntime / torch")
class OnnxClassifierParityTest(unittest.TestCase):
    """分类 ONNX 后端与 torch 原生推理概率对齐（分类先行精度断言）。"""

    @classmethod
    def setUpClass(cls):
        from xccv.engine.models.classifier import ClassifierModel

        cls._td = tempfile.TemporaryDirectory()
        cls.root = Path(cls._td.name)
        torch.manual_seed(7)
        m = ClassifierModel("mobilenet_v3_small", 3, "cpu", use_pretrained=False)
        state = {k: v.detach().clone() for k, v in m.net.state_dict().items()}
        cls.ckpt = {
            "format": "xccv-classifier", "arch": "mobilenet_v3_small",
            "classes": ["cat", "dog", "bird"], "image_size": 64,
            "industrial_opt": False, "color_mode": "color", "state_dict": state,
        }
        cls.pt = cls.root / "clf.pt"
        torch.save(cls.ckpt, cls.pt)
        cls.onnx_path = cls.root / "clf.onnx"
        from xccv.engine.onnx_runtime import export_onnx_classifier

        cls.export_info = export_onnx_classifier(cls.pt, cls.onnx_path)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def _assert_parity(self, ckpt_path: Path, onnx_path: Path):
        from xccv.engine import onnx_runtime
        from xccv.engine.models import load_model
        from xccv.engine.models.registry import load_model as registry_load

        ref = registry_load(ckpt_path, device="cpu")
        onx = load_model(onnx_path, device="cpu")
        self.assertIsInstance(onx, onnx_runtime.OnnxClassifierModel)
        self.assertEqual(onx.classes, ["cat", "dog", "bird"])
        self.assertEqual(onx.num_classes, 3)
        self.assertEqual(onx.task.value, "classification")
        self.assertEqual(onx.score_semantics["key"], "prob")
        rng = np.random.default_rng(11)
        img = rng.integers(0, 256, size=(90, 130, 3), dtype=np.uint8)
        p_ref = ref.predict(img)
        p_onx = onx.predict(img)
        self.assertEqual(p_ref.labels, p_onx.labels)
        self.assertEqual(len(p_ref.probs), len(p_onx.probs))
        diff = max(abs(a - b) for a, b in zip(p_ref.probs, p_onx.probs))
        self.assertLess(diff, 1e-4, f"概率最大偏差 {diff}")
        self.assertAlmostEqual(p_onx.scores[0], p_onx.probs[p_onx.labels[0]],
                               places=6)

    def test_export_info_and_classifier_parity(self):
        self.assertEqual(self.export_info["kind"], "torch")
        self.assertEqual(Path(self.export_info["dst"]), self.onnx_path)
        self._assert_parity(self.pt, self.onnx_path)

    def test_gray_color_mode_parity(self):
        gray_ckpt = dict(self.ckpt, color_mode="gray")
        pt = self.root / "clf_gray.pt"
        torch.save(gray_ckpt, pt)
        onnx_path = self.root / "clf_gray.onnx"
        from xccv.engine.onnx_runtime import export_onnx_classifier

        export_onnx_classifier(pt, onnx_path)
        self._assert_parity(pt, onnx_path)

    def test_sidecar_metadata_without_embedded_props(self):
        import onnx

        from xccv.engine import onnx_runtime
        from xccv.engine.models import load_model

        model = onnx.load(str(self.onnx_path), load_external_data=False)
        del model.metadata_props[:]
        bare = self.root / "clf_bare.onnx"
        onnx.save(model, str(bare))
        with self.assertRaises(ValueError):
            load_model(bare, device="cpu")
        sidecar = bare.with_name(bare.name + ".json")
        sidecar.write_text(json.dumps({
            "kind": "classifier", "classes": ["cat", "dog", "bird"],
            "image_size": 64}), encoding="utf-8")
        loaded = load_model(bare, device="cpu")
        self.assertIsInstance(loaded, onnx_runtime.OnnxClassifierModel)
        self.assertEqual(loaded.classes, ["cat", "dog", "bird"])

    def test_missing_runtime_raises_clear_error(self):
        from xccv.engine import onnx_runtime

        with mock.patch.object(onnx_runtime, "onnxruntime_available",
                               return_value=False), \
                self.assertRaises(onnx_runtime.OnnxUnavailableError) as ctx:
            onnx_runtime.load_onnx_model(self.onnx_path)
        self.assertIn("onnxruntime", str(ctx.exception))

    def test_export_onnx_model_dispatches_classifier(self):
        from xccv.engine import onnx_runtime

        out = self.root / "clf_dispatch.onnx"
        info = onnx_runtime.export_onnx_model(self.pt, out)
        self.assertEqual(Path(info["dst"]), out)
        self.assertTrue(out.is_file())
        self.assertEqual(onnx_runtime.read_onnx_metadata(out)["kind"],
                         "classifier")

    def test_export_onnx_model_rejects_unsupported_family(self):
        from xccv.engine import onnx_runtime

        dummy = self.root / "dummy.pt"
        dummy.write_bytes(b"x")
        with mock.patch("xccv.engine.models.registry.load_model",
                        return_value=SimpleNamespace()), \
                self.assertRaises(RuntimeError):
            onnx_runtime.export_onnx_model(dummy, self.root / "d.onnx")


@unittest.skipUnless(_HAS_ONNX, "需要 onnx / onnxruntime / torch")
class OnnxDetectPluginDecodeTest(unittest.TestCase):
    """检测插件：清单校验 + 三种输出格式解码 + letterbox/NMS/自动发现。"""

    @staticmethod
    def _base_spec(fmt: str, **out_over):
        out = {"format": fmt, "name": "output", "conf_threshold": 0.25,
               "iou_threshold": 0.45}
        out.update(out_over)
        return {
            "schema": 1, "id": "demo_plugin", "name": "演示插件",
            "task": "detection", "classes": ["scratch", "stain"],
            "input": {"size": [64, 64], "layout": "NCHW", "color": "rgb",
                      "resize": "letterbox", "scale": 1.0 / 255.0,
                      "mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0],
                      "pad_value": 114},
            "output": out,
        }

    def test_yolov8_letterbox_nms_and_sidecar(self):
        from xccv.engine import onnx_runtime

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            onnx_path = root / "det_v8.onnx"
            arr = np.zeros((1, 6, 2), dtype=np.float32)
            arr[0, :, 0] = [32.0, 32.0, 20.0, 10.0, 0.9, 0.1]
            arr[0, :, 1] = [34.0, 33.0, 20.0, 10.0, 0.8, 0.2]
            _write_const_onnx(onnx_path, arr)
            _plugin_sidecar(onnx_path, self._base_spec("yolov8"))
            model = onnx_runtime.load_onnx_model(onnx_path)
            self.assertEqual(model.task.value, "detection")
            self.assertEqual(model.classes, ["scratch", "stain"])
            img = np.zeros((64, 128, 3), dtype=np.uint8)
            pred = model.predict(img, conf=0.5, iou=0.2)
            self.assertEqual(pred.labels, [0])
            self.assertAlmostEqual(pred.scores[0], 0.9, places=5)
            # 128x64 原图 letterbox 到 64x64：scale=0.5，top=16
            box = pred.boxes[0]
            self.assertTrue(math.isclose(box[0], 44.0, abs_tol=0.05), box)
            self.assertTrue(math.isclose(box[1], 22.0, abs_tol=0.05), box)
            self.assertTrue(math.isclose(box[2], 84.0, abs_tol=0.05), box)
            self.assertTrue(math.isclose(box[3], 42.0, abs_tol=0.05), box)

    def test_yolov5_objectness_scores(self):
        from xccv.engine import onnx_runtime

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            onnx_path = root / "det_v5.onnx"
            arr = np.zeros((1, 2, 7), dtype=np.float32)
            arr[0, 0] = [10.0, 10.0, 8.0, 8.0, 0.9, 0.8, 0.2]
            arr[0, 1] = [50.0, 50.0, 8.0, 8.0, 0.5, 0.1, 0.99]
            _write_const_onnx(onnx_path, arr)
            spec = self._base_spec("yolov5", conf_threshold=0.3)
            spec["input"]["resize"] = "stretch"
            _plugin_sidecar(onnx_path, spec)
            model = onnx_runtime.load_onnx_model(onnx_path)
            img = np.zeros((64, 64, 3), dtype=np.uint8)
            pred = model.predict(img, conf=0.4, iou=0.5)
            self.assertEqual(pred.labels, [0, 1])
            self.assertAlmostEqual(pred.scores[0], 0.72, places=5)
            self.assertAlmostEqual(pred.scores[1], 0.495, places=5)
            self.assertEqual(pred.boxes[0], [6.0, 6.0, 14.0, 14.0])
            self.assertEqual(pred.boxes[1], [46.0, 46.0, 54.0, 54.0])

    def test_end2end_and_normalized_box_scale(self):
        from xccv.engine import onnx_runtime

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            onnx_path = root / "det_e2e.onnx"
            arr = np.zeros((1, 2, 6), dtype=np.float32)
            arr[0, 0] = [10, 10, 20, 20, 0.9, 0]
            arr[0, 1] = [30, 30, 50, 50, 0.8, 1]
            _write_const_onnx(onnx_path, arr)
            _plugin_sidecar(onnx_path, self._base_spec("end2end"))
            model = onnx_runtime.load_onnx_model(onnx_path)
            img = np.zeros((64, 64, 3), dtype=np.uint8)
            pred = model.predict(img, conf=0.5, iou=0.2)
            self.assertEqual(pred.labels, [0, 1])
            self.assertEqual(pred.boxes, [[10.0, 10.0, 20.0, 20.0],
                                          [30.0, 30.0, 50.0, 50.0]])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            onnx_path = root / "det_norm.onnx"
            arr = np.zeros((1, 1, 6), dtype=np.float32)
            arr[0, 0] = [0.1, 0.2, 0.5, 0.6, 0.95, 1]
            _write_const_onnx(onnx_path, arr)
            spec = self._base_spec("end2end", box_scale="normalized")
            _plugin_sidecar(onnx_path, spec)
            model = onnx_runtime.load_onnx_model(onnx_path)
            img = np.zeros((64, 64, 3), dtype=np.uint8)
            pred = model.predict(img, conf=0.5, iou=0.5)
            self.assertEqual(pred.labels, [1])
            self.assertAlmostEqual(pred.boxes[0][0], 6.4, places=3)
            self.assertAlmostEqual(pred.boxes[0][1], 12.8, places=3)
            self.assertAlmostEqual(pred.boxes[0][2], 32.0, places=3)
            self.assertAlmostEqual(pred.boxes[0][3], 38.4, places=3)

    def test_embedded_detection_metadata_self_describing(self):
        from xccv.engine import onnx_runtime

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            onnx_path = root / "embedded_det.onnx"
            arr = np.zeros((1, 1, 6), dtype=np.float32)
            arr[0, 0] = [10, 10, 20, 20, 0.9, 0]
            _write_const_onnx(onnx_path, arr)
            meta = onnx_runtime._detection_meta(["scratch", "stain"], (64, 64))
            meta["output"]["format"] = "end2end"
            onnx_runtime.write_onnx_metadata(onnx_path, meta)
            model = onnx_runtime.load_onnx_model(onnx_path, plugin_dirs=[])
            self.assertEqual(model.classes, ["scratch", "stain"])
            self.assertEqual(model.plugin_id, "xccv_yolo_onnx")
            pred = model.predict(np.zeros((64, 64, 3), np.uint8),
                                 conf=0.5, iou=0.5)
            self.assertEqual(pred.labels, [0])
            self.assertAlmostEqual(pred.scores[0], 0.9, places=5)

    def test_yolo_onnx_export_embeds_self_describing_metadata(self):
        from xccv.engine import onnx_runtime

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            generated = root / "generated.onnx"
            arr = np.zeros((1, 5, 1), dtype=np.float32)
            arr[0, :, 0] = [32.0, 32.0, 20.0, 10.0, 0.9]
            _write_const_onnx(generated, arr, input_shape=(1, 3, 64, 64))
            fake_yolo = mock.Mock()
            fake_yolo.export.return_value = str(generated)
            model = SimpleNamespace(classes=["defect"], color_mode="color",
                                    arch="yolo11n", size="yolo11n")
            dst = root / "best.onnx"
            with mock.patch("ultralytics.YOLO", return_value=fake_yolo):
                info = onnx_runtime._export_yolo_onnx(
                    root / "best.pt", dst, 64, model)
            self.assertEqual(info["kind"], "yolo")
            self.assertTrue(dst.is_file())
            meta = onnx_runtime.read_onnx_metadata(dst)
            self.assertEqual(meta["kind"], "detection")
            self.assertEqual(meta["classes"], ["defect"])
            self.assertEqual(meta["input"]["size"], [64, 64])
            loaded = onnx_runtime.load_onnx_model(dst, plugin_dirs=[])
            pred = loaded.predict(np.zeros((64, 64, 3), np.uint8),
                                  conf=0.5, iou=0.5)
            self.assertEqual(pred.labels, [0])
            self.assertAlmostEqual(pred.scores[0], 0.9, places=5)

    def test_plugin_dir_discovery_without_sidecar(self):
        from xccv.engine import onnx_runtime

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plugin_dir = root / "onnx_plugins"
            plugin_dir.mkdir()
            onnx_path = plugin_dir / "custom_det.onnx"
            arr = np.zeros((1, 1, 6), dtype=np.float32)
            arr[0, 0] = [10, 10, 20, 20, 0.9, 0]
            _write_const_onnx(onnx_path, arr)
            manifest = self._base_spec("end2end")
            manifest["model"] = "custom_det.onnx"
            (plugin_dir / "custom.json").write_text(
                json.dumps(manifest), encoding="utf-8")
            model = onnx_runtime.load_onnx_model(
                onnx_path, plugin_dirs=[plugin_dir])
            self.assertEqual(model.plugin_id, "demo_plugin")
            img = np.zeros((64, 64, 3), dtype=np.uint8)
            pred = model.predict(img, conf=0.5, iou=0.5)
            self.assertEqual(pred.labels, [0])
            self.assertAlmostEqual(pred.scores[0], 0.9, places=5)


class OnnxPluginManifestTest(unittest.TestCase):
    """插件清单校验：必填/非法值/路径穿越均给出明确错误。"""

    def test_bad_manifest_rejected(self):
        from xccv.engine.models import onnx_plugins

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            errs = onnx_plugins.validate_plugin(None)
            self.assertTrue(errs)
            bad = {
                "schema": 99, "id": "Bad-ID", "task": "classification",
                "classes": [], "model": "../evil.onnx",
                "input": {"size": [0, 10], "layout": "XYZ", "color": "cmyk",
                          "resize": "nearest", "scale": -1, "std": [0, 0, 0]},
                "output": {"format": "ssd", "conf_threshold": 2,
                           "iou_threshold": 0, "box_scale": "bad"},
            }
            msgs = onnx_plugins.validate_plugin(bad, root)
            joined = "；".join(msgs)
            for needle in ("schema", "id", "task", "classes", "model"):
                self.assertIn(needle, joined)
            self.assertGreaterEqual(len(msgs), 8)

    def test_valid_manifest_builds_spec(self):
        from xccv.engine.models import onnx_plugins

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = {
                "schema": 1, "id": "defect_v2", "name": "缺陷检测",
                "task": "detection", "model": "det/model.onnx",
                "classes": ["a", "b"],
                "input": {"size": 320, "resize": "stretch"},
                "output": {"format": "yolov8"},
            }
            spec = onnx_plugins.build_spec(data, root)
            self.assertEqual(spec.id, "defect_v2")
            self.assertEqual(spec.input["size"], (320, 320))
            self.assertEqual(spec.input["layout"], "NCHW")
            self.assertEqual(spec.output["conf_threshold"], 0.25)
            self.assertEqual(spec.model, (root / "det" / "model.onnx").resolve())


if __name__ == "__main__":
    unittest.main()
