"""模型种类跨平台适配批（V0.8.8 追加修复批）行为锁。

覆盖：异常检测 z 分数不再误导出 classifications、检出过滤链保留图像分/
OCR 文本、分块推理仅检测模型、YOLO-cls 权重可预测、流程 AI 节点扩
anomaly/ocr、阈值流程按任务路由、训练终值指标合并、数据集扫描容错、
异常检测 OK 目录告警与体检条目。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest import mock

import numpy as np

from tests.synthetic import imwrite_unicode


def _pred(**kw):
    from xccv.engine.models.prediction import Prediction

    return Prediction(**kw)


class ResultJsonAnomalyGateTest(unittest.TestCase):
    """anomaly 的 probs=[图像 z] 是图像级分数而非类别概率——不得进 classifications。"""

    def test_anomaly_with_boxes_exports_detections_only(self):
        from xccv.engine.result_json import build_result_json

        pred = _pred(labels=[0, 0], scores=[3.2, 1.1],
                     boxes=[[0, 0, 10, 10], [5, 5, 20, 20]], probs=[2.5])
        j = build_result_json(task="anomaly", source={"file": "a.png", "path": ""},
                              prediction=pred, classes=["异常"])
        self.assertEqual(j["classifications"], [],
                         "z 分数被误导出为 classifications（回归）")
        self.assertEqual(len(j["detections"]), 2)
        self.assertEqual(j["image_score"], 2.5)

    def test_anomaly_zero_box_still_image_score(self):
        from xccv.engine.result_json import build_result_json

        pred = _pred(labels=[], scores=[], boxes=[], probs=[0.8])
        j = build_result_json(task="anomaly", source={"file": "a.png", "path": ""},
                              prediction=pred, classes=["异常"])
        self.assertEqual(j["classifications"], [])
        self.assertEqual(j["detections"], [])
        self.assertEqual(j["image_score"], 0.8)

    def test_classification_path_unaffected(self):
        from xccv.engine.result_json import build_result_json

        pred = _pred(labels=[1], scores=[0.7], boxes=[], probs=[0.3, 0.7])
        j = build_result_json(task="classification",
                              source={"file": "a.png", "path": ""},
                              prediction=pred, classes=["a", "b"])
        self.assertEqual(len(j["classifications"]), 2)
        self.assertEqual(j["detections"], [])


class ApplyFlowPreserveFieldsTest(unittest.TestCase):
    """检出过滤链重建 Prediction 时保留图像级 probs 与逐框 texts。"""

    FLOW: ClassVar[dict] = {"nodes": [
        {"op": "confidence", "params": {"min": 1.0}},
    ]}

    def test_anomaly_image_score_survives_filter(self):
        from xccv.engine.detection_flow import apply_flow

        pred = _pred(labels=[0], scores=[3.0], boxes=[[0, 0, 10, 10]], probs=[2.5])
        out, _info = apply_flow(pred, (40, 40), self.FLOW)
        self.assertEqual(out.probs, [2.5], "过滤链丢图像分（回归）")
        self.assertEqual(len(out.boxes), 1)

    def test_ocr_texts_subset_alignment(self):
        from xccv.engine.detection_flow import apply_flow

        pred = _pred(labels=[0, 0], scores=[5.0, 0.2],
                     boxes=[[0, 0, 10, 10], [20, 20, 30, 30]],
                     texts=["A-100", "B-200"])
        out, info = apply_flow(pred, (40, 40), self.FLOW)
        self.assertEqual(out.texts, ["A-100"], "texts 未随框子集对齐")
        removed = info["removed_prediction"]
        self.assertEqual(getattr(removed, "texts", None), ["B-200"])

    def test_detection_without_fields_unchanged(self):
        from xccv.engine.detection_flow import apply_flow

        pred = _pred(labels=[1], scores=[0.9], boxes=[[0, 0, 5, 5]])
        out, _info = apply_flow(pred, (40, 40), self.FLOW)
        self.assertIsNone(out.probs)
        self.assertIsNone(out.texts)


class TiledGuardTest(unittest.TestCase):
    """分块推理仅检测模型：非检测任务回退整图（此前掩码/图像分/文本被静默丢弃）。"""

    def _session(self, task: str):
        from xccv.jobs.workers.infer_worker import _Session

        s = _Session.__new__(_Session)
        s.model = None
        s.task = task
        return s

    def test_non_detection_skips_tiled(self):
        from unittest.mock import patch

        import xccv.engine.tiled_infer as ti

        calls = {"plain": 0, "tiled": 0}

        class _Stub:
            def predict(self, image, conf=0.25, iou=0.45):
                calls["plain"] += 1
                return _pred()

        s = self._session("anomaly")
        s.model = _Stub()

        def _fake(*a, **k):
            calls["tiled"] += 1
            return _pred()

        with patch.object(ti, "tiled_predict", _fake):
            s._run_model(np.zeros((8, 8, 3), np.uint8), 0.25, 0.2, True)
        self.assertEqual(calls["plain"], 1)
        self.assertEqual(calls["tiled"], 0, "非检测任务不得走分块推理")

    def test_detection_keeps_tiled(self):
        from unittest.mock import patch

        import xccv.engine.tiled_infer as ti

        calls = {"tiled": 0}

        def _fake(model, image, conf=0.25, iou=0.2):
            calls["tiled"] += 1
            return _pred()

        s = self._session("detection")
        with patch.object(ti, "tiled_predict", _fake):
            s._run_model(np.zeros((8, 8, 3), np.uint8), 0.25, 0.2, True)
        self.assertEqual(calls["tiled"], 1)


class TiledNmsOrderTest(unittest.TestCase):
    """分块 NMS 输出保持置信度降序（与整图 NMS 口径一致）。"""

    def test_mask_pasted_at_tile_offset(self):
        """分块掩码按所属 tile 偏移整幅贴回原图（回归：切片宽度写错变空切片）。"""
        from xccv.engine.tiled_infer import tiled_predict

        class _Stub:
            def predict(self, image, conf=0.25, iou=0.45):
                h, w = image.shape[:2]
                mask = np.zeros((h, w), bool)
                mask[2:6, 3:7] = True
                return _pred(labels=[0], scores=[0.9],
                             boxes=[[3, 2, 7, 6]], masks=[mask])

        img = np.zeros((32, 32, 3), np.uint8)
        pred = tiled_predict(_Stub(), img, tile=16, overlap=0.0)
        self.assertTrue(pred.masks)
        self.assertEqual(len(pred.masks), len(pred.boxes))
        for box, m in zip(pred.boxes, pred.masks):
            self.assertEqual(m.shape[:2], (32, 32))
            x1, y1 = int(box[0]), int(box[1])
            self.assertTrue(m[y1:y1 + 4, x1:x1 + 4].any(),
                            "掩码未按 tile 偏移贴回原图")

    def test_keep_sorted_by_score_desc(self):
        from xccv.engine.tiled_infer import _nms_merge

        boxes = [[0, 0, 10, 10], [0, 0, 10, 10], [90, 90, 100, 100]]
        labels = [0, 1, 0]
        scores = [0.9, 0.8, 0.7]
        keep = _nms_merge(boxes, labels, scores, 0.5)
        self.assertEqual(keep, [0, 1, 2])
        self.assertEqual([scores[i] for i in keep],
                         sorted(scores, reverse=True))


class YoloClsPredictTest(unittest.TestCase):
    """YOLO-cls 外部权重此前预测恒空（只读 boxes 不读 probs）。"""

    def test_predict_reads_probs(self):
        import torch

        from xccv.engine.dataset.base import TaskType
        from xccv.engine.models.yolo import YoloModel

        class _Probs:
            data = torch.tensor([0.1, 0.6, 0.3])

        class _Res:
            probs = _Probs()
            boxes = None
            masks = None

        class _Model:
            def predict(self, image, **kw):
                return [_Res()]

        m = YoloModel("yolo11n", TaskType.DETECTION, 3, device="cpu",
                      use_pretrained=False)
        m.model = _Model()
        m.task = TaskType.CLASSIFICATION
        m.color_mode = "color"
        out = m.predict(np.zeros((8, 8, 3), np.uint8))
        self.assertEqual(out.labels, [1])
        self.assertAlmostEqual(out.scores[0], 0.6, places=3)
        self.assertEqual(len(out.probs), 3)


class AiBridgeNodesTest(unittest.TestCase):
    """流程 AI 节点扩 anomaly/ocr：注册、任务校验与上下文任务写入。"""

    def _run_node(self, name, model_task: str, pred):
        import numpy as np

        from xccv.engine.dataset.base import TaskType
        from xccv.engine.flow.ir import ImageData
        from xccv.engine.flow.node_base import RunContext
        from xccv.engine.flow.ops import load_all
        from xccv.engine.flow.registry import get_node_class

        load_all()
        cls = get_node_class(name)
        self.assertIsNotNone(cls, f"{name} 未注册")

        class _StubModel:
            task = TaskType(model_task)
            classes = ["异常"] if model_task == "anomaly" else ["文本"]

            def predict(self, image, conf=0.25, iou=0.2):
                return pred

        ctx = RunContext()
        img = ImageData(mat=np.zeros((16, 16, 3), np.uint8))
        with mock.patch("xccv.engine.app_bridge.flow_infer_factory_or_none",
                        lambda: (lambda path, device: _StubModel())):
            out = cls().run({"image": img}, {"model_path": "stub.pt",
                                             "conf": 0.25, "iou": 0.2,
                                             "device": "cpu"}, ctx)
        return out, ctx

    def test_anomaly_node_runs_and_sets_task(self):
        pred = _pred(labels=[0], scores=[2.0], boxes=[[0, 0, 8, 8]], probs=[1.5])
        out, ctx = self._run_node("model_anomaly", "anomaly", pred)
        self.assertEqual(len(out["result"].boxes), 1)
        self.assertEqual(ctx.get("model_task"), "anomaly")

    def test_anomaly_node_rejects_detection_model(self):
        pred = _pred(labels=[0], scores=[0.9], boxes=[[0, 0, 8, 8]])
        with self.assertRaises(ValueError):
            self._run_node("model_anomaly", "detection", pred)

    def test_ocr_node_registered(self):
        from xccv.engine.flow.ops import load_all
        from xccv.engine.flow.registry import get_node_class

        load_all()
        self.assertIsNotNone(get_node_class("model_ocr"))


class ThresholdFlowTaskRoutingTest(unittest.TestCase):
    """阈值→流程图按任务路由模型节点；异常 z 阈值折算回 conf 空间。"""

    def test_anomaly_routes_and_maps_conf(self):
        from xccv.engine.flow.threshold_flow import build_threshold_graph

        g = build_threshold_graph("w.pt", "m", {"conf": 3.0}, task="anomaly")
        node = next(n for n in g["nodes"] if n["type"].startswith("xccv2/model"))
        self.assertEqual(node["type"], "xccv2/model_anomaly")
        # z=3.0 → conf = 1/(1+3) = 0.25
        self.assertAlmostEqual(node["properties"]["conf"], 0.25, places=4)

    def test_ocr_and_seg_routing(self):
        from xccv.engine.flow.threshold_flow import build_threshold_graph

        for task, expect in (("ocr", "xccv2/model_ocr"),
                             ("segmentation", "xccv2/model_instance_seg"),
                             ("detection", "xccv2/model_detection")):
            g = build_threshold_graph("w.pt", "m", {"conf": 0.3}, task=task)
            node = next(n for n in g["nodes"] if n["type"].startswith("xccv2/model"))
            self.assertEqual(node["type"], expect)
            self.assertAlmostEqual(node["properties"]["conf"], 0.3, places=4)


class TrainingHistoryMergeTest(unittest.TestCase):
    """training.history 把顶层 top1 与 model_params 合并进视图数据。"""

    def test_history_merges_top_level_metrics(self):
        from xccv.bridge.handlers.training import training_history

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            run_dir.mkdir()
            metrics = {
                "status": "completed",
                "config": {"model_name": "resnet18",
                           "model_params": {"k_shot": 6, "aug_count": 12}},
                "history": [{"epoch": 1, "val_top1": 0.5}],
                "final": {},
                "final_val_top1": 0.91,
                "best_val_top1": 0.92,
                "train_ok_images": 8,
                "ok_source": "negative_dirs",
            }
            (run_dir / "metrics.json").write_text(
                json.dumps(metrics), encoding="utf-8")
            r = training_history(None, {"run_dir": str(run_dir)})
            self.assertEqual(r["final"]["final_val_top1"], 0.91)
            self.assertEqual(r["config"]["k_shot"], 6)
            self.assertEqual(r["meta"]["train_ok_images"], 8)
            self.assertEqual(r["meta"]["ok_source"], "negative_dirs")


class CompareDataMergeTest(unittest.TestCase):
    """compare.data 同口径合并顶层指标（分类/OCR 对比不再恒 —）。"""

    def test_compare_merges_top_level_metrics(self):
        import inspect

        from xccv.bridge.handlers import compare as cmp_mod

        src = inspect.getsource(cmp_mod.compare_data)
        for key in ("final_val_top1", "best_val_top1", "final_val_top5"):
            self.assertIn(key, src, f"compare.data 未合并顶层指标 {key}")


class ReaderScanToleranceTest(unittest.TestCase):
    """分类/异常目录扫描：隐藏目录不成类、损坏图片不炸扫描。"""

    def test_scan_skips_hidden_and_corrupt(self):
        from xccv.engine.dataset.reader import scan_classification_dataset

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ok = root / "OK"
            ok.mkdir()
            imwrite_unicode(str(ok / "a.png"),
                            np.full((8, 8, 3), 200, np.uint8))
            (ok / "broken.png").write_bytes(b"not-an-image")
            hidden = root / ".ipynb_checkpoints"
            hidden.mkdir()
            imwrite_unicode(str(hidden / "x.png"),
                            np.full((8, 8, 3), 100, np.uint8))
            samples, classes = scan_classification_dataset(root)
            self.assertEqual(classes, ["OK"], "隐藏目录混入类别")
            self.assertEqual([s.image_path.name for s in samples], ["a.png"],
                             "损坏图片未跳过")

    def test_labelme_imagepath_outside_dataset_ignored(self):
        from xccv.engine.dataset.reader import scan_labelme_dataset

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "ds"
            ds.mkdir()
            imwrite_unicode(str(root / "outside.png"),
                            np.full((8, 8, 3), 220, np.uint8))
            imwrite_unicode(str(ds / "a.png"),
                            np.full((8, 8, 3), 200, np.uint8))
            (ds / "a.json").write_text(json.dumps({
                "imagePath": "../outside.png", "imageWidth": 8, "imageHeight": 8,
                "shapes": []}, ensure_ascii=False), encoding="utf-8")
            # 越界 imagePath 被忽略，回退同名图片
            from xccv.engine.dataset.reader import read_labelme_json
            sample = read_labelme_json(ds / "a.json", ds)
            self.assertEqual(sample.image_path.name, "a.png")
            # 坏 JSON 不拖垮整个数据集扫描
            imwrite_unicode(str(ds / "b.png"),
                            np.full((8, 8, 3), 180, np.uint8))
            (ds / "b.json").write_text(json.dumps({
                "imagePath": "b.png", "imageWidth": 8, "imageHeight": 8,
                "shapes": [{"label": "x", "shape_type": "rectangle",
                            "points": [[1, 2, 3]]}]}), encoding="utf-8")
            samples, _classes, _ = scan_labelme_dataset(ds)
            self.assertEqual([s.image_path.name for s in samples], ["a.png"])


class AnomalyOkSourceTest(unittest.TestCase):
    """异常检测记忆库 OK 来源：无 OK 目录时告警并在 metrics 留痕。"""

    def _make_dataset(self, root: Path, ok_name: str | None):
        """目录式数据集：类别目录在根（prepare/scan 口径）；ok_name=None
        模拟"无 OK 命名目录"（类名 samples/NG 均非 NEGATIVE_DIR_NAMES）。"""
        import cv2

        rng = np.random.default_rng(7)

        def _img(cls_dir: Path, idx: int, bright: float) -> None:
            cls_dir.mkdir(parents=True, exist_ok=True)
            base = rng.normal(bright, 10, (32, 32))
            cv2.imwrite(str(cls_dir / f"img_{idx}.png"), base.astype(np.uint8))

        ok_dir = root / (ok_name or "samples")
        for i in range(3):
            _img(ok_dir, i, bright=100.0)
        ng_dir = root / "NG"
        for i in range(2):
            _img(ng_dir, i, bright=40.0)

    def test_fallback_flagged_without_ok_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_dataset(root, None)
            from xccv.engine.dataset.base import TaskType
            from xccv.engine.models.base import TrainConfig
            from xccv.engine.models.registry import create_model

            model = create_model("patchcore", TaskType.ANOMALY, 2,
                                 device="cpu", use_pretrained=False)
            cfg = TrainConfig(task=TaskType.ANOMALY, dataset_dir=root,
                              output_dir=root / "out", model_name="patchcore",
                              epochs=1, image_size=64, device="cpu", workers=0,
                              use_pretrained=False, val_ratio=0.5)
            metrics = model.train(cfg)
            self.assertEqual(metrics["ok_source"], "all_images_fallback")

    def test_negative_dirs_flagged_ok(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_dataset(root, "OK")
            from xccv.engine.dataset.base import TaskType
            from xccv.engine.models.base import TrainConfig
            from xccv.engine.models.registry import create_model

            model = create_model("patchcore", TaskType.ANOMALY, 2,
                                 device="cpu", use_pretrained=False)
            cfg = TrainConfig(task=TaskType.ANOMALY, dataset_dir=root,
                              output_dir=root / "out", model_name="patchcore",
                              epochs=1, image_size=64, device="cpu", workers=0,
                              use_pretrained=False, val_ratio=0.5)
            metrics = model.train(cfg)
            self.assertEqual(metrics["ok_source"], "negative_dirs")


class PreflightAnomalyOkDirTest(unittest.TestCase):
    """体检：无监督异常检测缺 OK 目录给警告级条目。"""

    def test_anomaly_without_ok_dir_warns(self):
        import tempfile

        from tests.synthetic import imwrite_unicode
        from xccv.training.dev_options import load_options
        from xccv.training.preflight import project_health_issues

        class _P:
            name = "adp_t"
            task = "anomaly"
            dataset_dir = ""
            val_ratio = 0.5
            train_ratio = 0.5
            model_name = "patchcore"
            augment_ops: ClassVar[dict] = {}

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            sub = d / "samples"
            sub.mkdir()
            imwrite_unicode(str(sub / "a.png"),
                            np.full((8, 8, 3), 120, np.uint8))
            _P.dataset_dir = str(d)
            issues, _report, _samples = project_health_issues(_P(), load_options())
            codes = {i.code for i in issues}
            self.assertIn("anomaly_no_ok_dir", codes)

    def test_anomaly_with_ok_dir_clean(self):
        import tempfile

        from tests.synthetic import imwrite_unicode
        from xccv.training.dev_options import load_options
        from xccv.training.preflight import project_health_issues

        class _P:
            name = "adp_t2"
            task = "anomaly"
            dataset_dir = ""
            val_ratio = 0.5
            train_ratio = 0.5
            model_name = "patchcore"
            augment_ops: ClassVar[dict] = {}

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            ok = d / "OK"
            ok.mkdir()
            imwrite_unicode(str(ok / "a.png"),
                            np.full((8, 8, 3), 120, np.uint8))
            ng = d / "NG"
            ng.mkdir()
            imwrite_unicode(str(ng / "b.png"),
                            np.full((8, 8, 3), 120, np.uint8))
            _P.dataset_dir = str(d)
            issues, _report, _samples = project_health_issues(_P(), load_options())
            codes = {i.code for i in issues}
            self.assertNotIn("anomaly_no_ok_dir", codes)


class RenderOcrTextTest(unittest.TestCase):
    """渲染层：OCR 检出框标注识别文本（此前恒显占位类名）。"""

    def test_texts_drawn(self):
        from xccv.testing.render import draw_predictions

        img = np.full((64, 64, 3), 255, np.uint8)
        boxes = [[4, 4, 40, 20], [4, 30, 40, 50]]
        with_text = draw_predictions(
            img, _pred(labels=[0, 0], scores=[0.9, 0.8], boxes=boxes,
                       texts=["SN-12345", "OK-6"]),
            ["文本"], "ocr")
        no_text = draw_predictions(
            img, _pred(labels=[0, 0], scores=[0.9, 0.8], boxes=boxes),
            ["文本"], "ocr")
        self.assertFalse(np.array_equal(with_text, no_text),
                         "OCR 识别文本未渲染（与占位类名渲染无差异）")


class FlowOutputAnomalyGateTest(unittest.TestCase):
    """流程出口：异常检出不写入 classifications（ctx.model_task 门控）。"""

    def test_collect_result_skips_cls_for_anomaly(self):
        from xccv.engine.flow.node_base import RunContext
        from xccv.engine.flow.ops.output import _collect_result

        pred = _pred(labels=[0], scores=[2.5], boxes=[[0, 0, 8, 8]], probs=[1.5])
        ctx = RunContext()
        ctx.set("model_classes", ["异常"])
        ctx.set("model_task", "anomaly")
        det, cls, _geo, _meas, _v = _collect_result(pred, ctx)
        self.assertEqual(len(det), 1)
        self.assertEqual(cls, [], "异常 z 分数混入 classifications（回归）")

    def test_collect_result_keeps_cls_for_classification(self):
        from xccv.engine.flow.node_base import RunContext
        from xccv.engine.flow.ops.output import _collect_result

        pred = _pred(labels=[1], scores=[0.7], boxes=[], probs=[0.3, 0.7])
        ctx = RunContext()
        ctx.set("model_classes", ["a", "b"])
        det, cls, _geo, _meas, _v = _collect_result(pred, ctx)
        self.assertEqual(len(cls), 2, "分类 TopK 应输出全部类别概率")
        self.assertEqual(det, [])


if __name__ == "__main__":
    unittest.main()
