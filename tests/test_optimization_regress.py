"""优化修复批回归锁：错误提示可操作化 / 资产统计增强 / 主动学习闭环。

- 错误提示可操作化——目录覆盖/双语齐全/服务信封注入 hint 的行为锁；
- 数据集资产统计增强——shape_quality 聚合行为锁；
- 主动学习闭环——回流台账防重复与批次记录行为锁。
"""

import unittest
from pathlib import Path


class ErrorHintsCatalogTest(unittest.TestCase):
    """xccv/error_hints.py 高频 20+ 类目录（中英双语齐全）。"""

    def test_catalog_covers_20_classes_bilingual(self):
        from xccv.error_hints import catalog_codes, hint_for

        codes = catalog_codes()
        self.assertGreaterEqual(len(codes), 20)
        for code in codes:
            for lang in ("zh", "en"):
                hint = hint_for(code, "", lang)
                self.assertIsNotNone(hint, f"{code}/{lang} 缺提示")
                self.assertTrue(hint["reason"], f"{code}/{lang} reason 为空")
                self.assertTrue(hint["steps"], f"{code}/{lang} steps 为空")

    def test_pattern_fallback_by_message(self):
        from xccv.error_hints import hint_for

        # 未知 code：消息片段兜底归因
        self.assertEqual(hint_for("no_such", "CUDA out of memory")["reason"],
                         hint_for("gpu_oom")["reason"])
        self.assertEqual(hint_for("no_such", "推理队列已满")["reason"],
                         hint_for("error_429")["reason"])
        # 已知 code 精确优先（code 是权威归因，片段不覆盖）
        self.assertEqual(hint_for("internal", "CUDA out of memory")["reason"],
                         hint_for("internal")["reason"])
        self.assertIsNone(hint_for("no_such_code", "普通消息不带特征片段"))
        # CUDA 驱动/设备类消息不得被误归因为显存不足
        hint = hint_for("no_such", "CUDA driver version is insufficient")
        self.assertTrue(hint is None or hint["reason"] != hint_for("gpu_oom")["reason"])

    def test_unknown_code_returns_none(self):
        from xccv.error_hints import hint_for

        self.assertIsNone(hint_for("totally_unknown", ""))


class ServiceEnvelopeHintTest(unittest.TestCase):
    """服务统一错误信封注入 hint（SDK 侧新增字段，向后兼容）。"""

    def test_envelope_attaches_hint_for_known_code(self):
        from xccv.service.api.schemas import error_envelope

        env = error_envelope("error_401", "API Key 无效或缺失")
        self.assertIn("hint", env)
        self.assertIn("zh", env["hint"])
        self.assertIn("en", env["hint"])
        self.assertTrue(env["hint"]["zh"]["steps"])
        self.assertTrue(env["hint"]["en"]["reason"])

    def test_envelope_omits_hint_for_unknown(self):
        from xccv.service.api.schemas import error_envelope

        env = error_envelope("no_such", "普通消息")
        self.assertNotIn("hint", env)


class DatasetStatsQualityTest(unittest.TestCase):
    """dataset_stats.shape_quality 聚合（shape 数/小目标/顶点直方图）。"""

    class _Shape:
        def __init__(self, label, points):
            self.label = label
            self.points = points

    def test_shape_quality_aggregates(self):
        from xccv.engine.dataset.stats import shape_quality

        shapes = [
            self._Shape("defect_a", [[0, 0], [100, 0], [100, 80], [0, 80]]),   # 4 点大目标
            self._Shape("defect_a", [[10, 10], [12, 12]]),                     # 矩形 2 点小目标
            self._Shape("defect_b", [[5, 5], [40, 5], [40, 25]]),              # 3 点小目标
        ]
        n, small, hist, avg = shape_quality(shapes)   # ignore 由调用方过滤后传入
        self.assertEqual(n, 3)
        self.assertEqual(small, 2)
        self.assertEqual(hist["3-4"], 2)
        self.assertEqual(hist["2"], 1)
        self.assertEqual(avg, 3.0)

    def test_dataset_stats_t3_fields_default(self):
        from xccv.engine.dataset.stats import DatasetStats

        s = DatasetStats()
        self.assertEqual(s.n_annotated, 0)
        self.assertEqual(s.n_shapes, 0)
        self.assertEqual(s.n_small_shapes, 0)
        self.assertEqual(s.vertex_hist, {})
        self.assertEqual(s.vertex_avg, 0.0)


class ReflowLedgerTest(unittest.TestCase):
    """回流台账（sha1 防重复 + 批次记录 + 落盘回读）。"""

    def test_filter_and_record_roundtrip(self):
        import tempfile

        from xccv.testing.reflow_ledger import (
            filter_new,
            load_ledger,
            record_batch,
            save_ledger,
        )

        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "待标注"
            ledger = load_ledger(dst)
            self.assertEqual(ledger, {"images": {}, "batches": []})
            items = [
                {"path": "a.jpg", "sha1": "aaa", "status": "漏检"},
                {"path": "b.jpg", "sha1": "", "status": "过检"},   # 空 sha 不去重
            ]
            # 首次全为新
            fresh, skipped = filter_new(ledger, items)
            self.assertEqual(len(fresh), 2)
            self.assertEqual(skipped, [])
            batch = record_batch(dst, ledger, [{"path": "a.jpg", "sha1": "aaa",
                                                "status": "漏检", "used_prediction": False}], "漏检")
            self.assertTrue(batch.startswith("B"))
            save_ledger(dst, ledger)
            # 复流：aaa 被跳过并带首流批次号；空 sha 不受影响
            ledger2 = load_ledger(dst)
            fresh2, skipped2 = filter_new(ledger2, items)
            self.assertEqual([i["path"] for i in fresh2], ["b.jpg"])
            self.assertEqual(skipped2[0]["path"], "a.jpg")
            self.assertEqual(skipped2[0]["batch"], batch)
            # 批次记录可读
            self.assertEqual(ledger2["batches"][0]["group"], "漏检")
            self.assertFalse(ledger2["batches"][0]["images"][0]["used_prediction"])

    def test_load_corrupt_ledger_returns_empty(self):
        import tempfile

        from xccv.testing.reflow_ledger import load_ledger

        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "待标注"
            dst.mkdir(parents=True)
            (dst / "reflow_ledger.json").write_text("{broken", encoding="utf-8")
            self.assertEqual(load_ledger(dst), {"images": {}, "batches": []})


class LooseMetricsRobustnessTest(unittest.TestCase):
    """宽松口径指标健壮性（评估器复用 / 档位定位 / 空 GT 防御）。"""

    @staticmethod
    def _gt(images, annotations):
        from pycocotools.coco import COCO

        gt = COCO()
        gt.dataset = {
            "images": images,
            "annotations": annotations,
            "categories": [{"id": 1, "name": "defect"}],
        }
        gt.createIndex()
        return gt

    def test_prebuilt_coco_dt_same_result(self):
        from xccv.engine.metrics.loose import loose_bbox_metrics

        gt = self._gt(
            [{"id": 1, "width": 100, "height": 100, "file_name": "a.jpg"}],
            [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 50, 50],
              "area": 2500, "iscrowd": 0}])
        dets = [{"image_id": 1, "category_id": 1, "bbox": [12, 12, 50, 50],
                 "score": 0.9}]
        m1 = loose_bbox_metrics(gt, dets)
        m2 = loose_bbox_metrics(gt, dets, coco_dt=gt.loadRes(list(dets)))
        self.assertEqual(m1, m2)
        self.assertGreaterEqual(m2["map_loose"], 0.0)

    def test_empty_gt_images_returns_zeros(self):
        from xccv.engine.metrics.loose import LOOSE_EMPTY, loose_bbox_metrics

        gt = self._gt([], [])
        out = loose_bbox_metrics(gt, [{"image_id": 1, "category_id": 1,
                                       "bbox": [1, 1, 10, 10], "score": 0.9}],
                                 per_class=True)
        self.assertEqual(out, {**LOOSE_EMPTY, "per_class_ap50": []})

    def test_per_class_ap50_locates_half_by_value(self):
        import numpy as np

        from xccv.engine.metrics.per_class import coco_per_class_ap50

        # 标准十档：下标 2 是 0.75；按 |thr−0.5| 最近应取下标 0（去顺序耦合）
        ten = np.linspace(0.5, 0.95, 10)
        arr = np.full((10, 1, 2, 1, 1), -1.0)
        arr[0, 0, 0, 0, -1] = 0.8
        out = coco_per_class_ap50(arr, ten)
        self.assertEqual(out[0], 0.8)
        self.assertEqual(out[1], 0.0)
        # 宽松三档：0.50 在下标 2（旧行为保持）
        arr3 = np.full((3, 1, 2, 1, 1), -1.0)
        arr3[2, 0, 0, 0, -1] = 0.7
        out3 = coco_per_class_ap50(arr3)
        self.assertEqual(out3[0], 0.7)


class DefectgenNumericSnapshotTest(unittest.TestCase):
    """缺陷合成数值核心快照（固定小图 + 关键像素/比例断言，确定性实现）。"""

    BASE = 200

    def _asset(self, r_value: int = 100):
        import numpy as np

        rgba = np.zeros((16, 16, 4), np.uint8)
        rgba[:, :, 2] = r_value      # BGR 红
        rgba[:, :, 3] = 255
        return rgba

    def _scene(self, inst_over: dict | None = None):
        import numpy as np

        from xccv.defectgen.backend.composite import render_scene

        base = np.full((64, 64, 3), self.BASE, np.uint8)
        inst = {"asset_id": "a", "position": [32, 32],
                "affine": {"scale_x": 1.0, "scale_y": 1.0},
                "blend": "direct", "opacity": 1.0}
        inst.update(inst_over or {})
        out = render_scene(base, {"a": self._asset()}, [inst], [])
        return base, out

    def test_direct_blend_center_and_background(self):
        base, out = self._scene()
        self.assertEqual(out.shape, base.shape)
        self.assertEqual(int(out[32, 32, 2]), 100)      # 中心=资产色
        self.assertEqual(int(out[32, 32, 1]), 0)
        self.assertEqual(tuple(int(v) for v in out[2, 2]),
                         tuple(int(v) for v in base[2, 2]))   # 背景角不变

    def test_opacity_linear_blend(self):
        # opacity=0.5 → 中心 R ≈ (100×0.5 + 200×0.5) = 150（±1 容差）
        _, out = self._scene({"opacity": 0.5})
        self.assertLess(abs(int(out[32, 32, 2]) - 150), 2)

    def test_poisson_opacity_fallback_feather_reads_opacity(self):
        # poisson 出界必回退 Feather——回退路径同样读 opacity（此前
        # poisson 路径不读滑块，0 与 1 输出逐像素相同）
        _, out = self._scene({"blend": "poisson", "opacity": 0.0,
                              "position": [4, 4]})
        self.assertEqual(int(out[4, 4, 2]), self.BASE)   # opacity=0 → 全背景


class ResultJsonGoldenTest(unittest.TestCase):
    """统一检出结果 JSON 契约 golden 快照（固定输入 → 键集/数值）。"""

    def test_detection_result_golden(self):
        import types

        from xccv.engine.result_json import build_result_json

        pred = types.SimpleNamespace(
            boxes=[[10.0, 10.0, 50.0, 50.0], [20.0, 20.0, 40.0, 44.0]],
            scores=[0.91234, 0.5],
            labels=[0, 1],
            masks=None)
        payload = build_result_json(
            task="detection",
            source={"file": "demo.png", "path": "", "width": 100, "height": 100},
            model={"file": "best.pt", "name": "demo"},
            inference={"conf": 0.25, "iou": 0.45},
            prediction=pred, classes=["defect_a", "defect_b"])
        # 顶层键 golden（v1 契约只增不改）；geometries/measurements 仅
        # task=flow 输出，检测任务不含
        self.assertTrue(
            {"schema_version", "task", "source", "model", "inference",
             "detections", "classifications", "verdict", "error"}
            <= set(payload))
        self.assertNotIn("geometries", payload)
        self.assertNotIn("measurements", payload)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["task"], "detection")
        self.assertEqual(payload["inference"]["conf"], 0.25)
        self.assertIsNone(payload["verdict"])      # 无判定节点 → null（非错误）
        d = payload["detections"]
        self.assertEqual(len(d), 2)
        self.assertEqual(d[0]["bbox"], [10.0, 10.0, 50.0, 50.0])
        self.assertEqual(d[0]["score"], 0.9123)     # 4 位小数口径


if __name__ == "__main__":
    unittest.main()
