"""测试平台测试：6 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_testing_platform
- test_metrics
- test_result_json
- test_tst_rounds
- test_tst_transfer
- test_trn_service_misc（拆并）
"""

# == 来源模块：test_testing_platform ==
"""测试平台测试：渲染、权重定位、模型自动识别、端到端推理、窗口冒烟。"""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication

from tests.synthetic import make_classification_dataset, make_labelme_dataset
from xccv.engine.dataset.base import TaskType
from xccv.engine.io_utils import imread_unicode
from xccv.engine.models import TrainConfig, create_model, load_model
from xccv.engine.models.base import Prediction
from xccv.testing.render import draw_predictions
from xccv.testing.testing_window import TestingWindow, latest_weights

_APP = QApplication.instance() or QApplication(sys.argv)


def _load_weights_sync(win, path):
    """加载模型（平台内为后台线程）并等待完成。

    等待条件是完成回调把 _load_thread 置空，而不是 isRunning()：
    QThread 刚 start() 后、OS 线程被调度前存在 isRunning()==False 的窗口
    （低核数 CI runner 上可复现），以它作循环入口会整体跳过等待，
    跨线程的 done/finished 队列信号将不被投递。
    """
    win._load_weights(path)
    deadline = time.monotonic() + 600
    while win._load_thread is not None and time.monotonic() < deadline:
        QApplication.processEvents()          # 投递 done/failed/finished 队列信号
        if win._load_thread is not None:
            win._load_thread.wait(50)
    QApplication.processEvents()



def _quick_cls_checkpoint(out_dir: Path) -> Path:
    """1 轮小分类模型，产出明文权重 best.pt。"""
    cls_dir, _ = make_classification_dataset(out_dir / "cls", per_class=4)
    model = create_model("resnet18", TaskType.CLASSIFICATION, 2, use_pretrained=False)
    cfg = TrainConfig(task=TaskType.CLASSIFICATION, dataset_dir=cls_dir, output_dir=out_dir,
                      model_name="resnet18", epochs=1, batch_size=2, val_ratio=0.25,
                      image_size=32, workers=0, use_pretrained=False)
    model.train(cfg)
    return out_dir / "best.pt"


def _quick_yolo_checkpoint(dataset_dir: Path, out_dir: Path) -> Path:
    model = create_model("yolo11n", TaskType.DETECTION, 2, use_pretrained=False)
    cfg = TrainConfig(task=TaskType.DETECTION, dataset_dir=dataset_dir, output_dir=out_dir,
                      model_name="yolo11n", epochs=1, batch_size=2, val_ratio=0.25,
                      image_size=64, workers=0, use_pretrained=False)
    model.train(cfg)
    return out_dir / "best.pt"


def _quick_rcnn_checkpoint(dataset_dir: Path, out_dir: Path) -> Path:
    model = create_model("fasterrcnn", TaskType.DETECTION, 2, use_pretrained=False)
    cfg = TrainConfig(task=TaskType.DETECTION, dataset_dir=dataset_dir, output_dir=out_dir,
                      model_name="fasterrcnn", epochs=1, batch_size=2, val_ratio=0.25,
                      image_size=96, workers=0, use_pretrained=False)
    model.train(cfg)
    return out_dir / "best.pt"


class RenderTest(unittest.TestCase):
    def test_detection_render_changes_pixels(self):
        img = np.full((100, 100, 3), 200, np.uint8)
        pred = Prediction(labels=[0], scores=[0.9], boxes=[[10, 10, 50, 50]])
        out = draw_predictions(img, pred, ["猫"], "detection")
        self.assertEqual(out.shape, img.shape)
        self.assertFalse(np.array_equal(out, img))

    def test_mask_render(self):
        img = np.zeros((64, 64, 3), np.uint8)
        mask = np.zeros((64, 64), bool)
        mask[10:30, 10:30] = True
        pred = Prediction(labels=[1], scores=[0.8], boxes=[[10, 10, 30, 30]], masks=[mask])
        out = draw_predictions(img, pred, ["a", "b"], "segmentation")
        self.assertGreater(float(out[15:25, 15:25].mean()), 0)  # 掩码区域有颜色叠加

    def test_classification_render(self):
        img = np.zeros((64, 64, 3), np.uint8)
        pred = Prediction(labels=[0], scores=[0.77], probs=[0.77, 0.23])
        out = draw_predictions(img, pred, ["橘色"], "classification")
        self.assertEqual(out.shape, img.shape)


class LatestWeightsTest(unittest.TestCase):
    def test_picks_newest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "run1").mkdir()
            (root / "run2").mkdir()
            (root / "run1" / "best.pt").write_bytes(b"x")
            time.sleep(0.05)
            (root / "run2" / "best.pt").write_bytes(b"yy")
            self.assertEqual(latest_weights(root), root / "run2" / "best.pt")
            empty = root / "empty"
            empty.mkdir()
            self.assertIsNone(latest_weights(empty))

    def test_finds_only_run(self):
        """只有一个训练记录时直接定位其 best.pt。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "run1").mkdir()
            (root / "run1" / "best.pt").write_bytes(b"x")
            self.assertEqual(latest_weights(root), root / "run1" / "best.pt")


class ModelLoadInferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        out = Path(cls._tmp.name)
        cls.cls_ckpt = _quick_cls_checkpoint(out / "cls_run")
        det_dir, _ = make_labelme_dataset(out / "det", n_images=6)
        cls.det_dir = det_dir
        cls.yolo_ckpt = _quick_yolo_checkpoint(det_dir, out / "yolo_run")
        cls.rcnn_ckpt = _quick_rcnn_checkpoint(det_dir, out / "rcnn_run")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_load_model_auto_detect(self):
        m1 = load_model(self.cls_ckpt)
        self.assertEqual(m1.task.value, "classification")
        self.assertEqual(m1.classes, ["cat", "dog"])
        m2 = load_model(self.yolo_ckpt)
        self.assertEqual(m2.task.value, "detection")
        self.assertEqual(m2.num_classes, 2)

    def test_predict_probs_and_boxes(self):
        img = imread_unicode(next(self.det_dir.glob("*.png")))
        self.assertIsNotNone(img)
        m1 = load_model(self.cls_ckpt)
        pred = m1.predict(img)
        self.assertEqual(len(pred.probs), 2)
        self.assertAlmostEqual(sum(pred.probs), 1.0, places=5)

        m2 = load_model(self.yolo_ckpt)
        pred2 = m2.predict(img, conf=0.1, iou=0.45)
        self.assertIsInstance(pred2.boxes, list)
        self.assertEqual(len(pred2.boxes), len(pred2.scores))

    def test_rcnn_confidence_filtering(self):
        """置信度阈值必须真正过滤（回归：roi_heads 属性名曾写错导致失效）。"""
        m = load_model(self.rcnn_ckpt)
        img = imread_unicode(next(self.det_dir.glob("*.png")))
        pred_low = m.predict(img, conf=0.01, iou=0.5)
        scores_low = list(pred_low.scores)
        self.assertTrue(all(s >= 0.01 for s in scores_low))
        if scores_low:
            high = min(max(scores_low) + 0.05, 0.99)
            pred_high = m.predict(img, conf=high, iou=0.5)
            self.assertTrue(all(s >= high for s in pred_high.scores),
                            f"存在低于阈值 {high} 的分数：{pred_high.scores}")
            self.assertLessEqual(len(pred_high.boxes), len(scores_low))

    def test_file_tree_groups_subfolders(self):
        """文件列表树形化：子文件夹为可展开节点，图片显示原名。"""
        make_labelme_dataset(self.det_dir / "tree_sub", n_images=2)
        try:
            win = TestingWindow()
            _load_weights_sync(win, self.yolo_ckpt)
            win._set_image_list(sorted(self.det_dir.rglob("*.png")), root=self.det_dir)
            tree = win.image_tree
            self.assertEqual(tree.topLevelItemCount(), 6 + 1)  # 6 张根图片 + 1 个文件夹节点
            folder = tree.topLevelItem(6)
            self.assertEqual(folder.text(0), "tree_sub")
            self.assertEqual(folder.childCount(), 2)
            self.assertIsNone(folder.data(0, 0x0100))  # 文件夹节点无路径
            self.assertEqual(folder.child(0).text(0), "img00.png")  # 原名
        finally:
            import shutil
            shutil.rmtree(self.det_dir / "tree_sub")

    def test_class_filter(self):
        """类别筛选：只保留指定类别的预测结果。"""
        win = TestingWindow()
        _load_weights_sync(win, self.yolo_ckpt)
        fake = Prediction(labels=[0, 1], scores=[0.9, 0.8],
                          boxes=[[0, 0, 10, 10], [20, 20, 30, 30]])
        self.assertEqual(len(win._filter_prediction(fake, None).labels), 2)  # 全部
        filtered = win._filter_prediction(fake, 1)
        self.assertEqual(filtered.labels, [1])
        self.assertEqual(filtered.boxes, [[20, 20, 30, 30]])

    def test_area_display(self):
        """结果显示面积：有掩码显示掩码像素面积，无掩码显示外接框面积。"""
        win = TestingWindow()
        _load_weights_sync(win, self.yolo_ckpt)
        mask = np.zeros((40, 40), bool)
        mask[0:10, 0:10] = True  # 100 像素
        fake = Prediction(labels=[0], scores=[0.9], boxes=[[0, 0, 10, 10]], masks=[mask])
        win.class_filter.setCurrentIndex(0)  # 全部
        win.show_area.setChecked(True)
        win._fill_result_list(fake)
        text = win.result_list.item(0).text()
        self.assertIn("面积 100 px", text)  # 掩码像素面积
        fake_nomask = Prediction(labels=[0], scores=[0.9], boxes=[[0, 0, 10, 10]])
        win._fill_result_list(fake_nomask)
        self.assertIn("面积 100 px²", win.result_list.item(0).text())  # 外接框面积
        win.show_area.setChecked(False)
        win._fill_result_list(fake_nomask)
        self.assertNotIn("面积", win.result_list.item(0).text())

    def test_ad_navigation(self):
        """A/D：在展平图片顺序中切换，边界停止，文件夹节点跳过。"""
        make_labelme_dataset(self.det_dir / "nav_sub", n_images=1)
        try:
            win = TestingWindow()
            _load_weights_sync(win, self.yolo_ckpt)
            win._set_image_list(sorted(self.det_dir.rglob("*.png")), root=self.det_dir)
            self.assertEqual(win._current_image_path().name, "img00.png")
            win._navigate(1)  # D
            self.assertEqual(win._current_image_path().name, "img01.png")
            win._navigate(-1)  # A
            self.assertEqual(win._current_image_path().name, "img00.png")
            win._navigate(-1)  # 边界 → 停留
            self.assertEqual(win._current_image_path().name, "img00.png")
        finally:
            import shutil
            shutil.rmtree(self.det_dir / "nav_sub")

    def test_window_smoke(self):
        win = TestingWindow()
        _load_weights_sync(win, self.yolo_ckpt)
        self.assertEqual(win.task, "detection")
        self.assertTrue(win.iou_slider.isEnabled())  # 检测任务 IOU 可调
        win._set_image_list(sorted(self.det_dir.glob("*.png")))
        self.assertIn("检出目标", win.result_stats.text())
        # 分类模型加载后：滑条应禁用
        win2 = TestingWindow()
        _load_weights_sync(win2, self.cls_ckpt)
        self.assertEqual(win2.task, "classification")
        self.assertFalse(win2.conf_slider.isEnabled())

    def test_fmt_cost(self):
        """耗时文案：<1s 毫秒，≥1s 两位小数秒。"""
        self.assertEqual(TestingWindow._fmt_cost(0.0342), "34 ms")
        self.assertEqual(TestingWindow._fmt_cost(0.5), "500 ms")
        self.assertEqual(TestingWindow._fmt_cost(1.2561), "1.26 s")

    def test_single_image_cost_display(self):
        """单图推理完成后状态摘要须包含「推理耗时」。"""
        win = TestingWindow()
        _load_weights_sync(win, self.yolo_ckpt)
        win._set_image_list(sorted(self.det_dir.glob("*.png")))  # 选中即自动推理
        text = win.result_stats.text()
        self.assertIn("推理耗时", text)
        self.assertIsNotNone(win._last_infer_cost)
        self.assertGreaterEqual(win._last_infer_cost, 0.0)
        # 重绘路径（显示开关/筛选切换）沿用最近一次耗时，不重新推理
        prev = win._last_infer_cost
        win._redraw_last()
        self.assertIn("推理耗时", win.result_stats.text())
        self.assertEqual(win._last_infer_cost, prev)
        # 分类模型同样显示耗时
        win2 = TestingWindow()
        _load_weights_sync(win2, self.cls_ckpt)
        win2._set_image_list(sorted(self.det_dir.glob("*.png")))
        self.assertIn("推理耗时", win2.result_stats.text())
        self.assertIn("识别为", win2.result_stats.text())

# == 来源模块：test_metrics ==
"""指标计算单元测试（人工核算过的样例）。"""

import unittest

import numpy as np

from xccv.engine.metrics.classification import confusion_matrix, topk_accuracy
from xccv.engine.metrics.detection import detection_confusion_matrix, iou_matrix


class ClassificationMetricsTest(unittest.TestCase):
    def test_topk(self):
        probs = np.array([[0.1, 0.8, 0.1], [0.5, 0.4, 0.1], [0.2, 0.2, 0.6]])
        targets = np.array([1, 0, 1])
        self.assertAlmostEqual(topk_accuracy(probs, targets, 1), 2 / 3)
        self.assertAlmostEqual(topk_accuracy(probs, targets, 2), 1.0)

    def test_confusion_matrix(self):
        cm = confusion_matrix([0, 0, 1, 2], [0, 1, 1, 2], 3)
        self.assertEqual(cm[0, 0], 1)
        self.assertEqual(cm[0, 1], 1)
        self.assertEqual(cm[1, 1], 1)
        self.assertEqual(cm[2, 2], 1)
        self.assertEqual(int(cm.sum()), 4)


class DetectionMetricsTest(unittest.TestCase):
    def test_iou_matrix(self):
        a = np.array([[0.0, 0.0, 2.0, 2.0]])
        b = np.array([[1.0, 0.0, 3.0, 2.0]])
        self.assertAlmostEqual(iou_matrix(a, b)[0, 0], 2.0 / 6.0)

    def test_iou_empty(self):
        self.assertEqual(iou_matrix(np.zeros((0, 4)), np.zeros((3, 4))).shape, (0, 3))

    def test_confusion_matching(self):
        gt = [{"boxes": [[0, 0, 10, 10], [20, 20, 30, 30]], "labels": [0, 1]}]
        pred = [{"boxes": [[0, 0, 10, 10], [50, 50, 60, 60]],
                 "labels": [0, 0], "scores": [0.9, 0.8]}]
        m = detection_confusion_matrix(gt, pred, n_classes=2, iou_thr=0.5)
        self.assertEqual(m[0, 0], 1)   # 类0 命中
        self.assertEqual(m[1, 2], 1)   # 类1 漏检 -> 背景列
        self.assertEqual(m[2, 0], 1)   # 误检为类0 -> 背景行
        self.assertEqual(int(m.sum()), 3)
        self.assertEqual(m.shape, (3, 3))

# == 来源模块：test_result_json ==
"""统一检出结果 JSON 契约测试。"""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from xccv.engine.models.base import Prediction
from xccv.engine.result_json import (
    SCHEMA_VERSION, build_result_json, classification_topk, save_result_json,
)


def _det_pred():
    return Prediction(labels=[0, 1], scores=[0.91234, 0.5],
                      boxes=[[10.0, 20.0, 50.0, 60.0], [0.0, 0.0, 8.0, 8.0]])


def _source():
    return {"file": "img00.png", "path": "D:/ds/img00.png",
            "width": 640, "height": 480}


class DetectionSchemaTest(unittest.TestCase):
    def test_detection_payload(self):
        payload = build_result_json(
            task="detection", source=_source(),
            model={"file": "best.pt", "name": "yolo11n"},
            inference={"conf": 0.25, "iou": 0.45},
            prediction=_det_pred(), classes=["cat", "dog"])
        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
        self.assertEqual(payload["task"], "detection")
        self.assertEqual(payload["source"]["file"], "img00.png")
        self.assertEqual(payload["model"]["name"], "yolo11n")
        d0 = payload["detections"][0]
        self.assertEqual(d0["label"], "cat")
        self.assertEqual(d0["label_id"], 0)
        self.assertEqual(d0["score"], 0.9123)
        self.assertEqual(d0["bbox"], [10.0, 20.0, 50.0, 60.0])
        self.assertEqual(d0["bbox_area"], 1600)
        self.assertNotIn("mask_area", d0)  # 检测无掩码字段
        self.assertEqual(payload["classifications"], [])  # 数组恒在

    def test_segmentation_mask_area(self):
        pred = Prediction(labels=[0], scores=[0.8],
                          boxes=[[0.0, 0.0, 10.0, 10.0]],
                          masks=[np.ones((10, 10), bool)])
        payload = build_result_json(task="segmentation", source=_source(),
                                    prediction=pred, classes=["scrach"])
        d0 = payload["detections"][0]
        self.assertEqual(d0["mask_area"], 100)
        self.assertEqual(payload["task"], "segmentation")

    def test_classification_topk_and_empty_detections(self):
        """Q2：分类任务走 classifications（Top-K），detections 恒空数组。"""
        pred = Prediction(labels=[1], scores=[0.97],
                          probs=[0.02, 0.97, 0.01])
        payload = build_result_json(task="classification", source=_source(),
                                    prediction=pred, classes=["OK", "NG", "?"])
        self.assertEqual(payload["detections"], [])
        top = payload["classifications"]
        self.assertEqual([c["label"] for c in top], ["NG", "OK", "?"])
        self.assertEqual(top[0]["score"], 0.97)
        # Top-K 截断
        pred5 = Prediction(labels=[0], scores=[0.5],
                           probs=[0.5, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05])
        top5 = classification_topk(pred5, [f"c{i}" for i in range(7)], k=5)
        self.assertEqual(len(top5), 5)


class ContractTest(unittest.TestCase):
    def test_ascii_keys_and_json_roundtrip(self):
        """C# 友好：键全 ASCII、纯 JSON 基元、可无损 roundtrip。"""
        payload = build_result_json(
            task="segmentation", source=_source(),
            model={"file": "best.pt"}, inference={"conf": 0.3},
            prediction=Prediction(labels=[0], scores=[0.7],
                                  boxes=[[1, 1, 2, 2]],
                                  masks=[np.zeros((4, 4), bool)]),
            classes=["缺陷"], flow_info={"removed": 2, "count_check": "NG"})
        text = json.dumps(payload, ensure_ascii=False)
        back = json.loads(text)
        self.assertEqual(back["inference"]["flow_removed"], 2)
        self.assertEqual(back["inference"]["count_check"], "NG")
        self.assertTrue(back["inference"]["flow_applied"])
        for key in payload:
            self.assertTrue(key.isascii(), key)
        for det in payload["detections"]:
            for key in det:
                self.assertTrue(key.isascii(), key)

    def test_error_entry_and_null_prediction(self):
        payload = build_result_json(task="detection", source=_source(),
                                    prediction=None,
                                    error="RuntimeError: 无法读取")
        self.assertEqual(payload["detections"], [])
        self.assertIn("无法读取", payload["error"])

    def test_new_task_field_extensible(self):
        """OCR 等新任务：task 自由扩展且不破坏既有字段（向后兼容口径）。"""
        payload = build_result_json(task="ocr", source=_source(), prediction=None)
        self.assertEqual(payload["task"], "ocr")
        self.assertEqual(payload["detections"], [])

    def test_save_utf8(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name) / "img00.json"
        payload = build_result_json(task="detection", source=_source(),
                                    prediction=_det_pred(), classes=["夹渣"])
        save_result_json(out, payload)
        text = out.read_text(encoding="utf-8")
        self.assertIn("夹渣", text)  # ensure_ascii=False：中文直接可读
        back = json.loads(text)
        self.assertEqual(back["detections"][0]["label"], "夹渣")

# == 分数语义适配：标准推理/阈值部分复用复盘口径 ==
"""异常检测（score_semantics ≠ 置信度）在标准页的显示/文案/JSON 适配。"""

import unittest
from types import SimpleNamespace

from xccv.testing.review_logic import (conf_to_score, image_score_of,
                                       is_conf_like, score_semantics_of)


class ScoreSemanticsHelpersTest(unittest.TestCase):
    """共享判定/换算逻辑（review_logic，标准页与复盘页同一实现）。"""

    def test_is_conf_like(self):
        self.assertTrue(is_conf_like({}))
        self.assertTrue(is_conf_like({"key": "conf"}))
        self.assertFalse(is_conf_like({"key": "z"}))

    def test_conf_to_score(self):
        sem_z = {"key": "z"}
        self.assertEqual(conf_to_score({}, 0.25), 0.25)
        self.assertAlmostEqual(conf_to_score(sem_z, 0.25), 3.0)
        self.assertAlmostEqual(conf_to_score(sem_z, 0.0), 999.0)   # 钳 1e-3
        self.assertAlmostEqual(conf_to_score(sem_z, 1.0), 0.0)

    def test_score_semantics_of_sources(self):
        self.assertEqual(score_semantics_of(None), {})
        self.assertEqual(score_semantics_of({"score_semantics": {"key": "z"}}),
                         {"key": "z"})
        m = SimpleNamespace(score_semantics={"key": "z", "name": "图像分数"})
        self.assertEqual(score_semantics_of(m)["name"], "图像分数")

    def test_image_score_of_prediction_and_dict(self):
        pred = Prediction(labels=[0], scores=[2.0, 5.5],
                          boxes=[[0, 0, 1, 1]], probs=[4.5])
        self.assertEqual(image_score_of(pred), 4.5)
        self.assertEqual(image_score_of(Prediction(scores=[2.0, 5.5])), 5.5)
        self.assertEqual(image_score_of({"image_score": 3.2}), 3.2)
        self.assertEqual(image_score_of({"detections": [{"score": 1.5}]}), 1.5)
        self.assertIsNone(image_score_of(Prediction()))
        self.assertIsNone(image_score_of(None))


class AnomalyStandardDisplayTest(unittest.TestCase):
    """标准页异常检测显示：图像分数行 + 语义标注（与复盘横幅同口径）。"""

    def _make_win(self):
        win = TestingWindow()
        win.task = "anomaly"
        win.model = SimpleNamespace(
            score_semantics={"key": "z", "name": "图像分数",
                             "range": [0.0, None],
                             "higher": "分数越高越异常（OK 分布 z 标定）"})
        win.classes = ["异常"]
        return win

    def test_show_result_shows_image_score(self):
        win = self._make_win()
        img = np.full((64, 64, 3), 200, np.uint8)
        pred = Prediction(labels=[0], scores=[3.2, 5.1],
                          boxes=[[10, 10, 30, 30], [40, 40, 60, 60]],
                          probs=[4.5])
        win._show_result("a.png", img, pred)
        text = win.result_stats.text()
        self.assertIn("图像分数", text)
        self.assertIn("4.50", text)
        self.assertIn("检出目标：2 个", text)
        win._fill_result_list(pred)
        self.assertIn("图像分数", win.result_list.item(0).text())
        self.assertIn("4.50", win.result_list.item(0).text())
        self.assertIn("3.20", win.result_list.item(1).text())   # 框级异常分数

    def test_show_result_without_image_score(self):
        win = self._make_win()
        img = np.full((64, 64, 3), 200, np.uint8)
        # 全空预测（无 probs 也无检出）才走「无图像分数」；
        # 有检出无 probs 时退检出最大分（与复盘口径一致）
        win._show_result("a.png", img, Prediction())
        self.assertIn("无图像分数", win.result_stats.text())


class AppliedThresholdLabelTest(unittest.TestCase):
    """应用阈值文案随分数语义切换（z 语义写入的是分数阈值而非 conf）。"""

    def test_label_from_stats_semantics(self):
        win = TestingWindow()
        win._last_match_stats = {"score_semantics":
                                 {"key": "z", "name": "图像分数"}}
        self.assertIn("图像分数", win._applied_threshold_label())
        win._last_match_stats = {}
        win.model = None
        self.assertEqual(win._applied_threshold_label(), "conf")

    def test_threshold_flow_task_source(self):
        """流程图模板 task 取 self.task（回归锁：曾误引不存在的 _task）。"""
        from unittest.mock import patch

        from xccv.engine.flow import threshold_flow

        win = TestingWindow()
        try:
            win._loaded_weights_path = "w/best.pt"
            win._flow_jump_dialog = lambda *a, **k: None
            win.task = "segmentation"
            with patch.object(threshold_flow, "save_threshold_flow") as sas:
                sas.return_value = "f.json"
                win._generate_threshold_flow({"conf": 0.5})
            self.assertEqual(sas.call_args.kwargs.get("task"), "segmentation")
            del win.task   # 属性缺失场景回退检测默认
            with patch.object(threshold_flow, "save_threshold_flow") as sas:
                sas.return_value = "f.json"
                win._generate_threshold_flow({"conf": 0.5})
            self.assertEqual(sas.call_args.kwargs.get("task"), "detection")
        finally:
            win.model = None
            win.close()
            win.deleteLater()


class AnomalyImageScoreSchemaTest(unittest.TestCase):
    """异常检测 JSON 留痕：image_score additive 键（图像级分数）。"""

    def test_image_score_from_probs(self):
        payload = build_result_json(
            task="anomaly", source=_source(),
            prediction=Prediction(labels=[0], scores=[3.2],
                                  boxes=[[0, 0, 4, 4]], probs=[4.5]),
            classes=["异常"],
            score_semantics={"key": "z", "name": "图像分数"})
        self.assertEqual(payload["image_score"], 4.5)
        self.assertEqual(payload["detections"][0]["score"], 3.2)

    def test_image_score_fallback_max_det(self):
        payload = build_result_json(
            task="anomaly", source=_source(),
            prediction=Prediction(labels=[0], scores=[1.5, 2.5],
                                  boxes=[[0, 0, 4, 4], [5, 5, 9, 9]]))
        self.assertEqual(payload["image_score"], 2.5)

    def test_no_image_score_for_detection(self):
        payload = build_result_json(task="detection", source=_source(),
                                    prediction=_det_pred())
        self.assertNotIn("image_score", payload)

if __name__ == '__main__':
    unittest.main()

# == 来源模块：test_tst_rounds ==
"""测试平台测试：1 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_v074_round18
"""


# == 来源模块：test_v074_round18 ==
"""回归锁：bug-优化项 一.1/一.2/二.1/二.2/二.3。

- 一.1 免训练范式快速模式适配：free 模型在快速配置下不再出现轮次语义
  （轮次/批量/学习率行隐藏；k-shot 模型换支持集张数/增强样本数行与
  免训练预设卡；非 k-shot 的 free 模型隐藏预设卡）；
- 一.2 i18n 债务：数据体检/预检/Loss 判读/智能推荐理由 tr() 化（EN 表
  键与代码模板逐字一致——以 tr 输出断言非中文）；
- 二.1 阈值线交互：原生 bounds 钳制（线不滑出轴）+ 拖线防抖（程序化
  setValue 立即广播语义不变）；
- 二.2 双击渲染：结果窗按阈值绿/红框 + 无框任务横幅（离屏像素断言）；
- 二.3 流程图跳转：FlowGraphMainWindow(open_file=...) 启动即载入。
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication

_APP = QApplication.instance() or QApplication(sys.argv)


class FreeQuickModeTest(unittest.TestCase):
    """一.1：免训练模型在快速配置下的语义适配。"""

    @classmethod
    def setUpClass(cls):
        from tests.synthetic import make_classification_dataset
        from xccv.training import project as project_mod

        cls._tmp = tempfile.TemporaryDirectory()
        project_mod.PROJECTS_DIR = Path(cls._tmp.name) / "projects"
        cls_dir, _ = make_classification_dataset(
            Path(cls._tmp.name) / "cls", per_class=4)
        from xccv.training.project import create_project

        create_project("free_t", str(cls_dir), "", "anomaly")
        det, _ = __import__("tests.synthetic", fromlist=["make_labelme_dataset"]) \
            .make_labelme_dataset(Path(cls._tmp.name) / "det", n_images=4)
        create_project("epoch_t", str(det), "", "detection")
        from xccv.training.training_window import ProjectWindow

        cls.ProjectWindow = ProjectWindow

    @classmethod
    def tearDownClass(cls):
        from xccv.training import project as project_mod

        project_mod.PROJECTS_DIR = Path.home()  # 占位（下个测试会重定向）
        cls._tmp.cleanup()

    def _window(self, name, model):
        from xccv.training.project import load_project

        pw = self.ProjectWindow(load_project(name))
        pw.par_model.blockSignals(True)
        idx = pw.par_model.findData(model)
        if idx >= 0:
            pw.par_model.setCurrentIndex(idx)
        pw.par_model.blockSignals(False)
        pw._on_model_changed()
        self.addCleanup(pw.close)
        return pw

    def test_free_kshot_quick_mode(self):
        pw = self._window("free_t", "subspacead")
        self.assertEqual(pw._train_mode, "free")
        for row in (pw._quick_epochs_row, pw._quick_batch_row,
                    pw._quick_lr_row):
            self.assertTrue(row.isHidden(), "free 下轮次/批量/学习率行应隐藏")
        self.assertFalse(pw._quick_kshot_row.isHidden())
        self.assertFalse(pw._preset_cards["fast"].isHidden())
        self.assertIn("快速建库", pw._preset_labels["fast"][0].text())
        self.assertEqual(pw._preset_values["fast"],
                         {"k_shot": 2, "aug_count": 6})
        pw._apply_preset("quality")
        self.assertEqual(pw.par_kshot.value(), 8)
        self.assertEqual(pw.par_augcount.value(), 60)
        self.assertEqual(pw.q_kshot.value(), 8, "Quick 控件未随预设同步")

    def test_free_non_kshot_hides_cards(self):
        pw = self._window("free_t", "cif")
        self.assertEqual(pw._train_mode, "free")
        self.assertTrue(pw._quick_kshot_row.isHidden())
        self.assertTrue(pw._quick_augcount_row.isHidden())
        for card in pw._preset_cards.values():
            self.assertTrue(card.isHidden(),
                            "非 k-shot 的免训练模型无预设可换，应隐藏卡片")

    def test_epoch_mode_restores(self):
        pw = self._window("epoch_t", "yolo11n")
        self.assertEqual(pw._train_mode, "epoch")
        self.assertFalse(pw._quick_epochs_row.isHidden())
        self.assertTrue(pw._quick_kshot_row.isHidden())
        self.assertFalse(pw._preset_cards["fast"].isHidden())
        self.assertEqual(pw._preset_values["fast"]["epochs"], 30,
                         "预设卡应恢复轮次语义")


class I18nHealthTextTest(unittest.TestCase):
    """一.2：数据体检/Loss 判读文本在 EN 模式下输出英文。"""

    def setUp(self):
        from xccv.i18n import set_lang

        set_lang("en")
        self.addCleanup(set_lang, "zh")   # 语言复位

    def test_health_findings_english(self):
        from tests.synthetic import make_labelme_dataset
        from xccv.training.data_health import run_health_check

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            make_labelme_dataset(d, n_images=6)
            rep = run_health_check("detection", str(d))
            joined = " ".join(i.title + i.detail + i.suggestion
                              for i in rep.issues)
            joined = joined.replace("OK/良品/正常", "")  # 文件夹名专有名词
            self.assertNotRegex(joined, r"[\u4e00-\u9fff]",
                                "EN 模式下体检文本仍含中文（一.2 债务回潮）")

    def test_recommend_reasons_english(self):
        from xccv.training.preflight import recommend_settings

        class _P:
            task = "detection"
            model_name = "yolo11n"
            epochs = 10
            batch_size = 8
            freeze_backbone = False
            industrial_opt = True
            use_amp = True
            device = "auto"
            val_ratio = 0.2
            patience = 10
            multiply_factor = 1
            p2_head = False
            tiling = False
            augment_ops = {"resize": {"width": 640, "height": 640}}

        from xccv.training.preflight import DatasetFacts

        facts = DatasetFacts(class_counts={"a": 30})
        recs = recommend_settings(_P(), facts, cuda_available=False)
        self.assertTrue(recs)
        for _k, _v, reason in recs:
            self.assertNotRegex(reason, r"[\u4e00-\u9fff]",
                                "EN 模式下推荐理由仍含中文")

    def test_loss_diagnosis_english(self):
        from xccv.training.loss_diagnosis import diagnose

        hist = [{"epoch": i, "train_loss": 1.0 - i * 0.01,
                 "map_loose": 0.9 - i * 0.05} for i in range(1, 9)]
        out = diagnose(hist)
        self.assertEqual(out["kind"], "overfit")
        self.assertNotRegex(out["text"], r"[\u4e00-\u9fff]")


class ThresholdLineBoundsTest(unittest.TestCase):
    """二.1：阈值线原生钳制 + 拖线防抖。"""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_line_bounds_follow_axis(self):
        from xccv.testing.threshold_panel import ThresholdPanel

        p = ThresholdPanel()
        stats = {"gt_available": True, "gt_total": 1, "n_gt_images": 1,
                 "n_ok_images": 0, "n_unmatched": 0, "green": [0.9],
                 "red_defect": [0.4], "red_ok": [],
                 "dims": {"area": {"green": [10000.0], "red_defect": [400.0],
                                   "red_ok": []}},
                 "per_image": []}
        p.set_stats(stats, 0.25)
        idx = p.cmb_dim.findData("area")
        p.cmb_dim.setCurrentIndex(idx)
        lo, hi = p._line.maxRange
        self.assertEqual((lo, hi), (0.0, p._x_max),
                         "阈值线拖动范围未随固定轴更新（线可滑出轴）")
        p._line.setValue(p._x_max + 500.0)   # 原生钳制应把它收回轴内
        self.assertLessEqual(float(p._line.value()), p._x_max)

    def test_programmatic_set_emits_immediately(self):
        from xccv.testing.threshold_panel import ThresholdPanel

        p = ThresholdPanel()
        got = []
        p.thresholdsChanged.connect(lambda d: got.append(dict(d)))
        p._line.setValue(0.8)
        self.assertEqual(got and got[-1], {"score": 0.8},
                         "程序化 setValue 丢失同步广播（回归锁破坏）")


class ResultViewRenderTest(unittest.TestCase):
    """二.2：双击渲染窗（绿/红框 + 无框任务横幅）。"""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        import numpy as np

        cls.np = np

    def _entry(self, task="detection"):
        img = self.np.full((120, 160, 3), 235, self.np.uint8)
        out = Path(self._tmpdir())
        import cv2

        cv2.imwrite(str(out / "a.png"), img)
        return {"file": "a.png", "path": str(out / "a.png"),
                "width": 160, "height": 120,
                "detections": [
                    {"label": "黑点", "score": 0.9,
                     "bbox": [10, 10, 60, 60],
                     "_dims": {"area": 2500, "short": 50, "long": 50}},
                    {"label": "异色", "score": 0.1,
                     "bbox": [80, 40, 130, 90],
                     "_dims": {"area": 2500, "short": 50, "long": 50}}],
                "image_score": 3.2,
                "classifications": [{"label": "ng", "score": 0.77}]}

    def _tmpdir(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: None)   # 临时目录留给系统清理
        return d

    def test_boxes_green_red_by_threshold(self):
        from xccv.testing.result_view import render_result_pixmap

        pm = render_result_pixmap(self._entry(), {"score": 0.25}, "detection")
        self.assertIsNotNone(pm)
        img = pm.toImage()
        # 沿两个框的四条边采样：绿框 (10,10)-(60,60)、红框 (80,40)-(130,90)
        green = red = 0
        for x0, y0, x1, y1 in ((10, 10, 60, 60), (80, 40, 130, 90)):
            for x in range(x0, x1 + 1):
                for y in (y0, y1):
                    c = img.pixelColor(min(x, img.width() - 1),
                                       min(y, img.height() - 1))
                    if c.green() > 130 and c.red() < 110:
                        green += 1
                    if c.red() > 140 and c.green() < 120:
                        red += 1
            for y in range(y0, y1 + 1):
                for x in (x0, x1):
                    c = img.pixelColor(min(x, img.width() - 1),
                                       min(y, img.height() - 1))
                    if c.green() > 130 and c.red() < 110:
                        green += 1
                    if c.red() > 140 and c.green() < 120:
                        red += 1
        self.assertGreater(green, 0, "过阈检出未渲染绿框")
        self.assertGreater(red, 0, "被过滤检出未渲染红框")

    def test_anomaly_banner_not_blank(self):
        from xccv.testing.result_view import render_result_pixmap

        pm = render_result_pixmap(self._entry(), {"score": 1.0}, "anomaly")
        self.assertIsNotNone(pm)
        img = pm.toImage()
        dark = sum(1 for x in range(0, img.width(), 4)
                   for y in range(0, min(40, img.height()))
                   if img.pixelColor(x, y).lightness() < 90)
        self.assertGreater(dark, 10, "异常检测无横幅显示（二.2 不能无显示）")

    def test_dialog_builds(self):
        from xccv.i18n import set_lang
        from xccv.testing.result_view import ResultViewDialog

        set_lang("en")
        try:
            dlg = ResultViewDialog(None, self._entry(), {"score": 0.25},
                                   task="detection")
            self.assertIn("Detection Result", dlg.windowTitle())
            dlg.close()
        finally:
            set_lang("zh")


class FlowGraphOpenFileTest(unittest.TestCase):
    """二.3：流程图跳转管道（V0.7.5 重定向到主界面流程图页新版链路）。

    旧版独立编辑器已弃用归档；跳转 = launch_platform("main", 模板路径)
    → home_jump.handle_args → FlowPage.open_flow_file。"""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_open_file_via_home_jump(self):
        import types
        from unittest import mock

        from PyQt5.QtWidgets import QMainWindow

        from xccv import home_jump
        from xccv.flow_platform import FlowPage

        f = Path(tempfile.mkdtemp()) / "t.json"
        f.write_text(json.dumps({"nodes": [], "links": []}),
                     encoding="utf-8")
        win = QMainWindow()
        page = FlowPage()
        win.setCentralWidget(page)
        win.show()
        self.addCleanup(win.close)
        fake = types.SimpleNamespace(
            FlowGraphWebWindow=__import__("unittest").mock.MagicMock())
        with mock.patch.dict(sys.modules,
                             {"xccv.modeltools.flowgraph_web_window": fake}):
            self.assertEqual(home_jump.handle_args(win, [str(f)]), str(f))
        self.assertEqual(page.current_flow_path, f)
        if getattr(win, "nav_list", None) is not None:
            self.assertEqual(win.nav_list.currentRow(), 2)  # 流程图页已定位


# == 来源模块：test_tst_transfer ==
"""测试平台测试：1 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_v073_round17
"""


# == 来源模块：test_v073_round17 ==
"""回归锁：语言重建与忙时判定。

- 语言重建覆盖面补齐：TrainingWindow.i18n_transfer_children
  ——宿主列表窗语言重建时项目窗跟随（空闲窗原地重建换语言、忙碌窗原样
  过户、隐藏窗不转移）；过户/重建一律重绑回调到新宿主（旧窗即将销毁）；
- 已加载模型纳入忙时判定：TestingWindow.i18n_rebuild_blocked
  含已加载模型；i18n_block_reason 区分"已加载模型"与"任务运行中"。
"""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication

from tests.synthetic import make_labelme_dataset
from xccv.training import project as project_mod
from xccv.training.project import create_project

_APP = QApplication.instance() or QApplication(sys.argv)


def _wait_stats(pw, timeout_s: float = 30.0):
    """项目窗打开后统计已后台化——泵事件直到统计线程收尾。"""
    from PyQt5.QtCore import QEventLoop, QTimer

    deadline = time.monotonic() + timeout_s
    while getattr(pw, "_stats_thread", None) is not None \
            and time.monotonic() < deadline:
        loop = QEventLoop()
        QTimer.singleShot(10, loop.quit)
        loop.exec_()
    QApplication.processEvents()


class ProjectWindowTransferTest(unittest.TestCase):
    """宿主列表窗语言重建 → 项目窗跟随（平台重建路径调用）。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        project_mod.PROJECTS_DIR = Path(self._tmp.name) / "projects"
        det, _ = make_labelme_dataset(Path(self._tmp.name) / "det", n_images=4)
        create_project("ui", str(det), "", "detection")

        from xccv.training.training_window import TrainingWindow

        self._hosts = []
        self.win = self._make_host()
        QApplication.processEvents()

    def _make_host(self):
        from xccv.training.training_window import TrainingWindow

        host = TrainingWindow()
        self._hosts.append(host)
        self.addCleanup(host.close)
        return host

    def _open(self, name="ui"):
        self.win._open_project(name)
        QApplication.processEvents()
        pw = self.win.open_project_windows()[name]
        _wait_stats(pw)  # 统计线程存活会让 busy 判定为真/拒绝关窗
        return pw

    def tearDown(self):
        for host in self._hosts:          # 项目窗逐一关闭，避免窗口/线程泄漏
            for pw in list(host.open_project_windows().values()):
                pw.close()
        QApplication.processEvents()

    def test_idle_window_rebuilt_in_new_language(self):
        """空闲项目窗：原地重建换语言并转移到新宿主，旧窗关闭。"""
        pw = self._open()
        from xccv.i18n import set_lang

        new_host = self._make_host()
        try:
            set_lang("en")  # 模拟 watcher 已把进程缓存切到新语言（重建即 EN）
            self.win.i18n_transfer_children(new_host)
            QApplication.processEvents()
            moved = new_host.open_project_windows().get("ui")
            self.assertIsNotNone(moved, "空闲项目窗未转移到新宿主")
            self.assertIsNot(moved, pw, "空闲项目窗应重建而非原样过户")
            self.assertTrue(moved.isVisible())
            self.assertEqual(moved.btn_page_train.text(), "Training Visuals",
                             "重建后的项目窗未使用新语言渲染")
            self.assertFalse(pw.isVisible(), "旧项目窗未关闭")
            self.assertEqual(self.win.open_project_windows(), {},
                             "旧宿主登记未清空")
            # qt_slots 包装令 bound method 每次访问都是新对象：断言宿主本体
            self.assertIs(moved.on_closed.__self__, new_host)
        finally:
            set_lang("zh")  #3371复位偏好与缓存

    def test_busy_window_transferred_as_is(self):
        """忙碌项目窗（训练中）：原样过户到新宿主，不得关闭，回调重绑。"""
        pw = self._open()
        pw.i18n_rebuild_blocked = lambda: True  # 模拟训练/预检进行中
        new_host = self._make_host()
        self.win.i18n_transfer_children(new_host)
        QApplication.processEvents()
        moved = new_host.open_project_windows().get("ui")
        self.assertIs(moved, pw, "忙碌项目窗应原样过户而非重建")
        self.assertTrue(pw.isVisible(), "忙碌项目窗不得被关闭")
        self.assertIs(pw.on_closed.__self__, new_host,
                      "过户未重绑关闭回调（旧宿主销毁后撞已删 C++ 对象）")
        self.assertIs(pw.on_renamed.__self__, new_host)
        self.assertEqual(self.win.open_project_windows(), {},
                         "旧宿主登记未清空")

    def test_hidden_window_not_transferred(self):
        """已关闭/隐藏的项目窗：不转移。"""
        pw = self._open()
        pw.close()
        QApplication.processEvents()
        new_host = self._make_host()
        self.win.i18n_transfer_children(new_host)
        self.assertEqual(new_host.open_project_windows(), {})

    def test_transfer_failure_keeps_old_window(self):
        """重建失败保旧窗（对齐宿主语义）：过户旧窗并重绑回调。"""
        pw = self._open()
        from xccv.training import training_window as tw_mod

        new_host = self._make_host()
        orig = tw_mod.load_project

        def _boom(name, *a, **k):
            raise RuntimeError("boom")

        tw_mod.load_project = _boom  # 重建路径强制失败
        try:
            self.win.i18n_transfer_children(new_host)
        finally:
            tw_mod.load_project = orig
        QApplication.processEvents()
        moved = new_host.open_project_windows().get("ui")
        self.assertIs(moved, pw, "重建失败应过户旧窗")
        self.assertTrue(pw.isVisible())
        self.assertIs(pw.on_closed.__self__, new_host)


class TestingWindowBusyTest(unittest.TestCase):
    """已加载模型纳入语言重建忙时判定。"""

    def test_loaded_model_blocks_and_reason(self):
        from xccv.testing.testing_window import TestingWindow

        win = TestingWindow()
        self.addCleanup(win.close)
        QApplication.processEvents()
        self.assertFalse(win.i18n_rebuild_blocked())
        self.assertEqual(win.i18n_block_reason(),
                         "任务运行中，语言重开窗口后生效")
        win.model = object()  # 引擎模型占位：重建即丢已加载权重
        self.assertTrue(win.i18n_rebuild_blocked(),
                        "已加载模型未纳入忙时判定")
        self.assertEqual(win.i18n_block_reason(),
                         "已加载模型，语言重开窗口后生效")
        win.model = None
        self.assertFalse(win.i18n_rebuild_blocked())

if __name__ == '__main__':
    unittest.main()

# == 来源模块：test_trn_service_misc（拆并） ==
class InferLogTest(unittest.TestCase):
    """单图推理留痕：耗时/检出数/阈值写入平台日志（推理变慢排障依据）。"""

    def test_infer_current_logs_cost(self):
        from PyQt5.QtWidgets import QApplication

        from xccv.engine.io_utils import imwrite_unicode
        from xccv.engine.models.base import Prediction
        from xccv.testing import testing_window
        from xccv.testing.testing_window import TestingWindow

        _ = QApplication.instance() or QApplication([])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        img_path = Path(tmp.name) / "单图.png"
        imwrite_unicode(str(img_path), np.zeros((30, 40, 3), np.uint8))

        class _FakeModel:
            classes = ["a"]
            task = "detection"

            def predict(self, image, conf=0.25, iou=0.45):
                # boxes 用 ndarray：日志计数不得用真值判空
                return Prediction(labels=[0, 0], scores=[0.9, 0.8],
                                  boxes=np.array([[1, 1, 5, 5], [6, 6, 9, 9]],
                                                 dtype=float))

        win = TestingWindow()
        try:
            win.model = _FakeModel()
            win.classes = ["a"]
            win.task = "detection"
            with self.assertLogs(testing_window.log.name, level="INFO") as cm:
                win._set_image_list([img_path], root=None)
            joined = "\n".join(cm.output)
            self.assertIn("单图推理", joined)
            self.assertIn("40x30", joined)
            self.assertIn("检出 2", joined)
        finally:
            win.close()
            win.deleteLater()

if __name__ == '__main__':
    unittest.main()
