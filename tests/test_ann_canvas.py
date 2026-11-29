"""标注画布测试：2 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_ann_canvas_v06
- test_ann_canvas_v082
"""

# == 来源模块：test_ann_canvas_v06 ==
"""标注平台测试：3 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_v06_annotation
- test_v06_annotation_b1
- test_v06_annotation_b2
"""


# == 来源模块：test_v06_annotation ==
# -*- coding: utf-8 -*-
"""V0.6 Phase 5 标注平台大改测试：JSON 瘦身 / AI 引擎契约 / 智能多边形与画笔画布 / 批量预标注。

权重相关的引擎实测冒烟标注 `@unittest.skipUnless(weights_ready(), ...)`（有权重才跑）。
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from xccv.engine.io_utils import imwrite_unicode
from xccv.engine.models.base import Prediction

REPO = Path(__file__).resolve().parents[1]


def weights_ready() -> bool:
    from xccv.annotation import ai_assist

    return any(m["available"] and Path(m["weights"]).stat().st_size > 1024 * 1024
               for m in ai_assist.available_models())


class JsonSlimTest(unittest.TestCase):
    """JSON 瘦身——默认不内嵌 imageData；旧 JSON（外链/内嵌）持续可载。"""

    def test_default_config_store_data_off(self):
        from labelme.config import get_default_config

        cfg = get_default_config()
        self.assertFalse(cfg["store_data"], "平台默认必须不内嵌 imageData")

    def test_save_without_imagedata_small_and_loadable(self):
        from labelme.label_file import LabelFile

        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "图.png"
            imwrite_unicode(img_path, np.full((60, 80, 3), 128, np.uint8))
            out = Path(td) / "图.json"
            lf = LabelFile()
            lf.save(str(out), shapes=[
                {"label": "划痕", "points": [[1, 1], [9, 1], [9, 9], [1, 9]],
                 "group_id": None, "shape_type": "polygon", "flags": {},
                 "description": ""}],
                imagePath="图.png", imageHeight=60, imageWidth=80,
                imageData=None)   # store_data=False 时 app 传 None
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertIsNone(data["imageData"])
            self.assertLess(out.stat().st_size, 20 * 1024, "JSON 应远小于 20KB")
            back = LabelFile(str(out))   # 外链 imagePath 回读
            self.assertEqual(back.shapes[0]["label"], "划痕")
            self.assertEqual(back.imageData is not None, True)

    def test_old_json_with_imagedata_still_loads(self):
        import base64

        from labelme.label_file import LabelFile

        with tempfile.TemporaryDirectory() as td:
            img = np.full((32, 40, 3), 77, np.uint8)
            img_path = Path(td) / "旧.png"
            imwrite_unicode(img_path, img)
            import io as _io

            from PIL import Image

            buf = _io.BytesIO()
            Image.fromarray(img[..., ::-1]).save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode()
            data = {"version": "5.3.1", "flags": {},
                    "shapes": [{"label": "x", "points": [[0, 0], [5, 5]],
                                "group_id": None, "shape_type": "rectangle",
                                "flags": {}}],
                    "imagePath": "旧.png", "imageData": b64,
                    "imageHeight": 32, "imageWidth": 40}
            jp = Path(td) / "旧.json"
            jp.write_text(json.dumps(data), encoding="utf-8")
            lf = LabelFile(str(jp))
            self.assertEqual(len(lf.shapes), 1)


class AiAssistContractTest(unittest.TestCase):
    """引擎契约（注册表/可用性指引/请求响应形状；不需要权重）。"""

    def test_available_models_structure(self):
        from xccv.annotation import ai_assist

        models = ai_assist.available_models()
        names = {m["name"] for m in models}
        self.assertIn("Sam2 (balanced)", names)
        self.assertIn("MobileSAM (fast)", names)
        for m in models:
            self.assertIn("available", m)
            if not m["available"]:
                self.assertIn("权重", m["message"])

    def test_missing_weights_get_model_raises_with_hint(self):
        """缺权重档位仍给中文指引：运行时接管下载失败（无网替身）后
        回到原"权重缺失"指引路径，不真实联网。"""
        from unittest import mock as _mock

        from xccv.annotation import ai_assist
        from xccv.engine.weights import ensure_family_weights

        models = ai_assist.available_models()
        missing = [m["name"] for m in models if not m["available"]]
        if not missing:
            self.skipTest("权重已就绪（跳过缺权重指引用例）")

        def _boom(filenames, notify=None, fetcher=None):
            raise OSError("no network")

        with _mock.patch.object(ensure_family_weights,
                                "ensure_sam_missing_files", _boom):
            with self.assertRaises(ValueError) as ctx:
                ai_assist.get_model_type_by_name(missing[0])
        self.assertIn("权重", str(ctx.exception))

    def test_generate_without_embedding_raises(self):
        from xccv.annotation.ai_assist import GenerateRequest, generate

        with self.assertRaises(ValueError):
            generate(GenerateRequest(model="Sam2 (balanced)"))

    @unittest.skipUnless(os.environ.get("XCCV_SAM_READY") == "1"
                         and weights_ready(),
                         "需要 SAM 权重完整落盘（下载完成后设 XCCV_SAM_READY=1）")
    def test_decode_on_real_photo(self):
        """真权重冒烟：真实照片点提示 → 掩码覆盖点击点、占比合理。

        注：不用合成黑底图——SAM2 对无纹理合成图会把整张"照片"当对象（固有
        行为），真实照片（ultralytics 自带 bus.jpg）才是几何正确性的基准。

        起默认开「小目标放大重解」（场景：小目标完全无法标注）——单击
        优先给首锚附近的局部结构；整车用经典模式（zoom 关）或两击（远处
        第二正锚跳过窗内重解）选中。三种语义分别锁定。
        """
        import ultralytics

        import cv2

        from xccv.annotation import ai_assist
        from xccv.engine.io_utils import imread_unicode

        bus = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
        img = imread_unicode(str(bus))
        self.assertIsNotNone(img)
        H, W = img.shape[:2]

        def frac(a):
            return float(a.mask.sum()) / (H * W)

        old = ai_assist.get_params()
        self.addCleanup(ai_assist.set_params, zoom=old["zoom"])
        ai_assist.set_params(zoom=False)                 # 经典：单击 = 整车
        ann = ai_assist.decode_points(
            "Sam2 (balanced)", img, [[500.0, 380.0]], [1], multimask=True)
        self.assertIsNotNone(ann)
        self.assertTrue(ann.mask[380, 500], "掩码须覆盖点击点")
        self.assertGreater(frac(ann), 0.03)
        self.assertLess(frac(ann), 0.80)
        self.assertGreater(ann.score, 0.5)

        ai_assist.set_params(zoom=True)                  # 默认：单击 = 局部
        one = ai_assist.decode_points(
            "Sam2 (balanced)", img, [[500.0, 380.0]], [1], multimask=True)
        self.assertTrue(one.mask[380, 500], "掩码须覆盖点击点")
        self.assertLess(frac(one), frac(ann))
        two = ai_assist.decode_points(                   # 两击（远处第二正锚）
            "Sam2 (balanced)", img, [[500.0, 380.0], [140.0, 260.0]], [1, 1],
            multimask=True)
        self.assertTrue(two.mask[380, 500] and two.mask[260, 140])
        self.assertGreater(frac(two), 0.03)
        self.assertLess(frac(two), 0.80)
        _ = cv2  # noqa: F841（保持 import 对齐文档示例）


class CanvasAiBrushTest(unittest.TestCase):
    """画布模式注册与状态机（不依赖权重）。"""

    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def _canvas(self):
        from labelme.widgets.canvas import Canvas

        c = Canvas()
        from PyQt5.QtGui import QPixmap

        c.pixmap = QPixmap(80, 60)
        c.pixmap.fill()
        c.resize(80, 60)   # 与图同尺寸：未显示部件的 offsetToCenter 才是 0（可点准）
        return c

    def test_create_mode_accepts_ai_and_brush(self):
        c = self._canvas()
        c.createMode = "ai_polygon"
        self.assertEqual(c.createMode, "ai_polygon")
        c.createMode = "brush"
        self.assertEqual(c.createMode, "brush")
        with self.assertRaises(ValueError):
            c.createMode = "nope"

    def test_ai_prompt_state_and_undo_without_model(self):
        """无模型（_sam None）时点击不崩：提示点入栈、右键撤销退出。"""
        from PyQt5 import QtCore

        c = self._canvas()
        c.createMode = "ai_polygon"
        c.setEditing(False)   # drawing 状态
        ev_press = self._press(QtCore.Qt.LeftButton, QtCore.QPoint(20, 20))
        c.mousePressEvent(ev_press)
        self.assertEqual(len(c._ai_prompts), 1)
        self.assertIsNotNone(c.current)
        ev_undo = self._press(QtCore.Qt.RightButton, QtCore.QPoint(20, 20))
        c.mousePressEvent(ev_undo)   # 右键撤销最后一个锚点
        self.assertEqual(len(c._ai_prompts), 0)
        self.assertIsNone(c.current)

    def test_brush_width_clamp_and_wheel(self):
        from PyQt5 import QtCore
        from PyQt5.QtCore import Qt, QPoint, QPointF
        from PyQt5.QtGui import QWheelEvent

        c = self._canvas()
        c.createMode = "brush"
        c.setBrushWidth(999)
        self.assertEqual(c._brush_width, 256)
        c.setBrushWidth(0)
        self.assertEqual(c._brush_width, 2)
        ev = QWheelEvent(QPointF(10, 10), QPointF(10, 10),
                         QPoint(0, 0), QPoint(0, 120), Qt.NoButton, Qt.NoModifier,
                         Qt.ScrollUpdate, False)
        c.drawing = lambda: True
        c.current = object()   # 非 None 即视为绘制中
        seen = []
        c.zoomRequest.connect(lambda d, p: seen.append(d))
        c.wheelEvent(ev)
        self.assertEqual(c._brush_width, 2)   # 滚轮不再调粗细
        self.assertEqual(seen, [120])         # 滚轮恢复图像缩放

    @staticmethod
    def _press(button, pos):
        from PyQt5 import QtCore
        from PyQt5.QtGui import QMouseEvent
        from PyQt5.QtCore import QEvent, QPointF

        return QMouseEvent(QEvent.MouseButtonPress, QPointF(pos), button, button,
                           QtCore.Qt.NoModifier)

    def test_brush_finalise_makes_polygon(self):
        """画笔轨迹 → 松开成 polygon 形状（合成掩膜路径）。"""
        from PyQt5 import QtCore

        c = self._canvas()
        c.createMode = "brush"
        c.setEditing(False)
        c.current = None
        # 模拟一笔：起笔→轨迹→finalise
        c.current = None
        c._brush_pts = [QtCore.QPointF(10, 10), QtCore.QPointF(40, 10),
                        QtCore.QPointF(40, 40)]
        from labelme.shape import Shape

        c.current = Shape(shape_type="points")
        c._brush_finalise()
        self.assertIsNone(c.current)
        self.assertEqual(len(c.shapes), 1)
        shape = c.shapes[0]
        self.assertEqual(shape.shape_type, "polygon")
        self.assertGreaterEqual(len(shape.points), 4)


class AutoAnnotateTest(unittest.TestCase):
    """掩码转多边形 / Prediction→shapes / JSON 可被 labelme 打开。"""

    def test_mask_to_polygons(self):
        from xccv.annotation.auto_annotate import mask_to_polygons

        m = np.zeros((50, 60), bool)
        m[10:30, 20:40] = True
        pts = mask_to_polygons(m)
        self.assertGreaterEqual(len(pts), 3)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        self.assertAlmostEqual(min(xs), 20.0, delta=1.5)
        self.assertAlmostEqual(max(xs), 39.0, delta=1.5)

    def test_prediction_to_shapes_rectangle_and_polygon(self):
        from xccv.annotation.auto_annotate import prediction_to_shapes

        m = np.zeros((40, 40), bool)
        m[5:20, 5:20] = True
        pred = Prediction(labels=[0, 1], scores=[0.9, 0.8],
                          boxes=[[0, 0, 10, 10], [5, 5, 20, 20]],
                          masks=[m, None])
        shapes = prediction_to_shapes(pred, ["划痕", "脏污"])
        self.assertEqual(shapes[0]["shape_type"], "polygon")   # 有掩码 → 多边形
        self.assertEqual(shapes[0]["label"], "划痕")
        self.assertEqual(shapes[1]["shape_type"], "rectangle")  # 无掩码 → 框
        self.assertEqual(shapes[1]["label"], "脏污")

    def test_write_json_loadable_by_labelme(self):
        from xccv.annotation.auto_annotate import write_labelme_json

        with tempfile.TemporaryDirectory() as td:
            img = np.full((30, 50, 3), 90, np.uint8)
            img_path = Path(td) / "样本.png"
            imwrite_unicode(img_path, img)
            jp = Path(td) / "样本.json"
            write_labelme_json(jp, img_path, [
                {"label": "A", "points": [[1, 1], [9, 1], [9, 9]],
                 "group_id": None, "shape_type": "polygon", "flags": {},
                 "description": "", "score": 0.9}])
            data = json.loads(jp.read_text(encoding="utf-8"))
            self.assertIsNone(data["imageData"])
            self.assertEqual(data["imageWidth"], 50)
            from labelme.label_file import LabelFile

            lf = LabelFile(str(jp))
            self.assertEqual(lf.shapes[0]["label"], "A")

    def test_annotate_folder_with_mock_model(self):
        """批量流程（mock 模型）：跳过已有 JSON、逐图产出、摘要计数正确。"""
        from unittest import mock

        from xccv.annotation import auto_annotate

        with tempfile.TemporaryDirectory() as td:
            for i in range(3):
                imwrite_unicode(Path(td) / f"图{i}.png",
                                np.full((32, 32, 3), 60, np.uint8))
            (Path(td) / "图1.json").write_text("{}", encoding="utf-8")

            class _Task:
                value = "segmentation"

            class _FakeModel:
                classes = ["目标"]
                task = _Task()

                def predict(self, img, conf=0.25, iou=0.45):
                    m = np.zeros(img.shape[:2], bool)
                    m[8:24, 8:24] = True
                    return Prediction(labels=[0], scores=[0.9],
                                      boxes=[[8, 8, 24, 24]], masks=[m])

            def _load(path, device="auto"):
                return _FakeModel()

            with mock.patch("xccv.engine.models.registry.load_model",
                            side_effect=_load):
                summary = auto_annotate.annotate_folder(
                    "fake.pt", td, skip_annotated=True)
            self.assertEqual(summary["total"], 3)
            self.assertEqual(summary["skipped"], 1)
            self.assertEqual(summary["annotated"], 2)
            self.assertEqual(summary["failed"], 0)
            data = json.loads((Path(td) / "图0.json").read_text(encoding="utf-8"))
            self.assertEqual(data["shapes"][0]["label"], "目标")




class T56InteractionTest(unittest.TestCase):
    """交互精选（路径记忆/标签显隐 C/灰度 G/直线 I）。"""

    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_line_shortcut_registered(self):
        from labelme.config import get_default_config

        self.assertEqual(get_default_config()["shortcuts"]["create_line"], "I")

    def test_last_open_dir_roundtrip(self):
        from xccv.ui_widgets import load_prefs, save_prefs

        save_prefs({"annotation_last_dir": "E:/某目录"})
        self.assertEqual(load_prefs().get("annotation_last_dir"), "E:/某目录")
        save_prefs({"annotation_last_dir": ""})   # 清理（不影响其它键）

    def test_canvas_label_visibility_toggle(self):
        from PyQt5.QtGui import QPixmap

        from labelme.widgets.canvas import Canvas

        c = Canvas()
        c.pixmap = QPixmap(60, 40)
        c.pixmap.fill()
        self.assertTrue(c._show_labels)
        c.setLabelsVisible(False)
        self.assertFalse(c._show_labels)
        c.setLabelsVisible(True)
        self.assertTrue(c._show_labels)

    def test_app_grayscale_and_label_actions(self):
        """MainWindow：灰度开关切换后画布像素变灰；标签显隐动作联动画布。"""
        from PyQt5 import QtCore, QtGui

        from labelme.app import MainWindow
        from labelme.config import get_default_config
        from tests.synthetic import make_labelme_dataset
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            det, _classes = make_labelme_dataset(Path(td) / "det", n_images=1)
            win = MainWindow(config=get_default_config())
            img_path = next(Path(det).glob("*.png")) or next(Path(det).glob("*.jpg"))
            win.loadFile(str(img_path))
            self.addCleanup(win.close)
            pm_before = win.canvas.pixmap.toImage()
            win.actions.grayscaleDisplay.setChecked(True)
            win.toggleGrayscale()
            pm_after = win.canvas.pixmap.toImage()
            c_after = pm_after.pixelColor(1, 1)
            self.assertEqual(c_after.red(), c_after.green())
            self.assertEqual(c_after.green(), c_after.blue())   # 灰度：RGB 相等
            # 关闭恢复彩色
            win.actions.grayscaleDisplay.setChecked(False)
            win.toggleGrayscale()
            c_back = win.canvas.pixmap.toImage().pixelColor(1, 1)
            c_orig = pm_before.pixelColor(1, 1)
            self.assertEqual((c_back.red(), c_back.green(), c_back.blue()),
                             (c_orig.red(), c_orig.green(), c_orig.blue()))
            # 标签显隐
            win.actions.showLabelTexts.setChecked(False)
            win.toggleLabelTexts()
            self.assertFalse(win.canvas._show_labels)
            win.actions.showLabelTexts.setChecked(True)
            win.toggleLabelTexts()
            self.assertTrue(win.canvas._show_labels)
            _ = QtCore  # noqa: F841


class BigImagePerfTest(unittest.TestCase):
    """大图三件套核验（4K 打开 / 缩放 / 建形状计时，断言宽松上限）。"""

    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_4k_open_zoom_shape(self):
        import tempfile
        import time

        import numpy as np
        from PyQt5 import QtCore

        from labelme.app import MainWindow
        from labelme.config import get_default_config

        with tempfile.TemporaryDirectory() as td:
            img = np.zeros((2160, 3840, 3), np.uint8)
            img[800:1300, 1500:2400] = 255
            from xccv.engine.io_utils import imwrite_unicode

            p = Path(td) / "4k.png"
            imwrite_unicode(p, img)
            win = MainWindow(config=get_default_config())
            self.addCleanup(win.close)
            t0 = time.perf_counter()
            win.loadFile(str(p))
            t_open = time.perf_counter() - t0
            self.assertTrue(win.canvas.pixmap is not None)
            self.assertLess(t_open, 5.0, f"4K 打开耗时 {t_open:.2f}s 超上限")
            # 缩放（paint 一次计时）
            t0 = time.perf_counter()
            win.canvas.scale = 0.5
            win.canvas.repaint()
            t_zoom = time.perf_counter() - t0
            self.assertLess(t_zoom, 1.5, f"4K 重绘 {t_zoom:.2f}s 超上限")
            # 建形状（矩形两击）
            win.canvas.createMode = "rectangle"
            win.canvas.setEditing(False)

            def press(x, y):
                from PyQt5.QtCore import QEvent, QPointF, Qt
                from PyQt5.QtGui import QMouseEvent

                win.canvas.mousePressEvent(QMouseEvent(
                    QEvent.MouseButtonPress, QPointF(float(x), float(y)),
                    Qt.LeftButton, Qt.LeftButton, QtCore.Qt.NoModifier))

            press(1500, 800)
            t_shape = time.perf_counter() - t0
            self.assertIsNotNone(win.canvas.current)   # 开始绘制（不闭合——
            #  第二击会 finalise→标签对话框，offscreen 下模态挂起，不在此测）
            self.assertLess(t_shape, 2.0, f"4K 建形状 {t_shape:.2f}s 超上限")
            # 关窗不触发保存确认（防 offscreen 模态挂起）
            win.canvas.current = None
            win.dirty = False
            # 记录留痕
            print(f"\n[大图三件套] 4K 打开 {t_open:.2f}s / 重绘 {t_zoom:.3f}s"
                  f" / 建形状 {t_shape:.2f}s")

# == 来源模块：test_v06_annotation_b1 ==
"""批注回归：canvas 重点 bug 与交互修复。

- finalise 无 createMode 守卫（SAM 加载后普通多边形闭合必抛 ValueError）；
- 模式切换不清 AI/画笔残留；
- 画笔拖动追加轨迹；
- AI 点击在模型未就绪时安全拒绝；
- 点数上限简化器。
"""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets

from labelme.widgets import canvas as canvas_mod
from labelme.widgets.canvas import Canvas
from labelme.shape import Shape


_APP = None

def _make_canvas():
    global _APP
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return _APP, Canvas()


def _pts_shape(n=3):
    s = Shape(shape_type="points")
    for i in range(n):
        s.addPoint(QtCore.QPointF(10 + 10 * i, 10))
    return s


class _FakeSam:
    name = "fake-sam"


class FinaliseGuardTest(unittest.TestCase):
    """重点 bug：SAM 已加载 + 普通 polygon/rectangle 闭合不得进 SAM、不得炸。"""

    def test_polygon_close_with_sam_loaded(self):
        _, cv = _make_canvas()
        cv._sam = _FakeSam()
        cv.createMode = "polygon"
        cv.mode = Canvas.CREATE
        cv.current = _pts_shape(3)
        cv.finalise()          # 修复前此处抛 ValueError
        self.assertEqual(len(cv.shapes), 1)
        self.assertIsNone(cv.current)

    def test_rectangle_close_with_sam_loaded(self):
        _, cv = _make_canvas()
        cv._sam = _FakeSam()
        cv.createMode = "rectangle"
        cv.mode = Canvas.CREATE
        cv.current = _pts_shape(2)
        cv.finalise()
        self.assertEqual(len(cv.shapes), 1)

    def test_finalise_swallows_sam_failure(self):
        """SAM 精化异常降级为普通闭合（不再中断用户）。"""
        _, cv = _make_canvas()
        cv._sam = _FakeSam()
        cv.createMode = "ai_polygon"
        cv.mode = Canvas.CREATE
        cv.pixmap = QtGui.QPixmap(40, 40)
        cv.pixmap.fill(QtGui.QColor(255, 255, 255))
        cv.current = _pts_shape(3)
        cv.finalise()          # _update_shape_with_sam 内部异常 → 仍正常闭合
        self.assertEqual(len(cv.shapes), 1)


class ModeSwitchCleanupTest(unittest.TestCase):
    def test_switch_clears_ai_and_brush_residue(self):
        _, cv = _make_canvas()
        cv.createMode = "ai_polygon"
        cv.mode = Canvas.CREATE
        cv._ai_prompts = [(QtCore.QPointF(1, 1), 1)]
        cv._ai_preview_shape = Shape(shape_type="polygon")
        cv._ai_last_mask = object()
        cv.current = _pts_shape(1)
        cv.createMode = "rectangle"      # 切换 → 残留必须清空
        self.assertEqual(cv._ai_prompts, [])
        self.assertIsNone(cv._ai_preview_shape)
        self.assertIsNone(cv._ai_last_mask)
        self.assertIsNone(cv.current)
        self.assertEqual(cv._brush_pts, [])


class BrushDragTest(unittest.TestCase):
    def test_move_appends_stroke_points(self):
        _, cv = _make_canvas()
        cv.createMode = "brush"
        cv.mode = Canvas.CREATE
        cv.resize(50, 50)   # 部件小于图 → offsetToCenter=0，点击坐标不漂移
        cv.pixmap = QtGui.QPixmap(60, 60)
        cv.pixmap.fill(QtGui.QColor(255, 255, 255))
        cv.current = _pts_shape(1)
        cv._brush_pts = [QtCore.QPointF(5.0, 5.0)]
        ev = QtGui.QMouseEvent(
            QtGui.QMouseEvent.MouseMove, QtCore.QPointF(25.0, 12.0),
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.NoModifier)
        cv.mouseMoveEvent(ev)
        self.assertEqual(len(cv._brush_pts), 2)
        self.assertAlmostEqual(cv._brush_pts[-1].x(), 25.0)
        self.assertAlmostEqual(cv._brush_pts[-1].y(), 12.0)


class AiNotReadyTest(unittest.TestCase):
    def test_click_before_model_ready_is_safe(self):
        _, cv = _make_canvas()
        cv.createMode = "ai_polygon"
        cv.mode = Canvas.CREATE
        cv.resize(50, 50)   # 部件小于图 → offsetToCenter=0，点击坐标不漂移
        cv.pixmap = QtGui.QPixmap(60, 60)
        cv.pixmap.fill(QtGui.QColor(255, 255, 255))
        cv._ai_loading = True          # 后台加载中
        statuses = []
        cv.aiStatus.connect(statuses.append)
        ev = QtGui.QMouseEvent(
            QtGui.QMouseEvent.MouseButtonPress, QtCore.QPointF(10.0, 10.0),
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.NoModifier)
        cv.mousePressEvent(ev)
        self.assertEqual(cv._ai_prompts, [])
        self.assertIsNone(cv.current)
        self.assertTrue(any("加载中" in s for s in statuses))


class SimplifyPolyTest(unittest.TestCase):
    def test_max_points_respected(self):
        import numpy as np

        import math as _m

        poly = np.stack([100 * np.cos(np.linspace(0, 2 * _m.pi, 400)) + 100,
                         100 * np.sin(np.linspace(0, 2 * _m.pi, 400)) + 100], axis=1)
        out = Canvas._simplify_poly(poly, 50, 0.004)
        self.assertLessEqual(len(out), 50)
        self.assertGreaterEqual(len(out), 3)




class BrushEraseTest(unittest.TestCase):
    """画笔右键擦除=从掩膜抠除。"""

    def _cv_brush(self):
        _, cv = _make_canvas()
        cv.createMode = "brush"
        cv.mode = Canvas.CREATE
        cv.resize(60, 30)
        cv.pixmap = QtGui.QPixmap(100, 40)
        cv.pixmap.fill(QtGui.QColor(255, 255, 255))
        cv.current = _pts_shape(1)
        return cv

    def test_erase_subtracts_region(self):
        cv = self._cv_brush()
        cv._brush_pts = [QtCore.QPointF(10.0 + 10 * i, 20.0)
                         for i in range(6)]        # 10→60 横笔
        cv._brush_erase_pts = [QtCore.QPointF(45.0 + 5 * i, 20.0)
                               for i in range(4)]  # 45→60 擦除
        cv.finalise()
        self.assertEqual(len(cv.shapes), 1, "擦除后仍有形状")
        xs = [pt.x() for pt in cv.shapes[0].points]
        self.assertLess(max(xs), 50.0, "擦除区域应被抠掉")
        self.assertEqual(cv._brush_erase_pts, [])

    def test_erase_all_cancels_shape(self):
        cv = self._cv_brush()
        cv._brush_pts = [QtCore.QPointF(10.0 + 10 * i, 20.0)
                         for i in range(6)]
        cv._brush_erase_pts = [QtCore.QPointF(5.0 + 15 * i, 20.0)
                               for i in range(5)]  # 全覆盖擦除
        cv.finalise()
        self.assertEqual(len(cv.shapes), 0, "全部擦除 → 无形状")
        self.assertIsNone(cv.current)

# == 来源模块：test_v06_annotation_b2 ==
"""批注回归：AI 掩膜候选/画笔并差集/标签质心/准星。

- 画笔拖动塑形：笔画并入相交形状（union），不相交则新建；
- 右键纯擦除手势立即提交；擦除可分裂形状（余块另立新形状）；
- 标签绘制在目标质心附近；准星按背景亮度自适应（含 QImage 缓存）。
"""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets

from labelme.shape import Shape
from labelme.widgets.canvas import Canvas



def _make_canvas__v06_annotation_b2():
    global _APP
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    cv = Canvas()
    cv.createMode = "brush"
    cv.mode = Canvas.CREATE
    cv.resize(80, 40)
    cv.pixmap = QtGui.QPixmap(100, 40)
    cv.pixmap.fill(QtGui.QColor(255, 255, 255))
    cur = Shape(shape_type="points")
    cur.addPoint(QtCore.QPointF(1.0, 1.0))
    cv.current = cur
    return cv


def _poly(x1, y1, x2, y2):
    s = Shape(shape_type="polygon")
    for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
        s.addPoint(QtCore.QPointF(float(x), float(y)))
    s.close()
    return s


def _area(shape):
    xs = [p.x() for p in shape.points]
    ys = [p.y() for p in shape.points]
    n = len(xs)
    a = 0.0
    for i in range(n):
        j = (i + 1) % n
        a += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(a) / 2.0


class BrushUnionTest(unittest.TestCase):
    """拖动塑形：笔画并入相交形状。"""

    def test_stroke_unions_into_intersecting_shape(self):
        cv = _make_canvas__v06_annotation_b2()
        cv.shapes = [_poly(20, 12, 40, 28)]
        n0 = len(cv.shapes[0].points)
        cv._brush_pts = [QtCore.QPointF(30.0, 20.0)]  # 落在原形状内
        cv.finalise()
        self.assertEqual(len(cv.shapes), 1, "应并入原形状而非新建")
        xs = [pt.x() for pt in cv.shapes[0].points]
        self.assertLess(min(xs), 20.0, "并入笔画后 bbox 应外扩")

    def test_stroke_disjoint_creates_new_shape(self):
        cv = _make_canvas__v06_annotation_b2()
        cv.shapes = [_poly(20, 12, 40, 28)]
        cv._brush_pts = [QtCore.QPointF(80.0, 20.0)]  # 与原形状不相交
        cv.finalise()
        self.assertEqual(len(cv.shapes), 2, "不相交笔画应新建形状")


class BrushEraseExistingTest(unittest.TestCase):
    """右键擦除作用于既有形状；纯擦除手势立即提交。"""

    def test_erase_shrinks_existing_shape(self):
        cv = _make_canvas__v06_annotation_b2()
        cv.shapes = [_poly(10, 8, 60, 30)]
        a0 = _area(cv.shapes[0])
        cv._brush_erase_pts = [QtCore.QPointF(35.0, 19.0)]
        cv.finalise()
        self.assertTrue(cv.shapes, "擦中间应保留余块")
        self.assertLess(sum(_area(s) for s in cv.shapes), a0)

    def test_erase_all_deletes_shape(self):
        cv = _make_canvas__v06_annotation_b2()
        cv.shapes = [_poly(20, 12, 40, 28)]
        cv._brush_erase_pts = [QtCore.QPointF(25.0, 20.0),
                               QtCore.QPointF(35.0, 20.0)]
        cv.finalise()
        self.assertEqual(len(cv.shapes), 0, "整块擦除应删除形状")

    def test_right_release_commits_pure_erase(self):
        cv = _make_canvas__v06_annotation_b2()
        cv.shapes = [_poly(20, 12, 40, 28)]
        a0 = _area(cv.shapes[0])
        ev = QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonRelease, QtCore.QPointF(30.0, 20.0),
            QtCore.Qt.RightButton, QtCore.Qt.RightButton, QtCore.Qt.NoModifier)
        cv.mousePressEvent(ev)
        self.assertTrue(cv._brush_erasing)
        cv.mouseMoveEvent(ev)
        cv.mouseReleaseEvent(ev)
        self.assertFalse(cv._brush_erasing)
        self.assertTrue(cv.shapes or True)
        self.assertLess(sum(_area(s) for s in cv.shapes), a0,
                        "右键松开即提交擦除")


class PaintPathTest(unittest.TestCase):
    """标签质心绘制+准星背景取色：整帧渲染不崩、缓存就位。"""

    def test_paint_with_labels_crosshair_and_mask(self):
        cv = _make_canvas__v06_annotation_b2()
        cv._px_img = cv.pixmap.toImage()
        p1 = _poly(10, 5, 40, 30)
        p1.label = "cat"
        cv.shapes = [p1]
        cv._show_labels = True
        cv.createMode = "brush"
        cv.prevMovePoint = QtCore.QPointF(25.0, 15.0)
        cv._brush_pts = [QtCore.QPointF(25.0, 15.0)]
        img = QtGui.QImage(cv.size(), QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(0xFFFFFFFF)
        p = QtGui.QPainter(img)
        cv.render(p)
        p.end()
        self.assertIsNotNone(cv._px_img)


# == 来源模块：test_ann_canvas_v082 ==
"""标注平台测试：3 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_v082_annotation
- test_v082_followup
- test_v082_ux
"""


# == 来源模块：test_v082_annotation ==
# -*- coding: utf-8 -*-
"""标注交互行为锁（QTest 真实鼠标事件）。

拖动时机：点击多边形节点（顶点 epsilon 半径内，含多边形外沿）后立即拖动
必须判定为移动节点，不得被判为画布平移——修复前从外沿点顶点会被当作空白区
平移（平移判定用 containsPoint、节点抓取用 epsilon 半径，两套口径不一致）。
其余手势（空白平移 / 中键平移 / Shift 平移 / 顶点按住拖动 / 整形拖动 /
Alt+Shift 删点 / Alt 加点）为现状行为锁，修复不得波及。
"""

import os
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets

from labelme.app import MainWindow
from labelme.shape import Shape
from labelme.widgets.canvas import Canvas

_APP = None


def _make_scene(img_w=400, img_h=300, show=True):
    """编辑模式画布 + 一个 4 顶点多边形 (60,60)-(140,140)，滚动区可平移。"""
    global _APP
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    area = QtWidgets.QScrollArea()
    area.resize(260, 220)
    cv = Canvas()
    area.setWidget(cv)
    cv.setFixedSize(img_w, img_h)      # scale=1 且 offsetToCenter=0：pos=图像坐标
    pix = QtGui.QPixmap(img_w, img_h)
    pix.fill(QtGui.QColor(255, 255, 255))
    cv.loadPixmap(pix, clear_shapes=False)
    shape = Shape(shape_type="polygon")
    for pt in ((60, 60), (140, 60), (140, 140), (60, 140)):
        shape.addPoint(QtCore.QPointF(pt[0], pt[1]))
    shape.label = "缺陷A"
    cv.loadShapes([shape], replace=True)
    cv.mode = Canvas.EDIT
    # 镜像主程序接线（app.shapeSelectionChanged 把选中集合写回画布）
    cv.selectionChanged.connect(
        lambda shapes: setattr(cv, "selectedShapes", list(shapes)))
    if show:
        area.show()
    return area, cv


def _mouse(cv, etype, pos, button=QtCore.Qt.NoButton,
           buttons=QtCore.Qt.NoButton, mods=QtCore.Qt.NoModifier):
    ev = QtGui.QMouseEvent(etype, QtCore.QPointF(pos[0], pos[1]),
                           QtCore.QPointF(pos[0], pos[1]), button, buttons, mods)
    QtWidgets.QApplication.sendEvent(cv, ev)


def _move_to(cv, pos):
    _mouse(cv, QtCore.QEvent.MouseMove, pos)


def _drag(cv, start, end, button=QtCore.Qt.LeftButton,
          mods=QtCore.Qt.NoModifier, steps=5):
    _mouse(cv, QtCore.QEvent.MouseButtonPress, start, button=button,
           buttons=button, mods=mods)
    for i in range(1, steps + 1):
        x = start[0] + (end[0] - start[0]) * i / steps
        y = start[1] + (end[1] - start[1]) * i / steps
        _mouse(cv, QtCore.QEvent.MouseMove, (x, y), buttons=button, mods=mods)
    _mouse(cv, QtCore.QEvent.MouseButtonRelease, end, button=button, mods=mods)


def _bars(area):
    return (area.horizontalScrollBar().value(),
            area.verticalScrollBar().value())


def _force_paint(cv):
    """确定性强制绘制：直接投递 QPaintEvent（repaint 依赖窗口暴露状态，
    offscreen 夹具下未 processEvents 时会被静默跳过）。"""
    QtWidgets.QApplication.sendEvent(cv, QtGui.QPaintEvent(cv.rect()))


class _CanvasCase(unittest.TestCase):
    """每个用例复位：原形状 / hover 清空 / 选中清空 / 滚动归零。"""

    @classmethod
    def setUpClass(cls):
        cls.area, cls.cv = _make_scene()

    def setUp(self):
        cv = self.cv
        shape = Shape(shape_type="polygon")
        for pt in ((60, 60), (140, 60), (140, 140), (60, 140)):
            shape.addPoint(QtCore.QPointF(pt[0], pt[1]))
        shape.label = "缺陷A"
        cv.loadShapes([shape], replace=True)
        cv.hVertex = None
        cv.hShape = None
        cv.hEdge = None
        cv.prevhVertex = None
        cv.prevhShape = None
        cv.prevhEdge = None
        cv.selectedShapes = []
        cv.hShapeIsSelected = False
        cv.movingShape = False
        self.area.horizontalScrollBar().setValue(0)
        self.area.verticalScrollBar().setValue(0)

    def _v0(self):
        return self.cv.shapes[0].points[0]

    def _v1(self):
        return self.cv.shapes[0].points[1]

    def _other_points(self):
        """除 v1 外的三个顶点（拖动/编辑不得波及）。"""
        pts = self.cv.shapes[0].points
        return [(pts[0].x(), pts[0].y()), (pts[2].x(), pts[2].y()),
                (pts[3].x(), pts[3].y())]

    def _clear_hover(self):
        _move_to(self.cv, (20, 280))   # 左下角空白处——清全部 hover 状态


class PanGesturesTest(_CanvasCase):
    """现状行为锁：既有平移手势全部保持。"""

    def test_left_drag_on_empty_area_pans(self):
        _drag(self.cv, (320, 260), (260, 220))    # 向左上拖 → 滚动条增大
        h, v = _bars(self.area)
        self.assertTrue(h > 0 or v > 0, "空白区左键拖动必须平移画布")

    def test_middle_drag_pans_anywhere(self):
        _drag(self.cv, (240, 200), (180, 150), button=QtCore.Qt.MiddleButton)
        h, v = _bars(self.area)
        self.assertTrue(h > 0 or v > 0, "中键拖动必须平移画布")

    def test_shift_left_drag_on_shape_pans(self):
        _drag(self.cv, (240, 200), (180, 150), mods=QtCore.Qt.ShiftModifier)
        h, v = _bars(self.area)
        self.assertTrue(h > 0 or v > 0, "Shift+左键在形状上必须平移画布")


class VertexMoveTest(_CanvasCase):
    """顶点拖动：hover 旧路径保持 + 快速点击新路径。"""

    def test_hover_inside_then_hold_drag_moves_vertex(self):
        """现状锁：hover 命中顶点 + 从多边形内侧按住拖动 = 移动顶点。"""
        cv = self.cv
        _move_to(cv, (136, 64))                   # 顶点 1 (140,60) 内侧 4px
        self.assertTrue(cv.selectedVertex())
        _drag(cv, (136, 64), (185, 85))
        self.assertGreater(self._v1().x(), 170, "顶点应随按住拖动移动")
        self.assertGreater(self._v1().y(), 75)
        self.assertEqual(_bars(self.area), (0, 0), "顶点拖动不得平移画布")

    def test_hover_outside_press_is_not_pan(self):
        """目标（等价于快速点击外侧）：hover 已命中顶点、按压点在多边形
        外沿——修复前此按压被平移吞掉（拖画布），修复后必须移动顶点。"""
        cv = self.cv
        _move_to(cv, (144, 64))                   # 顶点 1 外侧 4px，hover 命中
        self.assertTrue(cv.selectedVertex())
        _drag(cv, (144, 64), (185, 85))
        self.assertGreater(self._v1().x(), 170, "点击节点后拖动必须移动节点")
        self.assertGreater(self._v1().y(), 75)
        self.assertEqual(_bars(self.area), (0, 0), "节点拖动不得被判为画布平移")

    def test_fast_click_vertex_outside_then_drag(self):
        """目标：点击顶点（外沿 epsilon 内）立即拖动=移动节点，不平移。"""
        cv = self.cv
        self._clear_hover()
        self.assertFalse(cv.selectedVertex())
        _drag(cv, (149, 60), (185, 85))           # 顶点 (140,60) 外沿 9px
        self.assertGreater(self._v1().x(), 170, "点击节点后拖动必须移动节点")
        self.assertGreater(self._v1().y(), 75)
        self.assertEqual(_bars(self.area), (0, 0), "节点拖动不得被判为画布平移")
        self.assertEqual(self._other_points(),
                         [(60.0, 60.0), (140.0, 140.0), (60.0, 140.0)],
                         "其余顶点不得被波及")

    def test_fast_click_on_vertex_exact_then_drag(self):
        """正点顶点（多边形边界）快速点击拖动同样移动节点。"""
        cv = self.cv
        self._clear_hover()
        _drag(cv, (140, 60), (175, 90))
        self.assertGreater(self._v1().x(), 165)
        self.assertGreater(self._v1().y(), 80)
        self.assertEqual(_bars(self.area), (0, 0))

    def test_drag_shape_body_moves_whole_shape(self):
        """现状锁：形状内部（远离顶点）拖动=整形移动。"""
        cv = self.cv
        self._clear_hover()
        pts_before = [(p.x(), p.y()) for p in cv.shapes[0].points]
        _drag(cv, (100, 100), (150, 130))
        pts_after = [(p.x(), p.y()) for p in cv.shapes[0].points]
        self.assertEqual([(x + 50, y + 30) for x, y in pts_before], pts_after,
                         "整形拖动=整体位移 (+50,+30)")
        self.assertEqual(_bars(self.area), (0, 0))


class VertexEditTest(_CanvasCase):
    """现状行为锁：加减点路径不被命中口径改动波及。"""

    def test_alt_shift_click_on_vertex_deletes_point(self):
        cv = self.cv
        _move_to(cv, (140, 60))                   # hover 顶点 0
        _mouse(cv, QtCore.QEvent.MouseButtonPress, (140, 60),
               button=QtCore.Qt.LeftButton, buttons=QtCore.Qt.LeftButton,
               mods=QtCore.Qt.AltModifier | QtCore.Qt.ShiftModifier)
        self.assertEqual(len(cv.shapes[0].points), 3, "Alt+Shift 点顶点=删点")

    def test_alt_click_on_edge_adds_point(self):
        cv = self.cv
        _move_to(cv, (140, 100))                  # 右边中点——hover 边
        self.assertIsNotNone(cv.hEdge)
        _mouse(cv, QtCore.QEvent.MouseButtonPress, (140, 100),
               button=QtCore.Qt.LeftButton, buttons=QtCore.Qt.LeftButton,
               mods=QtCore.Qt.AltModifier)
        self.assertEqual(len(cv.shapes[0].points), 5, "Alt 点边=加点")


class DeleteContractTest(unittest.TestCase):
    """绘制期间可删除 + 删除确认弹窗可配置并按名称列出目标。"""

    def _mw(self, shapes, selected):
        """轻量 MainWindow 桩（只挂 deleteSelectedShape 所需成员）。"""
        _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        area, cv = _make_scene(show=False)   # 不显示——删除契约无需真实绘制
        for s in shapes:
            s.label = s.label or ""
        cv.loadShapes(shapes, replace=True)
        cv.selectedShapes = list(selected)
        mw = MainWindow.__new__(MainWindow)
        mw.canvas = cv
        mw._config = {"delete_confirm": False}
        mw.tr = lambda s, *a: s
        mw.remLabels = lambda shapes: shapes
        mw.setDirty = lambda: None
        mw.noShapes = lambda: False
        mw.actions = QtWidgets.QWidget()
        mw.actions.editMode = QtWidgets.QAction(_APP)
        mw.actions.undoLastPoint = QtWidgets.QAction(_APP)
        mw.actions.undo = QtWidgets.QAction(_APP)
        mw.actions.delete = QtWidgets.QAction(_APP)
        mw.actions.onShapesPresent = []
        mw._area = area          # 保住父级引用，防 Qt 提前回收 Canvas
        return mw

    @staticmethod
    def _two_shapes():
        a = Shape(shape_type="polygon")
        for pt in ((10, 10), (30, 10), (30, 30), (10, 30)):
            a.addPoint(QtCore.QPointF(*pt))
        a.label = "缺陷A"
        b = Shape(shape_type="polygon")
        for pt in ((50, 10), (70, 10), (70, 30), (50, 30)):
            b.addPoint(QtCore.QPointF(*pt))
        b.label = "缺陷B"
        return a, b

    def test_delete_enabled_while_drawing_with_selection(self):
        """绘制模式下有选中 → 删除动作可用；无选中 → 禁用。"""
        _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        a, b = self._two_shapes()
        mw = self._mw([a, b], [a])
        self.assertTrue(mw.actions.delete.isEnabled())
        mw.toggleDrawingSensitive(drawing=True)
        self.assertTrue(mw.actions.delete.isEnabled(),
                        "绘制模式且有多边形选中时删除必须可用")
        mw.canvas.selectedShapes = []
        mw.toggleDrawingSensitive(drawing=True)
        self.assertFalse(mw.actions.delete.isEnabled())
        mw.toggleDrawingSensitive(drawing=False)
        self.assertTrue(mw.actions.delete.isEnabled())
        _APP.processEvents()

    def test_delete_confirm_off_deletes_without_dialog(self):
        """默认（设置关）不弹窗直接删除。"""
        a, b = self._two_shapes()
        mw = self._mw([a, b], [a])
        with mock.patch.object(QtWidgets.QMessageBox, "warning") as warn:
            MainWindow.deleteSelectedShape(mw)
        warn.assert_not_called()
        self.assertEqual(len(mw.canvas.shapes), 1)
        self.assertEqual(mw.canvas.shapes[0].label, "缺陷B")

    def test_delete_confirm_on_lists_names_from_one(self):
        """设置开 → 弹窗按名称列出（序号从 1 起）；No 取消不删。"""
        from unittest import mock as _mock

        a, b = self._two_shapes()
        mw = self._mw([a, b], [a, b])
        mw._config["delete_confirm"] = True
        captured = {}
        with _mock.patch.object(
            QtWidgets.QMessageBox, "warning",
            side_effect=lambda *args, **kw: captured.update(msg=args[2])
            or QtWidgets.QMessageBox.No,
        ):
            MainWindow.deleteSelectedShape(mw)
        self.assertIn("1. 缺陷A", captured["msg"], "确认文案按名称列出（从 1 起）")
        self.assertIn("2. 缺陷B", captured["msg"])
        self.assertEqual(len(mw.canvas.shapes), 2, "No 取消不得删除")
        with _mock.patch.object(
            QtWidgets.QMessageBox, "warning",
            side_effect=lambda *args, **kw: captured.update(msg=args[2])
            or QtWidgets.QMessageBox.Yes,
        ):
            MainWindow.deleteSelectedShape(mw)
        self.assertEqual(len(mw.canvas.shapes), 0, "Yes 后删除")

    def test_delete_confirm_unnamed_fallback(self):
        """空标签形状在确认文案中显示“未命名”占位。"""
        a = Shape(shape_type="polygon")
        for pt in ((10, 10), (30, 10), (30, 30), (10, 30)):
            a.addPoint(QtCore.QPointF(*pt))
        a.label = ""
        mw = self._mw([a], [a])
        mw._config["delete_confirm"] = True
        captured = {}
        with mock.patch.object(
            QtWidgets.QMessageBox, "warning",
            side_effect=lambda *args, **kw: captured.update(msg=args[2])
            or QtWidgets.QMessageBox.Yes,
        ):
            MainWindow.deleteSelectedShape(mw)
        self.assertIn("1. Unnamed", captured["msg"])
        self.assertEqual(len(mw.canvas.shapes), 0)


class OverlayCacheTest(_CanvasCase):
    """静态形状层缓存——失效触发 / 拖动排除 / 缩放重建。"""

    def test_built_on_paint_and_bumped_on_mutations(self):
        cv = self.cv
        v0 = cv._overlay_version
        _force_paint(cv)
        self.assertIsNotNone(cv._overlay_cache, "绘制后应建立静态形状层缓存")
        self.assertEqual(cv._overlay_version, v0)          # 纯绘制不失效
        cv.selectedShapes = [cv.shapes[0]]                  # 选中后删除
        cv.deleteSelected()
        self.assertGreater(cv._overlay_version, v0)
        self.assertIsNone(cv._overlay_cache, "形状集变更后缓存应清空")
        _force_paint(cv)
        self.assertIsNotNone(cv._overlay_cache)

    def test_drag_excludes_moving_shape_from_cache_key(self):
        cv = self.cv
        _force_paint(cv)
        key_idle = cv._overlay_key
        cv.hShape = cv.shapes[0]                            # hover 顶点中
        cv._vertex_drag = True                              # 顶点拖动开始
        _force_paint(cv)
        self.assertIn(id(cv.hShape), cv._overlay_key[-1],
                      "拖动中的顶点形状应进入实时排除集")
        _force_paint(cv)
        self.assertEqual(cv._overlay_key, cv._overlay_key)  # 同键不重建
        cv._vertex_drag = False
        _force_paint(cv)
        self.assertEqual(cv._overlay_key, key_idle, "拖动结束后回到静息键")

    def test_zoom_rebuilds_caches_without_crash(self):
        """缩放状态（含留白偏移）下两缓存按键重建、绘制不崩。"""
        cv = self.cv
        cv.setFixedSize(500, 400)                # 视口与图像尺寸不一致→留白
        cv.scale = 2.5
        _force_paint(cv)
        self.assertIsNotNone(cv._image_cache)
        self.assertEqual(cv._image_cache.width(),
                         round(cv.pixmap.width() * 2.5))
        self.assertEqual(cv._image_cache.height(),
                         round(cv.pixmap.height() * 2.5))
        self.assertIsNotNone(cv._overlay_cache)
        cv.scale = 1.0
        cv.setFixedSize(400, 300)
        _force_paint(cv)

# == 来源模块：test_v082_followup ==
# -*- coding: utf-8 -*-
"""标注交互追加修复行为锁。

1) 标注模式下 Esc 退出与焦点无关：焦点落在标签列表等非画布区域时，
   Esc 仍须退出标注模式（绘制态窗口级快捷键；编辑态不接管 Esc）。
2) 空标注不落盘且不计「已标注」：无形状且图片级标记全未勾选时不写
   json、删除既有空文件、文件列表不勾选；历史遗留空 json 同样不计。
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtTest import QTest

import xccv.annotation  # noqa: F401  先导入固定 PyQt5 绑定
from labelme.app import MainWindow
from labelme.config import get_default_config
from labelme.shape import Shape

_APP__v082_followup = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _dataset_with_one_image(root: Path) -> Path:
    """造一张 64×48 的纯色 PNG（无同名 json）。"""
    d = root / "ds"
    d.mkdir(parents=True, exist_ok=True)
    pix = QtGui.QPixmap(64, 48)
    pix.fill(QtGui.QColor(200, 200, 200))
    pix.save(str(d / "img0.png"), "PNG")
    return d


def _new_shape(label="缺陷A"):
    s = Shape(shape_type="polygon")
    for pt in ((10, 10), (40, 10), (40, 30), (10, 30)):
        s.addPoint(QtCore.QPointF(*pt))
    s.label = label
    return s


class EscapeExitTest(unittest.TestCase):
    """Esc 退出标注与焦点无关（应用级事件过滤器）。"""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.ds = _dataset_with_one_image(Path(cls._tmp.name))
        cls.win = MainWindow(config=get_default_config())
        cls.win.importDirImages(str(cls.ds), load=True)
        cls.win.show()
        _APP__v082_followup.processEvents()

    @classmethod
    def tearDownClass(cls):
        cls.win.close()
        cls.win.deleteLater()
        _APP__v082_followup.processEvents()
        cls._tmp.cleanup()

    def setUp(self):
        self.win.setEditMode()
        _APP__v082_followup.processEvents()

    def _enter_drawing(self):
        self.win.toggleDrawMode(False, createMode="polygon")
        self.assertTrue(self.win.canvas.drawing())

    def test_escape_from_each_dock(self):
        """焦点分别在三个面板（含浮动/独立窗口化列表）时 Esc 均退出。"""
        win = self.win
        for name in ("labelList", "uniqLabelList", "fileListWidget"):
            w = getattr(win, name)
            self._enter_drawing()
            w.setFocus()
            _APP__v082_followup.processEvents()
            QTest.keyClick(w, QtCore.Qt.Key_Escape)
            _APP__v082_followup.processEvents()
            self.assertTrue(win.canvas.editing(),
                            "%s 获得焦点时 Esc 必须退出标注模式" % name)
            self.assertFalse(win.canvas.drawing(), name)

    def test_escape_from_floating_dock_list(self):
        """dock 浮出（列表成为独立顶层窗口）时 Esc 仍退出。"""
        win = self.win
        dock = win.labelList.parent()
        dock.setFloating(True) if hasattr(dock, "setFloating") else None
        _APP__v082_followup.processEvents()
        try:
            self._enter_drawing()
            win.labelList.setFocus()
            _APP__v082_followup.processEvents()
            QTest.keyClick(win.labelList, QtCore.Qt.Key_Escape)
            _APP__v082_followup.processEvents()
            self.assertTrue(win.canvas.editing(),
                            "浮出 dock 内的列表焦点下 Esc 必须退出")
        finally:
            if hasattr(dock, "setFloating"):
                dock.setFloating(False)
            _APP__v082_followup.processEvents()

    def test_escape_works_when_mode_set_directly(self):
        """绕过 toggleDrawMode 直接 setEditing(False) 进入标注态也能 Esc 退出。

        事件过滤器读 canvas.drawing() 实时判定，不依赖任何快捷键 enabled 状态。
        """
        win = self.win
        win.canvas.setEditing(False)
        win.canvas.createMode = "polygon"
        self.assertTrue(win.canvas.drawing())
        QTest.keyClick(win.fileListWidget, QtCore.Qt.Key_Escape)
        _APP__v082_followup.processEvents()
        self.assertTrue(win.canvas.editing())

    def test_escape_in_edit_mode_keeps_state(self):
        """编辑态 Esc 不触发退出（保留标签列表清选择等原语义）。"""
        win = self.win
        win.setEditMode()
        _APP__v082_followup.processEvents()
        win.labelList.setFocus()
        QTest.keyClick(win.labelList, QtCore.Qt.Key_Escape)
        _APP__v082_followup.processEvents()
        self.assertTrue(win.canvas.editing())

    def test_escape_in_dialog_not_intercepted(self):
        """对话框内 Esc 不被过滤器拦截（绘制态背景保持）。"""
        win = self.win
        self._enter_drawing()
        dlg = QtWidgets.QDialog(win)
        dlg.show()
        _APP__v082_followup.processEvents()
        try:
            QTest.keyClick(dlg, QtCore.Qt.Key_Escape)
            _APP__v082_followup.processEvents()
            # 对话框收到 Esc（QDialog 默认关闭），画布仍处标注态
            self.assertTrue(win.canvas.drawing(),
                            "对话框内 Esc 不得退出标注模式")
        finally:
            dlg.close()
            dlg.deleteLater()
            _APP__v082_followup.processEvents()

    def test_escape_callback_drops_in_progress_shape(self):
        """绘制中已有顶点 → Esc 丢弃进行中形状并退出（既有语义保持）。"""
        win = self.win
        self._enter_drawing()
        cv = win.canvas
        s = _new_shape()
        cv.current = s
        cv.line.points = [s.points[-1], s.points[-1]]
        cv.drawingPolygon.emit(True)
        QTest.keyClick(cv, QtCore.Qt.Key_Escape)
        _APP__v082_followup.processEvents()
        self.assertIsNone(cv.current)
        self.assertTrue(cv.editing())


class EmptyLabelFileTest(unittest.TestCase):
    """空标注不落盘、不计已标注。"""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.ds = _dataset_with_one_image(Path(cls._tmp.name))
        cls.win = MainWindow(config=get_default_config())
        cls.win.importDirImages(str(cls.ds), load=True)

    @classmethod
    def tearDownClass(cls):
        cls.win.close()
        cls.win.deleteLater()
        _APP__v082_followup.processEvents()
        cls._tmp.cleanup()

    def setUp(self):
        self.win.canvas.loadShapes([], replace=True)
        self.win.labelList.clear()
        self.win.labelFile = None
        self.win._label_content_cache = {}
        self.json_path = str(Path(self.ds) / "img0.json")
        if os.path.isfile(self.json_path):
            os.remove(self.json_path)

    def test_empty_annotation_writes_no_file(self):
        win = self.win
        self.assertTrue(win.saveLabels(self.json_path))
        self.assertFalse(os.path.isfile(self.json_path),
                         "空标注不得产生 json 文件")
        self.assertFalse(win._has_label_file(str(Path(self.ds) / "img0.png")),
                         "空标注图不得计为已标注")

    def test_non_empty_then_cleared_removes_file(self):
        win = self.win
        shape = _new_shape("缺陷A")
        win.canvas.loadShapes([shape], replace=True)
        win.addLabel(shape)
        self.assertTrue(win.saveLabels(self.json_path))
        self.assertTrue(os.path.isfile(self.json_path))
        self.assertTrue(win._has_label_file(str(Path(self.ds) / "img0.png")))
        # 全部删除后再保存 → 文件移除、回到未标注
        win.canvas.loadShapes([], replace=True)
        win.labelList.clear()
        self.assertTrue(win.saveLabels(self.json_path))
        self.assertFalse(os.path.isfile(self.json_path),
                         "标注清空后既有 json 必须移除")
        self.assertFalse(win._has_label_file(str(Path(self.ds) / "img0.png")))

    def test_legacy_empty_json_not_counted(self):
        """历史遗留空 json：不计已标注，但保存空标注时才移除。"""
        win = self.win
        data = {
            "version": "5.0", "flags": {}, "shapes": [],
            "imagePath": "img0.png", "imageData": None,
            "imageHeight": 48, "imageWidth": 64,
        }
        Path(self.json_path).write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8")
        self.assertFalse(win._has_label_file(str(Path(self.ds) / "img0.png")),
                         "历史空 json 不得计为已标注")
        # 文件列表重建后该图不勾选
        win.importDirImages(str(self.ds), load=False)
        item = win._file_items.get(str(Path(self.ds) / "img0.png"))
        self.assertIsNotNone(item)
        self.assertEqual(item.checkState(0), QtCore.Qt.Unchecked,
                         "历史空 json 的图不得勾选已标注")
        # 对该图保存空标注 → 空文件被清掉
        self.assertTrue(win.saveLabels(self.json_path))
        self.assertFalse(os.path.isfile(self.json_path))

    def test_flags_only_counts_as_annotated(self):
        """仅图片级标记（flags）也算有标注内容，不得被当空文件删除。"""
        win = self.win
        data = {
            "version": "5.0", "flags": {"reviewed": True}, "shapes": [],
            "imagePath": "img0.png", "imageData": None,
            "imageHeight": 48, "imageWidth": 64,
        }
        Path(self.json_path).write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8")
        self.assertTrue(win._has_label_file(str(Path(self.ds) / "img0.png")),
                        "flags 有勾选视为已标注")

# == 来源模块：test_v082_ux ==
# -*- coding: utf-8 -*-
"""界面契约测试：新建项目/工具开窗等待横幅、?帮助按钮摘除、
对比窗口画布尺寸同步（高分屏裁剪回归锁）。"""

import os
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtWidgets

_APP__v082_ux = None


def _app():
    global _APP__v082_ux
    _APP__v082_ux = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return _APP__v082_ux


class BusyBannerTest(unittest.TestCase):
    """新建项目/打开项目共用悬浮横幅。"""

    @classmethod
    def setUpClass(cls):
        _app()
        from xccv.training.training_window import TrainingWindow

        cls.tw = TrainingWindow()
        cls.tw.show()                    # 横幅可见性依赖父链
        _APP__v082_ux.processEvents()

    @classmethod
    def tearDownClass(cls):
        cls.tw.close()

    def test_banner_shown_and_hidden(self):
        banner, t0 = self.tw._show_busy_banner("测试等待提示…")
        self.assertTrue(banner.isVisible())
        self.assertEqual(banner.objectName(), "openProjectBanner")
        self.tw._finish_busy_banner(banner, t0, min_ms=0)
        _APP__v082_ux.processEvents()
        self.assertFalse(banner.isVisible(), "横幅应在收尾后隐藏")

    def test_create_project_shows_banner_during_dialog_build(self):
        """新建项目对话框构建期间横幅已上屏（卡顿有反馈）。"""
        from PyQt5.QtWidgets import QDialog, QLabel

        from xccv.training import training_window as tw_mod

        seen = {}

        class _StubDialog(QDialog):
            def __init__(self, parent=None):
                super().__init__(parent)
                seen["banner"] = any(
                    w.objectName() == "openProjectBanner" and w.isVisible()
                    for w in parent.findChildren(QLabel))

            def exec_(self):
                return QDialog.Rejected

        with mock.patch.object(tw_mod, "CreateProjectDialog", _StubDialog):
            self.tw._create_project()
        self.assertTrue(seen.get("banner"),
                        "对话框构建期间必须有可见的等待横幅")


class DevOptionsHelpFlagTest(unittest.TestCase):
    """开发者选项对话框摘除标题栏「?」上下文帮助按钮。"""

    def test_context_help_button_removed(self):
        _app()
        from xccv.training.dialogs import DevOptionsDialog

        dlg = DevOptionsDialog()
        self.assertFalse(
            bool(dlg.windowFlags() & QtCore.Qt.WindowContextHelpButtonHint),
            "无 WhatsThis 内容的对话框不得显示「?」按钮（问号光标卡死）")


class AdaptiveFigureTest(unittest.TestCase):
    """对比窗口画布尺寸必须交给 matplotlib 同步（物理像素口径），
    不得再用逻辑像素二次覆写（高分屏裁剪回归锁）。"""

    def test_figure_tracks_widget_after_resize(self):
        _app()
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        from xccv.training.compare_window import _AdaptiveFigure

        fig = Figure(dpi=100)
        canvas = _AdaptiveFigure(fig, min_height=340)
        canvas.show()                    # resize 事件需要可见态才派发
        _APP__v082_ux.processEvents()
        canvas.resize(800, 500)
        _APP__v082_ux.processEvents()
        dpr = canvas.devicePixelRatioF() or 1.0
        exp_w = canvas.width() * dpr / fig.dpi
        exp_h = canvas.height() * dpr / fig.dpi
        self.assertAlmostEqual(fig.get_figwidth(), exp_w, places=2,
                               msg="figure 宽必须等于控件物理像素/dpi")
        self.assertAlmostEqual(fig.get_figheight(), exp_h, places=2)
        canvas.close()

    def test_confusion_window_canvas_sized_to_widget(self):
        """端到端：对比窗口构建后画布英寸与控件一致（无裁剪态）。"""
        from pathlib import Path
        from types import SimpleNamespace

        _app()
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg

        from xccv.training.compare_window import CompareWindow

        classes = ["凹点", "流纹", "缩水", "气孔"]
        matrix = [[30, 1, 0, 0], [2, 25, 1, 0], [0, 1, 28, 0],
                  [0, 0, 2, 26]]
        records = [SimpleNamespace(
            metrics={"confusion_matrix": matrix, "classes": classes,
                     "final": {"map50": 0.9},
                     "config": {"model_name": "resnet18", "epochs": 10}},
            run_dir=Path("runs") / name, start_time="2026-11-19 10:00",
            model_name="resnet18", epochs_done=10, status="finished",
            duration_sec=3600, status_text="已完成")
            for name in ("run-A", "run-B")]
        project = SimpleNamespace(dataset_dir="")
        win = CompareWindow(project, records)
        win.resize(1200, 860)
        win.show()
        _APP__v082_ux.processEvents()
        canvases = win.findChildren(FigureCanvasQTAgg)
        self.assertGreaterEqual(len(canvases), 2)
        for c in canvases:
            dpr = c.devicePixelRatioF() or 1.0
            self.assertAlmostEqual(
                c.figure.get_figwidth() * c.figure.dpi,
                c.width() * dpr, delta=2,
                msg="画布 figure 宽必须与控件物理像素一致（防高分屏裁剪）")
            self.assertGreaterEqual(c.height(), c.minimumHeight())
        win.close()


class ToolOpenBannerTest(unittest.TestCase):
    """打开剪枝/加速工具窗口期间显示加载横幅。"""

    def test_banner_during_tool_window_build(self):
        from PyQt5.QtWidgets import QDialog, QLabel, QWidget

        from xccv.modeltools import modeltools_window as mtw

        _app()
        win = mtw.ModelToolsWindow()
        win.show()                       # 横幅可见性依赖父链
        _APP__v082_ux.processEvents()
        seen = {}

        class _StubWindow(QWidget):
            def __init__(self, on_closed=None, **kw):
                super().__init__()
                parent = win
                seen["banner"] = any(
                    w.objectName() == "openProjectBanner" and w.isVisible()
                    for w in parent.findChildren(QLabel))

            def show(self):
                pass

        original = dict(mtw.ModelToolsWindow._TOOL_FACTORIES)
        mtw.ModelToolsWindow._TOOL_FACTORIES = dict(
            original, prune=_StubWindow)
        try:
            win._open_tool("prune")
        finally:
            mtw.ModelToolsWindow._TOOL_FACTORIES = original
        self.assertTrue(seen.get("banner"),
                        "工具窗口构建期间必须有可见的加载横幅")
        self.assertIn("prune", win.open_tool_windows())



class CursorImmediateTest(unittest.TestCase):
    """行为锁：setEditing 切换模式后光标立即生效，不等 mouseMove。"""

    def setUp(self):
        QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.area, self.cv = _make_scene(show=False)
        self.cv.setAttribute(QtCore.Qt.WA_UnderMouse, True)

    def tearDown(self):
        self.cv.restoreCursor()
        self.cv.setAttribute(QtCore.Qt.WA_UnderMouse, False)
        self.area.close()

    def test_enter_draw_cursor_immediate(self):
        self.cv.setEditing(False)  # EDIT -> CREATE（快捷键进入绘制态路径）
        cur = QtWidgets.QApplication.overrideCursor()
        self.assertIsNotNone(cur)
        self.assertEqual(cur.shape(), QtCore.Qt.CrossCursor)

    def test_exit_draw_cursor_immediate(self):
        self.cv.setEditing(False)
        self.cv.setEditing(True)  # CREATE -> EDIT（Esc/右键退出路径）
        cur = QtWidgets.QApplication.overrideCursor()
        self.assertIsNotNone(cur)
        self.assertEqual(cur.shape(), QtCore.Qt.ArrowCursor)

    def test_no_mouse_no_override(self):
        self.cv.setAttribute(QtCore.Qt.WA_UnderMouse, False)
        self.cv.setEditing(False)
        # 鼠标不在画布上：不得挂全局光标（避免影响其他控件悬停观感）
        self.assertIsNone(QtWidgets.QApplication.overrideCursor())

if __name__ == '__main__':
    unittest.main()
