"""平台测试：3 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_v06_p06_engine_load
- test_v06_p07_engine_meta
- test_v06_trt_fallback
"""


# == 来源模块：test_v06_p06_engine_load ==
# -*- coding: utf-8 -*-
"""复测回归：.engine/.engine 加载崩溃。

YOLO() 加载 TensorRT 引擎后 model.model 是引擎元数据字符串（str）而非
nn.Module，load_weights 无保护地 .to(device) 崩溃
AttributeError: 'str' object has no attribute 'to'。
修复=仅对 nn.Module 做 device 迁移。
回归用例：mock YOLO 返回 model.model=str，load_weights 不再崩溃且
num_classes/classes 正常来自 model.names。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xccv.engine.dataset.base import TaskType


class LaunchersContractTest(unittest.TestCase):
    """统一启动器 run.py：平台映射 + bat 兼容转发（解释器探测单份）。"""

    def test_platform_map_covers_bats(self):
        import importlib.util

        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("xccv_run", root / "run.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(
            mod.PLATFORMS,
            {"main": "xccv.main_web_window",
             "main_qt": "xccv.app",
             "annotation": "xccv.annotation.annotator_web_window",
             "annotation_qt": "xccv.annotation.annotator_window",
             "defectgen": "xccv.defectgen.defectgen_window",
             "deploy": "xccv.main_web_window",
             "deploy_qt": "xccv.deploy_platform",
             "flow": "xccv.flow_platform",
             "modeltools": "xccv.modeltools.modeltools_web_window",
             "modeltools_qt": "xccv.modeltools.modeltools_window",
             "service": "xccv.service.main",
             "testing": "xccv.testing.testing_web_window",
             "testing_qt": "xccv.testing.testing_window",
             "training": "xccv.training.training_web_window",
             "training_qt": "xccv.training.training_window"})
        # 每个平台 bat 都经 run.py 转发且平台名在映射内
        import re

        bats = [root / "run_main.bat"] + sorted(
            (root / "scripts").glob("run_*.bat"))
        self.assertGreaterEqual(len(bats), 9)
        for bat in bats:
            text = bat.read_text(encoding="ascii")
            m = re.search(r"run\.py (\w+)", text)
            self.assertIsNotNone(m, f"{bat.name} 未转发 run.py")
            self.assertIn(m.group(1), mod.PLATFORMS)

    def test_dry_run_prints_module_command(self):
        import subprocess

        root = Path(__file__).resolve().parents[1]
        r = subprocess.run(
            [sys.executable, str(root / "run.py"), "--dry-run", "testing"],
            capture_output=True, text=True, timeout=120, check=False)
        self.assertEqual(r.returncode, 0)
        self.assertIn("-m xccv.testing.testing_web_window", r.stdout)

    def test_qt_fallback_entry_not_exposed(self):
        """Qt 版为降级冻结的回退入口：不出现在任何启动 bat 里。"""
        import re

        root = Path(__file__).resolve().parents[1]
        bats = [root / "run_main.bat"] + sorted(
            (root / "scripts").glob("run_*.bat"))
        for bat in bats:
            text = bat.read_text(encoding="ascii")
            self.assertIsNone(re.search(r"run\.py testing_qt\b", text),
                              f"{bat.name} 不应暴露 Qt 回退入口")

    def test_unknown_platform_usage_exit(self):
        import subprocess

        root = Path(__file__).resolve().parents[1]
        r = subprocess.run(
            [sys.executable, str(root / "run.py"), "no_such"],
            capture_output=True, text=True, timeout=120, check=False)
        self.assertEqual(r.returncode, 2)


class EngineLoadWeightsTest(unittest.TestCase):
    """.engine 元数据 str 不再做 .to(device)。"""

    def _load_with(self, model_attr):
        from xccv.engine.models.yolo import YoloModel

        m = YoloModel.__new__(YoloModel)
        m.device = "cpu"
        m.num_classes = 0
        m.classes = []
        m.task = TaskType.DETECTION

        fake_names = {0: "黑点", 1: "异色"}
        fake = type("FakeYOLO", (), {})()
        fake.model = model_attr
        fake.names = fake_names
        fake.task = "segment"
        with patch("xccv.engine.models.yolo.YOLO", return_value=fake):
            m.load_weights(Path("dummy.pt"))
        return m

    def test_engine_string_model_no_crash(self):
        m = self._load_with("TRT engine metadata string")
        self.assertEqual(m.num_classes, 2)
        self.assertEqual(m.classes, ["黑点", "异色"])
        self.assertEqual(m.task, TaskType.SEGMENTATION)

    def test_pt_module_still_moved(self):
        import torch

        moved = []
        net = torch.nn.Linear(2, 2)
        orig_to = net.to

        def spy(*a, **k):
            moved.append(a)
            return orig_to(*a, **k)

        net.to = spy
        m = self._load_with(net)
        self.assertEqual(len(moved), 1)  # nn.Module 仍执行 device 迁移
        self.assertEqual(m.num_classes, 2)

# == 来源模块：test_v06_p07_engine_meta ==
"""回归：矩形/分割模型 .engine 引擎链路（容器头 task/classes/imgsz 回填）。

背景：ultralytics 直接加载 .engine 丢 task（分割引擎按检测解析→大量异常框），
且导出请求尺寸被 stride 取整后未记录。修复：容器头记录引擎真实输入形状，
加载侧 apply_engine_meta 回填 task/classes/imgsz，predict 按引擎形状 letterbox。
"""

import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _fake_yolo_model(task="detect", names=None):
    """ ultralytics YOLO 加载结果的最小替身（overrides 在 predict 时生效）。"""
    return types.SimpleNamespace(task=task,
                                 overrides={},
                                 names=names or {0: "all"},
                                 model="engine-metadata-str")


def _fake_result():
    return types.SimpleNamespace(boxes=None, masks=None)


class ApplyEngineMetaTest(unittest.TestCase):
    """apply_engine_meta：容器头 → YoloModel 状态回填。"""

    def _make_model(self):
        from xccv.engine.dataset.base import TaskType
        from xccv.engine.models.yolo import YoloModel

        m = YoloModel.__new__(YoloModel)  # 跳过权重构建，仅测元数据回填
        m.device = "cpu"
        m.model = _fake_yolo_model()
        m.num_classes = 1
        m.classes = ["all"]
        m.task = TaskType.DETECTION
        return m

    def test_segment_meta_backfills_task_and_names(self):
        from xccv.engine.dataset.base import TaskType

        m = self._make_model()
        m.apply_engine_meta({"kind": "yolo", "task": "segmentation",
                             "classes": ["黑点", "异色"], "imgsz": [608, 1952]})
        self.assertIs(m.task, TaskType.SEGMENTATION)
        self.assertEqual(m.model.task, "segment")
        self.assertEqual(m.model.overrides["task"], "segment")
        self.assertEqual(m.num_classes, 2)
        self.assertEqual(m.classes, ["黑点", "异色"])
        self.assertEqual(m.model.names, {0: "黑点", 1: "异色"})
        self.assertEqual(m._engine_imgsz, [608, 1952])
        self.assertEqual(m.model.overrides["imgsz"], [608, 1952])

    def test_predict_passes_engine_imgsz(self):

        m = self._make_model()
        calls = {}

        def fake_predict(img, **kw):
            calls.update(kw)
            return [_fake_result()]

        m.model.predict = fake_predict
        m.apply_engine_meta({"task": "segmentation", "classes": ["a"],
                             "imgsz": [640, 640]})
        import numpy as np

        m.predict(np.zeros((32, 32, 3), dtype=np.uint8))
        self.assertEqual(calls.get("imgsz"), [640, 640])
        # 未回填引擎几何的 .pt 直载路径：不传 imgsz（走 ultralytics 默认）
        m2 = self._make_model()
        m2._engine_imgsz = None
        calls2 = {}

        def fake_predict2(img, **kw):
            calls2.update(kw)
            return [_fake_result()]

        m2.model.predict = fake_predict2
        m2.predict(np.zeros((32, 32, 3), dtype=np.uint8))
        self.assertNotIn("imgsz", calls2)

    def test_empty_meta_noop(self):
        m = self._make_model()
        before = (m.task, m.num_classes, dict(m.model.overrides))
        m.apply_engine_meta(None)
        m.apply_engine_meta({})
        self.assertEqual((m.task, m.num_classes, dict(m.model.overrides)), before)


class ResolveYoloImgszTest(unittest.TestCase):
    """_resolve_yolo_imgsz：显式参数优先，缺省回源训练尺寸（矩形保留）。"""

    def test_explicit_passthrough(self):
        from xccv.engine.model_export import _resolve_yolo_imgsz

        y = types.SimpleNamespace(overrides={"imgsz": [586, 1920]})
        self.assertEqual(_resolve_yolo_imgsz(640, y), 640)
        self.assertEqual(_resolve_yolo_imgsz((480, 800), y), (480, 800))

    def test_fallback_to_overrides(self):
        from xccv.engine.model_export import _resolve_yolo_imgsz

        self.assertEqual(_resolve_yolo_imgsz(None, types.SimpleNamespace(
            overrides={"imgsz": [586, 1920]})), [586, 1920])
        self.assertEqual(_resolve_yolo_imgsz(None, types.SimpleNamespace(
            overrides={"imgsz": 736})), 736)
        self.assertEqual(_resolve_yolo_imgsz(None, types.SimpleNamespace(
            overrides={})), 640)


class ExportMetaImgszTest(unittest.TestCase):
    """_export_yolo_engine：引擎真实输入形状写入 meta（mock ultralytics）。"""

    def test_meta_records_resolved_imgsz(self):
        import xccv.engine.model_export as me

        exported = {}

        class FakeYOLO:
            def __init__(self, path):
                self.overrides = {"imgsz": [586, 1920]}

            def export(self, **kw):
                exported.update(kw)
                import os

                fd, p = tempfile.mkstemp(suffix=".engine")
                os.close(fd)  # 立即关句柄：Windows 下未关闭会阻塞后续 unlink
                out = Path(p)
                out.write_bytes(b"fake-engine")
                return str(out)

        orig = None
        import ultralytics

        orig = ultralytics.YOLO
        ultralytics.YOLO = FakeYOLO
        try:
            meta = {"kind": "yolo", "task": "segmentation", "classes": ["a"]}
            me._export_yolo_engine(Path("m.pt"), Path("out.engine"), None,
                                   "cuda", half=False, meta=meta)
        finally:
            ultralytics.YOLO = orig
        self.assertEqual(exported["imgsz"], [586, 1920])
        self.assertEqual(meta["imgsz"], [586, 1920])  # 反序列化失败时退回请求尺寸
        self.assertEqual(meta["task"], "segmentation")


class SuggestParseImgszTest(unittest.TestCase):
    """_suggest_imgsz 矩形返回 (高, 宽)；_parse_imgsz 双格式解析。"""

    def test_suggest_rect_from_train_args(self):
        from xccv.modeltools.modeltools_window import _suggest_imgsz

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.pt"
            torch.save({"train_args": {"imgsz": [586, 1920]}}, p)
            self.assertEqual(_suggest_imgsz(p), (586, 1920))
            p2 = Path(d) / "s.pt"
            torch.save({"train_args": {"imgsz": [640, 640]}}, p2)
            self.assertEqual(_suggest_imgsz(p2), 640)
            p3 = Path(d) / "old.pt"
            torch.save({"train_args": {"imgsz": 512}}, p3)
            self.assertEqual(_suggest_imgsz(p3), 512)

    def test_parse_imgsz(self):
        from xccv.modeltools.modeltools_window import _parse_imgsz

        self.assertEqual(_parse_imgsz("640"), 640)
        self.assertEqual(_parse_imgsz(" 586x1920 "), (586, 1920))
        self.assertEqual(_parse_imgsz("608×1952"), (608, 1952))
        self.assertEqual(_parse_imgsz("640*640"), 640)
        self.assertIsNone(_parse_imgsz("abc"))
        self.assertIsNone(_parse_imgsz("31"))
        self.assertIsNone(_parse_imgsz("999999"))
        self.assertIsNone(_parse_imgsz(""))
        self.assertIsNone(_parse_imgsz("1x2x3"))

# == 来源模块：test_v06_trt_fallback ==
""".engine（TensorRT）在无 GPU/无 TensorRT 环境友好降级。

加载 .engine 时缺 tensorrt 模块此前抛裸 ModuleNotFoundError 堆栈；现转译为
TrtUnavailableError 中文指引（测试平台对话框/日志 INFO，不裸堆栈）。
"""

import os
import unittest
from pathlib import Path
from unittest import mock

from xccv.engine.trt_runtime import local_compute_capability

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class TrtUnavailableErrorTest(unittest.TestCase):
    def test_trt_engine_init_friendly_error(self):
        """TrtEngine 构造在 import tensorrt 失败时抛中文指引。"""
        import builtins

        from xccv.engine import trt_runtime

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "tensorrt":
                raise ModuleNotFoundError("No module named 'tensorrt'")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=fake_import), \
                self.assertRaises(trt_runtime.TrtUnavailableError) as ctx:
            trt_runtime.TrtEngine(b"\x00" * 16)
        msg = str(ctx.exception)
        self.assertIn("TensorRT", msg)
        self.assertIn("GPU", msg)
        self.assertIn(".pt", msg)  # 指引替代格式

    def test_yolo_load_weights_translates_tensorrt_error(self):
        """ultralytics 加载 .engine 缺 tensorrt 时同样转译（YOLO 型 .engine 链路）。"""
        from xccv.engine.models.yolo import YoloModel
        from xccv.engine.trt_runtime import TrtUnavailableError

        m = YoloModel("yolo11n", "detection", 1, device="cpu", use_pretrained=False)
        err = ModuleNotFoundError("No module named 'tensorrt'")
        with mock.patch("xccv.engine.models.yolo.YOLO", side_effect=err), \
                self.assertRaises(TrtUnavailableError):
            m.load_weights("fake.engine")

    def test_yolo_load_weights_reraises_other_import_errors(self):
        """与 tensorrt 无关的 ModuleNotFoundError 不应被吞掉转译。"""
        from xccv.engine.models.yolo import YoloModel

        m = YoloModel("yolo11n", "detection", 1, device="cpu", use_pretrained=False)
        err = ModuleNotFoundError("No module named 'something_else'")
        with mock.patch("xccv.engine.models.yolo.YOLO", side_effect=err), \
                self.assertRaises(ModuleNotFoundError) as ctx:
            m.load_weights("fake.pt")
        self.assertIn("something_else", str(ctx.exception))

    def test_model_load_thread_friendly_message(self):
        """测试平台加载线程对 TrtUnavailableError 只给纯文案（无异常类名前缀）。"""
        from PyQt5.QtCore import QCoreApplication

        from xccv.engine.trt_runtime import TrtUnavailableError
        from xccv.testing import testing_window

        _ = QCoreApplication.instance() or QCoreApplication([])
        captured = {}
        thread = testing_window._ModelLoadThread("whatever.pt")
        thread.failed.connect(lambda msg: captured.update(msg=msg))
        with mock.patch("xccv.engine.models.load_model",
                        side_effect=TrtUnavailableError("需要 GPU 环境")):
            thread.run()
        self.assertEqual(captured.get("msg"), "需要 GPU 环境")

    def test_model_load_thread_other_errors_keep_class_name(self):
        from PyQt5.QtCore import QCoreApplication

        from xccv.testing import testing_window

        _ = QCoreApplication.instance() or QCoreApplication([])
        captured = {}
        thread = testing_window._ModelLoadThread("whatever.pt")
        thread.failed.connect(lambda msg: captured.update(msg=msg))
        with mock.patch("xccv.engine.models.load_model",
                        side_effect=ValueError("bad file")):
            thread.run()
        self.assertEqual(captured.get("msg"), "ValueError: bad file")



_ROOT = Path(__file__).resolve().parents[1]
_REAL_XCS = (_ROOT / "traintest" / "seg" / "模型" / "20260913_150930_maskrcnn"
             / "best.engine")


class TrtNoCudaFallbackTest(unittest.TestCase):
    """实测反馈 3.1：venv 装有 tensorrt 10.x，但本机无 CUDA 设备——
    `import tensorrt` 成功、`trt.Runtime()` 构造返回 nullptr（pybind11
TypeError 裸弹窗）。此前只拦截 ModuleNotFoundError，漏掉这条路。"""

    def test_registry_xcs_without_cuda_friendly(self):
        """registry 先验 CUDA：无设备直接友好降级（不触 TensorRT）。"""
        from xccv.engine.models import registry
        from xccv.engine.trt_runtime import TrtUnavailableError

        with mock.patch("torch.cuda.is_available", return_value=False), \
                self.assertRaises(TrtUnavailableError) as ctx:
            registry.load_model(Path("不存在也无妨.engine"))
        self.assertIn("GPU", str(ctx.exception))
        self.assertNotIn("pybind11", str(ctx.exception))

    def test_trt_engine_runtime_nullptr_translated(self):
        """CUDA 声称可用但 Runtime 构造失败（驱动/设备异常）同样友好降级。"""
        import sys
        import types

        from xccv.engine import trt_runtime

        fake = types.ModuleType("tensorrt")

        class _Logger:
            WARNING = 2

            def __init__(self, *a):
                pass

        def _runtime(*a):
            raise TypeError("pybind11::init(): factory function returned nullptr")

        fake.Logger = _Logger
        fake.Runtime = _runtime
        with mock.patch.dict(sys.modules, {"tensorrt": fake}), \
                mock.patch("torch.cuda.is_available", return_value=True), \
                self.assertRaises(trt_runtime.TrtUnavailableError):
            trt_runtime.TrtEngine(b"\x00" * 16)

    def test_trt_engine_no_cuda_translated(self):
        from xccv.engine import trt_runtime

        with mock.patch("torch.cuda.is_available", return_value=False), \
                self.assertRaises(trt_runtime.TrtUnavailableError):
            trt_runtime.TrtEngine(b"\x00" * 16)

    @unittest.skipUnless(_REAL_XCS.is_file(), "缺少实测反馈场景的 best.engine")
    def test_real_xcs_user_scenario(self):
        """复现实测操作：测试平台加载线程 + 真 best.engine（本机无 GPU）。"""
        import torch

        if torch.cuda.is_available():
            self.skipTest("本机有 CUDA，非无 GPU 场景")
        from PyQt5.QtCore import QCoreApplication

        from xccv.testing import testing_window

        _ = QCoreApplication.instance() or QCoreApplication([])
        captured = {}
        thread = testing_window._ModelLoadThread(_REAL_XCS)
        thread.failed.connect(lambda msg: captured.update(msg=msg))
        thread.done.connect(lambda m: captured.update(model=m))
        thread.run()  # 同步执行 run()，与实测加载线程同一路径
        msg = captured.get("msg", "")
        self.assertIn("TensorRT", msg)
        self.assertIn("GPU", msg)
        self.assertNotIn("pybind11", msg)
        self.assertNotIn("TypeError", msg)  # 纯文案，无异常类名前缀


_TRT_COMPUTE_LOG = ("deserializeCudaEngine: Deserialize engine quad SPD \\"
                    "incompatible device, expecting compute 7.5 got compute 8.9, "
                    "please rebuild.")


class ComputeMismatchTest(unittest.TestCase):
    """加速模型跨显卡（算力不同）→ 中文指引而非"文件损坏"。"""

    def test_parse_compute_mismatch_from_trt_log(self):
        from xccv.engine.trt_runtime import _parse_compute_mismatch

        hit = _parse_compute_mismatch([_TRT_COMPUTE_LOG])
        self.assertEqual(hit, ((7, 5), (8, 9)))
        self.assertIsNone(_parse_compute_mismatch(["一切正常", "no match"]))

    def test_mismatch_message_contains_both_cc_and_hint(self):
        from xccv.engine.trt_runtime import (
            _parse_compute_mismatch,
            compute_mismatch_from_text,
        )

        expect, built = _parse_compute_mismatch([_TRT_COMPUTE_LOG])
        msg = compute_mismatch_from_text(_TRT_COMPUTE_LOG)
        self.assertIn(f"算力 {built[0]}.{built[1]}", msg)
        self.assertIn(f"算力 {expect[0]}.{expect[1]}", msg)
        self.assertIn("重新生成加速模型", msg)
        self.assertIn("没有损坏", msg)
        self.assertIsNone(compute_mismatch_from_text("维度不匹配 shape mismatch"))

    def test_meta_precheck_detects_cross_gpu(self):
        """引擎元数据记录的算力与本机不同 → 加载前即拦（不必反序列化）。"""

        from xccv.engine.trt_runtime import engine_compute_mismatch

        with mock.patch("torch.cuda.is_available", return_value=True),             mock.patch("torch.cuda.get_device_capability",
                      return_value=(7, 5)):
            msg = engine_compute_mismatch({"kind": "rcnn", "cc_build": [8, 9]})
            self.assertIn("8.9", msg)
            self.assertIn("7.5", msg)
            self.assertIsNone(engine_compute_mismatch({"kind": "rcnn",
                                                    "cc_build": [7, 5]}))
            self.assertIsNone(engine_compute_mismatch({"kind": "rcnn"}))
            self.assertIsNone(engine_compute_mismatch(None))
        with mock.patch("torch.cuda.is_available", return_value=False):
            self.assertIsNone(engine_compute_mismatch({"cc_build": [8, 9]}))

    @unittest.skipUnless(_REAL_XCS.is_file(), "缺少实测反馈场景的 best.engine")
    def test_real_xcs_cross_gpu_friendly(self):
        """原机（sm_89）生成的真 best.engine 在本机（sm_75）：加载 → 中文跨显卡
        指引（TrtComputeMismatchError，TrtUnavailableError 子类=纯文案路径）。

        严格断言子类：曾因捕获 Logger 构造报 TypeError 被 nullptr 转译吞成
        "无 GPU" 通用文案，而宽松断言（接受父类）让测试假绿。
        """
        import torch

        if not torch.cuda.is_available():
            self.skipTest("本机无 CUDA，属无 GPU 场景用例")
        from xccv.engine.models import registry
        from xccv.engine.trt_runtime import TrtComputeMismatchError, local_compute_capability

        if local_compute_capability() == (8, 9):
            self.skipTest("本机即生成机型（sm_89），不构成跨显卡场景")
        with self.assertRaises(TrtComputeMismatchError) as ctx:
            registry.load_model(_REAL_XCS)
        msg = str(ctx.exception)
        self.assertIn(".engine", msg)
        self.assertIn("8.9", msg)              # 生成机型算力（来自 TRT 日志）
        self.assertIn("重新生成加速模型", msg)
        self.assertNotIn("pybind11", msg)
        self.assertNotIn("当前环境不可用", msg)  # 不得退化为"无 GPU"通用文案

    def test_capture_logger_constructs_on_real_trt(self):
        """真 TensorRT 下捕获 Logger 可构造并能收日志（ILogger 签名随版本变）。"""
        try:
            import tensorrt as trt
        except Exception:  # noqa: BLE001 - 可选依赖导入探测
            self.skipTest("未安装 tensorrt")
        from xccv.engine.trt_runtime import _make_capture_logger

        lg = _make_capture_logger(trt)
        lg.log(trt.ILogger.ERROR, "boom expecting compute 7.5 got compute 8.9")
        lg.log(trt.ILogger.INFO, "verbose noise")
        self.assertEqual(len(lg.messages), 1)
        self.assertIn("expecting compute", lg.messages[0])

    @unittest.skipUnless(local_compute_capability(),
                         "需要 NVIDIA GPU（cc_build 记录依赖显卡算力）")
    def test_write_engine_records_build_cc(self):
        """导出落盘时元数据记录生成算力/TRT 版本（回读可预检）。"""
        import json

        from xccv.engine import model_export as me

        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "out.engine"
            me._write_engine(b"fake-engine",
                             dst, meta={"kind": "classifier"})
            meta, engine, _extra = me.unpack_engine_blob(dst.read_bytes())
            self.assertEqual(engine, b"fake-engine")
            self.assertIn("cc_build", meta)
            self.assertEqual(len(meta["cc_build"]), 2)
            self.assertIn("trt_build", meta)
            json.dumps(meta)  # 必须可序列化（落盘前已 json.dumps，此处双保险）

    def test_registry_yolo_branch_translates_cross_gpu_text(self):
        """无算力记录的旧 YOLO .engine：ultralytics 抛跨显卡错误 → 转译为中文指引。"""
        import torch

        if not torch.cuda.is_available():
            self.skipTest("YOLO 引擎链路需 CUDA 设备")
        from xccv.engine.models import registry
        from xccv.engine.trt_runtime import TrtComputeMismatchError

        fd, tmp = tempfile.mkstemp(suffix=".engine")
        with os.fdopen(fd, "wb") as f:
            f.write(b"\x00" * 32)   # 无 XCVE 魔数 → YOLO 纯引擎
        eng = Path(tmp)
        self.addCleanup(eng.unlink, True)
        with mock.patch("xccv.engine.models.registry.YoloModel") as ym:
            ym.return_value.load_weights.side_effect = RuntimeError(
                "trt deserialize: expecting compute 7.5 got compute 8.9")
            with self.assertRaises(TrtComputeMismatchError) as ctx:
                registry.load_model(eng)
        self.assertIn("重新生成加速模型", str(ctx.exception))

# == 工具脚本契约：环境安装器 / 权重下载器 / 运行时接管 / 文档对账 ==
# 双态契约：无网 / 无权重环境不挂——下载与探测全部经注入替身，不真实联网。
import contextlib
import io
import os
import subprocess as _subprocess
import tempfile as _tempfile

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))


def _fake_nvidia_smi(stdout: str, returncode: int = 0):
    """注入 detect_gpu 的 subprocess.run 替身（假 nvidia-smi 输出）。"""

    def _run(cmd, capture_output=True, text=True, timeout=15):
        return _subprocess.CompletedProcess(cmd, returncode,
                                            stdout=stdout, stderr="")

    return _run


class SetupEnvTorchSourceTest(unittest.TestCase):
    """安装器：GPU 探测与 torch 源选择（含 ultralytics torch<2.10 上界约束）。"""

    def test_detect_gpu_parses_query(self):
        import setup_env

        runner = _fake_nvidia_smi('"NVIDIA RTX 4070", "550.54", "8.9"\n')
        gpu = setup_env.detect_gpu(runner=runner)
        self.assertEqual(gpu["name"], "NVIDIA RTX 4070")
        self.assertEqual(gpu["driver"], 550)
        self.assertEqual(gpu["compute_cap"], 89)

    def test_detect_gpu_none_on_failure(self):
        import setup_env

        def _boom(*_a, **_k):
            raise OSError("nvidia-smi not executable")

        self.assertIsNone(setup_env.detect_gpu(
            runner=_fake_nvidia_smi("", returncode=1)))
        self.assertIsNone(setup_env.detect_gpu(runner=_boom))

    def test_source_cpu_without_gpu(self):
        import setup_env

        name, url, _reason = setup_env.select_torch_index(None)
        self.assertEqual(name, "cpu")
        self.assertEqual(url, setup_env.TORCH_INDEXES["cpu"])

    def test_source_cu128_for_blackwell(self):
        import setup_env

        gpu = {"name": "RTX 5070", "driver": 576, "compute_cap": 120}
        name, _url, _reason = setup_env.select_torch_index(gpu)
        self.assertEqual(name, "cu128")

    def test_source_cu126_for_mid_gpu(self):
        import setup_env

        gpu = {"name": "RTX 4070", "driver": 550, "compute_cap": 89}
        name, _url, _reason = setup_env.select_torch_index(gpu)
        self.assertEqual(name, "cu126")

    def test_source_cu128_for_new_driver(self):
        import setup_env

        gpu = {"name": "RTX 4070", "driver": 576, "compute_cap": 89}
        name, _url, _reason = setup_env.select_torch_index(gpu)
        self.assertEqual(name, "cu128")

    def test_source_cpu_for_old_driver(self):
        import setup_env

        gpu = {"name": "GTX 1060", "driver": 472, "compute_cap": 61}
        name, _url, _reason = setup_env.select_torch_index(gpu)
        self.assertEqual(name, "cpu")

    def test_source_override_name_and_url(self):
        import setup_env

        name, url, _reason = setup_env.select_torch_index(None, "cu126")
        self.assertEqual((name, url), ("cu126", setup_env.TORCH_INDEXES["cu126"]))
        name, url, _reason = setup_env.select_torch_index(
            None, "https://mirror.example/whl")
        self.assertEqual((name, url), ("custom", "https://mirror.example/whl"))

    def test_pnpm_store_dir_under_user_profile(self):
        """pnpm store 必须显式落在用户目录，不能在盘符根建 .pnpm-store。"""
        npmrc = Path(__file__).resolve().parents[1] / "xccv" / "webapp" / ".npmrc"
        text = npmrc.read_text(encoding="utf-8")
        self.assertIn("store-dir=~/.xccv-pnpm-store", text)
        self.assertNotIn("store-dir=.pnpm-store", text)

    def test_torch_210_rejected_by_upper_bound(self):
        import setup_env

        with self.assertRaises(SystemExit):
            setup_env.select_torch_index(None, "", "2.10.0")


class DownloadWeightsContractTest(unittest.TestCase):
    """权重下载器：清单 / 注入下载 / 已就绪跳过 / 失败分支（不真实联网）。"""

    def _write_zip_head(self, url, dst, progress=None):
        dst.write_bytes(b"PK\x03\x04" + b"\x00" * 2048)

    def _write_junk(self, url, dst, progress=None):
        dst.write_bytes(b"junk")

    def test_list_prints_families_and_targets(self):
        import download_weights

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            download_weights._list_all()
        out = buf.getvalue()
        for fam in ("yolo", "sam", "dino", "rcnn"):
            self.assertIn(fam, out)
        self.assertIn("dino_vitbase8_pretrain.pth", out)

    def test_download_generic_writes_and_skips_existing(self):
        import download_weights

        calls = []

        def fetcher(url, dst, progress=None):
            calls.append(url)
            self._write_zip_head(url, dst, progress)

        with _tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "w" / "fake.pt"
            state = {}
            result = download_weights.download_generic(
                "fake.pt", dest, ["https://a/x", "https://b/x"], 1000,
                True, state, fetcher)
            self.assertEqual(result, "新下载完成")
            self.assertEqual(calls, ["https://a/x"])
            self.assertTrue(dest.is_file())
            # 已就绪：第二次调用不再触发下载（断点跳过口径）
            result2 = download_weights.download_generic(
                "fake.pt", dest, ["https://a/x"], 1000, True, state,
                self._fail_fetcher)
            self.assertIn("已就绪", result2)
            self.assertEqual(calls, ["https://a/x"])

    def _fail_fetcher(self, url, dst, progress=None):
        raise AssertionError("已就绪文件不应触发下载")

    def test_download_generic_fails_and_cleans_parts(self):
        import download_weights

        with _tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "w" / "fake.pt"
            state = {}
            with self.assertRaises(RuntimeError) as ctx:
                download_weights.download_generic(
                    "fake.pt", dest, ["https://a/x", "https://b/x"], 1000,
                    True, state, self._write_junk)
            self.assertIn("2 个下载源", str(ctx.exception))
            self.assertFalse(dest.exists())
            self.assertEqual(list(dest.parent.glob("*.part*")), [])

    def test_family_yolo_uses_ensure_weight_path(self):
        """yolo 族与训练链路同一 ensure_pretrained_weight（落位/校验同口径）。

        全部权重在落位目录预置且校验通过时逐个跳过下载（fetcher 注入为
        立即失败——被调用即说明误触网络），返回就绪数等于清单数。
        """
        import download_weights

        from xccv.engine.weights import ensure_weight

        with _tempfile.TemporaryDirectory() as td:
            base = Path(td)
            dest_dir = base / "ultralytics"
            dest_dir.mkdir()
            for name in download_weights.YOLO_NAMES:
                (dest_dir / name).write_bytes(
                    b"PK\x03\x04" + b"\x00" * (200 * 1024))
            old_dir = ensure_weight.WEIGHTS_DIR
            old_sha = ensure_weight._KNOWN_SHA256
            ensure_weight.WEIGHTS_DIR = base
            ensure_weight._KNOWN_SHA256 = {}
            self.addCleanup(setattr, ensure_weight, "WEIGHTS_DIR", old_dir)
            self.addCleanup(setattr, ensure_weight, "_KNOWN_SHA256", old_sha)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                done = download_weights.family_yolo(
                    {}, fetcher=self._fail_fetcher)
            self.assertEqual(done, len(download_weights.YOLO_NAMES))


class VcRuntimeContractTest(unittest.TestCase):
    """VC++ 运行库预载契约：preload 幂等 / report 视图 / 安装侧旧版停用。

    非双态——预载仅在 win32 生效（平台内守卫）；本用例只锁行为面：
    幂等调用不抛错、report 返回完整键集、版本比较与改名停用逻辑。
    """

    def test_preload_idempotent_and_report_complete(self):
        from xccv import vc_runtime

        vc_runtime.preload()
        vc_runtime.preload()   # 幂等：二次调用直接返回
        rep = vc_runtime.report()
        for name in vc_runtime.DLL_NAMES:
            self.assertIn(name, rep)
            cand, actual = rep[name]
            self.assertIsInstance(cand, str)
            self.assertIsInstance(actual, str)

    @unittest.skipUnless(sys.platform == "win32",
                         "DLL 文件版本比较为 Windows 行为（Linux 上归未知、按语义不动）")
    def test_neutralize_renames_only_stale_dlls(self):
        """安装侧停用：旧于系统的 wheel 运行库改名 .stale-<版本>，新版/未知不动。"""
        import os

        import setup_env

        with _tempfile.TemporaryDirectory() as td:
            base = Path(td)
            qt5_bin = base / "Lib" / "site-packages" / "PyQt5" / "Qt5" / "bin"
            qt5_bin.mkdir(parents=True)
            sys32 = base / "System32"
            sys32.mkdir()

            def _make_dll(path, ver):
                # 版本号按文本存入文件——fake_version 解析它；真实 PE 版本
                # API 依赖资源段，离线环境只测文件编排逻辑（版本函数打桩）
                path.write_text("vc:" + ".".join(map(str, ver)),
                                encoding="utf-8")

            for name, ver in (("msvcp140.dll", (14, 26, 28720, 3)),
                              ("vcruntime140.dll", (14, 51, 36231, 0))):
                _make_dll(qt5_bin / name, ver)
                _make_dll(sys32 / name, (14, 51, 36231, 0))

            real = setup_env._dll_file_version
            real_root = os.environ.get("SystemRoot")

            def fake_version(path):
                p = Path(path)
                if p.is_file() and p.parent in (qt5_bin, sys32):
                    text = p.read_text(encoding="utf-8")
                    if text.startswith("vc:"):
                        return tuple(
                            int(x) for x in text[3:].split("."))
                return ()

            os.environ["SystemRoot"] = str(base)
            setup_env._dll_file_version = fake_version
            try:
                setup_env.neutralize_stale_qt5_runtime(base)
            finally:
                setup_env._dll_file_version = real
                if real_root is not None:
                    os.environ["SystemRoot"] = real_root
                else:
                    os.environ.pop("SystemRoot", None)

            stale = list(qt5_bin.glob("msvcp140.stale-14.26.28720.3.dll"))
            self.assertEqual(len(stale), 1, "旧版必须被改名停用")
            self.assertFalse((qt5_bin / "msvcp140.dll").exists())
            self.assertTrue((qt5_bin / "vcruntime140.dll").is_file(),
                            "不旧于系统的版本必须保持原名")

    @unittest.skipUnless(sys.platform == "win32",
                         "DLL 文件版本比较为 Windows 行为（Linux 上归未知、按语义不动）")
    def test_neutralize_skips_when_system_dll_missing(self):
        """系统侧缺失（精简系统）：不处置——wheel 旧库仍是可用兜底。"""
        import os

        import setup_env

        with _tempfile.TemporaryDirectory() as td:
            base = Path(td)
            qt5_bin = base / "Lib" / "site-packages" / "PyQt5" / "Qt5" / "bin"
            qt5_bin.mkdir(parents=True)
            (qt5_bin / "msvcp140.dll").write_text(
                "vc:14.26.28720.3", encoding="utf-8")
            # System32 不创建 → fake_version 对系统侧返回 ()

            real = setup_env._dll_file_version
            real_root = os.environ.get("SystemRoot")

            def fake_version(path):
                p = Path(path)
                if p.is_file():
                    text = p.read_text(encoding="utf-8")
                    if text.startswith("vc:"):
                        return tuple(int(x) for x in text[3:].split("."))
                return ()

            os.environ["SystemRoot"] = str(base)
            setup_env._dll_file_version = fake_version
            try:
                setup_env.neutralize_stale_qt5_runtime(base)
            finally:
                setup_env._dll_file_version = real
                if real_root is not None:
                    os.environ["SystemRoot"] = real_root
                else:
                    os.environ.pop("SystemRoot", None)
            self.assertTrue((qt5_bin / "msvcp140.dll").is_file(),
                            "系统侧缺失时不得停用 wheel 旧库")

    @unittest.skipUnless(sys.platform == "win32",
                         "DLL 文件版本比较为 Windows 行为（Linux 上归未知、按语义不动）")
    def test_neutralize_idempotent_after_reinstall(self):
        """重装依赖还原旧 DLL 后重跑：停用件覆盖替换，不抛异常不残留双份。"""
        import os

        import setup_env

        with _tempfile.TemporaryDirectory() as td:
            base = Path(td)
            qt5_bin = base / "Lib" / "site-packages" / "PyQt5" / "Qt5" / "bin"
            qt5_bin.mkdir(parents=True)
            sys32 = base / "System32"
            sys32.mkdir()

            def _make_dll(path, ver):
                path.write_text("vc:" + ".".join(map(str, ver)),
                                encoding="utf-8")

            _make_dll(qt5_bin / "msvcp140.dll", (14, 26, 28720, 3))
            _make_dll(sys32 / "msvcp140.dll", (14, 51, 36231, 0))

            real = setup_env._dll_file_version
            real_root = os.environ.get("SystemRoot")

            def fake_version(path):
                p = Path(path)
                if p.is_file() and p.parent in (qt5_bin, sys32):
                    text = p.read_text(encoding="utf-8")
                    if text.startswith("vc:"):
                        return tuple(int(x) for x in text[3:].split("."))
                return ()

            def _run_once():
                os.environ["SystemRoot"] = str(base)
                setup_env._dll_file_version = fake_version
                try:
                    setup_env.neutralize_stale_qt5_runtime(base)
                finally:
                    setup_env._dll_file_version = real
                    if real_root is not None:
                        os.environ["SystemRoot"] = real_root
                    else:
                        os.environ.pop("SystemRoot", None)

            _run_once()   # 首次停用
            stale = list(qt5_bin.glob("msvcp140.stale-*.dll"))
            self.assertEqual(len(stale), 1)
            # 模拟重装依赖还原旧 DLL（同名文件回归）
            _make_dll(qt5_bin / "msvcp140.dll", (14, 26, 28720, 3))
            _run_once()   # 重跑必须幂等成功
            self.assertFalse((qt5_bin / "msvcp140.dll").exists())
            self.assertEqual(len(list(qt5_bin.glob("msvcp140.stale-*.dll"))),
                             1, "停用件不翻倍")

    def test_verify_runtime_chain_pass_and_fail(self):
        """安装终验替身注入：导入链通过即返回；失败分支含 VC++ 官方下载指引。"""
        import subprocess as _sp

        import setup_env

        ok_proc = _sp.CompletedProcess([], 0, stdout="OK 2.9.1+cpu\n", stderr="")
        with mock.patch.object(setup_env.subprocess, "run",
                               lambda *a, **k: ok_proc):
            setup_env.verify_runtime_chain(Path("v:/py.exe"), Path("."))  # 不抛

        bad_proc = _sp.CompletedProcess(
            [], 1, stdout="",
            stderr="ImportError: DLL load failed while importing c10: "
                   "error code 1114")
        buf = io.StringIO()
        with mock.patch.object(setup_env.subprocess, "run",
                               lambda *a, **k: bad_proc), \
                contextlib.redirect_stdout(buf), \
                self.assertRaises(SystemExit):
            setup_env.verify_runtime_chain(Path("v:/py.exe"), Path("."))
        out = buf.getvalue()
        self.assertIn("vc_redist.x64.exe", out, "失败指引须含 VC++ 官方下载地址")


class EnsureFamilyWeightsTest(unittest.TestCase):
    """运行时接管：SAM/DINO/DINOv2/R-CNN 权重缺失时统一下载器补齐。

    双态契约：无网（fetcher 必败）不挂、回退原缺失指引路径；有网替身
    （注入 fetcher 写本地假权重）完成补齐且二次调用跳过下载。
    """

    def setUp(self):
        from xccv.engine.weights import ensure_family_weights as efw

        self._efw = efw
        self._tmp = _tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._base = Path(self._tmp.name)
        # 统一落位隔离：引擎权重目录整体指向临时根（WEIGHTS_DIR 单一来源）
        self.addCleanup(setattr, efw, "WEIGHTS_DIR", efw.WEIGHTS_DIR)
        efw.WEIGHTS_DIR = self._base
        # 统一注入：进度/落点路径校验的假 fetcher + 小尺寸门槛（免大文件）
        self.addCleanup(setattr, efw, "SAM_PT_MIN", efw.SAM_PT_MIN)
        self.addCleanup(setattr, efw, "SAM_ONNX_MIN", efw.SAM_ONNX_MIN)
        self.addCleanup(setattr, efw, "DINO_PTH_MIN", efw.DINO_PTH_MIN)
        self.addCleanup(setattr, efw, "TV_PTH_MIN", efw.TV_PTH_MIN)
        self.addCleanup(setattr, efw, "HF_WEIGHT_MIN", efw.HF_WEIGHT_MIN)
        efw.SAM_PT_MIN = efw.SAM_ONNX_MIN = 1000
        efw.DINO_PTH_MIN = efw.TV_PTH_MIN = efw.HF_WEIGHT_MIN = 1000
        self._calls: list = []
        # 强校验以"官方指纹"为前提——本套件用假 fetcher 写非官方字节，
        # 与指纹必然不符：这里置换为 no-op，指纹契约由 WeightHashGuardTest
        # （test_svc_service）专项覆盖
        from unittest import mock as _mock

        p = _mock.patch.object(efw, "verify_entry_hash", lambda *a, **k: None)
        p.start()
        self.addCleanup(p.stop)

    def _ok_fetcher(self, url, dst, progress=None):
        self._calls.append(url)
        dst.write_bytes(b"PK\x03\x04" + b"\x00" * 2048)

    def _boom_fetcher(self, url, dst, progress=None):
        raise OSError("no network")

    def test_sam_weight_download_skip_and_failure(self):
        efw = self._efw

        dest = efw.ensure_sam_weight("sam2.1_t.pt", fetcher=self._ok_fetcher)
        self.assertEqual(dest, self._base / "sam" / "sam2.1_t.pt")
        self.assertTrue(dest.is_file())
        # 已就绪：二次调用不再触发下载
        dest2 = efw.ensure_sam_weight("sam2.1_t.pt", fetcher=self._ok_fetcher)
        self.assertEqual(dest2, dest)
        self.assertEqual(len(self._calls), 1)
        # 无网：中文 RuntimeError + .part 清理
        with self.assertRaises(RuntimeError) as ctx:
            efw.ensure_sam_weight("sam_b.pt", fetcher=self._boom_fetcher)
        self.assertIn("下载失败", str(ctx.exception))
        self.assertIn("手动下载", str(ctx.exception))
        self.assertEqual(list((self._base / "sam").glob("*.part*")), [])

    def test_sam_missing_files_survive_no_network(self):
        efw = self._efw

        # 双态：无网不挂，返回完成数 0（回退原缺失指引）
        self.assertEqual(efw.ensure_sam_missing_files(
            ["sam_b.pt", "mobile_sam.pt"], fetcher=self._boom_fetcher), 0)

    def test_all_entries_land_in_engine_weights_dir(self):
        """落位统一契约：全部下载条目的落点必须在引擎权重目录（WEIGHTS_DIR）
        之下，禁止仓库根 weights/ 等其他位置。"""
        efw = self._efw
        for fam in ("sam", "dino", "rcnn"):
            for e in efw.entries_for(fam):
                try:
                    dest = e.dest
                except RuntimeError:
                    continue  # torchvision 枚举不可用（文件名待解析）
                self.assertTrue(
                    str(dest).lower().startswith(str(efw.WEIGHTS_DIR).lower()),
                    f"{fam}/{e.key or e.label} 落点越界：{dest}")
        self.assertEqual(efw.hf_local_dir().parents[2], efw.WEIGHTS_DIR)
        self.assertEqual(efw.hub_checkpoints_dir().parents[2], efw.WEIGHTS_DIR)

    def test_registry_matches_ai_assist_models(self):
        efw = self._efw
        from xccv.annotation import ai_assist

        sam_keys = {e.key for e in efw.entries_for("sam")}
        for m in ai_assist._MODELS:
            self.assertIn(m["file"], sam_keys)
            if m.get("file2"):
                self.assertIn(m["file2"], sam_keys)
        self.assertIn("dino_vitbase8_pretrain.pth",
                      {e.key for e in efw.entries_for("dino")})

    def test_ai_assist_hook_downloads_missing_weight(self):
        efw = self._efw
        from xccv.annotation import ai_assist

        self.addCleanup(setattr, ai_assist, "_WEIGHTS_DIR",
                        ai_assist._WEIGHTS_DIR)
        ai_assist._WEIGHTS_DIR = self._base / "sam"
        real = efw.ensure_sam_missing_files
        efw.ensure_sam_missing_files = (
            lambda files, notify=None: real(files, notify,
                                            fetcher=self._ok_fetcher))
        self.addCleanup(setattr, efw, "ensure_sam_missing_files", real)
        eng = ai_assist._engine_by_name("Sam2 (balanced)")
        self.assertIsNotNone(eng)
        self.assertTrue((self._base / "sam" / "sam2.1_t.pt").is_file())

    def test_dino_vitb8_find_hook(self):
        efw = self._efw
        import xccv.engine.offline as _offline
        from xccv.engine.models import dino_vit

        # dino_vit 默认落点经 offline.WEIGHTS_DIR 解析——隔离到临时根
        self.addCleanup(setattr, _offline, "WEIGHTS_DIR", _offline.WEIGHTS_DIR)
        _offline.WEIGHTS_DIR = self._base
        old_env = os.environ.pop("XCCV_DINO_CKPT", None)
        self.addCleanup(lambda: os.environ.__setitem__(
            "XCCV_DINO_CKPT", old_env) if old_env else None)
        real = efw.ensure_dino_vitb8
        efw.ensure_dino_vitb8 = (
            lambda notify=None: real(notify, fetcher=self._ok_fetcher))
        self.addCleanup(setattr, efw, "ensure_dino_vitb8", real)
        got = dino_vit.find_dino_checkpoint()
        self.assertEqual(got,
                         self._base / "dino" / "dino_vitbase8_pretrain.pth")
        # 清掉补齐产物再测无网：接管失败回退 None（原缺失指引路径），不挂
        got.unlink()
        efw.ensure_dino_vitb8 = (
            lambda notify=None: real(notify, fetcher=self._boom_fetcher))
        self.assertIsNone(dino_vit.find_dino_checkpoint())

    def test_dinov2_ready_and_failure_paths(self):
        efw = self._efw
        import types as _types

        # 下载路径（离线桩）：快照下载以桩替代——落盘齐备文件后返回落点
        dest = self._base / "dinov2" / efw.DINOV2_REPO_ID

        def _fake_dl(**kw):
            p = Path(kw["local_dir"])
            p.mkdir(parents=True, exist_ok=True)
            (p / "config.json").write_text("{}", encoding="utf-8")
            (p / "preprocessor_config.json").write_text("{}", encoding="utf-8")
            (p / "model.safetensors").write_bytes(b"\x00" * (10 * 1024 * 1024 + 1))

        fake = _types.ModuleType("huggingface_hub")
        fake.snapshot_download = _fake_dl
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake}):
            self.assertEqual(efw.ensure_dinov2(), dest)

        # 无网路径：权重低于门槛（未就绪）且 snapshot_download 必败 → None
        (dest / "model.safetensors").write_bytes(b"\x00" * 100)
        boom = _types.ModuleType("huggingface_hub")

        def _boom(**kw):
            raise OSError("no network")

        boom.snapshot_download = _boom
        with mock.patch.dict(sys.modules, {"huggingface_hub": boom}):
            self.assertIsNone(efw.ensure_dinov2())

        # 发现路径：一层子目录 config+权重齐备 → 直接返回，不联网
        ready = self._base / "dinov2" / "local-dinov2"
        ready.mkdir(parents=True)
        (ready / "config.json").write_text("{}", encoding="utf-8")
        (ready / "model.safetensors").write_bytes(b"\x00" * (10 * 1024 * 1024 + 1))
        self.assertEqual(efw.ensure_dinov2(), ready)

    def test_dinov2_find_backbone_discovery(self):
        import xccv.engine.offline as _offline
        from xccv.engine.models import subspacead

        # subspacead 扫描 offline.WEIGHTS_DIR/dinov2；本机 HF 缓存
        # （Path.home）命中也会早退——一并隔离到临时根
        self.addCleanup(setattr, _offline, "WEIGHTS_DIR", _offline.WEIGHTS_DIR)
        _offline.WEIGHTS_DIR = self._base
        real_home = Path.home
        Path.home = classmethod(lambda cls: self._base)
        self.addCleanup(setattr, Path, "home", real_home)
        d = self._base / "dinov2" / "local-dinov2"
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}", encoding="utf-8")
        # 发现口径要求 config 与权重文件齐备（空壳缓存不视作就绪）
        (d / "model.safetensors").write_bytes(b"\x00" * (1024 * 1024 + 1))
        src, digest = subspacead._find_backbone()
        self.assertEqual(src, str(d))
        self.assertTrue(digest)

        # 接管下载的嵌套落点（org/<model>）同样可被发现
        nested = (self._base / "dinov2" / "facebook"
                  / "dinov2-with-registers-small")
        nested.mkdir(parents=True)
        (nested / "config.json").write_text("{}", encoding="utf-8")
        (nested / "model.safetensors").write_bytes(b"\x00" * (1024 * 1024 + 1))
        src2, digest2 = subspacead._find_backbone()
        self.assertEqual(src2, str(nested))
        self.assertTrue(digest2)

    def test_dinov2_find_backbone_empty_cache_skipped(self):
        """空壳 HF 缓存（快照仅有 config 无权重）不视作就绪：
        发现期不返回、不联网，抛 FileNotFoundError 由创建方延迟接管。"""
        efw = self._efw
        import xccv.engine.offline as _offline
        from xccv.engine.models import subspacead

        self.addCleanup(setattr, _offline, "WEIGHTS_DIR", _offline.WEIGHTS_DIR)
        _offline.WEIGHTS_DIR = self._base
        real_home = Path.home
        Path.home = classmethod(lambda cls: self._base)
        self.addCleanup(setattr, Path, "home", real_home)
        # 空壳：config 有、权重无
        d = self._base / "dinov2" / efw.DINOV2_REPO_ID
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            subspacead._find_backbone()

    def test_dinov2_backbone_takeover_at_ensure(self):
        """创建期缺骨干 → 首用（_ensure_backbone）经统一下载器接管，
        notify 原样透传；接管后 transformers 加载失败给中文指引。"""
        efw = self._efw
        import xccv.engine.offline as _offline
        from xccv.engine.models import subspacead

        self.addCleanup(setattr, _offline, "WEIGHTS_DIR", _offline.WEIGHTS_DIR)
        _offline.WEIGHTS_DIR = self._base
        real_home = Path.home
        Path.home = classmethod(lambda cls: self._base)
        self.addCleanup(setattr, Path, "home", real_home)
        # 无任何本地骨干：发现期只抛 FileNotFoundError，不联网
        with self.assertRaises(FileNotFoundError):
            subspacead._find_backbone()
        # 惰性接管：_ensure_backbone 调统一下载器（notify 透传），
        # 拿到落点后再走 transformers 加载（离线夹具必然失败 → RuntimeError）
        inst = subspacead.SubspaceAdModel.__new__(subspacead.SubspaceAdModel)
        inst._bb_id = None
        inst._bb_sha = ""
        inst._bb_loaded = False
        inst._bb = None
        inst._proc = None
        inst.device = "cpu"
        d = self._base / "dinov2" / efw.DINOV2_REPO_ID
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}", encoding="utf-8")
        calls = []

        def _fake_ensure(notify=None):
            calls.append(notify)
            return d

        with mock.patch.object(efw, "ensure_dinov2", _fake_ensure), \
                self.assertRaises(RuntimeError):
            inst._ensure_backbone(notify="N")
        self.assertEqual(calls, ["N"])
        self.assertEqual(inst._bb_id, str(d))

    def test_rcnn_backbones_ensure(self):
        efw = self._efw
        hub = self._base / "torch" / "hub" / "checkpoints"
        # maskrcnn18 → resnet18 V1 预取到引擎权重目录的 torch.hub 缓存
        efw.ensure_rcnn_backbones("maskrcnn18", fetcher=self._ok_fetcher)
        self.assertTrue((hub / "resnet18-f37072fd.pth").is_file())
        # fasterrcnn → torchvision 默认 backbone 枚举（落点可解析）
        efw.ensure_rcnn_backbones("fasterrcnn", fetcher=self._ok_fetcher)
        self.assertTrue(any(hub.glob("resnet50-*.pth")))
        # use_pretrained=False：不触发任何下载
        before = len(self._calls)
        efw.ensure_rcnn_backbones("maskrcnn18", use_pretrained=False,
                                  fetcher=self._ok_fetcher)
        self.assertEqual(len(self._calls), before)

    def test_rcnn_backbones_survive_no_network(self):
        efw = self._efw
        # 双态：无网不挂（仅记日志，回退 torchvision 自带下载路径）
        efw.ensure_rcnn_backbones("maskrcnn18", fetcher=self._boom_fetcher)
        self.assertFalse((self._base / "torch" / "hub" / "checkpoints"
                          / "resnet18-f37072fd.pth").exists())


class DocReconcileDependencyTest(unittest.TestCase):
    """文档对账：torch/torchvision 版本矩阵三方一致（漂移即失败）。"""

    def test_real_repo_matrix_green(self):
        import doc_reconcile

        repo = Path(__file__).resolve().parents[1]
        problems = []
        doc_reconcile.check_dependency_matrix(repo, problems)
        self.assertEqual(problems, [])

    def test_drifted_matrix_reports_problems(self):
        import doc_reconcile

        with _tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wf = root / ".github" / "workflows"
            wf.mkdir(parents=True)
            (wf / "ci.yml").write_text(
                'pip install "torch==1.8.0" "torchvision==0.9.0" '
                '--index-url https://download.pytorch.org/whl/cpu\n',
                encoding="utf-8")
            (root / "README.md").write_text("readme", encoding="utf-8")
            (root / "README_EN.md").write_text("readme", encoding="utf-8")
            (root / "requirements.txt").write_text(
                "ultralytics==8.4.7\n", encoding="utf-8")
            problems = []
            doc_reconcile.check_dependency_matrix(root, problems)
            self.assertTrue(problems)
            joined = "；".join(problems)
            # 双组拆分后 torch 口径随引擎组对账：漂移报文以基准版本与
            # 壳层组零 ML 断言呈现（引擎组缺失单独报）
            self.assertIn("torch==2.7.1", joined)
            self.assertIn("1.8.0", joined)
            self.assertIn("ultralytics", joined)
            self.assertIn("requirements-engine.txt", joined)

    def test_torch_line_in_requirements_rejected(self):
        """requirements.txt 壳层组不应包含 torch 安装行（ML 全家在引擎组）。"""
        import doc_reconcile

        with _tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wf = root / ".github" / "workflows"
            wf.mkdir(parents=True)
            (wf / "ci.yml").write_text(
                'pip install "torch==2.9.1" "torchvision==0.24.1" '
                '--index-url https://download.pytorch.org/whl/cpu\n'
                "# ultralytics 8.4.7 constraint torch<2.10\n",
                encoding="utf-8")
            readme = (
                "pip install torch==2.9.1 torchvision==0.24.1 "
                "--index-url https://download.pytorch.org/whl/cu128\n"
                "CI uses --index-url https://download.pytorch.org/whl/cpu; "
                "torch<2.10 applies.\n")
            (root / "README.md").write_text(readme, encoding="utf-8")
            (root / "README_EN.md").write_text(readme, encoding="utf-8")
            (root / "requirements.txt").write_text(
                "ultralytics==8.4.7\ntorch==2.9.1\n", encoding="utf-8")
            problems = []
            doc_reconcile.check_dependency_matrix(root, problems)
            self.assertTrue(any("壳层组不应包含 torch" in p
                                for p in problems))


class RcnnContainerStructureTest(unittest.TestCase):
    """R-CNN 加速容器结构开关契约：slim_head / anchor_base 随头权重封入容器，
    加载侧按源权重同口径重建头（轻量头模型导出后可加载）。"""

    def test_export_payload_carries_structure_flags(self):
        import io
        from types import SimpleNamespace

        import torch

        from xccv.engine import model_export
        from xccv.engine.dataset.base import TaskType

        class _Net:
            transform = staticmethod(
                lambda images, targets: (SimpleNamespace(tensors=images[0]), targets))

            def backbone(self, x):
                return {"0": x, "pool": x}

            def state_dict(self):
                return {"backbone.w": torch.zeros(1),
                        "rpn.conv.weight": torch.zeros(1),
                        "roi_heads.box_head.fc6.weight": torch.zeros(1)}

            def cpu(self):
                return self

            def eval(self):
                return self

        model = SimpleNamespace(
            _min_size=64, arch="maskrcnn18", task=TaskType.SEGMENTATION,
            classes=["a"], industrial=False, mask_head_light=True, net=_Net())
        *_, heads_blob = model_export._rcnn_export_payload(
            model, {"slim_head": True, "anchor_base": 8.0})
        heads = torch.load(io.BytesIO(heads_blob))
        self.assertEqual(heads["format"], "xcve-heads-v2")
        self.assertEqual(sorted(heads["state_dict"]),
                         ["roi_heads.box_head.fc6.weight", "rpn.conv.weight"])
        self.assertEqual((heads["industrial_opt"], heads["mask_head_light"]),
                         (False, True))
        self.assertEqual((heads["slim_head"], heads["anchor_base"]), (True, 8.0))

    def test_structure_flags_read_from_source(self):
        import tempfile

        import torch

        from xccv.engine.model_export import _rcnn_structure_flags

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "best.pt"
            torch.save({"arch": "maskrcnn18", "slim_head": True,
                        "anchor_base": 8.0, "mask_head_light": True,
                        "industrial_opt": False, "state_dict": {}}, src)
            self.assertEqual(
                _rcnn_structure_flags(src),
                {"industrial_opt": False, "mask_head_light": True,
                 "slim_head": True, "anchor_base": 8.0})
            torch.save([1, 2, 3], src)  # 非字典权重形态
            self.assertEqual(_rcnn_structure_flags(src), {})
        self.assertEqual(_rcnn_structure_flags(Path(td) / "missing.pt"), {})

    def test_load_heads_rebuilds_with_slim_head(self):
        import io
        from types import SimpleNamespace
        from unittest import mock

        import torch

        from xccv.engine import trt_runtime

        built = {}

        class _Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transform = SimpleNamespace()

            def load_state_dict(self, state_dict, strict=True):
                return SimpleNamespace(unexpected_keys=[])

        class _RcnnStub:
            def __init__(self, arch, task, num_classes, device="auto",
                         use_pretrained=True, industrial=False,
                         mask_head_light=False):
                self.arch, self.num_classes, self._min_size = arch, num_classes, 640
                self.net = _Net()
                built["init"] = {"industrial": industrial,
                                 "mask_head_light": mask_head_light}

            def _build(self, arch, num_classes, min_size, use_pretrained,
                       industrial=False, mask_head_light=False, slim_head=False,
                       anchor_base=None, **kw):
                built["build"] = {"industrial": industrial,
                                  "mask_head_light": mask_head_light,
                                  "slim_head": slim_head,
                                  "anchor_base": anchor_base}
                return _Net()

        def _heads_blob(**flags):
            buf = io.BytesIO()
            torch.save({"format": "xcve-heads-v2",
                        "state_dict": {"rpn.conv.weight": torch.zeros(1)},
                        **flags}, buf)
            return buf.getvalue()

        model = trt_runtime.TrtRcnnModel(
            {"arch": "maskrcnn18", "task": "segmentation", "classes": ["a"],
             "min_size": 128, "max_size": 213}, device="cpu")
        with mock.patch("xccv.engine.models.rcnn.RCNNModel", _RcnnStub):
            model._load_heads(_heads_blob(
                industrial_opt=True, mask_head_light=True,
                slim_head=True, anchor_base=8.0))
            self.assertEqual(built["build"],
                             {"industrial": True, "mask_head_light": True,
                              "slim_head": True, "anchor_base": 8.0})
            self.assertEqual((model._heads.transform.min_size,
                              model._heads.transform.max_size), ((128,), 213))

            built.clear()  # 旧容器（无 slim/anchor 开关）按默认结构重建
            model._load_heads(_heads_blob(mask_head_light=True))
            self.assertEqual(built, {"init": {"industrial": False,
                                              "mask_head_light": True}})


class OvExportContractTest(unittest.TestCase):
    """OpenVINO 导出/容器/路由契约（无需 openvino 运行库；重路径以替身驱动）。"""

    def test_ovir_zip_roundtrip(self):
        from xccv.engine.model_export import _ovir_zip
        from xccv.engine.ov_runtime import unpack_ovir_zip

        xml, bin_ = b"<xml/>" * 64, b"\x00bin" * 64
        got_xml, got_bin, got_yaml = unpack_ovir_zip(_ovir_zip(xml, bin_))
        self.assertEqual((got_xml, got_bin, got_yaml), (xml, bin_, b""))
        got_xml, got_bin, got_yaml = unpack_ovir_zip(
            _ovir_zip(xml, bin_, b"batch: 1\n"))
        self.assertEqual((got_xml, got_bin, got_yaml),
                         (xml, bin_, b"batch: 1\n"))

    def test_export_yolo_openvino_packs_container(self):
        """YOLO：ultralytics openvino 导出 → .ovir 容器（meta 与 zip 内容验证）。

        替身按真实产物建模：ultralytics 产出 <stem>_openvino_model/ 目录，
        IR 按权重主干命名（best.xml/best.bin，另有 metadata.yaml）。"""
        import tempfile
        from pathlib import Path
        from unittest import mock

        from xccv.engine import model_export
        from xccv.engine.ov_runtime import unpack_ovir_zip

        with tempfile.TemporaryDirectory() as td:
            odir = Path(td) / "best_openvino_model"
            odir.mkdir()
            (odir / "best.xml").write_bytes(b"<xml/>")
            (odir / "best.bin").write_bytes(b"BIN")
            (odir / "metadata.yaml").write_bytes(b"meta")

            class _FakeYOLO:
                def __init__(self, path):
                    pass

                def export(self, format=None, imgsz=None, verbose=False, **k):
                    return str(odir)

            src = Path(td) / "best.pt"
            src.write_bytes(b"x")
            dst = Path(td) / "best.ovir"
            with mock.patch("ultralytics.YOLO", _FakeYOLO):
                model_export._export_yolo_openvino(
                    src, dst, imgsz=640,
                    meta={"kind": "yolo", "task": "detect", "classes": ["a"]})
            self.assertTrue(dst.is_file())
            meta, blob, extra = model_export.unpack_engine_blob(
                dst.read_bytes())
            self.assertEqual(meta["kind"], "yolo")
            self.assertEqual(meta["backend"], "openvino")
            self.assertEqual(meta["imgsz"], [640, 640])
            self.assertEqual(extra, b"")
            self.assertEqual(unpack_ovir_zip(blob),
                             (b"<xml/>", b"BIN", b"meta"))

    def test_export_yolo_openvino_missing_ir_clear_error(self):
        """导出目录缺 IR 对时给出明确文案，不产生半截容器。"""
        import tempfile
        from pathlib import Path
        from unittest import mock

        from xccv.engine import model_export

        with tempfile.TemporaryDirectory() as td:
            odir = Path(td) / "best_openvino_model"
            odir.mkdir()
            (odir / "metadata.yaml").write_bytes(b"meta")

            class _FakeYOLO:
                def __init__(self, path):
                    pass

                def export(self, format=None, imgsz=None, verbose=False, **k):
                    return str(odir)

            src = Path(td) / "best.pt"
            src.write_bytes(b"x")
            dst = Path(td) / "best.ovir"
            with mock.patch("ultralytics.YOLO", _FakeYOLO), \
                    self.assertRaises(RuntimeError) as ctx:
                model_export._export_yolo_openvino(src, dst, imgsz=640)
            self.assertIn(".xml", str(ctx.exception))
            self.assertFalse(dst.exists())
            self.assertFalse(odir.exists())  # 中间目录随失败一并清理

    def test_registry_routes_ovir_yolo_tmpdir(self):
        """YOLO .ovir 解包临时目录以 _openvino_model 结尾（ultralytics 仅认
        目录名含 _openvino_model 为 OpenVINO 格式），载荷为 model.xml/bin
        加 metadata.yaml（未随包时按容器头合成回退）。"""
        import tempfile
        from pathlib import Path
        from unittest import mock

        from xccv.engine import model_export
        from xccv.engine.models import registry

        meta = {"kind": "yolo", "task": "detection", "classes": ["defect"],
                "backend": "openvino", "imgsz": [640, 640]}
        meta_yaml = b"task: detect\nbatch: 1\nnames:\n  0: defect\n"
        path = Path(tempfile.mkdtemp()) / "best.ovir"
        path.write_bytes(model_export.pack_engine_blob(
            meta, model_export._ovir_zip(b"<xml/>", b"BIN", meta_yaml)))

        class _StubYolo:
            def __init__(self, *a, **k):
                self.loaded_from = None
                self.engine_meta = None

            def load_weights(self, p):
                self.loaded_from = Path(p)

            def apply_engine_meta(self, meta):
                self.engine_meta = meta

        with mock.patch.object(registry, "YoloModel", _StubYolo):
            m = registry.load_model(path, device="cpu")
        self.assertIsInstance(m, _StubYolo)
        self.assertTrue(str(m.loaded_from).endswith("_openvino_model"))
        self.assertEqual((m.loaded_from / "model.xml").read_bytes(), b"<xml/>")
        self.assertEqual((m.loaded_from / "model.bin").read_bytes(), b"BIN")
        self.assertEqual(
            (m.loaded_from / "metadata.yaml").read_bytes(), meta_yaml)
        self.assertEqual(m.engine_meta["classes"], ["defect"])

        # 未随包 metadata 的容器（旧形态）：按容器头合成回退
        path2 = Path(tempfile.mkdtemp()) / "old.ovir"
        path2.write_bytes(model_export.pack_engine_blob(
            meta, model_export._ovir_zip(b"<xml/>", b"BIN")))
        with mock.patch.object(registry, "YoloModel", _StubYolo):
            registry.load_model(path2, device="cpu")
        # 回退目录暂存于类外不可达——改由全新 stub 捕获
        holder = []

        class _CaptureYolo(_StubYolo):
            def load_weights(self, p):
                super().load_weights(p)
                holder.append(Path(p))

        with mock.patch.object(registry, "YoloModel", _CaptureYolo):
            registry.load_model(path2, device="cpu")
        got = (holder[-1] / "metadata.yaml").read_bytes().decode("utf-8")
        self.assertIn("batch: 1", got)
        self.assertIn("task: detect", got)
        self.assertIn("stride: 32", got)
        self.assertIn("0: 'defect'", got)

    def test_registry_routes_ovir_classifier(self):
        """.ovir 分类容器经 registry 路由到 OvClassifierModel（IR 替身）。"""
        import tempfile
        from pathlib import Path
        from unittest import mock

        from xccv.engine import model_export
        from xccv.engine.models import registry

        class _StubOvEngine:
            def __init__(self, xml, bin_, device="AUTO"):
                self.xml, self.bin = xml, bin_
                self.input_names = ["images"]
                self.output_names = ["logits"]
                self.input_shape = (1, 3, 64, 64)

        meta = {"kind": "classifier", "backend": "openvino",
                "arch": "resnet18", "classes": ["a", "b"], "image_size": 64}
        path = Path(tempfile.mkdtemp()) / "m.ovir"
        path.write_bytes(model_export.pack_engine_blob(
            meta, model_export._ovir_zip(b"<xml/>", b"BIN")))
        with mock.patch("xccv.engine.ov_runtime._OvFeatureEngine",
                        _StubOvEngine):
            m = registry.load_model(path, device="cpu")
        self.assertEqual(m.family, "ov-classifier")
        self.assertEqual(m.classes, ["a", "b"])
        self.assertEqual(m._engine.xml, b"<xml/>")
        self.assertEqual(m._engine.bin, b"BIN")

    def test_ovir_bad_meta_rejected(self):
        """元数据缺失/非 OpenVINO 产物的 .ovir 明确拒绝。"""
        import tempfile
        from pathlib import Path

        from xccv.engine import model_export
        from xccv.engine.models import registry

        path = Path(tempfile.mkdtemp()) / "bad.ovir"
        path.write_bytes(model_export.pack_engine_blob(
            {"kind": "yolo", "backend": "tensorrt"}, b"junk"))
        with self.assertRaises(ValueError):
            registry.load_model(path, device="cpu")

    def test_ov_unavailable_message(self):
        """未装 openvino 时给出中文指引（预期情况，纯文案不弹堆栈）。"""
        from xccv.engine.ov_runtime import (
            OvUnavailableError,
            _OvFeatureEngine,
            openvino_available,
        )

        if openvino_available():
            self.skipTest("本机已安装 openvino：缺依赖分支无法覆盖")
        with self.assertRaises(OvUnavailableError) as ctx:
            _OvFeatureEngine(b"<xml/>", b"BIN")
        self.assertIn("openvino", str(ctx.exception))

    def test_ov_dynamic_batch_ir_loads_and_space_dim_rejected(self):
        """真实动态 IR 的分级口径回归（openvino 在位才跑）。

        OpenVINO 档以 dynamic_batch=True 导出——IR 首维为动态（-1）。
        曾因先 int(动态维) 抛 "to_shape was called on a dynamic shape"
        裸 RuntimeError（实测案例）：本例以真实 torch→ONNX→IR
        链路冒烟 ①动态 batch IR 正常加载且按 1 记录；②动态空间维 IR
        走中文分级拒绝（不再裸抛）。"""
        import tempfile
        from pathlib import Path

        try:
            import openvino as ov
            import torch
        except ImportError:
            self.skipTest("未安装 openvino/torch：动态 IR 冒烟不可用")

        from xccv.engine.ov_runtime import OvUnavailableError, _OvFeatureEngine

        def _load(xml: bytes, bin_: bytes):
            return _OvFeatureEngine(xml, bin_, device="CPU")

        class _Tiny(torch.nn.Module):
            def forward(self, x):
                return x * 2.0

        def _serialize(dynamic_axes):
            with tempfile.TemporaryDirectory() as td:
                onnx_path = Path(td) / "m.onnx"
                torch.onnx.export(
                    _Tiny().eval(),
                    torch.randn(1, 3, 32, 32),
                    str(onnx_path),
                    input_names=["input"], output_names=["out"],
                    dynamic_axes={"input": dynamic_axes,
                                  "out": {k: v for k, v in dynamic_axes.items()}},
                    opset_version=15,
                    dynamo=False)
                m = ov.convert_model(str(onnx_path))
                xml = Path(td) / "m.xml"
                ov.serialize(m, str(xml), str(xml.with_suffix(".bin")))
                return (xml.read_bytes(), xml.with_suffix(".bin").read_bytes())

        # ① 动态 batch（导出口径）：加载成功，batch 维按 1 记录
        xml, bin_ = _serialize({0: "batch"})
        eng = _load(xml, bin_)
        self.assertEqual(eng.input_shape[0], 1)
        self.assertTrue(all(d > 0 for d in eng.input_shape[1:]))

        # ② 动态空间维：走中文分级拒绝（而非裸 RuntimeError）
        xml2, bin2 = _serialize({2: "h", 3: "w"})
        with self.assertRaises(OvUnavailableError) as ctx:
            _load(xml2, bin2)
        self.assertIn("动态输入尺寸", str(ctx.exception))

    def test_ov_feature_engine_real_infer_smoke(self):
        """真实 openvino 推理冒烟（装了 openvino 才跑）：最小 IR 经
        _OvFeatureEngine 编译与推理，验证 CompiledModel.outputs 取输出路径。"""
        import numpy as np

        from xccv.engine.ov_runtime import _OvFeatureEngine, openvino_available

        if not openvino_available():
            self.skipTest("未安装 openvino：真实推理冒烟不可用")
        xml = (
            b'<?xml version="1.0"?>'
            b'<net name="smoke" version="10"><layers>'
            b'<layer id="0" name="feat_in" type="Parameter" version="opset1">'
            b'<data element_type="f32" shape="1,4"/>'
            b'<output><port id="0" precision="FP32">'
            b'<dim>1</dim><dim>4</dim></port></output></layer>'
            b'<layer id="1" name="feat_out" type="Result" version="opset1">'
            b'<input><port id="0" precision="FP32">'
            b'<dim>1</dim><dim>4</dim></port></input></layer>'
            b'</layers>'
            b'<edges><edge from-layer="0" from-port="0" '
            b'to-layer="1" to-port="0"/></edges></net>')
        eng = _OvFeatureEngine(xml, b"", device="CPU")
        self.assertEqual(eng.input_shape, (1, 4))
        x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        outs = eng.infer({eng.input_names[0]: x})
        self.assertEqual(len(outs), 1)
        arr = np.asarray(list(outs.values())[0])
        np.testing.assert_allclose(arr, x, rtol=1e-6)

    def test_export_yolo_openvino_real_ultralytics_smoke(self):
        """真实 ultralytics 导出冒烟（装了 openvino 才跑）：yaml 建模 →
        真实 openvino 导出 → 容器打包与中间目录清理（复刻产线 _export_yolo_
        openvino 全路径，imgsz=320 控制耗时）。"""
        import os
        import shutil
        import tempfile
        from pathlib import Path

        import ultralytics

        from xccv.engine import model_export
        from xccv.engine.ov_runtime import openvino_available, unpack_ovir_zip

        if not openvino_available():
            self.skipTest("未安装 openvino：真实导出冒烟不可用")
        src_yaml = (Path(ultralytics.__file__).parent / "cfg" / "models"
                    / "11" / "yolo11.yaml")
        if not src_yaml.is_file():
            self.skipTest("ultralytics 配置目录无 yolo11.yaml")
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as td:
            os.chdir(td)
            try:
                work = Path(td) / "best.yaml"
                shutil.copy(src_yaml, work)
                dst = Path(td) / "best.ovir"
                model_export._export_yolo_openvino(
                    work, dst, imgsz=320,
                    meta={"kind": "yolo", "task": "detect", "classes": ["a"]})
                self.assertTrue(dst.is_file())
                xml, bin_, meta_yaml = unpack_ovir_zip(
                    model_export.unpack_engine_blob(dst.read_bytes())[1])
                self.assertEqual(xml[:5], b"<?xml")
                self.assertGreater(len(bin_), 0)
                self.assertIn(b"batch:", meta_yaml)  # ultralytics 随包 metadata
                # 产物目录名 = 主干_openvino_model；打包成功后已清理
                self.assertFalse((Path(td) / "best_openvino_model").exists())
            finally:
                os.chdir(cwd)

# == 安全 ckpt 加载入口（weights_only + numpy 白名单 + 拒绝指引） ==
import numpy as np


class CkptSafeContractTest(unittest.TestCase):
    """xccv-* 自有格式统一走 ckpt_safe.load_ckpt（weights_only=True）。

    契约：纯张量+标量容器直收；内嵌整网对象（旧剪枝产物）拒绝并给中文
    指引；numpy 数组/标量经白名单放行（保险性注册）。
    """

    def test_pure_container_passes(self):
        from xccv.engine.ckpt_safe import load_ckpt

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.pt"
            torch.save({"format": "xccv-classifier", "classes": ["a"],
                        "image_size": (64, 64),
                        "state_dict": {"w": torch.zeros(2, 2)},
                        "industrial_opt": False}, p)
            ckpt = load_ckpt(p)
            self.assertEqual(ckpt["format"], "xccv-classifier")

    def test_numpy_values_pass_with_whitelist(self):
        from xccv.engine.ckpt_safe import load_ckpt

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "n.pt"
            torch.save({"mu": np.float64(0.5), "arr": np.zeros((2, 2), np.float32),
                        "hist": [np.float64(0.1)]}, p)
            ckpt = load_ckpt(p)
            self.assertEqual(float(ckpt["mu"]), 0.5)

    def test_module_embedding_rejected_with_guidance(self):
        """旧剪枝产物形态（内嵌 nn.Module）拒绝且报错含中文指引。"""
        from xccv.engine.ckpt_safe import load_ckpt

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pruned.pt"
            torch.save({"format": "xccv-classifier",
                        "net_module": torch.nn.Linear(2, 2)}, p)
            with self.assertRaises(ValueError) as cm:
                load_ckpt(p)
            msg = str(cm.exception)
            self.assertIn("重新剪枝", msg)
            self.assertIn("来源", msg)

    def test_registry_fallback_yolo_failure_combines_guidance(self):
        """非自有格式且 YOLO 也加载失败：合并错误含安全指引。"""
        from unittest.mock import patch

        from xccv.engine.models import registry

        with tempfile.TemporaryDirectory() as td, \
                patch("xccv.engine.models.yolo.YOLO",
                      side_effect=RuntimeError("上游加载失败")):
            p = Path(td) / "m.pt"
            torch.save({"net_module": torch.nn.Linear(2, 2)}, p)
            with self.assertRaises(ValueError) as cm:
                registry.load_model(p, device="cpu")
            msg = str(cm.exception)
            self.assertIn("安全加载与 YOLO 加载均失败", msg)
            self.assertIn("重新剪枝", msg)


class PrunedRebuildContractTest(unittest.TestCase):
    """剪枝产物 v2（结构描述+state_dict）：落盘→加载重建→预测与原剪后网络一致。"""

    def test_prune_save_load_roundtrip_prediction_identical(self):
        import tempfile

        from xccv.engine.models.classifier import ClassifierModel
        from xccv.engine.models.pruning import classifier_ignored_layers, prune_model

        def make():
            return ClassifierModel("resnet18", 3, device="cpu", use_pretrained=False,
                                   industrial=False)

        net = make().net
        ex = torch.randn(1, 3, 64, 64)
        info = prune_model(net, ex, 0.2, classifier_ignored_layers(net))
        self.assertTrue(info.startswith("applied"), info)
        state_dict = {k: v.detach().cpu().clone()
                      for k, v in net.state_dict().items()}
        ckpt = {"format": "xccv-classifier", "arch": "resnet18",
                "classes": ["a", "b", "c"], "image_size": (64, 64),
                "state_dict": state_dict, "industrial_opt": False,
                "pruned_v2": {"scheme": "shape-transplant"}}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pruned.pt"
            torch.save(ckpt, p)
            m = ClassifierModel("resnet18", 3, device="cpu", use_pretrained=False)
            m.load_weights(p)   # v2 文件路径：ckpt_safe + 形状移植重建
        rebuilt = m.net
        self.assertEqual(rebuilt.state_dict().keys(), net.state_dict().keys())
        for k, v in net.state_dict().items():
            self.assertTrue(torch.equal(rebuilt.state_dict()[k], v),
                            f"权重未按形状移植还原: {k}")
        net.eval()
        rebuilt.eval()
        with torch.no_grad():
            out_a = net(ex)
            out_b = rebuilt(ex)
        self.assertTrue(torch.allclose(out_a, out_b, atol=1e-6),
                        "重建网络前向输出与原剪后网络不一致")


# == TRT 链路口径统一 ==
import inspect


class TrtContractTest(unittest.TestCase):
    """TRT 链路口径契约（无 GPU/TensorRT 环境下可验证的静态面）。"""

    def test_classifier_score_semantics_matches_source(self):
        """TrtClassifierModel 分数语义与 ClassifierModel 同口径（softmax 概率）。"""
        from xccv.engine.models.classifier import ClassifierModel
        from xccv.engine.trt_runtime import TrtClassifierModel

        m = TrtClassifierModel(["a", "b"], 64, device="cpu")
        self.assertEqual(m.score_semantics.keys(),
                         ClassifierModel("resnet18", 2, device="cpu",
                                         use_pretrained=False)
                         .score_semantics.keys())

    def test_paste_frame_masks_scale_mapping(self):
        """letterbox 口径：frame→orig 按 /scale 映射（右下 pad 无偏移）。"""
        from xccv.engine.trt_runtime import paste_frame_masks

        prob = np.full((4, 4), 0.9, np.float32)      # 28x28 的缩样
        out = paste_frame_masks([prob],
                                [(2.0, 2.0, 10.0, 10.0)],   # frame 坐标
                                (12, 12),                   # frame (H,W)
                                (24, 24),                   # orig (h0,w0)
                                scale=0.5)                  # frame=orig*0.5
        m = out[0]
        self.assertEqual(m.shape, (24, 24))
        # frame (2,2)-(10,10) → orig (4,4)-(20,20)
        self.assertTrue(m[5, 5])
        self.assertFalse(m[2, 2])
        self.assertFalse(m[22, 22], "pad 区必须为背景")

    def test_onnx_export_supports_dynamic_batch_flag(self):
        """OpenVINO 档 dynamic_batch=True 导出（TRT 档保持静态）。"""
        import inspect

        from xccv.engine.model_export import _torch_to_onnx_bytes

        sig = inspect.signature(_torch_to_onnx_bytes)
        self.assertIn("dynamic_batch", sig.parameters)
        self.assertIs(sig.parameters["dynamic_batch"].default, False)

    def test_engine_meta_carries_color_mode(self):
        """引擎元数据 color_mode 契约：两条导出 meta 均随模型携带颜色模式。

        此前恒写死 "rgb"——灰度训练的分类/R-CNN 模型加速后预处理不一致
        （推理侧按容器头 color_mode 转灰，导出侧必须如实记录）。
        """
        from xccv.engine import model_export

        # 元数据由导出函数构造——构造点契约用源码断言（TRT 环境不可建）
        src = inspect.getsource(model_export)
        self.assertEqual(src.count('"color_mode": str(getattr'), 2,
                         "classifier 与 rcnn 两条 meta 都要随模型携带 color_mode")
        self.assertNotIn('"color_mode": "rgb"', src,
                         "不得再写死 rgb（灰度模型加速导出预处理契约）")


if __name__ == '__main__':
    unittest.main()
