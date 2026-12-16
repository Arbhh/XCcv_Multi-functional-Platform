"""0.8.4 评审修复的回归测试。

评审提出的缺陷逐条以行为断言锁定（先红后绿交付）：
- 切图坐标平移在 test_trn_train_fixes.DatasetTiledTest；
- TRT 导出侧产物清理 / 评估 IoU 解耦 / .xvap 解包净化 /
  rectangle 2 点 / sip 统一出口 / det_filters 接图 /
  单元素集合解包 / 删除工具防误删 / 运行器递归 /
  服务残余安全项（docs 鉴权在 test_svc_service、上传计量与本模块）。
"""

import importlib.util
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from xccv.engine.flow.ir import ImageData, ImageList, ResultItem, ResultList
from xccv.engine.flow.node_base import ParamSpec, Port, RunContext, VisionNode
from xccv.engine.flow.registry import register_node

# == A2 TRT 导出自删 ==

class TrtExportSidecarTest(unittest.TestCase):
    """导出侧产物清理：落点=目标必须保留（自删缺陷回归）。"""

    def test_same_path_kept(self):
        from xccv.engine.model_export import _cleanup_export_sidecar

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.engine"
            p.write_bytes(b"engine")
            _cleanup_export_sidecar(p, p)
            self.assertTrue(p.is_file(), "落点与目标同路径不得删除产物")

    def test_other_path_removed(self):
        from xccv.engine.model_export import _cleanup_export_sidecar

        with tempfile.TemporaryDirectory() as td:
            side = Path(td) / "weights.engine"
            dst = Path(td) / "out.engine"
            side.write_bytes(b"raw")
            dst.write_bytes(b"container")
            _cleanup_export_sidecar(side, dst)
            self.assertFalse(side.exists(), "异路径中间产物应清理")
            self.assertTrue(dst.is_file(), "目标产物不受影响")

    def test_write_engine_rejects_empty_and_writes(self):
        from xccv.engine.model_export import _write_engine

        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "m.engine"
            with self.assertRaises(RuntimeError):
                _write_engine(b"", dst)   # 空产物落盘即报错（缺失即报错口径）
            _write_engine(b"abc", dst)
            self.assertEqual(dst.read_bytes(), b"abc")


# == A3 评估 IoU 解耦 ==

class EvalIouDecoupledTest(unittest.TestCase):
    """GT 匹配统计固定 EVAL_IOU，NMS 滑条只管推理。"""

    def test_eval_iou_constant(self):
        from xccv.testing.review_logic import EVAL_IOU

        self.assertEqual(EVAL_IOU, 0.5)

    def test_batch_thread_eval_iou_fixed(self):
        """标准批量线程：滑条喂 0.9，统计仍按常量 EVAL_IOU 匹配。"""
        import os
        from unittest.mock import patch

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication

        _app = QApplication.instance() or QApplication([])
        from xccv.engine.io_utils import imwrite_unicode
        from xccv.engine.models.base import Prediction
        from xccv.testing.testing_window import EVAL_IOU, _BatchThread

        model = type("M", (), {})()
        model.predict = lambda image, conf=0.25, iou=0.5: Prediction(
            labels=[0], scores=[0.9], boxes=[[10, 10, 40, 40]])
        captured = {}

        def _rec(results, **kwargs):
            captured.update(kwargs)
            return {}

        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "a.png"
            imwrite_unicode(str(img), np.zeros((60, 60, 3), dtype=np.uint8))
            with patch("xccv.engine.metrics.batch_match.collect_match_stats",
                       _rec):
                th = _BatchThread(model, [img], 0.25, 0.9, None, ["sq"],
                                  "detection", save_json=False)
                th.run()   # 同步执行，不经事件循环
        self.assertEqual(captured.get("iou_thr"), EVAL_IOU)
        self.assertNotEqual(captured.get("iou_thr"), 0.9)
        self.assertEqual(th.summary.get("eval_iou"), EVAL_IOU)

    def test_review_thread_eval_iou_fixed(self):
        """复盘线程：滑条喂 0.9，统计仍按常量 EVAL_IOU 匹配。"""
        import os
        from unittest.mock import patch

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication

        _app = QApplication.instance() or QApplication([])
        import xccv.testing.review_page as rp
        from xccv.engine.io_utils import imwrite_unicode
        from xccv.engine.models.base import Prediction
        from xccv.testing.review_page import EVAL_IOU, ReviewThread

        def _fake_load(path, device=None):
            fm = type("FM", (), {})()
            fm.classes = ["a"]
            fm.task = "detection"
            fm.predict = lambda image, conf=0.25, iou=0.5: Prediction()
            return fm

        captured = {}

        def _rec(results, **kwargs):
            captured.update(kwargs)
            return {}

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ds = tdp / "ds"
            ds.mkdir()
            imwrite_unicode(str(ds / "a.png"),
                            np.zeros((60, 60, 3), dtype=np.uint8))
            cache = tdp / "cache"
            cache.mkdir()
            orig = (rp._CACHE_DIR, rp._CACHE_FILE)
            rp._CACHE_DIR = cache
            rp._CACHE_FILE = cache / "复盘缓存.json"
            try:
                with patch("xccv.engine.models.load_model", _fake_load), \
                        patch("xccv.engine.metrics.batch_match"
                              ".collect_match_stats", _rec):
                    rt = ReviewThread(tdp / "m.pt", ds, tdp / "proj",
                                      0.25, 0.9)
                    rt.run()
            finally:
                rp._CACHE_DIR, rp._CACHE_FILE = orig
        self.assertEqual(captured.get("iou_thr"), EVAL_IOU)
        self.assertNotEqual(captured.get("iou_thr"), 0.9)


# == A4 .xvap 解包净化 ==

def _xvap_payload(models: dict, flow=None) -> bytes:
    flow_b = json.dumps(flow or {"nodes": []}).encode("utf-8")
    parts = [b"XVAP", struct.pack("<II", len(flow_b), len(models)), flow_b]
    for name, data in models.items():
        nb = name.encode("utf-8")
        parts.append(struct.pack("<H", len(nb)) + nb
                     + struct.pack("<I", len(data)) + data)
    return b"".join(parts)


class XvapSanitizeTest(unittest.TestCase):
    """解包层收口：成员名净化 + 成员数/总长上限（恶意包在解析层即拒）。"""

    def test_roundtrip_valid(self):
        from xccv.engine import flow_package as fp

        payload = fp.pack_xvap({"nodes": []}, {"best.pt": b"weights"})
        _flow, models = fp.unpack_xvap(payload)
        self.assertEqual(models, {"best.pt": b"weights"})

    def test_traversal_members_rejected(self):
        from xccv.engine import flow_package as fp

        for name in ("..\\evil.pt", "../evil.pt", "sub/evil.pt",
                     "C:\\evil.pt", "/abs/evil.pt", "..", "x.yaml"):
            with self.assertRaises(ValueError, msg=name):
                fp.unpack_xvap(_xvap_payload({name: b"x"}))

    def test_member_and_total_caps(self):
        from xccv.engine import flow_package as fp

        flow_b = json.dumps({"nodes": []}).encode("utf-8")
        # 成员数超限：直接构造头（n_models 远超 MAX_MEMBERS）
        raw = b"XVAP" + struct.pack("<II", len(flow_b), 10_000) + flow_b
        with self.assertRaises(ValueError):
            fp.unpack_xvap(raw)
        # 截断防护：成员区声明长度超过实际字节 → ValueError（非裸 struct.error）
        nb = b"m.pt"
        raw = (b"XVAP" + struct.pack("<II", len(flow_b), 1) + flow_b
               + struct.pack("<H", len(nb)) + nb + struct.pack("<I", 4096))
        with self.assertRaises(ValueError):
            fp.unpack_xvap(raw)

    def test_flow_json_node_paths_through_whitelist(self):
        from xccv.service import security as sec
        from xccv.service.api.routes_flow import _check_flow_model_paths

        flow = {"nodes": [{"properties": {"model_file": "D:/models/best.pt"}}]}

        class _Cfg:
            allow_any_path = True
            model_dirs: ClassVar[list] = []

        _check_flow_model_paths(flow, lambda p: sec.ensure_path_allowed(p, _Cfg()))

        class _CfgStrict:
            allow_any_path = False
            model_dirs: ClassVar[list] = []

        with self.assertRaises(sec.PathNotAllowed):
            _check_flow_model_paths(
                flow, lambda p: sec.ensure_path_allowed(p, _CfgStrict()))


# == A5 rectangle 2 点 + 写盘校验 ==

class AutoAnnotateShapesTest(unittest.TestCase):
    """预标注回退矩形写 2 角点；落盘前形状合法性校验。"""

    def test_rectangle_fallback_two_points(self):
        from xccv.annotation.auto_annotate import prediction_to_shapes
        from xccv.engine.models.base import Prediction

        pred = Prediction(labels=[0], scores=[0.9],
                          boxes=[[10.0, 10.0, 50.0, 40.0]], masks=None)
        shapes = prediction_to_shapes(pred, ["sq"])
        self.assertEqual(len(shapes), 1)
        self.assertEqual(shapes[0]["shape_type"], "rectangle")
        self.assertEqual(shapes[0]["points"], [[10.0, 10.0], [50.0, 40.0]])

    def test_validate_shapes(self):
        from xccv.annotation.auto_annotate import validate_shapes

        validate_shapes([{"label": "a", "shape_type": "rectangle",
                          "points": [[0, 0], [5, 5]]},
                         {"label": "b", "shape_type": "polygon",
                          "points": [[0, 0], [1, 1], [2, 0]]}])
        with self.assertRaises(ValueError):
            validate_shapes([{"label": "a", "shape_type": "rectangle",
                              "points": [[0, 0], [5, 0], [5, 5], [0, 5]]}])
        with self.assertRaises(ValueError):
            validate_shapes([{"label": "b", "shape_type": "polygon",
                              "points": [[0, 0], [1, 1]]}])

    def test_write_labelme_json_validates_and_roundtrip(self):
        from PIL import Image

        from xccv.annotation.auto_annotate import write_labelme_json

        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "a.png"
            Image.new("RGB", (32, 24), (255, 255, 255)).save(img)
            out = Path(td) / "a.json"
            write_labelme_json(out, img, [
                {"label": "sq", "points": [[1, 1], [9, 9]],
                 "shape_type": "rectangle", "flags": {}}])
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(len(data["shapes"]), 1)
            with self.assertRaises(ValueError):
                write_labelme_json(Path(td) / "bad.json", img, [
                    {"label": "x", "points": [[0, 0], [5, 0], [5, 5], [0, 5]],
                     "shape_type": "rectangle", "flags": {}}])
            self.assertFalse((Path(td) / "bad.json").exists())


# == A6 sip 统一出口 ==

class QtSipExportTest(unittest.TestCase):
    """统一出口：独立进程可先 import qt_sip 再用；裸 import sip 由
    tools/policy_lint.py 全仓守卫。"""

    def test_qt_sip_exports_binding(self):
        from xccv.qt_sip import sip

        self.assertTrue(hasattr(sip, "isdeleted"))


# == A7 det_filters 接 ImageData ==

class _CtxStub:
    def warn(self, message: str) -> None:
        pass


class DetFiltersImageDataTest(unittest.TestCase):
    """image 端口契约是 ImageData：三个过滤算子须取 .mat 像素。"""

    def _run(self, cls, mat, boxes, params):
        from xccv.engine.models.base import Prediction

        det = Prediction(labels=[0] * len(boxes), scores=[0.9] * len(boxes),
                         boxes=boxes, masks=None)
        node = cls()
        return node.run({"image": ImageData(mat=mat), "result": det},
                        dict(node.PARAMS) and params, _CtxStub())

    def test_side_filter_accepts_image_data(self):
        from xccv.engine.flow.ops.det_filters import FilterBboxSide

        gray = np.zeros((40, 40), np.uint8)
        out = self._run(FilterBboxSide, gray,
                        [[0, 0, 5, 5], [0, 0, 30, 30]],
                        {"short_min": 10.0, "long_min": 0.0})
        self.assertEqual(len(out["result"].boxes), 1)
        self.assertEqual(len(out["removed"].boxes), 1)
        self.assertTrue(out["image"].mat is not None)

    def test_foreground_filter_accepts_image_data(self):
        from xccv.engine.flow.ops.det_filters import FilterForeground

        gray = np.full((40, 40), 30, np.uint8)
        gray[10:30, 10:30] = 220   # 亮前景块
        out = self._run(FilterForeground, gray,
                        [[10, 10, 30, 30], [0, 0, 4, 4]],
                        {"min_ratio": 0.05, "gray_thr": 20})
        self.assertEqual(len(out["result"].boxes), 1)
        self.assertEqual(out["result"].boxes[0], [10.0, 10.0, 30.0, 30.0])

    def test_gray_diff_filter_accepts_image_data(self):
        from xccv.engine.flow.ops.det_filters import FilterGrayDiff

        gray = np.full((40, 40), 30, np.uint8)
        gray[10:30, 10:30] = 220
        out = self._run(FilterGrayDiff, gray,
                        [[10, 10, 30, 30], [0, 0, 4, 4]],
                        {"min_diff": 15.0})
        self.assertEqual(len(out["result"].boxes), 1)


# == A8 单元素集合解包 ==

@register_node
class _RgSrcList(VisionNode):
    NAME = "rg08_srclist"
    CATEGORY = "图像源"
    INPUTS = ()
    OUTPUTS = (Port("image", "image", label="图像集合"),)
    PARAMS: ClassVar[dict] = {"count": ParamSpec("count", "张数", "int", 1, range=(0, 4))}

    def run(self, inputs, params, ctx):
        n = int(params["count"])
        return {"image": ImageList(items=[ImageData(mat=np.full(
            (4, 4), i, np.uint8)) for i in range(n)])}


@register_node
class _RgSingle(VisionNode):
    NAME = "rg08_single"
    CATEGORY = "逻辑"
    INPUTS = (Port("image", "image", label="图像"),)
    OUTPUTS = (Port("result", "result", label="结果"),)

    def run(self, inputs, params, ctx):
        img = inputs["image"]
        return {"result": {"is_image_data": isinstance(img, ImageData),
                           "px": int(img.mat[0, 0]) if isinstance(img, ImageData)
                           else -1}}


class ExecutorSingletonUnwrapTest(unittest.TestCase):
    """单张=ImageData 契约：len==1 集合解包，len==0/多张走并行映射。"""

    def _run(self, count):
        from xccv.engine.flow.executor import Executor

        g = {"nodes": [{"id": 1, "type": "rg08_srclist",
                        "properties": {"count": count}},
                       {"id": 2, "type": "rg08_single", "properties": {}}],
             "links": [[1, 1, 0, 2, 0]]}
        return Executor(g).run()

    def test_single_item_unwrapped_to_image_data(self):
        res = self._run(1)
        self.assertTrue(res[2].ok)
        out = res[2].outputs["result"]
        self.assertTrue(out["is_image_data"], "单元素集合必须解包为 ImageData")
        self.assertEqual(out["px"], 0)

    def test_multi_item_maps_per_image(self):
        res = self._run(2)
        self.assertTrue(res[2].ok)
        rl = res[2].outputs["result"]
        self.assertEqual(len(rl), 2)
        self.assertTrue(all(v.value["is_image_data"] for v in rl.items))

    def test_empty_list_yields_empty_outputs(self):
        res = self._run(0)
        self.assertTrue(res[2].ok)
        self.assertEqual(res[2].outputs, {})

    def test_scalarize_result_list(self):
        from xccv.engine.flow.executor import Executor

        got = Executor._scalarize_singletons(
            {"n": ResultList(items=[ResultItem(kind="number", value=5)])})
        self.assertEqual(got["n"], 5)
        got2 = Executor._scalarize_singletons(
            {"imgs": ImageList(items=[ImageData(mat=np.zeros((2, 2), np.uint8))])})
        self.assertIsInstance(got2["imgs"], ImageData)


# == A9 删除工具防误删 ==

class LabelopsSafetyTest(unittest.TestCase):
    """plan/apply 防误删：json_path 去重、标签重匹配、总数校验、备份防覆盖。"""

    def _mk_json(self, path: Path, labels, image="a.png"):
        data = {"version": "5.8.1", "flags": {},
                "shapes": [{"label": lab, "points": [[0, 0], [5, 5]],
                            "shape_type": "rectangle", "flags": {}}
                           for lab in labels],
                "imagePath": image, "imageData": None,
                "imageHeight": 20, "imageWidth": 20}
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def _read(self, path: Path):
        return json.loads(path.read_text(encoding="utf-8"))

    def test_plan_dedup_same_json(self):
        """a.jpg/a.png 共用 a.json：shapes 预览只出一条（防索引重放）。"""
        from PIL import Image

        from xccv.engine.dataops.labelops import plan_delete, scan_pairs

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            Image.new("RGB", (20, 20)).save(root / "a.jpg")
            Image.new("RGB", (20, 20)).save(root / "a.png")
            self._mk_json(root / "a.json", ["NG", "NG", "OK"])
            pairs = scan_pairs(root)
            plan = plan_delete(pairs, labels=["NG"], mode="shapes")
            self.assertEqual(len(plan), 1, "同一 json 只出一条预览")
            self.assertEqual(plan[0].shapes_total, 3)
            self.assertEqual(len(plan[0].matches), 2)

    def test_apply_rematches_by_label_and_validates_total(self):
        from PIL import Image

        from xccv.engine.dataops.labelops import apply_delete, plan_delete, scan_pairs

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            Image.new("RGB", (20, 20)).save(root / "a.jpg")
            self._mk_json(root / "a.json", ["NG", "NG", "OK"])
            plan = plan_delete(scan_pairs(root), labels=["NG"], mode="shapes")
            bak = Path(td) / "bak"
            out = apply_delete(plan, backup_dir=bak)
            self.assertEqual(out["shapes"], 2)
            self.assertEqual([s["label"] for s in
                              self._read(root / "a.json")["shapes"]], ["OK"])
            self.assertTrue((bak / "a.json").is_file())
            # 执行期文件被改写（总数不符）→ 跳过且不改盘
            self._mk_json(root / "a.json", ["NG", "NG", "OK", "OK2"])
            plan2 = plan_delete(scan_pairs(root), labels=["NG"], mode="shapes")
            plan2[0].shapes_total = 3   # 模拟规划后文件被外部追加
            out2 = apply_delete(plan2, backup_dir=bak)
            self.assertEqual(out2["skipped"], 1)
            self.assertEqual(len(self._read(root / "a.json")["shapes"]), 4)

    def test_images_mode_and_backup_collision_safe(self):
        from PIL import Image

        from xccv.engine.dataops.labelops import apply_delete, plan_delete, scan_pairs

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "s1").mkdir()
            (root / "s2").mkdir()
            for sub in ("s1", "s2"):
                Image.new("RGB", (20, 20)).save(root / sub / "x.jpg")
                self._mk_json(root / sub / "x.json", ["NG"], image="x.jpg")
            plan = plan_delete(scan_pairs(root), labels=["NG"], mode="images")
            self.assertEqual(len(plan), 2)
            bak = Path(td) / "bak"
            out = apply_delete(plan, backup_dir=bak)
            self.assertEqual(out["images"], 2)
            self.assertEqual(out["jsons"], 2)
            # 备份镜像相对结构：s1/s2 子目录同名文件各归各目录
            # （V0.8.4 的扁平 + _N 序号防覆盖契约由结构化取代——同名不再
            # 相撞，归属一目了然；common root=td → 备份内为 s1/、s2/）
            names = sorted(p.name for p in bak.iterdir())
            self.assertEqual(names, ["s1", "s2"],
                             "备份保留相对结构（子目录同名互不混淆）")
            self.assertTrue((bak / "s1" / "x.jpg").is_file())
            self.assertTrue((bak / "s1" / "x.json").is_file())
            self.assertTrue((bak / "s2" / "x.jpg").is_file())
            self.assertTrue((bak / "s2" / "x.json").is_file())

    def test_multi_ext_images_mode_deletes_all(self):
        """a.jpg+a.png+a.json 整图模式：两张图与 json 全删，无错位。"""
        from PIL import Image

        from xccv.engine.dataops.labelops import apply_delete, plan_delete, scan_pairs

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            Image.new("RGB", (20, 20)).save(root / "a.jpg")
            Image.new("RGB", (20, 20)).save(root / "a.png")
            self._mk_json(root / "a.json", ["NG"])
            plan = plan_delete(scan_pairs(root), labels=["NG"], mode="images")
            out = apply_delete(plan, backup_dir=None)
            self.assertEqual(out["images"], 2)
            self.assertEqual(out["jsons"], 1)
            self.assertFalse((root / "a.json").exists())


# == A10 运行器递归 ==

class RunnerRecursionTest(unittest.TestCase):
    """run_tests 递归发现：tests/modules 行为锁进运行器。"""

    def test_modules_discovered(self):
        spec = importlib.util.spec_from_file_location(
            "run_tests_v084", ROOT / "tools" / "run_tests.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mods = mod.discover_modules()
        self.assertIn("tests.modules.test_mod_engine_models", mods)
        self.assertIn("tests.test_flow_core", mods)
        # 发现清单与磁盘测试文件一一对应：模块合并/新增不必改本断言
        files = {p.relative_to(ROOT).with_suffix("").as_posix().replace("/", ".")
                 for p in (ROOT / "tests").rglob("test_*.py")}
        self.assertEqual(set(mods), files)
        self.assertGreaterEqual(len(mods), 38)


# == A11 残余安全项（docs 鉴权在 test_svc_service；本模块覆盖计量/原子写等） ==

class UploadMeterTest(unittest.TestCase):
    """无 Content-Length 的流式上传同样受 max_upload_mb 约束。"""

    def test_over_limit_raises_413(self):
        import io

        from fastapi import HTTPException

        from xccv.service.api.routes_infer import read_upload_limited

        buf = io.BytesIO(b"x" * (3 * 1024 * 1024))
        with self.assertRaises(HTTPException) as cm:
            read_upload_limited(buf, 2.0, "image")
        self.assertEqual(cm.exception.status_code, 413)

    def test_within_limit_passes(self):
        import io

        from xccv.service.api.routes_infer import read_upload_limited

        data = b"abc" * 100
        self.assertEqual(read_upload_limited(io.BytesIO(data), 1.0), data)


class ConfigAtomicWriteTest(unittest.TestCase):
    """config.json 原子写：落盘无半截 JSON、无临时文件残留。"""

    def test_save_and_reload(self):
        from xccv.service import config as svc_config
        from xccv.service.config import ServiceConfig

        old_dir, old_path = svc_config.SERVICE_DATA_DIR, svc_config.CONFIG_PATH
        with tempfile.TemporaryDirectory() as td:
            svc_config.SERVICE_DATA_DIR = Path(td)
            svc_config.CONFIG_PATH = Path(td) / "config.json"
            try:
                svc_config.save_config(ServiceConfig(api_key="k" * 32))
                data = json.loads(svc_config.CONFIG_PATH.read_text(
                    encoding="utf-8"))
                self.assertEqual(data["api_key"], "k" * 32)
                self.assertEqual(list(Path(td).glob("*.tmp")), [], "无临时残留")
            finally:
                svc_config.SERVICE_DATA_DIR, svc_config.CONFIG_PATH = old_dir, old_path


class FlowSessionCacheCapTest(unittest.TestCase):
    """会话计算缓存容量上限：超出按写入序淘汰（共享键 _shared 不受影响）。"""

    def test_cache_fifo_eviction(self):
        ctx = RunContext()
        cap = ctx.CACHE_MAX
        for i in range(cap + 10):
            ctx.cache_set(("k", i), i)
        self.assertEqual(len(ctx._cache), cap)
        self.assertNotIn(("k", 0), ctx._cache)
        self.assertIn(("k", cap + 9), ctx._cache)
        ctx.set("shared", 1)
        self.assertEqual(ctx.get("shared"), 1)

    def test_defectgen_upload_name_sanitized(self):
        from xccv.defectgen.backend import app as dg_app

        self.assertEqual(dg_app._sanitize_upload_name("../../evil.png"), "evil.png")
        self.assertEqual(dg_app._sanitize_upload_name("a\\b\\c.png"), "c.png")
        self.assertEqual(dg_app._sanitize_upload_name(".."), "bg.png")
        self.assertEqual(dg_app._sanitize_upload_name(""), "bg.png")


class EntryThreadImportTest(unittest.TestCase):
    """install_excepthook 曾引用 threading.excepthook 而模块未导入
    threading——全新进程首个调用者即 NameError，主界面启动崩溃。
    以子进程全新解释器锁定入口自带导入（同类导入顺序地雷）。"""

    def test_install_excepthook_fresh_namespace(self):
        import subprocess

        r = subprocess.run(
            [sys.executable, "-c",
             ("from xccv.gui_utils import install_excepthook; "
             "install_excepthook('regress'); print('HOOK-OK')")],
            capture_output=True, text=True, cwd=str(ROOT), timeout=60, check=False)
        self.assertEqual(r.returncode, 0, r.stderr[-400:])
        self.assertIn("HOOK-OK", r.stdout)


if __name__ == "__main__":
    unittest.main()
