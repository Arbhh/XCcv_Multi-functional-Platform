"""流程算子测试：3 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_flow_ops_data
- test_flow_ops_pixel
- test_flow_ops_vision
"""

# == 来源模块：test_flow_ops_data ==
"""平台测试：3 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_v06_flow_ops_p3
- test_v06_flow_regions
- test_v06_flow_unify
"""


# == 来源模块：test_v06_flow_ops_p3 ==
"""检出过滤回归：removed 端口 / 裁图族 / relabel_map / 输出与逻辑算子。

纪律：中文路径一律 io_utils；判空不用真值；检出输入同时覆盖
list 与 ndarray 两种 boxes 形态。
"""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

import numpy as np

from xccv.engine.flow import ops
from xccv.engine.flow.executor import Executor, FlowError
from xccv.engine.flow.ir import ImageData, MeasureResult, NumberVal
from xccv.engine.flow.node_base import RunContext
from xccv.engine.models.base import Prediction

ops.load_all()
import xccv.engine.flow.legacy_adapter as la
from xccv.engine.flow.ops import ai_bridge as ab
from xccv.engine.flow.ops import crop as cr
from xccv.engine.flow.ops import logic as lg
from xccv.engine.flow.ops import output as out


def _img(h=100, w=200, ch=3):
    rng = np.random.default_rng(7)
    shape = (h, w, ch) if ch else (h, w)
    return ImageData(mat=rng.integers(0, 255, size=shape, dtype=np.uint8))


def _pred(as_array=False, masks=False):
    boxes = [[10, 10, 30, 30], [50, 20, 110, 80], [150, 60, 190, 95]]
    labels, scores = [0, 1, 0], [0.9, 0.4, 0.7]
    m = None
    if masks:
        m = []
        for x1, y1, x2, y2 in boxes:
            mk = np.zeros((100, 200), bool)
            mk[y1:y2, x1:x2] = True
            m.append(mk)
    if as_array:
        return Prediction(labels=np.array(labels), scores=np.array(scores),
                          boxes=np.array(boxes, dtype=float), masks=m)
    return Prediction(labels=labels, scores=scores, boxes=boxes, masks=m)


# ---------------------------------------------------------------- removed 端口过滤
class RemovedPortTest(unittest.TestCase):
    def test_apply_flow_kept_plus_removed(self):
        from xccv.engine.detection_flow import apply_flow

        flow = {"nodes": [{"op": "confidence", "params": {"min": 0.5}}]}
        kept, info = apply_flow(_pred(masks=True), (200, 100), flow)
        rem = info["removed_prediction"]
        self.assertEqual(len(kept.boxes) + len(rem.boxes), 3)
        self.assertEqual(info["removed"], len(rem.boxes))
        self.assertEqual(rem.scores, [0.4])
        self.assertEqual(rem.boxes, [[50.0, 20.0, 110.0, 80.0]])
        self.assertEqual(len(rem.masks), 1)                  # 掩码随检出分配
        self.assertTrue(rem.masks[0][50, 80])

    def test_filter_nodes_declare_removed_last(self):
        for cls in (la.FilterConfidence, la.FilterClass, la.FilterBboxSize,
                    la.FilterBboxArea, la.FilterMaskArea, la.FilterCountCheck,
                    la.FilterRegionBlock, la.FilterRegionKeep):
            names = [p.name for p in cls.OUTPUTS]
            # 图像打头（定稿），removed 收尾
            self.assertEqual(names[0], "image", cls.NAME)
            self.assertIn("result", names, cls.NAME)
            self.assertEqual(names[-1], "removed", cls.NAME)
        self.assertEqual([p.name for p in la.FilterCountCheck.OUTPUTS],
                         ["image", "result", "count", "removed"])

    def test_graph_consumes_removed_port(self):
        """removed（槽 1）接下游计数：kept 与 removed 分配、计数一致。"""
        graph = {"nodes": [
            {"id": 1, "type": "detection_source", "properties": {}},
            {"id": 2, "type": "filter_confidence", "properties": {"min": 0.5}},
            {"id": 3, "type": "filter_count_check", "properties": {"min": 0, "max": 0}},
            {"id": 4, "type": "filter_count_check", "properties": {"min": 0, "max": 0}}],
            "links": [[1, 1, 0, 2, 1], [2, 2, 1, 3, 1], [3, 2, 2, 4, 1]]}
        ctx = RunContext()
        ctx.set("inject_detection", _pred())
        res = Executor(graph, ctx).run()
        self.assertTrue(all(r.ok for r in res.values()), {k: r.error for k, r in res.items()})
        self.assertEqual(len(res[3].outputs["result"].boxes), 2)
        self.assertEqual(len(res[4].outputs["result"].boxes), 1)

    def test_old_graph_slot0_only_unchanged(self):
        """旧快照（只连 detection 槽 0）经迁移层后与旧链逐位一致。"""
        from xccv.engine.detection_flow import apply_flow
        from xccv.engine.flow.port_migrate import migrate_ports

        graph = {"nodes": [
            {"id": 1, "type": "detection_source", "properties": {}},
            {"id": 2, "type": "filter_confidence", "properties": {"min": 0.5}}],
            "links": [[1, 1, 0, 2, 0]]}
        ctx = RunContext()
        ctx.set("inject_detection", _pred())
        got = Executor(migrate_ports(graph), ctx).run()[2].outputs["result"]
        ref, _ = apply_flow(_pred(), (200, 100),
                            {"nodes": [{"op": "confidence", "params": {"min": 0.5}}]})
        self.assertEqual(got.boxes, ref.boxes)
        self.assertEqual(got.scores, ref.scores)


# ---------------------------------------------------------------- 裁图族
class CropByDetectionTest(unittest.TestCase):
    P: ClassVar[dict] = {"select": "largest", "index": 0, "margin_pct": 0.0, "square": False,
         "min_side": 0, "save_dir": "", "name_prefix": "crop"}

    def _run(self, det, ctx=None, img=None, **kw):
        params = dict(self.P, **kw)
        return cr.CropByDetection().run({"image": img or _img(), "result": det},
                                        params, ctx or RunContext())["image"]

    def test_largest_first_index(self):
        for as_array in (False, True):
            out_l = self._run(_pred(as_array))
            self.assertEqual(out_l.mat.shape[:2], (60, 60))      # 框 2 面积最大
            self.assertEqual(out_l.meta["roi_rect"], [50, 20, 110, 80])
            out_f = self._run(_pred(as_array), select="first")
            self.assertEqual(out_f.meta["roi_rect"], [10, 10, 30, 30])
            out_i = self._run(_pred(as_array), select="index", index=2)
            self.assertEqual(out_i.meta["roi_rect"], [150, 60, 190, 95])
            self.assertEqual(len(out_i.meta["crops"]), 3)

    def test_margin_square_min_side_and_clamp(self):
        o = self._run(_pred(), select="first", margin_pct=50.0)   # 20→40 宽
        self.assertEqual(o.meta["roi_rect"], [0, 0, 40, 40])
        sq = self._run(_pred(), select="index", index=2, square=True)  # 40×35→40×40
        x1, y1, x2, y2 = sq.meta["roi_rect"]
        self.assertEqual((x2 - x1, y2 - y1), (40, 40))             # 整数尺寸，不多一行
        self.assertEqual(sq.mat.shape[:2], (40, 40))
        ms = self._run(_pred(), select="first", min_side=50)
        self.assertEqual(ms.meta["roi_rect"], [0, 0, 50, 50])     # 贴边平移回图内，尺寸保持

    def test_border_shift_keeps_size(self):
        det = Prediction(labels=[0], scores=[0.9], boxes=[[180, 80, 200, 100]])
        o = self._run(det, min_side=40)
        self.assertEqual(o.meta["roi_rect"], [160, 60, 200, 100])
        tiny = ImageData(mat=np.zeros((30, 30, 3), np.uint8))   # 图比要求小：才截短
        o2 = self._run(Prediction(labels=[0], scores=[0.9], boxes=[[5, 5, 10, 10]]),
                       img=tiny, min_side=64)
        self.assertEqual(o2.meta["roi_rect"], [0, 0, 30, 30])

    def test_empty_and_out_of_range_warn(self):
        ctx = RunContext()
        empty = self._run(Prediction(labels=[], scores=[], boxes=[]), ctx=ctx)
        self.assertTrue(empty.meta["empty"])
        self.assertEqual(empty.mat.shape[:2], (1, 1))
        self.assertTrue(any("没有检出" in w for w in ctx.warnings))
        ctx2 = RunContext()
        oor = self._run(_pred(), ctx=ctx2, select="index", index=9)
        self.assertTrue(oor.meta["empty"])
        self.assertTrue(any("越界" in w for w in ctx2.warnings))

    def test_save_all_crops_chinese_dir(self):
        from xccv.engine.io_utils import imread_unicode

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "裁图输出"
            ctx = RunContext()
            ctx.set("source_name", "样本图.png")
            o = self._run(_pred(), ctx=ctx, save_dir=str(d), name_prefix="缺陷")
            files = sorted(p.name for p in d.iterdir())
            self.assertEqual(files, ["缺陷_样本图_00.png", "缺陷_样本图_01.png",
                                     "缺陷_样本图_02.png"])
            self.assertEqual(imread_unicode(d / files[1]).shape[:2], (60, 60))
            self.assertTrue(all(c["file"] for c in o.meta["crops"]))

    def test_grayscale_input(self):
        o = self._run(_pred(), img=_img(ch=None))
        self.assertEqual(o.mat.ndim, 2)


class GridTileTest(unittest.TestCase):
    P: ClassVar[dict] = {"rows": 2, "cols": 3, "overlap_px": 0, "index": 0, "save_dir": "",
         "name_prefix": "tile"}

    def _run(self, ctx=None, **kw):
        return cr.GridTile().run({"image": _img()}, dict(self.P, **kw),
                                 ctx or RunContext())["image"]

    def test_tiles_cover_image(self):
        o = self._run()
        rects = [t["rect"] for t in o.meta["tiles"]]
        self.assertEqual(len(rects), 6)
        cover = np.zeros((100, 200), int)
        for x1, y1, x2, y2 in rects:
            cover[y1:y2, x1:x2] += 1
        self.assertTrue((cover == 1).all())                       # 无重叠时恰好覆盖一次

    def test_overlap_and_index(self):
        o = self._run(overlap_px=5, index=4)                      # 第 2 行第 2 列
        x1, y1, x2, y2 = o.meta["roi_rect"]
        self.assertEqual((x1, y1), (62, 45))
        self.assertEqual(o.mat.shape[:2], (y2 - y1, x2 - x1))

    def test_out_of_range(self):
        ctx = RunContext()
        o = self._run(ctx=ctx, index=6)
        self.assertTrue(o.meta["empty"])
        self.assertTrue(any("越界" in w for w in ctx.warnings))

    def test_save_tiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "分块"
            self._run(save_dir=str(d))
            self.assertEqual(len(list(d.iterdir())), 6)

    def test_port_miswire_message(self):
        """端口错接（检出→图像）：执行器给出类型不匹配的中文报错。"""
        graph = {"nodes": [{"id": 1, "type": "detection_source", "properties": {}},
                           {"id": 2, "type": "grid_tile", "properties": {}}],
                 "links": [[1, 1, 0, 2, 0]]}
        with self.assertRaises(FlowError) as cm:
            Executor(graph, RunContext()).validate()
        self.assertIn("端口类型不匹配", str(cm.exception))


# ---------------------------------------------------------------- relabel_map
class RelabelMapTest(unittest.TestCase):
    CLASSES: ClassVar[list] = ["scratch", "dirt"]

    def _ctx(self):
        ctx = RunContext()
        ctx.set("model_classes", list(self.CLASSES))
        return ctx

    def _run(self, ctx, mapping, action="keep", det=None):
        return ab.RelabelMap().run({"result": det or _pred()},
                                   {"mapping": mapping, "default_action": action}, ctx)

    def test_rename_by_name_and_id_keep(self):
        ctx = self._ctx()
        d = self._run(ctx, "scratch:划痕,1:脏污")["result"]
        names = ctx.get("model_classes")
        self.assertEqual(names[:2], self.CLASSES)                 # 原序号名字不变
        self.assertEqual([names[i] for i in d.labels], ["划痕", "脏污", "划痕"])
        self.assertEqual(d.extra["original_label"], ["scratch", "dirt", "scratch"])

    def test_drop_unmapped(self):
        ctx = self._ctx()
        d = self._run(ctx, "dirt:脏污", action="drop", det=_pred(as_array=True, masks=True))["result"]
        self.assertEqual(len(d.boxes), 1)
        self.assertEqual(len(d.masks), 1)
        self.assertEqual(ctx.get("model_classes")[d.labels[0]], "脏污")
        self.assertTrue(any("删除" in w for w in ctx.warnings))

    def test_result_json_shows_new_labels(self):
        ctx = self._ctx()
        d = self._run(ctx, "scratch:划痕")["result"]
        with tempfile.TemporaryDirectory() as tmp:
            ctx.set("source_name", "a.png")
            out.ResultOutput().run({"result": d}, {"out_dir": tmp}, ctx)
            data = json.loads((Path(tmp) / "a.json").read_text(encoding="utf-8"))
        labels = [r["label"] for r in data["detections"]]
        self.assertEqual(labels, ["划痕", "dirt", "划痕"])

    def test_validate_bad_mapping(self):
        node = ab.RelabelMap()
        self.assertTrue(node.validate({"mapping": "scratch", "default_action": "keep"}))
        self.assertTrue(node.validate({"mapping": "a:", "default_action": "keep"}))
        self.assertEqual(node.validate({"mapping": "a：b，c:d", "default_action": "keep"}), [])


# ---------------------------------------------------------------- 输出与逻辑算子
class ImageSinkTest(unittest.TestCase):
    P: ClassVar[dict] = {"out_dir": "", "what": "image", "fmt": "png", "quality": 95, "name_suffix": ""}

    def test_save_png_chinese_dir_and_overlay_jpg(self):
        from xccv.engine.io_utils import imread_unicode

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "保存图像"
            ctx = RunContext()
            ctx.set("source_name", "原图.bmp")
            r = out.ImageSink().run({"image": _img()}, dict(self.P, out_dir=str(d)), ctx)
            self.assertEqual(r, {})   # 输出节点无输出端口
            self.assertEqual(imread_unicode(d / "原图.png").shape, (100, 200, 3))
            out.ImageSink().run({"image": _img(), "result": _pred()},
                                     dict(self.P, out_dir=str(d), what="overlay", fmt="jpg",
                                          quality=80, name_suffix="_叠加"), ctx)
            self.assertTrue((d / "原图_叠加.jpg").is_file())

    def test_default_dir_under_flow_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = RunContext()
            ctx.set("flow_dir", tmp)
            ctx.set("source_name", "x.png")
            out.ImageSink().run({"image": _img()}, dict(self.P), ctx)
            self.assertTrue((Path(tmp) / "流程结果" / "图像" / "x.png").is_file())

    def test_empty_image_skipped(self):
        ctx = RunContext()
        img = ImageData(mat=np.zeros((1, 1, 3), np.uint8), meta={"empty": True})
        r = out.ImageSink().run({"image": img}, dict(self.P), ctx)
        self.assertEqual(r, {})
        self.assertTrue(ctx.warnings)


class CsvSinkTest(unittest.TestCase):
    def _run(self, path, ctx, columns="source,label,score,x1", append=True, **inputs):
        return out.CsvSink().run(inputs, {"out_path": str(path), "columns": columns,
                                          "append": append}, ctx)

    def _read(self, path):
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.reader(f))

    def test_rows_append_and_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "结果表.csv"
            ctx = RunContext()
            ctx.set("model_classes", ["划痕", "脏污"])
            ctx.set("source_name", "图1.png")
            self._run(path, ctx, result=_pred(as_array=True))
            self._run(path, ctx, result=_pred())
            rows = self._read(path)
            self.assertEqual(rows[0], ["source", "label", "score", "x1"])
            self.assertEqual(len(rows), 7)                        # 表头 + 3 + 3
            self.assertEqual(rows[1][:2], ["图1.png", "划痕"])
            self.assertTrue(path.read_bytes().startswith(bytes([0xEF, 0xBB, 0xBF])))  # BOM

    def test_header_self_heal_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.csv"
            ctx = RunContext()
            self._run(path, ctx, result=_pred())
            self._run(path, ctx, columns="source,label,value", result=_pred())
            baks = [p for p in Path(tmp).iterdir() if ".bak_" in p.name]
            self.assertEqual(len(baks), 1)                        # 旧文件备份不丢
            self.assertEqual(self._read(path)[0], ["source", "label", "value"])
            self.assertTrue(any("表头" in w for w in ctx.warnings))

    def test_measure_only_row_and_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.csv"
            ctx = RunContext()
            m = MeasureResult(value=3.5, unit="mm", passed=True)
            self._run(path, ctx, columns="value,unit,passed", append=False, result=m)
            self._run(path, ctx, columns="value,unit,passed", append=False,
                      number=NumberVal(value=7.0, unit="px"))
            rows = self._read(path)
            self.assertEqual(rows, [["value", "unit", "passed"], ["7.0", "px", ""]])

    def test_validate_unknown_columns(self):
        node = out.CsvSink()
        errs = node.validate({"out_path": "", "columns": "source,foo", "append": True})
        self.assertTrue(any("未知列" in e for e in errs))

    def test_nothing_to_write_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = RunContext()
            r = self._run(Path(tmp) / "n.csv", ctx)
            self.assertEqual(r, {})
            self.assertTrue(ctx.warnings)


class BoolOpTest(unittest.TestCase):
    def _r(self, op, a, b=None, with_b=True):
        inputs = {"a": a}
        if with_b:
            inputs["b"] = b
        return lg.BoolOp().run(inputs, {"op": op}, RunContext())["result"]

    def test_truth_table(self):
        for a in (False, True):
            for b in (False, True):
                self.assertEqual(self._r("and", a, b), a and b)
                self.assertEqual(self._r("or", a, b), a or b)
                self.assertEqual(self._r("nor", a, b), not (a or b))
            self.assertEqual(self._r("not", a, with_b=False), not a)

    def test_missing_b_raises(self):
        with self.assertRaises(ValueError):
            self._r("and", True, with_b=False)


class RegistryCountP3Test(unittest.TestCase):
    def test_p3_ops_registered(self):
        from xccv.engine.flow.registry import list_nodes

        names = {n["name"] for n in list_nodes()}
        for n in ("crop_by_detection", "grid_tile", "relabel_map", "image_sink",
                  "csv_sink", "bool_op"):
            self.assertIn(n, names)

# == 来源模块：test_v06_flow_regions ==
"""检出过滤区域解析器（矩形 / 圆 / 多边形，旧串零改动兼容）。

- 旧串回归：随机矩形（归一化/像素/坐标颠倒/中文逗号/坏条目混杂）与
  旧实现逐点判定一致；
- 新形状：circle（归一化半径按短边、像素）与 polygon 命中/未命中/边界；
- 混合区域串、apply_flow 的屏蔽/保留区域端到端；
- 打包严格校验：旧文案逐字不变 + 新形状错误文案；
- 过滤节点 validate（流程图打包口径）接受新形状。
"""

import random
import unittest

from xccv.engine.flow import regions as rg


def _legacy_parse(value, w, h):
    """旧版 detection_flow._parse_regions 原样（参考实现）。"""
    out = []
    if isinstance(value, str):
        entries = [s for s in value.split(";") if s.strip()]
    elif isinstance(value, (list, tuple)):
        entries = list(value)
    else:
        return out
    for e in entries:
        try:
            if isinstance(e, str):
                nums = [float(v) for v in e.replace("，", ",").split(",") if v.strip()]
            elif isinstance(e, (list, tuple)):
                nums = [float(v) for v in e]
            else:
                continue
            if len(nums) != 4:
                continue
            x1, y1, x2, y2 = nums
            if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.0 + 1e-9:
                x1, x2 = x1 / w, x2 / w
                y1, y2 = y1 / h, y2 / h
            if x1 > x2:
                x1, x2 = x2, x1
            if y1 > y2:
                y1, y2 = y2, y1
            out.append([x1, y1, x2, y2])
        except (TypeError, ValueError):
            continue
    return out


def _legacy_in_any(cx, cy, regions, w, h):
    for x1, y1, x2, y2 in _legacy_parse(regions, w, h):
        if x1 * w <= cx <= x2 * w and y1 * h <= cy <= y2 * h:
            return True
    return False


class LegacyRectCompatTest(unittest.TestCase):
    def test_random_legacy_strings_match_old_impl(self):
        rnd = random.Random(20261102)
        w, h = 640, 480
        for _ in range(300):
            parts = []
            for _k in range(rnd.randint(1, 3)):
                if rnd.random() < 0.5:  # 归一化
                    vals = [round(rnd.random(), 3) for _ in range(4)]
                else:  # 像素（含颠倒坐标）
                    vals = [rnd.randint(0, w), rnd.randint(0, h),
                            rnd.randint(0, w), rnd.randint(0, h)]
                sep = "，" if rnd.random() < 0.2 else ","
                parts.append(sep.join(str(v) for v in vals))
            if rnd.random() < 0.2:
                parts.append("a,b,c,d")      # 坏条目：两边都应跳过
            if rnd.random() < 0.2:
                parts.append("1,2,3")        # 坏条目
            value = ";".join(parts)
            for _p in range(10):
                cx, cy = rnd.uniform(0, w), rnd.uniform(0, h)
                self.assertEqual(rg.any_contains(value, cx, cy, w, h),
                                 _legacy_in_any(cx, cy, value, w, h), value)

    def test_list_form_and_boundaries_match(self):
        w, h = 100, 50
        value = [[0.1, 0.2, 0.5, 0.6], [80, 10, 60, 40]]   # 第二条像素+颠倒
        for cx, cy in [(10, 10), (50, 30), (60, 10), (80, 40), (70, 25), (0, 0), (99, 49)]:
            self.assertEqual(rg.any_contains(value, cx, cy, w, h),
                             _legacy_in_any(cx, cy, value, w, h), (cx, cy))

    def test_rect_prefix_equals_bare(self):
        w, h = 200, 100
        for cx, cy in [(20, 20), (100, 50), (150, 90)]:
            self.assertEqual(rg.any_contains("rect:0.1,0.1,0.6,0.6", cx, cy, w, h),
                             rg.any_contains("0.1,0.1,0.6,0.6", cx, cy, w, h))


class NewShapesTest(unittest.TestCase):
    def test_circle_normalized_radius_by_short_side(self):
        w, h = 200, 100       # 短边 100 → r=0.2 即 20px
        region = "circle:0.5,0.5,0.2"
        self.assertTrue(rg.any_contains(region, 100, 50, w, h))      # 圆心
        self.assertTrue(rg.any_contains(region, 120, 50, w, h))      # 边界（距 20）
        self.assertFalse(rg.any_contains(region, 121, 50, w, h))     # 刚出界
        self.assertFalse(rg.any_contains(region, 100, 75, w, h))

    def test_circle_pixel(self):
        region = "circle:300,200,50"
        self.assertTrue(rg.any_contains(region, 330, 230, 640, 480))  # 距 42.4
        self.assertFalse(rg.any_contains(region, 340, 240, 640, 480))  # 距 56.6

    def test_polygon_triangle_hit_miss_boundary(self):
        region = "polygon:10,10,110,10,10,110"  # 直角三角形（像素）
        w, h = 200, 200
        self.assertTrue(rg.any_contains(region, 30, 30, w, h))
        self.assertTrue(rg.any_contains(region, 60, 10, w, h))       # 边上
        self.assertFalse(rg.any_contains(region, 90, 90, w, h))      # 斜边外侧
        self.assertFalse(rg.any_contains(region, 5, 5, w, h))

    def test_polygon_normalized(self):
        region = "polygon:0,0,1,0,1,0.5"
        self.assertTrue(rg.any_contains(region, 90, 10, 100, 100))
        self.assertFalse(rg.any_contains(region, 10, 90, 100, 100))

    def test_mixed_entries_union(self):
        value = "0,0,0.1,0.1;circle:0.9,0.9,0.05;polygon:40,40,60,40,50,60"
        w, h = 100, 100
        self.assertTrue(rg.any_contains(value, 5, 5, w, h))
        self.assertTrue(rg.any_contains(value, 90, 90, w, h))
        self.assertTrue(rg.any_contains(value, 50, 45, w, h))
        self.assertFalse(rg.any_contains(value, 30, 70, w, h))

    def test_bad_new_shape_entries_skipped_at_runtime(self):
        value = "circle:1,2;polygon:1,1,2,2;ellipse:1,2,3;0,0,0.5,0.5"
        self.assertEqual(len(rg.parse_regions(value)), 1)
        self.assertTrue(rg.any_contains(value, 10, 10, 100, 100))


class ApplyFlowRegionShapesTest(unittest.TestCase):
    def _pred(self):
        from xccv.engine.models.base import Prediction

        # 三个检出：中心 (20,20)、(100,50)、(180,80)
        return Prediction(labels=[0, 0, 0], scores=[0.9, 0.8, 0.7],
                          boxes=[[10, 10, 30, 30], [90, 40, 110, 60], [170, 70, 190, 90]])

    def test_region_block_circle(self):
        from xccv.engine.detection_flow import apply_flow

        flow = {"nodes": [{"op": "region_block", "params": {"regions": "circle:100,50,15"}}]}
        out, info = apply_flow(self._pred(), (200, 100), flow)
        self.assertEqual(len(out.boxes), 2)
        self.assertEqual(info["removed"], 1)

    def test_region_keep_polygon(self):
        from xccv.engine.detection_flow import apply_flow

        flow = {"nodes": [{"op": "region_keep",
                           "params": {"regions": "polygon:0,0,120,0,120,100,0,100"}}]}
        out, _info = apply_flow(self._pred(), (200, 100), flow)
        self.assertEqual(len(out.boxes), 2)   # 第三个中心 x=180 在多边形外

    def test_legacy_rect_chain_unchanged(self):
        from xccv.engine.detection_flow import apply_flow

        flow = {"nodes": [{"op": "region_block", "params": {"regions": "0,0,0.25,0.5"}}]}
        out, _info = apply_flow(self._pred(), (200, 100), flow)
        self.assertEqual([b[0] for b in out.boxes], [90.0, 170.0])


class PackValidationTest(unittest.TestCase):
    def test_legacy_messages_verbatim(self):
        from xccv.engine.detection_flow import region_param_problems

        self.assertEqual(region_param_problems("1,2,3"),
                         ["第 1 条区域不是 4 个数字（应为 x1,y1,x2,y2）"])
        self.assertEqual(region_param_problems("5,5,5,5"), ["第 1 条区域宽或高为零/为负"])
        self.assertEqual(region_param_problems("a,b,c,d"), ["第 1 条区域不是有效的数字"])
        self.assertEqual(region_param_problems(12, "节点X："), ["节点X：区域参数类型无效"])
        self.assertEqual(region_param_problems(None), [])
        self.assertEqual(region_param_problems(0), [])

    def test_new_shape_problems(self):
        probs = rg.region_problems(
            "circle:1,2;circle:0.5,0.5,0;polygon:0,0,1,1;polygon:0,0,1,1,2,2;ellipse:1,2,3")
        self.assertEqual(len(probs), 5)
        self.assertIn("圆应为 3 个数字", probs[0])
        self.assertIn("半径", probs[1])
        self.assertIn("至少 3 个顶点", probs[2])
        self.assertIn("面积为零", probs[3])
        self.assertIn("未知区域形状", probs[4])

    def test_valid_new_shapes_pass(self):
        self.assertEqual(rg.region_problems(
            "rect:0.1,0.1,0.5,0.5;circle:0.5,0.5,0.2;polygon:0,0,10,0,5,8"), [])

    def test_filter_node_validate_accepts_new_shapes(self):
        from xccv.engine.flow.legacy_adapter import FilterRegionBlock

        node = FilterRegionBlock()
        self.assertEqual(node.validate({"regions": "circle:0.5,0.5,0.1"}), [])
        self.assertTrue(node.validate({"regions": "circle:0.5,0.5"}))


class RegionGeometryTest(unittest.TestCase):
    def test_to_pixels_shapes(self):
        r = rg.parse_regions("circle:0.5,0.5,0.25")[0]
        self.assertEqual(r.to_pixels(400, 200), (200.0, 100.0, 50.0))
        poly = rg.parse_regions("polygon:0,0,0.5,0,0.5,0.5")[0].to_pixels(100, 100)
        np.testing.assert_allclose(poly, [[0, 0], [50, 0], [50, 50]])

# == 来源模块：test_v06_flow_unify ==
"""回归：流程图端口彻底统一。

- image_list 端口类型取消：PORT_TYPES 只余 image/result/number，全库节点
  无 image_list 端口（多张集合走 image 端口数据载体 ImageList）；
- 并行输入自动映射（executor._map_over）：多张集合过任意非 HANDLES_LIST
  节点逐张执行；标量输入广播；输出重组 ImageList/ResultList；
  图像项 meta 继承输入项（roi_rect 沿链传递）；结果集合解包 ResultItem.value；
  张数不一致报人话错误；
- 主结果端口标签统一「结果」（定位/测量/AI/过滤族），特殊项数值端口保留专名；
- 结果合并生成即裁剪（前端 onAdded，schema 侧断言 HANDLES_LIST 与迁移）；
- 旧图迁移 schema 3：list_pick 节点连同连线删除。
"""

import unittest

from xccv.engine.flow.ir import PORT_TYPES, Geometry, ImageList, ResultItem, ResultList
from xccv.engine.flow.port_migrate import SCHEMA, migrate_ports
from xccv.engine.flow.registry import get_node_class, list_nodes
from xccv.modeltools.flow_session import ensure_ops_registered

ensure_ops_registered()


def _lib():
    return {info["name"]: info for info in list_nodes()}


class PortUnifyTest(unittest.TestCase):
    """端口类型与标签统一（批注二.1/二.2/二.6）。"""

    def test_port_types_three(self):
        self.assertEqual(set(PORT_TYPES), {"image", "result", "number"})

    def test_no_image_list_ports(self):
        for info in list_nodes():
            for p in info["inputs"] + info["outputs"]:
                self.assertNotEqual(p["type"], "image_list",
                                    (info["name"], p["name"]))

    def test_primary_result_labels(self):
        """主结果输出统一「结果」；特殊项数值端口保留专名。"""
        lib = _lib()
        for name in ("find_line", "find_circle", "find_corner", "template_match",
                     "fit_rectangle", "find_line_pair", "blob_analysis",
                     "measure_distance", "measure_angle", "detection_to_measure",
                     "model_detection", "merge_results",
                     "model_on_list", "op_on_list", "mask_to_box",
                     "filter_overlap", "filter_topk", "relabel_map"):
            outs = lib[name]["outputs"]
            r = next(p for p in outs if p["name"] == "result")
            self.assertEqual(r["label"], "结果", name)
        # 特殊项（+特殊项口径）：数值端口保留专名
        lib2 = {info["name"]: info for info in list_nodes()}
        self.assertEqual(next(p for p in lib2["find_line"]["outputs"]
                              if p["name"] == "residual")["label"], "拟合残差")
        self.assertEqual(next(p for p in lib2["template_match"]["outputs"]
                              if p["name"] == "score")["label"], "匹配得分")

    def test_all_ports_chinese_labels(self):
        """全部端口有中文 label（画布不再出现 image/number 英文裸名，批注二.2/二.6）。"""
        import re

        for info in list_nodes():
            if info["name"].startswith("custom/"):
                continue   # 自定义算子端口名用户自定，豁免
            for p in info["inputs"] + info["outputs"]:
                self.assertTrue(re.match(r"^[\u4e00-\u9fff]", p["label"]),
                                (info["name"], p["name"], p["label"]))

    def test_native_list_nodes_flagged(self):
        for name in ("merge_results", "model_on_list", "op_on_list"):
            self.assertTrue(get_node_class(name).HANDLES_LIST, name)
        for name in ("gaussian_blur", "find_circle", "compare_value", "math_op",
                     "crop_by_detection_all"):
            self.assertFalse(get_node_class(name).HANDLES_LIST, name)

    def test_list_pick_unregistered(self):
        self.assertIsNone(get_node_class("list_pick"))


def _tiles():
    """三张 50x40 亮圆裁图（局部坐标同 (25,20)），roi 依次右移 100px。"""
    import cv2

    items = []
    for k in range(3):
        m = np.zeros((40, 50), np.uint8)
        cv2.circle(m, (25, 20), 12, 230, -1)
        items.append(ImageData(mat=cv2.cvtColor(m, cv2.COLOR_GRAY2BGR),
                               meta={"roi_rect": [k * 100, 0, k * 100 + 50, 40],
                                     "source_size": [300, 40]}))
    return ImageList(items=items, meta={"source_size": [300, 40]})


class AutoMapTest(unittest.TestCase):
    """并行输入自动映射（批注二.4 的执行器语义）。"""

    def _run_graph(self, nodes, links, external=None):
        res = Executor({"nodes": nodes, "links": links}, RunContext(),
                       external=external or {}).run()
        errs = {k: r.error for k, r in res.items() if not r.ok}
        self.assertFalse(errs, errs)
        return res

    def test_blur_over_tiles_meta_inherited(self):
        g = {"nodes": [{"id": 1, "type": "gaussian_blur", "properties": {}}],
             "links": []}
        res = self._run_graph(g["nodes"], g["links"], external={(1, 0): _tiles()})
        out = res[1].outputs["image"]
        self.assertIsInstance(out, ImageList)
        self.assertEqual(len(out), 3)
        self.assertEqual(out.items[1].meta["roi_rect"], [100, 0, 150, 40])
        self.assertEqual(out.items[1].meta["source_size"], [300, 40])

    def test_locate_over_tiles_then_merge_offsets(self):
        """多张过定位节点：结果集合带 roi，合并回原图坐标逐张偏移。"""
        g = {"nodes": [
            {"id": 1, "type": "gaussian_blur", "properties": {}},
            {"id": 2, "type": "find_circle", "properties": {"polarity": "bright"}},
            {"id": 3, "type": "merge_results", "properties": {"nms_iou": 0.0}}],
            "links": [[1, 1, 0, 2, 0], [2, 2, 1, 3, 1]]}
        res = self._run_graph(g["nodes"], g["links"], external={(1, 0): _tiles()})
        rl = res[2].outputs["result"]
        self.assertIsInstance(rl, ResultList)
        self.assertEqual([it.roi_rect for it in rl.items],
                         [[0, 0, 50, 40], [100, 0, 150, 40], [200, 0, 250, 40]])
        boxes = res[3].outputs["result"].boxes
        self.assertEqual(len(boxes), 3)
        for k, b in enumerate(boxes):
            self.assertAlmostEqual((b[0] + b[2]) / 2, 100 * k + 25, delta=1.5)
            self.assertAlmostEqual((b[1] + b[3]) / 2, 20, delta=1.5)

    def test_result_list_unwrapped_to_values(self):
        """结果集合逐张映射解包 ResultItem.value（节点拿原值而非壳）。"""
        rl = ResultList(items=[
            ResultItem("number", NumberVal(value=float(v)), meta={"index": k})
            for k, v in enumerate((2.0, 8.0))])
        g = {"nodes": [{"id": 1, "type": "compare_value",
                        "properties": {"op": "gt", "threshold": 5.0}}],
             "links": []}
        res = self._run_graph(g["nodes"], g["links"], external={(1, 0): rl})
        out = res[1].outputs["result"]
        self.assertIsInstance(out, ResultList)
        self.assertEqual([it.value for it in out.items], [False, True])
        self.assertEqual([it.kind for it in out.items], ["bool", "bool"])

    def test_math_over_result_list(self):
        rl = ResultList(items=[
            ResultItem("number", NumberVal(value=10.0), meta={"index": 0}),
            ResultItem("number", NumberVal(value=30.0), meta={"index": 1})])
        g = {"nodes": [{"id": 1, "type": "math_op", "properties": {"op": "div"}}],
             "links": []}
        res = Executor(g, RunContext(),
                       external={(1, 0): rl, (1, 1): NumberVal(value=2.0)}).run()
        out = res[1].outputs["number"]
        self.assertIsInstance(out, ResultList)
        self.assertEqual([it.value.value for it in out.items], [5.0, 15.0])

    def test_length_mismatch_raises(self):
        a = _tiles()
        b = ImageList(items=a.items[:2])
        g = {"nodes": [{"id": 1, "type": "condition_branch", "properties": {}}],
             "links": []}
        ex = Executor(g, RunContext(),
                      external={(1, 0): True, (1, 1): a, (1, 2): b})
        res = ex.run()
        self.assertFalse(res[1].ok)
        self.assertIn("张数不一致", res[1].error)

    def test_single_image_untouched(self):
        """单张（非集合）输入不走映射，行为与旧版一致。"""
        img = ImageData(mat=np.full((40, 50, 3), 90, np.uint8))
        g = {"nodes": [{"id": 1, "type": "gaussian_blur", "properties": {}}],
             "links": []}
        res = self._run_graph(g["nodes"], g["links"], external={(1, 0): img})
        out = res[1].outputs["image"]
        self.assertIsInstance(out, ImageData)
        self.assertEqual(out.mat.shape, (40, 50, 3))

    def test_model_on_list_accepts_single(self):
        """原生集合节点收到单张 ImageData 也兼容（包成 1 张集合）。"""
        from xccv.engine.flow.ops.listops import _as_list

        img = ImageData(mat=np.zeros((4, 4, 3), np.uint8))
        lst = _as_list(img)
        self.assertEqual(len(lst), 1)
        self.assertIs(lst.items[0], img)


class MigrateSchema3Test(unittest.TestCase):
    """旧图迁移 schema 3：list_pick 连点带线删除（批注二.4）。"""

    def test_list_pick_dropped(self):
        flow = {"schema": 2, "last_node_id": 3, "last_link_id": 2,
                "nodes": [
                    {"id": 1, "type": "xccv2/grid_tile_all", "properties": {}},
                    {"id": 2, "type": "xccv2/list_pick", "properties": {"index": 0}},
                    {"id": 3, "type": "xccv2/gaussian_blur", "properties": {}}],
                "links": [[1, 1, 0, 2, 0], [2, 2, 0, 3, 0]]}
        out = migrate_ports(flow)
        self.assertEqual(SCHEMA, 3)
        self.assertEqual(out["schema"], 3)
        self.assertEqual({n["type"] for n in out["nodes"]},
                         {"xccv2/grid_tile_all", "xccv2/gaussian_blur"})
        self.assertEqual(out["links"], [])
        # 原图不被修改（浅拷贝纪律）
        self.assertEqual(len(flow["nodes"]), 3)
        self.assertEqual(len(flow["links"]), 2)

    def test_schema3_untouched(self):
        flow = {"schema": 3, "nodes": [], "links": []}
        self.assertIs(migrate_ports(flow), flow)


# == 来源模块：test_flow_ops_pixel ==
"""平台测试：2 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_flow_ops_preprocess
- test_v06_ops_p4
"""


# == 来源模块：test_flow_ops_preprocess ==
"""预处理 11 算子测试（每算子 ≥2 例：正常路径 + 边界路径）。"""

import unittest

import cv2

import xccv.engine.flow.ops.preprocess as pp

CTX = lambda: RunContext()  # noqa: E731


def _color(h=32, w=32, seed=0):
    rng = np.random.default_rng(seed)
    return np.asarray(rng.integers(0, 255, (h, w, 3)), dtype=np.uint8)


def _gray(h=32, w=32, seed=1):
    rng = np.random.default_rng(seed)
    return np.asarray(rng.integers(0, 255, (h, w)), dtype=np.uint8)


def _img__pixel(mat):
    return ImageData(mat=mat)


class GaussianBlurTest(unittest.TestCase):
    def test_normal_color_preserved(self):
        out = pp.GaussianBlur().run({"image": _img__pixel(_color())},
                                    {"ksize": 3, "sigma": 0}, CTX())["image"]
        self.assertEqual(out.mat.shape, (32, 32, 3))
        self.assertEqual(out.mat.dtype, np.uint8)

    def test_even_ksize_auto_odd_with_warning(self):
        ctx = CTX()
        pp.GaussianBlur().run({"image": _img__pixel(_gray())},
                              {"ksize": 4, "sigma": 2.0}, ctx)
        self.assertTrue(any("奇数" in w for w in ctx.warnings))


class MedianBlurTest(unittest.TestCase):
    def test_salt_pepper_removed(self):
        mat = np.full((16, 16), 128, np.uint8)
        mat[4, 4] = 255  # 椒盐点
        out = pp.MedianBlur().run({"image": _img__pixel(mat)}, {"ksize": 3}, CTX())["image"]
        self.assertLess(int(out.mat[4, 4]), 200)

    def test_even_ksize_promoted(self):
        out = pp.MedianBlur().run({"image": _img__pixel(_gray())}, {"ksize": 6}, CTX())["image"]
        self.assertEqual(out.mat.shape, (32, 32))


class BilateralFilterTest(unittest.TestCase):
    def test_normal_color(self):
        out = pp.BilateralFilter().run(
            {"image": _img__pixel(_color())},
            {"d": 5, "sigma_color": 75, "sigma_space": 75}, CTX())["image"]
        self.assertEqual(out.mat.shape, (32, 32, 3))

    def test_min_d_boundary(self):
        out = pp.BilateralFilter().run(
            {"image": _img__pixel(_gray())},
            {"d": 1, "sigma_color": 1, "sigma_space": 1}, CTX())["image"]
        self.assertEqual(out.mat.dtype, np.uint8)


class ClaheTest(unittest.TestCase):
    def test_low_contrast_enhanced(self):
        flat = np.tile(np.linspace(100, 110, 32, dtype=np.uint8), (32, 1))
        out = pp.Clahe().run({"image": _img__pixel(flat)},
                             {"clip_limit": 2.0, "tile_size": 8}, CTX())["image"]
        self.assertGreater(int(np.ptp(out.mat)), int(np.ptp(flat)) + 5)

    def test_color_auto_gray(self):
        out = pp.Clahe().run({"image": _img__pixel(_color())},
                             {"clip_limit": 2.0, "tile_size": 4}, CTX())["image"]
        self.assertEqual(out.mat.ndim, 2)  # 彩色输入自动转灰度


class ThresholdTest(unittest.TestCase):
    def test_global_and_invert(self):
        mat = np.full((8, 8), 50, np.uint8)
        node = pp.Threshold()
        low = node.run({"image": _img__pixel(mat)},
                       {"mode": "global", "thresh": 100, "invert": False},
                       CTX())["image"].mat
        inv = node.run({"image": _img__pixel(mat)},
                       {"mode": "global", "thresh": 100, "invert": True},
                       CTX())["image"].mat
        self.assertTrue(np.all(low == 0))
        self.assertTrue(np.all(inv == 255))

    def test_otsu_ignores_thresh(self):
        """otsu 模式忽略 thresh：两个不同阈值结果一致。"""
        mat = _gray()
        node = pp.Threshold()
        args = {"mode": "otsu", "invert": False}
        a = node.run({"image": _img__pixel(mat)}, {**args, "thresh": 10}, CTX())["image"].mat
        b = node.run({"image": _img__pixel(mat)}, {**args, "thresh": 240}, CTX())["image"].mat
        self.assertTrue(np.array_equal(a, b))

    def test_adaptive_even_block_auto_odd(self):
        ctx = CTX()
        out = pp.Threshold().run(
            {"image": _img__pixel(_gray())},
            {"mode": "adaptive", "adaptive_method": "gaussian",
             "block_size": 10, "invert": False}, ctx)["image"].mat
        self.assertEqual(out.ndim, 2)
        self.assertTrue(any("奇数" in w for w in ctx.warnings))


class MorphologyTest(unittest.TestCase):
    def _speckle(self):
        mat = np.zeros((24, 24), np.uint8)
        mat[6, 6] = 255          # 孤立亮点（开运算应消除）
        mat[10:16, 10:16] = 255  # 大亮块（保留）
        return mat

    def test_open_removes_speck_keeps_block(self):
        out = pp.Morphology().run(
            {"image": _img__pixel(self._speckle())},
            {"op": "open", "kernel_w": 3, "kernel_h": 3, "iterations": 1},
            CTX())["image"].mat
        self.assertEqual(int(out[6, 6]), 0)
        self.assertEqual(int(out[12, 12]), 255)

    def test_tophat_extracts_speck_and_even_kernel(self):
        ctx = CTX()
        out = pp.Morphology().run(
            {"image": _img__pixel(self._speckle())},
            {"op": "tophat", "kernel_w": 4, "kernel_h": 4, "iterations": 1},
            ctx)["image"].mat
        self.assertGreaterEqual(int(out[6, 6]), 255 - 1)  # 顶帽提出孤立亮点
        self.assertTrue(any("奇数" in w for w in ctx.warnings))


class CannyEdgeTest(unittest.TestCase):
    def test_edges_on_box(self):
        mat = np.zeros((32, 32), np.uint8)
        mat[8:24, 8:24] = 255
        out = pp.CannyEdge().run({"image": _img__pixel(mat)},
                                 {"low": 50, "high": 150, "aperture": 3},
                                 CTX())["image"].mat
        self.assertGreaterEqual(int(out.sum() / 255), 16)  # 框边缘被检出
        self.assertEqual(out.max(), 255)

    def test_low_gt_high_swapped_with_warning_and_color_input(self):
        ctx = CTX()
        out = pp.CannyEdge().run({"image": _img__pixel(_color())},
                                 {"low": 200, "high": 50, "aperture": 3},
                                 ctx)["image"].mat
        self.assertEqual(out.ndim, 2)  # 彩色自动转灰度
        self.assertTrue(any("交换" in w for w in ctx.warnings))


class SobelEdgeTest(unittest.TestCase):
    def test_vertical_edge_dx(self):
        mat = np.zeros((16, 16), np.uint8)
        mat[:, 8:] = 255  # 垂直台阶
        out = pp.SobelEdge().run({"image": _img__pixel(mat)},
                                 {"dx": 1, "dy": 0, "ksize": 3}, CTX())["image"].mat
        self.assertGreater(int(out[:, 7:10].sum()), 0)

    def test_both_zero_auto_corrected_scharr(self):
        ctx = CTX()
        out = pp.SobelEdge().run({"image": _img__pixel(_gray())},
                                 {"dx": 0, "dy": 0, "ksize": 1}, ctx)["image"].mat
        self.assertEqual(out.ndim, 2)
        self.assertTrue(any("不能同时为 0" in w for w in ctx.warnings))


class FftFilterTest(unittest.TestCase):
    def _checker(self):
        yy, xx = np.mgrid[0:32, 0:32]
        return np.where(((yy // 2 + xx // 2) % 2 == 0), 220, 30).astype(np.uint8)

    def test_lowpass_smooths_checker(self):
        img = self._checker()
        out = pp.FftFilter().run({"image": _img__pixel(img)},
                                 {"mode": "lowpass", "cutoff_ratio": 0.1,
                                  "bandwidth": 0.05}, CTX())["image"].mat
        self.assertLess(float(out.std()), float(img.std()))  # 高频被抑制

    def test_highpass_and_bandstop_run(self):
        img = self._checker()
        node = pp.FftFilter()
        for mode in ("highpass", "bandstop"):
            out = node.run({"image": _img__pixel(img)},
                           {"mode": mode, "cutoff_ratio": 0.1,
                            "bandwidth": 0.05}, CTX())["image"].mat
            self.assertEqual(out.shape, img.shape)
            self.assertEqual(out.dtype, np.uint8)  # clip 回 uint8 契约


class AffineTransformTest(unittest.TestCase):
    def test_identity_keeps_size(self):
        mat = _color()
        out = pp.AffineTransform().run(
            {"image": _img__pixel(mat)}, {"matrix": "1,0,0,0,1,0", "interp": "linear"},
            CTX())["image"].mat
        self.assertEqual(out.shape, mat.shape)

    def test_translation_moves_content(self):
        mat = np.zeros((16, 16), np.uint8)
        mat[0, 0] = 255
        out = pp.AffineTransform().run(
            {"image": _img__pixel(mat)}, {"matrix": "1,0,4,0,1,3", "interp": "nearest"},
            CTX())["image"].mat
        self.assertEqual(int(out[3, 4]), 255)  # 内容平移 (tx=4, ty=3)

    def test_invalid_matrix_caught_by_validate(self):
        errs = pp.AffineTransform().validate({"matrix": "1,0,0", "interp": "linear"})
        self.assertTrue(any("6 个数字" in e for e in errs))


class RoiExtractTest(unittest.TestCase):
    def test_rect_crop(self):
        mat = _color(40, 60)
        out = pp.RoiExtract().run(
            {"image": _img__pixel(mat)},
            {"mode": "rect", "x": 0.5, "y": 0.25, "w": 0.5, "h": 0.5,
             "rin": 0.3, "rout": 0.9}, CTX())["image"]
        self.assertEqual(out.mat.shape, (20, 30, 3))
        self.assertEqual(out.meta["roi_rect"], [30, 10, 60, 30])

    def test_rect_degenerate_rejected(self):
        with self.assertRaises(ValueError, msg="不足 1 像素"):
            pp.RoiExtract().run(
                {"image": _img__pixel(_color())},
                {"mode": "rect", "x": 0.9, "y": 0.9, "w": 0.02, "h": 0.02,
                 "rin": 0.3, "rout": 0.9}, CTX())

    def test_annulus_keeps_ring_only(self):
        mat = np.full((40, 40), 200, np.uint8)
        out = pp.RoiExtract().run(
            {"image": _img__pixel(mat)},
            {"mode": "annulus", "rin": 0.2, "rout": 0.4,
             "x": 0, "y": 0, "w": 1, "h": 1}, CTX())["image"].mat
        self.assertEqual(int(out[0, 0]), 0)          # 角落：dist≈28.3 > 8
        self.assertEqual(int(out[20, 27]), 200)      # dist=7 ∈ [4, 8] 环内

    def test_polygon_mask_from_geometry(self):
        mat = np.full((20, 20), 100, np.uint8)
        geo = Geometry("polygon", [[2, 2], [18, 2], [18, 18], [2, 18]])
        out = pp.RoiExtract().run(
            {"image": _img__pixel(mat), "polygon": geo},
            {"mode": "polygon", "x": 0, "y": 0, "w": 1, "h": 1,
             "rin": 0.3, "rout": 0.9}, CTX())["image"].mat
        self.assertEqual(int(out[10, 10]), 100)  # 多边形内保留
        self.assertEqual(int(out[0, 0]), 0)      # 多边形外置黑

    def test_polygon_mode_requires_geometry(self):
        with self.assertRaises(ValueError, msg="几何输入端口"):
            pp.RoiExtract().run(
                {"image": _img__pixel(_color())},
                {"mode": "polygon", "x": 0, "y": 0, "w": 1, "h": 1,
                 "rin": 0.3, "rout": 0.9}, CTX())


class EndToEndThroughExecutorTest(unittest.TestCase):
    def test_loader_clahe_threshold_chain(self):
        """真链路：image_loader → clahe → threshold（Executor 拓扑执行）。"""
        import tempfile

        import xccv.engine.flow.ops.source  # noqa: F401  触发注册
        from xccv.engine.flow.executor import Executor

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "图 片.png"  # 中文+空格路径（imread_unicode 契约）
        from xccv.engine.io_utils import imwrite_unicode  # cv2.imwrite 中文路径不可靠

        imwrite_unicode(path, _color(24, 24, seed=3))
        g = {"nodes": [
                {"id": 1, "type": "image_loader",
                 "properties": {"path": str(path), "is_grayscale": True}},
                {"id": 2, "type": "clahe",
                 "properties": {"clip_limit": 2.0, "tile_size": 4}},
                {"id": 3, "type": "threshold",
                 "properties": {"mode": "otsu", "invert": False}},
             ],
             "links": [[1, 1, 0, 2, 0], [2, 2, 0, 3, 0]]}
        res = Executor(g).run()
        self.assertTrue(all(r.ok for r in res.values()))
        self.assertEqual(res[3].outputs["image"].mat.ndim, 2)
        self.assertEqual(res[3].outputs["image"].mat.max(), 255)

# == 来源模块：test_v06_ops_p4 ==
"""预处理六枚 / 定位与测量四枚 / 过滤两枚。

几何类一律用已知真值的合成图断言（旋转矩形、平行条带、3-4-5 三角形）。
"""

import math
import unittest

from xccv.engine.flow import ops

ops.load_all()
from xccv.engine.flow.ops import locate as lc
from xccv.engine.flow.ops import measure as ms


def _run(cls, img, ctx=None, **params):
    node = cls()
    full = {k: spec.default for k, spec in node.PARAMS.items()}
    full.update(params)
    return node.run({"image": ImageData(mat=img)}, full, ctx or RunContext())


# ---------------------------------------------------------------- 预处理算子
class PreprocessP4Test(unittest.TestCase):
    def test_sharpen_identity_and_edge_boost(self):
        img = np.zeros((40, 40), np.uint8)
        img[:, 20:] = 200
        img = cv2.GaussianBlur(img, (7, 7), 0)
        same = _run(pp.SharpenUnsharp, img, amount=0.0)["image"].mat
        np.testing.assert_array_equal(same, img)
        out = _run(pp.SharpenUnsharp, img, amount=1.5)["image"].mat
        g_in = np.abs(np.diff(img[20].astype(int))).max()
        g_out = np.abs(np.diff(out[20].astype(int))).max()
        self.assertGreater(g_out, g_in)                       # 边缘更陡
        flat = np.full((20, 20), 100, np.uint8)
        flat[10, 10] = 104                                    # 小幅噪声
        kept = _run(pp.SharpenUnsharp, flat, amount=2.0, threshold=10)["image"].mat
        np.testing.assert_array_equal(kept, flat)             # 阈值抑噪

    def test_gamma_values(self):
        img = np.array([[0, 128, 255]], np.uint8)
        self.assertEqual(_run(pp.GammaCorr, img, gamma=1.0)["image"].mat.tolist(), [[0, 128, 255]])
        lo = _run(pp.GammaCorr, img, gamma=0.5)["image"].mat[0, 1]
        hi = _run(pp.GammaCorr, img, gamma=2.0)["image"].mat[0, 1]
        self.assertAlmostEqual(int(lo), round(255 * (128 / 255) ** 0.5), delta=1)
        self.assertAlmostEqual(int(hi), round(255 * (128 / 255) ** 2.0), delta=1)
        color = np.full((4, 4, 3), 64, np.uint8)
        self.assertEqual(_run(pp.GammaCorr, color, gamma=0.5)["image"].mat.shape, (4, 4, 3))

    def test_invert_and_brightness_contrast(self):
        img = np.array([[0, 100, 255]], np.uint8)
        self.assertEqual(_run(pp.Invert, img)["image"].mat.tolist(), [[255, 155, 0]])
        self.assertEqual(_run(pp.BrightnessContrast, img)["image"].mat.tolist(), [[0, 100, 255]])
        bc = _run(pp.BrightnessContrast, img, contrast=2.0, brightness=-50.0)["image"].mat
        self.assertEqual(bc.tolist(), [[0, 150, 255]])        # 饱和截断

    def test_flat_field_removes_gradient(self):
        h, w = 120, 160
        illum = np.tile(np.linspace(0.4, 1.0, w, dtype=np.float32), (h, 1))
        pattern = np.full((h, w), 180.0, np.float32)
        pattern[50:70, 70:90] = 60.0                           # 暗缺陷
        img = np.clip(pattern * illum, 0, 255).astype(np.uint8)
        out = _run(pp.FlatFieldCorr, img, ksize=61)["image"].mat
        bg_in = img[:20].astype(float).std()
        bg_out = out[:20].astype(float).std()
        self.assertLess(bg_out, bg_in * 0.35)                 # 背景明显均匀
        self.assertLess(int(out[60, 80]), int(out[10, 80]) - 50)   # 缺陷仍可分
        sub = _run(pp.FlatFieldCorr, img, mode="blur_subtract", ksize=61)["image"].mat
        self.assertEqual(sub.shape, img.shape)

    def test_flat_field_reference_mode(self):
        from xccv.engine.io_utils import imwrite_unicode

        flat = np.tile(np.linspace(100, 200, 64).astype(np.uint8), (48, 1))
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "平场.png"
            imwrite_unicode(fp, flat)
            out = _run(pp.FlatFieldCorr, flat, mode="reference", flat_path=str(fp))["image"].mat
            self.assertLess(out.astype(float).std(), 2.0)     # 自身除自身 → 近常数
        with self.assertRaises(ValueError):
            _run(pp.FlatFieldCorr, flat, mode="reference", flat_path="")

    def test_bit_plane(self):
        img = np.array([[200, 1]], np.uint8)                   # 200=11001000b
        self.assertEqual(_run(pp.BitPlane, img, plane=7)["image"].mat.tolist(), [[255, 0]])
        self.assertEqual(_run(pp.BitPlane, img, plane=0)["image"].mat.tolist(), [[0, 255]])
        self.assertEqual(_run(pp.BitPlane, img, plane=6, keep_above=True)["image"].mat.tolist(),
                         [[192, 0]])
        color = np.full((3, 3, 3), 255, np.uint8)
        self.assertEqual(_run(pp.BitPlane, color, plane=3)["image"].mat.ndim, 2)


# ---------------------------------------------------------------- 定位与测量算子
def _rot_rect_img(cx=100, cy=80, w=120, h=40, ang=30.0):
    img = np.zeros((160, 200), np.uint8)
    pts = cv2.boxPoints(((cx, cy), (w, h), ang)).astype(np.int32)
    cv2.fillPoly(img, [pts], 255)
    return img


class FitRectangleTest(unittest.TestCase):
    def test_recovers_center_size_angle(self):
        out = _run(lc.FitRectangle, _rot_rect_img())
        cx, cy, w, h, ang = out["result"].data
        self.assertEqual(out["result"].kind, "rotated_rect")
        self.assertAlmostEqual(cx, 100, delta=1.5)
        self.assertAlmostEqual(cy, 80, delta=1.5)
        self.assertAlmostEqual(w, 120, delta=3)
        self.assertAlmostEqual(h, 40, delta=3)
        self.assertAlmostEqual(ang, 30.0, delta=1.5)
        self.assertAlmostEqual(out["angle"].value, ang, delta=0.01)

    def test_roi_offset_and_none_mode(self):
        out = _run(lc.FitRectangle, _rot_rect_img(), threshold_mode="none", roi="20,20,190,150")
        self.assertAlmostEqual(out["result"].data[0], 100, delta=1.5)   # 坐标回到全图

    def test_no_contour_raises(self):
        with self.assertRaises(ValueError):
            _run(lc.FitRectangle, np.zeros((50, 50), np.uint8), threshold_mode="none")


class FindLinePairTest(unittest.TestCase):
    def _band(self):
        img = np.full((120, 160), 30, np.uint8)
        img[40:80, :] = 200                                    # 亮条带：上边 y=40、下边 y=80
        return cv2.GaussianBlur(img, (3, 3), 0)

    def test_band_width(self):
        out = _run(lc.FindLinePair, self._band(), roi1="10,20,150,60", roi2="10,60,150,100",
                   polarity1="bright", polarity2="dark")
        self.assertAlmostEqual(out["distance"].value, 40.0, delta=1.0)
        # result=间距测量（与 distance 一致）；line1/angle_diff 端口已并入
        self.assertAlmostEqual(out["result"].value, out["distance"].value, places=3)
        self.assertEqual(out["image"].mat.shape[:2], (120, 160))   # 图像直通

    def test_validate_requires_rois(self):
        node = lc.FindLinePair()
        params = {k: s.default for k, s in node.PARAMS.items()}
        errs = node.validate(params)
        self.assertEqual(len([e for e in errs if "测量区" in e]), 2)

    def test_region_error_names_roi(self):
        flat = np.full((60, 60), 90, np.uint8)
        with self.assertRaises(ValueError) as cm:
            _run(lc.FindLinePair, flat, roi1="0,0,60,30", roi2="0,30,60,60")
        self.assertIn("测量区1", str(cm.exception))


class MeasureOpsTest(unittest.TestCase):
    P = Geometry(kind="point", data=np.array([[0.0, 0.0]]))
    Q = Geometry(kind="point", data=np.array([[3.0, 4.0]]))
    H1 = Geometry(kind="line", data=np.array([[0.0, 0.0], [100.0, 0.0]]))
    H2 = Geometry(kind="line", data=np.array([[0.0, 10.0], [100.0, 10.0]]))

    def _dist(self, a, b=None, **kw):
        node = ms.MeasureDistance()
        params = {k: s.default for k, s in node.PARAMS.items()}
        params.update(kw)
        inputs = {"result": a} if b is None else {"result": a, "result2": b}
        return node.run(inputs, params, RunContext())

    def _ang(self, a, b=None, **kw):
        node = ms.MeasureAngle()
        params = {k: s.default for k, s in node.PARAMS.items()}
        params.update(kw)
        inputs = {"result": a} if b is None else {"result": a, "result2": b}
        return node.run(inputs, params, RunContext())

    def test_distances(self):
        self.assertAlmostEqual(self._dist(self.P, self.Q)["distance"].value, 5.0)
        self.assertAlmostEqual(self._dist(self.Q, self.H1)["distance"].value, 4.0)   # 点-线垂距
        self.assertAlmostEqual(self._dist(self.H1, self.H2)["distance"].value, 10.0)  # 线-线
        self.assertAlmostEqual(self._dist(self.H1)["distance"].value, 100.0)          # 线长
        circ = Geometry(kind="circle", data=np.array([5.0, 5.0, 7.5]))
        self.assertAlmostEqual(self._dist(circ)["distance"].value, 15.0)              # 直径
        with self.assertRaises(ValueError):
            self._dist(self.P)

    def test_scale_and_tolerance(self):
        r = self._dist(self.P, self.Q, scale=0.1, tol_min=0.4, tol_max=0.6)
        self.assertEqual(r["result"].unit, "mm")
        self.assertAlmostEqual(r["result"].value, 0.5)
        self.assertTrue(r["result"].passed)
        r2 = self._dist(self.P, self.Q, tol_max=4.0)
        self.assertFalse(r2["result"].passed)
        self.assertIsNone(self._dist(self.P, self.Q)["result"].passed)              # 0/0 不判定

    def test_angles(self):
        diag = Geometry(kind="line", data=np.array([[0.0, 0.0], [10.0, 10.0]]))
        self.assertAlmostEqual(self._ang(diag)["angle"].value, 45.0)
        vert = Geometry(kind="line", data=np.array([[0.0, 0.0], [0.0, 10.0]]))
        self.assertAlmostEqual(self._ang(self.H1, vert)["angle"].value, 90.0)
        self.assertAlmostEqual(self._ang(self.H1, diag, mode="signed")["angle"].value, 45.0)
        rect = Geometry(kind="rotated_rect", data=np.array([10.0, 10.0, 8.0, 4.0, -12.5]))
        self.assertAlmostEqual(self._ang(rect)["angle"].value, -12.5)
        with self.assertRaises(ValueError):
            self._ang(self.P)

    def test_executor_chain_rect_to_angle(self):
        """端口连线：读图→拟合矩形→角度测量（geometry→geometry）全链。"""
        from xccv.engine.io_utils import imwrite_unicode

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "矩形.png"
            imwrite_unicode(p, _rot_rect_img(ang=20.0))
            graph = {"nodes": [{"id": 1, "type": "image_loader", "properties": {"path": str(p)}},
                               {"id": 2, "type": "fit_rectangle", "properties": {}},
                               {"id": 3, "type": "measure_angle", "properties": {}}],
                     "links": [[1, 1, 0, 2, 0], [2, 2, 1, 3, 1]]}   # 图像在上，result 槽 1
            res = Executor(graph, RunContext()).run()
        self.assertTrue(all(r.ok for r in res.values()), {k: r.error for k, r in res.items()})
        self.assertAlmostEqual(res[3].outputs["angle"].value, 20.0, delta=1.5)


# ---------------------------------------------------------------- 过滤算子
def _det():
    masks = [np.full((10, 10), i, np.uint8) for i in range(4)]
    return Prediction(labels=[0, 0, 1, 0], scores=[0.9, 0.8, 0.85, 0.3],
                      boxes=[[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10], [50, 50, 90, 90]],
                      masks=masks)


class FilterP4Test(unittest.TestCase):
    def _ov(self, **kw):
        node = ab.FilterOverlap()
        params = {k: s.default for k, s in node.PARAMS.items()}
        params.update(kw)
        return node.run({"result": _det()}, params, RunContext())

    def test_overlap_same_class(self):
        r = self._ov(iou=0.5)
        self.assertEqual(r["result"].scores, [0.9, 0.85, 0.3])    # 同类 0.8 被去重
        self.assertEqual(r["removed"].scores, [0.8])
        self.assertEqual(int(r["removed"].masks[0][0, 0]), 1)        # 掩码随检出

    def test_overlap_class_agnostic_and_area(self):
        r = self._ov(iou=0.5, class_agnostic=True)
        self.assertEqual(r["result"].scores, [0.9, 0.3])
        r2 = self._ov(iou=0.5, keep="area")
        self.assertEqual(len(r2["result"].boxes) + len(r2["removed"].boxes), 4)

    def test_topk(self):
        node = ab.FilterTopK()
        base = {k: s.default for k, s in node.PARAMS.items()}
        r = node.run({"result": _det()}, dict(base, k=2), RunContext())
        self.assertEqual(r["result"].scores, [0.9, 0.85])
        self.assertEqual(r["removed"].scores, [0.8, 0.3])
        pc = node.run({"result": _det()}, dict(base, k=1, per_class=True), RunContext())
        self.assertEqual(sorted(pc["result"].labels), [0, 1])
        ar = node.run({"result": _det()}, dict(base, k=1, by="area"), RunContext())
        self.assertEqual(ar["result"].boxes, [[50.0, 50.0, 90.0, 90.0]])

    def test_empty_detection(self):
        empty = Prediction(labels=[], scores=[], boxes=[])
        r = ab.FilterTopK().run({"result": empty}, {"k": 3, "by": "score", "per_class": False},
                                RunContext())
        self.assertEqual(r["result"].boxes, [])


class OperatorCountTest(unittest.TestCase):
    # 内置算子清单（对账基准；其它测试模块会向全局注册表追加 ex_* 等测试桩，
    # 故只断言"全集包含内置清单"，不锁全局长度）
    BUILTINS: ClassVar[dict] = {
        # 算子 37: 图像源 2 / 预处理 11 / 定位 5 / 逻辑 4 / AI 6 / 检出过滤 8 / 输出 1
        "image_loader", "detection_source",
        "gaussian_blur", "median_blur", "bilateral_filter", "clahe", "threshold",
        "morphology", "canny_edge", "sobel_edge", "fft_filter", "affine_transform", "roi_extract",
        "blob_analysis", "find_line", "find_circle", "find_corner", "template_match",
        "compare_value", "math_op", "condition_branch", "result_merge",
        "model_detection", "model_instance_seg", "model_classification", "roi_batch_classify",
        "detection_to_measure", "geometry_to_affine",
        "filter_confidence", "filter_class", "filter_bbox_size", "filter_bbox_area",
        "filter_mask_area", "filter_count_check", "filter_region_block", "filter_region_keep",
        "result_output",
        # P3 批（+6）
        "crop_by_detection", "grid_tile", "relabel_map", "image_sink", "csv_sink", "bool_op",

        "sharpen_unsharp", "gamma_corr", "invert", "brightness_contrast", "flat_field_corr",
        "bit_plane", "fit_rectangle", "find_line_pair", "measure_distance", "measure_angle",
        "filter_overlap", "filter_topk",
        # （+8，）
        "crop_by_detection_all", "grid_tile_all", "model_on_list",
        "op_on_list", "merge_results", "mask_to_box", "external_op",
        # （+1，输出结果节点——不落盘出口）
        "result_view",
        # 多维阈值扩展（+3——短长边/前景占比/灰度差；
        # 面积过滤沿用 legacy 薄委托 filter_bbox_area，不在本清单重复）
        "filter_bbox_side", "filter_foreground", "filter_gray_diff",
        # 模型种类适配批（+2，无监督异常检测 / OCR 模型节点）
        "model_anomaly", "model_ocr",
    }

    def test_p4_operator_inventory(self):
        """算子总数对账：
        …63+3 + 输出结果 1 = 67 + 2（异常/OCR 模型节点）= 69 内置（不含 custom/）。"""
        from xccv.engine.flow import legacy_adapter  # noqa: F401
        from xccv.engine.flow.registry import list_nodes

        names = {n["name"] for n in list_nodes()}
        self.assertLessEqual(self.BUILTINS, names)                # 内置一枚不少
        builtins_in_registry = {n for n in names
                                if not n.startswith("custom/")
                                and not n.startswith(("ex_", "rg_"))}   # 排除测试桩
        self.assertEqual(len(builtins_in_registry), len(self.BUILTINS),
                         sorted(builtins_in_registry ^ self.BUILTINS))


# == 来源模块：test_flow_ops_vision ==
"""平台测试：2 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_flow_ops_locate
- test_flow_ops_logic
"""


# == 来源模块：test_flow_ops_locate ==
"""定位算子测试（每算子 ≥2 例 + 真值容限断言）。

容限（合成图上）：圆心误差 ≤0.5px、半径 ≤1%、线端点 ≤1px；
template_match 金字塔降级路径在 2400×1500 大图上验证。
"""

import unittest

import numpy as np

import xccv.engine.flow.ops.locate
from xccv.engine.flow.ir import Geometry
from xccv.engine.io_utils import imwrite_unicode

CTX = RunContext


def node(name: str):
    from xccv.engine.flow.registry import get_node_class

    return get_node_class(name)()


def img(mat):
    from xccv.engine.flow.ir import ImageData

    return ImageData(mat=mat)


class BlobAnalysisTest(unittest.TestCase):
    def _scene(self):
        """黑底 + 两个亮斑：圆(r=15@40,40) 与 方块(20×20@90,60)。"""
        m = np.zeros((120, 140), np.uint8)
        cv2.circle(m, (40, 40), 15, 255, -1)
        cv2.rectangle(m, (90, 60), (110, 80), 255, -1)
        return m

    def test_outputs_prediction_with_boxes(self):
        r = node("blob_analysis").run({"image": img(self._scene())},
                                      {"threshold_mode": "otsu", "thresh": 128,
                                       "invert": False, "min_area": 10,
                                       "max_area": 0, "circularity": 0.0}, CTX())
        pred = r["result"]
        self.assertIsInstance(pred, Prediction)
        self.assertEqual(len(pred.boxes), 2)
        self.assertTrue(all(len(b) == 4 and b[2] > b[0] for b in pred.boxes))

    def test_circularity_filter(self):
        """圆度过滤：细长条（圆度≈0.2）被滤掉，圆保留。"""
        m = np.zeros((100, 160), np.uint8)
        cv2.circle(m, (30, 50), 12, 255, -1)
        cv2.rectangle(m, (90, 46), (150, 54), 255, -1)  # 60×8 细条
        kw = {"threshold_mode": "otsu", "thresh": 128, "invert": False,
              "min_area": 10, "max_area": 0, "circularity": 0.0}
        n_all = len(node("blob_analysis").run({"image": img(m)}, kw, CTX())
                    ["result"].boxes)
        kept = node("blob_analysis").run({"image": img(m)},
                                         dict(kw, circularity=0.8), CTX())["result"]
        self.assertEqual(n_all, 2)
        self.assertEqual(len(kept.boxes), 1)
        x1, _y1, x2, _y2 = kept.boxes[0]
        self.assertLess(abs((x1 + x2) / 2 - 30), 2.0)   # 留下的是圆

    def test_invert_finds_dark_blobs(self):
        m = 255 - self._scene()  # 亮底暗斑
        kw = {"threshold_mode": "otsu", "thresh": 128, "min_area": 10,
              "max_area": 0, "circularity": 0.0}
        # 不反转：白色背景整体成为前景（无法得到两个暗斑）
        self.assertNotEqual(len(node("blob_analysis").run(
            {"image": img(m)}, kw, CTX())["result"].boxes), 2)
        r = node("blob_analysis").run({"image": img(m)}, dict(kw, invert=True), CTX())
        self.assertEqual(len(r["result"].boxes), 2)


class FindLineTest(unittest.TestCase):
    def test_edge_horizontal_subpixel(self):
        """水平台阶边缘 y=60：竖直卡尺 → 端点误差 ≤1px。"""
        m = np.zeros((100, 120), np.uint8)
        m[60:, :] = 200
        m = cv2.GaussianBlur(m, (3, 3), 0)  # 轻微平滑模拟真实成像
        r = node("find_line").run(
            {"image": img(m)},
            {"target": "edge", "scan": "vertical", "roi": "",
             "num_calipers": 24, "polarity": "bright", "min_contrast": 20},
            CTX())
        line = r["result"]
        self.assertEqual(line.kind, "line")
        pts = line.data
        self.assertTrue(np.all(np.abs(pts[:, 1] - 59.5) <= 1.0),
                        f"端点 y 偏差超限: {pts[:, 1]}")
        self.assertLess(pts[0, 0], pts[1, 0])  # 端点沿 x 展开

    def test_line_mode_bright_on_dark(self):
        """亮线中心 y=50（target=line）：中心误差 ≤1px。"""
        m = np.zeros((100, 100), np.uint8)
        cv2.line(m, (5, 50), (95, 50), 255, 1, cv2.LINE_AA)
        r = node("find_line").run(
            {"image": img(m)},
            {"target": "line", "scan": "vertical", "roi": "",
             "num_calipers": 20, "polarity": "bright", "min_contrast": 20},
            CTX())
        self.assertTrue(np.all(np.abs(r["result"].data[:, 1] - 50.0) <= 1.0),
                        f"线中心偏差超限: {r['result'].data[:, 1]}")

    def test_flat_image_raises(self):
        m = np.full((60, 60), 88, np.uint8)
        with self.assertRaises(ValueError):
            node("find_line").run(
                {"image": img(m)},
                {"target": "edge", "scan": "vertical", "roi": "",
                 "num_calipers": 8, "polarity": "any", "min_contrast": 20}, CTX())

    def test_residual_output(self):
        m = np.zeros((80, 80), np.uint8)
        m[40:, :] = 180
        r = node("find_line").run(
            {"image": img(m)},
            {"target": "edge", "scan": "vertical", "roi": "",
             "num_calipers": 12, "polarity": "bright", "min_contrast": 20}, CTX())
        self.assertLessEqual(r["residual"].value, 1.0)


class FindCircleTest(unittest.TestCase):
    @staticmethod
    def _aa_circle(h, w, cx, cy, r):
        """解析式抗锯齿圆：覆盖度中点严格在 r（cv2.circle 的 AA 栅格化
        有 ~+0.5px 覆盖偏置，不能作亚像素真值）。"""
        yy, xx = np.mgrid[:h, :w]
        dist = np.hypot(xx - cx, yy - cy)
        return (np.clip(r + 0.5 - dist, 0.0, 1.0) * 255).astype(np.uint8)

    def test_center_and_radius_tolerance(self):
        """圆心 (90,80) r=45：圆心误差 ≤0.5px、半径误差 ≤1%（0.45px）。"""
        m = self._aa_circle(170, 190, 90.0, 80.0, 45.0)
        r = node("find_circle").run(
            {"image": img(m)},
            {"roi": "", "num_rays": 36, "polarity": "bright",
             "min_contrast": 20}, CTX())
        c = r["result"].data
        self.assertEqual(r["result"].kind, "circle")
        self.assertLessEqual(abs(c[0] - 90.0), 0.5, f"圆心 x 误差 {abs(c[0]-90):.3f}")
        self.assertLessEqual(abs(c[1] - 80.0), 0.5, f"圆心 y 误差 {abs(c[1]-80):.3f}")
        self.assertLessEqual(abs(c[2] - 45.0) / 45.0, 0.01,
                             f"半径误差 {abs(c[2]-45):.3f}px")

    def test_roi_excludes_neighbor(self):
        """邻圆干扰：ROI 限定后拟合目标圆。"""
        m = np.zeros((180, 180), np.uint8)
        cv2.circle(m, (60, 90), 30, 255, -1, cv2.LINE_AA)   # 目标
        cv2.circle(m, (150, 40), 30, 255, -1, cv2.LINE_AA)  # 干扰
        r = node("find_circle").run(
            {"image": img(m)},
            {"roi": "10,50,110,140", "num_rays": 36, "polarity": "bright",
             "min_contrast": 20}, CTX())
        c = r["result"].data
        self.assertLess(abs(c[0] - 60.0), 1.5)
        self.assertLess(abs(c[1] - 90.0), 1.5)

    def test_too_small_roi_raises(self):
        m = np.full((40, 40), 10, np.uint8)
        with self.assertRaises(ValueError):
            node("find_circle").run(
                {"image": img(m)},
                {"roi": "19,19,21,21", "num_rays": 12, "polarity": "any",
                 "min_contrast": 20}, CTX())


class FindCornerTest(unittest.TestCase):
    def test_harris_finds_rect_corners(self):
        """两个亮矩形的四类角点：每个期望角点 2px 内必有检出。"""
        m = np.zeros((120, 140), np.uint8)
        cv2.rectangle(m, (30, 30), (60, 55), 255, -1)
        cv2.rectangle(m, (85, 65), (115, 95), 255, -1)
        r = node("find_corner").run(
            {"image": img(m)},
            {"mode": "harris", "roi": "", "max_corners": 10,
             "quality": 0.1, "min_dist": 8}, CTX())
        pts = r["result"].data
        self.assertGreaterEqual(len(pts), 4)
        expected = [(30, 30), (60, 55), (85, 65), (115, 95)]
        for ex, ey in expected:
            d = np.hypot(pts[:, 0] - ex, pts[:, 1] - ey).min()
            self.assertLessEqual(d, 2.0, f"角点({ex},{ey}) 最近检出距离 {d:.2f}")

    def test_caliper_cross_single_point(self):
        """L 形亮区角点 (60,50)：单点、误差 ≤1.5px。"""
        m = np.zeros((100, 100), np.uint8)
        m[:50, :60] = 255
        m = cv2.GaussianBlur(m, (3, 3), 0)
        r = node("find_corner").run(
            {"image": img(m)},
            {"mode": "caliper_cross", "roi": "", "max_corners": 1,
             "quality": 0.1, "min_dist": 10}, CTX())
        pts = r["result"].data
        self.assertEqual(len(pts), 1)
        self.assertLess(abs(pts[0, 0] - 59.5), 1.5, f"x={pts[0, 0]}")
        self.assertLess(abs(pts[0, 1] - 49.5), 1.5, f"y={pts[0, 1]}")


class TemplateMatchTest(unittest.TestCase):
    TMP_DIR = tempfile.TemporaryDirectory()

    def _make_template(self):
        rng = np.random.default_rng(7)
        t = rng.integers(60, 200, size=(40, 56), dtype=np.uint8)
        return t

    def _scene_with(self, t, positions, size=(300, 280), rotated_angle=0.0):
        """把模板贴进噪声场景；rotated_angle 时先旋转再贴（黑底场景）。"""
        rng = np.random.default_rng(3)
        scene = rng.integers(0, 40, size=(size[0], size[1]), dtype=np.uint8)
        tw, thh = t.shape[1], t.shape[0]
        for (cx, cy) in positions:
            piece = t
            offx, offy = tw / 2.0, thh / 2.0
            if rotated_angle:
                diag = math.ceil(math.hypot(thh, tw))
                m = cv2.getRotationMatrix2D((tw / 2.0, thh / 2.0), rotated_angle, 1.0)
                m[0, 2] += diag / 2.0 - tw / 2.0
                m[1, 2] += diag / 2.0 - thh / 2.0
                piece = cv2.warpAffine(t, m, (diag, diag))
                offx = offy = diag / 2.0
            x0, y0 = int(cx - offx), int(cy - offy)
            scene[y0:y0 + piece.shape[0], x0:x0 + piece.shape[1]] = piece
        return scene

    def _save_tmpl(self, t) -> str:
        p = Path(self.TMP_DIR.name) / "tmpl_line.png"
        imwrite_unicode(p, t)
        return str(p)

    def test_single_match_angle0(self):
        t = self._make_template()
        scene = self._scene_with(t, [(150, 140)])
        r = node("template_match").run(
            {"image": img(scene)},
            {"template_path": self._save_tmpl(t), "roi": "",
             "angle_range": 10.0, "angle_step": 5.0, "max_matches": 1,
             "threshold": 0.8}, CTX())
        rect = r["result"].data
        self.assertEqual(r["result"].kind, "rotated_rect")
        self.assertLess(abs(rect[0] - 150.0), 2.0, f"cx={rect[0]}")
        self.assertLess(abs(rect[1] - 140.0), 2.0, f"cy={rect[1]}")
        self.assertEqual(rect[2], 56)
        self.assertEqual(rect[3], 40)
        self.assertLess(abs(rect[4]), 3.0)
        self.assertGreaterEqual(r["score"].value, 0.8)

    def test_rotated_match(self):
        """模板在场景中被旋转 10°：角度/位置容差内找回。"""
        t = self._make_template()
        scene = self._scene_with(t, [(140, 150)], rotated_angle=10.0)
        r = node("template_match").run(
            {"image": img(scene)},
            {"template_path": self._save_tmpl(t), "roi": "",
             "angle_range": 15.0, "angle_step": 5.0, "max_matches": 1,
             "threshold": 0.6}, CTX())
        rect = r["result"].data
        self.assertLess(abs(rect[0] - 140.0), 3.0, f"cx={rect[0]}")
        self.assertLess(abs(rect[1] - 150.0), 3.0, f"cy={rect[1]}")
        self.assertLess(abs(rect[4] - 10.0), 4.0, f"angle={rect[4]}")

    def test_multiple_matches(self):
        t = self._make_template()
        scene = self._scene_with(t, [(80, 80), (200, 190)])
        r = node("template_match").run(
            {"image": img(scene)},
            {"template_path": self._save_tmpl(t), "roi": "",
             "angle_range": 0.0, "angle_step": 0.0, "max_matches": 2,
             "threshold": 0.8}, CTX())
        rect = r["result"].data   # 结果端口=最优匹配旋转矩形（多目标取最优）
        d = min(np.hypot(rect[0] - ex, rect[1] - ey) for ex, ey in [(80, 80), (200, 190)])
        self.assertLessEqual(d, 2.0, f"最优匹配偏差 {d:.2f}")
        self.assertGreaterEqual(r["score"].value, 0.8)

    def test_below_threshold_raises(self):
        rng = np.random.default_rng(11)
        scene = rng.integers(0, 255, size=(200, 200), dtype=np.uint8)
        t = self._make_template()
        with self.assertRaises(ValueError):
            node("template_match").run(
                {"image": img(scene)},
                {"template_path": self._save_tmpl(t), "roi": "",
                 "angle_range": 0.0, "angle_step": 0.0, "max_matches": 1,
                 "threshold": 0.99}, CTX())

    def test_large_image_degradation(self):
        """大图降级路径：2400×1500 场景，金字塔粗匹配 + 局部精匹配。"""
        t = self._make_template()
        rng = np.random.default_rng(5)
        scene = rng.integers(0, 40, size=(1500, 2400), dtype=np.uint8)
        scene[700:740, 1200:1256] = t
        r = node("template_match").run(
            {"image": img(scene)},
            {"template_path": self._save_tmpl(t), "roi": "",
             "angle_range": 0.0, "angle_step": 0.0, "max_matches": 1,
             "threshold": 0.8}, CTX())
        rect = r["result"].data
        self.assertLess(abs(rect[0] - 1228.0), 2.0, f"cx={rect[0]}")
        self.assertLess(abs(rect[1] - 720.0), 2.0, f"cy={rect[1]}")

    def test_record_saves_template(self):
        t = self._make_template()
        scene = self._scene_with(t, [(100, 100)])
        out = Path(self.TMP_DIR.name) / "流程模板"
        p = node("template_match").record(scene, (72, 80, 128, 120), out)
        self.assertTrue(Path(p).is_file())
        from xccv.engine.io_utils import imread_unicode

        back = imread_unicode(p)
        if back.ndim == 3:  # imread_unicode 固定 IMREAD_COLOR 读回
            back = cv2.cvtColor(back, cv2.COLOR_BGR2GRAY)
        self.assertEqual(back.shape, t.shape)
        self.assertLess(float(np.abs(back.astype(int) - t.astype(int)).mean()), 1.0)

    def test_missing_template_raises(self):
        with self.assertRaises(ValueError):
            node("template_match").run(
                {"image": img(np.zeros((50, 50), np.uint8))},
                {"template_path": "", "roi": "", "angle_range": 0.0,
                 "angle_step": 0.0, "max_matches": 1, "threshold": 0.8}, CTX())


class RegistrySmokeTest(unittest.TestCase):
    def test_locate_nodes_registered_with_geometry_contracts(self):
        """定位分类 5 算子齐备；几何输出形状符合 IR 契约（注册即校验端口类型）。"""
        from xccv.engine.flow.registry import list_nodes

        names = {n["name"] for n in list_nodes(category="定位")}
        # 原 5 算子齐备（本组另有 fit_rectangle/find_line_pair，故断言子集）
        self.assertLessEqual({"blob_analysis", "find_line", "find_circle",
                              "find_corner", "template_match"}, names)
        line = Geometry(kind="line", data=np.zeros((2, 2)))
        circle = Geometry(kind="circle", data=np.zeros(3))
        rect = Geometry(kind="rotated_rect", data=np.zeros(5))
        for g, shape in ((line, (2, 2)), (circle, (3,)), (rect, (5,))):
            self.assertEqual(np.asarray(g.data).shape, shape)

# == 来源模块：test_flow_ops_logic ==
"""逻辑 4 算子测试（每算子 ≥2 例）。"""

import unittest

import numpy as np

import xccv.engine.flow.ops.logic  # noqa: F401  触发注册
from xccv.engine.flow.node_base import RunContext

CTX__flow_ops_logic = lambda: RunContext()  # noqa: E731


class CompareValueTest(unittest.TestCase):
    def test_gt_pass_and_fail(self):
        node = pp_compare()
        self.assertTrue(node.run({"number": NumberVal(5.0)},
                                 {"op": "gt", "threshold": 1.0, "hysteresis": 0},
                                 CTX__flow_ops_logic())["result"])
        self.assertFalse(node.run({"number": NumberVal(-1.0)},
                                  {"op": "gt", "threshold": 0.0, "hysteresis": 0},
                                  CTX__flow_ops_logic())["result"])

    def test_nan_fails_with_warning(self):
        """除零链路的 NaN：恒判 False 并在人话警告中说明（防静默通过）。"""
        ctx = CTX__flow_ops_logic()
        passed = pp_compare().run({"number": NumberVal(float("nan"))},
                                  {"op": "ge", "threshold": 0.0, "hysteresis": 0},
                                  ctx)["result"]
        self.assertFalse(passed)
        self.assertTrue(any("NaN" in w for w in ctx.warnings))

    def test_hysteresis_holds_state(self):
        """回差：触发需超阈+回差，保持只需不跌破阈-回差（会话状态）。"""
        ctx = CTX__flow_ops_logic()
        node = pp_compare()
        kw = {"op": "gt", "threshold": 10.0, "hysteresis": 2.0}
        self.assertFalse(node.run({"number": NumberVal(11.0)}, kw, ctx)["result"])
        self.assertTrue(node.run({"number": NumberVal(13.0)}, kw, ctx)["result"])
        # 已触发态下 9.0：未跌破 10-2=8 → 保持通过（无回差时 9<10 会翻为 False）
        self.assertTrue(node.run({"number": NumberVal(9.0)}, kw, ctx)["result"])


def pp_compare():
    from xccv.engine.flow.registry import get_node_class

    return get_node_class("compare_value")()


class MathOpTest(unittest.TestCase):
    def test_add_and_sub(self):
        node = pp_math()
        out = node.run({"a": NumberVal(7, "mm"), "b": NumberVal(2, "mm")},
                       {"op": "add"}, CTX__flow_ops_logic())["number"]
        self.assertEqual(out.value, 9.0)
        self.assertEqual(out.unit, "mm")
        out2 = node.run({"a": NumberVal(7), "b": NumberVal(2)},
                        {"op": "sub"}, CTX__flow_ops_logic())["number"]
        self.assertEqual(out2.value, 5.0)

    def test_div_by_zero_outputs_nan_with_warning(self):
        """除零不静默：输出 NaN + ctx 警告（下游 compare 恒 False）。"""
        ctx = CTX__flow_ops_logic()
        out = pp_math().run({"a": NumberVal(3), "b": NumberVal(0)},
                            {"op": "div"}, ctx)["number"]
        self.assertTrue(math.isnan(out.value))
        self.assertTrue(any("除零" in w for w in ctx.warnings))

    def test_abs_without_b(self):
        """abs 只需 a（b 端口可选）：缺 b 不报错。"""
        out = pp_math().run({"a": NumberVal(-4)}, {"op": "abs"}, CTX__flow_ops_logic())["number"]
        self.assertEqual(out.value, 4.0)


def pp_math():
    from xccv.engine.flow.registry import get_node_class

    return get_node_class("math_op")()


class ConditionBranchTest(unittest.TestCase):
    def _imgs(self):
        a = ImageData(mat=np.zeros((4, 4), np.uint8))
        b = ImageData(mat=np.full((4, 4), 9, np.uint8))
        return a, b

    def test_selects_true_input(self):
        a, b = self._imgs()
        out = pp_branch().run({"cond": True, "true_input": a, "false_input": b},
                              {}, CTX__flow_ops_logic())["image"]
        self.assertIs(out, a)  # 零拷贝直通

    def test_selects_false_input(self):
        a, b = self._imgs()
        out = pp_branch().run({"cond": False, "true_input": a, "false_input": b},
                              {}, CTX__flow_ops_logic())["image"]
        self.assertIs(out, b)


def pp_branch():
    from xccv.engine.flow.registry import get_node_class

    return get_node_class("condition_branch")()


class ResultMergeTest(unittest.TestCase):
    def _m(self, value=None, values=None, passed=None):
        return MeasureResult(value=value, values=values, passed=passed)

    def test_allpass_and_anypass(self):
        node = pp_merge()
        ok, ng = self._m(value=1.0, passed=True), self._m(value=0.5, passed=False)
        r1 = node.run({"m1": ok, "m2": ok}, {"op": "allpass"}, CTX__flow_ops_logic())
        self.assertTrue(r1["result"])
        r2 = node.run({"m1": ok, "m2": ng}, {"op": "allpass"}, CTX__flow_ops_logic())
        self.assertFalse(r2["result"])
        r3 = node.run({"m1": ok, "m2": ng}, {"op": "anypass"}, CTX__flow_ops_logic())
        self.assertTrue(r3["result"])

    def test_count_ng(self):
        node = pp_merge()
        r = node.run({"m1": self._m(passed=True),
                      "m2": self._m(passed=False),
                      "m3": self._m(passed=False)}, {"op": "count_ng"}, CTX__flow_ops_logic())
        self.assertEqual(r["number"].value, 2.0)
        self.assertFalse(r["result"])

    def test_mean_over_multi_point_measures(self):
        """多点测量（values 序列）参与聚合。"""
        node = pp_merge()
        r = node.run({"m1": self._m(values=[2.0, 4.0]),
                      "m2": self._m(value=6.0)}, {"op": "mean"}, CTX__flow_ops_logic())
        self.assertEqual(r["number"].value, 4.0)

    def test_empty_inputs_nan_with_warning(self):
        ctx = CTX__flow_ops_logic()
        r = node_run_empty_merge(ctx)
        self.assertTrue(math.isnan(r["number"].value))
        self.assertTrue(any("未收集" in w for w in ctx.warnings))


def node_run_empty_merge(ctx):
    return pp_merge().run({"m1": None}, {"op": "mean"}, ctx)


def pp_merge():
    from xccv.engine.flow.registry import get_node_class

    return get_node_class("result_merge")()


class XvapEmbeddedModelNoticeTest(unittest.TestCase):
    """.xvap 内嵌 pickle 模型的导入提示（来源可信性交用户确认，非阻断）。"""

    def _pickle_bytes(self) -> bytes:
        import io as _io
        import zipfile as _zf

        buf = _io.BytesIO()
        with _zf.ZipFile(buf, "w") as zf:
            zf.writestr("archive/data.pkl", b"\x80\x05x")
        return buf.getvalue()

    def test_pickle_container_detection_and_notice(self):
        from xccv.engine.flow_package import embedded_model_notices, looks_like_torch_pickle_bytes

        data = self._pickle_bytes()
        self.assertTrue(looks_like_torch_pickle_bytes(data))
        self.assertFalse(looks_like_torch_pickle_bytes(b"plain text"))
        notices = embedded_model_notices(
            {"best.pt": data, "m.engine": b"NOT_ENGINE_MAGIC"})
        self.assertEqual(len(notices), 1)
        self.assertIn("best.pt", notices[0])
        self.assertNotIn("m.engine", notices[0])
        self.assertEqual(embedded_model_notices({"m.onnx": b"ONNX"}), [])

    def test_unpack_to_dir_appends_notices(self):
        import tempfile as _tf

        from xccv.engine.flow_package import pack_xvap, unpack_to_dir

        flow = {"version": 2, "nodes": [
            {"type": "xccv2/ai_model_detection", "id": 1,
             "properties": {"model_path": "best.pt"}}]}
        with _tf.TemporaryDirectory() as td:
            pkg = Path(td) / "p.xvap"
            pkg.write_bytes(pack_xvap(flow, {"best.pt": self._pickle_bytes()}))
            notices = []
            out_flow, out_dir = unpack_to_dir(pkg, notices=notices)
            self.assertTrue(notices and "best.pt" in notices[0])
            model_ref = out_flow["nodes"][0]["properties"]["model_path"]
            self.assertEqual(Path(model_ref).parent, out_dir)
            self.assertTrue((out_dir / "best.pt").is_file())

    def test_unpack_to_dir_notices_triple_and_safe_stem(self):
        import tempfile as _tf

        from xccv.engine.flow_package import pack_xvap, unpack_to_dir_with_notices

        flow = {"version": 2, "nodes": [
            {"type": "xccv2/ai_model_detection", "id": 1,
             "properties": {"model_path": "best.pt"}}]}
        with _tf.TemporaryDirectory() as td:
            root = Path(td)
            for bad in ("...xvap", "..xvap"):
                pkg = root / bad
                pkg.write_bytes(pack_xvap(flow,
                                          {"best.pt": self._pickle_bytes()}))
                out_flow, out_dir, notices = unpack_to_dir_with_notices(pkg)
                self.assertEqual(out_dir.parent.name, "流程模型")
                self.assertEqual(out_dir.parent.parent, root.resolve())
                self.assertFalse((root / "best.pt").exists(),
                                 f"{bad} 解包写穿到包父目录（回归）")
                self.assertTrue(notices)
                self.assertEqual(Path(out_flow["nodes"][0]["properties"]
                                      ["model_path"]).parent, out_dir)


class HotfixFlowRegressTest(unittest.TestCase):
    """本轮热补丁回归：自定义算子集合映射 / 属性链导入守卫 / range 契约。"""

    def test_custom_op_maps_over_collections(self):
        from xccv.engine.flow.executor import Executor
        from xccv.engine.flow.ir import ImageData, ImageList
        from xccv.engine.flow.node_base import Port, VisionNode

        class _Custom(VisionNode):
            NAME = "custom/plus_one"
            INPUTS = (Port("image", "image"),)
            OUTPUTS = (Port("image", "image"),)

            def run(self, inputs, params, ctx):
                return {"image": ImageData(mat=inputs["image"].mat + 1)}

        ex = Executor({"nodes": [], "links": []})
        items = [ImageData(mat=np.zeros((2, 2, 3), np.uint8)),
                 ImageData(mat=np.ones((2, 2, 3), np.uint8))]
        out = ex._invoke_node(_Custom, {"image": ImageList(items=items)}, {},
                              op_type="custom/plus_one")
        self.assertIsInstance(out["image"], ImageList)
        self.assertEqual(len(out["image"].items), 2)
        self.assertEqual(int(out["image"].items[0].mat.mean()), 1)
        self.assertEqual(int(out["image"].items[1].mat.mean()), 2)

    def test_result_json_range_normalized(self):
        from xccv.engine.result_json import build_result_json

        j = build_result_json(
            task="anomaly", source={"file": "a.png", "path": ""},
            prediction=None,
            score_semantics={"key": "z", "name": "图像分数",
                             "range": [None, None], "higher": "higher"})
        self.assertEqual(j["score_semantics"]["range"], [0.0, None])

class FlowDataRobustnessTest(unittest.TestCase):
    """流程/数据层边界回归：连线/指标/检出对齐/滞回/集合节点/打包/输出目录。"""

    def test_short_link_raises_flow_error(self):
        graph = {"nodes": [{"id": 1, "type": "xccv2/invert", "properties": {}}],
                 "links": [[1, 1]]}
        with self.assertRaises(FlowError):
            Executor(graph)

    def test_confusion_matrix_score_length_mismatch(self):
        from xccv.engine.metrics.detection import detection_confusion_matrix

        gt = [{"boxes": [[0, 0, 10, 10]], "labels": [0]}]
        pred = [{"boxes": [[0, 0, 10, 10], [20, 20, 30, 30]],
                 "labels": [0, 0], "scores": [0.9]}]
        with self.assertRaises(ValueError):
            detection_confusion_matrix(gt, pred, 1)

    def test_relabel_and_overlap_tolerate_misaligned_lists(self):
        from xccv.engine.flow.ops.ai_bridge import (
            DetectionPlus,
            FilterOverlap,
            RelabelMap,
        )

        ctx = RunContext()
        ctx.set("model_classes", ["a", "b"])
        det = DetectionPlus(pred=Prediction(
            labels=[0, 1], boxes=[[0, 0, 10, 10]], scores=[0.9]), extra={})
        out = RelabelMap().run({"result": det}, {"mapping": "a:c",
                                                  "default_action": "keep"}, ctx)
        pred = out["result"].pred
        self.assertEqual(len(pred.labels), len(pred.scores))
        self.assertEqual(len(pred.labels), len(pred.boxes))

        det2 = DetectionPlus(pred=Prediction(
            labels=[], boxes=[[0, 0, 10, 10], [0, 0, 10, 10]],
            scores=[0.9, 0.8]), extra={})
        res = FilterOverlap().run({"result": det2}, {
            "iou": 0.5, "keep": "score", "class_agnostic": False}, RunContext())
        self.assertIn("result", res)

    def test_hysteresis_state_scoped_per_node(self):
        ctx = RunContext()
        node = pp_compare()
        kw = {"op": "gt", "threshold": 10.0, "hysteresis": 2.0}
        ctx.node_id = 1
        self.assertTrue(node.run({"number": NumberVal(13.0)}, kw, ctx)["result"])
        ctx.node_id = 2
        self.assertFalse(node.run({"number": NumberVal(11.0)}, kw, ctx)["result"],
                         "不同节点不得共享滞回状态")

    def test_list_node_cannot_target_itself(self):
        from xccv.engine.flow.registry import get_node_class

        cls = get_node_class("op_on_list")
        with self.assertRaises(ValueError) as cm:
            cls()._resolve({"op": "op_on_list", "op_params": "{}", "output": ""})
        self.assertIn("集合类节点", str(cm.exception))

    def test_xvap_short_duplicate_and_subdir_isolation(self):
        from xccv.engine import flow_package as fp

        with self.assertRaises(ValueError):
            fp.unpack_xvap(b"XVAP\x00")
        # 成员重名拒绝
        name = b"best.pt"
        payload = (b"XVAP" + fp.struct.pack("<II", len(b"{}"), 2) + b"{}"
                   + fp.struct.pack("<H", len(name)) + name
                   + fp.struct.pack("<I", 1) + b"A"
                   + fp.struct.pack("<H", len(name)) + name
                   + fp.struct.pack("<I", 1) + b"B")
        with self.assertRaises(ValueError) as cm:
            fp.unpack_xvap(payload)
        self.assertIn("重名", str(cm.exception))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            flow = {"version": 2, "nodes": [
                {"type": "xccv2/ai_model_detection", "id": 1,
                 "properties": {"model_path": "best.pt"}}]}
            p1, p2 = root / "a.xvap", root / "b.xvap"
            p1.write_bytes(fp.pack_xvap(flow, {"best.pt": b"AAA"}))
            p2.write_bytes(fp.pack_xvap(flow, {"best.pt": b"BBB"}))
            f1, d1 = fp.unpack_to_dir(p1)
            _f2, d2 = fp.unpack_to_dir(p2)
            self.assertNotEqual(d1, d2)
            self.assertEqual((d1 / "best.pt").read_bytes(), b"AAA")
            self.assertEqual((d2 / "best.pt").read_bytes(), b"BBB")
            self.assertEqual(Path(f1["nodes"][0]["properties"]["model_path"]).parent, d1)

    def test_load_xvap_checks_size_before_read(self):
        from unittest import mock

        from xccv.engine import flow_package as fp

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "big.xvap"
            p.write_bytes(b"XVAP" + b"\x00" * 20)
            with mock.patch.object(fp, "MAX_JSON_BYTES", 1), \
                    mock.patch.object(Path, "read_bytes",
                                      side_effect=AssertionError("不应先读入")), \
                    self.assertRaises(ValueError):
                fp.load_xvap(p, max_total_bytes=1)

    def test_result_dir_requires_flow_dir(self):
        ctx = RunContext()
        with self.assertRaises(ValueError):
            out._result_dir(ctx, {"out_dir": ""})
        ctx.set("flow_dir", str(Path(tempfile.gettempdir())))
        self.assertEqual(out._result_dir(ctx, {"out_dir": ""}).name, "流程结果")

    def test_batch_match_skips_detection_without_bbox(self):
        from xccv.engine.metrics.batch_match import collect_match_stats

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "a.png"
            img.write_bytes(b"x")
            (root / "a.json").write_text(json.dumps(
                {"shapes": [], "imagePath": "a.png"}), encoding="utf-8")
            stats = collect_match_stats([{
                "path": str(img),
                "detections": [
                    {"label": "x", "score": 0.5},
                    {"label": "y", "score": 0.6, "bbox": [0, 0, 10, 10]}],
            }], iou_thr=0.5)
            self.assertEqual(stats["n_ok_images"], 1)
            self.assertEqual(stats["per_image"][0]["fp"], 1)

    def test_tiling_plan_falls_back_to_json_png(self):
        from xccv.engine.dataops import tiling_export as te
        from xccv.engine.dataops.labelops import SamplePair

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            png = root / "a.png"
            import cv2 as _cv2

            ok, buf = _cv2.imencode(".png", np.full((32, 32, 3), 90, np.uint8))
            if ok:
                buf.tofile(str(png))
            pair = SamplePair(image=root / "a.jpg", json=root / "a.json")
            plan = te.plan_tiles([pair], tile=16, overlap=0.0, bg_tile_keep=1.0)
            self.assertTrue(plan, "有 json 无原图时应回退同名 .png")

    def test_custom_ops_save_atomic_and_reload(self):
        from xccv.engine.flow import custom_ops as co

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d = co.new_op_template("script")
            path = co.save_op(d, root)
            self.assertTrue(path.is_file())
            self.assertEqual(list(root.rglob("*.part")), [])
            (root / "bad.op.json").write_text("{", encoding="utf-8")
            loaded, errors = co.load_custom_ops(root)
            self.assertIn("custom/my_op", loaded)
            self.assertTrue(any("bad.op.json" in e for e in errors))


if __name__ == '__main__':
    unittest.main()
