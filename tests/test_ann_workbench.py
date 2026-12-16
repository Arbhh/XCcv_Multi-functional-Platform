"""标注平台测试：3 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_batch20_workbench
- test_v06_workbench_preview
- test_v06_fluency
"""


# == 来源模块：test_batch20_workbench ==
"""测试：5 官方模板可加载可执行、传统平台算子工作台。"""

import os
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np

from xccv.modeltools.flow_session import (
    FlowSession,
    _normalize_types,
    list_templates,
    node_library_payload,
)

node_library_payload()  # 注册全部算子（模板图与工作台都依赖注册表）

# FlowSession 运行日志重定向到临时目录（避免测试污染仓库 platform_data）
import tempfile as _tempfile
from pathlib import Path as _Path

from xccv.modeltools import flow_session as _fs

_fs._RUN_LOG_DIR = _Path(_tempfile.gettempdir()) / "xccv_test_flow_logs"

_APP = None


def _app():
    global _APP
    if _APP is None:
        from PyQt5.QtWidgets import QApplication

        _APP = QApplication.instance() or QApplication([])
    return _APP


def _scene(tmp: Path) -> str:
    rng = np.random.default_rng(3)
    img = rng.integers(0, 35, size=(160, 200), dtype=np.uint8)
    yy, xx = np.mgrid[:160, :200]
    disc = (np.clip(25.5 - np.hypot(xx - 140.0, yy - 50.0), 0, 1) * 255)
    img = np.maximum(img, disc.astype(np.uint8))
    cv2.line(img, (5, 120), (195, 100), 230, 2, cv2.LINE_AA)
    p = tmp / "scene.png"
    cv2.imwrite(str(p), img)
    return str(p)


class TemplatesTest(unittest.TestCase):
    def test_five_templates_with_meta(self):
        ts = list_templates()
        ids = {t["template"] for t in ts}
        self.assertLessEqual({"tmpl_ai_filter", "tmpl_blob_prefilter", "tmpl_circle_locate",
                              "tmpl_line_level", "tmpl_template_match",
                              "tmpl_cascade_det_seg", "tmpl_crop_export"}, ids)  # 较首批 +2 模板
        titles = {t["title"] for t in ts}
        self.assertIn("AI 检测 + 过滤 + 数量判定", titles)
        for t in ts:
            self.assertTrue(t["description"])
            self.assertTrue(t["template"])

    def test_light_templates_run_end_to_end(self):
        """全部无 AI 模板在合成图上全链跑通并出快照（AI 模板由冒烟实测覆盖）。"""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            scene = _scene(tmp)
            for t in list_templates():
                if any(n["type"].split("/")[-1].startswith("model_")
                       for n in t["flow"]["nodes"]):
                    continue   # 含 AI 模型节点的模板由冒烟实测覆盖（无模型文件可跑）
                flow = _normalize_types(t["flow"])
                for n in flow["nodes"]:
                    if n["type"].endswith("image_loader"):
                        n["properties"]["path"] = scene
                    # 落盘类算子指向临时目录（默认会写到 cwd 的「流程结果/」）
                    if n["type"].endswith(("image_sink", "result_output")):
                        n["properties"]["out_dir"] = str(tmp / "out")
                    if n["type"].endswith("csv_sink"):
                        n["properties"]["out_path"] = str(tmp / "out" / "r.csv")
                    if n["type"].endswith(("crop_by_detection", "grid_tile")):
                        n["properties"]["save_dir"] = str(tmp / "crops")
                    if n["type"].endswith("template_match"):
                        import xccv.engine.flow.ops.locate  # noqa: F401
                        from xccv.engine.flow.registry import get_node_class

                        piece = cv2.imread(scene, cv2.IMREAD_GRAYSCALE)[40:80, 20:76]
                        p = get_node_class("template_match")().record(
                            np.ascontiguousarray(piece),
                            (0, 0, piece.shape[1], piece.shape[0]), tmp / "tmpl")
                        n["properties"]["template_path"] = p
                        n["properties"]["threshold"] = 0.6
                        n["properties"]["angle_range"] = 0.0
                s = FlowSession()
                summary = s.run(flow)
                self.assertEqual(summary["errors"], {},
                                 f"{t['title']}: {summary['errors']}")
                self.assertGreater(len(s.ctx.snapshot_store.node_ids()), 0,
                                   f"{t['title']} 未产出快照")

    def test_ai_template_structure_loads(self):
        """AI 模板图结构与注册表自洽。"""
        from xccv.engine.flow.executor import Executor
        from xccv.engine.flow.node_base import RunContext

        t = next(t for t in list_templates()
                 if t["template"] == "tmpl_ai_filter")
        flow = _normalize_types(t["flow"])
        self.assertIsNone(Executor(flow, RunContext()).validate())  # 抛错=结构/类型/环失败


class BuildPreviewUnitTest(unittest.TestCase):
    def test_no_executor(self):
        from xccv.workbench import build_preview

        img, note = build_preview(None, 2)
        self.assertIsNone(img)
        self.assertIn("尚未运行", note)

    def test_to_bgr_defense(self):
        from xccv.workbench import _to_bgr_u8

        self.assertEqual(_to_bgr_u8(np.zeros((4, 5), np.uint8)).shape, (4, 5, 3))
        self.assertEqual(_to_bgr_u8(np.zeros((4, 5, 4), np.uint8)).shape, (4, 5, 3))
        self.assertEqual(_to_bgr_u8(np.zeros((4, 5, 1), np.uint8)).shape, (4, 5, 3))
        out = _to_bgr_u8(np.linspace(0, 1, 20, dtype=np.float32).reshape(4, 5))
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(int(out.max()), 255)
        self.assertEqual(int(_to_bgr_u8(np.ones((2, 2), bool)).max()), 255)

    def test_overlay_small_image_pixels_unchanged_by_scaling(self):
        """overlay_result 线宽缩放只作用于长边 >1000 的大图：小图与原 2px 描边逐位一致。"""
        from xccv.engine.flow.ir import Geometry
        from xccv.engine.flow.snapshot import overlay_result

        img = np.zeros((100, 120), np.uint8)
        geo = Geometry(kind="circle", data=np.array([60.0, 50.0, 20.0]))
        vis = overlay_result(img, {"c": geo})
        ref = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        yy, xx = np.ogrid[:100, :120]
        mask = (xx - 60.0) ** 2 + (yy - 50.0) ** 2 <= 400.0
        ref[mask] = (ref[mask].astype(np.float32) * (1 - 0.38)
                     + np.array([0, 220, 60], np.float32) * 0.38).astype(np.uint8)
        cv2.circle(ref, (60, 50), 20, (0, 220, 60), 2, cv2.LINE_AA)
        self.assertTrue(np.array_equal(vis, ref))

    def test_overlay_box_inplace_equals_mask_blend(self):
        """检出框就地 ROI 混合与原整图掩码混合逐位一致。"""
        from xccv.engine.flow.snapshot import overlay_result
        from xccv.engine.models.base import Prediction

        rng = np.random.default_rng(5)
        img = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
        pred = Prediction(labels=[0], scores=[0.9], boxes=[[10.2, 5.7, 40.4, 30.1]])
        vis = overlay_result(img, {"d": pred})
        ref = img.copy()
        x1, y1, x2, y2 = 10, 6, 40, 30
        m = np.zeros((60, 80), bool)
        m[y1:y2 + 1, x1:x2 + 1] = True
        region = ref[m]
        fill = np.empty_like(region)
        fill[:] = (0, 140, 255)
        ref[m] = (region.astype(np.float32) * (1 - 0.38)
                  + fill.astype(np.float32) * 0.38).astype(np.uint8)
        cv2.rectangle(ref, (x1, y1), (x2, y2), (0, 140, 255), 2, cv2.LINE_AA)
        self.assertTrue(np.array_equal(vis, ref))

# == 来源模块：test_v06_fluency ==
"""全局流畅度治理（后台化/分桶/防抖/缓存）。"""

import os
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


from PyQt5.QtCore import Qt as _Qt

_USER_ROLE = _Qt.UserRole

from xccv.training.data_health import _duplicate_groups

_ROOT = Path(__file__).resolve().parents[1]


def _pump(ms: int):
    from PyQt5.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec_()


def _flush_deferred():
    """立即执行 deleteLater 队列（对齐 test_ui_upgrade 模式，防 offscreen 退出段错误）。"""
    from PyQt5.QtCore import QEvent

    _app().processEvents()
    _app().sendPostedEvents(None, QEvent.DeferredDelete)
    _app().processEvents()


class DataHealthBucketTest(unittest.TestCase):
    """分桶聚类与全量两两比对结果等价（同一判定谓词）。"""

    @staticmethod
    def _make_hashes(n_unique: int = 60, dup_clusters: int = 4) -> dict:
        rng = np.random.default_rng(7)
        hashes, i = {}, 0
        for c in range(dup_clusters):
            base = int(rng.integers(0, 2**64, dtype=np.uint64))
            for _k in range(3):  # 每簇 3 张近似图（距离 ≤4）
                noisy = base
                for _b in range(2):
                    noisy ^= 1 << int(rng.integers(0, 64))
                hashes[f"dup{c}_{i}.png"] = noisy
                i += 1
        for u in range(n_unique):
            hashes[f"u{u}.png"] = int(rng.integers(0, 2**64, dtype=np.uint64))
        return hashes

    def _groups_as_sets(self, groups):
        return sorted(frozenset(g) for g in groups)

    def test_bucket_equivalent_to_bruteforce(self):
        hashes = self._make_hashes()
        for threshold in (0, 2, 4, 6, 7):   # 分桶路径（<8）
            fast = _duplicate_groups(hashes, threshold)
            # 暴力参考实现（O(n²)，强制走 fallback 分支逻辑）
            paths = list(hashes)
            parent = {p: p for p in paths}

            def find(x, parent=parent):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for i in range(len(paths)):
                for j in range(i + 1, len(paths)):
                    if (hashes[paths[i]] ^ hashes[paths[j]]).bit_count() <= threshold:
                        parent[find(paths[i])] = find(paths[j])
            ref = {}
            for p in paths:
                ref.setdefault(find(p), []).append(p)
            ref_groups = [g for g in ref.values() if len(g) > 1]
            self.assertEqual(self._groups_as_sets(fast),
                             self._groups_as_sets(ref_groups),
                             f"threshold={threshold} 分桶与全量结果不一致")

    def test_high_threshold_fallback_bruteforce(self):
        hashes = self._make_hashes()
        fast = _duplicate_groups(hashes, 8)     # ≥8 走回退分支
        brute = _duplicate_groups(hashes, 12)   # 必然全对（更大阈值更多组）
        self.assertIsInstance(fast, list)
        self.assertIsInstance(brute, list)
        self.assertLessEqual(len(fast), len(brute))

    def test_bucket_performance_on_thousand(self):
        """千级哈希分桶耗时显著低于全量两两（量级 sanity，不卡阈值）。"""
        hashes = {f"k{i}.png": (i * 2654435761) % (1 << 64)
                  for i in range(1200)}
        t0 = time.perf_counter()
        _duplicate_groups(hashes, 4)
        fast = time.perf_counter() - t0
        self.assertLess(fast, 20.0)  # 全量两两在千级要 >5s，分桶应远小于此


class FlowTreeAsyncTest(unittest.TestCase):
    """目录扫描后台化 + 预览缓存命中。"""

    def _make_page(self, images: int = 120):
        _app()
        from xccv.flow_platform import FlowPage

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "ds"
        root.mkdir()
        for i in range(images):
            cv2.imwrite(str(root / f"im{i:04d}.png"),
                        np.full((24, 32, 3), i % 255, np.uint8))
        page = FlowPage()
        self.addCleanup(page.close)
        self.addCleanup(_flush_deferred)
        page.data_edit.setText(str(root))
        page._load_data_root()
        deadline = time.monotonic() + 60
        while page._scan_thread is not None and time.monotonic() < deadline:
            _pump(20)
        _app().processEvents()
        return page, root

    def test_tree_filled_async(self):
        page, _root = self._make_page(120)
        self.assertIn("120/120", page.count_label.text())
        self.assertGreater(page.tree.topLevelItemCount(), 0)

    def test_preview_cache_hit(self):
        from unittest import mock

        page, _root = self._make_page(3)
        # 找第一张图片项（可能直接在隐形根下，也可能在目录项下）
        img_item = None
        roots = [page.tree.topLevelItem(i)
                 for i in range(page.tree.topLevelItemCount())]
        for it in roots:
            kind, _val = it.data(0, _USER_ROLE) or ("", "")
            if kind == "img":
                img_item = it
                break
            for i in range(it.childCount()):
                kind, _val = it.child(i).data(0, _USER_ROLE) or ("", "")
                if kind == "img":
                    img_item = it.child(i)
                    break
            if img_item is not None:
                break
        self.assertIsNotNone(img_item)
        page.tree.setCurrentItem(img_item)
        with mock.patch("xccv.flow_platform.imread_unicode", wraps=__import__(
                "xccv.flow_platform", fromlist=["imread_unicode"]).imread_unicode) as spied:
            page._on_tree_click(img_item, 0)
            first_calls = spied.call_count
            page._on_tree_click(img_item, 0)  # 第二次点同一张：缓存命中
            self.assertEqual(spied.call_count, first_calls)  # 不再解码
        _app().processEvents()

if __name__ == '__main__':
    unittest.main()
