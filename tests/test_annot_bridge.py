"""Annotation bridge/store regression tests (pure file layer + contract)."""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from xccv.bridge import catalog
from xccv.bridge.errors import BridgeError
from xccv.bridge.handlers import annotate as annot_cmd


def _write_image(path: Path, w: int = 64, h: int = 48) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (w, h), (200, 120, 40)).save(path)


class _Be:
    host = "dev"

    def __init__(self):
        self.events = []

    def publish(self, name, data):
        self.events.append((name, data))


class AnnotStoreTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="xccv_annot_")
        self.root = Path(self._td.name) / "数据集"
        self.img = self.root / "压伤" / "a.png"
        _write_image(self.img)
        self.ok_img = self.root / "OK" / "good.png"
        _write_image(self.ok_img)
        self.be = _Be()

    def tearDown(self):
        self._td.cleanup()

    def test_list_dataset_reports_labeled_and_ok_badges(self):
        res = annot_cmd.annot_list(self.be, {"root": str(self.root)})
        files = {f["rel"]: f for f in res["files"]}
        self.assertEqual(set(files), {"OK/good.png", "压伤/a.png"})
        self.assertTrue(files["OK/good.png"]["ok"])
        self.assertFalse(files["压伤/a.png"]["ok"])
        self.assertFalse(files["压伤/a.png"]["labeled"])
        self.assertEqual(res["classes"], [])

    def test_list_missing_root_is_not_found(self):
        with self.assertRaises(BridgeError) as ctx:
            annot_cmd.annot_list(self.be, {"root": str(self.root / "nope")})
        self.assertEqual(ctx.exception.code, "not_found")

    def test_open_save_roundtrip_and_classes_sync(self):
        opened = annot_cmd.annot_open(self.be, {"root": str(self.root), "path": str(self.img)})
        self.assertEqual((opened["width"], opened["height"]), (64, 48))
        self.assertTrue(opened["data_url"].startswith("data:image/png;base64,"))
        self.assertEqual(opened["shapes"], [])
        shapes = [
            {"label": "划痕", "points": [[3, 4], [20, 18]], "shape_type": "rectangle"},
            {"label": "污渍", "points": [[1, 2], [10, 2], [10, 9]], "shape_type": "polygon"},
        ]
        saved = annot_cmd.annot_save(self.be, {"root": str(self.root), "path": str(self.img),
                                               "shapes": shapes, "classes": ["划痕"]})
        self.assertTrue(saved["ok"])
        self.assertGreater(saved["bytes"], 0)
        self.assertEqual(saved["classes"], ["划痕", "污渍"])
        self.assertEqual(self.be.events[-1][0], "annot.saved")

        json_path = self.img.with_suffix(".json")
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertIsNone(raw["imageData"])
        self.assertEqual(raw["imagePath"], "a.png")
        self.assertEqual((raw["imageWidth"], raw["imageHeight"]), (64, 48))
        self.assertEqual(raw["shapes"][0]["group_id"], None)
        self.assertEqual(raw["shapes"][1]["flags"], {})
        self.assertFalse(json_path.with_name(json_path.name + ".part").exists())

        classes_txt = (self.root / "classes.txt").read_text(encoding="utf-8")
        self.assertEqual(classes_txt, "划痕\n污渍\n")
        self.assertEqual((self.root / "label.txt").read_text(encoding="utf-8"), classes_txt)

        reopened = annot_cmd.annot_open(self.be, {"root": str(self.root), "path": str(self.img)})
        self.assertEqual(len(reopened["shapes"]), 2)
        self.assertEqual(reopened["shapes"][1]["label"], "污渍")
        self.assertEqual(reopened["classes"], ["划痕", "污渍"])

    def test_save_rejects_invalid_shapes(self):
        for shapes in (
            [{"label": "", "points": [[0, 0], [1, 1]], "shape_type": "rectangle"}],
            [{"label": "a", "points": [[0, 0]], "shape_type": "rectangle"}],
            [{"label": "a", "points": [[0, 0], [1, 1]], "shape_type": "polygon"}],
            [{"label": "a", "points": [[0, 0], [1, "x"]], "shape_type": "rectangle"}],
        ):
            with self.assertRaises(BridgeError) as ctx:
                annot_cmd.annot_save(self.be, {"root": str(self.root), "path": str(self.img),
                                               "shapes": shapes})
            self.assertEqual(ctx.exception.code, "bad_args")

    def test_open_corrupt_json_quarantines_backup(self):
        json_path = self.img.with_suffix(".json")
        json_path.write_text("{bad json", encoding="utf-8")
        opened = annot_cmd.annot_open(self.be, {"root": str(self.root), "path": str(self.img)})
        self.assertTrue(opened["corrupt"])
        self.assertEqual(opened["shapes"], [])
        backup = json_path.with_name(json_path.name + ".corrupt")
        self.assertTrue(backup.is_file())

    def test_classes_set_and_get(self):
        res = annot_cmd.annot_classes(self.be, {"root": str(self.root),
                                                "classes": ["b", "a", "b", " "]})
        self.assertEqual(res["classes"], ["a", "b"])
        got = annot_cmd.annot_classes(self.be, {"root": str(self.root)})
        self.assertEqual(got["classes"], ["a", "b"])

    def test_archive_moves_image_and_json(self):
        annot_cmd.annot_save(self.be, {"root": str(self.root), "path": str(self.img),
                                       "shapes": [{"label": "划痕", "points": [[1, 1], [5, 5]],
                                                   "shape_type": "rectangle"}]})
        res = annot_cmd.annot_archive(self.be, {"root": str(self.root), "path": str(self.img),
                                                "label": "划痕"})
        self.assertTrue(res["ok"] and res["moved"])
        dst = Path(res["path"])
        self.assertEqual(dst.parent.name, "划痕")
        self.assertTrue(dst.is_file())
        self.assertTrue(dst.with_suffix(".json").is_file())
        self.assertFalse(self.img.exists())
        with self.assertRaises(BridgeError):
            annot_cmd.annot_archive(self.be, {"root": str(self.root), "path": str(self.img),
                                              "label": "x"})
        _write_image(self.img)
        annot_cmd.annot_save(self.be, {"root": str(self.root), "path": str(self.img), "shapes": []})
        with self.assertRaises(BridgeError):
            annot_cmd.annot_archive(self.be, {"root": str(self.root), "path": str(self.img),
                                              "label": "划痕"})
        with self.assertRaises(BridgeError):
            annot_cmd.annot_archive(self.be, {"root": str(self.root), "path": str(self.img),
                                              "label": "a/b"})

    def test_ok_dir_renames_subfolder(self):
        res = annot_cmd.annot_ok_dir(self.be, {"root": str(self.root), "path": str(self.img)})
        self.assertTrue(res["renamed"])
        self.assertEqual(Path(res["dir"]).name, "良品")
        self.assertTrue(Path(res["dir"]).is_dir())
        self.assertFalse(self.img.exists())
        already = annot_cmd.annot_ok_dir(self.be, {"root": str(self.root),
                                                   "path": str(Path(res["dir"]) / "a.png")})
        self.assertFalse(already["renamed"])
        root_img = self.root / "root.png"
        _write_image(root_img)
        with self.assertRaises(BridgeError):
            annot_cmd.annot_ok_dir(self.be, {"root": str(self.root), "path": str(root_img)})

    def test_batch_cancel_idle_and_bad_folder(self):
        self.assertEqual(annot_cmd.anno_batch_cancel(self.be, {}), {"cancelled": False})
        with self.assertRaises(BridgeError) as ctx:
            annot_cmd.anno_batch_start(self.be, {"folder": str(self.root / "nope"),
                                                 "weights": "w.pt"})
        self.assertEqual(ctx.exception.code, "not_found")
        with self.assertRaises(BridgeError) as ctx:
            annot_cmd.anno_batch_start(self.be, {"folder": str(self.root), "weights": ""})
        self.assertEqual(ctx.exception.code, "bad_args")


class AnnotContentSemanticsTest(unittest.TestCase):
    """labeled 判定 / 空标注删除 / flags 保留 / linestrip+mask / label.txt / 合并标签 / 自然排序。"""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="xccv_annot_c_")
        self.root = Path(self._td.name) / "数据集"
        self.img = self.root / "压伤" / "a.png"
        _write_image(self.img)
        self.be = _Be()

    def tearDown(self):
        self._td.cleanup()

    def _list_labeled(self):
        res = annot_cmd.annot_list(self.be, {"root": str(self.root)})
        return {f["rel"]: f["labeled"] for f in res["files"]}

    def test_labeled_requires_json_content(self):
        json_path = self.img.with_suffix(".json")
        json_path.write_text(json.dumps({
            "version": "5.8.1", "flags": {}, "shapes": [],
            "imagePath": "a.png", "imageData": None,
            "imageHeight": 48, "imageWidth": 64,
        }), encoding="utf-8")
        self.assertFalse(self._list_labeled()["压伤/a.png"])
        json_path.write_text(json.dumps({
            "version": "5.8.1", "flags": {"reviewed": True}, "shapes": [],
            "imagePath": "a.png", "imageData": None,
            "imageHeight": 48, "imageWidth": 64,
        }), encoding="utf-8")
        self.assertTrue(self._list_labeled()["压伤/a.png"])
        json_path.unlink()
        annot_cmd.annot_save(self.be, {"root": str(self.root), "path": str(self.img),
                                       "shapes": [{"label": "划痕",
                                                   "points": [[1, 1], [5, 5]],
                                                   "shape_type": "rectangle"}]})
        self.assertTrue(self._list_labeled()["压伤/a.png"])

    def test_save_empty_shapes_removes_json(self):
        annot_cmd.annot_save(self.be, {"root": str(self.root), "path": str(self.img),
                                       "shapes": [{"label": "划痕",
                                                   "points": [[1, 1], [5, 5]],
                                                   "shape_type": "rectangle"}]})
        self.assertTrue(self.img.with_suffix(".json").is_file())
        result = annot_cmd.annot_save(self.be, {"root": str(self.root),
                                                "path": str(self.img), "shapes": []})
        self.assertTrue(result["deleted"])
        self.assertFalse(result["labeled"])
        self.assertFalse(self.img.with_suffix(".json").exists())
        self.assertEqual(self.be.events[-1], ("annot.saved",
                                              {"path": str(self.img), "mtime": 0.0,
                                               "labeled": False}))
        self.assertFalse(self._list_labeled()["压伤/a.png"])

    def test_flags_and_other_data_roundtrip(self):
        annot_cmd.annot_save(self.be, {"root": str(self.root), "path": str(self.img),
                                       "shapes": [], "flags": {"reviewed": True},
                                       "other_data": {"customKey": "v1"}})
        raw = json.loads(self.img.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(raw["flags"], {"reviewed": True})
        self.assertEqual(raw.get("customKey"), "v1")
        opened = annot_cmd.annot_open(self.be, {"root": str(self.root),
                                                "path": str(self.img)})
        self.assertEqual(opened["flags"], {"reviewed": True})
        self.assertEqual(opened["other_data"], {"customKey": "v1"})
        self.assertTrue(opened["labeled"])

    def test_linestrip_and_mask_shapes_accepted(self):
        annot_cmd.annot_save(self.be, {"root": str(self.root), "path": str(self.img),
                                       "shapes": [
                                           {"label": "折线", "shape_type": "linestrip",
                                            "points": [[1, 1], [2, 2], [3, 3]]},
                                           {"label": "掩码", "shape_type": "mask",
                                            "points": [], "mask": "b64png"},
                                       ]})
        opened = annot_cmd.annot_open(self.be, {"root": str(self.root),
                                                "path": str(self.img)})
        types = [s["shape_type"] for s in opened["shapes"]]
        self.assertEqual(types, ["linestrip", "mask"])
        self.assertEqual(opened["shapes"][1]["mask"], "b64png")

    def test_circle_line_polygon_roundtrip(self):
        shapes = [
            {"label": "圆", "shape_type": "circle", "points": [[10, 12], [20, 12]]},
            {"label": "线", "shape_type": "line", "points": [[0, 0], [48, 36]]},
            {"label": "多边形", "shape_type": "polygon",
             "points": [[1, 1], [20, 1], [20, 20]]},
        ]
        annot_cmd.annot_save(self.be, {"root": str(self.root), "path": str(self.img),
                                       "shapes": shapes})
        opened = annot_cmd.annot_open(self.be, {"root": str(self.root),
                                                "path": str(self.img)})
        got = [(s["label"], s["shape_type"], s["points"]) for s in opened["shapes"]]
        self.assertEqual(got, [
            ("圆", "circle", [[10, 12], [20, 12]]),
            ("线", "line", [[0, 0], [48, 36]]),
            ("多边形", "polygon", [[1, 1], [20, 1], [20, 20]]),
        ])
        raw = json.loads(self.img.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(raw["shapes"][0]["shape_type"], "circle")
        self.assertEqual(raw["shapes"][1]["shape_type"], "line")

    def test_label_txt_read_without_classes_txt(self):
        (self.root / "label.txt").write_text("毛丝\n黑点\n", encoding="utf-8")
        res = annot_cmd.annot_list(self.be, {"root": str(self.root)})
        self.assertEqual(res["classes"], ["毛丝", "黑点"])
        opened = annot_cmd.annot_open(self.be, {"root": str(self.root),
                                                "path": str(self.img)})
        self.assertEqual(opened["classes"], ["毛丝", "黑点"])

    def test_open_merges_shape_labels_into_classes(self):
        (self.root / "classes.txt").write_text("划痕\n", encoding="utf-8")
        annot_cmd.annot_save(self.be, {"root": str(self.root), "path": str(self.img),
                                       "shapes": [{"label": "黑点",
                                                   "points": [[1, 1], [5, 5]],
                                                   "shape_type": "rectangle"}],
                                       "classes": ["划痕"]})
        opened = annot_cmd.annot_open(self.be, {"root": str(self.root),
                                                "path": str(self.img)})
        self.assertEqual(opened["classes"], ["划痕", "黑点"])

    def test_list_dataset_natural_sort(self):
        for name in ("a10.png", "a2.png", "a1.png"):
            _write_image(self.root / "序" / name)
        rels = [f["rel"] for f in annot_cmd.annot_list(
            self.be, {"root": str(self.root)})["files"]]
        self.assertEqual(rels, ["压伤/a.png", "序/a1.png", "序/a2.png",
                                "序/a10.png"])


class AnnotPrefsAndAiTest(unittest.TestCase):
    """Annotator prefs bridge, SAM param updates and smart-single validation."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="xccv_annot_ai_")
        self.root = Path(self._td.name)
        self.be = _Be()

    def tearDown(self):
        self._td.cleanup()

    def test_prefs_roundtrip_and_merge(self):
        from unittest import mock

        with mock.patch.object(annot_cmd, "app_root", return_value=self.root):
            self.assertEqual(annot_cmd.annot_prefs_get(self.be, {})["prefs"], {})
            res = annot_cmd.annot_prefs_set(
                self.be, {"prefs": {"keybindings": {"tool.rect": "r"}}})
            self.assertEqual(res["prefs"]["keybindings"]["tool.rect"], "r")
            res2 = annot_cmd.annot_prefs_set(
                self.be, {"prefs": {"ai": {"model": "Sam2 (balanced)"}}})
            self.assertEqual(res2["prefs"]["keybindings"]["tool.rect"], "r")
            self.assertEqual(res2["prefs"]["ai"]["model"], "Sam2 (balanced)")
            self.assertTrue(
                (self.root / "platform_data" / "annot_prefs.json").is_file())

    def test_prefs_set_rejects_non_dict(self):
        with self.assertRaises(BridgeError) as ctx:
            annot_cmd.annot_prefs_set(self.be, {"prefs": []})
        self.assertEqual(ctx.exception.code, "bad_args")

    def test_sam_params_get_and_update(self):
        from xccv.annotation import ai_assist

        before = ai_assist.get_params()
        try:
            self.assertIn("params", annot_cmd.sam_params(self.be, {}))
            res = annot_cmd.sam_params(self.be, {
                "pick": "anchor", "device": "cpu",
                "half": False, "mask_threshold": 0.5})
            self.assertEqual(res["params"]["pick"], "anchor")
            self.assertEqual(res["params"]["device"], "cpu")
            self.assertFalse(res["params"]["half"])
            self.assertEqual(res["params"]["mask_threshold"], 0.5)
        finally:
            ai_assist.set_params(**{k: before.get(k)
                                    for k in annot_cmd._SAM_PARAM_KEYS})
        for bad in ({"device": "tpu"}, {"pick": "weird"},
                    {"half": "yes"}):
            with self.assertRaises(BridgeError) as ctx:
                annot_cmd.sam_params(self.be, bad)
            self.assertEqual(ctx.exception.code, "bad_args")

    def test_smart_single_validation(self):
        with self.assertRaises(BridgeError) as ctx:
            annot_cmd.annot_smart_single(
                self.be, {"path": str(self.root / "missing.png"),
                          "weights": "w.pt"})
        self.assertEqual(ctx.exception.code, "not_found")
        img = self.root / "a.png"
        _write_image(img)
        with self.assertRaises(BridgeError) as ctx:
            annot_cmd.annot_smart_single(
                self.be, {"path": str(img), "weights": str(self.root / "nope.pt")})
        self.assertEqual(ctx.exception.code, "not_found")
        with self.assertRaises(BridgeError) as ctx:
            annot_cmd.annot_smart_single(
                self.be, {"path": str(img), "weights": str(img)})
        self.assertEqual(ctx.exception.code, "unsupported")

    def test_sam_encode_downloads_missing_weight_then_encodes(self):
        """缺失权重先经统一下载器补齐（sam.progress 进度），再编码返回 token。"""
        from types import SimpleNamespace
        from unittest import mock

        from xccv.annotation import ai_assist, sam_session

        img = self.root / "frame.png"
        _write_image(img)
        sam_dir = self.root / "weights" / "sam"
        seen = {}

        def _fake_download(m, notify=None):
            seen["file"] = m["file"]
            sam_dir.mkdir(parents=True, exist_ok=True)
            if notify is not None:
                notify("正在下载", 0.25)
                notify("正在下载", 1.0)
            (sam_dir / m["file"]).write_bytes(b"pt")

        def _fake_encode(name, rgb):
            seen["model"] = name
            seen["rgb_shape"] = tuple(rgb.shape)
            return SimpleNamespace(meta={"seq": 7, "gen": 2})

        with mock.patch.object(ai_assist, "_WEIGHTS_DIR", sam_dir), \
                mock.patch.object(ai_assist, "_ensure_sam_files", _fake_download), \
                mock.patch.object(sam_session, "remote_encode_image", _fake_encode):
            res = annot_cmd.sam_encode(
                self.be, {"path": str(img), "model": "Sam2 (balanced)"})
        self.assertEqual(seen["file"], "sam2.1_t.pt")
        self.assertEqual(seen["model"], "Sam2 (balanced)")
        self.assertEqual(seen["rgb_shape"], (48, 64, 3))
        self.assertTrue(res["token"].startswith("Sam2 (balanced)#7#2#"))
        progress = [d for n, d in self.be.events if n == "sam.progress"]
        self.assertEqual([p["frac"] for p in progress], [0.25, 1.0])
        self.assertTrue(all(p["model"] == "Sam2 (balanced)" for p in progress))
        self.assertEqual(self.be.events[-1][0], "sam.ready")

    def test_sam_encode_weight_download_failure_raises(self):
        from unittest import mock

        from xccv.annotation import ai_assist

        img = self.root / "frame.png"
        _write_image(img)
        sam_dir = self.root / "weights_missing" / "sam"
        with mock.patch.object(ai_assist, "_WEIGHTS_DIR", sam_dir):
            entry = next(m for m in ai_assist.available_models()
                         if m["name"] == "Sam2 (balanced)")
        self.assertFalse(entry["available"])
        self.assertIn("自动下载", entry["message"])
        with (
            mock.patch.object(ai_assist, "_WEIGHTS_DIR", sam_dir),
            mock.patch.object(ai_assist, "_ensure_sam_files",
                              lambda m, notify=None: None),
            self.assertRaises(BridgeError) as ctx,
        ):
            annot_cmd.sam_encode(
                self.be, {"path": str(img), "model": "Sam2 (balanced)"})
        self.assertEqual(ctx.exception.code, "unsupported")
        self.assertIn("下载失败", str(ctx.exception))

    def test_ai_mask_polygons_largest_and_simplify(self):
        import importlib.util

        if importlib.util.find_spec("cv2") is None \
                or importlib.util.find_spec("numpy") is None:
            self.skipTest("cv2/numpy unavailable")
        import numpy as np

        from xccv.annotation import auto_annotate

        mask = np.zeros((40, 60), dtype=bool)
        mask[2:18, 2:18] = True
        mask[24:38, 30:58] = True
        one = auto_annotate.mask_to_polygons_ai(mask, largest_only=True)
        self.assertEqual(len(one), 1)
        xs = [p[0] for p in one[0]]
        self.assertGreaterEqual(min(xs), 28)
        self.assertLessEqual(max(xs), 59)
        both = auto_annotate.mask_to_polygons_ai(mask, largest_only=False)
        self.assertGreaterEqual(len(both), 2)
        small = auto_annotate.mask_to_polygons_ai(
            mask, largest_only=True, max_points=4, tolerance=0.004)
        self.assertGreaterEqual(len(small), 1)
        self.assertLessEqual(len(small[0]), 6)
        self.assertEqual(
            auto_annotate.mask_to_polygons_ai(np.zeros((8, 8), dtype=bool)), [])

    def test_payload_to_shapes_detection_and_mask(self):
        import base64
        import importlib.util

        if importlib.util.find_spec("numpy") is None \
                or importlib.util.find_spec("cv2") is None:
            self.skipTest("cv2/numpy unavailable")
        import numpy as np

        from xccv.annotation import auto_annotate

        payload = {"classes": ["划痕", "污渍"], "boxes": [[1, 2, 20, 18]],
                   "scores": [0.8], "labels": [0], "masks": None}
        shapes = auto_annotate.payload_to_shapes(payload)
        self.assertEqual(shapes[0]["shape_type"], "rectangle")
        self.assertEqual(shapes[0]["label"], "划痕")
        mask = np.zeros((12, 14), dtype=bool)
        mask[2:9, 3:11] = True
        packed = base64.b64encode(
            np.packbits(mask, bitorder="big").tobytes()).decode("ascii")
        payload["masks"] = [{"h": 12, "w": 14, "b64": packed}]
        shapes2 = auto_annotate.payload_to_shapes(payload)
        self.assertEqual(shapes2[0]["shape_type"], "polygon")
        self.assertGreaterEqual(len(shapes2[0]["points"]), 3)

    def test_sam_request_png_preserves_rgb_channel_order(self):
        import base64
        import importlib.util

        if importlib.util.find_spec("numpy") is None \
                or importlib.util.find_spec("cv2") is None:
            self.skipTest("cv2/numpy unavailable")
        import cv2
        import numpy as np

        from xccv.annotation import sam_session, sam_worker

        rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        rgb[0, 0] = [255, 0, 0]
        png = base64.b64decode(sam_session._png_b64(rgb))
        decoded = cv2.imdecode(np.frombuffer(png, dtype=np.uint8),
                               cv2.IMREAD_UNCHANGED)
        out = sam_worker._to_rgb(decoded)
        self.assertEqual(out[0, 0].tolist(), [255, 0, 0])
        self.assertEqual(out[1, 1].tolist(), [0, 0, 0])


class AnnotContractTest(unittest.TestCase):
    def test_commands_registered_and_in_snapshot(self):
        names = [s.name for s in catalog.all_specs()]
        for expected in ("annot.list", "annot.open", "annot.save", "annot.classes",
                         "annot.archive", "annot.ok_dir", "annot.prefs_get",
                         "annot.prefs_set", "annot.smart_single", "sam.models",
                         "sam.encode", "sam.decode", "sam.params",
                         "anno.batch_start", "anno.batch_cancel"):
            self.assertIn(expected, names)
        snap = json.loads((REPO / "xccv" / "webapp" / "src" / "bridge"
                           / "commands.json").read_text(encoding="utf-8"))
        snap_names = {s["name"] for s in snap}
        self.assertTrue(set(names) == snap_names)

    def test_pure_layers_do_not_import_qt_torch_or_labelme(self):
        for rel in ("xccv/annotation/annot_store.py",
                    "xccv/bridge/handlers/annotate.py"):
            tree = ast.parse((REPO / rel).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                        else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
                for mod in mods:
                    low = mod.lower()
                    self.assertNotIn("pyqt5", low, f"{rel}: {mod}")
                    self.assertNotIn("labelme", low, f"{rel}: {mod}")
                    self.assertNotEqual(mod, "torch", f"{rel}: {mod}")

    def test_sam_models_command_shape(self):
        be = _Be()
        res = annot_cmd.sam_models(be, {})
        self.assertIn("models", res)
        self.assertIn(res["backend"], ("worker", "direct"))
        self.assertTrue(all("name" in m and "available" in m for m in res["models"]))
        self.assertEqual(be.events[-1][0], "sam.backend_changed")

    def test_standalone_web_window_entry_wiring(self):
        """标注平台单开窗口：launcher/run 指向 Web 承载窗，Qt 旧入口降级为 *_qt 回退。"""
        import importlib.util

        from xccv import launcher, platform_entry

        self.assertEqual(launcher.PLATFORMS["annotation"][1],
                         "xccv.annotation.annotator_web_window")
        self.assertEqual(launcher.PLATFORMS["annotation_qt"][1],
                         "xccv.annotation.annotator_window")
        self.assertIn("annotation", platform_entry._WEB_SHELL_KEYS)
        spec = importlib.util.spec_from_file_location("xccv_run_check", REPO / "run.py")
        run_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run_mod)
        self.assertEqual(run_mod.PLATFORMS["annotation"],
                         "xccv.annotation.annotator_web_window")
        self.assertEqual(run_mod.PLATFORMS["annotation_qt"],
                         "xccv.annotation.annotator_window")
        # Web 为唯一用户入口：启动脚本与前端源码不得引用 Qt 入口/隐藏回退键
        run_bat = (REPO / "scripts" / "run_annotation.bat").read_text(encoding="utf-8")
        self.assertIn("run.py annotation", run_bat)
        self.assertNotIn("annotation_qt", run_bat)
        dev_bat = REPO / "scripts" / "运行标注平台.bat"
        if dev_bat.is_file():  # 开发机中文快捷脚本不随开源树分发
            dev_text = dev_bat.read_text(encoding="utf-8")
            self.assertIn("xccv.annotation.annotator_web_window", dev_text)
            self.assertNotIn("xccv.annotation.annotator_window", dev_text)
        webapp_src = REPO / "xccv" / "webapp" / "src"
        for path in webapp_src.rglob("*"):
            if path.suffix not in (".ts", ".tsx", ".json") or not path.is_file():
                continue
            self.assertNotIn("annotation_qt", path.read_text(encoding="utf-8"),
                             f"前端不得引用隐藏 Qt 回退键：{path.relative_to(REPO)}")
        meta = (webapp_src / "pages" / "annotate" / "index.ts").read_text(
            encoding="utf-8")
        self.assertIn("launchKey: 'annotation'", meta)

    def test_web_window_source_contract(self):
        src = (REPO / "xccv" / "annotation" / "annotator_web_window.py").read_text(
            encoding="utf-8")
        for frag in ("WebShellMixin", "install_common_gui", "_init_web_shell(",
                     "route=annotate", 'early_splash("annotation"',
                     "annot.open_dir", "AnnotatorWebWindow"):
            self.assertIn(frag, src)
        self.assertNotIn("setWebChannel", src)

    def test_webapp_standalone_mount_without_main_nav(self):
        app_src = (REPO / "xccv" / "webapp" / "src" / "App.tsx").read_text(encoding="utf-8")
        self.assertIn("mainRoutes = ['', 'deploy', 'workbench', 'flow']", app_src)
        self.assertNotIn("home.nav.annotate", app_src)
        self.assertIn("routeForRender === 'annotate'", app_src)
        home_src = (REPO / "xccv" / "webapp" / "src" / "pages" / "home" / "HomePage.tsx")
        text = home_src.read_text(encoding="utf-8")
        self.assertNotIn("onNavigate", text)
        self.assertIn("onClick={() => onLaunch(c.key)}", text)


if __name__ == "__main__":
    unittest.main()
