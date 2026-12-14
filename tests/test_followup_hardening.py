"""追加问题批次回归：解码炸弹前置护栏 / 复盘逐图流式 / 服务准入有界等待。

全部后端用例（零 Qt），不依赖真实权重与 GPU。
"""

import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

from fastapi import HTTPException

from xccv.engine import image_limits


def _png_header(width: int, height: int) -> bytes:
    """构造只含合法 IHDR 的 PNG：PIL 能读尺寸，OpenCV 解码必失败。

    解压炸弹的真实形态是"小文件、巨大声明尺寸"；本夹具正是这一形态。
    """
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    chunk = (struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr
             + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF))

    def _chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    return sig + chunk + _chunk(b"IDAT", zlib.compress(b"\x00")) + _chunk(b"IEND", b"")


class ImageBombGuardTest(unittest.TestCase):
    """解码前像素/体积检查（不是解码后再比较）。"""

    def test_header_probe_reports_dimensions(self):
        data = _png_header(4000, 3000)
        self.assertEqual(image_limits.probe_size_bytes(data), (4000, 3000))

    def test_over_limit_bytes_rejected_before_decode(self):
        data = _png_header(8000, 8000)   # 64MP > 默认 50MP
        with self.assertRaises(image_limits.ImageLimitError):
            image_limits.check_bytes(data, max_pixels=50_000_000)

    def test_bomb_scale_header_rejected(self):
        data = _png_header(32000, 32000)   # 1.02G 像素：PIL 炸弹阈值亦会触发
        with self.assertRaises(image_limits.ImageLimitError):
            image_limits.check_bytes(data)

    def test_byte_size_limit(self):
        with self.assertRaises(image_limits.ImageLimitError):
            image_limits.check_bytes(b"x" * 128, max_pixels=50_000_000,
                                     max_bytes=64)

    def test_decode_image_413_without_calling_imdecode(self):
        from xccv.service.api import routes_infer

        data = _png_header(8000, 8000)
        with mock.patch.object(routes_infer.cv2, "imdecode",
                               side_effect=AssertionError("不应解码")), \
                self.assertRaises(HTTPException) as cm:
            routes_infer.decode_image(data, "bomb.png",
                                      max_pixels=50_000_000)
        self.assertEqual(cm.exception.status_code, 413)

    def test_imread_unicode_rejects_bomb_before_decode(self):
        from xccv.engine.io_utils import imread_unicode

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bomb.png"
            p.write_bytes(_png_header(32000, 32000))
            with mock.patch("xccv.engine.io_utils.cv2.imdecode",
                            side_effect=AssertionError("不应解码")):
                self.assertIsNone(imread_unicode(p))

    def test_labelme_keeps_pillow_bomb_guard(self):
        import PIL.Image

        import labelme.label_file  # noqa: F401  导入即检查模块级副作用
        self.assertIsNotNone(PIL.Image.MAX_IMAGE_PIXELS)


class ReviewStreamingTest(unittest.TestCase):
    """复盘 done 不再单行整包：逐图 result/stats 帧在 bridge 拼回。"""

    def _job(self):
        from xccv.bridge.handlers.review import _ReviewJob

        events = []

        class _Be:
            review = None
            _review_job = None

            @staticmethod
            def publish(name, data):
                events.append((name, data))

        be = _Be()
        job = _ReviewJob(be, Path("w.pt"), Path("ds"), Path("proj"),
                         0.25, 0.2)
        return job, be, events

    def test_frames_assemble_review_state(self):
        job, be, events = self._job()
        job._on_event({"event": "review_image",
                       "data": {"path": "a.png", "file": "a.png",
                                "detections": [{"score": 0.9,
                                                "label": "x"}]}})
        job._on_event({"event": "review_stats_row",
                       "data": {"path": "a.png", "gt": 1, "missed": 0,
                                "fp": 0, "dets": [[0.9, 10, 10, 5, 5]]}})
        job._on_event({"event": "done", "ok": True, "metrics": {
            "stats": {"task": "detection", "gt_available": True},
            "classes": ["x"], "weights": "w.pt", "conf": 0.25, "iou": 0.2}})

        self.assertIsNotNone(be.review)
        self.assertEqual(len(be.review.results), 1)
        self.assertEqual(be.review.by_path["a.png"]["path"], "a.png")
        self.assertEqual(be.review.stats["per_image"][0]["path"], "a.png")
        self.assertEqual(events[-1][0], "review.done")
        self.assertEqual(events[-1][1]["images"], 1)

    def test_legacy_metrics_payload_still_works(self):
        job, be, _ = self._job()
        job._on_event({"event": "done", "ok": True, "metrics": {
            "results": [{"path": "b.png", "detections": []}],
            "stats": {"task": "detection",
                      "per_image": [{"path": "b.png", "dets": []}]},
            "classes": [], "weights": "w.pt", "conf": 0.25, "iou": 0.2}})
        self.assertEqual(be.review.by_path["b.png"]["path"], "b.png")
        self.assertEqual(be.review.stats["per_image"][0]["path"], "b.png")
