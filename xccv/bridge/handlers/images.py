"""图片读取命令：本地图片 → data URL（页面画布/缩略图的数据来源）。"""

import base64
import logging
import threading
from collections import OrderedDict
from pathlib import Path

from ...engine.io_utils import imread_unicode
from ..catalog import command
from ..errors import BridgeError

log = logging.getLogger(__name__)

_CACHE_CAP = 1500          # 缩略图缓存条数上限（每条数 KB 量级）
_CACHE_LOCK = threading.Lock()
_CACHE: "OrderedDict" = OrderedDict()


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def _cached(key):
    with _CACHE_LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    return None


def _remember(key, value) -> None:
    with _CACHE_LOCK:
        _CACHE[key] = value
        while len(_CACHE) > _CACHE_CAP:
            _CACHE.popitem(last=False)


@command("image.load", required=("path",), optional=("max_side", "quality"),
         desc="读取图片为 data URL；max_side 限制长边（缩略图，带缓存），0=原尺寸")
def image_load(be, args):
    import cv2

    path = Path(str(args.get("path") or ""))
    if not path.is_file():
        raise BridgeError("not_found", f"图片不存在：{path}")
    max_side = max(0, int(args.get("max_side") or 0))
    quality = min(100, max(30, int(args.get("quality") or 85)))
    key = None
    if max_side > 0:
        try:
            stat = path.stat()
            key = (str(path), stat.st_mtime_ns, stat.st_size, max_side, quality)
        except OSError:
            key = None
        hit = _cached(key) if key else None
        if hit is not None:
            return hit
    img = imread_unicode(path)
    if img is None:
        raise BridgeError("not_found", f"无法读取图片：{path}")
    h, w = img.shape[:2]
    if max_side and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(img, (max(1, round(w * scale)),
                               max(1, round(h * scale))),
                         interpolation=cv2.INTER_AREA)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise BridgeError("internal", f"图片编码失败：{path.name}")
    data = {
        "path": str(path),
        "data_url": "data:image/jpeg;base64,"
                    + base64.b64encode(buf.tobytes()).decode("ascii"),
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "orig_width": int(w),
        "orig_height": int(h),
    }
    if key:
        _remember(key, data)
    return data
