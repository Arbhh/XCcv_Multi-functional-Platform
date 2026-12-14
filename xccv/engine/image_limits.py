"""解码前图像护栏：像素/体积上限（防解压炸弹）。

解压炸弹的形态是"几十 KB 压缩文件 → 数 GB 位图"，任何在 ``cv2.imdecode``
之后才比较宽高的检查都已经太晚。本模块只用 PIL 读取文件头拿尺寸（不触发
像素解码），在分配位图之前拒绝超限输入；PIL 自身的 DecompressionBomb
防护作为第二道（labelme 曾把 ``MAX_IMAGE_PIXELS`` 置 None，已恢复）。

上限口径：
- ``XCCV_MAX_IMAGE_PIXELS``（默认 50M，与服务默认 max_pixels 一致）；
- ``XCCV_MAX_IMAGE_BYTES``（默认 256MB；服务上传另有 100MB 上限）。
"""

from __future__ import annotations

import io
import os
from pathlib import Path

DEFAULT_MAX_PIXELS = 50_000_000
DEFAULT_MAX_BYTES = 256 * 1024 * 1024


class ImageLimitError(ValueError):
    """图像像素/体积超过安全上限（解码前拒绝）。"""


def env_max_pixels() -> int:
    """环境上限；0/负值/坏值一律回退默认（0 不作“拒绝一切”解）。"""
    try:
        v = int(os.environ.get("XCCV_MAX_IMAGE_PIXELS",
                               DEFAULT_MAX_PIXELS))
    except (TypeError, ValueError):
        return DEFAULT_MAX_PIXELS
    return v if v > 0 else DEFAULT_MAX_PIXELS


def env_max_bytes() -> int:
    try:
        return max(1, int(os.environ.get("XCCV_MAX_IMAGE_BYTES",
                                         DEFAULT_MAX_BYTES)))
    except (TypeError, ValueError):
        return DEFAULT_MAX_BYTES


def _limit_error(w: int, h: int, limit: int) -> ImageLimitError:
    return ImageLimitError(
        f"图片像素数 {int(w)}×{int(h)}（{w * h / 1e6:.1f}MP）"
        f"超过上限 {limit / 1e6:.1f}MP")


def _check_dims(w: int, h: int, limit: int) -> None:
    if int(limit) > 0 and int(w) * int(h) > int(limit):
        raise _limit_error(w, h, limit)


def probe_size_bytes(data: bytes) -> tuple[int, int] | None:
    """读文件头取 (宽, 高)；PIL 不可用/格式不识别返回 None。

    ``Image.open`` 只解析头（不 decode 像素）；PIL 炸弹阈值触发时抛
    DecompressionBombError，这里转成 ImageLimitError。
    """
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(io.BytesIO(data)) as im:
            # PIL im.size 恒为 (宽, 高) 二元组——显式取值（tuple(...) 生成器
            # 形态被推成 tuple[int, ...]，与返回契约 (宽, 高) 不符）
            return (int(im.size[0]), int(im.size[1]))
    except Image.DecompressionBombError as e:
        raise ImageLimitError("图片尺寸触发 Pillow 解压炸弹阈值") from e
    except Exception:   # noqa: BLE001 - 非图像/不支持格式交给 OpenCV 判错
        return None


def probe_size_file(path: str | Path) -> tuple[int, int] | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(path) as im:
            return (int(im.size[0]), int(im.size[1]))
    except Image.DecompressionBombError as e:
        raise ImageLimitError("图片尺寸触发 Pillow 解压炸弹阈值") from e
    except Exception:   # noqa: BLE001
        return None


def check_bytes(data: bytes, max_pixels: int | None = None,
                max_bytes: int | None = None) -> tuple[int, int] | None:
    """解码前检查字节流；超限抛 ImageLimitError。返回 (宽, 高) 或 None。"""
    limit_b = env_max_bytes() if max_bytes is None else int(max_bytes)
    if limit_b > 0 and len(data) > limit_b:
        raise ImageLimitError(
            f"图片字节数 {len(data) / 1024 / 1024:.1f}MB 超过上限 "
            f"{limit_b / 1024 / 1024:.1f}MB")
    size = probe_size_bytes(data)
    if size is not None:
        _check_dims(size[0], size[1],
                    env_max_pixels() if max_pixels is None else int(max_pixels))
    return size


def check_file(path: str | Path, max_pixels: int | None = None,
               max_bytes: int | None = None) -> tuple[int, int] | None:
    """解码前检查文件；超限抛 ImageLimitError。返回 (宽, 高) 或 None。"""
    p = Path(path)
    limit_b = env_max_bytes() if max_bytes is None else int(max_bytes)
    try:
        size_b = p.stat().st_size
    except OSError:
        return None
    if limit_b > 0 and size_b > limit_b:
        raise ImageLimitError(
            f"图片字节数 {size_b / 1024 / 1024:.1f}MB 超过上限 "
            f"{limit_b / 1024 / 1024:.1f}MB")
    size = probe_size_file(p)
    if size is not None:
        _check_dims(size[0], size[1],
                    env_max_pixels() if max_pixels is None else int(max_pixels))
    return size
