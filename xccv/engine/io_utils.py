"""通用小工具：JSON 读写、中文路径安全的图片读写、原子落盘。"""

import json
import logging
import os
from pathlib import Path

import cv2
import numpy as np

from . import image_limits

log = logging.getLogger(__name__)


def _atomic_write_text(path: Path, text: str) -> None:
    """原子落盘文本：先写 .part 临时文件再 os.replace——进程中断/断电
    不会留下半截文件（关键状态文件裸写在崩溃时直接损坏）。"""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def save_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        path, json.dumps(obj, ensure_ascii=False, indent=2))


def save_text_atomic(path, text: str) -> None:
    """原子落盘文本（非 JSON 状态文件同口径；父目录须已存在或调用方自建）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(path, text)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def imread_unicode(path, color: bool = True,
                   max_pixels: int | None = None) -> np.ndarray | None:
    """cv2.imread 在 Windows 中文路径下会失败，这里用 fromfile+imdecode 代替。

    解码前经 image_limits 读文件头做像素/体积检查（防解压炸弹）；超限
    按不可读返回 None（与 cv2.imread 失败同口径，调用方现有坏图分支生效）。
    color=False（灰度训练）：IMREAD_GRAYSCALE 解码后复制回 3 通道
    ——灰度信息保留、下游张量化/增强/骨干零改动（"灰度复制 3 通道"口径）。
    """
    try:
        image_limits.check_file(path, max_pixels=max_pixels)
    except image_limits.ImageLimitError as e:
        log.warning("图片超限跳过：%s（%s）", path, e)
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    if color:
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def list_images(root) -> list:
    """目录下全部图片（含子目录，按路径排序）；点开头的隐藏目录内的文件跳过。

    测试平台的文件树、批量推理与项目复盘共用同一扫描口径。
    """
    from .dataset.base import IMAGE_EXTS

    root = Path(root)
    if not root.is_dir():
        return []
    out = []
    for p in sorted(root.rglob("*")):
        try:
            ok = p.is_file()
        except OSError:
            ok = False
        if not ok or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if any(part.startswith(".") for part in p.relative_to(root).parts[:-1]):
            continue
        out.append(p)
    return out


def imwrite_unicode(path, image: np.ndarray) -> bool:
    """cv2.imwrite 在 Windows 中文路径下会失败，这里用 imencode+tofile 代替。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, image)
    if ok:
        buf.tofile(str(path))
    return bool(ok)

