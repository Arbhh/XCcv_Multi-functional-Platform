"""通用小工具：JSON 读写、中文路径安全的图片读写、原子落盘。"""

import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from . import image_limits

log = logging.getLogger(__name__)


def _atomic_write_text(path: Path, text: str) -> None:
    """原子落盘文本：先写 .part 临时文件再 os.replace——进程中断/断电
    不会留下半截文件（关键状态文件裸写在崩溃时直接损坏）。

    临时名含进程/线程/随机段且以 O_EXCL 创建：同进程多线程写同一目标
    不会互相覆盖临时文件（旧实现固定 pid 后缀，并发下大量 FileNotFoundError）。
    """
    path = Path(path)
    tmp = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.part")
    fd = None
    try:
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fd = None
            fh.write(text)
        # Windows 下并发 os.replace 同一目标可能瞬时拒绝访问（共享冲突），
        # 短暂重试即可；POSIX 为原子重命名无需重试。
        for attempt in range(100):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 99:
                    raise
                time.sleep(0.01)
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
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


def iter_files(root, *, skip_hidden_files: bool = True,
               skip_hidden_dirs: bool = False):
    """深度优先枚举目录文件；目录连接点/符号链接目录不跟随（防环悬挂）。

    需求：数据集根若误含目录连接点（Windows junction，如 pnpm 的
    node_modules 链接网）或符号链接目录，无界 rglob 会成环悬挂。
    实现：os.scandir 手工深度优先，凡带 reparse point 的目录一律不下钻。
    使用：数据集扫描/指纹、图片清单、标注配对扫描的统一遍历入口。
    """
    root = Path(root)
    if not root.is_dir():
        return
    stack = [root]
    while stack:
        try:
            entries = list(os.scandir(stack.pop()))
        except OSError:
            continue
        for e in entries:
            try:
                if e.is_dir(follow_symlinks=False):
                    if skip_hidden_dirs and e.name.startswith("."):
                        continue
                    st = e.stat(follow_symlinks=False)
                    if getattr(st, "st_file_attributes", 0) & 0x400 \
                            or e.is_symlink():
                        continue
                    stack.append(Path(e.path))
                elif e.is_file(follow_symlinks=False):
                    if skip_hidden_files and e.name.startswith("."):
                        continue
                    yield Path(e.path)
            except OSError:
                continue


def list_images(root) -> list:
    """目录下全部图片（含子目录，按路径排序）；点开头的隐藏目录内的文件跳过。

    测试平台的文件树、批量推理与项目复盘共用同一扫描口径。
    """
    from .dataset.base import IMAGE_EXTS

    root = Path(root)
    if not root.is_dir():
        return []
    out = []
    for p in sorted(iter_files(root, skip_hidden_files=False,
                               skip_hidden_dirs=True)):
        if p.suffix.lower() not in IMAGE_EXTS:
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

