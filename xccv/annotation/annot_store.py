"""Pure file layer: dataset scanning, labelme-compatible JSON I/O, class sync, archive and OK folders.

Independent implementation (zero Qt, no labelme import) for the annot.* bridge commands:
- images live next to a same-named .json; JSON follows the labelme-compatible shape (imageData=null);
- "labeled" means the sidecar JSON carries shapes or any true image-level flag (empty JSON does not count);
- saving an empty annotation removes the sidecar JSON, matching the desktop annotator;
- atomic save (.part -> replace) and classes.txt / label.txt synchronization;
- image-level flags and unknown top-level JSON fields round-trip untouched;
- shape types cover rectangle / polygon / circle / point / line / linestrip / mask;
- OK/negative folder semantics reuse the training-side NEGATIVE_DIR_NAMES check lazily.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
from pathlib import Path

from ..i18n import tr

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}
_SHAPE_TYPES = frozenset({"rectangle", "polygon", "circle", "point", "line",
                          "linestrip", "mask"})
_SHAPE_KEYS = ("label", "points", "group_id", "shape_type", "flags",
               "description", "mask")
_TOP_KNOWN = frozenset({"version", "flags", "shapes", "imagePath", "imageData",
                        "imageHeight", "imageWidth"})
_LABEL_VERSION = "5.8.1"
_NUM_SPLIT = re.compile(r"(\d+)")
# (mtime_ns, size, has_content) cache for the labeled probe, invalidated on save/delete.
_CONTENT_CACHE: dict = {}
_CONTENT_CACHE_CAP = 4096


def _ok_dir_checker():
    """Lazily reuse the training-side predicate so OK folder semantics stay single-source."""
    from ..engine.dataset.reader import is_negative_dir_name

    return is_negative_dir_name


def _file_mime(path: Path) -> str:
    return _MIME.get(path.suffix.lower(), "image/jpeg")


def _atomic_write_text(path: Path, text: str) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8")
    os.replace(part, path)


def _natural_key(text: str) -> list:
    """Numeric-aware sort key so 2.jpg sorts before 10.jpg (desktop order)."""
    return [int(part) if part.isdigit() else part.lower()
            for part in _NUM_SPLIT.split(text)]


def _label_file_has_content(label_file: Path) -> bool:
    """A sidecar counts as labeled only with non-empty shapes or any true flag."""
    try:
        st = label_file.stat()
    except OSError:
        return False
    key = str(label_file)
    cached = _CONTENT_CACHE.get(key)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    has = False
    try:
        data = json.loads(label_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict):
        shapes = data.get("shapes")
        if isinstance(shapes, list) and shapes:
            has = True
        else:
            flags = data.get("flags")
            if isinstance(flags, dict) and any(bool(v) for v in flags.values()):
                has = True
    _CONTENT_CACHE.pop(key, None)
    _CONTENT_CACHE[key] = (st.st_mtime_ns, st.st_size, has)
    while len(_CONTENT_CACHE) > _CONTENT_CACHE_CAP:
        _CONTENT_CACHE.pop(next(iter(_CONTENT_CACHE)))
    return has


def list_dataset(root: str | Path) -> list:
    """Recursively scan images and return [{path, name, rel, labeled, ok}] in natural rel order."""
    root_p = Path(root)
    if not root_p.is_dir():
        raise ValueError(tr("数据集目录不存在"))
    is_ok_dir = _ok_dir_checker()
    out: list[dict] = []
    for img in root_p.rglob("*"):
        if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
            continue
        parts = img.relative_to(root_p).parts
        if any(part.startswith(".") for part in parts[:-1]):
            continue
        out.append({
            "path": str(img),
            "name": img.name,
            "rel": "/".join(parts),
            "labeled": _label_file_has_content(img.with_suffix(".json")),
            "ok": any(is_ok_dir(part) for part in parts[:-1]),
        })
    out.sort(key=lambda item: _natural_key(item["rel"]))
    return out


def read_labels(root: str | Path) -> list:
    """Read classes.txt and label.txt merged (classes.txt rows first, order preserved)."""
    labels: list = []
    for name in ("classes.txt", "label.txt"):
        txt = Path(root) / name
        if not txt.is_file():
            continue
        try:
            lines = txt.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            label = line.strip()
            if label and label not in labels:
                labels.append(label)
    return labels


def read_classes(root: str | Path) -> list:
    """Backwards-compatible alias: merged class list from classes.txt + label.txt."""
    return read_labels(root)


def _sync_classes(root: Path, labels) -> list:
    """Merge existing classes with the given labels, sort, and write classes.txt / label.txt."""
    classes = read_labels(root)
    for raw in labels:
        label = str(raw).strip()
        if label and label not in classes:
            classes.append(label)
    classes = sorted(set(classes))
    if classes:
        root.mkdir(parents=True, exist_ok=True)
        content = "\n".join(classes) + "\n"
        _atomic_write_text(root / "classes.txt", content)
        _atomic_write_text(root / "label.txt", content)
    return classes


def set_classes(root: str | Path, classes) -> dict:
    """Replace the class list (sorted, de-duplicated) in classes.txt and label.txt."""
    if not isinstance(classes, (list, tuple)):
        raise TypeError(tr("类别表格式不合法"))
    root_p = Path(root)
    clean = sorted({str(c).strip() for c in classes if str(c).strip()})
    root_p.mkdir(parents=True, exist_ok=True)
    content = ("\n".join(clean) + "\n") if clean else ""
    _atomic_write_text(root_p / "classes.txt", content)
    _atomic_write_text(root_p / "label.txt", content)
    return {"ok": True, "classes": clean}


def _normalize_shape(raw, index: int) -> dict:
    if not isinstance(raw, dict):
        raise TypeError(tr("形状数据格式不合法"))
    label = str(raw.get("label") or "").strip()
    if not label:
        raise ValueError(tr("形状缺少类别名"))
    points = raw.get("points")
    if not isinstance(points, (list, tuple)):
        points = []
    out_points = []
    for pt in points:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError(tr("形状坐标点无效"))
        x, y = pt[0], pt[1]
        if isinstance(x, bool) or isinstance(y, bool) \
                or not isinstance(x, (int, float)) or not isinstance(y, (int, float)) \
                or not (math.isfinite(float(x)) and math.isfinite(float(y))):
            raise ValueError(tr("形状坐标点无效"))
        out_points.append([x, y])
    shape_type = str(raw.get("shape_type") or "polygon")
    if shape_type not in _SHAPE_TYPES:
        raise ValueError(tr("形状类型不受支持"))
    has_mask = bool(raw.get("mask"))
    if shape_type == "rectangle" and len(out_points) != 2:
        raise ValueError(tr("矩形须为 2 个角点"))
    if shape_type == "polygon" and len(out_points) < 3:
        raise ValueError(tr("多边形须至少 3 个顶点"))
    if shape_type == "circle" and len(out_points) != 2:
        raise ValueError(tr("圆形须为圆心与半径点"))
    if shape_type == "line" and len(out_points) < 2:
        raise ValueError(tr("直线须至少 2 个点"))
    if shape_type == "linestrip" and len(out_points) < 2:
        raise ValueError(tr("折线须至少 2 个点"))
    if shape_type == "point" and len(out_points) != 1:
        raise ValueError(tr("点形状须为 1 个点"))
    if shape_type == "mask" and not has_mask and len(out_points) < 3:
        raise ValueError(tr("掩码形状须带掩码数据或顶点"))
    flags = raw.get("flags")
    out = {
        "label": label,
        "points": out_points,
        "group_id": raw.get("group_id"),
        "shape_type": shape_type,
        "flags": flags if isinstance(flags, dict) else {},
        "description": raw.get("description"),
    }
    if has_mask:
        out["mask"] = raw.get("mask")
    for key, value in raw.items():
        if key not in _SHAPE_KEYS and key not in out and value is not None:
            out[key] = value
    return out


def _read_image_info(path: Path) -> tuple:
    from PIL import Image

    with Image.open(path) as im:
        return int(im.width), int(im.height)


def _data_url(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{_file_mime(path)};base64,{b64}"


def _read_shapes(json_path: Path) -> tuple:
    """Read shapes from the sidecar JSON (quarantine corrupt files via .corrupt backup)."""
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        backup = json_path.with_name(json_path.name + ".corrupt")
        try:
            if not backup.exists():
                shutil.copyfile(json_path, backup)
        except OSError:
            pass
        return [], True, {}
    if not isinstance(data, dict):
        return [], True, {}
    shapes = data.get("shapes")
    return (shapes if isinstance(shapes, list) else []), False, data


def open_item(root: str | Path, path: str | Path) -> dict:
    """Load image (as data URL) plus sidecar JSON shapes, flags and merged classes."""
    img = Path(path)
    if not img.is_file():
        raise ValueError(tr("图片文件不存在"))
    if img.suffix.lower() not in IMAGE_EXTS:
        raise ValueError(tr("仅支持图片文件"))
    from ..engine import image_limits

    try:
        image_limits.check_file(img)
    except image_limits.ImageLimitError as e:
        raise ValueError(str(e)) from e
    width, height = _read_image_info(img)
    json_path = img.with_suffix(".json")
    shapes, corrupt, data = [], False, {}
    if json_path.is_file():
        shapes, corrupt, data = _read_shapes(json_path)
        try:
            width = int(data.get("imageWidth") or width)
            height = int(data.get("imageHeight") or height)
        except (TypeError, ValueError):
            pass
    flags = data.get("flags") if isinstance(data.get("flags"), dict) else {}
    other_data = {key: value for key, value in data.items()
                  if key not in _TOP_KNOWN}
    classes = read_labels(root)
    for shape in shapes:
        if isinstance(shape, dict):
            label = str(shape.get("label") or "").strip()
            if label and label not in classes:
                classes.append(label)
    return {
        "path": str(img),
        "width": width,
        "height": height,
        "data_url": _data_url(img),
        "shapes": shapes,
        "flags": flags,
        "other_data": other_data,
        "classes": classes,
        "labeled": _label_file_has_content(json_path),
        "corrupt": corrupt,
    }


def save_item(root: str | Path, path: str | Path, shapes, classes=None,
              flags=None, other_data=None) -> dict:
    """Atomically write labelme-compatible JSON (imageData=null) and sync classes.

    With no shapes and no true image-level flag the sidecar JSON is removed and
    the image reports labeled=False, matching the desktop annotator.
    """
    img = Path(path)
    if not img.is_file():
        raise ValueError(tr("图片文件不存在"))
    if not isinstance(shapes, (list, tuple)):
        raise TypeError(tr("形状数据格式不合法"))
    normalized = [_normalize_shape(s, i) for i, s in enumerate(shapes)]
    json_path = img.with_suffix(".json")
    img_flags = dict(flags) if isinstance(flags, dict) else None
    if img_flags is None:
        img_flags = {}
        if json_path.is_file():
            try:
                prev = json.loads(json_path.read_text(encoding="utf-8"))
                if isinstance(prev, dict) and isinstance(prev.get("flags"), dict):
                    img_flags = prev["flags"]
            except (OSError, ValueError):
                pass
    root_p = Path(root) if str(root) else img.parent
    if not normalized and not any(bool(v) for v in img_flags.values()):
        try:
            json_path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise ValueError(f"{tr('标注保存失败')}：{exc}") from exc
        _CONTENT_CACHE.pop(str(json_path), None)
        return {
            "ok": True,
            "deleted": True,
            "labeled": False,
            "bytes": 0,
            "mtime": 0.0,
            "classes": read_labels(root_p),
        }
    width, height = _read_image_info(img)
    data = {
        "version": _LABEL_VERSION,
        "flags": img_flags,
        "shapes": normalized,
        "imagePath": img.name,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }
    if isinstance(other_data, dict):
        for key, value in other_data.items():
            if key not in data:
                data[key] = value
    text = json.dumps(data, ensure_ascii=False, indent=2)
    try:
        _atomic_write_text(json_path, text)
    except OSError as exc:
        raise ValueError(f"{tr('标注保存失败')}：{exc}") from exc
    labels = [s["label"] for s in normalized]
    if isinstance(classes, (list, tuple)):
        labels.extend(str(c) for c in classes)
    merged = _sync_classes(root_p, labels)
    stat = json_path.stat()
    _CONTENT_CACHE.pop(str(json_path), None)
    return {
        "ok": True,
        "deleted": False,
        "labeled": True,
        "bytes": len(text.encode("utf-8")),
        "mtime": stat.st_mtime,
        "classes": merged,
    }


def archive_item(root: str | Path, path: str | Path, class_name: str) -> dict:
    """Move the image and sidecar JSON into root/<class_name>/."""
    raw = str(class_name or "").strip()
    clean = Path(raw.replace("\\", "/")).name
    if not raw or not clean or clean in (".", "..") or clean != raw:
        raise ValueError(tr("类别名不能包含路径分隔符或特殊字符"))
    img = Path(path)
    if not img.is_file():
        raise ValueError(tr("图片文件不存在"))
    dest_dir = Path(root) / clean
    dest = dest_dir / img.name
    try:
        if dest.resolve() == img.resolve():
            return {"ok": True, "moved": False, "path": str(img)}
    except OSError:
        pass
    if dest.exists():
        raise ValueError(tr("目标目录已存在同名文件"))
    dest_dir.mkdir(parents=True, exist_ok=True)
    src_json = img.with_suffix(".json")
    shutil.move(str(img), str(dest))
    if src_json.is_file():
        dst_json = dest.with_suffix(".json")
        if dst_json.resolve() != src_json.resolve():
            shutil.move(str(src_json), str(dst_json))
    _CONTENT_CACHE.pop(str(src_json), None)
    return {"ok": True, "moved": True, "path": str(dest)}


def mark_ok_dir(root: str | Path, path: str | Path) -> dict:
    """Rename the image's folder to a recognized OK/negative folder name."""
    is_ok_dir = _ok_dir_checker()
    img = Path(path)
    if not img.is_file():
        raise ValueError(tr("图片文件不存在"))
    parent = img.parent
    root_p = Path(str(root)) if str(root) else parent.parent
    try:
        if os.path.normcase(str(parent.resolve())) == os.path.normcase(str(root_p.resolve())):
            raise ValueError(tr("根目录不能设为 OK 目录，请先移入子文件夹"))
    except OSError:
        pass
    if is_ok_dir(parent.name):
        return {"ok": True, "renamed": False, "dir": str(parent)}
    target = None
    for candidate in ("OK", "良品", "正常", "合格", "good"):
        if not is_ok_dir(candidate):
            continue
        path_candidate = parent.parent / candidate
        if not path_candidate.exists():
            target = path_candidate
            break
    if target is None:
        n = 2
        target = parent.parent / f"OK_{n}"
        while target.exists():
            n += 1
            target = parent.parent / f"OK_{n}"
    try:
        os.rename(parent, target)
    except OSError as exc:
        raise ValueError(f"{tr('重命名 OK 目录失败')}：{exc}") from exc
    return {"ok": True, "renamed": True, "dir": str(target)}
