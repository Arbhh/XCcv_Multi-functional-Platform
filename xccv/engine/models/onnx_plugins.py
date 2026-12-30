"""Generic ONNX detection plugin registry: manifest validation and discovery.

Plugin manifests are plain JSON files dropped into ``platform_data/onnx_plugins``
(no source changes required). Each manifest describes preprocessing and output
decoding for a custom ONNX detection model plus optional class names. The
runtime decoder lives in ``xccv.engine.onnx_runtime``.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
PLUGIN_SUBDIR = ("platform_data", "onnx_plugins")
MAX_MANIFEST_BYTES = 256 * 1024
_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
_OUTPUT_FORMATS = ("yolov8", "yolov5", "end2end")
_LAYOUTS = ("NCHW", "NHWC")
_COLORS = ("rgb", "bgr", "gray")
_RESIZE_MODES = ("letterbox", "stretch")
_BOX_SCALES = ("input", "normalized", "image")


@dataclass
class PluginSpec:
    """Validated, normalized plugin manifest."""

    id: str
    name: str
    task: str
    model: Path
    classes: list[str]
    input: dict = field(default_factory=dict)
    output: dict = field(default_factory=dict)
    source: Path | None = None


def _num(value, name: str, errors: list) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"{name} 须为数字")
        return None
    return float(value)


def _num_list(value, name: str, errors: list, *, allow_scalar: bool = True) -> list:
    if allow_scalar and isinstance(value, (int, float)) and not isinstance(value, bool):
        return [float(value)]
    if isinstance(value, (list, tuple)) and value and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        return [float(v) for v in value]
    errors.append(f"{name} 须为数字或数字数组")
    return []


def normalize_input(d: Any, errors: list) -> dict:
    """Validate and normalize the preprocessing section."""
    if d is None:
        d = {}
    if not isinstance(d, dict):
        errors.append("input 须为 JSON 对象")
        return {}
    size = d.get("size")
    if isinstance(size, int) and not isinstance(size, bool) and size >= 2:
        hw = (int(size), int(size))
    elif isinstance(size, (list, tuple)) and len(size) == 2 and all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 2 for v in size):
        hw = (int(size[0]), int(size[1]))
    else:
        errors.append("input.size 须为 >=2 的整数或 [高, 宽] 整数数组")
        hw = (0, 0)
    layout = str(d.get("layout") or "NCHW").upper()
    if layout not in _LAYOUTS:
        errors.append("input.layout 须为 NCHW 或 NHWC")
    color = str(d.get("color") or "rgb").lower()
    if color not in _COLORS:
        errors.append("input.color 须为 rgb / bgr / gray")
    resize = str(d.get("resize") or "letterbox").lower()
    if resize not in _RESIZE_MODES:
        errors.append("input.resize 须为 letterbox 或 stretch")
    scale = d.get("scale", 1.0 / 255.0)
    scale_v = _num(scale, "input.scale", errors)
    if scale_v is not None and scale_v <= 0:
        errors.append("input.scale 须大于 0")
    mean = _num_list(d.get("mean", [0.0, 0.0, 0.0]), "input.mean", errors)
    std = _num_list(d.get("std", [1.0, 1.0, 1.0]), "input.std", errors)
    if len(mean) not in (0, 1, 3):
        errors.append("input.mean 长度须为 1 或 3")
    if len(std) not in (0, 1, 3):
        errors.append("input.std 长度须为 1 或 3")
    if any(v == 0 for v in std):
        errors.append("input.std 不能包含 0")
    pad_value = d.get("pad_value", 114)
    pad_v = _num(pad_value, "input.pad_value", errors)
    if pad_v is not None and not (0 <= pad_v <= 255):
        errors.append("input.pad_value 须在 0~255 之间")
    return {
        "size": hw,
        "layout": layout,
        "color": color,
        "resize": resize,
        "scale": float(scale_v if scale_v is not None else 1.0 / 255.0),
        "mean": mean or [0.0, 0.0, 0.0],
        "std": std or [1.0, 1.0, 1.0],
        "pad_value": float(pad_v if pad_v is not None else 114.0),
    }


def normalize_output(d: Any, errors: list) -> dict:
    """Validate and normalize the decoding section."""
    if d is None:
        d = {}
    if not isinstance(d, dict):
        errors.append("output 须为 JSON 对象")
        return {}
    fmt = str(d.get("format") or "").lower()
    if fmt not in _OUTPUT_FORMATS:
        errors.append("output.format 须为 yolov8 / yolov5 / end2end")
    conf = d.get("conf_threshold", 0.25)
    conf_v = _num(conf, "output.conf_threshold", errors)
    if conf_v is not None and not (0.0 <= conf_v <= 1.0):
        errors.append("output.conf_threshold 须在 0~1 之间")
    iou = d.get("iou_threshold", 0.45)
    iou_v = _num(iou, "output.iou_threshold", errors)
    if iou_v is not None and not (0.0 < iou_v <= 1.0):
        errors.append("output.iou_threshold 须在 (0, 1] 之间")
    box_scale = str(d.get("box_scale") or "input").lower()
    if box_scale not in _BOX_SCALES:
        errors.append("output.box_scale 须为 input / normalized / image")
    if fmt in ("yolov8", "yolov5") and box_scale != "input":
        errors.append("yolov8 / yolov5 的 output.box_scale 仅支持 input")
    scores = str(d.get("scores") or "prob").lower()
    if scores not in ("prob", "logit"):
        errors.append("output.scores 须为 prob 或 logit")
    out = {
        "format": fmt,
        "conf_threshold": float(conf_v if conf_v is not None else 0.25),
        "iou_threshold": float(iou_v if iou_v is not None else 0.45),
        "box_scale": box_scale,
        "scores": scores,
    }
    name = str(d.get("name") or "").strip()
    if name:
        out["name"] = name
    return out


def validate_plugin(data: Any, base_dir: Path | None = None,
                    model_path: Path | None = None) -> list:
    """Return a list of human-readable problems (empty means valid)."""
    errs: list = []
    if not isinstance(data, dict):
        return ["插件清单须为 JSON 对象"]
    if data.get("schema") != SCHEMA_VERSION:
        errs.append(f"schema 须为 {SCHEMA_VERSION}")
    pid = str(data.get("id") or "")
    if not _ID_RE.match(pid):
        errs.append("id 须以小写字母开头，仅含小写字母/数字/下划线（2~41 位）")
    task = str(data.get("task") or "detection").lower()
    if task != "detection":
        errs.append("task 暂仅支持 detection")
    classes = data.get("classes")
    if not (isinstance(classes, list) and classes and all(
            isinstance(c, str) and c.strip() for c in classes)):
        errs.append("classes 须为非空字符串数组")
    model_val = data.get("model")
    if model_path is None and model_val is None:
        # 必填键缺失必须在校验期拦下——漏过会在 build_spec 期 KeyError，
        # 一个坏清单拖垮整个插件注册表（旧缺陷）
        errs.append("缺少 model（相对清单目录的 .onnx 路径）")
    elif model_val is not None and model_path is None:
        if not isinstance(model_val, str) or not model_val.strip():
            errs.append("model 须为相对清单目录的 .onnx 路径")
        else:
            rel = Path(model_val)
            if rel.is_absolute() or ".." in rel.parts or rel.suffix.lower() != ".onnx":
                errs.append("model 须为清单目录内的相对 .onnx 路径")
            elif base_dir is not None:
                resolved = (base_dir / rel).resolve()
                if not resolved.is_relative_to(base_dir.resolve()):
                    errs.append("model 路径不得越出清单目录")
    normalize_input(data.get("input"), errs)
    normalize_output(data.get("output"), errs)
    return errs


def build_spec(data: dict, base_dir: Path | None = None,
               model_path: Path | None = None) -> PluginSpec:
    """Validate a manifest and build a normalized spec (raises ValueError)."""
    errs = validate_plugin(data, base_dir, model_path)
    if errs:
        raise ValueError("；".join(errs))
    pid = str(data["id"])
    base = Path(base_dir) if base_dir is not None else Path.cwd()
    if model_path is not None:
        model = Path(model_path)
    else:
        model = (base / str(data["model"])).resolve()
    name = str(data.get("name") or pid).strip() or pid
    return PluginSpec(
        id=pid, name=name, task="detection", model=model,
        classes=[str(c).strip() for c in data["classes"]],
        input=normalize_input(data.get("input"), []),
        output=normalize_output(data.get("output"), []),
        source=None)


def default_plugin_dirs() -> list[Path]:
    """Directories scanned for plugin manifests."""
    dirs: list[Path] = [Path(__file__).resolve().parent / "onnx_plugins"]
    try:
        from ..app_bridge import app_root_or_none

        base = app_root_or_none()
    except Exception:  # noqa: BLE001 - optional app root hook
        base = None
    if base is not None:
        dirs.append(Path(base).joinpath(*PLUGIN_SUBDIR))
    return dirs


def load_plugin_registry(dirs: list[Path] | None = None
                         ) -> tuple[dict[str, PluginSpec], list[str]]:
    """Scan manifest directories → (specs by id, error messages)."""
    scan = [Path(d) for d in (dirs if dirs is not None else default_plugin_dirs())]
    specs: dict[str, PluginSpec] = {}
    errors: list[str] = []
    for folder in scan:
        if not folder.is_dir():
            continue
        for f in sorted(folder.glob("*.json")):
            try:
                if f.stat().st_size > MAX_MANIFEST_BYTES:
                    errors.append(f"{f.name}：清单过大（>{MAX_MANIFEST_BYTES} 字节）")
                    continue
                data = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                errors.append(f"{f.name}：读取失败（{e}）")
                continue
            try:
                errs = validate_plugin(data, f.parent)
                if errs:
                    errors.append(f"{f.name}：" + "；".join(errs))
                    continue
                spec = build_spec(data, f.parent)
            except Exception as e:  # noqa: BLE001 — 单个坏清单隔离登记，不拖垮注册表
                errors.append(f"{f.name}：解析失败（{type(e).__name__}: {e}）")
                continue
            spec.source = f
            if spec.id in specs:
                errors.append(f"{f.name}：插件 id {spec.id} 重复")
                continue
            specs[spec.id] = spec
    return specs, errors


_registry_lock = threading.Lock()
_registry: dict[str, PluginSpec] = {}


def reload_plugins(dirs: list[Path] | None = None
                   ) -> tuple[dict[str, PluginSpec], list[str]]:
    """Reload manifests into the global plugin registry."""
    specs, errors = load_plugin_registry(dirs)
    with _registry_lock:
        _registry.clear()
        _registry.update(specs)
    for err in errors:
        log.warning("ONNX plugin manifest skipped: %s", err)
    return specs, errors


def register_plugin(spec: PluginSpec) -> None:
    """Register an already-built spec programmatically."""
    with _registry_lock:
        _registry[spec.id] = spec


def registered_plugins(dirs: list[Path] | None = None) -> dict[str, PluginSpec]:
    """Return current registry, scanning manifests first."""
    specs, _ = reload_plugins(dirs)
    return specs


def find_plugin_by_id(plugin_id: str, dirs: list[Path] | None = None
                      ) -> PluginSpec | None:
    """Look up a plugin by id (fresh scan so drop-in manifests work)."""
    specs, _ = load_plugin_registry(dirs)
    if plugin_id in specs:
        return specs[plugin_id]
    with _registry_lock:
        return _registry.get(plugin_id)


def find_plugin_for_model(model_path: Path | str,
                          dirs: list[Path] | None = None) -> PluginSpec | None:
    """Find a plugin manifest whose ``model`` resolves to the given file."""
    target = Path(model_path).resolve()
    specs, _ = load_plugin_registry(dirs)
    for spec in specs.values():
        try:
            if spec.model.resolve() == target:
                return spec
        except OSError:
            continue
    return None


def plugin_spec_from_sidecar(onnx_path: Path, data: dict) -> PluginSpec:
    """Build a detection spec from a sidecar JSON next to the model file."""
    spec = build_spec(data, onnx_path.parent, model_path=onnx_path)
    spec.source = onnx_path.with_name(onnx_path.name + ".json")
    return spec
