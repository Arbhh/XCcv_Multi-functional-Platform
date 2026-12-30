"""``xccv-engine`` CLI: predict / eval / export / version.

This module provides the ``xccv-engine`` entry point (shipped in the single
``xccv`` distribution) and must not import application-layer modules
(``xccv.bridge`` / ``xccv.app_paths`` / UI code).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _engine_version() -> str:
    """引擎版本与主包同源（单一发行包：发行名 ``xccv``，版本单源在包内）。"""
    try:
        from . import __version__

        return str(__version__)
    except Exception:  # noqa: BLE001 - source-tree fallback via distribution metadata
        try:
            from importlib.metadata import version

            return version("xccv")
        except Exception:  # noqa: BLE001
            return "0.0.0"


def _load_model_cli(model_path: str, device: str):
    from .models.registry import load_model

    return load_model(model_path, device=device)


def _parse_imgsz(text: str | None):
    if not text:
        return None
    t = str(text).strip().lower().replace("×", "x").replace("*", "x")
    if "x" in t:
        parts = [p.strip() for p in t.split("x")]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"invalid imgsz: {text!r}")
    else:
        parts = [t]
    try:
        vals = [int(p) for p in parts]
    except ValueError as e:
        raise ValueError(f"invalid imgsz: {text!r}") from e
    if not vals or any(v < 32 or v > 2048 for v in vals):
        raise ValueError(f"imgsz out of range (32..2048): {text!r}")
    if len(vals) == 1:
        return vals[0]
    if len(vals) == 2:
        return vals[0] if vals[0] == vals[1] else (vals[0], vals[1])
    raise ValueError(f"invalid imgsz: {text!r}")


def _threshold(value, name: str, default: float | None = None) -> float | None:
    if value is None:
        return default
    v = float(value)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} out of range (0..1): {value!r}")
    return v


def _cmd_version() -> int:
    print(f"xccv-engine {_engine_version()}")
    return 0


def _image_source(path: Path, width: int | None = None, height: int | None = None) -> dict:
    return {"file": path.name, "path": str(path), "width": width, "height": height}


def _cmd_predict(args) -> int:
    from .io_utils import imread_unicode
    from .result_json import build_result_json, save_result_json

    img_path = Path(args.image)
    img = imread_unicode(str(img_path))
    if img is None:
        print(f"cannot read image: {img_path}", file=sys.stderr)
        return 1
    model = _load_model_cli(args.model, args.device)
    conf = _threshold(args.conf, "conf", 0.25)
    iou = _threshold(args.iou, "iou", 0.20)
    pred = model.predict(img, conf=conf, iou=iou)
    task = str(getattr(getattr(model, "task", None), "value", "") or "detection")
    payload = build_result_json(
        task=task,
        source=_image_source(img_path, int(img.shape[1]), int(img.shape[0])),
        model={"file": Path(args.model).name, "name": getattr(model, "name", "")},
        inference={"conf": conf, "iou": iou},
        prediction=pred,
        classes=list(getattr(model, "classes", None) or []),
        score_semantics=getattr(model, "score_semantics", None),
    )
    if args.out:
        save_result_json(args.out, payload)
    print(json.dumps(payload, ensure_ascii=False, default=str))
    return 0


def _cmd_eval(args) -> int:
    from .io_utils import imread_unicode, list_images
    from .metrics.batch_match import collect_match_stats
    from .result_json import build_result_json, save_result_json

    dataset = Path(args.dataset)
    if not dataset.is_dir():
        print(f"dataset directory not found: {dataset}", file=sys.stderr)
        return 1
    images = [Path(p) for p in list_images(dataset)]
    if not images:
        print(f"no images found under: {dataset}", file=sys.stderr)
        return 1
    model = _load_model_cli(args.model, args.device)
    conf = _threshold(args.conf, "conf", 0.25)
    iou = _threshold(args.iou, "iou", 0.20)
    iou_thr = _threshold(args.iou_thr, "iou_thr", 0.5)
    task = str(getattr(getattr(model, "task", None), "value", "") or "detection")
    classes = list(getattr(model, "classes", None) or [])
    results = []
    skipped = 0
    for img_path in images:
        img = imread_unicode(str(img_path))
        if img is None:
            skipped += 1
            continue
        pred = model.predict(img, conf=conf, iou=iou)
        payload = build_result_json(
            task=task,
            source=_image_source(img_path, int(img.shape[1]), int(img.shape[0])),
            model={"file": Path(args.model).name, "name": getattr(model, "name", "")},
            inference={"conf": conf, "iou": iou},
            prediction=pred,
            classes=classes,
            score_semantics=getattr(model, "score_semantics", None),
        )
        results.append({
            "path": str(img_path),
            "file": img_path.name,
            "detections": payload.get("detections") or [],
            "classifications": payload.get("classifications") or [],
            "image_score": payload.get("image_score"),
        })
    stats = collect_match_stats(
        results, iou_thr=float(iou_thr), task=task,
        score_semantics=dict(getattr(model, "score_semantics", None) or {}) or None,
    )
    summary = {
        "model": Path(args.model).name,
        "task": task,
        "dataset": str(dataset),
        "images": len(images),
        "evaluated": len(results),
        "skipped_unreadable": skipped,
        "conf": conf,
        "iou": iou,
        "match_stats": stats,
    }
    if args.out:
        save_result_json(args.out, summary)
    print(json.dumps(summary, ensure_ascii=False, default=str))
    return 0


def _cmd_export(args) -> int:
    imgsz = _parse_imgsz(args.imgsz)
    src, dst = Path(args.src), Path(args.dst)
    print(f"exporting {src.name} -> {dst.name} (backend={args.backend})")
    if args.backend == "onnx":
        from .onnx_runtime import export_onnx_model

        info = export_onnx_model(src, dst, imgsz=imgsz)
    elif args.backend == "ov":
        from .model_export import export_ov_model

        info = export_ov_model(src, dst, imgsz=imgsz)
    else:
        from .model_export import export_engine

        info = export_engine(src, dst, imgsz=imgsz, half=bool(args.half))
    print(json.dumps(dict(info or {}), ensure_ascii=False, default=str))
    return 0


def _parse_bool_flag(text: str) -> bool:
    t = str(text).strip().lower()
    if t in ("1", "true", "yes", "y", "on"):
        return True
    if t in ("0", "false", "no", "n", "off"):
        return False
    raise ValueError(f"invalid boolean value: {text!r}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="xccv-engine", description="XCcv engine CLI")
    p.add_argument("--version", action="version", version=f"xccv-engine {_engine_version()}")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("version", help="print engine version")
    pr = sub.add_parser("predict", help="run inference on a single image")
    pr.add_argument("--model", required=True)
    pr.add_argument("--image", required=True)
    pr.add_argument("--conf", type=float, default=None)
    pr.add_argument("--iou", type=float, default=None)
    pr.add_argument("--device", default="auto")
    pr.add_argument("--out", default="")
    ev = sub.add_parser("eval", help="evaluate a model on a labelme/folder dataset")
    ev.add_argument("--model", required=True)
    ev.add_argument("--dataset", required=True)
    ev.add_argument("--conf", type=float, default=None)
    ev.add_argument("--iou", type=float, default=None)
    ev.add_argument("--iou-thr", dest="iou_thr", type=float, default=0.5)
    ev.add_argument("--device", default="auto")
    ev.add_argument("--out", default="")
    ex = sub.add_parser("export", help="export a model to ONNX/OpenVINO/TensorRT")
    ex.add_argument("--src", required=True)
    ex.add_argument("--dst", required=True)
    ex.add_argument("--backend", choices=["onnx", "ov", "trt"], default="onnx")
    ex.add_argument("--imgsz", default="")
    ex.add_argument("--half", nargs="?", const=True, default=True,
                    type=_parse_bool_flag)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        if args.command == "version":
            return _cmd_version()
        if args.command == "predict":
            return _cmd_predict(args)
        if args.command == "eval":
            return _cmd_eval(args)
        if args.command == "export":
            return _cmd_export(args)
    except Exception as e:  # noqa: BLE001 - CLI converts errors to exit code
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
