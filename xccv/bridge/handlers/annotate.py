"""Annotation domain bridge commands: annot.* file layer, sam.* inference, anno.* batch.

Pure logic lives in xccv/annotation (zero Qt). Batch/SAM sessions are lazily
imported inside handlers so the shell process never loads ML packages.
"""

import json
import logging
import threading
import time
import uuid
from pathlib import Path

from ...annotation import annot_store
from ...app_paths import app_root
from ...i18n import tr
from ..catalog import command
from ..errors import BridgeError

log = logging.getLogger(__name__)

_SAM_CACHE_KEY = "_annot_sam_cache"
_SAM_LOCK_KEY = "_annot_sam_lock"
_BATCH_KEY = "_anno_batch_state"
_BATCH_LOCK = threading.Lock()
_PREFS_PARTS = ("platform_data", "annot_prefs.json")
_SAM_PARAM_KEYS = ("mask_threshold", "pick", "device", "half")


def _prefs_file() -> Path:
    return app_root().joinpath(*_PREFS_PARTS)


def _read_prefs() -> dict:
    try:
        data = json.loads(_prefs_file().read_text(encoding="utf-8"))
    except Exception:
        log.debug("annot prefs read skipped", exc_info=True)
        return {}
    return data if isinstance(data, dict) else {}


@command("annot.prefs_get", desc="Read annotator preferences (key bindings and AI parameters)")
def annot_prefs_get(be, args):
    return {"prefs": _read_prefs()}


@command("annot.prefs_set", required=("prefs",),
         desc="Merge annotator preferences and persist them")
def annot_prefs_set(be, args):
    patch = args.get("prefs")
    if not isinstance(patch, dict):
        raise BridgeError("bad_args", tr("偏好设置格式不合法"))
    merged = _read_prefs()
    for key, value in patch.items():
        merged[str(key)] = value
    path = _prefs_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(merged, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    except OSError as exc:
        raise BridgeError("internal", f"{tr('保存偏好设置失败')}：{exc}") from exc
    return {"prefs": merged}


def _sam_cache(be, lock: bool = False):
    lk = getattr(be, _SAM_LOCK_KEY, None)
    if lk is None:
        lk = threading.Lock()
        setattr(be, _SAM_LOCK_KEY, lk)
    cache = getattr(be, _SAM_CACHE_KEY, None)
    if cache is None:
        cache = {}
        setattr(be, _SAM_CACHE_KEY, cache)
    if lock:
        return cache, lk
    return cache


@command("annot.list", required=("root",),
         desc="List dataset images with labeled/OK badges")
def annot_list(be, args):
    try:
        files = annot_store.list_dataset(str(args.get("root") or ""))
    except ValueError as exc:
        raise BridgeError("not_found", str(exc)) from exc
    return {"root": str(args.get("root") or ""), "files": files,
            "classes": annot_store.read_labels(str(args.get("root") or ""))}


@command("annot.open", required=("root", "path"),
         desc="Open one image with sidecar JSON shapes and classes")
def annot_open(be, args):
    try:
        return annot_store.open_item(str(args.get("root") or ""),
                                     str(args.get("path") or ""))
    except (ValueError, TypeError) as exc:
        raise BridgeError("bad_args", str(exc)) from exc


@command("annot.save", required=("root", "path", "shapes"),
         optional=("classes", "flags", "other_data"),
         desc="Atomically write labelme-compatible JSON and sync classes.txt")
def annot_save(be, args):
    try:
        result = annot_store.save_item(str(args.get("root") or ""),
                                       str(args.get("path") or ""),
                                       args.get("shapes"),
                                       args.get("classes"),
                                       args.get("flags"),
                                       args.get("other_data"))
    except (ValueError, TypeError) as exc:
        raise BridgeError("bad_args", str(exc)) from exc
    be.publish("annot.saved", {"path": str(args.get("path") or ""),
                               "mtime": result.get("mtime"),
                               "labeled": bool(result.get("labeled"))})
    return result


@command("annot.classes", required=("root",), optional=("classes",),
         desc="Read or replace dataset classes.txt / label.txt")
def annot_classes(be, args):
    root = str(args.get("root") or "")
    if "classes" in args and args.get("classes") is not None:
        try:
            return annot_store.set_classes(root, args.get("classes"))
        except (ValueError, TypeError) as exc:
            raise BridgeError("bad_args", str(exc)) from exc
    return {"ok": True, "classes": annot_store.read_labels(root)}


@command("annot.archive", required=("root", "path", "label"),
         desc="Move image and sidecar JSON into a class subfolder")
def annot_archive(be, args):
    try:
        return annot_store.archive_item(str(args.get("root") or ""),
                                        str(args.get("path") or ""),
                                        str(args.get("label") or ""))
    except ValueError as exc:
        raise BridgeError("bad_args", str(exc)) from exc


@command("annot.ok_dir", required=("root", "path"),
         desc="Rename the image folder to an OK/negative folder")
def annot_ok_dir(be, args):
    try:
        return annot_store.mark_ok_dir(str(args.get("root") or ""),
                                       str(args.get("path") or ""))
    except ValueError as exc:
        raise BridgeError("bad_args", str(exc)) from exc


def _safe_backend(ai_assist) -> str:
    try:
        return str(ai_assist._backend_mode())
    except Exception:  # noqa: BLE001 - probe failure falls back to worker
        return "worker"


@command("sam.models", desc="List SAM models and inference backend mode")
def sam_models(be, args):
    from ...annotation import ai_assist

    models = []
    for item in ai_assist.available_models():
        models.append({
            "name": str(item.get("name") or ""),
            "title": str(item.get("title") or ""),
            "available": bool(item.get("available")),
            "message": str(item.get("message") or ""),
        })
    backend = _safe_backend(ai_assist)
    be.publish("sam.backend_changed", {"backend": backend})
    return {"models": models, "backend": backend}


def _sam_params_patch(args) -> dict:
    patch = {}
    for key in _SAM_PARAM_KEYS:
        if key not in args:
            continue
        raw = args.get(key)
        if key == "mask_threshold" and raw is None:
            patch[key] = None
            continue
        if raw is None:
            continue
        try:
            if key == "half":
                if not isinstance(raw, bool):
                    raise ValueError(key)
                patch[key] = raw
            elif key == "mask_threshold":
                patch[key] = float(raw)
            elif key == "pick":
                if str(raw) not in ("auto", "anchor", "score"):
                    raise ValueError(key)
                patch[key] = str(raw)
            elif key == "device":
                if str(raw) not in ("auto", "cpu", "cuda"):
                    raise ValueError(key)
                patch[key] = str(raw)
        except (TypeError, ValueError) as exc:
            raise BridgeError("bad_args", tr("参数不合法")) from exc
    return patch


@command("sam.params", optional=_SAM_PARAM_KEYS,
         desc="Get or update SAM inference parameters (device/mask/pick/half)")
def sam_params(be, args):
    from ...annotation import ai_assist

    patch = _sam_params_patch(args)
    if patch:
        try:
            ai_assist.set_params(**patch)
        except Exception as exc:
            log.warning("sam params apply failed", exc_info=True)
            raise BridgeError("internal", f"{tr('AI 参数应用失败')}：{exc}") from exc
    return {"params": ai_assist.get_params()}


def _rgb_image(path: Path):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("RGB"))


@command("sam.encode", required=("path",), optional=("model",),
         desc="Encode one image to a cached SAM embedding token")
def sam_encode(be, args):
    path = Path(str(args.get("path") or ""))
    if not path.is_file():
        raise BridgeError("not_found", tr("图片文件不存在"))
    from ...annotation import ai_assist, sam_session

    models = ai_assist.available_models()
    if not models:
        raise BridgeError("unsupported", tr("AI 模型不可用"))
    want = str(args.get("model") or "")
    names = [str(m.get("name") or "") for m in models]
    if not want or want not in names:
        want = next((n for n, m in zip(names, models) if m.get("available")), names[0])
    entry = next(m for m in models if str(m.get("name") or "") == want)
    if not entry.get("available"):
        # 权重缺失时经统一下载器运行时补齐（进度经 sam.progress 上报，
        # 与 Qt 侧 set_progress_hook 同口径），下载完成后再编码。
        def _notify(text, frac=None):
            try:
                be.publish("sam.progress", {
                    "model": want,
                    "frac": None if frac is None else float(frac),
                })
            except Exception:
                log.debug("sam progress publish failed", exc_info=True)

        if not ai_assist._ensure_weights_ready(entry, notify=_notify):
            raise BridgeError(
                "unsupported",
                f"{tr('AI 模型不可用')}："
                f"{tr('权重下载失败，请检查网络或手动放置权重文件')}")
    try:
        rgb = _rgb_image(path)
        emb = sam_session.remote_encode_image(want, rgb)
    except Exception as exc:
        log.warning("sam encode failed", exc_info=True)
        raise BridgeError("internal", f"{tr('AI 模型不可用')}：{exc}") from exc
    meta = getattr(emb, "meta", None) or {}
    seq = int(meta.get("seq", -1))
    gen = meta.get("gen")
    token = f"{want}#{seq}#{gen}#{int(time.time() * 1000)}"
    cache, lk = _sam_cache(be, lock=True)
    with lk:
        cache[token] = {"model": want, "seq": seq, "gen": gen}
        if len(cache) > 64:
            first = next(iter(cache))
            cache.pop(first, None)
    be.publish("sam.ready", {"model": want, "backend": _safe_backend(ai_assist)})
    return {"token": token, "model": want,
            "width": int(rgb.shape[1]), "height": int(rgb.shape[0])}


@command("sam.decode", required=("token", "points", "labels"),
         optional=("multimask", "eps_ratio", "max_points", "tolerance",
                   "largest_only"),
         desc="Decode SAM mask from a cached token and point prompts")
def sam_decode(be, args):
    token = str(args.get("token") or "")
    cache = _sam_cache(be)
    entry = cache.get(token)
    if not entry:
        raise BridgeError("bad_args", tr("SAM 会话不可用"))
    raw_points = args.get("points")
    raw_labels = args.get("labels")
    if not isinstance(raw_points, (list, tuple)) or not isinstance(raw_labels, (list, tuple)) \
            or not raw_points or len(raw_points) != len(raw_labels):
        raise BridgeError("bad_args", tr("点数与标签数不一致"))
    try:
        points = [[float(p[0]), float(p[1])] for p in raw_points]
        labels = [int(v) for v in raw_labels]
        eps = float(args.get("eps_ratio") if args.get("eps_ratio") is not None else 0.002)
        max_points = int(args.get("max_points")
                         if args.get("max_points") is not None else 100)
        tolerance = float(args.get("tolerance")
                          if args.get("tolerance") is not None else 0.004)
        largest_only = bool(args.get("largest_only", True))
    except (TypeError, ValueError, IndexError) as exc:
        raise BridgeError("bad_args", tr("点数与标签数不一致")) from exc
    if max_points < 3 or max_points > 2000 or tolerance <= 0 or tolerance > 0.5:
        raise BridgeError("bad_args", tr("参数不合法"))
    from ...annotation import ai_assist, auto_annotate, sam_session

    try:
        ses = sam_session.sam_session()
        data = ses.call("decode", seq=int(entry["seq"]), points=points,
                        labels=labels, multimask=bool(args.get("multimask", True)),
                        params=dict(ai_assist._PARAMS), timeout=600.0)
        ann = sam_session.annotation_from_payload(data)
    except Exception as exc:
        log.warning("sam decode failed", exc_info=True)
        raise BridgeError("internal", f"{tr('SAM 解码失败')}：{exc}") from exc
    if ann is None:
        return {"mask_png_b64": None, "bbox": None, "score": 0.0,
                "polygon": [], "polygons": []}
    mask_png = None
    anns = data.get("annotations") or []
    if anns and isinstance(anns[0], dict):
        mask_png = anns[0].get("mask_png")
    bbox = None
    bb = getattr(ann, "bounding_box", None)
    if bb is not None:
        bbox = [float(bb.xmin), float(bb.ymin), float(bb.xmax), float(bb.ymax)]
    polygons = []
    if ann.mask is not None:
        polygons = auto_annotate.mask_to_polygons_ai(
            ann.mask, largest_only=largest_only, max_points=max_points,
            tolerance=tolerance, eps_ratio=eps)
    return {
        "mask_png_b64": mask_png,
        "bbox": bbox,
        "score": float(getattr(ann, "score", 0.0) or 0.0),
        "polygon": polygons[0] if polygons else [],
        "polygons": polygons,
    }


@command("annot.smart_single", required=("path", "weights"),
         optional=("conf", "iou", "device"),
         desc="Smart-annotate the current image with a detection/segmentation model")
def annot_smart_single(be, args):
    path = Path(str(args.get("path") or ""))
    weights = Path(str(args.get("weights") or ""))
    if not path.is_file():
        raise BridgeError("not_found", tr("图片文件不存在"))
    if not weights.is_file():
        raise BridgeError("not_found", tr("权重文件不存在"))
    try:
        conf = float(args.get("conf") if args.get("conf") is not None else 0.25)
        iou = float(args.get("iou") if args.get("iou") is not None else 0.20)
    except (TypeError, ValueError) as exc:
        raise BridgeError("bad_args", tr("参数不合法")) from exc
    infer = getattr(be, "infer", None)
    if infer is None:
        raise BridgeError("unsupported", tr("当前宿主不支持智能标注"))
    try:
        info = infer.info
        if not (info and str(getattr(infer, "loaded_path", "")) == str(weights)):
            info = infer.call("load", path=str(weights),
                              device=str(args.get("device") or "auto"),
                              timeout=600.0)
        task = str((info or {}).get("task") or "")
        if task not in ("detection", "segmentation"):
            raise BridgeError("bad_args", tr("需要检测或分割模型"))
        data = infer.call("predict_raw", path=str(path), conf=conf, iou=iou,
                          timeout=300.0)
    except BridgeError:
        raise
    except Exception as exc:
        log.warning("smart single annotate failed", exc_info=True)
        raise BridgeError("internal", f"{tr('智能标注失败')}：{exc}") from exc
    from ...annotation import auto_annotate

    shapes = auto_annotate.payload_to_shapes(data)
    return {"shapes": shapes, "count": len(shapes), "task": task}


@command("anno.batch_start", required=("folder", "weights"),
         optional=("conf", "iou", "device", "skip_existing", "eps_ratio"),
         desc="Start background batch pre-annotation job")
def anno_batch_start(be, args):
    with _BATCH_LOCK:
        state = getattr(be, _BATCH_KEY, None)
        if isinstance(state, dict) and state.get("thread") and state["thread"].is_alive():
            raise BridgeError("busy", tr("批量预标注正在进行中"))
        folder = Path(str(args.get("folder") or ""))
        if not folder.is_dir():
            raise BridgeError("not_found", tr("数据目录不存在"))
        weights = str(args.get("weights") or "").strip()
        if not weights:
            raise BridgeError("bad_args", tr("批量预标注缺少目录或权重"))
        try:
            conf = float(args.get("conf") if args.get("conf") is not None else 0.25)
            iou = float(args.get("iou") if args.get("iou") is not None else 0.20)
            eps = float(args.get("eps_ratio") if args.get("eps_ratio") is not None else 0.002)
        except (TypeError, ValueError) as exc:
            raise BridgeError("bad_args", tr("批量预标注参数不合法")) from exc
        job_id = uuid.uuid4().hex[:12]
        cancel = threading.Event()
        state = {"job_id": job_id, "cancel": cancel, "thread": None}
        setattr(be, _BATCH_KEY, state)

        def _run():
            from ...annotation.auto_annotate import annotate_runner

            try:
                runner = annotate_runner()
                result = runner(
                    weights, str(folder), conf=conf, iou=iou,
                    device=str(args.get("device") or "auto"),
                    skip_annotated=bool(args.get("skip_existing", True)),
                    eps_ratio=eps,
                    progress_cb=lambda done, total, name: be.publish(
                        "anno.progress", {"job_id": job_id, "done": int(done),
                                          "total": int(total), "name": str(name)}),
                    cancel=cancel.is_set,
                )
                if cancel.is_set():
                    be.publish("anno.cancelled", {"job_id": job_id})
                else:
                    be.publish("anno.done", {"job_id": job_id, "result": result})
            except Exception as exc:  # background job reports via event
                log.warning("anno batch failed", exc_info=True)
                be.publish("anno.failed", {"job_id": job_id, "message": str(exc)})
            finally:
                cur = getattr(be, _BATCH_KEY, None)
                if isinstance(cur, dict) and cur.get("job_id") == job_id:
                    cur["thread"] = None

        thread = threading.Thread(target=_run, daemon=True, name=f"anno-batch-{job_id}")
        state["thread"] = thread
        thread.start()
        return {"job_id": job_id}


@command("anno.batch_cancel", desc="Cancel the running batch pre-annotation job")
def anno_batch_cancel(be, args):
    state = getattr(be, _BATCH_KEY, None)
    if not isinstance(state, dict):
        return {"cancelled": False}
    cancel = state.get("cancel")
    running = bool(state.get("thread") and state["thread"].is_alive())
    if cancel is not None and running:
        cancel.set()
        return {"cancelled": True}
    return {"cancelled": False}
