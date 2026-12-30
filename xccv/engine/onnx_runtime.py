"""ONNX Runtime CPU inference backend (classification first) and generic ONNX
detection plugin runtime.

Design goals:
- Torch-free import path: loading a ``.onnx`` model only needs numpy,
  onnxruntime and (for editor/export) onnx; no torch import happens when the
  caller goes through ``xccv.engine.models.load_model``.
- Classification: preprocessing matches ``ClassifierModel.predict`` exactly
  (PIL bilinear resize, RGB, /255, ImageNet normalization, softmax on logits)
  so the ONNX backend can be asserted against torch numerically.
- Detection plugins: preprocessing and output decoding are fully driven by
  declarative plugin manifests (see ``xccv.engine.models.onnx_plugins``).
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from .dataset.base import TaskType
from .models import onnx_plugins
from .models.prediction import Prediction

log = logging.getLogger(__name__)

ONNX_SUFFIX = ".onnx"
_META_PREFIX = "xccv."
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class OnnxUnavailableError(RuntimeError):
    """onnxruntime is not installed in the current environment."""


_ONNX_UNAVAILABLE_MSG = (
    "该模型为 ONNX 模型（.onnx）：推理与导出需要 onnxruntime 运行库"
    "（pip install onnxruntime）。当前环境未安装，请安装后重试。")


def onnxruntime_available() -> bool:
    """Whether onnxruntime can be imported in this process."""
    try:
        import onnxruntime  # noqa: F401

        return True
    except Exception as e:  # noqa: BLE001 - optional dependency probe
        log.info("onnxruntime unavailable: %s", e)
        return False


def _decode_meta(value: str):
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


def read_onnx_metadata(path: Path | str) -> dict:
    """Read ``xccv.*`` metadata_props embedded in an ONNX model."""
    try:
        import onnx
    except Exception as exc:  # noqa: BLE001 - optional metadata reader
        log.debug("onnx package unavailable for metadata read: %s", exc)
        return {}
    try:
        model = onnx.load(str(path), load_external_data=False)
    except Exception as exc:  # noqa: BLE001 - unreadable metadata is non-fatal
        log.debug("failed to read ONNX metadata: %s", exc)
        return {}
    meta: dict = {}
    for prop in model.metadata_props:
        if prop.key.startswith(_META_PREFIX):
            meta[prop.key[len(_META_PREFIX):]] = _decode_meta(prop.value)
    return meta


def write_onnx_metadata(path: Path | str, meta: dict) -> None:
    """Embed ``xccv.*`` metadata_props into an ONNX model file."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    props = {p.key: p.value for p in model.metadata_props
             if not p.key.startswith(_META_PREFIX)}
    for key, value in meta.items():
        text = value if isinstance(value, str) else json.dumps(
            value, ensure_ascii=False)
        props[f"{_META_PREFIX}{key}"] = text
    onnx.helper.set_model_props(model, props)
    onnx.save(model, str(path))


def sidecar_path(onnx_path: Path) -> Path:
    """Sidecar metadata/manifest path: ``<model>.onnx.json``."""
    return onnx_path.with_name(onnx_path.name + ".json")


def read_sidecar(onnx_path: Path) -> dict | None:
    path = sidecar_path(onnx_path)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("invalid ONNX sidecar JSON (%s): %s", path.name, exc)
        return None
    return data if isinstance(data, dict) else None


def _looks_like_plugin(data: dict) -> bool:
    if str(data.get("kind") or "").lower() in ("detection", "plugin"):
        return True
    if "postprocess" in data:
        return True
    out = data.get("output")
    return isinstance(out, dict) and ("format" in out or "postprocess" in out)


def _create_session(path: Path | str, threads: int = 0):
    try:
        import onnxruntime as ort
    except Exception as e:  # optional dependency
        raise OnnxUnavailableError(_ONNX_UNAVAILABLE_MSG) from e
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if threads and threads > 0:
        opts.intra_op_num_threads = int(threads)
    try:
        return ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    except Exception as e:  # runtime error translated below
        raise RuntimeError(f"ONNX 模型加载失败：{type(e).__name__}: {e}") from e


def _normalize_size(value) -> tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        h, w = int(value[0]), int(value[1])
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        h = w = int(value)
    else:
        raise ValueError("ONNX 分类模型 image_size 须为整数或 [高, 宽]")
    if h <= 0 or w <= 0:
        raise ValueError("ONNX 分类模型 image_size 须为正整数")
    return h, w


def _classifier_input_spec(session) -> tuple[str, str, tuple[int, int] | None]:
    """Return (input_name, layout, static_hw_or_None) from an ORT session."""
    inputs = session.get_inputs()
    if not inputs:
        raise RuntimeError("ONNX 模型没有输入节点")
    inp = inputs[0]
    shape = list(inp.shape or [])
    if len(shape) != 4:
        raise RuntimeError(
            f"ONNX 分类模型输入须为 4 维（NCHW/NHWC），实际形状：{shape}")
    c_nchw, c_nhwc = shape[1], shape[3]
    layout = "NCHW"
    if not isinstance(c_nchw, int) and isinstance(c_nhwc, int) and c_nhwc == 3:
        layout = "NHWC"
    channel_dim = c_nchw if layout == "NCHW" else c_nhwc
    if isinstance(channel_dim, int) and channel_dim not in (1, 3):
        raise RuntimeError(
            f"ONNX 分类模型输入通道数须为 3，实际形状：{shape}")
    h_dim, w_dim = (shape[2], shape[3]) if layout == "NCHW" else (shape[1], shape[2])
    static_hw = (int(h_dim), int(w_dim)) \
        if isinstance(h_dim, int) and isinstance(w_dim, int) else None
    return str(inp.name), layout, static_hw


class OnnxClassifierModel:
    """CPU ONNX classifier exposing the platform model contract."""

    name = "onnx"
    family = "onnx-classifier"
    supported_tasks = (TaskType.CLASSIFICATION,)
    task = TaskType.CLASSIFICATION
    default_image_size = 224

    def __init__(self, path: Path | str, meta: dict, device: str = "auto"):
        self.path = str(path)
        self.device = "cpu"
        self.arch = str(meta.get("arch") or "onnx-classifier")
        self.color_mode = str(meta.get("color_mode") or "color")
        classes = meta.get("classes")
        if not (isinstance(classes, list) and classes
                and all(isinstance(c, str) and c.strip() for c in classes)):
            raise ValueError("ONNX 分类模型元数据缺少有效的 classes（类别名单）")
        self.classes = [str(c).strip() for c in classes]
        self.num_classes = len(self.classes)
        self._meta_size = _normalize_size(meta.get("image_size"))
        self._scores_mode = str(meta.get("scores") or "logit").lower()
        if self._scores_mode not in ("logit", "prob"):
            raise ValueError("ONNX 分类模型 scores 须为 logit 或 prob")
        self.score_semantics = {
            "key": "prob", "name": "置信度", "range": [0.0, 1.0],
            "higher": "概率越高越可信",
        }
        self.meta = dict(meta)
        self._session = None
        self._input_name = ""
        self._layout = "NCHW"
        self._hw = (0, 0)
        self.load_weights(path)

    def load_weights(self, path) -> None:
        path = Path(path)
        session = _create_session(path)
        name, layout, static_hw = _classifier_input_spec(session)
        if static_hw is not None and self._meta_size is not None \
                and tuple(static_hw) != tuple(self._meta_size):
            raise RuntimeError(
                f"ONNX 模型输入尺寸 {static_hw[0]}x{static_hw[1]} 与元数据"
                f" image_size {self._meta_size[0]}x{self._meta_size[1]} 不一致")
        hw = self._meta_size or static_hw
        if hw is None:
            raise RuntimeError(
                "ONNX 分类模型缺少 image_size 元数据且输入空间维为动态，"
                "无法确定预处理尺寸")
        self._hw = (int(hw[0]), int(hw[1]))
        self._input_name, self._layout = name, layout
        self._session = session
        log.info("ONNX classifier ready: input=%s %dx%d layout=%s classes=%d",
                 self._input_name, self._hw[0], self._hw[1], self._layout,
                 self.num_classes)

    def fit(self, data, cfg, reporter) -> dict:  # pragma: no cover - read only
        raise RuntimeError("ONNX 模型为只读推理产物，不支持训练")

    def predict(self, image_bgr: np.ndarray, conf: float = 0.0,
                iou: float = 0.0) -> Prediction:
        import cv2
        from PIL import Image

        if self._session is None:
            raise RuntimeError("ONNX 模型尚未加载")
        if getattr(self, "color_mode", "color") == "gray":
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            image_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = self._hw
        pil = Image.fromarray(rgb).resize((w, h), Image.BILINEAR)
        arr = np.asarray(pil, dtype=np.float32) / np.float32(255.0)
        mean = np.asarray(_IMAGENET_MEAN, dtype=np.float32)
        std = np.asarray(_IMAGENET_STD, dtype=np.float32)
        arr = (arr - mean) / std
        if self._layout == "NHWC":
            x = arr[None, ...]
        else:
            x = arr.transpose(2, 0, 1)[None, ...]
        x = np.ascontiguousarray(x, dtype=np.float32)
        outs = self._session.run(None, {self._input_name: x})
        logits = np.asarray(outs[0], dtype=np.float32).reshape(-1)
        if self._scores_mode == "prob":
            probs = logits
        else:
            e = np.exp(logits - float(logits.max()))
            probs = e / float(e.sum())
        top = int(np.argmax(probs))
        return Prediction(labels=[top], scores=[float(probs[top])],
                          probs=[float(p) for p in probs])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _channel_params(values: list, channels: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size == 1:
        return arr.reshape(1, 1, 1)
    if channels == 1:
        return arr[:1].reshape(1, 1, 1)
    if arr.size >= channels:
        return arr[:channels].reshape(1, 1, channels)
    return arr.reshape(1, 1, 1)


def _box_iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * \
        np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    denom = area_a + area_b - inter
    return np.where(denom > 0, inter / np.maximum(denom, 1e-9), 0.0)


def _nms_per_class(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray,
                   iou_thr: float) -> list[int]:
    keep: list[int] = []
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        idx = idx[np.argsort(-scores[idx])]
        while idx.size:
            i = int(idx[0])
            keep.append(i)
            if idx.size == 1 or iou_thr <= 0:
                break
            rest = idx[1:]
            iou = _box_iou_one(boxes[i], boxes[rest])
            idx = rest[iou <= iou_thr]
    keep.sort(key=lambda k: -float(scores[k]))
    return keep


class OnnxDetectionModel:
    """CPU ONNX detection model driven by a declarative plugin manifest."""

    name = "onnx-plugin"
    family = "onnx-plugin"
    supported_tasks = (TaskType.DETECTION,)
    task = TaskType.DETECTION

    def __init__(self, path: Path | str, spec: onnx_plugins.PluginSpec):
        self.path = str(path)
        self.spec = spec
        self.plugin_id = spec.id
        self.device = "cpu"
        self.arch = f"onnx-{spec.id}"
        self.classes = list(spec.classes)
        self.num_classes = len(self.classes)
        self.color_mode = "gray" if spec.input["color"] == "gray" else "color"
        self.score_semantics = {
            "key": "conf", "name": "置信度", "range": [0.0, 1.0],
            "higher": "分数越高越可信",
        }
        self.meta = {"backend": "onnxruntime", "plugin": spec.id,
                     "name": spec.name}
        self._session = None
        self._input_name = ""
        self._output_name = ""
        self._channels = 3
        self.load_weights(path)

    def load_weights(self, path) -> None:
        session = _create_session(path)
        inputs = session.get_inputs()
        if not inputs:
            raise RuntimeError("ONNX 检测模型没有输入节点")
        inp = inputs[0]
        self._input_name = str(inp.name)
        shape = list(inp.shape or [])
        layout = self.spec.input["layout"]
        if len(shape) == 4:
            dim = shape[1] if layout == "NCHW" else shape[3]
            if isinstance(dim, int):
                if dim not in (1, 3):
                    raise RuntimeError(
                        f"ONNX 检测模型输入通道数须为 3（或 1），实际形状：{shape}")
                self._channels = int(dim)
            else:
                self._channels = 1 if self.spec.input["color"] == "gray" else 3
            h_dim, w_dim = (shape[2], shape[3]) if layout == "NCHW" \
                else (shape[1], shape[2])
            if isinstance(h_dim, int) and isinstance(w_dim, int):
                want_h, want_w = self.spec.input["size"]
                if (int(h_dim), int(w_dim)) != (int(want_h), int(want_w)):
                    raise RuntimeError(
                        f"插件 input.size {want_h}x{want_w} 与模型输入尺寸 "
                        f"{h_dim}x{w_dim} 不一致")
        else:
            raise RuntimeError(
                f"ONNX 检测模型输入须为 4 维（NCHW/NHWC），实际形状：{shape}")
        outputs = session.get_outputs()
        if not outputs:
            raise RuntimeError("ONNX 检测模型没有输出节点")
        wanted = self.spec.output.get("name")
        names = [str(o.name) for o in outputs]
        if wanted and wanted not in names:
            raise RuntimeError(
                f"插件 output.name={wanted!r} 不在模型输出中（可用：{names}）")
        self._output_name = wanted or names[0]
        self._session = session
        log.info("ONNX plugin detector ready: plugin=%s input=%s layout=%s "
                 "size=%s classes=%d output=%s", self.spec.id, self._input_name,
                 layout, self.spec.input["size"], self.num_classes,
                 self._output_name)

    def fit(self, data, cfg, reporter) -> dict:  # pragma: no cover - read only
        raise RuntimeError("ONNX 模型为只读推理产物，不支持训练")

    def _preprocess(self, image_bgr: np.ndarray):
        import cv2

        cfg = self.spec.input
        h0, w0 = image_bgr.shape[:2]
        if h0 <= 0 or w0 <= 0:
            raise RuntimeError("输入图像尺寸非法")
        color = cfg["color"]
        channels = self._channels
        if color == "rgb":
            img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        elif color == "bgr":
            img = image_bgr
        else:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            img = gray[..., None] if channels == 1 else cv2.cvtColor(
                gray, cv2.COLOR_GRAY2RGB)
        h_in, w_in = cfg["size"]
        if cfg["resize"] == "stretch":
            resized = cv2.resize(img, (w_in, h_in), interpolation=cv2.INTER_LINEAR)
            scale_x = w_in / float(w0)
            scale_y = h_in / float(h0)
            pad_x = pad_y = 0.0
            canvas = resized.astype(np.float32, copy=False)
        else:
            scale = min(w_in / float(w0), h_in / float(h0))
            nw = max(1, round(w0 * scale))
            nh = max(1, round(h0 * scale))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            left = round((w_in - nw) / 2.0)
            top = round((h_in - nh) / 2.0)
            canvas = np.full((h_in, w_in, channels), cfg["pad_value"],
                             dtype=np.float32)
            canvas[top:top + nh, left:left + nw] = resized
            scale_x = nw / float(w0)
            scale_y = nh / float(h0)
            pad_x, pad_y = float(left), float(top)
        arr = canvas.astype(np.float32, copy=False) * np.float32(cfg["scale"])
        mean = _channel_params(cfg["mean"], channels)
        std = _channel_params(cfg["std"], channels)
        arr = (arr - mean) / std
        if cfg["layout"] == "NHWC":
            x = arr[None, ...]
        else:
            x = arr.transpose(2, 0, 1)[None, ...]
        return (np.ascontiguousarray(x, dtype=np.float32),
                scale_x, scale_y, pad_x, pad_y)

    def _decode(self, raw: np.ndarray, fmt: str, scores_mode: str):
        arr = raw
        while arr.ndim > 2:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"ONNX 检测输出形状异常：{raw.shape}")
        n_cls = self.num_classes
        if fmt == "yolov8":
            expected = 4 + n_cls
            a0, a1 = arr.shape
            if a1 == expected and a0 != expected:
                pass                        # 已是 (N, 4+nc)
            elif a0 == expected:
                # (4+nc, N)；两维相等（N == 4+nc）时 ultralytics 实际输出为
                # (4+nc, N) 通道优先，同样转置
                arr = arr.T
            else:
                raise ValueError(
                    f"yolov8 输出形状 {raw.shape} 与类别数 {n_cls} 不匹配"
                    f"（应为 [1, {expected}, N] 或 [1, N, {expected}]）")
            boxes = arr[:, :4]
            cls_scores = arr[:, 4:4 + n_cls]
            if scores_mode == "logit":
                cls_scores = _sigmoid(cls_scores)
            labels = np.argmax(cls_scores, axis=1)
            scores = cls_scores[np.arange(len(labels)), labels]
            return boxes, scores, labels.astype(int)
        if fmt == "yolov5":
            expected = 5 + n_cls
            a0, a1 = arr.shape
            if a1 == expected and a0 != expected:
                pass                        # 已是 (N, 5+nc)
            elif a0 == expected:
                arr = arr.T
            else:
                raise ValueError(
                    f"yolov5 输出形状 {raw.shape} 与类别数 {n_cls} 不匹配"
                    f"（应为 [1, {expected}, N] 或 [1, N, {expected}]）")
            boxes = arr[:, :4]
            obj = arr[:, 4:5]
            cls_scores = arr[:, 5:5 + n_cls]
            if scores_mode == "logit":
                obj = _sigmoid(obj)
                cls_scores = _sigmoid(cls_scores)
            combined = obj * cls_scores
            labels = np.argmax(combined, axis=1)
            scores = combined[np.arange(len(labels)), labels]
            return boxes, scores, labels.astype(int)
        if arr.shape[1] < 6:
            raise ValueError(
                f"end2end 输出须为 [N, 6]（x1,y1,x2,y2,score,class），"
                f"实际形状 {raw.shape}")
        boxes = arr[:, :4]
        scores = arr[:, 4]
        labels = np.rint(arr[:, 5]).astype(int)
        return boxes, scores, labels

    def predict(self, image_bgr: np.ndarray, conf: float | None = None,
                iou: float | None = None) -> Prediction:
        # conf/iou 缺省为 None → 取插件清单值；非 None 默认（0.25/0.20）会
        # 永久绕过清单与运行时覆盖（旧缺陷）
        if self._session is None:
            raise RuntimeError("ONNX 模型尚未加载")
        h0, w0 = image_bgr.shape[:2]
        x, sx, sy, pad_x, pad_y = self._preprocess(image_bgr)
        outs = self._session.run([self._output_name], {self._input_name: x})
        raw = np.asarray(outs[0], dtype=np.float32)
        out_cfg = self.spec.output
        fmt = out_cfg["format"]
        thr = (float(out_cfg["conf_threshold"]) if conf is None
               else float(conf))
        nms_iou = (float(out_cfg["iou_threshold"]) if iou is None
                   else float(iou))
        boxes, scores, labels = self._decode(raw, fmt, out_cfg["scores"])
        valid = (scores >= thr) & (labels >= 0) & (labels < self.num_classes)
        boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
        if not len(boxes):
            return Prediction(labels=[], scores=[], boxes=[])
        if fmt != "end2end":
            cx, cy, bw, bh = (boxes[:, i] for i in range(4))
            boxes = np.stack([cx - bw / 2.0, cy - bh / 2.0,
                              cx + bw / 2.0, cy + bh / 2.0], axis=1)
        box_scale = out_cfg["box_scale"]
        if box_scale != "image":
            h_in, w_in = self.spec.input["size"]
            boxes = boxes.copy()
            if box_scale == "normalized":
                boxes[:, [0, 2]] *= w_in
                boxes[:, [1, 3]] *= h_in
            boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / sx
            boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / sy
        boxes = boxes.copy()
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(w0))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(h0))
        if fmt != "end2end":
            keep = _nms_per_class(boxes, scores, labels, nms_iou)
        else:
            keep = list(np.argsort(-scores))
        out_labels, out_scores, out_boxes = [], [], []
        for k in keep:
            b = boxes[k]
            if b[2] <= b[0] or b[3] <= b[1]:
                continue
            out_labels.append(int(labels[k]))
            out_scores.append(float(scores[k]))
            out_boxes.append([float(v) for v in b])
        return Prediction(labels=out_labels, scores=out_scores, boxes=out_boxes)


def _plugin_for_model(path: Path, plugin_dirs: list[Path] | None
                      ) -> onnx_plugins.PluginSpec | None:
    return onnx_plugins.find_plugin_for_model(path, plugin_dirs)


def _embedded_detection_spec(path: Path, meta: dict
                             ) -> onnx_plugins.PluginSpec | None:
    """Build a detection spec from self-describing embedded metadata."""
    if not (meta.get("classes") and meta.get("input") and meta.get("output")):
        return None
    data = {
        "schema": int(meta.get("schema") or onnx_plugins.SCHEMA_VERSION),
        "id": str(meta.get("id") or "xccv_onnx_detection"),
        "name": str(meta.get("name") or "ONNX detection"),
        "task": "detection",
        "classes": meta.get("classes"),
        "input": meta.get("input"),
        "output": meta.get("output"),
    }
    try:
        return onnx_plugins.build_spec(data, path.parent, model_path=path)
    except ValueError as exc:
        log.warning("embedded ONNX detection metadata invalid: %s", exc)
        return None


def load_onnx_model(path: Path | str, device: str = "auto",
                    plugin_dirs: list[Path] | None = None):
    """Load a ``.onnx`` classifier or plugin detection model (CPU backend).

    Metadata precedence: sidecar ``<model>.onnx.json`` over embedded
    ``xccv.*`` metadata_props; detection manifests come from the sidecar,
    an embedded ``xccv.plugin`` id, or a manifest whose ``model`` path matches.
    """
    path = Path(path)
    if path.suffix.lower() != ONNX_SUFFIX:
        raise ValueError(f"不是 ONNX 模型文件：{path.name}")
    if not path.is_file():
        raise FileNotFoundError(f"模型文件不存在：{path}")
    if not onnxruntime_available():
        raise OnnxUnavailableError(_ONNX_UNAVAILABLE_MSG)
    embedded = read_onnx_metadata(path)
    sidecar = read_sidecar(path)
    if sidecar is not None and _looks_like_plugin(sidecar):
        spec = onnx_plugins.plugin_spec_from_sidecar(path, sidecar)
        return OnnxDetectionModel(path, spec)
    meta = {**embedded, **(sidecar or {})}
    kind = str(meta.get("kind") or "").strip().lower()
    plugin_spec: onnx_plugins.PluginSpec | None
    if kind in ("plugin", "detection") or meta.get("plugin"):
        pid = str(meta.get("plugin") or meta.get("id") or "").strip()
        plugin_spec = None
        if pid:
            plugin_spec = onnx_plugins.find_plugin_by_id(pid, plugin_dirs)
            if plugin_spec is None and not (
                    meta.get("output") and meta.get("input")):
                raise ValueError(
                    f"未找到 ONNX 插件「{pid}」：请将插件清单 JSON 放入 "
                    "platform_data/onnx_plugins 目录")
        if plugin_spec is None:
            plugin_spec = _plugin_for_model(path, plugin_dirs)
        if plugin_spec is None:
            plugin_spec = _embedded_detection_spec(path, meta)
        if plugin_spec is None:
            raise ValueError(
                "未找到匹配的 ONNX 检测插件清单：请在模型同目录提供 "
                f"{sidecar_path(path).name}，或将插件清单放入 "
                "platform_data/onnx_plugins")
        return OnnxDetectionModel(path, plugin_spec)
    if kind == "classifier" or (meta.get("classes") and "image_size" in meta):
        return OnnxClassifierModel(path, meta, device=device)
    plugin_spec = _plugin_for_model(path, plugin_dirs)
    if plugin_spec is not None:
        return OnnxDetectionModel(path, plugin_spec)
    raise ValueError(
        f"无法识别该 .onnx 模型（{path.name}）：缺少分类元数据或检测插件清单。"
        "可在模型同目录提供同名 sidecar 文件或配置插件清单，详见"
        "《ONNX模型后端与插件规范》")


def _detection_meta(classes: list, input_hw: tuple[int, int], *,
                    color_mode: str = "color", arch: str = "") -> dict:
    """Self-describing metadata for exported YOLO detection ONNX models."""
    h, w = int(input_hw[0]), int(input_hw[1])
    color = "gray" if str(color_mode or "color") == "gray" else "rgb"
    return {
        "kind": "detection",
        "backend": "onnxruntime",
        "schema": onnx_plugins.SCHEMA_VERSION,
        "id": "xccv_yolo_onnx",
        "name": "YOLO ONNX",
        "task": "detection",
        "classes": [str(c) for c in (classes or [])],
        "arch": str(arch or ""),
        "color_mode": str(color_mode or "color"),
        "input": {
            "size": [h, w],
            "layout": "NCHW",
            "color": color,
            "resize": "letterbox",
            "scale": 1.0 / 255.0,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
            "pad_value": 114.0,
        },
        "output": {
            "format": "yolov8",
            "conf_threshold": 0.25,
            "iou_threshold": 0.45,
            "box_scale": "input",
            "scores": "prob",
        },
    }


def _onnx_input_hw(path: Path, fallback) -> tuple[int, int]:
    try:
        import onnx

        model = onnx.load(str(path), load_external_data=False)
        dims = [int(d.dim_value) for d in
                model.graph.input[0].type.tensor_type.shape.dim]
        if len(dims) == 4 and dims[2] > 0 and dims[3] > 0:
            return dims[2], dims[3]
    except Exception as exc:  # noqa: BLE001 - optional shape introspection
        log.debug("ONNX input shape introspection failed: %s", exc)
    if isinstance(fallback, (list, tuple)) and len(fallback) == 2:
        return int(fallback[0]), int(fallback[1])
    if isinstance(fallback, (int, float)) and int(fallback) > 0:
        return int(fallback), int(fallback)
    return 640, 640


def _export_yolo_onnx(src: Path, dst: Path, imgsz, model, progress=None) -> dict:
    """Export a YOLO detection model to a self-describing .onnx file."""
    from .model_export import _resolve_yolo_imgsz

    def _notify(frac: float, text: str) -> None:
        if progress is not None:
            try:
                progress(frac, text)
            except Exception:  # progress callback is advisory
                log.debug("onnx export progress callback failed", exc_info=True)

    from ultralytics import YOLO

    _notify(-1, "YOLO ONNX 导出中（ultralytics）…")
    y = YOLO(str(src))
    resolved = _resolve_yolo_imgsz(imgsz, y)
    out = Path(y.export(format="onnx", imgsz=resolved, simplify=True,
                        verbose=False))
    if not out.is_file():
        raise RuntimeError(f"ONNX 导出产物缺失: {out}")
    _notify(0.85, "导出完成，写入元数据…")
    dst.parent.mkdir(parents=True, exist_ok=True)
    same = out.resolve() == dst.resolve()
    if not same:
        import shutil

        shutil.copyfile(out, dst)
    hw = _onnx_input_hw(dst, resolved)
    meta = _detection_meta(
        list(getattr(model, "classes", None) or []), hw,
        color_mode=str(getattr(model, "color_mode", "color") or "color"),
        arch=str(getattr(model, "arch", "") or getattr(model, "size", "") or ""))
    try:
        write_onnx_metadata(dst, meta)
    except Exception as exc:
        raise RuntimeError(
            f"ONNX 元数据写入失败（需要 onnx 运行库）：{type(exc).__name__}: {exc}"
        ) from exc
    if not same:
        try:
            out.unlink(missing_ok=True)
        except OSError:
            log.debug("failed to clean temporary ONNX export: %s", out)
    _notify(1.0, "导出完成")
    return {"dst": str(dst), "kind": "yolo"}


def export_onnx_model(src, dst, imgsz=None, progress=None) -> dict:
    """Export supported model families (.pt) to a self-describing .onnx."""
    from .models.classifier import ClassifierModel
    from .models.registry import load_model as _load
    from .models.yolo import YoloModel

    src, dst = Path(src), Path(dst)
    if dst.suffix.lower() != ONNX_SUFFIX:
        dst = dst.with_suffix(ONNX_SUFFIX)
    if not src.is_file():
        raise FileNotFoundError(f"权重文件不存在：{src}")
    t0 = time.perf_counter()

    def _notify(frac: float, text: str) -> None:
        if progress is not None:
            try:
                progress(frac, text)
            except Exception:  # progress callback is advisory
                log.debug("onnx export progress callback failed", exc_info=True)

    _notify(0.05, "读取并加载源权重…")
    model = _load(src, device="cpu")
    if isinstance(model, ClassifierModel):
        result = export_onnx_classifier(src, dst, progress=progress)
        result["seconds"] = round(time.perf_counter() - t0, 1)
        return result
    if isinstance(model, YoloModel):
        if model.task is not TaskType.DETECTION:
            raise RuntimeError(
                "ONNX 导出暂仅支持分类模型与 YOLO 检测模型"
                "（分割请使用 TensorRT 或 OpenVINO 导出）")
        result = _export_yolo_onnx(src, dst, imgsz, model, progress=progress)
        result["seconds"] = round(time.perf_counter() - t0, 1)
        log.info("ONNX detector exported: %s (%.1f MB, %.1fs)", dst,
                 dst.stat().st_size / 1e6, result["seconds"])
        return result
    raise RuntimeError(
        f"暂不支持该模型家族的 ONNX 导出: {type(model).__name__}")


def export_onnx_classifier(src, dst, progress=None) -> dict:
    """Export a trained classifier (.pt) to a self-describing .onnx file."""
    from .model_export import _torch_to_onnx_bytes
    from .models.classifier import ClassifierModel
    from .models.registry import load_model as _load

    src, dst = Path(src), Path(dst)
    if dst.suffix.lower() != ONNX_SUFFIX:
        dst = dst.with_suffix(ONNX_SUFFIX)
    if not src.is_file():
        raise FileNotFoundError(f"权重文件不存在：{src}")
    t0 = time.perf_counter()

    def _notify(frac: float, text: str) -> None:
        if progress is not None:
            try:
                progress(frac, text)
            except Exception:  # progress callback is advisory
                log.debug("onnx export progress callback failed", exc_info=True)

    _notify(0.05, "读取并加载源权重…")
    model = _load(src, device="cpu")
    if not isinstance(model, ClassifierModel):
        raise RuntimeError("ONNX 导出当前仅支持分类模型（.pt 分类权重）")  # noqa: TRY004 - 平台预期错误口径
    size = model._input_size
    h, w = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
    _notify(0.2, "导出 ONNX…")
    onnx_bytes = _torch_to_onnx_bytes(model.net.cpu().eval(), (1, 3, h, w),
                                      batched=True, output_names=["outputs"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(onnx_bytes)
    meta = {
        "kind": "classifier",
        "backend": "onnxruntime",
        "arch": str(getattr(model, "arch", "") or ""),
        "classes": list(model.classes or []),
        "image_size": int(h) if h == w else [int(h), int(w)],
        "color_mode": str(getattr(model, "color_mode", "color") or "color"),
    }
    write_onnx_metadata(dst, meta)
    _notify(1.0, "导出完成")
    seconds = time.perf_counter() - t0
    log.info("ONNX classifier exported: %s (%.1f MB, %.1fs)", dst,
             dst.stat().st_size / 1e6, seconds)
    return {"dst": str(dst), "seconds": round(seconds, 1), "kind": "torch"}


def _main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="XCcv ONNX CPU backend tools (model export)")
    ap.add_argument("--export", default="",
                    help="source weights path (.pt classifier or YOLO detector)")
    ap.add_argument("--export-classifier", default="",
                    help="source weights path (.pt classifier; compatibility)")
    ap.add_argument("--dst", required=True, help="output .onnx path")
    args = ap.parse_args(argv)
    src = args.export or args.export_classifier
    if not src:
        ap.error("--export or --export-classifier is required")
    out = (export_onnx_classifier(src, args.dst) if args.export_classifier
           else export_onnx_model(src, args.dst))
    print(out["dst"])
    return 0


if __name__ == "__main__":
    sys.exit(_main())
