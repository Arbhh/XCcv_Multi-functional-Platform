"""4K 大图分块推理。

问题：检测模型把整张 4K 图缩到 640 输入时，小目标（电表读数、焊点、
细小异物）尺寸低于可检下限而漏检。分块推理让每块保持模型原生输入口径，
小目标不再被整图缩水吞掉（与「切图训练」配对使用效果最佳）。

- 切片：tile×tile（默认 640）滑窗，重叠 overlap（默认 15%）防边缘截断；
- 逐块 model.predict（与整图同 conf/iou 参数）；
- 坐标还原：块内 xyxy + 块偏移 → 原图坐标；
- 合并：**同类贪心 NMS**（merge_iou 默认 0.5）去重跨块重复检出——相邻块
  重叠区同一目标会被两块各检出一次；跨类别不互斥（不同类别目标可重叠）；
- 分类任务不分块（无空间意义），直接原样 predict；
- 纯 numpy/CPU 逻辑，功能级验证用桩模型（不依赖真实权重）。
"""

import logging

import numpy as np

from .dataset.tiling import _starts
from .models.prediction import Prediction

log = logging.getLogger(__name__)

TILED_TASKS = ("detection",)


def _task_value(task) -> str:
    """Normalize TaskType/enum/str task value."""
    return str(getattr(task, "value", task) or "")


def supports_tiled(task) -> bool:
    """Whether tiled inference is allowed for the given task."""
    return _task_value(task) in TILED_TASKS


def _nms_merge(boxes, labels, scores, iou_thr: float) -> list:
    """同类贪心 NMS：返回按分数降序保留的下标列表。"""
    if not boxes:
        return []
    arr = np.asarray(boxes, dtype=float)
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    order = scores.argsort()[::-1]
    keep: list = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        if rest.size == 0:
            break
        same = labels[rest] == labels[i]
        rest_same = rest[same]
        rest_other = rest[~same]
        if rest_same.size:
            xx1 = np.maximum(arr[i, 0], arr[rest_same, 0])
            yy1 = np.maximum(arr[i, 1], arr[rest_same, 1])
            xx2 = np.minimum(arr[i, 2], arr[rest_same, 2])
            yy2 = np.minimum(arr[i, 3], arr[rest_same, 3])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            a1 = (arr[i, 2] - arr[i, 0]) * (arr[i, 3] - arr[i, 1])
            a2 = (arr[rest_same, 2] - arr[rest_same, 0]) * \
                 (arr[rest_same, 3] - arr[rest_same, 1])
            iou = inter / np.clip(a1 + a2 - inter, 1e-9, None)
            rest_same = rest_same[iou <= iou_thr]
        order = np.concatenate([rest_same, rest_other])
    keep.sort(key=lambda k: -float(scores[k]))
    return keep


def tiled_predict(model, image: np.ndarray, tile: int = 640,
                  overlap: float = 0.15, conf: float = 0.25,
                  iou: float = 0.20, merge_iou: float = 0.5) -> Prediction:
    """大图分块推理：整图不大于 tile 时等价于 model.predict。

    分块输出合并（旧实现静默丢弃掩码）：实例掩码按"NMS 保留哪块的框，
    就贴该块的掩码"整幅贴回原图坐标（下游 mask 过滤按整幅尺寸判定）；
    probs/texts 为图级输出，分块无合并语义，出现即告警说明不可用。
    """
    h, w = image.shape[:2]
    if h <= tile and w <= tile:
        return model.predict(image, conf=conf, iou=iou)
    ys = _starts(h, tile, overlap)
    xs = _starts(w, tile, overlap)
    entries: list = []   # (box, label, score, y0, x0, mask|None) 与收集顺序平行
    seen_probs_texts = False
    for y0 in ys:
        for x0 in xs:
            y1i = min(y0 + tile, h)
            x1i = min(x0 + tile, w)
            pred = model.predict(image[y0:y1i, x0:x1i], conf=conf, iou=iou)
            if getattr(pred, "probs", None) is not None \
                    or getattr(pred, "texts", None) is not None:
                seen_probs_texts = True
            pboxes = getattr(pred, "boxes", None) or []  # 判空不用真值
            pm = getattr(pred, "masks", None)
            for i, b in enumerate(pboxes):
                bx1, by1, bx2, by2 = (float(v) for v in b)
                m = None
                if pm is not None and i < len(pm) and pm[i] is not None:
                    m = np.asarray(pm[i])
                entries.append(([bx1 + x0, by1 + y0, bx2 + x0, by2 + y0],
                                int(pred.labels[i]), float(pred.scores[i]),
                                y0, x0, m))
    if seen_probs_texts:
        log.warning("分块推理不支持分类概率/OCR 文本输出（图级输出无合并语义），"
                    "如需该输出请关闭分块推理")
    if not entries:
        return Prediction(labels=[], scores=[], boxes=[])
    keep = _nms_merge([e[0] for e in entries],
                      [e[1] for e in entries], [e[2] for e in entries], merge_iou)
    masks_out: list | None = None
    if any(e[5] is not None for e in entries):
        masks_out = []
        for k in keep:
            _box, _lbl, _sc, y0, x0, m = entries[k]
            if m is None:
                masks_out.append(None)
                continue
            mh, mw = m.shape[:2]
            canvas = np.zeros((h, w), bool)
            y_end = min(y0 + mh, h)
            x_end = min(x0 + mw, w)
            canvas[y0:y_end, x0:x_end] = _mask_bool(m[:y_end - y0, :x_end - x0])
            masks_out.append(canvas)
    return Prediction(
        labels=[entries[k][1] for k in keep],
        scores=[round(entries[k][2], 4) for k in keep],
        boxes=[[round(v, 2) for v in entries[k][0]] for k in keep],
        masks=masks_out,
    )


def _mask_bool(m: np.ndarray) -> np.ndarray:
    """掩码二值化（按 dtype 口径）：bool 原样；浮点 0..1 阈 0.5；整型 0..255 阈 127。"""
    if m.dtype == np.bool_:
        return m
    if m.dtype.kind == "f":
        return m > 0.5
    return m > 127


def _hw(value) -> tuple[int, int]:
    shape = getattr(value, "shape", value)
    return int(shape[0]), int(shape[1])


def restore_prediction(pred, orig_hw, scaled_hw) -> Prediction:
    """Map a prediction made on a downscaled image back to original coords."""
    oh, ow = _hw(orig_hw)
    sh, sw = _hw(scaled_hw)
    if (oh, ow) == (sh, sw):
        return pred
    fx, fy = ow / float(sw), oh / float(sh)
    boxes = getattr(pred, "boxes", None)
    if boxes is not None and len(boxes):
        b = np.asarray(boxes, dtype=float).reshape(-1, 4)
        b[:, [0, 2]] *= fx
        b[:, [1, 3]] *= fy
        boxes = b.tolist()
    else:
        boxes = []
    masks = getattr(pred, "masks", None)
    if masks is not None and len(masks):
        import cv2

        masks = [cv2.resize(np.asarray(m, np.uint8), (ow, oh),
                            interpolation=cv2.INTER_NEAREST) > 0
                 for m in masks]
    return Prediction(labels=list(getattr(pred, "labels", None) or []),
                      scores=list(getattr(pred, "scores", None) or []),
                      boxes=boxes, masks=masks,
                      probs=getattr(pred, "probs", None),
                      texts=getattr(pred, "texts", None))


def _downscale(image: np.ndarray, side: int):
    if not side:
        return None
    h, w = image.shape[:2]
    if max(h, w) <= side:
        return None
    import cv2

    scale = side / float(max(h, w))
    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))
    return cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)


def run_inference(model, image: np.ndarray, *, task, conf: float = 0.25,
                  iou: float = 0.20, tiled: bool = False,
                  max_side: int = 0, train_input: int = 0,
                  tile: int = 640, overlap: float = 0.15,
                  merge_iou: float = 0.5) -> Prediction:
    """Unified inference entry for testing worker and deploy service.

    Detection models use tiled inference when requested; other tasks fall
    back to whole-image inference. Two-stage downscaling (max_side or model
    train_input) applies only to whole-image inference.
    """
    if tiled and supports_tiled(task):
        if tile == 640 and overlap == 0.15 and merge_iou == 0.5:
            return tiled_predict(model, image, conf=conf, iou=iou)
        return tiled_predict(model, image, tile=tile, overlap=overlap,
                             conf=conf, iou=iou, merge_iou=merge_iou)
    if tiled:
        log.info("tiled inference is detection-only (task=%s); "
                 "falling back to whole-image inference",
                 _task_value(task) or "?")
    side = int(max_side or 0) or int(train_input or 0)
    scaled = _downscale(image, side)
    if scaled is None:
        return model.predict(image, conf=conf, iou=iou)
    pred = model.predict(scaled, conf=conf, iou=iou)
    return restore_prediction(pred, image.shape[:2], scaled.shape[:2])

