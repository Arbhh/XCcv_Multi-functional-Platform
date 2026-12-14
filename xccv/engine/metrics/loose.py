"""宽松口径评估：IoU {0.10, 0.25, 0.50} 三档平均的 bbox mAP/mAR。

YOLO 与 R-CNN 两个模型家族共用；工业缺陷框匹配比 COCO 标准
[0.50:0.95] 十档平均更宽容。
"""
from typing import Any

import numpy as np

LOOSE_IOU_THRS = (0.10, 0.25, 0.50)
LOOSE_EMPTY = {"map_loose": 0.0, "map10": 0.0, "map25": 0.0, "mar_loose": 0.0}


def sane(x: float) -> float:
    # pycocotools 对无有效评估组合返回哨兵值 -1，展示口径统一归零
    # （G7 收口：公共实现，R-CNN 评估器复用，不再各写一份）
    return round(max(0.0, float(x)), 4)


# 兼容别名（既有站点的 _sane 口径不变）
_sane = sane


def loose_bbox_metrics(coco_gt, dets, per_class: bool = False,
                       coco_dt=None) -> dict:
    """对内存/文件 COCO GT 与检出列表计算宽松口径指标。

    coco_dt：调用方已构造的 loadRes 产物可直接传入（G7 收口：R-CNN
    评估器同一批 dets 不再二次 loadRes）；缺省行为不变。
    空 GT 图集/无检出/无有效评估组合返回全零档（per_class=True 时附空的
    per_class_ap50）；pycocotools 异常向上抛，由调用方决定处置。
    """
    from pycocotools.cocoeval import COCOeval

    if not dets or not coco_gt.dataset.get("images"):
        out: dict[str, Any] = dict(LOOSE_EMPTY)
        if per_class:
            out["per_class_ap50"] = []
        return out
    if coco_dt is None:
        coco_dt = coco_gt.loadRes(list(dets))
    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.params.imgIds = sorted(i["id"] for i in coco_gt.dataset["images"])
    ev.params.iouThrs = np.array(LOOSE_IOU_THRS)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    # stats 槽位固定对应 IoU .5/.75 摘要，自定义 iouThrs 下语义失效
    # （曾把 map10 读成 -1→0、mar_loose 读成 AP@0.5）——逐档直接取
    # precision/recall 数组（area=all、maxDets=末档）
    if ev.eval is None:
        out = dict(LOOSE_EMPTY)
        if per_class:
            out["per_class_ap50"] = []
        return out
    prec = ev.eval["precision"]  # [T,R,K,A,M]
    rec = ev.eval["recall"]      # [T,K,A,M]

    def _avg(arr) -> float:
        v = arr[arr > -1]
        return float(v.mean()) if v.size else 0.0

    aps = [_avg(prec[t, :, :, 0, -1]) for t in range(3)]
    ars = [_avg(rec[t, :, 0, -1]) for t in range(3)]
    out = {"map10": _sane(aps[0]), "map25": _sane(aps[1]),
           "map_loose": _sane(sum(aps) / 3.0),
           "mar_loose": _sane(sum(ars) / 3.0)}
    if per_class:
        # 逐类 AP@50 取宽松数组 IoU 0.50 档（area=all、maxDets=末档，
        # 与标准 map50 同口径）；IoU 档位按数值定位不再耦合顺序（G8）
        from .per_class import coco_per_class_ap50

        out["per_class_ap50"] = coco_per_class_ap50(prec, LOOSE_IOU_THRS)
    return out
