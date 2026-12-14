"""两份统一检出结果的一致性比对（零 torch / 零 Qt）。

平台本地推理与部署服务推理走同一 model.predict（同源），本模块把「两边
是否一致」显式化：检出框贪心匹配（IoU≥容差、同类别、分数差<容差），
分类 top1 一致；无检出 vs 无检出视为一致。桥命令 deploy.consistency 与
Qt 版一致性自检（deploy_consistency）共用同一口径。
"""

from __future__ import annotations


def compare_results(local: dict, http: dict, *,
                    iou_tol: float = 0.98, score_tol: float = 0.02) -> dict:
    """两份统一结果 → {consistent, details, local_detections, http_detections}。"""
    import numpy as np

    from .metrics.detection import iou_matrix

    ld = (local or {}).get("detections") or []
    hd = (http or {}).get("detections") or []
    details = []
    if len(ld) != len(hd):
        details.append(f"检出数不一致：本地 {len(ld)} vs 服务 {len(hd)}")
    ious = iou_matrix(np.asarray([d.get("bbox") for d in hd], float).reshape(-1, 4),
                      np.asarray([d.get("bbox") for d in ld], float).reshape(-1, 4))
    used = set()
    for hi, h in enumerate(hd):
        best, bi = -1.0, -1
        for li in range(len(ld)):
            if li not in used and ious[hi, li] > best:
                best, bi = ious[hi, li], li
        if bi < 0 or best < iou_tol:
            details.append(f"服务检出#{hi + 1} 无本地匹配框（IoU<{iou_tol}）")
            continue
        used.add(bi)
        left = ld[bi]
        if str(left.get("label")) != str(h.get("label")):
            details.append(
                f"类别不一致：本地 {left.get('label')} vs 服务 {h.get('label')}")
        if abs(float(left.get("score") or 0) - float(h.get("score") or 0)) > score_tol:
            details.append(
                f"分数差偏大：本地 {left.get('score')} vs 服务 {h.get('score')}")
    lc = (local or {}).get("classifications") or []
    hc = (http or {}).get("classifications") or []
    if (lc or hc) and (not lc or not hc or
                       str(lc[0].get("label")) != str(hc[0].get("label"))):
        details.append("分类 top1 不一致")
    return {"consistent": not details, "details": details,
            "local_detections": len(ld), "http_detections": len(hd)}
