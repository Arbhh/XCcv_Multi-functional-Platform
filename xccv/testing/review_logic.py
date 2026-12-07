"""项目复盘分组逻辑（纯逻辑，不依赖 Qt）。

复盘页在批量推理完成后，把每张图按当前维度阈值划入三组（「结果
分析」的过检/漏检口径）：

- 过检：该图存在不命中 GT 的检出（FP），或 OK 图上有任何检出；
- 漏检：无过检且有 GT 实例未被命中；
- 正确：其余（有标图全部命中且无 FP；OK 图零检出）；
- 无同名 GT json 的图不参与分组（未评估，只在统计行计数）。

阈值复用：批量只跑一次；调阈值时从 match_stats.per_image 的逐检出记录
（[score, matched, area, short, long, fg_ratio, gray_diff]）现算分组，
零重推理。检出需通过**全部启用维度**的阈值才算有效检出。
"""

from __future__ import annotations

from pathlib import Path

from ..engine.metrics.batch_match import EVAL_IOU  # noqa: F401  再导出（界面层统一入口）

# GT 匹配评估口径（常量）：引擎批量匹配统计与测试平台标准页/复盘页共用
# （定义在引擎侧，推理子进程与界面层经本模块或 batch_match 取同一值）

# per_image.dets 记录列序（与 batch_match.collect_match_stats 写入一致）
DET_SCORE, DET_MATCHED, DET_AREA, DET_SHORT, DET_LONG, DET_FG, DET_GRAY = range(7)

_DIM_INDEX = {"score": DET_SCORE, "area": DET_AREA, "short": DET_SHORT,
              "long": DET_LONG, "fg_ratio": DET_FG, "gray_diff": DET_GRAY}


def det_passes(rec: list, thresholds: dict) -> bool:
    """单检出是否通过全部启用维度的阈值（score 维固定参与）。"""
    for dim, thr in (thresholds or {}).items():
        col = _DIM_INDEX.get(dim)
        if col is None:
            continue
        v = rec[col]
        if v is None or float(v) < float(thr):
            return False
    return True


def _entry_from_per_image(img: dict, thresholds: dict,
                          mode: str = "detection") -> dict:
    """按阈值现算单图统计 → 分组条目。

    mode="classification"：徽章「过」改「错」（错预测 = 目录真值
    不符；分组键不变，复盘页把过检组改题"错误"）。
    """
    dets = img.get("dets") or []
    passing = [d for d in dets if det_passes(d, thresholds)]
    n_hit = sum(1 for d in passing if d[DET_MATCHED])
    n_det = len(passing)
    gt = int(img.get("gt") or 0)
    is_ok_image = img.get("gt_available") and gt == 0
    missed = max(0, gt - n_hit)
    fp = n_det - n_hit
    fp_ok = n_det if is_ok_image else 0
    entry = {
        "file": img.get("file") or Path(str(img.get("path") or "")).name,
        "path": img.get("path") or "",
        "gt": gt, "missed": missed, "fp": fp, "fp_ok": fp_ok,
        "is_ok": is_ok_image,
    }
    parts = []
    from ..i18n import tr

    if missed:
        parts.append(f"{tr('漏')}{missed}")
    if fp:
        parts.append(f"{tr('错')}{fp}" if mode == "classification"
                     else f"{tr('过')}{fp}")
    if is_ok_image and n_det:
        parts.append(f"{tr('OK误检')}{n_det}")
    entry["badges"] = " ".join(parts)
    return entry


def classify_images(match_stats: dict, thresholds: dict) -> dict:
    """按维度阈值把全部图分成 正确/漏检/过检/未评估 四组（过检优先）。

    OK 图口径与训练平台同源：NEGATIVE_DIR_NAMES 目录内无 json
    的图（match_stats 已计为 OK）与"已审无缺陷"空 json 图都按 GT 空评估，
    有检出即过检。无 json 的生产图 = 未评估组（必须可见，
    否则加载新生产图完全无法确认）。
    match_stats["task"]="anomaly"/"classification" 为 batch_match
    图像级口径（弱 GT），分组逻辑零改动直接复用（徽章随任务改字）。
    thresholds 形如 {"score": 0.25, "area": 500, ...}（enabled_dims；
    空字典=不过滤，等价于仅 score=0）。返回：
    {"correct": [entry], "missed": [entry], "over": [entry],
     "unjudged_list": [entry], "unjudged": n, "total": n}
    """
    mode = str((match_stats or {}).get("task") or "detection")
    groups = {"correct": [], "missed": [], "over": [], "unjudged_list": []}
    unjudged = 0
    for img in (match_stats or {}).get("per_image") or []:
        if img.get("gt") is None and not img.get("gt_available"):
            # 无 json 生产图：仍生成条目进"未评估"组（检出数照算，供肉眼确认）
            entry = _entry_from_per_image(
                {**img, "gt": 0, "gt_available": False}, thresholds, mode)
            entry["unjudged"] = True
            groups["unjudged_list"].append(entry)
            unjudged += 1
            continue
        entry = _entry_from_per_image(img, thresholds, mode)
        if entry["fp"] > 0 or entry["fp_ok"] > 0:
            groups["over"].append(entry)
        elif entry["missed"] > 0:
            groups["missed"].append(entry)
        else:
            groups["correct"].append(entry)
    groups["unjudged"] = unjudged
    # 未评估按检出过阈与否分 OK/NG（与切换后曲线同口径）
    groups["unjudged_ok"] = sum(
        1 for e in groups["unjudged_list"] if not e.get("fp"))
    groups["unjudged_ng"] = sum(
        1 for e in groups["unjudged_list"] if e.get("fp"))
    groups["total"] = (len(groups["correct"]) + len(groups["missed"])
                       + len(groups["over"]) + unjudged)
    return groups


def sweep_group_counts(match_stats: dict, dim: str, xs,
                       fixed: dict | None = None) -> dict:
    """阈值扫描（**图口径**）：曲线读数 = 该阈值下三组的
    **图数**，与右侧分组/统计行完全同口径（过检 > 漏检 > 正确 优先级）。

    已评估范围（有 GT 图 + OK 图）；未评估生产图不进三类曲线（OK/NG
    图数曲线走 sweep_unjudged，本就是图口径）。分类任务"过"组 =
    错预测（组名由复盘页改题）。
    返回 {"xs", "correct", "missed", "over"}（与 xs 等长）。"""
    mode = str((match_stats or {}).get("task") or "detection")
    imgs = []
    for img in (match_stats or {}).get("per_image") or []:
        if img.get("gt") is None and not img.get("gt_available"):
            continue
        imgs.append(img)
    correct, missed, over = [], [], []
    for x in xs:
        thr = {**(fixed or {}), dim: float(x)}
        c = m = o = 0
        for img in imgs:
            e = _entry_from_per_image(img, thr, mode)
            if e["fp"] > 0 or e["fp_ok"] > 0:
                o += 1
            elif e["missed"] > 0:
                m += 1
            else:
                c += 1
        correct.append(c)
        missed.append(m)
        over.append(o)
    return {"xs": list(xs), "correct": correct, "missed": missed,
            "over": over}


def stats_line(groups: dict, scope: str = "evaluated",
               mode: str = "detection") -> str:
    """统计行人话（复盘页底部）。scope=unjudged 给 OK/NG 行。

    mode="classification" 把「过检」改「错误」（对/错分组语义）。"""
    from ..i18n import tr

    if scope == "unjudged":
        return (f"OK {groups.get('unjudged_ok', 0)} · "
                f"NG {groups.get('unjudged_ng', 0)}"
                f"（{tr('无 GT')}）")
    n_c, n_m, n_o = (len(groups["correct"]), len(groups["missed"]),
                     len(groups["over"]))
    un = groups.get("unjudged", 0)
    over_label = tr("错误") if mode == "classification" else tr("过检")
    text = (f"{tr('正确')} {n_c} · {tr('漏检')} {n_m} · "
            f"{over_label} {n_o}")
    if un:
        text += f" · {tr('未评估')} {un}（{tr('无 GT')}）"
    return text


# ---------------------------------------------------------------------------
# 分数语义共享判定/换算（测试平台标准页与复盘页同一实现，勿两处复制）。
# 模型元数据 score_semantics：key="conf" 为 0~1 置信度（既有口径）；
# 其余（如 z=OK 分布标定分数）为异常分数轴，conf 滑条值按 1/conf−1 换算
# （与异常模型预测侧 _z_from_conf 同式）。

def score_semantics_of(source) -> dict:
    """模型实例 / match_stats dict / None → 分数语义元数据（缺省=置信度）。"""
    if source is None:
        return {}
    sem = getattr(source, "score_semantics", None)
    if sem is None and isinstance(source, dict):
        sem = source.get("score_semantics")
    return dict(sem or {})


def is_conf_like(sem: dict) -> bool:
    """分数语义是否为 0~1 置信度口径（key 缺失按置信度，兼容旧数据）。"""
    return str((sem or {}).get("key") or "conf") == "conf"


def conf_to_score(sem: dict, conf: float) -> float:
    """conf 滑条值 → 分数轴阈值：置信度原样；其余按 1/conf−1 换算
    （conf 下限钳 1e-3 防除零）。"""
    conf = min(max(float(conf), 1e-3), 1.0)
    if is_conf_like(sem):
        return conf
    return 1.0 / conf - 1.0


def image_score_of(pred) -> float | None:
    """图像级分数：probs[0] 优先，缺省退检出最大分。

    接收 Prediction 对象或批量结果 dict（image_score / detections 两种
    形态）；无任何分数来源返回 None。
    """
    if pred is None:
        return None
    probs = getattr(pred, "probs", None)
    if isinstance(pred, dict) and probs is None:
        img = pred.get("image_score")
        if img is not None:
            return float(img)
        dets = pred.get("detections") or []
        return max((float(d.get("score", 0.0)) for d in dets), default=None)
    if probs:
        return float(probs[0])
    scores = getattr(pred, "scores", None)
    return max((float(v) for v in (scores or [])), default=None)


def det_record(det: dict) -> list:
    """结果的检出 dict → 阈值过滤用的列序记录（与 batch_match 列序一致）。"""
    dims = det.get("_dims") or {}
    return [float(det.get("score") or 0.0), None,
            dims.get("area"), dims.get("short"), dims.get("long"),
            dims.get("fg_ratio"), dims.get("gray_diff")]


def image_groups(groups: dict, scope: str = "evaluated") -> dict:
    """分组结果 → 范围内的分组桶。

    evaluated：correct / missed / over；unjudged：未评估图按有无过阈检出
    分 NG / OK（与切换后曲线同口径）。阈值面板与复盘页共用。
    """
    if scope == "unjudged":
        ok_entries, ng_entries = [], []
        for e in groups.get("unjudged_list") or []:
            (ng_entries if e.get("fp") else ok_entries).append(e)
        return {"ok": ok_entries, "ng": ng_entries}
    return {"correct": groups.get("correct") or [],
            "missed": groups.get("missed") or [],
            "over": groups.get("over") or []}


# ---------------------------------------------------------------------------
# 阈值面板坐标轴规划（纯逻辑）：标准页/复盘页的 Qt 面板与 Web 页共用。
# 坐标轴约定（固定不随拖动变化）：y 轴=数量从 0 起、上限随曲线峰值外扩；
# x 轴按维度——置信度固定 0~1（两位小数）；面积/短边/长边从 0 到本批最大值
# 外扩一部分（整数刻度）；灰度差两位小数；无上界的分数语义按数据动态规划。
# 轴规划取全量数据集（已评估+未评估一起），范围切换不重排轴。

# 维度规格：key → (显示名, 小数位, 步长, 无数据时的 x 轴上限)
DIM_SPECS = {
    "score": ("置信度", 2, 0.05, 1.0),
    "area": ("面积", 0, 10.0, 1000.0),
    "short": ("短边", 0, 5.0, 200.0),
    "long": ("长边", 0, 5.0, 400.0),
    "gray_diff": ("灰度差", 2, 1.0, 100.0),
}
DIM_ORDER = ("score", "area", "short", "long", "gray_diff")
DIM_DEFAULTS = {"area": 0.0, "short": 0.0, "long": 0.0, "gray_diff": 15.0}

TICK_TARGET = 6          # x 轴主刻度目标个数
Y_PAD = 1.15             # y 轴上限外扩系数
X_PAD = 1.10             # 非 score 维 x 轴上限外扩系数
N_BINS = 20              # 非 score 维目标分箱数


def dim_label(key: str) -> str:
    return DIM_SPECS.get(key, (key,))[0]


def dim_decimals(key: str) -> int:
    return int(DIM_SPECS.get(key, (None, 2))[1])


def nice_ceil(v: float) -> float:
    """向上取到 1/2/2.5/5×10^k 的"好看"刻度（坐标轴上限与箱宽外扩用）。"""
    import numpy as np

    if v <= 0:
        return 0.0
    exp = 10.0 ** np.floor(np.log10(v))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if v <= m * exp:
            return float(m * exp)
    return 10.0 * float(exp)


def axis_ticks(x_max: float, decimals: int) -> list:
    """固定 x 轴主刻度 [(值, 文本)...]，格式随维度小数位。"""
    import numpy as np

    step = nice_ceil(x_max / TICK_TARGET) if x_max > 0 else 1.0
    vals = np.arange(0.0, x_max + step * 0.5, step)
    return [(round(float(v), decimals), f"{v:.{decimals}f}")
            for v in vals if v <= x_max + 1e-9]


def score_unbounded(stats: dict) -> bool:
    """分数语义是否无上界（如异常分数 z）：x 轴按数据动态规划。"""
    rng = ((stats or {}).get("score_semantics") or {}).get("range") or [0.0, 1.0]
    return len(rng) > 1 and rng[1] is None


def score_label(stats: dict) -> str:
    """score 维显示名：取模型分数语义元数据，缺省「置信度」。"""
    sem = (stats or {}).get("score_semantics") or {}
    return str(sem.get("name") or DIM_SPECS["score"][0])


def score_spec(stats: dict) -> tuple:
    """score 维规格 (显示名, 小数位, 步长, 默认轴上限)，随语义切换。"""
    if score_unbounded(stats):
        return (score_label(stats), 2, 0.5, 10.0)
    return DIM_SPECS["score"]


def axis_values(stats: dict, key: str) -> list:
    """本批数据该维度全部检出值（x 轴规划用，含未过阈值的）。

    per_image 无逐检出记录时回退 dims 汇总表（旧缓存/轻量 stats 兼容）。
    """
    from ..engine.metrics.batch_match import DET_COL

    col = DET_COL.get(key)
    if col is None:
        return []
    vals = []
    for img in ((stats or {}).get("per_image") or []):
        for rec in img.get("dets") or []:
            v = rec[col]
            if v is not None:
                vals.append(float(v))
    if vals:
        return vals
    d = ((stats or {}).get("dims") or {}).get(key) or {}
    out = []
    for b in ("green", "red_defect", "red_ok"):
        out.extend(float(v) for v in (d.get(b) or []))
    return out


def plan_axis(stats: dict, key: str) -> tuple:
    """固定轴规划 → (x 上限, 扫描点)。

    score 的 conf/prob 语义恒 [0,1] 按 0.05；z 语义与其余维度按数据动态
    规划（约 20 档、档宽取整，轴上限=档宽×档数，边界不越轴）；无数据退
    默认上限。
    """
    import numpy as np

    if key == "score":
        _name, _dec, _step, default_max = score_spec(stats)
        if not score_unbounded(stats):
            return 1.0, list(np.linspace(0.0, 1.0, 21))
        vals = axis_values(stats, key)
        if not vals:
            return float(default_max), list(
                np.linspace(0.0, float(default_max), N_BINS + 1))
        raw = max(vals) * X_PAD
        w = max(nice_ceil(raw / N_BINS), 0.5)
        n = max(2, int(np.ceil(raw / w)))
        x_max = w * n
        return x_max, list(np.linspace(0.0, x_max, n + 1))
    min_w = 1.0 if DIM_SPECS[key][1] == 0 else 0.01
    vals = axis_values(stats, key)
    if not vals:
        x_max = float(DIM_SPECS[key][3])
        return x_max, list(np.linspace(0.0, x_max, N_BINS + 1))
    raw = max(vals) * X_PAD
    w = max(nice_ceil(raw / N_BINS), min_w)
    n = max(2, int(np.ceil(raw / w)))
    x_max = w * n
    return x_max, list(np.linspace(0.0, x_max, n + 1))


def initial_dim_state(stats: dict, conf: float) -> dict:
    """面板初始维度状态 {key: {"thr", "enabled"}}：score 维启用且阈值取
    批量 conf（分数语义按互逆换算），其余维度有数据才出现、默认不参与。"""
    stats = stats or {}
    state = {"score": {"thr": conf_to_score(stats.get("score_semantics") or {}, conf),
                       "enabled": True}}
    for key in DIM_ORDER[1:]:
        d = (stats.get("dims") or {}).get(key) or {}
        has_dims = any(d.get(b) for b in ("green", "red_defect", "red_ok"))
        if has_dims or axis_values(stats, key):
            state[key] = {"thr": float(DIM_DEFAULTS.get(key, 0.0)),
                          "enabled": False}
    return state


