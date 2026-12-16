"""项目复盘命令：复盘批量（一次性引擎作业）+ 阈值面板的数据通道。

分组/扫描/指标全部复用 review_logic 与 batch_match 的纯实现——页面只
消费计算结果，不重写口径；拖阈值只重算不重推理。
"""

import logging
import threading
import time
from pathlib import Path

from ...engine import detection_flow as df
from ...engine.flow.threshold_flow import save_threshold_flow
from ...engine.io_utils import list_images
from ...engine.metrics import batch_match as bm
from ...jobs import JobRejected
from ...testing.review_logic import (
    DIM_SPECS,
    Y_PAD,
    axis_ticks,
    classify_images,
    det_passes,
    det_record,
    dim_label,
    image_groups,
    initial_dim_state,
    is_conf_like,
    nice_ceil,
    plan_axis,
    score_label,
    score_spec,
    sweep_group_counts,
)
from ..catalog import command
from ..errors import BridgeError

log = logging.getLogger(__name__)

WORKER_MODULE = "xccv.jobs.workers.infer_worker"
_FLOW_FILE = "检出流程.json"
_VERDICT_FILE = ("检出结果", "复判.json")
_COMPARE_FILE = ("检出结果", "比对.json")
_ENTRY_KEYS = ("file", "path", "gt", "missed", "fp", "fp_ok", "is_ok", "unjudged")
_start_lock = threading.Lock()


class ReviewState:
    """一次复盘完成的产物（内存态）：结果、GT 匹配统计、类别与参数。"""

    def __init__(self, metrics: dict):
        self.results = list(metrics.get("results") or [])
        self.stats = dict(metrics.get("stats") or {})
        self.classes = list(metrics.get("classes") or [])
        self.weights = str(metrics.get("weights") or "")
        self.conf = float(metrics.get("conf") or 0.25)
        self.iou = float(metrics.get("iou") or 0.2)
        self.project_dir = ""
        self.dataset_dir = ""
        self.by_path = {str(r.get("path")): r for r in self.results}

    @property
    def task(self) -> str:
        return str(self.stats.get("task") or "detection")


class _ReviewJob:
    """复盘作业生命周期：一次性引擎子进程的事件 → 页面事件。"""

    def __init__(self, be, weights: Path, dataset: Path, project_dir: Path,
                 conf: float, iou: float):
        self.be = be
        self.weights, self.dataset, self.project_dir = weights, dataset, project_dir
        self.conf, self.iou = conf, iou
        self.handle = None
        self.finished = False
        self.cancelled = False
        # worker 逐图流式帧（大集不分单行 JSON）：done 时拼回 ReviewState
        self.results: list[dict] = []
        self.stats_rows: list[dict] = []

    def start(self) -> None:
        from ...app_paths import app_root, engine_python

        self.handle = self.be.runner.spawn(
            "review",
            [engine_python(), "-m", WORKER_MODULE,
             "--review-weights", str(self.weights),
             "--review-dataset", str(self.dataset),
             "--review-project-dir", str(self.project_dir),
             "--conf", str(self.conf), "--iou", str(self.iou)],
            cwd=str(app_root()), on_event=self._on_event,
            on_exit=self._on_exit, name="review")

    def cancel(self) -> None:
        self.cancelled = True
        if self.handle is not None and not self.handle.exited.is_set():
            self.be.runner.cancel(self.handle, graceful=False)

    def _on_event(self, obj: dict) -> None:
        ev = obj.get("event")
        if ev == "progress":
            self.be.publish("review.progress", {
                "done": int(obj.get("done") or 0),
                "total": int(obj.get("total") or 0),
                "name": str(obj.get("text") or ""), "frac": obj.get("frac")})
        elif ev == "review_image":
            data = obj.get("data")
            if isinstance(data, dict):
                self.results.append(data)
        elif ev == "review_stats_row":
            data = obj.get("data")
            if isinstance(data, dict):
                self.stats_rows.append(data)
        elif ev == "done":
            self.finished = True
            # done 即摘除作业引用：state() 的 running 随之为 False——
            # 子进程收尾（显存清理等）晚于 done 数秒，若等 on_exit 才清，
            # 页面在这段窗口内查询会拿到 running=True 且再无人纠正
            # （表现为"复盘完成按钮仍转圈"）。
            if getattr(self.be, "_review_job", None) is self:
                self.be._review_job = None
            if obj.get("ok"):
                self._finish_ok(obj.get("metrics") or {})
            else:
                self.be.publish("review.failed",
                                {"message": str(obj.get("message") or "复盘失败")})

    def _on_exit(self, code: int) -> None:
        self.finished = True
        if getattr(self.be, "_review_job", None) is self:
            self.be._review_job = None
        if self.cancelled:
            self.be.publish("review.cancelled", {})
        elif code != 0:
            tail = getattr(self.handle, "stderr_tail", [])[-6:]
            log.error("复盘子进程异常退出（代码 %s）：%s", code, tail)
            self.be.publish("review.failed",
                            {"message": f"复盘进程异常退出（代码 {code}）"})

    def _finish_ok(self, metrics: dict) -> None:
        # 新 worker：results / stats.per_image 走逐图帧；旧 worker / 兼容
        # 路径直接带整包时按原样使用（不覆盖已有键）。
        metrics = dict(metrics)
        results = getattr(self, "results", [])
        stats_rows = getattr(self, "stats_rows", [])
        if results:
            metrics.setdefault("results", results)
        stats = dict(metrics.get("stats") or {})
        if stats_rows:
            stats.setdefault("per_image", stats_rows)
        elif "per_image" not in stats:
            stats["per_image"] = []
        metrics["stats"] = stats
        state = ReviewState(metrics)
        state.project_dir = str(self.project_dir)
        state.dataset_dir = str(self.dataset)
        self.be.review = state
        self.be.publish("review.done", {
            "images": len(state.results),
            "detections": sum(len(r.get("detections") or [])
                              for r in state.results),
            "task": state.task,
            "gt_available": bool(state.stats.get("gt_available")),
            "gt_skipped_shapes": int(state.stats.get("gt_skipped_shapes") or 0)})


def _require(be) -> ReviewState:
    if be.review is None:
        raise BridgeError("bad_args", "请先开始复盘")
    return be.review


def _thresholds(value) -> dict:
    return {str(k): float(v) for k, v in (value or {}).items()}


def _scope(value) -> str:
    return "unjudged" if value == "unjudged" else "evaluated"


def _dim_spec(stats: dict, dim: str) -> tuple:
    return score_spec(stats) if dim == "score" else DIM_SPECS[dim]


@command("review.start", required=("weights", "dataset_dir", "project_dir"),
         optional=("conf", "iou"),
         desc="复盘批量（进度 review.progress，结束 review.done/failed/cancelled）")
def review_start(be, args):
    if be.review_alive():
        raise BridgeError("busy", "复盘正在进行中")
    weights = Path(str(args.get("weights") or ""))
    dataset = Path(str(args.get("dataset_dir") or ""))
    project_dir = Path(str(args.get("project_dir") or ""))
    if not weights.is_file():
        raise BridgeError("bad_args", f"权重文件不存在：{weights}")
    if not dataset.is_dir():
        raise BridgeError("bad_args", f"数据集目录不存在：{dataset}")
    if not list_images(dataset):
        raise BridgeError("bad_args", f"数据集无图片：{dataset}")
    project_dir.mkdir(parents=True, exist_ok=True)
    be.review = None      # 重新复盘：旧结果让位
    job = _ReviewJob(be, weights, dataset, project_dir,
                     float(args.get("conf", 0.25)), float(args.get("iou", 0.2)))
    with _start_lock:
        if be.review_alive():
            raise BridgeError("busy", "复盘正在进行中")
        # 先登记后启动：瞬时退出由 _on_exit 按身份清理，失败回滚引用
        be._review_job = job
        try:
            job.start()
        except JobRejected as e:
            if getattr(be, "_review_job", None) is job:
                be._review_job = None
            raise BridgeError("busy", str(e)) from e
        except Exception as e:
            if getattr(be, "_review_job", None) is job:
                be._review_job = None
            raise BridgeError("internal", f"复盘子进程启动失败：{e}") from e
    return {"pid": job.handle.pid}


@command("review.cancel", desc="取消进行中的复盘")
def review_cancel(be, args):
    if not be.review_alive():
        return {"cancelled": False}
    be._review_job.cancel()
    be._review_job = None
    return {"cancelled": True}


@command("review.state", desc="最近一次复盘的状态摘要（页面恢复/切页用）")
def review_state(be, args):
    st = be.review
    running = be.review_alive()
    if st is None:
        return {"review": None, "running": running}
    stats = st.stats
    dim_state = initial_dim_state(stats, st.conf)
    axes = {}
    for key in dim_state:
        spec = _dim_spec(stats, key)
        x_max = float(plan_axis(stats, key)[0])
        axes[key] = {"x_max": x_max, "decimals": int(spec[1]),
                     "step": float(spec[2]),
                     "label": score_label(stats) if key == "score"
                     else dim_label(key),
                     "ticks": axis_ticks(x_max, int(spec[1]))}
    return {"review": {
        "weights": st.weights,
        "weights_name": Path(st.weights).name,
        "dataset_dir": st.dataset_dir,
        "project_dir": st.project_dir,
        "conf": st.conf, "iou": st.iou, "task": st.task,
        "score_semantics": dict(stats.get("score_semantics") or {}),
        "gt_available": bool(stats.get("gt_available")),
        "gt_skipped_shapes": int(stats.get("gt_skipped_shapes") or 0),
        "images": len(st.results),
        "detections": sum(len(r.get("detections") or []) for r in st.results),
        "dim_state": dim_state,
        "axes": axes,
    }, "running": running}


@command("review.groups", required=("thresholds", "scope"),
         desc="按阈值把本批图分成 正确/漏检/过检（或 OK/NG）——零重推理")
def review_groups(be, args):
    st = _require(be)
    scope = _scope(args.get("scope"))
    groups = classify_images(st.stats, _thresholds(args.get("thresholds")))
    buckets = {k: [{kk: e.get(kk) for kk in _ENTRY_KEYS} for e in v]
               for k, v in image_groups(groups, scope).items()}
    return {"scope": scope, "mode": st.task, "buckets": buckets,
            "counts": {"correct": len(groups["correct"]),
                       "missed": len(groups["missed"]),
                       "over": len(groups["over"]),
                       "unjudged": int(groups.get("unjudged") or 0),
                       "ok": int(groups.get("unjudged_ok") or 0),
                       "ng": int(groups.get("unjudged_ng") or 0),
                       "total": int(groups.get("total") or 0)}}


@command("review.sweep", required=("dim", "scope"), optional=("fixed",),
         desc="阈值扫描曲线（图口径：各分组图数随阈值变化）")
def review_sweep(be, args):
    st = _require(be)
    stats = st.stats
    dim = str(args.get("dim") or "score")
    if dim not in DIM_SPECS:
        raise BridgeError("bad_args", f"未知维度：{dim}")
    fixed = {k: v for k, v in _thresholds(args.get("fixed")).items() if v > 0}
    scope = _scope(args.get("scope"))
    x_max, xs = plan_axis(stats, dim)
    no_gt = bool(not stats.get("gt_available"))
    if scope == "unjudged":
        sw = bm.sweep_unjudged(stats, dim, xs, fixed)
        series = {"ok": sw["ok"], "ng": sw["ng"]}
    elif no_gt:
        # 无 GT 的生产图只给"有检出过阈图数"一条曲线
        series = {"over": bm.sweep_unjudged(stats, dim, xs, fixed)["ng"]}
    else:
        sw = sweep_group_counts(stats, dim, xs, fixed)
        series = {"correct": sw["correct"], "over": sw["over"],
                  "missed": sw["missed"]}
    top = max((int(max(v)) for v in series.values() if v), default=0)
    spec = _dim_spec(stats, dim)
    return {"dim": dim, "scope": scope,
            "xs": [round(float(x), 6) for x in xs],
            "series": series,
            "x_max": float(x_max),
            "y_max": float(max(nice_ceil(top * Y_PAD), 4)),
            "ticks": axis_ticks(x_max, int(spec[1])),
            "decimals": int(spec[1]), "step": float(spec[2]),
            "label": score_label(stats) if dim == "score" else dim_label(dim),
            "no_gt": no_gt}


@command("review.metrics", required=("dim", "thr", "scope"), optional=("fixed",),
         desc="当前阈值处指标（已评估=精确率/召回率/OK 误检；未评估=NG/OK 图数）")
def review_metrics(be, args):
    st = _require(be)
    stats = st.stats
    dim = str(args.get("dim") or "score")
    thr = float(args.get("thr") or 0.0)
    fixed = {k: v for k, v in _thresholds(args.get("fixed")).items() if v > 0}
    if _scope(args.get("scope")) == "unjudged":
        m = bm.sweep_metrics(stats, dim, thr, fixed)
        return {"scope": "unjudged", "ng_img": m["ng_img"], "ok_img": m["ok_img"]}
    has_per_dets = any(not bm._is_unjudged(img) and img.get("dets")
                       for img in stats.get("per_image") or [])
    if not has_per_dets:
        # 无逐检出记录（旧缓存/轻量统计）：回退 dims 汇总口径
        m = (bm.threshold_metrics(stats, thr) if dim == "score"
             else bm.threshold_metrics_for(stats, dim, thr))
    else:
        m = bm.sweep_metrics(stats, dim, thr, fixed)
    return {"scope": "evaluated", "precision": m.get("precision"),
            "recall": m.get("recall"),
            "ok_fp_per_img": m.get("ok_fp_per_img"),
            "tp": m.get("tp"), "fp": m.get("fp")}


@command("review.result", required=("path",), optional=("thresholds",),
         desc="单图复盘结果 + 逐检出是否过阈（单图结果窗叠加渲染用）")
def review_result(be, args):
    st = _require(be)
    entry = st.by_path.get(str(args.get("path") or ""))
    if entry is None:
        raise BridgeError("not_found", "该图不在本次复盘结果中")
    thresholds = _thresholds(args.get("thresholds"))
    passed = [det_passes(det_record(d), thresholds)
              for d in entry.get("detections") or []]
    return {"entry": entry, "passed": passed}


# ---- 复判与回流（四状态标记 + 回流训练集「待标注」） ----

def _verdict_path(st) -> Path:
    base = Path(st.project_dir or Path(st.weights).parent.parent)
    return base.joinpath(*_VERDICT_FILE)


def _verdict_snapshot(st) -> dict:
    from ...testing.batch_review import load_review, review_stats

    review = load_review(_verdict_path(st))
    # 建议状态口径 = GT 匹配 per_image（gt/missed/fp），与桌面端复判对话框同源
    per_image = list(st.stats.get("per_image") or []) or st.results
    return {"review_path": str(_verdict_path(st)), "by_path": review,
            "stats": review_stats(review, per_image)}


@command("review.verdicts", desc="全部复判状态与四状态统计（复判.json 与分组徽章）")
def review_verdicts(be, args):
    return _verdict_snapshot(_require(be))


@command("review.verdict", required=("path", "status"),
         desc="标记单图复判状态（正常/漏检/过检/存疑/未判=清除覆盖）")
def review_verdict(be, args):
    from ...testing.batch_review import STATUSES, load_review, save_review

    st = _require(be)
    path = str(args.get("path") or "")
    if path not in st.by_path:
        raise BridgeError("not_found", "该图不在本次复盘结果中")
    status = str(args.get("status") or "")
    if status not in STATUSES:
        raise BridgeError("bad_args", f"状态须为 {'/'.join(STATUSES)}")
    vpath = _verdict_path(st)
    review = load_review(vpath)
    if status == "未判":
        review.pop(path, None)   # 清除=回到"建议即状态"
    else:
        review[path] = {"status": status,
                        "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_review(vpath, review)
    snap = _verdict_snapshot(st)
    snap["path"] = path
    snap["status"] = status
    be.publish("review.verdicts_changed", snap)
    return snap


@command("review.reflow", required=("paths",),
         desc="回流所选图到数据集「待标注」（有 GT 带原标注，无 GT 带预测框；"
              "sha1 台账防重复回流并记录批次）")
def review_reflow(be, args):
    from ...testing.batch_review import execute_reflow, plan_reflow
    from ...testing.reflow_ledger import (
        file_sha1,
        filter_new,
        load_ledger,
        record_batch,
        save_ledger,
    )

    st = _require(be)
    paths = args.get("paths") or []
    if not isinstance(paths, list) or not paths:
        raise BridgeError("bad_args", "paths 须为非空图片路径列表")
    group = str(args.get("group") or "")
    dataset = st.dataset_dir or str(Path(st.weights).parent.parent)
    dst_dir = Path(dataset) / "待标注"
    ledger = load_ledger(dst_dir)
    items = []
    for path in paths:
        entry = st.by_path.get(str(path))
        if entry is None:
            raise BridgeError("not_found", f"该图不在本次复盘结果中：{path}")
        items.append({"path": str(path), "sha1": file_sha1(Path(str(path))),
                      "status": group})
    fresh, skipped = filter_new(ledger, items)
    actions = []
    for it in fresh:
        entry = st.by_path.get(it["path"])
        plan = plan_reflow(entry, entry, Path(dataset))
        if plan:
            plan["_item"] = it
            actions.append(plan)
    copied, errors = execute_reflow(actions)
    # 台账只登记实际落盘的图（按 dst_image 存在性判定，防复制失败误记账）
    done = [a for a in actions if a["dst_image"].is_file()]
    batch = ""
    if done:
        entries = [{"path": a["_item"]["path"], "sha1": a["_item"]["sha1"],
                    "status": a["_item"]["status"],
                    "used_prediction": bool(a.get("used_prediction"))} for a in done]
        batch = record_batch(dst_dir, ledger, entries, group)
        save_ledger(dst_dir, ledger)
    log.info("复盘回流: %d/%d 张 → %s（跳过重复 %d，批次 %s）",
             copied, len(paths), dst_dir, len(skipped), batch or "-")
    return {"copied": copied, "requested": len(paths), "errors": errors,
            "dst_dir": str(dst_dir), "skipped": skipped, "batch": batch}


# ---- 模型 A/B 比对（B 权重复推作业 + 逐图优势分） ----

class _CompareJob:
    """A/B 比对作业：B 权重对同一数据集复推一次 → 逐图优势分 → 落盘。"""

    def __init__(self, be, st, weights_b: Path, conf: float, iou: float):
        self.be = be
        self.st = st
        self.weights_b = weights_b
        self.conf = conf
        self.iou = iou
        self.handle = None

    def start(self) -> None:
        from ...app_paths import app_root, engine_python

        self.handle = self.be.runner.spawn(
            "review",
            [engine_python(), "-m", WORKER_MODULE,
             "--review-weights", str(self.weights_b),
             "--review-dataset", self.st.dataset_dir,
             "--review-project-dir", self.st.project_dir,
             "--conf", str(self.conf), "--iou", str(self.iou)],
            cwd=str(app_root()), on_event=self._on_event,
            on_exit=self._on_exit, name="compare")

    def cancel(self) -> None:
        if self.handle is not None and not self.handle.exited.is_set():
            self.be.runner.cancel(self.handle, graceful=False)

    def _on_event(self, obj: dict) -> None:
        ev = obj.get("event")
        if ev == "progress":
            self.be.publish("review.compare_progress", {
                "done": int(obj.get("done") or 0),
                "total": int(obj.get("total") or 0),
                "name": str(obj.get("text") or ""), "frac": obj.get("frac")})
        elif ev == "done":
            if getattr(self.be, "_compare_job", None) is self:
                self.be._compare_job = None
            if obj.get("ok"):
                try:
                    self._finish(obj.get("metrics") or {})
                except Exception as e:
                    log.exception("A/B 比对汇总失败")
                    self.be.publish("review.compare_failed",
                                    {"message": str(e)})
            else:
                self._drop_inflight()
                self.be.publish("review.compare_failed",
                                {"message": str(obj.get("message") or "复推失败")})

    def _drop_inflight(self) -> None:
        key = getattr(self.be, "_compare_key_of_job", None)
        if key is not None and self.be._compare_cache.get(key) is None:
            self.be._compare_cache.pop(key, None)
            self.be._compare_key_of_job = None

    def _on_exit(self, code: int) -> None:
        if getattr(self.be, "_compare_job", None) is self:
            self.be._compare_job = None
        if code != 0:
            self._drop_inflight()
            tail = getattr(self.handle, "stderr_tail", [])[-6:]
            log.error("A/B 复推子进程异常退出（代码 %s）：%s", code, tail)
            self.be.publish("review.compare_failed",
                            {"message": f"复推进程异常退出（代码 {code}）"})

    def _finish(self, metrics_b: dict) -> None:
        from ...testing.model_compare import (
            build_compare_payload,
            compare_batch,
        )

        predictions_b = {str(r.get("path")): list(r.get("detections") or [])
                         for r in metrics_b.get("results") or []}
        if self.be._compare_key_of_job is not None:
            # 回填复推缓存（同参数重开免重推；含 None 占位的在途键）
            self.be._compare_cache[self.be._compare_key_of_job] = predictions_b
            self.be._compare_key_of_job = None
        records = compare_batch(self.st.results, predictions_b,
                                iou_thr=float(
                                    (self.st.stats.get("eval_iou")) or 0.5))
        payload = build_compare_payload(
            Path(self.st.weights).name, self.weights_b.name,
            self.conf, self.iou, records)
        out = Path(self.st.project_dir or Path(self.st.weights).parent) \
            .joinpath(*_COMPARE_FILE)
        from ...testing.model_compare import save_compare_json

        save_compare_json(out, payload)
        log.info("A/B 比对完成: %s（%d 图）", out, len(records))
        self.be.publish("review.compare_done", {
            "summary": payload["summary"],
            "records": records,
            "model_a": payload["model_a"],
            "model_b": payload["model_b"],
            "path": str(out)})


def _compare_base(st) -> Path:
    return Path(st.project_dir or Path(st.weights).parent)


@command("review.compare", required=("weights_b",), optional=("conf", "iou"),
         desc="模型 A/B 比对：B 权重对同一数据集复推（进度 review.compare_progress，"
              "完成 review.compare_done，失败 review.compare_failed；同参数命中缓存免重推）")
def review_compare(be, args):
    st = _require(be)
    weights_b = Path(str(args.get("weights_b") or ""))
    if not weights_b.is_file():
        raise BridgeError("bad_args", f"B 权重不存在：{weights_b}")
    if be.compare_alive():
        raise BridgeError("busy", "A/B 比对复推正在进行中")
    conf = float(args.get("conf") if args.get("conf") is not None else st.conf)
    iou = float(args.get("iou") if args.get("iou") is not None else st.iou)
    # 缓存：同 B 权重+参数+数据集的重开免重推（比对结论不随会话变化）
    cache_key = (str(weights_b), round(conf, 4), round(iou, 4),
                 st.dataset_dir)
    cached = be._compare_cache.get(cache_key)
    if cached is not None:
        from ...testing.model_compare import (
            build_compare_payload,
            compare_batch,
            save_compare_json,
        )

        records = compare_batch(
            st.results, cached, iou_thr=float(st.stats.get("eval_iou") or 0.5))
        payload = build_compare_payload(
            Path(st.weights).name, weights_b.name, conf, iou, records)
        out = _compare_base(st).joinpath(*_COMPARE_FILE)
        save_compare_json(out, payload)
        return {"cached": True, "summary": payload["summary"],
                "records": records, "model_a": payload["model_a"],
                "model_b": payload["model_b"], "path": str(out)}
    if not st.dataset_dir:
        raise BridgeError("bad_args", "复盘缺少数据集目录，无法复推 B 权重")
    job = _CompareJob(be, st, weights_b, conf, iou)
    with _start_lock:
        if be.compare_alive():
            raise BridgeError("busy", "A/B 比对复推正在进行中")
        # 先登记后启动：瞬时退出按身份清理，启动失败回滚引用与占位
        be._compare_job = job
        be._compare_cache[cache_key] = None   # 占位：作业在途
        be._compare_key_of_job = cache_key
        try:
            job.start()
        except JobRejected as e:
            if getattr(be, "_compare_job", None) is job:
                be._compare_job = None
            job._drop_inflight()
            raise BridgeError("busy", str(e)) from e
        except Exception as e:
            if getattr(be, "_compare_job", None) is job:
                be._compare_job = None
            job._drop_inflight()
            raise BridgeError("internal", f"A/B 复推子进程启动失败：{e}") from e
    return {"started": True, "pid": job.handle.pid if job.handle else None}


def _threshold_label(st: ReviewState) -> str:
    sem = st.stats.get("score_semantics") or {}
    if is_conf_like(sem):
        return "conf"
    return f"{sem.get('name')}（{sem.get('key')}）"


@command("review.apply_conf", required=("conf",),
         desc="把 score 维阈值写入项目「检出流程」置信度节点（含留痕），当前会话即时生效")
def review_apply_conf(be, args):
    st = _require(be)
    conf = float(args.get("conf"))
    base = Path(st.project_dir or Path(st.weights).parent.parent)
    flow_path = base / _FLOW_FILE
    flow = df.load_flow(flow_path) or df.new_flow()
    node = next((n for n in flow.get("nodes", [])
                 if n.get("op") == "confidence"), None)
    if node is None:
        node = {"op": "confidence", "params": {}}
        flow.setdefault("nodes", []).insert(0, node)
    stats = st.stats
    node.setdefault("params", {})
    node["params"]["min"] = round(float(conf), 2)
    # 留痕：normalize_flow 保留节点的额外参数键（apply_flow 不读）
    node["params"]["note"] = (
        f"{time.strftime('%Y-%m-%d %H:%M')} 测试平台阈值面板：基于批量 "
        f"{stats.get('n_gt_images', 0)} 张有标注图"
        f"（GT {stats.get('gt_total', 0)} 实例）")
    df.save_flow(flow_path, flow)
    label = _threshold_label(st)
    mismatch, applied_live = [], False
    # 当前会话已加载同一权重时立即生效（标准页推理按新阈值过滤）
    info = be.infer.info
    if info is not None and be.infer.active \
            and _same_path(info.get("path"), st.weights):
        try:
            res = be.infer.call("set_flow", flow=flow, path=str(flow_path),
                                base=str(base), timeout=60)
            mismatch = list((res.get("flow") or {}).get("mismatch") or [])
            applied_live = True
        except Exception as e:  # noqa: BLE001
            log.warning("检出流程热替换失败: %s", e)
    return {"flow_path": str(flow_path), "label": label, "conf": conf,
            "mismatch": mismatch, "applied_live": applied_live}


@command("review.generate_flow", required=("dims",),
         desc="按启用维度阈值生成流程图模板（<模型目录>/flow/<时间>_<模型名>.json）")
def review_generate_flow(be, args):
    st = _require(be)
    dims = _thresholds(args.get("dims"))
    positive = {k: v for k, v in dims.items() if v > 0}
    if not positive:
        raise BridgeError("bad_args", "请先拖动阈值线或键入阈值启用至少一个维度")
    weights = Path(st.weights)
    try:
        path = save_threshold_flow(weights.parent.parent, weights.stem, positive,
                                   str(weights), task=st.task)
    except OSError as e:
        raise BridgeError("internal", f"写入流程文件失败：{e}") from e
    return {"path": str(path), "dims": positive}


def _same_path(a, b) -> bool:
    try:
        import os

        return os.path.normcase(os.path.abspath(str(a))) == \
            os.path.normcase(os.path.abspath(str(b)))
    except Exception:
        log.debug("same-path compare fallback: %s vs %s", a, b, exc_info=True)
        return str(a) == str(b)

