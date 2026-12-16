"""训练平台命令：训练启动/停止/状态与历史记录（桥命令通道）。

训练执行不在桥进程内：training.start 经 jobs 运行器拉起引擎子进程
（xccv.training.train_worker，协议 v1）——子进程事件（status/batch/epoch/
done）转桥推送（training.*），UI 进程零 torch。与 Qt 训练窗共用同一
并发闸（train 类全局互斥）与 project.json 单一参数源；项目参数经
project.save（白名单字段）落盘后启动，训练侧只认 project.json。
"""

import logging
import random
import shutil
import threading
from dataclasses import MISSING
from datetime import datetime
from pathlib import Path

from ...jobs import JobRejected
from ...training import train_lock
from ...training.project import create_project, delete_project, load_project
from ..catalog import command
from ..errors import BridgeError
from .projects import _project_dict

log = logging.getLogger(__name__)

WORKER_MODULE = "xccv.training.train_worker"
_STOP_GRACE_SEC = 150   # 与 Qt 侧 TrainProc 同口径（覆盖 YOLO 最终验证/瘦身落盘）
_start_lock = threading.Lock()


class _TrainJob:
    """训练作业生命周期：引擎子进程事件 → 桥推送（training.*）。

    epoch 逐轮日志在句柄内累积，training.state 随快照返回——页面刷新/
    桥重连后曲线可恢复（与自愈复位同语义）。
    """

    def __init__(self, be, project, run_dir: Path):
        self.be = be
        self.project = project
        self.run_dir = run_dir
        self.name = project.name
        self.handle = None
        self.finished = False
        self.cancelled = False
        self._result = None          # done 事件的 (ok, message)
        self._force_timer = None     # 优雅停止宽限强杀兜底（无 Qt 定时器可用）
        self.epochs = []             # [(epoch, logs), ...] 曲线恢复数据源
        self.last_status = {"text": "", "frac": None}
        self.train_pid = 0           # 训练子进程 pid（跨进程锁跟随 GPU 占用者）

    def start(self) -> None:
        from ...app_paths import app_root, engine_python

        self.handle = self.be.runner.spawn(
            "train",
            [engine_python(), "-m", WORKER_MODULE,
             "--project-file",
             str(Path(self.project.project_dir) / "project.json"),
             "--run-dir", str(self.run_dir)],
            cwd=str(app_root()), on_event=self._on_event,
            on_exit=self._on_exit, name=f"train-{self.name}")
        self.train_pid = int(self.handle.pid)
        # 锁跟随训练子进程：界面/桥退出后训练仍持锁，杜绝重开界面双开抢显存
        train_lock.bind_pid(self.train_pid)

    def stop(self) -> None:
        self.cancelled = True
        handle = self.handle
        if handle is None or handle.exited.is_set():
            return
        if not handle.send_stop():
            log.debug("停止请求写入 stdin 失败（走宽限期强杀兜底）")
        if self._force_timer is None:
            timer = threading.Timer(_STOP_GRACE_SEC, self._force_kill)
            timer.daemon = True
            self._force_timer = timer
            timer.start()

    def _force_kill(self) -> None:
        handle = self.handle
        if handle is None or handle.exited.is_set():
            return
        log.warning("训练子进程未在宽限期 %ss 内退出，强制终止（PID %s）",
                    _STOP_GRACE_SEC, handle.pid)
        self.be.runner.cancel(handle, graceful=False)

    def _clear_timer(self) -> None:
        if self._force_timer is not None:
            self._force_timer.cancel()
            self._force_timer = None

    def _on_event(self, obj: dict) -> None:
        ev = obj.get("event")
        if ev == "status":
            self.last_status = {"text": str(obj.get("text") or ""),
                                "frac": (None if obj.get("frac") is None
                                         else float(obj["frac"]))}
            self.be.publish("training.status", dict(self.last_status))
        elif ev == "batch":
            self.be.publish("training.batch", {
                "epoch": int(obj.get("epoch") or 0),
                "batch": int(obj.get("batch") or 0),
                "total": int(obj.get("total") or 0)})
        elif ev == "epoch":
            entry = {"epoch": int(obj.get("epoch") or 0),
                     "logs": dict(obj.get("logs") or {})}
            self.epochs.append(entry)
            self.be.publish("training.epoch", dict(entry))
        elif ev == "done":
            self._result = (bool(obj.get("ok")), str(obj.get("message") or ""))

    def _on_exit(self, code: int) -> None:
        self.finished = True
        self._clear_timer()
        if getattr(self.be, "_train_job", None) is self:
            self.be._train_job = None
        # 训练子进程已退出→释放跨进程闸（done/failed/cancelled/崩溃统一收尾）
        train_lock.release(getattr(self, "train_pid", 0) or None)
        run_dir = str(self.run_dir)
        if self.cancelled:
            # 停止语义：worker 优雅收尾（保存最优权重/指标）后退出，
            # metrics.json 状态为 interrupted——页面刷新记录并提示已停止
            self.be.publish("training.cancelled", {"run_dir": run_dir,
                                                   "name": self.name})
            return
        if self._result is None:
            tail = getattr(self.handle, "stderr_tail", [])[-6:]
            log.error("训练子进程异常退出（代码 %s）：%s", code, tail)
            self.be.publish("training.failed", {
                "message": f"训练进程异常退出（代码 {code}）——"
                           "详情见 platform_data/logs/training.log",
                "name": self.name, "run_dir": run_dir})
            return
        ok, message = self._result
        if ok:
            self.be.publish("training.done", {"ok": True, "message": "",
                                              "name": self.name,
                                              "run_dir": run_dir})
        else:
            self.be.publish("training.failed", {"message": message or "训练失败",
                                                "name": self.name,
                                                "run_dir": run_dir})


def _run_dir_for(project) -> Path:
    """本次训练输出目录：<时间戳>_<模型名>（与 Qt 侧历史扫描口径一致）。"""
    model = (getattr(project, "model_name", "") or "").strip() or "model"
    return Path(project.model_dir) / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{model}"


@command("training.start", required=("name",),
         desc="启动训练（引擎子进程；事件 training.status/batch/epoch/done/"
              "failed/cancelled；train 类全局互斥）")
def training_start(be, args):
    name = str(args.get("name") or "")
    with _start_lock:
        if be._train_job is not None:
            raise BridgeError("busy", "已有训练任务在运行（并发互斥），请等待其结束后再开始")
        try:
            project = load_project(name)
        except Exception as e:
            raise BridgeError("not_found", f"项目读取失败：{e}") from e
        if not (getattr(project, "model_name", "") or "").strip():
            raise BridgeError("bad_args", "请先选择训练模型")
        # 跨进程互斥闸：与主界面窗口无关，重开界面/另一进程也拒绝第二个训练
        holder = train_lock.acquire(name)
        if holder is not None:
            raise BridgeError(
                "busy",
                f"已有训练任务在运行：项目「{holder.get('project', '?')}」"
                f"（开始于 {holder.get('started', '?')}，PID {holder.get('pid', '?')}）。"
                "请等待其完成或先停止，再启动新训练。")
        run_dir = _run_dir_for(project)
        job = _TrainJob(be, project, run_dir)
        # 先登记后启动：子进程瞬时退出时 _on_exit 能按身份清理，不会留死作业
        be._train_job = job
        try:
            job.start()
        except JobRejected as exc:
            if getattr(be, "_train_job", None) is job:
                be._train_job = None
            train_lock.release()
            raise BridgeError(
                "busy", "已有训练任务在运行（并发互斥），请等待其结束后再开始") from exc
        except Exception as e:
            if getattr(be, "_train_job", None) is job:
                be._train_job = None
            train_lock.release()
            raise BridgeError("internal", f"训练子进程启动失败：{e}") from e
        log.info("训练启动: 项目=%s 输出=%s", name, run_dir)
        return {"name": name, "run_dir": str(run_dir), "pid": job.handle.pid}


@command("training.stop", desc="请求停止当前训练（优雅路径，宽限期后强杀）")
def training_stop(be, args):
    job = be._train_job
    if job is None:
        return {"stopped": False}
    job.stop()
    return {"stopped": True}


@command("training.state", desc="训练状态快照（运行中项目/输出目录/已收轮次；刷新与重连恢复用）")
def training_state(be, args):
    job = be._train_job
    if job is None:
        return {"running": False, "name": "", "run_dir": "", "epochs": []}
    return {"running": True, "name": job.name, "run_dir": str(job.run_dir),
            "project": _project_dict(job.project),
            "epochs": [dict(e) for e in job.epochs],
            "last_status": dict(job.last_status)}


@command("training.history", required=("run_dir",),
         desc="训练记录详情（metrics.json：状态/参数快照/逐轮历史/最终指标/"
              "混淆矩阵/类别名单/错误信息——训练可视化页与历史回显数据源）")
def training_history(be, args):
    from ...engine.io_utils import read_json

    run_dir = Path(str(args.get("run_dir") or ""))
    metrics_file = run_dir / "metrics.json"
    if not metrics_file.is_file():
        raise BridgeError("not_found", f"训练记录不存在：{metrics_file}")
    m = read_json(metrics_file)
    final = dict(m.get("final") or {})
    # 分类与 OCR 将顶层指标写在 metrics 根部（final_val_top1 / best_val_top1 /
    # final_val_top5）；合并到 final，前端与实验对比可统一读取
    for top_k in ("final_val_top1", "best_val_top1", "final_val_top5"):
        if m.get(top_k) is not None and top_k not in final:
            final[top_k] = m[top_k]
    cfg = dict(m.get("config") or {})
    mp = cfg.get("model_params")
    if isinstance(mp, dict):
        for k, v in mp.items():
            cfg.setdefault(k, v)
    history = list(m.get("history") or [])
    meta: dict = {}
    for mk in ("memory_patches", "memory_nodes", "support_images",
               "train_ok_images", "val_ng_images", "val_ok_images",
               "ok_source", "neg_train_images"):
        if m.get(mk) is not None:
            meta[mk] = m[mk]
    if isinstance(m.get("charset"), list):
        meta["charset_size"] = len(m["charset"])
    # Loss 曲线自动判读（免训练范式无损失曲线，跳过判读）
    loss_diag = ""
    from ...engine.models.catalog import MODEL_META

    model_name = str(cfg.get("model_name") or "")
    is_free = MODEL_META.get(model_name, {}).get("train_mode") == "free"
    if not is_free and history:
        try:
            from ...training.loss_diagnosis import diagnose

            loss_diag = str((diagnose(history) or {}).get("text") or "")
        except Exception:
            log.debug("loss diagnosis failed", exc_info=True)
            loss_diag = ""
    return {"run_dir": str(run_dir),
            "status": str(m.get("status") or "unknown"),
            "config": cfg,
            "history": history,
            "final": final,
            "meta": meta,
            "loss_diagnosis": loss_diag,
            "confusion_matrix": m.get("confusion_matrix"),
            "classes": list(m.get("classes") or []),
            "error": str(m.get("error") or "")}


@command("training.delete_run", required=("run_dir",),
         desc="删除单条训练记录（run 目录连同权重/指标/导出数据一并删除，"
              "不可恢复；对齐 Qt「删除本条训练记录」）")
def training_delete_run(be, args):
    from ...training.project import PROJECTS_DIR, list_projects, load_project

    raw = Path(str(args.get("run_dir") or "")).resolve()
    if not raw.is_dir():
        raise BridgeError("not_found", f"训练记录不存在：{raw}")
    if not (raw / "metrics.json").is_file():
        raise BridgeError("bad_args", "目录不是训练记录（缺 metrics.json），已拒绝删除")
    # 防呆：只允许删除 projects 树或某项目模型储存树内的 run 目录
    #（model_dir 由用户自设，多在 projects 树外——历史记录列表本就从
    # model_dir 扫描，删除判定必须与扫描同源，否则全部被一票否决）
    roots = [PROJECTS_DIR.resolve()]
    for pname in list_projects():
        try:
            md = str(load_project(pname).model_dir or "").strip()
            if md:
                roots.append(Path(md).resolve())
        except Exception:
            log.debug("项目读取失败（不阻塞其余模型储存树判定）：%s", pname, exc_info=True)
            continue
    if not any(raw == r or r in raw.parents for r in roots):
        raise BridgeError("bad_args", "目录不在项目储存树内，已拒绝删除")
    if be._train_job is not None and Path(be._train_job.run_dir).resolve() == raw:
        raise BridgeError("busy", "该记录正在训练，无法删除")
    shutil.rmtree(raw, ignore_errors=True)
    log.info("训练记录删除: %s", raw)
    return {"deleted": str(raw)}


@command("project.delete", required=("name",),
         desc="删除训练项目（项目目录连同 project.json 与训练记录一并删除；"
              "对齐 Qt 卡片「删除」确认后的行为）")
def project_delete(be, args):
    name = str(args.get("name") or "")
    try:
        load_project(name)
    except ValueError as e:
        raise BridgeError("bad_args", str(e)) from e
    except Exception as e:
        raise BridgeError("not_found", f"项目读取失败：{e}") from e
    if be._train_job is not None and be._train_job.name == name:
        raise BridgeError("busy", "项目正在训练，无法删除")
    delete_project(name)
    log.info("训练项目删除: %s", name)
    return {"deleted": name}


@command("dataset.stats", required=("name",),
         desc="数据集统计（类别分布/图像尺寸/划分口径——信息页数据集可视化"
              "三图数据源；统计在桥工作线程执行）")
def dataset_stats_cmd(be, args):
    from ...training.dataset_stats import collect_stats

    try:
        p = load_project(str(args.get("name") or ""))
    except Exception as e:
        raise BridgeError("not_found", f"项目读取失败：{e}") from e
    try:
        st = collect_stats(p.task, Path(p.dataset_dir))
    except Exception as e:
        raise BridgeError("internal", f"数据集统计失败：{e}") from e
    return {"classes": list(st.classes), "class_counts": dict(st.class_counts),
            "n_images": int(st.n_images), "n_labeled": int(st.n_labeled),
            "n_ok": int(st.n_ok), "n_ignore": int(st.n_ignore),
            "widths": [int(w) for w in st.widths],
            "heights": [int(h) for h in st.heights],
            # 资产统计增强：目标覆盖 + 标注质量
            "n_annotated": int(st.n_annotated), "n_shapes": int(st.n_shapes),
            "n_small_shapes": int(st.n_small_shapes),
            "vertex_hist": dict(st.vertex_hist), "vertex_avg": float(st.vertex_avg)}


@command("dataset.health", required=("name",),
         desc="数据集体检（Qt 报告模式同口径：不均衡/样本过少/验证集覆盖/"
              "未标注/OK 负样本/忽略区域/疑似重复图/尺寸离群/缩放后过小实例；"
              "仅提示/警告两档不阻止训练；体检在桥工作线程执行）")
def dataset_health_cmd(be, args):
    from ...training.dev_options import load_options
    from ...training.preflight import project_health_issues

    try:
        p = load_project(str(args.get("name") or ""))
    except Exception as e:
        raise BridgeError("not_found", f"项目读取失败：{e}") from e
    opt = load_options()
    try:
        # 体检与缩放后过小实例校验：与 Qt 预检线程同一实现
        issues, report, _samples = project_health_issues(p, opt)
    except Exception as e:
        raise BridgeError("internal", f"数据体检失败：{e}") from e
    return {"issues": [{"level": "warn" if i.is_warning else "info",
                        "code": i.code, "title": i.title, "detail": i.detail,
                        "suggestion": i.suggestion}
                       for i in issues],
            "n_images": int(report.n_images),
            "classes": list(report.classes),
            "thresholds": {
                "imbalance_share": opt.imbalance_share,
                "min_cls_samples": opt.min_cls_samples,
                "min_det_instances": opt.min_det_instances,
                "dup_hamming": opt.dup_hamming,
                "dup_scan_cap": opt.dup_scan_cap,
                "size_outlier_mad": opt.size_outlier_mad,
            }}


def _dev_options_dict(opt) -> dict:
    return {"imbalance_share": opt.imbalance_share,
            "min_cls_samples": opt.min_cls_samples,
            "min_det_instances": opt.min_det_instances,
            "dup_hamming": opt.dup_hamming,
            "dup_scan_cap": opt.dup_scan_cap,
            "size_outlier_mad": opt.size_outlier_mad,
            "preflight_enabled": opt.preflight_enabled,
            "preflight_info_popup": opt.preflight_info_popup}


@command("training.dev_options_get",
         desc="开发者选项读取（数据体检/训练前预检的阈值与开关，"
              "训练平台齿轮入口）")
def dev_options_get(be, args):
    from ...training.dev_options import load_options

    return {"options": _dev_options_dict(load_options())}


@command("training.dev_options_save", required=("options",),
         desc="开发者选项保存（缺失字段回退默认值；platform_data/"
              "dev_options.json 单一来源，体检与预检共用）")
def dev_options_save(be, args):
    from ...training.dev_options import DevOptions, save_options

    raw = args.get("options")
    if not isinstance(raw, dict):
        raise BridgeError("bad_args", "options 须为字段字典")
    defaults = DevOptions()
    clean = {}
    for f in DevOptions.__dataclass_fields__:
        if f not in raw:
            continue
        v = raw[f]
        try:
            if isinstance(getattr(defaults, f), bool):
                clean[f] = bool(v)
            elif isinstance(getattr(defaults, f), int):
                clean[f] = int(float(v))
            elif isinstance(getattr(defaults, f), float):
                clean[f] = float(v)
        except (TypeError, ValueError):
            raise BridgeError("bad_args", f"字段 {f} 类型不合法") from None
    opt = DevOptions(**clean)
    save_options(opt)
    log.info("开发者选项已保存")
    return {"options": _dev_options_dict(opt)}


@command("augment.preview", required=("name",), optional=("ops", "probs"),
         desc="增强效果预览：随机抽一张数据集图，按算子启用概率掷硬币"
              "（与训练侧 maybe_apply_ops 同口径，resize 无条件应用），"
              "返回结果图与本次生效算子")
def augment_preview_cmd(be, args):
    import base64

    import cv2

    from ...engine.dataset.base import IMAGE_EXTS
    from ...engine.dataset.transforms import preview_apply_ops
    from ...engine.io_utils import imread_unicode

    try:
        p = load_project(str(args.get("name") or ""))
    except Exception as e:
        raise BridgeError("not_found", f"项目读取失败：{e}") from e
    ops_arg = args.get("ops")
    ops = dict(ops_arg) if isinstance(ops_arg, dict) else dict(p.augment_ops or {})
    probs_arg = args.get("probs")
    probs = dict(probs_arg) if isinstance(probs_arg, dict) else dict(
        getattr(p, "augment_probs", None) or {})
    root = Path(p.dataset_dir)
    paths = [q for q in root.rglob("*")
             if q.is_file() and q.suffix.lower() in IMAGE_EXTS
             and not q.name.startswith(".")]
    if not paths:
        raise BridgeError("not_found", "数据集中没有可预览的图片")
    path = random.choice(paths)
    img = imread_unicode(path)
    if img is None:
        raise BridgeError("internal", f"图片读取失败：{path.name}")
    src_h, src_w = img.shape[:2]
    out, applied = preview_apply_ops(img.copy(), ops, probs)
    out_h, out_w = out.shape[:2]
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise BridgeError("internal", "预览图编码失败")
    return {"data_url": "data:image/jpeg;base64,"
            + base64.b64encode(buf.tobytes()).decode("ascii"),
            "info": {"file": path.name, "src_w": int(src_w), "src_h": int(src_h),
                     "out_w": int(out_w), "out_h": int(out_h),
                     "applied": applied}}


@command("recommend.settings", required=("name",),
         desc="智能推荐配置（数据集事实 + 环境探测 → 参数键/值/理由清单；"
              "宁可不推荐也不能推荐错，由界面层应用）")
def recommend_settings_cmd(be, args):
    from ...training.preflight import (
        cuda_available,
        dataset_facts,
        recommend_settings,
        scan_project_dataset,
    )

    try:
        p = load_project(str(args.get("name") or ""))
    except Exception as e:
        raise BridgeError("not_found", f"项目读取失败：{e}") from e
    samples = []
    if Path(p.dataset_dir).is_dir():
        try:
            samples = scan_project_dataset(p)[0]
        except Exception:  # 扫描失败按空事实推荐（不阻断）
            log.debug("dataset scan failed for recommendation", exc_info=True)
            samples = []
    facts = dataset_facts(samples)
    # CUDA 判定不导入 torch：桥进程运行在无 torch 的壳层环境
    recs = recommend_settings(p, facts, cuda_available())
    return {"recommendations": [{"key": k, "value": v, "reason": r}
                                for k, v, r in recs]}


@command("training.models", required=("task",),
         desc="任务类型的内置模型清单（名称/显示描述/train_mode），训练表单模型下拉数据源")
def training_models(be, args):
    # 模型清单读零 torch 的目录模块：桥进程（纯壳 venv 无 torch）直接可用，
    # 不装载模型链
    from ...engine.models.catalog import list_models
    from ...training.preflight import DEFAULT_LR

    task = str(args.get("task") or "")
    try:
        models = list_models(task)
    except ValueError as e:
        raise BridgeError("bad_args", f"任务类型不合法：{e}") from e
    for m in models:
        if m["name"] in DEFAULT_LR:
            m["default_lr"] = DEFAULT_LR[m["name"]]
    return {"models": models}


@command("training.preflight", required=("name",),
         desc="训练前预检：参数合理性提示/警告（不阻止训练，与 Qt 同口径）")
def training_preflight(be, args):
    from ...training.preflight import (
        cuda_available,
        dataset_facts,
        param_findings,
        scan_project_dataset,
    )

    name = str(args.get("name") or "")
    try:
        project = load_project(name)
    except Exception as e:
        raise BridgeError("not_found", f"项目读取失败：{e}") from e
    try:
        facts = dataset_facts(scan_project_dataset(project)[0])
    except Exception:
        # 数据集扫描失败不阻止训练：交由训练侧给出更准确的错误
        log.warning("预检数据集扫描失败：%s", name, exc_info=True)
        facts = None
    # CUDA 可用性参与预检（设备指定 GPU 而无 GPU 时告警；AMP 在 CPU 下关闭提示）
    findings = param_findings(project, facts=facts,
                              cuda_available=cuda_available())
    return {"findings": [
        {
            "level": f.level, "code": f.code, "message": f.message,
            "field": f.field, "value": f.value, "apply_text": f.apply_text,
        }
        for f in findings
    ], "warning": any(f.is_warning for f in findings)}


@command("training.open_project_window", required=("name",), gui=True,
         desc="宿主另开独立项目窗（对齐 Qt ProjectWindow：每项目一窗可多开，"
              "列表窗保持；项目窗关闭时经 training.projects_changed 通知刷新）")
def training_open_project_window(be, args):
    raise BridgeError("unsupported", "当前宿主不支持独立项目窗")


@command("project.create", required=("name", "dataset_dir", "task"),
         optional=("model_dir", "model_name"),
         desc="创建训练项目（数据集目录必须存在；项目名不可重复；模型名给定"
              "时按推荐学习率带入并落盘）")
def project_create(be, args):
    try:
        p = create_project(str(args.get("name") or ""),
                           str(args.get("dataset_dir") or ""),
                           str(args.get("model_dir") or ""),
                           str(args.get("task") or ""))
    except ValueError as e:
        raise BridgeError("bad_args", str(e)) from e
    except Exception as e:
        raise BridgeError("internal", f"项目创建失败：{e}") from e
    model_name = str(args.get("model_name") or "").strip()
    if model_name:
        from ...training.preflight import DEFAULT_LR

        p.model_name = model_name
        p.learning_rate = DEFAULT_LR.get(model_name, 0.001)
        try:
            p.save()
        except Exception as e:
            raise BridgeError("internal", f"项目保存失败：{e}") from e
    return {"project": _project_dict(p)}


def _coerce_param(key: str, value, default):
    """表单值按 Project 字段缺省类型归一（bool/int/float/dict/str）。"""
    if isinstance(default, bool):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if isinstance(default, int) and not isinstance(default, bool):
        return int(float(value))
    if isinstance(default, float):
        return float(value)
    if isinstance(default, dict):
        return dict(value or {})
    if default is MISSING:   # 必填字符串字段（dataset_dir/model_dir）
        return str(value or "")
    return str(value or "")


@command("project.save", required=("name",), optional=("params",),
         desc="保存训练项目参数（白名单字段按 Project 字段类型归一；"
              "Web 训练表单与 Qt 表单共用 project.json 单一参数源）")
def project_save(be, args):
    from ...training.project import Project

    name = str(args.get("name") or "")
    params = args.get("params")
    if not isinstance(params, dict):
        raise BridgeError("bad_args", "params 须为字段字典")
    try:
        p = load_project(name)
    except ValueError as e:
        raise BridgeError("bad_args", str(e)) from e
    except Exception as e:
        raise BridgeError("not_found", f"项目读取失败：{e}") from e
    fields_ = Project.__dataclass_fields__
    applied = []
    for key, value in params.items():
        f = fields_.get(str(key))
        if f is None or key in ("name", "task", "created_at"):
            continue   # 白名单外/不可改字段忽略（task 变更会整体失效配置）
        default = f.default if f.default is not MISSING else (
            {} if f.default_factory is not MISSING else MISSING)
        setattr(p, str(key), _coerce_param(str(key), value, default))
        applied.append(str(key))
    try:
        p.save()
    except Exception as e:
        raise BridgeError("internal", f"项目保存失败：{e}") from e
    return {"project": _project_dict(p), "applied": applied}
