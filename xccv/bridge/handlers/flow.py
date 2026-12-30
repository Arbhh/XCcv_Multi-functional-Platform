"""流程图/算子工作台命令族：节点库、试跑、流程页六动作、新链批量。

纯逻辑在 xccv/modeltools/flow_web.py（零 Qt）；本文件只做参数校验、
会话互斥与事件下发。旧版模型链流程显式 unsupported（不静默降级——
运行统一走新引擎，旧链请在新画布中重建）。
"""

import logging
import threading
import time
from pathlib import Path

from ...modeltools import flow_web
from ..catalog import command
from ..errors import BridgeError

log = logging.getLogger(__name__)

_OLD_CHAIN_MSG = "旧版模型链流程暂不支持运行（请在新画布中用新算子重建流程）"
_flow_start_lock = threading.Lock()


def _session_locked(be):
    """取后端级会话并持互斥锁（FlowSession 非线程安全）。

    返回 (session, lock)；调用方 with lock 包住 run/preview 全程。
    """
    return flow_web.session_for(be), flow_web.SESSION_LOCK


@command("flow.node_library", desc="算子节点库 + 端口类型表（工作台左栏/表单渲染）")
def flow_node_library(be, args):
    return flow_web.node_library()


@command("flow.op_run", required=("op", "image"), optional=("params",),
         desc="单算子试跑：image_loader + 算子临时图 → {summary, preview, snapshot}")
def flow_op_run(be, args):
    params = args.get("params") if isinstance(args.get("params"), dict) else {}
    try:
        graph = flow_web.single_op_graph(str(args.get("op") or ""),
                                         str(args.get("image") or ""), params)
    except ValueError as e:
        raise BridgeError("bad_args", str(e)) from e
    session, lock = _session_locked(be)
    with lock:
        try:
            return flow_web.run_graph(
                session, graph, focus=2, label=f"工作台单算子:{args.get('op')}")
        except Exception as e:
            raise BridgeError("internal", f"试跑失败：{e}") from e


@command("flow.chain_run", required=("steps", "image"),
         desc="组合链试跑：按端口类型自动串链 → {summary, preview, snapshot}")
def flow_chain_run(be, args):
    steps = args.get("steps")
    if not isinstance(steps, list) or not steps:
        raise BridgeError("bad_args", "steps 须为非空算子列表")
    graph, error = flow_web.chain_graph(steps, str(args.get("image") or ""))
    if error:
        raise BridgeError("bad_args", error)
    focus = max(int(n["id"]) for n in graph["nodes"])   # 末节点预览
    session, lock = _session_locked(be)
    with lock:
        try:
            return flow_web.run_graph(session, graph, focus=focus,
                                      label="工作台组合链")
        except Exception as e:
            raise BridgeError("internal", f"组合链运行失败：{e}") from e


@command("flow.preview", required=("node_id",),
         desc="单节点运行预览 + 快照（组合链点选链行回看该步结果）")
def flow_preview(be, args):
    try:
        nid = int(args.get("node_id"))
    except (TypeError, ValueError) as e:
        raise BridgeError("bad_args", f"node_id 不合法：{args.get('node_id')}") from e
    session, lock = _session_locked(be)
    with lock:
        preview = flow_web.preview_data_url(session, nid)
        snapshot = session.snapshot_payload(nid)
    return {**preview, "snapshot": snapshot}


@command("flow.list_flows", required=("dir",),
         desc="模型目录一层内的流程文件 [{name, path, is_xvap}]")
def flow_list_flows(be, args):
    d = Path(str(args.get("dir") or ""))
    if not d.is_dir():
        raise BridgeError("not_found", f"目录不存在：{d}")
    return {"flows": flow_web.list_flows(d)}


@command("flow.list_images", required=("dir",), optional=("search",),
         desc="数据路径下图片相对路径（递归+搜索过滤，上限 8000 条）")
def flow_list_images(be, args):
    d = Path(str(args.get("dir") or ""))
    if not d.is_dir():
        raise BridgeError("not_found", f"目录不存在：{d}")
    return flow_web.list_images_dir(d, str(args.get("search") or ""))


@command("flow.image_data", required=("path",),
         desc="本地图片 → data URL（长边 1600 降采样，流程页预览）")
def flow_image_data(be, args):
    path = Path(str(args.get("path") or ""))
    if not path.is_file():
        raise BridgeError("not_found", f"图片不存在：{path}")
    try:
        return {"data_url": flow_web.image_data_url(path)}
    except (OSError, ValueError) as e:
        raise BridgeError("not_found", f"无法读取图片：{e}") from e


@command("flow.run", required=("flow_path",), optional=("image",),
         desc="运行流程（新链）：image 提供则覆盖读图节点；缺省直接用流程自带"
              "读图路径（对齐画布编辑器）→ {summary, preview, verdict}")
def flow_run(be, args):
    try:
        flow_path, flow = flow_web.load_flow_any(str(args.get("flow_path") or ""))
    except (OSError, ValueError) as e:
        raise BridgeError("not_found", f"流程读取失败：{e}") from e
    if not flow_web.is_xcv_flow(flow):
        raise BridgeError("unsupported", _OLD_CHAIN_MSG)
    image_raw = str(args.get("image") or "")
    if image_raw:
        image = Path(image_raw)
        if not image.is_file():
            raise BridgeError("not_found", f"图片不存在：{image}")
        try:
            run_flow = flow_web.override_loader(flow, image)
        except flow_web.FlowFormatError as e:
            raise BridgeError("bad_args", str(e)) from e
    else:
        # 未选图：校验流程自带 image_loader 节点的 path 可用（画布编辑器
        # 不覆盖直接跑的口径）；缺失时提示前端先选图
        loader = flow_web.loader_path(flow)
        if not loader or not Path(loader).is_file():
            raise BridgeError("bad_args", "流程未设置读入图片路径，请先选择图片")
        image = Path(loader)
        run_flow = flow
    session, lock = _session_locked(be)
    with lock:
        try:
            return flow_web.run_graph(
                session, run_flow, focus=None, label="流程图平台",
                flow_dir=flow_path.parent, source_name=image.name,
                flow_name=flow_path.name, flow_preview=True,
                use_cache=False)
        except Exception as e:
            raise BridgeError("internal", f"运行失败：{e}") from e


# ---- 新链批量（在途句柄登记 + 防重复 + 事件 flow.batch_progress/done/failed）----

class _FlowBatchJob:
    """一次流程批量执行的在途句柄：停止标志 + 进度快照。"""

    def __init__(self, be, flow_path: Path, total: int, out_dir: Path):
        self.be = be
        self.flow_path = flow_path
        self.total = int(total)
        self.out_dir = str(out_dir)
        self.stop_flag = threading.Event()
        self.done = 0
        self.name = ""
        self.error = ""
        self.finished = threading.Event()

    def on_progress(self, done: int, total: int, name: str) -> None:
        self.done = int(done)
        self.name = str(name)
        self.be.publish("flow.batch_progress",
                        {"done": self.done, "total": total, "name": self.name})


def _batch_alive(be) -> bool:
    job = getattr(be, "_flow_batch_job", None)
    return job is not None and not job.finished.is_set()


@command("flow.batch", required=("flow_path", "folder"),
         optional=("save_json", "save_images", "jpg_quality"),
         desc="流程批量：数据路径逐图跑新引擎，三件套导出（事件 flow.batch_progress/"
              "done/failed；旧链流程 unsupported）")
def flow_batch(be, args):
    with _flow_start_lock:
        if _batch_alive(be):
            raise BridgeError("busy", "批量运行正在进行中")
        try:
            flow_path, flow = flow_web.load_flow_any(str(args.get("flow_path") or ""))
        except (OSError, ValueError) as e:
            raise BridgeError("not_found", f"流程读取失败：{e}") from e
        if not flow_web.is_xcv_flow(flow):
            raise BridgeError("unsupported", _OLD_CHAIN_MSG)
        folder = Path(str(args.get("folder") or ""))
        if not folder.is_dir():
            raise BridgeError("not_found", f"数据路径不存在：{folder}")
        images = flow_web.list_images_dir(folder)["files"]
        if not images:
            raise BridgeError("bad_args", "数据路径下没有图片")
        save_json = bool(args.get("save_json", True))
        save_images = bool(args.get("save_images", True))
        if not save_json and not save_images:
            raise BridgeError("bad_args", "「导出 JSON」与「保存渲染图片」至少勾选一项")
        jpg_quality = int(args.get("jpg_quality") or 95)
        out_dir = flow_path.parent / f"批量结果_{time.strftime('%Y%m%d_%H%M%S')}"
        job = _FlowBatchJob(be, flow_path, len(images), out_dir)
        be._flow_batch_job = job

    def work():
        try:
            result = flow_web.batch_execute(
                flow, images, folder, out_dir, flow_name=flow_path.name,
                save_json=save_json, save_images=save_images,
                jpg_quality=jpg_quality,
                progress=job.on_progress, stop=job.stop_flag)
            job.finished.set()
            if getattr(be, "_flow_batch_job", None) is job:
                be._flow_batch_job = None
            summary = {"total": len(images), "stopped": result["stopped"],
                       "failed": sum(1 for r in result["results"] if r.get("error"))}
            be.publish("flow.batch_done",
                       {"out_dir": result["out_dir"], "summary": summary})
        except Exception as e:
            job.finished.set()
            if getattr(be, "_flow_batch_job", None) is job:
                be._flow_batch_job = None
            log.exception("流程批量失败")
            job.error = f"{type(e).__name__}: {e}"
            be.publish("flow.batch_failed", {"message": job.error})

    threading.Thread(target=work, name="flow-batch", daemon=True).start()
    return {"started": True, "total": job.total, "out_dir": job.out_dir}


@command("flow.batch_stop", desc="停止进行中的流程批量（当前图跑完即停）")
def flow_batch_stop(be, args):
    job = getattr(be, "_flow_batch_job", None)
    if job is None or job.finished.is_set():
        return {"stopped": False}
    job.stop_flag.set()
    return {"stopped": True}


@command("flow.batch_state", desc="流程批量状态快照（切页恢复进度条用）")
def flow_batch_state(be, args):
    job = getattr(be, "_flow_batch_job", None)
    if job is None or job.finished.is_set():
        return {"running": False, "done": 0, "total": 0, "name": "",
                "out_dir": "", "error": ""}
    return {"running": True, "done": job.done, "total": job.total,
            "name": job.name, "out_dir": job.out_dir, "error": job.error}


# ---- 打包 / 解包 / 新建 ----

@command("flow.pack", required=("flow_path",),
         desc="打包流程为 .xvap（同目录同名；先校验不产出坏包；纯传统算子可零模型）")
def flow_pack(be, args):
    try:
        flow_path, flow = flow_web.load_flow_any(str(args.get("flow_path") or ""))
    except (OSError, ValueError) as e:
        raise BridgeError("not_found", f"流程读取失败：{e}") from e
    try:
        return flow_web.pack_flow(flow_path, flow)
    except flow_web.FlowFormatError as e:
        raise BridgeError("bad_args", str(e)) from e


@command("flow.unpack", required=("path",),
         desc="解包 .xvap 到同级（流程图写为 <同名>.json，模型释放到 流程模型/）")
def flow_unpack(be, args):
    p = Path(str(args.get("path") or ""))
    if not p.is_file():
        raise BridgeError("not_found", f"流程包不存在：{p}")
    if p.suffix.lower() != ".xvap":
        raise BridgeError("bad_args", "请选择 .xvap 流程包")
    try:
        flow_json, _flow, notices = flow_web.materialize_xvap_with_notices(p)
    except (OSError, ValueError) as e:
        raise BridgeError("internal", f"解包失败：{e}") from e
    return {"flow_path": str(flow_json),
            "flow_dir": str(p.parent / "流程模型" / p.stem),
            "notices": notices}


@command("flow.new_flow", required=("dir",),
         desc="新建最小空图流程 JSON（dir/flow_<时间戳>.json）→ {path}")
def flow_new_flow(be, args):
    try:
        path = flow_web.new_flow_json(str(args.get("dir") or ""))
    except (OSError, NotADirectoryError) as e:
        raise BridgeError("not_found", str(e)) from e
    return {"path": str(path)}


@command("flow.open_canvas", required=("flow_path",), gui=True,
         desc="打开流程画布窗（宿主实现）")
def flow_open_canvas(be, args):
    raise BridgeError("unsupported", "当前宿主不支持流程画布窗")


@command("flow.canvas", required=("action",),
         desc="流程画布页动作（{action, …}）；结果与通知经 flow.canvas_event 事件下发")
def flow_canvas(be, args):
    from ...modeltools.canvas_bridge import canvas_dispatch

    try:
        return canvas_dispatch(be, args)
    except ValueError as e:
        raise BridgeError("bad_args", str(e)) from e


# ---- 自定义算子（工作台编辑/导入/热重载；纯逻辑复用 custom_ops）----

@command("flow.custom_list", desc="自定义算子 id 列表（platform_data/operators）")
def flow_custom_list(be, args):
    return {"ops": flow_web.custom_ops_list()}


@command("flow.custom_template", optional=("kind",),
         desc="新建自定义算子模板（kind=script|composite → {definition}）")
def flow_custom_template(be, args):
    return {"definition": flow_web.custom_ops_template(str(args.get("kind") or "script"))}


@command("flow.custom_load", required=("op_id",),
         desc="读取自定义算子定义（→ {definition}）")
def flow_custom_load(be, args):
    try:
        return {"definition": flow_web.custom_ops_load(str(args.get("op_id") or ""))}
    except (OSError, ValueError) as e:
        raise BridgeError("not_found", f"算子读取失败：{e}") from e


@command("flow.custom_save", required=("definition",),
         desc="校验并保存自定义算子 op.json + 热重载（→ {id}）")
def flow_custom_save(be, args):
    definition = args.get("definition")
    if not isinstance(definition, dict):
        raise BridgeError("bad_args", "definition 须为算子定义对象")
    try:
        return {"id": flow_web.custom_ops_save(definition)}
    except (OSError, ValueError) as e:
        raise BridgeError("bad_args", f"算子保存失败：{e}") from e


@command("flow.custom_import", required=("path",),
         desc="导入 .xcvop 自定义算子包 + 热重载（→ {id}）")
def flow_custom_import(be, args):
    path = Path(str(args.get("path") or ""))
    if not path.is_file() or path.suffix.lower() != ".xcvop":
        raise BridgeError("bad_args", "请选择 .xcvop 自定义算子包")
    try:
        return {"id": flow_web.custom_ops_import(str(path))}
    except (OSError, ValueError) as e:
        raise BridgeError("bad_args", f"算子导入失败：{e}") from e


@command("flow.custom_reload", desc="热重载自定义算子目录（→ {count, loaded, errors}）")
def flow_custom_reload(be, args):
    result = flow_web.custom_ops_reload()
    # 旧画布会话持有重载前的节点类引用（重跑返回旧输出——旧缺陷）：丢弃
    # 共享会话，下次运行按新类重建执行器与缓存
    try:
        be._flow_web_session = None
    except Exception:
        log.debug("会话槽置空失败（下次运行仍旧类）", exc_info=True)
    if result["errors"]:
        result["message"] = "；".join(result["errors"])
    return result
