"""流程图/算子工作台的纯逻辑层（零 Qt、零 torch 直依赖）。

图构建、运行预览、流程读写、批量执行与打包决策都在这里收敛为纯函数，
两个界面共用同一份口径：桥命令（xccv/bridge/handlers/flow.py → Web 工作台
与流程页）与 Qt 算子工作台（xccv/workbench.py，Qt 回退壳）都只做界面，
不各留一套实现。

- node_library() / single_op_graph() / chain_graph()：图构建；
- preview_data_url() / build_preview()：节点运行预览（输出 {data_url, note}）；
- run_graph()：FlowSession.run + 预览 + 快照的聚合结果；
- override_loader()：把流程的读图节点指向指定图片（运行与批量共用）；
- batch_execute()：新链批量执行器（三件套导出：检出结果 JSON + 可视化图
  + 批量摘要）；
- pack_flow()：.xvap 打包决策（先校验不产出坏包）；
- list_flows / list_images_dir / image_data_url / load_flow_any：流程页
  外围数据读取。

文案钩子：返回中文说明的函数接受可选的 tr(text) -> text——Qt 宿主传入
界面替换层翻译函数，Web 侧不传（说明文字由页面侧处理）。

会话管理：session_for() 把 FlowSession 惰性挂在桥后端上（对齐 handlers
的 _state(be) 模式），同后端复用一份画布会话（AI 算子自动路由引擎子进程，
传统算子进程内 cv2 执行）。
"""

import json
import logging
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
_PREVIEW_MAX_SIDE = 4096    # 运行预览长边上限（对齐 Qt 工作台预览降采样口径）
_IMAGE_DATA_MAX_SIDE = 1600  # flow.image_data 长边降采样（预览口径）
_IMAGES_CAP = 8000          # flow.list_images 返回条数上限（超出置 truncated）

# 会话互斥：FlowSession 非线程安全，桥工作线程池里的命令共用一份会话
SESSION_LOCK = threading.Lock()


class FlowFormatError(ValueError):
    """流程图结构不满足运行/批量/打包要求（如缺少读入图片节点）。"""


def _text(tr=None):
    """文案钩子：tr 给定时经其翻译，否则原样返回中文。"""
    return tr or (lambda s: s)


def _is_loader(node_type: str) -> bool:
    """节点是否为读入图片（按类型末段匹配，兼容 "xccv2/image_loader" 与
    "image_loader" 两种存盘形态）。"""
    return str(node_type).rsplit("/", 1)[-1] == "image_loader"


def node_library() -> dict:
    """节点库 + 端口类型表（flow_session 唯一事实源，去掉推送事件键）。"""
    from .flow_session import node_library_payload

    payload = node_library_payload()
    return {"port_types": payload["port_types"], "nodes": payload["nodes"]}


def _library_index() -> dict:
    """算子名 → 节点定义（图构建/链构建共用）。"""
    return {n["name"]: n for n in node_library()["nodes"]}


def single_op_graph(op: str, image_path: str, params: dict | None = None) -> dict:
    """单算子临时图：图像头 + 算子串接（工作台单算子试跑的唯一建图口径）。

    槽位 = 该算子第一个必需 image 输入；没有必需图像输入的算子抛
    ValueError（由桥命令转 bad_args）。
    """
    info = _library_index().get(str(op or ""))
    if info is None:
        raise ValueError(f"「{op}」不是已注册算子")
    slot = next((i for i, p in enumerate(info["inputs"])
                 if p["type"] == "image" and p["required"]), None)
    if slot is None:
        raise ValueError(
            f"「{info['name']}」没有必需的图像输入，请在组合测试中搭建链路")
    return {"nodes": [
        {"id": 1, "type": "xccv2/image_loader",
         "properties": {"path": str(image_path), "is_grayscale": False}},
        {"id": 2, "type": "xccv2/" + info["name"],
         "properties": dict(params or {})}],
        "links": [[1, 1, 0, 2, slot]]}


def chain_graph(steps: list, image_path: str,
                tr=None) -> tuple[dict | None, str | None]:
    """组合链图构建（端口类型化串接，工作台组合测试的唯一建图口径）。

    steps 为 [{op, params?}]：params 缺省的步骤取 schema 默认值。

    - 下游每个输入端口：上一步有同类型输出 → 连上一步；同类输出按
      **消耗配对**（result/result2 各连一个不同输出，避免两路接同一处）；
    - 仍未连上的**图像**输入（必需或可选）→ 连图像头（原图）；
    - 必需输入两者都连不上 → 报错（不生成跑不过的图）；下游与上一步
      一条线都没连上也报错（否则链断开）。

    返回 (graph, None) 或 (None, 报错文案)。
    """
    T = _text(tr)
    lib = _library_index()
    nodes = [{"id": 1, "type": "xccv2/image_loader",
              "properties": {"path": str(image_path), "is_grayscale": False}}]
    links: list = []
    prev_type = "xccv2/image_loader"
    prev_id = 1
    nid = 2
    for step in steps or []:
        info = lib.get(str((step or {}).get("op") or ""))
        if info is None:
            return None, f"「{(step or {}).get('op')}」{T('不是已注册算子')}"
        if not info["inputs"]:
            return None, f"「{info['name']}」{T('没有输入端口，无法串链')}"
        # 上一步的注册名（画布类型串 xccv2/<名> → 注册表键）
        prev_name = prev_type.removeprefix("xccv2/")
        prev_info = lib.get(prev_name) or {"name": prev_name, "outputs": []}
        free_outputs: dict = {}    # 类型 -> 尚未被本节点消耗的输出槽列表
        linked_prev = False
        for slot, port in enumerate(info["inputs"]):
            pt = port["type"]
            pool = free_outputs.setdefault(
                pt, [i for i, p in enumerate(prev_info["outputs"]) if p["type"] == pt])
            if pool:
                out_slot = pool.pop(0)
                links.append([len(links) + 1, prev_id, out_slot, nid, slot])
                linked_prev = True
            elif port["type"] == "image" and prev_id != 1:
                links.append([len(links) + 1, 1, 0, nid, slot])   # 原图
            elif port["required"]:
                return None, (f"「{prev_info['name']}」{T('没有')} {port['type']}"
                              f" {T('类型输出，无法连接')}「{info['name']}」")
        if not linked_prev:
            return None, (f"「{prev_info['name']}」{T('的输出无法连接')}「{info['name']}」"
                          f"（{T('端口类型不匹配')}）")
        params = {k: s["default"] for k, s in info["params"].items()}
        params.update(step.get("params") or {})
        nodes.append({"id": nid, "type": "xccv2/" + info["name"],
                      "properties": dict(params)})
        prev_type, prev_id = "xccv2/" + info["name"], nid
        nid += 1
    # 新建图按当前端口布局生成：带 schema 标记，载入侧跳过旧布局迁移
    return {"schema": 3, "nodes": nodes, "links": links}, None


# ---- 运行预览（workbench.build_preview/_list_preview 的 Web 移植）----

def _to_bgr_u8(mat):
    """预览显示用：ImageData 矩阵 → 连续 BGR uint8（契约外位深/通道的防御）。"""
    import cv2
    import numpy as np

    m = np.asarray(mat)
    if m.dtype == bool:
        m = m.astype(np.uint8) * 255
    elif m.dtype != np.uint8:
        m = cv2.normalize(m.astype(np.float32), None, 0, 255,
                          cv2.NORM_MINMAX).astype(np.uint8)
    if m.ndim == 3 and m.shape[2] == 1:
        m = m[:, :, 0]
    if m.ndim == 2:
        m = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    elif m.ndim == 3 and m.shape[2] == 4:
        m = cv2.cvtColor(m, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(m)


def _first_image(outputs: dict):
    """输出字典中第一个非空图像：(端口名, ndarray) 或 (None, None)。"""
    from ..engine.flow.ir import ImageData

    for name, v in outputs.items():
        if isinstance(v, ImageData) and v.mat is not None and v.mat.size:
            return name, v.mat
    return None, None


def build_preview(executor, node_id: int, tr=None):
    """节点运行预览（纯逻辑）→ (BGR uint8 ndarray | None, 说明)。

    - 节点有图像输出 → 首个图像输出（有几何/检出输出时优先叠加）；
    - 无图像输出（定位/测量/过滤/逻辑类）→ 结果叠加到其输入图上（工作台
      图恒为线性链，向上游逐节点找最近图像输出为底图）；
    - 列表端口 → 图像列表拼图 / 逐图结果叠加拼图。

    说明文案里的「右下角日志」指工作台右栏下方的运行日志区。
    """
    from ..engine.flow.ir import Geometry
    from ..engine.flow.snapshot import downscale, overlay_result

    T = _text(tr)
    if executor is None:
        return None, T("尚未运行")
    results = executor.results
    res = results.get(int(node_id))
    if res is None or getattr(res, "skipped", False):
        return None, T("该节点未执行（上游失败被跳过，原因见右下角日志）")
    if not res.ok:
        return None, T("运行失败（原因见右下角日志）")
    name, mat = _first_image(res.outputs)
    if mat is not None:
        # 图像直通节点（检出/定位类）结果仍有价值：有几何/检出输出时优先
        # 展示「输出+结果叠加」
        drawable = any(
            isinstance(v, Geometry)
            or getattr(v, "boxes", None) is not None
            for v in res.outputs.values())
        if drawable:
            try:
                vis = overlay_result(_to_bgr_u8(mat), res.outputs)
                n_boxes = sum(len(v.boxes) for v in res.outputs.values()
                              if getattr(v, "boxes", None) is not None)
                h, w = mat.shape[:2]
                note = (f"{T('输出+结果叠加')}（{n_boxes} {T('个目标')}）"
                        if n_boxes else T("输出+结果叠加")) + f" {w}×{h}"
                return _as_u8(downscale(vis, _PREVIEW_MAX_SIDE)), note
            except Exception:  # noqa: BLE001  预览叠加失败回退纯输出
                log.debug("预览叠加渲染失败（回退纯输出预览）")
        h, w = mat.shape[:2]
        return (_as_u8(downscale(_to_bgr_u8(mat), _PREVIEW_MAX_SIDE)),
                f"{T('输出图像')}「{name}」 {w}×{h}")
    list_preview = _list_preview(results, int(node_id), res, tr)
    if list_preview is not None:
        return list_preview
    base = None
    for nid in range(int(node_id) - 1, 0, -1):
        r = results.get(nid)
        if r is not None and r.ok:
            _n, base = _first_image(r.outputs)
            if base is not None:
                break
    if base is None:
        return None, T("无图像可预览（结果见右下角日志）")
    n_boxes = 0
    drawable = False
    for v in res.outputs.values():
        if isinstance(v, Geometry):
            drawable = True
        else:
            boxes = getattr(v, "boxes", None)
            if boxes is not None:
                drawable = True
                n_boxes += len(boxes)
    vis = overlay_result(_to_bgr_u8(base), res.outputs)
    h, w = base.shape[:2]
    if not drawable:
        note = f"{T('输入图（结果为数值，见右下角日志）')} {w}×{h}"
    elif n_boxes:
        note = f"{T('输入+结果叠加')}（{n_boxes} {T('个目标')}） {w}×{h}"
    else:
        note = f"{T('输入+结果叠加')} {w}×{h}"
    return _as_u8(downscale(vis, _PREVIEW_MAX_SIDE)), note


def _list_preview(results: dict, node_id: int, res, tr=None):
    """列表端口预览：图像列表 → 拼图；结果列表 → 叠加到上游对应裁图后拼图。

    返回 (ndarray, 说明) 或 None（非列表输出，交回常规路径）。
    """
    from ..engine.flow.ir import ImageList, ResultList
    from ..engine.flow.snapshot import mosaic, overlay_result

    T = _text(tr)
    for name, v in res.outputs.items():
        if isinstance(v, ImageList):
            vis = mosaic([_to_bgr_u8(it.mat) for it in v.items if it.mat.size])
            return (_as_u8(vis),
                    (f"{T('图像列表')}「{name}」{len(v)} {T('张')}"
                     f"（{T('拼图预览，最多显示 16 张')}）"))
    rl = next((v for v in res.outputs.values() if isinstance(v, ResultList)), None)
    if rl is None:
        return None
    src = None
    for nid in range(node_id - 1, 0, -1):
        r = results.get(nid)
        if r is not None and r.ok:
            src = next((v for v in r.outputs.values() if isinstance(v, ImageList)), None)
            if src is not None:
                break
    kinds = sorted({it.kind for it in rl.items})
    summary = (f"{T('逐图结果')} {len(rl)} {T('条')}"
               f"（{'/'.join(kinds) or T('空')}）")
    if src is None or not len(src):
        return None, f"{summary}（{T('无对应图像列表可预览')}）"
    by_index = {it.meta.get("index", i): it for i, it in enumerate(rl.items)}
    vis = mosaic([overlay_result(_to_bgr_u8(img.mat), {"r": by_index[k].value})
                  if k in by_index else _to_bgr_u8(img.mat)
                  for k, img in enumerate(src.items)])
    return _as_u8(vis), f"{summary}，{T('逐张叠加拼图')}"


def _as_u8(img):
    """overlay/mosaic 产物统一转连续 uint8（编码侧防御）。"""
    import numpy as np

    return np.ascontiguousarray(img)


def preview_data_url(session, node_id: int) -> dict:
    """节点预览 → {data_url, note}（图像编码 JPEG；无图时 data_url=None）。"""
    import base64

    import cv2

    try:
        img, note = build_preview(session.executor, node_id)
    except Exception as e:   # 预览失败不影响运行结果
        log.warning("预览生成失败：%s", e, exc_info=True)
        return {"data_url": None, "note": f"预览生成失败：{e}"}
    if img is None:
        return {"data_url": None, "note": note}
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return {"data_url": None, "note": f"{note}（编码失败）"}
    data_url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    return {"data_url": data_url, "note": note}


def build_flow_preview(executor, image=None):
    """流程页整体可视化：收集全部成功节点的结果叠加到底图。

    对齐 Qt flow_platform._on_run_finished 的历史坑修复：末节点可能是
    「保存结果」（仅 saved 布尔），检出框/几何/测量常在中游节点上——
    只看末节点会让可视化「消失」。底图取拓扑序最后的图像输出，否则原图。

    返回 (BGR ndarray | None, 说明)；调用方负责编码 data URL。
    """
    from ..engine.flow.ir import ImageData
    from ..engine.flow.snapshot import downscale, overlay_result

    results = getattr(executor, "results", {}) or {}
    ok_ids = [nid for nid, r in results.items() if getattr(r, "ok", False)]
    base = _to_bgr_u8(image) if image is not None and getattr(image, "size", 0) else None
    all_outs: dict = {}
    for nid in sorted(ok_ids):
        for v in (results[nid].outputs or {}).values():
            if isinstance(v, ImageData) and v.mat is not None and v.mat.size:
                base = _to_bgr_u8(v.mat)   # 拓扑序最后的图像输出为底图
            else:
                all_outs.setdefault(id(v), v)
    if base is None:
        return None, "无图像可预览（结果见运行日志）"
    n_boxes = sum(len(v.boxes) for v in all_outs.values()
                  if getattr(v, "boxes", None) is not None)
    try:
        vis = overlay_result(base, list(all_outs.values())) if all_outs else base
    except Exception:  # 与 Qt 同款回退底图
        log.debug("流程结果可视化叠加失败（回退底图）", exc_info=True)
        vis = base
    h, w = vis.shape[:2]
    note = (f"结果叠加（{n_boxes} 个目标）" if n_boxes else "结果可视化")
    return _as_u8(downscale(vis, _PREVIEW_MAX_SIDE)), f"{note} {w}×{h}"


def flow_preview_data_url(session, image=None) -> dict:
    """流程整体可视化 → {data_url, note}（无结果时 data_url=None）。"""
    import base64

    import cv2

    try:
        img, note = build_flow_preview(session.executor, image)
    except Exception as e:  # 预览失败不影响运行
        log.warning("流程可视化生成失败：%s", e, exc_info=True)
        return {"data_url": None, "note": f"可视化生成失败：{e}"}
    if img is None:
        return {"data_url": None, "note": note}
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return {"data_url": None, "note": f"{note}（编码失败）"}
    return {"data_url": "data:image/jpeg;base64," +
            base64.b64encode(buf.tobytes()).decode("ascii"), "note": note}


def run_graph(session, graph: dict, focus: int | None = None, label: str = "",
              flow_dir=None, source_name: str = "", flow_name: str = "",
              flow_preview: bool = False, use_cache: bool = True) -> dict:
    """运行图 + 聚合结果：{summary, preview, snapshot, verdict}。

    focus 给定时只预览/快照该节点（工作台单算子/组合链）；None 时：
    - flow_preview=True（流程图平台）：取全部成功节点结果叠加底图，
      修复「末节点为保存结果导致可视化消失」的历史坑；
    - 否则取末次快照节点（无则无预览）。
    调用方须持 SESSION_LOCK（FlowSession 非线程安全）。
    """
    summary = session.run(graph, to_node=focus, label=label, flow_dir=flow_dir,
                          source_name=source_name, flow_name=flow_name,
                          use_cache=use_cache)
    nid = focus if focus is not None else (
        max(summary["snapshot_ids"]) if summary["snapshot_ids"] else None)
    if flow_preview and focus is None:
        preview = flow_preview_data_url(session)
    elif nid is not None:
        preview = preview_data_url(session, nid)
    else:
        preview = {"data_url": None, "note": "无预览"}
    snapshot = session.snapshot_payload(nid) if nid is not None else {}
    return {"summary": summary, "preview": preview, "snapshot": snapshot,
            "verdict": summary.get("verdict")}


# ---- 自定义算子（画布侧 Qt OperatorEditorDialog 的 Web 纯逻辑口径）----

def custom_ops_list() -> list:
    from ..engine.flow import custom_ops as co

    return co.list_custom_ops()


def custom_ops_template(kind: str = "script") -> dict:
    from ..engine.flow import custom_ops as co

    return co.new_op_template(kind if kind in ("script", "composite") else "script")


def custom_ops_load(op_id: str) -> dict:
    from ..engine.flow import custom_ops as co

    return co.read_op(str(op_id or ""))


def custom_ops_save(definition: dict) -> str:
    from ..engine.flow import custom_ops as co

    path = co.save_op(definition)
    return path.name[:-len(".op.json")]   # <id>.op.json → id（stem 会留 ".op"）


def custom_ops_import(path: str) -> str:
    from ..engine.flow import custom_ops as co

    return co.import_xcvop(str(path or ""), overwrite=True)


def custom_ops_reload() -> dict:
    from ..engine.flow import custom_ops as co

    loaded, errors = co.load_custom_ops()
    return {"count": len(loaded), "loaded": loaded, "errors": errors}


def session_for(be):
    """后端级画布会话（懒建；对齐 handlers 的 _state(be) 模式）。"""
    from .flow_session import FlowSession

    session = getattr(be, "_flow_web_session", None)
    if session is None:
        session = FlowSession()
        be._flow_web_session = session
    return session


def _state(be) -> dict:
    """后端级状态字典（批量在途句柄等；无则建）。"""
    state = getattr(be, "_flow_web_state", None)
    if state is None:
        state = {}
        be._flow_web_state = state
    return state


# ---- 流程页数据读取 ----

def is_xcv_flow(flow: dict) -> bool:
    """是否新算子流程（含任意 xccv2/ 节点即走新引擎）。"""
    return any(str(n.get("type", "")).startswith("xccv2/")
               for n in (flow or {}).get("nodes", []))


def loader_path(flow: dict) -> str:
    """第一个读入图片节点的 properties.path（无/空返回空串）。

    流程页 flow.run 未传图时校验用。
    """
    for n in (flow or {}).get("nodes", []):
        if _is_loader(n.get("type", "")):
            return str((n.get("properties") or {}).get("path") or "")
    return ""


def override_loader(flow: dict, image) -> dict:
    """深拷贝流程并把读入图片节点的路径覆盖为指定图片（运行与批量共用）。

    不改动传入的流程；流程没有读入图片节点时抛 FlowFormatError。
    """
    run_flow = json.loads(json.dumps(flow))
    has_loader = False
    for n in run_flow.get("nodes", []):
        if _is_loader(n.get("type", "")):
            n.setdefault("properties", {})["path"] = str(image)
            has_loader = True
    if not has_loader:
        raise FlowFormatError("流程缺少「读入图片」节点")
    return run_flow


def materialize_xvap(path: Path) -> tuple[Path, dict]:
    """把 .xvap 解到同级：内嵌模型写入 流程模型/，流程图写为 <同名>.json。"""
    from .flow_shared import _materialize_xvap

    return _materialize_xvap(path)


def materialize_xvap_with_notices(path: Path) -> tuple[Path, dict, list]:
    """解包 .xvap 并返回内嵌模型提示（导入提示需由调用方浮出）。"""
    from .flow_shared import materialize_xvap_with_notices as _impl

    return _impl(path)


def pack_flow(flow_path: Path, flow: dict) -> dict:
    """流程打包为 .xvap（同目录同名；先校验不产出坏包；纯传统算子可零模型）。

    返回 {ok: True, message, path}；校验未通过返回
    {ok: False, message, problems}（不产出坏包）。流程引用的权重文件缺失、
    或旧链流程含模型节点却没有已选权重时抛 FlowFormatError。
    """
    from ..engine import flow_package as fp
    from .flow_shared import validate_flow_for_pack

    problems = validate_flow_for_pack(flow)
    if problems:
        return {"ok": False, "message": "打包前校验未通过（不产出坏包）",
                "problems": problems}
    try:
        models = fp.collect_model_files(flow)
    except FileNotFoundError as e:
        raise FlowFormatError(str(e)) from e
    if not models:
        has_legacy = any(str(n.get("type", "")).startswith(
            ("model/", "xccv/model", "post/", "xccv/post_"))
            for n in flow.get("nodes", []))
        if has_legacy:
            raise FlowFormatError("流程中没有已选择权重文件的模型节点")
        # 纯传统算子流程：允许打包为不含模型的 .xvap
    dst = flow_path.with_suffix(".xvap")
    if dst.is_file():
        import shutil

        try:
            shutil.copy2(dst, dst.with_name(dst.name + ".bak"))
        except OSError:
            log.warning("覆盖打包备份失败（继续写入）: %s", dst, exc_info=True)
    fp.save_xvap(dst, flow, models)
    tip = f"（含 {len(models)} 个模型）" if models else "（纯算子流程，不含模型）"
    return {"ok": True, "message": f"已打包 {dst.name}{tip}", "path": str(dst)}


def load_flow_any(path) -> tuple[Path, dict]:
    """读取流程文件（.json 直读 / .xvap 先物化）→ (流程 json 路径, 流程 dict)。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"流程文件不存在：{p}")
    if p.suffix.lower() == ".xvap":
        return materialize_xvap(p)
    return p, json.loads(p.read_text(encoding="utf-8"))


def list_flows(directory) -> list:
    """模型目录一层内的流程文件：[{name, path, is_xvap}]（排除 ~ 临时文件）。"""
    root = Path(directory)
    out = []
    if not root.is_dir():
        return out
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.name.startswith("~"):
            continue
        if p.suffix.lower() in (".json", ".xvap"):
            out.append({"name": p.name, "path": str(p),
                        "is_xvap": p.suffix.lower() == ".xvap"})
    return out


def list_images_dir(root, search: str = "") -> dict:
    """数据路径下图片（相对路径递归排序，搜索子串过滤）；上限 8000 条。

    用有界堆取最小 N 个相对路径（不把大目录全量物化到内存再排序）。
    """
    import heapq

    base = Path(root)
    files: list[str] = []
    truncated = False
    if base.is_dir():
        query = (search or "").strip().lower()

        def _rels():
            for p in base.rglob("*"):
                if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                    continue
                if p.name.startswith("."):
                    continue
                rel = p.relative_to(base).as_posix()
                if query and query not in rel.lower():
                    continue
                yield rel

        top = heapq.nsmallest(_IMAGES_CAP + 1, _rels())
        truncated = len(top) > _IMAGES_CAP
        files = top[:_IMAGES_CAP]
    return {"files": files, "truncated": truncated}


def image_data_url(path, max_side: int = _IMAGE_DATA_MAX_SIDE) -> str:
    """本地图片 → data URL（长边降采样 + imencode，防中文路径失败）。"""
    import base64

    import cv2

    from ..engine.io_utils import imread_unicode

    img = imread_unicode(str(path))
    if img is None:
        raise FileNotFoundError(f"无法读取图片：{path}")
    h, w = img.shape[:2]
    if max_side and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                         interpolation=cv2.INTER_AREA)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise ValueError(f"图片编码失败：{Path(path).name}")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def new_flow_json(directory) -> Path:
    """生成最小空图 JSON 落盘 dir/flow_<时间戳>.json → 返回路径（同秒重名追加序号）。"""
    d = Path(directory)
    if not d.is_dir():
        raise NotADirectoryError(f"目录不存在：{d}")
    base = time.strftime("%Y%m%d_%H%M%S")
    path = d / f"flow_{base}.json"
    n = 1
    while path.exists():
        path = d / f"flow_{base}_{n}.json"
        n += 1
    from ..engine.io_utils import save_text_atomic

    save_text_atomic(path, json.dumps({"schema": 3, "nodes": [], "links": []},
                                      ensure_ascii=False, indent=1))
    return path


# ---- 新链批量执行器（flow_platform._XcvBatchThread 的零 Qt 移植）----

def batch_execute(flow: dict, images: list, root, out_dir, flow_name: str = "",
                  save_json: bool = True, save_images: bool = True,
                  jpg_quality: int = 95, progress=None, stop=None) -> dict:
    """逐图跑新引擎批量：三件套导出（检出结果 JSON + 可视化图 + 批量摘要）。

    - progress(done, total, name) 进度回调（桥层转 flow.batch_progress 事件）；
    - stop 为 threading.Event（置位后当前图跑完即停）；
    - 单图失败不中断批量（结果行记 error）；
    - 返回 {out_dir, results, stopped}。
    """
    import cv2

    from ..engine.flow.ir import ImageData as _Img
    from ..engine.flow.snapshot import overlay_result
    from ..engine.io_utils import imread_unicode
    from ..engine.result_json import (
        build_flow_result_json,
        classification_topk,
        detection_rows,
        save_result_json,
        verdict_from_node_results,
    )
    from .flow_session import FlowSession, _normalize_types

    root = Path(root)
    out_dir = Path(out_dir)
    norm = _normalize_types(flow)
    json_dir = out_dir / "检出结果"
    vis_dir = out_dir / "可视化"
    if save_json:
        json_dir.mkdir(parents=True, exist_ok=True)
    if save_images:
        vis_dir.mkdir(parents=True, exist_ok=True)
    session = FlowSession()
    results: list[dict] = []
    total = len(images)
    stopped = False
    for i, rel in enumerate(images):
        if stop is not None and stop.is_set():
            stopped = True
            break
        img_path = root / rel
        try:
            run_flow = override_loader(norm, img_path)
            summary = session.run(run_flow, label="批量",
                                  flow_dir=out_dir,
                                  source_name=Path(rel).name,
                                  use_cache=False)
            if summary["errors"]:
                raise RuntimeError(
                    "；".join(f"节点#{k}: {v}"
                              for k, v in summary["errors"].items()))
            ex_results = session.executor.results
            img = imread_unicode(str(img_path))
            # 按拓扑序收集全图输出（末节点可能是「保存结果」，检出/几何/
            # 测量可能在中游节点上——与 result_output 节点的收集口径一致）
            det = None
            geo_list = []
            meas_list = []
            last_outs = {}
            for nid in sorted(ex_results):
                r = ex_results[nid]
                if not r.ok:
                    continue
                last_outs = r.outputs
                for v in r.outputs.values():
                    if isinstance(v, _Img):
                        continue
                    elif hasattr(v, "kind"):
                        geo_list.append(v)
                    elif hasattr(v, "boxes") and v is not None:
                        det = det or v
                    elif hasattr(v, "to_json"):
                        meas_list.append(v)
            det_list, cls_list = [], []
            if det is not None:
                # 类别名表：AI 节点 model_classes / 传统算子 flow_class_names
                classes = (session.ctx.get("model_classes")
                           or session.ctx.get("flow_class_names") or [])
                det_list = detection_rows(det, classes)
                cls_list = classification_topk(det, classes)
            payload = build_flow_result_json(
                source={"file": Path(rel).name,
                        "path": str(img_path),
                        "width": img.shape[1] if img is not None else None,
                        "height": img.shape[0] if img is not None else None},
                detections=det_list,
                classifications=cls_list,
                geometries=geo_list,
                measurements=meas_list,
                flow_name=flow_name,
                verdict=verdict_from_node_results(ex_results))
            out_json = json_dir / rel
            if save_json:
                out_json.parent.mkdir(parents=True, exist_ok=True)
                save_result_json(out_json.with_suffix(".json"), payload)
            # 蒙版可视化（原图 + 末节点结果叠加）
            if img is not None and save_images:
                base = next((v.mat for v in last_outs.values()
                             if isinstance(v, _Img)), img)
                try:
                    rendered = overlay_result(base, last_outs)
                except Exception:  # noqa: BLE001  可视化失败回退底图
                    log.debug("结果可视化渲染失败（回退底图）")
                    rendered = base
                out_img = vis_dir / rel
                out_img.parent.mkdir(parents=True, exist_ok=True)
                # 中文路径下 cv2.imwrite 静默乱码/失败，走 imencode + tofile
                ok, _buf = cv2.imencode(
                    ".jpg", rendered,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)])
                if ok:
                    _buf.tofile(str(out_img.with_suffix(".jpg")))
            results.append({"image": str(rel), "detections": len(det_list)})
        except Exception as e:   # 单张失败不中断批量
            log.exception("批量运行失败 %s", rel)
            results.append({"image": str(rel),
                            "error": f"{type(e).__name__}: {e}"})
        if progress is not None:
            progress(i + 1, total, Path(rel).name)
    # 批量摘要 best-effort：单图结果已在 results 里随返回值交付，摘要
    # 落盘失败（目录不可写等）只告警，不丢整批结果（旧缺陷为裸写）
    try:
        from ..engine.io_utils import save_text_atomic

        save_text_atomic(
            out_dir / "批量摘要.json",
            json.dumps({"flow": flow_name, "total": total, "results": results},
                       ensure_ascii=False, indent=1))
    except Exception:
        log.exception("批量摘要写入失败（单图结果不受影响）")
    return {"out_dir": str(out_dir), "results": results, "stopped": stopped}
