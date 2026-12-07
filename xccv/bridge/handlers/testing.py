"""测试平台标准页命令：图片扫描、模型加载、单图推理、批量运行。

单图推理与批量都走常驻推理会话（引擎子进程）；结果以事件推送页面。
"""

import logging
from pathlib import Path

from ...engine.io_utils import list_images
from ..catalog import command
from ..errors import BridgeError

log = logging.getLogger(__name__)


@command("testing.list_images", required=("folder",),
         desc="扫描文件夹图片（含子目录，隐藏目录跳过，按路径排序）")
def testing_list_images(be, args):
    folder = Path(str(args.get("folder") or ""))
    if not folder.is_dir():
        raise BridgeError("bad_args", f"文件夹不存在：{folder}")
    files = list_images(folder)
    return {"root": str(folder), "count": len(files),
            "files": [{"path": str(p), "name": p.name,
                       "rel_dir": str(p.parent.relative_to(folder)) if p.parent != folder
                       else ""}
                      for p in files]}


@command("testing.load_model", required=("path",), optional=("device",),
         desc="加载权重/加速模型/含模型的流程包（引擎子进程）")
def testing_load_model(be, args):
    path = Path(str(args.get("path") or ""))
    if not path.is_file():
        raise BridgeError("bad_args", f"权重文件不存在：{path}")
    try:
        return be.infer.call("load", path=str(path),
                             device=str(args.get("device") or "auto"), timeout=600)
    except Exception as e:
        raise BridgeError(getattr(e, "code", "engine"), str(e)) from e


@command("testing.model_info", desc="当前已加载模型的信息（未加载为 null）")
def testing_model_info(be, args):
    return {"info": be.infer.info, "active": be.infer.active}


@command("testing.unload_model", desc="卸载模型并释放显存")
def testing_unload_model(be, args):
    if not be.infer.active:
        be.infer.info = None
        return {}
    try:
        be.infer.call("unload", timeout=120)
    except Exception as e:
        raise BridgeError(getattr(e, "code", "engine"), str(e)) from e
    return {}


@command("testing.predict", required=("path", "conf", "iou"), optional=("tiled",),
         desc="单图推理（结果经 testing.result 事件推送；连续请求只保留最新）")
def testing_predict(be, args):
    if be.infer.info is None:
        raise BridgeError("bad_args", "请先加载模型")
    path = str(args.get("path") or "")

    def _done(data, error):
        if error is not None:
            if error.code == "superseded":
                return           # 已被更新的切图取代，页面无需感知
            be.publish("testing.result",
                       {"path": path, "error": str(error), "code": error.code})
        else:
            be.publish("testing.result", {"path": path, "data": data})

    rid = be.infer.send("predict", path=path, conf=float(args["conf"]),
                        iou=float(args["iou"]), tiled=bool(args.get("tiled")),
                        channel="view", on_done=_done, timeout=300)
    return {"request_id": rid}


@command("testing.batch_start",
         optional=("paths", "folder", "root", "conf", "iou", "tiled", "out_dir",
                   "save_json", "json_format", "save_images", "jpg_quality"),
         desc="批量推理（进度 testing.batch_progress，结束 testing.batch_done/failed）")
def testing_batch_start(be, args):
    if be.batch_alive():
        raise BridgeError("busy", "批量推理正在进行中")
    if be.infer.info is None:
        raise BridgeError("bad_args", "请先加载模型")
    kw = {"conf": float(args.get("conf", 0.25)),
          "iou": float(args.get("iou", 0.20)),
          "tiled": bool(args.get("tiled")),
          "out_dir": str(args.get("out_dir") or "") or None,
          "save_json": bool(args.get("save_json", True)),
          "json_format": str(args.get("json_format") or "xcv"),
          "save_images": bool(args.get("save_images")),
          "jpg_quality": int(args.get("jpg_quality", 95))}
    if kw["out_dir"] is None:
        kw.pop("out_dir")
    if args.get("paths"):
        kw["paths"] = [str(p) for p in args["paths"]]
    elif args.get("folder"):
        kw["folder"] = str(args["folder"])
        kw["root"] = str(args.get("root") or args["folder"])
    else:
        raise BridgeError("bad_args", "缺少图片列表或文件夹")

    state = {"cancelling": False}

    def _progress(done, total, text, frac):
        be.publish("testing.batch_progress",
                   {"done": done, "total": total, "name": text, "frac": frac})

    def _done(data, error):
        be._batch_state = None
        if error is not None:
            if state["cancelling"]:
                be.publish("testing.batch_done", {"cancelled": True, "stopped": True,
                                                  "summary": None, "out_dir": ""})
                return
            be.publish("testing.batch_failed",
                       {"message": str(error), "code": error.code})
            return
        be.batch = {"results": data.get("results") or [],
                    "summary": data.get("summary") or {},
                    "out_dir": data.get("out_dir") or "",
                    "stopped": bool(data.get("stopped"))}
        be.publish("testing.batch_done",
                   {"summary": be.batch["summary"], "out_dir": be.batch["out_dir"],
                    "stopped": be.batch["stopped"], "cancelled": False})

    try:
        rid = be.infer.send("batch", on_progress=_progress, on_done=_done, **kw)
    except Exception as e:
        raise BridgeError(getattr(e, "code", "engine"), str(e)) from e
    be._batch_state = state
    return {"request_id": rid}


@command("testing.batch_cancel", desc="取消批量（当前图片后停止）")
def testing_batch_cancel(be, args):
    if be._batch_state is None:
        return {"cancelled": False}
    be._batch_state["cancelling"] = True
    be.infer.stop(graceful=True, grace_sec=30.0)
    return {"cancelled": True}
