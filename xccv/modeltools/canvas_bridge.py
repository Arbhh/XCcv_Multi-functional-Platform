"""Flow canvas bridge (Qt-free): the actions of the legacy flow canvas page.

The page sends ``{"action": ..., ...}`` through the ``flow.canvas`` bridge
command; results and asynchronous notifications return as ``flow.canvas_event``
bridge events. File pickers and message boxes are the page's job (the desktop
shell provides them), so every action here works on explicit paths; when a
path or a sample image is missing the page is asked for it through the
``need_save_path`` / ``need_sample`` events and calls the same action again.

One instance serves one backend: it owns the current flow file and the engine
run session. Runs go through the new engine only (``run_to_node``); the legacy
model-chain preview is retired together with the Qt fallback entry that served
it, so this module never loads a model in the shell process.
"""

import base64
import json
import logging
import threading
from pathlib import Path

from ..i18n import lang, tr

log = logging.getLogger(__name__)

EMPTY_FLOW = {"last_node_id": 0, "last_link_id": 0, "nodes": [], "links": []}

# Canvas actions run one at a time: the run session and the stashed flows are
# not thread safe.
CANVAS_LOCK = threading.RLock()


def canvas_for(be) -> "CanvasBridge":
    """Backend-level canvas bridge (created on first use)."""
    bridge = getattr(be, "_flow_canvas_bridge", None)
    if bridge is None:
        bridge = CanvasBridge()
        be._flow_canvas_bridge = bridge
    return bridge


def canvas_dispatch(be, msg) -> dict:
    """Entry of the ``flow.canvas`` command: ``{action, ...}`` -> ``{ok}``.
    Results and notifications go out as ``flow.canvas_event`` events. An
    unknown action raises ValueError."""
    with CANVAS_LOCK:
        return canvas_for(be).dispatch(
            msg, lambda payload: be.publish("flow.canvas_event", payload))


def _loaded(flow: dict, name) -> dict:
    """Payload of the ``loaded`` event. Old port layouts are migrated to the
    current one first, otherwise the canvas draws links into the wrong slots
    (the migration is idempotent and skips schema 2)."""
    if isinstance(flow, dict):
        from ..engine.flow.port_migrate import migrate_ports

        flow = migrate_ports(flow)
    return {"event": "loaded", "flow": flow, "name": name}


class CanvasBridge:
    """Action set of the flow canvas page (upstream ``flow.canvas``, downstream
    ``flow.canvas_event``)."""

    def __init__(self) -> None:
        self.current_path: Path | None = None
        self._flow_session = None   # engine run session (FlowSession, created on first run)
        self._pending_json: dict | None = None    # flow waiting for a save path
        self._pending_pack: tuple[dict, dict] | None = None   # (flow, models) waiting for a path

    # ---- entry ----
    def dispatch(self, msg: dict, send) -> dict:
        """Run one page message; events go out through send(payload).
        An unknown action raises ValueError."""
        action = str((msg or {}).get("action") or "")
        handler = getattr(self, f"do_{action}", None)
        if handler is None:
            raise ValueError(f"unknown canvas action: {action}")
        try:
            result = handler(msg, send)
        except Exception as e:  # failures become a status line, the page goes on
            log.exception("canvas action failed: %s", action)
            send({"event": "status", "text": f"{tr('操作失败')}: {e}"})
            return {"ok": False}
        return result or {"ok": True}

    # ---- handshake / node library / texts ----
    def do_js_ready(self, msg, send):
        """Page-ready handshake. The node library goes out first (it registers
        the xccv2/ types): a loaded event that runs before the library makes
        graph.configure meet unregistered types and render red placeholder
        nodes."""
        # 词表先于节点库到达：建库时即可按当前语言翻译标题/端口/控件。
        self.do_i18n(msg, send)
        send(self._node_library())

    def do_get_node_library(self, msg, send):
        """The page asks for the node library (retry line when loadFlow finds
        unregistered types)."""
        send(self._node_library())

    def do_i18n(self, msg, send):
        """UI text table: the zh->en table in English mode, an empty one otherwise."""
        from ..i18n_en import TABLE

        # 反向表供页面在切回中文时还原原文（页面不缓存全部中文原文）。
        send({"event": "i18n", "table": dict(TABLE) if lang() == "en" else {},
              "reverse": {v: k for k, v in TABLE.items()}})

    @staticmethod
    def _node_library() -> dict:
        from .flow_session import node_library_payload

        return node_library_payload()

    # ---- new / open ----
    def do_new(self, msg, send):
        raw = str(msg.get("path") or "").strip()
        if not raw:
            raise ValueError("no path for the new flow")
        path = Path(raw)
        from ..engine.io_utils import save_text_atomic

        save_text_atomic(path,
                         json.dumps(EMPTY_FLOW, ensure_ascii=False, indent=1))
        self.current_path = path
        send(_loaded(dict(EMPTY_FLOW), path.name))

    def do_templates(self, msg, send):
        from .flow_session import list_templates

        items = [{"title": t["title"], "description": t["description"]}
                 for t in list_templates()]
        if not items:
            send({"event": "info", "title": tr("从模板创建"),
                  "text": tr("未找到官方模板文件")})
            return {"ok": False}
        send({"event": "templates", "items": items})

    def do_load_template(self, msg, send):
        """Create from an official template: loads the canvas, no save path bound."""
        from .flow_session import list_templates

        title = str(msg.get("title") or "")
        hit = next((t for t in list_templates() if t["title"] == title), None)
        if hit is None:
            raise ValueError(f"template not found: {title}")
        self.current_path = None
        send(_loaded(hit["flow"], f"{hit['title']}{tr('（模板）')}"))
        send({"event": "status", "text": tr(
            "已载入模板「{title}」：请在节点属性中填写图片/模型路径——{desc}"
        ).format(title=hit["title"], desc=hit["description"])})

    def do_open(self, msg, send):
        """Open a flow. A .xvap package is unpacked first (embedded models go to
        the model folder next to it and their references become absolute paths)."""
        from ..engine import flow_package as fp

        path = Path(str(msg.get("path") or ""))
        if not path.is_file():
            raise ValueError(f"flow file not found: {path}")
        if path.suffix.lower() == ".xvap":
            notices: list = []
            flow, _model_dir = fp.unpack_to_dir(path, notices=notices)
            for notice in notices:
                # 导入提示（非阻断）：内嵌 pickle 模型来源可信性交用户确认
                send({"event": "status", "text": notice})
        else:
            flow = json.loads(path.read_text(encoding="utf-8"))
        self.current_path = path
        send(_loaded(flow, path.name))

    # ---- save / pack ----
    def do_save_json(self, msg, send):
        flow = msg.get("flow") if isinstance(msg.get("flow"), dict) else None
        picked = str(msg.get("path") or "").strip()
        if picked and flow is None:
            # The page answered need_save_path: write the stashed flow there.
            flow, self._pending_json = self._pending_json, None
        target = Path(picked) if picked else self.current_path
        if not picked and (target is None or target.suffix.lower() == ".xvap"):
            # No current file to write to: stash the flow and let the page pick a path.
            self._pending_json = flow or self._pending_json
            if self._pending_json is None:
                raise ValueError("no flow to save")
            suggest = (target.with_suffix(".json").name if target is not None
                       else "flow.json")
            send({"event": "need_save_path", "kind": "json", "name": suggest})
            return {"ok": True}
        if flow is None or target is None:
            raise ValueError("no flow to save")
        from ..engine.io_utils import save_text_atomic

        save_text_atomic(target,
                         json.dumps(flow, ensure_ascii=False, indent=1))
        self.current_path = target
        self._pending_json = None
        send({"event": "status", "text": f"{tr('已保存')} {target.name}"})

    def do_save_xvap(self, msg, send):
        """Pack a .xvap: the pre-pack validation runs first (no broken package is
        produced), then the page picks the save path."""
        from ..engine import flow_package as fp
        from .flow_shared import validate_flow_for_pack

        flow = msg.get("flow") if isinstance(msg.get("flow"), dict) else None
        picked = str(msg.get("path") or "").strip()
        if not picked:
            if flow is None:
                raise ValueError("no flow to pack")
            problems = validate_flow_for_pack(flow)
            if problems:
                send({"event": "problems",
                      "title": tr("无法打包：请先解决以下问题"),
                      "headline": tr("打包前校验未通过（不产出坏包）："),
                      "problems": problems})
                send({"event": "status",
                      "text": tr("打包取消：流程校验未通过（见弹窗清单）")})
                return {"ok": False}
            try:
                models = fp.collect_model_files(flow)
            except FileNotFoundError as e:
                send({"event": "info", "title": tr("打包 .xvap"), "text": str(e)})
                return {"ok": False}
            if not models and self._has_legacy_model_node(flow):
                send({"event": "info", "title": tr("打包 .xvap"),
                      "text": tr("流程中没有已选择模型文件的模型节点（在节点属性面板中浏览选择）")})
                return {"ok": False}
            # Validation passed: stash flow and models, let the page pick a path.
            self._pending_pack = (flow, models)
            send({"event": "need_save_path", "kind": "xvap", "name": "flow.xvap"})
            return {"ok": True}
        pending, self._pending_pack = self._pending_pack, None
        if pending is None:
            raise ValueError("no validated flow to pack")
        flow, models = pending
        fp.save_xvap(Path(picked), flow, models)
        tip = (tr("（含 {n} 个模型）").format(n=len(models)) if models
               else tr("（纯算子流程，不含模型）"))
        send({"event": "status", "text": f"{tr('已打包')} {Path(picked).name}{tip}"})

    @staticmethod
    def _has_legacy_model_node(flow: dict) -> bool:
        return any(str(n.get("type", "")).startswith(("model/", "xccv/model"))
                   for n in flow.get("nodes", []))

    # ---- results of the page-side file pickers ----
    def do_pick_model(self, msg, send):
        path = str(msg.get("path") or "")
        if path:
            send({"event": "model_file", "node_id": msg.get("node_id"),
                  "path": path})

    def do_pick_param_file(self, msg, send):
        """Fill a path parameter of the schema panel (folder parameters reuse it)."""
        path = str(msg.get("path") or "")
        if path:
            send({"event": "param_file", "node_id": msg.get("node_id"),
                  "key": msg.get("key"), "path": path})

    def do_pick_image(self, msg, send):
        """Base image for region drawing: the image goes out as base64 so the
        page needs no sub-resource load."""
        path = str(msg.get("path") or "")
        if not path:
            return
        suffix = Path(path).suffix.lower().lstrip(".")
        mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png",
                "bmp": "bmp"}.get(suffix, "jpeg")
        try:
            data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
        except OSError as e:
            send({"event": "status", "text": f"{tr('读取图片失败: ')}{e}"})
            return
        send({"event": "image_for_regions", "node_id": msg.get("node_id"),
              "path": path, "data_url": f"data:image/{mime};base64,{data}"})

    # ---- engine run session (run to node / rerun node / snapshot) ----
    def _session(self):
        if self._flow_session is None:
            from .flow_session import FlowSession

            self._flow_session = FlowSession()
        return self._flow_session

    def do_run_to_node(self, msg, send):
        from . import flow_web

        flow = msg.get("flow") or {}
        node_id = msg.get("node_id")
        try:
            # The session lock is shared with the other flow runs: engine runs never overlap.
            with flow_web.SESSION_LOCK:
                summary = self._session().run(
                    flow, to_node=node_id, label=tr("画布运行"),
                    flow_dir=(str(self.current_path.parent)
                              if self.current_path else None))
        except Exception as e:  # a failed run is reported on the status line
            log.exception("canvas run failed: %s", e)
            send({"event": "status", "text": f"{tr('运行失败：')}{e}"})
            return {"ok": False}
        failed = len(summary["errors"])
        summary["event"] = "run_result"
        summary["status"] = tr("运行完成：{n1}/{n2} 节点成功").format(
            n1=summary["ok_count"], n2=summary["total"]) + (
            tr("，{n} 个失败").format(n=failed) if failed else "")
        send(summary)

    def do_rerun_node(self, msg, send):
        from . import flow_web

        node_id = int(msg.get("node_id"))
        try:
            with flow_web.SESSION_LOCK:
                summary = self._session().rerun(node_id, label=tr("画布"))
        except Exception as e:  # a failed rerun is reported on the status line
            log.exception("canvas node rerun failed: %s", e)
            send({"event": "status", "text": f"{tr('重跑失败：')}{e}"})
            return {"ok": False}
        summary["event"] = "run_result"
        summary["status"] = f"{tr('节点')} #{node_id} {tr('已重跑')}"
        send(summary)

    def do_get_snapshot(self, msg, send):
        from . import flow_web

        node_id = msg.get("node_id")
        with flow_web.SESSION_LOCK:
            images = self._session().snapshot_payload(int(node_id))
        send({"event": "snapshot", "node_id": node_id, "images": images})
