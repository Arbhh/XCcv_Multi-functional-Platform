"""flow_web 纯逻辑回归：图构建 / 端口配对 / 链校验报错 / 运行预览 / 批量三件套。

零 torch：传统算子进程内 cv2 执行（AI 算子不在本测试范围）；临时目录 +
小图 mock 数据路径，覆盖桥命令背后的全部纯函数口径。
"""

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from xccv.modeltools import flow_web
from xccv.modeltools.flow_session import FlowSession


def _write_image(path: Path, w=48, h=32) -> Path:
    """小图落盘（中文文件名安全：imencode + tofile，与生产口径一致）。"""
    img = np.zeros((h, w, 3), np.uint8)
    img[8:24, 12:36] = (0, 140, 255)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))
    return path


def _invert_flow() -> dict:
    """最小新链流程：读入图片 + 反色。"""
    return {"schema": 3, "nodes": [
        {"id": 1, "type": "xccv2/image_loader",
         "properties": {"path": "", "is_grayscale": False}},
        {"id": 2, "type": "xccv2/invert", "properties": {}}],
        "links": [[1, 1, 0, 2, 0]]}


class NodeLibraryTest(unittest.TestCase):
    def test_library_shape(self):
        lib = flow_web.node_library()
        self.assertIn("port_types", lib)
        names = {n["name"] for n in lib["nodes"]}
        self.assertIn("image_loader", names)
        for node in lib["nodes"]:
            self.assertIsInstance(node["inputs"], list)
            self.assertIsInstance(node["outputs"], list)
            self.assertIsInstance(node["params"], dict)


class GraphBuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.img = _write_image(Path(self.tmp.name) / "样例图.jpg")

    def tearDown(self):
        self.tmp.cleanup()

    def test_single_op_graph(self):
        graph = flow_web.single_op_graph("invert", str(self.img))
        self.assertEqual([n["id"] for n in graph["nodes"]], [1, 2])
        self.assertEqual(graph["links"], [[1, 1, 0, 2, 0]])
        self.assertEqual(graph["nodes"][0]["properties"]["path"], str(self.img))

    def test_single_op_without_image_input_rejected(self):
        with self.assertRaises(ValueError):
            flow_web.single_op_graph("不存在的算子", str(self.img))

    def test_chain_graph_serial_links(self):
        graph, error = flow_web.chain_graph(
            [{"op": "invert"}, {"op": "gaussian_blur"}], str(self.img))
        self.assertIsNone(error)
        self.assertEqual(graph["schema"], 3)
        # 图像头 → 反色 → 高斯模糊（image 端口连上一步）
        self.assertEqual(graph["links"], [[1, 1, 0, 2, 0], [2, 2, 0, 3, 0]])
        self.assertEqual(graph["nodes"][2]["type"], "xccv2/gaussian_blur")
        # 每步参数带 schema 默认值
        self.assertIn("ksize", graph["nodes"][2]["properties"])

    def test_chain_graph_unknown_op_error(self):
        graph, error = flow_web.chain_graph([{"op": "不存在"}], str(self.img))
        self.assertIsNone(graph)
        self.assertIn("不存在", error)

    def test_chain_graph_type_mismatch_error(self):
        # 反色的输出是 image；找 require 非 image 输入的算子构造失配
        lib = {n["name"]: n for n in flow_web.node_library()["nodes"]}
        mismatch = next((name for name, n in lib.items()
                         if any(p["required"] and p["type"] != "image"
                                for p in n["inputs"])), None)
        if mismatch is None:
            self.skipTest("注册表无必需非图像输入的算子")
        graph, error = flow_web.chain_graph([{"op": mismatch}], str(self.img))
        self.assertIsNone(graph)
        self.assertIn("无法连接", error)


class RunPreviewTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.img = _write_image(Path(self.tmp.name) / "试跑.jpg")
        self.session = FlowSession()

    def tearDown(self):
        self.tmp.cleanup()

    def test_op_run_summary_and_preview(self):
        result = flow_web.run_graph(
            self.session, flow_web.single_op_graph("invert", str(self.img)),
            focus=2, label="测试")
        summary = result["summary"]
        self.assertEqual(summary["ok_count"], summary["total"])
        self.assertEqual(summary["errors"], {})
        self.assertTrue(result["preview"]["data_url"].startswith("data:image/jpeg"))
        self.assertIn("输出图像", result["preview"]["note"])

    def test_chain_run_and_step_preview(self):
        graph, error = flow_web.chain_graph(
            [{"op": "invert"}, {"op": "gaussian_blur"}], str(self.img))
        self.assertIsNone(error)
        result = flow_web.run_graph(self.session, graph, focus=3)
        self.assertEqual(result["summary"]["ok_count"], 3)
        # 组合链点选链行：flow.preview 取中间步骤
        step = flow_web.preview_data_url(self.session, 2)
        self.assertTrue(step["data_url"].startswith("data:image/jpeg"))

    def test_preview_before_run(self):
        note = flow_web.preview_data_url(self.session, 2)
        self.assertIsNone(note["data_url"])


class FlowIoTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_is_xcv_flow(self):
        self.assertTrue(flow_web.is_xcv_flow(_invert_flow()))
        self.assertFalse(flow_web.is_xcv_flow(
            {"nodes": [{"type": "xccv/model_detection"}]}))
        self.assertFalse(flow_web.is_xcv_flow({"nodes": []}))

    def test_list_flows_and_new_flow(self):
        (self.root / "检出流程.json").write_text("{}", encoding="utf-8")
        (self.root / "~$cache.json").write_text("{}", encoding="utf-8")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "nested.json").write_text("{}", encoding="utf-8")
        flows = flow_web.list_flows(self.root)
        names = [f["name"] for f in flows]
        self.assertEqual(names, ["检出流程.json"])   # 一层 + 排除 ~ 前缀
        self.assertFalse(flows[0]["is_xvap"])
        path = flow_web.new_flow_json(self.root)
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload, {"schema": 3, "nodes": [], "links": []})

    def test_load_flow_any_xvap(self):
        from xccv.engine import flow_package as fp

        xvap = self.root / "流程包.xvap"
        fp.save_xvap(xvap, _invert_flow(), {})
        flow_path, flow = flow_web.load_flow_any(xvap)
        self.assertEqual(flow_path, self.root / "流程包.json")
        self.assertEqual(flow["nodes"][1]["type"], "xccv2/invert")
        self.assertTrue(flow_path.is_file())

    def test_list_images_dir_search_and_cap(self):
        _write_image(self.root / "a" / "第一张.jpg")
        _write_image(self.root / "b" / "第二张.png")
        res = flow_web.list_images_dir(self.root)
        self.assertEqual(res["files"], ["a/第一张.jpg", "b/第二张.png"])
        self.assertFalse(res["truncated"])
        res = flow_web.list_images_dir(self.root, "第二")
        self.assertEqual(res["files"], ["b/第二张.png"])

    def test_image_data_url_downscale(self):
        img_path = _write_image(self.root / "大图.jpg", w=3200, h=200)
        url = flow_web.image_data_url(img_path)
        self.assertTrue(url.startswith("data:image/jpeg"))
        # 长边已降采样到 1600：解码后核对
        _head, b64 = url.split(",", 1)
        arr = cv2.imdecode(np.frombuffer(
            __import__("base64").b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(max(arr.shape[:2]), 1600)


class BatchExecuteTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "数据"
        _write_image(self.root / "图1.jpg")
        _write_image(self.root / "子目录" / "图2.jpg")
        self.out_dir = Path(self.tmp.name) / "输出"

    def tearDown(self):
        self.tmp.cleanup()

    def test_batch_three_artifacts(self):
        images = flow_web.list_images_dir(self.root)["files"]
        progress = []
        result = flow_web.batch_execute(
            _invert_flow(), images, self.root, self.out_dir,
            flow_name="流程.json",
            progress=lambda d, t, n: progress.append((d, t, n)))
        self.assertFalse(result["stopped"])
        self.assertEqual(len(result["results"]), 2)
        self.assertTrue((self.out_dir / "批量摘要.json").is_file())
        self.assertTrue((self.out_dir / "检出结果" / "图1.jpg").with_suffix(".json").is_file())
        self.assertTrue((self.out_dir / "可视化" / "子目录" / "图2.jpg").is_file())
        # 镜像相对目录：子目录 JSON 也在
        self.assertTrue((self.out_dir / "检出结果" / "子目录" / "图2.json").is_file())
        self.assertEqual(progress[-1], (2, 2, "图2.jpg"))
        summary = json.loads((self.out_dir / "批量摘要.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["total"], 2)

    def test_batch_stop_flag(self):
        stop = threading.Event()
        stop.set()
        images = flow_web.list_images_dir(self.root)["files"]
        result = flow_web.batch_execute(
            _invert_flow(), images, self.root, self.out_dir, stop=stop)
        self.assertTrue(result["stopped"])
        self.assertEqual(result["results"], [])

    def test_batch_flow_without_loader_fails_per_image(self):
        flow = {"schema": 3, "nodes": [
            {"id": 2, "type": "xccv2/invert", "properties": {}}], "links": []}
        images = flow_web.list_images_dir(self.root)["files"]
        result = flow_web.batch_execute(flow, images, self.root, self.out_dir)
        self.assertTrue(all("error" in r for r in result["results"]))


class HandlerContractTest(unittest.TestCase):
    """桥目录登记与参数键（handlers/flow.py）。"""

    def test_commands_registered(self):
        from xccv.bridge import catalog

        names = ("flow.node_library", "flow.op_run", "flow.chain_run",
                 "flow.preview", "flow.list_flows", "flow.list_images",
                 "flow.image_data", "flow.run", "flow.batch",
                 "flow.batch_stop", "flow.batch_state", "flow.pack",
                 "flow.unpack", "flow.new_flow", "flow.open_canvas")
        for name in names:
            spec = catalog.get(name)
            self.assertIsNotNone(spec, name)
            self.assertIsNotNone(catalog.handler(name), name)
        self.assertTrue(catalog.get("flow.open_canvas").gui)
        self.assertEqual(catalog.get("flow.op_run").required, ("op", "image"))
        self.assertEqual(catalog.get("flow.chain_run").required, ("steps", "image"))
        self.assertEqual(catalog.get("flow.run").required, ("flow_path",))
        self.assertEqual(catalog.get("flow.run").optional, ("image",))
        self.assertEqual(catalog.get("flow.batch").required, ("flow_path", "folder"))

    def test_old_chain_flow_unsupported(self):
        from xccv.bridge.errors import BridgeError
        from xccv.bridge.handlers import flow as flow_cmd

        with tempfile.TemporaryDirectory() as td:
            legacy = Path(td) / "旧链.json"
            legacy.write_text(json.dumps(
                {"nodes": [{"type": "xccv/model_detection",
                            "properties": {"model_file": ""}}]}), encoding="utf-8")
            be = type("_Be", (), {"publish": lambda self, *a: None})()
            with self.assertRaises(BridgeError) as ctx:
                flow_cmd.flow_run(be, {"flow_path": str(legacy), "image": "x.jpg"})
            self.assertEqual(ctx.exception.code, "unsupported")
            self.assertIn("旧版模型链", str(ctx.exception))

    def test_run_without_image_uses_flow_loader_path(self):
        """未传 image：直接用流程自带读图节点 path 运行（画布编辑器口径）。"""
        from xccv.bridge.handlers import flow as flow_cmd

        with tempfile.TemporaryDirectory() as td:
            img = _write_image(Path(td) / "自带图.jpg")
            flow_file = Path(td) / "流程.json"
            flow_def = _invert_flow()
            flow_def["nodes"][0]["properties"]["path"] = str(img)
            flow_file.write_text(json.dumps(flow_def), encoding="utf-8")
            be = type("_Be", (), {"publish": lambda self, *a: None})()
            result = flow_cmd.flow_run(be, {"flow_path": str(flow_file)})
            self.assertEqual(result["summary"]["ok_count"],
                             result["summary"]["total"])
            self.assertTrue(
                str(result["preview"]["data_url"]).startswith("data:image/jpeg"))

    def test_run_without_image_and_empty_loader_path_rejected(self):
        """未传 image 且流程读图节点无 path：bad_args 提示先选图。"""
        from xccv.bridge.errors import BridgeError
        from xccv.bridge.handlers import flow as flow_cmd

        with tempfile.TemporaryDirectory() as td:
            flow_file = Path(td) / "流程.json"
            flow_file.write_text(json.dumps(_invert_flow()), encoding="utf-8")
            be = type("_Be", (), {"publish": lambda self, *a: None})()
            with self.assertRaises(BridgeError) as ctx:
                flow_cmd.flow_run(be, {"flow_path": str(flow_file)})
            self.assertEqual(ctx.exception.code, "bad_args")
            self.assertIn("读入图片", str(ctx.exception))


class _CanvasBackend:
    """Minimal backend recording every published event."""

    def __init__(self):
        self.events = []

    def publish(self, event, data):
        self.events.append((event, data))


class CanvasBridgeTest(unittest.TestCase):
    """Actions of the legacy canvas page (flow.canvas -> flow.canvas_event)."""

    def setUp(self):
        from xccv.bridge.errors import BridgeError
        from xccv.bridge.handlers import flow as flow_cmd

        self.flow_cmd = flow_cmd
        self.bridge_error = BridgeError
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _act(self, backend, **args):
        result = self.flow_cmd.flow_canvas(backend, args)
        events = [data for event, data in backend.events
                  if event == "flow.canvas_event"]
        backend.events.clear()
        return result, events

    def test_command_registered_and_unknown_action(self):
        from xccv.bridge import catalog

        self.assertEqual(catalog.get("flow.canvas").required, ("action",))
        with self.assertRaises(self.bridge_error) as ctx:
            self.flow_cmd.flow_canvas(_CanvasBackend(), {"action": "no_such_action"})
        self.assertEqual(ctx.exception.code, "bad_args")

    def test_handshake_sends_texts_before_library(self):
        backend = _CanvasBackend()
        result, events = self._act(backend, action="js_ready")
        self.assertTrue(result["ok"])
        # 词表先到：页面建节点库时即可翻译标题/端口/控件标签，避免中文回流。
        self.assertEqual([e["event"] for e in events],
                         ["i18n", "node_library"])
        self.assertIsInstance(events[0]["table"], dict)
        self.assertIsInstance(events[0]["reverse"], dict)

    def test_new_then_save_uses_current_file(self):
        backend = _CanvasBackend()
        target = self.root / "flow.json"
        result, events = self._act(backend, action="new", path=str(target))
        self.assertTrue(result["ok"])
        self.assertEqual([e["event"] for e in events], ["loaded"])
        self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["nodes"], [])
        flow = _invert_flow()
        result, events = self._act(backend, action="save_json", flow=flow)
        self.assertTrue(result["ok"])
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), flow)
        self.assertEqual(events[-1]["event"], "status")
        # One bridge per backend: the current file survives across actions
        self.assertEqual(backend._flow_canvas_bridge.current_path, target)

    def test_save_asks_for_path_then_uses_stashed_flow(self):
        backend = _CanvasBackend()
        flow = _invert_flow()
        result, events = self._act(backend, action="save_json", flow=flow)
        self.assertTrue(result["ok"])
        self.assertEqual(events, [{"event": "need_save_path", "kind": "json",
                                   "name": "flow.json"}])
        target = self.root / "picked" / "a.json"
        target.parent.mkdir()
        result, _events = self._act(backend, action="save_json", path=str(target))
        self.assertTrue(result["ok"])
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), flow)

    def test_open_missing_file_reports_status(self):
        from xccv.i18n import tr

        backend = _CanvasBackend()
        result, events = self._act(backend, action="open",
                                   path=str(self.root / "missing.json"))
        self.assertFalse(result["ok"])
        self.assertEqual(events[-1]["event"], "status")
        self.assertIn(tr("操作失败"), events[-1]["text"])

    def test_pack_reports_problems_without_file(self):
        backend = _CanvasBackend()
        legacy = {"last_node_id": 1, "last_link_id": 0, "links": [],
                  "nodes": [{"id": 1, "type": "xccv/model_detection",
                             "properties": {"model_file": ""}}]}
        result, events = self._act(backend, action="save_xvap", flow=legacy)
        self.assertFalse(result["ok"])
        self.assertEqual([e["event"] for e in events], ["problems", "status"])
        self.assertTrue(events[0]["problems"])
        self.assertFalse(list(self.root.glob("*.xvap")))

    def test_pack_asks_for_path_then_writes_package(self):
        backend = _CanvasBackend()
        result, events = self._act(backend, action="save_xvap", flow=_invert_flow())
        self.assertTrue(result["ok"])
        self.assertEqual([e["event"] for e in events], ["need_save_path"])
        self.assertEqual(events[0]["kind"], "xvap")
        target = self.root / "packed.xvap"
        result, events = self._act(backend, action="save_xvap", path=str(target))
        self.assertTrue(result["ok"])
        self.assertTrue(target.is_file())
        self.assertEqual(events[-1]["event"], "status")

    def test_pick_image_sends_data_url(self):
        img = _write_image(self.root / "img.jpg")
        backend = _CanvasBackend()
        _result, events = self._act(backend, action="pick_image", node_id=5,
                                    path=str(img))
        self.assertEqual(events[-1]["event"], "image_for_regions")
        self.assertEqual(events[-1]["node_id"], 5)
        self.assertTrue(events[-1]["data_url"].startswith("data:image/jpeg;base64,"))

    def test_run_snapshot_and_rerun(self):
        img = _write_image(self.root / "run.jpg")
        flow = _invert_flow()
        flow["nodes"][0]["properties"]["path"] = str(img)
        backend = _CanvasBackend()
        result, events = self._act(backend, action="run_to_node", flow=flow,
                                   node_id=2)
        self.assertTrue(result["ok"])
        self.assertEqual(events[-1]["event"], "run_result")
        self.assertEqual(events[-1]["ok_count"], events[-1]["total"])
        self.assertTrue(events[-1]["status"])
        _result, events = self._act(backend, action="get_snapshot", node_id=2)
        self.assertEqual(events[-1]["event"], "snapshot")
        _result, events = self._act(backend, action="rerun_node", node_id=2)
        self.assertEqual(events[-1]["event"], "run_result")

    def test_templates_list(self):
        backend = _CanvasBackend()
        _result, events = self._act(backend, action="templates")
        self.assertEqual(events[-1]["event"], "templates")
        self.assertTrue(events[-1]["items"])


class LegacyCanvasPageTest(unittest.TestCase):
    """旧版流程画布页按钮事件走脚本绑定（生产壳 CSP 拦截内联事件属性）。"""

    HTML = REPO / "xccv" / "modeltools" / "web" / "index.html"

    def test_no_inline_event_attributes(self):
        import re

        pattern = re.compile(
            r"\son(?:click|change|input|keydown|keyup|mousedown|mouseup|"
            r"pointerdown|pointerup|contextmenu|dblclick|submit|focus|blur)"
            r"\s*=\s*[\"']", re.I)
        pages = [self.HTML] + sorted(
            (REPO / "xccv" / "defectgen" / "web").glob("*.html"))
        for page in pages:
            text = page.read_text(encoding="utf-8")
            self.assertEqual(pattern.findall(text), [],
                             f"{page}: 内联事件属性会被生产壳 CSP 拦截")

    def test_buttons_bound_in_script(self):
        text = self.HTML.read_text(encoding="utf-8")
        for marker in ('data-flow-act="new"', 'data-flow-tab="ai"',
                       'data-flow-cmd="save_json"',
                       'data-flow-cmd="toggle_logs"', "bindFlowButtons"):
            self.assertIn(marker, text)
        self.assertIn('addEventListener("click"', text)

    def test_litegraph_load_no_eval(self):
        """LiteGraph 加载期节点注册不得用 Function()（生产壳 CSP script-src 'self'）。"""
        lg = (REPO / "xccv" / "modeltools" / "web" / "litegraph.js").read_text(encoding="utf-8")
        self.assertNotIn("Function(ctor_code)", lg)
        self.assertNotIn("Function(code)", lg)
        self.assertRegex(lg, r"allow_scripts\s*=\s*false|allow_scripts:\s*false")


class FlowWebRobustnessTest(unittest.TestCase):
    def test_new_flow_same_second_no_overwrite(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with mock.patch.object(flow_web.time, "strftime",
                                   return_value="20260101_000000"):
                p1 = flow_web.new_flow_json(root)
                p2 = flow_web.new_flow_json(root)
            self.assertNotEqual(p1, p2)
            self.assertTrue(p1.is_file() and p2.is_file())

    def test_pack_flow_backs_up_existing_package(self):
        from unittest import mock

        from xccv.modeltools import flow_shared

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            flow = _invert_flow()
            fp = root / "流程.json"
            fp.write_text(json.dumps(flow, ensure_ascii=False), encoding="utf-8")
            with mock.patch.object(flow_shared, "validate_flow_for_pack",
                                   return_value=[]):
                r1 = flow_web.pack_flow(fp, flow)
                self.assertTrue(r1["ok"])
                xvap = Path(r1["path"])
                xvap.write_bytes(b"OLD")
                r2 = flow_web.pack_flow(fp, flow)
            self.assertTrue(r2["ok"])
            bak = xvap.with_name(xvap.name + ".bak")
            self.assertTrue(bak.is_file())
            self.assertEqual(bak.read_bytes(), b"OLD")


if __name__ == "__main__":
    unittest.main()
