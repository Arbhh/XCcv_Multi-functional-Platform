"""桥后端扩展命令回归：目录登记、部署、模型工具、数据网格与实验对比。

纯后端单测：无 GUI、无真实服务/子进程；HTTP 与 subprocess 全部用替身，
覆盖无服务时的结构化降级与预览只读/显式执行口径。
"""

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from xccv.bridge import BridgeBackend, catalog
from xccv.bridge.errors import BridgeError
from xccv.bridge.handlers import compare as compare_cmd
from xccv.bridge.handlers import dataset_grid as grid_cmd
from xccv.bridge.handlers import deploy as deploy_cmd
from xccv.bridge.handlers import modeltools as tools_cmd
from xccv.jobs import JobRunner
from xccv.service.config import ServiceConfig

CMD_NAMES = (
    "deploy.status", "deploy.start", "deploy.stop", "deploy.config",
    "deploy.regen_key", "deploy.apis", "deploy.metrics", "deploy.models",
    "deploy.model_load", "deploy.model_unload", "deploy.consistency",
    "deploy.csharp", "deploy.open_window", "tools.state", "tools.prune",
    "tools.export", "tools.cancel", "tools.dataop", "tools.open_window",
    "dataset.grid", "compare.data", "training.open_compare_window",
)


class _Session:
    def add_status_listener(self, fn):
        return lambda: None

    def call(self, cmd, **args):
        return {}


class _Resp:
    def __init__(self, status_code=200, body=None, text=""):
        self.status_code = status_code
        self._body = {} if body is None else body
        self.text = text or json.dumps(self._body, ensure_ascii=False)

    def json(self):
        return self._body

    def raise_for_status(self):
        if not 200 <= self.status_code < 300:
            raise RuntimeError(f"HTTP {self.status_code}")


class _Handle:
    def __init__(self, pid=4242):
        self.pid = pid
        self.exited = threading.Event()
        self.stderr_tail = []

    def send_stop(self):
        return True

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0

    def terminate(self):
        pass

    def kill(self):
        pass


class _Be:
    def __init__(self):
        self.runner = mock.Mock()
        self.events = []

    def publish(self, name, data):
        self.events.append((name, data))


class CatalogTest(unittest.TestCase):
    def test_commands_registered_with_gui_flags(self):
        for name in CMD_NAMES:
            spec = catalog.get(name)
            self.assertIsNotNone(spec, name)
            self.assertIsNotNone(catalog.handler(name), name)
        for name in ("deploy.open_window", "tools.open_window",
                     "training.open_compare_window"):
            self.assertTrue(catalog.get(name).gui, name)
        self.assertEqual(catalog.get("dataset.grid").required, ("dataset_dir",))
        self.assertEqual(catalog.get("tools.prune").required, ("mode", "ratio"))
        self.assertEqual(catalog.get("deploy.config").required, ("host", "port"))

    def test_gui_handlers_degrade_without_host_hook(self):
        be = BridgeBackend(runner=JobRunner(mem_limit_mb=0), session=_Session())
        calls = [
            ("deploy.open_window", {"view": "service"}),
            ("tools.open_window", {"tool": "prune"}),
            ("training.open_compare_window", {"project": "p", "run_dirs": ["r"]}),
        ]
        try:
            for name, args in calls:
                box = {}
                done = threading.Event()

                def respond(env, box=box, done=done):
                    box["env"] = env
                    done.set()

                be.handle("r", name, args, respond)
                self.assertTrue(done.wait(5))
                self.assertFalse(box["env"]["ok"])
                self.assertEqual(box["env"]["error"]["code"], "unsupported")
        finally:
            be.shutdown()


class GridTest(unittest.TestCase):
    def test_scan_filter_badges_and_missing_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a.jpg").write_bytes(b"x")
            (root / "a.json").write_text(json.dumps({
                "shapes": [{"label": "scratch"}]}), encoding="utf-8")
            (root / "b.png").write_bytes(b"x")
            (root / "OK").mkdir()
            (root / "OK" / "c.jpg").write_bytes(b"x")
            (root / "OK" / "c.json").write_text(json.dumps({"shapes": []}),
                                                encoding="utf-8")
            (root / "d.jpg").write_bytes(b"x")
            (root / "d.json").write_text(json.dumps({
                "shapes": [{"label": "__ignore__"}]}), encoding="utf-8")
            be = _Be()
            result = grid_cmd.dataset_grid(be, {"dataset_dir": str(root)})
            self.assertEqual(result["total"], 4)
            self.assertEqual(result["visible"], 4)
            self.assertEqual(result["labels"], ["scratch"])
            by_file = {e["file"]: e for e in result["entries"]}
            self.assertEqual(by_file["a.jpg"]["state"], "labeled")
            self.assertEqual(by_file["b.png"]["state"], "unlabeled")
            self.assertEqual(by_file["c.jpg"]["state"], "clean")
            self.assertTrue(by_file["c.jpg"]["is_ok"])
            self.assertEqual(by_file["c.jpg"]["badge"], "[OK]")
            self.assertEqual(by_file["d.jpg"]["n_ignore"], 1)
            only_ok = grid_cmd.dataset_grid(be, {"dataset_dir": str(root),
                                                 "only_ok": True})
            self.assertEqual(only_ok["visible"], 1)
            unlabeled = grid_cmd.dataset_grid(be, {"dataset_dir": str(root),
                                                   "only_unlabeled": True})
            self.assertEqual(unlabeled["visible"], 1)
            ignored = grid_cmd.dataset_grid(be, {"dataset_dir": str(root),
                                                 "only_ignore": True})
            self.assertEqual(ignored["visible"], 1)
            labeled = grid_cmd.dataset_grid(be, {"dataset_dir": str(root),
                                                 "label": "scratch"})
            self.assertEqual(labeled["visible"], 1)
        missing = grid_cmd.dataset_grid(_Be(), {"dataset_dir": str(REPO / "no-such")})
        self.assertTrue(missing["error"])
        self.assertEqual(missing["total"], 0)
        with self.assertRaises(BridgeError):
            grid_cmd.dataset_grid(_Be(), {})


class CompareTest(unittest.TestCase):
    def test_records_colors_and_fingerprint_warnings(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dataset = root / "dataset"
            dataset.mkdir()
            runs = []
            for i, fp in enumerate(("v2:same", "old-format")):
                run = root / f"2026010{i}_120000_yolo11n"
                run.mkdir()
                (run / "metrics.json").write_text(json.dumps({
                    "status": "completed", "duration_sec": 65 + i,
                    "config": {"model_name": "yolo11n", "epochs": 10 + i},
                    "final": {"map50": 0.5 + i},
                    "history": [{"epoch": 1, "train_loss": 1.0}],
                    "confusion_matrix": [[2, 0], [0, 3]],
                    "classes": ["a", "b"],
                    "dataset_fingerprint": fp,
                }, ensure_ascii=False), encoding="utf-8")
                runs.append(str(run))
            project = SimpleNamespace(name="p", dataset_dir=str(dataset),
                                      model_dir=str(root))
            with mock.patch.object(compare_cmd, "load_project", return_value=project):
                data = compare_cmd.compare_data(_Be(), {
                    "project": "p", "run_dirs": runs})
            self.assertEqual(data["project"], "p")
            self.assertEqual(len(data["records"]), 2)
            self.assertNotEqual(data["records"][0]["color"],
                                data["records"][1]["color"])
            self.assertEqual(data["records"][0]["final"]["map50"], 0.5)
            self.assertEqual(data["records"][0]["duration_text"], "1分05秒")
            self.assertEqual(data["records"][1]["status"], "completed")
            self.assertEqual(data["records"][0]["classes"], ["a", "b"])
            self.assertTrue(any("旧口径" in w for w in data["warnings"]))
            self.assertTrue(any("不同版本" in w for w in data["warnings"]))
            missing = str(root / "empty")
            Path(missing).mkdir()
            with mock.patch.object(compare_cmd, "load_project", return_value=project):
                data = compare_cmd.compare_data(_Be(), {
                    "project": "p", "run_dirs": runs + [missing]})
            self.assertTrue(any("目录为空" in w for w in data["warnings"]))
        with self.assertRaises(BridgeError):
            compare_cmd.compare_data(_Be(), {"project": "p", "run_dirs": []})


class ToolsTest(unittest.TestCase):
    def test_prune_job_events_and_state(self):
        be = _Be()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            project = SimpleNamespace(
                name="p", dataset_dir=str(root), model_dir=str(root),
                task="detection", model_name="yolo11n", augment_ops={})
            be.runner.spawn.side_effect = lambda kind, cmd, **kw: (
                _Handle() if kw.get("name") == "prune" else None)
            # YOLO 剪枝默认关闭（前置拦截）；本用例只验作业管路，按既有
            # 环境变量开关打开（XCCV_YOLO_PRUNE=1）放行
            with mock.patch("xccv.training.project.load_project",
                            return_value=project), \
                    mock.patch.dict("os.environ", {"XCCV_YOLO_PRUNE": "1"}):
                out = tools_cmd.tools_prune(be, {"mode": "pre", "ratio": 0.3,
                                                 "project": "p"})
            self.assertTrue(out["started"])
            kind, cmd = be.runner.spawn.call_args.args
            self.assertEqual(kind, "prune")
            self.assertIn("xccv.engine.prune_worker", cmd)
            self.assertIn("--mode", cmd)
            self.assertIn("--ratio", cmd)
            self.assertTrue((root / "pruned").is_dir())
            job = be._tools_job
            job._on_event({"event": "progress", "frac": 0.5, "text": "扫描"})
            self.assertEqual(tools_cmd.tools_state(be, {}), {
                "running": True, "kind": "prune", "frac": 0.5,
                "text": "扫描", "result": "", "error": ""})
            job._on_event({"event": "done", "ok": True, "message": "完成",
                           "metrics": {"dst": "x"}})
            names = [n for n, _ in be.events]
            self.assertIn("tools.progress", names)
            self.assertIn("tools.done", names)
            self.assertTrue(tools_cmd.tools_cancel(be, {"kind": "prune"})["cancelled"])

    def test_export_backend_mapping(self):
        be = _Be()
        be.runner.spawn.return_value = _Handle()
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "best.pt"
            src.write_bytes(b"x")
            out = tools_cmd.tools_export(be, {
                "backend": "engine", "src": str(src),
                "dst": str(Path(td) / "out.engine"), "imgsz": "640", "half": True})
            self.assertTrue(out["started"])
            kind, cmd = be.runner.spawn.call_args.args
            self.assertEqual(kind, "export")
            self.assertIn("xccv.jobs.workers.export_worker", cmd)
            self.assertEqual(cmd[cmd.index("--backend") + 1], "trt")
        with self.assertRaises(BridgeError):
            tools_cmd.tools_export(be, {"backend": "bad", "src": "x",
                                        "dst": "y", "imgsz": "640"})

    def test_dataop_preview_is_read_only_and_apply_uses_plan(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a.jpg").write_bytes(b"x")
            json_file = root / "a.json"
            json_file.write_text(json.dumps({
                "shapes": [{"label": "old"}]}), encoding="utf-8")
            be = _Be()
            args = {"tool": "label_replace", "action": "preview",
                    "args": {"src": str(root), "old": "old", "new": "new"}}
            preview = tools_cmd.tools_dataop(be, args)
            self.assertTrue(preview["ok"])
            self.assertEqual(preview["count"], 1)
            self.assertEqual(preview["rows"][0]["hits"], [[0, "old", "new"]])
            self.assertIn("old", json_file.read_text(encoding="utf-8"))
            apply_args = dict(args, action="apply")
            with self.assertRaises(BridgeError):
                tools_cmd.tools_dataop(be, apply_args)   # 缺显式 confirm 拒绝破坏性执行
            self.assertIn("old", json_file.read_text(encoding="utf-8"))
            applied = tools_cmd.tools_dataop(be, {
                "tool": "label_replace", "action": "apply",
                "args": dict(args["args"], confirm=True)})
            self.assertTrue(applied["ok"])
            self.assertEqual(applied["result"]["shapes"], 1)
            self.assertIn("new", json_file.read_text(encoding="utf-8"))
            estimate = tools_cmd.tools_dataop(be, {
                "tool": "label_replace", "action": "estimate",
                "args": {"src": str(root), "old": "new", "new": "old"}})
            self.assertEqual(estimate["result"]["count"], 1)
        with self.assertRaises(BridgeError):
            tools_cmd.tools_dataop(_Be(), {"tool": "unknown", "action": "preview"})


class DeployTest(unittest.TestCase):
    def setUp(self):
        self.be = _Be()
        self.cfg = ServiceConfig(host="127.0.0.1", port=8600, api_key="key")
        self._load = mock.patch.object(deploy_cmd, "_load_cfg",
                                       return_value=(self.cfg, ""))
        self._load.start()
        self.addCleanup(self._load.stop)
        self._probe = mock.patch.object(deploy_cmd, "_probe_health",
                                        return_value=(False, None))
        self.probe = self._probe.start()
        self.addCleanup(self._probe.stop)

    def test_status_without_service_is_structured(self):
        data = deploy_cmd.deploy_status(self.be, {})
        self.assertEqual(data["status"], "stopped")
        self.assertEqual(data["base_url"], "http://127.0.0.1:8600")
        self.assertEqual(data["api_key"], "key")
        self.assertFalse(data["island_enabled"] in (None, ""))
        self.assertIsNone(data["health"])
        self.assertEqual(data["gpu_line"], "")

    def test_status_running_uses_health_and_gpu(self):
        self.probe.return_value = (True, {"status": "ok",
                                           "gpu": {"free_mb": 20, "total_mb": 100}})
        with mock.patch.object(deploy_cmd, "_gpu_fields",
                               return_value=("GPU：P0", 12, "80 / 100 MB")):
            data = deploy_cmd.deploy_status(self.be, {})
        self.assertEqual(data["status"], "running")
        self.assertEqual(data["gpu_pct"], 12)
        self.assertEqual(data["gpu_text"], "80 / 100 MB")
        self.assertEqual(data["health"]["status"], "ok")

    def test_config_and_regen_key(self):
        with mock.patch.object(deploy_cmd, "save_config") as save:
            data = deploy_cmd.deploy_config(self.be, {"host": "0.0.0.0", "port": 9000})
            self.assertTrue(data["ok"])
            self.assertIn("注意", data["message"])
            self.assertEqual(self.cfg.host, "0.0.0.0")
            self.assertEqual(self.cfg.port, 9000)
            self.assertTrue(save.called)
            key = deploy_cmd.deploy_regen_key(self.be, {})["api_key"]
        self.assertEqual(len(key), 32)
        self.assertNotEqual(key, "key")
        with self.assertRaises(BridgeError):
            deploy_cmd.deploy_config(self.be, {"host": "127.0.0.1", "port": 0})

    def test_start_and_stop_use_subprocess_and_shutdown(self):
        proc = _Handle()
        with mock.patch.object(deploy_cmd, "_port_in_use", return_value=False), \
                mock.patch.object(deploy_cmd.subprocess, "Popen",
                                  return_value=proc) as popen, \
                mock.patch.object(deploy_cmd, "save_config"), \
                mock.patch("xccv.app_paths.engine_python", return_value="python"):
            out = deploy_cmd.deploy_start(self.be, {"host": "127.0.0.1", "port": 8600})
            self.assertTrue(out["ok"])
            cmd = popen.call_args.args[0]
            self.assertIn("-c", cmd)
            self.assertIn("--port", cmd)
            self.assertEqual(deploy_cmd.deploy_status(self.be, {})["status"], "starting")
            busy = deploy_cmd.deploy_start(self.be, {"port": 8600})
            self.assertFalse(busy["ok"])
        self.probe.return_value = (True, {"status": "ok"})
        answers = iter([(True, {"status": "ok"})])
        with mock.patch.object(deploy_cmd, "_request", return_value=_Resp()) as req, \
                mock.patch.object(deploy_cmd.time, "sleep"), \
                mock.patch.object(deploy_cmd, "_STOP_GRACE_S", 0.2), \
                mock.patch.object(deploy_cmd, "kill_process_tree") as kill_tree:
            proc.poll = mock.Mock(return_value=None)
            self.probe.side_effect = lambda *a, **kw: next(answers, (False, None))
            out = deploy_cmd.deploy_stop(self.be, {})
            self.assertTrue(out["ok"])
            self.assertTrue(req.called)
            self.assertTrue(kill_tree.called)
        self.probe.side_effect = None
        self.probe.return_value = (False, None)

    def test_apis_metrics_and_models(self):
        self.probe.return_value = (True, {"status": "ok"})
        spec = _Resp(body={"paths": {"/v1/health": {"get": {}},
                                     "/v1/models/load": {"post": {}}}})
        with mock.patch.object(deploy_cmd, "_request", return_value=spec):
            apis = deploy_cmd.deploy_apis(self.be, {})
            self.assertEqual(len(apis["api_list"]), 2)
            self.assertIn("/v1/models/load", apis["api_list"][1])
        with mock.patch.object(deploy_cmd, "_request",
                               return_value=_Resp(text="x" * (20 * 1024 + 10))):
            metrics = deploy_cmd.deploy_metrics(self.be, {})
            self.assertEqual(len(metrics["text"]), 20 * 1024)
        with mock.patch.object(deploy_cmd, "_request", return_value=_Resp(body={
                "models": [{"model_id": "m1", "alias": "a", "task": "detection",
                            "device": "cpu", "path": "best.pt"}], "flows": []})):
            models = deploy_cmd.deploy_models(self.be, {})
            self.assertTrue(models["running"])
            self.assertEqual(models["models"][0]["kind"], "model")
        self.probe.return_value = (False, None)
        self.assertFalse(deploy_cmd.deploy_models(self.be, {})["running"])

    def test_model_load_unload_routes(self):
        self.probe.return_value = (True, {})
        with tempfile.TemporaryDirectory() as td:
            weight = Path(td) / "best.pt"
            weight.write_bytes(b"x")
            with mock.patch.object(deploy_cmd, "_request",
                                   return_value=_Resp(body={"model_id": "m1"})) as req:
                out = deploy_cmd.deploy_model_load(self.be, {"path": str(weight)})
                self.assertEqual(out["model_id"], "m1")
                self.assertEqual(req.call_args.args[0].endswith("/v1/models/load"), True)
            flow = Path(td) / "f.xvap"
            flow.write_bytes(b"x")
            with mock.patch.object(deploy_cmd, "_request",
                                   return_value=_Resp(body={"flow_id": "f1"})) as req:
                out = deploy_cmd.deploy_model_load(self.be, {"path": str(flow)})
                self.assertEqual(out["model_id"], "f1")
                self.assertTrue(req.call_args.args[0].endswith("/v1/flows/load"))
        with mock.patch.object(deploy_cmd, "_request", return_value=_Resp(body={"ok": True})):
            out = deploy_cmd.deploy_model_unload(self.be, {"id": "m1", "kind": "flow"})
            self.assertTrue(out["ok"])

    def test_consistency_compare_tolerances(self):
        left = {"detections": [{"label": "a", "score": 0.5,
                                "bbox": [0, 0, 10, 10]}]}
        same = {"detections": [{"label": "a", "score": 0.51,
                                "bbox": [0, 0, 10, 10]}]}
        self.assertTrue(deploy_cmd.compare_results(left, same)["consistent"])
        shifted = {"detections": [{"label": "a", "score": 0.9,
                                   "bbox": [0, 0, 10, 10]}]}
        out = deploy_cmd.compare_results(left, shifted)
        self.assertFalse(out["consistent"])
        self.assertTrue(any("分数差" in d for d in out["details"]))

    def test_csharp_without_service(self):
        with mock.patch.object(deploy_cmd, "_port_in_use", return_value=False):
            out = deploy_cmd.deploy_csharp(self.be, {})
        self.assertFalse(out["ok"])
        if deploy_cmd.IS_WINDOWS:
            self.assertIn("未运行", out["message"])
        else:
            # 非 Windows 先命中平台守卫文案（C# 测试平台仅支持 Windows）
            self.assertIn("仅支持 Windows", out["message"])


if __name__ == "__main__":
    unittest.main()
