"""回归测试：生命周期竞态、数据边界与前端契约。"""

from __future__ import annotations

import json
import queue
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


class InferSessionStaleExitTest(unittest.TestCase):
    def test_stale_exit_does_not_clear_new_session(self):
        from xccv.sessions import infer as infer_mod

        class _Handle:
            def __init__(self):
                self.exited = threading.Event()
                self.stderr_tail = []

        session = infer_mod.InferSession(runner=object())
        old, new = _Handle(), _Handle()
        new_q = queue.Queue()
        session._handle, session._writer = new, new_q
        session.info = {"path": "new.onnx"}
        session._on_exit(old, 1)
        self.assertIs(session._handle, new)
        self.assertIs(session._writer, new_q)
        self.assertEqual(session.info, {"path": "new.onnx"})
        self.assertTrue(new_q.empty())

    def test_stale_event_ignored(self):
        from xccv.sessions import infer as infer_mod

        class _Handle:
            exited = threading.Event()

        session = infer_mod.InferSession(runner=object())
        current, old = _Handle(), _Handle()
        session._handle = current
        seen = []
        session._emit_status = lambda text, frac: seen.append(text)
        session._on_event({"event": "error", "message": "old"}, old)
        self.assertEqual(seen, [])
        session._on_event({"event": "error", "message": "cur"}, current)
        self.assertEqual(seen, ["cur"])


class ModelManagerUnloadRaceTest(unittest.TestCase):
    def _manager_with_blocking_model(self):
        from xccv.service.core.model_manager import ModelEntry, ModelManager

        entered, release = threading.Event(), threading.Event()

        class _Model:
            def __init__(self):
                self.score_semantics = {}

            def predict(self, image, conf=0.25, iou=0.2):
                entered.set()
                release.wait(3.0)
                return SimpleNamespace(labels=[0], scores=[0.9],
                                       boxes=[[1, 1, 5, 5]], masks=None,
                                       probs=None, texts=None)

        mgr = ModelManager(max_loaded=2)
        entry = ModelEntry(
            model_id="m1", alias="a", path="p", model=_Model(), task="detection",
            classes=["x"], device="cpu", loaded_at=1.0, last_used=1.0)
        mgr._entries["m1"] = entry
        return mgr, entry, entered, release

    def test_unload_waits_for_inflight_and_rejects_new_infer(self):
        from xccv.service.core.model_manager import ModelNotFound

        mgr, entry, entered, release = self._manager_with_blocking_model()
        result = {}
        img = np.zeros((8, 8, 3), np.uint8)

        def _run():
            try:
                result["out"] = mgr.infer("m1", img, 0.25, 0.2)
            except Exception as exc:  # noqa: BLE001
                result["err"] = exc

        th = threading.Thread(target=_run)
        th.start()
        self.assertTrue(entered.wait(2.0))
        unloaded = {}
        uth = threading.Thread(
            target=lambda: unloaded.setdefault("ok", mgr.unload("m1")))
        uth.start()
        time.sleep(0.1)
        self.assertTrue(entry.retired)
        self.assertNotIn("ok", unloaded, "unload 不应抢跑删除推理中模型")
        release.set()
        th.join(3.0)
        uth.join(3.0)
        self.assertNotIn("err", result)
        self.assertTrue(unloaded.get("ok"))
        self.assertFalse(hasattr(entry, "model"))
        with self.assertRaises(ModelNotFound):
            mgr.infer("m1", img, 0.25, 0.2)

    def test_new_entry_last_used_initialized(self):
        from xccv.service.core.model_manager import ModelEntry, ModelManager

        mgr = ModelManager(max_loaded=1)
        self.assertNotEqual(ModelEntry.__dataclass_fields__["last_used"].default,
                            None)
        # 通过 load 路径校验 last_used 与 loaded_at 同步（桩 registry）
        fake = SimpleNamespace(
            task=SimpleNamespace(value="classification"), classes=["a"],
            device="cpu", train_input=0, meta={},
            score_semantics={}, parameters=lambda: [])
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "m.pt"
            src.write_bytes(b"x")
            with mock.patch("xccv.engine.models.registry.load_model",
                            return_value=fake):
                entry = mgr.load(src, device="cpu")
        self.assertGreater(entry.last_used, 0.0)
        self.assertEqual(entry.last_used, entry.loaded_at)

    def test_concurrent_loads_serialized_and_semantics_snapshot(self):
        from typing import ClassVar

        from xccv.service.core.model_manager import ModelManager

        active, peak, lock = [0], [0], threading.Lock()

        class _Fake:
            task = SimpleNamespace(value="classification")
            classes: ClassVar = ["a"]
            device = "cpu"
            train_input = 0
            meta: ClassVar = {}
            score_semantics: ClassVar = {"key": "conf"}

            def parameters(self):
                return []

        def _fake_load(path, device="auto"):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.15)
            with lock:
                active[0] -= 1
            return _Fake()

        mgr = ModelManager(max_loaded=1)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = [root / "a.pt", root / "b.pt"]
            for p in paths:
                p.write_bytes(b"x")
            with mock.patch("xccv.engine.models.registry.load_model",
                            side_effect=_fake_load):
                threads = [threading.Thread(
                    target=lambda p=p: mgr.load(p, device="cpu", alias=p.stem))
                    for p in paths]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(5.0)
            self.assertEqual(peak[0], 1, "并发加载必须串行，不得叠加峰值")
            self.assertLessEqual(len(mgr._entries), 1)
            only = list(mgr._entries.values())[0]
            self.assertEqual(only.score_semantics, {"key": "conf"})
            self.assertTrue(mgr.unload(only.model_id))
            self.assertFalse(hasattr(only, "model"))
            self.assertEqual(only.score_semantics, {"key": "conf"},
                             "卸载后 score_semantics 快照仍可读（响应竞态加固）")


class TrainLockCorruptTest(unittest.TestCase):
    def test_old_corrupt_lock_reclaimed_and_fresh_kept(self):
        from xccv.training import train_lock

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "train.lock"
            with mock.patch.object(train_lock, "_lock_path", return_value=path):
                path.write_text("{broken", encoding="utf-8")
                old = time.time() - 10
                import os

                os.utime(path, (old, old))
                self.assertIsNone(train_lock.acquire("p"))
                self.assertTrue(path.exists())
                train_lock.release()
                path.write_text("", encoding="utf-8")
                holder = train_lock.acquire("p2")
                self.assertIsNotNone(holder)
                self.assertEqual(holder.get("pid"), 0)

    def test_bind_pid_atomic_valid_json(self):
        from xccv.training import train_lock

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "train.lock"
            with mock.patch.object(train_lock, "_lock_path", return_value=path):
                self.assertIsNone(train_lock.acquire("p"))
                train_lock.bind_pid(4321)
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(data["pid"], 4321)
                self.assertEqual(data["train_pid"], 4321)
                self.assertEqual(list(Path(td).glob("*.tmp")), [])
                train_lock.release(4321)


class TrainJobIdentityTest(unittest.TestCase):
    def test_train_exit_only_clears_own_job(self):
        from xccv.bridge.handlers import training as training_cmd

        be = SimpleNamespace(_train_job=None, publish=lambda *a: None)
        project = SimpleNamespace(name="p")
        other = SimpleNamespace(name="o")
        job = training_cmd._TrainJob(be, project, Path("run"))
        job.handle = SimpleNamespace(stderr_tail=[], exited=threading.Event())
        job._result = (True, "")
        be._train_job = other
        with mock.patch.object(training_cmd.train_lock, "release"):
            job._on_exit(0)
        self.assertIs(be._train_job, other)
        be._train_job = job
        with mock.patch.object(training_cmd.train_lock, "release"):
            job._on_exit(0)
        self.assertIsNone(be._train_job)

    def test_review_exit_only_clears_own_job(self):
        from xccv.bridge.handlers import review as review_cmd

        events = []

        class _BE:
            _review_job = None
            review = None

            def publish(self, name, data):
                events.append((name, data))

        be = _BE()
        other = object()
        be._review_job = other
        job = review_cmd._ReviewJob(be, Path("w"), Path("d"), Path("p"),
                                    0.25, 0.2)
        job.handle = SimpleNamespace(stderr_tail=[])
        job._on_exit(0)
        self.assertIs(be._review_job, other)
        be._review_job = job
        job._on_exit(0)
        self.assertIsNone(be._review_job)


class DeployStopRegenTest(unittest.TestCase):
    def test_external_service_still_alive_reports_failure(self):
        from xccv.bridge.handlers import deploy as deploy_cmd
        from xccv.service.config import ServiceConfig

        be = SimpleNamespace(publish=lambda *a: None)
        cfg = ServiceConfig(api_key="k")
        with mock.patch.object(deploy_cmd, "_probe_health",
                               return_value=(True, {})), \
                mock.patch.object(deploy_cmd, "_request") as req, \
                mock.patch.object(deploy_cmd.time, "sleep"), \
                mock.patch.object(deploy_cmd, "_STOP_GRACE_S", 0.01):
            req.return_value = SimpleNamespace(status_code=200)
            out = deploy_cmd._stop_flow(be, cfg)
        self.assertFalse(out["ok"])
        self.assertEqual(deploy_cmd._state(be).status, "running")

    def test_regen_key_stops_with_old_key_before_rotating(self):
        from xccv.bridge.handlers import deploy as deploy_cmd
        from xccv.service.config import ServiceConfig

        be = SimpleNamespace()
        cfg = ServiceConfig(api_key="old-key")
        seen = {}
        with mock.patch.object(deploy_cmd, "_load_cfg",
                               return_value=(cfg, "")), \
                mock.patch.object(deploy_cmd, "_probe_health",
                                  return_value=(True, {})), \
                mock.patch.object(deploy_cmd, "save_config"), \
                mock.patch.object(deploy_cmd, "_start_flow",
                                  return_value={"ok": True}) as started:
            def _stop(_be, stop_cfg):
                seen["stop_key"] = stop_cfg.api_key
                return {"ok": True}

            with mock.patch.object(deploy_cmd, "_stop_flow",
                                   side_effect=_stop):
                out = deploy_cmd.deploy_regen_key(be, {})
            seen["start_key"] = started.call_args.args[1].api_key
        self.assertTrue(out["ok"])
        self.assertEqual(seen["stop_key"], "old-key")
        self.assertNotEqual(seen["start_key"], "old-key")
        self.assertEqual(out["api_key"], seen["start_key"])


class JobRunnerPumpTest(unittest.TestCase):
    def test_send_line_non_blocking_and_gate_released_with_grandchild(self):
        from xccv.jobs import JobRunner

        runner = JobRunner(mem_limit_mb=0)
        script = (
            "import subprocess, sys;"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(2.0)'],"
            " close_fds=False);"
            "print('{\"event\":\"hello\",\"protocol_version\":1}', flush=True)"
        )
        import os

        with mock.patch.dict(os.environ, {"PYTHONPATH": ""}):
            handle = runner.spawn(
                "pump-test", [sys.executable, "-c", script],
                on_event=lambda _e: None, on_exit=lambda _c: None,
                name="pump-test")
            t0 = time.monotonic()
            self.assertTrue(handle.send_line("x" * 1000))
            self.assertLess(time.monotonic() - t0, 0.5)
            self.assertTrue(handle.exited.wait(1.5),
                            "父进程退出后泵应立即收尾（不被孙进程占住的管道拖住）")
            h2 = runner.spawn(
                "pump-test", [sys.executable, "-c", "pass"], name="pump-test-2")
        self.assertTrue(h2.exited.wait(2.0))
        self.assertFalse(handle.send_line("after-exit"))


class VideoFramesUnknownTotalTest(unittest.TestCase):
    def test_release_and_gray_dhash(self):
        import cv2

        from xccv.engine.dataops import video_frames as vf

        # 灰度帧不崩
        self.assertIsInstance(vf._dhash(np.zeros((16, 16), np.uint8)), int)

        class _BadCap:
            def __init__(self):
                self.released = False

            def isOpened(self):
                return True

            def get(self, prop):
                return 10.0 if prop == cv2.CAP_PROP_FPS else 1

            def read(self):
                raise RuntimeError("decode failed")

            def release(self):
                self.released = True

        cap = _BadCap()
        with tempfile.TemporaryDirectory() as td:
            plan = vf.FramePlan(video=Path(td) / "v.mp4", dst=Path(td) / "out",
                                interval=1)
            with mock.patch.object(cv2, "VideoCapture", return_value=cap), \
                    self.assertRaises(RuntimeError):
                vf.export_frames(plan)
        self.assertTrue(cap.released, "异常路径必须释放 VideoCapture")

    def test_duration_limit_when_frame_count_unknown(self):
        import cv2

        from xccv.engine.dataops import video_frames as vf

        class _Cap:
            def __init__(self):
                self.reads = 0

            def isOpened(self):
                return True

            def get(self, prop):
                return 10.0 if prop == cv2.CAP_PROP_FPS else 0

            def read(self):
                self.reads += 1
                if self.reads > 100:
                    return False, None
                return True, np.zeros((4, 4, 3), np.uint8)

            def release(self):
                pass

        cap = _Cap()
        with tempfile.TemporaryDirectory() as td:
            plan = vf.FramePlan(video=Path(td) / "v.mp4", dst=Path(td) / "out",
                                interval=1, max_duration_s=1.0)
            with mock.patch.object(cv2, "VideoCapture", return_value=cap):
                est = vf.plan_estimate(plan)
                res = vf.export_frames(plan)
            self.assertTrue(est["ok"])
            self.assertEqual(est["estimate"], 10)
            self.assertEqual(res.frames, 10)
            self.assertLessEqual(cap.reads, 11)


class TilingPointLineTest(unittest.TestCase):
    def test_export_decodes_once_and_skips_json_on_encode_failure(self):
        import cv2

        from xccv.engine.dataops import tiling_export as te

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            src.mkdir()
            from xccv.engine.io_utils import imwrite_unicode

            imwrite_unicode(str(src / "a.png"),
                            np.full((32, 32, 3), 120, np.uint8))
            plan = te.plan_tiles(te.scan_dataset_for_tiles(src), tile=16,
                                 overlap=0.0, bg_tile_keep=1.0, root=src)
            self.assertGreaterEqual(len(plan), 4)
            out_dir = root / "out"
            real_imread = te.imread_unicode
            calls = {"n": 0}

            def _counting(path):
                calls["n"] += 1
                return real_imread(path)

            with mock.patch.object(te, "imread_unicode", side_effect=_counting), \
                    mock.patch.object(cv2, "imencode", return_value=(False, None)):
                res = te.export_tiles(plan, out_dir)
            self.assertEqual(calls["n"], 1, "同一源图只应解码一次")
            self.assertEqual(res["images"], 0)
            self.assertEqual(res["jsons"], 0, "编码失败不得写孤儿 JSON")
            self.assertEqual(res.get("skipped_encode"), len(plan))
            self.assertEqual(list(out_dir.glob("*.json")), [])

    def test_point_and_line_shapes_kept(self):
        from xccv.engine.dataops.tiling_export import _clip_shape

        point = {"label": "p", "shape_type": "point", "points": [[15, 25]]}
        out = _clip_shape(point, 100, 100, 10, 20, 0.3)
        self.assertIsNotNone(out)
        self.assertEqual(out["points"], [[5.0, 5.0]])
        outside = {"label": "p", "shape_type": "point", "points": [[1, 1]]}
        self.assertIsNone(_clip_shape(outside, 100, 100, 10, 20, 0.3))
        line = {"label": "l", "shape_type": "line",
                "points": [[5, 5], [15, 25]]}
        out = _clip_shape(line, 100, 100, 10, 20, 0.3)
        self.assertIsNotNone(out)
        self.assertEqual(out["points"], [[-5.0, -15.0], [5.0, 5.0]])


class ResultJsonFiniteTest(unittest.TestCase):
    def test_build_and_save_strict_json(self):
        from xccv.engine.models.prediction import Prediction
        from xccv.engine.result_json import (
            build_flow_result_json,
            build_result_json,
            save_result_json,
        )

        pred = Prediction(labels=[0], scores=[float("nan")],
                          boxes=[[0.0, float("inf"), 10.0, 10.0]])
        payload = build_result_json(task="detection", source={"file": "a.png"},
                                    prediction=pred, classes=["x"])
        text = json.dumps(payload, allow_nan=False)
        self.assertIn('"detections"', text)
        flow = build_flow_result_json(
            source={"file": "a.png"},
            measurements=[{"value": float("inf"), "unit": "px"},
                          {"values": [1.0, float("nan"), 2.0]}])
        json.dumps(flow, allow_nan=False)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "r.json"
            save_result_json(out, payload)
            json.loads(out.read_text(encoding="utf-8"))


class FlowInferSamePathTest(unittest.TestCase):
    def test_case_sensitivity_follows_os(self):
        from xccv.sessions.flow_infer import _same_path

        with mock.patch("os.name", "posix"):
            self.assertFalse(_same_path("/data/A.pt", "/data/a.pt"))
        with mock.patch("os.name", "nt"):
            self.assertTrue(_same_path("/data/A.pt", "/data/a.pt"))


class ToolsDataopContractTest(unittest.TestCase):
    def test_estimate_returns_rows_and_backup_dir_used(self):
        from xccv.bridge.handlers import modeltools as tools_cmd

        be = SimpleNamespace()
        from xccv.engine.dataops import FramePlan

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            frame_plan = FramePlan(video=root, dst=root, interval=1)
            with mock.patch.object(tools_cmd, "_plan", return_value=frame_plan), \
                    mock.patch.object(tools_cmd, "plan_estimate",
                                      return_value={"ok": True, "estimate": 7}):
                res = tools_cmd.tools_dataop(be, {
                    "tool": "video_frames", "action": "estimate",
                    "args": {"src": str(root)}})
            self.assertTrue(res["ok"])
            self.assertEqual(res["count"], 7)
            self.assertEqual(len(res["rows"]), 1)
            backup = root / "bk"
            captured = {}

            def _apply(plan, backup_dir=None):
                captured["backup_dir"] = backup_dir
                return {"deleted": 0}

            with mock.patch.object(tools_cmd, "_plan", return_value=[]), \
                    mock.patch.object(tools_cmd, "apply_delete",
                                      side_effect=_apply):
                res = tools_cmd.tools_dataop(be, {
                    "tool": "label_delete", "action": "apply",
                    "args": {"src": str(root), "backup": True,
                             "backup_dir": str(backup), "confirm": True}})
            self.assertTrue(res["ok"])
            self.assertEqual(captured["backup_dir"], backup)


class BodyLimitStreamingTest(unittest.TestCase):
    def test_chunked_body_over_limit_413(self):
        from fastapi.testclient import TestClient

        from xccv.service.config import ServiceConfig
        from xccv.service.main import create_app

        cfg = ServiceConfig(host="127.0.0.1", port=8611, api_key="k",
                            model_dirs=[], allow_any_path=False,
                            max_upload_mb=1.0)
        client = TestClient(create_app(cfg))

        def _gen():
            chunk = b" " * (128 * 1024)
            for _ in range(10):
                yield chunk

        r = client.post("/v1/flows/load", headers={"X-XCcv-Key": "k"},
                        content=_gen())
        self.assertEqual(r.status_code, 413, r.text)


class TiledUnifiedTest(unittest.TestCase):
    def test_supports_tiled_and_non_detection_fallback(self):
        from xccv.engine import tiled_infer as ti

        self.assertTrue(ti.supports_tiled("detection"))
        self.assertFalse(ti.supports_tiled("segmentation"))
        calls = []

        class _M:
            def predict(self, image, conf=0.25, iou=0.2):
                calls.append((image.shape, conf, iou))
                return SimpleNamespace(labels=[], scores=[], boxes=[])

        img = np.zeros((32, 32, 3), np.uint8)
        with mock.patch.object(ti, "tiled_predict") as tp:
            ti.run_inference(_M(), img, task="segmentation", conf=0.3,
                             iou=0.4, tiled=True)
            tp.assert_not_called()
        self.assertEqual(len(calls), 1)

    def test_two_stage_downscale_and_restore(self):
        from xccv.engine import tiled_infer as ti

        seen = {}

        class _M:
            def predict(self, image, conf=0.25, iou=0.2):
                seen["hw"] = image.shape[:2]
                return SimpleNamespace(labels=[0], scores=[0.9],
                                       boxes=[[10, 10, 20, 20]],
                                       masks=None, probs=None, texts=None)

        img = np.zeros((400, 800, 3), np.uint8)
        pred = ti.run_inference(_M(), img, task="detection", conf=0.25,
                                iou=0.2, max_side=200)
        self.assertEqual(max(seen["hw"]), 200)
        self.assertEqual(pred.boxes[0], [40.0, 40.0, 80.0, 80.0])


class CSharpBatchParseTest(unittest.TestCase):
    def test_parse_batch_accepts_array_and_object(self):
        src = (REPO / "xccv" / "service" / "csharp" /
               "XCcv.Vision.Sdk.cs").read_text(encoding="utf-8")
        self.assertIn('trimmed.StartsWith("[")', src)
        self.assertIn('"results"', src)


class ToolsExportOnnxTest(unittest.TestCase):
    def test_tools_export_accepts_onnx_backend(self):
        from xccv.bridge.errors import BridgeError
        from xccv.bridge.handlers import modeltools as tools_cmd

        captured = {}

        class _Handle:
            pid = 4321

            class exited:
                @staticmethod
                def is_set():
                    return False

        class _Runner:
            def spawn(self, kind, cmd, **kw):
                captured["kind"] = kind
                captured["cmd"] = cmd
                return _Handle()

        be = SimpleNamespace(runner=_Runner(), publish=lambda *a: None)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "best.pt"
            src.write_bytes(b"x")
            out = tools_cmd.tools_export(be, {
                "backend": "onnx", "src": str(src), "dst": "",
                "imgsz": "640", "half": True})
            self.assertTrue(out["started"])
            cmd = captured["cmd"]
            self.assertIn("--backend", cmd)
            self.assertEqual(cmd[cmd.index("--backend") + 1], "onnx")
            self.assertTrue(cmd[cmd.index("--dst") + 1].endswith(".onnx"))
            self.assertEqual(captured["kind"], "export")
            with self.assertRaises(BridgeError):
                tools_cmd.tools_export(be, {
                    "backend": "bad", "src": str(src), "dst": "",
                    "imgsz": "640"})


class HotfixEngineRegressTest(unittest.TestCase):
    """本轮热补丁回归：视频抽帧全量导出 / 原子写并发 / 防环遍历。"""

    def test_video_frames_exports_all_frames(self):
        import cv2

        from xccv.engine.dataops import video_frames as vf

        class _Cap:
            def __init__(self, total=60):
                self.total = total
                self.i = 0
                self.released = False

            def isOpened(self):
                return True

            def get(self, prop):
                return 30.0 if prop == cv2.CAP_PROP_FPS else self.total

            def read(self):
                if self.i >= self.total:
                    return False, None
                self.i += 1
                return True, np.zeros((4, 4, 3), np.uint8)

            def release(self):
                self.released = True

        with tempfile.TemporaryDirectory() as td:
            for kwargs, expected in (({"interval": 1}, 60),
                                     ({"interval": 3}, 20),
                                     ({"target_fps": 5.0}, 10)):
                cap = _Cap()
                plan = vf.FramePlan(video=Path(td) / "v.mp4",
                                    dst=Path(td) / f"out{expected}", **kwargs)
                with mock.patch.object(cv2, "VideoCapture", return_value=cap):
                    res = vf.export_frames(plan)
                self.assertEqual(res.frames, expected, kwargs)
                self.assertTrue(cap.released, "抽帧结束必须释放 VideoCapture")

    def test_atomic_write_concurrent_threads(self):
        from concurrent.futures import ThreadPoolExecutor

        from xccv.engine.io_utils import save_json

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "state.json"

            def _w(i):
                save_json(p, {"i": i})

            with ThreadPoolExecutor(max_workers=8) as ex:
                list(ex.map(_w, range(200)))
            self.assertIn("i", json.loads(p.read_text(encoding="utf-8")))
            self.assertEqual(list(Path(td).glob("*.part")), [])

    def test_iter_files_skips_symlink_loop(self):
        import os

        if os.name != "posix":
            self.skipTest("POSIX symlink loop regression")
        from xccv.engine.io_utils import iter_files

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "sub").mkdir()
            (root / "sub" / "a.txt").write_text("x", encoding="utf-8")
            os.symlink(root, root / "sub" / "loop")
            names = [p.name for p in iter_files(root, skip_hidden_files=False)]
            self.assertIn("a.txt", names)


if __name__ == "__main__":
    unittest.main()
