"""桥层（Web 页面 ↔ 本地应用）回归：命令目录、后端分发、开发态服务、
推理会话自检与前后端契约快照。"""

import http.client
import json
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from xccv.bridge import BridgeBackend, catalog
from xccv.bridge.errors import BridgeError
from xccv.jobs import JobRunner
from xccv.sessions import InferSession, SessionError

SNAPSHOT = REPO / "xccv" / "webapp" / "src" / "bridge" / "commands.json"


class _FakeSession:
    """推理会话替身：记录请求，按脚本回结果。"""

    def __init__(self):
        self.calls = []
        self.info = None
        self.active = False
        self._listeners = []

    def add_status_listener(self, fn):
        self._listeners.append(fn)
        return lambda: None

    def call(self, cmd, timeout=None, **args):
        self.calls.append((cmd, args))
        if cmd == "load":
            self.info = {"name": Path(args["path"]).name, "classes": ["a"]}
            self.active = True
            return dict(self.info)
        if cmd == "unload":
            self.info, self.active = None, False
            return {}
        return {}

    def send(self, cmd, *, on_done=None, on_progress=None, channel=None,
             timeout=None, **args):
        self.calls.append((cmd, args))
        return "rid-1"

    def stop(self, graceful=True, grace_sec=None):
        self.calls.append(("stop", {}))


def _handle_blocking(backend, cmd, args=None, req_id="r1",
                     shutdown_after=True):
    box = {}
    done = threading.Event()

    def _respond(env):
        box["env"] = env
        done.set()

    backend.handle(req_id, cmd, args or {}, _respond)
    done.wait(10)
    if shutdown_after:
        backend.shutdown()   # 单命令场景：跑完即收，防线程池泄漏
    return box["env"]


class BridgeCatalogTest(unittest.TestCase):
    def test_every_spec_has_handler_and_unique_names(self):
        specs = catalog.all_specs()
        self.assertGreaterEqual(len(specs), 20)
        names = [s.name for s in specs]
        self.assertEqual(names, sorted(names))
        self.assertEqual(len(names), len(set(names)))
        for spec in specs:
            self.assertIsNotNone(catalog.handler(spec.name), spec.name)
            self.assertIn(spec.name.split(".")[0],
                          ("system", "home", "image", "project", "testing", "review",
                           "training", "dataset", "augment", "recommend",
                           "compare", "deploy", "tools", "flow",
                           "annot", "sam", "anno"))

    def test_duplicate_registration_rejected(self):
        with self.assertRaises(ValueError):
            @catalog.command("system.bootstrap")
            def _dup(be, args):
                return {}

    def test_contract_snapshot_matches_webapp(self):
        """前后端契约对账：目录快照与 webapp 侧 commands.json 逐项一致。"""
        self.assertTrue(SNAPSHOT.is_file(), "缺少 webapp/src/bridge/commands.json")
        with open(SNAPSHOT, encoding="utf-8") as fh:
            expected = json.load(fh)
        actual = json.loads(json.dumps(catalog.snapshot()))
        self.assertEqual(actual, expected,
                         "桥命令目录与 webapp 契约快照不一致（重新生成快照）")


class BridgeBackendTest(unittest.TestCase):
    def setUp(self):
        self.session = _FakeSession()
        self.backend = BridgeBackend(runner=JobRunner(mem_limit_mb=0),
                                     session=self.session)

    def tearDown(self):
        self.backend.shutdown()

    def test_unknown_command_and_bad_args(self):
        env = _handle_blocking(BridgeBackend(runner=JobRunner(mem_limit_mb=0),
                                            session=_FakeSession()), "no.such")
        self.assertFalse(env["ok"])
        self.assertEqual(env["error"]["code"], "unknown_command")
        be = BridgeBackend(runner=JobRunner(mem_limit_mb=0), session=_FakeSession())
        env = _handle_blocking(be, "project.get", {})
        self.assertEqual(env["error"]["code"], "bad_args")

    def test_gui_command_without_hook_is_unsupported(self):
        env = _handle_blocking(self.backend, "system.pick_dir", {})
        self.assertEqual(env["error"]["code"], "unsupported")

    def test_gui_hook_runs_on_calling_thread(self):
        seen = {}

        def _hook(args):
            seen["thread"] = threading.current_thread().name
            return {"path": "X:/demo"}
        backend = BridgeBackend(runner=JobRunner(mem_limit_mb=0),
                                session=_FakeSession())
        backend.install_gui({"system.pick_dir": _hook})
        env = _handle_blocking(backend, "system.pick_dir", {})
        self.assertTrue(env["ok"])
        self.assertEqual(env["data"], {"path": "X:/demo"})
        self.assertEqual(seen["thread"], threading.current_thread().name)

    def test_bootstrap_reports_host_and_catalog(self):
        env = _handle_blocking(self.backend, "system.bootstrap")
        self.assertTrue(env["ok"])
        data = env["data"]
        self.assertEqual(data["host"], "dev")
        self.assertIn("testing.predict", data["commands"])
        self.assertIn(data["lang"], ("zh", "en"))

    def test_handler_error_and_bridge_error_codes(self):
        @catalog.command("test.boom")
        def _boom(be, args):
            raise RuntimeError("x")
        @catalog.command("test.busy")
        def _busy(be, args):
            raise BridgeError("busy", "正在运行")
        try:
            be = BridgeBackend(runner=JobRunner(mem_limit_mb=0),
                               session=_FakeSession())
            env = _handle_blocking(be, "test.boom")
            self.assertEqual(env["error"]["code"], "internal")
            be = BridgeBackend(runner=JobRunner(mem_limit_mb=0),
                               session=_FakeSession())
            env = _handle_blocking(be, "test.busy")
            self.assertEqual(env["error"]["code"], "busy")
        finally:
            catalog._REGISTRY.pop("test.boom"), catalog._HANDLERS.pop("test.boom")
            catalog._REGISTRY.pop("test.busy"), catalog._HANDLERS.pop("test.busy")

    def test_predict_publishes_result_event_and_supersede(self):
        events = []
        off = self.backend.hub.subscribe(lambda n, d: events.append((n, d)))
        self.addCleanup(off)
        self.session.info = {"name": "best.pt"}

        captured = {}

        def _send(cmd, *, on_done=None, on_progress=None, channel=None,
                  timeout=None, **args):
            captured["on_done"] = on_done
            captured["channel"] = channel
            return "rid-9"

        self.session.send = _send
        env = _handle_blocking(self.backend, "testing.predict",
                               {"path": "E:/p/a.jpg", "conf": 0.25, "iou": 0.2})
        self.assertTrue(env["ok"])
        self.assertEqual(env["data"], {"request_id": "rid-9"})
        self.assertEqual(captured["channel"], "view")
        captured["on_done"]({"detections": []}, None)
        captured["on_done"](None, SessionError("取代", code="superseded"))
        captured["on_done"](None, SessionError("挂了", code="engine"))
        self.assertEqual([e[0] for e in events],
                         ["testing.result", "testing.result"])
        self.assertNotIn("data", events[1][1])

    def test_predict_requires_loaded_model(self):
        env = _handle_blocking(self.backend, "testing.predict",
                               {"path": "E:/p/a.jpg", "conf": 0.25, "iou": 0.2})
        self.assertEqual(env["error"]["code"], "bad_args")

    def test_review_commands_need_state(self):
        env = _handle_blocking(self.backend, "review.groups",
                               {"thresholds": {}, "scope": "evaluated"})
        self.assertEqual(env["error"]["code"], "bad_args")

    def test_review_groups_sweep_metrics_pure_logic(self):
        from xccv.bridge.handlers.review import ReviewState
        from xccv.engine.metrics import batch_match as bm

        tmp = REPO / "runs" / "_t_bridge_gt"
        tmp.mkdir(parents=True, exist_ok=True)
        img = tmp / "a.jpg"
        gt = tmp / "a.json"
        gt.write_text(json.dumps({"shapes": [
            {"label": "defect", "shape_type": "rectangle",
             "points": [[10, 10], [50, 50]]}]}), encoding="utf-8")
        results = [
            {"file": "a.jpg", "path": str(img), "detections": [
                {"label": "defect", "score": 0.9, "bbox": [10, 10, 50, 50]},
                {"label": "defect", "score": 0.2, "bbox": [100, 100, 140, 140]}]},
            {"file": "b.jpg", "path": str(tmp / "b.jpg"), "detections": []},
        ]
        stats = bm.collect_match_stats(results, iou_thr=0.5)
        self.backend.review = ReviewState(
            {"results": results, "stats": stats, "classes": ["defect"],
             "weights": str(tmp / "best.pt"), "conf": 0.25, "iou": 0.2})
        self.backend.review.project_dir = str(tmp)
        # 阈值 0.5：低分误检被滤掉 → 全命中；阈值 0.1：低分检出成过检
        env = _handle_blocking(self.backend, "review.groups",
                               {"thresholds": {"score": 0.5}, "scope": "evaluated"})
        data = env["data"]
        self.assertEqual([e["file"] for e in data["buckets"]["correct"]], ["a.jpg"])
        self.assertEqual(data["buckets"]["over"], [])
        self.assertEqual(data["counts"]["unjudged"], 1)      # b.jpg 无 GT
        self.backend.shutdown()
        self.backend = BridgeBackend(runner=JobRunner(mem_limit_mb=0),
                                     session=self.session)
        self.backend.review = ReviewState(
            {"results": results, "stats": stats, "classes": ["defect"],
             "weights": str(tmp / "best.pt"), "conf": 0.25, "iou": 0.2})
        self.backend.review.project_dir = str(tmp)
        env = _handle_blocking(self.backend, "review.groups",
                               {"thresholds": {"score": 0.1}, "scope": "evaluated"})
        self.assertEqual([e["file"] for e in env["data"]["buckets"]["over"]],
                         ["a.jpg"])
        for cmd, args, check in (
                ("review.sweep", {"dim": "score", "scope": "evaluated"}, "xs"),
                ("review.metrics", {"dim": "score", "thr": 0.5,
                                    "scope": "evaluated"}, "precision"),
                ("review.result", {"path": str(img), "thresholds": {"score": 0.5}},
                 "passed"),
                ("review.state", {}, "review")):
            backend = BridgeBackend(runner=JobRunner(mem_limit_mb=0),
                                    session=self.session)
            backend.review = self.backend.review
            env = _handle_blocking(backend, cmd, args)
            self.assertTrue(env["ok"], f"{cmd}: {env}")
            data = env["data"]
            if check == "xs":
                self.assertEqual(len(data["xs"]), 21)
                self.assertEqual(len(data["series"]["correct"]), 21)
            elif check == "precision":
                self.assertAlmostEqual(data["precision"], 1.0)
                self.assertAlmostEqual(data["recall"], 1.0)
            elif check == "passed":
                self.assertEqual(data["passed"], [True, False])
            else:
                self.assertEqual(data["review"]["images"], 2)
        backend = BridgeBackend(runner=JobRunner(mem_limit_mb=0),
                                session=self.session)
        backend.review = self.backend.review
        env = _handle_blocking(backend, "review.generate_flow", {"dims": {}})
        self.assertEqual(env["error"]["code"], "bad_args")

    def test_review_verdict_reflow_compare_contract(self):
        """复判/回流/A-B 比对：命令契约与纯逻辑落盘（不 spawn 复推）。"""
        from xccv.bridge.handlers.review import ReviewState
        from xccv.engine.metrics import batch_match as bm

        tmp = REPO / "runs" / "_t_bridge_verdict"
        if tmp.exists():   # 复判.json 按路径持久化——上次跑的标记不得污染本跑
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        img = tmp / "a.jpg"
        gt = tmp / "a.json"
        gt.write_text(json.dumps({"shapes": [
            {"label": "defect", "shape_type": "rectangle",
             "points": [[10, 10], [50, 50]]}]}), encoding="utf-8")
        img.write_bytes(b"\x89PNG fake")
        results = [
            {"file": "a.jpg", "path": str(img), "width": 100, "height": 100,
             "detections": [
                 {"label": "defect", "score": 0.9, "bbox": [10, 10, 50, 50]},
                 {"label": "defect", "score": 0.2, "bbox": [100, 100, 140, 140]}]},
        ]
        stats = bm.collect_match_stats(results, iou_thr=0.5)
        be = BridgeBackend(runner=JobRunner(mem_limit_mb=0),
                           session=self.session)
        st = ReviewState({"results": results, "stats": stats,
                          "classes": ["defect"], "weights": str(tmp / "best.pt"),
                          "conf": 0.25, "iou": 0.2})
        st.project_dir = str(tmp)
        st.dataset_dir = str(tmp)
        be.review = st

        # 未判建议：有 GT 但低分检出未命中 → 建议过检（missed 优先、fp 次之）
        env = _handle_blocking(be, "review.verdicts", {}, shutdown_after=False)
        self.assertTrue(env["ok"])
        self.assertEqual(env["data"]["stats"]["过检"]["count"], 1)
        self.assertEqual(env["data"]["stats"]["正常"]["count"], 0)
        # 标记正常 → 快照更新 + 复判文件落盘（项目目录/检出结果/）
        env = _handle_blocking(be, "review.verdict",
                               {"path": str(img), "status": "正常"},
                               shutdown_after=False)
        self.assertTrue(env["ok"], env)
        self.assertEqual(env["data"]["by_path"][str(img)]["status"], "正常")
        vpath = tmp / "检出结果" / "复判.json"
        self.assertTrue(vpath.is_file())
        on_disk = json.loads(vpath.read_text(encoding="utf-8"))
        self.assertEqual(on_disk[str(img)]["status"], "正常")
        # 清除标记（未判）→ 回到建议状态
        env = _handle_blocking(be, "review.verdict",
                               {"path": str(img), "status": "未判"},
                               shutdown_after=False)
        self.assertNotIn(str(img), env["data"]["by_path"])
        # 回流：GT 同名 json → 原样复制到 待标注/
        env = _handle_blocking(be, "review.reflow", {"paths": [str(img)]},
                               shutdown_after=False)
        self.assertTrue(env["ok"], env)
        self.assertEqual(env["data"]["copied"], 1)
        dst = tmp / "待标注"
        self.assertTrue((dst / "a.jpg").is_file())
        self.assertTrue((dst / "a.json").is_file())
        # 回流未知图 → not_found
        env = _handle_blocking(be, "review.reflow",
                               {"paths": [str(tmp / "x.jpg")]},
                               shutdown_after=False)
        self.assertEqual(env["error"]["code"], "not_found")
        # A/B 比对：B 权重缺失 → bad_args；未复盘时复判/比对同拒
        env = _handle_blocking(be, "review.compare",
                               {"weights_b": str(tmp / "no.pt")},
                               shutdown_after=False)
        self.assertEqual(env["error"]["code"], "bad_args")
        be.review = None
        for cmd, args in (("review.verdicts", {}),
                          ("review.verdict", {"path": "x", "status": "正常"}),
                          ("review.reflow", {"paths": ["x"]}),
                          ("review.compare", {"weights_b": "w.pt"})):
            env = _handle_blocking(be, cmd, args, shutdown_after=False)
            self.assertEqual(env["error"]["code"], "bad_args", cmd)
        be.shutdown()

    def test_review_compare_busy_and_cache_key(self):
        """A/B 比对在途互斥与缓存键就位（不实际复推）。"""
        be = BridgeBackend(runner=JobRunner(mem_limit_mb=0),
                           session=self.session)
        be._compare_job = object()
        self.assertTrue(be.compare_alive())
        be._compare_job = None
        self.assertFalse(be.compare_alive())
        be._compare_cache[("b.pt", 0.25, 0.2, "ds")] = {}
        self.assertIn(("b.pt", 0.25, 0.2, "ds"), be._compare_cache)
        be.shutdown()


class WsServerTest(unittest.TestCase):
    """桥宿主服务：握手闸（令牌/来源）+ 请求响应与事件推送到同一条连接。"""

    @classmethod
    def setUpClass(cls):
        import uvicorn

        from xccv.bridge.ws_server import create_app

        cls.session = _FakeSession()
        cls.backend = BridgeBackend(runner=JobRunner(mem_limit_mb=0),
                                    session=cls.session)
        app, cls.token = create_app(backend=cls.backend, token="t0ken")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        config = uvicorn.Config(app, host="127.0.0.1", port=port,
                                log_level="error", lifespan="off")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.1)
        cls.port = port

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(10)
        cls.backend.shutdown()

    def _request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, raw

    def _connect(self, token=None, origin=None):
        from websockets.sync.client import connect

        url = f"ws://127.0.0.1:{self.port}/__bridge/ws"
        if token:
            url += f"?token={token}"
        return connect(url, origin=origin, open_timeout=10, max_size=None)

    def _roundtrip(self, ws, envelope):
        ws.send(json.dumps(envelope))
        return json.loads(ws.recv(timeout=10))

    def test_health_open(self):
        status, raw = self._request("GET", "/__bridge/health")
        self.assertEqual(status, 200)
        data = json.loads(raw)
        self.assertTrue(data["ok"])
        self.assertEqual(data["host"], "ws")

    def test_handshake_gates(self):
        from websockets.exceptions import ConnectionClosedError, InvalidStatus

        # 无令牌 / 错令牌 / 非本地来源：握手即拒
        for token, origin in ((None, None), ("nope", None),
                              (self.token, "https://evil.example")):
            with self.assertRaises((InvalidStatus, ConnectionClosedError)):
                self._connect(token, origin)
        # 桌面壳源与本地开发源均可握手
        for origin in ("http://127.0.0.1:5173", "http://tauri.localhost"):
            with self._connect(self.token, origin) as ws:
                self.assertEqual(self._roundtrip(ws, {
                    "id": "1", "cmd": "system.bootstrap", "args": {}})["ok"], True)

    def test_invoke_roundtrip(self):
        with self._connect(self.token) as ws:
            data = self._roundtrip(ws, {
                "id": "42", "cmd": "system.bootstrap", "args": {}})
            self.assertEqual(data["id"], "42")
            self.assertTrue(data["ok"])
            self.assertEqual(data["data"]["host"], "ws")
            data = self._roundtrip(ws, {
                "id": "43", "cmd": "project.get", "args": {}})
            self.assertEqual(data["error"]["code"], "bad_args")
            data = self._roundtrip(ws, {
                "id": "44", "cmd": "no.such_command", "args": {}})
            self.assertEqual(data["error"]["code"], "unknown_command")
            ws.send("not json")
            data = json.loads(ws.recv(timeout=10))
            self.assertEqual(data["error"]["code"], "bad_args")
            ws.send(json.dumps({"id": "45", "args": {}}))
            self.assertEqual(json.loads(ws.recv(timeout=10))["error"]["code"],
                             "bad_args")

    def test_host_gui_hooks_served_without_window(self):
        """不依赖窗口的 gui 命令由无头宿主钩子承接（不再回「不支持」）。"""
        with self._connect(self.token) as ws:
            data = self._roundtrip(ws, {
                "id": "7", "cmd": "system.open_path", "args": {"path": ""}})
            self.assertTrue(data["ok"])
            self.assertFalse(data["data"]["opened"])

    def test_event_push(self):
        with self._connect(self.token) as ws:
            self.backend.publish("review.progress", {"done": 3, "total": 9})
            frame = json.loads(ws.recv(timeout=10))
            self.assertEqual(frame["event"], "review.progress")
            self.assertEqual(frame["data"], {"done": 3, "total": 9})


class PrefWatcherTest(unittest.TestCase):
    """共享偏好监听：首次只记录，内容变化按类型回调。"""

    def test_reports_changed_kind_only(self):
        import tempfile

        from xccv.bridge.pref_watch import PrefWatcher

        with tempfile.TemporaryDirectory() as tmp:
            lang = Path(tmp) / "ui_lang.json"
            theme = Path(tmp) / "ui_prefs.json"
            lang.write_text('{"lang": "zh"}', encoding="utf-8")
            seen = []
            watcher = PrefWatcher(seen.append, lang, theme, interval=0.01)
            self.assertEqual(watcher.poll_once(), [])    # 首次仅记录
            self.assertEqual(watcher.poll_once(), [])    # 未变化不打扰
            lang.write_text('{"lang": "en"}', encoding="utf-8")
            self.assertEqual(watcher.poll_once(), ["language"])
            theme.write_text('{"theme": "dark"}', encoding="utf-8")
            self.assertEqual(watcher.poll_once(), ["theme"])
            self.assertEqual(seen, ["language", "theme"])
            watcher.start()
            watcher.stop()


class InferSessionSelftestTest(unittest.TestCase):
    """推理子进程控制链路：ping 请求-响应、stop 收尾、管道断开自退。"""

    def setUp(self):
        self.runner = JobRunner(mem_limit_mb=0)
        self.session = InferSession(runner=self.runner, name="infer-selftest")
        self.session.worker_args = ("--selftest",)
        patcher = mock.patch("xccv.sessions.infer.engine_python",
                             return_value=sys.executable)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.session.stop(graceful=False)

    def test_ping_and_stop(self):
        self.assertEqual(self.session.call("ping", echo=7, timeout=60)["echo"], 7)
        self.assertTrue(self.session.active)
        with self.assertRaises(SessionError):
            self.session.call("load", path="x.pt", timeout=60)   # 自检不加载模型
        self.session.stop(graceful=True, grace_sec=15)
        deadline = time.time() + 20
        while self.session.active and time.time() < deadline:
            time.sleep(0.05)
        self.assertFalse(self.session.active)

    def test_timeout_fails_pending(self):
        box = {}
        done = threading.Event()
        self.session.send("ping", timeout=0.001,
                          on_done=lambda d, e: (box.update(err=e), done.set()))
        self.assertTrue(done.wait(10))
        self.assertEqual(box["err"].code, "timeout")

    def test_respawn_after_stop(self):
        """停止后首个请求重新拉起 worker（懒启动，空闲不占进程）。"""
        self.assertEqual(self.session.call("ping", timeout=60)["pong"], True)
        self.session.stop(graceful=False)
        deadline = time.time() + 20
        while self.session.active and time.time() < deadline:
            time.sleep(0.05)
        self.assertFalse(self.session.active)
        self.assertEqual(self.session.call("ping", timeout=60)["pong"], True)


class ReviewJobFinishTest(unittest.TestCase):
    """复盘作业在 done 即摘除引用：state().running 不再等子进程退出。

    缺陷背景：done 事件与子进程收尾（显存清理）之间有秒级窗口，页面在该
    窗口内查询 state() 拿到 running=True 且再无人纠正——复盘完成后按钮
    永远转圈。
    """

    def test_done_clears_job_reference(self):
        from xccv.bridge.backend import BridgeBackend
        from xccv.bridge.handlers.review import _ReviewJob

        be = BridgeBackend()
        job = object.__new__(_ReviewJob)
        job.be = be
        job.weights = 'w'
        job.dataset = 'd'
        job.project_dir = 'p'
        job.conf, job.iou = 0.25, 0.2
        be._review_job = job
        seen = []
        be.publish = lambda name, data: seen.append((name, data))

        job._on_event({"event": "done", "ok": True, "metrics": {
            "results": [], "stats": {"task": "detection", "gt_available": True},
            "classes": [], "weights": "w", "conf": 0.25, "iou": 0.2}})

        self.assertFalse(be.review_alive(), "done 后作业引用应已摘除")
        self.assertIsNotNone(be.review, "复盘产物应已就位")
        self.assertIn("review.done", [n for n, _d in seen])


class TrainingBridgeTest(unittest.TestCase):
    """训练域桥命令：登记/模型清单/并发互斥/状态恢复/历史投影/项目保存。"""

    def test_training_domain_registered(self):
        names = {s.name for s in catalog.all_specs()}
        for expect in ("training.start", "training.stop", "training.state",
                       "training.history", "training.models",
                       "project.create", "project.save"):
            self.assertIn(expect, names, expect)

    def test_models_listed_by_task(self):
        from xccv.bridge.handlers import training as h

        be = BridgeBackend()
        try:
            out = h.training_models(be, {"task": "detection"})
            self.assertTrue(out["models"])
            for m in out["models"]:
                self.assertEqual(m["task"], "detection")
                self.assertTrue(m["name"])
        finally:
            be.shutdown()

    def _fake_job(self, be):
        """在途训练作业替身（不 spawn 真子进程）。"""
        from types import SimpleNamespace

        seen = []
        job = SimpleNamespace(
            name="项目甲", run_dir=Path("E:/demo/runs/r1"),
            project=SimpleNamespace(
                name="项目甲", task="detection", dataset_dir="", model_dir="",
                model_name="yolo11n", project_dir="E:/demo/projects/项目甲"),
            handle=SimpleNamespace(pid=1234, exited=threading.Event()),
            stop=lambda: seen.append("stop"),
            epochs=[{"epoch": 1, "logs": {"train_loss": 2.0}}],
            last_status={"text": "", "frac": 0.1},
            cancelled=False, finished=False, _result=None, _force_timer=None,
        )
        be._train_job = job
        return job, seen

    def test_start_rejected_while_job_alive(self):
        from xccv.bridge.handlers import training as h

        be = BridgeBackend()
        try:
            self._fake_job(be)
            with self.assertRaises(BridgeError) as ctx:
                h.training_start(be, {"name": "任意"})
            self.assertEqual(ctx.exception.code, "busy")
        finally:
            be._train_job = None
            be.shutdown()

    def test_state_and_stop_roundtrip(self):
        from xccv.bridge.handlers import training as h

        be = BridgeBackend()
        try:
            _job, seen = self._fake_job(be)
            st = h.training_state(be, {})
            self.assertTrue(st["running"])
            self.assertEqual(st["name"], "项目甲")
            self.assertEqual(len(st["epochs"]), 1)
            r = h.training_stop(be, {})
            self.assertTrue(r["stopped"])
            self.assertIn("stop", seen)
            be._train_job = None
            self.assertFalse(h.training_state(be, {})["running"])
        finally:
            be._train_job = None
            be.shutdown()

    def test_training_job_exit_events(self):
        """作业退出语义：done→完成事件；stop→cancelled；崩溃→failed。"""
        from types import SimpleNamespace

        from xccv.bridge.handlers.training import _TrainJob

        def build(be):
            job = object.__new__(_TrainJob)
            job.be = be
            job.project = SimpleNamespace(name="项目甲")
            job.run_dir = Path("E:/demo/runs/r1")
            job.name = "项目甲"
            job.handle = SimpleNamespace(
                pid=1, exited=threading.Event(), stderr_tail=[])
            job.finished = False
            job.cancelled = False
            job._result = None
            job._force_timer = None
            job.epochs = []
            job.last_status = {"text": "", "frac": None}
            return job

        be = BridgeBackend()
        try:
            seen = []
            be.publish = lambda name, data: seen.append((name, data))

            job = build(be)
            job._result = (True, "")
            be._train_job = job
            job._on_exit(0)
            self.assertIsNone(be._train_job)
            self.assertIn("training.done", [n for n, _d in seen])

            seen.clear()
            job = build(be)
            job.cancelled = True
            be._train_job = job
            job._on_exit(1)
            self.assertIn("training.cancelled", [n for n, _d in seen])

            seen.clear()
            job = build(be)
            be._train_job = job
            job._on_exit(1)
            self.assertIn("training.failed", [n for n, _d in seen])
        finally:
            be._train_job = None
            be.shutdown()

    def test_history_projection(self):
        import tempfile

        from xccv.bridge.handlers import training as h

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "20261208_100000_resnet18"
            run_dir.mkdir()
            (run_dir / "metrics.json").write_text(json.dumps({
                "status": "completed", "config": {"epochs": 3},
                "history": [{"epoch": 1, "train_loss": 2.0}],
                "final": {"final_val_top1": 0.9},
            }, ensure_ascii=False), encoding="utf-8")
            be = BridgeBackend()
            try:
                out = h.training_history(be, {"run_dir": str(run_dir)})
                self.assertEqual(out["status"], "completed")
                self.assertEqual(out["history"][0]["train_loss"], 2.0)
                with self.assertRaises(BridgeError):
                    h.training_history(be, {"run_dir": str(run_dir.parent / "nope")})
            finally:
                be.shutdown()

    def test_project_create_and_save_whitelist(self):
        import tempfile
        from unittest import mock

        from xccv.bridge.handlers import training as h
        from xccv.training import project as project_mod

        with tempfile.TemporaryDirectory() as tmp:
            projects_dir = Path(tmp) / "projects"
            projects_dir.mkdir()
            with mock.patch.object(project_mod, "PROJECTS_DIR", projects_dir), \
                    mock.patch.object(project_mod, "list_pruned_models",
                                      lambda p: []):
                be = BridgeBackend()
                try:
                    out = h.project_create(be, {
                        "name": "项目甲", "dataset_dir": str(projects_dir),
                        "task": "detection", "model_name": "yolo11n"})
                    self.assertEqual(out["project"]["model_name"], "yolo11n")

                    out = h.project_save(be, {"name": "项目甲", "params": {
                        "epochs": "60", "use_amp": "false",
                        "rpn_reduced": True, "hacker_key": 1}})
                    self.assertIn("epochs", out["applied"])
                    saved = json.loads(
                        (projects_dir / "项目甲" / "project.json")
                        .read_text(encoding="utf-8"))
                    self.assertEqual(saved["epochs"], 60)
                    self.assertFalse(saved["use_amp"])
                    self.assertTrue(saved["rpn_reduced"])
                    self.assertNotIn("hacker_key", saved)

                    with self.assertRaises(BridgeError):
                        h.project_save(be, {"name": "不存在", "params": {}})
                finally:
                    be.shutdown()


if __name__ == "__main__":
    unittest.main()
