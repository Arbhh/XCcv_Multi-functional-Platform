"""架构收口回归：修复锁 + ML 迁出新契约（纯逻辑，零 torch）。

- detection_flow.load_flow 坏 JSON 分支返回 None（不再 UnboundLocalError）；
- dataset/tiling._boxes_of 的 bbox 取值不再被无条件覆盖；
- infer_worker 排队合并回小写 "superseded"（与 bridge 判定一致）；
- 平台拉起契约：桌面壳承载键表、缺省参数与壳查找；
- ML 迁出：掩码 packbits 往返、SAM 掩码载荷往返、会话 worker 归属、
  单虚拟环境依赖清单与安装脚本口径。
"""

from __future__ import annotations

import base64
import queue as qmod
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


class LoadFlowBadJsonTest(unittest.TestCase):
    """坏 JSON 流程文件按「未配置」处理返回 None，不再崩溃。"""

    def test_bad_json_returns_none(self):
        from xccv.engine.detection_flow import load_flow

        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "检出流程.json"
            bad.write_text("{这不是合法 JSON", encoding="utf-8")
            self.assertIsNone(load_flow(bad))

    def test_missing_file_returns_none(self):
        from xccv.engine.detection_flow import load_flow

        self.assertIsNone(load_flow(Path("Z:/不存在的目录/检出流程.json")))


class TilingBboxTest(unittest.TestCase):
    """bbox-only 形状（无 points）按 bbox 推框——调试残留覆盖已移除。"""

    def test_bbox_only_shape_used(self):
        from xccv.engine.dataset.tiling import _boxes_of

        shape = type("S", (), {"bbox": (10.0, 20.0, 30.0, 40.0)})()
        sample = type("Sample", (), {"shapes": [shape]})()
        boxes = _boxes_of(sample)
        self.assertEqual(len(boxes), 1)
        x1, y1, x2, y2 = boxes[0]
        self.assertAlmostEqual(x1, 10.0)
        self.assertAlmostEqual(y1, 20.0)
        self.assertAlmostEqual(x2, 30.0)
        self.assertAlmostEqual(y2, 40.0)

    def test_points_fallback_still_works(self):
        from xccv.engine.dataset.tiling import _boxes_of

        shape = type("S", (), {"points": [(1, 2), (8, 9)]})()
        sample = type("Sample", (), {"shapes": [shape]})()
        boxes = _boxes_of(sample)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(tuple(boxes[0]), (1.0, 2.0, 8.0, 9.0))


class SupersededCaseTest(unittest.TestCase):
    """worker 侧排队合并的作废类型与 bridge 判定同为小写 superseded。"""

    def test_merge_emits_lowercase_superseded(self):
        from xccv.jobs.workers import infer_worker as iw
        from xccv.jobs.workers.control import ControlReader

        q = qmod.Queue()
        for rid in ("a", "b"):
            q.put({"cmd": "predict", "id": rid})
        events: list = []
        orig = iw.emit
        iw.emit = lambda **kw: events.append(kw)
        try:
            got = iw._next_request(q, ControlReader(lambda o: None))
        finally:
            iw.emit = orig
        # 连续 predict 折叠为最新一条：执行 b，更早的 a 立即回 superseded
        self.assertEqual(got.get("id"), "b")
        types = [e.get("error", {}).get("type")
                 for e in events if not e.get("ok")]
        self.assertIn("superseded", types)
        self.assertNotIn("Superseded", types)

    def test_merge_keeps_non_predict_order(self):
        """非 predict 请求先按序执行；连续切图折叠后仅剩最新一张。"""
        from xccv.jobs.workers import infer_worker as iw
        from xccv.jobs.workers.control import ControlReader

        q = qmod.Queue()
        q.put({"cmd": "set_flow", "id": "f"})
        q.put({"cmd": "predict", "id": "p1"})
        q.put({"cmd": "predict", "id": "p2"})
        events: list = []
        orig = iw.emit
        iw.emit = lambda **kw: events.append(kw)
        try:
            got = iw._next_request(q, ControlReader(lambda o: None))
            nxt = iw._next_request(q, ControlReader(lambda o: None))
        finally:
            iw.emit = orig
        self.assertEqual(got.get("cmd"), "set_flow")
        self.assertEqual(nxt.get("id"), "p2")
        superseded_ids = [e.get("id") for e in events
                          if e.get("error", {}).get("type") == "superseded"]
        self.assertEqual(superseded_ids, ["p1"])

    def test_source_level_case_lock(self):
        worker = (REPO / "xccv" / "jobs" / "workers" / "infer_worker.py"
                  ).read_text(encoding="utf-8")
        self.assertIn('"type": "superseded"', worker)
        self.assertNotIn('"type": "Superseded"', worker)
        bridge = (REPO / "xccv" / "bridge" / "handlers" / "testing.py"
                  ).read_text(encoding="utf-8")
        self.assertIn('"superseded"', bridge)


class PlatformKeyTest(unittest.TestCase):
    """平台拉起契约：壳承载键表与缺省参数（csharp_test 等无窗键不走壳）。"""

    def test_shell_keys_and_default_args(self):
        from xccv import launcher

        for key in ("main", "deploy", "model_load", "csharp_test", "flow",
                    "annotation", "training", "testing", "tools", "defectgen"):
            self.assertIn(key, launcher.SHELL_KEYS)
        self.assertEqual(launcher.PLATFORM_DEFAULT_ARGS["deploy"], ["deploy"])
        self.assertEqual(launcher.PLATFORM_DEFAULT_ARGS["model_load"],
                         ["deploy", "models"])

    def test_launch_platform_requires_shell(self):
        """壳不可用时拉起失败并给出指引（平台窗口只由桌面壳承载）。"""
        from unittest import mock

        from xccv import launcher

        with mock.patch.object(launcher, "shell_exe", return_value=""), \
                self.assertRaises(RuntimeError) as ctx:
            launcher.launch_platform("training")
        self.assertIn("XCCV_SHELL_EXE", str(ctx.exception))

    def test_shell_launch_uses_shell_for_hosted_keys(self):
        """一平台一壳可执行文件：按平台键定位对应 exe 并透传业务参数。"""
        import os
        import tempfile
        from unittest import mock

        from xccv import entrypoints, launcher

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            training_exe = root / entrypoints.SHELL_EXE_NAMES["training"]
            deploy_exe = root / entrypoints.SHELL_EXE_NAMES["deploy"]
            for exe in (training_exe, deploy_exe):
                exe.write_bytes(b"MZ")
            with mock.patch.dict(os.environ, {"XCCV_SHELL_EXE": str(training_exe)}), \
                    mock.patch.object(launcher.subprocess, "Popen") as popen:
                launcher.shell_launch("training", "项目甲")
                self.assertEqual(popen.call_args.args[0][:3],
                                 [str(training_exe), "项目甲"])
                popen.reset_mock()
                # 非壳承载键（无壳形态平台）不走壳
                for key in ("service", "no_such_platform"):
                    self.assertIsNone(launcher.shell_launch(key))
                popen.assert_not_called()
                # 直达页缺省参数随命令行透传，目标平台用专属 exe
                launcher.shell_launch("deploy")
                self.assertEqual(popen.call_args.args[0],
                                 [str(deploy_exe), "deploy"])
        # 壳不可用：回 None，调用方给出指引
        with mock.patch.object(launcher, "shell_exe", return_value=""), \
                mock.patch.object(launcher.subprocess, "Popen") as popen:
            self.assertIsNone(launcher.shell_launch("main"))
            popen.assert_not_called()
        # 开发树查找：release 优先于 debug，环境变量优先于构建产物
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"XCCV_SHELL_EXE": ""}), \
                mock.patch.object(launcher, "app_root", return_value=Path(tmp)):
            target = Path(tmp) / "xccv" / "webapp" / "src-tauri" / "target"
            name = entrypoints.SHELL_EXE_NAMES["training"]
            self.assertEqual(launcher.shell_exe("training"), "")
            (target / "debug").mkdir(parents=True)
            (target / "debug" / name).write_bytes(b"MZ")
            self.assertEqual(launcher.shell_exe("training"),
                             str(target / "debug" / name))
            (target / "release").mkdir(parents=True)
            (target / "release" / name).write_bytes(b"MZ")
            self.assertEqual(launcher.shell_exe("training"),
                             str(target / "release" / name))

    def test_one_platform_one_executable_manifest(self):
        """一平台一 exe：各平台包各自带独立图标/产品名/标识，与启动器映射一致。"""
        import json

        from xccv import entrypoints, launcher

        root = Path(__file__).resolve().parents[1] / "xccv" / "webapp" / "src-tauri"
        products = set()
        for key in launcher.SHELL_KEYS:
            app_dir = root / "apps" / key
            self.assertTrue((app_dir / "src" / "main.rs").is_file(), key)
            self.assertTrue((app_dir / "build.rs").is_file(), key)
            cargo = (app_dir / "Cargo.toml").read_text(encoding="utf-8")
            bin_name = entrypoints.SHELL_EXE_NAMES[key]
            bin_stem = bin_name[:-4] if bin_name.lower().endswith(".exe") else bin_name
            self.assertIn(f'name = "{bin_stem}"', cargo)
            conf = json.loads((app_dir / "tauri.conf.json").read_text(encoding="utf-8"))
            expected_id = {
                "model_load": "com.xccv.platform.modelload",
                "csharp_test": "com.xccv.platform.csharptest",
            }.get(key, f"com.xccv.platform.{key}")
            self.assertEqual(conf["identifier"], expected_id)
            products.add(conf["productName"])
            icons = conf["bundle"]["icon"]
            self.assertTrue(any(i.endswith(".ico") for i in icons), key)
            for icon in icons:
                self.assertTrue((app_dir / icon).resolve().is_file(), icon)
            csp = conf["app"]["security"]["csp"]
            self.assertNotIn("unsafe-inline", csp.split("script-src")[1].split(";")[0])
        self.assertEqual(len(products), len(launcher.SHELL_KEYS))


class RemoteContractTest(unittest.TestCase):
    """ML 迁出通道的纯逻辑契约。"""

    def test_flow_infer_mask_packbits_roundtrip(self):
        from xccv.sessions.flow_infer import _unpack_masks

        mask = np.zeros((37, 51), dtype=bool)
        mask[5:20, 7:40] = True
        packed = {
            "h": mask.shape[0], "w": mask.shape[1],
            "b64": base64.b64encode(
                np.packbits(mask, bitorder="big").tobytes()).decode("ascii")}
        out = _unpack_masks([packed])
        self.assertIsNotNone(out)
        self.assertTrue(np.array_equal(out[0], mask))

    def test_sam_annotation_payload_roundtrip(self):
        import cv2

        from xccv.annotation.sam_session import annotation_from_payload

        mask = np.zeros((24, 32), dtype=bool)
        mask[4:16, 6:28] = True
        ok, buf = cv2.imencode(".png",
                               np.ascontiguousarray(mask.astype(np.uint8) * 255))
        self.assertTrue(ok)
        ann = annotation_from_payload({"annotations": [{
            "mask_png": base64.b64encode(buf.tobytes()).decode("ascii"),
            "bbox": [4.0, 6.0, 15.0, 27.0], "score": 0.8731}]})
        self.assertIsNotNone(ann)
        self.assertTrue(np.array_equal(ann.mask, mask))
        self.assertEqual((ann.bounding_box.ymin, ann.bounding_box.xmin,
                          ann.bounding_box.ymax, ann.bounding_box.xmax),
                         (4.0, 6.0, 15.0, 27.0))
        self.assertAlmostEqual(ann.score, 0.8731)

    def test_worker_sessions_routing(self):
        from xccv.annotation.anno_session import AnnoSession
        from xccv.annotation.sam_session import SamSession
        from xccv.sessions.flow_infer import FlowInferSession
        from xccv.sessions.infer import InferSession

        for cls, kind, mod in (
                (SamSession, "sam", "xccv.annotation.sam_worker"),
                (AnnoSession, "annotate", "xccv.annotation.anno_worker"),
                (FlowInferSession, "flowinfer",
                 "xccv.jobs.workers.infer_worker")):
            self.assertTrue(issubclass(cls, InferSession))
            self.assertEqual(cls.task_kind, kind)
            self.assertEqual(cls.worker_module, mod)
        self.assertTrue(hasattr(InferSession, "gen"))


class QtFreeScanGateTest(unittest.TestCase):
    """Qt 残留扫描门：交付源码树不得出现 Qt 标识。"""

    def test_source_tree_has_no_qt_markers(self):
        import subprocess

        r = subprocess.run(
            [sys.executable, str(REPO / "tools" / "qt_free_scan.py")],
            cwd=str(REPO), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=120, check=False)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("qt-free-scan: OK", r.stdout)


class SingleEnvSetupTest(unittest.TestCase):
    """单虚拟环境：依赖清单合并、安装脚本只建一个 venv、引擎路径提示退役。"""

    def test_requirements_single_group_contents(self):
        import re

        req = (REPO / "requirements.txt").read_text(encoding="utf-8")
        for pkg in ("ultralytics==8.4.7", "torch-pruning", "onnxruntime",
                    "scikit-learn", "scikit-image", "timm", "anomalib",
                    "transformers", "psutil"):
            self.assertIn(pkg, req)
        self.assertIsNotNone(re.search(r"(?m)^openvino==", req))
        self.assertIsNotNone(re.search(r"(?m)^onnx==", req))
        # torch/torchvision 按官方源单独安装，不作为 requirements 安装行
        self.assertIsNone(
            re.search(r"(?m)^\s*(torch|torchvision)\s*[=<>~!]", req))
        self.assertIn("torch==2.7.1", req)
        self.assertIn("torchvision==0.22.1", req)
        self.assertFalse((REPO / "requirements-engine.txt").exists(),
                         "双环境依赖清单应已合并退役")

    def test_setup_env_single_venv(self):
        setup = (REPO / "tools" / "setup_env.py").read_text(encoding="utf-8")
        self.assertIn('default="venv"', setup)
        self.assertIn("requirements.txt", setup)
        self.assertIn("verify_runtime_chain", setup)
        self.assertNotIn("--engine-dir", setup)
        self.assertNotIn("python_engine_path.txt", setup)
        app_paths = (REPO / "xccv" / "app_paths.py").read_text(encoding="utf-8")
        self.assertIn("def engine_python", app_paths)
        self.assertNotIn("python_engine_path.txt", app_paths)

    def test_install_shell_one_click(self):
        """发行包预编译壳零动作；源码克隆（exe 不入库）由安装器一键构建。"""
        setup = (REPO / "tools" / "setup_env.py").read_text(encoding="utf-8")
        self.assertIn("ensure_shell_exes", setup)
        self.assertIn("src-tauri", setup)
        self.assertIn("custom-protocol", setup)
        env = (REPO / "tools" / "env_check.py").read_text(encoding="utf-8")
        # 体检按预编译壳在装状态放宽 dist 判定（壳内嵌产物）
        self.assertIn("shell_count", env)
        self.assertIn("XCcv*.exe", env)
        # 解释器可用性与 dist/壳状态分槽：缺壳只影响结论，不覆盖解释器判定
        self.assertIn("dist_ok", env)
        self.assertIn("ok and dist_ok", env)


class DocsEntryPageTest(unittest.TestCase):
    """设置入口打开文档必须指向现行《使用手册》，文档改名后不得回流旧文件名。"""

    def test_open_docs_uses_current_manual_names(self):
        src = (REPO / "xccv" / "webapp" / "src" / "App.tsx").read_text(encoding="utf-8")
        self.assertIn("使用手册.md", src)
        self.assertIn("使用手册_EN.md", src)
        self.assertNotIn("使用文档.md", src)
        self.assertNotIn("使用文档_EN.md", src)
        for name in ("使用手册.md", "使用手册_EN.md"):
            self.assertTrue((REPO / "docs" / name).is_file(), name)

    def test_docs_missing_hint_and_allowlist_match_current_manual(self):
        zh = (REPO / "xccv" / "webapp" / "locales" / "zh" / "common.json").read_text(
            encoding="utf-8")
        self.assertIn("docs/使用手册.md", zh)
        self.assertNotIn("docs/使用文档.md", zh)
        allow = (REPO / "xccv" / "webapp" / "tools" / "zh_scan_allowlist.json").read_text(
            encoding="utf-8")
        self.assertIn("使用手册.md", allow)
        self.assertNotIn("使用文档.md", allow)


class ReviewFixLocksTest(unittest.TestCase):
    """评审修复的静态回归锁（跨平台进程枚举 / 桥令牌常时比较 / 状态文件权限）。"""

    def test_run_tests_process_enum_cross_platform(self):
        src = (REPO / "tools" / "run_tests.py").read_text(encoding="utf-8")
        self.assertIn("psutil", src)
        self.assertNotIn("wmic", src.lower())
        self.assertNotIn("tasklist", src.lower())

    def test_bridge_token_compare_and_state_permissions(self):
        ws = (REPO / "xccv" / "bridge" / "ws_server.py").read_text(encoding="utf-8")
        self.assertIn("compare_digest", ws)
        self.assertIn("0o600", ws)
        dg = (REPO / "xccv" / "defectgen" / "server.py").read_text(encoding="utf-8")
        self.assertIn("0o600", dg)


class LinuxSupportTest(unittest.TestCase):
    """Linux 运行支持契约锁：平台过滤 / 脚本与服务单元 / 路径与 TRT 定位。"""

    def test_platform_gating_hides_csharp_on_non_windows(self):
        import importlib.util
        from unittest import mock

        from xccv import launcher

        spec = importlib.util.spec_from_file_location(
            "xccv_run_linux", REPO / "run.py")
        run_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run_mod)
        with mock.patch.object(run_mod, "IS_WINDOWS", False):
            self.assertFalse(run_mod.platform_supported("csharp_test"))
            self.assertTrue(run_mod.platform_supported("main"))
        with mock.patch.object(run_mod, "IS_WINDOWS", True):
            self.assertTrue(run_mod.platform_supported("csharp_test"))
        with mock.patch.object(launcher, "IS_WINDOWS", False):
            self.assertFalse(launcher.platform_supported("csharp_test"))
            self.assertIsNone(launcher.shell_launch("csharp_test"))
            with self.assertRaises(RuntimeError) as ctx:
                launcher.launch_platform("csharp_test")
            self.assertIn("Windows", str(ctx.exception))
        with mock.patch.object(launcher, "IS_WINDOWS", True):
            self.assertTrue(launcher.platform_supported("csharp_test"))

    def test_deploy_csharp_non_windows_message(self):
        from unittest import mock

        from xccv.bridge.handlers import deploy as deploy_cmd

        with mock.patch.object(deploy_cmd, "IS_WINDOWS", False):
            out = deploy_cmd.deploy_csharp(None, {})
        self.assertFalse(out["ok"])
        self.assertIn("Windows", out["message"])

    def test_linux_scripts_and_service_units(self):
        for rel in ("install.sh", "run_main.sh", "scripts/xccv.desktop",
                    "xccv/service/install_service.sh",
                    "xccv/service/xccv-inference.service"):
            p = REPO / rel
            self.assertTrue(p.is_file(), rel)
            self.assertNotIn(b"\r", p.read_bytes(), rel)
        for sh in sorted((REPO / "scripts").glob("run_*.sh")):
            self.assertIn("run.py ", sh.read_text(encoding="ascii"))
        unit = (REPO / "xccv/service/xccv-inference.service").read_text(
            encoding="utf-8")
        for token in ("ExecStart=", "Restart=on-failure",
                      "NoNewPrivileges=true", "ReadWritePaths="):
            self.assertIn(token, unit)

    def test_platform_paths_and_frontend_no_backslash_join(self):
        env = (REPO / "tools" / "env_check.py").read_text(encoding="utf-8")
        self.assertIn('"bin"', env)
        setup = (REPO / "tools" / "setup_env.py").read_text(encoding="utf-8")
        self.assertIn("IS_WINDOWS", setup)
        self.assertIn("venv/bin/python", setup)
        policy = (REPO / "tools" / "policy_lint.py").read_text(encoding="utf-8")
        self.assertIn("check_webapp_backslash_paths", policy)
        flow = (REPO / "xccv" / "webapp" / "src" / "pages" / "flow"
                / "FlowPage.tsx").read_text(encoding="utf-8")
        self.assertIn("joinPath(dataRoot", flow)
        for name in ("DeployPage.tsx", "CSharpView.tsx"):
            src = (REPO / "xccv" / "webapp" / "src" / "pages" / "deploy"
                   / name).read_text(encoding="utf-8")
            self.assertIn("isLinuxHost", src)

    def test_trt_runtime_lookup_supports_linux(self):
        src = (REPO / "xccv" / "engine" / "model_export.py").read_text(
            encoding="utf-8")
        self.assertIn("libnvinfer.so", src)
        self.assertIn("tensorrt_libs", src)
        self.assertIn("LD_LIBRARY_PATH", src)

    def test_linux_shell_selftest_job_in_ci(self):
        ci = (REPO / ".github" / "workflows" / "ci.yml").read_text(
            encoding="utf-8")
        self.assertIn("linux-shell:", ci)
        self.assertIn("--selftest", ci)
        self.assertIn("libwebkit2gtk-4.1-dev", ci)

    def test_bridge_ws_accepts_shell_and_opaque_origins(self):
        from xccv.bridge import ws_server

        extra = ("http://tauri.localhost", "https://tauri.localhost",
                 "tauri://localhost")
        for origin in ("tauri://localhost", "http://tauri.localhost", "null"):
            self.assertTrue(ws_server._origin_allowed(origin, extra), origin)
        self.assertFalse(
            ws_server._origin_allowed("https://evil.example", extra))
        headers = {"origin": "null"}
        self.assertIsNone(
            ws_server._check_handshake(headers, {"token": "t"}, "t", extra))
        self.assertEqual(
            ws_server._check_handshake(headers, {"token": "bad"}, "t", extra),
            "unauthorized")
        self.assertEqual(
            ws_server._check_handshake({"origin": "https://evil.example"},
                                       {"token": "t"}, "t", extra),
            "origin-not-allowed")

    def test_linux_bridge_diagnostics_and_tray_serialization(self):
        ws = (REPO / "xccv" / "webapp" / "src" / "bridge" / "ws.ts").read_text(
            encoding="utf-8")
        self.assertIn("ev.code", ws)
        srv = (REPO / "xccv" / "bridge" / "ws_server.py").read_text(
            encoding="utf-8")
        self.assertIn("origin=%r", srv)
        lib = (REPO / "xccv" / "webapp" / "src-tauri" / "src"
               / "lib.rs").read_text(encoding="utf-8")
        for token in ("ensure_loopback_proxy_bypass", "monitor_host",
                      "no_proxy", "exited unexpectedly"):
            self.assertIn(token, lib)
        tray = (REPO / "xccv" / "webapp" / "src" / "shell" / "tray.ts").read_text(
            encoding="utf-8")
        self.assertIn("trayQueue", tray)

    def test_linux_desktop_entry_registration(self):
        desktop = (REPO / "xccv" / "webapp" / "src-tauri" / "src"
                   / "desktop.rs").read_text(encoding="utf-8")
        for token in ("StartupWMClass=", "XDG_DATA_HOME", "hicolor",
                      "applications", "write_if_changed"):
            self.assertIn(token, desktop)
        lib = (REPO / "xccv" / "webapp" / "src-tauri" / "src"
               / "lib.rs").read_text(encoding="utf-8")
        self.assertIn("mod desktop;", lib)
        self.assertIn("desktop::register(launch.spec, &app_root);", lib)

    def test_island_hit_region_and_resize(self):
        css = (REPO / "xccv" / "webapp" / "src" / "shell"
               / "shell.css").read_text(encoding="utf-8")
        self.assertIn("pointer-events: none", css)
        self.assertIn("pointer-events: auto", css)
        win = (REPO / "xccv" / "webapp" / "src" / "shell"
               / "windows.ts").read_text(encoding="utf-8")
        self.assertIn("resizable: isLinuxHost()", win)
        page = (REPO / "xccv" / "webapp" / "src" / "shell"
                / "IslandPage.tsx").read_text(encoding="utf-8")
        self.assertIn("LogicalSize(WIDTH, expanded ? PANEL_H : CAPSULE_H)", page)
        for token in ("set_island_input_region", "syncInputRegion",
                      "getBoundingClientRect"):
            self.assertIn(token, page)
        # 宽度/位置不得在展开收起时变动：几何抖动会让光标反复进出胶囊而闪烁
        self.assertNotIn("setPosition", page)
        self.assertNotIn("resizeIsland", page)
        desktop = (REPO / "xccv" / "webapp" / "src-tauri" / "src"
                   / "desktop.rs").read_text(encoding="utf-8")
        for token in ("set_input_region", "input_shape_combine_region",
                      "Region::create", "union_rectangle"):
            self.assertIn(token, desktop)
        lib = (REPO / "xccv" / "webapp" / "src-tauri" / "src"
               / "lib.rs").read_text(encoding="utf-8")
        self.assertIn("fn set_island_input_region", lib)
        self.assertIn("set_island_input_region\n", lib)

    def test_defectgen_token_fallback_and_render_guards(self):
        web = REPO / "xccv" / "defectgen" / "web"
        compat = (web / "js" / "compat.js").read_text(encoding="utf-8")
        for token in ("X-XCcv-Session", "location.hash",
                      "nativeCIB(src)"):
            self.assertIn(token, compat)
        interact = (web / "js" / "interact.js").read_text(encoding="utf-8")
        self.assertIn("drawCursorOverlay", interact)
        self.assertIn("pointerleave", interact)
        self.assertNotIn("if (!drag) { emit('render'); return; }", interact)
        render = (web / "js" / "render.js").read_text(encoding="utf-8")
        for token in ("cursorOverlay", "postMaskRect", "maskDirty",
                      "colorDirty", "REMOTE_PRESENT", "transferToImageBitmap",
                      "mainCtx"):
            self.assertIn(token, render)
        worker = (web / "js" / "worker.js").read_text(encoding="utf-8")
        for token in ("SOFT_CANVAS", "viewCanvas", "renderView",
                      "extractMaskDirty", "REMOTE", "present()",
                      "transferToImageBitmap"):
            self.assertIn(token, worker)
        html = (web / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="cursorOverlay"', html)

    def test_linux_service_spawned_from_lifetime_thread(self):
        # PR_SET_PDEATHSIG 跟随创建线程：桥宿主必须由与进程同生命周期的线程 spawn
        host = (REPO / "xccv" / "webapp" / "src-tauri" / "src"
                / "host.rs").read_text(encoding="utf-8")
        for token in ("PR_SET_PDEATHSIG", "spawn_on_lifetime_thread",
                      "spawn_on_lifetime_thread(cmd)?",
                      "xccv-service-spawner"):
            self.assertIn(token, host)

    @unittest.skipUnless(sys.platform.startswith("linux"),
                         "Linux DataLoader fork smoke")
    def test_dataloader_fork_workers(self):
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        ds = TensorDataset(torch.arange(16, dtype=torch.float32))
        loader = DataLoader(ds, batch_size=4, num_workers=2)
        self.assertEqual(len(list(loader)), 4)


class InstallerProvisionTest(unittest.TestCase):
    """安装器自动准备构建工具链：Node 版本矩阵自动下载 + Rust y/n 选择。"""

    def _load_setup(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "xccv_setup_env_probe", REPO / "tools" / "setup_env.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_version_matrix_pins_node_and_pnpm(self):
        import json

        versions = json.loads(
            (REPO / "tools" / "versions.json").read_text(encoding="utf-8"))
        node_v = versions["node"]
        self.assertRegex(node_v, r"^24\.\d+\.\d+$")
        self.assertEqual(
            (REPO / "xccv" / "webapp" / ".nvmrc").read_text(
                encoding="utf-8").strip(), node_v)
        pkg = (REPO / "xccv" / "webapp" / "package.json").read_text(
            encoding="utf-8")
        self.assertIn(f'"packageManager": "pnpm@{versions["pnpm"]}"', pkg)
        for key in ("win-x64", "linux-x64"):
            self.assertRegex(versions["node_sha256"][key], r"^[0-9a-f]{64}$")

    def test_node_asset_names_and_paths(self):
        mod = self._load_setup()
        self.assertTrue(mod.NODE_VERSION)
        self.assertEqual(mod.node_asset_name("24.24.0", "win", "x64"),
                         "node-v24.24.0-win-x64.zip")
        self.assertEqual(mod.node_asset_name("24.24.0", "linux", "x64"),
                         "node-v24.24.0-linux-x64.tar.xz")
        self.assertEqual(mod.node_asset_name("24.24.0", "darwin", "arm64"),
                         "node-v24.24.0-darwin-arm64.tar.gz")
        self.assertIn(mod.node_platform_key()[0], ("win", "linux", "darwin"))
        self.assertIn(mod.node_platform_key()[1], ("x64", "arm64"))

    def test_ensure_node_disabled_returns_empty(self):
        import tempfile
        from unittest import mock

        mod = self._load_setup()
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(mod.shutil, "which", return_value=None):
            self.assertEqual(mod.ensure_node(Path(td), allow_download=False), "")

    def test_ensure_node_reuses_downloaded_version(self):
        import tempfile
        from unittest import mock

        mod = self._load_setup()
        os_key, arch = mod.node_platform_key()
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(mod.shutil, "which", return_value=None):
            root = Path(td)
            target = (root / "platform_data" / "tools" / "node"
                      / f"v{mod.NODE_VERSION}"
                      / f"node-v{mod.NODE_VERSION}-{os_key}-{arch}")
            exe = mod.node_executable(target)
            exe.parent.mkdir(parents=True, exist_ok=True)
            exe.write_bytes(b"fake")
            got = mod.ensure_node(root, allow_download=False)
            self.assertEqual(Path(got), exe)

    def test_prompt_yes_no_interactive_and_default(self):
        from unittest import mock

        mod = self._load_setup()

        class _Stdin:
            def __init__(self, tty):
                self._tty = tty

            def isatty(self):
                return self._tty

        with mock.patch.object(mod.sys, "stdin", _Stdin(False)):
            self.assertFalse(mod.prompt_yes_no("install rust?"))
        with mock.patch.object(mod.sys, "stdin", _Stdin(True)), \
                mock.patch("builtins.input", return_value="y"):
            self.assertTrue(mod.prompt_yes_no("install rust?"))
        with mock.patch.object(mod.sys, "stdin", _Stdin(True)), \
                mock.patch("builtins.input", return_value="n"):
            self.assertFalse(mod.prompt_yes_no("install rust?"))
        with mock.patch.object(mod.sys, "stdin", _Stdin(True)), \
                mock.patch("builtins.input", return_value=""):
            self.assertFalse(mod.prompt_yes_no("install rust?"))

    def test_linux_build_prereq_detection(self):
        from unittest import mock

        mod = self._load_setup()
        with mock.patch.object(mod.shutil, "which",
                               side_effect=lambda name, *a, **k: f"/usr/bin/{name}"), \
                mock.patch.object(mod.subprocess, "run",
                                  return_value=mock.Mock(returncode=0)):
            self.assertEqual(mod.linux_shell_build_missing(), [])
        with mock.patch.object(mod.shutil, "which",
                               side_effect=lambda name, *a, **k: None):
            missing = mod.linux_shell_build_missing()
        self.assertTrue(any("cc" in m for m in missing))
        self.assertIn("pkg-config", missing)
        with mock.patch.object(mod.shutil, "which",
                               side_effect=lambda name, *a, **k: "/usr/bin/pkg-config"), \
                mock.patch.object(mod.subprocess, "run",
                                  return_value=mock.Mock(returncode=1)):
            missing = mod.linux_shell_build_missing()
        self.assertIn("libwebkit2gtk-4.1-dev", missing)
        self.assertNotIn("C 编译器/链接器 cc（build-essential）", missing)

    def test_cargo_failure_hint_maps_linker_and_pkg_config(self):
        mod = self._load_setup()
        hint = mod.cargo_failure_hint("error: linker `cc` not found")
        self.assertIsNotNone(hint)
        self.assertIn("C 编译器", hint[0])
        self.assertTrue(any("build-essential" in x for x in hint[1]))
        hint = mod.cargo_failure_hint(
            "The system library `webkit2gtk-4.1` required by crate `webkit2gtk-sys` "
            "was not found.\nThe file `pkg-config` was not found")
        self.assertIsNotNone(hint)
        self.assertIn("系统开发库", hint[0])
        self.assertTrue(any("libwebkit2gtk-4.1-dev" in x for x in hint[1]))
        self.assertIsNone(mod.cargo_failure_hint("some unrelated error"))
        hint = mod.cargo_failure_hint("error: linker `link.exe` not found")
        self.assertIsNotNone(hint)
        self.assertIn("MSVC", hint[0])

    def test_install_sh_preflights_build_dependencies(self):
        src = (REPO / "install.sh").read_text(encoding="ascii")
        for token in ("build-essential", "pkg-config", "libwebkit2gtk-4.1-dev",
                      "apt-get install -y", "Install missing build dependencies",
                      "--skip-web"):
            self.assertIn(token, src)
        setup = (REPO / "tools" / "setup_env.py").read_text(encoding="utf-8")
        for token in ("linux_shell_build_missing", "cargo_failure_hint",
                      "libwebkit2gtk-4.1-dev"):
            self.assertIn(token, setup)

    def test_rust_prompt_and_node_download_wired(self):
        src = (REPO / "tools" / "setup_env.py").read_text(encoding="utf-8")
        for token in ("ensure_node", "install_rust", "prompt_yes_no",
                      "--no-download-node", "--node-mirror",
                      "--install-rust", "--no-install-rust",
                      "node_sha256", "npmmirror.com/mirrors/node",
                      "platform_data"):
            self.assertIn(token, src)


class PackagingModernizationTest(unittest.TestCase):
    """wheel 工程静态锁：构建边界、入口单源、引擎零反向依赖、版本单源。"""

    def test_engine_no_app_layer_imports(self):
        """引擎零反向依赖：xccv/engine 的 import 面不得越过引擎包顶。"""
        import ast

        offenders = []
        for p in sorted((REPO / "xccv" / "engine").rglob("*.py")):
            rel = p.relative_to(REPO).as_posix()
            if "__pycache__" in rel:
                continue
            pkg = rel.split("/")[:-1]
            tree = ast.parse(p.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        parts = a.name.split(".")
                        if parts[0] == "xccv" and (len(parts) == 1
                                                   or parts[1] != "engine"):
                            offenders.append(f"{rel}:{node.lineno} import {a.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        depth = node.level - 1
                        base = pkg[: len(pkg) - depth] if depth <= len(pkg) else []
                        target = ".".join(
                            base + (node.module.split(".") if node.module else []))
                    else:
                        target = node.module or ""
                    parts = target.split(".")
                    if parts[0] == "xccv" and (len(parts) == 1
                                               or parts[1] != "engine"):
                        offenders.append(
                            f"{rel}:{node.lineno} from {target!r} import …")
        # 白名单：engine/__init__.py 的版本回退链（engine-only 安装无
        # xccv/__init__.py，import 失败即走 except 分支，不产生行为差异）
        offenders = [o for o in offenders
                     if not o.startswith("xccv/engine/__init__.py:")
                     or "from 'xccv' import" not in o]
        self.assertEqual([], offenders, f"引擎反向依赖应用层：{offenders}")

    def test_pyproject_single_package_boundaries(self):
        """单包构建边界：hatchling + 动态版本 + 静态基础依赖 + 双入口 + 排除面。"""
        import tomllib

        data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual("hatchling.build", data["build-system"]["build-backend"])
        proj = data["project"]
        self.assertEqual({"xccv": "xccv.cli:main",
                          "xccv-engine": "xccv.engine.cli:main"}, proj["scripts"])
        self.assertEqual(["version"], proj["dynamic"])  # 依赖为静态清单（无元数据钩子）
        self.assertIn("numpy==2.4.6", proj["dependencies"])
        extras = proj["optional-dependencies"]
        self.assertNotIn("core", extras)  # 基础依赖已随包，core extra 退役
        self.assertIn("torch", extras)
        self.assertIn("web", extras)
        self.assertIn("dev", extras)
        # torch/torchvision 必须按显卡官方源单独安装，不得裸钉进 extras
        for pin in extras["torch"]:
            self.assertFalse(pin.startswith(("torch==", "torchvision==")), pin)
        self.assertEqual("xccv/__init__.py",
                         data["tool"]["hatch"]["version"]["path"])
        wheel = data["tool"]["hatch"]["build"]["targets"]["wheel"]
        # 引擎代码随包（单包口径）：不得整体排除引擎或 weights 目录
        #（weights 顶层 loader .py 必须随包；二进制由家族子目录排除 +
        #  内容断言门禁任何权重二进制混入）
        self.assertNotIn("xccv/engine/**", wheel["exclude"])
        self.assertNotIn("xccv/engine/weights/**", wheel["exclude"])
        for family in ("dino", "dinov2", "sam", "tensorrt", "torch", "ultralytics"):
            self.assertIn(f"xccv/engine/weights/{family}/**", wheel["exclude"])
        # weights 源码目录只允许已知家族子目录 + 顶层 .py（防新家族二进制漏排）
        entries = [e for e in (REPO / "xccv" / "engine" / "weights").iterdir()
                   if e.is_dir() and e.name != "__pycache__"]
        known = {"dino", "dinov2", "sam", "tensorrt", "torch", "ultralytics"}
        for entry in entries:
            self.assertIn(entry.name, known,
                          f"新增权重家族 {entry.name} 须同步补 wheel/sdist 排除")
        for token in ("xccv/defectgen/testdata/**", "xccv/webapp/src/**",
                      "xccv/webapp/src-tauri/**", "xccv/webapp/node_modules/**",
                      "xccv/webapp/dist/**"):
            self.assertIn(token, wheel["exclude"])
        sdist = data["tool"]["hatch"]["build"]["targets"]["sdist"]
        # sdist 不整体排除 webapp（locales 须随 sdist 供 wheel 复构建）
        self.assertNotIn("xccv/webapp/**", sdist["exclude"])
        self.assertNotIn("xccv/engine/weights/**", sdist["exclude"])

    def test_entry_mapping_single_source(self):
        """平台入口单一映射：run.py/launcher 均取自 xccv.entrypoints（纯标准库）。"""
        import ast

        ep = (REPO / "xccv" / "entrypoints.py").read_text(encoding="utf-8")
        self.assertIn("from xccv.entrypoints import",
                      (REPO / "run.py").read_text(encoding="utf-8"))
        self.assertIn("from .entrypoints import",
                      (REPO / "xccv" / "launcher.py").read_text(encoding="utf-8"))
        mods = set()
        for node in ast.walk(ast.parse(ep)):
            if isinstance(node, ast.Import):
                mods |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mods.add((node.module or "").split(".")[0])
        self.assertTrue(mods <= {"os", "pathlib", "__future__"}, mods)

    def test_wheel_toolchain_present(self):
        for rel in ("tools/check_wheel_contents.py", "tools/build_wheels.py",
                    "tools/sync_version.py", "tools/installed_contract.py",
                    "docker/Dockerfile"):
            self.assertTrue((REPO / rel).is_file(), rel)

    def test_dataset_stats_engine_move(self):
        """数据集统计实现唯一定位于引擎包（剪枝子进程零应用层依赖）；
        训练侧旧兼容再导出文件已退役，不得复健。"""
        from xccv.engine.dataset.stats import collect_stats as engine_impl

        self.assertFalse(
            (REPO / "xccv" / "training" / "dataset_stats.py").exists(),
            "xccv/training/dataset_stats.py 兼容层已退役")
        self.assertTrue(callable(engine_impl))

    def test_version_sync_check(self):
        """版本单源：mock/10×tauri.conf/11×Cargo 全载体与 xccv/__init__ 一致。"""
        import subprocess

        r = subprocess.run(
            [sys.executable, str(REPO / "tools" / "sync_version.py"), "--check"],
            check=False, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=120, cwd=str(REPO))
        self.assertEqual(0, r.returncode, (r.stdout or "") + (r.stderr or ""))

    def test_cli_and_engine_cli_parsers(self):
        """CLI 面：xccv 五子命令与 xccv-engine 三子命令解析契约。"""
        from xccv.cli import build_parser as app_parser
        from xccv.engine.cli import build_parser as eng_parser

        p = app_parser()
        self.assertEqual("doctor", p.parse_args(["doctor"]).command)
        self.assertEqual(8600, p.parse_args(["service", "--port", "8600"]).port)
        br = p.parse_args(["bridge", "--key", "main", "--allow-origin", "http://x"])
        self.assertEqual(["http://x"], br.allow_origin)
        sh = p.parse_args(["shell", "training", "--extra"])
        self.assertEqual("training", sh.platform)
        self.assertEqual(["--extra"], sh.extra)
        e = eng_parser()
        pr = e.parse_args(["predict", "--model", "m.pt", "--image", "x.png"])
        self.assertEqual("predict", pr.command)
        self.assertEqual("ov", e.parse_args(
            ["export", "--src", "a", "--dst", "b", "--backend", "ov"]).backend)
        with self.assertRaises(SystemExit):
            e.parse_args(["predict", "--model", "m.pt"])  # 缺必选 --image
        # 版本单源：xccv-engine 的版本输出与主包一致（单一发行包）
        import contextlib
        import io

        from xccv import __version__
        from xccv.engine import cli as eng_cli

        self.assertEqual(__version__, eng_cli._engine_version())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(0, eng_cli.main(["version"]))
        self.assertEqual("xccv-engine " + __version__, buf.getvalue().strip())


class HotfixRegressionLocksTest(unittest.TestCase):
    """热补丁增补批静态回归锁（壳/前端/服务/工具链的增量缺陷）。"""

    def test_flow_shell_global_tauri_and_token_log_stripped(self):
        import json

        flow = json.loads((REPO / "xccv" / "webapp" / "src-tauri" / "apps"
                           / "flow" / "tauri.conf.json").read_text(encoding="utf-8"))
        main = json.loads((REPO / "xccv" / "webapp" / "src-tauri" / "apps"
                           / "main" / "tauri.conf.json").read_text(encoding="utf-8"))
        self.assertTrue(flow["app"]["withGlobalTauri"])
        self.assertFalse(main["app"]["withGlobalTauri"])
        lib = (REPO / "xccv" / "webapp" / "src-tauri" / "src"
               / "lib.rs").read_text(encoding="utf-8")
        self.assertIn("split('#')", lib)
        self.assertIn("if !launch.selftest", lib)

    def test_host_platform_from_bootstrap_not_ua(self):
        plat = (REPO / "xccv" / "webapp" / "src" / "lib"
                / "platform.ts").read_text(encoding="utf-8")
        self.assertIn("setHostPlatform", plat)
        self.assertIn("hostPlatform === 'linux'", plat)
        self.assertNotIn("userAgent", plat)
        prefs = (REPO / "xccv" / "webapp" / "src" / "app"
                 / "preferences.ts").read_text(encoding="utf-8")
        self.assertIn("setHostPlatform(info.platform)", prefs)

    def test_rust_runtime_hardening_locks(self):
        host = (REPO / "xccv" / "webapp" / "src-tauri" / "src"
                / "host.rs").read_text(encoding="utf-8")
        for token in ("XDG_RUNTIME_DIR", "kill_group", "killpg"):
            self.assertIn(token, host)
        log = (REPO / "xccv" / "webapp" / "src-tauri" / "src"
               / "logger.rs").read_text(encoding="utf-8")
        self.assertIn("ensure_open", log)
        desk = (REPO / "xccv" / "webapp" / "src-tauri" / "src"
                / "desktop.rs").read_text(encoding="utf-8")
        self.assertIn("return Ok(())", desk)

    def test_bridge_overflow_terminal_and_sentinel(self):
        ws = (REPO / "xccv" / "bridge" / "ws_server.py").read_text(encoding="utf-8")
        self.assertIn("_is_terminal_event", ws)
        self.assertIn("isinstance(it, dict)", ws)
        self.assertIn("O_EXCL", ws)
        err = (REPO / "xccv" / "webapp" / "src" / "bridge"
               / "errorHints.tsx").read_text(encoding="utf-8")
        self.assertIn("bridge_overflow", err)

    def test_service_hardening_locks(self):
        rs = (REPO / "xccv" / "service" / "install_service.sh").read_text(
            encoding="utf-8")
        for token in ("install -d", "chown", "RUN_GROUP", "stat -c %U"):
            self.assertIn(token, rs)
        unit = (REPO / "xccv" / "service" / "xccv-inference.service").read_text(
            encoding="utf-8")
        self.assertIn('ExecStart="__XCCV_PY__"', unit)
        self.assertIn('WorkingDirectory="__XCCV_ROOT__"', unit)
        self.assertIn("StandardOutput=journal", unit)
        ws = (REPO / "xccv" / "service" / "api" / "routes_ws.py").read_text(
            encoding="utf-8")
        self.assertIn("_HANDSHAKE_TIMEOUT_S", ws)
        self.assertIn("asyncio.wait_for", ws)
        dg = (REPO / "xccv" / "defectgen" / "backend" / "app.py").read_text(
            encoding="utf-8")
        self.assertIn("_SAM_LOCK", dg)
        for name in ("api_composite", "api_scene_preview", "api_poisson_preview",
                     "api_paint_defect", "api_instance_preview",
                     "api_placement_map", "api_raw_encode"):
            self.assertNotIn(f"async def {name}", dg)
            self.assertIn(f"def {name}", dg)
        fl = (REPO / "xccv" / "service" / "core" / "flow_manager.py").read_text(
            encoding="utf-8")
        self.assertIn("unpack_to_dir_with_notices", fl)
        self.assertIn("acquire(timeout=self._lock_wait)", fl)

    def test_tooling_hardening_locks(self):
        bw = (REPO / "tools" / "build_wheels.py").read_text(encoding="utf-8")
        self.assertIn("_git_tracked", bw)
        self.assertIn("SHA256SUMS.txt", bw)
        cw = (REPO / "tools" / "check_wheel_contents.py").read_text(
            encoding="utf-8")
        self.assertIn("_junk_member", cw)
        pk = (REPO / "tools" / "pack_linux_release.py").read_text(encoding="utf-8")
        self.assertIn("mtime=0", pk)
        ci = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("permissions:", ci)
        tc = (REPO / "xccv" / "webapp" / "src-tauri"
              / "rust-toolchain.toml").read_text(encoding="utf-8")
        self.assertIn("channel = ", tc)
        self.assertIn("--default-toolchain 1.100.1", ci)


class PipInstallFormsTest(unittest.TestCase):
    """app_paths 三形态与安装态数据根（XCCV_HOME；运行数据不进 site-packages）。"""

    def test_dev_form(self):
        from xccv import app_paths

        self.assertFalse(app_paths.is_installed())
        self.assertFalse(app_paths.is_pip_install())
        self.assertEqual(REPO, app_paths.app_root())

    def test_data_root_xccv_home_priority(self):
        import os
        from unittest import mock

        from xccv import app_paths

        fake = Path("Z:/venvs/x/Lib/site-packages/xccv/app_paths.py")
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(app_paths, "_module_path",
                                  return_value=fake), \
                mock.patch.dict(os.environ, {"XCCV_HOME": td}):
            self.assertEqual(Path(td).resolve(), app_paths.data_root())
            self.assertEqual(Path(td).resolve(), app_paths.app_root())

    def test_pip_install_form_uses_data_root(self):
        import os
        from unittest import mock

        from xccv import app_paths
        from xccv.engine import app_bridge

        fake = Path("Z:/venvs/x/Lib/site-packages/xccv/app_paths.py")
        with mock.patch.object(app_paths, "_module_path", return_value=fake), \
                mock.patch.dict(os.environ, {"XCCV_HOME": "Z:/xccv-home"}):
            self.assertTrue(app_paths.is_installed())
            self.assertTrue(app_paths.is_pip_install())
            self.assertEqual(Path("Z:/xccv-home").resolve(),
                             app_paths.app_root())
            # 权重经 app_bridge 注入后落数据根，不写 site-packages
            self.assertEqual(Path("Z:/xccv-home/weights").resolve(),
                             app_bridge.weights_dir_or_none())

    def test_legacy_app_layout_root(self):
        import os
        import sys
        from unittest import mock

        from xccv import app_paths

        fake = Path("C:/inst/app/Lib/site-packages/xccv/app_paths.py")
        with mock.patch.object(app_paths, "_module_path", return_value=fake), \
                mock.patch.object(sys, "prefix", "C:\\inst\\app"), \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("XCCV_HOME", None)
            self.assertTrue(app_paths.is_installed())
            self.assertFalse(app_paths.is_pip_install())
            self.assertEqual(Path("C:/inst"), app_paths.app_root())

    def test_doctor_and_cli_surface(self):
        import contextlib
        import io

        from xccv.cli import main as cli_main
        from xccv.doctor import collect_doctor

        lines, core_ok = collect_doctor()
        self.assertTrue(lines)
        self.assertTrue(core_ok)  # 测试环境 numpy/cv2/PIL/yaml 齐备
        self.assertIn("安装形态: dev", "\n".join(lines))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(0, cli_main(["version"]))
            self.assertEqual(0, cli_main(["doctor"]))
        out = buf.getvalue()
        self.assertIn("xccv", out)
        self.assertIn("安装形态", out)


if __name__ == "__main__":
    unittest.main()
