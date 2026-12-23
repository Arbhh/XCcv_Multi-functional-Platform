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
        self.assertEqual(got.get("id"), "a")
        types = [e.get("error", {}).get("type")
                 for e in events if not e.get("ok")]
        self.assertIn("superseded", types)
        self.assertNotIn("Superseded", types)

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

        from xccv import launcher

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            training_exe = root / launcher.SHELL_EXE_NAMES["training"]
            deploy_exe = root / launcher.SHELL_EXE_NAMES["deploy"]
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
            name = launcher.SHELL_EXE_NAMES["training"]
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

        from xccv import launcher

        root = Path(__file__).resolve().parents[1] / "xccv" / "webapp" / "src-tauri"
        products = set()
        for key in launcher.SHELL_KEYS:
            app_dir = root / "apps" / key
            self.assertTrue((app_dir / "src" / "main.rs").is_file(), key)
            self.assertTrue((app_dir / "build.rs").is_file(), key)
            cargo = (app_dir / "Cargo.toml").read_text(encoding="utf-8")
            bin_name = launcher.SHELL_EXE_NAMES[key]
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


if __name__ == "__main__":
    unittest.main()
