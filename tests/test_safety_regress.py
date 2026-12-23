"""路径穿越与信任链安全回归：白名单绕过、信任链与域名伪造防护。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


class FlowAliasSafetyTest(unittest.TestCase):
    """FlowManager.load 别名净化 + 落点必须位于流程数据目录内。"""

    def test_malicious_alias_stays_inside_data_dir(self):
        from xccv.service.core import flow_manager as fm

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            flow_file = root / "flow.json"
            flow_file.write_text(json.dumps({"nodes": []}), encoding="utf-8")
            data_dir = root / "flow_pkgs"
            cfg = SimpleNamespace(allow_any_path=True, model_dirs=[])
            fake_mod = SimpleNamespace(FlowSession=lambda: object())
            with mock.patch.object(fm, "_FLOW_DATA_DIR", data_dir), \
                    mock.patch.dict(sys.modules, {
                        "xccv.modeltools.flow_session": fake_mod}):
                mgr = fm.FlowManager(max_loaded=2)
                entry = mgr.load(flow_file, "/../../../../evil", cfg)
                self.assertNotIn("/", entry.flow_id)
                self.assertNotIn("\\", entry.flow_id)
                self.assertNotIn("..", entry.flow_id)
                pkg_dir = (data_dir / entry.flow_id).resolve()
                self.assertEqual(pkg_dir.parent, data_dir.resolve())
                self.assertTrue(pkg_dir.is_dir())
                # 失败路径不留半成品目录
                bad = root / "bad.json"
                bad.write_text(json.dumps({"nodes": [{"properties": {
                    "model_file": str(root / "x.onnx")}}]}),
                    encoding="utf-8")
                strict = SimpleNamespace(allow_any_path=False, model_dirs=[])
                from xccv.service.security import PathNotAllowed
                with self.assertRaises(PathNotAllowed):
                    mgr.load(bad, "样本", strict)
                leftovers = [p.resolve() for p in data_dir.iterdir()
                             if p.name.startswith("flow-") and p.resolve() != pkg_dir]
                self.assertEqual(leftovers, [])


class FlowWhitelistBypassTest(unittest.TestCase):
    """flow_manager._check_flow_model_paths 覆盖 model_file/model_path 与全部后缀。"""

    def test_model_file_and_suffixes_checked(self):
        from xccv.service.core.flow_manager import _check_flow_model_paths
        from xccv.service.security import PathNotAllowed

        with tempfile.TemporaryDirectory() as td:
            allowed = Path(td) / "models"
            allowed.mkdir()
            outside = Path(td) / "outside.onnx"
            cfg = SimpleNamespace(allow_any_path=False, model_dirs=[str(allowed)])

            ok_flow = {"nodes": [{"properties": {
                "model_file": str(allowed / "best.onnx")}}]}
            _check_flow_model_paths(ok_flow, cfg)

            for node_props in (
                {"model_file": str(outside)},
                {"model_path": str(outside)},
                {"model_file": str(Path(td) / "x.ovir")},
            ):
                with self.assertRaises(PathNotAllowed):
                    _check_flow_model_paths({"nodes": [{"properties": node_props}]}, cfg)


class ProjectNameTraversalTest(unittest.TestCase):
    """项目名 . / .. 与越界路径一律拒绝；删除不得越出项目目录。"""

    def test_validate_name_blocks_dot_names(self):
        from xccv.training.project import validate_name

        for bad in ("", ".", "..", "../x", "a/b", "a\\b", "x."):
            with self.assertRaises(ValueError, msg=bad):
                validate_name(bad)
        self.assertEqual(validate_name("项目A"), "项目A")

    def test_delete_and_load_cannot_escape_projects_dir(self):
        from xccv.training import project as pj

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            projects = root / "projects"
            projects.mkdir()
            outside = root / "outside"
            outside.mkdir()
            (outside / "project.json").write_text(json.dumps({}), encoding="utf-8")
            with mock.patch.object(pj, "PROJECTS_DIR", projects):
                with self.assertRaises(ValueError):
                    pj.delete_project("..")
                with self.assertRaises(ValueError):
                    pj.delete_project("../outside")
                with self.assertRaises(ValueError):
                    pj.load_project("..")
                self.assertTrue(outside.is_dir())
                self.assertTrue((outside / "project.json").is_file())


class OfficialHostTest(unittest.TestCase):
    """官方下载域必须精确主机或真子域，禁止后缀拼接伪造。"""

    def test_suffix_spoof_rejected(self):
        from xccv.engine.weights.ensure_family_weights import _is_official_url

        for good in (
            "https://github.com/a/b",
            "https://huggingface.co/x/y",
            "https://dl.fbaipublicfiles.com/x.pth",
            "https://download.pytorch.org/models/a.pth",
        ):
            self.assertTrue(_is_official_url(good), good)
        for bad in (
            "https://evilgithub.com/a",
            "https://not-huggingface.co/x",
            "https://github.com.evil.com/a",
            "https://assets.ultralytics.com.evil.org/x",
            "file:///C:/x.pth",
        ):
            self.assertFalse(_is_official_url(bad), bad)


def _fake_request(peer, xff, trusted):
    headers = {"x-forwarded-for": xff} if xff is not None else {}
    return SimpleNamespace(
        client=SimpleNamespace(host=peer), headers=headers,
        app=SimpleNamespace(state=SimpleNamespace(
            config=SimpleNamespace(trusted_proxies=trusted))))


class XffTrustChainTest(unittest.TestCase):
    """XFF 跳点须为合法 IP；伪造 localhost 不得被当回环。"""

    def test_spoofed_localhost_not_loopback(self):
        from xccv.service.api import deps

        trusted = ["127.0.0.1/32"]
        self.assertFalse(deps.is_loopback_client(
            _fake_request("127.0.0.1", "localhost", trusted)))
        self.assertFalse(deps.is_loopback_client(
            _fake_request("127.0.0.1", "203.0.113.5", trusted)))
        self.assertFalse(deps.is_loopback_client(
            _fake_request("127.0.0.1", "127.0.0.1, 203.0.113.5", trusted)))
        self.assertTrue(deps.is_loopback_client(
            _fake_request("127.0.0.1", "127.0.0.1", trusted)))
        self.assertTrue(deps.is_loopback_client(
            _fake_request("127.0.0.1", "::1", trusted)))
        # 对端非可信代理：XFF 完全不采信
        self.assertFalse(deps.is_loopback_client(
            _fake_request("203.0.113.9", "127.0.0.1", trusted)))
        self.assertEqual(
            deps.actual_client_ip(_fake_request("127.0.0.1", "localhost", trusted)),
            "localhost")


class WsServerOriginTest(unittest.TestCase):
    """桥宿主 Origin 精确匹配，不接受 localhost.evil.com 之类前缀伪装。"""

    def test_origin_exact_host(self):
        from xccv.bridge import ws_server as ws

        for good in ("http://localhost:5173", "http://127.0.0.1:8766",
                     "http://[::1]:5173", "http://tauri.localhost",
                     "https://tauri.localhost", "tauri://localhost"):
            self.assertTrue(ws._origin_allowed(good), good)
        for bad in ("http://localhost.evil.com", "http://127.0.0.1.evil.com",
                    "https://localhost:5173", "http://evil.com",
                    "http://tauri.localhost.evil.com", "tauri://evil.com",
                    "tauri://tauri.localhost"):
            self.assertFalse(ws._origin_allowed(bad), bad)
        # 额外白名单仅接受完整 Origin 串
        self.assertTrue(ws._origin_allowed("https://build.example",
                                           ("https://build.example",)))

    def test_handshake_requires_token(self):
        from xccv.bridge import ws_server as ws

        tok = "t0k"
        headers = lambda origin, token: {"origin": origin,  # noqa: E731
                                         "authorization": f"Bearer {token}"}
        self.assertIsNone(ws._check_handshake(headers("", tok), {}, tok))
        self.assertEqual(
            ws._check_handshake(headers("", "nope"), {}, tok), "unauthorized")
        self.assertEqual(
            ws._check_handshake(headers("https://evil.com", tok), {}, tok),
            "origin-not-allowed")
        self.assertIsNone(ws._check_handshake({"origin": ""},
                                              {"token": tok}, tok))


class CustomOpIdTest(unittest.TestCase):
    """自定义算子按 id 读写删前必须通过白名单，防越界 .op.json 访问。"""

    def test_traversal_id_rejected(self):
        from xccv.engine.flow import custom_ops as co

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "ops"
            root.mkdir()
            outside = Path(td) / "evil.op.json"
            outside.write_text("{}", encoding="utf-8")
            for op_id in ("../evil", "..\\evil", "", "Bad-ID"):
                with self.assertRaises(ValueError, msg=op_id):
                    co.read_op(op_id, root=root)
                with self.assertRaises(ValueError, msg=op_id):
                    co.delete_op(op_id, root=root)
                with self.assertRaises(ValueError, msg=op_id):
                    co.export_xcvop(op_id, Path(td) / "out.xcvop", root=root)
            self.assertTrue(outside.is_file())


if __name__ == "__main__":
    unittest.main()
