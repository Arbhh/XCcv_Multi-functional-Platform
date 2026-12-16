"""平台能力层回归：Windows 专有调用集中收口 + 非 Windows 安全降级。

纯逻辑/静态契约：不弹窗、不启动外部进程、不依赖真实 GPU/编译器。
"""

import ast
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from xccv import platform_win as pw


class PlatformWinBasicsTest(unittest.TestCase):
    """模块基本契约：零 Qt/torch、旗标与平台判断正确。"""

    def test_module_is_stdlib_only(self):
        tree = ast.parse((REPO / "xccv" / "platform_win.py").read_text(
            encoding="utf-8"))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
        for banned in ("PyQt5", "torch", "numpy", "cv2"):
            self.assertNotIn(banned, roots)

    def test_is_windows_flag(self):
        self.assertEqual(pw.IS_WINDOWS, sys.platform == "win32")

    def test_no_window_flags(self):
        if pw.IS_WINDOWS:
            self.assertEqual(pw.NO_WINDOW_FLAGS,
                             getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.assertNotEqual(pw.NO_WINDOW_FLAGS, 0)
        else:
            self.assertEqual(pw.NO_WINDOW_FLAGS, 0)


class TightenAclTest(unittest.TestCase):
    """密钥文件权限收紧：Windows icacls / POSIX chmod 0600。"""

    def test_tighten_real_file(self):
        import stat

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "secret.json"
            p.write_text('{"k": "v"}', encoding="utf-8")
            ok = pw.tighten_file_acl(p)
            self.assertTrue(ok)
            self.assertEqual(p.read_text(encoding="utf-8"), '{"k": "v"}')
            if os.name == "posix" and not pw.IS_WINDOWS:
                self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)

    def test_tighten_posix_chmod_failure_returns_false(self):
        p = Path("dummy")
        with mock.patch.object(pw, "IS_WINDOWS", False), \
                mock.patch.object(pw, "IS_POSIX", True), \
                mock.patch.object(pw.os, "chmod", side_effect=OSError("deny")):
            self.assertFalse(pw.tighten_file_acl(p))

    def test_tighten_windows_icacls_failure_returns_false(self):
        fail = mock.Mock(returncode=1, stdout=b"", stderr=b"err")
        with mock.patch.object(pw, "IS_WINDOWS", True), \
                mock.patch.object(pw, "_run_capture", return_value=fail):
            self.assertFalse(pw.tighten_file_acl(Path("dummy")))


class KillTreeTest(unittest.TestCase):
    """进程树终止：非法输入拒绝 + 平台分支调用正确命令/降级。"""

    def test_rejects_invalid_pid(self):
        self.assertFalse(pw.kill_process_tree(0))
        self.assertFalse(pw.kill_process_tree(-5))
        self.assertFalse(pw.kill_process_tree("abc"))

    def test_windows_uses_taskkill(self):
        ok = mock.Mock(returncode=0)
        with mock.patch.object(pw, "IS_WINDOWS", True), \
                mock.patch.object(pw, "_run_capture", return_value=ok) as rc:
            self.assertTrue(pw.kill_process_tree(123))
        cmd = rc.call_args.args[0]
        self.assertEqual(cmd, ["taskkill", "/PID", "123", "/T", "/F"])

    def test_windows_taskkill_failure(self):
        bad = mock.Mock(returncode=128)
        with mock.patch.object(pw, "IS_WINDOWS", True), \
                mock.patch.object(pw, "_run_capture", return_value=bad):
            self.assertFalse(pw.kill_process_tree(123))

    def test_posix_killpg_fallback(self):
        with mock.patch.object(pw, "IS_WINDOWS", False), \
                mock.patch.object(pw.signal, "SIGKILL", create=True), \
                mock.patch.object(pw.os, "getpgid", create=True,
                                  return_value=77), \
                mock.patch.object(pw.os, "killpg", create=True) as kpg:
            self.assertTrue(pw.kill_process_tree(123))
        kpg.assert_called_once()

    def test_posix_missing_process_returns_false(self):
        with mock.patch.object(pw, "IS_WINDOWS", False), \
                mock.patch.object(pw.signal, "SIGKILL", create=True), \
                mock.patch.object(pw.os, "killpg", create=True), \
                mock.patch.object(pw.os, "getpgid", create=True,
                                  side_effect=ProcessLookupError()):
            self.assertFalse(pw.kill_process_tree(123))


class ToolProbeTest(unittest.TestCase):
    """csc / nvidia-smi 探测与默认程序打开。"""

    def test_find_csc_result_consistent(self):
        found = pw.find_csc()
        if pw.IS_WINDOWS:
            if found is not None:
                self.assertTrue(found.is_file())
                self.assertEqual(found.name.lower(), "csc.exe")
        else:
            self.assertIsNone(found)

    def test_find_nvidia_smi_path_first(self):
        with mock.patch.object(pw.shutil, "which",
                               return_value="/fake/nvidia-smi"):
            self.assertEqual(pw.find_nvidia_smi(), "/fake/nvidia-smi")

    def test_find_nvidia_smi_none_when_absent(self):
        with mock.patch.object(pw.shutil, "which", return_value=None), \
                mock.patch.object(pw, "IS_WINDOWS", False):
            self.assertIsNone(pw.find_nvidia_smi())

    def test_open_path_empty(self):
        self.assertFalse(pw.open_path(""))

    def test_open_path_windows_failure(self):
        with mock.patch.object(pw, "IS_WINDOWS", True), \
                mock.patch.object(pw.os, "startfile", create=True,
                                  side_effect=OSError("no assoc")):
            self.assertFalse(pw.open_path("x.txt"))

    def test_open_path_windows_success(self):
        with mock.patch.object(pw, "IS_WINDOWS", True), \
                mock.patch.object(pw.os, "startfile", create=True) as sf:
            self.assertTrue(pw.open_path("x.txt"))
        sf.assert_called_once_with("x.txt")

    def test_open_path_posix_uses_xdg_open(self):
        with mock.patch.object(pw, "IS_WINDOWS", False), \
                mock.patch.object(pw.sys, "platform", "linux"), \
                mock.patch.object(pw.subprocess, "Popen") as popen:
            self.assertTrue(pw.open_path("x.txt"))
        self.assertEqual(popen.call_args.args[0][0], "xdg-open")

    def test_open_path_posix_missing_tool_returns_false(self):
        with mock.patch.object(pw, "IS_WINDOWS", False), \
                mock.patch.object(pw.sys, "platform", "linux"), \
                mock.patch.object(pw.subprocess, "Popen",
                                  side_effect=FileNotFoundError()):
            self.assertFalse(pw.open_path("x.txt"))

    def test_reveal_path_windows_uses_explorer(self):
        with mock.patch.object(pw, "IS_WINDOWS", True), \
                mock.patch.object(pw.subprocess, "Popen") as popen:
            self.assertTrue(pw.reveal_path("E:/a/b.txt"))
        self.assertEqual(popen.call_args.args[0][0], "explorer")
        self.assertIn("/select,", popen.call_args.args[0])


class WindowsCallsConsolidatedTest(unittest.TestCase):
    """全仓收口守卫：Windows 专有调用只允许出现在 platform_win.py。"""

    _BANNED_ATTRS = ("startfile",)
    _BANNED_LITERALS = ("taskkill", "icacls", "explorer", "nvidia-smi")
    _BANNED_PATH_FRAGMENT = "Framework64\\v4.0.30319\\csc.exe"

    def _iter_sources(self):
        base = REPO / "xccv"
        for path in base.rglob("*.py"):
            rel = path.relative_to(REPO).as_posix()
            if rel == "xccv/platform_win.py":
                continue
            if "/webapp/" in f"/{rel}" or "__pycache__" in rel:
                continue
            yield path, rel

    def test_no_direct_windows_calls_outside_platform_win(self):
        offenders = []
        for path, rel in self._iter_sources():
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError):
                continue
            docstrings = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef,
                                     ast.FunctionDef, ast.AsyncFunctionDef)):
                    body = getattr(node, "body", [])
                    if body and isinstance(body[0], ast.Expr) and \
                            isinstance(body[0].value, ast.Constant) and \
                            isinstance(body[0].value.value, str):
                        docstrings.add(id(body[0].value))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and \
                        node.attr in self._BANNED_ATTRS and \
                        isinstance(node.value, ast.Name) and \
                        node.value.id == "os":
                    offenders.append(f"{rel}:{node.lineno}: os.{node.attr}")
                elif isinstance(node, ast.Constant) and \
                        isinstance(node.value, str) and \
                        id(node) not in docstrings:
                    value = node.value
                    if value in self._BANNED_LITERALS or \
                            self._BANNED_PATH_FRAGMENT in value:
                        offenders.append(
                            f"{rel}:{node.lineno}: literal {value[:40]!r}")
        self.assertEqual(offenders, [],
                         "Windows 专有调用未收口到 platform_win.py：\n"
                         + "\n".join(offenders))


if __name__ == "__main__":
    unittest.main()
