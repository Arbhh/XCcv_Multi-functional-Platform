"""Central layer for Windows-specific platform capabilities.

All Windows-only calls in the codebase are routed through this module:

- ``tighten_file_acl``: tighten file permissions (Windows icacls; POSIX chmod 0600)
- ``kill_process_tree``: terminate a process tree (Windows taskkill /T /F; POSIX process group)
- ``find_csc``: locate the .NET Framework C# compiler (C# demo build)
- ``find_nvidia_smi``: locate the nvidia-smi executable (GPU status and installer probe)
- ``open_path`` / ``reveal_path``: open a file/URL with the default app, reveal in file manager
- ``NO_WINDOW_FLAGS``: no-console-window flag for child processes (0 on non-Windows)

Standard library only, zero Qt / zero torch: importable by shell, service, engine, and tools.
Non-Windows platforms always return safe degraded results without raising; desktop UI
capabilities are out of scope.
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

log = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"
IS_POSIX = os.name == "posix"
# Windows 子进程不弹控制台窗口：界面层经 pythonw 拉起时无控制台可继承，
# 控制台程序默认各新建一张可见窗口。CREATE_NO_WINDOW 改发隐藏控制台，
# 孙进程（DataLoader 工作进程等）随之继承，整棵进程树无窗口。
NO_WINDOW_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if IS_WINDOWS else 0

_CSC_CANDIDATES = (
    r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
    r"C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe",
)
_NVIDIA_SMI_FALLBACK = r"C:\Windows\System32\nvidia-smi.exe"


def _run_capture(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    """Run an external command with hidden window and capture output (no check raise)."""
    return subprocess.run(cmd, capture_output=True, timeout=timeout,
                          check=False, creationflags=NO_WINDOW_FLAGS)


def _decode_output(raw: bytes | None) -> str:
    """Decode external command bytes: UTF-8 first, Windows console codec fallback."""
    raw = raw or b""
    for enc in ("utf-8", "mbcs"):
        try:
            return raw.decode(enc).strip()
        except (UnicodeDecodeError, LookupError):
            continue
    return ""


def tighten_file_acl(path: Path) -> bool:
    """Tighten file permissions: drop ACL inheritance, keep user/SYSTEM/Admins only.

    Windows uses icacls; POSIX falls back to chmod 0600; other platforms return False.
    Best effort: failures never raise (only debug logged) and never block the caller.
    """
    path = Path(path)
    if IS_WINDOWS:
        try:
            who = _decode_output(_run_capture(["whoami"], timeout=5).stdout)
            if not who:
                return False
            proc = _run_capture(
                ["icacls", str(path), "/inheritance:r", "/grant:r",
                 f"{who}:F", "*S-1-5-18:F", "*S-1-5-32-544:F"],
                timeout=15)
            if proc.returncode != 0:
                log.debug("ACL tighten ineffective: %s",
                          _decode_output(proc.stderr)[:120])
            return proc.returncode == 0
        except Exception:
            log.debug("ACL tighten failed", exc_info=True)
            return False
    if IS_POSIX:
        try:
            os.chmod(path, 0o600)
            return True
        except OSError:
            log.debug("chmod 0600 failed: %s", path, exc_info=True)
            return False
    return False


def kill_process_tree(pid: int, *, timeout: float = 10.0) -> bool:
    """Terminate a process and its whole process tree.

    Windows uses taskkill /T /F (hidden window); POSIX kills the process group first
    and falls back to the single process. Returns True on success; missing process or
    unavailable command returns False without raising.
    """
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if IS_WINDOWS:
        try:
            proc = _run_capture(
                ["taskkill", "/PID", str(pid), "/T", "/F"], timeout=timeout)
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            log.debug("taskkill failed for pid %s", pid, exc_info=True)
            return False
    getpgid = getattr(os, "getpgid", None)
    killpg = getattr(os, "killpg", None)
    sigkill = getattr(signal, "SIGKILL", None)
    if callable(getpgid) and callable(killpg) and sigkill is not None:
        try:
            killpg(getpgid(pid), sigkill)
            return True
        except ProcessLookupError:
            return False
        except OSError:
            pass
    try:
        os.kill(pid, sigkill if sigkill is not None else signal.SIGTERM)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        log.debug("kill failed for pid %s", pid, exc_info=True)
        return False


def find_csc() -> Path | None:
    """Locate the .NET Framework C# compiler (Windows only; None when missing)."""
    if not IS_WINDOWS:
        return None
    for cand in _CSC_CANDIDATES:
        path = Path(cand)
        if path.is_file():
            return path
    return None


def find_nvidia_smi() -> str | None:
    """Locate nvidia-smi: PATH first, Windows system directory fallback; None if absent."""
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if IS_WINDOWS and Path(_NVIDIA_SMI_FALLBACK).is_file():
        return _NVIDIA_SMI_FALLBACK
    return None


def open_path(target: str | os.PathLike) -> bool:
    """Open a file or URL with the system default application. True when launched."""
    raw = str(target)
    if not raw:
        return False
    try:
        if IS_WINDOWS:
            os.startfile(raw)
            return True
        if sys.platform == "darwin":
            subprocess.Popen(["open", raw], close_fds=True)
            return True
        subprocess.Popen(["xdg-open", raw], close_fds=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except (OSError, ValueError):
        log.debug("open_path failed: %s", raw, exc_info=True)
        return False


def reveal_path(target: str | os.PathLike) -> bool:
    """Reveal a file or directory in the file manager. True when launched.

    Windows uses explorer /select,; macOS uses open -R; Linux opens the parent folder.
    """
    path = Path(target)
    if IS_WINDOWS:
        try:
            subprocess.Popen(["explorer", "/select,", str(path)], close_fds=True)
            return True
        except OSError:
            log.debug("reveal_path failed: %s", path, exc_info=True)
            return False
    if sys.platform == "darwin":
        try:
            subprocess.Popen(["open", "-R", str(path)], close_fds=True)
            return True
        except OSError:
            log.debug("reveal_path failed: %s", path, exc_info=True)
            return False
    folder = path if path.is_dir() else path.parent
    return open_path(str(folder))
