"""XCcv 统一启动器：解释器探测逻辑单份，各平台 bat 经它转发。

用法：python run.py <平台名> [平台参数...]
平台名：main / deploy / model_load / csharp_test / flow / annotation /
        training / testing / modeltools / defectgen（桌面壳承载，见
        SHELL_PLATFORMS）/ service（无头推理服务，回退键）
默认键启动桌面壳（Tauri，一平台一可执行文件）：开发树用
xccv/webapp/src-tauri/target 下的构建产物（release 优先），也可用环境变量
XCCV_SHELL_EXE 指定。探测到的解释器经 XCCV_PY 交给壳（壳内 Python 服务
用同一解释器）。

解释器探测（与历史 bat 同序）：XCCV_PY 环境变量 → python_path.txt →
python → py -3 → venv → .venv。本脚本只用标准库（任何可用
Python 均可拉起），选中解释器后以子进程拉起平台并透传退出码。--dry-run
打印最终命令行后退出。探测失败时指引同步落盘
platform_data/logs/launcher_last_error.log——双击场景控制台随 bat 退出
立即关闭，落盘是唯一留痕。
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xccv.entrypoints import (
    DEFAULT_PLATFORM_ARGS,
    PLATFORM_MODULES,
    SHELL_EXE_NAMES,
    SHELL_PLATFORMS,
    resolve_shell_exe,
)

IS_WINDOWS = os.name == "nt"
# venv layout differs by platform: Scripts/python.exe on Windows, bin/python on POSIX
_VENV_PY = Path("Scripts") / "python.exe" if IS_WINDOWS else Path("bin") / "python"
# Paths printed in guidance follow the host separator
_PATH_SEP = "\\" if IS_WINDOWS else "/"
_SET_ENV_EXAMPLE = "set XCCV_PY=" if IS_WINDOWS else "export XCCV_PY="

SHELL_TARGET = ROOT / "xccv" / "webapp" / "src-tauri" / "target"
# 桌面壳候选解释器须能拉起桥宿主
SHELL_CHECK = "import xccv.bridge.ws_server"
# 无头服务回退键候选解释器须有 Web 服务框架
SERVICE_CHECK = "import fastapi"
# 无壳回退入口（无壳形态平台）：平台名 -> 模块名
PLATFORMS = PLATFORM_MODULES
WINDOWS_ONLY_PLATFORMS = {"csharp_test"}


def platform_supported(key: str) -> bool:
    """Whether a platform key can run on this OS."""
    return IS_WINDOWS or key not in WINDOWS_ONLY_PLATFORMS


def shell_exe(key: str = "main") -> str:
    """指定平台的桌面壳可执行文件路径；找不到返回空串。

    统一映射见 xccv.entrypoints；环境变量 XCCV_SHELL_EXE 优先，其次开发树
    构建产物（release 优先于 debug；debug 壳的页面来自开发服务器）。
    """
    return resolve_shell_exe(key, root=ROOT)


def _works(exe: str, pre: list[str], check: str) -> bool:
    """候选解释器必须能独立执行探测语句。"""
    try:
        r = subprocess.run(
            [exe, *pre, "-c", check],
            capture_output=True, timeout=60, check=False)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def probe_interpreter(check: str) -> tuple[str, list[str]] | None:
    """按历史优先级选解释器；返回 (可执行名, 前置参数) 或 None。"""
    cfg = ""
    f = ROOT / "python_path.txt"
    if f.is_file():
        cfg = f.read_text(encoding="utf-8", errors="ignore").strip()
    candidates = [
        (os.environ.get("XCCV_PY", ""), []),
        (cfg, []),
        ("python", []),
    ]
    if IS_WINDOWS:
        candidates.append(("py", ["-3"]))
    candidates += [
        (str(ROOT / "venv" / _VENV_PY), []),
        (str(ROOT / ".venv" / _VENV_PY), []),
    ]
    for exe, pre in candidates:
        if exe and _works(exe, pre, check):
            return exe, pre
    return None


def _log_failure(platform: str, lines: list[str]) -> None:
    for line in lines:
        print(line)
    try:
        log_dir = ROOT / "platform_data" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(log_dir / "launcher_last_error.log", "a",
                  encoding="utf-8") as fh:
            fh.write(f"{stamp} {platform} " + " | ".join(lines) + "\n")
    except OSError:
        pass


def launch_shell(key: str, rest: list[str], dry: bool) -> int:
    """启动平台专属桌面壳进程并透传退出码；探测到的解释器经 XCCV_PY 交给壳。"""
    exe = shell_exe(key)
    if not exe:
        target = f"{SHELL_TARGET}{_PATH_SEP}<release|debug>"
        _log_failure(key, [
            f"[XCcv] Desktop shell not found (expected {SHELL_EXE_NAMES.get(key, 'XCcv')} under",
            f"          {target}).",
            "          Build all:  cd xccv/webapp/src-tauri && cargo build --release --workspace --features custom-protocol",
            "          or set XCCV_SHELL_EXE=<path to that platform's shell executable>.",
        ])
        return 1
    found = probe_interpreter(SHELL_CHECK)
    env = os.environ.copy()
    if found is not None:
        exe_py, pre = found
        # The shell resolves XCCV_PY as one executable path; a launcher
        # prefix (py -3) cannot be expressed, then the shell probes itself.
        if not pre and Path(exe_py).is_file():
            env["XCCV_PY"] = exe_py
    cmd = [exe, *rest]
    if dry:
        print(subprocess.list2cmdline(cmd))
        return 0
    if Path(exe).parent.name.lower() == "debug":
        print("[XCcv] Debug shell: its pages come from the dev server "
              "(pnpm dev:web in xccv/webapp).")
    try:
        return subprocess.call(cmd, cwd=str(ROOT), env=env)
    except OSError as e:
        print(f"[XCcv] launch failed: {e}")
        return 1


def main(argv: list[str]) -> int:
    args = list(argv)
    dry = "--dry-run" in args
    if dry:
        args.remove("--dry-run")
    if not args or (args[0] not in SHELL_PLATFORMS
                    and args[0] not in PLATFORMS):
        print("用法: python run.py <平台名> [参数...]")
        print("平台: " + "/".join(sorted({*SHELL_PLATFORMS, *PLATFORMS})))
        return 2
    platform, rest = args[0], args[1:]
    if not rest:
        rest = list(DEFAULT_PLATFORM_ARGS.get(platform, []))
    if platform in SHELL_PLATFORMS:
        if not platform_supported(platform):
            _log_failure(platform, [
                f"[XCcv] Platform '{platform}' is not available on this OS.",
                "          The C# test platform requires the Windows .NET Framework compiler.",
            ])
            return 1
        return launch_shell(SHELL_PLATFORMS[platform], rest, dry)
    found = probe_interpreter(SERVICE_CHECK)
    if found is None:
        install_hint = "install.bat" if IS_WINDOWS else "bash install.sh"
        pointer_example = ("C:\\Python311\\python.exe" if IS_WINDOWS
                           else "/usr/bin/python3.11")
        _log_failure(platform, [
            "[XCcv] No usable interpreter found (headless service needs fastapi/uvicorn).",
            "  Fix by any of:",
            f"  1) run {install_hint} to set up the environment;",
            f"  2) create python_path.txt in the repo root (one absolute python path, e.g. {pointer_example});",
            f"  3) {_SET_ENV_EXAMPLE}<full path to python> and retry.",
        ])
        return 1
    exe, pre = found
    cmd = [exe, *pre, "-m", PLATFORMS[platform], *rest]
    if dry:
        print(subprocess.list2cmdline(cmd))
        return 0
    try:
        return subprocess.call(cmd, cwd=str(ROOT))
    except OSError as e:
        print(f"[XCcv] launch failed: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
