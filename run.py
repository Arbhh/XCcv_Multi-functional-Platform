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

SHELL_TARGET = ROOT / "xccv" / "webapp" / "src-tauri" / "target"
_SHELL_BINS = {
    "main": "XCcv",
    "deploy": "XCcvDeploy",
    "model_load": "XCcvModelLoad",
    "csharp_test": "XCcvCSharp",
    "flow": "XCcvFlow",
    "annotation": "XCcvAnnotation",
    "training": "XCcvTraining",
    "testing": "XCcvTesting",
    "tools": "XCcvTools",
    "defectgen": "XCcvDefectGen",
}
SHELL_EXE_NAMES = {
    key: (name + ".exe" if os.name == "nt" else name)
    for key, name in _SHELL_BINS.items()
}
# 桌面壳候选解释器须能拉起桥宿主
SHELL_CHECK = "import xccv.bridge.ws_server"
# 无头服务回退键候选解释器须有 Web 服务框架
SERVICE_CHECK = "import fastapi"

# 桌面壳承载的平台键 -> 壳键（modeltools 在壳内是 tools）
SHELL_PLATFORMS = {
    "main": "main",
    "deploy": "deploy",
    "model_load": "model_load",
    "csharp_test": "csharp_test",
    "flow": "flow",
    "annotation": "annotation",
    "training": "training",
    "testing": "testing",
    "modeltools": "tools",
    "defectgen": "defectgen",
}

# 回退入口（无壳形态平台）：平台名 -> 模块名
PLATFORMS = {
    "service": "xccv.service.main",
}

# 直达页缺省参数（壳与页面均解析 argv：deploy=部署页）
DEFAULT_PLATFORM_ARGS = {
    "deploy": ["deploy"],
    "model_load": ["deploy", "models"],
    "csharp_test": ["deploy", "csharp"],
}


def shell_exe(key: str = "main") -> str:
    """指定平台的桌面壳可执行文件路径；找不到返回空串。

    XCCV_SHELL_EXE 优先（取所在目录 + 平台可执行文件名），其次开发树构建
    产物（release 优先于 debug；debug 壳的页面来自开发服务器，需先起
    pnpm dev:web）。
    """
    name = SHELL_EXE_NAMES.get(key, "")
    if not name:
        return ""
    env = os.environ.get("XCCV_SHELL_EXE", "").strip()
    if env:
        p = Path(env)
        if p.is_file():
            if p.name.lower() == name.lower():
                return str(p)
            sibling = p.parent / name
            if sibling.is_file():
                return str(sibling)
    for profile in ("release", "debug"):
        candidate = SHELL_TARGET / profile / name
        if candidate.is_file():
            return str(candidate)
    return ""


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
        ("py", ["-3"]),
        (str(ROOT / "venv" / "Scripts" / "python.exe"), []),
        (str(ROOT / ".venv" / "Scripts" / "python.exe"), []),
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
        _log_failure(key, [
            f"[XCcv] Desktop shell not found (expected {SHELL_EXE_NAMES.get(key, 'XCcv')} under",
            f"          {SHELL_TARGET}\\<release|debug>).",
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
        print(f"[XCcv] 启动失败: {e}")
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
        return launch_shell(SHELL_PLATFORMS[platform], rest, dry)
    found = probe_interpreter(SERVICE_CHECK)
    if found is None:
        _log_failure(platform, [
            "[XCcv] 未找到可用解释器（无头服务需 fastapi/uvicorn）。",
            "  修复任选其一：",
            "  1) 先运行 install.bat 一键装环境；",
            "  2) 在仓库根创建 python_path.txt（一行完整 python.exe 路径）；",
            "  3) set XCCV_PY=<python.exe 完整路径> 后重试。",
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
        print(f"[XCcv] 启动失败: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
