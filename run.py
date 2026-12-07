"""XCcv 统一启动器：解释器探测逻辑单份，各平台 bat 经它转发。

用法：python run.py <平台名> [平台参数...]
平台名：main / annotation / training / testing / deploy / flow /
        modeltools / service / defectgen
testing_qt 为测试平台 Qt 版回退入口（降级冻结，不对外暴露）

解释器探测（与历史 bat 同序，候选须可 import PyQt5.QtWebEngineWidgets）：
XCCV_PY 环境变量 → python_path.txt → python → py -3 → venv-shell → venv → .venv。
本脚本只用标准库（任何可用 Python 均可拉起），选中解释器后以子进程
拉起平台模块并透传退出码。--dry-run 打印最终命令行后退出。
探测失败时指引同步落盘 platform_data/logs/launcher_last_error.log——
双击场景控制台随 bat 退出立即关闭，落盘是唯一留痕。
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PLATFORMS = {
    "main": "xccv.app",
    "annotation": "xccv.annotation.annotator_window",
    "defectgen": "xccv.defectgen.defectgen_window",
    "deploy": "xccv.deploy_platform",
    "flow": "xccv.flow_platform",
    "modeltools": "xccv.modeltools.modeltools_window",
    "service": "xccv.service.main",
    # 测试平台入口 = Web 承载窗口（QtWebEngine 内嵌 Web 版）
    "testing": "xccv.testing.testing_web_window",
    # 测试平台 Qt 版降级冻结：仅作回退入口保留，不对外暴露
    "testing_qt": "xccv.testing.testing_window",
    "training": "xccv.training.training_window",
}


def _works(exe: str, pre: list[str]) -> bool:
    """候选解释器必须能独立 import PyQt5.QtWebEngineWidgets。"""
    try:
        r = subprocess.run(
            [exe, *pre, "-c", "import PyQt5.QtWebEngineWidgets"],
            capture_output=True, timeout=60)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def probe_interpreter() -> tuple[str, list[str]] | None:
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
        (str(ROOT / "venv-shell" / "Scripts" / "python.exe"), []),
        (str(ROOT / "venv" / "Scripts" / "python.exe"), []),
        (str(ROOT / ".venv" / "Scripts" / "python.exe"), []),
    ]
    for exe, pre in candidates:
        if exe and _works(exe, pre):
            return exe, pre
    return None


def main(argv: list[str]) -> int:
    args = list(argv)
    dry = "--dry-run" in args
    if dry:
        args.remove("--dry-run")
    if not args or args[0] not in PLATFORMS:
        print("用法: python run.py <平台名> [参数...]")
        print("平台: " + "/".join(sorted(PLATFORMS)))
        return 2
    platform, rest = args[0], args[1:]
    found = probe_interpreter()
    if found is None:
        lines = [
            "[XCcv] 未找到可用解释器（需能 import PyQt5.QtWebEngineWidgets）。",
            "  修复任选其一：",
            "  1) 先运行 install.bat 一键装环境；",
            "  2) 在仓库根创建 python_path.txt（一行完整 python.exe 路径）；",
            "  3) set XCCV_PY=<python.exe 完整路径> 后重试。",
        ]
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
