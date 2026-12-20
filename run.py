"""XCcv 统一启动器：解释器探测逻辑单份，各平台 bat 经它转发。

用法：python run.py <平台名> [平台参数...]
平台名：main / annotation / training / testing / deploy / flow /
        modeltools / service / defectgen
main/deploy 已并入 Web 主界面（主界面=全平台分发枢纽，部署平台页内嵌
主窗）；testing/training/modeltools 已切 Web 承载窗口（QtWebEngine 内嵌
Web 版）；对应 *_qt 键为 Qt 版回退入口（降级冻结，不对外暴露）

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
    # 主界面入口 = Web 承载窗口（分发枢纽 + 部署平台页内嵌）
    "main": "xccv.main_web_window",
    # 主界面 Qt 版降级冻结：仅作回退入口保留，不对外暴露
    "main_qt": "xccv.app",
    "annotation": "xccv.annotation.annotator_web_window",
    "annotation_qt": "xccv.annotation.annotator_window",
    "defectgen": "xccv.defectgen.defectgen_window",
    # 部署族入口 = Web 主界面直达部署页（不再单独开部署 Web 窗）
    "deploy": "xccv.main_web_window",
    "deploy_qt": "xccv.deploy_platform",
    "flow": "xccv.flow_platform",
    # 模型工具入口 = Web 承载窗口（Qt 版降级冻结，仅回退用）
    "modeltools": "xccv.modeltools.modeltools_web_window",
    "modeltools_qt": "xccv.modeltools.modeltools_window",
    "service": "xccv.service.main",
    # 测试平台入口 = Web 承载窗口（QtWebEngine 内嵌 Web 版）
    "testing": "xccv.testing.testing_web_window",
    # 测试平台 Qt 版降级冻结：仅作回退入口保留，不对外暴露
    "testing_qt": "xccv.testing.testing_window",
    # 训练平台入口 = Web 承载窗口（Qt 版降级冻结，仅回退用）
    "training": "xccv.training.training_web_window",
    "training_qt": "xccv.training.training_window",
}

# 直达页缺省参数（模块解析 argv：deploy=部署页）
DEFAULT_PLATFORM_ARGS = {
    "deploy": ["deploy"],
}


def _works(exe: str, pre: list[str]) -> bool:
    """候选解释器必须能独立 import PyQt5.QtWebEngineWidgets。"""
    try:
        r = subprocess.run(
            [exe, *pre, "-c", "import PyQt5.QtWebEngineWidgets"],
            capture_output=True, timeout=60, check=False)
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
    if not rest:
        rest = list(DEFAULT_PLATFORM_ARGS.get(platform, []))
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
