"""启动环境诊断（中文）：按 run_*.bat 的优先级逐个检查候选解释器。

优先级：XCCV_PY 环境变量 → python_path.txt → PATH 的 python → py -3
        → 本目录 venv/.venv（可选兜底）
注意：本目录 venv 只是最后兜底，不要求存在。
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
cfg_file = ROOT / "python_path.txt"
cfg_value = ""
if cfg_file.is_file():
    try:
        cfg_value = (cfg_file.read_text(encoding="utf-8", errors="ignore").strip()
                     .splitlines() or [""])[0].strip()
    except OSError:
        cfg_value = ""

CANDIDATES = [
    ("XCCV_PY 环境变量", os.environ.get("XCCV_PY") or "", []),
    ("python_path.txt", cfg_value, []),
    ("PATH 中的 python", shutil.which("python") or "", []),
    ("py 启动器（-3）", shutil.which("py") or "", ["-3"]),
    ("本目录 venv-shell（可选）", str(ROOT / "venv-shell" / "Scripts" / "python.exe"), []),
    ("本目录 venv（可选）", str(ROOT / "venv" / "Scripts" / "python.exe"), []),
    ("本目录 .venv（可选）", str(ROOT / ".venv" / "Scripts" / "python.exe"), []),
]

print("=" * 62)
print("XCcv 启动环境诊断")
print(f"程序目录: {ROOT}")
print("=" * 62)
ok = None
for label, exe, extra in CANDIDATES:
    if not exe or not Path(exe).is_file():
        print(f"[不可用] {label}: {exe or '（未设置 / 未找到）'}")
        continue
    try:
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["QT_QPA_PLATFORM"] = "offscreen"
        probe_code = ("import sys, xccv, PyQt5.QtWebEngineWidgets, torch; "
                      "print(sys.version.split()[0], torch.__version__)")
        p = subprocess.run(
            [exe, *extra, "-c", probe_code],
            cwd=str(ROOT), env=env,
            capture_output=True, text=True, timeout=60, check=False)
    except Exception as e:  # noqa: BLE001
        print(f"[不可用] {label}: {exe} -> {type(e).__name__}: {e}")
        continue
    if p.returncode == 0:
        parts = p.stdout.strip().split()
        py_v = parts[0] if parts else "?"
        tc_v = parts[1] if len(parts) > 1 else "?"
        print(f"[可用]   {label}: {exe}  (Python {py_v}, torch {tc_v})")
        ok = ok or (label, exe)
    else:
        err_all = (p.stderr or p.stdout or "").strip()
        tail = (err_all.splitlines() or [""])[-1]
        print(f"[不可用] {label}: {exe}")
        print(f"         原因: {tail[:150]}")
        if "1114" in err_all or "c10.dll" in err_all or "DLL load failed" in err_all:
            print("         提示: 检测到 VC++ 运行库冲突/过旧，请安装最新版 "
                  "https://aka.ms/vs/17/release/vc_redist.x64.exe 后重试")

print("-" * 62)

# VC++ 运行库检查（PyQt5 wheel 自带旧版会与 torch 冲突，见 xccv/vc_runtime.py）
if sys.platform == "win32":
    try:
        sys.path.insert(0, str(ROOT))
        from xccv.vc_runtime import report as vc_report

        stale = []
        for name, (_cand, actual) in vc_report().items():
            if actual and "qt5" in actual.lower() and "pyqt5" in actual.lower():
                stale.append(f"{name} -> {actual}")
        if stale:
            print("[VC++ 运行库] 旧版（PyQt5 wheel 自带）已抢先入进程：")
            for s in stale:
                print(f"         {s}")
            print("         影响：延迟 import torch 可能报 WinError 1114。")
            print("         修复：重跑 install.bat（自动停用旧版运行库），")
            print("         或运行后应用已在启动时预载系统新版运行库。")
        else:
            print("[VC++ 运行库] 正常（系统新版运行库占位，无 PyQt5 旧版冲突）")
    except Exception as e:  # noqa: BLE001
        print(f"[VC++ 运行库] 检查跳过（{type(e).__name__}）")

print("-" * 62)

# Web 构建产物（主界面/训练/测试/模型工具等 Web 壳的前置）
dist_index = ROOT / "xccv" / "webapp" / "dist" / "index.html"
if not dist_index.is_file():
    legacy = ROOT / "webapp" / "dist" / "index.html"
    if legacy.is_file():
        dist_index = legacy   # 旧发行包根级布局兼容（web_index_path 同口径）
if dist_index.is_file():
    print(f"[可用]   Web 构建产物: {dist_index}")
else:
    print("[缺失]   Web 构建产物: xccv\\webapp\\dist\\index.html")
    print("         主界面/训练/测试/模型工具等 Web 壳无法启动。")
    print("         请重跑 install.bat（自动 pnpm install/build），或在 "
          "xccv\\webapp 目录执行 pnpm install --frozen-lockfile && pnpm build。")
    ok = None

print("-" * 62)
if ok:
    print(f"结论：将使用「{ok[0]}」-> {ok[1]}")
    print("      run_*.bat 会自动选中它，可直接双击启动。")
else:
    print("结论：没有找到可用的解释器（需要 PyQtWebEngine）。")
    print("      任选一种方式指定：")
    print("        1. 在本目录新建 python_path.txt，写入一行完整路径，例如：")
    print("             C:\\Python311\\python.exe")
    print("        2. 启动前设置环境变量：")
    print("             set XCCV_PY=C:\\Python311\\python.exe")
    print("        3. 或给某个 Python 3.11 安装依赖后使用：")
    print("             <python.exe> -m pip install -r requirements.txt")
print("=" * 62)
raise SystemExit(0 if ok else 1)

