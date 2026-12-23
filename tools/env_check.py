"""启动环境诊断（中文）：按 run_*.bat 的优先级逐个检查候选解释器。

优先级：XCCV_PY 环境变量 → python_path.txt → PATH 的 python → py -3
        → 本目录 venv/.venv（可选兜底）
注意：本目录 venv 只是最后兜底，不要求存在。
"""
import os
import shutil
import subprocess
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
    ("本目录 venv（可选）", str(ROOT / "venv" / "Scripts" / "python.exe"), []),
    ("本目录 .venv（可选）", str(ROOT / ".venv" / "Scripts" / "python.exe"), []),
]

print("=" * 62)
print("XCcv 启动环境诊断")
print(f"程序目录: {ROOT}")
print("=" * 62)
ok = None
dist_ok = True
for label, exe, extra in CANDIDATES:
    if not exe or not Path(exe).is_file():
        print(f"[不可用] {label}: {exe or '（未设置 / 未找到）'}")
        continue
    try:
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        probe_code = ("import sys, xccv, torch; "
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

# Web 构建产物（仅源码构建桌面壳时需要；预编译壳已内嵌产物，不要求 dist）
dist_index = ROOT / "xccv" / "webapp" / "dist" / "index.html"
if not dist_index.is_file():
    legacy = ROOT / "webapp" / "dist" / "index.html"
    if legacy.is_file():
        dist_index = legacy   # 旧发行包根级布局兼容（web_index_path 同口径）
shell_releases = ROOT / "xccv" / "webapp" / "src-tauri" / "target" / "release"
shell_count = len(list(shell_releases.glob("XCcv*.exe"))) if shell_releases.is_dir() else 0
if dist_index.is_file():
    print(f"[可用]   Web 构建产物: {dist_index}")
elif shell_count >= 10:
    print("[可选]   Web 构建产物未构建：预编译壳已内嵌前端产物，不影响使用"
          "（源码构建桌面壳时才需要）。")
else:
    print("[缺失]   Web 构建产物: xccv\\webapp\\dist\\index.html，且预编译壳"
          f"缺失（{shell_count}/10）。")
    print("         主界面/训练/测试/模型工具等桌面平台无法启动。")
    print("         请重跑 install.bat（检测到缺壳会自动一键构建：前端 + cargo），"
          "或在 xccv\\webapp\\src-tauri 目录执行")
    print("         cargo build --release --workspace --features custom-protocol"
          "（需 Node 与 Rust 工具链）。")
    dist_ok = False

print("-" * 62)
if ok and dist_ok:
    print(f"结论：将使用「{ok[0]}」-> {ok[1]}")
    print("      run_*.bat 会自动选中它，可直接双击启动。")
elif ok and not dist_ok:
    print(f"结论：解释器可用（「{ok[0]}」-> {ok[1]}），但桌面壳与前端产物缺失，"
          "桌面平台无法启动；请先执行上方指引完成安装/构建。")
else:
    print("结论：没有找到可用的解释器（需要 torch 与项目依赖）。")
    print("      任选一种方式指定：")
    print("        1. 在本目录新建 python_path.txt，写入一行完整路径，例如：")
    print("             C:\\Python311\\python.exe")
    print("        2. 启动前设置环境变量：")
    print("             set XCCV_PY=C:\\Python311\\python.exe")
    print("        3. 或给某个 Python 3.11 安装依赖后使用：")
    print("             <python.exe> -m pip install -r requirements.txt")
print("=" * 62)
raise SystemExit(0 if (ok and dist_ok) else 1)

