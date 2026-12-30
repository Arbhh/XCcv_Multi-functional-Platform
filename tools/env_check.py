"""启动环境诊断：按启动脚本的优先级逐个检查候选解释器。

优先级：XCCV_PY 环境变量 → python_path.txt → PATH 的 python → py -3（Windows）
        → 本目录 venv/.venv（可选兜底）
注意：本目录 venv 只是最后兜底，不要求存在。
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
try:   # 平台壳数单一来源（xccv.launcher.SHELL_KEYS）
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from xccv.launcher import SHELL_KEYS as _SHELL_KEYS
    _SHELL_TOTAL = len(_SHELL_KEYS)
except Exception:  # noqa: BLE001  兜底独立运行场景
    _SHELL_TOTAL = 10
IS_WINDOWS = os.name == "nt"
_VENV_PY = Path("Scripts") / "python.exe" if IS_WINDOWS else Path("bin") / "python"
_INSTALL_SCRIPT = "install.bat" if IS_WINDOWS else "bash install.sh"
_RUN_SCRIPT = "run_main.bat" if IS_WINDOWS else "bash run_main.sh"
_SET_ENV = "set XCCV_PY=" if IS_WINDOWS else "export XCCV_PY="
_SHELL_DIR = "xccv\\webapp\\src-tauri" if IS_WINDOWS else "xccv/webapp/src-tauri"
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
]
if IS_WINDOWS:
    CANDIDATES.append(("py 启动器（-3）", shutil.which("py") or "", ["-3"]))
CANDIDATES += [
    ("本目录 venv（可选）", str(ROOT / "venv" / _VENV_PY), []),
    ("本目录 .venv（可选）", str(ROOT / ".venv" / _VENV_PY), []),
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
if IS_WINDOWS:
    shell_count = len([
        p for p in shell_releases.glob("XCcv*.exe")
        if p.stem in _SHELL_KEYS.values()
    ]) if shell_releases.is_dir() else 0
    shell_total = _SHELL_TOTAL
else:
    shell_count = len([
        p for p in shell_releases.glob("XCcv*")
        if p.is_file() and p.suffix == "" and p.stem in _SHELL_KEYS.values()
    ]) if shell_releases.is_dir() else 0
    shell_total = _SHELL_TOTAL
if dist_index.is_file():
    print(f"[可用]   Web 构建产物: {dist_index}")
elif shell_count >= shell_total:
    print("[可选]   Web 构建产物未构建：预编译壳已内嵌前端产物，不影响使用"
          "（源码构建桌面壳时才需要）。")
else:
    print(f"[缺失]   Web 构建产物: {dist_index}，且预编译壳"
          f"缺失（{shell_count}/{shell_total}）。")
    print("         主界面/训练/测试/模型工具等桌面平台无法启动。")
    print(f"         请重跑 {_INSTALL_SCRIPT}（检测到缺壳会自动一键构建：前端 + cargo），"
          f"或在 {_SHELL_DIR} 目录执行")
    print("         cargo build --release --workspace --features custom-protocol"
          "（需 Node 与 Rust 工具链）。")
    dist_ok = False

print("-" * 62)
if ok and dist_ok:
    print(f"结论：将使用「{ok[0]}」-> {ok[1]}")
    print(f"      启动脚本会自动选中它，可直接运行 {_RUN_SCRIPT}。")
elif ok and not dist_ok:
    print(f"结论：解释器可用（「{ok[0]}」-> {ok[1]}），但桌面壳与前端产物缺失，"
          "桌面平台无法启动；请先执行上方指引完成安装/构建。")
else:
    print("结论：没有找到可用的解释器（需要 torch 与项目依赖）。")
    print("      任选一种方式指定：")
    print("        1. 在本目录新建 python_path.txt，写入一行完整路径，例如：")
    print("             C:\\Python311\\python.exe" if IS_WINDOWS
          else "             /usr/bin/python3.11")
    print("        2. 启动前设置环境变量：")
    print(f"             {_SET_ENV}C:\\Python311\\python.exe" if IS_WINDOWS
          else f"             {_SET_ENV}/usr/bin/python3.11")
    print("        3. 或给某个 Python 3.11 安装依赖后使用：")
    print("             <python> -m pip install -r requirements.txt")
print("=" * 62)
raise SystemExit(0 if (ok and dist_ok) else 1)

