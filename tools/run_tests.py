"""逐模块子进程测试运行器：把 tests/ 下每个测试模块放入独立子进程执行。

Windows 上单进程连跑全套 Qt 测试会撞 Win32 计时器/资源表上限（表现为
0xC00000FD 级崩溃），逐模块子进程隔离是最稳定的跑法；同时天然隔离模块级
全局状态（语言偏好、单实例守卫等）。

用法：
    python tools/run_tests.py                 # 跑全部 tests/test_*.py
    python tools/run_tests.py tests.foo tests.bar
    python tools/run_tests.py --list          # 只列出模块
    python tools/run_tests.py --cov           # 同上，且末尾合并行覆盖率并过门槛

任一模块失败时进程退出码为 1，并在末尾汇总失败清单。

双 venv 路由：模块在当前解释器失败且输出命中 ML 依赖缺失签名
（torch/ultralytics/timm 等 ModuleNotFoundError）时，自动用引擎解释器
（app_paths.engine_python()）重试一次——壳层 venv 无 torch（拆分后
的新装环境）也能跑纯引擎模块。需 Qt+ML 组合的模块在两端都缺依赖时会
失败并给出组合环境提示（CI 单组合环境与开发 venv 不受影响）；带
skipUnless 守卫的模块在缺依赖解释器上按设计跳过（CI 组合环境真实覆盖）。

残留守卫：运行前后比对 python 进程差集——新增进程逐条报告身份；新增且
命中推理服务签名（xccv.service.main 拉起形态 / 打包态服务 exe）的先做
孤儿判定：父进程已死才清理（测试遗留），父进程存活的视为用户侧服务仅
报告；历史遗留的孤儿服务一并清理，开始前已在运行的服务单独标注。
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT_S = 1800

# ML 依赖缺失签名（双 venv 路由的触发条件；sklearn/scikit 系是
# 引擎组依赖，缺失同样只在引擎环境可解）
_ML_IMPORT_FAIL = re.compile(
    r"No module named '(torch|torchvision|ultralytics|timm|anomalib|"
    r"transformers|torch_pruning|onnxruntime|openvino|sklearn|skimage)'")

# 子进程统一环境（本地与 CI 同一前提，随运行器自动带齐，无需手工设置）：
# - PYTHONIOENCODING：Windows runner 控制台为 cp1252，子进程 print 中文即
#   UnicodeEncodeError（0.8.0 CI 实测），统一 UTF-8 与运行器读取编码对齐；
# - QT_QPA_PLATFORM：无显示器环境默认 offscreen（各测试模块亦自行 setdefault）；
# - MPLBACKEND：Linux 无 DISPLAY 时避免散用 pyplot 的模块解析到 Qt 后端
#   （charts.py 强制 Qt5Agg 的画布不受此默认值影响）。
_CHILD_ENV = {
    "PYTHONIOENCODING": "utf-8",
    "QT_QPA_PLATFORM": "offscreen",
    "MPLBACKEND": "Agg",
}

_VCOMP_SITE = (
    "# vcomp140 预加载（tools/run_tests.py 生成）：先 import sklearn"
    "（其 .libs 载入新版\n# VC++ OpenMP 运行库），规避旧版系统运行库下"
    " PyQt5 -> torch 的 c10.dll 初始化\n# 失败（WinError 1114）。\n"
    "try:\n"
    "    import sklearn  # noqa: F401\n"
    "except Exception:\n"
    "    pass\n"
)


def _vcomp_preload_dir() -> str | None:
    """Windows：生成 sitecustomize 预载目录，规避 PyQt5 先于 torch 载入时
    旧版 VC++ OpenMP 运行库导致 c10.dll 初始化失败（WinError 1114）；
    与本机 vcomp_preload 方案同一机理，CI 与本地共用。"""
    if sys.platform != "win32":
        return None
    d = Path(tempfile.gettempdir()) / "xccv_vcomp_preload"
    try:
        d.mkdir(exist_ok=True)
        site = d / "sitecustomize.py"
        if not site.exists() or site.read_text(encoding="utf-8") != _VCOMP_SITE:
            site.write_text(_VCOMP_SITE, encoding="utf-8")
        return str(d)
    except OSError:
        return None


def _child_env() -> dict:
    env = os.environ.copy()
    for key, value in _CHILD_ENV.items():
        env.setdefault(key, value)
    # 测试口径固定中文：i18n 优先读 XCCV_UI_LANG，强制 zh 以免随用户
    # 语言偏好变化导致断言漂移
    env["XCCV_UI_LANG"] = "zh"
    preload = _vcomp_preload_dir()
    if preload:
        pp = env.get("PYTHONPATH")
        env["PYTHONPATH"] = f"{preload}{os.pathsep}{pp}" if pp else preload
    return env


# 推理服务进程的命令行签名：-m 与 importlib 两种拉起形态均含前者，
# 打包态为独立服务 exe（见 deploy_platform._service_exe_frozen）
_SERVICE_SIGS = ("xccv.service.main", "XCcv推理服务.exe")


def _python_procs() -> dict[int, tuple[str, int]]:
    """枚举当前 python/pythonw 进程：pid → (命令行, 父进程 pid)。"""
    try:
        raw = subprocess.run(
            ["wmic", "process", "where", "name='python.exe' or name='pythonw.exe'",
             "get", "ProcessId,ParentProcessId,CommandLine", "/format:csv"],
            capture_output=True, timeout=30, check=False).stdout
    except Exception:  # noqa: BLE001 - wmic 不可用按无进程表处理
        return {}
    # 命令行可含非 UTF-8 字节（GBK 路径等）：宽解码，仅取 ASCII pid 与可读性
    out = (raw or b"").decode("utf-8", "replace")
    procs: dict[int, tuple[str, int]] = {}
    for line in out.splitlines():
        parts = line.strip().split(",")
        # CSV 列按字母序：Node,CommandLine,ParentProcessId,ProcessId；
        # CommandLine 自身可含逗号，从右取 pid、次右取父 pid
        if len(parts) < 4 or not parts[-1].isdigit() or not parts[-2].isdigit():
            continue
        procs[int(parts[-1])] = (",".join(parts[1:-2]), int(parts[-2]))
    return procs


def _is_service_proc(cmdline: str) -> bool:
    return any(sig in cmdline for sig in _SERVICE_SIGS)


def _pid_alive(pid: int) -> bool:
    """tasklist 单查任意进程是否存活（覆盖非 python 父进程，如打包态部署平台 exe）。"""
    try:
        raw = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                             capture_output=True, timeout=15, check=False).stdout
    except Exception:  # noqa: BLE001 - tasklist 探测失败按已退出处理
        return False
    out = (raw or b"").decode("utf-8", "replace")
    for line in out.splitlines():
        tokens = line.split()
        if len(tokens) >= 2 and tokens[1] == str(pid):
            return True
    return False


def _report_leaks(before: dict[int, tuple[str, int]]) -> None:
    """门禁残留守卫：对比运行前后的 python 进程差集并给出处置。

    新增且命中推理服务签名的进程先做孤儿判定——父进程已不存在才判定为
    本次运行泄漏（终止进程树清理）；父进程仍存活的视为用户侧正在
    使用的服务，只报告不清理，避免误杀门禁运行期间手动启动的服务。
    其余新增进程逐条报告身份供人工确认；开始前已在运行的服务单独标注。
    """
    after = _python_procs()
    if not before or not after:
        print("leak-guard: python 进程枚举不可用（wmic 缺失），本次跳过")
        return
    known = set(before) | set(after)
    cand: dict[int, tuple[str, int, str]] = {}
    for pid, info in after.items():
        if not _is_service_proc(info[0]):
            continue
        if pid not in before:
            cand[pid] = (info[0], info[1], "本次运行泄漏")
        elif not (info[1] in known or _pid_alive(info[1])):
            # 开始前已在运行但父进程已死的孤儿服务（此前异常退出遗留），
            # 同样纳入清理；父进程存活的（部署平台托盘等）保持不动
            cand[pid] = (info[0], info[1], "历史遗留孤儿")
    # 孤儿判定沿父链收敛：父 pid 也是候选时继承其判定（venv 重定向器父子对）
    verdict: dict[int, bool] = {}

    def _resolve(pid: int, stack: set) -> bool:
        if pid in verdict:
            return verdict[pid]
        _cmd, ppid, _label = cand[pid]
        if ppid in cand and ppid not in stack:
            result = _resolve(ppid, stack | {pid})
        else:
            result = not (ppid in known or _pid_alive(ppid))
        verdict[pid] = result
        return result

    for pid in cand:
        _resolve(pid, set())
    for pid, (cmd, ppid, label) in sorted(cand.items()):
        if verdict[pid]:
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from xccv.platform_win import kill_process_tree

            kill_process_tree(pid)
            print(f"leak-guard: 已清理推理服务进程（{label}）"
                  f"pid={pid} cmd={cmd[:120]}")
        else:
            print(f"leak-guard: 推理服务进程由存活进程拉起（疑似用户侧，"
                  f"未清理）pid={pid} 父pid={ppid}")
    for pid, (cmd, _ppid) in sorted(after.items()):
        if pid in before or _is_service_proc(cmd):
            continue
        print(f"leak-guard: 本次运行新增 python 进程（未清理，请人工确认）"
              f"pid={pid} cmd={cmd[:160]}")
    for pid, (cmd, _ppid) in sorted(before.items()):
        if _is_service_proc(cmd) and pid in after:
            print(f"leak-guard: 门禁开始前已在运行的推理服务 pid={pid}"
                  "（非本次泄漏，未处理）")


def discover_modules() -> list[str]:
    """递归收集 tests/ 下全部测试模块（含 tests/modules 行为锁）。"""
    mods = []
    for p in sorted((ROOT / "tests").rglob("test_*.py")):
        rel = p.relative_to(ROOT).with_suffix("")
        parts = [q for q in rel.parts]
        if parts[-1] == "__init__":
            continue
        mods.append(".".join(parts))
    return mods


def _engine_py() -> str | None:
    """引擎解释器（与当前解释器不同时才启用双 venv 失败重试路由）。"""
    try:
        sys.path.insert(0, str(ROOT))
        from xccv.app_paths import engine_python
    except Exception:  # noqa: BLE001  引擎指针解析失败即禁用重试路由
        return None
    py = engine_python()
    try:
        if py and Path(py).is_file() \
                and Path(py).resolve() != Path(sys.executable).resolve():
            return py
    except OSError:
        return None
    return None


def run_one(module: str, cov: bool = False,
            exe: str | None = None) -> tuple[bool, str, bool]:
    """子进程跑单个测试模块，返回 (是否通过, 输出尾部, 是否引擎重试)。

    双 venv 路由：当前解释器失败且输出命中 ML 依赖缺失签名时，换引擎
    解释器重试一次（引擎环境可解 torch/ultralytics 等依赖）。
    """
    def _run(interpreter: str) -> subprocess.CompletedProcess:
        cmd = [interpreter, "-m", "unittest", module, "-v"]
        if cov:
            # 并行模式（-p）：每模块一份 .coverage.<host>.<pid>，末尾 combine
            cmd = [interpreter, "-m", "coverage", "run", "-p",
                   "-m", "unittest", module, "-v"]
        return subprocess.run(cmd, cwd=str(ROOT), capture_output=True,
                              text=True, timeout=TIMEOUT_S, env=_child_env(),
                              encoding="utf-8", errors="replace", check=False)

    def _tail(proc: subprocess.CompletedProcess) -> str:
        return "\n".join((proc.stdout or "").splitlines()[-6:] +
                         (proc.stderr or "").splitlines()[-20:])

    retried = False
    try:
        proc = _run(exe or sys.executable)
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {TIMEOUT_S}s", retried
    if proc.returncode != 0 and exe is None:
        out = (proc.stdout or "") + (proc.stderr or "")
        if _ML_IMPORT_FAIL.search(out):
            eng = _engine_py()
            if eng is not None:
                retried = True
                try:
                    proc = _run(eng)
                except subprocess.TimeoutExpired:
                    return False, (f"TIMEOUT after {TIMEOUT_S}s"
                                   "（引擎解释器重试）"), retried
                if proc.returncode != 0 \
                        and "No module named 'PyQt5'" in \
                        ((proc.stdout or "") + (proc.stderr or "")):
                    tail = _tail(proc) + \
                        "\n      [提示] 该模块需 Qt+ML 组合环境：本地开发 venv" \
                        "（含 torch）或 CI 组合解释器运行"
                    return False, tail, retried
    ok = proc.returncode == 0
    return ok, _tail(proc), retried


def coverage_gate(fail_under: float) -> int:
    """合并并行覆盖率数据并输出报告；低于门槛返回非零（覆盖率门禁）。"""
    r = subprocess.run([sys.executable, "-m", "coverage", "combine", "-q"],
                       cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", check=False)
    if r.returncode not in (0, 2):   # 2 = 无数据可合并（全模块异常时不掩盖）
        print(r.stdout[-500:] + r.stderr[-500:])
        return 1
    r = subprocess.run([sys.executable, "-m", "coverage", "report",
                        f"--fail-under={fail_under}"],
                       cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", check=False)
    lines = [ln for ln in (r.stdout or "").splitlines() if ln.strip()]
    print("\n".join(lines[-12:]))
    if r.returncode != 0:
        print(f"coverage: 行覆盖率低于门槛 {fail_under:g}%")
    else:
        print(f"coverage: 门槛 {fail_under:g}% 达标")
    return r.returncode


def main() -> int:
    # 运行器自身输出统一 UTF-8：Windows runner 控制台为 cp1252，直接 print
    # 子进程捕获到的中文/替换字符会 UnicodeEncodeError（0.8.0 CI 于 77/97
    # 处中断过整轮）
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("modules", nargs="*", help="指定模块（默认全部）")
    ap.add_argument("--list", action="store_true", help="只列出模块名")
    ap.add_argument("--failfast", action="store_true",
                    help="首个失败模块后停止（提速定位用）")
    ap.add_argument("--cov", action="store_true",
                    help="子进程接 coverage 并行测量，末尾合并报告")
    ap.add_argument("--cov-fail-under", type=float, default=60.0,
                    help="行覆盖率门槛%%（配合 --cov，默认 60）")
    args = ap.parse_args()

    mods = args.modules or discover_modules()
    if args.list:
        print("\n".join(mods))
        return 0

    failed: list[str] = []
    durations: dict[str, float] = {}
    before = _python_procs()
    try:
        for i, m in enumerate(mods, 1):
            t0 = time.monotonic()
            ok, tail, retried = run_one(m, cov=args.cov)
            durations[m] = time.monotonic() - t0
            mark = "PASS" if ok else "FAIL"
            note = "（引擎解释器重试）" if retried else ""
            print(f"[{i}/{len(mods)}] {mark}{note}  {m} ({durations[m]:.1f}s)",
                  flush=True)
            if not ok:
                failed.append(m)
                for line in tail.splitlines():
                    print("      " + line, flush=True)
                if args.failfast:
                    print(f"failfast: 首个失败后停止（剩余 {len(mods) - i} 模块）")
                    break
    finally:
        _report_leaks(before)

    print("=" * 60)
    slowest = max(durations, key=durations.get) if durations else ""
    if slowest:
        print(f"slowest: {slowest} {durations[slowest]:.1f}s")
    print(f"total {len(mods)}  failed {len(failed)}")
    for m in failed:
        print("  FAIL", m)
    rc = 1 if failed else 0
    if args.cov:
        rc = rc or coverage_gate(args.cov_fail_under)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

