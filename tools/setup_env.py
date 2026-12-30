"""XCcv 一键环境安装器（根目录 install.bat 的逻辑承载，纯 CLI）。

需求：零基础用户双击 bat 即可完成"探测 GPU/驱动 → 选 torch 安装源 → 创建 venv →
装依赖 → 写 python_path.txt → 环境体检"全流程；失败分支（无 GPU / 无网 / 代理 /
权限 / 版本不符）每条都有明确的中文可读指引，离线机给出离线安装指引路径。

实现：bat 只负责"找到系统 python → 启动本脚本"（薄入口）；本脚本承载全部逻辑——
- GPU 探测：nvidia-smi 查询 显卡名/驱动版本/算力 → CUDA 家族；
- torch 源选择：cu128（Blackwell/新驱动）/ cu126（其余 N 卡）/ cpu（无 N 卡或
  驱动过旧）；ultralytics 8.4.7 上界约束 torch<2.10，默认固定
  torch==2.7.1 + torchvision==0.22.1（与 CI / README / requirements.txt
  版本矩阵一致，单一真相源 tools/versions.json；2.9.1 线实测内存泄漏
  与减速回归已回退固化）；
- 单虚拟环境：在仓库根创建 venv/，同一环境安装全部依赖（桌面壳桥宿主、
  训练/推理/标注引擎任务子进程共用，不再拆分双环境）；
- 失败即停（exit 1），已完成的步骤不回滚，重跑可续。

使用：python tools/setup_env.py [--root DIR] [--index NAME|URL] [--offline]
      [--torch VER] [--torchvision VER] [--venv-name NAME] [--skip-check]
      [--skip-web]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import venv
import zipfile
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parent.parent
IS_WINDOWS = os.name == "nt"
_VENV_PY_REL = "venv\\Scripts\\python.exe" if IS_WINDOWS else "venv/bin/python"
_INSTALL_ENTRY = "install.bat" if IS_WINDOWS else "install.sh"
_RUN_ENTRY = "run_main.bat" if IS_WINDOWS else "bash run_main.sh"
_TOOLS_SEP = "\\" if IS_WINDOWS else "/"
_SHELL_DIR_HINT = "xccv\\webapp\\src-tauri" if IS_WINDOWS else "xccv/webapp/src-tauri"


def _load_versions() -> dict:
    """版本矩阵单一真相源（tools/versions.json）；缺失/坏 JSON 即报错退出。"""
    path = ROOT_DEFAULT / "tools" / "versions.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"版本矩阵文件缺失或损坏: {path}（{e}）")


_VERSIONS = _load_versions()

# Node.js / pnpm 版本（版本矩阵单一真相源；安装器缺 Node 时自动下载该版本）
NODE_VERSION = str(_VERSIONS.get("node", "") or "")
PNPM_VERSION = str(_VERSIONS.get("pnpm", "") or "10.34.9")
NODE_SHA256 = dict(_VERSIONS.get("node_sha256") or {})
NODE_MIRRORS = (
    "https://nodejs.org/dist",
    "https://npmmirror.com/mirrors/node",
)

# 版本矩阵基准（读 tools/versions.json；doc_reconcile 对 ci.yml / README 中英 /
# requirements.txt / setup_env.py 并列对账）
TORCH_VERSION = _VERSIONS["torch"]
TORCHVISION_VERSION = _VERSIONS["torchvision"]
ULTRALYTICS_TORCH_UPPER = tuple(
    int(x) for x in str(_VERSIONS["ultralytics_torch_upper"]).split("."))
# 依赖矩阵锚定的宿主 Python（requirements 固定版本按此打包验证；
# 更新的 Python 缺少对应安装包，如 onnxruntime 在 3.13/3.14 上无 wheel）
HOST_PYTHON = tuple(
    int(x) for x in str(_VERSIONS["python"]).split("."))

# torch 安装源：名字 → pytorch 官方 index（本地按显卡选源；CI 用 cpu 源）
TORCH_INDEXES = {
    "cu128": _VERSIONS["torch_index_cu128"],
    "cu126": _VERSIONS["torch_index_cu126"],
    "cpu": _VERSIONS["torch_index_cpu"],
}
# 各安装源对应的 wheel 本地版本段（PEP 440 local version）：
# pytorch 官方源以 +cu128/+cpu 等本地段区分变体，显式钉住本地段可避免
# pip 配置了 extra-index（镜像站等）时解析器按本地段字典序选错变体
# （"+cpu" 字典序高于 "+cu128"，GPU 机静默装成 CPU 版 torch）。
TORCH_LOCAL_SEGMENTS = {"cu128": "+cu128", "cu126": "+cu126", "cpu": "+cpu"}
# cu12x 轮子经 CUDA 次版本兼容机制要求的最低 NVIDIA 驱动（12.0 家族基线）
MIN_DRIVER_CU = 525
# Blackwell（RTX 50 系，算力 sm_100/sm_120）必须 cu128 源
SM_REQUIRED_CU128 = 100


def verify_runtime_chain(venv_py: Path, root: Path, runner=None) -> None:
    """安装终验：venv 解释器真实执行导入链。

    「装完即用」的最后一道闸——pip 静默失败 / 旧运行库冲突 / 缺依赖在此
    暴露并给可操作指引，绝不报成功却装出用不了的环境。
    """
    _step("安装终验（真实导入链）")
    code = ("import xccv, torch, cv2, fastapi, uvicorn; "
            "print('OK', torch.__version__)")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    run = runner or subprocess.run
    try:
        proc = run([str(venv_py), "-c", code], cwd=str(root), env=env,
                   capture_output=True, text=True, timeout=600, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        _fail("安装终验无法执行", [f"{type(exc).__name__}: {exc}",
                                   "请确认磁盘可写且无杀毒软件拦截 venv 目录"])
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode == 0 and out.startswith("OK"):
        print(f"[完成] 导入链验证通过（{out}）")
        return
    lines = [f"venv 解释器执行导入链失败（退出码 {proc.returncode}）"]
    if err:
        lines.append("错误尾部: " + err.splitlines()[-1][:160])
    if "1114" in err or "c10" in err or "DLL load failed" in err:
        lines.append("症状指向 VC++ 运行库冲突或过旧：请下载安装最新版 "
                     "https://aka.ms/vs/17/release/vc_redist.x64.exe "
                     "（Microsoft VC++ 2015-2022 Redistributable x64）"
                     f"后重跑 {_INSTALL_ENTRY}")
    else:
        lines.append(f"多为依赖不完整或网络中断：重跑 {_INSTALL_ENTRY} 续装")
    _fail("安装终验未通过", lines)


OFFLINE_GUIDE = """\
离线安装指引（内网/无网机器，单虚拟环境）：
  1. 在任一可联网的 Windows x64 机器（Python 3.11）执行：
       pip download -d wheels/ -r requirements.txt
       pip download -d wheels/ torch=={torch} torchvision=={tv} \
--index-url {index}
  2. 把整个仓库目录与 wheels/ 目录一并拷贝到离线机；
  3. 在离线机仓库根执行：
       python -m venv venv
       venv\\Scripts\\python.exe -m pip install --no-index --find-links wheels/ \
torch=={torch} torchvision=={tv}
       venv\\Scripts\\python.exe -m pip install --no-index --find-links wheels/ \
-r requirements.txt
  4. 写解释器路径：
       <仓库根>\\venv\\Scripts\\python.exe -> python_path.txt
  4.5 桌面壳（仅离线机需源码构建壳时）：发行包自带预编译壳可跳过本步；
       联网机装 Node 与 Rust 后在仓库根执行 install.bat 一键构建，
       或把构建好的 xccv\\webapp\\dist 与
       xccv\\webapp\\src-tauri\\target\\release 拷到离线机同路径。
  5. 双击 run_main.bat 启动主界面（或运行 tools\\env_check.py 体检）。
  详细说明见 docs/FAQ.md 与 README「安装」一节。
"""


def _safe_console() -> None:
    """Windows 控制台编码兜底：无法编码的字符替换输出，不因中文而崩溃。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def _step(title: str) -> None:
    print()
    print(f"===== {title} =====")


def _fail(title: str, lines: list) -> None:
    """失败分支统一出口：标题 + 逐条中文指引，退出码 1。"""
    print()
    print(f"[失败] {title}")
    for line in lines:
        print(f"  - {line}")
    print("（已完成的步骤不回滚，处理后可直接重跑本脚本续装。）")
    raise SystemExit(1)


def check_host_python() -> None:
    """宿主解释器体检：必须是 64 位 Python 3（推荐 3.11）。

    解释器路径随体检打印——安装入口按"探测首个可用者"选定宿主，PATH 中
    的 python 可能被其他项目的环境占用（读错环境），路径可见即可即时发现。
    """
    print(f"[宿主解释器] {sys.executable}")
    if sys.maxsize <= 2 ** 32:
        _fail("Python 是 32 位", [
            "32 位 Python 无法安装 PyTorch；请安装 64 位（x64）Python 3.11",
        ])
    if sys.version_info[:2] != HOST_PYTHON:
        # 依赖矩阵按宿主 Python 固定（单真相源 tools/versions.json）：更新的
        # Python 缺少对应安装包（如 onnxruntime 在 3.13/3.14 无 wheel），
        # 非矩阵宿主直接拦截
        want = f"{HOST_PYTHON[0]}.{HOST_PYTHON[1]}"
        _fail(f"宿主解释器必须为 Python {want}", [
            (f"当前 {sys.version.split()[0]}；requirements.txt 的固定版本"
             f"按 Python {want} 打包验证，其它 Python 版本缺少对应安装包，"
             "装到依赖段必失败"),
            (f"请安装官方 Python {want}（https://www.python.org/downloads/，"
             f"勾选 Add python.exe to PATH）后重跑 {_INSTALL_ENTRY}"),
            (f"已装 {want} 但未命中：命令行执行 `py -{want} --version` 确认；"
             f"或把 {want} 的 python.exe 完整路径写入本目录 python_path.txt，"
             "或设置环境变量 XCCV_PY 指向它"),
        ])


def detect_gpu(runner=None) -> dict | None:
    """探测 NVIDIA GPU。

    runner=subprocess.run 形参可注入（测试用假 nvidia-smi 输出替代）。
    返回 {"name", "driver", "compute_cap"(float|None)}；探测失败返回 None。
    """
    if runner is None:
        runner = subprocess.run
        root = str(ROOT_DEFAULT)
        if root not in sys.path:
            sys.path.insert(0, root)
        from xccv.platform_win import find_nvidia_smi

        exe = find_nvidia_smi()
        if not exe:
            return None
    else:
        # 注入替身时跳过本机存在性预检（CI/无 N 卡机器同样可测）
        exe = "nvidia-smi"
    cmd = [exe, "--query-gpu=name,driver_version,compute_cap",
           "--format=csv,noheader"]
    try:
        proc = runner(cmd, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    first = (proc.stdout or "").strip().splitlines()
    if not first:
        return None
    # CSV 单元格可能带引号（含空格的显卡名），逐格去引号与空白
    parts = [p.strip().strip('"') for p in first[0].split(",")]
    while len(parts) < 3:
        parts.append("")
    cap = None
    m = re.match(r"(\d+)\.(\d+)", parts[2])
    if m:
        cap = int(m.group(1)) * 10 + int(m.group(2))
    driver = None
    m = re.match(r"(\d+)", parts[1])
    if m:
        driver = int(m.group(1))
    return {"name": parts[0], "driver": driver, "compute_cap": cap}


def select_torch_index(gpu: dict | None, override: str = "",
                       torch_version: str = TORCH_VERSION) -> tuple:
    """根据 GPU/驱动选择 torch 安装源，返回 (源名, index URL, 选择原因)。

    口径：RTX 50 系（算力 ≥ sm_100）→ cu128；其余 N 卡（驱动 ≥ 525）→ cu126；
    无 N 卡或驱动过旧 → cpu。override 非空时直接采用（名字或完整 URL）。
    torch ≥ 2.10 违反 ultralytics 8.4.7 上界约束，此处直接拒绝。
    """
    parts = torch_version.split(".")
    if len(parts) < 2 or (int(parts[0]), int(parts[1])) >= ULTRALYTICS_TORCH_UPPER:
        _fail("torch 版本与 ultralytics 冲突", [
            (f"请求的 torch=={torch_version} 不满足 ultralytics 8.4.7 的"
             "上界约束 torch<2.10"),
            "请使用默认版本矩阵：torch==2.7.1 + torchvision==0.22.1",
        ])
    if override:
        name = override.strip().lower()
        if name in TORCH_INDEXES:
            return name, TORCH_INDEXES[name], f"命令行指定源 {name}"
        return "custom", override, f"命令行指定 URL {override}"
    if gpu is None:
        return ("cpu", TORCH_INDEXES["cpu"],
                "未检测到 NVIDIA 显卡/驱动，使用 CPU 源")
    cap, driver = gpu.get("compute_cap"), gpu.get("driver")
    if cap is not None and cap >= SM_REQUIRED_CU128:
        return ("cu128", TORCH_INDEXES["cu128"],
                f"{gpu['name']} 算力 sm_{cap}（Blackwell），必须 CUDA 12.8 源")
    if driver is not None and driver < MIN_DRIVER_CU:
        return ("cpu", TORCH_INDEXES["cpu"],
                (f"驱动 {driver} 过旧（cu12x 轮子需 ≥ {MIN_DRIVER_CU}），"
                 "先用 CPU 源；建议升级 NVIDIA 驱动后重跑换 CUDA 源"))
    if driver is not None and driver >= 570:
        return ("cu128", TORCH_INDEXES["cu128"],
                f"{gpu['name']}（驱动 {driver}），选最新 CUDA 12.8 源")
    return ("cu126", TORCH_INDEXES["cu126"],
            (f"{gpu['name']}（驱动 {driver}，算力 "
             f"sm_{cap if cap is not None else '?'}），选 CUDA 12.6 源"))


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _py_version_tuple(py: Path) -> tuple[int, int] | None:
    """查询解释器的 (major, minor)；查询失败返回 None。"""
    try:
        proc = subprocess.run(
            [str(py), "-c",
             "import sys; print('%d.%d' % sys.version_info[:2])"],
            capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.match(r"(\d+)\.(\d+)", (proc.stdout or "").strip())
    return (int(m.group(1)), int(m.group(2))) if m else None


def ensure_venv(venv_dir: Path) -> Path:
    """创建（或复用）仓库根 venv，返回 venv 解释器路径。

    复用前校验 venv 的 Python 版本：与依赖矩阵锚定版本不符的旧环境
    （疑为此前其他 Python 所建）直接复用会在依赖段失败——改名留档后
    按宿主解释器重建（改名非删除，可恢复）。"""
    py = _venv_python(venv_dir)
    if py.is_file():
        ver = _py_version_tuple(py)
        if ver is not None and ver != HOST_PYTHON:
            backup = venv_dir.with_name(
                f"{venv_dir.name}_py{ver[0]}{ver[1]}_old")
            try:
                venv_dir.rename(backup)
            except OSError as exc:
                _fail("已有虚拟环境版本不符", [
                    (f"{venv_dir} 是 Python {ver[0]}.{ver[1]}，依赖矩阵按 "
                     f"{HOST_PYTHON[0]}.{HOST_PYTHON[1]} 固定——直接复用"
                     "会在依赖段失败"),
                    (f"自动改名留档失败（{type(exc).__name__}: {exc}）："
                     f"请手动删除或改名 {venv_dir} 后重跑 {_INSTALL_ENTRY}"),
                ])
            print(f"[重建] 已有虚拟环境是 Python {ver[0]}.{ver[1]}（与矩阵 "
                  f"{HOST_PYTHON[0]}.{HOST_PYTHON[1]} 不符，疑为此前安装"
                  f"所建），已改名留档：{backup.name}；按宿主解释器重建")
        else:
            print(f"[复用] 已存在虚拟环境：{venv_dir}"
                  + (f"（Python {ver[0]}.{ver[1]}）" if ver else ""))
            return py
    _step("创建虚拟环境")
    print(f"目标目录：{venv_dir}")
    try:
        builder = venv.EnvBuilder(with_pip=True, clear=False)
        builder.create(str(venv_dir))
    except OSError as exc:
        _fail("虚拟环境创建失败", [
            f"{type(exc).__name__}: {exc}",
            (f"请确认 {venv_dir.parent} 目录可写（右键 属性 取消只读；"
             "或把仓库移到有写权限的目录，如 D:\\XCcv），"
             "杀毒软件拦截时添加目录白名单后重试"),
        ])
    if not py.is_file():
        _fail("虚拟环境创建失败", [
            f"未找到 {py}（venv 模块未产出解释器）",
            "请确认系统 Python 安装完整（重装时勾选 Install launcher for all users）",
        ])
    print(f"[完成] venv 解释器：{py}")
    return py


def _run_pip(args: list, proxy_hint: str) -> None:
    """流式执行 pip（实时透传输出）；失败按无网/代理/版本不匹配分支给中文指引。"""
    print("$ " + " ".join(args))
    pip_log = Path(tempfile.gettempdir()) / "xccv-pip-last.log"
    try:
        proc = subprocess.run([*args, "--log", str(pip_log)], check=False)
    except OSError as exc:
        _fail("pip 启动失败", [f"{type(exc).__name__}: {exc}",
                               "请确认虚拟环境未被杀毒软件隔离"])
    if proc.returncode == 0:
        return
    lines = ["pip 退出码 " + str(proc.returncode)]
    tail = ""
    try:
        tail = pip_log.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        pass
    if ("No matching distribution found for" in tail
            or "Could not find a version that satisfies" in tail):
        lines.append("pip 报「无匹配版本」：当前 Python 缺少依赖矩阵对应的"
                     "安装包（矩阵按 Python 3.11 固定），并非网络问题")
        lines.append(f"请安装官方 Python 3.11 后重跑 {_INSTALL_ENTRY}"
                     "（见上方宿主解释器体检的指引）")
    proxy_env = [k for k in ("HTTP_PROXY", "HTTPS_PROXY")
                 if os.environ.get(k)]
    if proxy_env:
        lines.append("检测到代理环境变量 " + ",".join(proxy_env) +
                     "：确认代理可达；公司代理需加 pip 信任源参数或离线安装")
    else:
        lines.append("未检测到代理变量：网络不可达时设置代理后重试，如")
        lines.append("      set HTTPS_PROXY=http://公司代理:端口" if IS_WINDOWS
                     else "      export HTTPS_PROXY=http://proxy:port")
    lines.append(proxy_hint)
    _fail("依赖安装失败", lines)


def install_dependencies(venv_py: Path, root: Path, index_url: str,
                         torch_version: str, torchvision_version: str,
                         local_segment: str = "") -> None:
    """单虚拟环境依赖安装：PyTorch 与 requirements.txt 装入同一 venv。"""
    _step(f"安装 PyTorch（torch=={torch_version}{local_segment} "
          f"torchvision=={torchvision_version}{local_segment}）")
    _run_pip([str(venv_py), "-m", "pip", "install", "--upgrade", "pip"],
             "pip 自升级失败一般不影响后续安装，可忽略后重跑")
    _run_pip([str(venv_py), "-m", "pip", "install",
              f"torch=={torch_version}{local_segment}",
              f"torchvision=={torchvision_version}{local_segment}",
              "--index-url", index_url],
             "torch 安装包约 2~3 GB，低速网络建议改用离线安装")
    _step("安装项目依赖（requirements.txt）")
    req_args = [str(venv_py), "-m", "pip", "install",
                "-r", str(root / "requirements.txt")]
    constraints = root / "constraints.txt"
    if constraints.is_file():
        req_args += ["-c", str(constraints)]
    _run_pip(req_args,
             "无内网 PyPI 通道的机器请用离线安装（--offline 查看指引）")


def write_python_path(venv_py: Path, root: Path) -> None:
    """写 python_path.txt（一行 venv 解释器路径），启动脚本按它优先选中。"""
    import os as _os

    cfg = root / "python_path.txt"
    tmp = cfg.with_name(f"{cfg.name}.{_os.getpid()}.part")
    try:
        # 原子落盘：解释器指针半截会让全部平台入口找不到 venv
        tmp.write_text(str(venv_py) + "\n", encoding="utf-8")
        _os.replace(tmp, cfg)
    except OSError as exc:
        try:
            tmp.unlink()
        except OSError:
            pass
        _fail("python_path.txt 写入失败", [f"{type(exc).__name__}: {exc}",
                                          f"请确认 {root} 可写"])
    print(f"[完成] 已写入 {cfg} -> {venv_py}")


def run_env_check(root: Path) -> None:
    """运行 tools/env_check.py 体检（中文明细），并给一行英文结论。"""
    _step("环境体检")
    check = root / "tools" / "env_check.py"
    proc = subprocess.run([sys.executable, str(check)], check=False)
    if proc.returncode == 0:
        print(f"Environment check PASSED - run {_RUN_ENTRY} to launch the workbench.")
    else:
        print("Environment check FAILED - see the Chinese diagnosis above; "
              f"run {_INSTALL_ENTRY} again after fixing.")
        raise SystemExit(1)


def _node_major(node: str) -> int:
    try:
        out = subprocess.run([node, "--version"], capture_output=True,
                             text=True, timeout=30, check=False).stdout.strip()
        return int(out.lstrip("v").split(".")[0])
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def node_platform_key() -> tuple[str, str]:
    """Return the (os, arch) keys used in Node.js release asset names."""
    if sys.platform.startswith("win"):
        os_key = "win"
    elif sys.platform == "darwin":
        os_key = "darwin"
    else:
        os_key = "linux"
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        arch = "x64"
    elif machine in ("aarch64", "arm64"):
        arch = "arm64"
    else:
        arch = machine
    return os_key, arch


def node_asset_name(version: str, os_key: str, arch: str) -> str:
    """Node.js release archive name for a version / platform / arch."""
    ext = {"win": "zip", "darwin": "tar.gz"}.get(os_key, "tar.xz")
    return f"node-v{version}-{os_key}-{arch}.{ext}"


def node_executable(extract_dir: Path) -> Path:
    """Path of the node binary inside an extracted Node.js archive."""
    if IS_WINDOWS:
        return extract_dir / "node.exe"
    return extract_dir / "bin" / "node"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dst: Path, timeout: float = 180.0) -> None:
    """Download a URL to dst (stdlib urllib, progress every 8 MB)."""
    req = urllib.request.Request(url, headers={"User-Agent": "XCcv-setup/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dst, "wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last = 0
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if done - last >= 8 * 1024 * 1024:
                last = done
                if total:
                    print(f"    ... {done // (1024 * 1024)}/{total // (1024 * 1024)} MB")


def ensure_node(root: Path, *, allow_download: bool = True,
                mirror: str = "") -> str:
    """Locate a usable Node.js (>=18), downloading the pinned version when missing.

    The pinned version and SHA-256 come from tools/versions.json. The archive
    is extracted under <root>/platform_data/tools/node/ (gitignored runtime
    data, never written into the venv or the source tree). Returns the node
    executable path, or "" when unavailable and downloading is disabled.
    """
    node = shutil.which("node")
    if node and _node_major(node) >= 18:
        return node
    if not NODE_VERSION:
        return ""
    os_key, arch = node_platform_key()
    asset = node_asset_name(NODE_VERSION, os_key, arch)
    base_dir = root / "platform_data" / "tools" / "node" / f"v{NODE_VERSION}"
    target = base_dir / f"node-v{NODE_VERSION}-{os_key}-{arch}"
    exe = node_executable(target)
    if exe.is_file():
        print(f"[复用] 已下载的 Node.js v{NODE_VERSION}: {exe}")
        return str(exe)
    if not allow_download:
        return ""
    print(f"[下载] 未找到 Node.js，自动下载版本矩阵版本 v{NODE_VERSION}（{asset}）...")
    sources: list[str] = []
    if mirror.strip():
        sources.append(mirror.strip().rstrip("/") + f"/v{NODE_VERSION}")
    sources.extend(f"{m}/v{NODE_VERSION}" for m in NODE_MIRRORS)
    base_dir.mkdir(parents=True, exist_ok=True)
    part = base_dir / f"{asset}.part"
    last_err = ""
    downloaded = False
    for base in sources:
        url = f"{base}/{asset}"
        print(f"  $ {url}")
        try:
            _download(url, part)
        except Exception as exc:  # noqa: BLE001 - 网络/镜像异常统一回退下一个源
            last_err = f"{type(exc).__name__}: {exc}"
            print(f"  [重试] 下载失败: {last_err}")
            continue
        downloaded = True
        break
    if not downloaded:
        _fail("Node.js 自动下载失败", [
            f"无法下载 Node.js v{NODE_VERSION}（{asset}）",
            f"最近错误：{last_err or '未知错误'}",
            "请检查网络/代理后重跑安装器；或手动安装 Node.js（>=18）后重试；",
            "离线环境可加 --no-download-node，并预置 Node.js 或 xccv/webapp/dist。",
        ])
    expected = str(NODE_SHA256.get(f"{os_key}-{arch}", "") or "")
    digest = _sha256_file(part)
    if expected and digest != expected:
        part.unlink(missing_ok=True)
        _fail("Node.js 下载校验失败", [
            f"{asset} 的 SHA-256 与版本矩阵不一致",
            f"期望：{expected}",
            f"实际：{digest}",
            "请检查网络/镜像是否被篡改，或稍后重试。",
        ])
    if not expected:
        print("  [warn] versions.json 未登记该平台 Node 哈希，跳过完整性校验")
    else:
        print(f"  [校验] SHA-256 匹配：{digest[:16]}…")
    print("  [解压] 解压 Node.js ...")
    tmp_dir = base_dir / ".extract"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        if asset.endswith(".zip"):
            with zipfile.ZipFile(part) as zf:
                zf.extractall(tmp_dir)
        else:
            with tarfile.open(part) as tf:
                try:
                    tf.extractall(tmp_dir, filter="data")
                except TypeError:
                    tf.extractall(tmp_dir)
    except Exception as exc:  # noqa: BLE001 - 压缩包损坏/格式异常统一报错退出
        _fail("Node.js 解压失败", [f"{type(exc).__name__}: {exc}",
                                   f"压缩包：{part}"])
    extracted = tmp_dir / f"node-v{NODE_VERSION}-{os_key}-{arch}"
    if not node_executable(extracted).is_file():
        _fail("Node.js 解压结果异常", [f"未找到 {node_executable(extracted)}"])
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
    extracted.rename(target)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    part.unlink(missing_ok=True)
    print(f"  [完成] Node.js v{NODE_VERSION}: {exe}")
    return str(exe)


def build_webapp(root: Path, *, allow_node_download: bool = True,
                 node_mirror: str = "") -> None:
    """构建 Web 前端产物（webapp/dist）——桌面壳源码构建的内嵌前置
    （cargo 构建按 ../dist 打包进可执行文件）。"""
    web = root / "xccv" / "webapp"
    dist_index = web / "dist" / "index.html"
    _step("前端构建（webapp）")
    if not (web / "package.json").is_file():
        _fail("前端源码缺失", [f"{web} 下没有 package.json",
                            "请确认仓库完整（xccv/webapp/ 目录随源码分发）"])
    node = ensure_node(root, allow_download=allow_node_download,
                       mirror=node_mirror)
    if not node:
        if dist_index.is_file():
            print("[跳过] 未找到 Node.js，沿用仓库内既有 xccv/webapp/dist")
            return
        _fail("未找到 Node.js（前端产物构建必需）", [
            (f"安装 Node.js LTS（>=18，版本矩阵固定 v{NODE_VERSION}）："
             "https://nodejs.org/ 或 https://npmmirror.com/mirrors/node/"),
            f"安装后重跑 {_INSTALL_ENTRY}；或在 xccv/webapp 目录手工执行：",
            f"  corepack prepare pnpm@{PNPM_VERSION} --activate",
            "  pnpm install --frozen-lockfile && pnpm build",
            "发行包自带预编译壳时不会走到本步；仅无头场景可用 --skip-web 跳过",
        ])
    major = _node_major(node)
    if major and major < 18:
        _fail("Node.js 版本过低", [f"当前 {node} 主版本 {major}，要求 >=18",
                                 f"请升级 Node.js 后重跑 {_INSTALL_ENTRY}"])
    build_env = os.environ.copy()
    node_dir = str(Path(node).parent)
    build_env["PATH"] = node_dir + os.pathsep + build_env.get("PATH", "")
    path_env = build_env["PATH"]
    pnpm = shutil.which("pnpm", path=path_env)
    pnpm_cmd: list[str]
    if pnpm:
        pnpm_cmd = [pnpm]
    else:
        corepack = shutil.which("corepack", path=path_env)
        if corepack:
            print(f"  未找到 pnpm，经 corepack 激活 pnpm@{PNPM_VERSION} ...")
            subprocess.run([corepack, "prepare", f"pnpm@{PNPM_VERSION}", "--activate"],
                           cwd=str(web), check=False, env=build_env)
            pnpm = shutil.which("pnpm", path=path_env)
        if pnpm:
            pnpm_cmd = [pnpm]
        else:
            npx = shutil.which("npx", path=path_env)
            if not npx:
                _fail("未找到 pnpm/npx", [
                    f"请安装 pnpm（npm install -g pnpm@{PNPM_VERSION}）后重跑 {_INSTALL_ENTRY}"])
            pnpm_cmd = [npx, "--yes", f"pnpm@{PNPM_VERSION}"]

    def _run(cmd: list[str]) -> None:
        print("  $ " + " ".join(cmd))
        p = subprocess.run(cmd, cwd=str(web), check=False, env=build_env)
        if p.returncode != 0:
            _fail("前端构建失败", [
                "请检查 Node/pnpm 版本与网络（npm 镜像可用 npm config set registry）",
                f"可手工在 {web} 执行：pnpm install --frozen-lockfile && pnpm build",
                f"构建通过后重跑 {_INSTALL_ENTRY}（或 --skip-check 单跑体检）"])

    _run(pnpm_cmd + ["install", "--frozen-lockfile"])
    _run(pnpm_cmd + ["build"])
    if not dist_index.is_file():
        _fail("前端构建产物缺失", [
            f"构建完成但未找到 {dist_index}",
            "请检查 xccv/webapp/package.json 的 build 脚本与 vite 输出目录"])
    print(f"  [OK] Web 构建产物：{dist_index}")


def _find_cargo() -> str:
    """Locate cargo: PATH first, then the default rustup install directory."""
    cargo = shutil.which("cargo")
    if cargo:
        return cargo
    fallback = Path.home() / ".cargo" / "bin" / ("cargo.exe" if IS_WINDOWS else "cargo")
    return str(fallback) if fallback.is_file() else ""


def prompt_yes_no(question: str, default: bool = False) -> bool:
    """Ask a y/n question on an interactive terminal; default on non-interactive input."""
    try:
        interactive = bool(sys.stdin and sys.stdin.isatty())
    except (AttributeError, ValueError):
        interactive = False
    if not interactive:
        print(f"{question} [y/N]: 非交互终端，默认否（可用参数显式指定）")
        return default
    try:
        ans = input(f"{question} [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    return ans in ("y", "yes", "是")


def install_rust() -> str:
    """Install a minimal stable Rust toolchain via rustup; return cargo path ('' on failure)."""
    _step("安装 Rust 工具链（rustup，minimal stable）")
    temp = Path(tempfile.gettempdir())
    try:
        if IS_WINDOWS:
            init = temp / "rustup-init.exe"
            print("  $ 下载 rustup-init.exe ...")
            _download("https://win.rustup.rs/x86_64", init, timeout=300)
            cmd = [str(init), "-y", "--profile", "minimal",
                   "--default-toolchain", "stable", "--no-modify-path"]
        else:
            script = temp / "rustup-init.sh"
            print("  $ 下载 rustup-init.sh ...")
            _download("https://sh.rustup.rs", script, timeout=300)
            cmd = ["sh", str(script), "-y", "--profile", "minimal",
                   "--default-toolchain", "stable", "--no-modify-path"]
        print("  $ " + " ".join(cmd))
        proc = subprocess.run(cmd, check=False)
    except Exception as exc:  # noqa: BLE001 - 网络/执行异常统一转失败指引
        print(f"[失败] Rust 安装失败: {type(exc).__name__}: {exc}")
        return ""
    if proc.returncode != 0:
        print(f"[失败] rustup 退出码 {proc.returncode}")
        return ""
    cargo = _find_cargo()
    if not cargo:
        print("[失败] rustup 已结束但未找到 cargo")
        return ""
    print(f"[完成] Rust 工具链就绪：{cargo}")
    return cargo


LINUX_SHELL_APT_PACKAGES = (
    "build-essential", "pkg-config", "libwebkit2gtk-4.1-dev",
    "libgtk-3-dev", "libayatana-appindicator3-dev", "librsvg2-dev",
    "libssl-dev", "libxdo-dev", "patchelf",
)
_LINUX_PKG_MODULES = (
    (("webkit2gtk-4.1",), "libwebkit2gtk-4.1-dev"),
    (("gtk+-3.0",), "libgtk-3-dev"),
    (("ayatana-appindicator3-0.1", "appindicator3-0.1"),
     "libayatana-appindicator3-dev"),
    (("librsvg-2.0",), "librsvg2-dev"),
    (("openssl",), "libssl-dev"),
)


def linux_shell_build_missing() -> list[str]:
    """Return missing Linux desktop-shell build prerequisites (cc / pkg-config / Tauri libs)."""
    missing: list[str] = []
    if not any(shutil.which(c) for c in ("cc", "gcc", "clang")):
        missing.append("C 编译器/链接器 cc（build-essential）")
    pkg_config = shutil.which("pkg-config")
    if not pkg_config:
        missing.append("pkg-config")
    else:
        for modules, pkg in _LINUX_PKG_MODULES:
            found = False
            for mod in modules:
                try:
                    r = subprocess.run([pkg_config, "--exists", mod],
                                       check=False, timeout=15,
                                       capture_output=True)
                except (OSError, subprocess.SubprocessError):
                    break
                if r.returncode == 0:
                    found = True
                    break
            if not found:
                missing.append(pkg)
    return missing


def linux_shell_deps_hint() -> list[str]:
    """apt-get install guidance for the Linux desktop-shell build prerequisites."""
    pkgs = " ".join(LINUX_SHELL_APT_PACKAGES)
    return [
        "Linux 桌面壳构建需要 C 编译器与 Tauri 系统开发库，请先安装（Ubuntu/Debian）：",
        f"  sudo apt-get update && sudo apt-get install -y {pkgs}",
        "安装后重跑安装器即可继续构建（仅无头推理服务可加 --skip-web 跳过本步）。",
    ]


def cargo_failure_hint(output: str) -> tuple[str, list[str]] | None:
    """Map common cargo build failure text to an accurate cause and guidance."""
    text = output or ""
    if "linker `cc` not found" in text or "linker `cc`" in text:
        return ("桌面壳构建失败：缺少 C 编译器/链接器（cc）",
                list(linux_shell_deps_hint()))
    if (("pkg-config" in text and ("not found" in text or "No package" in text))
            or "The system library `" in text):
        return ("桌面壳构建失败：缺少系统开发库",
                list(linux_shell_deps_hint()))
    if "link.exe" in text:
        return ("桌面壳构建失败：缺少 MSVC 链接器",
                ["请安装 Visual Studio 生成工具（勾选「使用 C++ 的桌面开发」组件），",
                 "安装后重跑安装器即可继续构建。"])
    return None


def ensure_shell_exes(root: Path, skip: bool, *, rust_mode: str = "ask",
                      allow_node_download: bool = True,
                      node_mirror: str = "") -> None:
    """桌面壳可执行文件检查 / 一键构建（发行包自带时零动作）。

    发布包（Release zip）按原路径附带全部预编译壳 exe——存在即跳过，安装
    全程不碰 Node/Rust；源码克隆（exe 不入库）走一键构建：先产出前端产物
    （cargo 构建时内嵌 ../dist；缺 Node 时自动下载版本矩阵版本），再
    cargo build 出全部平台壳（缺 Rust 时按 rust_mode 询问/安装/跳过）。
    """
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from xccv.launcher import SHELL_EXE_NAMES

    exe_dir = root / "xccv" / "webapp" / "src-tauri" / "target" / "release"
    expected = sorted(set(SHELL_EXE_NAMES.values()))
    missing = [n for n in expected if not (exe_dir / n).is_file()]
    _step("桌面壳可执行文件（预编译装配 / 一键构建）")
    if not missing:
        print(f"[跳过] 预编译壳齐全（{len(expected)} 个平台，{exe_dir}）——"
              "无需 Node/Rust，开箱即用")
        return
    if skip:
        print(f"[warn] 缺 {len(missing)} 个预编译壳且已 --skip-web 跳过构建："
              "桌面平台将无法启动（仅无头 service 可用）。")
        return
    print(f"[构建] 缺 {len(missing)} 个预编译壳（源码克隆形态），开始一键构建…")
    # 1) 前端产物（cargo 构建按 ../dist 内嵌；缺 Node 时自动下载版本矩阵版本）
    build_webapp(root, allow_node_download=allow_node_download,
                 node_mirror=node_mirror)
    # 1.5) Linux 桌面壳系统构建依赖预检（C 编译器 / pkg-config / Tauri 开发库）
    if not IS_WINDOWS:
        missing_deps = linux_shell_build_missing()
        if missing_deps:
            _fail("缺少 Linux 桌面壳构建依赖", [
                "未找到：" + "、".join(missing_deps),
                *linux_shell_deps_hint(),
            ])
    # 2) Rust 工具链（缺失时按 rust_mode 询问/自动安装/跳过）
    cargo = _find_cargo()
    if not cargo:
        want = False
        if rust_mode == "yes":
            want = True
        elif rust_mode == "ask":
            want = prompt_yes_no(
                "未找到 Rust 工具链（cargo），构建桌面壳需要 Rust。"
                "是否自动安装 Rust（rustup minimal stable，约 200 MB）？")
        if want:
            cargo = install_rust()
        if not cargo:
            _fail("未找到 Rust 工具链（cargo，桌面壳构建必需）", [
                ("安装 rustup（https://rustup.rs 或 https://rsproxy.cn，"
                 "stable 档；Windows 另需 Visual Studio 生成工具的 C++ 组件，"
                 "Linux 另需 Tauri 系统构建依赖，见 docs/quickstart.md）"),
                f"安装后重跑 {_INSTALL_ENTRY} 自动续建；或手工在 {_SHELL_DIR_HINT} 执行：",
                "  cargo build --release --workspace --features custom-protocol",
                "仅用无头推理服务（不开桌面窗口）时，可改用 --skip-web 跳过本步",
            ])
    # 3) 工作区构建（10 平台一次产出）
    src_tauri = root / "xccv" / "webapp" / "src-tauri"
    build_env = os.environ.copy()
    cargo_dir = str(Path(cargo).parent)
    if cargo_dir not in build_env.get("PATH", "").split(os.pathsep):
        build_env["PATH"] = cargo_dir + os.pathsep + build_env.get("PATH", "")
    print(f"  $ cargo build --release --workspace --features custom-protocol"
          f"  (in {src_tauri})")
    print("    （首次构建需编译依赖，可能耗时数分钟；失败时打印日志尾部）")
    try:
        proc = subprocess.run(
            [cargo, "build", "--release", "--workspace",
             "--features", "custom-protocol"],
            cwd=str(src_tauri), check=False, timeout=3600, env=build_env,
            capture_output=True, text=True, encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError) as exc:
        _fail("桌面壳构建启动失败", [f"{type(exc).__name__}: {exc}"])
    if proc.returncode != 0:
        out_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        tail = "\n".join(out_text.strip().splitlines()[-40:])
        if tail:
            print(tail)
        hint = cargo_failure_hint(out_text)
        if hint:
            _fail(hint[0], [
                *hint[1],
                f"修复后重跑 {_INSTALL_ENTRY}；或手工在 {src_tauri} 执行上述构建命令",
            ])
        _fail("桌面壳构建失败", [
            "请检查网络（crate 下载可用镜像：cargo 命令加",
            "  --config \"source.crates-io.replace-with='rsproxy'\"",
            "  --config \"source.rsproxy.registry='sparse+https://rsproxy.cn/index/'\"",
            f"）后重跑 {_INSTALL_ENTRY}；或手工在 {src_tauri} 执行上述构建命令看完整报错",
        ])
    still_missing = [n for n in expected if not (exe_dir / n).is_file()]
    if still_missing:
        _fail("桌面壳构建产物缺失", [
            f"构建完成但 {exe_dir} 下缺少：{', '.join(still_missing)}",
            "请核对 src-tauri 工作区成员（apps/<key>）是否完整",
        ])
    print(f"  [OK] 预编译壳就绪：{len(expected)} 个平台（{exe_dir}）")


def offline_guide(index_name: str) -> str:
    """Offline install instructions for the current platform."""
    index = TORCH_INDEXES.get(index_name, TORCH_INDEXES["cpu"])
    if IS_WINDOWS:
        return OFFLINE_GUIDE.format(torch=TORCH_VERSION, tv=TORCHVISION_VERSION,
                                    index=index)
    return (
        "离线安装指引（内网/无网机器，单虚拟环境）：\n"
        "  1. 在任一可联网的 Linux x86_64 机器（Python 3.11）执行：\n"
        "       pip download -d wheels/ -r requirements.txt\n"
        f"       pip download -d wheels/ torch=={TORCH_VERSION} "
        f"torchvision=={TORCHVISION_VERSION} --index-url {index}\n"
        "  2. 把整个仓库目录与 wheels/ 目录一并拷贝到离线机；\n"
        "  3. 在离线机仓库根执行：\n"
        "       python3.11 -m venv venv\n"
        "       venv/bin/python -m pip install --no-index --find-links wheels/ "
        f"torch=={TORCH_VERSION} torchvision=={TORCHVISION_VERSION}\n"
        "       venv/bin/python -m pip install --no-index --find-links wheels/ "
        "-r requirements.txt\n"
        "  4. 写解释器路径：\n"
        "       <仓库根>/venv/bin/python -> python_path.txt\n"
        "  4.5 桌面壳（仅离线机需源码构建壳时）：发行包自带预编译壳可跳过本步；\n"
        "       联网机装 Node 与 Rust 后在仓库根执行 bash install.sh 一键构建，\n"
        "       或把构建好的 xccv/webapp/dist 与\n"
        "       xccv/webapp/src-tauri/target/release 拷到离线机同路径。\n"
        "  5. 运行 bash run_main.sh 启动主界面（或运行 python tools/env_check.py 体检）。\n"
        "  详细说明见 docs/FAQ.md 与 README「安装」一节。\n"
    )


def print_offline_guide(index_name: str) -> None:
    """离线机安装指引：在联网机 pip download，离线机 --no-index 安装。"""
    _step("离线安装指引")
    print(offline_guide(index_name))


def main(argv: list | None = None) -> int:
    _safe_console()
    ap = argparse.ArgumentParser(
        description="XCcv 一键环境安装器（GPU 探测 / torch 源选择 / venv / "
                    "依赖安装 / 环境体检）")
    ap.add_argument("--root", default=str(ROOT_DEFAULT),
                    help="仓库根目录（默认为本脚本上级目录）")
    ap.add_argument("--venv-name", default="venv",
                    help="虚拟环境目录名（默认 venv，置于仓库根；"
                         "同一环境安装全部依赖）")
    ap.add_argument("--index", default="",
                    help="torch 安装源：cu128 / cu126 / cpu 或完整 URL"
                         "（缺省按 GPU 自动选择）")
    ap.add_argument("--torch", default=TORCH_VERSION,
                    help=f"torch 版本（默认 {TORCH_VERSION}）")
    ap.add_argument("--torchvision", default=TORCHVISION_VERSION,
                    help=f"torchvision 版本（默认 {TORCHVISION_VERSION}）")
    ap.add_argument("--offline", action="store_true",
                    help="只打印离线安装指引，不做任何安装动作")
    ap.add_argument("--skip-check", action="store_true",
                    help="最后不运行 env_check.py 体检")
    ap.add_argument("--skip-web", action="store_true",
                    help="跳过前端产物与桌面壳构建（发行包自带预编译壳时无需此参数；"
                         "仅无头 service 场景使用）")
    ap.add_argument("--no-download-node", action="store_true",
                    help="Do not auto-download Node.js when missing "
                         "(use an existing Node.js or xccv/webapp/dist)")
    ap.add_argument("--node-mirror", default=os.environ.get("XCCV_NODE_MIRROR", ""),
                    help="Base URL of a Node.js dist mirror "
                         "(e.g. https://npmmirror.com/mirrors/node)")
    ap.add_argument("--install-rust", action="store_true",
                    help="Install Rust via rustup without asking when cargo is missing")
    ap.add_argument("--no-install-rust", action="store_true",
                    help="Never ask/install Rust; fail with guidance when cargo is missing")
    args = ap.parse_args(argv)
    if args.install_rust and args.no_install_rust:
        ap.error("--install-rust and --no-install-rust are mutually exclusive")

    # 防御性清洗：命令行展开可能让尾反斜杠转义闭引号（如 --root "E:\dir\"），
    # 路径里带入 " 或以 \ 结尾——去引号、去尾反斜杠后再解析
    root = Path(args.root.strip('"').rstrip('\\') or '.').resolve()
    if not (root / "requirements.txt").is_file():
        _fail("仓库根定位失败", [
            f"{root} 下没有 requirements.txt",
            f"请在仓库根目录运行 {_INSTALL_ENTRY}，或用 --root 指定仓库根",
        ])
    print("=" * 62)
    print("XCcv 一键环境安装")
    print(f"仓库根：{root}")
    print(f"宿主解释器：{sys.executable}")
    print(f"版本矩阵：torch=={args.torch} torchvision=={args.torchvision}"
          "（ultralytics 8.4.7 约束 torch<2.10）")
    print(f"构建工具：Node.js v{NODE_VERSION}（缺则自动下载）/ pnpm@{PNPM_VERSION}")
    print("=" * 62)

    check_host_python()

    if args.offline:
        index_name, _, _ = select_torch_index(
            detect_gpu(), args.index, args.torch)
        print_offline_guide(index_name)
        return 0

    gpu = None
    if not args.index:
        _step("GPU 探测")
        gpu = detect_gpu()
        if gpu is None:
            print("[CPU] 未检测到 NVIDIA 显卡/驱动：将安装 CPU 版 torch"
                  "（平台全部功能可用，训练与推理速度受限）")
        else:
            print(f"[GPU] {gpu['name']}  驱动 {gpu.get('driver')}  "
                  f"算力 sm_{gpu.get('compute_cap')}")
    index_name, index_url, reason = select_torch_index(
        gpu, args.index, args.torch)
    segment = TORCH_LOCAL_SEGMENTS.get(index_name, "")
    print(f"[torch 源] {index_name} -> {index_url}"
          + (f"（wheel 本地段 {segment}）" if segment else ""))
    if not args.index:
        print(f"（选择原因：{reason}）")

    venv_py = ensure_venv(root / args.venv_name)
    install_dependencies(venv_py, root, index_url, args.torch,
                         args.torchvision, segment)
    write_python_path(venv_py, root)
    if not args.skip_web:
        # 预编译壳齐全（发行包形态）即零动作；源码克隆（exe 不入库）一键构建：
        # 前端产物 → cargo 工作区构建，全部平台壳开箱即用。
        rust_mode = ("yes" if args.install_rust
                     else "no" if args.no_install_rust else "ask")
        ensure_shell_exes(root, skip=args.skip_web, rust_mode=rust_mode,
                          allow_node_download=not args.no_download_node,
                          node_mirror=args.node_mirror)
    elif not (root / "xccv" / "webapp" / "src-tauri" / "target" / "release"
              / ("XCcv.exe" if IS_WINDOWS else "XCcv")).is_file():
        print("[warn] 已跳过前端与桌面壳构建且预编译壳缺失："
              "桌面平台将无法启动（仅无头 service 可用）。")
    if not args.skip_check:
        verify_runtime_chain(venv_py, root)
        run_env_check(root)
    print()
    print(f"全部完成：运行 {_RUN_ENTRY} 打开主界面；权重可按需运行")
    print(f"  python tools{_TOOLS_SEP}download_weights.py --list   查看并补齐。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
