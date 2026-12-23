"""平台独立进程启动器。

每个平台对应一个独立桌面壳可执行文件（`XCcv.exe` 主平台，其余为
`XCcvDeploy.exe` / `XCcvModelLoad.exe` / `XCcvCSharp.exe` / `XCcvFlow.exe` /
`XCcvAnnotation.exe` / `XCcvTraining.exe` / `XCcvTesting.exe` /
`XCcvTools.exe` / `XCcvDefectGen.exe`），由壳进程持有
窗口并拉起平台所需的无头 Python 服务。壳内进程经环境变量 XCCV_SHELL_EXE
定位同级目录的其他平台可执行文件；壳外按开发树构建产物查找（release 优先
于 debug）。壳不可用时抛错（调用方转为页面可见的指引文案）——平台窗口只由
桌面壳承载。单实例由壳（单实例插件，按平台标识）守卫。
"""

import os
import subprocess
from pathlib import Path

from .app_paths import app_root

# 桌面壳可直接承载的平台键（有窗口形态的平台）；headless 服务（推理服务
# 独立进程等）不走壳
SHELL_KEYS = (
    "main", "deploy", "model_load", "csharp_test", "flow",
    "annotation", "training", "testing", "tools", "defectgen",
)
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

# 直达页缺省参数（壳与页面均解析 argv：deploy=部署页；
# deploy models=部署页模型加载子窗）
PLATFORM_DEFAULT_ARGS = {
    "deploy": ["deploy"],
    "model_load": ["deploy", "models"],
    "csharp_test": ["deploy", "csharp"],
}


def shell_exe(key: str = "main") -> str:
    """指定平台的桌面壳可执行文件路径；找不到返回空串。

    查找顺序：环境变量 XCCV_SHELL_EXE（壳内进程或显式指定，取所在目录 +
    平台可执行文件名）→ 开发树构建产物 xccv/webapp/src-tauri/target/
    <release|debug>（release 优先）。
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
    target = app_root() / "xccv" / "webapp" / "src-tauri" / "target"
    for profile in ("release", "debug"):
        candidate = target / profile / name
        if candidate.is_file():
            return str(candidate)
    return ""


def shell_launch(key: str, arg: str | None = None) -> subprocess.Popen | None:
    """拉起指定平台的桌面壳进程（启动该平台专属可执行文件）。

    壳可执行文件不可用、或该键没有壳形态时返回 None（调用方给出指引）。
    """
    exe = shell_exe(key)
    if not (exe and key in SHELL_KEYS):
        return None
    args = [arg] if arg else list(PLATFORM_DEFAULT_ARGS.get(key, []))
    return subprocess.Popen([exe, *args], cwd=str(app_root()),
                            close_fds=True)


def launch_platform(key: str, arg: str | None = None) -> subprocess.Popen:
    """以独立进程启动平台，返回进程句柄。

    arg 为可选的命令行参数（如数据体检的「去标注平台处理」把数据集目录
    传给标注平台）。
    """
    launched = shell_launch(key, arg)
    if launched is not None:
        return launched
    raise RuntimeError(
        f"桌面壳不可用，无法拉起平台 {key}：请构建/安装 XCcv 桌面壳程序"
        "（xccv/webapp/src-tauri，cargo build --release --workspace "
        "--features custom-protocol，生成各平台可执行文件），"
        "或设置环境变量 XCCV_SHELL_EXE 指向对应平台的壳可执行文件")
