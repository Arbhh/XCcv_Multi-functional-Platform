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

from .app_paths import app_root
from .entrypoints import (
    DEFAULT_PLATFORM_ARGS as PLATFORM_DEFAULT_ARGS,
)
from .entrypoints import (
    SHELL_KEYS,
    resolve_shell_exe,
)
from .entrypoints import (
    platform_supported as _platform_supported,
)
from .i18n import tr

# 仅 Windows 提供的平台（C# Demo 依赖 .NET Framework 编译器）
WINDOWS_ONLY_PLATFORMS = ("csharp_test",)
IS_WINDOWS = os.name == "nt"


def platform_supported(key: str) -> bool:
    """Whether a platform key can run on this OS (Linux hides Windows-only platforms)."""
    return _platform_supported(key, is_windows=IS_WINDOWS)


def shell_exe(key: str = "main") -> str:
    """指定平台的桌面壳可执行文件路径；找不到返回空串。

    统一映射见 xccv.entrypoints：环境变量 XCCV_SHELL_EXE 优先（壳内进程或
    显式指定，取所在目录 + 平台可执行文件名），其次开发树构建产物
    xccv/webapp/src-tauri/target/<release|debug>（release 优先）。
    """
    return resolve_shell_exe(key, root=app_root())


def shell_launch(key: str, arg: str | None = None) -> subprocess.Popen | None:
    """拉起指定平台的桌面壳进程（启动该平台专属可执行文件）。

    壳可执行文件不可用、或该键没有壳形态时返回 None（调用方给出指引）。
    """
    exe = shell_exe(key)
    if not (exe and key in SHELL_KEYS) or not platform_supported(key):
        return None
    if arg is not None and (not isinstance(arg, str) or len(arg) > 4096
                            or "\x00" in arg):
        raise ValueError("平台启动参数非法（须为不含 NUL 的短字符串）")
    args = [arg] if arg else list(PLATFORM_DEFAULT_ARGS.get(key, []))
    return subprocess.Popen([exe, *args], cwd=str(app_root()),
                            close_fds=True)


def launch_platform(key: str, arg: str | None = None) -> subprocess.Popen:
    """以独立进程启动平台，返回进程句柄。

    arg 为可选的命令行参数（如数据体检的「去标注平台处理」把数据集目录
    传给标注平台）。
    """
    if not platform_supported(key):
        raise RuntimeError(tr("C# 测试平台仅支持 Windows（需要 .NET Framework 编译器）"))
    launched = shell_launch(key, arg)
    if launched is not None:
        return launched
    raise RuntimeError(
        f"桌面壳不可用，无法拉起平台 {key}：请构建/安装 XCcv 桌面壳程序"
        "（xccv/webapp/src-tauri，cargo build --release --workspace "
        "--features custom-protocol，生成各平台可执行文件），"
        "或设置环境变量 XCCV_SHELL_EXE 指向对应平台的壳可执行文件")
