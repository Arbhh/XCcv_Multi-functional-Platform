"""Windows VC++ 运行库预载：规避 PyQt5 wheel 自带旧版运行库抢先入进程。

背景：PyQt5-Qt5 wheel 的 ``Qt5\\bin`` 目录捆绑了 2020 年的旧版 VC++ 运行库
（14.26 系列 6 个 DLL）。PyQt5 包导入时会将该目录插到 ``PATH`` 最前并
``add_dll_directory``——GUI 进程先导入 PyQt5 时旧版运行库抢先加载；此后
延迟 ``import torch`` 时新工具链构建的 ``c10.dll`` 撞上旧版运行库即初始化
失败（WinError 1114，表现为训练/测试平台「新建项目」等首次触 torch 的
操作崩溃）。

机理：Windows 加载器对同名 DLL「先入为主」——进程里已有同名模块时后续
加载一律复用。本模块在**任何 Qt 模块之前**用 ``ctypes.WinDLL`` 从系统
目录（System32 等，版本更新）预载同名 DLL，使进程内占位的一直是新版本；
PyQt5 之后再导入 torch 即正常初始化。

用法：进程入口（xccv/__init__.py）模块级首行调用 ``preload()``；
幂等、全兜底——非 Windows / DLL 缺失 / 加载失败一律静默跳过，绝不影响
启动。诊断用 ``report()`` 返回各 DLL 的 (候选路径, 实际加载路径)。
"""

from __future__ import annotations

import ctypes
import os
import sys
from ctypes import wintypes
from pathlib import Path

from .platform_win import IS_WINDOWS

# 新工具链（torch 2.9+ 等）依赖的 VC++ 运行库全家；加载顺序无关紧要，
# 同名模块先到先得。vcomp140（OpenMP）为 sklearn/torch 并行层所用，
# 一并预载防旧版占坑。
DLL_NAMES = (
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "msvcp140_atomic_wait.dll",
    "msvcp140_codecvt_ids.dll",
    "concrt140.dll",
    "vcomp140.dll",
)

_preloaded = False
_loaded_from: dict[str, str] = {}


def _system_dirs() -> list[Path]:
    """按优先级排列的候选运行库目录（排除 PyQt5/Qt5/bin）。

    同版本优先取系统目录（System32）；系统运行库偏旧时，已安装的
    scikit_learn.libs / torch/lib 若带更新版运行库可按版本号胜出。
    """
    windir = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    candidates = [windir / "System32"]
    # 32 位 Python on 64 位系统：真实系统运行库在 SysWOW64
    if sys.maxsize <= 2 ** 32:
        candidates.append(windir / "SysWOW64")
    # 第三方轮子自带的新版运行库（绝不含 PyQt5/Qt5/bin）
    sp = Path(sys.prefix) / "Lib" / "site-packages"
    candidates.append(sp / "scikit_learn.libs")
    candidates.append(sp / "torch" / "lib")
    # 前缀根（嵌入式发行版/venv base 可能自带更新版运行库，次优先）
    candidates.append(Path(sys.base_prefix))
    dirs: list[Path] = []
    seen: set[str] = set()
    for d in candidates:
        key = str(d).lower()
        if key not in seen and d.is_dir():
            seen.add(key)
            dirs.append(d)
    return dirs


def _file_version(path: Path) -> str:
    """文件版本号（VS_FIXEDFILEINFO）；取不到返回空串。"""
    try:
        ver = ctypes.windll.version
        size = ver.GetFileVersionInfoSizeW(str(path), None)
        if not size:
            return ""
        buf = ctypes.create_string_buffer(size)
        if not ver.GetFileVersionInfoW(str(path), 0, size, buf):
            return ""
        ptr = ctypes.c_void_p()
        length = ctypes.c_uint()
        if not ver.VerQueryValueW(buf, "\\", ctypes.byref(ptr),
                                 ctypes.byref(length)):
            return ""

        class _Info(ctypes.Structure):
            _fields_ = [("_sig", ctypes.c_uint32),
                        ("_stru", ctypes.c_uint32),
                        ("ms", ctypes.c_uint32),
                        ("ls", ctypes.c_uint32)]

        addr = ptr.value
        if addr is None or addr == 0:
            return ""
        info = _Info.from_address(addr)
        return (f"{info.ms >> 16}.{info.ms & 0xFFFF}."
                f"{info.ls >> 16}.{info.ls & 0xFFFF}")
    except Exception:  # noqa: BLE001 版本读取失败按"未知"处理，不阻塞预载
        return ""


def _module_path(name: str) -> str:
    """进程内已加载同名模块的完整路径（未加载返回空串）。"""
    try:
        k32 = ctypes.windll.kernel32
        k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        k32.GetModuleHandleW.restype = ctypes.c_void_p
        k32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, wintypes.LPWSTR,
                                           wintypes.DWORD]
        handle = k32.GetModuleHandleW(name)
        if not handle:
            return ""
        buf = ctypes.create_unicode_buffer(1024)
        k32.GetModuleFileNameW(handle, buf, 1024)
        return buf.value
    except Exception:  # noqa: BLE001 枚举失败按"未加载"处理，允许再试候选
        return ""


def _version_tuple(path: Path) -> tuple:
    """文件版本四元组；取不到返回空元组（视为未知，优先级最低）。"""
    text = _file_version(path)
    if not text:
        return ()
    try:
        return tuple(int(x) for x in text.split("."))
    except ValueError:
        return ()


def preload() -> None:
    """预载最优 VC++ 运行库（进程入口尽早调用；幂等全兜底）。

    仅 Windows 生效。每个 DLL 在候选目录中**按文件版本择优**（System32
    惯例优先：同版本取靠前者；版本不可读视为最低），第一个加载成功的即
    占位。任何失败静默跳过——宁可退化为旧行为，绝不阻塞启动。
    """
    global _preloaded
    if _preloaded or not IS_WINDOWS:
        return
    _preloaded = True
    for name in DLL_NAMES:
        if _module_path(name):
            continue   # 已在进程内（如嵌入式 base 先行加载）：保持现状
        candidates = [(d, _version_tuple(d / name))
                      for d in _system_dirs() if (d / name).is_file()]
        # 版本降序、同版本保持目录优先序（稳定排序）
        candidates.sort(key=lambda item: item[1], reverse=True)
        for d, _ver in candidates:
            try:
                ctypes.WinDLL(str(d / name))
                _loaded_from[name] = str(d / name)
                break
            except OSError:
                continue   # 权限/损坏等场景逐候选回退，静默兜底


def report() -> dict[str, tuple[str, str]]:
    """诊断视图：每个 DLL 的 (系统候选路径, 进程内实际加载路径)。

    实际加载路径落在 PyQt5\\Qt5\\bin 即说明旧版运行库已占位（未预载）。
    平台中立：非 Windows 无候选目录、无进程内模块，键集仍完整（值为空串）。
    """
    dirs = _system_dirs()
    out: dict[str, tuple[str, str]] = {}
    for name in DLL_NAMES:
        candidate = ""
        for d in dirs:
            if (d / name).is_file():
                candidate = str(d / name)
                break
        out[name] = (candidate, _module_path(name))
    return out
