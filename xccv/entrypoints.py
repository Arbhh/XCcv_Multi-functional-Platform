"""平台入口单一映射（run.py / launcher / CLI 共用）。

纯标准库：run.py 在挑选解释器之前即可导入本模块，不依赖任何第三方包。
"""

from __future__ import annotations

import os
from pathlib import Path

SHELL_KEYS = (
    "main", "deploy", "model_load", "csharp_test", "flow",
    "annotation", "training", "testing", "tools", "defectgen",
)
SHELL_BINS = {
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
    for key, name in SHELL_BINS.items()
}
# 壳平台键（run.py 平台名 → 壳键；modeltools 在壳内是 tools）
SHELL_PLATFORMS = {
    "main": "main",
    "deploy": "deploy",
    "model_load": "model_load",
    "csharp_test": "csharp_test",
    "flow": "flow",
    "annotation": "annotation",
    "training": "training",
    "testing": "testing",
    "modeltools": "tools",
    "defectgen": "defectgen",
}
# 无壳回退入口（解释器直接运行的模块）
PLATFORM_MODULES = {"service": "xccv.service.main"}
DEFAULT_PLATFORM_ARGS = {
    "deploy": ["deploy"],
    "model_load": ["deploy", "models"],
    "csharp_test": ["deploy", "csharp"],
}
WINDOWS_ONLY_PLATFORMS = ("csharp_test",)


def platform_supported(key: str, *, is_windows: bool | None = None) -> bool:
    """是否支持在当前操作系统运行该平台（Linux 隐藏 C# 平台）。"""
    win = os.name == "nt" if is_windows is None else is_windows
    return win or key not in WINDOWS_ONLY_PLATFORMS


def resolve_shell_exe(key: str = "main", *, root: str | Path | None = None,
                      env: dict | None = None) -> str:
    """查找平台桌面壳可执行文件；找不到返回空串。

    顺序：XCCV_SHELL_EXE（同名或用同目录）→ 开发树
    xccv/webapp/src-tauri/target/<release|debug>（release 优先）。
    """
    name = SHELL_EXE_NAMES.get(key, "")
    if not name:
        return ""
    env = os.environ if env is None else env
    env_exe = str(env.get("XCCV_SHELL_EXE", "") or "").strip()
    if env_exe:
        p = Path(env_exe)
        if p.is_file():
            if p.name.lower() == name.lower():
                return str(p)
            sibling = p.parent / name
            if sibling.is_file():
                return str(sibling)
    base = Path(root) if root is not None else Path.cwd()
    target = base / "xccv" / "webapp" / "src-tauri" / "target"
    for profile in ("release", "debug"):
        candidate = target / profile / name
        if candidate.is_file():
            return str(candidate)
    return ""
