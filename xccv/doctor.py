"""运行环境体检（``xccv doctor``）。"""

from __future__ import annotations

import importlib.util
import os
import platform
import sys
from pathlib import Path

CORE_MODULES = (
    ("numpy", "numpy"),
    ("cv2", "opencv-python"),
    ("PIL", "Pillow"),
    ("yaml", "PyYAML"),
)
OPTIONAL_MODULES = (
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("websockets", "websockets"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("ultralytics", "ultralytics"),
    ("onnxruntime", "onnxruntime"),
    ("openvino", "openvino"),
)


def _writable(path: Path) -> bool:
    cur = path
    while True:
        if cur.exists():
            return os.access(cur, os.W_OK)
        parent = cur.parent
        if parent == cur:
            return False
        cur = parent


def collect_doctor() -> tuple[list[str], bool]:
    """返回 (诊断行列表, 是否满足核心依赖)。"""
    from . import __version__, app_paths, entrypoints

    pkg_dir = Path(__file__).resolve().parent
    root = app_paths.app_root()
    lines: list[str] = []
    form = ("dev" if not app_paths.is_installed()
            else "legacy-app" if app_paths._is_legacy_app_layout()
            else "pip")
    lines.append(f"XCcv {__version__}  Python {sys.version.split()[0]}  {platform.system()}")
    lines.append(f"安装形态: {form}")
    lines.append(f"包目录:   {pkg_dir}")
    lines.append(f"数据根:   {root}")
    lines.append(f"数据根可写: {'是' if _writable(root) else '否'}")
    if form == "pip":
        lines.append(f"XCCV_HOME: {app_paths.data_root()}")

    core_ok = True
    for mod, dist in CORE_MODULES:
        ok = importlib.util.find_spec(mod) is not None
        if not ok:
            core_ok = False
        lines.append(f"[{'OK ' if ok else '缺 '}] {dist}")
    missing_optional = []
    for mod, dist in OPTIONAL_MODULES:
        ok = importlib.util.find_spec(mod) is not None
        if not ok:
            missing_optional.append(dist)
        lines.append(f"[{'OK ' if ok else '可选缺失'}] {dist}")
    if missing_optional:
        lines.append("可选缺失（按功能需要安装 extras）：" + ", ".join(missing_optional))

    gpu = ""
    try:
        from .gpu_monitor import query_gpu

        info = query_gpu(timeout=2.0)
        if isinstance(info, dict):
            gpu = str(info.get("name") or "")
    except Exception:  # noqa: BLE001 - 体检辅助面
        gpu = ""
    lines.append(f"GPU: {gpu or '未检测到 NVIDIA GPU / nvidia-smi'}")

    found = sum(1 for key in entrypoints.SHELL_KEYS
                if entrypoints.resolve_shell_exe(key, root=root))
    lines.append(f"桌面壳: 就绪 {found}/{len(entrypoints.SHELL_KEYS)}（pip 形态可另用发布包壳）")
    if form == "dev":
        dev_found = sum(1 for key in entrypoints.SHELL_KEYS
                        if entrypoints.resolve_shell_exe(key, root=pkg_dir.parent))
        lines.append(f"开发树桌面壳: 就绪 {dev_found}/{len(entrypoints.SHELL_KEYS)}")
    return lines, core_ok
