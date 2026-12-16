"""GPU 状态观测（nvidia-smi 低频轮询，无常驻高负载纪律）。

部署平台服务运行页常驻一行 GPU 状态（P-state / 温度 / 功耗 / 利用率 /
SM 频率）；P6/P8 即掉频（判读口径）。nvidia-smi 不在 PATH 或无
GPU 时返回 None，UI 自动隐藏该行（零噪音）。
"""

from __future__ import annotations

import csv
import io
import logging
import subprocess

from .platform_win import NO_WINDOW_FLAGS, find_nvidia_smi

log = logging.getLogger(__name__)

_QUERY_FIELDS = ("pstate", "temperature.gpu", "power.draw",
                 "utilization.gpu", "clocks.sm")
_QUERY_ARGS = ("--query-gpu=" + ",".join(_QUERY_FIELDS),
               "--format=csv,noheader,nounits")


def query_gpu(timeout: float = 5.0) -> dict | None:
    """单次查询 → {"pstate": "P0", "temp_c": 45, "power_w": 62.4,
    "util_pct": 12, "sm_mhz": 1500}；不可用/失败 → None。"""
    try:
        exe = find_nvidia_smi()
        if not exe:
            return None
        proc = subprocess.run([exe, *_QUERY_ARGS], capture_output=True,
                              text=True, timeout=timeout, check=False,
                              creationflags=NO_WINDOW_FLAGS)
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        row = next(csv.reader(io.StringIO(proc.stdout.strip())))
        if len(row) < len(_QUERY_FIELDS):
            return None
        return {"pstate": row[0].strip(),
                "temp_c": _f(row[1]),
                "power_w": _f(row[2]),
                "util_pct": _f(row[3]),
                "sm_mhz": _f(row[4])}
    except Exception:
        log.debug("nvidia-smi 查询失败", exc_info=True)
        return None


def _f(v: str) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _num(v, unit: str = "") -> str:
    """数值渲染：None（nvidia-smi [N/A]）以"—"占位，不参与格式化。"""
    if isinstance(v, (int, float)):
        return f"{v:.0f}{unit}"
    return "—"


def format_gpu_line(info: dict) -> str:
    """GPU 状态字典 → 一行界面文案（含掉频提示）；字段缺失或不可解析时不抛错。"""
    warn = ""
    p = str(info.get("pstate") or "").upper()
    if p in ("P6", "P8", "P10", "P12"):
        warn = "　⚠ 疑似掉频（性能状态偏低，查电源/驱动设置）"
    return (f"GPU：性能状态 {info.get('pstate') or '—'}"
            f"　温度 {_num(info.get('temp_c'))}℃"
            f"　功耗 {_num(info.get('power_w'))}W"
            f"　利用率 {_num(info.get('util_pct'))}%"
            f"　SM 频率 {_num(info.get('sm_mhz'))}MHz{warn}")

