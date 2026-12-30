"""平台多语言：中文为源语言，英文走替换层。

设计（全平台中文串 3 万+，逐处包裹不现实）：
- tr(s)：英语言模式查 EN_TABLE，未命中（或中文模式）回退原文（增量覆盖，
  不阻断功能）；
- 动态文本（状态栏消息、计数等）由调用点显式 tr()；
- 语言偏好为 platform_data/ui_lang.json（各平台进程共享）；桌面壳监听
  该文件并向各窗口推送切换。
"""

from __future__ import annotations

import json
import os
import re

from .app_paths import app_root

_LANG_FILE = app_root() / "platform_data" / "ui_lang.json"
_lang_cache: str | None = None


def lang() -> str:
    """当前界面语言（"zh"/"en"；进程内缓存，文件为准）。

    环境变量 XCCV_UI_LANG 显式指定时优先（测试/CI 固定口径，避免读入
    用户偏好使断言随外部状态漂移）；未设置时照常读偏好文件。
    """
    global _lang_cache
    if _lang_cache is None:
        env_v = os.environ.get("XCCV_UI_LANG")
        if env_v in ("zh", "en"):
            _lang_cache = env_v
            return _lang_cache
        try:
            v = json.loads(_LANG_FILE.read_text(encoding="utf-8")).get("lang")
        except Exception:  # noqa: BLE001 - 缺文件/坏 JSON → 默认中文
            v = None
        _lang_cache = v if v in ("zh", "en") else "zh"
    return _lang_cache


def set_lang(v: str) -> None:
    """保存语言偏好（各平台进程共享；运行中的窗口随壳的文件监听切换）。"""
    global _lang_cache
    _lang_cache = "en" if v == "en" else "zh"
    tmp = None
    try:
        _LANG_FILE.parent.mkdir(parents=True, exist_ok=True)
        # 原子落盘：半截偏好文件会让读回的 lang 缺失（壳监听依赖同口径）
        tmp = _LANG_FILE.with_name(f"{_LANG_FILE.name}.{os.getpid()}.part")
        tmp.write_text(json.dumps({"lang": _lang_cache}), encoding="utf-8")
        os.replace(tmp, _LANG_FILE)
    except OSError:
        pass  # 偏好写失败不阻断切换（本次会话仍生效）
    finally:
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass


def refresh_lang() -> str:
    """其它进程切换语言后刷新本进程缓存（测试钉死的环境变量优先）。"""
    global _lang_cache
    _lang_cache = None
    return lang()


def tr(s: str) -> str:
    """字符串翻译入口：英文模式查表，未命中（或中文模式）回退原文。"""
    if lang() != "en" or not s:
        return s
    from .i18n_en import TABLE

    return TABLE.get(s, s)


_UI_TEXT_KEYS = frozenset({
    "message", "tip", "status_text", "status", "title", "headline",
    "detail", "suggestion", "apply_text", "problems", "reason", "steps",
    "description",
})


def localize_text(s) -> str:
    """英文化桥返回的动态文案：先查固定词表，再按动态句式规则替换。"""
    if not isinstance(s, str) or not s or lang() != "en":
        return s
    from .i18n_en import DYNAMIC_RULES, TABLE

    hit = TABLE.get(s)
    if hit is not None:
        return hit
    if not any("\u4e00" <= c <= "\u9fff" for c in s):
        return s
    for pattern, replacement in DYNAMIC_RULES:
        out = re.sub(pattern, replacement, s)
        if out != s:
            return out
    return s


def _localize_inplace(data, allow_text: bool):
    if isinstance(data, str):
        return localize_text(data) if allow_text else data
    if isinstance(data, dict):
        keys = _UI_TEXT_KEYS | ({"text"} if allow_text else set())
        for key, value in list(data.items()):
            if key in keys and isinstance(value, str):
                data[key] = localize_text(value)
            elif isinstance(value, (dict, list)):
                data[key] = _localize_inplace(value, allow_text)
        return data
    if isinstance(data, list):
        for index, value in enumerate(data):
            data[index] = _localize_inplace(value, allow_text)
        return data
    return data


def localize_payload(data, *, allow_text: bool = False):
    """递归翻译桥响应/事件中的用户可见文案（返回深拷贝，不修改入参）。"""
    import copy

    if isinstance(data, str):
        return localize_text(data) if allow_text else data
    if not isinstance(data, (dict, list)):
        return data
    return _localize_inplace(copy.deepcopy(data), allow_text)
