"""平台多语言：中文为源语言，英文走替换层。

设计（全平台中文串 3 万+，逐处包裹不现实）：
- tr(s)：英语言模式查 EN_TABLE，命中返回英文，未命中回退原文（增量覆盖，
  不阻断功能）；
- localize_widget_tree(root)：窗口构建完成后一次性遍历控件树替换静态
  文本（windowTitle/tooltip/标签/按钮/复选/组标题/页签/下拉项/表头/
  占位符/菜单）——统一接在 platform_entry.run_platform 的 build() 之后，
  动态创建的对话框在自己 __init__ 末尾各接一行；
- 动态文本（状态栏消息、分组计数等）由调用点显式 tr()；
- 语言持久化 platform_data/ui_lang.json（各平台进程共享）；
- 切换免重启：保存偏好后由 install_language_watcher 同进程生效——Web 壳
  下发页面钩子（i18next 原地切换），Qt 原生窗页内实时换语
  （retranslate_widget_tree：动态文本随下次刷新生效），整窗重建仅兜底；
  部署三窗与 defectgen 例外，重开窗口生效。

标注平台（labelme 子目录，上游代码为主）不接入；流程算子名/参数名是 IR 数据键，
不参与翻译，仅翻译其展示层文案。
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from .app_paths import app_root

_LANG_FILE = app_root() / "platform_data" / "ui_lang.json"
_lang_cache: str | None = None

# 中文原值捕获属性（挂在控件/QAction 上；页内实时换语的还原依据）
_ORIG_PROP = "_xc_i18n_orig"

_rev_table: dict[str, str] | None = None


def _rev() -> dict[str, str]:
    """反查表（英文→中文）：EN 态构建的窗口捕获中文原值用。"""
    global _rev_table
    if _rev_table is None:
        from .i18n_en import TABLE

        _rev_table = {v: k for k, v in TABLE.items()}
    return _rev_table


def _zh_of(text: str) -> str:
    """归一成中文源串：EN 态下构建出的英文文案经反查表回中文。"""
    if lang() != "en" or not text:
        return text
    return _rev().get(text, text)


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
    """保存语言偏好（各平台进程共享；下次启动生效）。"""
    global _lang_cache
    _lang_cache = "en" if v == "en" else "zh"
    try:
        _LANG_FILE.parent.mkdir(parents=True, exist_ok=True)
        _LANG_FILE.write_text(json.dumps({"lang": _lang_cache}),
                              encoding="utf-8")
    except OSError:
        pass  # 偏好写失败不阻断切换（本次会话仍生效）


def tr(s: str) -> str:
    """字符串翻译入口：英文模式查表，未命中/中文模式回退原文。"""
    if lang() != "en" or not s:
        return s
    from .i18n_en import TABLE

    return TABLE.get(s, s)


def localize_widget_tree(root) -> int:
    """窗口构建完成后一次性遍历控件树：捕获中文原值 + 按当前语言替换。

    英文模式做静态文本替换（与既有口径一致）；中文模式只补原值捕获
    不替换（返回 0）。原值捕获（_ORIG_PROP）供运行期页内实时换语
    （retranslate_widget_tree）；幂等，重复调用不覆盖既有捕获。"""
    return _walk_widget_tree(root, capture=True)


def retranslate_widget_tree(root) -> int:
    """页内实时换语（不重建窗口）：还原中文原值后按当前语言替换。

    仅改写「中文原值」或「其已登记英文译值」两类仍由替换层管理的
    文本；运行期写入的动态文本（状态栏消息、进度/计数标签）跳过，
    随下次刷新生效。整窗重建保留为兜底路径（platform_entry 换语回调）。
    返回改写条数。"""
    return _walk_widget_tree(root, capture=False)


def _walk_widget_tree(root, *, capture: bool) -> int:
    """控件树遍历器：构建期本地化与运行期页内换语共用一套归属判定。

    每控件把捕获到的中文原值存 _ORIG_PROP（dict，键=属性代号；QAction
    存自身属性）。仅当当前值等于原值或原值译值时才改写——运行期被
    写入动态内容（路径/计数/状态）的文本原样保留。"""
    if root is None:
        return 0
    from PyQt5.QtWidgets import (
        QCheckBox,
        QComboBox,
        QGroupBox,
        QLabel,
        QLineEdit,
        QMenu,
        QPushButton,
        QRadioButton,
        QTableWidget,
        QTabWidget,
        QToolButton,
        QTreeWidget,
        QWidget,
    )

    from .i18n_en import TABLE

    en_mode = lang() == "en"
    cnt = [0]

    def _decide(cur: str, zh: str) -> str | None:
        """单条换语决策：返回新值（可等于现值）；None=该条不动。"""
        if capture:
            if not en_mode:
                return cur
            if zh == cur or TABLE.get(zh) == cur:
                return TABLE.get(zh, cur)
            return None
        if cur == zh:
            return tr(zh)
        if en_mode:
            return None  # 非原值且非已登记译值 → 动态文本
        return zh if TABLE.get(zh) == cur else None

    def _store(store: dict, key: str, cur: str) -> str:
        zh = store.get(key)
        if not isinstance(zh, str):
            zh = _zh_of(cur)
            store[key] = zh
        return zh

    def _single(store: dict, key: str, cur: str, apply) -> None:
        if not cur:
            return
        new = _decide(cur, _store(store, key, cur))
        if new is not None and new != cur:
            cnt[0] += 1
            apply(new)

    def _many(store: dict, key: str, cur: list, apply) -> None:
        if not cur:
            return
        zh = store.get(key)
        if not isinstance(zh, list):
            zh = [_zh_of(c) for c in cur]
            store[key] = zh
        elif not capture and len(zh) != len(cur):
            return  # 构建后条目增删：动态组不接管
        news = []
        changed = False
        for c, z in zip(cur, zh):
            new = _decide(c, z)
            if new is None:
                new = c
            elif new != c:
                changed = True
            news.append(new)
        if changed:
            cnt[0] += 1
            apply(news)

    for w in [root] + root.findChildren(QWidget):
        try:
            orig = w.property(_ORIG_PROP)
            store = dict(orig) if isinstance(orig, dict) else {}
            tt = w.toolTip()
            if tt:
                _single(store, "tt", tt, w.setToolTip)
            wt = w.windowTitle()
            if wt:
                _single(store, "wt", wt, w.setWindowTitle)
            if isinstance(w, (QLabel, QPushButton, QCheckBox, QRadioButton,
                              QToolButton)):
                t = w.text()
                if t:
                    _single(store, "text", t, w.setText)
            if isinstance(w, QGroupBox):
                _single(store, "gt", w.title(), w.setTitle)
            if isinstance(w, QComboBox):
                _many(store, "cmb",
                      [w.itemText(i) for i in range(w.count())],
                      lambda items, w=w: [
                          w.setItemText(i, s) for i, s in enumerate(items)])
            if isinstance(w, QTabWidget):
                _many(store, "tab",
                      [w.tabText(i) for i in range(w.count())],
                      lambda items, w=w: [
                          w.setTabText(i, s) for i, s in enumerate(items)])
            if isinstance(w, QTreeWidget):
                hdr = w.headerItem()
                if hdr is not None:
                    _many(store, "tree",
                          [hdr.text(c) for c in range(w.columnCount())],
                          lambda texts, hdr=hdr: [
                              hdr.setText(c, s)
                              for c, s in enumerate(texts)])
            if isinstance(w, QTableWidget):
                items = [w.horizontalHeaderItem(c)
                         for c in range(w.columnCount())]
                if items and all(i is not None for i in items):
                    _many(store, "tbl", [i.text() for i in items],
                          lambda texts, items=items: [
                              it.setText(s)
                              for it, s in zip(items, texts)])
            if isinstance(w, QLineEdit):
                pt = w.placeholderText()
                if pt:
                    _single(store, "ph", pt, w.setPlaceholderText)
            if isinstance(w, QMenu):
                _single(store, "mnu", w.title(), w.setTitle)
            for act in w.actions():
                t = act.text()
                if not t:
                    continue
                zh = act.property(_ORIG_PROP)
                if not isinstance(zh, str):
                    zh = _zh_of(t)
                    act.setProperty(_ORIG_PROP, zh)
                new = _decide(t, zh)
                if new is not None and new != t:
                    cnt[0] += 1
                    act.setText(new)
            if store:
                w.setProperty(_ORIG_PROP, store)
        except Exception:  # noqa: BLE001 - 个别控件属性异常不阻断整体
            log.debug("控件语言适配属性异常（跳过该控件）")
            continue
    return cnt[0]


def restart_current_platform(delay_s: float = 1.6) -> bool:
    """延时拉起当前平台新进程（错峰退出旧实例，规避单实例守卫）。

    开发态重跑 `pythonw -m <入口模块>`；安装态重跑同目录独立 exe。
    stager 代码经 sys.argv[1:] 取目标命令——目标命令前**不要放双减号
    分隔参数**：python -c 的 sys.argv 不会剥掉它，新进程会启动失败
    。
    返回是否已安排重启（False 时调用方不得关闭窗口，应提示手动重启）。"""
    stage = ("import time, subprocess, sys; time.sleep(%f); "
             "subprocess.Popen(sys.argv[1:], close_fds=True)" % delay_s)
    try:
        if getattr(sys, "frozen", False):
            py = Path(sys.base_prefix) / "pythonw.exe"
            if not py.is_file():
                return False  # 无随包解释器的冻结形态：仅保存，提示手动重启
            subprocess.Popen([str(py), "-c", stage, sys.executable],
                             close_fds=True)
            return True
        spec = getattr(sys.modules.get("__main__"), "__spec__", None)
        mod = getattr(spec, "name", None) if spec is not None else None
        if not mod:
            return False
        from .launcher import _pythonw

        subprocess.Popen(
            [_pythonw(), "-c", stage, _pythonw(), "-m", mod],
            cwd=str(app_root()), close_fds=True)
        return True
    except Exception:  # noqa: BLE001
        return False


class _LangWatcher:
    """语言偏好监听器：偏好文件变化 → 400ms 防抖 → 调 rebuild 切换界面。

    rebuild 语义由宿主决定：页内实时换语优先（retranslate_widget_tree），
    整窗重建兜底（见 platform_entry / app.main 接线）。

    双通道检测：QFileSystemWatcher 文件通知为主（即时生效），1.5s 轮询
    stat 兜底——Qt 在 Windows 上文件监听已知不可靠（静默丢路径、偶发丢
    通知），单通道会把语言切换拖成"重启才生效"；两路汇入同一防抖，触发
    语义与单一来源一致。QFileSystemWatcher/QTimer 全部挂自身且**应用
    退出前不析构**——刚处理完文件变化就被销毁会撞 Win32 监视线程的销毁
    竞态（0xC0000005 实测）；宿主窗口重建时经 set_rebuild 转移回调、把
    引用挂到新窗。"""

    _POLL_MS = 1500

    def __init__(self, rebuild=None, parent=None):
        from PyQt5.QtCore import QFileSystemWatcher, QTimer

        self._rebuild = rebuild
        self._lang = lang()
        if not _LANG_FILE.exists():
            try:
                _LANG_FILE.parent.mkdir(parents=True, exist_ok=True)
                _LANG_FILE.write_text(json.dumps({"lang": self._lang}),
                                      encoding="utf-8")
            except OSError:
                pass  # 文件建不出来：本次监听可能失效（重开生效兜底）
        self._w = QFileSystemWatcher(parent)
        if _LANG_FILE.exists():
            self._w.addPath(str(_LANG_FILE))
        self._sig = self._file_sig()
        self._debounce = QTimer(self._w)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(400)
        self._poll = QTimer(self._w)
        self._poll.setInterval(self._POLL_MS)
        self._w.fileChanged.connect(self._on_file_changed)
        self._debounce.timeout.connect(self._fire)
        self._poll.timeout.connect(self._poll_tick)
        self._poll.start()

    def set_rebuild(self, rebuild):
        """宿主窗口重建后转移回调与引用（watcher 自身永不析构）。"""
        self._rebuild = rebuild

    @staticmethod
    def _file_sig():
        """偏好文件签名（内容 SHA-1）；不可读返回 None。

        以内容而非 (mtime_ns, size) 为签名：偏好文件是等长 JSON（zh/en 同为
        14 字节），连续改写可能落在 Windows 时间戳同一刻度内——仅靠元数据
        会把轮询兜底漏成「切换不生效」。文件很小，1.5s 读一次可忽略。"""
        try:
            return hashlib.sha1(_LANG_FILE.read_bytes()).hexdigest()
        except OSError:
            return None

    def _mark_changed(self):
        """变化汇入点：刷新签名、自愈重挂丢失的监听路径、启动防抖。"""
        self._sig = self._file_sig()
        if str(_LANG_FILE) not in self._w.files():
            self._w.addPath(str(_LANG_FILE))
        self._debounce.start()

    def _on_file_changed(self, path):
        self._mark_changed()

    def _poll_tick(self):
        """轮询兜底：通知丢失或监听被静默丢弃时仍能感知偏好变化。"""
        if _LANG_FILE.exists() and str(_LANG_FILE) not in self._w.files():
            self._w.addPath(str(_LANG_FILE))
        if self._file_sig() != self._sig:
            self._mark_changed()

    def _fire(self):
        # 偏好文件是跨进程共享状态，lang() 走
        # 进程内缓存——非"保存"进程的缓存恒为启动值，外部改动后
        # new_lang == self._lang 恒成立 → 平台窗口永远不重建（实测复现：
        # 主界面保存 EN 后主界面自己重建、训练/测试平台窗口纹丝不动）。
        # 此处必须绕过缓存直读文件，并同步进程缓存。
        global _lang_cache
        try:
            new_lang = json.loads(_LANG_FILE.read_text(encoding="utf-8")).get("lang")
        except Exception:  # noqa: BLE001 - 坏文件/缺失：放弃本次，防抖再等
            return
        if new_lang not in ("zh", "en"):
            return
        if new_lang == self._lang or self._rebuild is None:
            return
        self._lang = new_lang
        _lang_cache = new_lang
        self._rebuild()


def install_language_watcher(rebuild, parent=None):
    """监听语言偏好文件，变化即调 rebuild() 重建界面（免重启生效）。

    rebuild：无参回调——销毁旧窗口并按当前语言重建（由宿主提供：先建新窗
    再关旧窗，避免 quitOnLastWindowClosed 误退）。本进程保存偏好后同样
    经此回调生效（与主题切换的文件监听同款体验）。监听为双通道（文件
    通知为主 + 轮询兜底）：Windows 上通知偶发丢失时切换最迟约 2 秒生效。
    返回监听器（宿主窗口重建时经 set_rebuild 转移回调并保留引用；
    返回 None=文件不可监听，重开生效）。"""
    try:
        return _LangWatcher(rebuild, parent=parent)
    except Exception:  # noqa: BLE001 - 无 Qt 环境/监听失败 → 重开生效
        return None



