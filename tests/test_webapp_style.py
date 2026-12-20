"""Web 侧视觉 Token 与桌面端 ui_style.py 的跨语言对账。

Web 版页面必须继承桌面端 Qt 版的视觉语言（主色青蓝 #5ec6dd / 深青 #11809c /
背景三层 / 边框两级 / 文字三级 / 圆角栅格 / 字号下限 15px）。本门禁逐项核对
两侧取值——桌面端 Token 改动后 Web 侧漏改即红。

同时锁三项易漂移点：
- 样式表不得写死颜色（只认 var(--xc-*)）；
- 组件库主题主色与桌面端一致（不得退回组件库默认蓝）；
- 字号下限 15px（桌面端有正则锁，Web 侧同口径）。
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_TOKENS_CSS = REPO / "xccv" / "webapp" / "src" / "styles" / "tokens.css"
_THEME_TS = REPO / "xccv" / "webapp" / "src" / "app" / "theme.ts"
_APP_CSS = REPO / "xccv" / "webapp" / "src" / "App.css"
# 页面级样式：各平台自己的样式表（总样式库 tokens.css → 各平台抽调）
_TESTING_CSS = REPO / "xccv" / "webapp" / "src" / "pages" / "testing" / "testing.css"
_ANNOTATE_CSS = REPO / "xccv" / "webapp" / "src" / "pages" / "annotate" / "annotate.css"

# 桌面端 Token 名 → Web 侧 CSS 变量名
_COLOR_MAP = {
    "surface": "--xc-surface",
    "panel": "--xc-panel",
    "card": "--xc-card",
    "card_hover": "--xc-card-hover",
    "border": "--xc-border",
    "border_strong": "--xc-border-strong",
    "divider": "--xc-divider",
    "primary": "--xc-primary",
    "primary_hover": "--xc-primary-hover",
    "primary_pressed": "--xc-primary-pressed",
    "primary_grad_to": "--xc-primary-grad-to",
    "primary_deep": "--xc-primary-deep",
    "primary_tint": "--xc-primary-tint",
    "primary_tint_deep": "--xc-primary-tint-deep",
    "success": "--xc-success",
    "success_deep": "--xc-success-deep",
    "success_tint": "--xc-success-tint",
    "warn": "--xc-warn",
    "warn_deep": "--xc-warn-deep",
    "warn_tint": "--xc-warn-tint",
    "danger": "--xc-danger",
    "danger_deep": "--xc-danger-deep",
    "danger_tint": "--xc-danger-tint",
    "text_1": "--xc-text-1",
    "text_2": "--xc-text-2",
    "text_3": "--xc-text-3",
    "accent2": "--xc-accent2",
    "grid": "--xc-grid",
    "scroll_handle": "--xc-scroll-handle",
    "scroll_handle_hover": "--xc-scroll-handle-hover",
    "toast_info": "--xc-toast-info",
    "on_primary": "--xc-on-primary",
}

_RADIUS_MAP = {
    "card": "--xc-r-card",
    "panel": "--xc-r-panel",
    "btn": "--xc-r-btn",
    "input": "--xc-r-input",
    "list": "--xc-r-list",
    "badge": "--xc-r-badge",
    "tooltip": "--xc-r-tooltip",
}

_SPACING_MAP = {
    "gap_s": "--xc-gap-s",
    "gap_m": "--xc-gap-m",
    "gap_l": "--xc-gap-l",
}


def _desktop_tokens() -> dict:
    """解析 xccv/ui_style.py 的 C / R / SP 三个 Token 容器字面量。"""
    from xccv import ui_style

    out = {}
    for name, cls in (("C", ui_style.C), ("R", ui_style.R), ("SP", ui_style.SP)):
        for attr in dir(cls):
            if attr.startswith("_"):
                continue
            val = getattr(cls, attr)
            if isinstance(val, (str, int)):
                out[f"{name}.{attr}"] = val
    return out


def _css_vars(path: Path) -> dict:
    """解析 CSS 文件里 :root 段的变量声明。"""
    text = path.read_text(encoding="utf-8")
    root = text.split(":root", 1)[1].split("}", 1)[0]
    return {m.group(1): m.group(2).strip()
            for m in re.finditer(r"(--[\w-]+)\s*:\s*([^;]+);", root)}


class TokenParityTest(unittest.TestCase):
    """Web Token 与桌面端 Token 逐项一致。"""

    @classmethod
    def setUpClass(cls):
        cls.desktop = _desktop_tokens()
        cls.web = _css_vars(_TOKENS_CSS)

    def test_color_tokens_match_desktop(self):
        bad = []
        for dname, wname in _COLOR_MAP.items():
            dv = self.desktop.get(f"C.{dname}")
            wv = self.web.get(wname)
            if dv is None:
                bad.append(f"桌面端缺 C.{dname}")
            elif wv is None:
                bad.append(f"Web 缺 {wname}")
            elif str(dv).lower() != str(wv).lower():
                bad.append(f"{dname}: 桌面 {dv} ≠ Web {wv}")
        self.assertEqual(bad, [], f"颜色 Token 不一致：{bad}")

    def test_radius_tokens_match_desktop(self):
        bad = []
        for dname, wname in _RADIUS_MAP.items():
            dv = self.desktop.get(f"R.{dname}")
            wv = self.web.get(wname)
            if wv != f"{dv}px":
                bad.append(f"{dname}: 桌面 {dv}px ≠ Web {wv}")
        self.assertEqual(bad, [], f"圆角 Token 不一致：{bad}")

    def test_spacing_tokens_match_desktop(self):
        bad = []
        for dname, wname in _SPACING_MAP.items():
            dv = self.desktop.get(f"SP.{dname}")
            wv = self.web.get(wname)
            if wv != f"{dv}px":
                bad.append(f"{dname}: 桌面 {dv}px ≠ Web {wv}")
        self.assertEqual(bad, [], f"间距 Token 不一致：{bad}")

    def test_dark_overlay_present(self):
        """暗色主题覆盖层须与桌面端 _dark_overlay() 逐项一致。"""
        from xccv.ui_style import _dark_overlay

        text = _TOKENS_CSS.read_text(encoding="utf-8")
        dark = text.split("[data-theme='dark']", 1)[1]
        dark_vars = {m.group(1): m.group(2).strip()
                     for m in re.finditer(r"(--[\w-]+)\s*:\s*([^;]+);", dark)}
        bad = []
        for dname, value in _dark_overlay().items():
            wname = _COLOR_MAP.get(dname)
            if wname is None:
                continue
            wv = dark_vars.get(wname)
            if wv is None:
                bad.append(f"暗色缺 {wname}")
            elif str(wv).lower() != str(value).lower():
                bad.append(f"暗色 {dname}: 桌面 {value} ≠ Web {wv}")
        self.assertEqual(bad, [], f"暗色 Token 不一致：{bad}")


class StyleHygieneTest(unittest.TestCase):
    """样式表纪律。"""

    def test_brand_primary_not_component_default(self):
        """组件库主题主色须是品牌青蓝，不得退回组件库默认蓝。"""
        ts = _THEME_TS.read_text(encoding="utf-8")
        self.assertIn("colorPrimary: TOKENS.primary", ts)
        self.assertNotIn("#2f6fed", ts, "主色退回组件库默认蓝")
        self.assertNotIn("#2f6fed", _APP_CSS.read_text(encoding="utf-8"))

    def test_app_css_uses_tokens_only(self):
        """样式表不得写死颜色字面量（主题切换与品牌一致性靠变量）。"""
        bad = []
        for path in (_APP_CSS, _TESTING_CSS, _ANNOTATE_CSS):
            hits = re.findall(r"#[0-9a-fA-F]{6}\b", path.read_text(encoding="utf-8"))
            bad.extend(f"{path.name}: {h}" for h in hits)
        self.assertEqual(bad, [], f"样式表写死颜色：{bad}")

    def test_canvas_color_matches_desktop(self):
        """画布深底与桌面端测试平台画布同色（testing_window QColor）。"""
        import re as _re

        from xccv.testing import testing_window

        src = (REPO / "xccv" / "testing" / "testing_window.py").read_text(
            encoding="utf-8")
        m = _re.search(r"setBackgroundBrush\(QBrush\(QColor\((\d+),\s*(\d+),"
                       r"\s*(\d+)\)\)\)", src)
        self.assertIsNotNone(m, "桌面端画布底色未找到")
        want = "#{:02x}{:02x}{:02x}".format(*(int(g) for g in m.groups()))
        web = _css_vars(_TOKENS_CSS).get("--xc-canvas")
        self.assertEqual(web, want, f"画布底色不一致：桌面 {want} ≠ Web {web}")
        self.assertTrue(testing_window)

    def test_font_size_floor_15px(self):
        """字号下限 15px（桌面端有正则锁，Web 侧同口径）。"""
        bad = []
        for label, path in (("App.css", _APP_CSS),
                            ("tokens.css", _TOKENS_CSS),
                            ("testing.css", _TESTING_CSS),
                            ("annotate.css", _ANNOTATE_CSS)):
            for m in re.finditer(r"font-size:\s*(\d+)px",
                                 path.read_text(encoding="utf-8")):
                if int(m.group(1)) < 15:
                    bad.append(f"{label}: {m.group(0)}")
        self.assertEqual(bad, [], f"字号低于 15px：{bad}")

    def test_standard_page_column_widths_match_desktop(self):
        """标准页左右列宽与桌面端固定宽一致（左 340 / 右 320）。"""
        from xccv.testing import testing_window

        src = (REPO / "xccv" / "testing" / "testing_window.py").read_text(
            encoding="utf-8")
        left = re.search(r"_build_left_panel.*?setFixedWidth\((\d+)\)", src, re.S)
        right = re.search(r"_build_right_panel.*?setFixedWidth\((\d+)\)", src, re.S)
        self.assertIsNotNone(left, "桌面端左列宽度未找到")
        self.assertIsNotNone(right, "桌面端右列宽度未找到")
        css = _TESTING_CSS.read_text(encoding="utf-8")
        self.assertIn(f"width: {left.group(1)}px", css, "左列宽与桌面端不一致")
        self.assertIn(f"width: {right.group(1)}px", css, "右列宽与桌面端不一致")
        self.assertTrue(testing_window)


if __name__ == "__main__":
    unittest.main()
