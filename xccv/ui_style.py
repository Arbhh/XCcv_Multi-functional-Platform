"""XCcv 统一视觉 Token 表（Web tokens.css 的 Python 侧对账镜像）。

- C / R / SP 三个 Token 容器（颜色 / 圆角 / 间距栅格）；
- _dark_overlay()：暗色主题覆盖层（与 Web 端暗色 Token 同源对账）。

视觉唯一事实源是 xccv/webapp/src/styles/tokens.css；本表用于跨语言对账门
（test_webapp_style 的 C/R/SP/_dark_overlay 对账）与脚本侧取色，不再承载
界面样式生成。
"""

from __future__ import annotations


class C:
    """颜色 Token。主色 primary = 青蓝 #5ec6dd。"""

    # ---- 背景三层 ----
    surface = "#f4f7fb"        # 窗口底层
    panel = "#ffffff"          # 面板 / 输入框 / 列表
    card = "#ffffff"           # 卡片
    card_hover = "#f7fbfd"     # 卡片悬停底色
    # ---- 边框 ----
    border = "#e3ecf4"         # 常规极细边框
    border_strong = "#cfe0ec"  # 输入框 / 按钮（需要可辨识的边）
    divider = "#e9eff7"        # 分割线 / 表头底线
    # ---- 主色（青蓝）----
    primary = "#5ec6dd"        # 品牌主色（填充 / 渐变起点 / 焦点）
    primary_hover = "#74d0e4"
    primary_pressed = "#41b0c9"
    primary_grad_to = "#33a9c4"   # 强调按钮渐变终点
    primary_deep = "#11809c"   # 可读深青：链接文字 / 选中文字 / 图表曲线
    primary_tint = "#e4f6fa"   # 浅青底（导航悬停 / 徽章底）
    primary_tint_deep = "#cfeef6"  # 选中态底色
    # ---- 功能色 ----
    success = "#2fbf71"
    success_deep = "#1d8a53"
    success_tint = "#e3f7ed"
    warn = "#f59e0b"
    warn_deep = "#b45309"
    warn_tint = "#fdf3e0"
    danger = "#e05252"
    danger_deep = "#b02a2a"
    danger_tint = "#fdecec"
    # ---- 文字三级 ----
    text_1 = "#1f2937"
    text_2 = "#5f7086"
    text_3 = "#93a3b5"
    # ---- 其它 ----
    accent2 = "#e8853d"        # 次强调橙（图表第二曲线 / 检测徽章）
    grid = "#dfe7f1"           # 图表网格线
    scroll_handle = "#c7d6e6"
    scroll_handle_hover = "#a9bcd6"
    toast_info = "#0f7f9b"     # Toast 深底（白字）
    on_primary = "#ffffff"


class R:
    """圆角 Token（px）。"""

    card = 14
    panel = 12
    btn = 8
    input = 8
    list = 12
    badge = 999
    tooltip = 6


class SP:
    """间距栅格（px）。"""

    gap_s = 8
    gap_m = 14
    gap_l = 24


def _dark_overlay() -> dict:
    """暗色主题覆盖层：与浅色并列，只覆盖有差异的颜色 Token。"""
    return {
        "surface": "#1c2634", "panel": "#232f3e", "card": "#232f3e",
        "card_hover": "#2a3a4d",
        "border": "#33445c", "border_strong": "#3f5674", "divider": "#2b3a4d",
        "primary_deep": "#7cd7ea",           # 暗底上的可读强调色用亮青
        "primary_tint": "#1d3d4a", "primary_tint_deep": "#25505f",
        "success_deep": "#5fd99b", "success_tint": "#1d4030",
        "warn_deep": "#e8a23c", "warn_tint": "#43331a",
        "danger_deep": "#f08c8c", "danger_tint": "#48242a",
        "text_1": "#e7eef7", "text_2": "#a6b6ca", "text_3": "#708299",
        "grid": "#33445c",
        "scroll_handle": "#3b4f68", "scroll_handle_hover": "#4c6480",
        "btn_hover": "#2c3c50", "btn_pressed": "#35485f",
        "btn_disabled_bg": "#263244",
        "focus_bg": "#28374a", "readonly_bg": "#1f2a38",
        "list_hover": "#2c3c50", "seg_border": "#2f6d80",
        "nav_side_bg": "#18212d",
    }
