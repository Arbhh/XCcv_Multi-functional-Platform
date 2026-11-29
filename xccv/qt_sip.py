"""PyQt5 sip 绑定统一出口。

sip 模块可用性取决于导入顺序（Qt 先导入后 PyQt5.sip 恰可解析，独立
`import sip` 会 ModuleNotFoundError）。应用内一律
`from xccv.qt_sip import sip`——本模块保证两种发行形态（PyQt5-sip 包与
顶层 sip 包）下都能取到绑定；requirements 已显式钉 PyQt5-sip。
"""

try:
    from PyQt5 import sip  # noqa: F401
except ImportError:  # 兜底：少数环境提供顶层 sip 模块
    import sip  # noqa: F401

__all__ = ["sip"]
