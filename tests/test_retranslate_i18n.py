"""Qt 原生窗页内实时换语回归（retranslate_widget_tree）。

背景：语言切换此前对 Qt 原生平台只有「整窗重建」一条路（忙碌窗口
拒绝重建、提示重开生效）。改进在替换层加原值捕获（构建期
localize_widget_tree 幂等捕获中文原值）+ 页内实时换语（还原原值后按
当前语言替换）；运行期写入的动态文本（状态栏消息、计数标签）必须
原样保留，这是本锁的核心断言。
"""

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _reset_lang() -> None:
    from xccv.i18n import set_lang

    set_lang("zh")


class RetranslateTreeTest(unittest.TestCase):
    """页内实时换语主链路：zh 捕获 → en 实时切换 → 动态文本跳过 → 回 zh。"""

    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])
        _reset_lang()

    def tearDown(self):
        _reset_lang()

    def _build_window(self):
        from PyQt5.QtWidgets import (
            QComboBox,
            QLabel,
            QLineEdit,
            QMainWindow,
            QPushButton,
            QTabWidget,
            QVBoxLayout,
            QWidget,
        )

        win = QMainWindow()
        win.setWindowTitle("XC视觉多功能平台")
        lab = QLabel("训练平台")
        btn = QPushButton("打开项目")
        btn.setToolTip("最近项目")
        combo = QComboBox()
        combo.addItems(["标注 → 训练 → 测试 → 部署，四步完成模型落地", "保存"])
        tabs = QTabWidget()
        tabs.addTab(QLabel("主界面"), "传统平台")
        edit = QLineEdit()
        edit.setPlaceholderText("搜索平台 / 项目…")
        host = QWidget()
        lay = QVBoxLayout(host)
        for wdg in (lab, btn, combo, tabs, edit):
            lay.addWidget(wdg)
        win.setCentralWidget(host)
        return win, lab, btn, combo, tabs, edit

    def test_zh_build_captures_without_substitution(self):
        from xccv.i18n import localize_widget_tree

        win, lab, _btn, _combo, _tabs, _edit = self._build_window()
        n = localize_widget_tree(win)
        self.assertEqual(n, 0, "中文模式只捕获不替换")
        self.assertEqual(lab.text(), "训练平台", "中文模式文案原样")
        store = lab.property("_xc_i18n_orig")
        self.assertIsInstance(store, dict, "原值捕获缺失")
        self.assertEqual(store.get("text"), "训练平台")

    def test_live_switch_zh_to_en_and_back(self):
        from xccv.i18n import localize_widget_tree, retranslate_widget_tree, set_lang

        win, lab, btn, combo, tabs, edit = self._build_window()
        localize_widget_tree(win)
        set_lang("en")
        n = retranslate_widget_tree(win)
        self.assertGreater(n, 0, "页内换语未改写任何条目")
        self.assertEqual(lab.text(), "Training")
        self.assertEqual(btn.toolTip(), "Recent Projects")
        self.assertEqual(combo.itemText(1), "Save")
        self.assertEqual(tabs.tabText(0), "Classic")
        self.assertEqual(edit.placeholderText(), "Search platforms / projects…")
        set_lang("zh")
        retranslate_widget_tree(win)
        self.assertEqual(lab.text(), "训练平台", "切回中文须还原原值")
        self.assertEqual(combo.itemText(1), "保存")

    def test_dynamic_text_is_untouched(self):
        """运行期写入的动态文本（状态/计数）换语时必须原样保留。"""
        from xccv.i18n import localize_widget_tree, retranslate_widget_tree, set_lang

        win, lab, *_rest = self._build_window()
        localize_widget_tree(win)
        lab.setText("训练中 3/10")            # 动态：非原值亦非译值
        set_lang("en")
        retranslate_widget_tree(win)
        self.assertEqual(lab.text(), "训练中 3/10", "动态文本被页内换语改写")
        # 已换语的静态文本再写入动态内容后，切回中文同样不得残留旧值
        set_lang("zh")
        retranslate_widget_tree(win)
        self.assertEqual(lab.text(), "训练中 3/10")

    def test_static_then_dynamic_then_static(self):
        """静态文本换语后再写回原值，仍可再次正常换语（捕获不被污染）。"""
        from xccv.i18n import localize_widget_tree, retranslate_widget_tree, set_lang

        win, lab, *_rest = self._build_window()
        localize_widget_tree(win)
        set_lang("en")
        retranslate_widget_tree(win)
        self.assertEqual(lab.text(), "Training")
        lab.setText("训练平台")               # 外部把文案写回原值
        retranslate_widget_tree(win)
        self.assertEqual(lab.text(), "Training", "原值态文本应再次被换语")
        set_lang("zh")
        retranslate_widget_tree(win)
        self.assertEqual(lab.text(), "训练平台")

    def test_en_mode_build_still_reversible(self):
        """EN 态构建（控件经 tr() 已是英文）：捕获反查为中文原值，
        页内换回中文可还原。"""
        from xccv.i18n import localize_widget_tree, retranslate_widget_tree, set_lang

        set_lang("en")
        try:
            win, lab, *_rest = self._build_window()
            from xccv.i18n_en import TABLE

            lab.setText(TABLE.get("训练平台", "训练平台"))  # 模拟 tr() 构建产物
            localize_widget_tree(win)
            store = lab.property("_xc_i18n_orig")
            self.assertEqual(store.get("text"), "训练平台",
                             "EN 态捕获须反查为中文原值")
            set_lang("zh")
            n = retranslate_widget_tree(win)
            self.assertGreater(n, 0)
            self.assertEqual(lab.text(), "训练平台")
        finally:
            _reset_lang()


if __name__ == "__main__":
    unittest.main()
