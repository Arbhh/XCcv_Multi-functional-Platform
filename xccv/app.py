"""XCcv 主界面：统一入口（左侧图标导航 + 顶栏服务状态 + 四个同级平台页）。

主界面本身保持轻量（不含 torch 等重型依赖）。左侧导航切换四个同等级页面：
AI 平台（卡片墙，点击平台卡片时以独立子进程拉起标注 / 训练 / 测试 / 模型
工具，平台崩溃互不影响）、传统平台（首次进入加载算子工作台）、流程图平台
页（画布编辑由 HTML 画布窗口承担）、部署平台（推理服务控制，v0.5）。

v0.5 UI 升级（期1）：图标化导航 + 底部系统区；顶栏页面标题 + 全局搜索
（实时过滤 AI 平台卡片/最近项目）+ 服务状态胶囊（共享 ServiceHealthPoller
轮询，点击跳部署平台）；平台卡渐变图标底 + 悬停阴影抬升；最近项目横排
小卡直达训练平台。

运行：python -m xccv.app
"""

if __name__ == "__main__":  # -m 直启先亮加载中界面，再做下方重型模块级导入
    from xccv.platform_entry import early_splash

    early_splash("main", "主界面")

# QtWebEngine 早期初始化（与 platform_entry 同理，主界面也可能派生工具流程）
import logging
log = logging.getLogger(__name__)

# VC++ 运行库预载必须先于下方任何 PyQt5 导入（机理见 xccv/vc_runtime.py）
from .vc_runtime import preload as _vc_preload

_vc_preload()

from PyQt5.QtCore import Qt as _Qt
from PyQt5.QtWidgets import QApplication as _QApp

if _QApp.instance() is None:
    _QApp.setAttribute(_Qt.AA_ShareOpenGLContexts, True)
try:
    import PyQt5.QtWebEngineWidgets  # noqa: F401,E402
except Exception:
    log.debug("QtWebEngine 不可用（Web 功能降级）")


import json
import os
import sys
from pathlib import Path

from .gui_utils import ensure_console_streams, install_excepthook

ensure_console_streams()  # pythonw 下 stdout/stderr 为 None，先兜底
os.environ.setdefault("QT_API", "pyqt5")

from PyQt5.QtCore import QEvent, QSize, Qt, QTimer, QVariantAnimation, pyqtSignal  # noqa: E402
from PyQt5.QtGui import QIcon, QPixmap  # noqa: E402
from PyQt5.QtWidgets import (  # noqa: E402
    QApplication, QDialog, QFrame, QGraphicsOpacityEffect, QGridLayout,
    QComboBox, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPushButton,
    QStackedWidget, QVBoxLayout, QWidget,
)

from . import __version__, launcher  # noqa: E402  版本号统一在包 __init__ 维护
from .app_paths import app_root  # noqa: E402
from .ui_style import C, apply_app_theme, bind_style, token  # noqa: E402
from .ui_widgets import (  # noqa: E402
    HoverCard, PlatformCard, StatusDot, gradient_tile, nav_icon,
    relative_time,
)
from .win_chrome import ChromeMainWindow  # noqa: E402  自定义标题栏基座
_ASSETS = Path(__file__).resolve().parent / "assets"

# 平台卡片：key / 标题 / 描述 / 图标 / 渐变底（起, 止）
_PLATFORMS = [
    ("annotation", "标注平台", "绘制矩形 / 多边形，自动保存 labelme json；分类模式一键归档",
     "annotation.png", ("#5b9df5", "#3a7ce0")),
    ("training", "训练平台", "项目管理、数据集可视化、增强策略、参数配置与实时训练曲线",
     "training.png", ("#f6a13c", "#ef7f1a")),
    ("testing", "测试平台", "加载模型推理，置信度 / IOU 实时调节，bbox 与掩码可视化",
     "testing.png", ("#57c793", "#2fae66")),
    ("tools", "模型工具", "剪枝、TensorRT 加速等模型后处理工具",
     "tools.png", ("#9d6bf0", "#7c4fe0")),
]

# 左侧导航：图标 + 文字；底部系统区（设置/文档/关于）
_NAV_ITEMS = [("ai", "AI平台", "ai"), ("trad", "传统平台", "trad"),
              ("flow", "流程图", "flow"), ("deploy", "部署平台", "deploy")]
_PAGE_TITLES = {"ai": "AI 平台", "trad": "传统平台", "flow": "流程图",
                "deploy": "部署平台"}

_SERVICE_DOT_COLOR = {"running": C.success, "starting": C.warn,
                      "stopped": C.text_3}


def icon_path(name: str) -> Path:
    return _ASSETS / name


def recent_projects(limit: int = 4, root: Path | None = None) -> list[dict]:
    """最近项目（按 project.json 修改时间倒序；主界面轻量直读 JSON）。"""
    base = root or (app_root() / "platform_data" / "projects")
    rows = []
    if base.is_dir():
        for d in base.iterdir():
            pf = d / "project.json"
            if not (d.is_dir() and pf.is_file()):
                continue
            try:
                data = json.loads(pf.read_text(encoding="utf-8"))
                mtime = pf.stat().st_mtime
            except (OSError, ValueError):
                continue
            rows.append({"name": d.name, "task": str(data.get("task") or ""),
                         "mtime": mtime})
    rows.sort(key=lambda r: -r["mtime"])
    return rows[:limit]


class _ServiceChip(QFrame):
    """顶栏服务状态胶囊：状态点 + 文字，点击跳部署平台页。"""

    clicked = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("statusChip")
        self.setCursor(Qt.PointingHandCursor)
        from .i18n import tr as _tr

        self.setToolTip(_tr("点击进入部署平台"))
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 6, 16, 6)
        lay.setSpacing(8)
        self.dot = StatusDot(10, _SERVICE_DOT_COLOR["stopped"], self)
        from .i18n import tr as _tr

        self.text = QLabel(_tr("推理服务未运行"))
        lay.addWidget(self.dot)
        lay.addWidget(self.text)

    def set_state(self, state: str, models: int = 0) -> None:
        from .i18n import tr as _tr

        self.dot.set_color(_SERVICE_DOT_COLOR.get(state, C.text_3))
        if state == "running":
            self.text.setText(_tr("推理服务运行中") if models <= 0
                              else f"{_tr('推理服务')} · {models} "
                                   f"{_tr('个模型')}")
            self.dot.stop_breath()
        elif state == "starting":
            self.text.setText(_tr("推理服务启动中…"))
            self.dot.start_breath()
        else:
            self.text.setText(_tr("推理服务未运行"))
            self.dot.stop_breath()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class _RecentChip(QFrame):
    """最近项目小卡：项目名 + 相对时间，点击直达训练平台并打开该项目。"""

    clicked = pyqtSignal(str)

    def __init__(self, name: str, when: str, parent=None):
        super().__init__(parent)
        self.setObjectName("recentChip")
        self.project_name = name
        self.setCursor(Qt.PointingHandCursor)
        from .i18n import tr as _tr

        self.setToolTip(f"{_tr('打开项目')}「{name}」")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 10, 16, 9)
        lay.setSpacing(2)
        title = QLabel(name)
        bind_style(title, lambda: f"font-size:16px; font-weight:bold; color:{token('text_1')};")
        time_label = QLabel(when)
        bind_style(time_label, lambda: f"font-size:15px; color:{token('text_3')};")
        lay.addWidget(title)
        lay.addWidget(time_label)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.project_name)
        super().mouseReleaseEvent(event)


_PlatformCard = PlatformCard   # 平台卡片统一由 ui_widgets 提供（部署页共用）


class HomeWindow(ChromeMainWindow):
    def __init__(self):
        # 品牌由侧栏上移至顶栏（去除顶栏重复字样，见 v0.5.5 批注）
        super().__init__(show_title=False)
        self.setWindowTitle("XCcv 视觉模型训练平台")
        self.setWindowIcon(QIcon(str(icon_path("app.png"))))
        self.resize(1280, 780)
        # 共享健康轮询先建（顶栏胶囊 + 部署平台页单一请求源），UI 建好即启
        from .service_health import ServiceHealthPoller

        self._poller = ServiceHealthPoller(self)
        self._poller.state_changed.connect(self._on_service_state)
        self._platform_cards = []
        self._recent_chips = []
        self._build_ui()
        self._poller.start()
        self._on_service_state(self._poller.state(),
                               {"url": "", "models": 0, "device": ""})

    # ---- UI ----
    def _build_ui(self):
        central = QWidget()
        apply_app_theme(central)  # 仅作用于主界面子树；主题切换实时重设
        central.setObjectName("homeCentral")
        central.setStyleSheet(
            central.styleSheet()
            + "\nQWidget#homeCentral { background: transparent; }")
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- 左侧导航（图标 + 文字；底部系统区）----
        side = QFrame()
        side.setFixedWidth(200)
        bind_style(side, lambda: (
            f"background:{token('nav_side_bg', '#f7fafd')};"
            f" border-right:1px solid {token('border', '#e2ecf7')};"
            " border-bottom-left-radius: 12px;"))
        side_lay = QVBoxLayout(side)
        side_lay.setContentsMargins(14, 12, 14, 16)
        side_lay.setSpacing(10)

        self.nav_list = QListWidget()
        self.nav_list.setObjectName("navList")
        from .i18n import tr as _tr

        for _key, text, icon_kind in _NAV_ITEMS:
            self.nav_list.addItem(QListWidgetItem(
                nav_icon(icon_kind, token("text_2", "#5f7086"), 45),
                _tr(text)))
        self.nav_list.setIconSize(QSize(45, 45))
        self.nav_list.setCurrentRow(0)
        self.nav_list.currentRowChanged.connect(self._on_nav_changed)
        side_lay.addWidget(self.nav_list, stretch=1)

        # 品牌区改为固定尺寸的左上角块（随 build_header_content 重构，
        # 不再随窗口边框/标题栏伸缩），页标题/搜索/胶囊一并并入窗口顶栏
        self._build_header_content()

        # 底部系统区（占位动作，设置中心后续版本接入）
        self._nav_foot = []
        for text, kind, handler in (
                ("设置", "settings", self._show_settings_placeholder),
                ("使用文档", "doc", self._open_docs),
                ("关于", "about", self._show_about)):
            btn = QPushButton(text)
            btn.setObjectName("navFoot")
            btn.setIcon(nav_icon(kind, token("text_2", "#5f7086"), 36))
            btn.setIconSize(QSize(36, 36))
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(handler)
            side_lay.addWidget(btn)
            self._nav_foot.append((btn, kind))
        outer.addWidget(side)

        # ---- 右侧：页面栈（页标题/搜索/服务胶囊已并入窗口顶栏）----
        right = QWidget()
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(0)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_ai_page())    # 0 AI平台
        self.stack.addWidget(self._build_trad_page())  # 1 传统平台（首次进入替换）
        from .flow_platform import FlowPage  # 流程图独立平台页（画布窗口惰性）

        self._flow_page = FlowPage()                   # 跳转落点引用
        self.stack.addWidget(self._flow_page)          # 2 流程图
        from .deploy_platform import DeployPage  # 部署平台卡片页（v0.5.4 撤回独立引导页）

        self.stack.addWidget(DeployPage())             # 3 部署平台（三卡片 → 独立进程）
        right_lay.addWidget(self.stack, stretch=1)
        outer.addWidget(right, stretch=1)
        # 无边框基座：内容追加到标题栏之下（setCentralWidget 会覆盖标题栏）
        self.set_chrome_central(central)
        self._trad_workbench = None  # 算子工作台（首次导航才导入，冷启动零开销）

    # ---- 窗口顶栏（品牌角块 + 原页面顶栏内容合并）----
    def _build_header_content(self):
        """品牌区做成固定尺寸的左上角块，不再随窗口边框（标题栏）伸缩。

        蓝框规格：宽 = 侧栏宽（200），底边与页标题行分割线
        齐平（顶栏总高 120 = 原标题栏 58 + 原页面顶栏 62）；logo 48px。
        原页面顶栏的标题/搜索/服务胶囊移入顶栏弹簧两侧，搜索框与胶囊
        标记 _chrome_drag_exempt（可点击，不被当作标题栏拖拽区）。
        """
        brand = QWidget()
        brand.setFixedWidth(200)
        brand.setStyleSheet("background: transparent; border: none;")
        b_lay = QHBoxLayout(brand)
        b_lay.setContentsMargins(20, 0, 4, 0)
        b_lay.setSpacing(14)
        b_logo = QLabel()
        b_logo.setPixmap(QPixmap(str(icon_path("app.png"))).scaled(
            48, 48, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        b_logo.setFixedSize(48, 48)
        b_text = QVBoxLayout()
        b_text.setContentsMargins(0, 0, 0, 0)
        b_text.setSpacing(2)
        b_big = QLabel("XCcv")
        bind_style(b_big, lambda: f"font-size:20px; font-weight:bold; color:{token('text_1')};"
                                  "background:transparent; border:none;")
        b_small = QLabel("视觉模型训练平台")
        bind_style(b_small, lambda: f"font-size:14px; color:{token('text_2')};"
                                    "background:transparent; border:none;")
        b_text.addWidget(b_big)
        b_text.addWidget(b_small)
        b_lay.addWidget(b_logo, 0, Qt.AlignVCenter)
        b_lay.addLayout(b_text)
        b_lay.setAlignment(b_text, Qt.AlignVCenter)
        self.set_header_brand(brand)
        self.set_header_height(120)   # 58（原标题栏）+ 62（原页面顶栏）

        # 页标题紧随品牌角块；搜索框与服务胶囊移到顶栏右侧红框位
        # （窗口键上移贴顶、其下右对齐），不再占据标题行中部
        self.page_title = QLabel(_PAGE_TITLES["ai"])
        self.page_title.setObjectName("appTitle")
        bind_style(self.page_title,
                   lambda: f"font-size:22px; font-weight:bold; color:{token('text_1')};"
                           "background:transparent; border:none;")
        self.add_header_widget(self.page_title, 1)
        self.add_header_stretch(2)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索平台 / 项目…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setFixedWidth(220)
        # 连续输入 300ms 防抖后才重过滤（直接调 _apply_search 的派发点
        # ——导航切换/窗口激活等——仍即时生效）
        self._search_debounce = QTimer(self)
        self._search_debounce.setSingleShot(True)
        self._search_debounce.setInterval(300)
        self._search_debounce.timeout.connect(self._on_search_debounced)
        self.search_edit.textChanged.connect(self._on_search_typed)
        self.search_edit._chrome_drag_exempt = True   # 搜索框可点可拖选，不当标题栏
        # 胶囊/搜索框已移出 homeCentral 子树，APP_QSS 触达不到——内联自带样式
        bind_style(self.search_edit, lambda: (
            f"QLineEdit {{ background:{token('panel')};"
            f" border:1px solid {token('border_strong')};"
            f" border-radius:{token('r_input', '10px')}; padding:7px 12px;"
            f" color:{token('text_1')}; font-size:15px; }}"
            f"QLineEdit:focus {{ border:1px solid {token('primary')};"
            f" background:{token('focus_bg', '#ffffff')}; }}"))
        self.service_chip = _ServiceChip()
        self.service_chip.clicked.connect(self._goto_deploy)
        self.service_chip._chrome_drag_exempt = True  # 胶囊可点击，不当标题栏
        bind_style(self.service_chip, lambda: (
            f"QFrame#statusChip {{ background:{token('panel')};"
            f" border:1px solid {token('border')}; border-radius:12px; }}"
            f"QFrame#statusChip:hover {{ border:1px solid {token('primary')};"
            f" background:{token('card_hover')}; }}"
            f"QFrame#statusChip QLabel {{ background:transparent; border:none;"
            f" color:{token('text_2')}; font-size:15px; }}"))

        # 右侧容器：上行 = 窗口键（上移贴顶），下行 = 搜索框 + 胶囊（红框位）
        right_side = QWidget()
        right_side.setStyleSheet("background: transparent; border: none;")
        rs_lay = QVBoxLayout(right_side)
        rs_lay.setContentsMargins(0, 8, 24, 14)
        rs_lay.setSpacing(6)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(0)
        btn_row.addStretch(1)
        for b in self.take_header_buttons():
            btn_row.addWidget(b, 0, Qt.AlignTop)
        rs_lay.addLayout(btn_row)
        rs_lay.addStretch(1)
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(12)
        ctrl_row.addStretch(1)
        ctrl_row.addWidget(self.search_edit)
        ctrl_row.addWidget(self.service_chip)
        rs_lay.addLayout(ctrl_row)
        right_side._chrome_drag_exempt = True   # 容器内全是可点控件，不当标题栏
        self.add_header_widget(right_side, 3)
        # 清掉顶栏尾部遗留（旧弹簧/隐藏的默认图标标题），否则右组被夹在
        # 两个弹簧之间变成水平居中（visual-judge 实测 x700+ 全空）
        lay = self._header.layout()
        while lay.count() > 4:   # 期望终态：品牌 | 页标题 | 弹簧 | 右侧容器
            item = lay.takeAt(lay.count() - 1)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

    # ---- 最近项目实时刷新 ----
    def _refresh_recent_projects(self):
        """重建最近项目小卡（需求：不再只在启动时读一次）。

        触发时机：主界面显示（showEvent）、切回 AI 平台页（导航）、
        窗口重新激活（从训练平台开/关项目后回到主界面）。训练平台是
        独立进程，打开/退出项目对 project.json 的 mtime 影响在回到
        主界面的这三个时机全部体现。
        """
        lay = getattr(self, "_recent_chips_lay", None)
        if lay is None:
            return
        self._recent_chips.clear()
        while lay.count():   # 旧小卡与尾部弹簧一并清空
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None:
                # setParent(None) 立即脱离视图：仅 deleteLater 会残留旧卡
                # 几帧（布局已让位、旧卡仍画在原位），与新卡叠字
                w.setParent(None)
                w.deleteLater()
        for rec in recent_projects():
            chip = _RecentChip(rec["name"], relative_time(rec["mtime"]))
            chip.clicked.connect(self._open_recent_project)
            lay.addWidget(chip)
            self._recent_chips.append(chip)
        lay.addStretch(1)
        if getattr(self, "search_edit", None) is not None:
            self._apply_search(self.search_edit.text())   # 按当前关键词定可见性
        else:
            self.recent_row.setVisible(bool(self._recent_chips))

    def showEvent(self, event):
        self._refresh_recent_projects()
        super().showEvent(event)

    def changeEvent(self, event):
        # 用户在训练平台打开/退出项目后切回主界面即刷新；Qt 激活变化投递
        # 的是 ActivationChange（WindowActivate 不进 changeEvent）。
        # 激活与去激活都刷新：成本低（读几个 project.json），回窗时必然新鲜
        if event.type() == QEvent.ActivationChange:
            self._refresh_recent_projects()
        super().changeEvent(event)

    def _build_ai_page(self) -> QWidget:
        page = QWidget()
        page_lay = QVBoxLayout(page)
        page_lay.setContentsMargins(44, 26, 44, 14)
        page_lay.setSpacing(16)

        # Hero 区（搜索激活时隐藏，呈现纯结果视图）
        self.hero_row = QWidget()
        hero = QHBoxLayout(self.hero_row)
        hero.setSpacing(16)
        logo = QLabel()
        logo.setPixmap(QPixmap(str(icon_path("app.png"))).scaled(
            56, 56, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        logo.setFixedSize(56, 56)
        hero.addWidget(logo)
        hero_text = QVBoxLayout()
        hero_text.setSpacing(4)
        big_title = QLabel("欢迎使用 XCcv 视觉模型训练平台")
        big_title.setObjectName("pageTitle")
        subtitle = QLabel("标注 → 训练 → 测试 → 部署，四步完成模型落地")
        subtitle.setObjectName("pageSub")
        hero_text.addWidget(big_title)
        hero_text.addWidget(subtitle)
        hero.addLayout(hero_text)
        hero.setAlignment(Qt.AlignVCenter)
        page_lay.addWidget(self.hero_row)

        # 最近项目（横排小卡，读 platform_data/projects 的 mtime；
        # 内容随主界面显示/AI 页切换/窗口激活实时重建——见 _refresh_recent_projects）
        self.recent_row = QWidget()
        recent_lay = QVBoxLayout(self.recent_row)
        recent_lay.setContentsMargins(0, 0, 0, 0)
        recent_lay.setSpacing(8)
        self.recent_hint = QLabel("最近项目")
        self.recent_hint.setObjectName("muted")
        recent_lay.addWidget(self.recent_hint)
        self._recent_chips_lay = QHBoxLayout()
        self._recent_chips_lay.setSpacing(10)
        recent_lay.addLayout(self._recent_chips_lay)
        self._refresh_recent_projects()
        page_lay.addWidget(self.recent_row)

        # 平台卡片（2×2 网格，四个平台）
        grid = QGridLayout()
        grid.setSpacing(18)
        grid.setAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
        for i, (key, name, desc, icon, grad) in enumerate(_PLATFORMS):
            card = _PlatformCard(key, name, desc, icon_path(icon), grad)
            card.clicked.connect(lambda k=key: self._open_platform(k))
            grid.addWidget(card, i // 2, i % 2)
            self._platform_cards.append(card)
        page_lay.addLayout(grid, stretch=1)

        version = QLabel(f"XCcv v{__version__}")
        version.setObjectName("muted")
        version.setAlignment(Qt.AlignRight)
        page_lay.addWidget(version)
        return page

    def _build_trad_page(self) -> QWidget:
        """传统平台页初始壳（首次导航即被 OperatorWorkbench 替换，
        见 _on_nav_changed；真正内容=传统图像算法算子工作台）。"""
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setAlignment(Qt.AlignCenter)
        lay.setSpacing(10)
        title = QLabel("传统视觉算法平台")
        title.setObjectName("pageTitle")
        title.setAlignment(Qt.AlignCenter)
        hint = QLabel("规划中：传统图像算子")
        hint.setObjectName("pageSub")
        hint.setAlignment(Qt.AlignCenter)
        lay.addWidget(title)
        lay.addWidget(hint)
        return page

    # ---- 顶栏交互 ----
    def _on_search_typed(self, _text: str) -> None:
        """键盘输入路径：300ms 防抖，落定后才执行一次全量过滤。"""
        self._search_debounce.start()

    def _on_search_debounced(self) -> None:
        if getattr(self, "search_edit", None) is not None:
            self._apply_search(self.search_edit.text())

    def _apply_search(self, text: str) -> None:
        """全局搜索：按当前平台页过滤内容。

        AI 页：过滤平台卡（最近项目整节与 Hero 在搜索态隐藏，仅呈现
        匹配的平台卡）；部署页/流程页派发给页面的 set_search_query。
        """
        query = (text or "").strip().lower()
        for card in self._platform_cards:
            card.setVisible(not query or query in card.card_title.lower()
                            or query in card.card_desc.lower())
        # 最近项目保留搜索（更正：上轮只该修残影 bug，不该砍功能）——
        # 命中的项目卡作为结果显示；"最近项目"提示语仅在有内容时出现
        hit = 0
        for chip in self._recent_chips:
            show = not query or query in chip.project_name.lower()
            chip.setVisible(show)
            hit += show
        if getattr(self, "hero_row", None) is not None:
            self.hero_row.setVisible(not query)
        self.recent_row.setVisible(bool(query and hit)
                                   or (not query and bool(self._recent_chips)))
        if getattr(self, "recent_hint", None) is not None:
            self.recent_hint.setVisible(self.recent_row.isVisible())
        page = self.stack.currentWidget() if hasattr(self, "stack") else None
        if page is not None and hasattr(page, "set_search_query"):
            page.set_search_query(text)   # 部署页/流程页/传统页（算子工作台）

    def _goto_deploy(self) -> None:
        """顶栏服务胶囊点击 → 切到部署平台页（卡片拉起各独立模块）。"""
        self.nav_list.setCurrentRow(3)

    def _on_service_state(self, state: str, info: dict) -> None:
        self.service_chip.set_state(state, int(info.get("models", 0) or 0))

    # ---- 导航切换 ----
    def _on_nav_changed(self, row: int):
        from .i18n import tr as _tr

        key = _NAV_ITEMS[row][0] if 0 <= row < len(_NAV_ITEMS) else ""
        self.page_title.setText(_tr(_PAGE_TITLES.get(key, "")))
        if key == "trad" and self._trad_workbench is None:
            # 首次进入传统平台才加载算子工作台（主界面冷启动零开销）
            from .workbench import OperatorWorkbench

            self._trad_workbench = OperatorWorkbench()
            old = self.stack.widget(1)
            self.stack.removeWidget(old)
            # 注意：栈替换的 Qt6 专属 API 在 Qt 5.15 没有（实测首点
            # 「传统平台」即 AttributeError 崩溃），必须 remove+insert；
            # setParent(None) 断开层级后再延迟删除，避免进程尾部原生崩溃
            old.setParent(None)
            old.deleteLater()
            self.stack.insertWidget(1, self._trad_workbench)
        self.stack.setCurrentIndex(max(0, row))
        if key == "ai":
            self._refresh_recent_projects()   # 回到 AI 平台页即刷新最近项目
        if getattr(self, "search_edit", None) is not None:
            self._apply_search(self.search_edit.text())   # 新页应用当前关键词
        self._animate_page_in()

    # ---- 页面切换淡入（150ms；WebEngine 页不参与透明度动效）----
    def _animate_page_in(self):
        page = self.stack.currentWidget()
        if page is None or self.stack.currentIndex() == 2:
            return
        effect = page.graphicsEffect()
        if not isinstance(effect, QGraphicsOpacityEffect):
            effect = QGraphicsOpacityEffect(page)
            page.setGraphicsEffect(effect)
        anim = QVariantAnimation(self)
        anim.setDuration(150)
        anim.setStartValue(0.3)
        anim.setEndValue(1.0)
        anim.valueChanged.connect(self._on_fade_value)
        anim.finished.connect(self._on_fade_done)
        self._fade_effect = effect
        effect.setOpacity(0.3)
        self._fade_anim = anim
        anim.start()

    def _on_fade_value(self, v):
        effect = getattr(self, "_fade_effect", None)
        if effect is not None:
            effect.setOpacity(float(v))

    def _on_fade_done(self):
        # 淡入结束即摘除透明度效果：遗留的 QGraphicsEffect 会与卡片静态
        # 阴影形成嵌套效果（Qt 已知渲染陷阱），恢复页面普通渲染
        page = self.stack.currentWidget()
        if page is not None:
            page.setGraphicsEffect(None)
        self._fade_effect = None
        self._fade_anim = None

    # ---- 平台启动（独立子进程，单实例由平台侧守卫） ----
    def _open_platform(self, key: str):
        try:
            launcher.launch_platform(key)
        except Exception as e:
            log.warning("平台启动失败（已弹窗提示）: %s", e, exc_info=True)
            QMessageBox.critical(
                self, "无法启动平台",
                f"「{dict((p[0], p[1]) for p in _PLATFORMS).get(key, key)}」启动失败：\n"
                f"{type(e).__name__}: {e}")

    def _open_recent_project(self, name: str):
        """最近项目小卡：直达训练平台并打开该项目（argv 透传）。"""
        from .i18n import tr

        try:
            launcher.launch_platform("training", name)
        except Exception as e:
            log.warning("项目打开失败（已弹窗提示）: %s", e, exc_info=True)
            QMessageBox.critical(self, tr("无法打开项目"),
                                 f"{tr('项目')}「{name}」{tr('打开失败')}：\n"
                                 f"{type(e).__name__}: {e}")

    # ---- 系统区 ----
    def refresh_theme(self):
        """主题实时切换：圆角壳/顶栏 + 导航矢量图标按当前 token 重绘。"""
        super().refresh_theme()
        ink = token("text_2", "#5f7086")
        for i, (_key, _text, icon_kind) in enumerate(_NAV_ITEMS):
            item = self.nav_list.item(i)
            if item is not None:
                item.setIcon(nav_icon(icon_kind, ink, 45))
        for btn, kind in getattr(self, "_nav_foot", []):
            btn.setIcon(nav_icon(kind, ink, 36))

    def _show_settings_placeholder(self):
        """设置对话框：界面主题切换**即时生效**（此前需重启）
        + 界面语言切换（V0.7.2，保存后重启主界面生效）+ 版本信息。

        主题：本进程 set_theme 立即重绘；写入 ui_prefs.json 后，已打开的各
        平台进程经文件监听（install_theme_watcher）同步切换。
        语言：偏好 platform_data/ui_lang.json 全平台共享——主界面重启生效，
        各平台窗口在下次打开时生效。
        """
        from .i18n import lang, set_lang, tr
        from .ui_style import ACTIVE_THEME
        from .ui_widgets import load_prefs

        dialog = QDialog(self)
        dialog.setWindowTitle(f"{tr('设置')} - XCcv")
        lay = QVBoxLayout(dialog)
        lay.setSpacing(12)

        row = QHBoxLayout()
        row.addWidget(QLabel(tr("界面主题")))
        combo = QComboBox()
        combo.addItem(tr("浅色"), "light")
        combo.addItem(tr("暗色"), "dark")
        current = load_prefs().get("theme", ACTIVE_THEME)
        idx = combo.findData(current if current in ("light", "dark") else "light")
        combo.setCurrentIndex(max(idx, 0))
        row.addWidget(combo, stretch=1)
        lay.addLayout(row)

        lang_row = QHBoxLayout()
        lang_row.addWidget(QLabel(tr("界面语言")))
        self.cmb_lang = QComboBox()
        self.cmb_lang.addItem("中文", "zh")
        self.cmb_lang.addItem("English", "en")
        self.cmb_lang.setCurrentIndex(self.cmb_lang.findData(lang()))
        lang_row.addWidget(self.cmb_lang, stretch=1)
        lay.addLayout(lang_row)

        note = QLabel(tr("主题保存后立即生效；语言保存后各窗口自动切换"
                         "（主界面即时重建，平台窗口自动重建）。"))
        note.setObjectName("hint")
        note.setWordWrap(True)
        lay.addWidget(note)

        btns = QHBoxLayout()
        btns.addStretch(1)
        ok = QPushButton(tr("保存"))
        ok.setObjectName("accent")
        ok.clicked.connect(dialog.accept)
        cancel = QPushButton(tr("取消"))
        cancel.clicked.connect(dialog.reject)
        btns.addWidget(ok)
        btns.addWidget(cancel)
        lay.addLayout(btns)

        if dialog.exec_() != QDialog.Accepted:
            return
        self.apply_theme_choice(combo.currentData())
        # 语言：保存偏好即可——各进程的语言文件监听会自动重建窗口
        # （主界面即时重建；部署三窗重开生效），无需重启进程
        self.apply_language_choice(self.cmb_lang.currentData())

    def apply_language_choice(self, lang_code: str) -> bool:
        """保存语言偏好；返回是否发生变化（变化时调用方负责重启生效）。"""
        from .i18n import lang, set_lang

        lang_code = "en" if lang_code == "en" else "zh"
        changed = lang() != lang_code
        if changed:
            set_lang(lang_code)
        return changed

    def apply_theme_choice(self, theme: str) -> None:
        """保存主题偏好并即时切换（设置对话框与测试共用）。"""
        from .ui_style import build_qss, set_theme
        from .ui_widgets import load_prefs, save_prefs

        build_qss(theme)   # 校验可生成（失败即抛，不写坏偏好）
        prefs = load_prefs()
        if prefs.get("theme") != theme:
            prefs["theme"] = theme
            save_prefs(prefs)   # 其他平台进程经文件监听同步
        set_theme(theme)        # 本进程即时生效

    def _open_docs(self):
        from .i18n import lang, tr

        docs_dir = app_root() / "docs"
        # 按界面语言优先打开对应版本；另一语言版本与接口契约作为回退
        zh_order = ("使用文档.md", "使用文档_EN.md", "result_schema.md")
        en_order = ("使用文档_EN.md", "使用文档.md", "result_schema.md")
        for name in (en_order if lang() == "en" else zh_order):
            doc = docs_dir / name
            if doc.is_file():
                try:
                    os.startfile(str(doc))  # noqa: S606  Windows 关联程序打开
                    return
                except OSError:
                    pass
        QMessageBox.information(self, tr("使用文档"),
                                tr("未找到本地文档（docs/使用文档.md）。")
                                + "\n" + tr("接口契约见部署平台页提示。"))

    def _show_about(self):
        from .i18n import tr

        QMessageBox.about(self, tr("关于 XCcv"),
                          f"{tr('XCcv 视觉模型训练平台')} v{__version__}\n\n"
                          + tr("零基础工业视觉模型训练平台：")
                          + "\n" + tr("标注 → 训练 → 测试 → 部署（C# 上位机 HTTP API）"))


def main():
    from .gui_utils import apply_app_font, install_freeze_watchdog
    from .logsetup import setup_logging
    from .taskbar import set_process_app_user_model_id

    set_process_app_user_model_id("XCcv.Main")   # 任务栏独立条目（v0.5.5）
    from .win_qos import opt_out_power_throttling

    opt_out_power_throttling()  # 退出 EcoQoS 节流（V0.6 实测反馈：后台推理被降频）
    setup_logging("main")
    install_excepthook("XCcv 主界面")
    if "--selftest" in sys.argv:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    app = QApplication.instance() or QApplication(sys.argv)
    # 主界面单实例（跳转落点）——已在运行则转发参数（流程文件）并退出
    from .home_jump import forward_args
    from .single_instance import already_running

    if "--selftest" not in sys.argv and already_running("main", forward_args()):
        sys.exit(0)
    apply_app_font(app)  # 全局字体放大
    install_freeze_watchdog()  # 主线程卡顿留痕
    from .ui_style import install_theme_watcher

    install_theme_watcher()  # 主题偏好文件监听（OS 通知，非轮询）
    app.setWindowIcon(QIcon(str(icon_path("app.png"))))
    # 全局"加载中"界面：主界面与其他九入口行为一致
    from .splash import LoadingSplash

    splash = LoadingSplash.show_splash("主界面", "正在加载…",
                                       icon=QPixmap(str(icon_path("app.png"))))
    try:
        window = HomeWindow()
    except Exception:
        log.warning("主界面构建失败（闪屏已收尾，原样上抛）", exc_info=True)
        splash.finish()
        raise
    from .i18n import localize_widget_tree

    localize_widget_tree(window)   # 英文模式替换层（首次构建也要跑）
    window.show()
    splash.finish(window)
    from .home_jump import wire

    wire(window)   # V0.7.5 跳转接收：on_platform_message 钩子 + argv 流程文件
    # V0.7.2 实测修复：语言切换免重启——偏好文件变化即同进程重建主界面
    if "--selftest" not in sys.argv:
        from .i18n import install_language_watcher, localize_widget_tree

        # watcher 必须跨重建转移到新窗（处理完文件变化即析构
        # 会撞 Win32 监视线程销毁竞态）
        _lang_watcher = install_language_watcher(lambda: None)

        def _rebuild_home():
            nonlocal window
            new_window = HomeWindow()
            localize_widget_tree(new_window)
            new_window.show()
            if _lang_watcher is not None:
                setattr(new_window, "_lang_watcher", _lang_watcher)
            window.close()
            window.deleteLater()
            window = new_window

        if _lang_watcher is not None:
            _lang_watcher.set_rebuild(_rebuild_home)
            setattr(window, "_lang_watcher", _lang_watcher)  # 保活引用
    if "--selftest" in sys.argv:
        app.processEvents()
        print("SELFTEST OK 主界面")
        window.close()
        return
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()


# ---- Cython 编译态槽包装（信号槽参数裁剪修复，见 xccv/qt_slots.py）----
from xccv.qt_slots import apply_auto_slot_module  # noqa: E402
apply_auto_slot_module(globals())



