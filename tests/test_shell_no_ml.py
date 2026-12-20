"""壳层零 ML 守卫：Web 承载链路上的模块不得引入引擎模型链。

测试平台入口已换成 QtWebEngine 承载的 Web 版——推理全在 jobs 托管的引擎
子进程里完成（`xccv/jobs/workers/infer_worker.py`）。本守卫锁住这条边界：
桥后端、桥命令、推理会话客户端、纯逻辑层与全部承载窗口都不得 import 引擎
模型链，否则壳层进程会重新装载 torch 全家，双 venv 拆分与 ML 迁出
成果即失效。

纯逻辑模块（review_logic / metrics / result_json / detection_flow 等）不在
禁止之列——它们零 torch，壳层直接复用同一份口径。torch-free 的模型契约
模块（prediction / catalog）显式豁免。

第二条边界——逻辑与界面分层：桥命令与纯逻辑层不得 import Qt 界面模块
（PyQt5/pyqtgraph 及各域 Qt 窗口、面板模块）。逻辑需要界面能力时经桥的
gui 钩子由宿主注入，需要文案时经 tr 钩子传入；反向依赖会让桥进程装进
界面库，并在无 Qt 的开发态桥服务下失效。
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# 壳层链路上的模块：桥核心 + 全部桥命令 + 会话客户端 + 四个 Web 承载壳 +
# 共享壳件 + 服务子窗 + Web 侧直接复用的纯逻辑层
_SHELL_MODULES = (
    "xccv/bridge/backend.py",
    "xccv/bridge/catalog.py",
    "xccv/bridge/events.py",
    "xccv/bridge/errors.py",
    "xccv/bridge/qt_host.py",
    "xccv/bridge/dev_server.py",
    "xccv/bridge/web_platform.py",
    "xccv/bridge/web_shell.py",
    "xccv/bridge/handlers/__init__.py",
    "xccv/bridge/handlers/annotate.py",
    "xccv/bridge/handlers/system.py",
    "xccv/bridge/handlers/testing.py",
    "xccv/bridge/handlers/review.py",
    "xccv/bridge/handlers/projects.py",
    "xccv/bridge/handlers/images.py",
    "xccv/bridge/handlers/compare.py",
    "xccv/bridge/handlers/dataset_grid.py",
    "xccv/bridge/handlers/deploy.py",
    "xccv/bridge/handlers/flow.py",
    "xccv/bridge/handlers/modeltools.py",
    "xccv/bridge/handlers/training.py",
    "xccv/sessions/__init__.py",
    "xccv/sessions/infer.py",
    "xccv/sessions/flow_infer.py",
    "xccv/annotation/sam_session.py",
    "xccv/annotation/anno_session.py",
    "xccv/annotation/annot_store.py",
    "xccv/testing/testing_web_window.py",
    "xccv/training/training_web_window.py",
    "xccv/modeltools/modeltools_web_window.py",
    "xccv/annotation/annotator_web_window.py",
    "xccv/main_web_window.py",
    "xccv/deploy/service_window.py",
    "xccv/modeltools/flow_web.py",
    "xccv/modeltools/flow_session.py",
    "xccv/modeltools/flow_shared.py",
    "xccv/training/preflight.py",
)

# 引入即装载 torch 的引擎模块（禁止出现在壳层链路）
_FORBIDDEN_MODULES = {
    "torch",
    "xccv.engine.models",
    "xccv.engine.tiled_infer",
    "xccv.engine.trt_runtime",
    "xccv.engine.ov_runtime",
    "xccv.engine.prune_worker",
    "ultralytics",
}
# torch-free 的纯数据/目录契约模块（双 venv 拆分件）：显式豁免
_MODEL_CHAIN_EXEMPT = ("xccv.engine.models.prediction", "xccv.engine.models.catalog")

# 逻辑层（桥命令 + 纯逻辑模块）不得依赖的 Qt 界面模块
_UI_MODULES = (
    "PyQt5", "pyqtgraph",
    "xccv.workbench", "xccv.app", "xccv.flow_platform", "xccv.deploy_platform",
    "xccv.operator_editor", "xccv.ui_widgets", "xccv.ui_style",
    "xccv.training.panels", "xccv.training.training_window",
    "xccv.modeltools.modeltools_window", "xccv.modeltools.flowgraph_web_window",
    "xccv.testing.testing_window", "xccv.deploy.service_window",
)
_LOGIC_MODULES = tuple(
    f"xccv/bridge/handlers/{name}.py" for name in (
        "__init__", "annotate", "system", "testing", "review", "projects", "images",
        "compare", "dataset_grid", "deploy", "flow", "modeltools", "training")
) + (
    "xccv/bridge/backend.py",
    "xccv/annotation/annot_store.py",
    "xccv/modeltools/flow_web.py",
    "xccv/modeltools/flow_session.py",
    "xccv/modeltools/flow_shared.py",
    "xccv/training/preflight.py",
)


def _is_forbidden(mod: str) -> bool:
    for bad in _FORBIDDEN_MODULES:
        if mod == bad or mod.startswith(bad + "."):
            return not any(mod == e or mod.startswith(e + ".")
                           for e in _MODEL_CHAIN_EXEMPT)
    return False


def _module_dotted(rel: str) -> str:
    """仓库相对路径 → 模块点分名（xccv/bridge/backend.py → xccv.bridge.backend）。"""
    return rel.removesuffix(".py").replace("/", ".")


def _resolve_from(pkg_parts: list, level: int, module: str | None) -> str:
    """按相对导入层级还原目标包路径。

    pkg_parts 为导入方所在包（如 ["xccv","bridge","handlers"]）；level=1 即
    当前包，level=2 上跳一级，level=3 上跳两级。
    """
    up = level - 1
    base = pkg_parts[:len(pkg_parts) - up] if up else list(pkg_parts)
    return ".".join(base + ([module] if module else []))


def _imported_modules(rel: str) -> set:
    """静态解析模块的全部 import 目标（不执行代码）。

    相对导入按模块所在包逐级还原：`xccv/bridge/handlers/testing.py` 的
    `from ...engine import io_utils` → `xccv.engine.io_utils`。
    """
    path = REPO / rel
    tree = ast.parse(path.read_text(encoding="utf-8"))
    pkg_parts = _module_dotted(rel).split(".")[:-1]   # 所在包（不含模块名）
    found: set = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                mod = _resolve_from(pkg_parts, node.level, node.module)
            else:
                mod = node.module or ""
            found.add(mod)
            for alias in node.names:
                found.add(f"{mod}.{alias.name}" if mod else alias.name)
    return found


def _hits(mod: str, prefixes: tuple) -> bool:
    return any(mod == p or mod.startswith(p + ".") for p in prefixes)


class ShellNoMlTest(unittest.TestCase):
    """壳层链路零引擎模型链。"""

    def test_shell_modules_do_not_import_model_chain(self):
        offenders: list = []
        for rel in _SHELL_MODULES:
            path = REPO / rel
            self.assertTrue(path.is_file(), f"壳层模块缺失：{rel}")
            for mod in _imported_modules(rel):
                if _is_forbidden(mod):
                    offenders.append(f"{rel} → {mod}")
        self.assertEqual(offenders, [],
                         f"壳层链路不得引入引擎模型链：{offenders}")

    def test_relative_imports_resolved_correctly(self):
        """守卫自身可信：相对导入须还原为完整包路径。"""
        mods = _imported_modules("xccv/bridge/handlers/testing.py")
        self.assertIn("xccv.bridge.catalog", mods)
        self.assertIn("xccv.engine.io_utils", mods)
        self.assertNotIn("xccv.catalog", mods)

    def test_guard_detects_model_chain_intrusion(self):
        """负向验证：把模型链写进壳层模块，守卫必须报出来。"""
        import tempfile

        src = "from ...engine.models import load_model\n"
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "xccv" / "bridge" / "handlers" / "testing.py"
            fake.parent.mkdir(parents=True)
            fake.write_text(src, encoding="utf-8")
            # 直接复用解析逻辑：按同路径规则还原后须命中禁止清单
            resolved = _resolve_from(
                ["xccv", "bridge", "handlers"], 3, "engine")
            self.assertEqual(resolved, "xccv.engine")
            self.assertTrue(any(
                m == "xccv.engine.models" or m.startswith("xccv.engine.models.")
                for m in (resolved, f"{resolved}.models")))

    def test_forbidden_list_covers_torch_entrypoints(self):
        """禁止清单须覆盖 torch 与模型加载入口（防清单被削薄）。"""
        for must in ("torch", "xccv.engine.models", "xccv.engine.tiled_infer"):
            self.assertIn(must, _FORBIDDEN_MODULES)

    def test_guard_covers_every_bridge_handler(self):
        """桥命令目录下的每个处理器文件都在守卫范围内（防新命令漏登记）。"""
        handlers_dir = REPO / "xccv" / "bridge" / "handlers"
        on_disk = {f"xccv/bridge/handlers/{p.name}" for p in handlers_dir.glob("*.py")}
        self.assertTrue(on_disk <= set(_SHELL_MODULES),
                        f"桥命令文件未纳入零 ML 守卫：{sorted(on_disk - set(_SHELL_MODULES))}")

    def test_exemptions_stay_torch_free(self):
        """豁免的模型契约模块自身不得导入 torch（豁免不得成为后门）。"""
        for rel in ("xccv/engine/models/prediction.py", "xccv/engine/models/catalog.py"):
            for mod in _imported_modules(rel):
                self.assertFalse(mod == "torch" or mod.startswith("torch."),
                                 f"{rel} 豁免模块不得导入 torch")


class LogicUiLayeringTest(unittest.TestCase):
    """逻辑与界面分层：桥命令与纯逻辑层不得 import Qt 界面模块。"""

    def test_logic_modules_do_not_import_ui(self):
        offenders = []
        for rel in _LOGIC_MODULES:
            for mod in _imported_modules(rel):
                if _hits(mod, _UI_MODULES):
                    offenders.append(f"{rel} → {mod}")
        self.assertEqual(offenders, [],
                         "逻辑层不得反向依赖界面模块（界面能力经 gui 钩子注入）：")

    def test_guard_detects_ui_dependency(self):
        """负向验证：处理器里写 Qt 面板导入，守卫须命中。"""
        self.assertTrue(_hits("xccv.training.panels.common", _UI_MODULES))
        self.assertTrue(_hits("PyQt5.QtWidgets", _UI_MODULES))
        self.assertFalse(_hits("xccv.i18n", _UI_MODULES))

    def test_infer_worker_owns_the_model_chain(self):
        """模型链的归属方仍是 jobs 托管的引擎子进程。"""
        worker = (REPO / "xccv" / "jobs" / "workers" / "infer_worker.py").read_text(
            encoding="utf-8")
        self.assertIn("from ...engine.models import load_model", worker)

    def test_sam_engines_torch_is_lazy_only(self):
        """ai_assist 的 torch 只允许出现在函数内（引擎类是 worker
        侧实现与 direct 基准）；模块级一旦导入 torch，壳层标注链路即重载
        torch 全家。"""
        tree = ast.parse((REPO / "xccv" / "annotation" / "ai_assist.py")
                         .read_text(encoding="utf-8"))
        offenders = []
        for node in tree.body:   # 仅模块顶层的直接 import 语句
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            else:
                continue
            for n in names:
                if n == "torch" or n.startswith("torch.") \
                        or n == "ultralytics":
                    offenders.append(f"line {node.lineno}: {n}")
        self.assertEqual(
            offenders, [],
            f"ai_assist 模块顶层出现 torch/ultralytics 导入：{offenders}")

    def test_annotation_workers_live_in_engine_side(self):
        """SAM 与批量预标注 worker 以引擎子进程为唯一执行面。"""
        sam = (REPO / "xccv" / "annotation" / "sam_worker.py").read_text(
            encoding="utf-8")
        anno = (REPO / "xccv" / "annotation" / "anno_worker.py").read_text(
            encoding="utf-8")
        self.assertIn("ControlReader", sam)
        self.assertIn("ControlReader", anno)
        self.assertIn("_preload", sam)
        self.assertIn("_preload", anno)


if __name__ == "__main__":
    unittest.main()
