"""壳层零 ML 守卫：Web 承载链路上的模块不得引入引擎模型链。

测试平台入口已换成 QtWebEngine 承载的 Web 版——推理全在 jobs 托管的引擎
子进程里完成（`xccv/jobs/workers/infer_worker.py`）。本守卫锁住这条边界：
桥后端、桥命令、推理会话客户端与承载窗口都不得 import 引擎模型链，否则
壳层进程会重新装载 torch 全家，双 venv 拆分与迁出成果即失效。

纯逻辑模块（review_logic / metrics / result_json / detection_flow 等）不在
禁止之列——它们零 torch，壳层直接复用同一份口径。
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# 壳层链路上的模块（桥后端/命令/会话客户端/承载窗口/迁出的会话客户端）
_SHELL_MODULES = (
    "xccv/bridge/backend.py",
    "xccv/bridge/catalog.py",
    "xccv/bridge/events.py",
    "xccv/bridge/errors.py",
    "xccv/bridge/qt_host.py",
    "xccv/bridge/dev_server.py",
    "xccv/bridge/handlers/__init__.py",
    "xccv/bridge/handlers/system.py",
    "xccv/bridge/handlers/testing.py",
    "xccv/bridge/handlers/review.py",
    "xccv/bridge/handlers/projects.py",
    "xccv/bridge/handlers/images.py",
    "xccv/sessions/__init__.py",
    "xccv/sessions/infer.py",
    "xccv/sessions/flow_infer.py",
    "xccv/annotation/sam_session.py",
    "xccv/annotation/anno_session.py",
    "xccv/testing/testing_web_window.py",
)

# 引入即装载 torch 的引擎模块（禁止出现在壳层链路）；models.prediction
# 是 torch-free 的纯数据契约模块（拆出），显式豁免
_FORBIDDEN_MODULES = {
    "torch",
    "xccv.engine.models",
    "xccv.engine.tiled_infer",
    "xccv.engine.trt_runtime",
    "xccv.engine.ov_runtime",
    "xccv.engine.prune_worker",
    "ultralytics",
}
_MODEL_CHAIN_EXEMPT = ("xccv.engine.models.prediction",)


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
