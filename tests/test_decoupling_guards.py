"""整体解耦回归锁：壳层零 ML / 依赖声明闭包 / 逻辑与界面分层。

覆盖四组行为：
- 壳层命令电池：零 torch 进程内逐条跑桥命令（开发解释器装 ML 导入阻断器；
  仓库根存在纯壳 venv-shell 时再真实跑一遍）；
- 依赖声明闭包：Web 承载壳导入闭包用到的第三方模块必须由 requirements.txt
  壳层组声明（直接或传递），防再出现未声明依赖；
- 模型目录/远程会话：零 torch 模型清单、同会话多模型实例的权重核对重载；
- 逻辑与界面分层：Qt 工作台委托纯逻辑层、单一来源常量/实现、文案钩子、
  一致性自检走独立引擎会话。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# 解释器启动钩子/二进制运行期垫片：没有分发元数据，与壳层依赖无关
_SHIM_MODULES = {"__main__", "cython_runtime", "sip"}
_LOCAL_PACKAGES = {"xccv", "labelme"}
_SHELL_IMPORTS = (
    "xccv.main_web_window", "xccv.testing.testing_web_window",
    "xccv.training.training_web_window", "xccv.modeltools.modeltools_web_window",
    "xccv.annotation.annotator_web_window",
    "xccv.bridge.dev_server", "xccv.deploy.service_window", "xccv.bridge.handlers",
)


def _run(args: list, timeout: float = 600) -> subprocess.CompletedProcess:
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen",
               PYTHONIOENCODING="utf-8", XCCV_UI_LANG="zh")
    return subprocess.run(args, cwd=str(REPO), env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, check=False)


def _norm(name: str) -> str:
    return name.lower().replace("_", "-")


class ShellCommandBatteryTest(unittest.TestCase):
    """壳层命令电池：零 torch 进程内桥命令全部可用。"""

    def test_battery_with_ml_import_blocker(self):
        out = _run([sys.executable, "-m", "tests._shell_battery"])
        self.assertEqual(out.returncode, 0,
                         f"命令电池失败：\n{out.stdout}\n{out.stderr[-2000:]}")
        self.assertIn("shell-battery OK", out.stdout)

    def test_battery_in_pure_shell_venv(self):
        """仓库根的纯壳 venv（按 requirements.txt 壳层组建的真实环境）。"""
        shell_py = REPO / "venv-shell" / "Scripts" / "python.exe"
        if not shell_py.is_file():
            self.skipTest("本机无 venv-shell（纯壳环境未实装）")
        out = _run([str(shell_py), "-m", "tests._shell_battery", "--no-blocker"])
        self.assertEqual(out.returncode, 0,
                         f"纯壳 venv 命令电池失败：\n{out.stdout}\n{out.stderr[-2000:]}")
        self.assertIn("shell-battery OK", out.stdout)


class DeclaredDependencyTest(unittest.TestCase):
    """Web 承载壳的导入闭包只使用 requirements.txt 声明的依赖。"""

    @staticmethod
    def _loaded_top_levels() -> set:
        """导入 Web 承载壳模块前后新增的顶层模块（排除解释器启动预载：
        测试运行器为预载 VC 运行库会先装 sklearn 等，与壳层依赖无关）。"""
        code = ("import json,sys\n"
                "base=set(sys.modules)\n"
                + "".join(f"import {m}\n" for m in _SHELL_IMPORTS)
                + "print(json.dumps(sorted(set(sys.modules)-base)))\n")
        out = _run([sys.executable, "-c", code])
        assert out.returncode == 0, out.stderr[-2000:]
        return {m.split(".")[0] for m in json.loads(out.stdout.strip().splitlines()[-1])}

    @staticmethod
    def _closure(exclude: tuple = ()) -> set:
        """requirements.txt 声明分发的传递闭包。

        条件依赖（extra / 平台标记）一并计入：已声明依赖的可选扩展装了就
        会被导入、没装由其自行降级（如 requests 之于 PySocks），不算壳层
        未声明依赖。"""
        import importlib.metadata as md

        text = (REPO / "requirements.txt").read_text(encoding="utf-8")
        declared = {_norm(m.group(1)) for m in re.finditer(
            r"^\s*([A-Za-z0-9_.\-]+)\s*==", text, re.M)} - set(exclude)
        closure, stack = set(), list(declared)
        while stack:
            dist = stack.pop()
            if dist in closure:
                continue
            closure.add(dist)
            try:
                requires = md.distribution(dist).requires or []
            except md.PackageNotFoundError:
                continue   # 环境未装齐的可选/条件依赖：没有元数据可展开
            for req in requires:
                name = re.split(r"[ ;(<>=!~\[]", req, 1)[0].strip()
                if name:
                    stack.append(_norm(name))
        return closure

    def _offenders(self, exclude: tuple = ()) -> list:
        """两层口径：

        1. 直接导入——壳层源码里明写的第三方包，必须由 requirements.txt
           的直接声明行提供（不能靠别的包的可选扩展顺带带入）；
        2. 传递加载——导入 Web 承载壳后新装载的模块，须在声明闭包内。
        """
        import importlib.metadata as md

        text = (REPO / "requirements.txt").read_text(encoding="utf-8")
        declared = {_norm(m.group(1)) for m in re.finditer(
            r"^\s*([A-Za-z0-9_.\-]+)\s*==", text, re.M)} - set(exclude)
        closure = self._closure(exclude)
        pkg2dist = md.packages_distributions()
        stdlib = set(sys.stdlib_module_names)
        offenders = []

        def dists_of(mod: str) -> set:
            return {_norm(d) for d in (pkg2dist.get(mod) or [])}

        # 1. 直接导入
        from tests.test_shell_no_ml import _SHELL_MODULES, _imported_modules

        direct: set = set()
        for rel in _SHELL_MODULES:
            direct.update(m.split(".")[0] for m in _imported_modules(rel))
        for mod in sorted(direct):
            if mod in stdlib or mod in _LOCAL_PACKAGES:
                continue
            if not dists_of(mod) & declared:
                offenders.append(
                    f"{mod}（壳层直接导入，但 requirements.txt 未直接声明；"
                    f"分发 {sorted(dists_of(mod)) or '未知'}）")

        # 2. 传递加载
        for mod in sorted(self._loaded_top_levels()):
            if mod in stdlib or mod in _LOCAL_PACKAGES or mod in _SHIM_MODULES \
                    or re.match(r"^_cython", mod):
                continue
            if not dists_of(mod):
                offenders.append(f"{mod}（无分发元数据的第三方模块）")
            elif not dists_of(mod) & closure:
                offenders.append(f"{mod}（来自未声明的分发 {sorted(dists_of(mod))}）")
        return offenders

    def test_shell_imports_use_only_declared_dependencies(self):
        self.assertEqual(self._offenders(), [],
                         "Web 承载壳用到了 requirements.txt 未声明的依赖（纯壳 venv 装不出来）：")

    def test_closure_guard_detects_undeclared_dependency(self):
        """负向验证：把 requests 从声明里拿掉，守卫必须报出来。"""
        offenders = self._offenders(exclude=("requests",))
        self.assertTrue(any("requests" in o for o in offenders),
                        f"守卫未识别未声明的 requests：{offenders}")


class ModelCatalogTest(unittest.TestCase):
    """模型目录零 torch：壳层读清单不装载模型链。"""

    def test_catalog_is_single_source_of_registry(self):
        from xccv.engine.models import catalog, registry

        self.assertEqual(list(registry.MODEL_SPECS), list(catalog.MODEL_CATALOG))
        self.assertEqual(len(catalog.MODEL_CATALOG), 14)
        for name, (task, desc) in catalog.MODEL_CATALOG.items():
            self.assertEqual(registry.MODEL_SPECS[name][:2], (task, desc), name)
        self.assertIs(registry.MODEL_META, catalog.MODEL_META)
        self.assertEqual(registry.list_models(), catalog.list_models())

    def test_list_models_never_loads_torch(self):
        code = (
            "import sys\n"
            "from xccv.engine.models import list_models  # 包级惰性出口\n"
            "names = [m['name'] for m in list_models('detection')]\n"
            "from xccv.engine.models import catalog\n"
            "same = names == [m['name'] for m in catalog.list_models('detection')]\n"
            "print('torch' in sys.modules, 'yolo11n' in names, same)\n"
        )
        out = _run([sys.executable, "-c", code])
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertIn("False True True", out.stdout)

    def test_training_models_command_works_without_torch(self):
        """training.models 不起线程、不导入 torch（清单为静态目录数据）。"""
        import ast

        src = (REPO / "xccv" / "bridge" / "handlers" / "training.py").read_text(
            encoding="utf-8")
        self.assertNotIn("warm_models_async", src)
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("panels", node.module,
                                 "桥命令不得反向依赖 Qt 面板模块")

    def test_catalog_importable_without_qt_or_torch(self):
        code = ("import sys, tests._shell_battery as b; b.install_ml_blocker();"
                "from xccv.engine.models.catalog import list_models;"
                "print(len(list_models()), 'torch' in sys.modules,"
                " 'PyQt5' in sys.modules)")
        out = _run([sys.executable, "-c", code])
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertIn("14 False False", out.stdout)


class CudaProbeTest(unittest.TestCase):
    """CUDA 可用性的零 torch 判定（壳层预检/智能推荐用）。"""

    def _probe(self, cuda_line: str | None, gpu_ok: bool) -> bool:
        from xccv.training import preflight

        with tempfile.TemporaryDirectory() as td:
            venv = Path(td) / "venv-engine"
            py = venv / "Scripts" / "python.exe"
            py.parent.mkdir(parents=True)
            py.write_bytes(b"")
            if cuda_line is not None:
                version_py = venv / "Lib" / "site-packages" / "torch" / "version.py"
                version_py.parent.mkdir(parents=True)
                version_py.write_text(
                    f"__version__ = '2.7.1+cu128'\ncuda = {cuda_line}\n",
                    encoding="utf-8")
            with mock.patch("xccv.app_paths.engine_python", return_value=str(py)), \
                    mock.patch("xccv.gpu_monitor.query_gpu",
                               return_value={"pstate": "P0"} if gpu_ok else None):
                return preflight.cuda_available()

    def test_cuda_build_with_gpu(self):
        self.assertTrue(self._probe("'12.8'", gpu_ok=True))

    def test_cpu_build_reports_no_cuda(self):
        self.assertFalse(self._probe("None", gpu_ok=True))

    def test_cuda_build_without_driver_reports_no_cuda(self):
        self.assertFalse(self._probe("'12.8'", gpu_ok=False))

    def test_unknown_engine_layout_assumes_available(self):
        """读不到构建标记时只看显卡：预检只提示不阻断，不误报「无 GPU」。"""
        self.assertTrue(self._probe(None, gpu_ok=True))
        self.assertFalse(self._probe(None, gpu_ok=False))

    def test_handler_recommend_does_not_import_torch(self):
        import ast

        src = (REPO / "xccv" / "bridge" / "handlers" / "training.py").read_text(
            encoding="utf-8")
        for node in ast.walk(ast.parse(src)):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for name in names:
                self.assertFalse(name == "torch" or name.startswith("torch."),
                                 "桥命令不得导入 torch")


class RemoteModelReloadTest(unittest.TestCase):
    """共享引擎会话上的远程模型：推理前核对 worker 内当前权重。"""

    class _FakeSession:
        def __init__(self):
            self.gen = 1
            self.loaded_path = ""
            self.loads = []
            self.predicts = 0

        def call(self, cmd, **args):
            if cmd == "load":
                self.loads.append(args["path"])
                self.loaded_path = args["path"]
                return {"path": args["path"], "task": "detection", "classes": ["a"]}
            self.predicts += 1
            return {"labels": [], "scores": [], "boxes": []}

    def test_reloads_when_session_holds_another_model(self):
        """同会话两个模型实例：后者加载会顶掉前者，前者再推理必须先重载。"""
        from xccv.sessions.flow_infer import RemoteFlowModel

        session = self._FakeSession()
        model_a = RemoteFlowModel("A.pt", session=session)
        model_b = RemoteFlowModel("B.pt", session=session)
        model_a.predict(_image())
        model_b.predict(_image())
        self.assertEqual(session.loads, ["A.pt", "B.pt"])
        model_a.predict(_image())
        self.assertEqual(session.loads, ["A.pt", "B.pt", "A.pt"])

    def test_no_reload_when_session_still_holds_same_model(self):
        from xccv.sessions.flow_infer import RemoteFlowModel

        session = self._FakeSession()
        model_a = RemoteFlowModel("A.pt", session=session)
        model_a.predict(_image())
        model_a.predict(_image())
        self.assertEqual(session.loads, ["A.pt"])

    def test_path_separator_difference_does_not_reload(self):
        """worker 回传的是 Path 归一后的路径串：分隔符/大小写不同不算换模型。"""
        from xccv.sessions.flow_infer import RemoteFlowModel

        session = self._FakeSession()
        model_a = RemoteFlowModel("E:/models/Best.pt", session=session)
        model_a.predict(_image())
        session.loaded_path = "e:\\MODELS\\best.pt"
        model_a.predict(_image())
        self.assertEqual(session.loads, ["E:/models/Best.pt"])

    def test_reload_after_worker_restart(self):
        from xccv.sessions.flow_infer import RemoteFlowModel

        session = self._FakeSession()
        model_a = RemoteFlowModel("A.pt", session=session)
        model_a.predict(_image())
        session.gen += 1        # worker 重建：会话代数变化
        session.loaded_path = ""
        model_a.predict(_image())
        self.assertEqual(session.loads, ["A.pt", "A.pt"])

    def test_session_tracks_loaded_path(self):
        from xccv.sessions.infer import InferSession

        session = InferSession.__new__(InferSession)
        session._lock = __import__("threading").Lock()
        session._pending = {}
        session.info = None
        session.loaded_path = ""
        done = []
        session._pending["r1"] = SimpleNamespace(
            rid="r1", cmd="load", channel=None, data=None, error=None,
            on_done=lambda data, error: done.append((data, error)),
            on_progress=None, timer=None)
        session._on_event({"event": "result", "id": "r1", "ok": True,
                           "data": {"path": "E:\\w\\best.pt", "classes": ["x"]}})
        self.assertEqual(session.loaded_path, "E:\\w\\best.pt")
        self.assertEqual(session.info["classes"], ["x"])
        self.assertEqual(len(done), 1)

    def test_session_clears_loaded_path_on_unload_and_exit(self):
        from xccv.sessions.infer import InferSession

        session = InferSession.__new__(InferSession)
        session._lock = __import__("threading").Lock()
        session._pending = {}
        session.info = {"path": "a.pt"}
        session.loaded_path = "a.pt"
        session._handle = session._writer = None
        for pend_cmd, event in (("unload", "result"), (None, "exit")):
            if pend_cmd is not None:
                session._pending["r"] = SimpleNamespace(
                    rid="r", cmd=pend_cmd, channel=None, data=None, error=None,
                    on_done=None, on_progress=None, timer=None)
                session._on_event({"event": event, "id": "r", "ok": True, "data": {}})
            else:
                session.loaded_path = "a.pt"
                session._on_exit(0)
            self.assertEqual(session.loaded_path, "")
            self.assertIsNone(session.info)


class SingleSourceTest(unittest.TestCase):
    """同一口径只有一份实现：界面层与桥层都指向它。"""

    def test_compare_results_single_implementation(self):
        from xccv.bridge.handlers import deploy as deploy_cmd
        from xccv.deploy_consistency import compare_results as qt_compare
        from xccv.engine import result_compare

        self.assertIs(deploy_cmd.compare_results, result_compare.compare_results)
        self.assertIs(qt_compare, result_compare.compare_results)

    def test_default_lr_single_source(self):
        from xccv.training import preflight
        from xccv.training.panels import common

        self.assertIs(common.DEFAULT_LR, preflight.DEFAULT_LR)
        self.assertIn("yolo11n", preflight.DEFAULT_LR)

    def test_project_health_issues_shared_by_bridge_and_qt(self):
        src_qt = (REPO / "xccv" / "training" / "panels" / "common.py").read_text(
            encoding="utf-8")
        src_bridge = (REPO / "xccv" / "bridge" / "handlers" / "training.py").read_text(
            encoding="utf-8")
        self.assertEqual(src_qt.count("project_health_issues("), 1)
        self.assertEqual(src_bridge.count("project_health_issues("), 1)

    def test_qt_workbench_delegates_to_pure_logic(self):
        import ast

        from xccv import workbench
        from xccv.modeltools import flow_web

        self.assertIs(workbench.build_preview, flow_web.build_preview)
        self.assertIs(workbench._to_bgr_u8, flow_web._to_bgr_u8)
        tree = ast.parse((REPO / "xccv" / "workbench.py").read_text(encoding="utf-8"))
        top_defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        for logic in ("build_preview", "_list_preview", "_first_image", "_to_bgr_u8"):
            self.assertNotIn(logic, top_defs, f"Qt 工作台不得另留纯逻辑副本：{logic}")
        src = (REPO / "xccv" / "workbench.py").read_text(encoding="utf-8")
        self.assertIn("flow_web.chain_graph(", src)
        self.assertIn("flow_web.single_op_graph(", src)
        self.assertIn("flow_web.build_preview(", src)

    def test_tr_hook_translates_notes(self):
        from xccv.modeltools import flow_web

        seen = []

        def tr(text):
            seen.append(text)
            return f"[{text}]"

        _img, note = flow_web.build_preview(None, 2, tr=tr)
        self.assertEqual(note, "[尚未运行]")
        _graph, error = flow_web.chain_graph([{"op": "不存在"}], "x.png", tr=tr)
        self.assertIn("[不是已注册算子]", error)
        # 不传钩子：原样返回中文
        self.assertEqual(flow_web.build_preview(None, 2)[1], "尚未运行")

    _NOTE_KEYS = (
        "尚未运行",
        "该节点未执行（上游失败被跳过，原因见右下角日志）",
        "运行失败（原因见右下角日志）",
        "输出+结果叠加", "个目标", "输出图像",
        "无图像可预览（结果见右下角日志）",
        "输入图（结果为数值，见右下角日志）", "输入+结果叠加",
        "图像列表", "张", "拼图预览，最多显示 16 张",
        "逐图结果", "条", "空", "无对应图像列表可预览", "逐张叠加拼图",
        "没有输入端口，无法串链", "没有", "类型输出，无法连接",
        "的输出无法连接", "端口类型不匹配",
    )

    def test_qt_workbench_notes_match_translation_table_keys(self):
        """纯逻辑层的说明文案经钩子送 Qt 替换层翻译——必须是替换表已有的键
        （Qt 翻译表冻结不新增键；英文模式下工作台说明不得回退成中文）。"""
        from xccv import i18n_en
        from xccv.i18n import set_lang, tr
        from xccv.modeltools import flow_web

        missing = [k for k in self._NOTE_KEYS if k not in i18n_en.TABLE]
        self.assertEqual(missing, [], "说明文案不在 Qt 替换表中")
        set_lang("en")
        try:
            self.assertEqual(flow_web.build_preview(None, 2, tr=tr)[1], "Not run yet")
        finally:
            set_lang("zh")

    def test_override_loader_and_pack_flow(self):
        from xccv.modeltools import flow_web

        flow = {"nodes": [{"id": 1, "type": "xccv2/image_loader",
                           "properties": {"path": "old.png"}},
                          {"id": 2, "type": "xccv2/invert", "properties": {}}],
                "links": [[1, 1, 0, 2, 0]]}
        run_flow = flow_web.override_loader(flow, "new.png")
        self.assertEqual(run_flow["nodes"][0]["properties"]["path"], "new.png")
        self.assertEqual(flow["nodes"][0]["properties"]["path"], "old.png")   # 不改原图
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_image(root / "in.png")
            flow_file = root / "流程.json"
            flow_file.write_text(json.dumps(
                flow_web.single_op_graph("invert", str(root / "in.png")),
                ensure_ascii=False), encoding="utf-8")
            out = flow_web.pack_flow(flow_file, json.loads(flow_file.read_text(encoding="utf-8")))
            self.assertTrue(out["ok"], out)
            self.assertTrue((root / "流程.xvap").is_file())
            self.assertIn("纯算子流程", out["message"])
            unpacked, unpacked_flow = flow_web.load_flow_any(root / "流程.xvap")
            self.assertTrue(unpacked.is_file())
            self.assertEqual(unpacked_flow["nodes"][1]["type"], "xccv2/invert")
        with self.assertRaises(flow_web.FlowFormatError):
            flow_web.override_loader({"nodes": []}, "x.png")

    def test_flow_run_without_loader_is_bad_args(self):
        from xccv.bridge.errors import BridgeError
        from xccv.bridge.handlers import flow as flow_cmd

        with tempfile.TemporaryDirectory() as td:
            image = Path(td) / "a.png"
            _write_image(image)
            flow_file = Path(td) / "无读图.json"
            flow_file.write_text(json.dumps({"nodes": [
                {"id": 2, "type": "xccv2/invert", "properties": {}}]}),
                encoding="utf-8")
            be = SimpleNamespace(publish=lambda *a: None)
            with self.assertRaises(BridgeError) as ctx:
                flow_cmd.flow_run(be, {"flow_path": str(flow_file),
                                       "image": str(image)})
            self.assertEqual(ctx.exception.code, "bad_args")
            self.assertIn("读入图片", str(ctx.exception))

    def test_flow_shared_imports_no_qt_at_module_level(self):
        import ast

        tree = ast.parse((REPO / "xccv" / "modeltools" / "flow_shared.py").read_text(
            encoding="utf-8"))
        for node in tree.body:
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for name in names:
                self.assertFalse(name.startswith("PyQt5"),
                                 "flow_shared 顶层不得导入 Qt（桥进程直接复用）")

    def test_consistency_self_check_uses_isolated_engine_session(self):
        from xccv.bridge.handlers import deploy as deploy_cmd

        with tempfile.TemporaryDirectory() as td:
            weights = Path(td) / "best.pt"
            image = Path(td) / "a.png"
            weights.write_bytes(b"x")
            _write_image(image)
            stopped = []

            class _FakeSession:
                task_kind = "selfcheck"

                def stop(self):
                    stopped.append(True)

            created = {}

            class _FakeRemote:
                def __init__(self, path, device="auto", session=None):
                    created["session_kind"] = getattr(session, "task_kind", None)

                def predict(self, img, conf, iou):
                    from xccv.engine.models.prediction import Prediction

                    return Prediction(labels=[0], scores=[0.9], boxes=[[1, 2, 30, 40]])

                classes = ("a",)
                task = None

            self.assertEqual(deploy_cmd._SelfCheckSession.task_kind, "selfcheck")
            with mock.patch.object(deploy_cmd, "_SelfCheckSession", _FakeSession), \
                    mock.patch("xccv.sessions.flow_infer.RemoteFlowModel", _FakeRemote):
                local = deploy_cmd._local_predict(weights, image, 0.25, 0.2)
            self.assertEqual(created, {"session_kind": "selfcheck"})
            self.assertEqual(stopped, [True], "自检结束须回收独立引擎会话")
            self.assertEqual(len(local["detections"]), 1)

    def test_local_predict_never_imports_model_chain(self):
        import ast

        tree = ast.parse((REPO / "xccv" / "bridge" / "handlers" / "deploy.py").read_text(
            encoding="utf-8"))
        for node in ast.walk(tree):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for name in names:
                self.assertFalse(
                    name in ("torch", "xccv.engine.models", "xccv.engine.tiled_infer")
                    or name.startswith(("torch.", "xccv.engine.models.")),
                    f"桥进程不得引入模型链：{name}")


def _image():
    import numpy as np

    return np.zeros((8, 8, 3), np.uint8)


def _write_image(path: Path) -> None:
    import cv2
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", np.zeros((24, 32, 3), np.uint8))
    assert ok
    buf.tofile(str(path))


if __name__ == "__main__":
    unittest.main()
