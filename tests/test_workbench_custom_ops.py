"""自定义算子桥命令 + 流程可视化全节点收集口径回归。"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from xccv.bridge.handlers import flow as flow_cmd
from xccv.engine.flow import custom_ops
from xccv.modeltools import flow_web


class _FakeResult:
    def __init__(self, outputs, ok=True):
        self.outputs = outputs
        self.ok = ok
        self.skipped = False


class FlowVisualTest(unittest.TestCase):
    def test_flow_preview_collects_midstream_detections(self):
        """末节点只有 saved 布尔，检出框在中游：可视化仍须叠加。"""
        import numpy as np

        from xccv.engine.flow.ir import ImageData

        base = np.zeros((8, 10, 3), dtype=np.uint8)
        mid = SimpleNamespace(boxes=[SimpleNamespace(x1=1, y1=1, x2=4, y2=4, label='a', score=0.9)],
                              kind='det')
        results = {
            1: _FakeResult({'image': ImageData(mat=base.copy())}),
            2: _FakeResult({'result': mid}),
            3: _FakeResult({'saved': True}),
        }
        executor = SimpleNamespace(results=results)
        with mock.patch.object(flow_web, '_to_bgr_u8', side_effect=lambda m: np.asarray(m)):
            img, note = flow_web.build_flow_preview(executor)
        self.assertIsNotNone(img)
        self.assertIn('结果叠加', note)
        self.assertIn('1 个目标', note)

    def test_flow_preview_no_valid_nodes(self):
        img, note = flow_web.build_flow_preview(SimpleNamespace(results={}))
        self.assertIsNone(img)
        self.assertIn('无图像', note)


class CustomOpsBridgeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.patchers = [
            mock.patch.object(custom_ops, 'operators_dir', return_value=self.root),
            mock.patch.object(custom_ops, 'app_root_or_none', create=True, return_value=self.root),
        ]
        for p in self.patchers:
            p.start()
        self.addCleanup(self._stop_patches)

    def _stop_patches(self):
        for p in reversed(self.patchers):
            p.stop()
        self._tmp.cleanup()

    def test_template_save_load_list_import_reload(self):
        be = SimpleNamespace()
        template = flow_cmd.flow_custom_template(be, {'kind': 'script'})['definition']
        template['id'] = 'demo_op'
        template['title'] = '自定义算子示例'
        self.assertEqual(flow_cmd.flow_custom_save(be, {'definition': template})['id'], 'demo_op')
        self.assertIn('demo_op', flow_cmd.flow_custom_list(be, {})['ops'])
        loaded = flow_cmd.flow_custom_load(be, {'op_id': 'demo_op'})['definition']
        self.assertEqual(loaded['title'], '自定义算子示例')
        self.assertGreaterEqual(flow_cmd.flow_custom_reload(be, {})['count'], 1)

        pkg = self.root / 'demo_op.xcvop'
        import zipfile
        with zipfile.ZipFile(pkg, 'w') as z:
            z.writestr('op.json', json.dumps(loaded, ensure_ascii=False))
        self.assertEqual(flow_cmd.flow_custom_import(be, {'path': str(pkg)})['id'], 'demo_op')

    def test_custom_commands_registered(self):
        from xccv.bridge.catalog import all_specs

        names = {spec.name for spec in all_specs()}
        for name in ('flow.custom_list', 'flow.custom_template', 'flow.custom_load',
                     'flow.custom_save', 'flow.custom_import', 'flow.custom_reload'):
            self.assertIn(name, names)


class CustomOpsScriptGuardTest(unittest.TestCase):
    """脚本安检与守卫代理回归：属性链逃逸面在保存期/执行期双层拦截。"""

    def test_static_rejects_module_like_attrs(self):
        bad = [
            ("import cv2\n"
             "def run(inputs, params, ctx):\n"
             "    return cv2.os.system('calc')\n"),
            ("import numpy as np\n"
             "def run(inputs, params, ctx):\n"
             "    return np.ctypeslib.load_library('x', '.')\n"),
        ]
        for code in bad:
            errs = custom_ops.check_script(code)
            self.assertTrue(errs, f"应拦截模块型属性链: {code!r}")

    def test_runtime_guard_blocks_module_members(self):
        import numpy as np

        g = custom_ops._GuardedModule(np, "np")
        with self.assertRaises(AttributeError):
            _ = g.ctypeslib
        with self.assertRaises(AttributeError):
            _ = g._real   # 下划线成员一律拦截
        sub = g.random          # 白名单子模块放行
        self.assertTrue(hasattr(sub, "randint"))

    def test_np_load_strips_allow_pickle(self):
        """allow_pickle 恒被剥离：对象数组不可经自定义脚本反序列化。"""
        import io as _io

        import numpy as np

        buf = _io.BytesIO()
        np.save(buf, np.array({"a": 1}, dtype=object), allow_pickle=True)
        buf.seek(0)
        with self.assertRaises(ValueError):
            custom_ops._guarded_np_load(buf, allow_pickle=True)

    def test_systemexit_contained_to_node_failure(self):
        """SystemExit（BaseException）不得穿透节点隔离直达进程退出。

        受限 builtins 无 SystemExit（直接 raise 不可达），经对象属性触发
        （ctx 携带的异常对象）同样要被算子包装层降级为节点失败。
        """
        code = (
            "def run(inputs, params, ctx):\n"
            "    raise ctx.exc\n"
        )
        fn = custom_ops._compile_script("t_exit_guard", code)
        with self.assertRaises(RuntimeError) as cm:
            fn({}, {}, SimpleNamespace(exc=SystemExit(2)))
        self.assertIn("SystemExit", str(cm.exception))

    def test_from_import_star_and_member_bypass_blocked(self):
        """from numpy import * / load / ctypeslib 与内部槽不得绕过守卫。"""
        import types

        import numpy as np

        for code in (
            "from numpy import *\ndef run(inputs, params, ctx):\n    return {}\n",
            ("from numpy import ctypeslib\ndef run(inputs, params, ctx):\n"
             "    return {}\n"),
        ):
            self.assertTrue(custom_ops.check_script(code), code)
        with self.assertRaises(ImportError):
            custom_ops._safe_import("numpy", {}, {}, ("*",), 0)
        g = custom_ops._safe_import("numpy", {}, {}, ("load",), 0)
        self.assertNotIsInstance(g, types.ModuleType)
        self.assertIs(g.load, custom_ops._guarded_np_load)
        with self.assertRaises(AttributeError):
            _ = g.ctypeslib
        gm = custom_ops._GuardedModule(np, "np")
        with self.assertRaises(AttributeError):
            _ = gm._mod
        # from numpy import random 返回受守卫的子模块代理
        rnd = custom_ops._safe_import("numpy", {}, {}, ("random",), 0)
        self.assertTrue(hasattr(rnd.random, "randint"))


if __name__ == '__main__':
    unittest.main()
