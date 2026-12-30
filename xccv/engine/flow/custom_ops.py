"""自定义算子运行时：`custom/` 前缀、复合 / 脚本两种实现。

存放：``platform_data/operators/<id>.op.json``（每个算子一个文件，utf-8）。
注册名 ``custom/<id>``（画布类型 ``xccv2/custom/<id>``，与内置算子隔离），
分类「自定义」。节点库懒加载纪律不变：只在 ops.load_all()（画布节点库 /
工作台初始化 / 流程会话）时首次读盘；之后靠「刷新」显式热重载。

op.json（schema=1）::

    {"schema": 1, "id": "my_op", "title": "我的算子", "description": "…",
     "kind": "composite" | "script",
     "inputs":  [{"name": "image", "type": "image", "required": true}],
     "outputs": [{"name": "image", "type": "image"}],
     "params":  {"k": {"label": "核数", "type": "int", "default": 5,
                       "range": [1, 31], "options": null, "tooltip": ""}},
     "composite": {"graph": {...子流程 JSON...},
                   "input_map":  {"image": [[子节点id, 输入槽], ...]},
                   "output_map": {"image": [子节点id, "输出端口名"]}},
     "script": {"code": "def run(inputs, params, ctx):\\n    ...\\n    return {...}"}}

- composite：子流程节点 properties 中的 ``"${参数名}"`` 整串替换为参数值
  （保留类型），嵌在长串里则按文本插值；子流程不得再引用 custom/ 算子
  （防递归）；输入/输出端口类型须与子流程对应端口一致。
- script：受控片段——顶层只允许 import / 函数定义 / 常量赋值；import 仅限
  numpy / cv2 / math / statistics；模块成员访问走属性链白名单守卫（模块型
  子对象默认拦截、下划线成员拦截、np.load 强制 allow_pickle=False，放行表
  见 _ALLOWED_SUBMODULES 白名单修改区）；禁用 eval / exec / open /
  __import__ / compile / globals / getattr 等；compile 预检；以受限
  builtins 执行，执行期带截止兜底（executor）。**这是防误用的受控环境，
  不是对抗恶意代码的安全沙箱**——算子/流程包来自本机用户自己（或其信任
  的来源）；导入外来流程包时界面对内嵌模型给出可信性提示。
- ``.xcvop``：zip 包，仅含 ``op.json``（导入时校验成员名与大小）。
"""

import ast
import copy
import json
import re
import types
import zipfile
from pathlib import Path
from typing import ClassVar

from .ir import PORT_TYPES, Geometry, ImageData, MeasureResult, NumberVal
from .node_base import PARAM_TYPES, ParamSpec, Port, VisionNode
from .registry import get_node_class, replace_registered

PREFIX = "custom/"
CATEGORY = "自定义"
SCHEMA_VERSION = 1
ALLOWED_IMPORTS = ("numpy", "cv2", "math", "statistics")
FORBIDDEN_NAMES = frozenset({
    "eval", "exec", "open", "__import__", "compile", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "input", "breakpoint", "help", "exit", "quit",
    "memoryview", "__builtins__", "__loader__", "__spec__"})
_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,40}$")
_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_MAX_XCVOP_BYTES = 2 * 1024 * 1024
# 静态期已知模块型属性名（保存期即提示；运行期守卫见属性链白名单修改区）
_MODULE_LIKE_ATTRS = frozenset({
    "os", "sys", "ctypes", "ctypeslib", "subprocess", "shutil", "pathlib",
    "importlib", "pickle", "tempfile", "socket", "builtins", "platform"})

_loaded_once = False


# ------------------------------------------------------------------ 存放位置
def operators_dir(root: Path | None = None) -> Path:
    """算子目录（默认 app_root/platform_data/operators；测试可传临时目录）。

    应用根经 app_bridge 注入（engine 不反向依赖应用壳层）；未注入时报错指明。
    """
    if root is not None:
        return Path(root)
    from ..app_bridge import app_root_or_none

    base = app_root_or_none()
    if base is None:
        raise RuntimeError(
            "自定义算子默认目录未注入：应用入口需经 xccv.engine.app_bridge"
            ".set_app_root_factory 注册应用根（或调用方显式传入 root）")
    return Path(base) / "platform_data" / "operators"


# ------------------------------------------------------------------ 脚本安检
def check_script(code: str) -> list:
    """脚本静态检查：返回中文问题列表（空=通过，且已 compile 预检）。"""
    try:
        tree = ast.parse(code or "", filename="<custom>")
    except SyntaxError as e:
        return [f"脚本语法错误：第 {e.lineno} 行 {e.msg}"]
    errs = []
    run_ok = False
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)):
            continue
        if isinstance(node, ast.FunctionDef):
            if node.name == "run":
                a = node.args
                n_pos = len(a.posonlyargs) + len(a.args)
                run_ok = n_pos == 3 and not a.vararg and not a.kwarg and not a.kwonlyargs
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue   # 文档字符串
        errs.append(f"第 {node.lineno} 行：顶层只允许 import / 函数定义 / 常量赋值")
    for sub in ast.walk(tree):   # 独立变量名：与上方 tree.body 循环的 stmt 类型解耦
        if isinstance(sub, ast.Import):
            for alias in sub.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    errs.append(f"第 {sub.lineno} 行：不允许 import {alias.name}"
                                f"（仅限 {', '.join(ALLOWED_IMPORTS)}）")
        elif isinstance(sub, ast.ImportFrom):
            if (sub.module or "").split(".")[0] not in ALLOWED_IMPORTS or sub.level:
                errs.append(f"第 {sub.lineno} 行：不允许 from {sub.module or '.'} import"
                            f"（仅限 {', '.join(ALLOWED_IMPORTS)}）")
            else:
                for alias in sub.names:
                    if alias.name == "*":
                        errs.append(f"第 {sub.lineno} 行：不允许 from {sub.module} import *")
                    elif alias.name.startswith("_"):
                        errs.append(f"第 {sub.lineno} 行：不允许导入下划线成员 {alias.name}")
                    elif alias.name in _MODULE_LIKE_ATTRS:
                        errs.append(f"第 {sub.lineno} 行：不允许导入模块型成员 {alias.name}")
        elif isinstance(sub, ast.Name) and sub.id in FORBIDDEN_NAMES:
            errs.append(f"第 {sub.lineno} 行：禁止使用 {sub.id}")
        elif isinstance(sub, ast.Attribute) and sub.attr.startswith("_"):
            label = "双下划线属性" if sub.attr.startswith("__") else "下划线属性"
            errs.append(f"第 {sub.lineno} 行：禁止访问{label} {sub.attr}")
        elif isinstance(sub, ast.Attribute) and sub.attr in _MODULE_LIKE_ATTRS:
            errs.append(
                f"第 {sub.lineno} 行：禁止访问模块型成员 {sub.attr}"
                "（属性链白名单仅放行数据/函数成员）")
        elif isinstance(sub, (ast.Global, ast.Nonlocal)):
            errs.append(f"第 {sub.lineno} 行：禁止 global / nonlocal")
    if not run_ok:
        errs.append("脚本须定义 def run(inputs, params, ctx)（恰好 3 个参数）")
    if not errs:
        try:
            compile(tree, "<custom>", "exec")
        except Exception as e:  # noqa: BLE001  compile 预检
            errs.append(f"脚本编译失败：{e}")
    return errs


# ------------------------------------------------------------------ 属性链白名单
# 【白名单修改区 —— 专业人员维护入口】
# 自定义算子脚本对模块的一切成员访问都经过守卫代理：
#   1) 模块型子对象默认拦截（堵 cv2.os / cv2.sys / np.ctypeslib 等
#      逃逸面），仅下表登记的子模块放行；
#   2) 下划线成员一律拦截（防 __class__ 等反射逃逸）；
#   3) np.load 的 allow_pickle 恒被剥离（pickle 反序列化逃逸面）。
# 需要新增可用成员/子模块时只改 _ALLOWED_SUBMODULES；不要改回"仅拦截
# 双下划线"的旧口径——脚本在服务进程内执行，属性链是主要逃逸面。
_ALLOWED_SUBMODULES = {
    "np": frozenset({"random", "linalg"}),
    "cv2": frozenset(),
    "math": frozenset(),
    "statistics": frozenset(),
}

# 导入名 → 守卫根名（脚本可 import numpy / np 两种写法，子模块白名单同表）
_ROOT_ALIASES = {"numpy": "np"}


class _GuardedModule:
    """模块成员守卫代理（放行范围见 _ALLOWED_SUBMODULES 白名单修改区）。

    单下划线/双下划线成员一律拦截（含内部槽 _mod/_root，防经代理取回裸模块）。
    """

    __slots__ = ("_mod", "_root")

    def __init__(self, mod, root: str):
        object.__setattr__(self, "_mod", mod)
        object.__setattr__(self, "_root", root)

    def __getattribute__(self, name):
        root = object.__getattribute__(self, "_root")
        if name.startswith("_"):
            raise AttributeError(
                f"自定义脚本禁止访问下划线成员 {root}.{name}")
        mod = object.__getattribute__(self, "_mod")
        if root == "np" and name == "load":
            return _guarded_np_load
        obj = getattr(mod, name)
        if isinstance(obj, types.ModuleType):
            if name not in _ALLOWED_SUBMODULES.get(root, frozenset()):
                allowed = sorted(_ALLOWED_SUBMODULES.get(root, ()))
                raise AttributeError(
                    f"自定义脚本不允许访问模块型成员 {root}.{name}"
                    f"（放行的子模块：{allowed or '无'}）")
            return _GuardedModule(obj, f"{root}.{name}")
        return obj


_real_np_load = None


def _guarded_np_load(*args, **kwargs):
    """np.load 守卫：allow_pickle 恒关（对象数组可执行任意代码）。"""
    global _real_np_load
    if _real_np_load is None:
        import numpy as _np

        _real_np_load = _np.load
    kwargs.pop("allow_pickle", None)
    return _real_np_load(*args, **kwargs)


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"自定义脚本不允许 import {name}")
    parts = name.split(".")
    root = _ROOT_ALIASES.get(parts[0], parts[0])
    mod = __import__(name, globals, locals, fromlist, level)
    if fromlist:
        # from numpy import xxx：一律返回守卫代理（from numpy import load
        # 会经代理取到 allow_pickle 守卫；from numpy import ctypeslib 被拦；
        # 星号导入直接拒绝——旧实现返回裸模块使守卫与静态检查同时失效）
        if any(str(item) == "*" for item in fromlist):
            raise ImportError(f"自定义脚本不允许 from {name} import *")
        for item in fromlist:
            item_s = str(item)
            if item_s.startswith("_"):
                raise ImportError(
                    f"自定义脚本不允许 from {name} import {item_s}（下划线成员）")
            obj = getattr(mod, item_s, None)
            if (isinstance(obj, types.ModuleType)
                    and item_s not in _ALLOWED_SUBMODULES.get(root, frozenset())):
                raise ImportError(
                    f"自定义脚本不允许 import {name}.{item_s}（模块型成员）")
        guard_root = root if len(parts) == 1 else root + "." + ".".join(parts[1:])
        return _GuardedModule(mod, guard_root)
    # import numpy[.xxx] [as y]：绑定名一律换成守卫代理（否则裸模块
    # 重新入局即绕过属性链白名单）
    guard_root = root if len(parts) == 1 else root + "." + ".".join(parts[1:])
    return _GuardedModule(mod, guard_root)


import builtins as _builtins_mod  # 显式 import（__builtins__ 在

# 不同执行上下文里可能是 dict 也可能是模块，行为不可靠）

_SAFE_BUILTINS = {n: getattr(_builtins_mod, n)
                  for n in ("abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter",
                            "float", "int", "isinstance", "len", "list", "map", "max", "min",
                            "pow", "range", "reversed", "round", "set", "sorted", "str", "sum",
                            "tuple", "zip", "Exception", "ValueError", "TypeError", "KeyError",
                            "IndexError", "ZeroDivisionError", "RuntimeError", "NotImplementedError")}
_SAFE_BUILTINS["__import__"] = _safe_import


def _compile_script(op_id: str, code: str):
    errs = check_script(code)
    if errs:
        raise ValueError("；".join(errs))
    import math

    import cv2
    import numpy as np

    glb = {"__builtins__": dict(_SAFE_BUILTINS), "__name__": f"custom_{op_id}",
           "np": _GuardedModule(np, "np"), "cv2": _GuardedModule(cv2, "cv2"),
           "math": _GuardedModule(math, "math"), "ImageData": ImageData,
           "Geometry": Geometry, "MeasureResult": MeasureResult, "NumberVal": NumberVal}
    exec(compile(code, f"<custom/{op_id}>", "exec"), glb)
    user_run = glb["run"]

    def run(*args, **kwargs):
        try:
            return user_run(*args, **kwargs)
        except SystemExit as e:
            # SystemExit 继承 BaseException，节点隔离层的 except Exception
            # 接不住——把"退出进程"降级为本节点失败（旧缺陷：可穿透节点
            # 隔离直达服务进程退出）
            raise RuntimeError(
                f"自定义算子试图退出进程（SystemExit: {e.code}），已拦截"
                "并按节点失败处理") from None

    run.__wrapped__ = user_run  # type: ignore[attr-defined]  # 脚本函数本体（受限 globals 所在层，供安检内省）
    return run


# ------------------------------------------------------------------ 定义校验
def _param_spec(key: str, d: dict) -> ParamSpec:
    rng = d.get("range")
    return ParamSpec(key, str(d.get("label") or key), str(d.get("type")), d.get("default"),
                     range=tuple(rng) if rng else None,
                     options=list(d["options"]) if d.get("options") else None,
                     tooltip=str(d.get("tooltip") or ""), folder=bool(d.get("folder")))


def _ports(items, kind: str, errs: list) -> list:
    out: list = []
    seen: set = set()
    if not isinstance(items, list):
        errs.append(f"{kind}应为列表")
        return out
    for i, p in enumerate(items):
        name = str((p or {}).get("name") or "")
        typ = str((p or {}).get("type") or "")
        if typ == "image_list":
            typ = "image"   # image_list 端口类型取消，旧定义平移
        if not _NAME_RE.match(name):
            errs.append(f"{kind}第 {i + 1} 个端口名「{name}」非法（字母/数字/下划线）")
            continue
        if name in seen:
            errs.append(f"{kind}端口名重复：{name}")
        if typ not in PORT_TYPES:
            errs.append(f"{kind}端口 {name} 类型「{typ}」非法（可选：{', '.join(PORT_TYPES)}）")
            continue
        seen.add(name)
        out.append(Port(name, typ, bool(p.get("required", True))))
    return out


def _subst(value, params: dict):
    """属性值里的 ${参数} 替换：整串占位保留类型，嵌入则文本插值。"""
    if isinstance(value, str):
        m = _PLACEHOLDER.fullmatch(value.strip())
        if m:
            return params[m.group(1)]
        return _PLACEHOLDER.sub(lambda mm: str(params[mm.group(1)]), value)
    if isinstance(value, list):
        return [_subst(v, params) for v in value]
    if isinstance(value, dict):
        return {k: _subst(v, params) for k, v in value.items()}
    return value


def _placeholders(obj) -> set:
    found = set()
    if isinstance(obj, str):
        found.update(_PLACEHOLDER.findall(obj))
    elif isinstance(obj, list):
        for v in obj:
            found |= _placeholders(v)
    elif isinstance(obj, dict):
        for v in obj.values():
            found |= _placeholders(v)
    return found


def _norm_type(t: str) -> str:
    return t.removeprefix("xccv2/")


def validate_op_def(d) -> list:
    """校验 op.json 定义：返回中文问题列表（空=合法）。"""
    errs: list = []
    if not isinstance(d, dict):
        return ["算子定义应为 JSON 对象"]
    if d.get("schema") != SCHEMA_VERSION:
        errs.append(f"schema 应为 {SCHEMA_VERSION}")
    op_id = str(d.get("id") or "")
    if not _ID_RE.match(op_id):
        errs.append("id 须以小写字母开头，仅含小写字母/数字/下划线（2~41 位）")
    if not str(d.get("title") or "").strip():
        errs.append("缺少显示名 title")
    kind = d.get("kind")
    if kind not in ("composite", "script"):
        errs.append("kind 须为 composite（复合）或 script（脚本）")
    inputs = _ports(d.get("inputs", []), "输入", errs)
    outputs = _ports(d.get("outputs", []), "输出", errs)
    if not outputs:
        errs.append("至少需要一个输出端口")
    params: dict = {}
    raw_params = d.get("params") or {}
    if not isinstance(raw_params, dict):
        errs.append("params 应为对象")
        raw_params = {}
    for key, pd in raw_params.items():
        if not _NAME_RE.match(str(key)):
            errs.append(f"参数名「{key}」非法")
            continue
        try:
            spec = _param_spec(key, pd or {})
        except Exception as e:  # noqa: BLE001
            errs.append(f"参数 {key}：{e}（类型可选 {', '.join(PARAM_TYPES)}）")
            continue
        e2 = spec.validate(spec.default)
        if e2:
            errs.append(f"参数 {key} 默认值非法：{e2}")
        params[key] = spec
    if kind == "script":
        code = str((d.get("script") or {}).get("code") or "")
        errs += check_script(code)
    elif kind == "composite":
        errs += _validate_composite(d.get("composite") or {}, inputs, outputs, params)
    return errs


def _validate_composite(comp: dict, inputs, outputs, params) -> list:
    from .executor import Executor, FlowError

    errs = []
    graph = comp.get("graph")
    if not isinstance(graph, dict) or not graph.get("nodes"):
        return ["复合算子缺少子流程 graph（含 nodes）"]
    nodes = {int(n["id"]): n for n in graph["nodes"]}
    for n in graph["nodes"]:
        if _norm_type(str(n.get("type", ""))).startswith(PREFIX):
            errs.append(f"子流程节点 {n['id']} 引用了自定义算子（不允许嵌套）")
    unknown = _placeholders([n.get("properties") or {} for n in graph["nodes"]]) - set(params)
    if unknown:
        errs.append(f"子流程引用了未定义参数：{', '.join(sorted(unknown))}")
    norm = _normalize_graph(graph)
    try:
        Executor(norm).validate()
    except FlowError as e:
        errs.append(f"子流程结构错误：{e}")
        return errs
    imap = comp.get("input_map") or {}
    for p in inputs:
        targets = imap.get(p.name)
        if not targets:
            errs.append(f"输入 {p.name} 未映射到子流程（input_map）")
            continue
        for t in targets:
            nid, slot = int(t[0]), int(t[1])
            cls = get_node_class(_norm_type(str(nodes.get(nid, {}).get("type", ""))))
            if cls is None or not 0 <= slot < len(cls.INPUTS):
                errs.append(f"输入 {p.name} 映射的子节点 {nid} 槽 {slot} 不存在")
            elif cls.INPUTS[slot].type != p.type:
                errs.append(f"输入 {p.name}（{p.type}）与子节点 {nid} 的"
                            f"「{cls.INPUTS[slot].name}」（{cls.INPUTS[slot].type}）类型不一致")
    omap = comp.get("output_map") or {}
    for p in outputs:
        t = omap.get(p.name)
        if not t:
            errs.append(f"输出 {p.name} 未映射（output_map）")
            continue
        nid, port = int(t[0]), str(t[1])
        cls = get_node_class(_norm_type(str(nodes.get(nid, {}).get("type", ""))))
        out_port = next((o for o in (cls.OUTPUTS if cls else ()) if o.name == port), None)
        if out_port is None:
            errs.append(f"输出 {p.name} 映射的子节点 {nid} 无输出端口「{port}」")
        elif out_port.type != p.type:
            errs.append(f"输出 {p.name}（{p.type}）与子节点 {nid}「{port}」（{out_port.type}）类型不一致")
    return errs


def _normalize_graph(graph: dict) -> dict:
    g = copy.deepcopy(graph)
    for n in g.get("nodes", []):
        n["type"] = _norm_type(str(n.get("type", "")))
    return g


# ------------------------------------------------------------------ 节点类
class _CustomNodeBase(VisionNode):
    _DEF: ClassVar[dict] = {}

    def run(self, inputs, params, ctx):
        raise NotImplementedError


class _CompositeNode(_CustomNodeBase):
    def run(self, inputs, params, ctx):
        from .executor import Executor

        comp = self._DEF["composite"]
        graph = _normalize_graph(comp["graph"])
        for n in graph["nodes"]:
            n["properties"] = _subst(n.get("properties") or {}, params)
        external = {}
        for name, targets in (comp.get("input_map") or {}).items():
            if name in inputs:
                for t in targets:
                    external[(int(t[0]), int(t[1]))] = inputs[name]
        sub = ctx.child()
        res = Executor(graph, sub, external=external).run()
        failed = [f"子节点 {nid}（{r.name}）：{r.error}" for nid, r in res.items()
                  if not r.ok and not r.skipped]
        if failed:
            raise RuntimeError(f"{self.TITLE} 子流程执行失败——" + "；".join(failed[:3]))
        out = {}
        for name, (nid, port) in (comp.get("output_map") or {}).items():
            r = res.get(int(nid))
            if r is None or not r.ok:
                raise RuntimeError(f"{self.TITLE}：输出 {name} 的子节点 {nid} 未产出结果")
            out[name] = r.outputs.get(str(port))
        return out


class _ScriptNode(_CustomNodeBase):
    _FN = None

    def run(self, inputs, params, ctx):
        cls = type(self)
        if cls._FN is None:
            cls._FN = _compile_script(self._DEF["id"], self._DEF["script"]["code"])
        out = cls._FN(dict(inputs), dict(params), ctx)
        if not isinstance(out, dict):
            raise TypeError(f"{self.TITLE}：run() 应返回 dict（输出端口名→数据）")
        return out


def build_node_class(d: dict) -> type:
    """op.json 定义 → 节点类（须先通过 validate_op_def）。"""
    errs: list = []
    inputs = tuple(_ports(d.get("inputs", []), "输入", errs))
    outputs = tuple(_ports(d.get("outputs", []), "输出", errs))
    params = {k: _param_spec(k, v or {}) for k, v in (d.get("params") or {}).items()}
    base = _CompositeNode if d["kind"] == "composite" else _ScriptNode
    attrs = {"NAME": PREFIX + d["id"], "TITLE": str(d["title"]), "CATEGORY": CATEGORY,
             "__doc__": str(d.get("description") or d["title"]),
             "INPUTS": inputs, "OUTPUTS": outputs, "PARAMS": params, "_DEF": copy.deepcopy(d)}
    return type(f"Custom_{d['id']}", (base,), attrs)


# ------------------------------------------------------------------ 加载 / 存取
def load_custom_ops(root: Path | None = None) -> tuple:
    """（热）重载：校验并构建全部自定义节点后原子替换注册表（不出现空窗）。"""
    global _loaded_once
    folder = operators_dir(root)
    loaded: list = []
    errors: list = []
    classes: list = []
    seen: set = set()
    if folder.is_dir():
        for f in sorted(folder.glob("*.op.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception as e:  # noqa: BLE001
                errors.append(f"{f.name}：JSON 解析失败（{e}）")
                continue
            try:
                errs = validate_op_def(d)
                if errs:
                    errors.append(f"{f.name}：" + "；".join(errs))
                    continue
                op_id = str(d["id"])
                if op_id in seen:
                    errors.append(f"{f.name}：算子 id {op_id} 重复")
                    continue
                seen.add(op_id)
                classes.append(build_node_class(d))
            except Exception as e:  # noqa: BLE001 — 单个坏算子隔离登记，不中断整批（旧缺陷：拖垮全部加载）
                errors.append(f"{f.name}：加载失败（{type(e).__name__}: {e}）")
                continue
            loaded.append(PREFIX + d["id"])
    replace_registered(PREFIX, classes)
    _loaded_once = True
    return loaded, errors


def ensure_loaded(root: Path | None = None) -> None:
    """首次需要节点库时读盘一次（懒加载；之后靠显式 reload）。"""
    if not _loaded_once:
        load_custom_ops(root)


def save_op(d: dict, root: Path | None = None, overwrite: bool = True) -> Path:
    """校验并保存 op.json，随即热重载（保存即可试跑）。"""
    errs = validate_op_def(d)
    if errs:
        raise ValueError("；".join(errs))
    folder = operators_dir(root)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{d['id']}.op.json"
    if path.exists() and not overwrite:
        raise FileExistsError(f"算子 {d['id']} 已存在")
    from ..io_utils import _atomic_write_text

    _atomic_write_text(path, json.dumps(d, ensure_ascii=False, indent=1))
    load_custom_ops(root)
    return path


def _op_path(op_id: str, root: Path | None = None) -> Path:
    """算子文件路径：id 必须通过白名单校验，防路径穿越。"""
    ident = str(op_id or "")
    if not _ID_RE.match(ident):
        raise ValueError("算子 id 须以小写字母开头，仅含小写字母/数字/下划线（2~41 位）")
    return operators_dir(root) / f"{ident}.op.json"


def read_op(op_id: str, root: Path | None = None) -> dict:
    return json.loads(_op_path(op_id, root).read_text(encoding="utf-8"))


def list_custom_ops(root: Path | None = None) -> list:
    folder = operators_dir(root)
    return sorted(f.name[:-len(".op.json")] for f in folder.glob("*.op.json")) \
        if folder.is_dir() else []


def delete_op(op_id: str, root: Path | None = None) -> bool:
    path = _op_path(op_id, root)
    if not path.exists():
        return False
    path.unlink()
    load_custom_ops(root)
    return True


def export_xcvop(op_id: str, dest, root: Path | None = None) -> Path:
    """导出 .xcvop（zip，仅含 op.json）。"""
    d = read_op(op_id, root)
    dest = Path(dest)
    if dest.suffix.lower() != ".xcvop":
        dest = dest.with_suffix(".xcvop")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("op.json", json.dumps(d, ensure_ascii=False, indent=1))
    return dest


def import_xcvop(path, root: Path | None = None, overwrite: bool = False) -> str:
    """导入 .xcvop：仅接受根目录 op.json 单成员、≤2MB；校验通过即保存并热重载。"""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if names != ["op.json"]:
            raise ValueError(f".xcvop 内容非法：应只含 op.json（实际 {names[:5]}）")
        info = z.getinfo("op.json")
        if info.file_size > _MAX_XCVOP_BYTES:
            raise ValueError(".xcvop 内 op.json 过大（>2MB）")
        d = json.loads(z.read("op.json").decode("utf-8"))
    save_op(d, root, overwrite=overwrite)
    return d["id"]


def new_op_template(kind: str = "script") -> dict:
    """编辑器"新建"用的起始定义（可直接保存试跑）。"""
    base = {"schema": SCHEMA_VERSION, "id": "my_op", "title": "我的算子",
            "description": "自定义算子：请在此描述功能", "kind": kind,
            "inputs": [{"name": "image", "type": "image", "required": True}],
            "outputs": [{"name": "image", "type": "image"}],
            "params": {"k": {"label": "核数", "type": "int", "default": 5, "range": [1, 31]}}}
    if kind == "script":
        base["script"] = {"code": (
            "def run(inputs, params, ctx):\n"
            "    img = inputs[\"image\"]\n"
            "    k = int(params[\"k\"]) | 1\n"
            "    out = cv2.GaussianBlur(img.mat, (k, k), 0)\n"
            "    return {\"image\": ImageData(mat=out, meta=dict(img.meta))}\n")}
    else:
        base["composite"] = {
            "graph": {"nodes": [{"id": 1, "type": "xccv2/gaussian_blur",
                                 "properties": {"ksize": "${k}", "sigma": 0.0}}],
                      "links": []},
            "input_map": {"image": [[1, 0]]},
            "output_map": {"image": [1, "image"]}}
    return base

