"""桥命令目录：页面可调用的全部命令的单一登记处。

每个命令一处登记（名称、必填/可选参数键、是否须界面线程、说明），
处理函数签名为 handler(backend, args) -> 结果字典（须可 JSON 序列化）。
目录快照供前后端契约对账：命令集合与参数键以本目录为准。
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CommandSpec:
    name: str
    required: tuple
    optional: tuple
    gui: bool          # True：须在宿主界面线程执行（文件对话框/系统打开）
    desc: str


_REGISTRY: dict = {}
_HANDLERS: dict = {}


def command(name: str, *, required=(), optional=(), gui: bool = False,
            desc: str = ""):
    """登记桥命令处理器。

    gui=True 的命令由宿主注入界面钩子实现；无界面宿主（开发态桥服务）
    调用时回 unsupported。
    """
    def deco(fn):
        if name in _REGISTRY:
            raise ValueError(f"桥命令重复登记：{name}")
        _REGISTRY[name] = CommandSpec(
            name, tuple(required), tuple(optional), bool(gui), desc)
        _HANDLERS[name] = fn
        return fn
    return deco


def get(name: str) -> CommandSpec | None:
    return _REGISTRY.get(name)


def handler(name: str):
    return _HANDLERS.get(name)


def all_specs() -> list:
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]


def snapshot() -> list:
    """契约快照（按名称排序的字典列表），与 webapp 侧快照文件对账。"""
    return [asdict(spec) for spec in all_specs()]
