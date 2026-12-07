"""应用层路径注入桥：引擎层的唯一“应用根”来源（依赖倒置）。

引擎包（xccv/engine 及未来的 xccv/jobs）不反向依赖应用壳层
（xccv/app_paths 属壳层路径工具）。应用入口（app_paths 被导入时自动接线）
调用 set_app_root_factory(app_root) 完成单向注入；引擎内部一律经
app_root_or_none() 读取，未注入时按“无应用目录”降级：

- flow.custom_ops.operators_dir：抛 RuntimeError（信息指明注入缺失）；
- models.rcnn 权重兜底：返回空串（沿用原异常分支语义）；
- flow.ops.ai_bridge 模型加载：flow_infer_factory_or_none() 非 None 时
  走引擎子进程远程模型（壳层去 torch），None 时进程内 load_model。

本模块零第三方依赖（不 import torch / Qt），engine 纯净性门禁覆盖。
"""

_app_root_factory = None
_weights_dir_factory = None
_flow_infer_factory = None


def set_app_root_factory(factory) -> None:
    """注册应用根目录工厂（无参调用返回 Path）；仅应用入口调用一次。"""
    global _app_root_factory
    _app_root_factory = factory


def app_root_or_none():
    """返回注入的应用根目录（Path）；未注入或工厂异常时返回 None。"""
    if _app_root_factory is None:
        return None
    try:
        return _app_root_factory()
    except Exception:  # noqa: BLE001
        return None


def set_weights_dir_factory(factory) -> None:
    """注册随包权重目录工厂（安装态返回 app_root/weights；开发态返回 None）。

    应用层负责安装态语义判断；engine 的 offline 模块经
    weights_dir_or_none() 读取，None 时回退引擎包内 weights/。
    """
    global _weights_dir_factory
    _weights_dir_factory = factory


def weights_dir_or_none():
    """返回注入的权重目录（Path）；未注入或工厂异常时返回 None。"""
    if _weights_dir_factory is None:
        return None
    try:
        return _weights_dir_factory()
    except Exception:  # noqa: BLE001
        return None


def set_flow_infer_factory(factory) -> None:
    """注册流程 AI 算子的远程模型工厂 factory(path, device) -> model | None。

    应用层决定路由策略（壳层无 torch 时返回远程模型包装，引擎进程内
    返回 None 走进程内加载）；返回 None 表示调用方回退进程内链路。
    """
    global _flow_infer_factory
    _flow_infer_factory = factory


def flow_infer_factory_or_none():
    """返回注入的远程模型工厂；未注入或工厂异常时返回 None。"""
    if _flow_infer_factory is None:
        return None
    try:
        return _flow_infer_factory
    except Exception:  # noqa: BLE001
        return None