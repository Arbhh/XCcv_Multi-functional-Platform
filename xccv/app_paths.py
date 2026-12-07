r"""安装根定位：日志/权重/项目数据等运行期根目录的统一解析。

三种形态：
- 安装态（Cython 编译为 .pyd 随完整解释器分发，xccv 位于 site-packages）：
  根 = 安装根（python 环境 <安装根>\app 的上一级），即安装器铺出的目录
  本身（weights/、docs/、platform_data/ 都在安装根下——安装布局；
  python 环境与 TRT 运行库 bin\ 留在 <安装根>\app\ 内部）；
- 冻结态（Nuitka/PyInstaller 兼容）：根 = exe 所在目录；
- 开发态（源码工作区）：根 = xccv 包的上级目录（仓库根）。
"""

import logging
import os
import sys
from pathlib import Path

log = logging.getLogger(__name__)


def is_installed() -> bool:
    """xccv 是否以安装形态位于 site-packages（编译产物随解释器环境分发）。"""
    if getattr(sys, "frozen", False):
        return False
    return "site-packages" in Path(__file__).resolve().parts


def app_root() -> Path:
    """运行期根目录（platform_data/、weights/、docs/ 的落点）。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    here = Path(__file__).resolve()
    if "site-packages" in here.parts:
        # 安装态：python 环境固定在 <安装根>\app（安装布局），
        # 运行期根 = 安装根。异常形态（环境不在 app\ 下）退回环境目录，
        # 保证 weights/platform_data 永远落在可解析的位置。
        env = Path(sys.prefix).resolve()
        return env.parent if env.name.lower() == "app" else env
    return here.parents[1]  # 开发态：xccv 包上级 = 仓库根


def _wire_engine_paths() -> None:
    """引擎层应用根接线（依赖倒置）：engine 不反向依赖本模块，能力单向注入。"""
    try:
        from .engine import app_bridge

        app_bridge.set_app_root_factory(app_root)

        def _weights_dir():
            # 安装态/冻结态：运行根 weights/（打包脚本负责复制）；
            # 开发态返回 None，引擎回退引擎包内 weights/。
            if is_installed() or getattr(sys, "frozen", False):
                return app_root() / "weights"
            return None

        app_bridge.set_weights_dir_factory(_weights_dir)

        def _flow_infer_factory(path, device):
            # 流程 AI 算子的模型路由：torch 可导入（引擎进程/自带 torch 的
            # 冻结态）返回 None 走进程内加载；无 torch 的壳层返回远程模型
            # （引擎子进程承载加载与推理，shell 去 torch 的迁出通道）。
            import importlib.util

            if importlib.util.find_spec("torch") is not None:
                return None
            from .sessions.flow_infer import RemoteFlowModel

            return RemoteFlowModel(path, device)

        app_bridge.set_flow_infer_factory(_flow_infer_factory)
    except Exception:  # noqa: BLE001
        log.debug("引擎路径注入跳过（引擎包不可用，应用层自有兜底）")


_wire_engine_paths()


def engine_python() -> str:
    """引擎（ML）venv 解释器路径：任务子进程的执行环境（双 venv）。

    候选优先级：
    1. ``XCCV_ENGINE_PY`` 环境变量（一行 python.exe 完整路径）；
    2. 仓库根 ``python_engine_path.txt``（setup_env 引擎环境安装时写入）；
    3. ``python_path.txt``（单环境兼容——venv 同时含 UI 与引擎依赖）；
    4. ``sys.executable``（开发态兜底）。

    jobs 域所有子进程（训练/剪枝/导出/批量任务）统一经本函数取解释器，
    双 venv 拆分后即天然运行在引擎环境（UI 壳层无需装 torch 全家）。
    """
    env = os.environ.get("XCCV_ENGINE_PY", "")
    if env and Path(env).is_file():
        return env
    root = app_root()
    for name in ("python_engine_path.txt", "python_path.txt"):
        try:
            line = (root / name).read_text(
                encoding="utf-8-sig").strip().splitlines()
            value = line[0].strip() if line else ""
            if value and Path(value).is_file():
                return value
        except Exception:  # noqa: BLE001  读不到即换下一候选
            log.debug("引擎解释器候选 %s 不可读", name)
    return sys.executable



