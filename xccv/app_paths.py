r"""安装根定位：日志/权重/项目数据等运行期根目录的统一解析。

三种形态：
- 开发态（源码工作区）：根 = xccv 包的上级目录（仓库根）；
- 便携/桌面发布态（冻结态 / 传统安装布局 python 环境位于 <安装根>\app）：
  根 = 安装根（exe 所在目录或 <安装根>），维持既有行为；
- pip 安装态（xccv 位于普通 venv 的 site-packages）：数据根 =
  `XCCV_HOME` → Windows `%APPDATA%/XCcv` / Linux `$XDG_DATA_HOME/xccv`
  （缺省 `~/.local/share/xccv`）；运行数据（platform_data/weights/日志）都落
  在数据根，绝不写入 venv/site-packages。包内只读资源直接用 `__file__` 定位。
"""

import logging
import os
import sys
from pathlib import Path

log = logging.getLogger(__name__)


def _module_path() -> Path:
    return Path(__file__).resolve()


def is_installed() -> bool:
    """xccv 是否以安装形态位于 site-packages（pip 安装 / 编译产物分发）。"""
    if getattr(sys, "frozen", False):
        return False
    return "site-packages" in _module_path().parts


def _is_legacy_app_layout() -> bool:
    """旧安装布局：python 环境固定在 <安装根>\\app（数据根 = 安装根）。"""
    if not is_installed():
        return False
    try:
        # 显式切分正反斜杠：POSIX 上 Windows 风格路径不按 \ 分段
        prefix = str(Path(sys.prefix)).replace("\\", "/")
        return prefix.rsplit("/", 1)[-1].lower() == "app"
    except OSError:
        return False


def is_pip_install() -> bool:
    """pip 安装态（普通 venv 的 site-packages，不走旧 <安装根>\\app 布局）。"""
    return is_installed() and not _is_legacy_app_layout()


def data_root() -> Path:
    """pip 安装态运行数据根（XCCV_HOME 优先；平台用户数据目录）。"""
    env = os.environ.get("XCCV_HOME", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    if os.name == "nt":
        base = os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming")
        return Path(base) / "XCcv"
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "xccv"


def app_root() -> Path:
    """运行期根目录（platform_data/、weights/、docs/ 的落点）。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    here = _module_path()
    if "site-packages" in here.parts:
        if _is_legacy_app_layout():
            # 传统安装布局：python 环境在 <安装根>\app，运行根 = 安装根
            # （显式归一反斜杠：POSIX 上 Windows 风格路径不按 \ 分段，
            #   且不得 resolve——相对形态会被 cwd 污染）
            prefix = str(Path(sys.prefix)).replace("\\", "/")
            return Path(prefix).parent
        # pip 安装态：数据落用户数据根，不写 venv/site-packages
        return data_root()
    return here.parents[1]  # 开发态：xccv 包上级 = 仓库根


def _wire_engine_paths() -> None:
    """引擎层应用根接线（依赖倒置）：engine 不反向依赖本模块，能力单向注入。"""
    try:
        from .engine import app_bridge

        app_bridge.set_app_root_factory(app_root)

        def _weights_dir():
            # 安装态/冻结态：运行根 weights/（打包脚本负责复制）；pip 安装态
            # 同样落数据根；开发态返回 None，引擎回退引擎包内 weights/。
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
    """任务子进程解释器路径（单虚拟环境：与桥宿主共用同一 venv）。

    读取运行根 ``python_path.txt``（install.bat 写入的解释器路径），
    文件缺失或路径不可用时回退 ``sys.executable``。

    jobs 域所有子进程（训练/剪枝/导出/批量任务）统一经本函数取解释器。
    """
    root = app_root()
    try:
        line = (root / "python_path.txt").read_text(
            encoding="utf-8-sig").strip().splitlines()
        value = line[0].strip() if line else ""
        if value and Path(value).is_file():
            return value
    except Exception:  # noqa: BLE001  读不到即回退当前解释器
        log.debug("解释器候选 python_path.txt 不可读")
    return sys.executable
