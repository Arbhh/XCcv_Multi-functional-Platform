"""平台独立进程启动器。

打包后每个平台是独立 exe（与主界面同在安装根），主界面点击卡片时优先
以子进程拉起同目录 exe；exe 缺失时回退解释器直接调用平台 main()（安装
态模块已编译为 .pyd，不能用 `python -m`，必须走 importlib）。开发态
（源码 .py）用 pythonw -m。任何平台出错都不会影响主界面与其他平台。
单实例由平台侧 single_instance 守卫负责。
"""

import subprocess
import sys
from pathlib import Path

from .app_paths import app_root, is_installed

# 平台 key -> (独立 exe 名, 模块名)
PLATFORMS = {
    # 标注平台入口 = Web 承载窗口（QtWebEngine 内嵌 Web 版；单开平台窗口）
    "annotation": ("XCcv标注平台.exe", "xccv.annotation.annotator_web_window"),
    # 标注平台 Qt 版降级冻结：仅作回退入口保留，不对外暴露
    "annotation_qt": ("XCcv标注平台Qt.exe", "xccv.annotation.annotator_window"),
    # 训练平台入口 = Web 承载窗口（QtWebEngine 内嵌 Web 版）
    "training": ("XCcv训练平台.exe", "xccv.training.training_web_window"),
    # 训练平台 Qt 版降级冻结：仅作回退入口保留，不对外暴露（卡片/脚本均不走此键）
    "training_qt": ("XCcv训练平台Qt.exe", "xccv.training.training_window"),
    # 测试平台入口 = Web 承载窗口（QtWebEngine 内嵌 Web 版）
    "testing": ("XCcv测试平台.exe", "xccv.testing.testing_web_window"),
    # 测试平台 Qt 版降级冻结：仅作回退入口保留，不对外暴露（卡片/脚本均不走此键）
    "testing_qt": ("XCcv测试平台Qt.exe", "xccv.testing.testing_window"),
    # 模型工具入口 = Web 承载窗口（Qt 版降级冻结，仅回退用）
    "tools": ("XCcv模型工具.exe", "xccv.modeltools.modeltools_web_window"),
    "tools_qt": ("XCcv模型工具Qt.exe", "xccv.modeltools.modeltools_window"),
    # 部署族入口 = Web 主界面（部署平台页内嵌主窗，不再单独开部署 Web 窗）
    "deploy": ("XCcv推理服务.exe", "xccv.main_web_window"),
    "model_load": ("XCcv模型加载.exe", "xccv.main_web_window"),
    "csharp_test": ("XCcvCSharp测试.exe", "xccv.deploy_platform"),
    # 部署族 Qt 版降级冻结：仅作回退入口保留
    "deploy_qt": ("XCcv推理服务Qt.exe", "xccv.deploy_platform"),
    "model_load_qt": ("XCcv模型加载Qt.exe", "xccv.deploy_platform"),
    # 缺陷生成（DefectAugmentStudio，独立进程）
    "defectgen": ("XCcv缺陷生成.exe", "xccv.defectgen.defectgen_window"),
    # 流程图（新版=主界面流程图页；独立窗口同 FlowPage+HTML 画布）
    # 与主界面（复盘页「前往流程图界面」跳转目标）——修复缺键 KeyError
    "flowmain": ("XCcv流程图.exe", "xccv.flow_platform"),
    # 主界面入口 = Web 承载窗口（分发枢纽 + 部署页内嵌）
    "main": ("XCcv.exe", "xccv.main_web_window"),
    # 主界面 Qt 版降级冻结：仅作回退入口保留
    "main_qt": ("XCcv主界面Qt.exe", "xccv.app"),
}

# 直达页缺省参数（main_web_window 解析 argv：deploy=部署页；
# model_load=部署页模型加载子窗）
PLATFORM_DEFAULT_ARGS = {
    "deploy": ["deploy"],
    "model_load": ["deploy", "models"],
}


def _pythonw() -> str:
    python = Path(sys.executable)
    w = python.with_name("pythonw.exe")
    return str(w if w.is_file() else python)


def launch_platform(key: str, arg: str | None = None) -> subprocess.Popen:
    """以独立进程启动平台，返回进程句柄。

    arg 为可选的命令行参数（如数据体检的「去标注平台处理」把数据集目录
    传给标注平台；annotator_web_window.main 读取 sys.argv[1]）。
    """
    exe_name, module = PLATFORMS[key]
    args = [arg] if arg else list(PLATFORM_DEFAULT_ARGS.get(key, []))
    if getattr(sys, "frozen", False) or is_installed():
        # 冻结/安装态：独立 exe 在安装根（python 环境 = <根>\app，见
        # app_paths 安装态布局），缺失回退 importlib 调 main()
        exe = Path(sys.prefix).resolve().parent / exe_name
        if not exe.is_file():  # 旧布局兜底：exe 与解释器同目录
            exe = Path(sys.executable).resolve().parent / exe_name
        if exe.is_file():
            cmd = [str(exe), *args]
            return subprocess.Popen(cmd, cwd=str(exe.parent), close_fds=True)
        code = (f"import importlib; importlib.import_module('{module}').main()")
        cmd = [_pythonw(), "-c", code]
    else:  # 开发态：源码模块可直接 -m
        cmd = [_pythonw(), "-m", module]
    cmd.extend(args)
    return subprocess.Popen(cmd, cwd=str(app_root()), close_fds=True)

