"""全局日志：各平台进程独立日志文件，便于工控机等远程环境排障。

- 位置：platform_data/logs/<平台>.log（与 crash.log 同目录，不可写时回退临时目录）；
- 每平台一个文件（训练/测试/模型工具/主界面各自独立进程，互不锁文件），
  RotatingFileHandler 单文件 5MB、保留 4 份历史，防止无限膨胀；
- 每次启动写分隔头（平台、版本、时间），方便把一段完整会话回传分析；
- 模块内用法：logger = logging.getLogger(__name__)，在关键路径埋点；
  未捕获异常由 excepthook 同步写入日志（install_excepthook）。
"""

import logging
import os
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .gui_utils import crash_log_path

_FMT_FILE = "%(asctime)s  %(levelname)-7s [%(name)s]  %(message)s"
_FMT_CONSOLE = "%(levelname)s [%(name)s] %(message)s"

_configured = False
_fault_file = None  # faulthandler 的文件句柄需常驻引用，防止被 GC 后失效


def logs_dir() -> Path:
    """日志目录（与崩溃日志同目录）。"""
    return crash_log_path().parent


class _ResilientRotatingHandler(RotatingFileHandler):
    """轮转失败降级的日志处理器。

    目标文件被其他进程占用（如历史 GUI 句柄、杀毒扫描）时，标准
    RotatingFileHandler 的改名会失败并从此静默丢日志——本实现改为
    切换到带时间戳的新文件继续记录并写一条告警，旧文件保留不动；
    新文件超限时按正常轮转继续。
    """

    def doRollover(self):
        try:
            super().doRollover()
            return
        except OSError:
            # 目标被占用（PermissionError 等 OSError 族）→ 降级切新文件
            try:
                if self.stream:
                    self.stream.close()
            except OSError as exc:
                logging.getLogger(__name__).debug("旧日志流关闭失败: %s", exc)
            p = Path(self.baseFilename)
            fallback = p.with_name(
                f"{p.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{p.suffix}")
            self.baseFilename = os.fspath(fallback)
            self.stream = self._open()
            # 告警直写新文件（轮转路径不走 emit，避免 LogRecord 依赖与重入）
            try:
                stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self.stream.write(
                    f"{stamp}  WARNING  [logsetup]  "
                    f"日志轮转失败，已切换新文件继续记录: {fallback.name}\n")
                self.stream.flush()
            except OSError as exc:
                logging.getLogger(__name__).debug("降级告警写入失败: %s", exc)


def setup_logging(platform: str, console_level: int = logging.WARNING,
                  *, console: bool = True,
                  banner: str | None = None) -> Path:
    """初始化根日志器并写会话分隔头；返回日志文件路径。重复调用安全。

    console=False 供 stdout 被协议占用的子进程（训练 worker 的 JSON 行协议）
    使用：只落文件，不污染协议输出。
    """
    global _configured, _fault_file
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    log_file = logs_dir() / f"{platform}.log"
    if not _configured:
        file_handler = _ResilientRotatingHandler(
            log_file, maxBytes=5 * 1024 * 1024, backupCount=4, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(_FMT_FILE))
        root.addHandler(file_handler)
        if console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(console_level)
            console_handler.setFormatter(logging.Formatter(_FMT_CONSOLE))
            root.addHandler(console_handler)
        try:
            import faulthandler

            _fault_file = open(crash_log_path(), "a", encoding="utf-8",  # noqa: SIM115 - faulthandler 持有崩溃日志句柄
                               errors="replace")
            faulthandler.enable(file=_fault_file)  # native 级崩溃也留 Python 调用栈
        except Exception:  # faulthandler 不可用不影响正常日志
            logging.getLogger(__name__).debug(
                "faulthandler enable failed (native crashes lack Python stack)",
                exc_info=True)
        _configured = True
    from . import __version__

    logging.getLogger("xccv").info(
        banner or f"===== XCcv {platform} 平台启动  v{__version__} =====")
    return log_file


def get_logger(name: str) -> logging.Logger:
    """模块 logger 快捷入口（名字自动带 xccv 前缀层级）。"""
    return logging.getLogger(name)

