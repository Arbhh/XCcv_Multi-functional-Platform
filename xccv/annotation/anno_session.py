"""AI 批量预标注会话客户端（引擎子进程承载）。

AnnoSession：jobs 托管 anno_worker 的请求-响应客户端（懒启动）；批量
结束由 auto_annotate.annotate_folder_worker 回收进程。与 SAM 会话
（task_kind="sam"）、推理会话（"infer"）互不挤占并发闸。
"""

import logging

log = logging.getLogger(__name__)
import threading

from ..sessions.infer import InferSession


class AnnoSession(InferSession):
    """批量预标注会话（独立并发闸 task_kind="annotate"）。"""

    task_kind = "annotate"
    worker_module = "xccv.annotation.anno_worker"

    def __init__(self):
        super().__init__(name="annotate")


_SESSION = None
_SESSION_LOCK = threading.Lock()


def anno_session() -> AnnoSession:
    """进程级批量预标注会话单例。"""
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            _SESSION = AnnoSession()
        return _SESSION


def shutdown_anno_session() -> None:
    """回收引擎子进程（批量结束由调用方回收；本函数供关闭钩子兜底）。"""
    global _SESSION
    with _SESSION_LOCK:
        ses, _SESSION = _SESSION, None
    if ses is not None:
        try:
            ses.stop(graceful=True, grace_sec=5.0)
        except Exception:  # 收尾失败不影响退出
            log.debug("批量预标注会话回收失败", exc_info=True)
