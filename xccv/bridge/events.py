"""桥事件总线：后端 → 页面的推送事件（任务进度、推理结果、偏好变化）。

发布线程不限（jobs 运行器泵线程/桥工作线程/界面线程）；订阅者异常各自
隔离，不波及其他订阅者。
"""

import logging
import threading

log = logging.getLogger(__name__)


class EventHub:
    """一对多事件分发；subscribe 返回退订函数。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._handlers: list = []

    def subscribe(self, handler):
        """订阅 (event: str, data: dict)；返回退订函数。"""
        with self._lock:
            self._handlers.append(handler)

        def _off():
            with self._lock:
                if handler in self._handlers:
                    self._handlers.remove(handler)
        return _off

    def publish(self, event: str, data: dict) -> None:
        with self._lock:
            handlers = list(self._handlers)
        for fn in handlers:
            try:
                fn(event, dict(data or {}))
            except Exception:
                log.exception("桥事件订阅者异常: %s", event)
