"""常驻引擎会话（应用层）：托管在 jobs 运行器上的请求-响应客户端。

界面壳层与 Web 页桥层经此与引擎子进程交互，壳层进程自身不装载 torch。
"""

from .infer import InferSession, SessionError, SupersededError, infer_session

__all__ = ["InferSession", "SessionError", "SupersededError", "infer_session"]
