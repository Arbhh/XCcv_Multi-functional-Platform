"""xccv.bridge：Web 页面 ↔ 本地应用的桥（命令 + 推送事件）。

契约与桌面壳的原生桥同形——页面 invoke(cmd, args) 请求、listen(event)
订阅推送。宿主两种形态共用同一后端（backend），命令在 catalog 单一登记：
- 桌面态：Qt 壳经 QWebChannel 承载（qt_host），桌面不走 HTTP；
- 开发态：浏览器里的开发服务器经代理触达本地桥服务（dev_server，仅回环）。
"""

from . import handlers  # noqa: F401  导入即登记命令
from .backend import BridgeBackend
from .catalog import all_specs, command, snapshot
from .errors import BridgeError
from .events import EventHub

__all__ = ["BridgeBackend", "BridgeError", "EventHub", "all_specs",
           "command", "snapshot"]
