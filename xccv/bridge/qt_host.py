"""Qt 壳侧桥宿主：把桥后端接到 QWebChannel（桌面态页面 ↔ 本地应用的通道）。

页面侧约定（通道对象名 xccvBridge）：
    invoke(id, cmd, argsJson)   槽：上行请求（立即返回，结果经 response 回传）
    response(id, ok, payload)   信号：请求结果（payload 为数据 JSON 或错误 JSON）
    event(name, payload)        信号：后端推送事件
普通命令在桥后端的工作线程执行，不阻塞界面线程；gui 命令（文件对话框/
系统打开）由本宿主在界面线程同步执行。信号从工作线程发出时 Qt 自动
排队投递到界面线程。
"""

import json
import logging

from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot

log = logging.getLogger(__name__)


def _dumps(data) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


class BridgeHost(QObject):
    """QWebChannel 宿主对象：上行槽 invoke，下行信号 response/event。"""

    response = pyqtSignal(str, bool, str)
    event = pyqtSignal(str, str)

    def __init__(self, backend, parent=None):
        super().__init__(parent)
        self.backend = backend
        backend.host = "qt"
        self._off = backend.hub.subscribe(self._on_hub_event)

    def close(self) -> None:
        self._off()

    @pyqtSlot(str, str, str)
    def invoke(self, req_id: str, cmd: str, args_json: str):
        try:
            args = json.loads(args_json) if args_json else {}
        except ValueError:
            self.response.emit(req_id, False, _dumps(
                {"code": "bad_args", "message": "请求参数不是合法 JSON"}))
            return
        if not isinstance(args, dict):
            args = {}
        self.backend.handle(req_id, cmd, args, self._respond)

    def _respond(self, envelope: dict) -> None:
        ok = bool(envelope.get("ok"))
        payload = envelope.get("data") if ok else envelope.get("error")
        self.response.emit(str(envelope.get("id")), ok, _dumps(payload))

    def _on_hub_event(self, name: str, data: dict) -> None:
        self.event.emit(name, _dumps(data))
