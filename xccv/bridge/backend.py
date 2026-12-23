"""桥后端：页面命令的分发与执行（零 Qt；桌面宿主与开发态服务共用）。

请求信封 {"id", "cmd", "args"}；响应信封 {"id", "ok": true, "data"} 或
{"id", "ok": false, "error": {"code", "message"}}。普通命令在工作线程池
执行（不阻塞宿主界面线程）；gui 命令在调用线程同步执行（宿主须在界面
线程调用 handle）。推送事件经 EventHub 发布。
"""

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

from ..i18n import localize_payload, localize_text
from .catalog import get
from .catalog import handler as get_handler
from .errors import BridgeError
from .events import EventHub

log = logging.getLogger(__name__)


def _err(req_id, code: str, message: str) -> dict:
    return {"id": req_id, "ok": False,
            "error": {"code": code, "message": localize_text(message)}}


def _jsonable(data):
    """结果归一为纯 JSON 值（Path/ndarray 等经 str 兜底）。"""
    return json.loads(json.dumps(data, ensure_ascii=False, default=str))


class BridgeBackend:
    """命令分发器 + 会话/任务状态持有者。host 标识宿主形态（dev/ws）。"""

    host = "dev"

    def __init__(self, runner=None, session=None):
        from ..jobs import job_runner
        from ..sessions import infer_session

        self.hub = EventHub()
        self.runner = runner or job_runner()
        self.infer = session or infer_session()
        self.gui: dict = {}          # 界面线程钩子：命令名 → callable(args) -> dict
        self.batch = None            # 最近一次标准批量的结果与输出目录
        self.review = None           # 最近一次项目复盘的状态
        self._batch_state = None     # 标准批量在途标记
        self._review_job = None      # 复盘作业句柄（在途时非空）
        self._compare_job = None     # A/B 比对复推作业句柄（在途时非空）
        self._train_job = None       # 训练作业句柄（在途时非空；并发闸兜底）
        self._compare_cache: dict = {}   # A/B 复推缓存：(B权重,conf,iou,数据集)→B 逐图检出
        self._compare_key_of_job = None  # 在途比对作业的缓存键（完成时写入）
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="bridge")
        self._off_status = self.infer.add_status_listener(self._on_engine_status)

    # ---- 对外 ----
    def publish(self, event: str, data: dict) -> None:
        self.hub.publish(event, localize_payload(data, allow_text=True))

    def install_gui(self, hooks: dict) -> None:
        """注入界面线程钩子（文件对话框/系统打开等，由桌面宿主提供）。"""
        self.gui.update(hooks)

    def batch_alive(self) -> bool:
        return self._batch_state is not None

    def review_alive(self) -> bool:
        return self._review_job is not None

    def compare_alive(self) -> bool:
        return self._compare_job is not None

    def training_alive(self) -> bool:
        return self._train_job is not None

    def shutdown(self) -> None:
        """宿主关闭：停状态订阅与线程池（不动进程级推理会话）。"""
        try:
            self._off_status()
        except Exception:  # noqa: BLE001
            log.debug("桥后端收尾降级")
        self._pool.shutdown(wait=False)

    def handle(self, req_id, cmd: str, args, respond) -> None:
        """分发一条请求；结果经 respond(响应信封) 回传。

        回传线程：普通命令为桥工作线程，gui 命令为调用线程。
        """
        args = args if isinstance(args, dict) else {}
        spec = get(cmd)
        if spec is None:
            respond(_err(req_id, "unknown_command", f"未知命令：{cmd}"))
            return
        missing = [k for k in spec.required if k not in args]
        if missing:
            respond(_err(req_id, "bad_args", f"缺少参数：{', '.join(missing)}"))
            return
        if spec.gui:
            hook = self.gui.get(cmd)
            if hook is None:
                # 宿主未承载该 gui 命令：回退到登记函数的「不支持」应答
                # （各命令族自己的文案）——宿主不必逐条改写别家域的命令
                self._run(req_id, respond, lambda: get_handler(cmd)(self, args))
                return
            self._run(req_id, respond, lambda: hook(args))
            return
        self._pool.submit(self._run, req_id, respond,
                          lambda: get_handler(cmd)(self, args))

    # ---- 内部 ----
    def _run(self, req_id, respond, fn) -> None:
        from ..sessions import SessionError

        try:
            data = fn()
        except BridgeError as e:
            respond(_err(req_id, e.code, str(e)))
            return
        except SessionError as e:
            respond(_err(req_id, e.code, str(e)))
            return
        except Exception as e:
            log.exception("桥命令失败: %s", e)
            respond(_err(req_id, "internal", f"{type(e).__name__}: {e}"))
            return
        respond({"id": req_id, "ok": True,
                 "data": localize_payload(_jsonable(data))})

    def _on_engine_status(self, text: str, frac) -> None:
        if text:
            self.hub.publish("engine.status", {"text": text, "frac": frac})
