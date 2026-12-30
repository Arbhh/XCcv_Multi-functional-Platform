"""部署平台命令：推理服务的状态/启停/配置、模型加载与 C# Demo 启动。

桥进程零 Qt：服务控制复用 service.config 的单一配置源与 engine_python 拉起
    策略（服务端同口径），HTTP 走 stdlib/requests 同步短请求，
所有失败回结构化结果或 BridgeError，无宿主/无服务时也不会弹窗或崩溃。
"""

import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

from ...app_paths import app_root, engine_python
from ...engine.result_compare import compare_results  # 一致性口径单一实现；本模块再导出
from ...i18n import tr
from ...platform_win import NO_WINDOW_FLAGS, find_csc, kill_process_tree
from ...service.config import ServiceConfig, generate_api_key, load_config, save_config
from ...sessions.infer import InferSession
from ..catalog import command
from ..errors import BridgeError

log = logging.getLogger(__name__)

IS_WINDOWS = os.name == "nt"

_STARTING_WINDOW_S = 45.0   # 启动中态宽限窗口（三态口径）
_STOP_GRACE_S = 6.0
_HEALTH_TIMEOUT_S = 1.2
_METRICS_LIMIT = 20 * 1024
_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
_DEMO_SRC = Path(__file__).resolve().parents[2] / "service" / "csharp"


class _DeployState:
    """桥进程内的服务会话态（进程句柄/三态/提示/接口清单缓存）。"""

    def __init__(self):
        self.lock = threading.RLock()
        self.proc: subprocess.Popen | None = None
        self.status = "stopped"
        self.tip = ""
        self.starting_since = 0.0
        self.stopping_since = 0.0
        self.api_list: list[str] = []
        self.health: dict | None = None


_state_lock = threading.Lock()


def _state(be) -> _DeployState:
    st = getattr(be, "_deploy_state", None)
    if st is None:
        with _state_lock:
            st = getattr(be, "_deploy_state", None)
            if st is None:
                st = _DeployState()
                be._deploy_state = st
    return st


def _load_cfg() -> tuple[ServiceConfig, str]:
    """配置损坏时给默认cfg + 错误文本（页面可看可改，启动侧拒绝执行）。"""
    try:
        return load_config(), ""
    except RuntimeError as e:
        log.warning("服务配置读取失败：按默认值展示", exc_info=True)
        return ServiceConfig(), str(e)


def _base_url(cfg: ServiceConfig) -> str:
    host = "127.0.0.1" if cfg.host in ("0.0.0.0", "::") else cfg.host
    return f"http://{host}:{cfg.port}"


def _check_host(host: str) -> str:
    host = str(host or "").strip()
    if not host:
        raise BridgeError("bad_args", "监听地址不能为空")
    if any(c in host for c in (" ", "\n", "\r", "/", "\\")):
        raise BridgeError("bad_args", f"监听地址不合法：{host}")
    return host


def _check_port(value) -> int:
    try:
        port = int(value)
    except (TypeError, ValueError) as e:
        raise BridgeError("bad_args", f"端口不合法：{value}") from e
    if not 1 <= port <= 65535:
        raise BridgeError("bad_args", f"端口超出范围：{port}")
    return port


def _risk_note(host: str) -> str:
    if host in _LOOPBACK_HOSTS:
        return ""
    return ("（注意：非回环监听允许其他机器访问 HTTP 明文接口，"
            "且服务侧已强制启用模型路径白名单；请置于内网/反代之下）")


def _request(url: str, *, key: str = "", payload: dict | None = None,
             timeout: float = 5.0):
    headers = {"X-XCcv-Key": key} if key else {}
    if payload is None:
        return requests.get(url, headers=headers, timeout=timeout)
    return requests.post(url, headers=headers, json=payload, timeout=timeout)


def _error_message(resp) -> str:
    try:
        body = resp.json()
    except ValueError:
        body = {}
    if isinstance(body, dict):
        return str(body.get("message") or body.get("detail") or "")[:400]
    return str(getattr(resp, "text", "") or "")[:400]


def _probe_health(cfg: ServiceConfig, timeout: float = _HEALTH_TIMEOUT_S) -> tuple[bool, dict | None]:
    key = cfg.api_key if cfg.health_require_key else ""
    try:
        resp = _request(_base_url(cfg) + "/v1/health", key=key, timeout=timeout)
        if resp.status_code != 200:
            return False, None
        try:
            body = resp.json()
        except ValueError:
            body = {}
        return True, body if isinstance(body, dict) else {}
    except requests.RequestException:
        return False, None


def _port_in_use(cfg: ServiceConfig) -> bool:
    host = "127.0.0.1" if cfg.host in ("0.0.0.0", "::") else cfg.host
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
            sk.settimeout(0.4)
            return sk.connect_ex((host, cfg.port)) == 0
    except OSError:
        return False


def _classify(st: _DeployState, health_ok: bool) -> str:
    now = time.monotonic()
    if health_ok:
        st.status, st.starting_since, st.stopping_since, st.tip = "running", 0.0, 0.0, ""
    elif ((st.status == "stopping" and st.stopping_since
           and now - st.stopping_since < _STOP_GRACE_S)
          or (st.status == "starting" and st.starting_since
              and now - st.starting_since < _STARTING_WINDOW_S)):
        pass
    else:
        st.status, st.starting_since, st.stopping_since = "stopped", 0.0, 0.0
    return st.status


def _status_text(status: str, cfg: ServiceConfig) -> str:
    if status == "running":
        extra = ""
        if cfg.host in ("0.0.0.0", "::"):
            extra = f"（对外监听：其他机器用 <本机IP>:{cfg.port} 访问）"
        return f"● 运行中：{_base_url(cfg)}{extra}"
    if status == "starting":
        return "● 启动中：正在加载深度学习组件…"
    if status == "stopping":
        return "● 正在停止服务…"
    return "○ 未运行（启动后供 C# 上位机调用）"


_GPU_LINE_TTL_S = 10.0   # nvidia-smi 状态行低频轮询（对齐 Qt 10s 口径）
_gpu_cache: tuple[float, str, float | None] | None = None


def _nvidia_gpu_status() -> tuple[str, float | None]:
    """nvidia-smi 状态行 + 利用率（10s 级缓存，避免 1.5s 状态轮询高频起进程）。"""
    global _gpu_cache
    now = time.monotonic()
    cached = _gpu_cache
    if cached is not None and now - cached[0] < _GPU_LINE_TTL_S:
        return cached[1], cached[2]
    from ...gpu_monitor import format_gpu_line, query_gpu

    try:
        info = query_gpu(timeout=1.5)
    except Exception:  # noqa: BLE001   无 nvidia-smi/驱动异常时静默降级
        info = None
    gpu_line = format_gpu_line(info) if info else ""
    pct = info.get("util_pct") if info else None
    _gpu_cache = (now, gpu_line, pct)
    return gpu_line, pct


def _gpu_fields(running: bool, health: dict | None) -> tuple[str, float | None, str]:
    """gpu_line=nvidia-smi 状态行；gpu_pct=利用率；gpu_text=显存 used/total。"""
    if not running or not health:
        return "", None, "—"
    gpu_line, pct = _nvidia_gpu_status()
    gpu = health.get("gpu") or {}
    total, free = float(gpu.get("total_mb") or 0), float(gpu.get("free_mb") or 0)
    gpu_text = f"{max(0.0, total - free):.0f} / {total:.0f} MB" if total > 0 else "—"
    return gpu_line, pct, gpu_text


def _shell_prefs() -> dict:
    """Shared shell UI preferences (ui_prefs.json); unreadable file = defaults."""
    try:
        path = app_root() / "platform_data" / "ui_prefs.json"
        prefs = json.loads(path.read_text(encoding="utf-8"))
        return prefs if isinstance(prefs, dict) else {}
    except (OSError, ValueError):
        return {}


def _island_enabled() -> bool:
    return bool(_shell_prefs().get("island_enabled", True))


def _status_data(be, *, probe: bool = True, cfg: ServiceConfig | None = None,
                 cfg_error: str = "") -> dict:
    if cfg is None:
        cfg, cfg_error = _load_cfg()
    st = _state(be)
    with st.lock:
        if probe:
            ok, health = _probe_health(cfg)
        else:
            ok, health = st.status == "running", st.health
        status = _classify(st, ok)
        if ok:
            st.health = health
        elif status == "stopped":
            st.health = None
        gpu_line, gpu_pct, gpu_text = _gpu_fields(status == "running", st.health)
        return {
            "status": status,
            "status_text": _status_text(status, cfg),
            "tip": st.tip,
            "base_url": _base_url(cfg),
            "host": cfg.host,
            "port": int(cfg.port),
            "api_key": cfg.api_key,
            "island_enabled": _island_enabled(),
            "island_pos": _shell_prefs().get("island_pos"),
            "gpu_line": gpu_line,
            "gpu_pct": gpu_pct,
            "gpu_text": gpu_text,
            "api_list": list(st.api_list),
            "health": dict(st.health) if st.health else None,
            "message": cfg_error,
        }


def _publish_status(be, cfg: ServiceConfig | None = None) -> None:
    data = _status_data(be, probe=False, cfg=cfg)
    data.pop("message", None)
    be.publish("deploy.status_changed", data)


# ---- 状态轮询守护线程（Web 侧 ServiceHealthPoller 等价物）----
# Qt 版靠 ServiceHealthPoller 每 1.5s 轮询翻转三态；桥进程零 Qt，改用
# 守护线程同口径轮询，状态翻转即广播 deploy.status_changed——否则页面
# 点启动后只收到一次 starting 推送，界面停在「启动中」直到手动刷新。
_POLL_INTERVAL_S = 1.5
_POLLER_STEADY_TICKS = 20    # stopped 稳态无变化周期数→线程退出降负载
_poller_lock = threading.Lock()
_poller_thread: threading.Thread | None = None
_poller_wake = threading.Event()


def _poller_loop(be) -> None:
    last: str | None = None
    last_gpu: tuple | None = None
    quiet = 0
    while True:
        woken = _poller_wake.wait(_POLL_INTERVAL_S)
        if woken:
            _poller_wake.clear()
            quiet = 0
        try:
            cfg, _ = _load_cfg()
            data = _status_data(be, probe=True, cfg=cfg)
        except Exception:
            log.warning("服务状态轮询周期失败", exc_info=True)
            continue
        status = str(data.get("status") or "stopped")
        gpu_sig = (data.get("gpu_line"), data.get("gpu_pct"),
                   data.get("gpu_text"))
        if status != last or gpu_sig != last_gpu:
            last = status
            last_gpu = gpu_sig
            quiet = 0
            payload = {k: v for k, v in data.items() if k != "message"}
            try:
                be.publish("deploy.status_changed", payload)
            except Exception:
                log.warning("服务状态广播失败", exc_info=True)
        else:
            quiet += 1
        if status == "stopped" and quiet >= _POLLER_STEADY_TICKS:
            with _poller_lock:
                global _poller_thread
                if _poller_wake.is_set():
                    # 稳态退出窗口内又有 start/stop 拉起：继续轮询，不退出
                    _poller_wake.clear()
                    quiet = 0
                    continue
                if _poller_thread is threading.current_thread():
                    _poller_thread = None
                break


def _ensure_status_poller(be) -> None:
    global _poller_thread
    with _poller_lock:
        if _poller_thread is not None and _poller_thread.is_alive():
            # 唤醒在途轮询并阻止稳态退出（消除退出窗口丢失重启的竞态）
            _poller_wake.set()
            return
        _poller_wake.clear()
        _poller_thread = threading.Thread(
            target=_poller_loop, args=(be,), name="deploy-status-poller",
            daemon=True)
        _poller_thread.start()


def _service_exe() -> Path | None:
    exe = Path(sys.prefix).resolve().parent / "XCcv推理服务.exe"
    if not exe.is_file():
        exe = Path(sys.executable).parent / "XCcv推理服务.exe"
    return exe if exe.is_file() else None


def _service_log_tail(lines: int = 3) -> str:
    try:
        path = app_root() / "platform_data" / "logs" / "service.log"
        rows = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join("　" + r for r in rows[-lines:])
    except OSError:
        return "　（无法读取 platform_data/logs/service.log）"


def _start_flow(be, cfg: ServiceConfig, host: str, port: int) -> dict:
    """拉起服务子进程并进入 starting 态（非阻塞、无 GUI 弹窗）。"""
    st = _state(be)
    with st.lock:
        ok, _ = _probe_health(cfg)
        if ok:
            _classify(st, True)
            return {"ok": True, "message": "服务已在运行，无需重复启动"}
        if st.status == "starting" and st.starting_since and \
                time.monotonic() - st.starting_since < _STARTING_WINDOW_S:
            return {"ok": False, "message": "服务正在启动中，请稍候"}
        probe_cfg = ServiceConfig(**{**cfg.__dict__, "host": host, "port": port})
        if _port_in_use(probe_cfg):
            return {"ok": False, "message": (
                f"端口 {port} 已被占用：可能是旧的推理服务残留，"
                "请更换端口或结束旧进程后重试")}
        cfg.host, cfg.port = host, port
        try:
            save_config(cfg)
        except (OSError, ValueError) as e:
            raise BridgeError("internal", f"服务配置保存失败：{e}") from e
        exe = _service_exe()
        if exe is not None:
            cmd = [str(exe), "--host", host, "--port", str(port)]
        else:
            code = ("import importlib; "
                    "importlib.import_module('xccv.service.main').main()")
            cmd = [engine_python(), "-c", code,
                   "--host", host, "--port", str(port)]
        try:
            log_dir = app_root() / "platform_data" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            with open(log_dir / "service.log", "a", encoding="utf-8",
                      errors="replace") as logf:
                st.proc = subprocess.Popen(
                    cmd, creationflags=NO_WINDOW_FLAGS, cwd=str(app_root()),
                    stdin=subprocess.DEVNULL, stdout=logf,
                    stderr=subprocess.STDOUT,
                    # POSIX 独立进程组：kill_process_tree 的 killpg 只命中
                    # 服务树，不误杀桥宿主自身进程组（Windows 走 taskkill /T）
                    start_new_session=(os.name != "nt"))
        except OSError as e:
            st.proc = None
            st.status, st.tip = "stopped", f"服务进程启动失败：{e}"
            return {"ok": False, "message": st.tip}
        st.status, st.tip = "starting", ""
        st.starting_since, st.stopping_since = time.monotonic(), 0.0
        st.health = None
    _publish_status(be, cfg)
    return {"ok": True, "message": (
        "服务进程已启动，正在加载深度学习组件…" + _risk_note(host))}


def _stop_flow(be, cfg: ServiceConfig) -> dict:
    """POST /v1/admin/shutdown；宽限后对本进程拉起的子进程 terminate 兜底。"""
    st = _state(be)
    with st.lock:
        ok, _ = _probe_health(cfg)
        proc = st.proc
        if not ok and proc is None:
            st.status, st.tip, st.health = "stopped", "", None
            return {"ok": True, "message": "服务未运行"}
        st.status, st.stopping_since, st.starting_since = "stopping", time.monotonic(), 0.0
        st.tip = "正在停止服务…"
    _publish_status(be, cfg)
    if ok:
        try:
            resp = _request(_base_url(cfg) + "/v1/admin/shutdown",
                            key=cfg.api_key, payload={"confirm": True}, timeout=5.0)
            if resp.status_code != 200:
                log.warning("优雅停止返回 %s：%s", resp.status_code,
                            _error_message(resp))
        except requests.RequestException as e:
            log.warning("优雅停止请求失败：%s", e)
    deadline = time.monotonic() + _STOP_GRACE_S
    stopped_ok = False
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            stopped_ok = True
            break
        ok, _ = _probe_health(cfg, timeout=0.4)
        if not ok and (proc is None or proc.poll() is not None):
            stopped_ok = True
            break
        time.sleep(0.2)
    if proc is not None and proc.poll() is None:
        # 优雅停服超时：整棵进程树终止，避免引擎 worker 残留。
        kill_process_tree(proc.pid)
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            log.warning("服务进程强杀后仍未退出: pid=%s", proc.pid)
    if not stopped_ok:
        ok, _ = _probe_health(cfg, timeout=0.4)
        stopped_ok = not ok
    with st.lock:
        if stopped_ok:
            st.proc, st.status, st.tip, st.health = None, "stopped", "", None
            st.stopping_since = 0.0
        else:
            # 外部启动/残留服务未响应停止：不得谎报已停止
            st.proc = proc if (proc is not None and proc.poll() is None) else None
            st.status = "running" if ok else "stopped"
            st.stopping_since = 0.0
            st.tip = ("停止失败：服务仍在响应（可能由外部进程启动或端口被占用），"
                      "请稍后重试或到任务管理器结束对应进程")
    _publish_status(be, cfg)
    if not stopped_ok:
        return {"ok": False, "message": st.tip}
    return {"ok": True, "message": "服务已停止"}


@command("deploy.status", desc="推理服务状态快照（三态/配置/GPU/接口清单/健康详情）")
def deploy_status(be, args):
    _ensure_status_poller(be)   # 状态翻转广播的触发源之一
    return _status_data(be)


@command("deploy.start", optional=("host", "port"),
         desc="启动推理服务（engine_python 子进程；启动前检查端口，跨机监听提示风险）")
def deploy_start(be, args):
    cfg, cfg_error = _load_cfg()
    if cfg_error:
        raise BridgeError("internal", cfg_error)
    host = _check_host(args.get("host") or cfg.host)
    port = _check_port(args.get("port") if args.get("port") is not None else cfg.port)
    out = _start_flow(be, cfg, host, port)
    if out.get("ok"):
        _ensure_status_poller(be)
    return out


@command("deploy.stop", desc="停止推理服务（POST /v1/admin/shutdown，宽限后 terminate 兜底）")
def deploy_stop(be, args):
    cfg, cfg_error = _load_cfg()
    if cfg_error:
        raise BridgeError("internal", cfg_error)
    out = _stop_flow(be, cfg)
    _ensure_status_poller(be)
    return out


@command("deploy.config", required=("host", "port"), desc="持久化服务监听地址与端口")
def deploy_config(be, args):
    cfg, cfg_error = _load_cfg()
    if cfg_error:
        raise BridgeError("internal", cfg_error)
    host = _check_host(args.get("host"))
    port = _check_port(args.get("port"))
    cfg.host, cfg.port = host, port
    try:
        save_config(cfg)
    except (OSError, ValueError) as e:
        raise BridgeError("internal", f"服务配置保存失败：{e}") from e
    return {"ok": True, "message": (
        f"已保存监听地址 {host}:{port}（运行中的服务需重启生效）"
        + _risk_note(host))}


@command("deploy.regen_key", desc="重新生成 API Key（旧 Key 立即失效；运行中服务尝试重启生效）")
def deploy_regen_key(be, args):
    cfg, cfg_error = _load_cfg()
    if cfg_error:
        raise BridgeError("internal", cfg_error)
    ok, _ = _probe_health(cfg)
    stopped = None
    if ok:
        # 先用旧 Key 优雅停服，再换 Key 启动；顺序反了 shutdown 必 401
        stopped = _stop_flow(be, cfg)
        if not stopped.get("ok"):
            return {"ok": False, "api_key": cfg.api_key,
                    "message": "旧服务未能停止，未更换 API Key："
                               + str(stopped.get("message") or "")}
    cfg.api_key = generate_api_key()
    try:
        save_config(cfg)
    except (OSError, ValueError) as e:
        raise BridgeError("internal", f"服务配置保存失败：{e}") from e
    if not ok:
        return {"ok": True, "api_key": cfg.api_key,
                "message": "已重新生成 API Key；下次启动服务生效"}
    started = _start_flow(be, cfg, cfg.host, cfg.port)
    message = ("已重新生成 API Key 并重启服务生效" if started["ok"]
               else "已重新生成 API Key，但服务自动重启未完成，请手动重启服务")
    return {"ok": True, "api_key": cfg.api_key, "message": message}


@command("deploy.apis", desc="读取 /openapi.json 接口清单（路径 + 方法，带 API Key）")
def deploy_apis(be, args):
    cfg, cfg_error = _load_cfg()
    ok, _ = _probe_health(cfg)
    if not ok:
        return {"api_list": [], "message": cfg_error or "推理服务未运行"}
    try:
        resp = _request(_base_url(cfg) + "/openapi.json", key=cfg.api_key, timeout=8.0)
        resp.raise_for_status()
        body = resp.json()
    except (requests.RequestException, ValueError) as e:
        raise BridgeError("internal", f"接口清单读取失败：{e}") from e
    api_list = []
    paths = body.get("paths") if isinstance(body, dict) else None
    for path, methods in sorted((paths or {}).items()):
        verbs = "/".join(sorted(m.upper() for m in methods if isinstance(methods, dict)))
        api_list.append(f"{verbs:6s} {path}")
    with _state(be).lock:
        st = _state(be)
        st.api_list = api_list
    return {"api_list": api_list}


@command("deploy.metrics", desc="读取 /metrics 原文（最多 20KB，带 API Key）")
def deploy_metrics(be, args):
    cfg, cfg_error = _load_cfg()
    ok, _ = _probe_health(cfg)
    if not ok:
        return {"text": "", "message": cfg_error or "推理服务未运行"}
    try:
        resp = _request(_base_url(cfg) + "/metrics", key=cfg.api_key, timeout=8.0)
        resp.raise_for_status()
        text = str(resp.text or "")
    except requests.RequestException as e:
        raise BridgeError("internal", f"运行指标读取失败：{e}") from e
    return {"text": text[:_METRICS_LIMIT]}


def _models_payload(be, *, running: bool) -> dict:
    cfg, cfg_error = _load_cfg()
    data = {
        "running": running,
        "status_text": "● 运行中" if running else "○ 未运行（启动后供 C# 上位机调用）",
        "base_url": _base_url(cfg),
        "models": [],
        "flows": [],
    }
    if not running:
        data["message"] = cfg_error or "推理服务未运行"
        return data

    def _fetch(path: str, key: str) -> list:
        try:
            resp = _request(_base_url(cfg) + path, key=key, timeout=8.0)
            resp.raise_for_status()
            body = resp.json()
        except (requests.RequestException, ValueError) as e:
            log.warning("服务状态读取失败：%s %s", path, e)
            return []
        return list(body.get("models") or body.get("flows") or []) if isinstance(body, dict) else []

    for m in _fetch("/v1/models/status", cfg.api_key):
        data["models"].append({
            "id": str(m.get("model_id") or ""), "alias": str(m.get("alias") or ""),
            "kind": "model", "device": str(m.get("device") or ""),
            "task": str(m.get("task") or ""), "path": str(m.get("path") or "")})
    for f in _fetch("/v1/flows/status", cfg.api_key):
        data["flows"].append({
            "id": str(f.get("flow_id") or ""), "alias": str(f.get("alias") or ""),
            "kind": "flow", "device": str(f.get("device") or ""),
            "task": str(f.get("task") or ""), "path": str(f.get("path") or "")})
    return data


@command("deploy.models", desc="已加载模型/流程清单（models+flows 两路状态）")
def deploy_models(be, args):
    cfg, cfg_error = _load_cfg()
    ok, _ = _probe_health(cfg)
    data = _models_payload(be, running=ok)
    if ok:
        data["status_text"] = f"● 运行中：{_base_url(cfg)}"
    elif cfg_error:
        data["message"] = cfg_error
    return data


@command("deploy.model_load", required=("path",),
         optional=("alias", "device", "warmup"),
         desc="加载模型或流程包（.xvap/.json → flows/load，其余 → models/load）")
def deploy_model_load(be, args):
    cfg, cfg_error = _load_cfg()
    ok, _ = _probe_health(cfg)
    if not ok:
        return {"ok": False, "message": cfg_error or "推理服务未运行"}
    path = str(args.get("path") or "").strip()
    if not path or not Path(path).is_file():
        raise BridgeError("bad_args", f"模型/流程文件不存在：{path}")
    alias = str(args.get("alias") or "")
    suffix = Path(path).suffix.lower()
    if suffix in (".xvap", ".json"):
        route, payload = "/v1/flows/load", {"path": path, "alias": alias}
        id_key = "flow_id"
    else:
        route = "/v1/models/load"
        payload = {"path": path, "alias": alias,
                   "device": str(args.get("device") or "auto"),
                   "warmup": bool(args.get("warmup", True))}
        id_key = "model_id"
    try:
        resp = _request(_base_url(cfg) + route, key=cfg.api_key,
                        payload=payload, timeout=120.0)
        if resp.status_code != 200:
            return {"ok": False, "message": _error_message(resp) or
                    f"服务返回 {resp.status_code}"}
        body = resp.json()
    except (requests.RequestException, ValueError) as e:
        return {"ok": False, "message": f"加载请求失败：{e}"}
    model_id = str(body.get(id_key) or "") if isinstance(body, dict) else ""
    return {"ok": True,
            "message": f"已加载 {model_id or Path(path).name}",
            "model_id": model_id}


@command("deploy.model_unload", required=("id",), optional=("kind",),
         desc="卸载已加载模型或流程（kind=model|flow）")
def deploy_model_unload(be, args):
    cfg, cfg_error = _load_cfg()
    ok, _ = _probe_health(cfg)
    if not ok:
        return {"ok": False, "message": cfg_error or "推理服务未运行"}
    kind = str(args.get("kind") or "model")
    route = "/v1/flows/unload" if kind == "flow" else "/v1/models/unload"
    try:
        resp = _request(_base_url(cfg) + route, key=cfg.api_key,
                        payload={"model_id": str(args.get("id") or "")}, timeout=15.0)
        if resp.status_code != 200:
            return {"ok": False, "message": _error_message(resp) or
                    f"服务返回 {resp.status_code}"}
    except requests.RequestException as e:
        return {"ok": False, "message": f"卸载请求失败：{e}"}
    return {"ok": True, "message": "已卸载"}


class _SelfCheckSession(InferSession):
    """一致性自检专用的引擎会话：独立并发闸与 worker，自检结束即回收——
    不顶掉共享会话（流程 AI 算子）里已加载的模型。"""

    task_kind = "selfcheck"

    def __init__(self):
        super().__init__(name="selfcheck")


def _local_predict(weights: Path, image: Path, conf: float, iou: float) -> dict:
    """本地同权重推理：在引擎子进程内执行（桥进程零 torch），结束即回收子进程。

    经 infer_worker 的 predict_raw（不做检出流程过滤），与自检口径一致：
    比对的是模型原始输出与服务端输出。
    """
    from ...engine.dataset.base import TaskType
    from ...engine.io_utils import imread_unicode
    from ...engine.result_json import build_result_json
    from ...sessions.flow_infer import RemoteFlowModel

    session = _SelfCheckSession()
    try:
        model = RemoteFlowModel(str(weights), session=session)
        img = imread_unicode(str(image))
        if img is None:
            raise ValueError(f"图片无法读取：{image}")
        pred = model.predict(img, conf=conf, iou=iou)
        task = getattr(model, "task", None) or TaskType.DETECTION
        return build_result_json(
            task=task, source={"file": image.name, "path": str(image)},
            model={"file": weights.name}, inference={"conf": conf, "iou": iou},
            prediction=pred, classes=list(model.classes or []))
    finally:
        session.stop()   # 自检模型的显存占用不随主窗口常驻


def _resolve_model_id(cfg: ServiceConfig, weights: Path) -> str:
    key = str(weights.resolve())
    resp = _request(_base_url(cfg) + "/v1/models/status", key=cfg.api_key, timeout=15.0)
    resp.raise_for_status()
    body = resp.json()
    for m in (body.get("models") or []) if isinstance(body, dict) else []:
        if str(m.get("path") or "") == key and m.get("model_id"):
            return str(m["model_id"])
    resp = _request(_base_url(cfg) + "/v1/models/load", key=cfg.api_key,
                    payload={"path": str(weights)}, timeout=120.0)
    resp.raise_for_status()
    body = resp.json()
    model_id = str(body.get("model_id") or "") if isinstance(body, dict) else ""
    if not model_id:
        raise ValueError(f"服务侧模型加载失败：{weights}")
    return model_id


def _http_predict(cfg: ServiceConfig, weights: Path, image: Path,
                  conf: float, iou: float) -> dict:
    model_id = _resolve_model_id(cfg, weights)
    data = image.read_bytes()
    try:
        resp = requests.post(
            _base_url(cfg) + "/v1/infer/image",
            files={"image": (image.name, data)},
            data={"model_id": model_id, "conf": str(conf), "iou": str(iou)},
            headers={"X-XCcv-Key": cfg.api_key}, timeout=120.0)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        raise BridgeError("internal", f"服务推理请求失败：{e}") from e


@command("deploy.consistency", required=("weights", "image"),
         desc="本地权重与服务同图推理比对（IoU≥0.98/同类别/分数差<0.02）")
def deploy_consistency(be, args):
    cfg, cfg_error = _load_cfg()
    ok, _ = _probe_health(cfg)
    if not ok:
        return {"ok": False, "message": cfg_error or "推理服务未运行"}
    weights, image = Path(str(args.get("weights") or "")), Path(str(args.get("image") or ""))
    if not weights.is_file() or not image.is_file():
        raise BridgeError("bad_args", "权重或图片文件不存在")
    try:
        local = _local_predict(weights, image, float(cfg.infer_conf), float(cfg.infer_iou))
        http = _http_predict(cfg, weights, image, float(cfg.infer_conf),
                             float(cfg.infer_iou))
        out = compare_results(local, http)
    except BridgeError:
        raise
    except Exception as e:
        log.warning("一致性自检失败：%s", e, exc_info=True)
        return {"ok": False, "message": f"自检失败：{type(e).__name__}: {e}"}
    if out["consistent"]:
        return {"ok": True, "message": (
            f"✔ 一致：本地与服务均 {out['local_detections']} 个检出"
            "（IoU≥0.98、同类别、分数差<0.02）")}
    return {"ok": False, "message": "✘ 不一致：" + "\n".join(out["details"])[:600]}


def _demo_exe() -> Path:
    return app_root() / "platform_data" / "csharp_demo" / "XCcvCSharpDemo.exe"


def _demo_stale(exe: Path) -> bool:
    if not exe.is_file():
        return True
    sources = [_DEMO_SRC / "XCcv.Vision.Sdk.cs", _DEMO_SRC / "Demo" / "XCcvDemo.cs"]
    try:
        return exe.stat().st_mtime < max(p.stat().st_mtime for p in sources)
    except OSError:
        return False


def _csc_path() -> Path | None:
    return find_csc()


def _build_demo(exe: Path) -> str | None:
    csc = _csc_path()
    if csc is None:
        return "未找到 .NET Framework 编译器（csc.exe），请安装 .NET Framework 4.x"
    exe.parent.mkdir(parents=True, exist_ok=True)
    icon = Path(__file__).resolve().parents[2] / "assets" / "csharp_demo.ico"
    cmd = [str(csc), "/nologo", "/target:winexe", f"/out:{exe}",
           f"/win32icon:{icon}", "/r:System.Web.Extensions.dll",
           "/r:System.Net.Http.dll", "/r:System.dll", "/r:System.Core.dll",
           "/r:System.Drawing.dll", "/r:System.Windows.Forms.dll",
           str(_DEMO_SRC / "XCcv.Vision.Sdk.cs"),
           str(_DEMO_SRC / "Demo" / "XCcvDemo.cs")]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="gbk",
                              errors="replace", cwd=str(exe.parent), check=False,
                              timeout=180, creationflags=NO_WINDOW_FLAGS)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"C# Demo 编译失败：{e}"
    if proc.returncode != 0:
        return (proc.stdout or "") + (proc.stderr or "")
    try:
        if icon.is_file():
            exe.parent.joinpath("XCcvDemo.ico").write_bytes(icon.read_bytes())
    except OSError:
        pass   # 图标只影响观感，不阻断 Demo
    return None


@command("deploy.csharp", desc="编译（必要时）并非阻塞启动 C# Demo（失败回原因文案）")
def deploy_csharp(be, args):
    if not IS_WINDOWS:
        return {"ok": False,
                "message": tr("C# 测试仅支持 Windows（需要 .NET Framework 编译器）")}
    cfg, cfg_error = _load_cfg()
    if cfg_error:
        raise BridgeError("internal", cfg_error)
    if not _port_in_use(cfg):
        return {"ok": False, "message": "推理服务未运行，请先启动服务"}
    exe = _demo_exe()
    if _demo_stale(exe):
        error = _build_demo(exe)
        if error:
            return {"ok": False, "message": error[:2000]}
    from ...i18n import lang

    env = dict(os.environ)
    env["XCCV_API_KEY"] = cfg.api_key   # Key 走环境变量，不落命令行
    try:
        subprocess.Popen([str(exe), "--url", _base_url(cfg),
                          "--lang", lang()], cwd=str(exe.parent),
                         env=env, close_fds=True)
    except OSError as e:
        return {"ok": False, "message": f"C# Demo 启动失败：{e}"}
    return {"ok": True, "message": "C# Demo 已启动"}


@command("deploy.open_window", required=("view",), gui=True,
         desc="部署子窗（service/models/csharp），由宿主界面钩子实现")
def deploy_open_window(be, args):
    raise BridgeError("unsupported", "当前宿主不支持部署子窗")


@command("deploy.island", required=("enabled",), gui=True,
         desc="灵动岛开关（宿主创建/关闭悬浮窗并持久化 ui_prefs.json）")
def deploy_island(be, args):
    raise BridgeError("unsupported", "当前宿主不支持灵动岛")
