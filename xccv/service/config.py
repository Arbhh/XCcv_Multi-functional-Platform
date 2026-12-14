"""推理服务配置：platform_data/service/config.json（首次启动自动生成）。

预留更新接口：新增配置字段给默认值即可向后兼容（旧配置文件缺字段自动回退）。
"""

import json
import logging
import os
import secrets
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from ..app_paths import app_root

log = logging.getLogger(__name__)

SERVICE_DATA_DIR = app_root() / "platform_data" / "service"
CONFIG_PATH = SERVICE_DATA_DIR / "config.json"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8600
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class CorruptConfigError(RuntimeError, ValueError):
    """服务配置损坏（解析失败）：原文件已备份，拒绝启动防默认覆写。"""


@dataclass
class ServiceConfig:
    """服务运行配置（JSON 持久化；改 Key/端口后需重启服务生效）。"""

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    api_key: str = ""                       # 空 = 首次启动自动生成
    model_dirs: list[str] = field(default_factory=list)  # 路径白名单（跨机部署必填）
    allow_any_path: bool = True             # 仅回环绑定语义下放行任意本地路径
    max_loaded_models: int = 3              # LRU 驻留上限（超出自动卸载最久未用）
    queue_size: int = 8                     # 推理并发准入上限（超出返回 429）
    queue_wait_s: float = 2.0               # 请求准入有界等待秒数（0=立即 429）
    infer_wait_s: float = 30.0              # 模型/流程 GPU 串行锁有界等待（超时 429）
    infer_conf: float = 0.25                # 默认置信度（调用方可按请求覆盖）
    infer_iou: float = 0.20                 # 默认 IOU（全平台统一 0.2）
    timing_enabled: bool = True             # 响应头 X-XCcv-Timing 分段耗时
    max_infer_side: int = 0                 # 推理降采样边长上限（0=按模型 meta 自适应）
    min_loaded_models: list[str] = field(default_factory=list)  # 启动即预载的模型路径
    access_log: bool = False                # uvicorn 访问日志（高频调用建议关）
    log_level: str = "info"                 # uvicorn 日志级别
    max_batch: int = 32                     # 批量推理单请求张数上限（超出 400）
    max_upload_mb: float = 100.0            # 单请求体体积上限 MB（超出 413）
    max_pixels: int = 50_000_000            # 单图像素上限 w*h（超出 413）
    metrics_key: str = ""                   # /metrics 只读凭据（空=首次启动自动生成）
    health_detail: str = "auto"             # /v1/health 详情分级：auto/full/minimal
    health_require_key: bool = False        # True 时健康检查也需凭据（探活方须带 Key）
    ws_max_frame_mb: float = 64.0           # WS 单帧体积上限 MB（超出断连 1009；0=不限）
    ws_rate_limit: int = 60                 # WS 单连接每秒帧数上限（超出断连 1013；0=不限）
    trusted_proxies: list[str] = field(default_factory=lambda: ["127.0.0.1/32", "::1/128"])
    # 可信代理 CIDR：仅当 TCP 对端命中时才采信 X-Forwarded-For 判定实际客户端
    # （脱敏/?api_key=/health 分级全按"实际客户端"口径；同机 nginx 反代默认覆盖）
    debug_paths: bool = False               # True 时流程结果回真实 source.path（调试用）

    def __post_init__(self):
        # 非回环绑定强制收口：必须白名单 + 关闭任意路径放行（安全红线）
        if self.host not in _LOOPBACK_HOSTS:
            self.allow_any_path = False


_STR_FIELDS = ("host", "log_level", "api_key", "metrics_key")
_STR_LIST_FIELDS = ("model_dirs", "min_loaded_models", "trusted_proxies")
_BOOL_FIELDS = ("allow_any_path", "timing_enabled", "access_log",
                "health_require_key", "debug_paths")
_HEALTH_DETAILS = ("auto", "full", "minimal")


def _field_valid(f: str, v) -> bool:
    """字段级类型/范围校验（load_config 逐项把关；坏值回退默认不静默写入）。"""
    if f == "health_detail":
        return isinstance(v, str) and v in _HEALTH_DETAILS
    if f in _STR_FIELDS:
        return isinstance(v, str)
    if f in _STR_LIST_FIELDS:
        return isinstance(v, list) and all(isinstance(x, str) for x in v)
    if f in _BOOL_FIELDS:
        return isinstance(v, bool)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    checks = {"port": lambda x: 1 <= x <= 65535,
              "max_loaded_models": lambda x: x >= 1,
              "queue_size": lambda x: x >= 1,
              "queue_wait_s": lambda x: x >= 0,
              "infer_wait_s": lambda x: x >= 0,
              "infer_conf": lambda x: 0.0 <= x <= 1.0,
              "infer_iou": lambda x: 0.0 <= x <= 1.0,
              "max_infer_side": lambda x: x >= 0,
              "max_batch": lambda x: x >= 1,
              "max_upload_mb": lambda x: x > 0,
              "max_pixels": lambda x: x > 0,
              "ws_max_frame_mb": lambda x: x >= 0,
              "ws_rate_limit": lambda x: x >= 0}
    chk = checks.get(f)
    return chk(v) if chk else True


def _backup_corrupt_and_raise(raw: str, cause: Exception) -> "CorruptConfigError":
    """备份损坏的配置原文件（.corrupt-<时间戳>）并构造拒绝启动错误。"""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = CONFIG_PATH.with_name(f"{CONFIG_PATH.name}.corrupt-{stamp}")
    try:
        shutil.copyfile(CONFIG_PATH, backup)
    except OSError:
        backup = CONFIG_PATH.with_name(f"{CONFIG_PATH.name}.corrupt-{stamp}.bak")
        backup.write_text(raw, encoding="utf-8")
    return CorruptConfigError(
        f"服务配置损坏，已拒绝启动以保护数据：{CONFIG_PATH}\n"
        f"原因：{cause}\n原文件已备份为：{backup}\n"
        "请修复该文件，或删除后重启（将自动生成默认配置）。")


_FIELDS = ("host", "port", "api_key", "model_dirs", "allow_any_path",
           "max_loaded_models", "queue_size", "queue_wait_s", "infer_wait_s",
           "infer_conf", "infer_iou",
           "timing_enabled", "max_infer_side", "min_loaded_models",
           "access_log", "log_level", "max_batch", "max_upload_mb",
           "max_pixels", "metrics_key", "health_detail", "health_require_key",
           "ws_max_frame_mb", "ws_rate_limit", "trusted_proxies", "debug_paths")


def load_config() -> ServiceConfig:
    """读取配置；缺文件生成含随机 Key 的默认配置。

    解析失败（JSON 损坏/顶层非对象）：原文件备份为 config.json.corrupt-<时间戳>
    并拒绝启动（抛 CorruptConfigError）——防止坏配置被默认值整体覆写丢数据。
    字段级类型/范围校验：坏字段回退默认并记日志；缺 Key 只追加密钥字段，
    不整体覆写既有配置。
    """
    raw: str | None = None
    try:
        raw = CONFIG_PATH.read_text(encoding="utf-8")
    except OSError:
        raw = None  # 缺文件=首次启动
    data: dict = {}
    if raw is not None:
        try:
            data = json.loads(raw)
        except ValueError as e:
            raise _backup_corrupt_and_raise(raw, e) from e
        if not isinstance(data, dict):
            raise _backup_corrupt_and_raise(
                raw, TypeError(f"顶层必须是 JSON 对象，实际为 "
                               f"{type(data).__name__}"))
    cfg = ServiceConfig()
    for f in _FIELDS:
        if f in data:
            if _field_valid(f, data[f]):
                setattr(cfg, f, data[f])
            else:
                log.warning("配置字段 %s 值无效（%r），已回退默认",
                            f, str(data[f])[:60])
    cfg.__post_init__()
    if not cfg.api_key or not cfg.metrics_key:
        if not cfg.api_key:
            cfg.api_key = generate_api_key()
        if not cfg.metrics_key:
            cfg.metrics_key = generate_api_key()
        if data:
            # 既有配置缺 Key：只追加密钥字段（不整体覆写，保留其余原始内容）
            data["api_key"] = cfg.api_key
            data["metrics_key"] = cfg.metrics_key
            _atomic_write_json(data)
        else:
            save_config(cfg)
    return cfg


def save_config(cfg: ServiceConfig) -> None:
    """原子写：先落临时文件再 os.replace——读侧（load_config/服务启动）永不
    见到半截 JSON（GUI 与服务双写竞态下尤其重要）。"""
    _atomic_write_json(asdict(cfg))


def _atomic_write_json(obj: dict) -> None:
    SERVICE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    os.replace(tmp, CONFIG_PATH)
    tighten_file_acl(CONFIG_PATH)


def generate_api_key() -> str:
    return secrets.token_hex(16)


def tighten_file_acl(path: Path) -> bool:
    """密钥落盘文件权限收紧：去掉 ACL 继承，仅保留当前用户/SYSTEM/管理员组。

    Windows icacls 实现；非 Windows 或命令不可用返回 False（尽力而为不阻断，
    跨机部署的强约束由 TLS/反代文档另行交代）。
    """
    if os.name != "nt":
        return False
    try:
        import subprocess

        def _out(proc) -> str:
            raw = proc.stdout or b""
            for enc in ("utf-8", "mbcs"):
                try:
                    return raw.decode(enc).strip()
                except (UnicodeDecodeError, LookupError):
                    continue
            return ""

        who = _out(subprocess.run(["whoami"], capture_output=True, timeout=5))
        if not who:
            return False
        r = subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r",
             f"{who}:F", "*S-1-5-18:F", "*S-1-5-32-544:F"],
            capture_output=True, timeout=15)
        if r.returncode != 0:
            log.debug("ACL 收紧未生效: %s",
                      (r.stderr or b"").decode("utf-8", "ignore").strip()[:120])
        return r.returncode == 0
    except Exception:
        log.debug("ACL 收紧失败（跳过）", exc_info=True)
        return False


