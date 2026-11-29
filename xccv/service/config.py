"""推理服务配置：platform_data/service/config.json（首次启动自动生成）。

预留更新接口：新增配置字段给默认值即可向后兼容（旧配置文件缺字段自动回退）。
"""

import json
import logging
import os
import secrets
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..app_paths import app_root

log = logging.getLogger(__name__)

SERVICE_DATA_DIR = app_root() / "platform_data" / "service"
CONFIG_PATH = SERVICE_DATA_DIR / "config.json"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8600
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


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
    infer_conf: float = 0.25                # 默认置信度（调用方可按请求覆盖）
    infer_iou: float = 0.20                 # 默认 IOU（V0.7.1 全平台统一 0.2）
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

    def __post_init__(self):
        # 非回环绑定强制收口：必须白名单 + 关闭任意路径放行（安全红线）
        if self.host not in _LOOPBACK_HOSTS:
            self.allow_any_path = False


def load_config() -> ServiceConfig:
    """读取配置（缺文件生成含随机 Key 的默认配置；坏字段逐项回退默认）。"""
    cfg = ServiceConfig()
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    for f in ("host", "port", "api_key", "model_dirs", "allow_any_path",
              "max_loaded_models", "queue_size", "infer_conf", "infer_iou",
              "timing_enabled", "max_infer_side", "min_loaded_models",
              "access_log", "log_level", "max_batch", "max_upload_mb",
              "max_pixels", "metrics_key", "health_detail", "health_require_key",
              "ws_max_frame_mb", "ws_rate_limit"):
        if f in data:
            try:
                setattr(cfg, f, data[f])
            except (TypeError, ValueError):
                pass  # 坏值回退默认（留痕）
    cfg.__post_init__()
    if not cfg.api_key or not cfg.metrics_key:
        if not cfg.api_key:
            cfg.api_key = generate_api_key()
        if not cfg.metrics_key:
            cfg.metrics_key = generate_api_key()
        save_config(cfg)
    return cfg


def save_config(cfg: ServiceConfig) -> None:
    """原子写：先落临时文件再 os.replace——读侧（load_config/服务启动）永不
    见到半截 JSON（GUI 与服务双写竞态下尤其重要）。"""
    SERVICE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(asdict(cfg), ensure_ascii=False, indent=1),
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


