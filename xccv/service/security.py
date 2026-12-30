"""API Key 校验、模型路径白名单、跨机响应脱敏（服务端硬闸，全部在此收口）。"""

import hmac
import re
from pathlib import Path


class AuthError(Exception):
    """API Key 校验失败（→ 401）。"""


class PathNotAllowed(Exception):
    """模型/流程路径不在白名单（→ 403）。"""


def verify_key(provided: str | None, expected: str) -> bool:
    """常量时间比对；expected 为空表示服务未启用鉴权（不建议的调试形态）。"""
    if not expected:
        return True
    return hmac.compare_digest((provided or "").encode("utf-8"),
                               str(expected).encode("utf-8"))


# 绝对路径形态：盘符路径 / UNC / POSIX 常见根（用于跨机响应脱敏）。
# 盘符/UNC 跨空格续段仅当后续段仍含路径分隔符（"C:\Program Files\x"
# 此前只掩到空格前，尾段外泄）；普通词句不被误掩。POSIX 根补
# /usr /app /lib /media /proc。
_PATH_RES = (
    re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/][^\s\"'<>|：]+"
               r"(?:[ \t]+[^\s\"'<>|：]*[\\/][^\s\"'<>|：]+)*"),
    re.compile(r"\\\\[^\s\"'<>|：]+(?:[ \t]+[^\s\"'<>|：]*[\\/][^\s\"'<>|：]+)*"),
    re.compile(r"(?<![\w:])/(?:home|Users|root|tmp|var|opt|mnt|etc|srv|data"
               r"|usr|app|lib|media|proc)"
               r"(?:/[^\s\"'<>|：]+)*"),
)


def sanitize_error(msg: str) -> str:
    """跨机响应脱敏：服务端本地路径替换为 <path> 并截断（回环保持原文便于排障）。"""
    out = str(msg)
    for pat in _PATH_RES:
        out = pat.sub("<path>", out)
    return out[:300]


def ensure_path_allowed(path: str | Path, cfg) -> Path:
    """模型/流程文件路径白名单校验（C# 端永不直接读模型路径的屏障）。

    - allow_any_path=True（默认，仅回环部署）：放行本地任意路径；
    - 跨机部署（host 非 0.0.0.0 收口后）：只允许 model_dirs 下的路径。

    信任边界：本函数是路径类请求的**唯一白名单收口**（加载/流程/图片入口
    全部先经此校验），越界即抛 PathNotAllowed（→403）；响应侧对非回环客户端
    再经 sanitize_error 把盘符/UNC/POSIX 路径替换为 <path>，双保险。CodeQL
    的 path-injection 告警按此白名单语义评审。
    """
    p = Path(path)
    if cfg.allow_any_path:
        return p
    resolved = p.resolve()
    for d in cfg.model_dirs or []:
        try:
            resolved.relative_to(Path(d).resolve())
            return p
        except ValueError:
            continue
    raise PathNotAllowed(
        f"路径不在白名单内：{p}（允许目录：{cfg.model_dirs or '（未配置）'}）")

