"""``xccv`` 命令行入口（pip 形态）。

子命令：version / doctor / service / bridge / shell。
桌面界面仍由发布包预编译 Tauri 壳（或源码树 `run.py`）承载；本 CLI 面向
pip 安装形态的引擎、推理服务、无头桥宿主与命令行诊断。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _cmd_version() -> int:
    from . import __version__

    print(f"xccv {__version__}")
    return 0


def _cmd_doctor() -> int:
    from .doctor import collect_doctor

    lines, core_ok = collect_doctor()
    for line in lines:
        print(line)
    return 0 if core_ok else 1


def _cmd_service(argv: list[str]) -> int:
    try:
        from .service.main import main as service_main
    except ModuleNotFoundError as e:
        print(f"缺少推理服务依赖：{e}（请安装 xccv[web]）", file=sys.stderr)
        return 1
    service_main(argv)
    return 0


def _cmd_bridge(argv: list[str]) -> int:
    try:
        from .bridge.ws_server import main as bridge_main
    except ModuleNotFoundError as e:
        print(f"缺少桥运行依赖：{e}（请安装 xccv[web]）", file=sys.stderr)
        return 1
    return int(bridge_main(argv) or 0)


def _cmd_shell(args) -> int:
    from . import app_paths, entrypoints

    key = entrypoints.SHELL_PLATFORMS.get(args.platform, args.platform)
    cwd = Path.cwd()
    exe = entrypoints.resolve_shell_exe(key, root=cwd)
    if not exe:
        exe = entrypoints.resolve_shell_exe(key, root=app_paths.app_root())
    if not exe:
        print(
            "未找到平台桌面壳可执行文件；请使用发布包、在源码树构建壳，"
            "或设置 XCCV_SHELL_EXE 指向 XCcv*.exe",
            file=sys.stderr,
        )
        return 1
    return subprocess.call([exe, *args.extra], cwd=str(Path(exe).parent),
                           close_fds=True)


def build_parser() -> argparse.ArgumentParser:
    from . import __version__

    parser = argparse.ArgumentParser(prog="xccv", description="XCcv 命令行工具")
    parser.add_argument("--version", action="version", version=f"xccv {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("version", help="打印版本")
    sub.add_parser("doctor", help="运行环境与依赖体检")
    svc = sub.add_parser("service", help="启动推理服务（xccv.service.main）")
    svc.add_argument("--host", default=None)
    svc.add_argument("--port", type=int, default=None)
    br = sub.add_parser("bridge", help="启动回环无头桥宿主（xccv.bridge.ws_server）")
    br.add_argument("--key", default="")
    br.add_argument("--port", type=int, default=None)
    br.add_argument("--state-file", default="")
    br.add_argument("--no-log", action="store_true")
    br.add_argument("--exit-on-stdin-eof", action="store_true")
    br.add_argument("--allow-origin", action="append", default=[])
    sh = sub.add_parser("shell", help="启动平台桌面壳（开发树/发布包）")
    sh.add_argument("platform", help="平台键（main/deploy/training/...）")
    sh.add_argument("extra", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "version":
        return _cmd_version()
    if args.command == "doctor":
        return _cmd_doctor()
    if args.command == "service":
        rest: list[str] = []
        if args.host is not None:
            rest += ["--host", args.host]
        if args.port is not None:
            rest += ["--port", str(args.port)]
        return _cmd_service(rest)
    if args.command == "bridge":
        rest = []
        if args.key:
            rest += ["--key", args.key]
        if args.port is not None:
            rest += ["--port", str(args.port)]
        if args.state_file:
            rest += ["--state-file", args.state_file]
        if args.no_log:
            rest.append("--no-log")
        if args.exit_on_stdin_eof:
            rest.append("--exit-on-stdin-eof")
        for origin in args.allow_origin:
            rest += ["--allow-origin", origin]
        return _cmd_bridge(rest)
    if args.command == "shell":
        return _cmd_shell(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
