"""构建发布产物：sdist + wheel，并跑内容断言门与 sha256（单一发行包口径）。

流程（与 CI build-wheels job 同口径）：
1. 清理 xccv 下的 __pycache__（排除面外的缓存不得混入产物）；
2. **sdist 从暂存树构建**：把 sdist 配置的包含面（xccv 去前端构建树与
   权重/测试数据、根文档与依赖清单）复制到临时暂存目录后再
   ``python -m build --sdist``——开发机 webapp/node_modules 的 pnpm 目录
   连接点会让 hatchling 的 sdist 目录遍历成环，故由暂存树物理排除；
   CI 干净检出下暂存复制为近零开销，两端产物一致（内容断言门背书）；
3. wheel **由该 sdist 复构建**（``python -m build --wheel <sdist>``）——
   同时验证 sdist 完整性；
4. ``tools/check_wheel_contents.py`` 全量断言；
5. 输出各产物 sha256 清单。

用法：python tools/build_wheels.py [-o dist]
需要构建环境已安装 build 与 hatchling（主包 dev extra 已含）。
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# sdist 暂存排除面（与 pyproject sdist exclude 同口径；物理排除 pnpm 目录
# 连接点与 Tauri 构建产物，产物一致性由 tools/check_wheel_contents.py 断言）
STAGE_EXCLUDE_DIRS = {"__pycache__", "node_modules", "target", "dist",
                      "src-tauri", "playwright-report", "test-results",
                      "testdata", ".idea"}
SDIST_ROOT_FILES = ("README.md", "README_EN.md", "LICENSE", "CHANGELOG.md",
                    "CHANGELOG_EN.md", "SECURITY.md", "SECURITY_EN.md",
                    "requirements.txt", "constraints.txt", "pyproject.toml")
# xccv/webapp 顶层只保留 locales（语言包随 sdist 供 wheel 复构建）
WEBAPP_KEEP = {"locales"}
# 开发机未跟踪的临时/密钥/日志类文件（不依赖 VCS 的零容忍排除面）
JUNK_SUFFIXES = (".log", ".env", ".bak", ".orig", ".tmp", ".swp", ".swo",
                 ".pem", ".key", ".pyo", ".pyc")


def _is_junk(name: str) -> bool:
    low = name.lower()
    return (name.startswith(".") or name.endswith("~")
            or low.endswith(JUNK_SUFFIXES) or low.startswith(".env"))


def _git_tracked(rel: str) -> set[str] | None:
    """git 仓库内只取受控文件（未跟踪的 .env/.log 等永不进发布物）。"""
    try:
        r = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z", "--", rel],
            capture_output=True, check=False, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return {p.decode("utf-8", "surrogateescape")
            for p in r.stdout.split(b"\0") if p}


def clean_pycache() -> None:
    removed = 0
    for p in (ROOT / "xccv").rglob("__pycache__"):
        shutil.rmtree(p, ignore_errors=True)
        removed += 1
    print(f"已清理 __pycache__ ×{removed}（xccv）")


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print("$ " + subprocess.list2cmdline(cmd))
    r = subprocess.run(cmd, check=False, cwd=str(cwd or ROOT))
    if r.returncode != 0:
        raise SystemExit(f"命令失败（exit {r.returncode}）：{cmd}")


def _stage_tree(stage: Path) -> None:
    """组装 sdist 暂存树（xccv 精选面 + 根文件）。

    暂存树不含 .git，hatchling 不会再按 .gitignore 过滤：git 仓库内按
    ls-files 只取受控文件；无 git 时按目录遍历并零容忍排除点文件/日志/
    环境/备份类文件（旧实现会把开发机未跟踪的 .env/.log 打进 sdist+wheel）。
    """
    tracked = _git_tracked("xccv")
    if tracked is not None:
        for rel in sorted(tracked):
            parts = rel.split("/")
            if any(p in STAGE_EXCLUDE_DIRS for p in parts):
                continue
            if len(parts) >= 3 and parts[1] == "webapp" \
                    and parts[2] not in WEBAPP_KEEP:
                continue
            if _is_junk(parts[-1]):
                continue
            src = ROOT / rel
            if src.is_file():
                dst = stage / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    else:
        def ignore(_dir, names):
            return {n for n in names if n in STAGE_EXCLUDE_DIRS or _is_junk(n)}

        shutil.copytree(ROOT / "xccv", stage / "xccv", ignore=ignore,
                        dirs_exist_ok=True)
        # webapp 只保留 locales（复制时 ignore 掉其余顶层）
        webapp = stage / "xccv" / "webapp"
        if webapp.is_dir():
            for name in list(webapp.iterdir()):
                if name.name not in WEBAPP_KEEP:
                    if name.is_dir():
                        shutil.rmtree(name, ignore_errors=True)
                    else:
                        name.unlink()
    for rel in SDIST_ROOT_FILES:
        shutil.copy2(ROOT / rel, stage / rel)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--outdir", default="dist",
                        help="产物输出目录（默认 dist/）")
    args = parser.parse_args(argv[1:])
    outdir = ROOT / args.outdir
    py = sys.executable
    outdir.mkdir(parents=True, exist_ok=True)
    # 清掉旧产物（内容断言门只认本次产物，陈旧 wheel 不得混入）
    for old in list(outdir.glob("xccv*.whl")) + list(outdir.glob("xccv*.tar.gz")):
        old.unlink()
        print(f"已清除旧产物 {old.name}")

    clean_pycache()
    with tempfile.TemporaryDirectory(prefix="xccv_sdist_stage_") as td:
        stage = Path(td) / "stage"
        _stage_tree(stage)
        print("sdist 暂存树就绪（xccv 精选面 + 根文件）")
        _run([py, "-m", "build", "--sdist", "--no-isolation",
              "--outdir", str(outdir)], cwd=stage)
    sdists = sorted(outdir.glob("xccv-*.tar.gz"))
    if not sdists:
        raise SystemExit("sdist 构建未产出")
    # wheel 由 sdist 复构建：同时验证 sdist 完整性
    _run([py, "-m", "build", "--wheel", "--no-isolation",
          "--outdir", str(outdir), str(sdists[-1])])

    artifacts = sorted(outdir.glob("*.whl")) + sorted(outdir.glob("*.tar.gz"))
    if not artifacts:
        raise SystemExit("构建未产出任何产物")
    _run([py, str(ROOT / "tools" / "check_wheel_contents.py"),
          *[str(a) for a in artifacts]])
    print()
    print("== sha256 ==")
    lines = []
    for a in artifacts:
        digest = hashlib.sha256(a.read_bytes()).hexdigest()
        line = f"{digest}  {a.name}"
        lines.append(line)
        print(f"{digest}  {a.name}  ({a.stat().st_size:,} B)")
    (outdir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n",
                                           encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
