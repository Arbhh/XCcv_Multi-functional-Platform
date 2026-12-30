#!/usr/bin/env python3
"""Pack a Linux x86_64 source release (source tree + prebuilt shell binaries).

Usage:
  python tools/pack_linux_release.py [--root DIR] [--shells-dir DIR] [--out DIR]
                                    [--name PREFIX] [--verify-only ARCHIVE]

The member whitelist mirrors the repository .gitignore release whitelist:
root release files, xccv/, tests/, tools/, licenses/, .github/, scripts/*
(.bat + .sh + xccv.desktop) and docs user-facing files. Runtime/build
directories, caches, weights and node_modules are excluded. The ten desktop
shell binaries are placed under xccv/webapp/src-tauri/target/release/ so the
extracted tree is ready to run (run_main.sh / scripts/run_*.sh).

Output: <out>/XCcv-Platform-src-<version>-linux-x86_64.tar.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import re
import tarfile
from pathlib import Path

TOP = "XCcv-Multi-functional-Platform"
SHELL_BINS = (
    "XCcv", "XCcvDeploy", "XCcvModelLoad", "XCcvCSharp", "XCcvFlow",
    "XCcvAnnotation", "XCcvTraining", "XCcvTesting", "XCcvTools",
    "XCcvDefectGen",
)
SKIP_DIRS = {
    "__pycache__", "node_modules", "dist", "target", ".ruff_cache",
    ".mypy_cache", ".pytest_cache", "platform_data", "playwright-report",
    "test-results", ".git", "testdata", "traintest",
}
SKIP_SUFFIXES = (".pyc", ".pyo", ".pt", ".pth", ".onnx", ".engine",
                 ".ovir", ".xva", ".xcs", ".log", ".env", ".bak", ".orig",
                 ".tmp", ".swp", ".swo", ".pem", ".key")
WEIGHTS_KEEP = {"download_weights.py", "ensure_weight.py",
                "ensure_family_weights.py", "__init__.py"}


def _is_junk_name(name: str) -> bool:
    low = name.lower()
    return (name.startswith(".") or name.endswith("~")
            or low.endswith((".log", ".env", ".bak", ".orig", ".tmp",
                             ".swp", ".swo", ".pem", ".key"))
            or low.startswith(".env"))


def repo_version(root: Path) -> str:
    text = (root / "xccv" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    if not m:
        raise SystemExit("cannot read __version__ from xccv/__init__.py")
    return m.group(1)


def whitelist(root: Path) -> tuple[list[str], list[str], set[str]]:
    """Return (root entries, nested whitelisted paths, restricted dirs).

    A root directory whose whole content is ignored (`docs/*`, `scripts/*`)
    is only walked through its explicit nested whitelist entries.
    """
    roots: list[str] = []
    nested: list[str] = []
    restricted: set[str] = set()
    for raw in (root / ".gitignore").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.endswith("/*") and not line.startswith("!"):
            restricted.add(line[:-2].strip("/"))
            continue
        if not line.startswith("!/"):
            continue
        rel = line[2:].strip().rstrip("/")
        if not rel:
            continue
        if "/" in rel:
            nested.append(rel)
        else:
            roots.append(rel)
    return roots, nested, restricted


def iter_source_files(root: Path) -> list[Path]:
    roots, nested, restricted = whitelist(root)
    files: list[Path] = []
    seen: set[Path] = set()

    def add(p: Path) -> None:
        if p.is_file() and p not in seen:
            seen.add(p)
            files.append(p)

    def walk_dir(base: Path) -> None:
        for dp, dn, fn in os.walk(base):
            dn[:] = [d for d in dn if d not in SKIP_DIRS
                     and not d.startswith(".")]
            for f in sorted(fn):
                if _is_junk_name(f):
                    continue
                p = Path(dp) / f
                rel = p.relative_to(root).as_posix()
                in_weights = "/xccv/engine/weights/" in "/" + rel
                if in_weights and p.name not in WEIGHTS_KEEP:
                    continue
                if not in_weights and p.suffix.lower() in SKIP_SUFFIXES:
                    continue
                add(p)

    for entry in roots:
        if entry in restricted:
            continue
        p = root / entry
        if p.is_dir():
            walk_dir(p)
        elif p.is_file():
            add(p)

    for entry in nested:
        p = root / entry
        if p.is_dir():
            walk_dir(p)
        elif p.is_file():
            add(p)

    # docs user-facing entries are covered by nested whitelist; scripts too.
    return sorted(files)


def shell_binaries(shells_dir: Path) -> list[tuple[Path, str]]:
    out = []
    for name in SHELL_BINS:
        p = shells_dir / name
        if not p.is_file():
            raise SystemExit(f"missing shell binary: {p}")
        out.append((p, f"xccv/webapp/src-tauri/target/release/{name}"))
    return out


def add_bytes(tar: tarfile.TarFile, arcname: str, data: bytes, mode: int) -> None:
    info = tarfile.TarInfo(arcname)
    info.size = len(data)
    info.mode = mode
    info.mtime = 0
    tar.addfile(info, io.BytesIO(data))


def build(root: Path, shells_dir: Path, out_dir: Path) -> Path:
    version = repo_version(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"XCcv-Platform-src-{version}-linux-x86_64.tar.gz"
    files = iter_source_files(root)
    bins = shell_binaries(shells_dir)
    count = 0
    # gzip 头 mtime=0：同输入产物字节可复现（旧实现写入当前时间）
    with open(archive, "wb") as raw, \
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w",
                         format=tarfile.PAX_FORMAT) as tar:
        for p in files:
            rel = p.relative_to(root).as_posix()
            data = p.read_bytes()
            mode = 0o755 if rel.endswith(".sh") else 0o644
            add_bytes(tar, f"{TOP}/{rel}", data, mode)
            count += 1
        for p, rel in bins:
            add_bytes(tar, f"{TOP}/{rel}", p.read_bytes(), 0o755)
            count += 1
    print(f"packed {count} members -> {archive} ({archive.stat().st_size} bytes)")
    return archive


def verify(archive: Path) -> int:
    problems: list[str] = []
    names: set[str] = set()
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            names.add(m.name)
            if "__pycache__" in m.name or m.name.endswith(".pyc"):
                problems.append(f"cache member leaked: {m.name}")
            if m.isfile() and m.name.endswith((".sh", ".desktop")):
                data = tar.extractfile(m).read()
                if b"\r" in data:
                    problems.append(f"CR in shell script: {m.name}")
                if m.name.endswith(".sh") and not (m.mode & 0o111):
                    problems.append(f"shell script not executable: {m.name}")
            if m.isfile() and m.name.endswith(".sh"):
                try:
                    tar.extractfile(m).read().decode("ascii")
                except UnicodeDecodeError:
                    problems.append(f"non-ASCII shell script: {m.name}")
    for name in SHELL_BINS:
        arc = f"{TOP}/xccv/webapp/src-tauri/target/release/{name}"
        if arc not in names:
            problems.append(f"missing shell binary: {name}")
    for req in ("install.sh", "run_main.sh", "scripts/xccv.desktop",
                "xccv/service/install_service.sh",
                "xccv/service/xccv-inference.service",
                "LICENSE", "README.md", "requirements.txt", "constraints.txt",
                "pyproject.toml", "install.bat"):
        arc = f"{TOP}/{req}"
        if arc not in names:
            problems.append(f"missing required file: {req}")
    for n in names:
        base = n.rsplit("/", 1)[-1]
        low = base.lower()
        if (low.startswith(".env") or base.endswith("~")
                or low.endswith((".log", ".bak", ".orig", ".tmp", ".swp",
                                 ".swo", ".pem", ".key"))):
            problems.append(f"junk file leaked: {n}")
    if problems:
        print("verify FAIL:")
        for p in problems:
            print("  -", p)
        return 1
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    print(f"verify PASS: {len(names)} members, sha256 {digest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    root_default = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(root_default))
    ap.add_argument("--shells-dir", default="")
    ap.add_argument("--out", default=str(root_default.parent))
    ap.add_argument("--verify-only", default="")
    args = ap.parse_args(argv)

    if args.verify_only:
        return verify(Path(args.verify_only))

    root = Path(args.root).resolve()
    shells_dir = (Path(args.shells_dir).resolve() if args.shells_dir
                  else root / "xccv" / "webapp" / "src-tauri" / "target" / "release")
    archive = build(root, shells_dir, Path(args.out).resolve())
    return verify(archive)


if __name__ == "__main__":
    raise SystemExit(main())
