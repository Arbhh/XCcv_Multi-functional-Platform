"""版本单源同步：xccv/__init__.py::__version__ → 全平台载体。

载体清单：
- xccv/webapp/src/bridge/mock/index.ts（``<ver>-mock``）；
- 十平台 xccv/webapp/src-tauri/apps/*/tauri.conf.json（version 字段）；
- 十平台 xccv/webapp/src-tauri/apps/*/Cargo.toml（[package].version）；
- xccv/webapp/src-tauri/Cargo.toml（xccv-shell 工作区根 [package].version）；
- xccv/webapp/src-tauri/Cargo.lock（xccv-shell + 十个 xccv-app-* 本地包）。
pyproject 的版本由 hatchling 动态读取源文件，无需同步；xccv/webapp/package.json
的 version 为占位（前端不发布到 npm），不参与同步。

用法：
  python tools/sync_version.py --check      # 只校验（CI/doc_reconcile 口径）
  python tools/sync_version.py              # 把全部载体同步为源版本
  python tools/sync_version.py --set 0.9.0  # 改源版本并同步全部载体
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAURI = ROOT / "xccv" / "webapp" / "src-tauri"
LOCK_LOCAL_PKGS = ("xccv-shell", "xccv-app-annotation", "xccv-app-csharp-test",
                   "xccv-app-defectgen", "xccv-app-deploy", "xccv-app-flow",
                   "xccv-app-main", "xccv-app-model-load", "xccv-app-testing",
                   "xccv-app-tools", "xccv-app-training")


def source_version() -> str:
    init = (ROOT / "xccv" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', init, re.M)
    if not m:
        raise SystemExit("无法从 xccv/__init__.py 读取 __version__")
    return m.group(1)


def _rewrite(path: Path, text: str, note: str) -> bool:
    if text == path.read_text(encoding="utf-8"):
        return False
    path.write_text(text, encoding="utf-8", newline="")
    print(f"  [同步] {path.relative_to(ROOT).as_posix()}（{note}）")
    return True


def sync_mock(ver: str, *, check: bool) -> str | None:
    path = ROOT / "xccv" / "webapp" / "src" / "bridge" / "mock" / "index.ts"
    text = path.read_text(encoding="utf-8")
    new = re.sub(r"['\"]\d+\.\d+\.\d+-mock['\"]", f"'{ver}-mock'", text)
    if new == text:
        return None if re.search(rf"['\"]{re.escape(ver)}-mock['\"]", text) else \
            f"mock 版本不是 {ver}-mock"
    if check:
        return f"mock 版本漂移（应为 {ver}-mock）"
    _rewrite(path, new, f"{ver}-mock")
    return None


def sync_tauri_conf(ver: str, *, check: bool) -> list[str]:
    drift: list[str] = []
    for conf in sorted((TAURI / "apps").glob("*/tauri.conf.json")):
        text = conf.read_text(encoding="utf-8")
        pat = re.compile(r'("version"\s*:\s*")\d+\.\d+\.\d+(")')
        hits = pat.findall(text)
        if not hits:
            drift.append(f"{conf.parent.name}/tauri.conf.json 无 version 字段")
            continue
        new = pat.sub(rf"\g<1>{ver}\g<2>", text)
        if new == text:
            continue
        if check:
            drift.append(f"{conf.parent.name}/tauri.conf.json 版本漂移")
            continue
        _rewrite(conf, new, ver)
    return drift


def sync_cargo_toml(ver: str, *, check: bool) -> list[str]:
    drift: list[str] = []
    targets = [TAURI / "Cargo.toml"] + sorted((TAURI / "apps").glob("*/Cargo.toml"))
    for cargo in targets:
        text = cargo.read_text(encoding="utf-8")
        m = re.search(r'(?ms)^\[package\]\s*\n(.*?)(?=^\[|\Z)', text)
        if not m:
            drift.append(f"{cargo.parent.name}/Cargo.toml 缺 [package] 段")
            continue
        block = m.group(1)
        pat = re.compile(r'(?m)^version = "\d+\.\d+\.\d+"$')
        if not pat.search(block):
            drift.append(f"{cargo.parent.name}/Cargo.toml 无 [package].version")
            continue
        new_block = pat.sub(f'version = "{ver}"', block)
        new = text[:m.start(1)] + new_block + text[m.end(1):]
        if new == text:
            continue
        if check:
            drift.append(f"{cargo.parent.name}/Cargo.toml 版本漂移")
            continue
        _rewrite(cargo, new, ver)
    return drift


def sync_cargo_lock(ver: str, *, check: bool) -> list[str]:
    drift: list[str] = []
    path = TAURI / "Cargo.lock"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    current = ""
    changed = False
    found: set[str] = set()
    for i, line in enumerate(lines):
        nm = re.match(r'^name = "([^"]+)"', line)
        if nm:
            current = nm.group(1)
            continue
        vm = re.match(r'^version = "(\d+\.\d+\.\d+)"', line)
        if vm and current in LOCK_LOCAL_PKGS:
            found.add(current)
            if vm.group(1) == ver:
                continue
            if check:
                drift.append(f"Cargo.lock {current}={vm.group(1)}（应为 {ver}）")
                continue
            lines[i] = f'version = "{ver}"\r\n' if line.endswith("\r\n") \
                else f'version = "{ver}"\n'
            changed = True
    missing = sorted(set(LOCK_LOCAL_PKGS) - found)
    drift += [f"Cargo.lock 缺本地包 {m}" for m in missing]
    if changed and not check:
        _rewrite(path, "".join(lines), ver)
    return drift


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="只校验一致性，不修改文件")
    parser.add_argument("--set", dest="set_ver", default=None, metavar="X.Y.Z",
                        help="把源版本改为该值并同步全部载体")
    args = parser.parse_args(argv[1:])
    if args.set_ver:
        if not re.fullmatch(r"\d+\.\d+\.\d+", args.set_ver):
            parser.error("--set 需要 X.Y.Z 形式")
        init = ROOT / "xccv" / "__init__.py"
        text = init.read_text(encoding="utf-8")
        old = source_version()
        new = re.sub(rf'^__version__ = "{re.escape(old)}"$',
                     f'__version__ = "{args.set_ver}"', text, flags=re.M)
        if new == text:
            print(f"源版本已是 {old}")
        else:
            _rewrite(init, new, f"{old} → {args.set_ver}")
    ver = source_version()
    print(f"版本单源：xccv/__init__.py = {ver}（{'校验' if args.check else '同步'}）")
    drift: list[str] = []
    d = sync_mock(ver, check=args.check)
    if d:
        drift.append(d)
    drift += sync_tauri_conf(ver, check=args.check)
    drift += sync_cargo_toml(ver, check=args.check)
    drift += sync_cargo_lock(ver, check=args.check)
    if drift:
        for d in drift:
            print(f"  [漂移] {d}")
        print("版本一致性：" + ("存在漂移" if args.check else "已修复"))
        return 1 if args.check else 0
    print("版本一致性：全载体一致（mock + 10×tauri.conf + 11×Cargo）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
