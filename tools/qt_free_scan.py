"""Qt 残留扫描门：交付源码树的 Qt 标识零命中（Qt 退场后的常驻守卫）。

扫描范围（交付面）：xccv/、tests/、tools/、scripts/、run.py、根目录 bat、
xccv/webapp 的 src 与 e2e（构建产物 dist/ 与 Tauri target/gen 不在源码面）。
排除：
- 本地构建产物与运行期目录（不属交付源码面）；
- docs/（文档面）；
- 本扫描脚本自身（模式字面量自命中）。

命中即非零退出；--list 只打印命中不判失败（查看用）。

用法：python tools/qt_free_scan.py [--list]
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Qt 标识（大小写敏感；含运行期标识与遗留协议/文件形态）
PATTERN = re.compile(
    r"PyQt5|PySide2|PySide6|PyQt6|QtWebEngine|qtawesome|pyqtgraph"
    r"|QWebChannel|QWebEngineView|qrc:/|QApplication|QObject|QThread"
    r"|QFileDialog|QMainWindow")
EXTS = (".py", ".html", ".js", ".mjs", ".cjs", ".ts", ".tsx",
        ".json", ".css", ".qss", ".toml", ".bat", ".yml")

# 交付面根：目录 + 根文件（pyproject.toml = wheel 构建入口）
SCAN_DIRS = ("xccv", "tests", "tools", "scripts")
SCAN_ROOT_FILES = ("run.py", "run_main.bat", "install.bat", "pyproject.toml")
WEBAPP_DIRS = ("xccv/webapp/src", "xccv/webapp/e2e")
WEBAPP_FILES = ("xccv/webapp/package.json", "xccv/webapp/vite.config.ts",
                "xccv/webapp/eslint.config.js", "xccv/webapp/playwright.config.ts")

EXCLUDED_DIR_NAMES = {"__pycache__", "node_modules", "target", "dist",
                      "gen", "testdata", "flow_templates"}
# 扫描脚本自身含模式字面量（自命中排除）。
EXCLUDED_FILES = {"tools/qt_free_scan.py"}


def iter_files():
    seen = set()
    for rel in SCAN_DIRS + WEBAPP_DIRS:
        base = ROOT / rel
        if not base.is_dir():
            continue
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in EXCLUDED_DIR_NAMES]
            for f in files:
                if f.endswith(EXTS):
                    p = Path(dirpath) / f
                    if p not in seen and p.relative_to(ROOT).as_posix() not in EXCLUDED_FILES:
                        seen.add(p)
                        yield p
    for rel in SCAN_ROOT_FILES + WEBAPP_FILES:
        p = ROOT / rel
        if p.is_file() and p not in seen and rel not in EXCLUDED_FILES:
            seen.add(p)
            yield p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true", dest="list_hits",
                    help="只打印命中与统计，不判失败")
    args = ap.parse_args()

    hits: list[str] = []
    scanned = 0
    for p in iter_files():
        rel = p.relative_to(ROOT).as_posix()
        scanned += 1
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if PATTERN.search(line):
                hits.append(f"{rel}:{i}: {line.strip()[:140]}")

    print(f"qt-free-scan: scanned {scanned} files, hits {len(hits)}")
    for h in hits:
        print("  ", h)
    if args.list_hits:
        return 0
    if hits:
        print("qt-free-scan: FAIL（交付源码树存在 Qt 残留）")
        return 1
    print("qt-free-scan: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
