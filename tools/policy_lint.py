"""策略 lint：仓库级字样/写法清零锁（CI 与本地共用）。

三类策略，违反任一即非零退出：
1. 平台代码旧工具字样零残留（xccv/ 与 tests/ 的 .py/.html/.js/.ts/.tsx/.qss，含注释）；
2. C# Demo 启动器的密钥只走环境变量/stdin，命令行不透传 "--key"；
3. 跨平台脚本与前端路径：*.sh / *.desktop 必须 LF 且为 ASCII；
   前端源码禁止用反斜杠拼路径（正则字面量除外）。
"""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_REGEX_PRECEDERS = set("(,=:[!&|?;+-*%~^")
_REGEX_KEYWORDS = ("return", "split", "replace", "replaceAll", "match",
                   "matchAll", "search", "test", "exec", "typeof", "case")


def _strip_js_regexes(line: str) -> str:
    """Replace JS regex literals with a placeholder (keeps other text)."""
    out = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "/" and i + 1 < n and line[i + 1] == "/":
            out.append(line[i:])
            break
        if ch == "/" and i + 1 < n and line[i + 1] != "*":
            prev = line[:i].rstrip()
            can_start = (
                not prev
                or prev[-1] in _REGEX_PRECEDERS
                or any(prev.endswith(kw) and
                       (len(prev) == len(kw)
                        or not (prev[-len(kw) - 1].isalnum()
                                or prev[-len(kw) - 1] == "_"))
                       for kw in _REGEX_KEYWORDS)
            )
            if can_start:
                j = i + 1
                in_class = False
                closed = False
                while j < n:
                    c = line[j]
                    if c == "\\":
                        j += 2
                        continue
                    if c == "[":
                        in_class = True
                    elif c == "]":
                        in_class = False
                    elif c == "/" and not in_class:
                        closed = True
                        break
                    j += 1
                if closed:
                    j += 1
                    while j < n and line[j].isalpha():
                        j += 1
                    out.append("/re/")
                    i = j
                    continue
        out.append(ch)
        i += 1
    return "".join(out)


def check_legacy_wording() -> list[str]:
    pat = re.compile("DL" + "CV", re.IGNORECASE)   # 拼接书写：本文件自身不命中
    hits = []
    for start in ("xccv", "tests"):
        for dp, dn, fn in os.walk(ROOT / start):
            dn[:] = [d for d in dn if d not in (
                "__pycache__", "node_modules", "dist", "playwright-report",
                "test-results")]
            for f in fn:
                if not f.endswith((".py", ".html", ".js", ".ts", ".tsx", ".qss")):
                    continue
                text = (Path(dp) / f).read_text(encoding="utf-8",
                                                errors="ignore")
                for i, line in enumerate(text.splitlines(), 1):
                    if pat.search(line):
                        hits.append(f"{Path(dp, f).relative_to(ROOT)}:{i}")
    return [f"旧工具字样残留: {h}" for h in hits]


def check_csharp_demo_key() -> list[str]:
    problems = []
    # 命令行不透传 "--key"：C# Demo 启动器侧同口径
    cs = ROOT / "xccv" / "service" / "csharp" / "Demo" / "XCcvDemo.cs"
    if cs.is_file():
        text = cs.read_text(encoding="utf-8")
        if '"--key"' in text:
            problems.append(f"{cs.relative_to(ROOT)}: 命令行透传 \"--key\"")
        if "XCCV_API_KEY" not in text:
            problems.append(f"{cs.relative_to(ROOT)}: 缺 XCCV_API_KEY 环境变量读取")
        if "IsInputRedirected" not in text:
            problems.append(f"{cs.relative_to(ROOT)}: 缺 IsInputRedirected stdin 口径")
    return problems


def check_shell_script_format() -> list[str]:
    """Linux 安装/启动脚本必须 LF 换行且纯 ASCII（CR 会让 bash 解释失败）。"""
    problems = []
    skip = {"node_modules", "venv", ".venv", "target", "__pycache__",
            "platform_data", "runs", "_backup", ".ruff_cache"}
    for dp, dn, fn in os.walk(ROOT):
        dn[:] = [d for d in dn if d not in skip]
        for f in fn:
            if not f.endswith((".sh", ".desktop")):
                continue
            path = Path(dp) / f
            raw = path.read_bytes()
            rel = path.relative_to(ROOT).as_posix()
            if b"\r" in raw:
                problems.append(f"换行符必须为 LF（不得含 CR）: {rel}")
            if f.endswith(".sh"):
                try:
                    raw.decode("ascii")
                except UnicodeDecodeError:
                    problems.append(
                        f"必须为纯 ASCII（避免编码/LANG 依赖）: {rel}")
    return problems


def check_webapp_backslash_paths() -> list[str]:
    """前端源码禁止用反斜杠拼路径（Linux 上 `\\` 不是路径分隔符）。"""
    problems = []
    src = ROOT / "xccv" / "webapp" / "src"
    if not src.is_dir():
        return problems
    for p in sorted(src.rglob("*")):
        if p.suffix not in (".ts", ".tsx") or not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for i, line in enumerate(text.splitlines(), 1):
            stripped = _strip_js_regexes(line)
            if "\\\\" in stripped:
                problems.append(
                    f"前端反斜杠拼路径（改用 / 或统一分隔符）: "
                    f"{p.relative_to(ROOT).as_posix()}:{i}")
    return problems


def main() -> int:
    problems = (check_legacy_wording() + check_csharp_demo_key()
                + check_shell_script_format()
                + check_webapp_backslash_paths())
    for p in problems:
        print("POLICY:", p)
    if problems:
        print(f"policy-lint: {len(problems)} 项违规")
        return 1
    print("policy-lint OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
