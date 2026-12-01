"""策略 lint：仓库级字样/写法清零锁（CI 与本地共用）。

四类策略，违反任一即非零退出：
1. 平台代码旧工具字样零残留（xccv/ 与 tests/ 的 .py/.html/.js/.qss，含注释）；
2. 文字按钮禁 setFixedWidth（字号放大后固定宽度必裁切，面板容器不受限）；
3. xccv 内禁裸 `import sip`（一律经 xccv/qt_sip 统一出口）；
4. C# Demo 与部署页启动器的密钥只走环境变量/stdin，命令行不透传 "--key"。
"""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_legacy_wording() -> list[str]:
    pat = re.compile("DL" + "CV", re.IGNORECASE)   # 拼接书写：本文件自身不命中
    hits = []
    for start in ("xccv", "tests"):
        for dp, dn, fn in os.walk(ROOT / start):
            dn[:] = [d for d in dn if d not in ("__pycache__",)]
            for f in fn:
                if not f.endswith((".py", ".html", ".js", ".qss")):
                    continue
                text = (Path(dp) / f).read_text(encoding="utf-8",
                                                errors="ignore")
                for i, line in enumerate(text.splitlines(), 1):
                    if pat.search(line):
                        hits.append(f"{Path(dp, f).relative_to(ROOT)}:{i}")
    return [f"旧工具字样残留: {h}" for h in hits]


def check_button_fixed_width() -> list[str]:
    pat = re.compile(r"(\w+)\.setFixedWidth\(\s*\d+\s*\)")
    bad = []
    for py in (ROOT / "xccv").rglob("*.py"):
        for m in pat.finditer(py.read_text(encoding="utf-8")):
            var = m.group(1).lower()
            if any(tag in var for tag in ("btn", "button")):
                bad.append(f"{py.relative_to(ROOT)}: {m.group(0)}")
    return [f"文字按钮禁 setFixedWidth: {b}" for b in bad]


def check_bare_sip() -> list[str]:
    hits = []
    for p in (ROOT / "xccv").rglob("*.py"):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip() == "import sip":
                hits.append(f"{p.relative_to(ROOT)}:{i}")
    return [f"裸 import sip 残留（应走 xccv/qt_sip）: {h}" for h in hits]


def check_csharp_demo_key() -> list[str]:
    problems = []
    # 命令行不透传 "--key"：C# Demo 与部署页启动器两侧同口径
    for f in (ROOT / "xccv" / "service" / "csharp" / "Demo" / "XCcvDemo.cs",
              ROOT / "xccv" / "deploy_platform.py"):
        if f.is_file() and '"--key"' in f.read_text(encoding="utf-8"):
            problems.append(f"{f.relative_to(ROOT)}: 命令行透传 \"--key\"")
    cs = ROOT / "xccv" / "service" / "csharp" / "Demo" / "XCcvDemo.cs"
    if cs.is_file():
        text = cs.read_text(encoding="utf-8")
        if "XCCV_API_KEY" not in text:
            problems.append(f"{cs.relative_to(ROOT)}: 缺 XCCV_API_KEY 环境变量读取")
        if "IsInputRedirected" not in text:
            problems.append(f"{cs.relative_to(ROOT)}: 缺 IsInputRedirected stdin 口径")
    return problems


def main() -> int:
    problems = (check_legacy_wording() + check_button_fixed_width()
                + check_bare_sip() + check_csharp_demo_key())
    for p in problems:
        print("POLICY:", p)
    if problems:
        print(f"policy-lint: {len(problems)} 项违规")
        return 1
    print("policy-lint OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
