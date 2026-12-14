"""策略 lint：仓库级字样/写法清零锁（CI 与本地共用）。

五类策略，违反任一即非零退出：
1. 平台代码旧工具字样零残留（xccv/ 与 tests/ 的 .py/.html/.js/.qss，含注释）；
2. 文字按钮禁 setFixedWidth（字号放大后固定宽度必裁切，面板容器不受限）；
3. xccv 内禁裸 `import sip`（一律经 xccv/qt_sip 统一出口）；
4. C# Demo 与部署页启动器的密钥只走环境变量/stdin，命令行不透传 "--key"；
5. 双栈纪律：冻结 Qt 页（tools/frozen_pages.json 注册）禁新增
   顶类/顶层函数（新功能落 Web 载体；冻结页只修不改、只减不增）。
   基线更新：python tools\\policy_lint.py --update-frozen（有意扩基线时用）。
"""
import ast
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN_REGISTRY = ROOT / "tools" / "frozen_pages.json"


def check_legacy_wording() -> list[str]:
    pat = re.compile("DL" + "CV", re.IGNORECASE)   # 拼接书写：本文件自身不命中
    hits = []
    for start in ("xccv", "tests"):
        for dp, dn, fn in os.walk(ROOT / start):
            dn[:] = [d for d in dn if d not in (
                "__pycache__", "node_modules", "dist", "playwright-report",
                "test-results")]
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
        # 统一出口本体（xccv/qt_sip.py）按定义必须 import sip——规则只查其余文件
        if p.name == "qt_sip.py":
            continue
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


def _top_level_names(path: Path) -> tuple[list, list]:
    """文件顶类/顶层函数名（AST 静态；方法/嵌套函数不计）。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    classes, funcs = [], []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes.append(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append(node.name)
    return classes, funcs


def check_frozen_pages(update: bool = False) -> list[str]:
    """双栈纪律：冻结 Qt 页顶类/顶层函数名基线对账（只减不增）。"""
    if not FROZEN_REGISTRY.is_file():
        if update:
            FROZEN_REGISTRY.write_text(
                json.dumps({"note": "双栈纪律：冻结 Qt 页顶类/顶层"
                                    "函数名基线（新功能禁进冻结页，只减不增；"
                                    "有意扩基线跑 --update-frozen）",
                            "pages": {}}, ensure_ascii=False, indent=2),
                encoding="utf-8")
        return [("缺 tools/frozen_pages.json（冻结页基线；"
                 "跑 --update-frozen 生成）")]
    reg = json.loads(FROZEN_REGISTRY.read_text(encoding="utf-8"))
    problems: list[str] = []
    pages = reg.get("pages") or {}
    if update:
        for rel in pages:
            p = ROOT / rel
            if p.is_file():
                cls, fn = _top_level_names(p)
                pages[rel] = {"classes": cls, "functions": fn}
        FROZEN_REGISTRY.write_text(
            json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
        return problems
    if not pages:
        return ["frozen_pages.json 未注册任何冻结页（守卫空转）"]
    for rel in sorted(pages):
        p = ROOT / rel
        if not p.is_file():
            continue    # 冻结页归档删除属正常（只减不增）
        base = pages[rel] or {}
        cls, fn = _top_level_names(p)
        for n in cls:
            if n not in (base.get("classes") or []):
                problems.append(
                    f"{rel}: 冻结 Qt 页新增类 {n}（新功能落 Web 载体）")
        for n in fn:
            if n not in (base.get("functions") or []):
                problems.append(
                    f"{rel}: 冻结 Qt 页新增顶层函数 {n}（新功能落 Web 载体）")
    return problems


def main() -> int:
    update_frozen = "--update-frozen" in sys.argv
    problems = (check_legacy_wording() + check_button_fixed_width()
                + check_bare_sip() + check_csharp_demo_key())
    frozen_problems = check_frozen_pages(update=update_frozen)
    for p in frozen_problems:
        print("POLICY:", p)
    problems += frozen_problems
    for p in problems:
        print("POLICY:", p)
    if problems and not update_frozen:
        print(f"policy-lint: {len(problems)} 项违规")
        return 1
    print("policy-lint OK"
          + ("（冻结页基线已更新）" if update_frozen else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
