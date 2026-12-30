"""i18n AST 对账审计（含阻断门）。

扫描 xccv/ 全部 Python 源码中的中文字符串字面量（AST 解析）：
- A 类：tr() 站点键不在 i18n_en.TABLE —— 英文模式将回退中文；
- B 类：未包 tr() 的中文裸字面量（按出现频次排序）——英文模式必然漏翻；
- C 类：TABLE 中从未被任何站点引用的键（增量清理线索）；
- D 类：AST 直读 i18n_en.py 的 TABLE 字面量——import 后的
  dict 已把重复键静默合并（结构性不可见）；同键异译冲突即失败。

阻断口径：冲突键 > 0、或 未包裹中文串 / A 类总量超过冻结基线
（tools/i18n_baseline.json）→ 退出码 1；--update-baseline 刷新基线。
（基线尚未建立时只报告不阻断——首次采纳模式。）

用法：python tools/i18n_audit.py [--out FILE] [--update-baseline]
输出摘要到 stdout；--out 时同时写明细报告。
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_CJK = re.compile(r"[\u4e00-\u9fff]")
SKIP_DIRS = {"__pycache__", "venv", ".venv", "platform_data", "weights",
             "runs", "testdata", ".git", ".idea", "static"}


def cjk(s: str) -> bool:
    return bool(_CJK.search(s or ""))


def iter_py_files():
    base = os.path.join(ROOT, "xccv")
    for dp, dn, fn in os.walk(base):
        dn[:] = [d for d in dn if d not in SKIP_DIRS]
        for f in fn:
            if f.endswith(".py"):
                yield os.path.join(dp, f)


def audit() -> dict:
    from xccv.i18n_en import TABLE

    tr_keys: set = set()                    # tr() 站点键
    tr_missing: collections.Counter = collections.Counter()
    raw_sites: collections.Counter = collections.Counter()   # 未包 tr 的中文
    raw_detail: dict = {}
    table_used: set = set()

    for path in iter_py_files():
        rel = os.path.relpath(path, ROOT).replace("\\", "/")
        is_table_self = rel.replace("/", os.sep).endswith(
            os.path.join("xccv", "i18n_en.py"))
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                tree = ast.parse(fh.read())
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                f = node.func
                name = f.id if isinstance(f, ast.Name) else (
                    f.attr if isinstance(f, ast.Attribute) else "")
                if name in ("tr", "_tr", "tr_"):
                    for a in node.args:
                        if isinstance(a, ast.Constant) \
                                and isinstance(a.value, str) \
                                and cjk(a.value):
                            tr_keys.add(a.value)
                            table_used.add(a.value)
                            if a.value not in TABLE:
                                tr_missing[a.value] += 1
            elif isinstance(node, ast.Constant) \
                    and isinstance(node.value, str) and cjk(node.value) \
                    and not is_table_self:
                # i18n_en.py 自身的 TABLE 键即中文串，不计入 B 类
                raw_sites[node.value] += 1
                raw_detail.setdefault(node.value, f"{rel}:{node.lineno}")

    table_keys = set(TABLE)
    unwrapped = {k: n for k, n in raw_sites.items() if k not in tr_keys}
    unused_keys = sorted(table_keys - table_used)
    entry_rate = (len(table_keys) - len(unused_keys)) / len(table_keys) \
        if table_keys else 0.0
    wrapped_rate = (len(raw_sites) - len(unwrapped)) / len(raw_sites) \
        if raw_sites else 0.0
    return {
        "tr_sites": len(tr_keys),
        "tr_missing": tr_missing,
        "raw_total": len(raw_sites),
        "unwrapped": unwrapped,
        "raw_detail": raw_detail,
        "table_keys": len(table_keys),
        "unused_keys": unused_keys,
        "entry_rate": entry_rate,
        "wrapped_rate": wrapped_rate,
    }


def table_conflicts() -> dict:
    """AST 直读 i18n_en.py 全部 Dict 字面量的中文字符串键。

    import 后的 dict 会把重复键静默合并（后值覆盖前值），结构性不可见；
    AST 直读可还原：同键异译 = 冲突（阻断），同键同译 = 冗余（单列）。
    """
    path = os.path.join(ROOT, "xccv", "i18n_en.py")
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            tree = ast.parse(fh.read())
    except (OSError, SyntaxError) as e:
        return {"error": str(e), "conflicts": {}, "dup_same": []}
    seen: dict = {}
    conflicts: dict = {}
    dup_same: list = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for k, v in zip(node.keys, node.values):
            if not (isinstance(k, ast.Constant) and isinstance(k.value, str)
                    and cjk(k.value)):
                continue
            val = v.value if isinstance(v, ast.Constant) and isinstance(v.value, str) \
                else "<非字面量>"
            if k.value in seen:
                if seen[k.value] != val:
                    conflicts.setdefault(k.value, [seen[k.value]]).append(val)
                else:
                    dup_same.append(k.value)
            else:
                seen[k.value] = val
    return {"conflicts": conflicts, "dup_same": sorted(set(dup_same))}


def webapp_audit() -> dict | None:
    """webapp 前端文案对账（report-only）：源码 t('键') 与 zh/en 资源表互查。

    - A'：源码引用了 zh 资源表没有的键（页面将显示键名原文）；
    - B'：zh/en 资源表键集不一致（英文回退中文）；
    - en 残留中文值单列（语言名等本名除外）。
    """
    import re

    src_dir = os.path.join(ROOT, "xccv", "webapp", "src")
    loc_dir = os.path.join(ROOT, "xccv", "webapp", "locales")
    if not os.path.isdir(src_dir) or not os.path.isdir(loc_dir):
        return None
    resources: dict = {}
    for lang in ("zh", "en"):
        d = os.path.join(loc_dir, lang)
        if os.path.isdir(d):
            for name in sorted(os.listdir(d)):
                if name.endswith(".json"):
                    with open(os.path.join(d, name), encoding="utf-8") as fh:
                        resources[f"{lang}:{name[:-5]}"] = json.load(fh)

    def lookup(table: dict, key: str):
        cur = table
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return None
            cur = cur[part]
        return cur

    pattern = re.compile(r"\bt\(\s*'([^'`$]+)'")
    missing: dict = {}
    sites = 0
    # 页面目录 → 默认 ns（页面经 useTranslation('<ns>') 绑定本域资源表，
    # 裸键按 keySeparator 在域 ns 内嵌套解析；显式 'ns:' 前缀优先）
    NS_BY_DIR = (
        ("/pages/testing/", "testing"),
        ("/pages/training/", "training"),
        ("/pages/deploy/", "deploy"),
        ("/pages/grid/", "grid"),
        ("/pages/modeltools/", "modeltools"),
        ("/pages/workbench/", "workbench"),
        ("/pages/flow/", "flow"),
        ("/pages/annotate/", "annotate"),
    )
    for dp, dn, fn in os.walk(src_dir):
        dn[:] = [d for d in dn if d not in SKIP_DIRS and d != "node_modules"]
        for f in fn:
            if not f.endswith((".ts", ".tsx")):
                continue
            rel = os.path.relpath(os.path.join(dp, f), ROOT).replace("\\", "/")
            default_ns = "common"
            for marker, ns in NS_BY_DIR:
                if marker in rel:
                    default_ns = ns
                    break
            with open(os.path.join(dp, f), encoding="utf-8",
                      errors="replace") as fh:
                text = fh.read()
            for m in pattern.finditer(text):
                raw = m.group(1)
                ns, key = raw.split(":", 1) if ":" in raw else (default_ns, raw)
                sites += 1
                if lookup(resources.get(f"zh:{ns}"), key) is None:
                    missing[f"{ns}:{key}"] = rel
    parity: dict = {}
    cjk_en: dict = {}
    bad_brace: list = []
    brace_re = re.compile(r"(?<!\{)\{[a-z0-9_]+\}(?!\})")
    for ns in sorted({k.split(":", 1)[1] for k in resources if k.startswith("zh:")}):
        zh_keys = set(resources.get(f"zh:{ns}", {}))
        en_table = resources.get(f"en:{ns}", {})
        only_zh = sorted(zh_keys - set(en_table))
        only_en = sorted(set(en_table) - zh_keys)
        if only_zh or only_en:
            parity[ns] = {"only_zh": only_zh, "only_en": only_en}
        for k, v in en_table.items():
            if isinstance(v, str) and re.search(r"[\u4e00-\u9fff]", v):
                cjk_en[f"{ns}:{k}"] = v
        # 占位符格式防线：i18next 只认 {{x}}，单花括号运行时原样露出
        # （教训：unit.ms 曾写成 "{n} ms"，单图推理耗时显示为 "unit.ms"）
        for lang in ("zh", "en"):
            table = resources.get(f"{lang}:{ns}", {})
            for k, v in table.items():
                if isinstance(v, str) and brace_re.search(v):
                    bad_brace.append(f"{lang}:{ns}:{k}={v}")
    return {"sites": sites, "missing": missing, "parity": parity,
            "cjk_en": cjk_en, "bad_brace": bad_brace}


def zh_scan_webapp() -> list:
    """webapp 硬编码中文站点扫描（Node AST 级，进阻断门）。

    A'/B' 对账只核对已入 t() 的键，拦不住绕过资源表的中文裸串——
    英文化漏网的系统性根因排查面。
    扫描器 = xccv/webapp/tools/scan_zh_literals.cjs（TypeScript 编译器
    API 遍历 src/**；mock/ 模拟后端载荷豁免；显式白名单
    zh_scan_allowlist.json）。零容忍：allowlist 外命中即阻断。"""
    import subprocess

    webapp = os.path.join(ROOT, "xccv", "webapp")
    script = os.path.join(webapp, "tools", "scan_zh_literals.cjs")
    if not os.path.isfile(script):
        return [{"file": "<扫描脚本缺失>", "line": 0, "text": script}]
    try:
        r = subprocess.run(["node", script], cwd=webapp, capture_output=True,
                           text=True, timeout=120, encoding="utf-8",
                           check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        return [{"file": "<扫描执行失败>", "line": 0, "text": str(e)[:200]}]
    if r.returncode != 0:
        return [{"file": "<扫描器报错>", "line": 0,
                 "text": (r.stderr or r.stdout or "")[:200]}]
    try:
        data = json.loads(r.stdout or "{}")
    except ValueError:
        return [{"file": "<扫描输出非 JSON>", "line": 0, "text": r.stdout[:120]}]
    return data.get("hits", [])


def main() -> int:
    # 报告含中文；Windows 控制台默认代码页（cp1252 等）打印即
    # UnicodeEncodeError（CI 实测），统一 UTF-8 输出
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="明细报告输出文件")
    ap.add_argument("--top", type=int, default=30, help="展示未包 tr 高频串条数")
    ap.add_argument("--update-baseline", action="store_true",
                    help="把当前覆盖率写为基线（tools/i18n_baseline.json）")
    args = ap.parse_args()

    r = audit()
    print("== i18n AST 对账（xccv/ 全量）==")
    print("tr() 站点键:", r["tr_sites"], "  TABLE 键:", r["table_keys"])
    print("条目覆盖率（TABLE 键被 tr 站点引用）: %.1f%%"
          % (r["entry_rate"] * 100))
    print("文案覆盖率（中文串已包 tr）: %.1f%%" % (r["wrapped_rate"] * 100))
    baseline_path = os.path.join(ROOT, "tools", "i18n_baseline.json")
    a_total = sum(r["tr_missing"].values())
    base = None
    if args.update_baseline:
        with open(baseline_path, "w", encoding="utf-8") as fh:
            json.dump({"date": time.strftime("%Y-%m-%d"),
                       "entry_rate": round(r["entry_rate"], 4),
                       "wrapped_rate": round(r["wrapped_rate"], 4),
                       "unwrapped_total": len(r["unwrapped"]),
                       "a_total": a_total},
                      fh, ensure_ascii=False, indent=1)
        print("baseline ->", baseline_path)
        # 更新基线后同样按新基线评估门禁（不再跳过后续基线阻断项）
        try:
            with open(baseline_path, "r", encoding="utf-8") as fh:
                base = json.load(fh)
        except (OSError, ValueError):
            base = None
    elif os.path.isfile(baseline_path):
        try:
            with open(baseline_path, "r", encoding="utf-8") as fh:
                base = json.load(fh)
            print("基线对比: 条目 {:+.1f}%  文案 {:+.1f}%（基线 {}）".format((r["entry_rate"] - base["entry_rate"]) * 100,
                     (r["wrapped_rate"] - base["wrapped_rate"]) * 100,
                     base.get("date", "")))
        except (OSError, ValueError, KeyError):
            print("基线文件不可读（忽略对比）")
    else:
        print("（尚无阻断基线，--update-baseline 建立；此前仅报告不阻断）")
    print("A 类 tr() 缺 TABLE 键（英文回退中文）:", sum(r["tr_missing"].values()))
    for k, n in r["tr_missing"].most_common(args.top):
        print("   A", n, repr(k[:60]))
    print("中文裸字面量站点:", r["raw_total"],
          "  其中未包 tr 的唯一串:", len(r["unwrapped"]))
    for k, n in sorted(r["unwrapped"].items(), key=lambda kv: -kv[1])[:args.top]:
        print("   B", n, repr(k[:60]), "@", r["raw_detail"].get(k, ""))
    print("C 类 TABLE 未引用键:", len(r["unused_keys"]))
    for k in r["unused_keys"][:args.top]:
        print("   C", repr(k[:60]))

    w = webapp_audit()
    if w is not None:
        print("== webapp 前端对账（xccv/webapp/src ↔ locales/zh|en）==")
        print("t() 站点:", w["sites"])
        print("A' 源码缺 zh 键:", len(w["missing"]))
        for k, rel in sorted(w["missing"].items()):
            print("   A'", k, "@", rel)
        print("B' zh/en 键集不一致:", len(w["parity"]))
        for ns, diff in w["parity"].items():
            print("   B'", ns, "only_zh:", diff["only_zh"], "only_en:", diff["only_en"])
        print("en 残留中文值:", len(w["cjk_en"]))
        for k, v in sorted(w["cjk_en"].items()):
            print("   en", k, "=", v[:60])
        print("C' 单花括号占位符（i18next 只认 {{x}}）:", len(w["bad_brace"]))
        for item in sorted(w["bad_brace"]):
            print("   C'", item[:100])

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write("# i18n AST 对账报告\n\n")
            fh.write(f"- tr() 站点键: {r['tr_sites']}\n"
                     f"- TABLE 键: {r['table_keys']}\n")
            fh.write(f"- 条目覆盖率: {r['entry_rate'] * 100:.1f}%\n")
            fh.write(f"- 文案覆盖率: {r['wrapped_rate'] * 100:.1f}%\n")
            fh.write(f"- A 类 tr() 缺 TABLE 键: {sum(r['tr_missing'].values())}\n")
            for k, n in r["tr_missing"].most_common():
                fh.write(f"  - A {n} {k!r}\n")
            fh.write(f"- 未包 tr 的中文裸字面量（唯一串）: {len(r['unwrapped'])}\n")
            for k, n in sorted(r["unwrapped"].items(), key=lambda kv: -kv[1]):
                fh.write(f"  - B {n} {k!r} @ {r['raw_detail'].get(k, '')}\n")
            fh.write(f"- C 类 TABLE 未引用键: {len(r['unused_keys'])}\n")
            for k in r["unused_keys"]:
                fh.write(f"  - C {k!r}\n")
        print("report ->", args.out)

    zh_hits = zh_scan_webapp()
    print("== webapp 硬编码中文站点扫描（Node AST；allowlist 外零容忍）==")
    print("命中:", len(zh_hits))
    for h in zh_hits:
        print("   Z", h.get("file"), h.get("line"), (h.get("text") or "")[:80])
    violations: list = []
    if zh_hits:
        violations.append(
            f"webapp 硬编码中文站点 {len(zh_hits)} > 0"
            "（白名单 = xccv/webapp/tools/zh_scan_allowlist.json）")

    # ---- D 类：i18n_en.py 字面量直读 + 阻断门 ----
    d = table_conflicts()
    if d.get("error"):
        # fail-closed：词表/AST 直读失败必须红——静默放行（旧缺陷）会让
        # 阻断门在该路径下形同虚设
        print("D 类 AST 直读失败:", d["error"])
        violations.append(f"D 类 AST 直读失败（fail-closed）：{d['error']}")
    else:
        print("D 类 TABLE 字面量同键异译冲突:", len(d["conflicts"]),
              "  同键同译冗余:", len(d["dup_same"]))
        for k, vals in sorted(d["conflicts"].items()):
            print("   D", repr(k[:50]), "->", [v[:40] for v in vals])
        if d["conflicts"]:
            violations.append("D 类同键异译冲突 > 0")
        if os.path.isfile(baseline_path) and isinstance(base, dict):
            if len(r["unwrapped"]) > base.get("unwrapped_total", 0):
                violations.append(
                    f"未包裹中文串 {len(r['unwrapped'])} > 基线 "
                    f"{base.get('unwrapped_total', 0)}（新增未入 tr 即红，存量按基线冻结）")
            if a_total > base.get("a_total", 0):
                violations.append(
                    f"A 类 tr() 缺 TABLE 键 {a_total} > 基线 {base.get('a_total', 0)}")
    if violations:
        print("== i18n 阻断门：FAIL ==")
        for v in violations:
            print("   x", v)
        return 1
    print("== i18n 阻断门：OK ==")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
