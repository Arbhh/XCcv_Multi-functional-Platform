"""ruff 增量门禁：存量违规冻结在豁免基线，只拦新增。

用法：
    python tools/run_lint.py                  # 对账（新增违规即非零退出）
    python tools/run_lint.py --update-baseline  # 以当前结果刷新基线
    python tools/run_lint.py --show           # 只打印当前统计，不对账

基线：tools/lint_baseline.json，键 = "<文件>:<规则码>"，值 = 存量条数。
文件内编辑不敏感（按计数对账）；某文件清零后条目自动脱落，届时可
--update-baseline 收缩基线（豁免逐版收缩）。
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tools" / "lint_baseline.json"


def current_violations() -> Counter:
    """跑 ruff（配置读 pyproject），按 (文件, 规则码) 聚合计数。"""
    r = subprocess.run(
        [sys.executable, "-m", "ruff", "check", ".", "--output-format", "json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if r.returncode not in (0, 1):
        raise SystemExit(f"ruff 运行失败：{r.stderr[-800:]}")
    counter: Counter = Counter()
    for item in json.loads(r.stdout or "[]"):
        try:
            rel = (Path(item["filename"]).resolve().relative_to(ROOT.resolve())
                   .as_posix())
        except ValueError:
            rel = Path(item["filename"]).as_posix()
        key = f"{rel}:{item['code']}"
        counter[key] += 1
    return counter


def main() -> int:
    cur = current_violations()
    if "--show" in sys.argv:
        for key, n in sorted(cur.items()):
            print(f"{n:4d}  {key}")
        print(f"total {sum(cur.values())} in {len(cur)} (file,rule) slots")
        return 0
    if "--update-baseline" in sys.argv:
        BASELINE.write_text(
            json.dumps(dict(sorted(cur.items())), ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print(
            f"baseline updated: {sum(cur.values())} violations "
            f"in {len(cur)} slots -> {BASELINE.name}"
        )
        return 0
    old = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.is_file() else {}
    news = sorted(k for k in cur if cur[k] > old.get(k, 0))
    fixed = sorted(k for k in old if cur.get(k, 0) < old[k])
    if news:
        print(f"ruff 增量门：{len(news)} 处新增违规（豁免基线 {BASELINE.name}）")
        for k in news[:60]:
            print(f"  NEW {k}: {old.get(k, 0)} -> {cur[k]}")
        if len(news) > 60:
            print(f"  ... 其余 {len(news) - 60} 处见 ruff 输出")
        return 1
    print(
        f"ruff 增量门 OK（存量 {sum(cur.values())} 冻结于基线；"
        f"本次运行已改善 {len(fixed)} 槽位，可 --update-baseline 收缩）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
