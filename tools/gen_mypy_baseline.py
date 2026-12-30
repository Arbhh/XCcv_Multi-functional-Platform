"""生成/刷新 mypy 增量基线：engine + 领域层（training/jobs），报告制口径的机器载体。

复现命令：
    python -m mypy xccv/engine xccv/training xccv/jobs --ignore-missing-imports --no-incremental --follow-imports=silent

输出 tools/mypy_baseline.json：键 = "<文件>:<错误码>"，值 = 存量条数。
CI mypy 步（报告制）按同口径对账：仅"新增违规"打印明细（不阻断），
CHANGELOG 的"逐版收缩"自此有机器可核载体——修一处即可 --update 收缩。
--follow-imports=silent：仅校验显式子目标，不因依赖解析把未纳入范围的文件错误计入。
"""
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tools" / "mypy_baseline.json"
CMD = ["-m", "mypy", "xccv/engine", "xccv/training", "xccv/jobs",
       "--ignore-missing-imports", "--no-incremental", "--follow-imports=silent"]

# mypy 输出行：xccv/engine/models/yolo.py:123: error: ... [code]
_LINE_RE = re.compile(
    r"^(xccv[/\\][^:]+\.py):\d+: (?:error|note): .+?\[([a-z\-]+)\]$",
    re.IGNORECASE)


def current_violations() -> Counter:
    # mypy 存量错误 exit 1 是常态（报告制）——不能 check=True
    r = subprocess.run([sys.executable] + CMD, cwd=ROOT, capture_output=True,
                       text=True, encoding="utf-8", errors="replace",
                       check=False)
    if r.returncode not in (0, 1):
        raise SystemExit(f"mypy 运行失败（exit {r.returncode}）："
                         f"{(r.stderr or '')[-600:]}")
    counter: Counter = Counter()
    for line in (r.stdout or "").splitlines():
        m = _LINE_RE.match(line.strip())
        if m and "error" in line.split(":")[2]:
            path = Path(m.group(1)).as_posix()
            counter[f"{path}:{m.group(2)}"] += 1
    return counter


def main() -> int:
    cur = current_violations()
    if "--update" in sys.argv:
        BASELINE.write_text(
            json.dumps(dict(sorted(cur.items())), ensure_ascii=False, indent=1),
            encoding="utf-8")
        print(f"baseline updated: {sum(cur.values())} errors "
              f"in {len(cur)} slots -> {BASELINE.name}")
        return 0
    old = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.is_file() else {}
    news = sorted(k for k in cur if cur[k] > old.get(k, 0))
    if news:
        print(f"mypy 增量报告（报告制，不阻断）：{len(news)} 处新增")
        for k in news[:40]:
            print(f"  NEW {k}: {old.get(k, 0)} -> {cur[k]}")
        return 0
    print(f"mypy 对账 OK（存量 {sum(cur.values())} 冻结于基线，报告制）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
