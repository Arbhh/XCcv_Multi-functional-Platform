"""pre-commit ruff 增量对账：只拦"staged 文件的新增违规"。

裸 `ruff --no-fix` 会把存量违规文件整个拦下（改一行也过不了），开发者
被迫 --no-verify 绕过，门禁形同虚设——本脚本复用 run_lint 的基线语义：
对 staged 的 .py 文件按 (文件, 规则码) 计数对账，仅"超基线的新增"退出 1；
存量违规文件照常可提交（与 CI 增量门同口径）。
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.run_lint import BASELINE, current_violations


def staged_py_files() -> list[str]:
    try:
        r = subprocess.run(
            ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR",
             "--", "*.py"],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
            check=True,
        )
    except FileNotFoundError:
        return []   # 本机无 git（红线环境）：降级放行，不阻塞提交
    except subprocess.CalledProcessError as e:
        # git 存在但当前目录不是仓库（exit 129）等失败——与"无 git"
        # 同口径降级放行；真实仓库内 pre-commit 不受影响。失败原因留痕
        # 一行（诊断用，不阻塞提交）——CR#6
        print(f"[precommit-lint] git 探测失败（exit {e.returncode}），"
              "本轮跳过增量检查", file=sys.stderr)
        return []
    return [f for f in (r.stdout or "").splitlines() if f.strip()]


def main() -> int:
    files = staged_py_files()
    if not files:
        return 0
    cur = current_violations()
    old = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.is_file() else {}
    news = sorted(k for k in cur
                  if k.split(":")[0] in files and cur[k] > old.get(k, 0))
    if news:
        print(f"pre-commit ruff 增量门：{len(news)} 处新增违规（基线对账，"
              "存量违规文件照常可提交）")
        for k in news[:40]:
            print(f"  NEW {k}: {old.get(k, 0)} -> {cur[k]}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
