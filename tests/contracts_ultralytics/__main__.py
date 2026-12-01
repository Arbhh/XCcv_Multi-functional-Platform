"""契约组入口：python -m tests.contracts_ultralytics。

用例本体留在领域模块（见 __init__.py 的 SUITE 清单），此处按类名聚合
执行；任一 FAIL 即非零退出。skip 计入成功（缺权重/缺可选后端不阻断）。
"""

from __future__ import annotations

import sys
import unittest

from . import SUITE


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.loadTestsFromName(name) for name in SUITE)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    skipped = len(result.skipped)
    print(
        f"contracts_ultralytics: run={result.testsRun} "
        f"fail={len(result.failures)} err={len(result.errors)} "
        f"skip={skipped}"
    )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
