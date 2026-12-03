# -*- coding: utf-8 -*-
"""权重条目哈希覆盖审计（CI 门）：静态解析 WeightEntry 注册表。

规则：
- kind=url 条目必须带 sha256 指纹（官方产物防替换）或 check_onnx=True
  且 sha256 齐备——onnx 条目同样按哈希强校验；
- 无 sha256 的条目，其 urls 不得含非官方域（加速镜像/代理前缀剔除）；
- kind=hf 条目豁免（HF Hub 自带 ETag/哈希校验）。
缺失即退出码 1（CI 报错），新增权重必须同时登记官方指纹。
"""
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from xccv.engine.weights.ensure_family_weights import (_is_official_url,
                                                       entries_for)


def main() -> int:
    problems = []
    total = 0
    for family in ("sam", "dino", "rcnn"):
        for e in entries_for(family):
            if e.kind != "url":
                continue   # HF 快照走 Hub 自带校验
            total += 1
            if not e.sha256:
                problems.append(f"{family}/{e.key or e.label}: 缺 sha256 指纹")
            bad = [u for u in e.resolved_urls if not _is_official_url(u)]
            if not e.sha256 and bad:
                problems.append(
                    f"{family}/{e.key or e.label}: 无哈希条目含非官方源 {bad}")
    if problems:
        print("权重条目哈希审计不通过：")
        for p in problems:
            print("  -", p)
        return 1
    print(f"权重条目哈希审计 OK（url 条目 {total} 个全部带官方指纹）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
