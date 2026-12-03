# 图标生成脚本（tools/icons/，2026-12-02 迁出 xccv/assets）


现行生成脚本（开发态运行，不随包分发）：
- `tools/icons/generate_icons_v4.py` —— app / annotation / training /
  testing / tools / deploy 全套品牌图标（当前盘面图标即由它生成）；
- `tools/icons/generate_icons_sub.py` —— model_* 子功能图标（分类/检测/
  分割家族徽标）。

运行口径：`PYTHONPATH=仓库根 python tools/icons/generate_icons_v4.py`
（产物写 xccv/assets/，重跑会覆盖图标）。

`legacy/` 为被取代的历史版本（v1/v2/v3 设计迭代与一次性 .ico 转换脚本），
仅作设计沿革参考，不再维护。
