"""tests/modules — 按模块组织的行为锁。

与各领域测试模块（tests/test_ann_* 等，按域合并非按版本堆积）互补，
本包按"模块 × 行为"组织核心模块的冒烟级行为锁，由 tools/run_tests.py
递归发现、逐模块子进程执行，与顶层模块同一门禁口径：

- test_mod_engine_models   engine/models 模型注册元数据 + 权重容器契约
- test_mod_flow_engine     流程引擎（算子注册表 / 执行器 / IR）
- test_mod_service_api     推理服务 HTTP 契约（健康检查 / Key 认证）
- test_mod_testing_review  测试平台复盘（分组口径 / 阈值面板 / 渲染窗）
- test_mod_training_ui     训练平台 UI（Quick 双轨 / 预设 / 数据体检 + 页级快照锁）

口径：行为级断言（用户可观察的行为契约）；新增核心契约行为先落这里，
版本回归集中在 tests/test_v084_regress.py 等统一出口模块。
"""
