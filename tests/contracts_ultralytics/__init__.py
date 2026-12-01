"""ultralytics 契约组：升级 ultralytics 前先跑这一组。

聚合既有领域模块中的 ultralytics 版本敏感行为锁（原生导出路径、验证器
内部槽位、权重下载/冻结/ckpt 迁移、数据行契约），不新增用例、不搬移
代码——按类名跨模块聚合，由 `python -m tests.contracts_ultralytics`
一次跑完；缺权重/缺可选后端的用例按既有 skip 逻辑自动跳过。

维护约定：领域模块里新增 ultralytics 私有行为锁时，把类名加进 SUITE。
"""

from __future__ import annotations

SUITE = (
    # 验证器内部槽位（metrics/loose 共享口径依赖的私有形态）
    "tests.test_tst_review.UltralyticsPerClassAp50Test",
    "tests.test_trn_platform.YoloEpochMetricsTest",
    "tests.test_ann_ui_upgrade.YoloLooseMetricTest",
    "tests.test_ann_ui_upgrade.YoloGeometryTest",
    # 模型结构手术（P2 小目标头）
    "tests.test_ann_ui_upgrade.P2HeadTest",
    # 训练数据链（标签同步 / 行格式 / 增强 E2E）
    "tests.test_trn_augment.YoloLabelSyncTest",
    "tests.test_trn_augment.BuildLabelsFromShapesTest",
    "tests.test_trn_data_health.YoloLineContract",
    "tests.test_trn_augment.YoloAugmentTrainE2ETest",
    # 权重与 ckpt 契约（下载/离线/冻结/迁移）
    "tests.test_trn_yolo.EnsureWeightTest",
    "tests.test_trn_yolo.YoloNoNetworkDownloadTest",
    "tests.test_trn_yolo.LeanYoloCkptTest",
    "tests.test_trn_yolo.P2TransferWeightTest",
    "tests.test_trn_yolo.YoloClsTaskMappingTest",
    "tests.test_tool_modeltools.YoloFreezeTest",
    # 原生导出与加载路径（TRT / OpenVINO / imgsz 元数据）
    "tests.test_tool_engine.ResolveYoloImgszTest",
    "tests.test_tool_engine.ExportMetaImgszTest",
    "tests.test_tool_engine.ApplyEngineMetaTest",
    "tests.test_tool_engine.OvExportContractTest",
    "tests.test_tool_modeltools.AccelerateExportTest",
    # 推理行为（真实权重的 seg 冒烟，缺权重自动跳过）
    "tests.test_tool_predict.RealYoloSegSmokeTest",
    "tests.test_flow_app.YoloLossScaleTest",
)
