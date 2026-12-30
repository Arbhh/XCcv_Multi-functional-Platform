"""TrainConfig 瘦身契约回归（家族专属参数收进 model_params）。

锁定口径：家族专属参数收进 model_params、主配置只留通用项；旧属性访问
经 __getattr__ 兼容；装配 / metrics 快照 / manifest 三条链路语义不变
 （训练页与旧训练记录的读取契约保持）。
"""

import unittest
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import ClassVar
from unittest import mock


class TrainConfigSlimContract(unittest.TestCase):
    """TrainConfig 字段面与属性访问兼容。"""

    def test_family_fields_removed_from_dataclass(self):
        from xccv.engine.models.base import FAMILY_PARAM_DEFAULTS, TrainConfig

        names = {f.name for f in fields(TrainConfig)}
        leaked = names & set(FAMILY_PARAM_DEFAULTS)
        self.assertFalse(leaked, f"家族参数不得留为主配置字段: {sorted(leaked)}")

    def test_attribute_compat_defaults_and_override(self):
        from xccv.engine.models.base import FAMILY_PARAM_DEFAULTS, TrainConfig

        cfg = TrainConfig(task="detection", dataset_dir=".", output_dir=".",
                          model_name="x")
        for key, default in FAMILY_PARAM_DEFAULTS.items():
            self.assertEqual(getattr(cfg, key), default, key)
        cfg2 = TrainConfig(task="detection", dataset_dir=".", output_dir=".",
                           model_name="x",
                           model_params={"rpn_reduced": True, "tile_size": 800})
        self.assertTrue(cfg2.rpn_reduced)
        self.assertEqual(cfg2.tile_size, 800)
        # 未覆盖键走缺省（此前为 dataclass 字段缺省，语义一致）
        self.assertEqual(cfg2.tile_overlap, FAMILY_PARAM_DEFAULTS["tile_overlap"])

    def test_unknown_attr_raises(self):
        from xccv.engine.models.base import TrainConfig

        cfg = TrainConfig(task="detection", dataset_dir=".", output_dir=".",
                          model_name="x")
        with self.assertRaises(AttributeError):
            _ = cfg.not_a_real_field
        self.assertFalse(hasattr(cfg, "not_a_real_field"))

    def test_family_params_view(self):
        from xccv.engine.models.base import FAMILY_PARAM_DEFAULTS, family_params_view

        view = family_params_view({"rpn_reduced": True, "k_shot": 6})
        self.assertEqual(view["rpn_reduced"], True)
        self.assertEqual(view["tile_size"], FAMILY_PARAM_DEFAULTS["tile_size"])
        self.assertNotIn("k_shot", view)  # 范式自有参数不混入家族视图


class PrepareTrainingFamilyParams(unittest.TestCase):
    """装配链路：Project 家族字段 → TrainConfig.model_params → 属性兼容读回。"""

    def test_family_params_packed_into_model_params(self):
        from xccv.engine.dataset.stats import DatasetStats
        from xccv.training import train_spec
        from xccv.training.project import Project

        class _FakeModel:
            classes: ClassVar[list[str]] = ["a"]
            p2 = False
            resume_weights = False
            device = "cpu"

        captured = {}
        with mock.patch.object(train_spec, "collect_stats",
                               return_value=DatasetStats(classes=["a"], n_images=1)), \
                mock.patch("xccv.engine.models.create_model",
                           return_value=_FakeModel()):
            p = Project(name="t", dataset_dir=".", model_dir=".",
                        task="detection", model_name="fasterrcnn",
                        rpn_reduced=True, tiling=True, tile_size=512,
                        p2_head=True)
            _, cfg = train_spec.prepare_training(p, Path(".") / "run")
            captured["cfg"] = cfg
        mp = captured["cfg"].model_params
        self.assertTrue(mp["rpn_reduced"])
        self.assertTrue(mp["tiling"])
        self.assertEqual(mp["tile_size"], 512)
        # P2 勾选但模型无该能力 → 忽略（与既有装配语义一致）
        self.assertFalse(mp["p2_head"])
        # 属性兼容读回（引擎消费点口径）
        self.assertTrue(captured["cfg"].rpn_reduced)


class SnapshotAndManifestCompat(unittest.TestCase):
    """快照与 manifest 契约：键面与消费方兼容。

    dataset_dir 用隔离空目录：_with_run_meta 会对数据集根做指纹遍历，
    指向仓库根会把 node_modules（含 pnpm 连接点网）整个扫一遍。
    """

    @classmethod
    def setUpClass(cls):
        import tempfile

        cls._tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _cfg(self):
        from xccv.engine.models.base import TrainConfig

        return TrainConfig(task="detection", dataset_dir=Path(self._tmp.name),
                           output_dir=Path(self._tmp.name), model_name="fasterrcnn",
                           model_params={"rpn_reduced": True})

    def test_metrics_config_keeps_flat_family_keys(self):
        from xccv.engine.models.base import _with_run_meta

        metrics: dict = {}
        _with_run_meta(metrics, self._cfg(), datetime.now(), datetime.now(),
                       status="completed")
        flat = metrics["config"]
        # 与旧记录读取平铺键（多端一致）
        self.assertIn("rpn_reduced", flat)
        self.assertTrue(flat["rpn_reduced"])
        self.assertIn("model_params", flat)

    def test_manifest_config_nests_family_params(self):
        from xccv.engine.models.manifest import build_run_manifest

        man = build_run_manifest(self._cfg(), {})
        cfg_snap = man["config"]
        self.assertNotIn("rpn_reduced", cfg_snap)
        self.assertEqual(cfg_snap["model_params"]["rpn_reduced"], True)


if __name__ == "__main__":
    unittest.main()
