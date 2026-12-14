"""训练平台修复回归锁。

模型对比落盘缺父目录自建、模型清单首调卡顿（已由零 torch 模型目录根治）、
training.models 任务口径——三类 Python 侧行为锁。
"""

import json
import tempfile
import unittest
from pathlib import Path


class CompareJsonMkdirTest(unittest.TestCase):
    """save_compare_json 必须自建父目录（检出结果/ 可能尚不存在）。"""

    def test_save_creates_missing_parent_dirs(self):
        from xccv.testing.model_compare import save_compare_json

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "检出结果" / "比对.json"   # 父目录不存在
            save_compare_json(out, {"summary": {}, "records": []})
            self.assertTrue(out.is_file())
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("summary", data)

    def test_save_overwrites_existing(self):
        from xccv.testing.model_compare import save_compare_json

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "检出结果" / "比对.json"
            save_compare_json(out, {"n": 1})
            save_compare_json(out, {"n": 2})
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["n"], 2)


class ScanWhitelistTest(unittest.TestCase):
    """训练记录白名单：仅 metrics.json 目录入列（检出结果等产出文件夹不混入）。"""

    def test_scan_skips_non_record_folders(self):
        import json as jsonlib

        from xccv.training.runs import scan_runs

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good = root / "20261211_100000_maskrcnn18"
            good.mkdir()
            (good / "metrics.json").write_text(
                jsonlib.dumps({"status": "completed", "history": []}), encoding="utf-8")
            det = root / "检出结果"
            det.mkdir()
            (det / "比对.json").write_text("{}", encoding="utf-8")
            stray = root / "20261210_090000_yolo11n"
            stray.mkdir()
            (stray / "best.pt").write_bytes(b"x")
            names = [r.run_dir.name for r in scan_runs(root)]
            self.assertEqual(names, ["20261211_100000_maskrcnn18"])


class ModelCatalogTest(unittest.TestCase):
    """training.models 任务口径。模型清单改读零 torch 目录模块后不再需要
    预热线程；零 torch 行为锁见 test_decoupling_guards。"""

    def test_training_models_detection_nonempty(self):
        from xccv.bridge.handlers.training import training_models

        r = training_models(None, {"task": "detection"})
        names = [m["name"] for m in r["models"]]
        self.assertTrue(names, "detection 模型清单不应为空")
        self.assertIn("yolo11n", names)

    def test_training_models_bad_task_raises(self):
        from xccv.bridge.errors import BridgeError
        from xccv.bridge.handlers.training import training_models

        with self.assertRaises(BridgeError):
            training_models(None, {"task": "no_such_task"})


if __name__ == "__main__":
    unittest.main()
