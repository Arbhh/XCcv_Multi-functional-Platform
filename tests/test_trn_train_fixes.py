"""训练平台测试：1 个历史测试模块的合并模块。

由以下模块按域合并而成，用例逐段原样迁移、断言未改：
- test_v06_train_fixes
"""


# == 来源模块：test_v06_train_fixes ==
# -*- coding: utf-8 -*-
"""训练平台可选项：骨干冻结 / 两段式缩放 / 切图训练。

- maskrcnn18 骨干冻结标志必须真正生效（requires_grad 断言，CPU 可验）；
- _apply_train_input 启用/回退边界（0=现状默认、32 倍数、小于画布短边）；
- tiling 纯逻辑（网格覆盖/中心归属去重/可见面积过滤/背景保留/整图混入）
  + RcnnDataset 切图条目 CPU tiny 冒烟 + 开关关闭=现状（len 不变）。
"""
import os
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

import itertools

from xccv.engine.dataset.base import TaskType
from xccv.engine.dataset.tiling import (
    _starts,
    crop_target_boxes,
    plan_tile_entries,
)


class FreezeBackboneTest(unittest.TestCase):
    """maskrcnn18 冻结标志（0 or 3 假值覆盖 bug 的回归）。"""

    def test_maskrcnn18_freeze_all(self):

        from xccv.engine.models.rcnn import RCNNModel

        net = RCNNModel("maskrcnn18", TaskType.SEGMENTATION, 2,
                        device="cpu")._build("maskrcnn18", 2, 320,
                                             use_pretrained=True,
                                             freeze_backbone=True)
        body = [p for p in net.backbone.body.parameters()]
        self.assertTrue(body, "body 参数缺失")
        self.assertFalse(any(p.requires_grad for p in body),
                         "冻结标志下 body 必须全部 requires_grad=False")
        # FPN/RPN/头保持训练
        self.assertTrue(any(p.requires_grad for p in net.backbone.fpn.parameters()))
        self.assertTrue(any(p.requires_grad for p in net.rpn.parameters()))

    def test_maskrcnn18_default_trainable(self):
        from xccv.engine.models.rcnn import RCNNModel

        net = RCNNModel("maskrcnn18", TaskType.SEGMENTATION, 2,
                        device="cpu")._build("maskrcnn18", 2, 320,
                                             use_pretrained=False)
        body = list(net.backbone.body.parameters())
        self.assertTrue(any(p.requires_grad for p in body),
                       "默认（未冻结）body 应有可训练参数")


class ApplyTrainInputTest(unittest.TestCase):
    """两段式缩放启用/回退边界。"""

    class _T:
        def __init__(self):
            self.min_size = (640,)
            self.max_size = (1333,)

    class _Net:
        def __init__(self):
            self.transform = ApplyTrainInputTest._T()

    def test_enable(self):
        from xccv.engine.models.rcnn import _apply_train_input

        net = self._Net()
        out = _apply_train_input(net, 512, 640, "maskrcnn18")
        self.assertEqual(out, 512)
        self.assertEqual(net.transform.min_size, (512,))
        self.assertEqual(net.transform.max_size, (round(512 * 4 / 3),))

    def test_zero_is_noop_default(self):
        from xccv.engine.models.rcnn import _apply_train_input

        net = self._Net()
        self.assertEqual(_apply_train_input(net, 0, 640, "maskrcnn18"), 0)
        self.assertEqual(net.transform.min_size, (640,), "默认路径零改动")

    def test_invalid_falls_back(self):
        from xccv.engine.models.rcnn import _apply_train_input

        net = self._Net()
        self.assertEqual(_apply_train_input(net, 500, 640, "maskrcnn18"), 0)  # 非 32 倍数
        self.assertEqual(_apply_train_input(net, 640, 640, "maskrcnn18"), 0)  # >= 画布短边
        self.assertEqual(_apply_train_input(net, 512, 640, "resnet18"), 0)  # 非 R-CNN 家族


class _FakeShape:
    def __init__(self, label, pts):
        self.label = label
        self.points = pts


class _FakeSample:
    def __init__(self, w, h, shapes):
        self.image_path = f"fake://{len(self.shapes_all)}.png"
        self.width, self.height = w, h
        self.shapes = shapes
        self.shapes_all = shapes


class TilingLogicTest(unittest.TestCase):
    """纯逻辑：网格/归属去重/可见面积/背景保留/整图混入。"""

    def test_starts_coverage(self):
        s = _starts(1600, 400, 0.25)  # 步长 300
        self.assertEqual(s[0], 0)
        self.assertEqual(s[-1], 1200)  # 末边覆盖
        self.assertTrue(all(b > a for a, b in itertools.pairwise(s)))
        self.assertEqual(_starts(300, 400, 0.2), [0])  # 整图小于 tile

    def test_center_assignment_dedup(self):
        # 框 300..480 中心 390：落在两窗口重叠区（[0,400) 与 [100,500) 都含）
        boxes = [[300.0, 10.0, 480.0, 110.0]]
        got0 = crop_target_boxes(boxes, 0, 0, 400, 1600, 200, 0.3)
        got1 = crop_target_boxes(boxes, 100, 0, 400, 1600, 200, 0.3)
        # 各自窗口都能看到完整框；但归属规则由 plan_tile_entries 的首个窗口
        # 承接（下一条断言验证全局唯一）
        self.assertEqual(len(got0), 1)
        self.assertEqual(len(got1), 1)

        class _S:
            width, height = 1600, 200

            class sh:
                label = "x"
                points: ClassVar[list] = [[300.0, 10.0], [480.0, 110.0]]

            shapes: ClassVar[list] = [sh]

        entries = plan_tile_entries([_S()], tile=400, overlap=0.25,
                                    bg_tile_keep=0.0, mix_full_view=0.0)
        owners = [e for e in entries if 0 in e.box_ids]
        # 中心 390 落在 x0=0/100/300 三个窗口内（重叠区），但全局归属唯一
        self.assertEqual(len(owners), 1,
                         f"重叠区去重=只归首个含中心窗口: "
                         f"{[(e.x, e.box_ids) for e in entries]}")
        self.assertEqual(owners[0].x, 0)

    def test_visibility_filter(self):
        # 框 250..450 中心 350∈[0,400)：窗口内可见 150/200=0.75
        boxes = [[250.0, 0.0, 450.0, 100.0]]
        got = crop_target_boxes(boxes, 0, 0, 400, 1600, 200, 0.9)
        self.assertEqual(got, [], "可见面积 0.75 < 0.9 应丢弃")
        got = crop_target_boxes(boxes, 0, 0, 400, 1600, 200, 0.3)
        self.assertEqual(len(got), 1)

    def test_bg_keep_and_mix_full(self):
        class _S:
            width, height = 1600, 1200
            shapes: ClassVar[list] = [_FakeShape("x", [[10.0, 10.0], [30.0, 30.0]])]

        e0 = plan_tile_entries([_S()], tile=400, overlap=0.0, bg_tile_keep=0.0,
                               mix_full_view=0.0, seed=42)
        self.assertTrue(all(x is not None for x in
                            [en.x for en in e0 if True]), "bg_keep=0 无背景 tile")
        full0 = [en for en in e0 if en.x is None]
        self.assertEqual(len(full0), 0, "mix=0 无整图条目")
        e1 = plan_tile_entries([_S()], tile=400, overlap=0.0, bg_tile_keep=1.0,
                               mix_full_view=1.0, seed=42)
        full1 = [en for en in e1 if en.x is None]
        self.assertEqual(len(full1), 1, "mix=1 必有整图条目")
        self.assertGreater(len(e1), len(e0))

    def test_seeded_deterministic(self):
        class _S:
            width, height = 1000, 800
            shapes: ClassVar[list] = [_FakeShape("x", [[10.0, 10.0], [30.0, 30.0]])]

        a = plan_tile_entries([_S()], seed=7)
        b = plan_tile_entries([_S()], seed=7)
        self.assertEqual([(en.sample_idx, en.x, en.y) for en in a],
                         [(en.sample_idx, en.x, en.y) for en in b])


class DatasetTiledTest(unittest.TestCase):
    """RcnnDataset：开关关闭=现状；切图条目 tiny 冒烟（CPU）。"""

    def _samples(self, root: Path):
        import cv2

        img = np.zeros((600, 800, 3), np.uint8)
        cv2.rectangle(img, (100, 100), (200, 200), (255, 255, 255), -1)
        p = root / "a.png"
        cv2.imwrite(str(p), img)

        class _Sh:
            label = "sq"
            shape_type = "rectangle"
            points: ClassVar[list] = [[100.0, 100.0], [200.0, 200.0]]

            def bbox(self):
                return (100.0, 100.0, 200.0, 200.0)

        class _S:
            pass

        s = _S()
        s.image_path = str(p)
        s.width, s.height = 800, 600
        s.shapes = [_Sh()]
        return [s]

    def test_off_is_status_quo(self):
        from xccv.engine.models.rcnn import RcnnDataset

        with tempfile.TemporaryDirectory() as td:
            samples = self._samples(Path(td))
            ds = RcnnDataset(samples, ["sq"], TaskType.DETECTION, train=True)
            self.assertEqual(len(ds), 1)

    def test_tiled_entries_smoke(self):
        import torch

        from xccv.engine.models.rcnn import RcnnDataset

        with tempfile.TemporaryDirectory() as td:
            samples = self._samples(Path(td))
            ds = RcnnDataset(samples, ["sq"], TaskType.DETECTION, train=True,
                             tiling={"tile": 300, "overlap": 0.0,
                                     "bg_tile_keep": 0.0,
                                     "mix_full_view": 0.0,
                                     "min_visibility": 0.3})
            self.assertGreaterEqual(len(ds), 1)
            img, target = ds[0]
            self.assertIsInstance(img, torch.Tensor)
            self.assertIn(img.shape[1], (300, 800))  # tile 或整图混入
            self.assertEqual(target["boxes"].reshape(-1, 4).shape[1], 4)

    def test_tiled_boxes_shift_to_tile_local(self):
        """偏移窗口内目标框 == 原坐标 − 偏移，且归属目标不丢失。"""
        import cv2

        from xccv.engine.models.rcnn import RcnnDataset

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = np.zeros((600, 800, 3), np.uint8)
            cv2.rectangle(img, (350, 150), (550, 400), (255, 255, 255), -1)
            p = root / "a.png"
            cv2.imwrite(str(p), img)

            class _Sh:
                label = "sq"
                shape_type = "rectangle"
                points: ClassVar[list] = [[350.0, 150.0], [550.0, 400.0]]

                def bbox(self):
                    return (350.0, 150.0, 550.0, 400.0)

            class _S:
                pass

            s = _S()
            s.image_path = str(p)
            s.width, s.height = 800, 600
            s.shapes = [_Sh()]
            ds = RcnnDataset([s], ["sq"], TaskType.DETECTION, train=True,
                             tiling={"tile": 300, "overlap": 0.0,
                                     "bg_tile_keep": 0.0,
                                     "mix_full_view": 0.0,
                                     "min_visibility": 0.3})
            checked = 0
            for idx in range(len(ds)):
                e = ds._entries[idx]
                if e.x is None or (e.x, e.y) != (300, 0):
                    continue
                boxes = ds[idx][1]["boxes"].reshape(-1, 4).tolist()
                checked += 1
                self.assertEqual([[round(v) for v in b] for b in boxes],
                                 [[50, 150, 250, 300]],
                                 f"窗口 (300,0) 内框应为原坐标减偏移: {boxes}")
            self.assertEqual(checked, 1, "x=300,y=0 的偏移窗口应恰好一次")




class SlimHeadTest(unittest.TestCase):
    """maskrcnn18 slim 头（FPN64+两层256FC+4×64 掩码）。"""

    def test_structure_and_param_budget(self):
        from xccv.engine.models.rcnn import RCNNModel

        net = RCNNModel("maskrcnn18", TaskType.SEGMENTATION, 2, device="cpu",
                        use_pretrained=False)._build(
            "maskrcnn18", 2, 320, use_pretrained=False, slim_head=True)
        self.assertEqual(net.backbone.out_channels, 64)
        self.assertEqual(net.roi_heads.box_head.fc6.in_features, 64 * 7 * 7)
        self.assertEqual(net.roi_heads.box_head.fc6.out_features, 256)
        n = sum(p.numel() for p in net.parameters())
        self.assertTrue(11.2e6 < n < 13.8e6,
                        f"slim 参数量超出 12~13M±10%：{n/1e6:.2f}M")
        # 默认（非 slim）结构不受影响：FPN 仍是 256、参数量 ~30M
        net0 = RCNNModel("maskrcnn18", TaskType.SEGMENTATION, 2, device="cpu",
                         use_pretrained=False)._build(
            "maskrcnn18", 2, 320, use_pretrained=False)
        self.assertEqual(net0.backbone.out_channels, 256)
        n0 = sum(p.numel() for p in net0.parameters())
        self.assertGreater(n0, 25e6)

    def test_freeze_backbone_under_slim(self):
        from xccv.engine.models.rcnn import RCNNModel

        net = RCNNModel("maskrcnn18", TaskType.SEGMENTATION, 2, device="cpu",
                        use_pretrained=True)._build(
            "maskrcnn18", 2, 320, use_pretrained=True,
            freeze_backbone=True, slim_head=True)
        body = list(net.backbone.body.parameters())
        self.assertTrue(body)
        self.assertFalse(any(p.requires_grad for p in body),
                         "slim 分支冻结语义须与完整训练一致")
        self.assertTrue(any(p.requires_grad
                            for p in net.backbone.fpn.parameters()))

    def test_meta_roundtrip_rebuilds_slim(self):
        import tempfile
        from pathlib import Path

        import torch

        from xccv.engine.models.rcnn import RCNNModel

        net = RCNNModel("maskrcnn18", TaskType.SEGMENTATION, 2, device="cpu",
                        use_pretrained=False)._build(
            "maskrcnn18", 2, 320, use_pretrained=False, slim_head=True)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "best.pt"
            torch.save({"format": "xccv-rcnn", "arch": "maskrcnn18",
                        "task": "segmentation", "classes": ["a", "b"],
                        "min_size": 320, "slim_head": True,
                        "state_dict": net.state_dict()}, p)
            m = RCNNModel("fasterrcnn", TaskType.DETECTION, 1, device="cpu",
                          use_pretrained=False)
            m.load_weights(p)
            self.assertEqual(m.net.backbone.out_channels, 64,
                             "load_weights 须按 meta slim_head 重建结构")

    def test_converter_mapping_roundtrip(self):
        """tools/convert_mmdet_r18.py 映射表：slim 键逆映射→正向映射=恒等。"""

        from tools.convert_mmdet_r18 import map_key, to_mmdet_for_test
        from xccv.engine.models.rcnn import RCNNModel

        net = RCNNModel("maskrcnn18", TaskType.SEGMENTATION, 2, device="cpu",
                        use_pretrained=False)._build(
            "maskrcnn18", 2, 320, use_pretrained=False, slim_head=True)
        model_sd = net.state_dict()
        fake = {to_mmdet_for_test(k): v for k, v in model_sd.items()}
        self.assertTrue(all(map_key(k) for k in fake),
                        "逆映射键必须都有正向规则")
        rt = {map_key(k): v for k, v in fake.items()}
        self.assertEqual(set(rt), set(model_sd))
        for k, v in rt.items():
            self.assertEqual(v.shape, model_sd[k].shape, k)
        net.load_state_dict(rt, strict=True)

class YoloStopBridgeTest(unittest.TestCase):
    """YOLO 停止通道：trainer 挂在 YOLO 对象上（model.model.trainer），
    置位后走 ultralytics 批级定时停止（避免 CPU 长轮次拖过停止宽限）。"""

    def test_request_trainer_stop_resolves_yolo_object(self):
        from xccv.training.train_worker import (
            _request_trainer_stop,
            _resolve_trainer,
        )

        class _Args:
            time = 0

        class _Trainer:
            def __init__(self):
                self.stop = False
                self.args = _Args()

        class _YoloObj:
            def __init__(self):
                self.trainer = _Trainer()

        class _Model:
            family = "yolo"

            def __init__(self):
                self.model = _YoloObj()

        m = _Model()
        self.assertIs(_resolve_trainer(m), m.model.trainer)
        self.assertTrue(_request_trainer_stop(m))
        self.assertTrue(m.model.trainer.stop)
        self.assertEqual(m.model.trainer.args.time, 1e-6)

        class _Direct:
            def __init__(self):
                self.trainer = _Trainer()

        d = _Direct()
        self.assertTrue(_request_trainer_stop(d))
        self.assertTrue(d.trainer.stop)
        # R-CNN/分类/OCR 无 trainer：返回 False，走 stop_requested 逐批路径
        self.assertFalse(_request_trainer_stop(object()))


class StdinWatcherForkSafetyTest(unittest.TestCase):
    """POSIX stdin 监听不得阻塞在缓冲对象上（fork 子进程 close(stdin) 死锁回归）。"""

    def test_posix_watchers_read_raw_fd(self):
        worker = (ROOT / "xccv" / "training" / "train_worker.py").read_text(
            encoding="utf-8")
        self.assertIn("def _watch_stdin_posix", worker)
        self.assertIn("select.select", worker)
        self.assertNotIn("for line in sys.stdin:", worker)
        self.assertIn("console=False", worker)
        self.assertIn("install_excepthook", worker)
        control = (ROOT / "xccv" / "jobs" / "workers" / "control.py").read_text(
            encoding="utf-8")
        self.assertIn("select.select", control)
        self.assertNotIn("for raw in sys.stdin.buffer:", control)

    @unittest.skipUnless(os.name == "posix", "POSIX fork stdin-lock regression")
    def test_fork_child_can_close_stdin_while_watcher_runs(self):
        import subprocess
        import sys
        import textwrap

        script = textwrap.dedent("""
            import os, sys, threading, time
            from xccv.training.train_worker import _watch_stdin
            stop = threading.Event()
            threading.Thread(target=_watch_stdin, args=(stop,), daemon=True).start()
            time.sleep(0.3)
            pid = os.fork()
            if pid == 0:
                try:
                    sys.stdin.close()
                finally:
                    os._exit(0)
            deadline = time.time() + 10
            while time.time() < deadline:
                done, _ = os.waitpid(pid, os.WNOHANG)
                if done == pid:
                    sys.exit(0)
                time.sleep(0.1)
            os.kill(pid, 9)
            sys.exit(3)
        """)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.Popen([sys.executable, "-c", script],
                                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, env=env)
        try:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                self.fail("fork 子进程关闭 stdin 卡死（监听线程持有缓冲锁）")
        finally:
            if proc.stdin is not None:
                proc.stdin.close()
            if proc.poll() is None:
                proc.kill()
        err = (proc.stderr.read() or b"").decode("utf-8", "replace")
        self.assertEqual(proc.returncode, 0, err)


class TrainingRobustnessTest(unittest.TestCase):
    """训练域健壮性：坏指标/项目文件、删除失败、学习率回退。"""

    def test_load_run_non_dict_history(self):
        import json as _json

        from xccv.training.runs import load_run

        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "20260101_000000_yolo11n"
            run.mkdir()
            (run / "metrics.json").write_text(_json.dumps({
                "status": "completed", "history": [1, 2]}), encoding="utf-8")
            rec = load_run(run)
            self.assertIsNotNone(rec)
            self.assertEqual(rec.epochs_done, 2)

    def test_load_project_file_corrupt_and_old_string_size(self):
        import json as _json
        from unittest import mock

        from xccv.training import project as pj

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad = root / "bad.json"
            bad.write_text("{", encoding="utf-8")
            with self.assertRaises(ValueError):
                pj.load_project_file(bad)
            good = root / "ok.json"
            good.write_text(_json.dumps({
                "name": "p", "dataset_dir": str(root),
                "model_dir": str(root / "m"), "task": "detection",
                "image_size": "oops"}), encoding="utf-8")
            project = pj.load_project_file(good)
            self.assertEqual(project.name, "p")
            # 删除失败不静默成功
            (root / "p").mkdir()
            with mock.patch.object(pj, "PROJECTS_DIR", root), \
                    mock.patch.object(pj.shutil, "rmtree",
                                      side_effect=OSError("locked")), \
                    self.assertRaises(RuntimeError):
                pj.delete_project("p")

    def test_preflight_lr_family_fallback(self):
        from xccv.training.preflight import _suggest_lr

        self.assertEqual(_suggest_lr("yolo11n"), 0.01)
        self.assertEqual(_suggest_lr("yolo11x"), 0.01)
        self.assertEqual(_suggest_lr("maskrcnn_future"), 0.005)
        self.assertIsNone(_suggest_lr("totally_unknown"))


if __name__ == '__main__':
    unittest.main()
