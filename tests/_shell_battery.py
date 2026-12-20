"""壳层命令电池：零 torch 进程内逐条调用桥命令，验证壳层不依赖模型链。

被 test_decoupling_guards 以子进程方式运行，也可手工执行：

    python -m tests._shell_battery            # 开发解释器 + ML 模块导入阻断器
    venv-shell\\Scripts\\python.exe -m tests._shell_battery --no-blocker

阻断器在导入 xccv 之前装到 sys.meta_path：torch/torchvision/ultralytics 等
一律 ModuleNotFoundError，等价于无 torch 的纯壳 venv。临时项目/数据集建在
临时目录（重定向 PROJECTS_DIR 与流程运行日志目录），不触碰用户数据；
电池只跑只读或只写临时目录的命令，不拉起引擎子进程。
退出码 0=全部符合预期且进程内未装载任何 ML 模块；1=有失败（逐条打印）。
"""

from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ML_PACKAGES = ("torch", "torchvision", "ultralytics", "onnx", "onnxruntime",
               "openvino", "tensorrt", "timm", "transformers", "anomalib",
               "sklearn", "skimage")


def install_ml_blocker() -> None:
    """把 ML 模块的导入改成 ModuleNotFoundError（模拟纯壳 venv）。"""

    class _Blocker:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in ML_PACKAGES:
                raise ModuleNotFoundError(
                    f"No module named '{name}'（壳层命令电池：ML 模块导入阻断）")
            return

    sys.meta_path.insert(0, _Blocker())


def _write_image(path: Path, w=48, h=32) -> None:
    import cv2
    import numpy as np

    img = np.zeros((h, w, 3), np.uint8)
    img[8:24, 12:36] = (0, 140, 255)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def _invert_flow(image: Path) -> dict:
    return {"schema": 3, "nodes": [
        {"id": 1, "type": "xccv2/image_loader",
         "properties": {"path": str(image), "is_grayscale": False}},
        {"id": 2, "type": "xccv2/invert", "properties": {}}],
        "links": [[1, 1, 0, 2, 0]]}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # 只统计阻断器装上之后新装载的模块：测试运行器的启动预载（VC 运行库
    # 预载会先 import sklearn）发生在本模块运行之前，与壳层依赖无关
    baseline = set(sys.modules)
    if "--no-blocker" not in argv:
        install_ml_blocker()
        try:
            import torch  # noqa: F401
            print("shell-battery FAIL：ML 模块导入阻断器未生效")
            return 1
        except ModuleNotFoundError:
            pass

    import xccv.training.project as proj_mod
    from xccv.bridge.backend import BridgeBackend
    from xccv.bridge.catalog import handler
    from xccv.bridge.errors import BridgeError
    from xccv.modeltools import flow_session as fs

    failures: list = []

    with tempfile.TemporaryDirectory(prefix="xccv_shell_battery_") as td:
        root = Path(td)
        proj_mod.PROJECTS_DIR = root / "projects"
        fs._RUN_LOG_DIR = root / "flow_logs"
        ds = root / "数据集"
        img = ds / "a.png"
        _write_image(img)
        (ds / "a.json").write_text(json.dumps({
            "imagePath": "a.png", "imageHeight": 32, "imageWidth": 48,
            "shapes": [{"label": "defect", "shape_type": "rectangle",
                        "points": [[4, 4], [20, 20]]}]}), encoding="utf-8")
        ok_dir = ds / "OK"
        _write_image(ok_dir / "c.png")
        (ok_dir / "c.json").write_text(
            json.dumps({"imagePath": "c.png", "shapes": []}), encoding="utf-8")
        run_dir = root / "runs" / "20260101_120000_yolo11n"
        run_dir.mkdir(parents=True)
        (run_dir / "metrics.json").write_text(json.dumps({
            "status": "completed", "duration_sec": 65,
            "config": {"model_name": "yolo11n", "epochs": 10},
            "final": {"map50": 0.5}, "history": [{"epoch": 1, "train_loss": 1.0}],
            "confusion_matrix": [[2, 0], [0, 3]], "classes": ["a", "b"],
            "dataset_fingerprint": "v2:same"}), encoding="utf-8")
        flow_file = root / "流程.json"
        flow_file.write_text(json.dumps(_invert_flow(img), ensure_ascii=False),
                             encoding="utf-8")
        from xccv.engine import flow_package as fp

        xvap = root / "流程包.xvap"
        fp.save_xvap(xvap, _invert_flow(img), {})

        be = BridgeBackend()
        cases = [
            ("system.bootstrap", {}, None),
            ("home.recent_projects", {}, None),
            ("project.create", {"name": "电池项目", "dataset_dir": str(ds),
                                "task": "detection", "model_name": "yolo11n"}, None),
            ("project.list", {}, None),
            ("project.get", {"name": "电池项目"}, None),
            ("project.save", {"name": "电池项目", "params": {"epochs": 60}}, None),
            ("dataset.stats", {"name": "电池项目"}, None),
            ("dataset.health", {"name": "电池项目"}, None),
            ("training.preflight", {"name": "电池项目"}, None),
            ("recommend.settings", {"name": "电池项目"}, None),
            ("augment.preview", {"name": "电池项目"}, None),
            ("training.models", {"task": "detection"}, None),
            ("training.models", {"task": "classification"}, None),
            ("training.models", {"task": "anomaly"}, None),
            ("training.models", {"task": "no_such_task"}, "bad_args"),
            ("training.history", {"run_dir": str(run_dir)}, None),
            ("compare.data", {"project": "电池项目", "run_dirs": [str(run_dir)]}, None),
            ("dataset.grid", {"dataset_dir": str(ds)}, None),
            ("image.load", {"path": str(img), "max_side": 32}, None),
            ("testing.list_images", {"folder": str(ds)}, None),
            ("testing.model_info", {}, None),
            ("review.state", {}, None),
            ("review.groups", {"thresholds": {}, "scope": "evaluated"}, "bad_args"),
            ("review.sweep", {"dim": "score", "scope": "evaluated"}, "bad_args"),
            ("review.metrics", {"dim": "score", "thr": 0.5, "scope": "evaluated"}, "bad_args"),
            ("review.verdicts", {}, "bad_args"),
            ("tools.state", {}, None),
            ("tools.dataop", {"tool": "label_replace", "action": "preview",
                              "args": {"src": str(ds), "old": "defect", "new": "ng"}}, None),
            ("tools.dataop", {"tool": "label_replace", "action": "estimate",
                              "args": {"src": str(ds), "old": "defect", "new": "ng"}}, None),
            ("tools.cancel", {"kind": "prune"}, None),
            ("deploy.status", {}, None),
            ("deploy.models", {}, None),
            ("deploy.apis", {}, None),
            ("deploy.metrics", {}, None),
            ("deploy.csharp", {}, None),
            ("training.state", {}, None),
            ("training.stop", {}, None),
            ("flow.node_library", {}, None),
            ("flow.custom_list", {}, None),
            ("flow.custom_template", {"kind": "script"}, None),
            ("flow.list_images", {"dir": str(ds)}, None),
            ("flow.image_data", {"path": str(img)}, None),
            ("flow.new_flow", {"dir": str(root)}, None),
            ("flow.op_run", {"op": "invert", "image": str(img)}, None),
            ("flow.chain_run", {"steps": [{"op": "invert"}], "image": str(img)}, None),
            ("flow.preview", {"node_id": 2}, None),
            ("flow.run", {"flow_path": str(flow_file)}, None),
            ("flow.pack", {"flow_path": str(flow_file)}, None),
            ("flow.unpack", {"path": str(xvap)}, None),
            ("flow.batch_state", {}, None),
            ("flow.batch_stop", {}, None),
            ("annot.list", {"root": str(ds)}, None),
            ("annot.open", {"root": str(ds), "path": str(img)}, None),
            ("annot.save", {"root": str(ds), "path": str(img), "shapes": [
                {"label": "defect", "points": [[4, 4], [20, 20]],
                 "shape_type": "rectangle"}]}, None),
            ("annot.classes", {"root": str(ds)}, None),
            ("annot.prefs_get", {}, None),
            ("sam.params", {}, None),
            ("annot.open", {"root": str(ds), "path": str(ds / "missing.png")}, "bad_args"),
            ("sam.models", {}, None),
            ("anno.batch_cancel", {}, None),
            ("project.delete", {"name": "电池项目"}, None),
        ]
        try:
            for cmd, args, expect_code in cases:
                try:
                    handler(cmd)(be, dict(args))
                    if expect_code is not None:
                        failures.append(f"{cmd}: 期望 BridgeError({expect_code})，实际成功")
                except BridgeError as e:
                    if e.code != expect_code:
                        failures.append(f"{cmd}: 期望 {expect_code}，实际 {e.code}: {e}")
                except Exception as e:  # noqa: BLE001  电池逐条收集，不中断
                    tb = traceback.extract_tb(e.__traceback__)[-1]
                    failures.append(f"{cmd}: {type(e).__name__}: {str(e)[:160]}"
                                    f" @ {tb.filename.split('xccv')[-1]}:{tb.lineno}")
        finally:
            be.shutdown()

    loaded = sorted({m.split(".")[0] for m in set(sys.modules) - baseline}
                    & set(ML_PACKAGES))
    if loaded:
        failures.append(f"进程内装载了 ML 模块：{loaded}")
    if failures:
        print(f"shell-battery FAIL（{len(failures)} 项）python={sys.executable}")
        for line in failures:
            print("  ✘", line)
        return 1
    print(f"shell-battery OK（{len(cases)} 条命令，零 ML 模块装载）python={sys.executable}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
