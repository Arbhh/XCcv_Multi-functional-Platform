"""安装态契约测试：对 pip 安装产物（site-packages 中的 xccv 单包）断言。

CI installed-contract job 与本地手工验收共用：在干净 venv 安装 wheel 后，
以 ``python -I tools/installed_contract.py`` 运行（-I 隔离 cwd 与脚本目录，
导入只来自安装产物）。检查项：

- 版本单源一致：xccv.__version__ == 发行元数据，引擎包级 __version__ 同源；
- 引擎公共 API：list_models 目录、result_json 往返、数据集统计（合成标注集）；
- 安装态路径：XCCV_HOME 数据根生效、权重目录落数据根（不写 site-packages）；
- CLI 面：xccv version/doctor、xccv-engine 解析器（随包入口）；
- 入口映射与平台支持判定。

零源码树依赖；numpy/cv2/Pillow/PyYAML 由随包基础依赖提供。
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

FAILURES: list[str] = []


def check(label: str, fn) -> None:
    try:
        fn()
        print(f"[OK] {label}")
    except Exception as e:  # noqa: BLE001 - 契约失败逐项记录
        FAILURES.append(f"{label}: {type(e).__name__}: {e}")
        print(f"[FAIL] {label}: {type(e).__name__}: {e}")


def _t1_version_single_source() -> None:
    from importlib.metadata import version

    import xccv
    import xccv.engine

    assert xccv.__version__ == version("xccv"), (xccv.__version__, version("xccv"))
    # 引擎包级 __version__ 单源回退链（元数据缺失时回落应用版本，二者一致）
    assert xccv.engine.__version__ == xccv.__version__
    assert not hasattr(sys, "frozen") or not sys.frozen


def _t2_engine_public_api() -> None:
    from xccv.engine import list_models

    models = list_models()
    assert models, "模型目录为空"
    names = [m["name"] if isinstance(m, dict) else getattr(m, "name", None)
             for m in models]
    assert all(names), names


def _t3_result_json_roundtrip() -> None:
    from xccv.engine.result_json import build_result_json, save_result_json

    payload = build_result_json(
        task="detection",
        source={"file": "a.png", "path": "/tmp/a.png", "width": 64, "height": 64},
        model={"file": "best.pt", "name": "demo"},
        inference={"conf": 0.25, "iou": 0.2},
        prediction={"boxes": [[0, 0, 10, 10]], "labels": [0], "scores": [0.9]},
        classes=["scratch"],
    )
    assert payload["task"] == "detection" and payload["detections"] is not None
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "r.json"
        save_result_json(out, payload)
        back = json.loads(out.read_text(encoding="utf-8"))
    assert back["task"] == payload["task"]
    assert back["model"]["name"] == "demo"


def _t4_dataset_stats_synthetic() -> None:
    import cv2
    import numpy as np

    from xccv.engine.dataset.stats import collect_stats

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "images").mkdir()
        for i in range(2):
            img = root / "images" / f"a{i}.png"
            cv2.imwrite(str(img), np.zeros((32, 32, 3), np.uint8))
            (root / "images" / f"a{i}.json").write_text(json.dumps({
                "version": "5.2.0", "shapes": [
                    {"label": "scratch", "points": [[2, 2], [10, 10]],
                     "shape_type": "rectangle"}],
                "imagePath": f"a{i}.png", "imageData": None,
                "imageWidth": 32, "imageHeight": 32,
            }, ensure_ascii=False), encoding="utf-8")
        stats = collect_stats("detection", root)
        assert stats.classes == ["scratch"], stats.classes
        assert stats.n_images == 2 and stats.n_labeled == 2


def _t5_installed_paths_data_root() -> None:
    from xccv import app_paths
    from xccv.engine import app_bridge

    assert app_paths.is_installed(), "xccv 应处于 site-packages 安装态"
    assert app_paths.is_pip_install()
    with tempfile.TemporaryDirectory() as td:
        os.environ["XCCV_HOME"] = td
        try:
            assert Path(os.path.realpath(td)) == app_paths.data_root()
            assert Path(os.path.realpath(td)) == app_paths.app_root()
            weights = app_bridge.weights_dir_or_none()
            assert weights is not None
            assert Path(os.path.realpath(td) + "/weights") == weights
        finally:
            os.environ.pop("XCCV_HOME", None)
    # site-packages 零写入：运行根不含 venv 路径
    root_text = str(app_paths.app_root())
    assert "site-packages" not in root_text, root_text


def _t6_cli_surface() -> None:
    from xccv.cli import main
    from xccv.engine.cli import build_parser as engine_parser

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert main(["version"]) == 0
        assert main(["doctor"]) == 0
    assert "xccv" in buf.getvalue()
    engine_parser().parse_args(
        ["predict", "--model", "m.pt", "--image", "x.png", "--device", "cpu"])


def _t7_entrypoints_and_platform_support() -> None:
    from xccv import entrypoints

    assert len(entrypoints.SHELL_KEYS) == 10
    # pip 安装态无桌面壳：返回空串而非异常
    assert entrypoints.resolve_shell_exe("main") == ""
    assert entrypoints.platform_supported("training")
    assert not entrypoints.platform_supported("csharp_test", is_windows=False)


def main() -> int:
    check("版本单源（xccv / xccv-engine / 元数据）", _t1_version_single_source)
    check("引擎公共 API（list_models）", _t2_engine_public_api)
    check("result_json 往返", _t3_result_json_roundtrip)
    check("数据集统计（合成标注集）", _t4_dataset_stats_synthetic)
    check("安装态路径与数据根（XCCV_HOME / weights / 零 site-packages 写入）",
          _t5_installed_paths_data_root)
    check("CLI 面（xccv / xccv-engine）", _t6_cli_surface)
    check("入口映射与平台支持", _t7_entrypoints_and_platform_support)
    if FAILURES:
        print(f"安装态契约：{len(FAILURES)} 项失败")
        return 1
    print("安装态契约：全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
