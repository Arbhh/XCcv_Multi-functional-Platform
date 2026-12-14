# 训练页快照生成器：ProjectWindow 信息页/训练页结构 →
# tests/modules/snapshots/training_pages.json。有意变更页面结构后重跑，
# 并在 CHANGELOG 登记结构变化。
# 跑法：python tools/gen_training_snapshot.py（仓库根下的任意 venv 均可）
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(ROOT))

from PyQt5.QtCore import Qt  # noqa: F401  Qt 供分支扩展使用
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QGroupBox,
    QLabel,
    QPushButton,
    QRadioButton,
    QToolButton,
    QWidget,
)

_APP = QApplication.instance() or QApplication(sys.argv)

from xccv.i18n import set_lang

set_lang("zh")

from tests.synthetic import make_classification_dataset, make_labelme_dataset
from xccv.training import project as project_mod
from xccv.training.project import create_project, load_project
from xccv.training.training_window import ProjectWindow

tmp = tempfile.TemporaryDirectory()
project_mod.PROJECTS_DIR = Path(tmp.name) / "projects"
cls_dir, _ = make_classification_dataset(Path(tmp.name) / "cls", per_class=4)
det_dir, _ = make_labelme_dataset(Path(tmp.name) / "det", n_images=4)
create_project("snap_cls", str(cls_dir), "", "anomaly")
create_project("snap_det", str(det_dir), "", "detection")

pw = ProjectWindow(load_project("snap_det"))
stack = pw.detail_stack


def sig(page):
    out = []

    def rec(w):
        name = type(w).__name__
        obj = w.objectName() or ""
        text = ""
        if isinstance(w, (QLabel, QPushButton, QCheckBox, QRadioButton,
                          QToolButton)):
            text = w.text()
        elif isinstance(w, QGroupBox):
            text = w.title()
        elif type(w).__name__ == "CollapsibleSection":
            text = str(getattr(w, "title", ""))
        # 动态内容归一（快照口径：结构锁不含运行时刻/随机文件名/尺寸）
        if re.search(r"\d{4}-\d{2}-\d{2}", text) or \
                re.search(r"\d{1,2}:\d{2}(:\d{2})?", text):
            text = re.sub(r"\d{4}-\d{2}-\d{2}[ T]?(\d{1,2}:)?\d{1,2}:\d{2}",
                          "<ts>", text)
            text = re.sub(r"\d{1,2}:\d{2}(:\d{2})?", "<ts>", text)
        text = re.sub(r"img\d+\.(png|jpg|jpeg|bmp)", "img<N>.<ext>", text)
        text = re.sub(r"\d+×\d+", "<WxH>", text)
        text = re.sub(r"\d+\s*/\s*\d+", "<N>/<M>", text)
        out.append(name + (f"[{obj}]" if obj else "")
                   + (f"“{text}”" if text else ""))
        for c in w.children():
            if isinstance(c, QWidget) and type(c).__name__ != "QMenu":
                rec(c)

    rec(page)
    return out


snap = {"info": sig(stack.widget(0)), "train": sig(stack.widget(1))}
out_dir = ROOT / "tests" / "modules" / "snapshots"
out_dir.mkdir(exist_ok=True)
(out_dir / "training_pages.json").write_text(
    json.dumps(snap, ensure_ascii=False, indent=1), encoding="utf-8")
print("info nodes:", len(snap["info"]), "train nodes:", len(snap["train"]))
pw.close()
tmp.cleanup()
set_lang("zh")
print("SNAPSHOT WRITTEN")
