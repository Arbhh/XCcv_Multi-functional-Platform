"""Annotation platform web host window: standalone QtWebEngine window for the Web annotator.

Mirrors the other platform web hosts (testing/training/tools): the page bundle is
shared, this window only mounts the view, the bridge host, and the common GUI hooks.
Route: `?route=annotate` (standalone platform window, not embedded in the main shell).
Optional dataset argument (argv[1] / single-instance forward) is forwarded to the
page as `&dataset=<quoted path>` and as the `annot.open_dir` bridge event.
"""

if __name__ == "__main__":  # -m 直启先亮加载中界面，再做模块级导入
    from xccv.platform_entry import early_splash

    early_splash("annotation", "标注平台")

import logging
import os
import sys
import urllib.parse

# QtWebEngine must be imported before QApplication; disable GPU/sandbox for
# industrial PC stability (same policy as other web shells)
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu")
from PyQt5.QtCore import QCoreApplication
from PyQt5.QtCore import Qt as _Qt
from PyQt5.QtWidgets import QApplication as _QApp

# Per-shell application name isolates QtWebEngine profile dirs (multi-platform
# concurrent instances must not fight over Chromium single-instance locks)
QCoreApplication.setApplicationName("XCcv-annotation-web")
if _QApp.instance() is None:
    _QApp.setAttribute(_Qt.AA_ShareOpenGLContexts, True)
from PyQt5.QtWidgets import QMainWindow

from ..bridge.backend import BridgeBackend
from ..bridge.web_platform import install_common_gui
from ..bridge.web_shell import WebShellMixin
from ..i18n import tr
from ..ui_widgets import window_icon

log = logging.getLogger(__name__)


def _route_query(dataset: str | None) -> str:
    query = "route=annotate"
    if dataset:
        query += "&dataset=" + urllib.parse.quote(str(dataset), safe="")
    return query


class AnnotatorWebWindow(WebShellMixin, QMainWindow):
    """Standalone web window for the annotation platform."""

    def __init__(self, backend: BridgeBackend | None = None,
                 dataset: str | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("标注平台"))
        self.setWindowIcon(window_icon("annotation.png"))
        self.resize(1520, 940)
        self.backend = backend or BridgeBackend()
        install_common_gui(self.backend, self)
        self._init_web_shell(self.backend, _route_query(dataset))

    def on_platform_message(self, args: list) -> None:
        """Single-instance activation: show window and forward optional dataset."""
        self.show()
        self.raise_()
        self.activateWindow()
        root = str(args[0]).strip() if args else ""
        if root:
            try:
                self.backend.publish("annot.open_dir", {"root": root})
            except Exception:
                log.debug("annot.open_dir publish failed", exc_info=True)

    def closeEvent(self, event):
        try:
            self.host.close()
        except Exception:  # closing is idempotent; never raise on teardown
            log.warning("bridge host close degraded", exc_info=True)
        try:
            self.backend.shutdown()
        except Exception:
            log.warning("bridge backend shutdown degraded", exc_info=True)
        try:
            from .anno_session import shutdown_anno_session
            from .sam_session import shutdown_sam_session

            shutdown_sam_session()
            shutdown_anno_session()
        except Exception:
            log.debug("annotation sessions shutdown skipped", exc_info=True)
        super().closeEvent(event)


def main() -> None:
    from ..platform_entry import run_platform

    dataset = next((a for a in sys.argv[1:] if not a.startswith("-")), None)

    def build():
        return AnnotatorWebWindow(dataset=dataset)

    run_platform("annotation", "标注平台", build, heavy=False, enable_logging=False)


if __name__ == "__main__":
    main()
