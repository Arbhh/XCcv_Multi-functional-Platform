"""Shared preference file watcher (zero Qt): cross-process language/theme sync.

The desktop shell runs one process per platform, while the language and theme
preferences live in platform-wide shared files. The former Qt hosts were
notified through QFileSystemWatcher; a headless host polls instead (content
digest) and reports changes to a callback, which republishes them on the
bridge event bus so pages switch in place.
"""

from __future__ import annotations

import hashlib
import logging
import threading

log = logging.getLogger(__name__)

_POLL_SEC = 1.0


class PrefWatcher:
    """Poll shared preference files and report which one changed.

    ``on_change(kind)`` is called with ``"language"`` or ``"theme"`` on the
    watcher thread; the first snapshot only records the initial state.
    """

    def __init__(self, on_change, lang_file, theme_file,
                 interval: float = _POLL_SEC):
        self.on_change = on_change
        self.lang_file = lang_file
        self.theme_file = theme_file
        self.interval = interval
        self._last = None
        self._stop = threading.Event()
        self._thread = None

    @staticmethod
    def _digest(path) -> str:
        try:
            return hashlib.sha1(path.read_bytes()).hexdigest()
        except OSError:
            return ""

    def poll_once(self) -> list[str]:
        """Compare against the last snapshot; return the kinds that changed."""
        snap = (self._digest(self.lang_file), self._digest(self.theme_file))
        if self._last is None:
            self._last = snap
            return []
        changed = []
        if snap[0] != self._last[0]:
            changed.append("language")
        if snap[1] != self._last[1]:
            changed.append("theme")
        self._last = snap
        for kind in changed:
            try:
                self.on_change(kind)
            except Exception:  # 回调异常不终止监视线程
                log.warning("preference change callback failed: %s", kind, exc_info=True)
        return changed

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="pref-watch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(self.interval * 2 + 1)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll_once()
            self._stop.wait(self.interval)
