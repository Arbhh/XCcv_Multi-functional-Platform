/* Self-drawn title bar for desktop-shell pages that do not use the app's
   React shell (the flow canvas page and the defect synthesis page). The
   desktop shell loads this script into the page; everywhere else it is inert.

   Pages reserve the bar height themselves if needed: the script sets the
   `xc-legacy-chrome` class on <html> and the `--xc-titlebar-reserve`
   variable, and draws a transparent top border of that height on <body> so
   in-flow and body-relative content starts below the bar. A page may restyle
   the bar through `--xc-lt-bg` / `--xc-lt-fg`.

   It also carries the page discipline the app shell applies to its own
   pages: no browser context menu, and script errors forwarded to the shell
   log. */
(function () {
  'use strict';
  if (window.top !== window) return;
  var internals = window.__TAURI_INTERNALS__;
  if (!internals || typeof internals.invoke !== 'function') return;

  var BAR_ID = 'xc-legacy-titlebar';
  var HEIGHT = 34;
  var CSS = [
    'html.xc-legacy-chrome { --xc-titlebar-reserve: ' + HEIGHT + 'px; }',
    'html.xc-legacy-chrome > body { box-sizing: border-box; border-top: ' + HEIGHT + 'px solid transparent; }',
    '#' + BAR_ID + ' { position: fixed; top: 0; left: 0; right: 0; height: ' + HEIGHT + 'px;',
    '  z-index: 2147483647; display: flex; align-items: center; user-select: none;',
    '  -webkit-user-select: none; background: var(--xc-lt-bg, #1f2329);',
    '  color: var(--xc-lt-fg, #e6e6e6); font: 15px/1 "Segoe UI", "Microsoft YaHei", sans-serif; }',
    '#' + BAR_ID + ' .xc-lt-title { padding: 0 0 0 12px; overflow: hidden; white-space: nowrap;',
    '  text-overflow: ellipsis; max-width: 70%; }',
    '#' + BAR_ID + ' .xc-lt-stretch { flex: 1; align-self: stretch; }',
    '#' + BAR_ID + ' .xc-lt-btn { width: 46px; height: ' + HEIGHT + 'px; margin: 0; padding: 0;',
    '  border: 0; background: transparent; color: inherit; display: flex;',
    '  align-items: center; justify-content: center; cursor: default; }',
    '#' + BAR_ID + ' .xc-lt-btn:hover { background: rgba(255, 255, 255, 0.14); }',
    '#' + BAR_ID + ' .xc-lt-btn:active { background: rgba(255, 255, 255, 0.24); }',
    '#' + BAR_ID + ' .xc-lt-close:hover { background: #e81123; color: #fff; }',
    '#' + BAR_ID + ' .xc-lt-close:active { background: #f1707a; color: #fff; }'
  ].join('\n');
  var ICONS = {
    minimize: '<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><path d="M0 5h10" stroke="currentColor" stroke-width="1"/></svg>',
    toggle: '<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><rect x="0.5" y="0.5" width="9" height="9" fill="none" stroke="currentColor" stroke-width="1"/></svg>',
    close: '<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><path d="M0 0l10 10M10 0L0 10" stroke="currentColor" stroke-width="1"/></svg>'
  };

  // ---- page discipline (same as the app shell pages) ----
  document.addEventListener('contextmenu', function (e) { e.preventDefault(); });
  var report = function (kind, text) {
    try { internals.invoke('page_log', { kind: kind, text: String(text).slice(0, 1500) }); }
    catch (e) { /* nothing to report to */ }
  };
  window.addEventListener('error', function (e) {
    report('error', String(e.message || '') + ' @' + String(e.filename || '') + ':' + String(e.lineno || ''));
  });
  window.addEventListener('unhandledrejection', function (e) {
    var r = e && e.reason;
    report('rejection', String((r && r.message) || r));
  });

  function windowLabel() {
    var meta = internals.metadata;
    return meta && meta.currentWindow ? meta.currentWindow.label : '';
  }

  function win(cmd, extra) {
    var args = Object.assign({}, extra || {});
    var label = windowLabel();
    if (label) args.label = label;
    return internals.invoke('plugin:window|' + cmd, args);
  }

  function boot() {
    var root = document.documentElement;
    var body = document.body;
    if (!root || !body || document.getElementById(BAR_ID)) return;
    root.classList.add('xc-legacy-chrome');

    var style = document.createElement('style');
    style.id = BAR_ID + '-style';
    style.textContent = CSS;
    (document.head || root).appendChild(style);

    var bar = document.createElement('div');
    bar.id = BAR_ID;
    bar.setAttribute('data-tauri-drag-region', '');
    bar.innerHTML =
      '<span class="xc-lt-title" data-tauri-drag-region></span>' +
      '<span class="xc-lt-stretch" data-tauri-drag-region></span>' +
      '<button type="button" class="xc-lt-btn" data-cmd="minimize">' + ICONS.minimize + '</button>' +
      '<button type="button" class="xc-lt-btn" data-cmd="toggle_maximize">' + ICONS.toggle + '</button>' +
      '<button type="button" class="xc-lt-btn xc-lt-close" data-cmd="close">' + ICONS.close + '</button>';
    body.appendChild(bar);

    // Dragging and double-click maximize come from the shell's own
    // `data-tauri-drag-region` handling; the buttons only forward clicks.
    bar.addEventListener('click', function (e) {
      var btn = e.target.closest ? e.target.closest('.xc-lt-btn') : null;
      if (!btn) return;
      e.preventDefault();
      win(btn.getAttribute('data-cmd')).catch(function () {});
    });

    var titleEl = bar.querySelector('.xc-lt-title');
    var fallback = function () { titleEl.textContent = document.title || ''; };
    win('title').then(function (title) {
      titleEl.textContent = title || document.title || '';
    }, fallback);
    // 页面词表晚到或语言热切换时同步自绘标题栏与原生窗口标题。
    window.__xcUpdateTitle = function (title) {
      var value = String(title || document.title || '');
      titleEl.textContent = value;
      win('set_title', { value: value }).catch(function () {});
    };
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
