/* Transport between the flow canvas page and its Python canvas bridge.
 *
 * Desktop shell: the page talks to the loopback bridge host over WebSocket
 * (endpoint handed over by the shell) and owns the file pickers and message
 * boxes itself; an action that needs a path is answered here and the chosen
 * path is sent on with the same action.
 * No shell: messages are logged (development fallback). */
(function () {
  'use strict';

  var internals = window.__TAURI_INTERNALS__;
  var SHELL = !!(internals && typeof internals.invoke === 'function');
  var EVENT_NAME = 'flow.canvas_event';

  var T = function (s) { return window.__trTxt ? window.__trTxt(s) : s; };
  var setStatus = function (s) { if (window.setStatus) window.setStatus(s); };
  var fail = function (e) { setStatus(T('操作失败') + ': ' + (e && e.message ? e.message : e)); };

  // ================= shell transport (loopback WebSocket) =================
  var ws = null, seq = 0, pending = {}, outbox = [], retry = 0, timer = 0, startPath = '';

  function sendRaw(args) {
    return new Promise(function (resolve, reject) {
      var id = ++seq;
      var go = function () {
        pending[id] = { resolve: resolve, reject: reject };
        ws.send(JSON.stringify({ id: id, cmd: 'flow.canvas', args: args }));
      };
      if (ws && ws.readyState === 1) go(); else outbox.push(go);
    });
  }

  function flush() {
    var queue = outbox;
    outbox = [];
    queue.forEach(function (go) { go(); });
  }

  function schedule() {
    if (timer) return;
    retry += 1;
    timer = window.setTimeout(function () { timer = 0; connect(); }, Math.min(8000, 400 * retry));
  }

  function connect() {
    internals.invoke('bridge_config').then(function (cfg) {
      var url = 'ws://127.0.0.1:' + cfg.port + '/__bridge/ws?token=' + encodeURIComponent(cfg.token);
      var sock = new WebSocket(url);
      ws = sock;
      sock.onopen = function () {
        if (ws !== sock) return;
        retry = 0;
        // Handshake first: the bridge answers with the node library and texts,
        // and everything queued before goes out after them.
        sendRaw({ action: 'js_ready' }).then(function () {
          if (ws !== sock) return;
          flush();
          if (startPath) {
            // The file named on the command line loads without a picker.
            var path = startPath;
            startPath = '';
            sendRaw({ action: 'open', path: path }).catch(fail);
          }
        }, function () { if (ws === sock) { sock.close(); } });
      };
      sock.onmessage = function (ev) {
        var msg = JSON.parse(ev.data);
        if (msg.event) {
          if (msg.event === EVENT_NAME) onEvent(msg.data);
          // 语言在别的窗口切换后，桥宿主推送系统事件：重取词表并重绘。
          if (msg.event === 'system.language' || msg.event === 'system.theme') {
            sendRaw({ action: 'i18n' }).catch(function () {});
          }
          return;
        }
        var p = pending[msg.id];
        if (!p) return;
        delete pending[msg.id];
        if (msg.ok) p.resolve(msg.data);
        else p.reject((msg.error && msg.error.message) || 'bridge error');
      };
      sock.onclose = function () {
        if (ws !== sock) return;
        ws = null;
        Object.keys(pending).forEach(function (id) {
          pending[id].reject('bridge closed');
          delete pending[id];
        });
        schedule();
      };
    }, schedule);
  }

  // ================= events =================
  function onEvent(payload) {
    if (SHELL && shellEvent(payload)) return;
    if (window.handleEvent) window.handleEvent(payload);
  }

  // ================= shell-side dialogs and message boxes =================
  function dialog() { return window.__TAURI__ && window.__TAURI__.dialog; }

  function pickFile(opts) {
    var d = dialog();
    return d ? d.open(opts) : Promise.resolve(null);
  }

  function pickSave(opts) {
    var d = dialog();
    return d ? d.save(opts) : Promise.resolve(null);
  }

  function filters() {
    var all = { name: T('所有文件 (*)'), extensions: ['*'] };
    return {
      flow: [{ name: T('流程图 (*.json)'), extensions: ['json'] }],
      flowOrPack: [{ name: T('流程包/流程图 (*.xvap *.json)'), extensions: ['xvap', 'json'] }],
      pack: [{ name: T('流程包 (*.xvap)'), extensions: ['xvap'] }],
      model: [{ name: T('模型权重 (*.pt *.engine *.ovir);;所有文件 (*)'), extensions: ['pt', 'engine', 'ovir'] }, all],
      param: [{ name: T('图片/模型/流程 (*.jpg *.jpeg *.png *.bmp *.pt *.engine *.ovir *.json *.xvap);;所有文件 (*)'),
                extensions: ['jpg', 'jpeg', 'png', 'bmp', 'pt', 'engine', 'ovir', 'json', 'xvap'] }, all],
      image: [{ name: T('图片 (*.jpg *.jpeg *.png *.bmp)'), extensions: ['jpg', 'jpeg', 'png', 'bmp'] }],
    };
  }

  function shellAct(action, msg) {
    var f = filters();
    switch (action) {
      case 'new':
        return pickSave({ title: T('新建流程图（选择保存位置并命名）'), defaultPath: 'flow.json', filters: f.flow })
          .then(function (p) { return p ? sendRaw({ action: 'new', path: p }) : null; });
      case 'open':
        return pickFile({ title: T('打开流程'), multiple: false, directory: false, filters: f.flowOrPack })
          .then(function (p) { return p ? sendRaw({ action: 'open', path: p }) : null; });
      case 'new_from_template':
        return sendRaw({ action: 'templates' });
      case 'pick_model':
        return pickFile({ title: T('选择模型文件'), multiple: false, directory: false, filters: f.model })
          .then(function (p) { return p ? sendRaw({ action: 'pick_model', node_id: msg.node_id, path: p }) : null; });
      case 'pick_param_file':
        return pickFile({ title: T('选择文件'), multiple: false, directory: false, filters: f.param })
          .then(function (p) {
            return p ? sendRaw({ action: 'pick_param_file', node_id: msg.node_id, key: msg.key, path: p }) : null;
          });
      case 'pick_param_folder':
        return pickFile({ title: T('选择文件夹'), directory: true, multiple: false })
          .then(function (p) {
            return p ? sendRaw({ action: 'pick_param_file', node_id: msg.node_id, key: msg.key, path: p }) : null;
          });
      case 'pick_image':
        return pickFile({ title: T('选择用于框选区域的图片'), multiple: false, directory: false, filters: f.image })
          .then(function (p) { return p ? sendRaw({ action: 'pick_image', node_id: msg.node_id, path: p }) : null; });
      default:
        return sendRaw(msg);
    }
  }

  function shellEvent(payload) {
    var ev = payload.event, f;
    if (ev === 'i18n') {
      window.__I18N_EN = payload.table || {};
      window.__I18N_REV = payload.reverse || {};
      if (window.__applyI18N) window.__applyI18N();
      return true;
    }
    if (ev === 'need_save_path') {
      f = filters();
      pickSave({
        title: payload.kind === 'xvap' ? T('打包流程') : T('保存流程图'),
        defaultPath: payload.name || (payload.kind === 'xvap' ? 'flow.xvap' : 'flow.json'),
        filters: payload.kind === 'xvap' ? f.pack : f.flow,
      }).then(function (p) {
        if (!p) return null;
        // The bridge stashed the flow; only the path goes back.
        return sendRaw({ action: payload.kind === 'xvap' ? 'save_xvap' : 'save_json', path: p });
      }).catch(fail);
      return true;
    }
    if (ev === 'templates') {
      if (payload.items && payload.items.length) chooseTemplate(payload.items);
      return true;
    }
    if (ev === 'info') {
      showModal({ title: payload.title, text: payload.text });
      return true;
    }
    if (ev === 'problems') {
      showModal({ title: payload.title, headline: payload.headline, list: payload.problems || [] });
      return true;
    }
    return false;
  }

  // ---- in-page message box / template chooser ----
  var MODAL_ID = 'cb-modal', STYLE_ID = 'cb-modal-style';
  var MODAL_CSS = [
    '#' + MODAL_ID + '{position:fixed;left:0;top:0;right:0;bottom:0;background:rgba(15,23,42,.45);z-index:60;',
    '  display:none;align-items:center;justify-content:center;font-family:"Microsoft YaHei",sans-serif;color:#1e293b}',
    '#' + MODAL_ID + ' .cb-card{background:#fff;border-radius:12px;padding:14px 18px;width:440px;max-width:92vw;',
    '  max-height:80vh;display:flex;flex-direction:column;box-shadow:0 10px 40px rgba(15,23,42,.35)}',
    '#' + MODAL_ID + ' h4{margin:0 0 8px;font-size:15px;color:#0f172a}',
    '#' + MODAL_ID + ' .cb-head{font-size:13px;color:#475569;margin-bottom:6px}',
    '#' + MODAL_ID + ' .cb-text{font-size:13px;line-height:1.6;white-space:pre-wrap;word-break:break-all}',
    '#' + MODAL_ID + ' ul{margin:0;padding-left:18px;overflow:auto;font-size:13px;line-height:1.6}',
    '#' + MODAL_ID + ' li{margin:2px 0}',
    '#' + MODAL_ID + ' select{width:100%;padding:6px 8px;border:1px solid #cbd5e1;border-radius:6px;',
    '  font-size:13px;background:#fff;color:#0f172a}',
    '#' + MODAL_ID + ' .cb-btns{display:flex;justify-content:flex-end;margin-top:12px}',
    '#' + MODAL_ID + ' .cb-btns button{border:1px solid #cbd5e1;background:#fff;border-radius:8px;',
    '  padding:5px 14px;margin-left:8px;cursor:pointer;font-size:13px;color:#1e293b}',
    '#' + MODAL_ID + ' .cb-btns button.primary{background:#2f95b3;border-color:#2f95b3;color:#fff;font-weight:700}'
  ].join('\n');

  function modalRoot() {
    var root = document.getElementById(MODAL_ID);
    if (root) return root;
    if (!document.getElementById(STYLE_ID)) {
      var style = document.createElement('style');
      style.id = STYLE_ID;
      style.textContent = MODAL_CSS;
      (document.head || document.documentElement).appendChild(style);
    }
    root = document.createElement('div');
    root.id = MODAL_ID;
    document.body.appendChild(root);
    return root;
  }

  function closeModal() {
    var root = document.getElementById(MODAL_ID);
    if (root) {
      root.style.display = 'none';
      root.innerHTML = '';
    }
  }

  function buttons(onOk, okText, cancelText) {
    var row = document.createElement('div');
    row.className = 'cb-btns';
    var ok = document.createElement('button');
    ok.type = 'button';
    ok.className = 'primary';
    ok.textContent = okText || T('确定');
    ok.onclick = onOk;
    row.appendChild(ok);
    if (cancelText) {
      var cancel = document.createElement('button');
      cancel.type = 'button';
      cancel.textContent = cancelText;
      cancel.onclick = closeModal;
      row.appendChild(cancel);
    }
    return row;
  }

  /** Information / problem list box (replaces the host message boxes). */
  function showModal(opts) {
    var root = modalRoot();
    root.innerHTML = '';
    var card = document.createElement('div');
    card.className = 'cb-card';
    var title = document.createElement('h4');
    title.textContent = opts.title || '';
    card.appendChild(title);
    if (opts.headline) {
      var head = document.createElement('div');
      head.className = 'cb-head';
      head.textContent = opts.headline;
      card.appendChild(head);
    }
    if (opts.text) {
      var text = document.createElement('div');
      text.className = 'cb-text';
      text.textContent = opts.text;
      card.appendChild(text);
    }
    if (opts.list && opts.list.length) {
      var list = document.createElement('ul');
      opts.list.forEach(function (item) {
        var li = document.createElement('li');
        li.textContent = String(item);
        list.appendChild(li);
      });
      card.appendChild(list);
    }
    card.appendChild(buttons(closeModal, T('确定')));
    root.appendChild(card);
    root.style.display = 'flex';
  }

  function chooseTemplate(items) {
    var root = modalRoot();
    root.innerHTML = '';
    var card = document.createElement('div');
    card.className = 'cb-card';
    var title = document.createElement('h4');
    title.textContent = T('从模板创建');
    card.appendChild(title);
    var head = document.createElement('div');
    head.className = 'cb-head';
    head.textContent = T('选择官方模板：');
    card.appendChild(head);
    var select = document.createElement('select');
    items.forEach(function (item, index) {
      var option = document.createElement('option');
      option.value = String(index);
      option.textContent = item.description ? item.title + ' - ' + item.description : item.title;
      select.appendChild(option);
    });
    card.appendChild(select);
    card.appendChild(buttons(function () {
      var picked = items[Number(select.value)];
      closeModal();
      if (picked) act('load_template', { title: picked.title });
    }, T('确定'), T('取消')));
    root.appendChild(card);
    root.style.display = 'flex';
  }

  // ================= shell-side window messages =================
  function listenShellMessages() {
    var events = window.__TAURI__ && window.__TAURI__.event;
    if (!events || typeof events.listen !== 'function') return;
    // The main window reuses this canvas for another flow file
    events.listen('xc-shell', function (ev) {
      var msg = ev && ev.payload;
      if (msg && msg.kind === 'open-flow' && msg.path) {
        sendRaw({ action: 'open', path: msg.path }).catch(fail);
      }
    });
    // 单实例二次启动：壳把新流程文件参数转发给已运行的流程图平台。
    events.listen('platform-message', function (ev) {
      var args = (ev && ev.payload && ev.payload.args) || [];
      args.forEach(function (arg) {
        if (/\.(json|xvap)$/i.test(String(arg))) {
          sendRaw({ action: 'open', path: String(arg) }).catch(fail);
        }
      });
    });
  }

  // ================= page entry =================
  /** Upstream: one action with its payload. */
  window.act = function (action, extra) {
    var msg = Object.assign({ action: action }, extra || {});
    if (SHELL) {
      Promise.resolve()
        .then(function () { return shellAct(action, msg); })
        .catch(fail);
      return;
    }
    console.log('XCCV:' + JSON.stringify(msg));   // no shell: dev fallback
  };

  /** Called by the page once its handlers exist; flowPath = file to open. */
  window.__canvasStart = function (flowPath) {
    if (!SHELL) return;
    startPath = flowPath || '';
    listenShellMessages();
    if (!startPath) {
      internals.invoke('startup_args').then(function (args) {
        if (Array.isArray(args) && args.length) startPath = String(args[0]);
      }).catch(function () {});
    }
    connect();
  };
})();
