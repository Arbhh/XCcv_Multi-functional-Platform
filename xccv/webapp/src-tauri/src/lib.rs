//! XCcv desktop shell core. Every platform ships its own executable
//! (`XCcv.exe`, `XCcvTraining.exe`, ...); the per-platform binary only passes
//! its key and its own Tauri context. This module owns the frameless window,
//! starts and supervises the Python service the platform needs, and hands the
//! loopback bridge endpoint to the page over IPC.

mod desktop;
mod host;
mod logger;
mod platform;
mod win;

use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use tauri::{Emitter, Manager, RunEvent, State};

use platform::{Page, PlatformSpec};

/// Loopback service endpoint, delivered to the page on request.
#[derive(Clone, serde::Serialize)]
pub struct BridgeConfig {
    port: u16,
    token: String,
}

#[derive(serde::Serialize)]
pub struct ShellInfo {
    key: String,
    app_root: String,
    selftest: bool,
    dev: bool,
    /// Browser profile directory shared by every window of this process.
    data_dir: String,
}

/// Shell-wide state shared by commands and the service supervisor.
pub struct Shell {
    pub spec: PlatformSpec,
    pub app_root: PathBuf,
    pub selftest: bool,
    /// Browser profile directory shared by every window of this process
    /// (resolved once the app exists).
    pub data_dir: OnceLock<PathBuf>,
    ready: Mutex<Option<host::Endpoint>>,
    ready_cv: Condvar,
    /// Held open while the shell lives; dropping it asks the service to leave.
    host_stdin: Mutex<Option<ChildStdin>>,
    host: Mutex<Option<Child>>,
    /// Command line arguments of this process, waiting for the page.
    startup: Mutex<Vec<String>>,
    report_tx: Mutex<Option<mpsc::Sender<bool>>>,
}

impl Shell {
    fn publish_bridge(&self, config: host::Endpoint) {
        if let Ok(mut slot) = self.ready.lock() {
            *slot = Some(config);
        }
        self.ready_cv.notify_all();
    }

    /// Wait for the bridge host to come up; every later call returns the same endpoint.
    fn wait_bridge(&self, timeout: Duration) -> Result<BridgeConfig, String> {
        let deadline = Instant::now() + timeout;
        let mut slot = self.ready.lock().map_err(|e| e.to_string())?;
        loop {
            if let Some(config) = slot.clone() {
                return Ok(BridgeConfig { port: config.port, token: config.token });
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err("bridge host did not start".into());
            }
            slot = self.ready_cv.wait_timeout(slot, left).map_err(|e| e.to_string())?.0;
        }
    }

    fn stop_host(&self) {
        let stdin = self.host_stdin.lock().ok().and_then(|mut s| s.take());
        if let Some(mut child) = self.host.lock().ok().and_then(|mut h| h.take()) {
            host::stop(&mut child, stdin);
        }
    }
}

#[tauri::command]
async fn bridge_config(shell: State<'_, Arc<Shell>>) -> Result<BridgeConfig, String> {
    let shell = shell.inner().clone();
    tauri::async_runtime::spawn_blocking(move || shell.wait_bridge(Duration::from_secs(60)))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
fn shell_info(shell: State<'_, Arc<Shell>>) -> ShellInfo {
    ShellInfo {
        key: shell.spec.key.to_string(),
        app_root: shell.app_root.to_string_lossy().to_string(),
        selftest: shell.selftest,
        dev: cfg!(debug_assertions),
        data_dir: shell.data_dir.get().map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default(),
    }
}

/// Launch another platform: start the executable dedicated to that platform
/// from the directory this shell lives in (its own single-instance guard
/// activates the running one when the platform is already open).
#[tauri::command]
fn launch_platform(key: String, arg: Option<String>) -> Result<bool, String> {
    #[cfg(not(windows))]
    if key == "csharp_test" {
        return Err("C# test platform is Windows-only (requires the .NET Framework compiler)".into());
    }
    let spec = platform::find(&key).ok_or_else(|| format!("unknown platform: {key}"))?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let dir = exe.parent().ok_or_else(|| "shell path has no parent".to_string())?;
    let target = dir.join(platform::exe_name(spec.key));
    if !target.is_file() {
        return Err(format!(
            "platform executable not found: {}",
            target.to_string_lossy()
        ));
    }
    let mut cmd = Command::new(target);
    if let Some(a) = arg.filter(|a| !a.is_empty()) {
        cmd.arg(a);
    }
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(host::win::DETACHED_PROCESS);
    }
    #[cfg(unix)]
    {
        // Platforms are independent processes: put each one in its own
        // process group so it survives the launching shell and can be
        // cleaned up as a tree on its own.
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.spawn().map(|_| true).map_err(|e| e.to_string())
}

/// The page reports readiness in selftest mode (bridge handshake done).
#[tauri::command]
fn selftest_report(shell: State<'_, Arc<Shell>>, ok: bool, detail: String) {
    shell.report(ok, detail);
}

impl Shell {
    fn report(&self, ok: bool, detail: String) {
        if let Ok(mut tx) = self.report_tx.lock() {
            if let Some(tx) = tx.take() {
                if !ok {
                    logger::log(&format!("selftest page report failed: {detail}"));
                }
                let _ = tx.send(ok);
            }
        }
    }
}

/// Page-side log line (script errors, diagnostics) forwarded to the shell log.
#[tauri::command]
fn page_log(kind: String, text: String) {
    logger::log(&format!(
        "page[{}] {}",
        logger::sanitize_line(&kind),
        logger::sanitize_line(&text)
    ));
}

/// Restrict the current window's clickable area (island: only the visible
/// capsule / panel receive input; transparent margins pass clicks through).
#[tauri::command]
fn set_island_input_region(
    window: tauri::WebviewWindow,
    rects: Vec<[f64; 4]>,
) -> Result<(), String> {
    desktop::set_input_region(&window, &rects)
}

/// Tray "quit": stop the supervised host and leave the process for good.
#[tauri::command]
fn quit_app(app: tauri::AppHandle) {
    app.state::<Arc<Shell>>().stop_host();
    app.exit(0);
}

/// Runs before any page script: collects script errors and unhandled rejections.
const PAGE_ERROR_COLLECTOR: &str = r#"
window.__xcErrors = [];
window.addEventListener('error', function (e) {
  window.__xcErrors.push(String(e.message || '') + ' @' + String(e.filename || '') + ':' + String(e.lineno || ''));
});
window.addEventListener('unhandledrejection', function (e) {
  var r = e && e.reason;
  window.__xcErrors.push('rejection: ' + String((r && r.message) || r));
});
"#;

/// Posted into the page shortly after load: reports the document state and
/// the collected script errors back to the shell (diagnoses a page that never
/// reaches the bridge, where nothing else can speak for it).
const PAGE_PROBE: &str = r#"
(function () {
  try {
    var t = window.__TAURI_INTERNALS__;
    var rep = function (k, v) { if (t && t.invoke) { t.invoke('page_log', { kind: k, text: String(v) }); } };
    var root = document.getElementById('root');
    // 探针日志剥掉 hash（缺陷合成页地址含 #token= 会话令牌，不得落日志）
    var u = String(location.href).split('#')[0];
    rep('url', u);
    rep('ready', document.readyState + ' root:' + (root ? root.childElementCount : 'missing')
      + ' tauri:' + !!t);
    rep('errs', JSON.stringify(window.__xcErrors || []).slice(0, 1500));
  } catch (e) { /* nothing to report to */ }
})();
"#;

/// Selftest verdict for pages without the app's shell (they have no bridge
/// handshake to report): loaded, with content, and free of script errors.
const PAGE_SELFTEST: &str = r#"
(function () {
  try {
    var t = window.__TAURI_INTERNALS__;
    var errs = window.__xcErrors || [];
    var body = document.body;
    var ok = document.readyState === 'complete' && !!body && body.childElementCount > 0 && errs.length === 0;
    if (t && t.invoke) {
      t.invoke('selftest_report', { ok: ok, detail: ok ? '' : JSON.stringify({ ready: document.readyState, errs: errs.slice(0, 20) }) });
    }
  } catch (e) { /* nothing to report to */ }
})();
"#;

/// Self-drawn title bar for the defect synthesis page (the flow canvas page
/// loads the same file itself).
const LEGACY_TITLE_BAR: &str = include_str!("../../../modeltools/web/xc-titlebar.js");

/// Ask the page for its state once it had time to load.
fn probe_page(handle: tauri::AppHandle, label: &str, delay: Duration) {
    let label = label.to_string();
    std::thread::spawn(move || {
        std::thread::sleep(delay);
        if let Some(window) = handle.get_webview_window(&label) {
            let _ = window.eval(PAGE_PROBE);
        }
    });
}

/// Build the platform's main window around the given page.
fn build_main_window(handle: &tauri::AppHandle, shell: &Arc<Shell>, url: tauri::WebviewUrl) -> tauri::Result<()> {
    let spec = shell.spec;
    let key = spec.key;
    let mut builder = tauri::WebviewWindowBuilder::new(handle, key, url)
        .title(spec.title(&platform::read_lang(&shell.app_root)))
        .inner_size(spec.width, spec.height)
        .decorations(false)
        .center()
        .visible(false)
        .initialization_script(PAGE_ERROR_COLLECTOR);
    if spec.min_width > 0.0 && spec.min_height > 0.0 {
        builder = builder.min_inner_size(spec.min_width, spec.min_height);
    }
    if spec.page == Page::DefectGen {
        builder = builder.initialization_script(LEGACY_TITLE_BAR);
    }
    let window = builder
        .on_page_load(|window, payload| {
            let event = payload.event();
            let stage = match event {
                tauri::webview::PageLoadEvent::Started => "started",
                tauri::webview::PageLoadEvent::Finished => "finished",
            };
            let url = payload.url().to_string();
            let url = url.split('#').next().unwrap_or("");
            logger::log(&format!("page load {stage}: {url}"));
            if let tauri::webview::PageLoadEvent::Finished = event {
                let app = window.app_handle().clone();
                let label = window.label().to_string();
                let selftest = app.state::<Arc<Shell>>().selftest;
                probe_page(app.clone(), &label, Duration::from_millis(2500));
                if matches!(app.state::<Arc<Shell>>().spec.page,
                            Page::DefectGen | Page::FlowCanvas) {
                    // Legacy pages draw their own title bar: reveal after
                    // first paint and run the selftest.
                    std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_millis(400));
                        if let Some(window) = app.get_webview_window(&label) {
                            if !selftest {
                                let _ = window.show();
                            }
                            std::thread::sleep(Duration::from_millis(2500));
                            let _ = window.eval(PAGE_SELFTEST);
                        }
                    });
                }
            }
        })
        .build()?;
    logger::log("window built");
    match tauri::image::Image::from_bytes(spec.icon) {
        Ok(image) => {
            if let Err(e) = window.set_icon(image) {
                logger::log(&format!("window icon not set: {e}"));
            }
        }
        Err(e) => logger::log(&format!("window icon not decoded: {e}")),
    }
    Ok(())
}

/// Defect synthesis page address: loopback service, language carried as a
/// query parameter (read before the app's ES modules), session token in the
/// URL fragment (never reaches the service log; the page drops it after read).
fn defectgen_url(endpoint: &host::Endpoint, lang: &str) -> tauri::WebviewUrl {
    let mut url = format!("http://127.0.0.1:{}/", endpoint.port);
    if lang == "en" {
        url.push_str("?lang=en");
    }
    if !endpoint.token.is_empty() {
        url.push_str("#token=");
        url.push_str(&endpoint.token);
    }
    tauri::WebviewUrl::External(url.parse().expect("defect synthesis page address is a valid URL"))
}

/// Linux: the page only talks to the loopback bridge. WebKitGTK's network
/// process honours the system/environment proxy, which would otherwise
/// capture `ws://127.0.0.1:<port>` and break the page handshake. Keep the
/// loopback hosts out of any configured proxy.
#[cfg(target_os = "linux")]
fn ensure_loopback_proxy_bypass() {
    for key in ["no_proxy", "NO_PROXY"] {
        let current = std::env::var(key).unwrap_or_default();
        let mut hosts: Vec<String> = current
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        for host in ["127.0.0.1", "localhost", "::1"] {
            if !hosts.iter().any(|h| h == host) {
                hosts.push(host.to_string());
            }
        }
        std::env::set_var(key, hosts.join(","));
    }
}

/// Run one platform shell application. Each platform binary passes its own
/// key and its own Tauri context (per-platform product name, identifier and
/// embedded icon) so every platform ships as a separate executable.
pub fn run(platform_key: &'static str, mut context: tauri::Context<tauri::Wry>) {
    #[cfg(target_os = "linux")]
    ensure_loopback_proxy_bypass();
    let argv: Vec<String> = std::env::args().collect();
    let launch = platform::parse_args(platform_key, &argv);
    let app_root = platform::find_app_root();
    logger::init(&app_root, launch.spec.key);
    win::apply_process_identity(launch.spec.key);
    if !launch.selftest {
        desktop::register(launch.spec, &app_root);
    }

    let (report_tx, report_rx) = mpsc::channel::<bool>();
    let page = launch.spec.page;
    let shell = Arc::new(Shell {
        spec: *launch.spec,
        app_root: app_root.clone(),
        selftest: launch.selftest,
        data_dir: OnceLock::new(),
        ready: Mutex::new(None),
        ready_cv: Condvar::new(),
        host_stdin: Mutex::new(None),
        host: Mutex::new(None),
        startup: Mutex::new(launch.args),
        report_tx: Mutex::new(Some(report_tx)),
    });

    // One single-instance guard per platform: the plugin keys its named
    // mutex on the app identifier, so the identifier carries the key.
    context.config_mut().identifier = platform::identifier(launch.spec.key);
    tauri::Builder::default()
        .manage(shell)
        .plugin(tauri_plugin_single_instance::init(
            |app: &tauri::AppHandle, argv: Vec<String>, _cwd: String| {
                let shell = app.state::<Arc<Shell>>();
                let args = platform::business_args(&argv, shell.spec.key);
                logger::log(&format!("second instance forwarded: {:?}", args));
                if let Some(window) = app.get_webview_window(shell.spec.key) {
                    let _ = window.unminimize();
                    let _ = window.show();
                    let _ = window.set_focus();
                }
                let _ = app.emit("platform-message", serde_json::json!({ "args": args }));
            },
        ))
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![
            bridge_config, shell_info, launch_platform, selftest_report, page_log,
            startup_args, quit_app, set_island_input_region
        ])
        .setup(move |app| {
            let shell = app.state::<Arc<Shell>>().inner().clone();
            let handle = app.handle().clone();
            let key = shell.spec.key;
            // Browser profile of this process: the app-local data directory
            // is the WebView profile every window of this process falls back
            // to, so no window names a directory of its own.
            match app.path().app_local_data_dir() {
                Ok(dir) => {
                    let _ = shell.data_dir.set(dir);
                }
                Err(e) => logger::log(&format!("app local data dir not resolved: {e}")),
            }
            if page == Page::App {
                build_main_window(
                    &handle, &shell,
                    tauri::WebviewUrl::App(format!("index.html?{}", shell.spec.query).into()),
                )?;
                // Fallback probe: a page that never reports a load event still gets inspected
                probe_page(handle.clone(), key, Duration::from_secs(6));
            } else if page == Page::FlowCanvas {
                build_main_window(
                    &handle, &shell,
                    tauri::WebviewUrl::App("flow-canvas/index.html".into()),
                )?;
                probe_page(handle.clone(), key, Duration::from_secs(6));
            }
            let boot = shell.clone();
            std::thread::spawn(move || supervise(boot, handle.clone()));
            if shell.selftest {
                let app = app.handle().clone();
                std::thread::spawn(move || selftest_waiter(app, report_rx));
            }
            Ok(())
        })
        .build(context)
        .expect("error while building the XCcv shell")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                app.state::<Arc<Shell>>().stop_host();
            }
        });
}

/// Start the Python service, then hand its endpoint to the page (bridge host)
/// or load the page it serves (defect synthesis), and forward startup
/// arguments once the page can listen.
fn supervise(shell: Arc<Shell>, app: tauri::AppHandle) {
    let service = match shell.spec.page {
        Page::App | Page::FlowCanvas => host::Service::Bridge {
            key: shell.spec.key, no_log: shell.spec.no_log,
        },
        Page::DefectGen => host::Service::DefectGen,
    };
    let name = match service {
        host::Service::Bridge { .. } => "bridge host",
        host::Service::DefectGen => "defect synthesis service",
    };
    match host::spawn(&shell.app_root, service) {
        Ok(host::Spawned { mut child, state_path, service }) => {
            #[cfg(windows)]
            {
                if !host::win::kill_host_tree_on_exit(&child) {
                    logger::log("job object not assigned for the Python service");
                }
            }
            let stdin = child.stdin.take();
            match host::wait_ready(&state_path, service) {
                Some(endpoint) => {
                    logger::log(&format!(
                        "{name} ready on 127.0.0.1:{} (pid {})", endpoint.port, child.id()));
                    *shell.host_stdin.lock().unwrap() = stdin;
                    *shell.host.lock().unwrap() = Some(child);
                    let _ = std::fs::remove_file(&state_path);
                    monitor_host(shell.clone(), name);
                    match shell.spec.page {
                        Page::App | Page::FlowCanvas => shell.publish_bridge(endpoint),
                        Page::DefectGen => {
                            let lang = platform::read_lang(&shell.app_root);
                            let url = defectgen_url(&endpoint, &lang);
                            let boot = shell.clone();
                            let ui = app.clone();
                            if let Err(e) = app.run_on_main_thread(move || {
                                if let Err(e) = build_main_window(&ui, &boot, url) {
                                    logger::log(&format!("window build failed: {e}"));
                                }
                            }) {
                                logger::log(&format!("window build dispatch failed: {e}"));
                            }
                        }
                    }
                }
                None => {
                    logger::log(&format!("{name} failed to start within the deadline"));
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        }
        Err(e) => logger::log(&format!("{name} spawn failed: {e}")),
    }
}

/// Watch the supervised service process: an exit while the shell is still
/// alive is logged with its status (a crash would otherwise only surface as
/// an unexplained page connection failure).
fn monitor_host(shell: Arc<Shell>, name: &'static str) {
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_millis(500));
        let exited = {
            let mut slot = match shell.host.lock() {
                Ok(guard) => guard,
                Err(_) => return,
            };
            match slot.as_mut() {
                None => return,   // stop_host took the child: expected shutdown
                Some(child) => match child.try_wait() {
                    Ok(Some(status)) => {
                        let pid = child.id();
                        *slot = None;
                        host::kill_group(pid);
                        Some(format!("{status}"))
                    }
                    Ok(None) => None,
                    Err(e) => {
                        let pid = child.id();
                        *slot = None;
                        host::kill_group(pid);
                        Some(format!("wait failed: {e}"))
                    }
                },
            }
        };
        if let Some(status) = exited {
            logger::log(&format!("{name} exited unexpectedly: {status}"));
            return;
        }
    });
}

/// Startup arguments of this shell process, handed to the page once it
/// listens (the first caller takes them).
#[tauri::command]
fn startup_args(shell: State<'_, Arc<Shell>>) -> Vec<String> {
    let args = shell.startup.lock()
        .map(|mut slot| std::mem::take(&mut *slot))
        .unwrap_or_default();
    if !args.is_empty() {
        logger::log(&format!("startup arguments forwarded: {:?}", args));
    }
    args
}

/// Selftest: the page must reach the bridge within the deadline; the result
/// goes to the launching console and sets the exit code.
fn selftest_waiter(app: tauri::AppHandle, rx: mpsc::Receiver<bool>) {
    win::attach_parent_console();
    let key = app.state::<Arc<Shell>>().spec.key;
    let ok = rx.recv_timeout(Duration::from_secs(120)).unwrap_or(false);
    logger::log(if ok { "SELFTEST OK" } else { "SELFTEST FAILED" });
    println!("SELFTEST {} {}", if ok { "OK" } else { "FAILED" }, key);
    app.exit(if ok { 0 } else { 1 });
}
