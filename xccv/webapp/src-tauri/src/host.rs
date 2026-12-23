//! Python service supervision: start the service a platform needs, wait
//! until it is up, and make sure it never outlives the shell.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Which Python service a shell process supervises.
#[derive(Clone, Copy)]
pub enum Service {
    /// Bridge host: the loopback WebSocket bridge the app page talks to.
    Bridge { key: &'static str, no_log: bool },
    /// Defect synthesis workbench: a local web service that serves its own page.
    DefectGen,
}

impl Service {
    /// Health path answered without any token.
    fn health_path(self) -> &'static str {
        match self {
            Service::Bridge { .. } => "/__bridge/health",
            Service::DefectGen => "/api/health",
        }
    }
}

/// Loopback endpoint reported by the service through its state file.
#[derive(Clone)]
pub struct Endpoint {
    pub port: u16,
    pub token: String,
}

pub struct Spawned {
    pub child: Child,
    pub state_path: PathBuf,
    pub service: Service,
}

const START_TIMEOUT: Duration = Duration::from_secs(60);

/// Interpreter for the Python services: XCCV_PY, then the pointer file, then PATH.
pub fn python_exe(app_root: &Path) -> PathBuf {
    if let Ok(p) = std::env::var("XCCV_PY") {
        let p = p.trim().trim_start_matches('\u{feff}').to_string();
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(text) = std::fs::read_to_string(app_root.join("python_path.txt")) {
        if let Some(line) = text.lines().map(str::trim)
            .find(|l| !l.is_empty())
        {
            let p = PathBuf::from(line.trim_start_matches('\u{feff}'));
            if p.is_file() {
                return p;
            }
        }
    }
    PathBuf::from("python")
}

/// Per-run secret for the loopback bridge.
pub fn random_token() -> String {
    use std::hash::{BuildHasher, Hasher};
    use std::hash::RandomState;
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos()).unwrap_or(0);
    let mut out = String::with_capacity(32);
    for salt in [nanos as u128, nanos.rotate_left(37) ^ 0x9e37_79b9] {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u128(salt);
        out.push_str(&format!("{:016x}", hasher.finish()));
    }
    out
}

fn service_command(app_root: &Path, state_path: &Path, name: &str) -> std::io::Result<Command> {
    let mut cmd = Command::new(python_exe(app_root));
    cmd.current_dir(app_root)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .env("XCCV_SHELL_EXE", std::env::current_exe()?)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1");
    cmd.args(["-m", name, "--state-file"]).arg(state_path);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(win::CREATE_NO_WINDOW);
    }
    Ok(cmd)
}

/// Start the service bound to loopback; it reports its port (and token)
/// through the state file. stdin stays open so the service exits on EOF.
pub fn spawn(app_root: &Path, service: Service) -> std::io::Result<Spawned> {
    let (name, state_path, args): (&str, PathBuf, Vec<String>) = match service {
        Service::Bridge { key, no_log } => {
            let mut args = vec![
                "--key".into(), key.into(),
                "--port".into(), "0".into(),
                "--token".into(), random_token(),
                "--exit-on-stdin-eof".into(),
            ];
            for origin in ["http://tauri.localhost", "https://tauri.localhost", "tauri://localhost"] {
                args.push("--allow-origin".into());
                args.push(origin.into());
            }
            if no_log {
                args.push("--no-log".into());
            }
            ("xccv.bridge.ws_server",
             std::env::temp_dir().join(format!("xccv-bridge-{}-{key}.json", std::process::id())),
             args)
        }
        Service::DefectGen => ("xccv.defectgen.server",
                               std::env::temp_dir().join(format!("xccv-defectgen-{}.json", std::process::id())),
                               vec!["--exit-on-stdin-eof".into()]),
    };
    let mut cmd = service_command(app_root, &state_path, name)?;
    cmd.args(args);
    let child = cmd.spawn()?;
    Ok(Spawned { child, state_path, service })
}

/// Block until the service reports its port and answers the health probe.
pub fn wait_ready(state_path: &Path, service: Service) -> Option<Endpoint> {
    let deadline = Instant::now() + START_TIMEOUT;
    let config = loop {
        if let Ok(raw) = std::fs::read_to_string(state_path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(port) = v.get("port").and_then(|p| p.as_u64()) {
                    // A missing (disabled) token is an empty string.
                    let token = v.get("token").and_then(|t| t.as_str()).unwrap_or("").to_string();
                    break Endpoint { port: port as u16, token };
                }
            }
        }
        if Instant::now() > deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    loop {
        if health_ok(config.port, service.health_path()) {
            return Some(config);
        }
        if Instant::now() > deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Minimal HTTP GET against a loopback health endpoint (no HTTP client crate).
pub fn health_ok(port: u16, path: &str) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = match TcpStream::connect_timeout(&addr, Duration::from_millis(800)) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = String::new();
    if stream.read_to_string(&mut buf).is_err() {
        return false;
    }
    buf.starts_with("HTTP/1.1 200") || buf.starts_with("HTTP/1.0 200")
}

/// Ask the service to leave (close its stdin), wait briefly, then force it.
pub fn stop(child: &mut Child, stdin: Option<std::process::ChildStdin>) {
    drop(stdin);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if !child.try_wait().map(|s| s.is_none()).unwrap_or(true) {
            return;
        }
        if Instant::now() > deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(windows)]
pub mod win {
    pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    pub const DETACHED_PROCESS: u32 = 0x0000_0008;

    use std::process::Child;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        SetInformationJobObject,
    };

    /// Put the service in a job that dies with the shell: a crashing shell can
    /// never leave the service (or its engine workers) behind. The job handle
    /// is intentionally kept open for the life of the process.
    pub fn kill_host_tree_on_exit(child: &Child) -> bool {
        unsafe {
            let job: HANDLE = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return false;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job, JobObjectExtendedLimitInformation,
                &info as *const _ as *const _, std::mem::size_of_val(&info) as u32,
            ) != 0;
            ok && AssignProcessToJobObject(job, child.as_raw_handle() as HANDLE) != 0
        }
    }
}
