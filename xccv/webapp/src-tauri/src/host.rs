//! Python service supervision: start the service a platform needs, wait
//! until it is up, and make sure it never outlives the shell.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, OnceLock};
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
    PathBuf::from(if cfg!(windows) { "python" } else { "python3" })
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
    #[cfg(unix)]
    {
        // POSIX has no Job Objects: put the service in its own process group
        // so stop() can terminate the whole tree.
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(target_os = "linux")]
    {
        // Linux: ask the kernel to kill the service when this shell dies
        // (crash included), matching the Windows job-object guarantee.
        // The signal follows the *creating thread*, so spawn() runs on a
        // process-lifetime thread (see spawn_on_lifetime_thread).
        use std::os::unix::process::CommandExt;
        let parent = std::process::id() as i32;
        unsafe {
            cmd.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                // Parent may already be gone before prctl took effect.
                if libc::getppid() != parent {
                    libc::_exit(1);
                }
                Ok(())
            });
        }
    }
    Ok(cmd)
}

/// Spawn the service from a thread that lives as long as this process.
///
/// Linux's `PR_SET_PDEATHSIG` fires when the *creating thread* exits, not
/// when the process exits: a service spawned from a short-lived supervisor
/// thread would be SIGKILLed as soon as that thread returns. Keeping the
/// spawning thread alive for the process lifetime makes the parent-death
/// signal mean what we need (delivered when the shell process dies, crash
/// included).
fn spawn_on_lifetime_thread(cmd: Command) -> std::io::Result<Child> {
    type Job = (Command, mpsc::Sender<std::io::Result<Child>>);
    static SPAWNER: OnceLock<mpsc::Sender<Job>> = OnceLock::new();
    let tx = SPAWNER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("xccv-service-spawner".into())
            .spawn(move || {
                while let Ok((mut cmd, reply)) = rx.recv() {
                    let _ = reply.send(cmd.spawn());
                }
            })
            .expect("service spawner thread");
        tx
    });
    let (reply_tx, reply_rx) = mpsc::channel();
    tx.send((cmd, reply_tx))
        .map_err(|_| std::io::Error::other("service spawner thread stopped"))?;
    reply_rx
        .recv()
        .map_err(|_| std::io::Error::other("service spawner did not reply"))?
}

/// Start the service bound to loopback; it reports its port (and token)
/// through the state file. stdin stays open so the service exits on EOF.
///
/// The bridge token is generated by the service itself (`secrets.token_urlsafe`)
/// and published only through the state file — never on the command line
/// (旧实现把自拼令牌放 argv，同机任意进程可读)。
pub fn spawn(app_root: &Path, service: Service) -> std::io::Result<Spawned> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    #[cfg(target_os = "linux")]
    let state_base = match std::env::var_os("XDG_RUNTIME_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => std::env::temp_dir(),
    };
    #[cfg(not(target_os = "linux"))]
    let state_base = std::env::temp_dir();
    let pid = std::process::id();
    let (name, state_path, args): (&str, PathBuf, Vec<String>) = match service {
        Service::Bridge { key, no_log } => {
            let mut args = vec![
                "--key".into(), key.into(),
                "--port".into(), "0".into(),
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
             state_base.join(format!("xccv-bridge-{pid}-{key}-{nanos}.json")),
             args)
        }
        Service::DefectGen => ("xccv.defectgen.server",
                               state_base.join(format!("xccv-defectgen-{pid}-{nanos}.json")),
                               vec!["--exit-on-stdin-eof".into()]),
    };
    let mut cmd = service_command(app_root, &state_path, name)?;
    cmd.args(args);
    let child = spawn_on_lifetime_thread(cmd)?;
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
    // Kill the whole process group so engine workers do not outlive the service.
    #[cfg(unix)]
    unsafe {
        libc::killpg(child.id() as i32, libc::SIGKILL);
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Kill a whole service process group (POSIX): engine workers left behind by
/// a crashed service do not outlive it.
#[cfg(unix)]
pub fn kill_group(pid: u32) {
    unsafe {
        libc::killpg(pid as i32, libc::SIGKILL);
    }
}

#[cfg(not(unix))]
pub fn kill_group(_pid: u32) {}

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
