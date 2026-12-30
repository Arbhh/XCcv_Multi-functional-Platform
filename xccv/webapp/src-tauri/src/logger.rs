//! Minimal file logger: one line per event in platform_data/logs/shell-<key>.log.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

static LOG_FILE: Mutex<Option<File>> = Mutex::new(None);
static LOG_PATH: Mutex<Option<PathBuf>> = Mutex::new(None);

pub fn init(app_root: &Path, key: &str) {
    let dir = app_root.join("platform_data").join("logs");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("shell-{}.log", key));
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .ok();
    *LOG_PATH.lock().unwrap() = Some(path);
    *LOG_FILE.lock().unwrap() = file;
}

/// Open the log file on first use when init failed transiently (directory not
/// yet writable, etc.): one failed open no longer silences the whole session.
fn ensure_open(guard: &mut Option<File>) {
    if guard.is_some() {
        return;
    }
    let path = match LOG_PATH.lock() {
        Ok(g) => g.clone(),
        Err(_) => None,
    };
    if let Some(path) = path {
        if let Ok(file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            *guard = Some(file);
        }
    }
}

/// Replace control/newline characters so page-supplied text cannot forge log lines.
pub fn sanitize_line(message: &str) -> String {
    message
        .chars()
        .map(|c| match c {
            '\r' | '\n' => '⏎',
            c if c.is_control() && c != '\t' => ' ',
            c => c,
        })
        .collect()
}

pub fn log(message: &str) {
    let line = format!("{}  shell  {}", now_string(), sanitize_line(message));
    eprintln!("{}", line);
    let mut guard = LOG_FILE.lock().unwrap();
    ensure_open(&mut guard);
    if let Some(file) = guard.as_mut() {
        let _ = file.write_all(line.as_bytes());
        let _ = file.write_all(b"\n");
    }
}

fn now_string() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs()).unwrap_or(0) as i64
        + local_offset_secs();
    let secs = secs.max(0) as u64;
    let (days, rem) = (secs / 86_400, secs % 86_400);
    let (year, month, day) = civil_from_days(days as i64);
    format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02}", year, month, day,
            rem / 3600, rem % 3600 / 60, rem % 60)
}

/// Seconds to add to UTC for local wall-clock time (Windows time zone bias).
#[cfg(windows)]
fn local_offset_secs() -> i64 {
    use windows_sys::Win32::System::Time::{GetTimeZoneInformation, TIME_ZONE_INFORMATION};
    // Return value 2 = TIME_ZONE_ID_DAYLIGHT (daylight saving time in effect)
    const DAYLIGHT: u32 = 2;
    let mut info: TIME_ZONE_INFORMATION = unsafe { std::mem::zeroed() };
    let kind = unsafe { GetTimeZoneInformation(&mut info) };
    if kind == u32::MAX {
        return 0;
    }
    let bias = info.Bias + if kind == DAYLIGHT { info.DaylightBias } else { info.StandardBias };
    -(bias as i64) * 60
}

#[cfg(unix)]
fn local_offset_secs() -> i64 {
    // localtime_r yields tm_gmtoff (seconds east of UTC) on glibc/musl/macOS.
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as libc::time_t)
        .unwrap_or(0);
    unsafe {
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&now, &mut tm).is_null() {
            return 0;
        }
        tm.tm_gmtoff
    }
}

#[cfg(not(any(windows, unix)))]
fn local_offset_secs() -> i64 {
    0
}

/// Days since 1970-01-01 to a civil date (proleptic Gregorian).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if month <= 2 { year + 1 } else { year }, month, day)
}
