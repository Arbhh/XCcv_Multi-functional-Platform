//! Windows process identity: taskbar grouping and power throttling opt-out,
//! mirroring what the former Python shell did at startup.

#[cfg(windows)]
pub fn apply_process_identity(key: &str) {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, ProcessPowerThrottling, PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        PROCESS_POWER_THROTTLING_STATE, SetProcessInformation,
    };
    use windows_sys::Win32::UI::Shell::SetCurrentProcessExplicitAppUserModelID;

    let aumid = match key {
        "main" => "XCcv.Main".to_string(),
        "deploy" => "XCcv.InferenceService".to_string(),
        "model_load" => "XCcv.ModelLoading".to_string(),
        "csharp_test" => "XCcv.CSharpTesting".to_string(),
        "flow" => "XCcv.Flow".to_string(),
        other => format!("XCcv.{}", other),
    };
    unsafe {
        let wide: Vec<u16> = aumid.encode_utf16().chain(std::iter::once(0)).collect();
        // Must run before the first window exists: taskbar buttons group by AUMID
        SetCurrentProcessExplicitAppUserModelID(wide.as_ptr());
        // Leave EcoQoS: background moments must not throttle inference (3.4s → 8.8s measured)
        let mut state = PROCESS_POWER_THROTTLING_STATE {
            Version: 1,
            ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: 0,
        };
        SetProcessInformation(
            GetCurrentProcess() as HANDLE,
            ProcessPowerThrottling,
            &mut state as *mut _ as *mut _,
            std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
        );
    }
}

#[cfg(not(windows))]
pub fn apply_process_identity(_key: &str) {}

/// Attach to the launching console (selftest output on a real terminal).
#[cfg(windows)]
pub fn attach_parent_console() -> bool {
    use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole};
    unsafe { AttachConsole(ATTACH_PARENT_PROCESS) != 0 }
}

#[cfg(not(windows))]
pub fn attach_parent_console() -> bool {
    false
}
