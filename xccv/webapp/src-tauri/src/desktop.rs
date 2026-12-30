//! Linux desktop integration: per-platform `.desktop` entries and icons under
//! the user's XDG data directory. GNOME Shell (and other docks) resolve a
//! window's taskbar icon and application name from a desktop entry matched by
//! app_id / StartupWMClass, not from the icon set on the window at runtime.

use std::path::Path;

#[cfg(target_os = "linux")]
pub fn register(spec: &crate::platform::PlatformSpec, app_root: &Path) {
    if let Err(e) = register_inner(spec, app_root) {
        crate::logger::log(&format!("desktop entry not registered: {e}"));
    }
}

#[cfg(not(target_os = "linux"))]
pub fn register(_spec: &crate::platform::PlatformSpec, _app_root: &Path) {}

/// Restrict a window's native input region to the given rectangles
/// (window-local logical/CSS pixels). On Linux/GTK this sets the GDK input
/// shape (XShape on X11, wl_surface input region on Wayland), so transparent
/// areas of a frameless floating window let clicks pass through to the windows
/// below instead of swallowing them.
#[cfg(target_os = "linux")]
pub fn set_input_region(window: &tauri::WebviewWindow, rects: &[[f64; 4]]) -> Result<(), String> {
    use gtk::prelude::*;

    let gtk_window = window.gtk_window().map_err(|e| e.to_string())?;
    let gdk_window = gtk_window
        .window()
        .ok_or_else(|| "window is not realized".to_string())?;
    let region = gtk::cairo::Region::create();
    let mut added = 0;
    for rect in rects {
        let x = rect[0].round() as i32;
        let y = rect[1].round() as i32;
        let w = rect[2].round() as i32;
        let h = rect[3].round() as i32;
        if w > 0 && h > 0 {
            let _ = region.union_rectangle(&gtk::cairo::RectangleInt::new(x, y, w, h));
            added += 1;
        }
    }
    if added == 0 {
        return Ok(());
    }
    gdk_window.input_shape_combine_region(&region, 0, 0);
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub fn set_input_region(_window: &tauri::WebviewWindow, _rects: &[[f64; 4]]) -> Result<(), String> {
    Ok(())
}

#[cfg(target_os = "linux")]
fn register_inner(
    spec: &crate::platform::PlatformSpec,
    app_root: &Path,
) -> std::io::Result<()> {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    let data_home = match std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    {
        Some(p) => p,
        None => match std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            Some(home) => PathBuf::from(home).join(".local/share"),
            None => return Ok(()),   // 无用户目录：跳过，绝不写进当前工作目录
        },
    };
    let apps_dir = data_home.join("applications");
    let icons_dir = data_home.join("icons").join("hicolor").join("512x512").join("apps");
    fs::create_dir_all(&apps_dir)?;
    fs::create_dir_all(&icons_dir)?;

    let exe = std::env::current_exe()?;
    let exe_name = exe
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(spec.key)
        .to_string();
    // The embedded platform icon is 512x512; install it under the icon theme.
    let icon_path = icons_dir.join(format!("{exe_name}.png"));
    write_if_changed(&icon_path, spec.icon)?;

    let exec = desktop_quote(&exe.to_string_lossy());
    let content = format!(
        "[Desktop Entry]\n\
         Type=Application\n\
         Version=1.0\n\
         Name={}\n\
         Name[zh_CN]={}\n\
         Comment=XCcv industrial vision platform\n\
         Exec={}\n\
         Path={}\n\
         Icon={}\n\
         Terminal=false\n\
         Categories=Graphics;Development;\n\
         StartupNotify=true\n\
         StartupWMClass={}\n",
        spec.title_en,
        spec.title_zh,
        exec,
        app_root.to_string_lossy(),
        icon_path.to_string_lossy(),
        exe_name,
    );
    let desktop = apps_dir.join(format!("{exe_name}.desktop"));
    write_if_changed(&desktop, content.as_bytes())?;
    let _ = fs::set_permissions(&desktop, fs::Permissions::from_mode(0o644));
    Ok(())
}

#[cfg(target_os = "linux")]
fn write_if_changed(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Ok(existing) = std::fs::read(path) {
        if existing == bytes {
            return Ok(());
        }
    }
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

#[cfg(target_os = "linux")]
fn desktop_quote(value: &str) -> String {
    if !value.is_empty()
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./+".contains(c))
    {
        return value.to_string();
    }
    let escaped = value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('$', "\\$")
        .replace('`', "\\`");
    format!("\"{escaped}\"")
}
