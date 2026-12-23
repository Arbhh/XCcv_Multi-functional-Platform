#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    xccv_shell::run("deploy", tauri::generate_context!());
}
