#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    xccv_shell::run("csharp_test", tauri::generate_context!());
}
