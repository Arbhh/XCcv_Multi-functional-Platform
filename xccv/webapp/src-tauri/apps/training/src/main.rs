#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    xccv_shell::run("training", tauri::generate_context!());
}
