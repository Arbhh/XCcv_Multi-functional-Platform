fn main() {
    tauri_build::try_build(
        tauri_build::Attributes::new()
            .capabilities_path_pattern("../../capabilities/**/*")
            .app_manifest(
                tauri_build::AppManifest::new()
                    .permissions_path_pattern("../../permissions/**/*"),
            ),
    )
    .expect("failed to run tauri-build");
    println!("cargo:rerun-if-changed=../../capabilities");
    println!("cargo:rerun-if-changed=../../permissions");
}
