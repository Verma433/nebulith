mod control_plane;
mod runtime;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use control_plane::{Connection, ControlPlane};
use tauri::{Manager, RunEvent, State};

const CONNECTION_TIMEOUT: Duration = Duration::from_secs(240);

#[tauri::command]
async fn connection(plane: State<'_, Arc<ControlPlane>>) -> Result<Connection, String> {
    let plane = Arc::clone(&plane);
    tauri::async_runtime::spawn_blocking(move || plane.wait_for_connection(CONNECTION_TIMEOUT))
        .await
        .map_err(|error| error.to_string())?
}

pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            let state_dir = match std::env::var_os(runtime::DESKTOP_DIR_ENV) {
                Some(dir) => PathBuf::from(dir),
                None => app.path().app_local_data_dir()?,
            };
            let plane = ControlPlane::new(state_dir, app.path().resource_dir().ok());
            plane.supervise();
            app.manage(plane);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![connection])
        .build(tauri::generate_context!())
        .expect("failed to build the Nebulith window");

    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            handle.state::<Arc<ControlPlane>>().stop();
        }
    });
}
