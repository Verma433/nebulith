use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

const READY_TIMEOUT: Duration = Duration::from_secs(180);
const RESTART_DELAY: Duration = Duration::from_secs(3);
const POLL_INTERVAL: Duration = Duration::from_millis(200);
const ALLOWED_ORIGINS: [&str; 2] = ["tauri://localhost", "http://tauri.localhost"];
const DEV_SERVER_ORIGIN: &str = "http://localhost:5173";

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Connection {
    pub base_url: String,
    pub token: String,
}

#[derive(Deserialize)]
struct ReadyFile {
    host: String,
    port: u16,
}

enum State {
    Starting,
    Ready(Connection),
    Failed(String),
}

/// Runs `nebulith serve` as a child process and restarts it when it exits unexpectedly.
pub struct ControlPlane {
    state: Mutex<State>,
    changed: Condvar,
    child: Mutex<Option<Child>>,
    stopping: AtomicBool,
    token: String,
    state_dir: PathBuf,
}

impl ControlPlane {
    pub fn new(state_dir: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(State::Starting),
            changed: Condvar::new(),
            child: Mutex::new(None),
            stopping: AtomicBool::new(false),
            token: session_token(),
            state_dir,
        })
    }

    pub fn supervise(self: &Arc<Self>) {
        let plane = Arc::clone(self);
        thread::spawn(move || plane.run());
    }

    pub fn wait_for_connection(&self, timeout: Duration) -> Result<Connection, String> {
        let deadline = Instant::now() + timeout;
        let mut state = self.state.lock().map_err(|error| error.to_string())?;
        loop {
            match &*state {
                State::Ready(connection) => return Ok(connection.clone()),
                State::Failed(reason) => return Err(reason.clone()),
                State::Starting => {}
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err("the Nebulith control plane did not start in time".into());
            }
            state = self
                .changed
                .wait_timeout(state, remaining)
                .map_err(|error| error.to_string())?
                .0;
        }
    }

    pub fn stop(&self) {
        self.stopping.store(true, Ordering::SeqCst);
        if let Ok(mut child) = self.child.lock() {
            if let Some(process) = child.as_mut() {
                let _ = process.kill();
                let _ = process.wait();
            }
            *child = None;
        }
    }

    fn run(&self) {
        let mut port = 0;
        while !self.stopping.load(Ordering::SeqCst) {
            match self.start(port) {
                Ok(connection_port) => {
                    port = connection_port;
                    self.wait_for_exit();
                }
                Err(reason) => self.set(State::Failed(reason)),
            }
            if self.stopping.load(Ordering::SeqCst) {
                break;
            }
            thread::sleep(RESTART_DELAY);
            self.set(State::Starting);
        }
    }

    fn start(&self, port: u16) -> Result<u16, String> {
        fs::create_dir_all(&self.state_dir).map_err(|error| error.to_string())?;
        let ready_file = self.state_dir.join("control-plane.ready.json");
        let _ = fs::remove_file(&ready_file);
        let log = File::create(self.state_dir.join("control-plane.log"))
            .map_err(|error| error.to_string())?;

        let mut command = launcher()?;
        command
            .args(["serve", "--port", &port.to_string(), "--ready-file"])
            .arg(&ready_file)
            .args(["--parent-pid", &std::process::id().to_string()])
            .env("NEBULITH_TOKEN", &self.token)
            .env("PYTHONUTF8", "1")
            .stdin(Stdio::null())
            .stdout(log.try_clone().map_err(|error| error.to_string())?)
            .stderr(log);
        for origin in ALLOWED_ORIGINS {
            command.args(["--allow-origin", origin]);
        }
        if cfg!(debug_assertions) {
            command.args(["--allow-origin", DEV_SERVER_ORIGIN]);
        }
        hide_console(&mut command);

        let child = command
            .spawn()
            .map_err(|error| format!("could not start the Nebulith control plane: {error}"))?;
        *self.child.lock().map_err(|error| error.to_string())? = Some(child);

        let ready = self.await_ready(&ready_file)?;
        let connection = Connection {
            base_url: format!("http://{}:{}", ready.host, ready.port),
            token: self.token.clone(),
        };
        self.set(State::Ready(connection));
        Ok(ready.port)
    }

    fn await_ready(&self, ready_file: &Path) -> Result<ReadyFile, String> {
        let deadline = Instant::now() + READY_TIMEOUT;
        while Instant::now() < deadline {
            if let Ok(text) = fs::read_to_string(ready_file) {
                if let Ok(ready) = serde_json::from_str::<ReadyFile>(&text) {
                    return Ok(ready);
                }
            }
            if let Some(status) = self.exit_status() {
                return Err(format!(
                    "the Nebulith control plane exited during start-up ({status}); see {}",
                    self.state_dir.join("control-plane.log").display()
                ));
            }
            thread::sleep(POLL_INTERVAL);
        }
        Err("the Nebulith control plane did not report ready in time".into())
    }

    fn wait_for_exit(&self) {
        while !self.stopping.load(Ordering::SeqCst) && self.exit_status().is_none() {
            thread::sleep(POLL_INTERVAL);
        }
    }

    fn exit_status(&self) -> Option<String> {
        let mut child = self.child.lock().ok()?;
        match child.as_mut()?.try_wait() {
            Ok(Some(status)) => Some(status.to_string()),
            Ok(None) => None,
            Err(error) => Some(error.to_string()),
        }
    }

    fn set(&self, state: State) {
        if let Ok(mut current) = self.state.lock() {
            *current = state;
            self.changed.notify_all();
        }
    }
}

/// Picks how to run Nebulith: `NEBULITH_PYTHON` names an interpreter with nebulith installed;
/// development builds fall back to `uv run` in this repository.
fn launcher() -> Result<Command, String> {
    if let Ok(python) = std::env::var("NEBULITH_PYTHON") {
        let mut command = Command::new(python);
        command.args(["-m", "nebulith"]);
        return Ok(command);
    }
    if cfg!(debug_assertions) {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let mut command = Command::new("uv");
        command
            .arg("run")
            .arg("--project")
            .arg(repository)
            .arg("nebulith");
        return Ok(command);
    }
    Err("set NEBULITH_PYTHON to a Python interpreter that has nebulith[server] installed".into())
}

fn session_token() -> String {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).expect("the operating system provides randomness");
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(windows)]
fn hide_console(command: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    command.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
fn hide_console(_command: &mut Command) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_tokens_are_random_hex() {
        let first = session_token();
        assert_eq!(first.len(), 64);
        assert!(first.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(first, session_token());
    }

    #[test]
    fn waiting_reports_a_failed_start() {
        let plane = ControlPlane::new(std::env::temp_dir());
        plane.set(State::Failed("broken".into()));
        assert_eq!(
            plane.wait_for_connection(Duration::from_millis(10)).err(),
            Some("broken".into())
        );
    }

    #[test]
    fn waiting_returns_the_ready_connection() {
        let plane = ControlPlane::new(std::env::temp_dir());
        plane.set(State::Ready(Connection {
            base_url: "http://127.0.0.1:1".into(),
            token: "t".into(),
        }));
        assert_eq!(
            plane
                .wait_for_connection(Duration::from_millis(10))
                .unwrap()
                .base_url,
            "http://127.0.0.1:1"
        );
    }

    #[test]
    fn waiting_times_out_while_starting() {
        let plane = ControlPlane::new(std::env::temp_dir());
        assert!(
            plane
                .wait_for_connection(Duration::from_millis(20))
                .is_err()
        );
    }
}
