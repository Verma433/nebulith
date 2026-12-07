use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const DESKTOP_DIR_ENV: &str = "NEBULITH_DESKTOP_DIR";
const PYTHON_ENV: &str = "NEBULITH_PYTHON";
const UV_ENV: &str = "NEBULITH_UV";
const CONSTRAINTS_ENV: &str = "NEBULITH_ENGINE_CONSTRAINTS";
const MANIFEST: &str = "runtime.json";
const CONSTRAINTS: &str = "engine-constraints.txt";
const RUNTIME_DIR: &str = "runtime";
const ENVIRONMENT_DIR: &str = "env";

/// The Python and uv the installer ships under the application's resource folder (ADR-0013).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Runtime {
    pub python: PathBuf,
    pub uv: Option<PathBuf>,
    pub constraints: Option<PathBuf>,
    pub manifest: Option<PathBuf>,
}

impl Runtime {
    pub fn bundled(resource_dir: &Path) -> Option<Self> {
        let root = simplified(resource_dir).join(RUNTIME_DIR);
        let python = root.join("python").join(interpreter_path());
        let existing = |path: PathBuf| path.is_file().then_some(path);
        python.is_file().then(|| Self {
            python,
            uv: existing(root.join(executable("uv"))),
            constraints: existing(root.join(CONSTRAINTS)),
            manifest: existing(root.join(MANIFEST)),
        })
    }
}

/// Picks how to run Nebulith, in order: `NEBULITH_PYTHON`, the bundled runtime through a
/// per-user environment, then `uv run` in this repository for development builds.
pub fn launcher(resource_dir: Option<&Path>, state_dir: &Path) -> Result<Command, String> {
    if let Ok(python) = std::env::var(PYTHON_ENV) {
        return Ok(module(Path::new(&python)));
    }
    if let Some(runtime) = resource_dir.and_then(Runtime::bundled) {
        let python = environment(&runtime, &state_dir.join(ENVIRONMENT_DIR))?;
        let mut command = module(&python);
        if let Some(uv) = &runtime.uv {
            command.env(UV_ENV, uv);
        }
        if let Some(constraints) = &runtime.constraints {
            command.env(CONSTRAINTS_ENV, constraints);
        }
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
    Err(format!(
        "the bundled Python runtime is missing; reinstall Nebulith or set {PYTHON_ENV} to a \
         Python interpreter that has nebulith[server] installed"
    ))
}

/// Returns the interpreter of the per-user environment layered on the bundled Python. The
/// environment is created on first use and recreated when the bundled runtime moves or
/// changes with an upgrade, because packages installed for the old runtime may not fit it.
pub fn environment(runtime: &Runtime, dir: &Path) -> Result<PathBuf, String> {
    let python = dir.join(venv_interpreter_path());
    let base = runtime
        .python
        .parent()
        .ok_or("the bundled Python has no parent folder")?;
    let marker = dir.join(MANIFEST);
    let current = runtime
        .manifest
        .as_ref()
        .and_then(|path| fs::read(path).ok());
    if python.is_file()
        && venv_home(dir).as_deref() == Some(base)
        && fs::read(&marker).ok() == current
    {
        return Ok(python);
    }
    let mut command = Command::new(&runtime.python);
    command
        .args([
            "-m",
            "venv",
            "--clear",
            "--system-site-packages",
            "--without-pip",
        ])
        .arg(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    hide_console(&mut command);
    let output = command
        .output()
        .map_err(|error| format!("could not create the Nebulith environment: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "could not create the Nebulith environment in {}: {}",
            dir.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    if let Some(manifest) = current {
        fs::write(&marker, manifest).map_err(|error| error.to_string())?;
    }
    Ok(python)
}

/// Drops the `\\?\` prefix Windows APIs may add to a drive path, so the environment records
/// the same base path however the resource folder was resolved.
fn simplified(path: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    match text.strip_prefix(r"\\?\") {
        Some(rest) if rest.as_bytes().get(1) == Some(&b':') => PathBuf::from(rest),
        _ => path.to_path_buf(),
    }
}

fn venv_home(dir: &Path) -> Option<PathBuf> {
    let config = fs::read_to_string(dir.join("pyvenv.cfg")).ok()?;
    config.lines().find_map(|line| {
        let (key, value) = line.split_once('=')?;
        (key.trim() == "home").then(|| PathBuf::from(value.trim()))
    })
}

fn module(python: &Path) -> Command {
    let mut command = Command::new(python);
    command.args(["-m", "nebulith"]);
    command
}

fn executable(name: &str) -> String {
    format!("{name}{}", std::env::consts::EXE_SUFFIX)
}

fn interpreter_path() -> PathBuf {
    if cfg!(windows) {
        PathBuf::from("python.exe")
    } else {
        Path::new("bin").join("python3")
    }
}

fn venv_interpreter_path() -> PathBuf {
    if cfg!(windows) {
        Path::new("Scripts").join("python.exe")
    } else {
        Path::new("bin").join("python")
    }
}

#[cfg(windows)]
pub fn hide_console(command: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    command.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
pub fn hide_console(_command: &mut Command) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("nebulith-runtime-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn finds_the_bundled_python_and_its_tools() {
        let resources = scratch("bundled");
        assert_eq!(Runtime::bundled(&resources), None);

        let python = resources.join("runtime/python").join(interpreter_path());
        fs::create_dir_all(python.parent().unwrap()).unwrap();
        fs::write(&python, b"").unwrap();
        assert_eq!(
            Runtime::bundled(&resources),
            Some(Runtime {
                python: python.clone(),
                uv: None,
                constraints: None,
                manifest: None,
            })
        );

        let uv = resources.join("runtime").join(executable("uv"));
        let constraints = resources.join("runtime").join(CONSTRAINTS);
        fs::write(&uv, b"").unwrap();
        fs::write(&constraints, b"").unwrap();
        let found = Runtime::bundled(&resources).unwrap();
        assert_eq!(found.uv, Some(uv));
        assert_eq!(found.constraints, Some(constraints));
    }

    #[test]
    fn simplifies_extended_drive_paths_only() {
        assert_eq!(
            simplified(Path::new(r"\\?\C:\Program Files\Nebulith")),
            PathBuf::from(r"C:\Program Files\Nebulith")
        );
        assert_eq!(
            simplified(Path::new(r"\\?\UNC\server\share")),
            PathBuf::from(r"\\?\UNC\server\share")
        );
        assert_eq!(
            simplified(Path::new("/opt/nebulith")),
            PathBuf::from("/opt/nebulith")
        );
    }

    #[test]
    fn reads_the_environment_home() {
        let dir = scratch("home");
        assert_eq!(venv_home(&dir), None);
        fs::write(
            dir.join("pyvenv.cfg"),
            "home = C:\\Nebulith\\runtime\\python\ninclude-system-site-packages = true\n",
        )
        .unwrap();
        assert_eq!(
            venv_home(&dir),
            Some(PathBuf::from(r"C:\Nebulith\runtime\python"))
        );
    }

    #[test]
    fn environments_follow_the_bundled_runtime() {
        let Ok(base) = which_python() else { return };
        let root = scratch("venv");
        let manifest = root.join(MANIFEST);
        fs::write(&manifest, br#"{"nebulith": "0.1.0"}"#).unwrap();
        let dir = root.join("env");
        let runtime = Runtime {
            python: base,
            uv: None,
            constraints: None,
            manifest: Some(manifest.clone()),
        };

        let python = environment(&runtime, &dir).unwrap();
        let installed = dir.join("installed-engine.txt");
        fs::write(&installed, b"").unwrap();
        environment(&runtime, &dir).unwrap();
        let kept = installed.exists();
        fs::write(&manifest, br#"{"nebulith": "0.2.0"}"#).unwrap();
        environment(&runtime, &dir).unwrap();

        assert!(python.is_file());
        assert!(kept);
        assert!(!installed.exists());
        let config = fs::read_to_string(dir.join("pyvenv.cfg")).unwrap();
        assert!(config.contains("include-system-site-packages = true"));
    }

    /// A base interpreter (not a virtual environment) to stand in for the bundled Python.
    fn which_python() -> Result<PathBuf, ()> {
        let any = output_path(Command::new("uv").args(["python", "find"]))
            .or_else(|_| output_path(Command::new("python").args(["-c", "print()"])))?;
        output_path(Command::new(any).args(["-c", "import sys; print(sys._base_executable)"]))
    }

    fn output_path(command: &mut Command) -> Result<PathBuf, ()> {
        let output = command.output().map_err(|_| ())?;
        let path = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
        if output.status.success() && path.is_file() {
            Ok(path)
        } else {
            Err(())
        }
    }
}
