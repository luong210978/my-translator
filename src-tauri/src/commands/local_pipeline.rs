use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use tauri::ipc::Channel;

/// State for the local pipeline sidecar process
pub struct LocalPipelineState {
    pub process: Mutex<Option<Child>>,
}

fn log_to_file(msg: &str) {
    use std::fs::OpenOptions;
    let dir = if cfg!(windows) {
        std::env::temp_dir()
    } else {
        PathBuf::from("/tmp")
    };
    let _ = OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("personal_translator_pipeline.log"))
        .and_then(|mut f| writeln!(f, "[{}] {}", chrono_now(), msg));
    eprintln!("[local-pipeline] {}", msg);
}

fn chrono_now() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format!("{}", now)
}

#[cfg(not(windows))]
const LOCAL_PATH: &str = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin";

fn find_script(name: &str) -> Result<PathBuf, String> {
    let relative = Path::new("scripts").join(name);
    let executable = std::env::current_exe().unwrap_or_default();
    let executable_dir = executable.parent().unwrap_or(Path::new("."));
    let candidates = [
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join(&relative),
        relative.clone(),
        executable_dir.join("../Resources").join(&relative),
        // Windows installs resources next to the executable.
        executable_dir.join(&relative),
    ];
    candidates
        .into_iter()
        .find(|path| path.is_file())
        .ok_or_else(|| format!("Offline script not found: {name}"))
}

#[cfg(not(windows))]
fn setup_command() -> Result<Command, String> {
    let mut command = Command::new("python3");
    command
        .arg("-B")
        .arg(find_script("setup_mlx.py")?)
        .env("PATH", LOCAL_PATH);
    Ok(command)
}

#[cfg(not(windows))]
fn pipeline_command() -> Result<Command, String> {
    let script = find_script("local_pipeline.py")?;
    let home = std::env::var_os("HOME").ok_or("Home directory unavailable")?;
    let python =
        PathBuf::from(home).join("Library/Application Support/My Translator/mlx-env/bin/python3");
    if !python.is_file() {
        return Err("Run local model setup before starting offline translation.".to_string());
    }
    let mut command = Command::new(python);
    command.arg("-B").arg(script).env("PATH", LOCAL_PATH);
    Ok(command)
}

/// A Python command that does not open a console window.
#[cfg(windows)]
fn python_command(program: impl AsRef<std::ffi::OsStr>) -> Command {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let mut command = Command::new(program);
    command
        .env("PYTHONUTF8", "1")
        .creation_flags(CREATE_NO_WINDOW);
    command
}

/// Folder for the Python environment, llama.cpp and the models.
#[cfg(windows)]
fn engine_dir() -> Result<PathBuf, String> {
    Ok(dirs::data_local_dir()
        .ok_or("Local app data folder unavailable")?
        .join("com.personal.translator")
        .join("local-engine"))
}

/// Find an x64 Python 3.11+. Setup rebuilds the engine's own environment, so it needs
/// a separate interpreter.
#[cfg(windows)]
fn system_python() -> Result<(&'static str, &'static [&'static str]), String> {
    const CANDIDATES: [(&str, &[&str]); 3] = [("py", &["-3"]), ("python", &[]), ("python3", &[])];
    const PROBE: &str = "import platform, sys; \
        sys.exit(platform.machine().upper() != 'AMD64' or sys.version_info < (3, 11))";
    CANDIDATES
        .into_iter()
        .find(|(program, args)| {
            python_command(program)
                .args(*args)
                .args(["-c", PROBE])
                .output()
                .is_ok_and(|output| output.status.success())
        })
        .ok_or_else(|| {
            "Offline mode needs Python 3.11 or later (64-bit). Install it with: \
             winget install Python.Python.3.12"
                .to_string()
        })
}

#[cfg(windows)]
fn setup_command() -> Result<Command, String> {
    let (program, args) = system_python()?;
    let mut command = python_command(program);
    command
        .args(args)
        .arg("-B")
        .arg(find_script("setup_windows.py")?)
        .arg("--env-dir")
        .arg(engine_dir()?);
    Ok(command)
}

#[cfg(windows)]
fn pipeline_command() -> Result<Command, String> {
    let script = find_script("local_pipeline_windows.py")?;
    let python = engine_dir()?.join("venv/Scripts/python.exe");
    if !python.is_file() {
        return Err("Run local model setup before starting offline translation.".to_string());
    }
    let mut command = python_command(python);
    command.arg("-B").arg(script);
    Ok(command)
}

/// Start the local translation pipeline (Python sidecar)
#[tauri::command]
pub fn start_local_pipeline(
    source_lang: String,
    target_lang: String,
    channel: Channel<String>,
    state: tauri::State<'_, LocalPipelineState>,
) -> Result<(), String> {
    log_to_file(&format!(
        "start_local_pipeline called: src={}, tgt={}",
        source_lang, target_lang
    ));

    // Send status to frontend
    let _ = channel.send(r#"{"type":"status","message":"Stopping old pipeline..."}"#.to_string());

    // Stop existing pipeline
    stop_local_pipeline_inner(&state);

    let mut child = pipeline_command()?
        .arg("--source-lang")
        .arg(&source_lang)
        .arg("--target-lang")
        .arg(&target_lang)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            let msg = format!("Failed to start pipeline: {}", e);
            log_to_file(&msg);
            msg
        })?;

    log_to_file(&format!("Python process spawned, PID={}", child.id()));
    let _ = channel.send(format!(
        r#"{{"type":"status","message":"Python started (PID={}), loading models..."}}"#,
        child.id()
    ));

    // Read stdout in a background thread and forward JSON to frontend
    let stdout = child.stdout.take().ok_or("Failed to get stdout")?;

    let stderr = child.stderr.take().ok_or("Failed to get stderr")?;

    // Forward stdout (JSON results) to frontend
    let channel_clone = channel.clone();
    std::thread::spawn(move || {
        use std::io::BufRead;
        let reader = std::io::BufReader::new(stdout);
        for line in reader.lines() {
            match line {
                Ok(line) if !line.is_empty() => {
                    // Keep meeting transcripts out of the Windows temp folder.
                    if cfg!(not(windows)) {
                        log_to_file(&format!("stdout: {}", &line));
                    }
                    let _ = channel_clone.send(line);
                }
                Err(e) => {
                    log_to_file(&format!("stdout error: {}", e));
                    break;
                }
                _ => {}
            }
        }
        log_to_file("stdout reader ended");
    });

    std::thread::spawn(move || {
        use std::io::BufRead;
        for line in std::io::BufReader::new(stderr)
            .lines()
            .map_while(Result::ok)
        {
            log_to_file(&format!("stderr: {line}"));
        }
    });

    let mut proc = state.process.lock().map_err(|e| e.to_string())?;
    *proc = Some(child);

    log_to_file("Pipeline state saved, returning OK");
    Ok(())
}

/// Send audio data to the local pipeline stdin
#[tauri::command]
pub fn send_audio_to_pipeline(
    data: Vec<u8>,
    state: tauri::State<'_, LocalPipelineState>,
) -> Result<(), String> {
    let mut proc = state.process.lock().map_err(|e| e.to_string())?;
    if let Some(ref mut child) = *proc {
        if let Some(ref mut stdin) = child.stdin {
            stdin.write_all(&data).map_err(|e| {
                log_to_file(&format!("stdin write error: {}", e));
                e.to_string()
            })?;
            stdin.flush().map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Stop the local pipeline
#[tauri::command]
pub fn stop_local_pipeline(state: tauri::State<'_, LocalPipelineState>) -> Result<(), String> {
    log_to_file("stop_local_pipeline called");
    stop_local_pipeline_inner(&state);
    Ok(())
}

fn stop_local_pipeline_inner(state: &LocalPipelineState) {
    if let Ok(mut proc) = state.process.lock() {
        if let Some(mut child) = proc.take() {
            log_to_file(&format!("Killing pipeline PID={}", child.id()));
            // Close stdin to signal the pipeline to stop
            drop(child.stdin.take());
            // Give it a moment, then kill if needed
            std::thread::sleep(std::time::Duration::from_millis(500));
            let _ = child.kill();
            let _ = child.wait();
            log_to_file("Pipeline killed");
        }
    }
}

/// Check if local model setup is complete
#[tauri::command]
pub fn check_mlx_setup() -> Result<String, String> {
    let output = setup_command()?
        .arg("--check")
        .output()
        .map_err(|e| format!("Failed to check local model setup: {e}"))?;
    let state: serde_json::Value = serde_json::from_slice(&output.stdout).map_err(|_| {
        format!(
            "Failed to check local model setup: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
    })?;
    Ok(state.to_string())
}

/// Run local model setup (install venv + packages + download models)
#[tauri::command]
pub fn run_mlx_setup(channel: Channel<String>) -> Result<(), String> {
    log_to_file("run_mlx_setup called");

    let mut child = setup_command()?
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to start setup: {e}"))?;

    log_to_file(&format!("Setup process spawned, PID={}", child.id()));

    // Forward stdout (JSON progress) to frontend
    let stdout = child.stdout.take().ok_or("Failed to get stdout")?;
    let channel_clone = channel.clone();
    std::thread::spawn(move || {
        use std::io::BufRead;
        let reader = std::io::BufReader::new(stdout);
        for line in reader.lines() {
            match line {
                Ok(line) if !line.is_empty() => {
                    log_to_file(&format!("setup stdout: {}", &line));
                    let _ = channel_clone.send(line);
                }
                Err(e) => {
                    log_to_file(&format!("setup stdout error: {}", e));
                    break;
                }
                _ => {}
            }
        }
    });

    // Forward stderr to log + frontend
    let stderr = child.stderr.take().ok_or("Failed to get stderr")?;
    let channel_clone2 = channel.clone();
    std::thread::spawn(move || {
        use std::io::BufRead;
        let reader = std::io::BufReader::new(stderr);
        for line in reader.lines() {
            match line {
                Ok(line) => {
                    log_to_file(&format!("setup stderr: {}", line));
                    let _ = channel_clone2
                        .send(serde_json::json!({"type": "log", "message": line}).to_string());
                }
                Err(_) => break,
            }
        }
    });

    std::thread::spawn(move || {
        let _ = child.wait();
    });

    Ok(())
}
