use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tauri::{Emitter, WebviewWindow};

const POLL_INTERVAL: Duration = Duration::from_millis(100);
/// Keeps the window shown while the cursor is on its resize edges.
const EDGE_MARGIN: f64 = 6.0;

/// Each call starts a new generation, which ends the thread of the previous one.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// Report whether the cursor is over the window with `cursor-inside` events.
///
/// The webview gets no hover events while another app is active, so poll instead.
#[tauri::command]
pub fn set_cursor_watch(enabled: bool, window: WebviewWindow) {
    let generation = GENERATION.fetch_add(1, Ordering::SeqCst) + 1;
    if !enabled {
        return;
    }
    std::thread::spawn(move || {
        let mut last = None;
        while GENERATION.load(Ordering::SeqCst) == generation {
            if let Ok(inside) = cursor_inside(&window) {
                if last != Some(inside) {
                    last = Some(inside);
                    let _ = window.emit("cursor-inside", inside);
                }
            }
            std::thread::sleep(POLL_INTERVAL);
        }
    });
}

fn cursor_inside(window: &WebviewWindow) -> tauri::Result<bool> {
    let window_scale = window.scale_factor()?;
    // macOS scales the cursor position by the primary display, and the window by its own.
    #[cfg(target_os = "macos")]
    let cursor_scale = window
        .primary_monitor()?
        .map_or(window_scale, |monitor| monitor.scale_factor());
    #[cfg(not(target_os = "macos"))]
    let cursor_scale = window_scale;

    let cursor = window.cursor_position()?.to_logical::<f64>(cursor_scale);
    let origin = window.outer_position()?.to_logical::<f64>(window_scale);
    let size = window.outer_size()?.to_logical::<f64>(window_scale);
    Ok(cursor.x >= origin.x - EDGE_MARGIN
        && cursor.x <= origin.x + size.width + EDGE_MARGIN
        && cursor.y >= origin.y - EDGE_MARGIN
        && cursor.y <= origin.y + size.height + EDGE_MARGIN)
}
