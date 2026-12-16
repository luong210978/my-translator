/**
 * UI Shell — activity-first navigation for the main overlay window.
 *
 * Owns WHICH activity panel (live | read | library) is visible and the
 * top-bar switcher state. Side effects of entering/leaving an activity
 * (pausing the live session, draining TTS, rendering the session list)
 * stay in app.js, which listens for the `activity-changed` CustomEvent
 * dispatched from here.
 */

const ACTIVITIES = ['live', 'read', 'library'];

let currentActivity = 'live';

export function getActivity() {
    return currentActivity;
}

export function setActivity(id) {
    if (!ACTIVITIES.includes(id) || id === currentActivity) return;
    const previous = currentActivity;
    currentActivity = id;

    document.querySelectorAll('.activity-tab').forEach((btn) => {
        btn.classList.toggle('active', btn.dataset.activity === id);
    });
    document.querySelectorAll('.activity-panel').forEach((p) => {
        p.classList.toggle('active', p.dataset.activity === id);
    });
    // Body class lets CSS adapt shared chrome (e.g. hide floating controls
    // outside Live) without JS touching each element.
    ACTIVITIES.forEach((a) => document.body.classList.toggle(`activity-${a}`, a === id));

    document.dispatchEvent(new CustomEvent('activity-changed', {
        detail: { activity: id, previous },
    }));
}

/** Red "recording" dot on the Live tab while a session runs in background. */
export function setLiveBadge(on) {
    document.getElementById('live-tab-badge')?.classList.toggle('visible', !!on);
}

export function initShell() {
    document.querySelectorAll('.activity-tab').forEach((btn) => {
        btn.addEventListener('click', () => setActivity(btn.dataset.activity));
    });
    document.body.classList.add('activity-live');
    setChromeHidden(manualCompact);

    // Auto-hide interaction watchers (armed only while a live session runs)
    window.addEventListener('mousemove', onChromeInteract, { passive: true });
    window.addEventListener('keydown', onChromeInteract);
    document.addEventListener('activity-changed', refreshGhost);
}

/* ── Chrome hide/show — ONE mechanism for manual Compact and auto-hide ──
 * Reuses the existing compact CSS (drag-region.compact-hidden +
 * overlay.compact-mode with its hover-reveal). Manual compact wins over
 * the auto watcher: interactions never un-hide a manually compacted UI. */

const AUTO_HIDE_IDLE_MS = 3000;

let manualCompact = localStorage.getItem('manual_compact') === '1';
let chromeHidden = false;
let autoWatching = false;
let autoHideEnabled = localStorage.getItem('auto_hide_toolbar') !== '0'; // default ON
let idleTimer = null;
let lastInteract = 0;

function setChromeHidden(hide) {
    chromeHidden = hide;
    document.getElementById('drag-region')?.classList.toggle('compact-hidden', hide);
    document.getElementById('overlay-view')?.classList.toggle('compact-mode', hide);
    document.querySelector('.live-status-row')?.classList.toggle('chrome-hidden', hide);
    document.querySelector('.live-action-row')?.classList.toggle('chrome-hidden', hide);
}

function armIdleTimer() {
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => {
        // Ghost already hides the chrome, and collapsing it would move the captions.
        if (autoWatching && autoHideEnabled && !manualCompact && !ghost &&
            currentActivity === 'live' && !anyMenuOpen()) {
            setChromeHidden(true);
        }
    }, AUTO_HIDE_IDLE_MS);
}

function onChromeInteract() {
    const now = Date.now();
    if (now - lastInteract < 100) return; // throttle for transcript-stream perf
    lastInteract = now;
    if (!autoWatching) return;
    if (chromeHidden && !manualCompact) setChromeHidden(false);
    armIdleTimer();
}

/** Called by app when a live session starts/stops. */
export function startAutoHideWatch() {
    if (!autoWatching) {
        autoWatching = true;
        armIdleTimer();
        watchCursor(ghostEnabled);
    }
    refreshGhost(); // the session state may have changed to or from an error
}

export function stopAutoHideWatch() {
    if (autoWatching) watchCursor(false);
    autoWatching = false;
    clearTimeout(idleTimer);
    refreshGhost();
    if (!manualCompact && chromeHidden) setChromeHidden(false);
}

/** Manual Compact from the ⋯ menu — sticky until toggled back. */
export function toggleManualCompact() {
    manualCompact = !manualCompact;
    localStorage.setItem('manual_compact', manualCompact ? '1' : '0');
    setChromeHidden(manualCompact);
    return manualCompact;
}

export function isAutoHideEnabled() {
    return autoHideEnabled;
}

export function setAutoHideEnabled(on) {
    autoHideEnabled = !!on;
    localStorage.setItem('auto_hide_toolbar', on ? '1' : '0');
    if (!on && !manualCompact && chromeHidden) setChromeHidden(false);
}

/* ── Ghost — only the captions stay visible while the cursor is elsewhere ──
 * Rust reports the cursor, since the webview gets no hover events while
 * another app is active. Without those reports the window stays as it is. */

const GHOST_DELAY_MS = 400;

let ghostEnabled = localStorage.getItem('ghost_background') !== '0'; // default ON
let cursorInside = true;
let ghost = false;
let ghostTimer = null;

function watchCursor(enabled) {
    cursorInside = true;
    window.__TAURI__.core.invoke('set_cursor_watch', { enabled })
        .catch((err) => console.error('[Ghost] Cursor watch failed:', err));
}

function canGhost() {
    return ghostEnabled && autoWatching && !cursorInside && currentActivity === 'live' &&
        !anyMenuOpen() &&
        !document.querySelector('#status-indicator.error') &&
        ![...document.querySelectorAll('.modal-overlay')].some((m) => m.style.display !== 'none');
}

function setGhost(on) {
    ghost = on;
    document.body.classList.toggle('ghost', on);
}

function refreshGhost() {
    clearTimeout(ghostTimer);
    if (!canGhost()) setGhost(false);
    else if (!ghost) ghostTimer = setTimeout(() => setGhost(canGhost()), GHOST_DELAY_MS);
}

function onCursorInside(inside) {
    if (!autoWatching) return;
    cursorInside = inside;
    refreshGhost();
    if (inside) onChromeInteract();
}

export function isGhostEnabled() {
    return ghostEnabled;
}

export function setGhostEnabled(on) {
    ghostEnabled = !!on;
    localStorage.setItem('ghost_background', on ? '1' : '0');
    if (autoWatching) watchCursor(ghostEnabled);
    refreshGhost();
}

/**
 * Wire a trigger button to a dropdown/menu element: click toggles, click
 * outside or Esc closes. Returns { close } so callers can close programmatically.
 */
export function bindMenu(triggerId, menuId) {
    const trigger = document.getElementById(triggerId);
    const menu = document.getElementById(menuId);
    if (!trigger || !menu) return { close: () => {} };

    const close = () => { menu.style.display = 'none'; };
    const isOpen = () => menu.style.display !== 'none';

    trigger.addEventListener('click', (e) => {
        e.stopPropagation();
        menu.style.display = isOpen() ? 'none' : '';
    });
    document.addEventListener('click', (e) => {
        if (isOpen() && !menu.contains(e.target)) close();
    });
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && isOpen()) close();
    });
    return { close };
}

/** True while any shell-managed menu/popover is open (used by auto-hide). */
export function anyMenuOpen() {
    const m = document.getElementById('more-menu');
    return !!m && m.style.display !== 'none';
}

/* ── Window modes: overlay (small, floating) ↔ expanded (comfortable) ──
 * Sizes persist per-mode in localStorage (same store the app already uses
 * for window_state), so no backend settings round-trip is needed. */

const EXPANDED_DEFAULT = { w: 900, h: 640 };

let appWindowRef = null;
let windowMode = 'overlay';
let applyingMode = false; // guard: programmatic setSize must not overwrite saved sizes
let resizeSaveTimer = null;

export function getWindowMode() {
    return windowMode;
}

async function currentLogicalSize() {
    const factor = await appWindowRef.scaleFactor();
    const size = await appWindowRef.innerSize();
    return { w: Math.round(size.width / factor), h: Math.round(size.height / factor) };
}

async function saveSizeForMode(mode) {
    try {
        localStorage.setItem(`win_size_${mode}`, JSON.stringify(await currentLogicalSize()));
    } catch { /* size save is best-effort */ }
}

export async function applyWindowMode(mode) {
    if (!appWindowRef || (mode !== 'overlay' && mode !== 'expanded')) return;
    const { LogicalSize } = window.__TAURI__.window;

    if (mode !== windowMode) await saveSizeForMode(windowMode); // remember size we leave behind
    windowMode = mode;
    localStorage.setItem('window_mode', mode);
    document.body.classList.toggle('expanded', mode === 'expanded');

    let target = null;
    try { target = JSON.parse(localStorage.getItem(`win_size_${mode}`) || 'null'); } catch { }
    if (!target && mode === 'expanded') target = EXPANDED_DEFAULT;
    if (target) {
        applyingMode = true;
        try { await appWindowRef.setSize(new LogicalSize(target.w, target.h)); } catch { }
        applyingMode = false;
    }
    const btn = document.getElementById('btn-window-mode');
    if (btn) btn.title = mode === 'expanded' ? 'Thu về overlay nhỏ' : 'Mở rộng cửa sổ';
}

export async function toggleWindowMode() {
    await applyWindowMode(windowMode === 'expanded' ? 'overlay' : 'expanded');
}

export async function initWindowModes(appWindow) {
    appWindowRef = appWindow;
    try {
        await appWindow.listen('cursor-inside', (event) => onCursorInside(event.payload));
    } catch { /* events unavailable — the background just stays visible */ }
    document.getElementById('btn-window-mode')?.addEventListener('click', () => toggleWindowMode());

    // User resizes update the remembered size of the CURRENT mode (debounced).
    try {
        await appWindow.onResized(() => {
            if (applyingMode) return;
            clearTimeout(resizeSaveTimer);
            resizeSaveTimer = setTimeout(() => saveSizeForMode(windowMode), 500);
        });
    } catch { /* onResized unavailable — sizes just won't persist */ }

    const saved = localStorage.getItem('window_mode');
    if (saved === 'expanded') await applyWindowMode('expanded');
}
