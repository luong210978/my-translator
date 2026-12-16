# My Translator

My Translator is a Tauri 2 desktop app for real-time speech transcription and translation. It supports macOS and Windows.

## Run locally

- Install standalone Node.js with npm, stable Rust with Cargo, and the platform's native build tools. On macOS, use the Apple Command Line Tools.
- Run `npm ci` from the repository root. Use `package-lock.json` for reproducible installs. The checked-in pnpm lockfile currently omits `kuromoji`.
- Run `npm run dev` to build and launch the desktop app. The first run downloads and compiles Rust dependencies. If npm is unavailable after dependencies have been installed, run `node scripts/tauri-with-env.mjs dev`.
- Use `npm run dev:web` at [localhost:3111](http://localhost:3111) for UI-only work. This serves `src/` with a Tauri mock. Verify native capture, desktop IPC, and window behavior in the desktop app.
- The app can launch without a `.env` file. See `.env.example` for optional settings. On macOS, use `APP_IDENTIFIER=com.personal.translator.dev` to give development builds a separate identity for microphone and screen recording permissions. Keep credentials in app settings or a local `.env`.
- If the Tauri CLI reports a native binding error with mismatched macOS Team IDs, use standalone Node.js. Node bundled inside the Codex desktop app cannot load that native addon.

## Build a local macOS app

Run `npm run setup:signing` once on each Mac. It creates a self-signed certificate in the login keychain and sets `APP_IDENTIFIER` and `APP_SIGNING_IDENTITY` in `.env`. macOS then keeps microphone and screen recording permissions across rebuilds. Never commit the certificate's private key.

```sh
APP_IDENTIFIER=com.personal.translator.dev npm run build:dev -- --config '{"bundle":{"createUpdaterArtifacts":false}}'
```

This creates `MyTranslator Dev.app` under `src-tauri/target/release/bundle/macos/`. Without the certificate, the app is ad-hoc signed and macOS asks for permissions again after each rebuild. The config override skips updater artifacts, which require a separate signing key. The distribution build uses `npm run build` and the production signing configuration.

## Where to work

- `src/index.html`, `src/styles/main.css`, and `src/js/` contain the frontend. Tauri serves these files directly, so frontend changes need no bundler.
- `src-tauri/src/lib.rs` registers Tauri commands. Implementations live in `src-tauri/src/commands/`, and platform-specific capture lives in `src-tauri/src/audio/`. When changing an IPC command or event, check the Rust implementation and its JavaScript callers together.
- `scripts/` contains desktop launch and build helpers and the optional offline translation pipeline.

## Verify changes

- For Rust changes, run `cargo fmt --manifest-path src-tauri/Cargo.toml --check` and `npm run lint`. Run `cargo test --manifest-path src-tauri/Cargo.toml` when changing Rust behavior.
- For frontend changes, exercise the affected flow in the browser preview or desktop app. Use the desktop app when the flow relies on native commands, permissions, or audio.
