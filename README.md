# vlc-live-subs (MVP)

Cross-platform **Rust Delay-Proxy** for VLC that intercepts a live stream (or local video), tees out 16 kHz mono PCM audio for open-source ASR, holds video+audio in a configurable delay buffer (default **4 seconds**), and muxes **native `S_TEXT/UTF8` subtitles** directly into a live Matroska (`.mkv`) HTTP stream — **zero video re-encoding, zero virtual audio cables, zero OS permission prompts**.

## Architecture

- [`src/fmp4.rs`](src/fmp4.rs) — Pure-Rust Fragmented MP4 (fMP4) stream rewriter: injects a native `tx3g` (3GPP Timed Text UTF-8) subtitle `trak` + `trex` into `moov` and interleaves standalone subtitle `(moof + mdat)` fragments ahead of delayed media fragments. Uses VLC's native `mp4` demuxer + `substx3g` SPU decoder over live HTTP with zero codec errors.
- [`src/ebml.rs`](src/ebml.rs) — Pure-Rust Matroska/EBML rewriter (available on `/stream.mkv` & `/test.mkv` for players like `mpv`).
- [`src/pipeline.rs`](src/pipeline.rs) — Spawns a single dual-output `ffmpeg` process (stream-copied fMP4 on stdout + 16 kHz mono `f32le` PCM tee on localhost TCP), buffers fragments by `delay_ms`, and aligns subtitle PTS to fragment timestamps.
- [`src/transcriber.rs`](src/transcriber.rs) — Pluggable `Transcriber` trait with:
  - `DemoTranscriber` (default: audio-reactive live captions with zero model downloads).
  - `WhisperCliTranscriber` (real live transcription via `whisper.cpp` `whisper-cli`).
  - Ready to drop in `whisper-rs` or `ort` (Silero VAD / Sherpa-ONNX) in-process.
- [`src/main.rs`](src/main.rs) — Localhost Axum streaming server (`127.0.0.1:8787`) + cross-platform `--install-vlc-lua` installer.
- [`vlc/live_subs.lua`](vlc/live_subs.lua) — Tiny VLC Lua extension to route active streams through the local proxy in one click.

## Quick Start

### 1. Build & Run the Proxy Server

```bash
cargo run --release
```

### 2. Test Immediately in VLC (Built-in Test Stream)

Open VLC → **File → Open Network...** (`Cmd+N` on macOS, `Ctrl+N` on Windows/Linux) and paste:

```text
http://127.0.0.1:8787/test.mp4
```

After the 4-second delay buffer fills, you'll see FFmpeg's live test clock video with **frame-synced native VLC subtitles** (`Subtitles → Sub Track → Live AI Subtitles`).

### 3. Install the VLC Lua Extension (One Command)

```bash
cargo run --release -- --install-vlc-lua
```

Restart VLC, then open:
- **macOS:** `VLC → Extensions → Live AI Subtitles (Rust Proxy)`
- **Windows / Linux:** `View → Live AI Subtitles (Rust Proxy)`

### 4. Enable Real Live Whisper Subtitles (`whisper.cpp`)

If you have `whisper-cli` (e.g., `brew install whisper-cpp`) and a GGML model (e.g., `ggml-base.bin` or `ggml-small-q5_1.bin`):

```bash
cargo run --release -- \
  --delay-ms 4500 \
  --chunk-ms 2500 \
  --whisper-bin /opt/homebrew/bin/whisper-cli \
  --whisper-model /path/to/ggml-base.bin
```
