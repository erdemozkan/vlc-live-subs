# vlc-live-subs

Cross-platform, offline **Rust Delay-Proxy + VLC Lua Extension** that generates live, frame-synced, **multi-track multilingual subtitles** using open-source AI models and injects them natively into VLC's **Subtitles → Sub Track** menu — **zero video re-encoding, zero virtual audio cables, zero OS permission prompts**.

## Highlights

- **Native Multi-Track VLC Subtitles (`fMP4` + `tx3g`):** Injects multiple live subtitle tracks (e.g., `Original`, `English`, `Turkish`, `Spanish`) directly into VLC's `Subtitles → Sub Track` menu with `800 ms` heartbeat slicing and `1,000 ms` silence keepalives for near-instant track switching.
- **Smooth Live Playback:** Auto-selects smooth HLS variants (`<= 2.5 Mbps`), primes a 10 s buffer for 6-second HLS segments, and re-anchors cleanly after upstream CDN dips so VLC never stalls.
- **In-Process ASR + VAD + Sentence Buffering:**
  - **Silero VAD** (`ggml-silero-v6.2.0`) + **Whisper** (`whisper-rs`, capped at 4 P-core threads on Apple Silicon) with repeat-loop protection.
  - **Sentence-complete buffering** (`src/sentence.rs`) holds incomplete clauses and strips Whisper's fake trailing periods on dangling function words so verb-final languages (Turkish, German, Japanese) translate coherently.
- **Two Offline Translation Tiers:**
  - **Tier A (`--translator nllb`, default):** In-process **NLLB-200-distilled-600M (INT8)** via `ct2rs` (~600 MB RAM, fast CPU translation across 200 languages).
  - **Tier B (`--translator llm`, `--llm-model translategemma-4b`):** Native cross-platform **`wgpu`** quantized GGUF LLM engine (Metal / Vulkan / DX12) built with four high-efficiency optimizations:
    1. **CPU-side quantized `token_embd` lookup** (never dequantizes the 262k vocab table to F32 on GPU — cuts wired GPU RAM by ~50%).
    2. **Pre-allocated F16 KV cache + system-prompt KV prefix reuse + `LAST_ONLY` final-layer prefill** (~60–68% faster prefill on every cue).
    3. **Exact pre-load GGUF memory fit check + 16 MiB paced sliced uploads** (refuses to allocate if RAM headroom is unsafe on 16 GiB laptops).
    4. **1-pass, zero-alloc decode** with hardware subgroup-shuffle WGSL kernels (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`), 64×32 register-tiled batched prefill, and 4-byte GPU argmax readback.
- **Single-GPU-Owner Safety:** When `--translator llm` is active, Whisper automatically runs on CPU (`use_gpu = false`) so only one GPU framework owns Metal/Vulkan/DX12 at a time.

## Architecture

- [`src/fmp4.rs`](src/fmp4.rs) — Pure-Rust Fragmented MP4 rewriter (`tx3g` multi-track injection into `moov` + interleaved subtitle fragments).
- [`src/ebml.rs`](src/ebml.rs) — Pure-Rust Matroska/EBML rewriter (`/stream.mkv`, `/test.mkv` for `mpv`).
- [`src/pipeline.rs`](src/pipeline.rs) — Dual-output `ffmpeg` stream-copy + 16 kHz PCM tee, HLS variant resolver (`<= 2.5 Mbps`), 10 s HLS pacer, parallel ASR + translation workers.
- [`src/vad.rs`](src/vad.rs) — Streaming Silero VAD with inter-word dip splitting.
- [`src/sentence.rs`](src/sentence.rs) — Sentence-complete accumulator, dangling-clause merger, repeat-loop dedup, and balanced cue distributor.
- [`src/transcriber.rs`](src/transcriber.rs) — In-process `whisper-rs` transcriber + audio-reactive `--demo` mode.
- [`src/translator.rs`](src/translator.rs) — Tier A in-process NLLB-200 INT8 translator (`ct2rs`).
- [`src/gguf.rs`](src/gguf.rs), [`src/wgsl_kernels.rs`](src/wgsl_kernels.rs), [`src/wgpu_llm.rs`](src/wgpu_llm.rs), [`src/llm_translator.rs`](src/llm_translator.rs) — Tier B native `wgpu` quantized GGUF LLM engine (`TranslateGemma-4B`, `Gemma-3`, `Qwen2.5`, `Qwen3`, `Llama`).
- [`src/main.rs`](src/main.rs) — Axum HTTP proxy (`127.0.0.1:8787`), `/health`, `/languages`, `/stream.mp4`, `/test.mp4`, `--benchmark`, and `--install-vlc-lua`.
- [`vlc/live_subs.lua`](vlc/live_subs.lua) — One-click VLC Lua extension.

## Quick Start

### 1. Build

```bash
cargo build --release
```

### 2. Run the Proxy Server

**Tier A (Fast & Lightweight — NLLB-200 INT8, default):**
```bash
./target/release/vlc-live-subs --translator nllb --model small --langs orig,en,tr,es --delay-ms 7000
```

**Tier B (Context-Aware Idiomatic Subtitles — TranslateGemma-4B on native `wgpu` GPU):**
```bash
./target/release/vlc-live-subs --translator llm --llm-model translategemma-4b --model small --langs orig,tr --delay-ms 7000
```

### 3. Open in VLC

- **Built-in test stream:** Open `http://127.0.0.1:8787/test.mp4` in VLC (**File → Open Network...**).
- **Any live HLS/HTTP stream:**
  ```text
  http://127.0.0.1:8787/stream.mp4?url=<URL_ENCODED_STREAM>&langs=orig,tr&src_lang=en&delay_ms=7000
  ```
- Switch subtitle languages anytime via **Subtitles → Sub Track**.

### 4. Install the VLC Lua Extension

```bash
./target/release/vlc-live-subs --install-vlc-lua
```

Restart VLC, then open:
- **macOS:** `VLC → Extensions → Live AI Subtitles (Rust Proxy)`
- **Windows / Linux:** `View → Live AI Subtitles (Rust Proxy)`

### 5. Benchmark Tier A (NLLB-200) vs Tier B (Local LLM)

```bash
./target/release/vlc-live-subs --benchmark --llm-model translategemma-4b
```
