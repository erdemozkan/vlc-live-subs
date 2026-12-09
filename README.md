# vlc-live-subs

Cross-platform, 100% offline **Rust Delay-Proxy + VLC Lua Extension** that generates live, frame-synced, **multi-track multilingual subtitles** using open-source AI models and injects them natively into VLC's **Subtitles → Sub Track** menu — **zero video re-encoding, zero virtual audio cables, zero OS permission prompts**.

<p align="center">
  <img src="assets/demo.gif" alt="vlc-live-subs live multi-track VLC demo" width="640" />
</p>

## Why `vlc-live-subs`?

- **Native VLC Multi-Track Subtitles (`fMP4` + `tx3g`):** Injects multiple live subtitle tracks (e.g. `Original`, `English`, `Turkish`, `Spanish`, `German`) directly into VLC's **Subtitles → Sub Track** menu with `800 ms` heartbeat slicing and `1,000 ms` silence keepalives for `< 1 s` track switching.
- **0 ms Perceived Lip-Sync:** Holds untouched stream-copied video + audio in a configurable `delay_ms` ring buffer (`10 s` auto-prime for 6-second HLS streams, `<= 2.5 Mbps` smooth variant selector) while running ASR + translation in parallel so subtitles appear on the exact frame the speaker talks.
- **Sentence-Complete Translation (SOV-Friendly):** Groups speech with **Silero VAD**, merges cut-off clauses across Whisper's fake trailing periods, and translates complete sentences so verb-final languages like **Turkish, German, and Japanese** read naturally instead of word-for-word fragments.
- **Two Offline Translation Tiers:**
  - **Tier A (`--translator nllb`, default):** Fast CPU **NLLB-200-distilled-600M (INT8)** via `ct2rs` (~600 MB RAM, 200 languages, ~450 ms/sentence).
  - **Tier B (`--translator llm`, `--llm-model translategemma-4b`):** Pure-Rust native **`wgpu`** quantized GGUF LLM engine (Metal on macOS, Vulkan on Linux, DX12/Vulkan on Windows) featuring:
    1. **CPU-side quantized `token_embd` lookup** (`< 0.01 ms/tok`) — never dequantizes the 262k vocab table into F32 on GPU (**~53% less wired GPU RAM**: `2.55 GiB` vs `5.5 GiB` on 4B Gemma models).
    2. **Pre-allocated F16 KV cache + system-prompt KV prefix reuse + `LAST_ONLY` final-layer prefill** (**~68% faster prefill** on every subtitle cue).
    3. **Exact GGUF-header memory fit guard + 16 MiB paced sliced uploads** — verifies live RAM headroom before allocating a single GPU buffer.
    4. **1-Pass, Zero-Alloc Decode** — hardware `subgroupShuffleXor` WGSL kernels (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`), 64×32 register-tiled batched prefill, dynamic-offset bind groups, and 4-byte GPU argmax readback.
- **Single-GPU-Owner Hardware Safety:** When `--translator llm` is active, Whisper automatically runs on CPU (`4` P-core threads) so two GPU frameworks never fight for unified memory.

---

## Measured Performance (16 GB Apple M3)

| Engine / Model | Wired GPU RAM | Prefill (Warmed KV Reuse) | Decode Speed | Typical Cue Latency | Idiom Quality (`"Made in Germany."` / `"threw in the towel"`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Tier A:** `NLLB-200-600M` (INT8 CPU) | `0 MiB` (~600 MB CPU) | — | — | **`~350–550 ms`** | Literal (*"Almanya'da yapılmış."* / *"havluyu atmış"*) |
| **Tier B:** `TranslateGemma-4B` (`Q4_K_M`, `wgpu` Metal) | **`2,419 MiB`** (`2368` weights + `51` KV) | **`~625 ms`** (`78` prompt toks reused) | **`18.5–20.3 tok/s`** | **`~1.1–1.7 s`** | Idiomatic (**"Almanya'da üretilmiştir."** / **"sonunda pes etti"**) |

---

## Quick Start

### 1. Prerequisites & Build

Requires Rust (`1.80+`) and `ffmpeg` in your `PATH` (`brew install ffmpeg` on macOS). All AI models auto-download and cache on first use.

```bash
cargo build --release
```

### 2. Start the Companion Proxy

**Option A — Fast & Lightweight CPU Mode (`NLLB-200 INT8`, default):**
```bash
./target/release/vlc-live-subs \
  --translator nllb \
  --model small \
  --langs orig,en,tr,es \
  --delay-ms 7000
```

**Option B — Idiomatic Context-Aware GPU LLM Mode (`TranslateGemma-4B` via `wgpu`):**
```bash
./target/release/vlc-live-subs \
  --translator llm \
  --llm-model translategemma-4b \
  --model small \
  --langs orig,tr \
  --delay-ms 7000
```

### 3. Watch in VLC

- **One-Click VLC Extension (Recommended):**
  ```bash
  ./target/release/vlc-live-subs --install-vlc-lua
  ```
  Restart VLC, play any stream, and click:
  - **macOS:** `VLC → Extensions → Live AI Subtitles (Rust Proxy)`
  - **Windows / Linux:** `View → Live AI Subtitles (Rust Proxy)`

- **Direct Network URL (`Cmd+N` / `Ctrl+N` in VLC):**
  - Built-in test pattern: `http://127.0.0.1:8787/test.mp4`
  - Any live HLS / HTTP stream:
    ```text
    http://127.0.0.1:8787/stream.mp4?url=https%3A%2F%2Fdwamdstream102.akamaized.net%2Fhls%2Flive%2F2015525%2Fdwstream102%2Findex.m3u8&langs=orig,tr&src_lang=en&delay_ms=7000
    ```
  - Switch languages anytime under **Subtitles → Sub Track**.

### 4. Run the Built-In Translation Benchmark

```bash
./target/release/vlc-live-subs --benchmark --llm-model translategemma-4b
```

---

## Project Layout

| File | Purpose |
| :--- | :--- |
| [`src/main.rs`](src/main.rs) | CLI, Axum HTTP server (`127.0.0.1:8787`), safety guards, `--benchmark`, `--install-vlc-lua` |
| [`src/pipeline.rs`](src/pipeline.rs) | Dual-output `ffmpeg` stream-copy + 16 kHz PCM tee, `<= 2.5 Mbps` HLS resolver, 10 s HLS pacer |
| [`src/fmp4.rs`](src/fmp4.rs) | Pure-Rust fMP4 `moov` rewriter + multi-track `tx3g` subtitle fragment injector |
| [`src/ebml.rs`](src/ebml.rs) | Pure-Rust Matroska/EBML subtitle injector (`/stream.mkv`, `/test.mkv`) |
| [`src/vad.rs`](src/vad.rs) | Streaming Silero VAD with natural-pause & inter-word dip segmentation |
| [`src/sentence.rs`](src/sentence.rs) | Sentence-complete accumulator, dangling-period merger, repeat-loop dedup |
| [`src/transcriber.rs`](src/transcriber.rs) | In-process `whisper-rs` ASR (4 P-core CPU cap in LLM mode) + `--demo` mode |
| [`src/translator.rs`](src/translator.rs) | Tier A NLLB-200 INT8 any-to-any translator (`ct2rs`) |
| [`src/gguf.rs`](src/gguf.rs) | Pure-Rust GGUF parser, exact `estimate_fit()`, CPU single-row quantized embedding lookup |
| [`src/wgsl_kernels.rs`](src/wgsl_kernels.rs) | Verified quantized matvec (`Q4_0`..`Q6_K`, `F16`), 64×32 batched prefill, F16 GQA attention, GPU argmax |
| [`src/wgpu_llm.rs`](src/wgpu_llm.rs) | Native 1-pass zero-alloc `wgpu` LLM runtime with F16 KV prefix reuse & 16 MiB sliced uploads |
| [`src/llm_translator.rs`](src/llm_translator.rs) | Context-aware subtitle prompt builder, RAM headroom guard, multi-track parser |
| [`vlc/live_subs.lua`](vlc/live_subs.lua) | Cross-platform VLC Lua extension |
