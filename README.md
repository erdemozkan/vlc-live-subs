# vlc-live-subs

Cross-platform, 100% offline **VLC Live AI Subtitles Extension & On-Demand Rust Engine** (`macOS`, `Windows`, `Linux`) that generates live, frame-synced, **multi-track multilingual subtitles** using open-source AI models and injects them natively into VLC's **Subtitles → Sub Track** menu — **zero video re-encoding, zero Terminal windows after install, zero virtual audio cables, zero OS permission prompts**.

<p align="center">
  <img src="assets/demo.gif" alt="vlc-live-subs live multi-track VLC demo" width="640" />
</p>

**[User manual](MANUAL.md)**: what your computer needs, which AI model to pick, choosing up to 3 languages, and switching subtitles while you watch ([also on the web](https://bristolwrites.com/vlclivesubs/manual/)).

---

> [!IMPORTANT]
> **The first use needs a big download, and subtitles only appear after it.** The AI models are not in the installer:
>
> | When | What downloads | Size |
> |---|---|---|
> | During setup | Speech recognition (Whisper) | ~182 MB |
> | The first time you click **Start Live Subtitles** | The translation engine you picked: **TranslateGemma-4B** (best quality) | ~2.3 GB |
> | | or **NLLB-200** (smaller and faster) | ~616 MB |
> | | or **Gemma-3-1B** | ~806 MB |
>
> Your video plays straight away and shows the download progress on the picture. On a slow connection this can take a while: 2.3 GB takes about 6 minutes at 50 Mbit/s, or 30 minutes at 10 Mbit/s. It happens **once per engine**; after that everything works offline. To get it over with, choose the full preload during setup on Mac or Windows.

## 1-Click Install (macOS, Windows & Linux)

Install once, then use **directly inside VLC** forever — no Terminal or background console windows required:

- **macOS (11 Big Sur → 15 Sequoia+, Apple Silicon & Intel):**
  - Open **`vlc-live-subs-macos-arm64.dmg`** (or `x86_64.dmg`) from Releases and double-click **`Install VLC Live Subtitles.app`**, **or** run:
    ```bash
    curl -fsSL https://raw.githubusercontent.com/erdemozkan/vlc-live-subs/main/packaging/install.sh | sh
    ```
- **Windows (Windows 10 & Windows 11, 64-bit — Zero Admin Required; Windows on ARM runs the x64 build through Windows' built-in emulation):**
  - Run **`vlc-live-subs-windows-x86_64-setup.exe`** from Releases, **or** run in PowerShell:
    ```powershell
    irm https://raw.githubusercontent.com/erdemozkan/vlc-live-subs/main/packaging/install.ps1 | iex
    ```
- **Linux (Ubuntu, Debian, Fedora, Arch, Mint — x86-64 & ARM64 — Native, Snap & Flatpak VLC):**
  - Install the `.deb` package (`sudo dpkg -i vlc-live-subs_1.2.3_amd64.deb`, or `_arm64.deb`), **or** install per-user on any distro:
    ```bash
    curl -fsSL https://raw.githubusercontent.com/erdemozkan/vlc-live-subs/main/packaging/install.sh | sh
    ```

### How to Use Inside VLC

1. Open (or restart) **VLC Media Player** and play any live stream or video.
2. Open the extension from VLC's menu bar:
   - **macOS:** `VLC → Extensions → Live AI Subtitles`
   - **Windows & Linux:** `View → Live AI Subtitles`
3. Pick your subtitle tracks: `orig` plus up to 3 languages, e.g. `orig,en,tr,es` (setup asks for your preferred languages, and the extension remembers your last choice). There are [43 languages](MANUAL.md#all-43-languages) to choose from. Then pick a translation engine (**`TranslateGemma-4B` Idiomatic GPU LLM** or **`NLLB-200 INT8` Fast CPU**), then click **Start Live Subtitles!**.
4. Switch languages anytime from VLC's native **Subtitles → Subtitle Track** menu (macOS; press `S`) or **Subtitle → Sub Track** (Windows & Linux; press `V`).

<p align="center"><a href="https://bristolwrites.com/vlclivesubs/img/switch-languages.mp4"><img src="assets/switch-languages.jpg" alt="VLC Subtitles menu, Subtitle Track: switching live subtitles from the original Spanish to English" width="640" /></a><br><sub>▶ <a href="https://bristolwrites.com/vlclivesubs/img/switch-languages.mp4">Watch the 27-second clip</a>: live subtitles switching from Spanish to English to Turkish</sub></p>

The download progress shows on the video itself, for example `[AI Setup] Downloading TranslateGemma-4B: 42% (985 / 2350 MB @ 28.4 MB/s)`, and the engine list marks each engine `[Ready - Cached]` or `[auto-download on 1st use]`.

**When you are not watching:** the helper idles at ~11 MB RAM, 0% CPU and 0 MB GPU, and unloads all AI models 3 minutes after playback ends.

### Security & Privacy (`v1.2`)

- **Your audio never leaves your computer.** The service listens only on `127.0.0.1:8787` and only answers VLC on this machine: requests from web pages (any `Origin`, a cross-site `Sec-Fetch-Site`, a foreign `Referer` or `Host`) are refused, which also blocks DNS-rebinding tricks.
- **Only real media is opened.** Sources must be `http(s)://` streams, `file://` URIs or absolute local paths, and `ffmpeg` gets a narrow `-protocol_whitelist` for each input.
- **Pinned, verified downloads.** Every AI model is pinned to an exact Hugging Face commit and checked by SHA-256 and size; the auto-installed `ffmpeg` is a pinned `9.1` build, also checked by SHA-256. Downloads resume after a dropped connection and time out instead of hanging.
- **Bounded resources.** At most 3 streams at once, `delay_ms` capped at `60,000`, and a stopped or failed stream frees its models and `ffmpeg` immediately. If speech recognition falls behind, the oldest audio is skipped so subtitles stay in sync and the video never stalls.
- **Verified installers.** Each release publishes `SHA256SUMS`; `install.sh` and `install.ps1` check the download against it before running anything. The `.dmg` and `.exe` are not yet signed by Apple or Microsoft, so the first launch needs *Open Anyway* (macOS) or *More info → Run anyway* (Windows).

### Clean Uninstall

- **macOS / Linux:** Run `vlc-live-subs --uninstall` (or double-click `Uninstall VLC Live Subtitles.command` in the `.dmg`).
- **Windows:** Uninstall **VLC Live AI Subtitles** from *Settings → Installed Apps*, or run `vlc-live-subs.exe --uninstall`.

---

## Why `vlc-live-subs`?

- **Native VLC Multi-Track Subtitles (`fMP4` + `tx3g`):** Injects multiple live subtitle tracks (e.g. `Original`, `English`, `Turkish`, `Spanish`, `German`) directly into VLC's **Subtitles → Sub Track** menu with `800 ms` heartbeat slicing and `1,000 ms` silence keepalives for `< 1 s` track switching.
- **0 ms Perceived Lip-Sync:** Holds untouched stream-copied video + audio in a configurable `delay_ms` ring buffer (`10 s` auto-prime for 6-second HLS streams, `<= 2.5 Mbps` smooth variant selector) while running ASR + translation in parallel so subtitles appear on the exact frame the speaker talks.
- **Sentence-Complete Translation (SOV-Friendly):** Groups speech with **Silero VAD**, merges cut-off clauses across Whisper's fake trailing periods, and translates complete sentences so verb-final languages like **Turkish, German, and Japanese** read naturally instead of word-for-word fragments.
- **Two Offline Translation Tiers (Selectable Directly in VLC):**
  - **Tier A (`NLLB-200-distilled-600M INT8`):** Fast CPU engine via `ct2rs` (~600 MB RAM, 200 languages, ~450 ms/sentence).
  - **Tier B (`TranslateGemma-4B` via Native `wgpu`):** Pure-Rust quantized GGUF LLM engine (Metal on macOS, Vulkan on Linux, DX12/Vulkan on Windows) featuring:
    1. **CPU-side quantized `token_embd` lookup** (`< 0.01 ms/tok`) — never dequantizes the 262k vocab table into F32 on GPU (**~53% less wired GPU RAM**: `2.42 GiB` vs `5.5 GiB` on 4B Gemma models).
    2. **Pre-allocated F16 KV cache + system-prompt KV prefix reuse + `LAST_ONLY` final-layer prefill** (**~68% faster prefill** on every subtitle cue).
    3. **Exact GGUF-header memory fit guard + 16 MiB paced sliced uploads** — verifies live RAM headroom before allocating a single GPU buffer.
    4. **1-Pass, Zero-Alloc Decode** — hardware `subgroupShuffleXor` WGSL kernels (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`), 64×32 register-tiled batched prefill, dynamic-offset bind groups, and 4-byte GPU argmax readback.
- **GPU Sharing:** On Apple Silicon, Whisper stays on Metal next to the LLM (unified memory), with one Whisper working state per stream. On Windows and Linux, when an LLM stream starts, Whisper moves to CPU threads so two GPU frameworks never compete for VRAM.

---

## Measured Performance (16 GB Apple M3)

| Engine / Model | Wired GPU RAM | Prefill (Warmed KV Reuse) | Decode Speed | Typical Cue Latency | Idiom Quality (`"Made in Germany."` / `"threw in the towel"`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Idle Background Service (`--service`)** | **`0 MiB`** (~11 MB RSS) | — | — | — | Models unloaded until VLC requests a stream |
| **Tier A:** `NLLB-200-600M` (INT8 CPU) | `0 MiB` (~600 MB CPU) | — | — | **`~350–550 ms`** | Literal (*"Almanya'da yapılmış."* / *"havluyu atmış"*) |
| **Tier B:** `TranslateGemma-4B` (`Q4_K_M`, `wgpu` Metal) | **`2,419 MiB`** (`2368` weights + `51` KV) | **`~625 ms`** (`78` prompt toks reused) | **`18.5–20.3 tok/s`** | **`~1.1–1.7 s`** | Idiomatic (**"Almanya'da üretilmiştir."** / **"sonunda pes etti"**) |

---

## Build from Source & Package Installers

### 1. Build & One-Command Local Install

Requires Rust (`1.85+`). All AI models (and `ffmpeg` if missing) auto-download and cache on demand.

```bash
cargo build --release
./target/release/vlc-live-subs --install
```

### 2. Build Publishable OS Installers

- **macOS `.dmg` (`Install VLC Live Subtitles.app` + Uninstaller):**
  ```bash
  ./packaging/macos/build-dmg.sh
  # Outputs: dist/vlc-live-subs-macos-arm64.dmg
  ```
- **Linux `.deb` (`dpkg` / `apt` package):**
  ```bash
  ./packaging/linux/build-deb.sh
  # Outputs: dist/vlc-live-subs_1.0.0_amd64.deb
  ```
- **Windows `.exe` Setup Wizard (Inno Setup 6):**
  ```powershell
  cargo build --release
  iscc packaging\windows\vlc-live-subs.iss
  # Outputs: dist\vlc-live-subs-windows-x86_64-setup.exe
  ```
- **GitHub Releases CI (`.github/workflows/release.yml`):** Pushing any `v*` tag (e.g. `git tag v1.0.0 && git push origin v1.0.0`) automatically builds and publishes macOS (`arm64` & `x86_64` `.dmg`), Windows (`x86_64` `.exe` + `.zip`), and Linux (`x86_64` & `arm64` `.deb` + `.tar.gz`) release installers, plus a `SHA256SUMS` file covering every asset.

### 3. Manual CLI & Benchmark Usage (Optional)

```bash
# Run foreground server directly (without installing the login service):
./target/release/vlc-live-subs --translator llm --llm-model translategemma-4b --model small --langs orig,tr --delay-ms 7000

# Run the built-in NLLB vs LLM quality & speed benchmark:
./target/release/vlc-live-subs --benchmark --llm-model translategemma-4b
```

Direct VLC Network URL (`Cmd+N` / `Ctrl+N`):
```text
http://127.0.0.1:8787/stream.mp4?url=https%3A%2F%2Fdwamdstream102.akamaized.net%2Fhls%2Flive%2F2015525%2Fdwstream102%2Findex.m3u8&langs=orig,tr&src_lang=en&translator=llm&llm_model=translategemma-4b&delay_ms=7000
```

---

## Project Layout

| File | Purpose |
| :--- | :--- |
| [`src/main.rs`](src/main.rs) | CLI, `--service` on-demand lifecycle & 180s idle auto-unloader, dynamic GPU/CPU ASR switching, HTTP routes |
| [`src/installer.rs`](src/installer.rs) | Cross-platform `--install` / `--uninstall` (macOS LaunchAgent, Windows `HKCU\...\Run` + hidden VBS, Linux `systemd --user` + Flatpak/Snap VLC) & auto-`ffmpeg` downloader |
| [`vlc/live_subs.lua`](vlc/live_subs.lua) | Cross-platform VLC Lua extension (`v1.2.3`) with `/health` check & engine selector (`TranslateGemma-4B` / `NLLB-200` / `Gemma-3-1B`) |
| [`src/pipeline.rs`](src/pipeline.rs) | Dual-output `ffmpeg` stream-copy + 16 kHz PCM tee, `<= 2.5 Mbps` HLS resolver, 10 s HLS pacer |
| [`src/fmp4.rs`](src/fmp4.rs) | Pure-Rust fMP4 `moov` rewriter + multi-track `tx3g` subtitle fragment injector |
| [`src/ebml.rs`](src/ebml.rs) | Pure-Rust Matroska/EBML subtitle injector (`/stream.mkv`, `/test.mkv`) |
| [`src/vad.rs`](src/vad.rs) | Streaming Silero VAD with natural-pause & inter-word dip segmentation |
| [`src/sentence.rs`](src/sentence.rs) | Sentence-complete accumulator, dangling-period merger, repeat-loop dedup |
| [`src/transcriber.rs`](src/transcriber.rs) | In-process `whisper-rs` ASR (4 P-core CPU cap in LLM mode) + `--demo` mode |
| [`src/translator.rs`](src/translator.rs) | Tier A NLLB-200 INT8 any-to-any translator (`ct2rs`) with idle unload |
| [`src/gguf.rs`](src/gguf.rs) | Pure-Rust GGUF parser, exact `estimate_fit()`, CPU single-row quantized embedding lookup |
| [`src/wgsl_kernels.rs`](src/wgsl_kernels.rs) | Verified quantized matvec (`Q4_0`..`Q6_K`, `F16`), 64×32 batched prefill, F16 GQA attention, GPU argmax |
| [`src/wgpu_llm.rs`](src/wgpu_llm.rs) | Native 1-pass zero-alloc `wgpu` LLM runtime with F16 KV prefix reuse & 16 MiB sliced uploads |
| [`src/llm_translator.rs`](src/llm_translator.rs) | Context-aware subtitle prompt builder, RAM headroom guard, hot model switching & idle unload |
| [`packaging/`](packaging/) | Native macOS `.dmg`, Windows Inno Setup `.iss`, Linux `.deb`, and `install.sh` / `install.ps1` one-liners |
| [`.github/workflows/release.yml`](.github/workflows/release.yml) | Multi-OS GitHub Actions release pipeline |

## Support

vlc-live-subs is free. If it helps you follow something you couldn't before, you can [support it on Ko-fi](https://ko-fi.com/bristolwrites/goal?g=0).

## License

The code in this repository is released under the [MIT License](LICENSE): free to use, change and share, for any purpose.

The AI models are not part of this repository. The helper downloads them on first use, and each keeps its own license:

| Model | License |
|---|---|
| Whisper (speech recognition) | [MIT](https://github.com/openai/whisper/blob/main/LICENSE) |
| TranslateGemma-4B, Gemma-3-1B | [Gemma Terms of Use](https://ai.google.dev/gemma/terms) |
| NLLB-200 | [CC-BY-NC 4.0](https://github.com/facebookresearch/fairseq/blob/nllb/LICENSE.model.md): non-commercial use only |
