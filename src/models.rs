use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use futures::StreamExt;
use serde::Serialize;
use tokio::io::AsyncWriteExt;

const HF_BASE_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main";
const HF_VAD_URL: &str =
    "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin";
const VAD_FILENAME: &str = "ggml-silero-v6.2.0.bin";
const HF_NLLB_BASE_URL: &str =
    "https://huggingface.co/mijuanlo/nllb-200-distilled-600M-ct2-int8/resolve/main";
const NLLB_DIR_NAME: &str = "nllb-200-distilled-600M-ct2-int8";
const NLLB_FILES: &[&str] = &[
    "config.json",
    "shared_vocabulary.json",
    "tokenizer.json",
    "model.bin",
];

/// Resolve a model alias (`tiny`, `base`, `small`, `large-v3-turbo`) to its quantized GGML filename.
pub fn resolve_model_filename(name: &str) -> Option<&'static str> {
    match name.to_ascii_lowercase().as_str() {
        "tiny" => Some("ggml-tiny-q5_1.bin"),
        "tiny.en" => Some("ggml-tiny.en-q5_1.bin"),
        "base" => Some("ggml-base-q5_1.bin"),
        "base.en" => Some("ggml-base.en-q5_1.bin"),
        "small" => Some("ggml-small-q5_1.bin"),
        "small.en" => Some("ggml-small.en-q5_1.bin"),
        "medium" => Some("ggml-medium-q5_0.bin"),
        "large-v3-turbo" | "turbo" => Some("ggml-large-v3-turbo-q5_0.bin"),
        _ => None,
    }
}

/// Cross-platform cache directory for downloaded Whisper models.
pub fn models_cache_dir() -> Result<PathBuf> {
    let base = dirs::cache_dir()
        .or_else(dirs::data_local_dir)
        .context("could not locate user cache directory")?;
    Ok(base.join("vlc-live-subs").join("models"))
}

/// Ensure a Whisper GGML model exists locally.
/// - If `model_spec` is an existing local file path, returns it directly.
/// - If `model_spec` is a known alias (`tiny`, `base`, `small`, `large-v3-turbo`, etc.),
///   downloads it from Hugging Face into the cache directory on first run.
pub async fn ensure_model_ready(model_spec: &str) -> Result<PathBuf> {
    let as_path = Path::new(model_spec);
    if as_path.exists() && as_path.is_file() {
        return Ok(as_path.to_path_buf());
    }

    let filename = resolve_model_filename(model_spec).with_context(|| {
        format!(
            "unknown model `{model_spec}` (not an existing file and not a built-in alias: \
             tiny, base, small, medium, large-v3-turbo, tiny.en, base.en, small.en)"
        )
    })?;

    let dir = models_cache_dir()?;
    tokio::fs::create_dir_all(&dir)
        .await
        .with_context(|| format!("failed to create model cache dir {}", dir.display()))?;

    let dest = dir.join(filename);
    if dest.exists() {
        let meta = tokio::fs::metadata(&dest).await?;
        if meta.len() > 1_000_000 {
            tracing::info!(path = %dest.display(), "using cached Whisper model");
            return Ok(dest);
        }
    }

    let url = format!("{HF_BASE_URL}/{filename}");
    download_file_with_progress(&url, &dest, model_spec).await?;
    Ok(dest)
}

/// Ensure the Silero VAD GGML model (~885 KB) is downloaded and cached locally.
pub async fn ensure_vad_model_ready(override_path: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = override_path {
        if p.exists() && p.is_file() {
            return Ok(p.to_path_buf());
        }
        bail!("specified VAD model does not exist: {}", p.display());
    }

    let dir = models_cache_dir()?;
    tokio::fs::create_dir_all(&dir)
        .await
        .with_context(|| format!("failed to create model cache dir {}", dir.display()))?;

    let dest = dir.join(VAD_FILENAME);
    if dest.exists() {
        let meta = tokio::fs::metadata(&dest).await?;
        if meta.len() > 100_000 {
            tracing::info!(path = %dest.display(), "using cached Silero VAD model");
            return Ok(dest);
        }
    }

    download_file_with_progress(HF_VAD_URL, &dest, "silero-vad").await?;
    Ok(dest)
}

/// Ensure the INT8 CTranslate2 NLLB-200-distilled-600M model (~600 MB, 200 languages any-to-any)
/// is downloaded and cached locally.
pub async fn ensure_nllb_model_ready(override_dir: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = override_dir {
        if dir.is_dir() && dir.join("model.bin").exists() {
            return Ok(dir.to_path_buf());
        }
        bail!(
            "specified NLLB model directory is missing model.bin: {}",
            dir.display()
        );
    }

    let dir = models_cache_dir()?.join(NLLB_DIR_NAME);
    tokio::fs::create_dir_all(&dir)
        .await
        .with_context(|| format!("failed to create NLLB cache dir {}", dir.display()))?;

    let mut all_present = true;
    for &fname in NLLB_FILES {
        let p = dir.join(fname);
        let min_size = if fname == "model.bin" { 100_000_000 } else { 100 };
        if !p.exists()
            || tokio::fs::metadata(&p)
                .await
                .map(|m| m.len() < min_size)
                .unwrap_or(true)
        {
            all_present = false;
            let url = format!("{HF_NLLB_BASE_URL}/{fname}");
            download_file_with_progress(&url, &p, &format!("nllb-200/{fname}")).await?;
        }
    }

    if all_present {
        tracing::info!(path = %dir.display(), "using cached NLLB-200 translator model");
    }
    Ok(dir)
}

/// Local paths for a quantized GGUF LLM translator + its HuggingFace `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct LlmModelFiles {
    pub gguf_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub label: String,
    /// Approximate peak wired GPU/RAM footprint in MiB (weights + KV cache + runtime).
    #[allow(dead_code)]
    pub estimated_ram_mb: u64,
}

/// Ensure a quantized local LLM (GGUF + `tokenizer.json`) is downloaded and cached locally.
/// Built-in aliases:
/// - `gemma3-1b` (default, safe for 16 GB machines): `bartowski/google_gemma-3-1b-it-GGUF` Q4_K_M (~806 MB)
/// - `gemma3-4b` (requires >16 GB RAM or `--allow-high-memory`): `bartowski/google_gemma-3-4b-it-GGUF` Q4_K_M (~2.5 GB)
/// - `translategemma-4b`: `mradermacher/translategemma-4b-it-GGUF` Q4_K_M (~2.5 GB)
/// - `qwen2.5-3b`: `Qwen/Qwen2.5-3B-Instruct-GGUF` Q4_K_M (~2.0 GB)
/// - `qwen3-4b`: `unsloth/Qwen3-4B-GGUF` Q4_K_M (~2.4 GB)
pub async fn ensure_llm_model_ready(model_spec: &str) -> Result<LlmModelFiles> {
    let norm = model_spec.trim().to_ascii_lowercase();
    let (dir_name, gguf_name, gguf_url, tok_url, label, min_bytes, estimated_ram_mb) = match norm.as_str() {
        "gemma3-1b" | "default" | "" => (
            "gemma-3-1b-it-q4_k_m",
            "google_gemma-3-1b-it-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/resolve/main/google_gemma-3-1b-it-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/gemma-3-4b-it/resolve/main/tokenizer.json",
            "Gemma-3-1B-IT (Q4_K_M)",
            400_000_000u64,
            1500u64,
        ),
        "gemma3-4b" | "gemma3" => (
            "gemma-3-4b-it-q4_k_m",
            "google_gemma-3-4b-it-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/google_gemma-3-4b-it-GGUF/resolve/main/google_gemma-3-4b-it-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/gemma-3-4b-it/resolve/main/tokenizer.json",
            "Gemma-3-4B-IT (Q4_K_M)",
            1_000_000_000u64,
            3800u64,
        ),
        "translategemma-4b" | "translategemma" => (
            "translategemma-4b-it-q4_k_m",
            "translategemma-4b-it.Q4_K_M.gguf",
            "https://huggingface.co/mradermacher/translategemma-4b-it-GGUF/resolve/main/translategemma-4b-it.Q4_K_M.gguf",
            "https://huggingface.co/unsloth/gemma-3-4b-it/resolve/main/tokenizer.json",
            "TranslateGemma-4B-IT (Q4_K_M)",
            1_000_000_000u64,
            3800u64,
        ),
        "qwen2.5-3b" | "qwen2.5" => (
            "qwen2.5-3b-instruct-q4_k_m",
            "qwen2.5-3b-instruct-q4_k_m.gguf",
            "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
            "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/resolve/main/tokenizer.json",
            "Qwen2.5-3B-Instruct (Q4_K_M)",
            1_000_000_000u64,
            3200u64,
        ),
        "qwen3-4b" | "qwen3" => (
            "qwen3-4b-q4_k_m",
            "Qwen3-4B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
            "https://huggingface.co/Qwen/Qwen3-4B/resolve/main/tokenizer.json",
            "Qwen3-4B (Q4_K_M)",
            1_000_000_000u64,
            3800u64,
        ),
        _ => {
            let p = Path::new(model_spec);
            if p.is_file() {
                let parent = p.parent().context("missing parent dir for GGUF file")?;
                let tok = parent.join("tokenizer.json");
                if !tok.exists() {
                    bail!("expected tokenizer.json alongside {}", p.display());
                }
                let file_mb = tokio::fs::metadata(p).await.map(|m| m.len() / 1_048_576).unwrap_or(2048);
                return Ok(LlmModelFiles {
                    gguf_path: p.to_path_buf(),
                    tokenizer_path: tok,
                    label: p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("custom-llm")
                        .to_string(),
                    estimated_ram_mb: file_mb.saturating_mul(3) / 2 + 512,
                });
            }
            bail!(
                "unknown LLM alias `{model_spec}` (use `gemma3-1b`, `gemma3-4b`, `translategemma-4b`, `qwen2.5-3b`, `qwen3-4b`, or a local .gguf path)"
            );
        }
    };

    let dir = models_cache_dir()?.join(dir_name);
    tokio::fs::create_dir_all(&dir)
        .await
        .with_context(|| format!("failed to create LLM cache dir {}", dir.display()))?;

    let gguf_path = dir.join(gguf_name);
    let tokenizer_path = dir.join("tokenizer.json");

    let mut cached = true;
    if !tokenizer_path.exists()
        || tokio::fs::metadata(&tokenizer_path)
            .await
            .map(|m| m.len() < 10_000)
            .unwrap_or(true)
    {
        cached = false;
        download_file_with_progress(tok_url, &tokenizer_path, &format!("{label} tokenizer")).await?;
    }
    if !gguf_path.exists()
        || tokio::fs::metadata(&gguf_path)
            .await
            .map(|m| m.len() < min_bytes)
            .unwrap_or(true)
    {
        cached = false;
        download_file_with_progress(gguf_url, &gguf_path, label).await?;
    }

    if cached {
        tracing::info!(path = %gguf_path.display(), model = label, "using cached local LLM translator");
    }

    Ok(LlmModelFiles {
        gguf_path,
        tokenizer_path,
        label: label.to_string(),
        estimated_ram_mb,
    })
}

/// Real-time model download & GPU/CPU initialization progress snapshot shared across:
/// - Live on-screen VLC subtitles (`[AI Setup] Downloading ... 42%`)
/// - `/health` endpoint & VLC Lua Extension dialog
/// - CLI / GUI installer progress bars (`--install` & `--progress-file`)
#[derive(Debug, Clone, Default)]
pub struct ProgressSnapshot {
    pub active: bool,
    pub stage: String,
    pub label: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub speed_mbps: f64,
    pub error_message: Option<String>,
    pub error_until: Option<Instant>,
}

#[derive(Debug, Default)]
struct CliProgressConfig {
    enabled: bool,
    progress_file: Option<PathBuf>,
    pct_start: u8,
    pct_end: u8,
    step_title: String,
}

struct GlobalProgressState {
    snap: ProgressSnapshot,
    cli: CliProgressConfig,
}

static PROGRESS_HUB: OnceLock<Mutex<GlobalProgressState>> = OnceLock::new();

fn hub() -> &'static Mutex<GlobalProgressState> {
    PROGRESS_HUB.get_or_init(|| {
        Mutex::new(GlobalProgressState {
            snap: ProgressSnapshot::default(),
            cli: CliProgressConfig::default(),
        })
    })
}

/// Configure live CLI progress bar & optional GUI progress file for `--install`.
pub fn configure_installer_progress(
    enabled: bool,
    progress_file: Option<PathBuf>,
    pct_start: u8,
    pct_end: u8,
    step_title: &str,
) {
    if let Ok(mut g) = hub().lock() {
        g.cli.enabled = enabled;
        if progress_file.is_some() {
            g.cli.progress_file = progress_file;
        } else if !enabled {
            g.cli.progress_file = None;
        }
        g.cli.pct_start = pct_start;
        g.cli.pct_end = pct_end.max(pct_start);
        g.cli.step_title = step_title.to_string();
        write_installer_progress_file(&g.cli, pct_start, step_title, "Starting...");
    }
}

/// Emit an explicit installer milestone (`0..=100%`) to the GUI progress file if configured.
pub fn report_installer_milestone(pct: u8, title: &str, detail: &str) {
    if let Ok(mut g) = hub().lock() {
        g.cli.pct_start = pct;
        g.cli.step_title = title.to_string();
        write_installer_progress_file(&g.cli, pct, title, detail);
    }
}

fn write_installer_progress_file(cli: &CliProgressConfig, pct: u8, title: &str, detail: &str) {
    let Some(ref path) = cli.progress_file else {
        return;
    };
    let clean_title = title.replace(['\t', '\n', '\r'], " ");
    let clean_detail = detail.replace(['\t', '\n', '\r'], " ");
    let line = format!("{}\t{}\t{}\n", pct.min(100), clean_title, clean_detail);
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, line.as_bytes()).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    } else {
        let _ = std::fs::write(path, line.as_bytes());
    }
}

/// Set a non-download initialization stage (e.g. `"Loading into GPU memory"`).
pub fn set_model_stage(stage: &str, label: &str) {
    if let Ok(mut g) = hub().lock() {
        g.snap.active = true;
        g.snap.stage = stage.to_string();
        g.snap.label = friendly_model_label(label);
        g.snap.downloaded_bytes = 0;
        g.snap.total_bytes = None;
        g.snap.speed_mbps = 0.0;
        g.snap.error_message = None;
        g.snap.error_until = None;
    }
}

/// Clear active progress once all required AI models for the stream are ready.
pub fn clear_model_progress() {
    if let Ok(mut g) = hub().lock() {
        g.snap.active = false;
        g.snap.stage.clear();
        g.snap.downloaded_bytes = 0;
        g.snap.total_bytes = None;
        g.snap.speed_mbps = 0.0;
    }
}

/// Record a visible error message so VLC displays it on-screen for 15 seconds instead of failing silently.
pub fn set_model_error(msg: &str) {
    if let Ok(mut g) = hub().lock() {
        g.snap.active = false;
        g.snap.error_message = Some(msg.to_string());
        g.snap.error_until = Some(Instant::now() + Duration::from_secs(15));
    }
}

/// Snapshot current setup progress for `/health`.
pub fn current_progress_snapshot() -> (bool, Option<String>) {
    let banner = current_on_screen_banner();
    let active = hub()
        .lock()
        .map(|g| g.snap.active)
        .unwrap_or(false);
    (active, banner)
}

/// Formatted single-line banner suitable for VLC `tx3g`/MKV on-screen subtitles and `/health`.
pub fn current_on_screen_banner() -> Option<String> {
    let g = hub().lock().ok()?;
    if g.snap.active {
        if let Some(total) = g.snap.total_bytes.filter(|&t| t > 0) {
            let pct = (g.snap.downloaded_bytes.saturating_mul(100) / total).min(100);
            let dl_mb = g.snap.downloaded_bytes as f64 / 1_048_576.0;
            let tot_mb = total as f64 / 1_048_576.0;
            if g.snap.speed_mbps >= 0.1 {
                return Some(format!(
                    "[AI Setup] {} {}: {}% ({:.0} / {:.0} MB @ {:.1} MB/s)",
                    g.snap.stage, g.snap.label, pct, dl_mb, tot_mb, g.snap.speed_mbps
                ));
            }
            return Some(format!(
                "[AI Setup] {} {}: {}% ({:.0} / {:.0} MB)",
                g.snap.stage, g.snap.label, pct, dl_mb, tot_mb
            ));
        }
        return Some(format!(
            "[AI Setup] {} {}...",
            g.snap.stage, g.snap.label
        ));
    }
    if let (Some(err), Some(until)) = (&g.snap.error_message, g.snap.error_until) {
        if Instant::now() < until {
            return Some(format!("[AI Setup Error] {err}"));
        }
    }
    None
}

fn friendly_model_label(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    if lower.contains("translategemma") {
        "TranslateGemma-4B".to_string()
    } else if lower.contains("gemma-3-1b") || lower.contains("gemma3-1b") {
        "Gemma-3-1B".to_string()
    } else if lower.contains("gemma-3-4b") || lower.contains("gemma3-4b") {
        "Gemma-3-4B".to_string()
    } else if lower.contains("nllb-200") {
        "NLLB-200 Translator".to_string()
    } else if lower.contains("silero") {
        "Silero Voice Detector".to_string()
    } else if lower == "small" || lower == "base" || lower == "tiny" || lower == "medium" || lower.contains("turbo") {
        format!("Whisper Speech AI ({raw})")
    } else if lower.contains("ffmpeg") {
        "FFmpeg Media Engine".to_string()
    } else {
        raw.to_string()
    }
}

/// Fast (`< 0.1 ms`) check of which AI models are already downloaded in the user's OS cache.
#[derive(Debug, Clone, Serialize, Default)]
pub struct CachedModelsStatus {
    pub vad_cached: bool,
    pub whisper_cached: bool,
    pub nllb_cached: bool,
    pub translategemma_4b_cached: bool,
    pub gemma3_1b_cached: bool,
}

pub fn check_cached_models(whisper_spec: &str) -> CachedModelsStatus {
    let Ok(root) = models_cache_dir() else {
        return CachedModelsStatus::default();
    };
    let file_at_least = |p: PathBuf, min_bytes: u64| -> bool {
        std::fs::metadata(p).map(|m| m.len() >= min_bytes).unwrap_or(false)
    };

    let vad_cached = file_at_least(root.join(VAD_FILENAME), 100_000);
    let whisper_cached = if Path::new(whisper_spec).is_file() {
        true
    } else if let Some(fname) = resolve_model_filename(whisper_spec) {
        file_at_least(root.join(fname), 1_000_000)
    } else {
        false
    };
    let nllb_cached = file_at_least(root.join(NLLB_DIR_NAME).join("model.bin"), 100_000_000);
    let translategemma_4b_cached = file_at_least(
        root.join("translategemma-4b-it-q4_k_m")
            .join("translategemma-4b-it.Q4_K_M.gguf"),
        1_000_000_000,
    );
    let gemma3_1b_cached = file_at_least(
        root.join("gemma-3-1b-it-q4_k_m")
            .join("google_gemma-3-1b-it-Q4_K_M.gguf"),
        400_000_000,
    );

    CachedModelsStatus {
        vad_cached,
        whisper_cached,
        nllb_cached,
        translategemma_4b_cached,
        gemma3_1b_cached,
    }
}

/// Download a file atomically via `.part` temp file while broadcasting real-time `%`, `MB`,
/// and `MB/s` speed to `ModelProgressHub`, CLI progress bar (if enabled), and GUI progress file.
pub async fn download_file_with_progress(url: &str, dest: &Path, label: &str) -> Result<()> {
    let dir = dest.parent().context("missing parent dir")?;
    tokio::fs::create_dir_all(dir).await?;
    let name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.bin");
    let part = dir.join(format!("{name}.part"));
    let friendly = friendly_model_label(label);
    tracing::info!(model = %friendly, url = %url, dest = %dest.display(), "downloading...");

    set_model_stage("Connecting to download", &friendly);

    let client = reqwest::Client::builder()
        .user_agent("vlc-live-subs/1.1")
        .connect_timeout(Duration::from_secs(20))
        .build()?;
    let resp = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("failed to request {url}"))?;

    if !resp.status().is_success() {
        bail!("download failed with HTTP {} from {url}", resp.status());
    }

    let total_bytes = resp.content_length();
    if let Ok(mut g) = hub().lock() {
        g.snap.active = true;
        g.snap.stage = "Downloading".to_string();
        g.snap.label = friendly.clone();
        g.snap.downloaded_bytes = 0;
        g.snap.total_bytes = total_bytes;
        g.snap.speed_mbps = 0.0;
    }

    let mut file = tokio::fs::File::create(&part)
        .await
        .with_context(|| format!("failed to create {}", part.display()))?;

    let mut stream = resp.bytes_stream();
    let mut downloaded: u64 = 0;
    let started_at = Instant::now();
    let mut last_ui_tick = Instant::now()
        .checked_sub(Duration::from_millis(250))
        .unwrap_or_else(Instant::now);
    let mut last_logged_pct: u64 = 0;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("network error while streaming download")?;
        file.write_all(&chunk).await?;
        downloaded += chunk.len() as u64;

        let now = Instant::now();
        let is_complete = total_bytes.map(|t| downloaded >= t).unwrap_or(false);
        if is_complete || now.duration_since(last_ui_tick) >= Duration::from_millis(120) {
            last_ui_tick = now;
            let elapsed_s = started_at.elapsed().as_secs_f64().max(0.05);
            let speed_mbps = (downloaded as f64 / 1_048_576.0) / elapsed_s;

            if let Ok(mut g) = hub().lock() {
                g.snap.active = true;
                g.snap.stage = "Downloading".to_string();
                g.snap.label = friendly.clone();
                g.snap.downloaded_bytes = downloaded;
                g.snap.total_bytes = total_bytes;
                g.snap.speed_mbps = speed_mbps;

                if g.cli.enabled {
                    render_cli_bar(&friendly, downloaded, total_bytes, speed_mbps, false);
                }
                if g.cli.progress_file.is_some() {
                    let (overall_pct, detail) = compute_installer_step_progress(
                        &g.cli,
                        &friendly,
                        downloaded,
                        total_bytes,
                        speed_mbps,
                    );
                    let title = g.cli.step_title.clone();
                    write_installer_progress_file(&g.cli, overall_pct, &title, &detail);
                }
            }

            if let Some(total) = total_bytes {
                let pct = downloaded * 100 / total.max(1);
                if pct >= last_logged_pct + 20 || pct == 100 {
                    last_logged_pct = pct;
                    tracing::info!(
                        model = %friendly,
                        "download progress: {pct}% ({:.1} / {:.1} MB @ {:.1} MB/s)",
                        downloaded as f64 / 1_048_576.0,
                        total as f64 / 1_048_576.0,
                        speed_mbps
                    );
                }
            }
        }
    }

    file.flush().await?;
    drop(file);
    tokio::fs::rename(&part, dest)
        .await
        .with_context(|| format!("failed to finalize downloaded file {}", dest.display()))?;

    let elapsed_s = started_at.elapsed().as_secs_f64().max(0.05);
    let final_speed = (downloaded as f64 / 1_048_576.0) / elapsed_s;
    if let Ok(g) = hub().lock() {
        if g.cli.enabled {
            render_cli_bar(&friendly, downloaded, Some(downloaded.max(1)), final_speed, true);
        }
    }

    tracing::info!(model = %friendly, path = %dest.display(), "download complete");
    Ok(())
}

fn render_cli_bar(
    label: &str,
    downloaded: u64,
    total_bytes: Option<u64>,
    speed_mbps: f64,
    finished: bool,
) {
    let dl_mb = downloaded as f64 / 1_048_576.0;
    if let Some(total) = total_bytes.filter(|&t| t > 0) {
        let pct = ((downloaded as f64 / total as f64) * 100.0).clamp(0.0, 100.0);
        let tot_mb = total as f64 / 1_048_576.0;
        let width = 24usize;
        let filled = ((pct / 100.0) * width as f64).round() as usize;
        let filled = filled.min(width);
        let bar = format!("{}{}", "#".repeat(filled), "-".repeat(width - filled));
        if finished {
            let _ = writeln!(
                std::io::stdout(),
                "\r      [{bar}] 100%  {tot_mb:.1} / {tot_mb:.1} MB  ({speed_mbps:.1} MB/s) - {label} ready!   "
            );
        } else {
            let _ = write!(
                std::io::stdout(),
                "\r      [{bar}] {:>3.0}%  {dl_mb:>5.1} / {tot_mb:.1} MB  ({speed_mbps:.1} MB/s)   ",
                pct
            );
        }
    } else if finished {
        let _ = writeln!(
            std::io::stdout(),
            "\r      Downloaded {dl_mb:.1} MB ({speed_mbps:.1} MB/s) - {label} ready!            "
        );
    } else {
        let _ = write!(
            std::io::stdout(),
            "\r      Downloading {label}: {dl_mb:.1} MB ({speed_mbps:.1} MB/s)...   "
        );
    }
    let _ = std::io::stdout().flush();
}

fn compute_installer_step_progress(
    cli: &CliProgressConfig,
    label: &str,
    downloaded: u64,
    total_bytes: Option<u64>,
    speed_mbps: f64,
) -> (u8, String) {
    let dl_mb = downloaded as f64 / 1_048_576.0;
    if let Some(total) = total_bytes.filter(|&t| t > 0) {
        let frac = (downloaded as f64 / total as f64).clamp(0.0, 1.0);
        let span = (cli.pct_end.saturating_sub(cli.pct_start)) as f64;
        let overall = cli.pct_start.saturating_add((frac * span).round() as u8);
        let tot_mb = total as f64 / 1_048_576.0;
        let sub_pct = (frac * 100.0).round() as u64;
        let detail = format!(
            "{label}: {sub_pct}% ({dl_mb:.1} / {tot_mb:.1} MB @ {speed_mbps:.1} MB/s)"
        );
        (overall.min(99), detail)
    } else {
        (
            cli.pct_start,
            format!("{label}: {dl_mb:.1} MB ({speed_mbps:.1} MB/s)"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_on_screen_download_and_stage_banners_cleanly() {
        if let Ok(mut g) = hub().lock() {
            g.snap.active = true;
            g.snap.stage = "Downloading".to_string();
            g.snap.label = friendly_model_label("TranslateGemma-4B-IT (Q4_K_M)");
            g.snap.downloaded_bytes = 985 * 1_048_576;
            g.snap.total_bytes = Some(2350 * 1_048_576);
            g.snap.speed_mbps = 28.4;
        }
        let banner = current_on_screen_banner().expect("active banner");
        assert!(
            banner.contains("[AI Setup] Downloading TranslateGemma-4B: 41% (985 / 2350 MB @ 28.4 MB/s)"),
            "unexpected banner: {banner}"
        );

        set_model_stage("Loading into GPU memory", "TranslateGemma-4B");
        let stage_banner = current_on_screen_banner().expect("stage banner");
        assert_eq!(
            stage_banner,
            "[AI Setup] Loading into GPU memory TranslateGemma-4B..."
        );

        clear_model_progress();
        assert!(current_on_screen_banner().is_none());
    }

    #[test]
    fn installer_step_progress_interpolates_percentage_range() {
        let cli = CliProgressConfig {
            enabled: true,
            progress_file: None,
            pct_start: 30,
            pct_end: 80,
            step_title: "Downloading Whisper".to_string(),
        };
        let (pct, detail) = compute_installer_step_progress(
            &cli,
            "Whisper Speech AI (small)",
            50 * 1_048_576,
            Some(100 * 1_048_576),
            25.0,
        );
        assert_eq!(pct, 55);
        assert!(detail.contains("50%"));
    }
}
