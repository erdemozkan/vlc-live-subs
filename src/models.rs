use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use futures::StreamExt;
use serde::Serialize;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

// Every download is pinned to an exact Hugging Face commit and checked against its SHA-256 and
// size, so a changed or tampered upstream file is refused instead of loaded.
const HF_BASE_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1";
const VAD_PIN: FilePin = FilePin {
    url: "https://huggingface.co/ggml-org/whisper-vad/resolve/9ffd54a1e1ee413ddf265af9913beaf518d1639b/ggml-silero-v6.2.0.bin",
    sha256: "2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987",
    size: 885_098,
};
const VAD_FILENAME: &str = "ggml-silero-v6.2.0.bin";
const HF_NLLB_BASE_URL: &str =
    "https://huggingface.co/mijuanlo/nllb-200-distilled-600M-ct2-int8/resolve/16bc5ff0482f9f1c0d35bdef950721ce58640789";
const NLLB_DIR_NAME: &str = "nllb-200-distilled-600M-ct2-int8";
/// (file name, SHA-256, size in bytes)
const NLLB_FILES: &[(&str, &str, u64)] = &[
    ("config.json", "bf8ade7c3f1683e5f13001bab18b04a1ccd1a6801208efd227ed13b2ff6f15e7", 1_065),
    ("shared_vocabulary.json", "af53bfd0e6f726209e7325e45b87ab3b14e5856f7d42d7b9be91de3287c45267", 5_921_176),
    ("tokenizer.json", "e316b82de11d0f951f370943b3c438311629547285129b0b81dadabd01bca665", 17_331_176),
    ("model.bin", "398726640cc2a02cc6a35277fa3cf2159ce8a1a66b48aa1b6c8837a47e3dd00c", 622_596_105),
];

/// A downloadable file pinned to an exact URL, SHA-256 and size.
#[derive(Debug, Clone, Copy)]
pub struct FilePin {
    pub url: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

/// What a finished download must match.
#[derive(Debug, Clone, Copy)]
pub struct Expected<'a> {
    pub sha256: &'a str,
    pub size: u64,
}

impl FilePin {
    pub fn expected(&self) -> Expected<'static> {
        Expected { sha256: self.sha256, size: self.size }
    }
}

/// SHA-256 and size of each built-in Whisper model at the pinned commit.
fn whisper_pin(filename: &str) -> Option<(&'static str, u64)> {
    Some(match filename {
        "ggml-tiny-q5_1.bin" => ("818710568da3ca15689e31a743197b520007872ff9576237bda97bd1b469c3d7", 32_152_673),
        "ggml-tiny.en-q5_1.bin" => ("c77c5766f1cef09b6b7d47f21b546cbddd4157886b3b5d6d4f709e91e66c7c2b", 32_166_155),
        "ggml-base-q5_1.bin" => ("422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898", 59_707_625),
        "ggml-base.en-q5_1.bin" => ("4baf70dd0d7c4247ba2b81fafd9c01005ac77c2f9ef064e00dcf195d0e2fdd2f", 59_721_011),
        "ggml-small-q5_1.bin" => ("ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb", 190_085_487),
        "ggml-small.en-q5_1.bin" => ("bfdff4894dcb76bbf647d56263ea2a96645423f1669176f4844a1bf8e478ad30", 190_098_681),
        "ggml-medium-q5_0.bin" => ("19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f", 539_212_467),
        "ggml-large-v3-turbo-q5_0.bin" => ("394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2", 574_041_195),
        _ => return None,
    })
}

/// True when `path` is a file of exactly `size` bytes (a finished, pinned download).
async fn has_exact_size(path: &Path, size: u64) -> bool {
    tokio::fs::metadata(path).await.map(|m| m.is_file() && m.len() == size).unwrap_or(false)
}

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
    let (sha256, size) = whisper_pin(filename).context("no pinned checksum for this Whisper model")?;
    if has_exact_size(&dest, size).await {
        tracing::info!(path = %dest.display(), "using cached Whisper model");
        return Ok(dest);
    }

    let url = format!("{HF_BASE_URL}/{filename}");
    download_file_with_progress(&url, &dest, model_spec, Some(Expected { sha256, size })).await?;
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
    if has_exact_size(&dest, VAD_PIN.size).await {
        tracing::info!(path = %dest.display(), "using cached Silero VAD model");
        return Ok(dest);
    }

    download_file_with_progress(VAD_PIN.url, &dest, "silero-vad", Some(VAD_PIN.expected())).await?;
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
    for &(fname, sha256, size) in NLLB_FILES {
        let p = dir.join(fname);
        if !has_exact_size(&p, size).await {
            all_present = false;
            let url = format!("{HF_NLLB_BASE_URL}/{fname}");
            download_file_with_progress(&url, &p, &format!("nllb-200/{fname}"), Some(Expected { sha256, size }))
                .await?;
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
struct LlmSpec {
    dir_name: &'static str,
    gguf_name: &'static str,
    gguf: FilePin,
    tokenizer: FilePin,
    label: &'static str,
    estimated_ram_mb: u64,
}

const GEMMA3_TOKENIZER: FilePin = FilePin {
    url: "https://huggingface.co/unsloth/gemma-3-4b-it/resolve/bf46152c47f5dd20b896357cb51abc4c03b8ee8c/tokenizer.json",
    sha256: "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795",
    size: 33_384_568,
};

/// The built-in LLM aliases, each pinned to an exact commit, SHA-256 and size.
fn llm_spec(alias: &str) -> Option<LlmSpec> {
    Some(match alias {
        "gemma3-1b" | "default" | "" => LlmSpec {
            dir_name: "gemma-3-1b-it-q4_k_m",
            gguf_name: "google_gemma-3-1b-it-Q4_K_M.gguf",
            gguf: FilePin {
                url: "https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/resolve/116f76234503685a98f572982177b11d44ec8ff1/google_gemma-3-1b-it-Q4_K_M.gguf",
                sha256: "12bf0fff8815d5f73a3c9b586bd8fee8e7b248c935de70dec367679873d0f29d",
                size: 806_058_496,
            },
            tokenizer: GEMMA3_TOKENIZER,
            label: "Gemma-3-1B-IT (Q4_K_M)",
            estimated_ram_mb: 1500,
        },
        "gemma3-4b" | "gemma3" => LlmSpec {
            dir_name: "gemma-3-4b-it-q4_k_m",
            gguf_name: "google_gemma-3-4b-it-Q4_K_M.gguf",
            gguf: FilePin {
                url: "https://huggingface.co/bartowski/google_gemma-3-4b-it-GGUF/resolve/71506238f970075ca85125cd749c28b1b0eee84e/google_gemma-3-4b-it-Q4_K_M.gguf",
                sha256: "4996030242583a40aa151ff93f49ed787ac8c25e4120c3ae4588b2e2a7d1ae94",
                size: 2_489_758_112,
            },
            tokenizer: GEMMA3_TOKENIZER,
            label: "Gemma-3-4B-IT (Q4_K_M)",
            estimated_ram_mb: 3800,
        },
        "translategemma-4b" | "translategemma" => LlmSpec {
            dir_name: "translategemma-4b-it-q4_k_m",
            gguf_name: "translategemma-4b-it.Q4_K_M.gguf",
            gguf: FilePin {
                url: "https://huggingface.co/mradermacher/translategemma-4b-it-GGUF/resolve/d37868f759d2f817a43d28dd80cf9f982ffa62fd/translategemma-4b-it.Q4_K_M.gguf",
                sha256: "81200d03e843d2ec1ece6eeafe7d13cb6e5211e1fcd336ade55790b683a08330",
                size: 2_489_909_760,
            },
            tokenizer: GEMMA3_TOKENIZER,
            label: "TranslateGemma-4B-IT (Q4_K_M)",
            estimated_ram_mb: 3800,
        },
        "qwen2.5-3b" | "qwen2.5" => LlmSpec {
            dir_name: "qwen2.5-3b-instruct-q4_k_m",
            gguf_name: "qwen2.5-3b-instruct-q4_k_m.gguf",
            gguf: FilePin {
                url: "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/7dabda4d13d513e3e842b20f0d435c732f172cbe/qwen2.5-3b-instruct-q4_k_m.gguf",
                sha256: "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d",
                size: 2_104_932_768,
            },
            tokenizer: FilePin {
                url: "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/resolve/aa8e72537993ba99e69dfaafa59ed015b17504d1/tokenizer.json",
                sha256: "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
                size: 7_031_645,
            },
            label: "Qwen2.5-3B-Instruct (Q4_K_M)",
            estimated_ram_mb: 3200,
        },
        "qwen3-4b" | "qwen3" => LlmSpec {
            dir_name: "qwen3-4b-q4_k_m",
            gguf_name: "Qwen3-4B-Q4_K_M.gguf",
            gguf: FilePin {
                url: "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/22c9fc8a8c7700b76a1789366280a6a5a1ad1120/Qwen3-4B-Q4_K_M.gguf",
                sha256: "f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a",
                size: 2_497_281_312,
            },
            tokenizer: FilePin {
                url: "https://huggingface.co/Qwen/Qwen3-4B/resolve/1cfa9a7208912126459214e8b04321603b3df60c/tokenizer.json",
                sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
                size: 11_422_654,
            },
            label: "Qwen3-4B (Q4_K_M)",
            estimated_ram_mb: 3800,
        },
        _ => return None,
    })
}

/// True for a built-in LLM alias. Requests over HTTP may only name these, never a file path.
pub fn is_llm_alias(name: &str) -> bool {
    llm_spec(&name.trim().to_ascii_lowercase()).is_some()
}

pub async fn ensure_llm_model_ready(model_spec: &str) -> Result<LlmModelFiles> {
    let norm = model_spec.trim().to_ascii_lowercase();
    let Some(spec) = llm_spec(&norm) else {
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
    };

    let dir = models_cache_dir()?.join(spec.dir_name);
    tokio::fs::create_dir_all(&dir)
        .await
        .with_context(|| format!("failed to create LLM cache dir {}", dir.display()))?;

    let gguf_path = dir.join(spec.gguf_name);
    let tokenizer_path = dir.join("tokenizer.json");

    let mut cached = true;
    if !has_exact_size(&tokenizer_path, spec.tokenizer.size).await {
        cached = false;
        download_file_with_progress(
            spec.tokenizer.url,
            &tokenizer_path,
            &format!("{} tokenizer", spec.label),
            Some(spec.tokenizer.expected()),
        )
        .await?;
    }
    if !has_exact_size(&gguf_path, spec.gguf.size).await {
        cached = false;
        download_file_with_progress(spec.gguf.url, &gguf_path, spec.label, Some(spec.gguf.expected())).await?;
    }

    if cached {
        tracing::info!(path = %gguf_path.display(), model = spec.label, "using cached local LLM translator");
    }

    Ok(LlmModelFiles {
        gguf_path,
        tokenizer_path,
        label: spec.label.to_string(),
        estimated_ram_mb: spec.estimated_ram_mb,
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

/// Put this in front of a `set_model_error` message that only informs: subtitles still work.
pub const NOT_AN_ERROR: &str = "note:";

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
            return Some(match err.strip_prefix(NOT_AN_ERROR) {
                Some(note) => format!("[Live AI] {note}"),
                None => format!("[AI Setup Error] {err}"),
            });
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

/// Download a file through a `.part` file while broadcasting real-time `%`, `MB` and `MB/s` to
/// `ModelProgressHub`, the CLI progress bar (if enabled) and the GUI progress file.
///
/// - A lock file stops two processes (an installer pre-fetch and the service) writing one file.
/// - An interrupted download resumes from the `.part` file with an HTTP `Range` request.
/// - Reads time out, so a dropped connection fails instead of hanging every later stream.
/// - Free disk space is checked first, and with `expected` set the result must match its
///   SHA-256 and size or it is deleted and refused.
pub async fn download_file_with_progress(
    url: &str,
    dest: &Path,
    label: &str,
    expected: Option<Expected<'_>>,
) -> Result<()> {
    let dir = dest.parent().context("missing parent dir")?;
    tokio::fs::create_dir_all(dir).await?;
    let name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.bin");
    let part = dir.join(format!("{name}.part"));
    let friendly = friendly_model_label(label);

    // One writer per file across processes. The lock is released when `_lock` is dropped.
    let _lock = acquire_download_lock(&dir.join(format!("{name}.lock")), &friendly).await?;
    if let Some(exp) = expected {
        if has_exact_size(dest, exp.size).await {
            return Ok(()); // another process finished it while we waited
        }
    }

    tracing::info!(model = %friendly, url = %url, dest = %dest.display(), "downloading...");
    set_model_stage("Connecting to download", &friendly);

    let client = reqwest::Client::builder()
        .user_agent(concat!("vlc-live-subs/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(DOWNLOAD_READ_TIMEOUT)
        .https_only(true)
        .build()?;

    // Resume what an earlier attempt left behind, after hashing it again.
    let mut have = tokio::fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);
    if let Some(exp) = expected {
        if have > exp.size {
            let _ = tokio::fs::remove_file(&part).await;
            have = 0;
        }
    }
    let mut hasher = Sha256::new();
    if have > 0 {
        hash_existing_prefix(&part, have, &mut hasher).await?;
    }

    let mut req = client.get(url);
    if have > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to request {url}"))?;

    let resumed = have > 0 && resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
    if have > 0 && resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        // The part is already whole (or bad): verify it below, or start again on the next try.
        let _ = tokio::fs::remove_file(&part).await;
        bail!("download of {friendly} could not resume; it will start again on the next try");
    }
    if !resp.status().is_success() {
        bail!("download failed with HTTP {} from {url}", resp.status());
    }
    if !resumed && have > 0 {
        // The server ignored the range: start from zero.
        have = 0;
        hasher = Sha256::new();
    }

    let total_bytes = match expected {
        Some(exp) => Some(exp.size),
        None => resp.content_length().map(|n| n + have),
    };
    if let Some(total) = total_bytes {
        let needed = total.saturating_sub(have).saturating_add(64 * 1_048_576);
        if let Ok(free) = fs4::available_space(dir) {
            if free < needed {
                bail!(
                    "not enough disk space for {friendly}: {:.0} MB needed, {:.0} MB free in {}",
                    needed as f64 / 1_048_576.0,
                    free as f64 / 1_048_576.0,
                    dir.display()
                );
            }
        }
    }

    if let Ok(mut g) = hub().lock() {
        g.snap.active = true;
        g.snap.stage = "Downloading".to_string();
        g.snap.label = friendly.clone();
        g.snap.downloaded_bytes = have;
        g.snap.total_bytes = total_bytes;
        g.snap.speed_mbps = 0.0;
    }

    let mut file = if resumed {
        tokio::fs::OpenOptions::new().append(true).open(&part).await
    } else {
        tokio::fs::File::create(&part).await
    }
    .with_context(|| format!("failed to open {}", part.display()))?;

    let mut stream = resp.bytes_stream();
    let mut downloaded: u64 = have;
    let started_at = Instant::now();
    let mut last_ui_tick = Instant::now()
        .checked_sub(Duration::from_millis(250))
        .unwrap_or_else(Instant::now);
    let mut last_logged_pct: u64 = 0;

    loop {
        let next = tokio::time::timeout(DOWNLOAD_READ_TIMEOUT, stream.next())
            .await
            .map_err(|_| anyhow::anyhow!("download of {friendly} stalled; it will resume on the next try"))?;
        let Some(chunk) = next else { break };
        let chunk = chunk.context("network error while streaming download")?;
        if let Some(exp) = expected {
            if downloaded + chunk.len() as u64 > exp.size {
                drop(file);
                let _ = tokio::fs::remove_file(&part).await;
                bail!("download of {friendly} is larger than expected; refused");
            }
        }
        file.write_all(&chunk).await?;
        hasher.update(&chunk);
        downloaded += chunk.len() as u64;

        let now = Instant::now();
        let is_complete = total_bytes.map(|t| downloaded >= t).unwrap_or(false);
        if is_complete || now.duration_since(last_ui_tick) >= Duration::from_millis(120) {
            last_ui_tick = now;
            let elapsed_s = started_at.elapsed().as_secs_f64().max(0.05);
            let speed_mbps = ((downloaded - have) as f64 / 1_048_576.0) / elapsed_s;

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
    file.sync_all().await.ok();
    drop(file);

    if let Some(exp) = expected {
        let got = hex_lower(&hasher.finalize());
        if downloaded != exp.size || !got.eq_ignore_ascii_case(exp.sha256) {
            let _ = tokio::fs::remove_file(&part).await;
            bail!(
                "download of {friendly} failed its integrity check (size {downloaded}, expected {}); it was deleted",
                exp.size
            );
        }
    } else if let Some(total) = total_bytes {
        if downloaded != total {
            bail!("download of {friendly} ended early ({downloaded} of {total} bytes); it will resume on the next try");
        }
    }

    tokio::fs::rename(&part, dest)
        .await
        .with_context(|| format!("failed to finalize downloaded file {}", dest.display()))?;

    let elapsed_s = started_at.elapsed().as_secs_f64().max(0.05);
    let final_speed = ((downloaded - have) as f64 / 1_048_576.0) / elapsed_s;
    if let Ok(g) = hub().lock() {
        if g.cli.enabled {
            render_cli_bar(&friendly, downloaded, Some(downloaded.max(1)), final_speed, true);
        }
    }

    tracing::info!(model = %friendly, path = %dest.display(), "download complete and verified");
    Ok(())
}

/// A network read that brings nothing for this long fails the download (it resumes next time).
const DOWNLOAD_READ_TIMEOUT: Duration = Duration::from_secs(45);

/// Wait (showing it on screen) until no other process is downloading the same file.
async fn acquire_download_lock(path: &Path, friendly: &str) -> Result<std::fs::File> {
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .with_context(|| format!("failed to open download lock {}", path.display()))?;
    let mut waited = false;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(std::fs::TryLockError::WouldBlock) => {
                if !waited {
                    waited = true;
                    tracing::info!(model = %friendly, "another process is downloading this file; waiting");
                    set_model_stage("Waiting for another download of", friendly);
                }
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
            Err(std::fs::TryLockError::Error(e)) => {
                return Err(e).with_context(|| format!("failed to lock {}", path.display()));
            }
        }
    }
}

/// Feed the first `len` bytes of an unfinished `.part` file into `hasher`.
async fn hash_existing_prefix(part: &Path, len: u64, hasher: &mut Sha256) -> Result<()> {
    use tokio::io::AsyncReadExt;
    let mut f = tokio::fs::File::open(part).await?;
    let mut buf = vec![0u8; 1 << 20];
    let mut left = len;
    while left > 0 {
        let want = buf.len().min(left as usize);
        let n = f.read(&mut buf[..want]).await?;
        if n == 0 {
            bail!("partial download {} shrank while resuming", part.display());
        }
        hasher.update(&buf[..n]);
        left -= n as u64;
    }
    Ok(())
}

fn hex_lower(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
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
