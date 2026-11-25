use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use futures::StreamExt;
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
    download_file(&url, &dest, model_spec).await?;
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

    download_file(HF_VAD_URL, &dest, "silero-vad").await?;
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
            download_file(&url, &p, &format!("nllb-200/{fname}")).await?;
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
        download_file(tok_url, &tokenizer_path, &format!("{dir_name}/tokenizer.json")).await?;
    }
    if !gguf_path.exists()
        || tokio::fs::metadata(&gguf_path)
            .await
            .map(|m| m.len() < min_bytes)
            .unwrap_or(true)
    {
        cached = false;
        download_file(gguf_url, &gguf_path, label).await?;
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

async fn download_file(url: &str, dest: &Path, label: &str) -> Result<()> {
    let dir = dest.parent().context("missing parent dir")?;
    let name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.bin");
    let part = dir.join(format!("{name}.part"));
    tracing::info!(model = label, url = %url, dest = %dest.display(), "downloading model...");

    let client = reqwest::Client::builder()
        .user_agent("vlc-live-subs/0.1")
        .build()?;
    let resp = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("failed to request {url}"))?;

    if !resp.status().is_success() {
        bail!("model download failed with HTTP {} from {url}", resp.status());
    }

    let total_bytes = resp.content_length();
    let mut file = tokio::fs::File::create(&part)
        .await
        .with_context(|| format!("failed to create {}", part.display()))?;

    let mut stream = resp.bytes_stream();
    let mut downloaded: u64 = 0;
    let mut last_logged_pct: u64 = 0;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("error while streaming model download")?;
        file.write_all(&chunk).await?;
        downloaded += chunk.len() as u64;

        if let Some(total) = total_bytes {
            let pct = downloaded * 100 / total.max(1);
            if pct >= last_logged_pct + 20 || pct == 100 {
                last_logged_pct = pct;
                tracing::info!(
                    model = label,
                    "download progress: {pct}% ({:.1} / {:.1} MB)",
                    downloaded as f64 / 1_048_576.0,
                    total as f64 / 1_048_576.0
                );
            }
        }
    }

    file.flush().await?;
    drop(file);
    tokio::fs::rename(&part, dest)
        .await
        .with_context(|| format!("failed to finalize model file {}", dest.display()))?;

    tracing::info!(model = label, path = %dest.display(), "model ready");
    Ok(())
}
