use std::fs::File;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::models::{quantized_gemma3, quantized_qwen2, quantized_qwen3};
use tokenizers::Tokenizer;
use tokio::sync::OnceCell;

use crate::languages::{display_name, find_language};
use crate::models::{LlmModelFiles, ensure_llm_model_ready};
use crate::translator::{BoxFuture, SubtitleTranslator};

#[derive(Clone, Copy, PartialEq, Eq)]
enum PromptStyle {
    Gemma3,
    Qwen2,
    Qwen3,
}

enum LlmEngine {
    Gemma3(quantized_gemma3::ModelWeights),
    Qwen2(quantized_qwen2::ModelWeights),
    Qwen3(quantized_qwen3::ModelWeights),
}

impl LlmEngine {
    fn forward(&mut self, input: &Tensor, offset: usize) -> candle_core::Result<Tensor> {
        match self {
            LlmEngine::Gemma3(m) => m.forward(input, offset),
            LlmEngine::Qwen2(m) => m.forward(input, offset),
            LlmEngine::Qwen3(m) => m.forward(input, offset),
        }
    }

    fn clear_kv_cache(&mut self) {
        match self {
            // `quantized_gemma3::ModelWeights` resets its KV cache automatically at `offset == 0`.
            LlmEngine::Gemma3(_) => {}
            LlmEngine::Qwen2(m) => m.clear_kv_cache(),
            LlmEngine::Qwen3(m) => m.clear_kv_cache(),
        }
    }

    fn prompt_style(&self) -> PromptStyle {
        match self {
            LlmEngine::Gemma3(_) => PromptStyle::Gemma3,
            LlmEngine::Qwen2(_) => PromptStyle::Qwen2,
            LlmEngine::Qwen3(_) => PromptStyle::Qwen3,
        }
    }
}

struct LoadedLlm {
    engine: LlmEngine,
    device: Device,
    tokenizer: Tokenizer,
    stop_tokens: Vec<u32>,
    label: String,
}

/// In-process, context-aware local LLM subtitle translator powered by `candle` (Metal GPU on
/// Apple Silicon, optional CUDA, or CPU SIMD fallback) — zero external runtime required.
pub struct CandleLlmTranslator {
    inner: Arc<Mutex<LoadedLlm>>,
    label: String,
}

impl CandleLlmTranslator {
    pub fn load(files: &LlmModelFiles) -> Result<Self> {
        let t0 = Instant::now();
        let device = select_best_device();

        let tokenizer = Tokenizer::from_file(&files.tokenizer_path).map_err(|e| {
            anyhow::anyhow!(
                "failed to load LLM tokenizer from {}: {e}",
                files.tokenizer_path.display()
            )
        })?;

        let mut file = File::open(&files.gguf_path).with_context(|| {
            format!("failed to open GGUF model {}", files.gguf_path.display())
        })?;
        let content = gguf_file::Content::read(&mut file).with_context(|| {
            format!("failed to parse GGUF header {}", files.gguf_path.display())
        })?;

        let arch = content
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| "qwen2".to_string());

        let engine = match arch.as_str() {
            "gemma3" | "gemma2" | "gemma" => {
                let weights =
                    quantized_gemma3::ModelWeights::from_gguf(content, &mut file, &device)
                        .context("failed to load Gemma-3 GGUF weights")?;
                LlmEngine::Gemma3(weights)
            }
            "qwen2" => {
                let weights =
                    quantized_qwen2::ModelWeights::from_gguf(content, &mut file, &device)
                        .context("failed to load Qwen2 GGUF weights")?;
                LlmEngine::Qwen2(weights)
            }
            "qwen3" => {
                let weights =
                    quantized_qwen3::ModelWeights::from_gguf(content, &mut file, &device)
                        .context("failed to load Qwen3 GGUF weights")?;
                LlmEngine::Qwen3(weights)
            }
            other => bail!(
                "unsupported GGUF LLM architecture `{other}` (expected gemma3, qwen2, or qwen3)"
            ),
        };

        let mut stop_tokens = Vec::new();
        for tok in ["<end_of_turn>", "<eos>", "<|im_end|>", "<|endoftext|>", "<|eot_id|>"] {
            if let Some(id) = tokenizer.token_to_id(tok) {
                if !stop_tokens.contains(&id) {
                    stop_tokens.push(id);
                }
            }
        }
        if stop_tokens.is_empty() {
            stop_tokens.push(151_645);
            stop_tokens.push(151_643);
        }

        tracing::info!(
            model = %files.label,
            arch = %arch,
            device = ?device,
            load_ms = t0.elapsed().as_millis(),
            "loaded in-process context-aware LLM translator"
        );

        let label = files.label.clone();
        Ok(Self {
            inner: Arc::new(Mutex::new(LoadedLlm {
                engine,
                device,
                tokenizer,
                stop_tokens,
                label: label.clone(),
            })),
            label,
        })
    }

    pub fn model_label(&self) -> &str {
        &self.label
    }

    /// Translate `text` from `src_lang` into every requested target language in ONE context-aware
    /// Metal GPU forward pass, using up to the last 2 source sentences for idiomatic accuracy.
    pub async fn translate_many_with_context(
        &self,
        text: &str,
        src_lang: &str,
        targets: &[Option<String>],
        context: &[String],
    ) -> Result<Vec<String>> {
        let trimmed = text.trim();
        if trimmed.is_empty() || targets.is_empty() {
            return Ok(vec![String::new(); targets.len()]);
        }

        let src_norm = normalize_code(src_lang);
        let src_name = display_name(src_lang);

        // Deduplicate unique target languages that actually differ from source language.
        // Each unique entry is `(CODE_UPPER, DisplayName)`.
        let mut unique_targets: Vec<(String, String)> = Vec::new();
        let mut slot_to_unique: Vec<Option<usize>> = Vec::with_capacity(targets.len());

        for tgt_opt in targets {
            match tgt_opt {
                None => slot_to_unique.push(None),
                Some(tgt) => {
                    let tgt_norm = normalize_code(tgt);
                    if tgt_norm == src_norm {
                        slot_to_unique.push(None);
                    } else {
                        let code_upper = tgt_norm.to_ascii_uppercase();
                        let idx = if let Some(pos) =
                            unique_targets.iter().position(|(c, _)| c == &code_upper)
                        {
                            pos
                        } else {
                            unique_targets.push((code_upper, display_name(tgt)));
                            unique_targets.len() - 1
                        };
                        slot_to_unique.push(Some(idx));
                    }
                }
            }
        }

        if unique_targets.is_empty() {
            return Ok(vec![trimmed.to_string(); targets.len()]);
        }

        let inner = Arc::clone(&self.inner);
        let input = trimmed.to_string();
        let orig_fallback = trimmed.to_string();
        let ctx_lines: Vec<String> = context
            .iter()
            .rev()
            .take(2)
            .rev()
            .cloned()
            .collect();

        let translated_unique = tokio::task::spawn_blocking(move || -> Result<Vec<String>> {
            let t0 = Instant::now();
            let mut guard = inner
                .lock()
                .map_err(|_| anyhow::anyhow!("LLM translator mutex poisoned"))?;

            let prompt = build_chat_prompt(
                &input,
                &src_name,
                &unique_targets,
                &ctx_lines,
                guard.engine.prompt_style(),
            );

            let encoding = guard
                .tokenizer
                .encode(prompt.as_str(), true)
                .map_err(|e| anyhow::anyhow!("LLM tokenizer encode failed: {e}"))?;
            let prompt_tokens: Vec<u32> = encoding.get_ids().to_vec();
            if prompt_tokens.is_empty() {
                bail!("LLM tokenizer produced empty prompt");
            }

            guard.engine.clear_kv_cache();

            let device = guard.device.clone();
            let prompt_tensor = Tensor::new(prompt_tokens.as_slice(), &device)?.unsqueeze(0)?;
            let logits = guard.engine.forward(&prompt_tensor, 0)?;
            let mut next_token = argmax_token(&logits)?;

            let max_new_tokens = (unique_targets.len() * 48).clamp(48, 168);
            let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens);
            let mut pos = prompt_tokens.len();

            for _ in 0..max_new_tokens {
                if guard.stop_tokens.contains(&next_token) {
                    break;
                }
                generated.push(next_token);

                let step_input = Tensor::new(&[next_token], &device)?.unsqueeze(0)?;
                let step_logits = guard.engine.forward(&step_input, pos)?;
                pos += 1;
                next_token = argmax_token(&step_logits)?;
            }

            let raw_output = guard
                .tokenizer
                .decode(&generated, true)
                .map_err(|e| anyhow::anyhow!("LLM tokenizer decode failed: {e}"))?;
            let elapsed_ms = t0.elapsed().as_millis();
            let tok_count = generated.len();
            let tok_per_sec = if elapsed_ms > 0 {
                (tok_count as f64) * 1000.0 / (elapsed_ms as f64)
            } else {
                0.0
            };

            let parsed = if unique_targets.len() == 1 {
                vec![clean_single_line(&raw_output)]
            } else {
                parse_multilang_output(&raw_output, &unique_targets)
            };

            tracing::debug!(
                model = %guard.label,
                src = %src_name,
                targets = ?unique_targets.iter().map(|(c, _)| c.as_str()).collect::<Vec<_>>(),
                tokens = tok_count,
                tok_s = format!("{tok_per_sec:.1}"),
                llm_ms = elapsed_ms,
                "translated subtitle via local LLM"
            );

            Ok(parsed)
        })
        .await
        .context("LLM translation task panicked")??;

        let mut out = Vec::with_capacity(targets.len());
        for slot in slot_to_unique {
            match slot.and_then(|idx| translated_unique.get(idx)) {
                Some(s) if !s.is_empty() => out.push(s.clone()),
                _ => out.push(orig_fallback.clone()),
            }
        }
        Ok(out)
    }
}

impl SubtitleTranslator for CandleLlmTranslator {
    fn backend_name(&self) -> &'static str {
        "llm"
    }

    fn translate_with_context<'a>(
        &'a self,
        text: &'a str,
        src_lang: &'a str,
        targets: &'a [Option<String>],
        context: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<String>>> {
        Box::pin(async move {
            self.translate_many_with_context(text, src_lang, targets, context)
                .await
        })
    }
}

/// Lazy loader that downloads & initializes `CandleLlmTranslator` once on demand,
/// enforcing a memory safety check before allocating wired GPU/RAM buffers.
pub struct LazyLlmTranslator {
    model_spec: String,
    allow_high_memory: bool,
    cell: OnceCell<Arc<CandleLlmTranslator>>,
}

impl LazyLlmTranslator {
    pub fn new(model_spec: String, allow_high_memory: bool) -> Self {
        Self {
            model_spec,
            allow_high_memory,
            cell: OnceCell::new(),
        }
    }

    pub async fn get_or_load(&self) -> Result<Arc<CandleLlmTranslator>> {
        let translator = self
            .cell
            .get_or_try_init(|| async {
                let files = ensure_llm_model_ready(&self.model_spec).await?;
                check_memory_safety(&files.label, files.estimated_ram_mb, self.allow_high_memory)?;
                let loaded = tokio::task::spawn_blocking(move || CandleLlmTranslator::load(&files))
                    .await
                    .context("LLM loader task panicked")??;
                Ok::<Arc<CandleLlmTranslator>, anyhow::Error>(Arc::new(loaded))
            })
            .await?;
        Ok(Arc::clone(translator))
    }

    pub fn is_loaded(&self) -> bool {
        self.cell.initialized()
    }
}

/// Refuse to allocate a multi-gigabyte wired Metal GPU model on systems with insufficient
/// total or available RAM so we never starve WindowServer / cause a macOS GPU watchdog panic.
fn check_memory_safety(label: &str, estimated_ram_mb: u64, allow_high_memory: bool) -> Result<()> {
    if let Some(total_mb) = detect_total_ram_mb() {
        // On <= 16 GB unified-memory machines, block >2.5 GB LLM allocations unless explicitly forced.
        if !allow_high_memory && total_mb <= 17_408 && estimated_ram_mb > 2500 {
            bail!(
                "refusing to load {label} (~{estimated_ram_mb} MiB wired GPU/RAM) on a {} GiB machine \
                 to prevent macOS GPU memory exhaustion. Use `--translator nllb` (CPU, ~600 MiB) or \
                 `--llm-model gemma3-1b` (~1.5 GiB), or pass `--allow-high-memory` if you have plenty of free RAM.",
                total_mb / 1024
            );
        }
        // Even with `--allow-high-memory`, require total RAM >= 2.5x the model footprint.
        if total_mb < estimated_ram_mb.saturating_mul(2) {
            bail!(
                "refusing to load {label} (~{estimated_ram_mb} MiB) on a {} MiB system",
                total_mb
            );
        }
    }

    if let Some(avail_mb) = detect_available_ram_mb() {
        let required_headroom = estimated_ram_mb.saturating_add(1536);
        if !allow_high_memory && avail_mb < required_headroom {
            bail!(
                "insufficient free RAM headroom for {label}: ~{avail_mb} MiB available, \
                 need at least ~{required_headroom} MiB (model + 1.5 GiB OS safety margin). \
                 Close memory-heavy apps or use `--translator nllb`."
            );
        }
    }

    Ok(())
}

fn detect_total_ram_mb() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        let bytes: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
        return Some(bytes / 1_048_576);
    }
    #[cfg(target_os = "linux")]
    {
        let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb / 1024);
            }
        }
        return None;
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

fn detect_available_ram_mb() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("vm_stat").output().ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        let mut page_size: u64 = 16384;
        let mut free: u64 = 0;
        let mut inactive: u64 = 0;
        let mut purgeable: u64 = 0;
        for line in text.lines() {
            if let Some(idx) = line.find("page size of ") {
                let rest = &line[idx + "page size of ".len()..];
                if let Some(num) = rest.split_whitespace().next() {
                    if let Ok(ps) = num.parse::<u64>() {
                        page_size = ps;
                    }
                }
            } else if let Some(val) = parse_vm_stat_pages(line, "Pages free:") {
                free = val;
            } else if let Some(val) = parse_vm_stat_pages(line, "Pages inactive:") {
                inactive = val;
            } else if let Some(val) = parse_vm_stat_pages(line, "Pages purgeable:") {
                purgeable = val;
            }
        }
        let avail_bytes = (free + inactive + purgeable).saturating_mul(page_size);
        return Some(avail_bytes / 1_048_576);
    }
    #[cfg(target_os = "linux")]
    {
        let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb / 1024);
            }
        }
        return None;
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

#[cfg(target_os = "macos")]
fn parse_vm_stat_pages(line: &str, prefix: &str) -> Option<u64> {
    let rest = line.strip_prefix(prefix)?;
    rest.trim().trim_end_matches('.').parse().ok()
}

fn select_best_device() -> Device {
    #[cfg(target_os = "macos")]
    {
        if let Ok(dev) = Device::new_metal(0) {
            return dev;
        }
    }
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            return dev;
        }
    }
    Device::Cpu
}

fn argmax_token(logits: &Tensor) -> Result<u32> {
    let flat = logits.flatten_all()?;
    let idx = flat.argmax(0)?.to_scalar::<u32>()?;
    Ok(idx)
}

fn normalize_code(input: &str) -> String {
    if let Some(info) = find_language(input) {
        return info.code.to_string();
    }
    input.trim().to_ascii_lowercase()
}

fn build_chat_prompt(
    text: &str,
    src_name: &str,
    targets: &[(String, String)],
    context: &[String],
    style: PromptStyle,
) -> String {
    let mut ctx_block = String::new();
    if !context.is_empty() {
        ctx_block.push_str("Previous lines for context (do NOT translate these):\n");
        for line in context {
            ctx_block.push_str("- ");
            ctx_block.push_str(line.trim());
            ctx_block.push('\n');
        }
        ctx_block.push('\n');
    }

    let (system_prompt, user_prompt) = if targets.len() == 1 {
        let (_, ref tgt_name) = targets[0];
        let sys = format!(
            "You are a professional native {tgt_name} TV subtitle translator. \
             Translate ONLY the current line into natural, idiomatic {tgt_name} subtitles — \
             never translate idioms literally or word-for-word. \
             Use previous context to resolve pronouns, implied subjects, and tone. \
             Output ONLY the {tgt_name} translation with no quotes, labels, or explanations."
        );
        let usr = format!(
            "{ctx_block}Current line ({src_name}):\n{text}\n\nNatural {tgt_name} subtitle:"
        );
        (sys, usr)
    } else {
        let lang_list = targets
            .iter()
            .map(|(code, name)| format!("{code} ({name})"))
            .collect::<Vec<_>>()
            .join(", ");
        let sys = "You are a professional TV subtitle translator. \
             Translate ONLY the current line into natural, idiomatic subtitles for each requested language — \
             never translate idioms literally or word-for-word. \
             Use previous context to resolve pronouns, implied subjects, and tone. \
             Output EXACTLY one line per requested language in the format `CODE: translation`, with no quotes or extra text."
            .to_string();
        let usr = format!(
            "{ctx_block}Current line ({src_name}):\n{text}\n\nLanguages: {lang_list}"
        );
        (sys, usr)
    };

    match style {
        PromptStyle::Gemma3 => format!(
            "<start_of_turn>user\n{system_prompt}\n\n{user_prompt}<end_of_turn>\n<start_of_turn>model\n"
        ),
        PromptStyle::Qwen2 => format!(
            "<|im_start|>system\n{system_prompt}<|im_end|>\n\
             <|im_start|>user\n{user_prompt}<|im_end|>\n\
             <|im_start|>assistant\n"
        ),
        PromptStyle::Qwen3 => format!(
            "<|im_start|>system\n{system_prompt}<|im_end|>\n\
             <|im_start|>user\n{user_prompt}<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n"
        ),
    }
}

fn clean_single_line(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .strip_prefix("</think>")
        .unwrap_or(raw.trim())
        .trim();
    // Take first non-empty line and strip accidental surrounding quotes.
    let first = trimmed
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    strip_wrapping_quotes(first).to_string()
}

fn strip_wrapping_quotes(s: &str) -> &str {
    let s = s.trim();
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"'))
            || (s.starts_with('“') && s.ends_with('”')))
    {
        s[1..s.len() - 1].trim()
    } else {
        s
    }
}

fn parse_multilang_output(raw: &str, targets: &[(String, String)]) -> Vec<String> {
    let mut results = vec![String::new(); targets.len()];
    for line in raw.lines() {
        let cleaned = line
            .trim()
            .trim_start_matches(['-', '*', '•', ' '])
            .replace("**", "");
        let Some((prefix, rest)) = cleaned.split_once(':') else {
            continue;
        };
        let key = prefix.trim().to_ascii_uppercase();
        let value = strip_wrapping_quotes(rest.trim()).to_string();
        if value.is_empty() {
            continue;
        }
        for (i, (code, name)) in targets.iter().enumerate() {
            if key == *code || key == name.to_ascii_uppercase() || key.starts_with(&format!("{code} ")) {
                results[i] = value.clone();
                break;
            }
        }
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multilang_llm_lines() {
        let targets = vec![
            ("TR".to_string(), "Turkish".to_string()),
            ("ES".to_string(), "Spanish".to_string()),
            ("DE".to_string(), "German".to_string()),
        ];
        let raw = "TR: Alman malı.\n- **ES**: \"Hecho en Alemania.\"\nDE: Hergestellt in Deutschland.";
        let parsed = parse_multilang_output(raw, &targets);
        assert_eq!(parsed[0], "Alman malı.");
        assert_eq!(parsed[1], "Hecho en Alemania.");
        assert_eq!(parsed[2], "Hergestellt in Deutschland.");
    }
}
