use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use tokenizers::Tokenizer;
use tokio::sync::Mutex as AsyncMutex;

use crate::languages::{display_name, find_language};
use crate::models::{LlmModelFiles, ensure_llm_model_ready};
use crate::translator::{BoxFuture, SubtitleTranslator};
use crate::wgpu_llm::{MAX_SEQ_LEN, PromptStyle, WgpuLlmEngine};

struct LoadedLlm {
    engine: WgpuLlmEngine,
    tokenizer: Tokenizer,
    stop_tokens: Vec<u32>,
    label: String,
}

/// In-process, context-aware local LLM subtitle translator powered by our PWL-derived
/// pure-Rust `wgpu` engine (Metal on macOS, Vulkan/DX12 on Linux/Windows).
///
/// Key optimizations ported from PWL:
/// - CPU-side quantized `token_embd` row lookup (zero F32 embedding bloat on GPU).
/// - Pre-allocated F16 KV cache + P23 system-prompt prefix reuse + P23 `LAST_ONLY` prefill.
/// - Exact GGUF-header memory fit check + 16 MiB paced sliced uploads (`P10`).
/// - Pre-allocated scratch buffers + uniform ring + 4-byte GPU argmax readback.
pub struct WgpuLlmTranslator {
    inner: Arc<Mutex<LoadedLlm>>,
    label: String,
}

impl WgpuLlmTranslator {
    pub fn load(files: &LlmModelFiles, allow_high_memory: bool) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(&files.tokenizer_path).map_err(|e| {
            anyhow::anyhow!(
                "failed to load LLM tokenizer from {}: {e}",
                files.tokenizer_path.display()
            )
        })?;

        let engine = WgpuLlmEngine::load(
            &files.gguf_path,
            &files.label,
            allow_high_memory,
            check_memory_safety,
        )?;

        let mut stop_tokens = Vec::new();
        for tok in [
            "<end_of_turn>",
            "<eos>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|eot_id|>",
        ] {
            if let Some(id) = tokenizer.token_to_id(tok) {
                if !stop_tokens.contains(&id) {
                    stop_tokens.push(id);
                }
            }
        }
        if stop_tokens.is_empty() {
            stop_tokens.push(1);
            stop_tokens.push(106);
        }

        let label = format!(
            "{} [wgpu: {}, weights {} MiB, kv {} MiB]",
            files.label, engine.adapter_name, engine.gpu_weights_mb, engine.kv_cache_mb
        );

        Ok(Self {
            inner: Arc::new(Mutex::new(LoadedLlm {
                engine,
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
    /// GPU pass, reusing the cached system-prompt KV prefix across subtitle lines (`P23`).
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
        let ctx_lines: Vec<String> = context.iter().rev().take(2).rev().cloned().collect();

        let translated_unique = tokio::task::spawn_blocking(move || -> Result<Vec<String>> {
            let t0 = Instant::now();
            // A panic in an earlier translation must not disable translation for good: every
            // call starts a fresh prompt, so the engine is safe to reuse.
            let mut guard = inner.lock().unwrap_or_else(|poisoned| {
                tracing::warn!("recovering the LLM translator after an earlier failure");
                inner.clear_poison();
                poisoned.into_inner()
            });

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
            let mut prompt_tokens: Vec<u32> = encoding.get_ids().to_vec();
            if prompt_tokens.is_empty() {
                bail!("LLM tokenizer produced empty prompt");
            }

            let wanted_new = (unique_targets.len() * 44).clamp(44, 152);
            let mut ctx_for_retry: &[String] = &ctx_lines;
            // A long sentence plus the previous lines as context can overflow the model's
            // window: drop the context first, then shorten the answer budget to what fits.
            if prompt_tokens.len() + wanted_new >= MAX_SEQ_LEN && !ctx_lines.is_empty() {
                let bare = build_chat_prompt(
                    &input,
                    &src_name,
                    &unique_targets,
                    &[],
                    guard.engine.prompt_style(),
                );
                if let Ok(enc) = guard.tokenizer.encode(bare.as_str(), true) {
                    prompt_tokens = enc.get_ids().to_vec();
                    ctx_for_retry = &[];
                }
            }
            let room = MAX_SEQ_LEN.saturating_sub(prompt_tokens.len() + 1);
            if room < 16 {
                bail!("sentence too long for the LLM window ({} tokens)", prompt_tokens.len());
            }
            let max_new_tokens = wanted_new.min(room);
            let stop_tokens = guard.stop_tokens.clone();
            let (generated, reused, prefill_ms, decode_ms) =
                guard
                    .engine
                    .generate(&prompt_tokens, max_new_tokens, &stop_tokens)?;

            let raw_output = guard
                .tokenizer
                .decode(&generated, true)
                .map_err(|e| anyhow::anyhow!("LLM tokenizer decode failed: {e}"))?;

            let total_ms = t0.elapsed().as_millis();
            let tok_count = generated.len();
            let decode_tok_s = if decode_ms > 0 {
                (tok_count as f64) * 1000.0 / (decode_ms as f64)
            } else {
                0.0
            };

            let mut parsed = if unique_targets.len() == 1 {
                vec![clean_single_line(&raw_output)]
            } else {
                parse_multilang_output(&raw_output, &unique_targets)
            };
            parsed.resize(unique_targets.len(), String::new());

            // A language the combined answer left out, wrote in a loop, or just copied from the
            // source gets one more try on its own (short prompt, one line); if that fails too the
            // caller shows the original sentence, as before.
            for (i, target) in unique_targets.iter().enumerate() {
                if !needs_retry(&parsed[i], &input) {
                    continue;
                }
                let one = std::slice::from_ref(target);
                let prompt = build_chat_prompt(
                    &input,
                    &src_name,
                    one,
                    ctx_for_retry,
                    guard.engine.prompt_style(),
                );
                let Ok(encoding) = guard.tokenizer.encode(prompt.as_str(), true) else {
                    continue;
                };
                let ids: Vec<u32> = encoding.get_ids().to_vec();
                let room = MAX_SEQ_LEN.saturating_sub(ids.len() + 1).min(64);
                if room < 16 {
                    continue;
                }
                let Ok((retry_tokens, ..)) = guard.engine.generate(&ids, room, &stop_tokens) else {
                    continue;
                };
                if let Ok(text) = guard.tokenizer.decode(&retry_tokens, true) {
                    let line = clean_single_line(&text);
                    let retried_ok = !needs_retry(&line, &input);
                    tracing::info!(target = %target.0, retried_ok, "retried one subtitle language on its own");
                    parsed[i] = if retried_ok { line } else { String::new() };
                }
            }

            tracing::debug!(
                model = %guard.label,
                src = %src_name,
                targets = ?unique_targets.iter().map(|(c, _)| c.as_str()).collect::<Vec<_>>(),
                prompt_toks = prompt_tokens.len(),
                kv_reused = reused,
                prefill_ms,
                decode_ms,
                tokens = tok_count,
                decode_tok_s = format!("{decode_tok_s:.1}"),
                total_ms,
                "translated subtitle via PWL-wgpu LLM"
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

impl SubtitleTranslator for WgpuLlmTranslator {
    fn backend_name(&self) -> &'static str {
        "pwl-wgpu-llm"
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

/// Lazy loader that downloads & initializes `WgpuLlmTranslator` on demand (supporting per-stream
/// model selection from VLC's Extension dialog and automatic GPU RAM unload when idle).
pub struct LazyLlmTranslator {
    default_model_spec: String,
    allow_high_memory: bool,
    slot: AsyncMutex<Option<(String, Arc<WgpuLlmTranslator>)>>,
    loaded: AtomicBool,
}

impl LazyLlmTranslator {
    pub fn new(model_spec: String, allow_high_memory: bool) -> Self {
        Self {
            default_model_spec: model_spec,
            allow_high_memory,
            slot: AsyncMutex::new(None),
            loaded: AtomicBool::new(false),
        }
    }

    pub async fn get_or_load(&self) -> Result<Arc<WgpuLlmTranslator>> {
        self.get_or_load_model(None, 0).await
    }

    /// Load the requested model, or reuse it if it is already loaded. `others_active` is how many
    /// other streams are running: while any is, switching to a different model is refused, since
    /// the other stream still holds the old one and both would sit in GPU memory at once.
    pub async fn get_or_load_model(
        &self,
        model_override: Option<&str>,
        others_active: usize,
    ) -> Result<Arc<WgpuLlmTranslator>> {
        let requested = model_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.default_model_spec)
            .to_ascii_lowercase();
        let mut guard = self.slot.lock().await;
        if let Some((ref cur_spec, ref existing)) = *guard {
            if *cur_spec == requested {
                return Ok(Arc::clone(existing));
            }
            if others_active > 0 {
                bail!(
                    "another stream is using the {cur_spec} translator; stop it first, or pick the same model"
                );
            }
            tracing::info!(
                from = %cur_spec,
                to = %requested,
                "unloading previous wgpu LLM before switching model"
            );
            *guard = None;
            self.loaded.store(false, Ordering::Release);
        }

        let allow_high_mem = self.allow_high_memory;
        // Before a download of up to 2.5 GB: without a graphics card the caller uses NLLB instead.
        tokio::task::spawn_blocking(|| crate::wgpu_llm::find_gpu().map(drop))
            .await
            .context("graphics card check panicked")??;
        let files = ensure_llm_model_ready(&requested).await?;
        crate::models::set_model_stage("Loading into GPU memory", &files.label);
        let loaded = tokio::task::spawn_blocking(move || {
            WgpuLlmTranslator::load(&files, allow_high_mem)
        })
        .await
        .context("LLM loader task panicked")??;
        let arc = Arc::new(loaded);
        *guard = Some((requested, Arc::clone(&arc)));
        self.loaded.store(true, Ordering::Release);
        Ok(arc)
    }

    pub async fn unload(&self) -> bool {
        let mut guard = self.slot.lock().await;
        let was_loaded = guard.take().is_some();
        self.loaded.store(false, Ordering::Release);
        if was_loaded {
            tracing::info!("unloaded idle wgpu LLM translator (freed GPU & host RAM)");
        }
        was_loaded
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }
}

/// Refuse to allocate a GPU model when total or available RAM headroom is too small so we never
/// starve macOS WindowServer or trigger unified-memory swap thrashing.
pub fn check_memory_safety(label: &str, exact_gpu_mb: u64, allow_high_memory: bool) -> Result<()> {
    if let Some(total_mb) = detect_total_ram_mb() {
        // On <= 16 GiB unified-memory machines, cap auto GPU allocation at ~3.2 GiB
        // (with PWL's CPU-side embeddings, Gemma-3-1B is ~0.9 GiB and Gemma-3-4B is ~2.6 GiB).
        if !allow_high_memory && total_mb <= 17_408 && exact_gpu_mb > 3200 {
            bail!(
                "refusing to load {label} (exact GPU fit ~{exact_gpu_mb} MiB) on a {} GiB machine \
                 to prevent GPU memory exhaustion. Use `--translator nllb` or `--llm-model gemma3-1b`, \
                 or pass `--allow-high-memory`.",
                total_mb / 1024
            );
        }
        if total_mb < exact_gpu_mb.saturating_mul(2) {
            bail!(
                "refusing to load {label} (~{exact_gpu_mb} MiB) on a {} MiB system",
                total_mb
            );
        }
    }

    if let Some(avail_mb) = detect_available_ram_mb() {
        let required_headroom = exact_gpu_mb.saturating_add(1536);
        if !allow_high_memory && avail_mb < required_headroom {
            bail!(
                "insufficient free RAM headroom for {label}: ~{avail_mb} MiB available, \
                 need at least ~{required_headroom} MiB (exact GPU fit + 1.5 GiB OS safety margin). \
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
    #[cfg(windows)]
    {
        return windows_memory_mb().map(|(total, _)| total);
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        None
    }
}

/// Total and available physical memory in MiB from `GlobalMemoryStatusEx`.
#[cfg(windows)]
fn windows_memory_mb() -> Option<(u64, u64)> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status` is a properly sized, initialised MEMORYSTATUSEX with `dwLength` set.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0).then(|| (status.ull_total_phys / 1_048_576, status.ull_avail_phys / 1_048_576))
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
    #[cfg(windows)]
    {
        return windows_memory_mb().map(|(_, avail)| avail);
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        None
    }
}

#[cfg(target_os = "macos")]
fn parse_vm_stat_pages(line: &str, prefix: &str) -> Option<u64> {
    let rest = line.strip_prefix(prefix)?;
    rest.trim().trim_end_matches('.').parse().ok()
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
    // Omit previous-line context on very short fragments (<= 3 words) so TranslateGemma
    // never leaks phrases from prior lines into a brief cue like "On France 24." or "Yes."
    let word_count = text.split_whitespace().count();
    let mut ctx_block = String::new();
    if !context.is_empty() && word_count >= 4 {
        ctx_block.push_str("Previous lines for context only (NEVER copy or translate these):\n");
        for line in context {
            ctx_block.push_str("- ");
            ctx_block.push_str(line.trim());
            ctx_block.push('\n');
        }
        ctx_block.push('\n');
    }

    // Keep the system instruction prefix 100% IDENTICAL across cues so PWL's P23 KV-cache
    // prefix reuse skips prefilling the entire instruction block on every subtitle!
    let (system_prompt, user_prompt) = if targets.len() == 1 {
        let (_, ref tgt_name) = targets[0];
        let sys = format!(
            "You are a professional native {tgt_name} TV subtitle translator. \
             Translate ONLY the current line into natural, idiomatic {tgt_name} subtitles — \
             never translate idioms literally or word-for-word, and never include text from previous context. \
             Use previous context solely to resolve pronouns and tone. \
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
             never translate idioms literally or word-for-word, and never include text from previous context. \
             Use previous context solely to resolve pronouns and tone. \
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
        PromptStyle::Llama => format!(
            "<|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>\
             <|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        ),
    }
}

/// A translated line that is missing, stuck in a loop, or identical to the source sentence.
fn needs_retry(line: &str, source: &str) -> bool {
    let line = line.trim();
    if line.is_empty() || looks_repetitive(line) {
        return true;
    }
    // A copy of a sentence with real words in it (not "OK.", names, scores or numbers, which
    // legitimately stay the same in every language).
    let letters = source.chars().filter(|c| c.is_alphabetic()).count();
    letters >= 12 && !mostly_names_or_numbers(source) && line.eq_ignore_ascii_case(source.trim())
}

/// "Manchester United vs Liverpool", "NASA 2027": most words capitalised or numeric.
fn mostly_names_or_numbers(text: &str) -> bool {
    let words: Vec<&str> = text
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() {
        return true;
    }
    let named = words
        .iter()
        .filter(|w| w.chars().next().is_some_and(|c| c.is_uppercase() || c.is_ascii_digit()))
        .count();
    named * 3 >= words.len() * 2
}

/// "o, o, o, o, o" or "the the the the the": one word making up most of a long line.
fn looks_repetitive(line: &str) -> bool {
    let words: Vec<String> = line
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase())
        .filter(|w| !w.is_empty())
        .collect();
    if words.len() < 6 {
        return false;
    }
    let mut best = 0;
    for w in &words {
        best = best.max(words.iter().filter(|x| *x == w).count());
    }
    if best * 2 > words.len() {
        return true;
    }
    // A phrase going round in circles: the same 3 words in a row appearing 3 or more times
    // ("...and the former president of Turkey, and the former president of Turkey, and...").
    let trigrams: Vec<&[String]> = words.windows(3).collect();
    trigrams
        .iter()
        .any(|t| trigrams.iter().filter(|u| u == &t).count() >= 3)
}

fn clean_single_line(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .strip_prefix("</think>")
        .unwrap_or(raw.trim())
        .trim();
    let first = trimmed
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    strip_wrapping_quotes(first).to_string()
}

fn strip_wrapping_quotes(s: &str) -> &str {
    let s = s.trim();
    // Curly quotes are 3 bytes in UTF-8: strip by character, never by byte index.
    for (open, close) in [('"', '"'), ('“', '”'), ('«', '»'), ('„', '“')] {
        if let Some(inner) = s.strip_prefix(open).and_then(|r| r.strip_suffix(close)) {
            return inner.trim();
        }
    }
    s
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
            if key == *code
                || key == name.to_ascii_uppercase()
                || key.starts_with(&format!("{code} "))
            {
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

#[cfg(test)]
mod retry_tests {
    use super::{looks_repetitive, needs_retry};

    #[test]
    fn bad_lines_are_retried_and_good_ones_kept() {
        assert!(looks_repetitive("O, o, o, o, o, o, o, o, o, o"));
        assert!(!looks_repetitive("İnsanların çevreleriyle etkileşim kurmanın yeni yollarını bulmak."));
        let src = "People have started making bioenzyme or somebody will...";
        assert!(needs_retry("", src));
        assert!(needs_retry(src, src), "a copy of the source is not a translation");
        assert!(!needs_retry("İnsanlar biyoenzim yapmaya başladı...", src));
        assert!(!needs_retry("R.C.", "R.C."), "short names and initials may stay as they are");
        assert!(!needs_retry("OK.", "OK."));
        assert_eq!(super::strip_wrapping_quotes("“Seeing that I could do it.”"), "Seeing that I could do it.");
        assert_eq!(super::strip_wrapping_quotes("\"Hola\""), "Hola");
        assert_eq!(super::strip_wrapping_quotes("“"), "“");
        assert_eq!(super::strip_wrapping_quotes("«Merhaba»"), "Merhaba");
        assert!(looks_repetitive(
            "president of Turkey, and the former president of Turkey, and the former president of Turkey"
        ));
        assert!(!looks_repetitive("The United States had offered Nicolás Maduro asylum in Turkey."));
        assert!(!needs_retry("Manchester United vs Liverpool", "Manchester United vs Liverpool"));
    }
}
