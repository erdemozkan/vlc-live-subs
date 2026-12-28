use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Context, Result};
use ct2rs::tokenizers::hf::Tokenizer as HfTokenizer;
use ct2rs::{Config, Device, Tokenizer as Ct2Tokenizer, TranslationOptions, Translator};
use tokio::sync::Mutex;

use crate::languages::to_nllb_code;
use crate::models::ensure_nllb_model_ready;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Unified trait for offline subtitle translators (Tier A NLLB-200 and Tier B Context-Aware LLM).
pub trait SubtitleTranslator: Send + Sync {
    /// Human-readable backend identifier (e.g. "nllb-200", "llm-qwen2.5-3b").
    fn backend_name(&self) -> &'static str;

    /// Translate `text` from `src_lang` into every language requested in `targets`
    /// (`None` = keep original text). `context` provides up to the last 2 completed
    /// source sentences for pronoun/idiom awareness.
    fn translate_with_context<'a>(
        &'a self,
        text: &'a str,
        src_lang: &'a str,
        targets: &'a [Option<String>],
        context: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<String>>>;
}

/// Custom tokenizer wrapper for NLLB-200:
/// - Disables default special tokens (`eng_Latn`) so we control the exact source Flores-200 prefix.
/// - Appends `</s>` as required by NLLB's encoder.
/// - Strips the echoed target Flores-200 language token (`tur_Latn`, `spa_Latn`, etc.) on decode.
struct NllbTokenizer {
    inner: HfTokenizer,
}

impl NllbTokenizer {
    fn from_dir(model_dir: &Path) -> Result<Self> {
        let mut inner = HfTokenizer::new(model_dir)
            .with_context(|| format!("failed to load tokenizer.json from {}", model_dir.display()))?;
        inner.disable_spacial_token();
        Ok(Self { inner })
    }
}

impl Ct2Tokenizer for NllbTokenizer {
    fn encode(&self, input: &str) -> Result<Vec<String>> {
        let mut tokens = self.inner.encode(input)?;
        tokens.push("</s>".to_string());
        Ok(tokens)
    }

    fn decode(&self, tokens: Vec<String>) -> Result<String> {
        let filtered: Vec<String> = tokens
            .into_iter()
            .filter(|t| {
                !matches!(t.as_str(), "<s>" | "</s>" | "<pad>" | "<unk>")
                    && !(t.len() == 8 && t.as_bytes().get(3) == Some(&b'_'))
            })
            .collect();
        self.inner.decode(filtered)
    }
}

/// Offline any-to-any neural translator powered by Meta's NLLB-200-distilled-600M (INT8 CTranslate2).
/// Supports 200 languages in any direction (e.g. German -> Spanish, Italian -> Turkish) in ~40-90 ms/line.
pub struct NllbTranslator {
    translator: Arc<Translator<NllbTokenizer>>,
}

impl NllbTranslator {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let t0 = Instant::now();
        let tokenizer = NllbTokenizer::from_dir(model_dir)?;
        let mut cfg = Config::default();
        cfg.device = Device::CPU;
        // Keep thread count on performance cores (4 on Apple Silicon M1-M4) to avoid E-core barrier stalls.
        cfg.num_threads_per_replica = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 4))
            .unwrap_or(4);

        let translator = Translator::with_tokenizer(model_dir, tokenizer, &cfg)
            .with_context(|| format!("failed to load NLLB-200 CT2 model from {}", model_dir.display()))?;

        tracing::info!(
            model = %model_dir.display(),
            load_ms = t0.elapsed().as_millis(),
            threads = cfg.num_threads_per_replica,
            "loaded in-process NLLB-200 any-to-any translator"
        );

        Ok(Self {
            translator: Arc::new(translator),
        })
    }

    /// Translate `text` from `src_lang` to `target_lang` (accepts ISO-639-1 like `"de"`/`"es"`/`"it"`/`"tr"`,
    /// full names like `"turkish"`, or raw Flores-200 codes like `"tur_Latn"`).
    #[allow(dead_code)]
    pub async fn translate(&self, text: &str, src_lang: &str, target_lang: &str) -> Result<String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }

        let Some(src_nllb) = to_nllb_code(src_lang) else {
            tracing::warn!(src_lang, "unsupported NLLB source language, returning original text");
            return Ok(trimmed.to_string());
        };
        let Some(tgt_nllb) = to_nllb_code(target_lang) else {
            tracing::warn!(target_lang, "unsupported NLLB target language, returning original text");
            return Ok(trimmed.to_string());
        };
        if src_nllb == tgt_nllb {
            return Ok(trimmed.to_string());
        }

        let translator = Arc::clone(&self.translator);
        let input = trimmed.to_string();

        tokio::task::spawn_blocking(move || {
            let _turn = crate::cpu_turn::take();
            let t0 = Instant::now();
            let mut opts: TranslationOptions<String, String> = TranslationOptions::default();
            opts.beam_size = 2; // Fast beam search (~40-90 ms per subtitle line)
            opts.max_decoding_length = 128;
            opts.repetition_penalty = 1.1;

            let results = translator.translate_batch_with_source_and_target_prefix(
                &[input.as_str()],
                &[vec![src_nllb.as_str()]],
                &[vec![tgt_nllb.as_str()]],
                &opts,
                None,
            )?;

            let translated = results
                .into_iter()
                .next()
                .map(|(s, _)| s.trim().to_string())
                .unwrap_or_default();

            tracing::debug!(
                src = %src_nllb,
                tgt = %tgt_nllb,
                translate_ms = t0.elapsed().as_millis(),
                out = %translated,
                "translated subtitle via NLLB-200"
            );
            Ok(translated)
        })
        .await
        .context("NLLB translation task panicked")?
    }

    /// Translate `text` from `src_lang` into multiple target languages in ONE batched NLLB-200 call.
    ///
    /// Entries with `None`, matching `src_lang`, or unsupported codes receive the original text with
    /// zero inference cost. Duplicate target codes are deduplicated before calling CTranslate2.
    pub async fn translate_to_many(
        &self,
        text: &str,
        src_lang: &str,
        targets: &[Option<String>],
    ) -> Result<Vec<String>> {
        let trimmed = text.trim();
        if trimmed.is_empty() || targets.is_empty() {
            return Ok(vec![String::new(); targets.len()]);
        }

        let Some(src_nllb) = to_nllb_code(src_lang) else {
            tracing::warn!(
                src_lang,
                "unsupported NLLB source language, returning original text for all tracks"
            );
            return Ok(vec![trimmed.to_string(); targets.len()]);
        };

        let mut unique_targets: Vec<String> = Vec::new();
        let mut slot_to_unique: Vec<Option<usize>> = Vec::with_capacity(targets.len());

        for tgt_opt in targets {
            match tgt_opt {
                None => slot_to_unique.push(None),
                Some(tgt) => match to_nllb_code(tgt) {
                    Some(tgt_nllb) if tgt_nllb == src_nllb => slot_to_unique.push(None),
                    Some(tgt_nllb) => {
                        let idx = if let Some(pos) =
                            unique_targets.iter().position(|u| u == &tgt_nllb)
                        {
                            pos
                        } else {
                            unique_targets.push(tgt_nllb);
                            unique_targets.len() - 1
                        };
                        slot_to_unique.push(Some(idx));
                    }
                    None => {
                        tracing::warn!(
                            target_lang = %tgt,
                            "unsupported NLLB target language, keeping original text on track"
                        );
                        slot_to_unique.push(None);
                    }
                },
            }
        }

        if unique_targets.is_empty() {
            return Ok(vec![trimmed.to_string(); targets.len()]);
        }

        let translator = Arc::clone(&self.translator);
        let input = trimmed.to_string();
        let orig_fallback = trimmed.to_string();

        let batch_outputs = tokio::task::spawn_blocking(move || -> Result<Vec<String>> {
            let _turn = crate::cpu_turn::take();
            let t0 = Instant::now();
            let mut opts: TranslationOptions<String, String> = TranslationOptions::default();
            // Beam=2 gives clean full-sentence grammar while keeping 3-language batched latency low.
            opts.beam_size = 2;
            opts.max_decoding_length = 112;
            opts.repetition_penalty = 1.1;

            let sources: Vec<&str> = vec![input.as_str(); unique_targets.len()];
            let src_prefixes: Vec<Vec<&str>> = vec![vec![src_nllb.as_str()]; unique_targets.len()];
            let tgt_prefixes: Vec<Vec<&str>> =
                unique_targets.iter().map(|t| vec![t.as_str()]).collect();

            let results = translator.translate_batch_with_source_and_target_prefix(
                &sources,
                &src_prefixes,
                &tgt_prefixes,
                &opts,
                None,
            )?;

            let translated: Vec<String> = results
                .into_iter()
                .map(|(s, _)| s.trim().to_string())
                .collect();

            tracing::debug!(
                src = %src_nllb,
                targets = ?unique_targets,
                translate_batch_ms = t0.elapsed().as_millis(),
                "batch-translated subtitle via NLLB-200"
            );
            Ok(translated)
        })
        .await
        .context("NLLB batch translation task panicked")??;

        let mut out = Vec::with_capacity(targets.len());
        for slot in slot_to_unique {
            match slot.and_then(|idx| batch_outputs.get(idx)) {
                Some(s) if !s.is_empty() => out.push(s.clone()),
                _ => out.push(orig_fallback.clone()),
            }
        }
        Ok(out)
    }
}

impl SubtitleTranslator for NllbTranslator {
    fn backend_name(&self) -> &'static str {
        "nllb-200"
    }

    fn translate_with_context<'a>(
        &'a self,
        text: &'a str,
        src_lang: &'a str,
        targets: &'a [Option<String>],
        _context: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<String>>> {
        Box::pin(async move { self.translate_to_many(text, src_lang, targets).await })
    }
}

/// Lazy loader that downloads & initializes `NllbTranslator` on demand and can unload on idle.
pub struct LazyTranslator {
    override_dir: Option<PathBuf>,
    slot: Mutex<Option<Arc<NllbTranslator>>>,
    loaded: AtomicBool,
}

impl LazyTranslator {
    pub fn new(override_dir: Option<PathBuf>) -> Self {
        Self {
            override_dir,
            slot: Mutex::new(None),
            loaded: AtomicBool::new(false),
        }
    }

    pub async fn get_or_load(&self) -> Result<Arc<NllbTranslator>> {
        let mut guard = self.slot.lock().await;
        if let Some(ref existing) = *guard {
            return Ok(Arc::clone(existing));
        }
        let dir = ensure_nllb_model_ready(self.override_dir.as_deref()).await?;
        crate::models::set_model_stage("Loading into CPU memory", "NLLB-200 Translator");
        let loaded = tokio::task::spawn_blocking(move || NllbTranslator::load(&dir))
            .await
            .context("NLLB loader task panicked")??;
        let arc = Arc::new(loaded);
        *guard = Some(Arc::clone(&arc));
        self.loaded.store(true, Ordering::Release);
        Ok(arc)
    }

    pub async fn unload(&self) -> bool {
        let mut guard = self.slot.lock().await;
        let was_loaded = guard.take().is_some();
        self.loaded.store(false, Ordering::Release);
        if was_loaded {
            tracing::info!("unloaded idle NLLB-200 translator from RAM");
        }
        was_loaded
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }
}
