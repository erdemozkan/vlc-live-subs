use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState};

use crate::ebml::SubtitleCue;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Speech recognition is compiled for one processor baseline (`.cargo/config.toml`). Refuse an
/// older processor with a readable message; running anyway would crash on an illegal instruction.
pub fn check_cpu_support() -> Result<()> {
    let mut missing: Vec<&str> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if !std::arch::is_x86_feature_detected!("avx2") {
            missing.push("AVX2");
        }
        if !std::arch::is_x86_feature_detected!("fma") {
            missing.push("FMA");
        }
        if !std::arch::is_x86_feature_detected!("f16c") {
            missing.push("F16C");
        }
        if !std::arch::is_x86_feature_detected!("bmi2") {
            missing.push("BMI2");
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            missing.push("dotprod");
        }
        if !std::arch::is_aarch64_feature_detected!("fp16") {
            missing.push("fp16");
        }
    }
    if missing.is_empty() {
        return Ok(());
    }
    // An Apple silicon Mac running the Intel download lands here too: Rosetta reports a processor
    // without these features. That processor is fine; the download is the wrong one.
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    if running_under_rosetta() {
        anyhow::bail!(
            "this is the Intel version, but your Mac has Apple silicon. Please install the Apple \
             silicon version instead: \
             https://github.com/erdemozkan/vlc-live-subs/releases/latest/download/vlc-live-subs-macos-arm64.dmg"
        );
    }
    anyhow::bail!(
        "this computer's processor is too old for live subtitles (it lacks {})",
        missing.join(", ")
    )
}

/// True when macOS is translating this Intel program on an Apple silicon Mac.
#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
fn running_under_rosetta() -> bool {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }
    let mut translated: c_int = 0;
    let mut size = std::mem::size_of::<c_int>();
    // SAFETY: the name is NUL-terminated, and `size` is the size of the buffer passed with it.
    // On Macs without this setting (older macOS on Intel) the call fails: not translated.
    let status = unsafe {
        sysctlbyname(
            c"sysctl.proc_translated".as_ptr(),
            (&raw mut translated).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    status == 0 && translated == 1
}

/// Result of transcribing one audio segment, including Whisper's detected ISO-639-1 language code.
#[derive(Debug, Clone)]
pub struct TranscribeOutput {
    pub cues: Vec<SubtitleCue>,
    pub detected_lang: String,
}

/// Pluggable speech-to-text backend.
pub trait Transcriber: Send + Sync {
    /// Transcribe a chunk of 16 kHz mono f32 PCM samples starting at `chunk_start_ms`.
    /// If `src_lang` is `Some("de")` / `Some("it")` etc., pins Whisper to that language;
    /// if `None`, Whisper auto-detects the spoken language.
    /// `initial_prompt` optionally supplies the previous ~16 words for stream-local continuity.
    fn transcribe_chunk<'a>(
        &'a self,
        pcm_16k: &'a [f32],
        chunk_start_ms: u64,
        chunk_duration_ms: u64,
        src_lang: Option<&'a str>,
        initial_prompt: Option<&'a str>,
    ) -> BoxFuture<'a, Result<TranscribeOutput>>;
}

/// Zero-dependency demo transcriber that inspects the real 16 kHz PCM audio tee
/// and emits live timestamped UTF-8 captions proving end-to-end delay-buffer sync.
pub struct DemoTranscriber;

impl Transcriber for DemoTranscriber {
    fn transcribe_chunk<'a>(
        &'a self,
        pcm_16k: &'a [f32],
        chunk_start_ms: u64,
        chunk_duration_ms: u64,
        src_lang: Option<&'a str>,
        _initial_prompt: Option<&'a str>,
    ) -> BoxFuture<'a, Result<TranscribeOutput>> {
        let detected = src_lang.unwrap_or("en").to_string();
        Box::pin(async move {
            let db = rms_db(pcm_16k);
            let ts = format_mm_ss(chunk_start_ms);
            let text = if db > -45.0 {
                format!("[{ts}] Rust Live Proxy synced • audio {db:.0} dBFS")
            } else {
                format!("[{ts}] Rust Live Proxy synced • (quiet / silence)")
            };
            Ok(TranscribeOutput {
                cues: vec![SubtitleCue {
                    start_ms: chunk_start_ms,
                    duration_ms: chunk_duration_ms.saturating_sub(50).max(500),
                    text,
                }],
                detected_lang: detected,
            })
        })
    }
}

/// Whisper working states shared by the streams. Each stream's chunk takes a free state, so two
/// streams are transcribed side by side (the model weights are shared, each state only holds its
/// own buffers) instead of queueing for a single one. A new state is made when all are busy, up to
/// `MAX_STATES`; past that a chunk waits for the next free one.
pub struct StatePool {
    ctx: Arc<WhisperContext>,
    free: Mutex<Vec<WhisperState>>,
    created: Mutex<usize>,
    returned: std::sync::Condvar,
    /// Set once making a state failed (GPU memory): from then on streams share the existing ones.
    growth_failed: std::sync::atomic::AtomicBool,
}

const MAX_STATES: usize = 3;

impl StatePool {
    fn new(ctx: Arc<WhisperContext>, first: WhisperState) -> Self {
        Self {
            ctx,
            free: Mutex::new(vec![first]),
            created: Mutex::new(1),
            returned: std::sync::Condvar::new(),
            growth_failed: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// A free state (blocking): reuse one, make one if allowed, or wait for one to come back.
    fn take(&self) -> Result<PooledState<'_>> {
        let poisoned = || anyhow::anyhow!("Whisper state pool poisoned");
        let mut free = self.free.lock().map_err(|_| poisoned())?;
        loop {
            if let Some(state) = free.pop() {
                return Ok(PooledState { pool: self, state: Some(state) });
            }
            let mut created = self.created.lock().map_err(|_| poisoned())?;
            if *created < MAX_STATES && !self.growth_failed.load(std::sync::atomic::Ordering::Relaxed) {
                *created += 1;
                drop(created);
                drop(free);
                return match self.ctx.create_state() {
                    Ok(state) => {
                        tracing::info!("added a Whisper working state for a parallel stream");
                        Ok(PooledState { pool: self, state: Some(state) })
                    }
                    Err(err) => {
                        if let Ok(mut c) = self.created.lock() {
                            *c -= 1;
                        }
                        self.growth_failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        // Out of GPU memory for another state: wait for an existing one.
                        tracing::warn!("could not add a Whisper state, sharing one: {err}");
                        let mut free = self.free.lock().map_err(|_| poisoned())?;
                        loop {
                            if let Some(state) = free.pop() {
                                return Ok(PooledState { pool: self, state: Some(state) });
                            }
                            free = self.returned.wait(free).map_err(|_| poisoned())?;
                        }
                    }
                };
            }
            drop(created);
            free = self.returned.wait(free).map_err(|_| poisoned())?;
        }
    }
}

/// A borrowed Whisper state; goes back to the pool when dropped, even after an error.
pub struct PooledState<'a> {
    pool: &'a StatePool,
    state: Option<WhisperState>,
}

impl std::ops::Deref for PooledState<'_> {
    type Target = WhisperState;
    fn deref(&self) -> &WhisperState {
        self.state.as_ref().expect("state present until drop")
    }
}

impl std::ops::DerefMut for PooledState<'_> {
    fn deref_mut(&mut self) -> &mut WhisperState {
        self.state.as_mut().expect("state present until drop")
    }
}

impl Drop for PooledState<'_> {
    fn drop(&mut self) {
        if let (Some(state), Ok(mut free)) = (self.state.take(), self.pool.free.lock()) {
            free.push(state);
            self.pool.returned.notify_one();
        }
    }
}

/// How much audio Whisper looks at, in its 20 ms steps. It always works through a full 30 seconds
/// (1500 steps), even for a 4-second sentence, which processors cannot do in time. The sentence
/// plus three quarters of its length as room gives nearly the same text about 4 times faster; with
/// less room (256 steps for 4.5 s) it starts repeating itself.
fn cpu_audio_ctx(samples: usize) -> i32 {
    let steps = samples.div_ceil(320) * 7 / 4;
    steps.next_multiple_of(64).clamp(384, 1500) as i32
}

/// In-process open-source Whisper transcriber powered by `whisper-rs` (`whisper.cpp`).
/// Uses Metal automatically on Apple Silicon, Vulkan/CUDA when compiled with those features,
/// and fast multi-threaded CPU SIMD as a universal fallback.
pub struct WhisperRsTranscriber {
    // Keep `_ctx` alive alongside the reusable `WhisperState` so Metal/KV buffers stay warm.
    _ctx: Arc<WhisperContext>,
    states: Arc<StatePool>,
    language: Option<String>,
    translate: bool,
    threads: i32,
    /// Whisper runs on a graphics card, not on the processor.
    on_gpu: bool,
}

impl WhisperRsTranscriber {
    pub fn load(
        model_path: &Path,
        language: Option<String>,
        translate: bool,
        use_gpu: bool,
    ) -> Result<Self> {
        whisper_rs::install_logging_hooks();

        let mut ctx_params = WhisperContextParameters::default();
        ctx_params.use_gpu(use_gpu);
        // Flash attention: faster on the GPU with the same output. Left off on the CPU, where
        // whisper.cpp gains little from it.
        ctx_params.flash_attn(use_gpu);

        let path_str = model_path
            .to_str()
            .context("model path contains invalid UTF-8")?;

        let t0 = Instant::now();
        let ctx = WhisperContext::new_with_params(path_str, ctx_params)
            .with_context(|| format!("failed to load Whisper model from {}", model_path.display()))?;
        let state = ctx
            .create_state()
            .context("failed to allocate initial WhisperState")?;

        // Cap CPU threads at 4 so Apple Silicon stays on Performance cores and avoids
        // E-core synchronization stalls (same win we measured on NLLB-200).
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 4) as i32)
            .unwrap_or(4);

        let lang = language.filter(|l| !l.is_empty() && l != "auto");

        tracing::info!(
            model = %model_path.display(),
            load_ms = t0.elapsed().as_millis(),
            language = ?lang.as_deref().unwrap_or("auto"),
            translate,
            use_gpu,
            threads,
            "loaded in-process Whisper model"
        );

        let ctx = Arc::new(ctx);
        Ok(Self {
            _ctx: Arc::clone(&ctx),
            states: Arc::new(StatePool::new(Arc::clone(&ctx), state)),
            language: lang,
            translate,
            threads,
            on_gpu: use_gpu && crate::cpu_turn::BUILT_WITH_GPU,
        })
    }
}

impl Transcriber for WhisperRsTranscriber {
    fn transcribe_chunk<'a>(
        &'a self,
        pcm_16k: &'a [f32],
        chunk_start_ms: u64,
        chunk_duration_ms: u64,
        src_lang: Option<&'a str>,
        initial_prompt: Option<&'a str>,
    ) -> BoxFuture<'a, Result<TranscribeOutput>> {
        let pcm = pcm_16k.to_vec();
        let states = Arc::clone(&self.states);
        let language = src_lang
            .filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("auto"))
            .map(str::to_string)
            .or_else(|| self.language.clone());
        let prompt = initial_prompt
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map(str::to_string);
        let translate = self.translate;
        let threads = self.threads;
        let audio_ctx = if self.on_gpu { 0 } else { cpu_audio_ctx(pcm.len()) };

        Box::pin(async move {
            // Fast silence gate before invoking Whisper.
            if rms_db(&pcm) < -45.0 {
                return Ok(TranscribeOutput {
                    cues: Vec::new(),
                    detected_lang: language.unwrap_or_else(|| "en".to_string()),
                });
            }

            tokio::task::spawn_blocking(move || {
                let _turn = crate::cpu_turn::take();
                let t0 = Instant::now();
                let mut guard = states.take()?;

                let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
                params.set_n_threads(threads);
                params.set_audio_ctx(audio_ctx);
                params.set_language(language.as_deref());
                params.set_translate(translate);
                // Disable Whisper temperature fallback retries (which can 5x latency and produce
                // high-temperature gibberish on live TV background music).
                params.set_temperature(0.0);
                params.set_temperature_inc(0.0);
                // Keep internal token history isolated across concurrent streams,
                // while providing stream-local continuity via `initial_prompt`.
                params.set_no_context(true);
                if let Some(ref p) = prompt {
                    params.set_initial_prompt(p);
                }
                params.set_suppress_blank(true);
                params.set_suppress_nst(true);
                params.set_no_speech_thold(0.85);
                // Guard against Whisper repeat-loop hallucinations on music/promo bumpers
                // (e.g. emitting the same phrase 50x at 200 ms intervals).
                params.set_entropy_thold(2.4);
                params.set_logprob_thold(-1.0);
                params.set_max_tokens(96);
                params.set_print_special(false);
                params.set_print_progress(false);
                params.set_print_realtime(false);
                params.set_print_timestamps(false);

                guard
                    .full(params.clone(), &pcm)
                    .context("whisper.cpp full() inference failed")?;

                let mut detected_lang = if let Some(ref pinned) = language {
                    pinned.clone()
                } else {
                    let lang_id = guard.full_lang_id_from_state();
                    whisper_rs::get_lang_str(lang_id)
                        .unwrap_or("en")
                        .to_string()
                };
                // Whisper often hears Norwegian as Nynorsk ("nn"), which it barely knows: it then
                // writes junk that nothing can translate. Listen again as ordinary Norwegian.
                if language.is_none() && detected_lang == "nn" {
                    params.set_language(Some("no"));
                    guard
                        .full(params, &pcm)
                        .context("whisper.cpp full() inference failed")?;
                    detected_lang = "no".to_string();
                }

                let mut cues: Vec<SubtitleCue> = Vec::new();
                let mut prev_norm = String::new();
                let mut repeat_run: usize = 0;
                for seg in guard.as_iter() {
                    if seg.no_speech_probability() > 0.88 {
                        continue;
                    }
                    let raw_text = seg.to_str_lossy().unwrap_or_default();
                    let cleaned = clean_whisper_text(&raw_text);
                    if cleaned.is_empty() {
                        continue;
                    }

                    // Collapse Whisper repeat-loop hallucinations within a single chunk
                    // (e.g. 50 identical 200 ms segments during background music).
                    let norm = normalize_for_dedup(&cleaned);
                    if !norm.is_empty() && norm == prev_norm {
                        repeat_run += 1;
                        if repeat_run >= 3 {
                            tracing::debug!(
                                text = %cleaned,
                                repeat_run,
                                "stopped Whisper intra-chunk repeat loop"
                            );
                            break;
                        }
                        continue;
                    }
                    prev_norm = norm;
                    repeat_run = 0;

                    // Whisper timestamps are in centiseconds (10 ms units) relative to this chunk.
                    let rel_start_ms = (seg.start_timestamp().max(0) as u64) * 10;
                    let rel_end_ms = (seg.end_timestamp().max(0) as u64) * 10;
                    let seg_start = chunk_start_ms + rel_start_ms.min(chunk_duration_ms);
                    // Never inflate a cue past the end of its own audio chunk so fast dialogue
                    // never cascades late into the next utterance.
                    let max_dur_in_chunk = chunk_duration_ms
                        .saturating_sub(rel_start_ms)
                        .max(350);
                    let raw_dur = rel_end_ms.saturating_sub(rel_start_ms);
                    let seg_dur = if raw_dur == 0 {
                        max_dur_in_chunk
                    } else {
                        raw_dur.clamp(350, max_dur_in_chunk)
                    };

                    cues.push(SubtitleCue {
                        start_ms: seg_start,
                        duration_ms: seg_dur,
                        text: cleaned,
                    });
                }

                // Trim intra-chunk cues so back-to-back segments never overlap or push each other late.
                for i in 0..cues.len().saturating_sub(1) {
                    let next_start = cues[i + 1].start_ms;
                    let max_dur = next_start.saturating_sub(cues[i].start_ms).saturating_sub(20);
                    if max_dur >= 200 && cues[i].duration_ms > max_dur {
                        cues[i].duration_ms = max_dur;
                    }
                }

                tracing::info!(
                    chunk_start_ms,
                    lang = %detected_lang,
                    infer_ms = t0.elapsed().as_millis(),
                    cues = cues.len(),
                    "transcribed audio chunk"
                );
                Ok(TranscribeOutput {
                    cues,
                    detected_lang,
                })
            })
            .await
            .context("Whisper blocking task panicked")?
        })
    }
}

/// Filter out empty strings and common non-speech Whisper artifacts like `[Music]` or `(blank)`.
fn clean_whisper_text(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('(') && trimmed.ends_with(')'))
    {
        return String::new();
    }
    trimmed
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn rms_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -100.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    let rms = (sum_sq / samples.len() as f64).sqrt();
    if rms < 1e-6 {
        -100.0
    } else {
        (20.0 * rms.log10()) as f32
    }
}

fn normalize_for_dedup(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn format_mm_ss(ms: u64) -> String {
    let total_secs = ms / 1000;
    let mins = total_secs / 60;
    let secs = total_secs % 60;
    format!("{mins:02}:{secs:02}")
}

#[cfg(test)]
mod audio_ctx_tests {
    use super::cpu_audio_ctx;

    #[test]
    fn audio_window_covers_the_sentence_with_room_to_spare() {
        assert_eq!(cpu_audio_ctx(16_000), 384);
        assert_eq!(cpu_audio_ctx(16_000 * 4), 384);
        assert_eq!(cpu_audio_ctx(16_000 * 9), 832);
        assert_eq!(cpu_audio_ctx(16_000 * 30), 1500);
        assert_eq!(cpu_audio_ctx(16_000 * 60), 1500);
    }
}
