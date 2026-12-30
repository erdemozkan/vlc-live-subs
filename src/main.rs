mod ebml;
mod cpu_turn;
mod fmp4;
mod gguf;
mod installer;
mod languages;
mod llm_translator;
mod models;
mod pipeline;
mod sentence;
mod transcriber;
mod translator;
mod vad;
mod wgpu_llm;
mod wgsl_kernels;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use axum::Router;
use axum::body::Body;
use axum::extract::{Query, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::get;
use bytes::Bytes;
use clap::Parser;
use tokio_stream::Stream;
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex as AsyncMutex, OwnedSemaphorePermit, Semaphore};
use tokio_stream::wrappers::ReceiverStream;
use tracing_subscriber::EnvFilter;

use crate::installer::{
    InstallOptions, ensure_ffmpeg_ready, find_existing_ffmpeg, install_vlc_lua_only,
    run_full_install, run_full_uninstall,
};
use crate::languages::{LANGUAGES, display_name, to_iso639_2, to_whisper_code};
use crate::llm_translator::LazyLlmTranslator;
use crate::models::{
    CachedModelsStatus, check_cached_models, clear_model_progress, current_progress_snapshot,
    NOT_AN_ERROR, ensure_model_ready, ensure_vad_model_ready, set_model_error, set_model_stage,
};
use crate::pipeline::{
    LoadedAiBundle, PipelineAiInit, PipelineConfig, SourceSpec, SubtitleTrackConfig,
    start_fmp4_proxy, start_mkv_proxy,
};
use crate::transcriber::{DemoTranscriber, Transcriber, WhisperRsTranscriber};
use crate::translator::{LazyTranslator, SubtitleTranslator};

const LUA_EXTENSION_SOURCE: &str = include_str!("../vlc/live_subs.lua");

#[derive(Parser, Debug)]
#[command(
    name = "vlc-live-subs",
    about = "Cross-platform offline AI subtitle engine & VLC extension (Whisper + Silero VAD + NLLB-200 / TranslateGemma-4B wgpu)"
)]
struct Cli {
    /// Port for the localhost HTTP proxy
    #[arg(long, default_value_t = 8787)]
    port: u16,

    /// Default video delay buffer in milliseconds (gives ASR + sentence buffer + translator time to work ahead)
    #[arg(long, default_value_t = 7000)]
    delay_ms: u64,

    /// Audio chunk duration in milliseconds (used in fixed-chunk fallback mode)
    #[arg(long, default_value_t = 2500)]
    chunk_ms: u64,

    /// Path to ffmpeg binary (auto-detected or auto-downloaded if missing)
    #[arg(long, default_value = "ffmpeg")]
    ffmpeg: String,

    /// Subtitle track language code (ISO 639-2/B, e.g. eng, tur, spa, deu)
    #[arg(long, default_value = "eng")]
    language: String,

    /// Whisper model alias (tiny, base, small, medium, large-v3-turbo) or local .bin path
    #[arg(long, default_value = "small")]
    model: String,

    /// Default source audio language hint (e.g. auto, en, de, it, tr, es, ja)
    #[arg(long, default_value = "auto")]
    whisper_lang: String,

    /// Comma-separated subtitle tracks injected into VLC's Subtitles menu (e.g. "orig,en,tr,es")
    #[arg(long, default_value = "orig,en,tr,es")]
    langs: String,

    /// Optional single target translation language override (backward-compatible alias for --langs)
    #[arg(long)]
    target_lang: Option<String>,

    /// Optional local directory containing CTranslate2 NLLB-200 model files (auto-downloaded on demand)
    #[arg(long)]
    nllb_dir: Option<PathBuf>,

    /// Default translation engine: `nllb` (Tier A, fast CPU NMT) or `llm` (Tier B, local wgpu GPU LLM)
    #[arg(long, default_value = "nllb")]
    translator: String,

    /// Local quantized LLM model alias (`translategemma-4b`, `gemma3-4b`, `gemma3-1b`, `qwen2.5-3b`, `qwen3-4b`) or local .gguf path
    #[arg(long, default_value = "translategemma-4b")]
    llm_model: String,

    /// Override the 16 GiB RAM safety guard when loading large 3B-4B local LLM models
    #[arg(long)]
    allow_high_memory: bool,

    /// Run a head-to-head Tier A (NLLB-200) vs Tier B (Local LLM) Turkish/multilingual benchmark and exit
    #[arg(long)]
    benchmark: bool,

    /// Translate live speech into English natively inside Whisper (without NLLB/LLM)
    #[arg(long)]
    translate: bool,

    /// Use the zero-model audio-reactive demo captions instead of Whisper
    #[arg(long)]
    demo: bool,

    /// Optional local path to Silero VAD GGML model (auto-downloaded by default)
    #[arg(long)]
    vad_model: Option<PathBuf>,

    /// Disable Silero VAD and use fixed-size audio chunks instead
    #[arg(long)]
    no_vad: bool,

    /// Run in zero-RAM on-demand background service mode (~5 MB idle RAM; loads models only when
    /// VLC requests a stream and automatically unloads them after playback stops)
    #[arg(long)]
    service: bool,

    /// Seconds of inactivity (with 0 active VLC streams) before unloading AI models from RAM/VRAM
    /// (defaults to 180s in `--service` mode, 0 = disabled otherwise)
    #[arg(long)]
    idle_unload_secs: Option<u64>,

    /// One-step cross-platform install: installs binary, ffmpeg, Core Speech AI, VLC extension, and login background service
    #[arg(long)]
    install: bool,

    /// Skip pre-downloading the ~182 MB Core Speech AI models during `--install` (they will still auto-download inside VLC)
    #[arg(long)]
    skip_model_prefetch: bool,

    /// Optional translation model to pre-download during `--install` (`nllb`, `translategemma-4b`, or `gemma3-1b`)
    #[arg(long)]
    prefetch_translator: Option<String>,

    /// Preferred subtitle languages for `--install`, up to 3 (e.g. `en,tr,es`); asked when not given
    #[arg(long)]
    subtitle_langs: Option<String>,

    /// Optional progress status file (`PCT\tTITLE\tDETAIL`) updated live during `--install` for GUI installer wrappers
    #[arg(long)]
    progress_file: Option<PathBuf>,

    /// Stop background service and cleanly remove VLC extension + installed binary
    #[arg(long)]
    uninstall: bool,

    /// Install ONLY the VLC Lua extension into your user VLC directory and exit
    #[arg(long)]
    install_vlc_lua: bool,
}

struct LoadedAsr {
    transcriber: Arc<dyn Transcriber>,
    vad_path: Option<PathBuf>,
    uses_gpu: bool,
    model_label: String,
}

/// On-demand Whisper + Silero VAD manager that supports dynamic Single-GPU-Owner switching
/// (automatically reloading Whisper on CPU whenever a `wgpu` GPU LLM is requested from VLC)
/// and full memory unload when VLC goes idle.
struct LazyAsr {
    demo: bool,
    model_spec: String,
    whisper_lang: Option<String>,
    translate: bool,
    no_vad: bool,
    vad_override: Option<PathBuf>,
    slot: AsyncMutex<Option<LoadedAsr>>,
    loaded: AtomicBool,
    uses_gpu: AtomicBool,
}

impl LazyAsr {
    fn new(
        demo: bool,
        model_spec: String,
        whisper_lang: Option<String>,
        translate: bool,
        no_vad: bool,
        vad_override: Option<PathBuf>,
    ) -> Self {
        Self {
            demo,
            model_spec,
            whisper_lang,
            translate,
            no_vad,
            vad_override,
            slot: AsyncMutex::new(None),
            loaded: AtomicBool::new(false),
            uses_gpu: AtomicBool::new(false),
        }
    }

    /// Acquire Whisper + Silero VAD, ensuring `use_gpu` never conflicts with an active `wgpu` LLM.
    async fn get_or_load(
        &self,
        want_gpu: bool,
        active_streams: usize,
    ) -> Result<(Arc<dyn Transcriber>, Option<PathBuf>, String)> {
        if self.demo {
            return Ok((Arc::new(DemoTranscriber), None, "none".to_string()));
        }

        let mut guard = self.slot.lock().await;
        if let Some(ref cur) = *guard {
            if cur.uses_gpu == want_gpu {
                return Ok((
                    Arc::clone(&cur.transcriber),
                    cur.vad_path.clone(),
                    cur.model_label.clone(),
                ));
            }
            // If we need to switch Whisper from GPU -> CPU so `wgpu` LLM can safely own the GPU:
            if cur.uses_gpu && !want_gpu {
                if active_streams > 0 {
                    anyhow::bail!(
                        "cannot switch to GPU LLM while another stream is actively using GPU Whisper; stop the current stream first"
                    );
                }
                tracing::info!(
                    "switching Whisper from GPU -> CPU so wgpu LLM owns the GPU exclusively"
                );
                *guard = None;
                self.loaded.store(false, Ordering::Release);
                self.uses_gpu.store(false, Ordering::Release);
            } else {
                // Current Whisper is already on CPU (`cur.uses_gpu == false`), which is safe for both NLLB and LLM;
                // if idle (`active_streams == 0`) and `want_gpu`, upgrade back to GPU Whisper for faster NLLB mode!
                if active_streams == 0 && want_gpu {
                    *guard = None;
                    self.loaded.store(false, Ordering::Release);
                } else {
                    return Ok((
                        Arc::clone(&cur.transcriber),
                        cur.vad_path.clone(),
                        cur.model_label.clone(),
                    ));
                }
            }
        }

        transcriber::check_cpu_support()?;
        let model_path = ensure_model_ready(&self.model_spec).await?;
        let vad_path = if self.no_vad {
            None
        } else {
            Some(ensure_vad_model_ready(self.vad_override.as_deref()).await?)
        };
        let model_label = model_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&self.model_spec)
            .to_string();
        let lang = self.whisper_lang.clone();
        let translate = self.translate;
        set_model_stage("Initializing Speech Engine", &self.model_spec);
        let whisper = tokio::task::spawn_blocking(move || {
            WhisperRsTranscriber::load(&model_path, lang, translate, want_gpu)
        })
        .await??;
        let arc: Arc<dyn Transcriber> = Arc::new(whisper);
        *guard = Some(LoadedAsr {
            transcriber: Arc::clone(&arc),
            vad_path: vad_path.clone(),
            uses_gpu: want_gpu,
            model_label: model_label.clone(),
        });
        self.loaded.store(true, Ordering::Release);
        self.uses_gpu.store(want_gpu, Ordering::Release);
        Ok((arc, vad_path, model_label))
    }

    async fn unload(&self) -> bool {
        let mut guard = self.slot.lock().await;
        let was_loaded = guard.take().is_some();
        self.loaded.store(false, Ordering::Release);
        self.uses_gpu.store(false, Ordering::Release);
        if was_loaded {
            tracing::info!("unloaded idle Whisper + VAD models from RAM");
        }
        was_loaded
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }

    fn uses_gpu(&self) -> bool {
        self.uses_gpu.load(Ordering::Acquire)
    }
}

struct ActivityTracker {
    active_streams: AtomicUsize,
    last_activity_epoch_secs: AtomicU64,
}

impl ActivityTracker {
    fn new() -> Self {
        Self {
            active_streams: AtomicUsize::new(0),
            last_activity_epoch_secs: AtomicU64::new(now_epoch_secs()),
        }
    }

    fn touch(&self) {
        self.last_activity_epoch_secs
            .store(now_epoch_secs(), Ordering::Release);
    }

    fn active(&self) -> usize {
        self.active_streams.load(Ordering::Acquire)
    }

    fn idle_secs(&self) -> u64 {
        now_epoch_secs().saturating_sub(self.last_activity_epoch_secs.load(Ordering::Acquire))
    }
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Most streams the service runs at once. Each one holds Whisper, ffmpeg and a delay buffer, so a
/// few is plenty for one person; more requests get `503` instead of exhausting RAM or the GPU.
const MAX_CONCURRENT_STREAMS: usize = 3;
/// Longest subtitle delay a request may ask for. The delay is buffered video, so it bounds RAM.
const MAX_DELAY_MS: u64 = 60_000;
/// Longest `/test.*` pattern a request may ask for, in seconds.
const MAX_TEST_DURATION_SECS: u64 = 3_600;

/// One running stream. It is taken when the request arrives, before any model or GPU decision,
/// so every later stream sees it in `active_streams`; it is given back when the response body is
/// dropped (VLC stops or disconnects) or when setup fails.
struct StreamLease {
    tracker: Arc<ActivityTracker>,
    _permit: OwnedSemaphorePermit,
}

impl StreamLease {
    fn acquire(state: &AppState) -> Result<Self, Response> {
        let permit = Arc::clone(&state.stream_slots).try_acquire_owned().map_err(|_| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                format!("busy: at most {MAX_CONCURRENT_STREAMS} streams can run at once; stop one first"),
            )
                .into_response()
        })?;
        state.activity.active_streams.fetch_add(1, Ordering::AcqRel);
        state.activity.touch();
        Ok(Self { tracker: Arc::clone(&state.activity), _permit: permit })
    }

    /// Streams running besides this one.
    fn others(&self) -> usize {
        self.tracker.active().saturating_sub(1)
    }
}

impl Drop for StreamLease {
    fn drop(&mut self) {
        self.tracker.active_streams.fetch_sub(1, Ordering::AcqRel);
        self.tracker.touch();
    }
}

/// The HTTP response body stream, holding its `StreamLease` until VLC stops playback or closes
/// the connection.
struct LeasedStream<S> {
    inner: S,
    _lease: StreamLease,
}

impl<S> LeasedStream<S> {
    fn new(inner: S, lease: StreamLease) -> Self {
        Self { inner, _lease: lease }
    }
}

impl<S: Stream<Item = Result<Bytes>> + Unpin> Stream for LeasedStream<S> {
    type Item = Result<Bytes>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

#[derive(Clone)]
struct AppState {
    base_config: PipelineConfig,
    ffmpeg_override: AsyncMutexRef,
    asr: Arc<LazyAsr>,
    nllb_translator: Arc<LazyTranslator>,
    llm_translator: Arc<LazyLlmTranslator>,
    activity: Arc<ActivityTracker>,
    stream_slots: Arc<Semaphore>,
    /// Model loading for new streams runs one at a time, so two streams never both decide
    /// who owns the GPU from the same stale picture.
    load_lock: Arc<AsyncMutex<()>>,
    default_translator_kind: String,
    service_mode: bool,
    backend_name: &'static str,
    model_spec: String,
}

type AsyncMutexRef = Arc<AsyncMutex<Option<String>>>;

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    service_mode: bool,
    active_streams: usize,
    backend: &'static str,
    model: String,
    whisper_loaded: bool,
    vad: bool,
    translator: String,
    nllb_loaded: bool,
    llm_loaded: bool,
    setup_active: bool,
    setup_status: Option<String>,
    cached_models: CachedModelsStatus,
    default_tracks: Vec<String>,
    delay_ms: u64,
    /// Subtitle languages picked during setup ("en,tr,es"); the VLC extension starts with these.
    preferred_langs: String,
}

#[derive(Serialize)]
struct LanguageItem {
    code: &'static str,
    name: &'static str,
    nllb: &'static str,
}

#[derive(Deserialize)]
struct StreamQuery {
    url: String,
    delay_ms: Option<u64>,
    realtime: Option<bool>,
    /// Comma-separated subtitle tracks injected into VLC's Subtitles menu (e.g. "orig,en,tr,es")
    langs: Option<String>,
    /// Legacy alias for track language tag
    lang: Option<String>,
    /// Source audio language (e.g. auto, de, it, en, tr, ja)
    src_lang: Option<String>,
    /// Legacy single-track target subtitle language (e.g. same, es, tr, en, de, fr, ar, ja)
    target_lang: Option<String>,
    /// Translation engine override per stream (`nllb` for Tier A or `llm` for Tier B)
    translator: Option<String>,
    /// Optional LLM model override per stream (`translategemma-4b`, `gemma3-1b`, `gemma3-4b`, etc.)
    llm_model: Option<String>,
    /// Video files: which audio track to play and subtitle, counted from 1 (default: ffmpeg's choice)
    audio_track: Option<usize>,
}

#[derive(Deserialize)]
struct TestQuery {
    delay_ms: Option<u64>,
    duration: Option<u64>,
}

/// True when Windows opened a console just for this program and it got no arguments.
#[cfg(windows)]
fn started_from_explorer() -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
    }
    let mut pids = [0u32; 2];
    // SAFETY: the buffer holds the two entries its length announces.
    let attached = unsafe { GetConsoleProcessList(pids.as_mut_ptr(), 2) };
    std::env::args_os().len() == 1 && attached == 1
}

#[cfg(not(windows))]
fn started_from_explorer() -> bool {
    false
}

fn wait_for_enter() {
    println!("\nPress Enter to close this window.");
    let _ = std::io::stdin().read_line(&mut String::new());
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,whisper_rs=warn")),
        )
        .init();

    let mut cli = Cli::parse();

    // Double-clicked in Explorer: people expect the downloaded program to set itself up, and the
    // window would close before they could read anything.
    let double_clicked = started_from_explorer();
    if double_clicked {
        cli.install = true;
    }

    if cli.install {
        let opts = InstallOptions {
            port: cli.port,
            whisper_model: cli.model.clone(),
            skip_model_prefetch: cli.skip_model_prefetch,
            prefetch_translator: cli.prefetch_translator.clone(),
            progress_file: cli.progress_file.clone(),
            preferred_langs: cli.subtitle_langs.clone(),
        };
        if let Err(err) = run_full_install(LUA_EXTENSION_SOURCE, opts).await {
            installer::write_setup_message(&format!("{err:#}"));
            if double_clicked {
                println!("\nSetup did not finish: {err:#}");
                wait_for_enter();
            }
            return Err(err);
        }
        if double_clicked {
            wait_for_enter();
        }
        return Ok(());
    }

    if cli.uninstall {
        run_full_uninstall()?;
        return Ok(());
    }

    if cli.install_vlc_lua {
        let paths = install_vlc_lua_only(LUA_EXTENSION_SOURCE)?;
        for p in paths {
            println!("Installed VLC Lua extension to: {}", p.display());
        }
        println!(
            "Restart VLC, then open: VLC -> Extensions -> Live AI Subtitles (macOS) or View -> Live AI Subtitles (Windows/Linux)."
        );
        return Ok(());
    }

    if cli.benchmark {
        run_translator_benchmark(cli.nllb_dir, cli.llm_model, cli.allow_high_memory).await?;
        return Ok(());
    }

    let default_translator_kind = if cli.translator.eq_ignore_ascii_case("llm") {
        "llm".to_string()
    } else {
        "nllb".to_string()
    };

    let default_src_lang = to_whisper_code(&cli.whisper_lang);
    let default_tracks = if let Some(ref tgt) = cli.target_lang {
        parse_subtitle_tracks(tgt, default_src_lang.as_deref())
    } else if cli.demo {
        vec![SubtitleTrackConfig {
            target_lang: None,
            iso639_2: to_iso639_2(&cli.language),
            name: "Live AI Subtitles".to_string(),
        }]
    } else {
        parse_subtitle_tracks(&cli.langs, default_src_lang.as_deref())
    };

    let asr = Arc::new(LazyAsr::new(
        cli.demo,
        cli.model.clone(),
        default_src_lang.clone(),
        cli.translate,
        cli.no_vad,
        cli.vad_model.clone(),
    ));
    let nllb_translator = Arc::new(LazyTranslator::new(cli.nllb_dir));
    let llm_translator = Arc::new(LazyLlmTranslator::new(cli.llm_model, cli.allow_high_memory));
    let activity = Arc::new(ActivityTracker::new());

    // Fast non-blocking ffmpeg discovery at startup (auto-downloads on first stream if missing).
    let initial_ffmpeg = find_existing_ffmpeg(&cli.ffmpeg);

    // In direct CLI mode (not `--service`), pre-warm models eagerly for instant first stream;
    // in `--service` mode, stay at ~5 MB RAM & 0 MB GPU until VLC actually opens a stream!
    if !cli.service {
        let want_whisper_gpu = gpu_shared_by_whisper_and_llm() || default_translator_kind != "llm";
        let _ = asr.get_or_load(want_whisper_gpu, 0).await?;
        if default_tracks.iter().any(|t| t.target_lang.is_some()) {
            if default_translator_kind == "llm" {
                let _ = llm_translator.get_or_load().await?;
            } else {
                let _ = nllb_translator.get_or_load().await?;
            }
        }
        clear_model_progress();
    } else {
        tracing::info!(
            "running in on-demand --service mode (~5 MB idle RAM; AI models load only when VLC requests a stream)"
        );
    }

    let idle_unload_secs = cli
        .idle_unload_secs
        .unwrap_or(if cli.service { 180 } else { 0 });
    if idle_unload_secs > 0 {
        let asr_bg = Arc::clone(&asr);
        let nllb_bg = Arc::clone(&nllb_translator);
        let llm_bg = Arc::clone(&llm_translator);
        let act_bg = Arc::clone(&activity);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(15));
            loop {
                ticker.tick().await;
                if act_bg.active() == 0 && act_bg.idle_secs() >= idle_unload_secs {
                    if asr_bg.is_loaded() || nllb_bg.is_loaded() || llm_bg.is_loaded() {
                        llm_bg.unload().await;
                        nllb_bg.unload().await;
                        asr_bg.unload().await;
                    }
                }
            }
        });
    }

    let backend_name = if cli.demo { "demo" } else { "whisper-rs" };
    let state = AppState {
        base_config: PipelineConfig {
            ffmpeg_bin: initial_ffmpeg.clone().unwrap_or_else(|| cli.ffmpeg.clone()),
            delay_ms: cli.delay_ms.min(MAX_DELAY_MS),
            audio_chunk_ms: cli.chunk_ms,
            src_lang: default_src_lang,
            subtitle_tracks: default_tracks,
            vad_model_path: None,
            audio_track: None,
            all_audio_tracks: false,
        },
        ffmpeg_override: Arc::new(AsyncMutex::new(initial_ffmpeg)),
        asr,
        nllb_translator,
        llm_translator,
        activity,
        stream_slots: Arc::new(Semaphore::new(MAX_CONCURRENT_STREAMS)),
        load_lock: Arc::new(AsyncMutex::new(())),
        default_translator_kind,
        service_mode: cli.service,
        backend_name,
        model_spec: cli.model,
    };

    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/languages", get(languages_handler))
        .route("/stream.mp4", get(stream_mp4_handler))
        .route("/test.mp4", get(test_mp4_handler))
        .route("/stream.mkv", get(stream_mkv_handler))
        .route("/test.mkv", get(test_mkv_handler))
        .layer(middleware::from_fn(local_client_guard))
        .with_state(state);

    let addr = SocketAddr::from(([127, 0, 0, 1], cli.port));
    tracing::info!("vlc-live-subs listening on http://{addr}");
    tracing::info!("quick VLC test URL: http://{addr}/test.mp4");

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        service_mode: state.service_mode,
        active_streams: state.activity.active(),
        backend: state.backend_name,
        model: state.model_spec.clone(),
        whisper_loaded: state.asr.is_loaded(),
        vad: !state.asr.no_vad,
        translator: state.default_translator_kind.clone(),
        nllb_loaded: state.nllb_translator.is_loaded(),
        llm_loaded: state.llm_translator.is_loaded(),
        setup_active: {
            let (active, _) = current_progress_snapshot();
            active
        },
        setup_status: {
            let (_, banner) = current_progress_snapshot();
            banner
        },
        cached_models: check_cached_models(&state.model_spec),
        default_tracks: state
            .base_config
            .subtitle_tracks
            .iter()
            .map(|t| t.name.clone())
            .collect(),
        delay_ms: state.base_config.delay_ms,
        preferred_langs: installer::load_preferred_langs()
            .unwrap_or_else(|| installer::DEFAULT_PREFERRED_LANGS.to_string()),
    })
}

async fn languages_handler() -> Json<Vec<LanguageItem>> {
    Json(
        LANGUAGES
            .iter()
            .map(|l| LanguageItem {
                code: l.code,
                name: l.name,
                nllb: l.nllb,
            })
            .collect(),
    )
}

/// Parse a comma-separated track spec like `"orig,en,tr,es"` into ordered `SubtitleTrackConfig`s.
fn parse_subtitle_tracks(spec: &str, src_lang: Option<&str>) -> Vec<SubtitleTrackConfig> {
    let mut tracks = Vec::new();
    let mut seen: Vec<String> = Vec::new();

    for raw in spec.split(',') {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        let lower = token.to_ascii_lowercase();
        let is_orig = matches!(
            lower.as_str(),
            "orig" | "original" | "same" | "source" | "none" | "auto"
        );
        let dedup_key = if is_orig {
            "__orig__".to_string()
        } else {
            to_iso639_2(token)
        };
        if seen.contains(&dedup_key) {
            continue;
        }
        seen.push(dedup_key);

        if is_orig {
            let (iso, name) = match src_lang {
                Some(src) => (
                    to_iso639_2(src),
                    format!("Live AI (Original - {})", display_name(src)),
                ),
                None => ("und".to_string(), "Live AI (Original - as spoken)".to_string()),
            };
            tracks.push(SubtitleTrackConfig {
                target_lang: None,
                iso639_2: iso,
                name,
            });
        } else {
            tracks.push(SubtitleTrackConfig {
                target_lang: Some(token.to_string()),
                iso639_2: to_iso639_2(token),
                name: format!("Live AI ({})", display_name(token)),
            });
        }
    }

    if tracks.is_empty() {
        tracks.push(SubtitleTrackConfig {
            target_lang: None,
            iso639_2: src_lang.map(to_iso639_2).unwrap_or_else(|| "und".to_string()),
            name: "Live AI (Original - as spoken)".to_string(),
        });
    }
    tracks
}

async fn resolve_ffmpeg_for_stream(state: &AppState) -> Result<String> {
    let mut guard = state.ffmpeg_override.lock().await;
    if let Some(ref cached) = *guard {
        return Ok(cached.clone());
    }
    let resolved = ensure_ffmpeg_ready(&state.base_config.ffmpeg_bin).await?;
    *guard = Some(resolved.clone());
    Ok(resolved)
}

/// Whether Whisper may stay on the GPU while the `wgpu` LLM uses it too. On Apple Silicon the GPU
/// shares the machine's memory and Metal runs both side by side, so Whisper keeps its GPU speed
/// (several times faster than the CPU) instead of being moved to 4 CPU threads, which cannot keep
/// up with live speech. Elsewhere a discrete GPU's own memory may not hold both, so Whisper still
/// moves to the CPU while an LLM is loaded.
fn gpu_shared_by_whisper_and_llm() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
}

async fn load_ai_bundle_for_stream(
    state: AppState,
    needs_translator: bool,
    use_llm: bool,
    llm_model_override: Option<String>,
    active_before_start: usize,
) -> Result<LoadedAiBundle> {
    let _one_at_a_time = state.load_lock.clone().lock_owned().await;
    // Dynamic Single-GPU-Owner switching:
    // - When LLM is requested, Whisper runs on CPU (`want_whisper_gpu = false`) so `wgpu` owns GPU exclusively.
    // - When NLLB is requested (and no other stream is active), unload any idle GPU LLM first so Whisper can use GPU!
    if !use_llm && state.llm_translator.is_loaded() && active_before_start == 0 {
        state.llm_translator.unload().await;
    }
    let want_whisper_gpu =
        gpu_shared_by_whisper_and_llm() || (!use_llm && !state.llm_translator.is_loaded());
    let (transcriber, vad_path, _) = state
        .asr
        .get_or_load(want_whisper_gpu, active_before_start)
        .await?;

    let translator: Option<Arc<dyn SubtitleTranslator>> = if needs_translator {
        if use_llm {
            if state.asr.uses_gpu() && !gpu_shared_by_whisper_and_llm() {
                anyhow::bail!(
                    "refusing to activate GPU LLM while Whisper currently owns the GPU; stop the active stream first"
                );
            }
            match state
                .llm_translator
                .get_or_load_model(llm_model_override.as_deref(), active_before_start)
                .await
            {
                Ok(llm) => Some(llm as Arc<dyn SubtitleTranslator>),
                Err(err) => {
                    // No usable GPU, not enough memory, or another stream holds a different
                    // model: translate with NLLB on the CPU rather than show no subtitles.
                    tracing::warn!("LLM translator unavailable, using NLLB instead: {err:#}");
                    let nllb = state.nllb_translator.get_or_load().await?;
                    set_model_error(&format!("{NOT_AN_ERROR}Using the NLLB engine instead: {err}"));
                    return Ok(LoadedAiBundle {
                        transcriber,
                        vad_model_path: vad_path,
                        translator: Some(nllb as Arc<dyn SubtitleTranslator>),
                    });
                }
            }
        } else {
            let nllb = state.nllb_translator.get_or_load().await?;
            Some(nllb as Arc<dyn SubtitleTranslator>)
        }
    } else {
        None
    };

    clear_model_progress();
    Ok(LoadedAiBundle {
        transcriber,
        vad_model_path: vad_path,
        translator,
    })
}

async fn prepare_stream_config(
    state: &AppState,
    q: &StreamQuery,
    others_active: usize,
) -> Result<(PipelineConfig, PipelineAiInit)> {
    state.activity.touch();
    let mut cfg = state.base_config.clone();
    cfg.ffmpeg_bin = resolve_ffmpeg_for_stream(state).await?;

    if let Some(d) = q.delay_ms {
        cfg.delay_ms = d.min(MAX_DELAY_MS);
    }
    if let Some(ref src) = q.src_lang {
        cfg.src_lang = to_whisper_code(src);
    }

    if let Some(ref langs_spec) = q.langs {
        if !langs_spec.trim().is_empty() {
            cfg.subtitle_tracks = parse_subtitle_tracks(langs_spec, cfg.src_lang.as_deref());
        }
    } else if let Some(ref tgt) = q.target_lang {
        cfg.subtitle_tracks = parse_subtitle_tracks(tgt, cfg.src_lang.as_deref());
    } else if let Some(ref lang) = q.lang {
        if let Some(first) = cfg.subtitle_tracks.first_mut() {
            first.iso639_2 = to_iso639_2(lang);
        }
    } else if q.src_lang.is_some() {
        for track in &mut cfg.subtitle_tracks {
            if track.target_lang.is_none() {
                if let Some(ref src) = cfg.src_lang {
                    track.iso639_2 = to_iso639_2(src);
                    track.name = format!("Live AI (Original - {})", display_name(src));
                } else {
                    track.iso639_2 = "und".to_string();
                    track.name = "Live AI (Original - as spoken)".to_string();
                }
            }
        }
    }

    let needs_translator = cfg.subtitle_tracks.iter().any(|t| t.target_lang.is_some());
    let kind = q
        .translator
        .as_deref()
        .unwrap_or(&state.default_translator_kind);
    let use_llm = needs_translator && kind.eq_ignore_ascii_case("llm");
    let active_now = others_active;
    let llm_model_override = q.llm_model.clone();
    let state_bg = state.clone();

    // Spawn model download / GPU initialization asynchronously so FFmpeg immediately begins
    // streaming smooth video to VLC (zero HTTP timeout!) while on-screen subtitles show live `%`!
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let res = load_ai_bundle_for_stream(
            state_bg,
            needs_translator,
            use_llm,
            llm_model_override,
            active_now,
        )
        .await;
        if let Err(ref err) = res {
            set_model_error(&format!("{err}"));
        }
        let _ = tx.send(res);
    });

    Ok((cfg, PipelineAiInit::Loading(rx)))
}

/// Check a stream request before anything starts: a source VLC can play, and a built-in LLM name.
fn validate_stream_query(q: &StreamQuery) -> Result<String, Response> {
    let url = validate_source_url(&q.url).map_err(|msg| (StatusCode::BAD_REQUEST, msg).into_response())?;
    if let Some(ref m) = q.llm_model {
        let m = m.trim();
        let local_gguf = m.to_ascii_lowercase().ends_with(".gguf") && std::path::Path::new(m).is_file();
        if !m.is_empty() && !models::is_llm_alias(m) && !local_gguf {
            return Err((
                StatusCode::BAD_REQUEST,
                "llm_model must be a built-in model name (gemma3-1b, gemma3-4b, translategemma-4b, qwen2.5-3b, qwen3-4b) or a local .gguf file",
            )
                .into_response());
        }
    }
    Ok(url)
}

async fn start_url_stream(state: AppState, q: StreamQuery, mkv: bool) -> Response {
    let url = match validate_stream_query(&q) {
        Ok(url) => url,
        Err(resp) => return resp,
    };
    let lease = match StreamLease::acquire(&state) {
        Ok(lease) => lease,
        Err(resp) => return resp,
    };
    let (mut cfg, ai_init) = match prepare_stream_config(&state, &q, lease.others()).await {
        Ok(pair) => pair,
        Err(err) => {
            tracing::error!("failed to prepare stream pipeline: {err:#}");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("pipeline error: {err:#}"),
            )
                .into_response();
        }
    };

    // Only for files on this computer: a web stream numbers its tracks in its own way.
    if !url.contains("://") {
        cfg.audio_track = q.audio_track;
        pipeline::resolve_audio_tracks(&mut cfg, &url).await;
    }

    let source = SourceSpec::Url {
        url,
        realtime: q.realtime.unwrap_or(false),
    };
    if mkv {
        build_mkv_response(source, cfg, ai_init, lease).await
    } else {
        build_fmp4_response(source, cfg, ai_init, lease).await
    }
}

async fn start_test_stream(state: AppState, q: TestQuery, mkv: bool) -> Response {
    let lease = match StreamLease::acquire(&state) {
        Ok(lease) => lease,
        Err(resp) => return resp,
    };
    let mut cfg = state.base_config.clone();
    match resolve_ffmpeg_for_stream(&state).await {
        Ok(ff) => cfg.ffmpeg_bin = ff,
        Err(err) => {
            return (StatusCode::INTERNAL_SERVER_ERROR, format!("ffmpeg error: {err:#}"))
                .into_response();
        }
    }
    if let Some(d) = q.delay_ms {
        cfg.delay_ms = d.min(MAX_DELAY_MS);
    }
    let others = lease.others();
    let state_bg = state.clone();
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let res = load_ai_bundle_for_stream(state_bg, false, false, None, others).await;
        if let Err(ref err) = res {
            set_model_error(&format!("{err}"));
        }
        let _ = tx.send(res);
    });

    let source = SourceSpec::TestPattern {
        duration_secs: q.duration.map(|d| d.clamp(1, MAX_TEST_DURATION_SECS)),
    };
    let ai_init = PipelineAiInit::Loading(rx);
    if mkv {
        build_mkv_response(source, cfg, ai_init, lease).await
    } else {
        build_fmp4_response(source, cfg, ai_init, lease).await
    }
}

async fn stream_mp4_handler(State(state): State<AppState>, Query(q): Query<StreamQuery>) -> Response {
    start_url_stream(state, q, false).await
}

async fn stream_mkv_handler(State(state): State<AppState>, Query(q): Query<StreamQuery>) -> Response {
    start_url_stream(state, q, true).await
}

async fn test_mp4_handler(State(state): State<AppState>, Query(q): Query<TestQuery>) -> Response {
    start_test_stream(state, q, false).await
}

async fn test_mkv_handler(State(state): State<AppState>, Query(q): Query<TestQuery>) -> Response {
    start_test_stream(state, q, true).await
}

async fn build_fmp4_response(
    source: SourceSpec,
    cfg: PipelineConfig,
    ai_init: PipelineAiInit,
    lease: StreamLease,
) -> Response {
    match start_fmp4_proxy(source, cfg, ai_init).await {
        Ok(rx) => {
            let stream = LeasedStream::new(ReceiverStream::new(rx), lease);
            let body = Body::from_stream(stream);
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "video/mp4")
                .header(header::CACHE_CONTROL, "no-store")
                .body(body)
                .unwrap()
        }
        Err(err) => {
            tracing::error!("failed to start fMP4 proxy: {err:#}");
            (StatusCode::INTERNAL_SERVER_ERROR, format!("proxy error: {err:#}")).into_response()
        }
    }
}

async fn build_mkv_response(
    source: SourceSpec,
    cfg: PipelineConfig,
    ai_init: PipelineAiInit,
    lease: StreamLease,
) -> Response {
    match start_mkv_proxy(source, cfg, ai_init).await {
        Ok(rx) => {
            let stream = LeasedStream::new(ReceiverStream::new(rx), lease);
            let body = Body::from_stream(stream);
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "video/x-matroska")
                .header(header::CACHE_CONTROL, "no-store")
                .body(body)
                .unwrap()
        }
        Err(err) => {
            tracing::error!("failed to start proxy: {err:#}");
            (StatusCode::INTERNAL_SERVER_ERROR, format!("proxy error: {err:#}")).into_response()
        }
    }
}

/// Head-to-head benchmark comparing Tier A (NLLB-200) vs Tier B (Context-Aware Local wgpu LLM)
/// on real broadcast lines, idioms, and German/English -> Turkish & multi-track translation.
async fn run_translator_benchmark(
    nllb_dir: Option<PathBuf>,
    llm_model: String,
    allow_high_memory: bool,
) -> Result<()> {
    println!("=== Loading Tier A (NLLB-200 INT8) & Tier B ({llm_model}) ===");
    let nllb_loader = LazyTranslator::new(nllb_dir);
    let llm_loader = LazyLlmTranslator::new(llm_model, allow_high_memory);

    let nllb = nllb_loader.get_or_load().await?;
    let llm = llm_loader.get_or_load().await?;

    struct BenchCase {
        label: &'static str,
        src_lang: &'static str,
        context: &'static [&'static str],
        text: &'static str,
    }

    let cases = [
        BenchCase {
            label: "Idiom: Made in Germany",
            src_lang: "en",
            context: &["We are looking at German manufacturing exports today."],
            text: "Made in Germany.",
        },
        BenchCase {
            label: "Context: Space station (from live DW News)",
            src_lang: "en",
            context: &[
                "Now China has launched its Shenzhou spacecraft.",
                "Mohammed Zeeshan Ali flew alongside two Chinese astronauts.",
            ],
            text: "Bound for China's space station.",
        },
        BenchCase {
            label: "Idiom: Throw in the towel",
            src_lang: "en",
            context: &["The talks between the two sides dragged on for months."],
            text: "He finally threw in the towel after years of negotiations.",
        },
        BenchCase {
            label: "Idiom: Rocket science",
            src_lang: "en",
            context: &["Cutting emissions is actually pretty straightforward."],
            text: "It's not rocket science, we just need to invest in clean energy.",
        },
        BenchCase {
            label: "DE->TR SOV sentence",
            src_lang: "de",
            context: &["Heute gab es eine wichtige Abstimmung im Bundestag."],
            text: "Die Bundesregierung hat heute in Berlin ein neues Gesetz für erneuerbare Energien beschlossen.",
        },
        BenchCase {
            label: "DE->TR Idiom: Kurs halten",
            src_lang: "de",
            context: &["Die Opposition fordert einen sofortigen Kurswechsel in der Wirtschaftspolitik."],
            text: "Trotz der Kritik hält der Kanzler an seinem Kurs fest.",
        },
    ];

    println!("\n================ SINGLE-TARGET BENCHMARK (-> Turkish) ================\n");
    let single_target = vec![Some("tr".to_string())];
    let mut nllb_total_ms = 0u128;
    let mut llm_total_ms = 0u128;

    for (i, case) in cases.iter().enumerate() {
        let ctx: Vec<String> = case.context.iter().map(|s| s.to_string()).collect();

        let t0 = Instant::now();
        let a_res = nllb
            .translate_with_context(case.text, case.src_lang, &single_target, &ctx)
            .await?;
        let a_ms = t0.elapsed().as_millis();
        nllb_total_ms += a_ms;

        let t1 = Instant::now();
        let b_res = llm
            .translate_with_context(case.text, case.src_lang, &single_target, &ctx)
            .await?;
        let b_ms = t1.elapsed().as_millis();
        llm_total_ms += b_ms;

        println!("[{}] {} ({})", i + 1, case.label, case.src_lang);
        println!("  SRC:    {}", case.text);
        println!("  Tier A (NLLB, {:>4} ms): {}", a_ms, a_res[0]);
        println!("  Tier B (LLM,  {:>4} ms): {}\n", b_ms, b_res[0]);
    }

    println!(
        "Single-target average: Tier A (NLLB) = {} ms | Tier B ({}) = {} ms",
        nllb_total_ms / cases.len() as u128,
        llm.model_label(),
        llm_total_ms / cases.len() as u128
    );

    println!("\n================ MULTI-TRACK BENCHMARK (orig + TR + ES + DE) ================\n");
    let multi_targets = vec![
        None,
        Some("tr".to_string()),
        Some("es".to_string()),
        Some("de".to_string()),
    ];
    let ctx = vec![
        "Now China has launched its Shenzhou spacecraft.".to_string(),
        "Mohammed Zeeshan Ali flew alongside two Chinese astronauts.".to_string(),
    ];
    let line = "Bound for China's space station.";

    let t0 = Instant::now();
    let a_multi = nllb
        .translate_with_context(line, "en", &multi_targets, &ctx)
        .await?;
    let a_ms = t0.elapsed().as_millis();

    let t1 = Instant::now();
    let b_multi = llm
        .translate_with_context(line, "en", &multi_targets, &ctx)
        .await?;
    let b_ms = t1.elapsed().as_millis();

    println!("SRC: {line}");
    println!(
        "Tier A (NLLB, {a_ms} ms): TR=\"{}\" | ES=\"{}\" | DE=\"{}\"",
        a_multi[1], a_multi[2], a_multi[3]
    );
    println!(
        "Tier B (LLM,  {b_ms} ms): TR=\"{}\" | ES=\"{}\" | DE=\"{}\"",
        b_multi[1], b_multi[2], b_multi[3]
    );

    Ok(())
}

/// Stream types ffmpeg can open that VLC users play: everything v1.1.0 accepted.
const STREAM_SCHEMES: &[&str] = &[
    "http", "https", "rtsp", "rtsps", "rtmp", "rtmps", "rtmpt", "rtmpts", "rtmpe", "rtmpte", "srt",
    "udp", "rtp", "tcp", "tls", "mms", "mmsh", "mmst", "ftp", "sftp", "smb", "hls",
];

/// Accept every source v1.1.0 played (web and network streams of any kind, with or without a
/// user name and password, `file://` URIs and local paths), and refuse only what turns ffmpeg
/// against the machine: `concat:`, `subfile:`, `pipe:` and other non-stream protocols, and
/// addresses that make ffmpeg listen on a port for someone else to connect to.
fn validate_source_url(raw: &str) -> Result<String, String> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Err("url is required".to_string());
    }
    if raw.chars().any(|c| c.is_control()) {
        return Err("url contains control characters".to_string());
    }
    let lower = raw.to_ascii_lowercase();
    if lower.starts_with("file://") {
        return Ok(normalize_source_url(raw));
    }
    let Some(scheme) = url_scheme(&lower) else {
        return Ok(raw.to_string()); // a plain local path, as before
    };
    if !STREAM_SCHEMES.contains(&scheme) {
        return Err(format!("`{scheme}:` sources are not supported"));
    }
    let query = lower.split_once('?').map(|(_, q)| q).unwrap_or("");
    if query.contains("listen") || query.contains("mode=listener") {
        return Err("sources that listen for incoming connections are not supported".to_string());
    }
    Ok(raw.to_string())
}

/// The `scheme` of `scheme:...`, or `None` for a plain path (including `C:\...` on Windows).
fn url_scheme(lower: &str) -> Option<&str> {
    let (scheme, _) = lower.split_once(':')?;
    let valid = scheme.len() >= 2
        && scheme.starts_with(|c: char| c.is_ascii_alphabetic())
        && scheme.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'));
    valid.then_some(scheme)
}

/// The service only ever talks to VLC on this machine. Refuse anything a web page could send:
/// - a `Host` other than 127.0.0.1 / localhost / [::1] (blocks DNS rebinding),
/// - any `Origin` header, or `Sec-Fetch-Site` other than `none` (a page's fetch, form or `<video>`),
/// - a non-local `Referer`,
/// - a browser (`Mozilla/…` user agent) asking for a stream without typing it in.
async fn local_client_guard(req: Request, next: Next) -> Response {
    if let Err(why) = check_local_client(req.uri().path(), req.headers()) {
        tracing::warn!(path = %req.uri().path(), "refused request: {why}");
        return (StatusCode::FORBIDDEN, format!("forbidden: {why}")).into_response();
    }
    next.run(req).await
}

fn check_local_client(path: &str, h: &HeaderMap) -> Result<(), &'static str> {
    let text = |name: header::HeaderName| h.get(name).and_then(|v| v.to_str().ok());
    let host = text(header::HOST).ok_or("missing Host header")?;
    if !is_loopback_authority(host) {
        return Err("Host must be 127.0.0.1 or localhost");
    }
    if h.contains_key(header::ORIGIN) {
        return Err("cross-origin requests are not accepted");
    }
    let fetch_site = h.get("sec-fetch-site").and_then(|v| v.to_str().ok());
    if let Some(site) = fetch_site {
        if !site.eq_ignore_ascii_case("none") {
            return Err("requests from web pages are not accepted");
        }
    }
    if let Some(referer) = text(header::REFERER) {
        let authority = referer
            .split_once("://")
            .map(|(_, rest)| rest.split(['/', '?', '#']).next().unwrap_or(""))
            .unwrap_or("");
        if !is_loopback_authority(authority) {
            return Err("requests from web pages are not accepted");
        }
    }
    let is_stream = path != "/health" && path != "/languages";
    let browser = text(header::USER_AGENT).is_some_and(|ua| ua.starts_with("Mozilla/"));
    if is_stream && browser && fetch_site.is_none() {
        return Err("browsers must open stream addresses directly");
    }
    Ok(())
}

/// `127.0.0.1`, `localhost` or `[::1]`, with or without a port.
fn is_loopback_authority(authority: &str) -> bool {
    let a = authority.trim().to_ascii_lowercase();
    let host = if let Some(rest) = a.strip_prefix('[') {
        match rest.split_once(']') {
            Some((inner, tail)) if tail.is_empty() || tail.strip_prefix(':').is_some_and(is_port) => {
                return inner == "::1";
            }
            _ => return false,
        }
    } else {
        match a.split_once(':') {
            Some((h, port)) if is_port(port) => h.to_string(),
            Some(_) => return false,
            None => a.clone(),
        }
    };
    host == "127.0.0.1" || host == "localhost"
}

fn is_port(p: &str) -> bool {
    !p.is_empty() && p.len() <= 5 && p.bytes().all(|b| b.is_ascii_digit())
}

/// Convert `file:///...` URIs from VLC into local paths FFmpeg accepts cleanly across OSes.
fn normalize_source_url(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix("file://") {
        let decoded = percent_decode(rest);
        // On Windows, VLC produces `file:///C:/path/video.mp4` -> strip leading `/` before drive letter.
        if cfg!(windows) && decoded.starts_with('/') && decoded.as_bytes().get(2) == Some(&b':') {
            return decoded[1..].to_string();
        }
        // A shared folder: `file://server/share/video.mp4` is `\\server\share\video.mp4`.
        if cfg!(windows) && !decoded.starts_with('/') && !decoded.is_empty() {
            return format!("//{decoded}");
        }
        return decoded;
    }
    raw.to_string()
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex_str) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex_str, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_urls_accept_everything_v110_played_except_dangerous_forms() {
        for ok in [
            "https://example.com/live/index.m3u8",
            "http://user:pass@iptv.example.com:8080/live/1.ts",
            "rtsp://192.168.1.20:554/stream1",
            "rtmp://live.example.com/app/key",
            "srt://example.com:9000",
            "udp://@239.0.0.1:1234",
            "ftp://example.com/a.mp4",
            "/Users/me/Movies/clip.mkv",
            "C:\\Videos\\clip.mp4",
            "Movies/relative.mp4",
        ] {
            assert!(validate_source_url(ok).is_ok(), "should accept {ok:?}");
        }
        assert_eq!(validate_source_url("file:///tmp/a%20b.mp4").unwrap(), "/tmp/a b.mp4");
        for bad in [
            "concat:/etc/passwd|/etc/hosts",
            "subfile:,start,0,end,10,:/etc/passwd",
            "pipe:0",
            "tcp://0.0.0.0:9999?listen=1",
            "srt://:9000?mode=listener",
            "",
        ] {
            assert!(validate_source_url(bad).is_err(), "should refuse {bad:?}");
        }
    }

    #[test]
    fn only_loopback_hosts_are_accepted() {
        for ok in ["127.0.0.1", "127.0.0.1:8787", "localhost:8787", "LOCALHOST", "[::1]:8787", "[::1]"] {
            assert!(is_loopback_authority(ok), "{ok}");
        }
        for bad in ["evil.com", "127.0.0.1.evil.com", "localhost.evil.com:8787", "[::2]:8787", "127.0.0.1:abc", "0.0.0.0:8787"] {
            assert!(!is_loopback_authority(bad), "{bad}");
        }
    }

    #[test]
    fn web_page_requests_are_refused() {
        let headers = |pairs: &[(&'static str, &str)]| {
            let mut h = HeaderMap::new();
            for (k, v) in pairs {
                h.insert(*k, v.parse().unwrap());
            }
            h
        };
        // VLC itself.
        let vlc = headers(&[("host", "127.0.0.1:8787"), ("user-agent", "VLC/3.0.21 LibVLC/3.0.21")]);
        assert!(check_local_client("/stream.mp4", &vlc).is_ok());
        // DNS rebinding: a page on attacker.com that resolves to 127.0.0.1.
        let rebind = headers(&[("host", "attacker.com:8787"), ("user-agent", "VLC/3.0.21")]);
        assert!(check_local_client("/health", &rebind).is_err());
        // A page's fetch() or form.
        let fetch = headers(&[("host", "127.0.0.1:8787"), ("origin", "https://attacker.com")]);
        assert!(check_local_client("/health", &fetch).is_err());
        // A page's <video src=...> in a modern browser.
        let video = headers(&[
            ("host", "127.0.0.1:8787"),
            ("user-agent", "Mozilla/5.0"),
            ("sec-fetch-site", "cross-site"),
        ]);
        assert!(check_local_client("/stream.mp4", &video).is_err());
        // An older browser without Sec-Fetch headers.
        let old = headers(&[("host", "127.0.0.1:8787"), ("user-agent", "Mozilla/5.0")]);
        assert!(check_local_client("/stream.mp4", &old).is_err());
        let referer = headers(&[("host", "127.0.0.1:8787"), ("referer", "https://attacker.com/x")]);
        assert!(check_local_client("/health", &referer).is_err());
        // The person typing the address into their own browser.
        let typed = headers(&[
            ("host", "127.0.0.1:8787"),
            ("user-agent", "Mozilla/5.0"),
            ("sec-fetch-site", "none"),
        ]);
        assert!(check_local_client("/test.mp4", &typed).is_ok());
    }

    #[test]
    fn parses_and_dedups_multi_track_spec() {
        let tracks = parse_subtitle_tracks("orig, en, tr, es, english, original", Some("de"));
        assert_eq!(tracks.len(), 4);
        assert_eq!(tracks[0].target_lang, None);
        assert_eq!(tracks[0].iso639_2, "deu");
        assert_eq!(tracks[0].name, "Live AI (Original - German)");
        assert_eq!(tracks[1].iso639_2, "eng");
        assert_eq!(tracks[1].name, "Live AI (English)");
        assert_eq!(tracks[2].iso639_2, "tur");
        assert_eq!(tracks[2].name, "Live AI (Turkish)");
        assert_eq!(tracks[3].iso639_2, "spa");
        assert_eq!(tracks[3].name, "Live AI (Spanish)");
    }
}
