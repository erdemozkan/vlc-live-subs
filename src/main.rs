mod ebml;
mod fmp4;
mod gguf;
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
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use axum::Router;
use axum::body::Body;
use axum::extract::{Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::get;
use clap::Parser;
use serde::{Deserialize, Serialize};
use tokio_stream::wrappers::ReceiverStream;
use tracing_subscriber::EnvFilter;

use crate::languages::{LANGUAGES, display_name, to_iso639_2, to_whisper_code};
use crate::llm_translator::LazyLlmTranslator;
use crate::models::{ensure_model_ready, ensure_vad_model_ready};
use crate::pipeline::{
    PipelineConfig, SourceSpec, SubtitleTrackConfig, start_fmp4_proxy, start_mkv_proxy,
};
use crate::transcriber::{DemoTranscriber, Transcriber, WhisperRsTranscriber};
use crate::translator::{LazyTranslator, SubtitleTranslator};

const LUA_EXTENSION_SOURCE: &str = include_str!("../vlc/live_subs.lua");

#[derive(Parser, Debug)]
#[command(
    name = "vlc-live-subs",
    about = "Cross-platform Rust delay-proxy that injects live multilingual Whisper + NLLB-200 subtitles into VLC"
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

    /// Path to ffmpeg binary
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

    /// Default translation engine: `nllb` (Tier A, safe/fast CPU NMT) or `llm` (Tier B, local Metal LLM — runs Whisper on CPU to prevent GPU conflicts)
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

    /// Auto-install the VLC Lua extension into your user VLC directory and exit
    #[arg(long)]
    install_vlc_lua: bool,
}

#[derive(Clone)]
struct AppState {
    config: PipelineConfig,
    transcriber: Arc<dyn Transcriber>,
    nllb_translator: Arc<LazyTranslator>,
    llm_translator: Arc<LazyLlmTranslator>,
    default_translator_kind: String,
    /// True when Whisper owns the Metal GPU; prevents a second Metal framework (`candle`)
    /// from ever running concurrently in the same process.
    whisper_uses_gpu: bool,
    backend_name: &'static str,
    model_name: String,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    backend: &'static str,
    model: String,
    vad: bool,
    translator: String,
    nllb_loaded: bool,
    llm_loaded: bool,
    default_tracks: Vec<String>,
    delay_ms: u64,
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
}

#[derive(Deserialize)]
struct TestQuery {
    delay_ms: Option<u64>,
    duration: Option<u64>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,whisper_rs=warn")),
        )
        .init();

    let cli = Cli::parse();

    if cli.install_vlc_lua {
        install_vlc_lua_extension()?;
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

    // Single-GPU-Owner safety invariant: NEVER run whisper.cpp Metal AND candle Metal
    // concurrently in the same process. When `--translator llm` is selected, run Whisper on CPU.
    let whisper_uses_gpu = default_translator_kind != "llm";

    let (transcriber, backend_name, model_name, vad_model_path): (
        Arc<dyn Transcriber>,
        &'static str,
        String,
        Option<PathBuf>,
    ) = if cli.demo {
        tracing::info!("using built-in audio-reactive demo transcriber (--demo)");
        (Arc::new(DemoTranscriber), "demo", "none".to_string(), None)
    } else {
        let model_path = ensure_model_ready(&cli.model).await?;
        let vad_path = if cli.no_vad {
            None
        } else {
            Some(ensure_vad_model_ready(cli.vad_model.as_deref()).await?)
        };
        let model_label = model_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&cli.model)
            .to_string();
        let lang = to_whisper_code(&cli.whisper_lang);
        let translate = cli.translate;
        let use_gpu = whisper_uses_gpu;
        let whisper = tokio::task::spawn_blocking(move || {
            WhisperRsTranscriber::load(&model_path, lang, translate, use_gpu)
        })
        .await??;
        (Arc::new(whisper), "whisper-rs", model_label, vad_path)
    };

    let nllb_translator = Arc::new(LazyTranslator::new(cli.nllb_dir));
    let llm_translator = Arc::new(LazyLlmTranslator::new(cli.llm_model, cli.allow_high_memory));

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

    if default_tracks.iter().any(|t| t.target_lang.is_some()) {
        // Pre-download & load the active translator eagerly so the first stream starts fast.
        if default_translator_kind == "llm" {
            let _ = llm_translator.get_or_load().await?;
        } else {
            let _ = nllb_translator.get_or_load().await?;
        }
    }

    let state = AppState {
        config: PipelineConfig {
            ffmpeg_bin: cli.ffmpeg,
            delay_ms: cli.delay_ms,
            audio_chunk_ms: cli.chunk_ms,
            src_lang: default_src_lang,
            subtitle_tracks: default_tracks,
            vad_model_path,
        },
        transcriber,
        nllb_translator,
        llm_translator,
        default_translator_kind,
        whisper_uses_gpu,
        backend_name,
        model_name,
    };

    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/languages", get(languages_handler))
        .route("/stream.mp4", get(stream_mp4_handler))
        .route("/test.mp4", get(test_mp4_handler))
        .route("/stream.mkv", get(stream_mkv_handler))
        .route("/test.mkv", get(test_mkv_handler))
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
        backend: state.backend_name,
        model: state.model_name.clone(),
        vad: state.config.vad_model_path.is_some(),
        translator: state.default_translator_kind.clone(),
        nllb_loaded: state.nllb_translator.is_loaded(),
        llm_loaded: state.llm_translator.is_loaded(),
        default_tracks: state
            .config
            .subtitle_tracks
            .iter()
            .map(|t| t.name.clone())
            .collect(),
        delay_ms: state.config.delay_ms,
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
        let is_orig = matches!(lower.as_str(), "orig" | "original" | "same" | "source" | "none" | "auto");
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
                None => ("und".to_string(), "Live AI (Original)".to_string()),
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
            name: "Live AI (Original)".to_string(),
        });
    }
    tracks
}

async fn prepare_stream_config(
    state: &AppState,
    q: &StreamQuery,
) -> Result<(PipelineConfig, Option<Arc<dyn SubtitleTranslator>>)> {
    let mut cfg = state.config.clone();
    if let Some(d) = q.delay_ms {
        cfg.delay_ms = d;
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
        // Refresh the label/tag on any Original track when src_lang was overridden per-request.
        for track in &mut cfg.subtitle_tracks {
            if track.target_lang.is_none() {
                if let Some(ref src) = cfg.src_lang {
                    track.iso639_2 = to_iso639_2(src);
                    track.name = format!("Live AI (Original - {})", display_name(src));
                } else {
                    track.iso639_2 = "und".to_string();
                    track.name = "Live AI (Original)".to_string();
                }
            }
        }
    }

    let needs_translator = cfg.subtitle_tracks.iter().any(|t| t.target_lang.is_some());
    let translator: Option<Arc<dyn SubtitleTranslator>> = if needs_translator {
        let kind = q
            .translator
            .as_deref()
            .unwrap_or(&state.default_translator_kind);
        if kind.eq_ignore_ascii_case("llm") {
            if state.whisper_uses_gpu {
                anyhow::bail!(
                    "refusing to activate Metal LLM while Whisper already owns the Metal GPU \
                     (prevents dual-Metal GPU exhaustion). Restart the proxy with `--translator llm` \
                     so Whisper runs safely on CPU, or use `?translator=nllb`."
                );
            }
            let llm = state.llm_translator.get_or_load().await?;
            Some(llm as Arc<dyn SubtitleTranslator>)
        } else {
            let nllb = state.nllb_translator.get_or_load().await?;
            Some(nllb as Arc<dyn SubtitleTranslator>)
        }
    } else {
        None
    };

    Ok((cfg, translator))
}

async fn stream_mp4_handler(
    State(state): State<AppState>,
    Query(q): Query<StreamQuery>,
) -> Response {
    let (cfg, translator) = match prepare_stream_config(&state, &q).await {
        Ok(pair) => pair,
        Err(err) => {
            tracing::error!("failed to load NLLB-200 translator: {err:#}");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("translator error: {err:#}"),
            )
                .into_response();
        }
    };

    let source = SourceSpec::Url {
        url: normalize_source_url(&q.url),
        realtime: q.realtime.unwrap_or(false),
    };
    build_fmp4_response(source, cfg, Arc::clone(&state.transcriber), translator).await
}

async fn test_mp4_handler(
    State(state): State<AppState>,
    Query(q): Query<TestQuery>,
) -> Response {
    let mut cfg = state.config.clone();
    if let Some(d) = q.delay_ms {
        cfg.delay_ms = d;
    }

    let source = SourceSpec::TestPattern {
        duration_secs: q.duration,
    };
    build_fmp4_response(source, cfg, Arc::clone(&state.transcriber), None).await
}

async fn stream_mkv_handler(
    State(state): State<AppState>,
    Query(q): Query<StreamQuery>,
) -> Response {
    let (cfg, translator) = match prepare_stream_config(&state, &q).await {
        Ok(pair) => pair,
        Err(err) => {
            tracing::error!("failed to load NLLB-200 translator: {err:#}");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("translator error: {err:#}"),
            )
                .into_response();
        }
    };

    let normalized = normalize_source_url(&q.url);
    let source = SourceSpec::Url {
        url: normalized,
        realtime: q.realtime.unwrap_or(false),
    };

    build_mkv_response(source, cfg, Arc::clone(&state.transcriber), translator).await
}

async fn test_mkv_handler(
    State(state): State<AppState>,
    Query(q): Query<TestQuery>,
) -> Response {
    let mut cfg = state.config.clone();
    if let Some(d) = q.delay_ms {
        cfg.delay_ms = d;
    }

    let source = SourceSpec::TestPattern {
        duration_secs: q.duration,
    };
    build_mkv_response(source, cfg, Arc::clone(&state.transcriber), None).await
}

async fn build_fmp4_response(
    source: SourceSpec,
    cfg: PipelineConfig,
    transcriber: Arc<dyn Transcriber>,
    translator: Option<Arc<dyn SubtitleTranslator>>,
) -> Response {
    match start_fmp4_proxy(source, cfg, transcriber, translator).await {
        Ok(rx) => {
            let stream = ReceiverStream::new(rx);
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
    transcriber: Arc<dyn Transcriber>,
    translator: Option<Arc<dyn SubtitleTranslator>>,
) -> Response {
    match start_mkv_proxy(source, cfg, transcriber, translator).await {
        Ok(rx) => {
            let stream = ReceiverStream::new(rx);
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

/// Head-to-head benchmark comparing Tier A (NLLB-200) vs Tier B (Context-Aware Local Metal LLM)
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
    println!("Tier A (NLLB, {a_ms} ms): TR=\"{}\" | ES=\"{}\" | DE=\"{}\"", a_multi[1], a_multi[2], a_multi[3]);
    println!("Tier B (LLM,  {b_ms} ms): TR=\"{}\" | ES=\"{}\" | DE=\"{}\"", b_multi[1], b_multi[2], b_multi[3]);

    Ok(())
}

/// Convert `file:///...` URIs from VLC into local paths FFmpeg accepts cleanly across OSes.
fn normalize_source_url(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix("file://") {
        let decoded = percent_decode(rest);
        // On Windows, VLC produces `file:///C:/path/video.mp4` -> strip leading `/` before drive letter.
        if cfg!(windows) && decoded.starts_with('/') && decoded.as_bytes().get(2) == Some(&b':') {
            return decoded[1..].to_string();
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

/// Cross-platform installer for the tiny VLC Lua extension (zero admin permissions needed).
fn install_vlc_lua_extension() -> Result<()> {
    let targets = vlc_lua_extension_dirs()?;
    if targets.is_empty() {
        anyhow::bail!("could not determine user home/config directory for VLC");
    }

    for dir in targets {
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create {}", dir.display()))?;
        let dest = dir.join("live_subs.lua");
        std::fs::write(&dest, LUA_EXTENSION_SOURCE)
            .with_context(|| format!("failed to write {}", dest.display()))?;
        println!("Installed VLC Lua extension to: {}", dest.display());
    }

    println!("Restart VLC, then open: VLC -> Extensions -> Live AI Subtitles (Rust Proxy) (macOS) or View -> Live AI Subtitles (Windows/Linux).");
    Ok(())
}

fn vlc_lua_extension_dirs() -> Result<Vec<PathBuf>> {
    let mut dirs = Vec::new();
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            dirs.push(
                PathBuf::from(home)
                    .join("Library/Application Support/org.videolan.vlc/lua/extensions"),
            );
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            dirs.push(PathBuf::from(appdata).join("vlc").join("lua").join("extensions"));
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(home) = std::env::var("HOME") {
            let home_path = PathBuf::from(&home);
            dirs.push(home_path.join(".local/share/vlc/lua/extensions"));
            let flatpak_root = home_path.join(".var/app/org.videolan.VLC");
            if flatpak_root.exists() {
                dirs.push(flatpak_root.join("data/vlc/lua/extensions"));
            }
        }
    }
    Ok(dirs)
}

#[cfg(test)]
mod tests {
    use super::*;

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
