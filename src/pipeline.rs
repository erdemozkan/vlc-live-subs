use std::collections::VecDeque;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use bytes::Bytes;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::net::TcpListener;
use tokio::process::Command;
use tokio::sync::{Mutex, mpsc, oneshot};

use crate::ebml::{
    BufferedCluster, ID_CLUSTER, ID_EBML, ID_INFO, ID_SEEK_HEAD, ID_SEGMENT, ID_TRACKS, ID_VOID,
    SubtitleCue, UNKNOWN_SIZE_BYTES, encode_id, inject_subtitle_track, parse_timestamp_scale,
    read_header_async, write_element,
};
use crate::fmp4::{
    BufferedFragment, SubtitleTrackDef, build_tx3g_keepalive_fragment,
    build_tx3g_subtitle_fragment_opts, inject_tx3g_tracks_into_moov, parse_moof_timestamp_ms,
    read_box_async, rewrite_moof_sequence_number,
};
use crate::sentence::{CompletedSentence, SentenceAccumulator, distribute_sentence_cues};
use crate::transcriber::Transcriber;
use crate::translator::SubtitleTranslator;
use crate::vad::{STEP_SAMPLES, SileroVadSegmenter, VadConfig};

#[derive(Debug, Clone)]
pub enum SourceSpec {
    Url { url: String, realtime: bool },
    TestPattern { duration_secs: Option<u64> },
}

/// Configuration for one subtitle track embedded into the live fMP4/MKV container.
#[derive(Debug, Clone)]
pub struct SubtitleTrackConfig {
    /// `None` = Original transcription; `Some("en" | "tr" | "es" | ...)` = NLLB-200 target language.
    pub target_lang: Option<String>,
    /// 3-letter ISO-639-2 tag for MP4 `mdhd` / MKV track metadata (e.g. "eng", "tur", "spa", "und").
    pub iso639_2: String,
    /// Human-readable label shown in VLC's Subtitles -> Sub Track menu.
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct PipelineConfig {
    pub ffmpeg_bin: String,
    pub delay_ms: u64,
    pub audio_chunk_ms: u64,
    /// Optional Whisper source language pin (e.g. Some("de"), Some("it")); None = auto-detect
    pub src_lang: Option<String>,
    /// Ordered list of subtitle tracks injected into VLC's Subtitles menu.
    pub subtitle_tracks: Vec<SubtitleTrackConfig>,
    pub vad_model_path: Option<PathBuf>,
}

impl PipelineConfig {
    pub fn effective_tracks(&self) -> Vec<SubtitleTrackConfig> {
        if self.subtitle_tracks.is_empty() {
            vec![SubtitleTrackConfig {
                target_lang: None,
                iso639_2: "und".to_string(),
                name: "Live AI (Original)".to_string(),
            }]
        } else {
            self.subtitle_tracks.clone()
        }
    }
}

/// One time-aligned caption carrying parallel text strings for every configured subtitle track.
#[derive(Debug, Clone)]
struct MultiTrackCue {
    start_ms: u64,
    duration_ms: u64,
    texts: Vec<String>,
    /// `false` on intermediate 800 ms heartbeat slices so VLC renders continuously with zero flicker
    /// while picking up a newly selected language track within <= 1 s.
    clear_after: bool,
}

/// Ready-to-run AI models for a stream, supplied either immediately (already loaded in RAM)
/// or asynchronously via `oneshot` while FFmpeg streams live video + on-screen `%` download progress.
pub struct LoadedAiBundle {
    pub transcriber: Arc<dyn Transcriber>,
    pub vad_model_path: Option<PathBuf>,
    pub translator: Option<Arc<dyn SubtitleTranslator>>,
}

pub enum PipelineAiInit {
    #[allow(dead_code)]
    Ready(LoadedAiBundle),
    Loading(oneshot::Receiver<Result<LoadedAiBundle>>),
}

/// Aborts the task when dropped, so every way out of a delay loop (an error, VLC closing the
/// connection, the end of the stream) also stops the audio worker and frees its models.
struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// How long ffmpeg may take to open the source and connect to the audio tee before the stream
/// is given up. Slow HLS servers can take a while to answer, so this is generous.
const AUDIO_TEE_ACCEPT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// ffmpeg's `-protocol_whitelist` for one input: network streams may only use HTTP(S) and
/// what it is built on; local files only the file protocol. This keeps a playlist from pulling
/// in `file:`, `concat:`, `subfile:`, `tcp:` listeners or other protocols.
fn input_protocol_whitelist(url: &str) -> &'static str {
    let lower = url.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        "http,https,tcp,tls,crypto,httpproxy"
    } else {
        "file,crypto"
    }
}

fn is_http_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

/// Log ffmpeg's stderr as it arrives, one line at a time, instead of buffering the whole stream.
fn spawn_stderr_logger(stderr: Option<tokio::process::ChildStderr>) {
    if let Some(stderr) = stderr {
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let line = line.trim();
                if !line.is_empty() {
                    tracing::debug!(target: "ffmpeg", "{}", line);
                }
            }
        });
    }
}

/// Work handed from the audio reader to the ASR task. The reader never waits for Whisper, so a
/// slow transcription can no longer stall ffmpeg (and with it the video).
enum AsrItem {
    Segment { samples: Vec<f32>, start_ms: u64, duration_ms: u64 },
    Clock { audio_ms: u64, in_speech: bool },
}

#[derive(Default)]
struct AsrQueueState {
    items: VecDeque<AsrItem>,
    pending_audio_ms: u64,
    closed: bool,
    finished: bool,
    dropped_ms: u64,
}

/// A queue between the reader and the ASR task that holds at most `max_pending_ms` of speech.
/// When transcription falls behind, the oldest speech is skipped instead of growing without end.
struct AsrQueue {
    state: std::sync::Mutex<AsrQueueState>,
    notify: tokio::sync::Notify,
    max_pending_ms: u64,
}

impl AsrQueue {
    fn new(delay_ms: u64) -> Arc<Self> {
        Arc::new(Self {
            state: std::sync::Mutex::new(AsrQueueState::default()),
            notify: tokio::sync::Notify::new(),
            max_pending_ms: delay_ms.saturating_mul(2).max(20_000),
        })
    }

    fn push(&self, item: AsrItem) {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match item {
                AsrItem::Clock { .. } => {
                    // Only the newest clock reading matters.
                    if matches!(st.items.back(), Some(AsrItem::Clock { .. })) {
                        st.items.pop_back();
                    }
                    st.items.push_back(item);
                }
                AsrItem::Segment { duration_ms, .. } => {
                    st.pending_audio_ms += duration_ms;
                    st.items.push_back(item);
                    while st.pending_audio_ms > self.max_pending_ms {
                        let Some(pos) = st.items.iter().position(|i| matches!(i, AsrItem::Segment { .. })) else {
                            break;
                        };
                        if let Some(AsrItem::Segment { duration_ms, .. }) = st.items.remove(pos) {
                            st.pending_audio_ms = st.pending_audio_ms.saturating_sub(duration_ms);
                            st.dropped_ms += duration_ms;
                        }
                    }
                }
            }
        }
        self.notify.notify_one();
    }

    /// The reader is done: let the ASR task finish what is queued, then stop.
    fn finish(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.finished = true;
        st.closed = true;
        drop(st);
        self.notify.notify_one();
    }

    /// The reader went away without finishing (the stream was stopped): drop queued work.
    fn abandon(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.finished {
            st.items.clear();
            st.pending_audio_ms = 0;
        }
        st.closed = true;
        drop(st);
        self.notify.notify_one();
    }

    async fn pop(&self) -> Option<AsrItem> {
        loop {
            {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.dropped_ms > 0 {
                    tracing::warn!(
                        skipped_ms = st.dropped_ms,
                        "speech recognition is falling behind; skipped the oldest audio to stay in sync"
                    );
                    st.dropped_ms = 0;
                }
                if let Some(item) = st.items.pop_front() {
                    if let AsrItem::Segment { duration_ms, .. } = &item {
                        st.pending_audio_ms = st.pending_audio_ms.saturating_sub(*duration_ms);
                    }
                    return Some(item);
                }
                if st.closed {
                    return None;
                }
            }
            self.notify.notified().await;
        }
    }
}

/// Closes the queue when the reader stops for any reason, including being aborted.
struct AsrQueueCloser(Arc<AsrQueue>);

impl Drop for AsrQueueCloser {
    fn drop(&mut self) {
        self.0.abandon();
    }
}

/// Start the FFmpeg dual-output + Rust delay-buffer + live subtitle injection pipeline.
/// Returns a receiver yielding live Matroska (`.mkv`) byte chunks for HTTP streaming to VLC.
pub async fn start_mkv_proxy(
    source: SourceSpec,
    config: PipelineConfig,
    ai_init: PipelineAiInit,
) -> Result<mpsc::Receiver<Result<Bytes>>> {
    let audio_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("failed to bind local audio tee TCP port")?;
    let audio_addr = audio_listener.local_addr()?;

    let mut cmd = Command::new(&config.ffmpeg_bin);
    cmd.arg("-hide_banner")
        .arg("-loglevel")
        .arg("warning")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null())
        .kill_on_drop(true);

    match &source {
        SourceSpec::Url { url, realtime } => {
            if *realtime {
                cmd.arg("-re");
            }
            cmd.args(["-protocol_whitelist", input_protocol_whitelist(url)])
                .arg("-i")
                .arg(url)
                // Output 1: untouched video + audio stream copy into live Matroska on stdout
                .args([
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0?",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "copy",
                    "-f",
                    "matroska",
                    "-live",
                    "1",
                    "-cluster_time_limit",
                    "1000",
                    "pipe:1",
                ])
                // Output 2: 16 kHz mono f32le PCM audio tee into our Rust transcriber
                .args(["-map", "0:a:0?", "-ac", "1", "-ar", "16000", "-f", "f32le"])
                .arg(format!("tcp://{audio_addr}"));
        }
        SourceSpec::TestPattern { duration_secs } => {
            let v_src = match duration_secs {
                Some(d) => format!("testsrc2=duration={d}:size=640x360:rate=25"),
                None => "testsrc2=size=640x360:rate=25".to_string(),
            };
            let a_src = match duration_secs {
                Some(d) => format!("sine=frequency=440:sample_rate=48000:duration={d}"),
                None => "sine=frequency=440:sample_rate=48000".to_string(),
            };
            cmd.arg("-re")
                .args(["-f", "lavfi", "-i", &v_src])
                .args(["-f", "lavfi", "-i", &a_src])
                .args([
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-tune",
                    "zerolatency",
                    "-g",
                    "25",
                    "-c:a",
                    "aac",
                    "-f",
                    "matroska",
                    "-live",
                    "1",
                    "-cluster_time_limit",
                    "1000",
                    "pipe:1",
                ])
                .args(["-map", "1:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le"])
                .arg(format!("tcp://{audio_addr}"));
        }
    }

    tracing::info!(?source, delay_ms = config.delay_ms, "spawning ffmpeg proxy pipeline");
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn `{}`", config.ffmpeg_bin))?;

    let stdout = child
        .stdout
        .take()
        .context("ffmpeg stdout was not captured")?;
    let stderr = child.stderr.take();

    // Forward ffmpeg warnings/errors to tracing so issues are visible.
    spawn_stderr_logger(stderr);

    let cue_queue: Arc<Mutex<VecDeque<MultiTrackCue>>> = Arc::new(Mutex::new(VecDeque::new()));
    let (tx, rx) = mpsc::channel::<Result<Bytes>>(32);

    // Task 1: Audio tee reader + VAD segmenter + ASR + sentence accumulator + NLLB/LLM translator worker
    let audio_cues = Arc::clone(&cue_queue);
    let audio_cfg = config.clone();
    let audio_task = AbortOnDrop(tokio::spawn(async move {
        if let Err(err) = run_audio_worker(
            audio_listener,
            audio_cfg,
            ai_init,
            audio_cues,
            false,
        )
        .await
        {
            tracing::debug!("audio worker stopped: {err:#}");
        }
    }));

    // Task 2: Matroska parser + delay ring buffer + subtitle injector
    tokio::spawn(async move {
        let res = run_mkv_delay_loop(stdout, &config, cue_queue, &tx, audio_task).await;
        if let Err(err) = res {
            tracing::warn!("mkv pipeline ended with error: {err:#}");
            let _ = tx.send(Err(err)).await;
        }
        // Dropping `child` here triggers kill_on_drop(true) cleanly.
        drop(child);
    });

    Ok(rx)
}

async fn run_audio_worker(
    listener: TcpListener,
    mut config: PipelineConfig,
    ai_init: PipelineAiInit,
    cue_queue: Arc<Mutex<VecDeque<MultiTrackCue>>>,
    slice_for_fast_switch: bool,
) -> Result<()> {
    let (mut socket, _) = tokio::time::timeout(AUDIO_TEE_ACCEPT_TIMEOUT, listener.accept())
        .await
        .context("ffmpeg never connected to the audio tee")??;
    drop(listener);
    tracing::debug!("ffmpeg connected to local PCM audio tee");

    // If AI models are still downloading or loading into GPU/CPU in the background, drain
    // FFmpeg's live PCM pipe continuously so video plays at 1.0x with zero stall/timeout while
    // VLC shows live `%` download progress on screen — then anchor the exact sample offset!
    let mut initial_samples_drained: u64 = 0;
    let bundle = match ai_init {
        PipelineAiInit::Ready(ready) => ready,
        PipelineAiInit::Loading(mut rx) => {
            let mut drain_buf = vec![0u8; STEP_SAMPLES * 4];
            let mut total_bytes_drained: u64 = 0;
            loop {
                tokio::select! {
                    biased;
                    res = &mut rx => {
                        match res {
                            Ok(Ok(ready)) => {
                                let rem = ((4 - (total_bytes_drained % 4)) % 4) as usize;
                                if rem > 0 {
                                    let mut align = [0u8; 4];
                                    if socket.read_exact(&mut align[..rem]).await.is_err() {
                                        return Ok(());
                                    }
                                    total_bytes_drained += rem as u64;
                                }
                                initial_samples_drained = total_bytes_drained / 4;
                                tracing::info!(
                                    skipped_ms = initial_samples_drained * 1000 / 16_000,
                                    "AI models finished loading; engaging live synchronized subtitles"
                                );
                                break ready;
                            }
                            Ok(Err(err)) => {
                                tracing::error!("background AI model setup failed: {err:#}");
                                crate::models::set_model_error(&format!("{err}"));
                                // Continue draining PCM until stream ends so VLC video playback never stalls.
                                while let Ok(n) = socket.read(&mut drain_buf).await {
                                    if n == 0 {
                                        break;
                                    }
                                }
                                return Ok(());
                            }
                            Err(_) => return Ok(()),
                        }
                    }
                    read_res = socket.read(&mut drain_buf) => {
                        let n = read_res?;
                        if n == 0 {
                            return Ok(());
                        }
                        total_bytes_drained += n as u64;
                    }
                }
            }
        }
    };

    let transcriber = bundle.transcriber;
    let translator = bundle.translator;
    if bundle.vad_model_path.is_some() {
        config.vad_model_path = bundle.vad_model_path;
    }

    let tracks = config.effective_tracks();
    let track_targets: Vec<Option<String>> = tracks.iter().map(|t| t.target_lang.clone()).collect();
    let track_names: Vec<&str> = tracks.iter().map(|t| t.name.as_str()).collect();
    let mut accumulator = SentenceAccumulator::for_delay_ms(config.delay_ms);

    // Run translation in a dedicated concurrent task so Whisper transcription and
    // translation (Tier A NLLB or Tier B Context-Aware LLM) overlap cleanly in parallel.
    let (sent_tx, mut sent_rx) = mpsc::channel::<CompletedSentence>(32);
    let translator_task = tokio::spawn({
        let cue_queue = Arc::clone(&cue_queue);
        async move {
            let mut recent_context: VecDeque<String> = VecDeque::with_capacity(3);
            while let Some(sentence) = sent_rx.recv().await {
                let ctx_slice: Vec<String> = recent_context.iter().cloned().collect();
                let src_for_ctx = sentence.text.clone();
                translate_and_enqueue_sentence(
                    translator.as_ref(),
                    &track_targets,
                    &ctx_slice,
                    &cue_queue,
                    sentence,
                    slice_for_fast_switch,
                )
                .await;
                if recent_context.len() >= 2 {
                    recent_context.pop_front();
                }
                recent_context.push_back(src_for_ctx);
            }
        }
    });

    // If a Silero VAD model is configured, segment on natural pauses & inter-word dips.
    let mut vad = match &config.vad_model_path {
        Some(vad_path) => {
            let vad_cfg = VadConfig::for_delay_ms(config.delay_ms);
            match SileroVadSegmenter::new(vad_path, vad_cfg) {
                Ok(mut seg) => {
                    seg.set_initial_samples(initial_samples_drained);
                    tracing::info!(
                        delay_ms = config.delay_ms,
                        src_lang = ?config.src_lang.as_deref().unwrap_or("auto"),
                        tracks = ?track_names,
                        "Silero VAD + sentence-complete buffering active (parallel ASR + NMT)"
                    );
                    Some(seg)
                }
                Err(err) => {
                    tracing::warn!("failed to initialize Silero VAD, falling back to fixed chunks: {err:#}");
                    None
                }
            }
        }
        None => None,
    };

    // Whisper runs in its own task fed by a bounded queue; this task only reads PCM and runs
    // the (fast) VAD, so ffmpeg's audio tee is always drained and the video never stalls.
    let queue = AsrQueue::new(config.delay_ms);
    let closer = AsrQueueCloser(Arc::clone(&queue));
    let asr_task = tokio::spawn({
        let queue = Arc::clone(&queue);
        let config = config.clone();
        async move {
            while let Some(item) = queue.pop().await {
                match item {
                    AsrItem::Segment { samples, start_ms, duration_ms } => {
                        let sentences = transcribe_into_accumulator(
                            &transcriber,
                            &config,
                            &mut accumulator,
                            &samples,
                            start_ms,
                            duration_ms,
                        )
                        .await;
                        for sentence in sentences {
                            let _ = sent_tx.send(sentence).await;
                        }
                    }
                    AsrItem::Clock { audio_ms, in_speech } => {
                        // Flush a pending unpunctuated sentence after real silence or its deadline.
                        if let Some(sentence) = accumulator.poll_audio_clock(audio_ms, in_speech) {
                            let _ = sent_tx.send(sentence).await;
                        }
                    }
                }
            }
            if let Some(sentence) = accumulator.flush() {
                let _ = sent_tx.send(sentence).await;
            }
            // `sent_tx` drops here, which lets the translator task finish.
        }
    });

    if let Some(ref mut segmenter) = vad {
        let bytes_per_step = STEP_SAMPLES * 4;
        let mut raw_buf = vec![0u8; bytes_per_step];
        let mut total_samples_seen: u64 = initial_samples_drained;

        loop {
            let mut filled = 0usize;
            while filled < bytes_per_step {
                let n = socket.read(&mut raw_buf[filled..]).await?;
                if n == 0 {
                    break;
                }
                filled += n;
            }
            if filled < 4 {
                break;
            }

            let sample_count = filled / 4;
            total_samples_seen += sample_count as u64;
            let current_audio_ms = total_samples_seen * 1000 / 16_000;

            let mut samples = Vec::with_capacity(sample_count);
            for chunk in raw_buf[..sample_count * 4].chunks_exact(4) {
                samples.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }

            for seg in segmenter.push_samples(&samples) {
                queue.push(AsrItem::Segment {
                    samples: seg.samples,
                    start_ms: seg.start_ms,
                    duration_ms: seg.duration_ms,
                });
            }
            queue.push(AsrItem::Clock {
                audio_ms: current_audio_ms,
                in_speech: segmenter.is_in_speech(),
            });

            if filled < bytes_per_step {
                break;
            }
        }

        if let Some(seg) = segmenter.flush() {
            queue.push(AsrItem::Segment {
                samples: seg.samples,
                start_ms: seg.start_ms,
                duration_ms: seg.duration_ms,
            });
        }
    } else {
        // Fallback fixed-chunk mode (used by `--demo` or `--no-vad`).
        let chunk_ms = config.audio_chunk_ms.max(500);
        let samples_per_chunk = (16_000 * chunk_ms / 1000) as usize;
        let bytes_per_chunk = samples_per_chunk * 4; // f32le = 4 bytes/sample
        let mut raw_buf = vec![0u8; bytes_per_chunk];
        let mut total_samples_read: u64 = initial_samples_drained;

        loop {
            let mut filled = 0usize;
            while filled < bytes_per_chunk {
                let n = socket.read(&mut raw_buf[filled..]).await?;
                if n == 0 {
                    break;
                }
                filled += n;
            }
            if filled < 4 {
                break;
            }

            let sample_count = filled / 4;
            let mut samples = Vec::with_capacity(sample_count);
            for chunk in raw_buf[..sample_count * 4].chunks_exact(4) {
                samples.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }

            let chunk_start_ms = total_samples_read * 1000 / 16_000;
            let actual_dur_ms = (sample_count as u64 * 1000 / 16_000).max(1);
            total_samples_read += sample_count as u64;

            queue.push(AsrItem::Segment {
                samples,
                start_ms: chunk_start_ms,
                duration_ms: actual_dur_ms,
            });

            if filled < bytes_per_chunk {
                break;
            }
        }
    }

    queue.finish();
    drop(closer);
    let _ = asr_task.await;
    let _ = translator_task.await;
    Ok(())
}

async fn transcribe_into_accumulator(
    transcriber: &Arc<dyn Transcriber>,
    config: &PipelineConfig,
    accumulator: &mut SentenceAccumulator,
    samples: &[f32],
    start_ms: u64,
    duration_ms: u64,
) -> Vec<CompletedSentence> {
    let prompt = accumulator.whisper_prompt();
    match transcriber
        .transcribe_chunk(
            samples,
            start_ms,
            duration_ms,
            config.src_lang.as_deref(),
            prompt.as_deref(),
        )
        .await
    {
        Ok(out) if !out.cues.is_empty() => {
            let mut ready = Vec::new();
            for cue in out.cues {
                let cue_end = cue.start_ms.saturating_add(cue.duration_ms);
                ready.extend(accumulator.push_fragment(
                    cue.start_ms,
                    cue_end,
                    &cue.text,
                    &out.detected_lang,
                ));
            }
            ready
        }
        Ok(_) => Vec::new(),
        Err(err) => {
            tracing::warn!("transcriber error on chunk at {start_ms}ms: {err:#}");
            Vec::new()
        }
    }
}

async fn translate_and_enqueue_sentence(
    translator: Option<&Arc<dyn SubtitleTranslator>>,
    track_targets: &[Option<String>],
    context: &[String],
    cue_queue: &Arc<Mutex<VecDeque<MultiTrackCue>>>,
    sentence: CompletedSentence,
    slice_for_fast_switch: bool,
) {
    let needs_translation = track_targets.iter().any(|t| t.is_some());
    let backend = translator.map(|t| t.backend_name()).unwrap_or("none");
    let texts = if needs_translation {
        if let Some(tr) = translator {
            match tr
                .translate_with_context(
                    &sentence.text,
                    &sentence.detected_lang,
                    track_targets,
                    context,
                )
                .await
            {
                Ok(list) if list.len() == track_targets.len() => list,
                Ok(_) => vec![sentence.text.clone(); track_targets.len()],
                Err(err) => {
                    tracing::warn!(
                        backend,
                        src = %sentence.detected_lang,
                        "subtitle translation failed, keeping original sentence: {err:#}"
                    );
                    vec![sentence.text.clone(); track_targets.len()]
                }
            }
        } else {
            vec![sentence.text.clone(); track_targets.len()]
        }
    } else {
        vec![sentence.text.clone(); track_targets.len()]
    };

    tracing::info!(
        backend,
        start_ms = sentence.start_ms,
        end_ms = sentence.end_ms,
        lang = %sentence.detected_lang,
        src = %sentence.text,
        tracks = ?texts,
        "translated complete sentence"
    );

    let distributed = distribute_sentence_cues(sentence.start_ms, sentence.end_ms, texts);

    let mut q = cue_queue.lock().await;
    for (cue_start, cue_dur, cue_texts) in distributed {
        if slice_for_fast_switch && cue_dur > 850 {
            // Slice longer cues into <= 800 ms heartbeat fragments so switching tracks
            // mid-sentence in VLC picks up the new language within <= 1 second!
            const SLICE_MS: u64 = 800;
            let mut offset = 0u64;
            while offset < cue_dur {
                let remaining = cue_dur - offset;
                let (slice_dur, is_last) = if remaining <= SLICE_MS + 150 {
                    (remaining, true)
                } else {
                    (SLICE_MS, false)
                };
                q.push_back(MultiTrackCue {
                    start_ms: cue_start + offset,
                    duration_ms: slice_dur,
                    texts: cue_texts.clone(),
                    clear_after: is_last,
                });
                offset += slice_dur;
            }
        } else {
            q.push_back(MultiTrackCue {
                start_ms: cue_start,
                duration_ms: cue_dur,
                texts: cue_texts,
                clear_after: true,
            });
        }
    }
}

async fn run_mkv_delay_loop(
    stdout: tokio::process::ChildStdout,
    config: &PipelineConfig,
    cue_queue: Arc<Mutex<VecDeque<MultiTrackCue>>>,
    tx: &mpsc::Sender<Result<Bytes>>,
    mut audio_task: AbortOnDrop,
) -> Result<()> {
    let tracks = config.effective_tracks();
    let primary_track = &tracks[0];
    let mut reader = BufReader::with_capacity(128 * 1024, stdout);
    let mut timestamp_scale_ns: u64 = 1_000_000;
    let mut sub_track_num: u64 = 3;
    let mut read_order: u64 = 0;
    let mut base_ts_ms: Option<u64> = None;
    let mut delay_queue: VecDeque<BufferedCluster> = VecDeque::new();

    // 1. Read and forward EBML header
    let Some((ebml_id, Some(ebml_size))) = read_header_async(&mut reader).await? else {
        bail!("stream ended before EBML header");
    };
    if ebml_id != ID_EBML {
        bail!("expected EBML header (0x1A45DFA3), got 0x{ebml_id:08x}");
    }
    let mut ebml_payload = vec![0u8; ebml_size as usize];
    reader.read_exact(&mut ebml_payload).await?;
    let mut header_out = Vec::with_capacity(ebml_payload.len() + 24);
    write_element(ID_EBML, &ebml_payload, &mut header_out);

    // 2. Read Segment header and emit Segment with unknown size (live stream)
    let Some((seg_id, _seg_size)) = read_header_async(&mut reader).await? else {
        bail!("stream ended before Segment element");
    };
    if seg_id != ID_SEGMENT {
        bail!("expected Segment (0x18538067), got 0x{seg_id:08x}");
    }
    encode_id(ID_SEGMENT, &mut header_out);
    header_out.extend_from_slice(&UNKNOWN_SIZE_BYTES);
    if tx.send(Ok(Bytes::from(header_out))).await.is_err() {
        return Ok(());
    }

    // 3. Stream Segment child elements
    let mut last_mkv_banner_ts_ms: Option<u64> = None;
    while let Some((id, size_opt)) = read_header_async(&mut reader).await? {
        let Some(size) = size_opt else {
            bail!("unsupported unknown-size child element 0x{id:08x} inside Segment");
        };

        let mut payload = vec![0u8; size as usize];
        reader.read_exact(&mut payload).await?;

        match id {
            ID_SEEK_HEAD | ID_VOID => {
                // Drop SeekHead / Void so VLC never follows stale byte offsets.
            }
            ID_INFO => {
                timestamp_scale_ns = parse_timestamp_scale(&payload);
                let mut out = Vec::with_capacity(payload.len() + 12);
                write_element(ID_INFO, &payload, &mut out);
                if tx.send(Ok(Bytes::from(out))).await.is_err() {
                    return Ok(());
                }
            }
            ID_TRACKS => {
                let (tracks_bytes, assigned_track) =
                    inject_subtitle_track(&payload, &primary_track.iso639_2, &primary_track.name)?;
                sub_track_num = assigned_track;
                tracing::info!(
                    sub_track_num,
                    language = %primary_track.iso639_2,
                    name = %primary_track.name,
                    "injected S_TEXT/ASS subtitle track into Matroska header"
                );
                if tx.send(Ok(Bytes::from(tracks_bytes))).await.is_err() {
                    return Ok(());
                }
            }
            ID_CLUSTER => {
                let cluster = BufferedCluster::from_payload(payload, timestamp_scale_ns)?;
                let base = *base_ts_ms.get_or_insert(cluster.ts_ms);
                let newest_ts = cluster.ts_ms;
                delay_queue.push_back(cluster);

                // Release clusters once they have aged past `config.delay_ms`.
                while delay_queue.len() >= 2 {
                    let oldest_ts = delay_queue.front().unwrap().ts_ms;
                    if newest_ts.saturating_sub(oldest_ts) < config.delay_ms {
                        break;
                    }
                    let oldest = delay_queue.pop_front().unwrap();
                    let next_ts = delay_queue.front().unwrap().ts_ms;
                    let multi_cues =
                        take_multi_cues_before(&cue_queue, base, oldest.ts_ms, next_ts).await;
                    let mut cues: Vec<SubtitleCue> = multi_cues
                        .into_iter()
                        .map(|mc| SubtitleCue {
                            start_ms: mc.start_ms,
                            duration_ms: mc.duration_ms,
                            text: mc.texts.into_iter().next().unwrap_or_default(),
                        })
                        .collect();
                    if cues.is_empty() {
                        if let Some(banner) = crate::models::current_on_screen_banner() {
                            let due = last_mkv_banner_ts_ms
                                .map(|prev| oldest.ts_ms >= prev.saturating_add(950))
                                .unwrap_or(true);
                            if due {
                                last_mkv_banner_ts_ms = Some(oldest.ts_ms);
                                cues.push(SubtitleCue {
                                    start_ms: oldest.ts_ms,
                                    duration_ms: 1000,
                                    text: banner,
                                });
                            }
                        }
                    }
                    let out = oldest.into_bytes_with_subtitles(
                        sub_track_num,
                        timestamp_scale_ns,
                        &cues,
                        &mut read_order,
                    )?;
                    if tx.send(Ok(Bytes::from(out))).await.is_err() {
                            return Ok(());
                    }
                }
            }
            other => {
                // Forward metadata elements (e.g., Tags) untouched before clusters.
                if delay_queue.is_empty() {
                    let mut out = Vec::with_capacity(payload.len() + 12);
                    write_element(other, &payload, &mut out);
                    if tx.send(Ok(Bytes::from(out))).await.is_err() {
                            return Ok(());
                    }
                }
            }
        }
    }

    // 4. Clean EOF: wait briefly for final audio transcription chunk, then flush delay buffer.
    let _ = tokio::time::timeout(std::time::Duration::from_millis(1500), &mut audio_task.0).await;
    let base = base_ts_ms.unwrap_or(0);
    while let Some(oldest) = delay_queue.pop_front() {
        let next_ts = delay_queue
            .front()
            .map(|c| c.ts_ms)
            .unwrap_or(u64::MAX);
        let multi_cues = take_multi_cues_before(&cue_queue, base, oldest.ts_ms, next_ts).await;
        let cues: Vec<SubtitleCue> = multi_cues
            .into_iter()
            .map(|mc| SubtitleCue {
                start_ms: mc.start_ms,
                duration_ms: mc.duration_ms,
                text: mc.texts.into_iter().next().unwrap_or_default(),
            })
            .collect();
        let out = oldest.into_bytes_with_subtitles(
            sub_track_num,
            timestamp_scale_ns,
            &cues,
            &mut read_order,
        )?;
        if tx.send(Ok(Bytes::from(out))).await.is_err() {
            break;
        }
    }

    Ok(())
}

/// A late subtitle is still shown if at least this much of it is left.
const LATE_CUE_MIN_MS: u64 = 300;

async fn take_multi_cues_before(
    cue_queue: &Arc<Mutex<VecDeque<MultiTrackCue>>>,
    base_ts_ms: u64,
    cluster_ts_ms: u64,
    next_cluster_ts_ms: u64,
) -> Vec<MultiTrackCue> {
    let mut q = cue_queue.lock().await;
    let mut matched: Vec<MultiTrackCue> = Vec::new();
    while let Some(front) = q.front() {
        let abs_start = base_ts_ms.saturating_add(front.start_ms);
        if abs_start < next_cluster_ts_ms {
            let mut cue = q.pop_front().unwrap();
            if abs_start < cluster_ts_ms {
                // Speech recognition finished after this moment had already gone out. Show only
                // the part still ahead, so late lines never push later ones out of sync.
                let abs_end = abs_start.saturating_add(cue.duration_ms);
                let remaining = abs_end.saturating_sub(cluster_ts_ms);
                if remaining < LATE_CUE_MIN_MS {
                    tracing::debug!(late_ms = cluster_ts_ms - abs_start, "dropped a subtitle that arrived too late");
                    continue;
                }
                cue.start_ms = cluster_ts_ms;
                cue.duration_ms = remaining;
            } else {
                cue.start_ms = abs_start;
            }
            matched.push(cue);
        } else {
            break;
        }
    }

    // Look ahead at the next already-transcribed cue in `q` (usually 2-4s ahead of playback)
    // and trim earlier cues' durations so back-to-back dialogue never domino-shifts late.
    let next_queued_start = q.front().map(|c| base_ts_ms.saturating_add(c.start_ms));
    for i in 0..matched.len() {
        let upcoming_start = if i + 1 < matched.len() {
            Some(matched[i + 1].start_ms)
        } else {
            next_queued_start
        };
        if let Some(next_start) = upcoming_start {
            let margin = if matched[i].clear_after { 15 } else { 0 };
            let max_dur = next_start
                .saturating_sub(matched[i].start_ms)
                .saturating_sub(margin);
            if max_dur >= 150 && matched[i].duration_ms > max_dur {
                matched[i].duration_ms = max_dur;
            }
        }
    }

    matched
}

/// Start the FFmpeg dual-output + Rust delay-buffer + live `tx3g` subtitle injection pipeline
/// using Fragmented MP4 (fMP4), which VLC 3.x plays natively over live HTTP via its `mp4`
/// demuxer + `substx3g` SPU decoder with zero codec errors.
pub async fn start_fmp4_proxy(
    source: SourceSpec,
    config: PipelineConfig,
    ai_init: PipelineAiInit,
) -> Result<mpsc::Receiver<Result<Bytes>>> {
    let audio_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("failed to bind local audio tee TCP port")?;
    let audio_addr = audio_listener.local_addr()?;

    let mut cmd = Command::new(&config.ffmpeg_bin);
    cmd.arg("-hide_banner")
        .arg("-loglevel")
        .arg("warning")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null())
        .kill_on_drop(true);

    match &source {
        SourceSpec::Url { url, realtime } => {
            let resolved = if is_http_url(url) && url.contains(".m3u8") {
                resolve_hls_variant_url(url).await
            } else {
                ResolvedMedia {
                    video_url: url.clone(),
                    audio_url: None,
                }
            };
            if *realtime {
                cmd.arg("-re");
            }
            if resolved.video_url.contains(".m3u8") {
                cmd.args([
                    "-live_start_index",
                    "-1",
                    "-analyzeduration",
                    "1000000",
                    "-probesize",
                    "1000000",
                ]);
            }
            cmd.args(["-protocol_whitelist", input_protocol_whitelist(&resolved.video_url)])
                .arg("-i")
                .arg(&resolved.video_url);

            if let Some(ref audio_url) = resolved.audio_url {
                if audio_url.contains(".m3u8") {
                    cmd.args([
                        "-live_start_index",
                        "-1",
                        "-analyzeduration",
                        "1000000",
                        "-probesize",
                        "1000000",
                    ]);
                }
                cmd.args(["-protocol_whitelist", input_protocol_whitelist(audio_url)])
                    .arg("-i")
                    .arg(audio_url);
                // Output 1: video from input 0 + demuxed audio from input 1
                cmd.args([
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-sn",
                    "-movflags",
                    "frag_keyframe+empty_moov+default_base_moof",
                    "-frag_duration",
                    "1000000",
                    "-f",
                    "mp4",
                    "pipe:1",
                ]);
                // Output 2: 16 kHz mono f32le PCM tee from input 1
                cmd.args([
                    "-map",
                    "1:a:0",
                    "-vn",
                    "-sn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "f32le",
                ])
                .arg(format!("tcp://{audio_addr}"));
            } else {
                // Output 1: untouched video copy + universal MP4-safe AAC audio into live fMP4.
                cmd.args([
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-sn",
                    "-movflags",
                    "frag_keyframe+empty_moov+default_base_moof",
                    "-frag_duration",
                    "1000000",
                    "-f",
                    "mp4",
                    "pipe:1",
                ]);
                // Output 2: 16 kHz mono f32le PCM audio tee into our Rust transcriber
                cmd.args(["-vn", "-sn", "-ac", "1", "-ar", "16000", "-f", "f32le"])
                    .arg(format!("tcp://{audio_addr}"));
            }
        }
        SourceSpec::TestPattern { duration_secs } => {
            let v_src = match duration_secs {
                Some(d) => format!("testsrc2=duration={d}:size=640x360:rate=25"),
                None => "testsrc2=size=640x360:rate=25".to_string(),
            };
            let a_src = match duration_secs {
                Some(d) => format!("sine=frequency=440:sample_rate=48000:duration={d}"),
                None => "sine=frequency=440:sample_rate=48000".to_string(),
            };
            cmd.arg("-re")
                .args(["-f", "lavfi", "-i", &v_src])
                .args(["-f", "lavfi", "-i", &a_src])
                .args([
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-tune",
                    "zerolatency",
                    "-g",
                    "25",
                    "-c:a",
                    "aac",
                    "-movflags",
                    "frag_keyframe+empty_moov+default_base_moof",
                    "-frag_duration",
                    "1000000",
                    "-f",
                    "mp4",
                    "pipe:1",
                ])
                .args(["-map", "1:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le"])
                .arg(format!("tcp://{audio_addr}"));
        }
    }

    tracing::info!(?source, delay_ms = config.delay_ms, "spawning ffmpeg fMP4 proxy pipeline");
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn `{}`", config.ffmpeg_bin))?;

    let stdout = child
        .stdout
        .take()
        .context("ffmpeg stdout was not captured")?;
    let stderr = child.stderr.take();

    spawn_stderr_logger(stderr);

    let cue_queue: Arc<Mutex<VecDeque<MultiTrackCue>>> = Arc::new(Mutex::new(VecDeque::new()));
    let (tx, rx) = mpsc::channel::<Result<Bytes>>(32);

    let audio_cues = Arc::clone(&cue_queue);
    let audio_cfg = config.clone();
    let audio_task = AbortOnDrop(tokio::spawn(async move {
        if let Err(err) = run_audio_worker(
            audio_listener,
            audio_cfg,
            ai_init,
            audio_cues,
            true,
        )
        .await
        {
            tracing::debug!("audio worker stopped: {err:#}");
        }
    }));

    tokio::spawn(async move {
        let res = run_fmp4_delay_loop(stdout, &config, cue_queue, &tx, audio_task).await;
        if let Err(err) = res {
            tracing::warn!("fMP4 pipeline ended with error: {err:#}");
            let _ = tx.send(Err(err)).await;
        }
        drop(child);
    });

    Ok(rx)
}

async fn run_fmp4_delay_loop(
    stdout: tokio::process::ChildStdout,
    config: &PipelineConfig,
    cue_queue: Arc<Mutex<VecDeque<MultiTrackCue>>>,
    tx: &mpsc::Sender<Result<Bytes>>,
    mut audio_task: AbortOnDrop,
) -> Result<()> {
    let tracks = config.effective_tracks();
    let track_names: Vec<String> = tracks.iter().map(|t| t.name.clone()).collect();

    // Dedicated reader task so FFmpeg's stdout pipe is ALWAYS drained immediately without
    // ever stalling behind fragment pacing or HTTP backpressure.
    let (box_tx, mut box_rx) = mpsc::channel::<Result<crate::fmp4::Mp4Box>>(128);
    let reader_task = AbortOnDrop(tokio::spawn(async move {
        let mut reader = BufReader::with_capacity(128 * 1024, stdout);
        loop {
            match read_box_async(&mut reader).await {
                Ok(Some(b)) => {
                    if box_tx.send(Ok(b)).await.is_err() {
                        break;
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    let _ = box_tx.send(Err(e)).await;
                    break;
                }
            }
        }
    }));

    let mut init_segment = Vec::new();
    let mut init_sent = false;
    let mut sub_track_ids: Vec<u32> = Vec::new();
    let mut track_cursors: Vec<u64> = Vec::new();
    let mut track_timescales = std::collections::HashMap::new();
    let mut base_ts_ms: Option<u64> = None;
    let mut newest_ts_ms: u64 = 0;
    let mut seq_num: u32 = 0;
    let mut pending_moof: Option<crate::fmp4::Mp4Box> = None;
    let mut delay_queue: VecDeque<BufferedFragment> = VecDeque::new();
    let mut playback_origin: Option<(std::time::Instant, u64)> = None;
    // Prime with enough media to absorb 6-second HLS segment bursts PLUS Whisper+LLM time
    // (~3 s) without ever draining dry: for a 6 s HLS stream, holding ~10 s lets the buffer
    // oscillate cleanly between 4 s and 10 s at steady 1.0x pace (ZERO VLC pauses, 100% sync).
    let prime_target_ms = config.delay_ms.max(10_000);
    let mut pace_tick = tokio::time::interval(std::time::Duration::from_millis(100));
    pace_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    let mut stream_eof = false;
    while !stream_eof {
        tokio::select! {
            maybe_box = box_rx.recv() => {
                match maybe_box {
                    Some(Ok(mp4_box)) => match &mp4_box.fourcc {
                        b"ftyp" => {
                            init_segment.extend_from_slice(&mp4_box.encode());
                        }
                        b"moov" => {
                            let defs: Vec<SubtitleTrackDef> = tracks
                                .iter()
                                .map(|t| SubtitleTrackDef {
                                    language: t.iso639_2.clone(),
                                    name: t.name.clone(),
                                })
                                .collect();
                            let info = inject_tx3g_tracks_into_moov(&mp4_box.payload, &defs)?;
                            sub_track_ids = info.sub_track_ids;
                            track_cursors = vec![0u64; sub_track_ids.len()];
                            track_timescales = info.track_timescales;
                            init_segment.extend_from_slice(&info.rewritten_moov);
                            tracing::info!(
                                sub_track_ids = ?sub_track_ids,
                                tracks = ?track_names,
                                "injected multi-track tx3g subtitles into fMP4 moov header"
                            );
                        }
                        b"moof" => {
                            pending_moof = Some(mp4_box);
                        }
                        b"mdat" => {
                            if let Some(moof) = pending_moof.take() {
                                let ts_ms = parse_moof_timestamp_ms(&moof.payload, &track_timescales)
                                    .unwrap_or(newest_ts_ms);
                                base_ts_ms.get_or_insert(ts_ms);
                                newest_ts_ms = newest_ts_ms.max(ts_ms);
                                delay_queue.push_back(BufferedFragment {
                                    ts_ms,
                                    received_at: std::time::Instant::now(),
                                    moof,
                                    mdat: mp4_box,
                                });
                            }
                        }
                        _ => {}
                    },
                    Some(Err(err)) => {
                            return Err(err);
                    }
                    None => {
                        stream_eof = true;
                    }
                }
            }
            _ = pace_tick.tick() => {}
        }

        // Smoothly release buffered fragments at steady real-time pace once primed.
        let base = base_ts_ms.unwrap_or(0);
        while delay_queue.len() >= 2 {
            let oldest = delay_queue.front().unwrap();
            let buffered_ahead = newest_ts_ms.saturating_sub(oldest.ts_ms);

            let ready = if let Some((origin_wall, origin_ts)) = playback_origin {
                // Once primed with `prime_target_ms`, pace smoothly at 1.0x real time with a
                // 2.0 s cushion ahead for VLC. Never stall on per-fragment wall-age after
                // priming (which freezes VLC whenever a fresh 6 s HLS segment arrives!).
                let elapsed_ms = origin_wall.elapsed().as_millis() as u64;
                let media_offset = oldest.ts_ms.saturating_sub(origin_ts);
                // If an upstream HLS outage caused wall clock to run >3 s ahead of media,
                // re-anchor `playback_origin` so we resume at 1.0x instead of dumping a burst.
                if elapsed_ms > media_offset.saturating_add(3000) {
                    playback_origin = Some((std::time::Instant::now(), oldest.ts_ms));
                }
                let (origin_wall, origin_ts) = playback_origin.unwrap();
                let elapsed_ms = origin_wall.elapsed().as_millis() as u64;
                let media_offset = oldest.ts_ms.saturating_sub(origin_ts);
                let within_pace = media_offset <= elapsed_ms.saturating_add(2000);
                let overfull = buffered_ahead > prime_target_ms.saturating_add(8000);
                within_pace || overfull
            } else {
                // Initial priming: wait until we hold `prime_target_ms` of media AND enough
                // wall-clock time (2.5 s) for the first Whisper + LLM pass to complete.
                let prime_age = std::time::Duration::from_millis(config.delay_ms.min(2500));
                buffered_ahead >= prime_target_ms && oldest.received_at.elapsed() >= prime_age
            };

            if !ready {
                break;
            }

            if !init_sent {
                init_sent = true;
                playback_origin = Some((std::time::Instant::now(), oldest.ts_ms));
                if tx
                    .send(Ok(Bytes::from(std::mem::take(&mut init_segment))))
                    .await
                    .is_err()
                {
                    return Ok(());
                }
            }

            let oldest = delay_queue.pop_front().unwrap();
            let next_ts = delay_queue.front().unwrap().ts_ms;
            if !emit_fmp4_fragment_with_cues(
                oldest,
                base,
                next_ts,
                &sub_track_ids,
                &track_names,
                &mut seq_num,
                &mut track_cursors,
                &cue_queue,
                tx,
            )
            .await
            {
                return Ok(());
            }
        }
    }

    drop(reader_task);

    // Flush remaining buffered fragments cleanly on EOF.
    let _ = tokio::time::timeout(std::time::Duration::from_millis(1500), &mut audio_task.0).await;
    if !init_sent && !init_segment.is_empty() {
        let _ = tx.send(Ok(Bytes::from(std::mem::take(&mut init_segment)))).await;
    }
    let base = base_ts_ms.unwrap_or(0);
    while let Some(oldest) = delay_queue.pop_front() {
        let next_ts = delay_queue.front().map(|f| f.ts_ms).unwrap_or(u64::MAX);
        if !emit_fmp4_fragment_with_cues(
            oldest,
            base,
            next_ts,
            &sub_track_ids,
            &track_names,
            &mut seq_num,
            &mut track_cursors,
            &cue_queue,
            tx,
        )
        .await
        {
            break;
        }
    }

    Ok(())
}

struct ResolvedMedia {
    video_url: String,
    audio_url: Option<String>,
}

/// If `url` points to a multi-variant HLS master playlist (muxed or demuxed audio),
/// pick a single crisp HD variant (preferring 720p) plus its matching audio playlist if
/// demuxed so FFmpeg only downloads ONE stream instead of 5-6 simultaneous bitrate variants.
async fn resolve_hls_variant_url(master_url: &str) -> ResolvedMedia {
    let fallback = || ResolvedMedia {
        video_url: master_url.to_string(),
        audio_url: None,
    };

    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .user_agent(concat!("vlc-live-subs/", env!("CARGO_PKG_VERSION")))
        .build()
    {
        Ok(c) => c,
        Err(_) => return fallback(),
    };

    let Ok(resp) = client.get(master_url).send().await else {
        return fallback();
    };
    let final_url = resp.url().to_string();
    // A master playlist is a few KB; refuse anything that claims to be huge.
    if resp.content_length().is_some_and(|n| n > 2 * 1_048_576) {
        return fallback();
    }
    let Ok(body) = resp.text().await else {
        return fallback();
    };
    if body.len() > 2 * 1_048_576 {
        return fallback();
    }

    if !body.contains("#EXT-X-STREAM-INF:") {
        return fallback();
    }

    let lines: Vec<&str> = body.lines().map(str::trim).collect();

    // Parse any demuxed audio rendition groups: GROUP-ID -> preferred URI.
    let mut audio_groups: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    for &line in &lines {
        if !line.starts_with("#EXT-X-MEDIA:") || !line.contains("TYPE=AUDIO") {
            continue;
        }
        let Some(group_id) = extract_quoted_attr(line, "GROUP-ID=") else {
            continue;
        };
        let Some(uri) = extract_quoted_attr(line, "URI=") else {
            continue;
        };
        let resolved_audio = resolve_relative_url(&final_url, uri);
        let is_default = line.contains("DEFAULT=YES");
        if is_default || !audio_groups.contains_key(group_id) {
            audio_groups.insert(group_id.to_string(), resolved_audio);
        }
    }

    // Track (bandwidth, video_url, optional_audio_url).
    // Cap auto-selected HLS bitrate at <= 2.5 Mbps (540p/720p) so Wi-Fi/CDN hiccups never
    // starve VLC's live buffer, falling back to the lowest available variant if all exceed 2.5 Mbps.
    const MAX_LIVE_HLS_BW: u64 = 2_500_000;
    let mut best_smooth: Option<(u64, String, Option<String>)> = None;
    let mut lowest_any: Option<(u64, String, Option<String>)> = None;

    for i in 0..lines.len() {
        let line = lines[i];
        if !line.starts_with("#EXT-X-STREAM-INF:") {
            continue;
        }
        let Some(uri) = lines
            .get(i + 1)
            .copied()
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
        else {
            continue;
        };

        let audio_url = match extract_quoted_attr(line, "AUDIO=") {
            Some(group_id) => match audio_groups.get(group_id) {
                Some(u) => Some(u.clone()),
                None => return fallback(),
            },
            None => None,
        };

        let bw = extract_attr_u64(line, "BANDWIDTH=").unwrap_or(0);
        let height = extract_resolution_height(line).unwrap_or(0);
        let resolved = resolve_relative_url(&final_url, uri);

        if bw > 0 && bw <= MAX_LIVE_HLS_BW && (height == 0 || height <= 720) {
            if best_smooth.as_ref().map_or(true, |(b, _, _)| bw > *b) {
                best_smooth = Some((bw, resolved.clone(), audio_url.clone()));
            }
        }
        if lowest_any.as_ref().map_or(true, |(b, _, _)| bw < *b) {
            lowest_any = Some((bw, resolved, audio_url));
        }
    }

    if let Some((bw, video_url, audio_url)) = best_smooth.or(lowest_any) {
        // The playlist comes from the network: only follow variants that are HTTP(S) too.
        if !is_http_url(&video_url) || audio_url.as_deref().is_some_and(|a| !is_http_url(a)) {
            tracing::warn!("HLS playlist names a non-HTTP variant; playing the original address instead");
            return fallback();
        }
        tracing::info!(
            bandwidth = bw,
            video_url = %video_url,
            audio_url = ?audio_url,
            "resolved HLS master playlist to smooth live variant (<= 2.5 Mbps)"
        );
        return ResolvedMedia {
            video_url,
            audio_url,
        };
    }

    fallback()
}

fn extract_quoted_attr<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let idx = line.find(key)?;
    let rest = &line[idx + key.len()..];
    let after_open = rest.strip_prefix('"')?;
    let end = after_open.find('"')?;
    Some(&after_open[..end])
}

fn extract_attr_u64(line: &str, key: &str) -> Option<u64> {
    let idx = line.find(key)?;
    let rest = &line[idx + key.len()..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn extract_resolution_height(line: &str) -> Option<u64> {
    let idx = line.find("RESOLUTION=")?;
    let rest = &line[idx + "RESOLUTION=".len()..];
    let token = rest.split(',').next()?;
    let (_, h) = token.split_once('x')?;
    h.parse().ok()
}

fn resolve_relative_url(base: &str, rel: &str) -> String {
    if rel.starts_with("http://") || rel.starts_with("https://") {
        return rel.to_string();
    }
    let clean_base = base.split('?').next().unwrap_or(base);
    if rel.starts_with('/') {
        if let Some(scheme_end) = clean_base.find("://") {
            let after_scheme = &clean_base[scheme_end + 3..];
            let host_end = after_scheme.find('/').unwrap_or(after_scheme.len());
            return format!("{}{}", &clean_base[..scheme_end + 3 + host_end], rel);
        }
    }
    if let Some(last_slash) = clean_base.rfind('/') {
        return format!("{}{}", &clean_base[..=last_slash], rel);
    }
    rel.to_string()
}

#[allow(clippy::too_many_arguments)]
async fn emit_fmp4_fragment_with_cues(
    mut frag: BufferedFragment,
    base_ts_ms: u64,
    next_ts_ms: u64,
    sub_track_ids: &[u32],
    track_names: &[String],
    seq_num: &mut u32,
    track_cursors: &mut [u64],
    cue_queue: &Arc<Mutex<VecDeque<MultiTrackCue>>>,
    tx: &mpsc::Sender<Result<Bytes>>,
) -> bool {
    let mut cues = take_multi_cues_before(cue_queue, base_ts_ms, frag.ts_ms, next_ts_ms).await;
    let progress_banner = crate::models::current_on_screen_banner();

    // On the very first media fragment, if no speech has occurred yet (e.g., live TV music bumper),
    // emit either the live AI download/setup banner or a brief startup cue on every subtitle track.
    if !sub_track_ids.is_empty()
        && track_cursors.iter().all(|&c| c == 0)
        && cues.is_empty()
    {
        if let Some(banner) = progress_banner {
            cues.push(MultiTrackCue {
                start_ms: frag.ts_ms,
                duration_ms: 950,
                texts: vec![banner; track_names.len()],
                clear_after: true,
            });
        } else {
            let startup_texts: Vec<String> = track_names
                .iter()
                .map(|name| format!("{name} ready..."))
                .collect();
            cues.push(MultiTrackCue {
                start_ms: frag.ts_ms,
                duration_ms: 800,
                texts: startup_texts,
                clear_after: true,
            });
        }
    } else if cues.is_empty() {
        // While an AI model is downloading or loading into GPU/CPU on first use, stream live `%`
        // progress subtitles directly onto the VLC video every ~1 s; otherwise emit silent keepalives.
        let max_cursor = track_cursors.iter().copied().max().unwrap_or(0);
        if let Some(banner) = progress_banner {
            if !sub_track_ids.is_empty() && frag.ts_ms >= max_cursor.saturating_add(950) {
                cues.push(MultiTrackCue {
                    start_ms: frag.ts_ms,
                    duration_ms: 950,
                    texts: vec![banner; sub_track_ids.len()],
                    clear_after: true,
                });
            }
        } else {
            // Keep EVERY subtitle track continuously clocked within <= 1s during silence
            // so switching languages in VLC's Subtitles menu works instantaneously at any moment.
            for i in 0..sub_track_ids.len() {
                if frag.ts_ms >= track_cursors[i].saturating_add(1000) {
                    if let Some(keepalive) = build_tx3g_keepalive_fragment(
                        sub_track_ids[i],
                        *seq_num,
                        frag.ts_ms,
                        &mut track_cursors[i],
                    ) {
                        *seq_num = seq_num.wrapping_add(1);
                        if tx.send(Ok(Bytes::from(keepalive))).await.is_err() {
                            return false;
                        }
                    }
                }
            }
        }
    }

    // Emit matching subtitle fragments for every configured track right before the media fragment
    // so VLC's `substx3g` decoder has all languages queued ahead of video PTS.
    for cue in &cues {
        tracing::debug!(
            frag_ts_ms = frag.ts_ms,
            cue_start_ms = cue.start_ms,
            dur_ms = cue.duration_ms,
            clear_after = cue.clear_after,
            tracks = sub_track_ids.len(),
            primary = %cue.texts.first().map(String::as_str).unwrap_or(""),
            "emitted multi-track tx3g slice"
        );
        for i in 0..sub_track_ids.len() {
            let text = cue.texts.get(i).cloned().unwrap_or_default();
            let start_ms = cue.start_ms.max(track_cursors[i]);
            let single_cue = SubtitleCue {
                start_ms,
                duration_ms: cue.duration_ms,
                text,
            };
            let sub_frag = build_tx3g_subtitle_fragment_opts(
                sub_track_ids[i],
                *seq_num,
                &single_cue,
                &mut track_cursors[i],
                cue.clear_after,
            );
            *seq_num = seq_num.wrapping_add(1);
            if tx.send(Ok(Bytes::from(sub_frag))).await.is_err() {
                return false;
            }
        }
    }

    rewrite_moof_sequence_number(&mut frag.moof.payload, *seq_num);
    *seq_num = seq_num.wrapping_add(1);

    let moof_bytes = frag.moof.encode();
    let mdat_bytes = frag.mdat.encode();
    let mut combined = Vec::with_capacity(moof_bytes.len() + mdat_bytes.len());
    combined.extend_from_slice(&moof_bytes);
    combined.extend_from_slice(&mdat_bytes);

    tx.send(Ok(Bytes::from(combined))).await.is_ok()
}

#[cfg(test)]
mod hardening_tests {
    use super::*;

    fn cue(start_ms: u64, duration_ms: u64) -> MultiTrackCue {
        MultiTrackCue { start_ms, duration_ms, texts: vec!["x".into()], clear_after: true }
    }

    #[tokio::test]
    async fn late_cues_are_trimmed_or_dropped_not_shifted() {
        let q = Arc::new(Mutex::new(VecDeque::from(vec![
            cue(0, 1_000),     // ended before the cluster: dropped
            cue(1_500, 2_000), // 1 s late: keeps its last 1.5 s
            cue(3_200, 500),   // on time
        ])));
        let got = take_multi_cues_before(&q, 0, 2_000, 4_000).await;
        assert_eq!(got.len(), 2);
        assert_eq!((got[0].start_ms, got[0].duration_ms), (2_000, 1_185)); // trimmed to 15 ms before the next cue
        assert_eq!(got[1].start_ms, 3_200);
    }

    #[tokio::test]
    async fn asr_queue_skips_oldest_speech_when_behind() {
        let q = AsrQueue::new(5_000); // holds at most 20 s
        for i in 0..30u64 {
            q.push(AsrItem::Segment { samples: Vec::new(), start_ms: i * 1_000, duration_ms: 1_000 });
            q.push(AsrItem::Clock { audio_ms: i * 1_000, in_speech: false });
        }
        q.finish();
        let mut segments = Vec::new();
        while let Some(item) = q.pop().await {
            if let AsrItem::Segment { start_ms, .. } = item {
                segments.push(start_ms);
            }
        }
        assert_eq!(segments.len(), 20);
        assert_eq!(segments[0], 10_000);
    }

    #[tokio::test]
    async fn abandoned_asr_queue_stops_the_worker() {
        let q = AsrQueue::new(5_000);
        q.push(AsrItem::Segment { samples: Vec::new(), start_ms: 0, duration_ms: 1_000 });
        drop(AsrQueueCloser(Arc::clone(&q)));
        assert!(q.pop().await.is_none());
    }

    #[test]
    fn inputs_get_a_narrow_protocol_whitelist() {
        assert_eq!(input_protocol_whitelist("https://x/y.m3u8"), "http,https,tcp,tls,crypto,httpproxy");
        assert_eq!(input_protocol_whitelist("/Users/me/a.mp4"), "file,crypto");
    }
}
