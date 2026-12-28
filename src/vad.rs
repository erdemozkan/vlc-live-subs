use std::path::Path;

use anyhow::{Context, Result};
use whisper_rs::{WhisperVadContext, WhisperVadContextParams};

/// Sample rate expected by both Silero VAD and Whisper (16 kHz).
pub const SAMPLE_RATE: usize = 16_000;
/// Silero VAD window size: 512 samples = 32 ms at 16 kHz.
pub const VAD_WINDOW_SAMPLES: usize = 512;
/// Processing step size: 5 windows = 2560 samples = 160 ms.
pub const STEP_SAMPLES: usize = VAD_WINDOW_SAMPLES * 5;
/// Context window fed to Silero VAD on each step so its LSTM has warmup history (16 windows = 512 ms).
const CONTEXT_SAMPLES: usize = VAD_WINDOW_SAMPLES * 16;

/// A completed speech phrase ready for Whisper transcription.
#[derive(Debug, Clone)]
pub struct SpeechSegment {
    pub start_ms: u64,
    pub duration_ms: u64,
    pub samples: Vec<f32>,
}

/// Configuration for pause-aligned live VAD segmentation.
#[derive(Debug, Clone)]
pub struct VadConfig {
    /// Probability threshold above which audio is considered active speech.
    pub speech_threshold: f32,
    /// Probability threshold below which audio is considered a pause/silence.
    pub silence_threshold: f32,
    /// Silence duration (ms) needed to finalize a natural phrase.
    pub min_silence_ms: u64,
    /// Minimum speech length (ms) before emitting a phrase.
    pub min_speech_ms: u64,
    /// Maximum utterance duration (ms) before smart dip-splitting to stay inside the delay buffer.
    pub max_utterance_ms: u64,
}

impl VadConfig {
    /// Derive sensible real-time VAD bounds from the proxy's `delay_ms` budget.
    pub fn for_delay_ms(delay_ms: u64) -> Self {
        // Hold full natural sentences (3.8-4.8 s) before dip-splitting so Whisper hears
        // whole clauses instead of 1.5 s half-words (also cuts Whisper CPU encoder calls ~2.5x!).
        // Require 500 ms of silence to finalize a phrase so 250-350 ms mid-sentence breaths
        // don't chop sentences in half.
        let max_utterance_ms = delay_ms.saturating_sub(2500).clamp(3600, 4800);
        Self {
            speech_threshold: 0.45,
            silence_threshold: 0.35,
            min_silence_ms: 500,
            min_speech_ms: 350,
            max_utterance_ms,
        }
    }
}

/// Streaming Silero VAD segmenter that groups 16 kHz PCM into natural phrases,
/// skipping silence and splitting long nonstop sentences at inter-word dips
/// instead of rigid mid-word timer boundaries.
pub struct SileroVadSegmenter {
    ctx: WhisperVadContext,
    cfg: VadConfig,
    /// Rolling 512 ms PCM tail for Silero LSTM warmup on each 160 ms step.
    context_ring: Vec<f32>,
    /// Pre-roll buffer (160 ms) prepended when speech starts so initial consonants aren't clipped.
    pre_roll: Vec<f32>,
    /// Active speech accumulator.
    in_speech: bool,
    utterance_start_ms: u64,
    speech_buf: Vec<f32>,
    trailing_silence_ms: u64,
    /// Total samples ingested so far.
    total_samples: u64,
}

impl SileroVadSegmenter {
    pub fn new(vad_model_path: &Path, cfg: VadConfig) -> Result<Self> {
        let mut ctx_params = WhisperVadContextParams::default();
        // One thread: the model is tiny, and whisper.cpp's threads wait for each other by spinning.
        // A second one fights Whisper's own threads on a 4-thread PC when a video starts, and the
        // first sentence then takes many seconds instead of two.
        ctx_params.set_n_threads(1);
        ctx_params.set_use_gpu(false); // Tiny ~885 KB Silero LSTM is fastest (<0.5 ms) on CPU.

        let path_str = vad_model_path
            .to_str()
            .context("VAD model path contains invalid UTF-8")?;
        let ctx = WhisperVadContext::new(path_str, ctx_params)
            .with_context(|| format!("failed to load Silero VAD model from {}", vad_model_path.display()))?;

        Ok(Self {
            ctx,
            cfg,
            context_ring: Vec::with_capacity(CONTEXT_SAMPLES + STEP_SAMPLES),
            pre_roll: Vec::with_capacity(STEP_SAMPLES),
            in_speech: false,
            utterance_start_ms: 0,
            speech_buf: Vec::with_capacity(SAMPLE_RATE * 5),
            trailing_silence_ms: 0,
            total_samples: 0,
        })
    }

    /// Anchor the segmenter's sample counter to the stream's elapsed PCM sample count when
    /// models finished downloading/loading mid-stream so subtitle timestamps stay 100% synced.
    pub fn set_initial_samples(&mut self, initial_samples: u64) {
        self.total_samples = initial_samples;
    }

    /// Push a chunk of 16 kHz mono samples (typically `STEP_SAMPLES` = 160 ms) and return
    /// any completed natural speech segments ready for Whisper.
    pub fn push_samples(&mut self, samples: &[f32]) -> Vec<SpeechSegment> {
        let mut emitted = Vec::new();
        let step_start_samples = self.total_samples;
        self.total_samples += samples.len() as u64;

        // Update rolling context ring and evaluate Silero VAD on the tail.
        self.context_ring.extend_from_slice(samples);
        if self.context_ring.len() > CONTEXT_SAMPLES {
            let excess = self.context_ring.len() - CONTEXT_SAMPLES;
            self.context_ring.drain(..excess);
        }

        let step_windows = (samples.len() / VAD_WINDOW_SAMPLES).max(1);
        let max_prob = if self.context_ring.len() >= VAD_WINDOW_SAMPLES
            && self.ctx.detect_speech(&self.context_ring).is_ok()
        {
            let probs = self.ctx.probabilities();
            let tail_start = probs.len().saturating_sub(step_windows);
            probs[tail_start..]
                .iter()
                .copied()
                .fold(0.0f32, f32::max)
        } else {
            0.0
        };

        let step_ms = (samples.len() as u64 * 1000) / SAMPLE_RATE as u64;

        if !self.in_speech {
            if max_prob >= self.cfg.speech_threshold {
                self.in_speech = true;
                self.trailing_silence_ms = 0;
                self.speech_buf.clear();

                // Prepend pre-roll so the attack of the first word isn't clipped by Whisper,
                // while anchoring `utterance_start_ms` to the actual speech onset (avoiding ~160ms early bias).
                self.utterance_start_ms = step_start_samples * 1000 / SAMPLE_RATE as u64;
                self.speech_buf.extend_from_slice(&self.pre_roll);
                self.speech_buf.extend_from_slice(samples);
                self.pre_roll.clear();
            } else {
                // Keep latest 160 ms as pre-roll while waiting for speech.
                self.pre_roll.clear();
                let keep = samples.len().min(STEP_SAMPLES);
                self.pre_roll.extend_from_slice(&samples[samples.len() - keep..]);
            }
            return emitted;
        }

        // Currently inside speech
        self.speech_buf.extend_from_slice(samples);
        if max_prob < self.cfg.silence_threshold {
            self.trailing_silence_ms += step_ms;
        } else {
            self.trailing_silence_ms = 0;
        }

        let utt_ms = (self.speech_buf.len() as u64 * 1000) / SAMPLE_RATE as u64;

        // Trigger 1: Natural pause detected -> flush clean complete phrase.
        if self.trailing_silence_ms >= self.cfg.min_silence_ms {
            if utt_ms >= self.cfg.min_speech_ms {
                let seg = SpeechSegment {
                    start_ms: self.utterance_start_ms,
                    duration_ms: utt_ms,
                    samples: std::mem::take(&mut self.speech_buf),
                };
                emitted.push(seg);
            } else {
                self.speech_buf.clear();
            }
            self.in_speech = false;
            self.trailing_silence_ms = 0;
            return emitted;
        }

        // Trigger 2: Nonstop speaker approaching delay budget -> split cleanly at the
        // lowest speech-probability / lowest-energy inter-word dip in the second half.
        if utt_ms >= self.cfg.max_utterance_ms {
            if let Some(seg) = self.split_at_best_dip() {
                emitted.push(seg);
            }
        }

        emitted
    }

    /// Returns true while the speaker is actively speaking (audio buffered inside `speech_buf`).
    pub fn is_in_speech(&self) -> bool {
        self.in_speech
    }

    /// Flush any remaining buffered speech at end-of-stream.
    pub fn flush(&mut self) -> Option<SpeechSegment> {
        if !self.in_speech || self.speech_buf.is_empty() {
            return None;
        }
        let utt_ms = (self.speech_buf.len() as u64 * 1000) / SAMPLE_RATE as u64;
        self.in_speech = false;
        self.trailing_silence_ms = 0;
        if utt_ms < self.cfg.min_speech_ms {
            self.speech_buf.clear();
            return None;
        }
        Some(SpeechSegment {
            start_ms: self.utterance_start_ms,
            duration_ms: utt_ms,
            samples: std::mem::take(&mut self.speech_buf),
        })
    }

    /// Run Silero VAD over the accumulated speech buffer and pick the cleanest inter-word
    /// split point in `[45% .. 92%]` of the buffer, preserving the tail for the next phrase.
    fn split_at_best_dip(&mut self) -> Option<SpeechSegment> {
        let total = self.speech_buf.len();
        if total < VAD_WINDOW_SAMPLES * 4 {
            return None;
        }

        let probs: Vec<f32> = if self.ctx.detect_speech(&self.speech_buf).is_ok() {
            self.ctx.probabilities().to_vec()
        } else {
            Vec::new()
        };

        let split_sample = find_best_dip_sample(&self.speech_buf, &probs);
        let head = self.speech_buf[..split_sample].to_vec();
        let tail = self.speech_buf[split_sample..].to_vec();

        let head_dur_ms = (head.len() as u64 * 1000) / SAMPLE_RATE as u64;
        let seg = SpeechSegment {
            start_ms: self.utterance_start_ms,
            duration_ms: head_dur_ms,
            samples: head,
        };

        self.utterance_start_ms += head_dur_ms;
        self.speech_buf = tail;
        self.trailing_silence_ms = 0;
        Some(seg)
    }
}

/// Find the sample index in `[45% .. 92%]` with the lowest combined VAD probability and
/// short-window RMS energy, landing cleanly on an inter-word pause or breath.
pub fn find_best_dip_sample(samples: &[f32], probs: &[f32]) -> usize {
    let num_windows = samples.len() / VAD_WINDOW_SAMPLES;
    if num_windows < 4 {
        return samples.len();
    }

    let start_w = (num_windows * 45) / 100;
    let end_w = ((num_windows * 92) / 100).max(start_w + 1).min(num_windows);

    let mut energies = Vec::with_capacity(num_windows);
    let mut max_rms = 1e-6f32;
    for w in 0..num_windows {
        let slice = &samples[w * VAD_WINDOW_SAMPLES..(w + 1) * VAD_WINDOW_SAMPLES];
        let sum_sq: f32 = slice.iter().map(|&s| s * s).sum();
        let rms = (sum_sq / slice.len() as f32).sqrt();
        max_rms = max_rms.max(rms);
        energies.push(rms);
    }

    // Use a 3-window (~96 ms) triangular filter [0.25, 0.50, 0.25] so brief 32 ms
    // unvoiced consonants aren't mistaken for pauses while centering splits cleanly
    // on genuine inter-word gaps.
    let mut best_w = end_w - 1;
    let mut best_score = f32::MAX;
    for w in start_w..end_w {
        let mut weighted_sum = 0.0f32;
        let mut weight_total = 0.0f32;
        for (offset, weight) in [(-1isize, 0.25f32), (0, 0.50), (1, 0.25)] {
            let idx = w as isize + offset;
            if idx >= 0 && (idx as usize) < num_windows {
                let dw = idx as usize;
                let p = probs.get(dw).copied().unwrap_or(0.5);
                let norm_e = energies[dw] / max_rms;
                weighted_sum += (p * 0.65 + norm_e * 0.35) * weight;
                weight_total += weight;
            }
        }
        let score = weighted_sum / weight_total;
        if score < best_score {
            best_score = score;
            best_w = w;
        }
    }

    // Cut at the midpoint of the quietest 32 ms window.
    (best_w * VAD_WINDOW_SAMPLES + VAD_WINDOW_SAMPLES / 2).min(samples.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dip_finder_picks_silent_gap_between_words() {
        // 100 windows (~3.2s): loud speech everywhere except a brief quiet gap at window 70.
        let num_w = 100;
        let mut samples = vec![0.4f32; num_w * VAD_WINDOW_SAMPLES];
        let mut probs = vec![0.95f32; num_w];
        for s in &mut samples[70 * VAD_WINDOW_SAMPLES..71 * VAD_WINDOW_SAMPLES] {
            *s = 0.001;
        }
        probs[70] = 0.05;

        let split = find_best_dip_sample(&samples, &probs);
        let expected_start = 70 * VAD_WINDOW_SAMPLES;
        let expected_end = 71 * VAD_WINDOW_SAMPLES;
        assert!(
            split >= expected_start && split <= expected_end,
            "expected split inside quiet window 70 ({expected_start}..{expected_end}), got {split}"
        );
    }
}
