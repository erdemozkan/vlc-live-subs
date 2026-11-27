/// Sentence-complete buffering & readable subtitle chunking.
///
/// Translating short 2-3s speech fragments in isolation destroys grammar in verb-final
/// languages like Turkish, German, and Japanese. `SentenceAccumulator` holds incomplete
/// clauses inside the proxy's delay buffer until a real sentence boundary, a long pause,
/// or the delay-budget safety ceiling is reached — then flushes the whole sentence for
/// translation and distributes the result cleanly across the sentence's original timestamps.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletedSentence {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    pub detected_lang: String,
}

#[derive(Debug, Clone)]
struct PendingSentence {
    start_ms: u64,
    end_ms: u64,
    text: String,
    detected_lang: String,
}

pub struct SentenceAccumulator {
    pending: Option<PendingSentence>,
    /// Maximum time (ms) we may hold a sentence open from its start before force-flushing,
    /// leaving headroom for Whisper + translator inference inside the proxy delay buffer.
    max_hold_ms: u64,
    /// Silence gap (ms) after the latest speech fragment that flushes even without punctuation.
    pause_flush_ms: u64,
    /// Rolling recent words used as Whisper's `initial_prompt` for continuity across chunks.
    recent_words: Vec<String>,
    /// Last emitted normalized text + its `end_ms` to suppress Whisper repeat-loop hallucinations.
    last_emitted: Option<(String, u64)>,
}

impl SentenceAccumulator {
    pub fn for_delay_ms(delay_ms: u64) -> Self {
        // Leave ~1.8 s headroom inside delay_ms for parallel Whisper + batched translation.
        let max_hold_ms = delay_ms.saturating_sub(1800).clamp(2600, 6800);
        Self {
            pending: None,
            max_hold_ms,
            pause_flush_ms: 900,
            recent_words: Vec::new(),
            last_emitted: None,
        }
    }

    fn accept_completed(&mut self, sent: CompletedSentence) -> Option<CompletedSentence> {
        let norm = normalize_sentence(&sent.text);
        if norm.is_empty() {
            return None;
        }
        if let Some((ref prev_norm, prev_end)) = self.last_emitted {
            if *prev_norm == norm && sent.start_ms <= prev_end.saturating_add(4000) {
                tracing::debug!(
                    text = %sent.text,
                    start_ms = sent.start_ms,
                    "suppressed duplicate Whisper repeat-loop sentence"
                );
                return None;
            }
        }
        self.last_emitted = Some((norm, sent.end_ms));
        Some(sent)
    }

    /// Last ~16 words of confirmed transcript for Whisper `initial_prompt` continuity.
    pub fn whisper_prompt(&self) -> Option<String> {
        if self.recent_words.is_empty() {
            None
        } else {
            Some(self.recent_words.join(" "))
        }
    }

    fn record_prompt_words(&mut self, text: &str) {
        for w in text.split_whitespace() {
            self.recent_words.push(w.to_string());
        }
        const MAX_PROMPT_WORDS: usize = 16;
        if self.recent_words.len() > MAX_PROMPT_WORDS {
            let drop_n = self.recent_words.len() - MAX_PROMPT_WORDS;
            self.recent_words.drain(..drop_n);
        }
    }

    /// Ingest a newly transcribed Whisper fragment and return zero or more complete sentences
    /// ready for translation.
    pub fn push_fragment(
        &mut self,
        start_ms: u64,
        end_ms: u64,
        text: &str,
        detected_lang: &str,
    ) -> Vec<CompletedSentence> {
        let mut ready = Vec::new();
        let cleaned = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if cleaned.is_empty() {
            return ready;
        }
        let end_ms = end_ms.max(start_ms + 200);
        self.record_prompt_words(&cleaned);

        // If a long silence gap preceded this fragment, finalize the previous pending sentence.
        if let Some(ref p) = self.pending {
            if start_ms.saturating_sub(p.end_ms) >= self.pause_flush_ms {
                if let Some(prev) = self.pending.take() {
                    if let Some(c) = self.accept_completed(into_completed(prev)) {
                        ready.push(c);
                    }
                }
            }
        }

        // Append to pending buffer or start a new one.
        match &mut self.pending {
            Some(p) => {
                if !p.text.is_empty() {
                    p.text.push(' ');
                }
                p.text.push_str(&cleaned);
                p.end_ms = p.end_ms.max(end_ms);
                p.detected_lang = detected_lang.to_string();
            }
            None => {
                self.pending = Some(PendingSentence {
                    start_ms,
                    end_ms,
                    text: cleaned,
                    detected_lang: detected_lang.to_string(),
                });
            }
        }

        // 1. Extract any complete sentence(s) terminated by `.`, `?`, `!`, etc.
        while let Some(mut p) = self.pending.take() {
            if let Some(split_byte) = find_sentence_split_byte(&p.text) {
                let head = p.text[..split_byte].trim().to_string();
                let tail = p.text[split_byte..].trim().to_string();
                if tail.is_empty() {
                    // Whisper frequently appends a fake `.` at the end of a short cut-off clause
                    // ending in a dangling preposition/article/auxiliary (e.g. "are all pushing for.",
                    // "from this war is."). Strip that fake `.` and keep merging until a real end
                    // or `max_hold_ms` / `pause_flush_ms`.
                    let held_ms = p.end_ms.saturating_sub(p.start_ms);
                    if held_ms < self.max_hold_ms && ends_with_dangling_period(&head) {
                        p.text = head.trim_end_matches('.').trim_end().to_string();
                        self.pending = Some(p);
                        break;
                    }
                    if let Some(c) = self.accept_completed(CompletedSentence {
                        start_ms: p.start_ms,
                        end_ms: p.end_ms,
                        text: head,
                        detected_lang: p.detected_lang,
                    }) {
                        ready.push(c);
                    }
                } else {
                    let total_chars = (head.chars().count() + tail.chars().count()).max(1);
                    let dur = p.end_ms.saturating_sub(p.start_ms);
                    let split_ms = p
                        .start_ms
                        .saturating_add(dur * head.chars().count() as u64 / total_chars as u64)
                        .clamp(p.start_ms + 200, p.end_ms.saturating_sub(150).max(p.start_ms + 200));
                    if let Some(c) = self.accept_completed(CompletedSentence {
                        start_ms: p.start_ms,
                        end_ms: split_ms,
                        text: head,
                        detected_lang: p.detected_lang.clone(),
                    }) {
                        ready.push(c);
                    }
                    p.start_ms = split_ms;
                    p.text = tail;
                    self.pending = Some(p);
                    continue;
                }
            } else {
                self.pending = Some(p);
                break;
            }
        }

        // 2. Safety ceiling: if the remaining incomplete sentence has been held long enough
        //    to approach our delay budget, flush at the cleanest comma/clause boundary (or all).
        if let Some(p) = self.pending.as_ref() {
            if p.end_ms.saturating_sub(p.start_ms) >= self.max_hold_ms {
                let p = self.pending.take().unwrap();
                if let Some((head, tail)) = split_at_clause_boundary(&p.text) {
                    let total_chars = (head.chars().count() + tail.chars().count()).max(1);
                    let dur = p.end_ms.saturating_sub(p.start_ms);
                    let split_ms = p
                        .start_ms
                        .saturating_add(dur * head.chars().count() as u64 / total_chars as u64)
                        .clamp(p.start_ms + 250, p.end_ms.saturating_sub(150).max(p.start_ms + 250));
                    if let Some(c) = self.accept_completed(CompletedSentence {
                        start_ms: p.start_ms,
                        end_ms: split_ms,
                        text: head,
                        detected_lang: p.detected_lang.clone(),
                    }) {
                        ready.push(c);
                    }
                    self.pending = Some(PendingSentence {
                        start_ms: split_ms,
                        end_ms: p.end_ms,
                        text: tail,
                        detected_lang: p.detected_lang,
                    });
                } else if let Some(c) = self.accept_completed(into_completed(p)) {
                    ready.push(c);
                }
            }
        }

        ready
    }

    /// Called on every audio step so a pending sentence with no terminal punctuation still
    /// flushes promptly after `pause_flush_ms` of genuine silence (only when `in_speech` is false!)
    /// or when `max_hold_ms` approaches the proxy delay budget.
    pub fn poll_audio_clock(
        &mut self,
        current_audio_ms: u64,
        in_speech: bool,
    ) -> Option<CompletedSentence> {
        let should_flush = match self.pending.as_ref() {
            Some(p) => {
                (!in_speech && current_audio_ms.saturating_sub(p.end_ms) >= self.pause_flush_ms)
                    || current_audio_ms.saturating_sub(p.start_ms) >= self.max_hold_ms
            }
            None => false,
        };
        if should_flush {
            let p = self.pending.take()?;
            self.accept_completed(into_completed(p))
        } else {
            None
        }
    }

    /// Flush any pending speech at end-of-stream.
    pub fn flush(&mut self) -> Option<CompletedSentence> {
        let p = self.pending.take()?;
        self.accept_completed(into_completed(p))
    }
}

fn into_completed(p: PendingSentence) -> CompletedSentence {
    CompletedSentence {
        start_ms: p.start_ms,
        end_ms: p.end_ms,
        text: p.text,
        detected_lang: p.detected_lang,
    }
}

fn normalize_sentence(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Detect when Whisper ends an incomplete clause with a fake `.` right after a dangling
/// preposition, article, conjunction, or auxiliary verb (e.g. `"are all pushing for."`,
/// `"from this war is."`, `"Initially related to."`).
fn ends_with_dangling_period(text: &str) -> bool {
    let trimmed = text.trim();
    if !trimmed.ends_with('.') || trimmed.ends_with("...") {
        return false;
    }
    let without_dot = trimmed.trim_end_matches('.').trim_end();
    let last_word = without_dot
        .split_whitespace()
        .last()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_alphabetic())
        .to_ascii_lowercase();
    matches!(
        last_word.as_str(),
        "a" | "an"
            | "the"
            | "of"
            | "to"
            | "in"
            | "for"
            | "with"
            | "on"
            | "at"
            | "by"
            | "from"
            | "into"
            | "about"
            | "and"
            | "or"
            | "but"
            | "that"
            | "this"
            | "these"
            | "those"
            | "all"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "could"
            | "would"
            | "should"
            | "can"
            | "will"
            | "must"
            | "have"
            | "has"
            | "had"
            | "der"
            | "die"
            | "das"
            | "den"
            | "dem"
            | "ein"
            | "eine"
            | "einen"
            | "und"
            | "oder"
            | "aber"
            | "für"
            | "mit"
            | "von"
            | "zu"
            | "auf"
            | "bei"
    )
}

/// Find the byte index immediately after the first genuine sentence-ending punctuation
/// (`.`, `?`, `!`, `…`, `。`, `？`, `！`), skipping common abbreviations like `Dr.`, `Mr.`, `z.B.`.
fn find_sentence_split_byte(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    for (idx, ch) in text.char_indices() {
        let is_terminal = matches!(ch, '.' | '?' | '!' | '…' | '。' | '？' | '！');
        if !is_terminal {
            continue;
        }
        let mut end = idx + ch.len_utf8();

        // Consume consecutive terminal marks (e.g. `...`, `?!`) and closing quotes/parens.
        while end < bytes.len() {
            let next_ch = text[end..].chars().next().unwrap();
            if matches!(next_ch, '.' | '?' | '!' | '"' | '\'' | ')' | '»' | '”' | '’') {
                end += next_ch.len_utf8();
            } else {
                break;
            }
        }

        // Must be at end-of-string OR followed by whitespace (don't split decimals like `3.14`).
        if end < bytes.len() && !text[end..].starts_with(char::is_whitespace) {
            continue;
        }

        // Skip common abbreviations ending in `.`
        if ch == '.' && is_abbreviation(&text[..idx + 1]) {
            continue;
        }

        return Some(end);
    }
    None
}

fn is_abbreviation(prefix_with_dot: &str) -> bool {
    let word = prefix_with_dot
        .split_whitespace()
        .last()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_alphabetic() && c != '.');
    let lower = word.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "dr."
            | "mr."
            | "mrs."
            | "ms."
            | "prof."
            | "st."
            | "nr."
            | "ca."
            | "vs."
            | "etc."
            | "z.b."
            | "d.h."
            | "u.a."
            | "bzw."
            | "mio."
            | "mrd."
            | "u.s."
            | "u.s.a."
            | "a.m."
            | "p.m."
    ) {
        return true;
    }
    // Single-letter initial like "J." or "A."
    let letters: Vec<char> = lower.chars().filter(|c| c.is_alphabetic()).collect();
    letters.len() == 1
}

/// If a long unpunctuated sentence has a natural comma/semicolon/colon clause break in its
/// middle-to-late range `[35%..85%]`, split right after the punctuation so the flushed clause
/// remains grammatical and the remainder joins the next sentence.
fn split_at_clause_boundary(text: &str) -> Option<(String, String)> {
    let total_chars = text.chars().count();
    if total_chars < 30 {
        return None;
    }
    let min_pos = total_chars * 35 / 100;
    let max_pos = total_chars * 85 / 100;
    let mut best_byte: Option<usize> = None;

    for (char_idx, (byte_idx, ch)) in text.char_indices().enumerate() {
        if char_idx < min_pos || char_idx > max_pos {
            continue;
        }
        if matches!(ch, ',' | ';' | ':') {
            let after = byte_idx + ch.len_utf8();
            if after < text.len() && text[after..].starts_with(char::is_whitespace) {
                best_byte = Some(after);
            }
        }
    }

    let split_byte = best_byte?;
    let head = text[..split_byte].trim().to_string();
    let tail = text[split_byte..].trim().to_string();
    if head.is_empty() || tail.is_empty() {
        return None;
    }
    Some((head, tail))
}

/// Split a completed multi-track translated sentence into 1..3 readable subtitle cues
/// (never breaking inside words), allocating `[start_ms .. end_ms]` proportionally.
pub fn distribute_sentence_cues(
    start_ms: u64,
    end_ms: u64,
    track_texts: Vec<String>,
) -> Vec<(u64, u64, Vec<String>)> {
    let total_dur = end_ms.saturating_sub(start_ms).max(500);
    let max_chars = track_texts
        .iter()
        .map(|t| t.chars().count())
        .max()
        .unwrap_or(0);

    // Keep short/medium complete sentences on screen as ONE whole readable cue (1-2 lines).
    const MAX_CHARS_PER_CUE: usize = 86;
    let num_parts = if max_chars <= MAX_CHARS_PER_CUE || total_dur < 3000 {
        1
    } else {
        let by_len = max_chars.div_ceil(MAX_CHARS_PER_CUE);
        let by_dur = (total_dur / 1600) as usize;
        by_len.min(by_dur).clamp(1, 3)
    };

    if num_parts <= 1 {
        return vec![(start_ms, total_dur, track_texts)];
    }

    // Split each language track independently into `num_parts` balanced word-boundary segments.
    let split_tracks: Vec<Vec<String>> = track_texts
        .iter()
        .map(|text| split_text_balanced(text, num_parts))
        .collect();

    // Compute proportional durations based on average part length across tracks.
    let mut weights: Vec<usize> = vec![0; num_parts];
    for track_parts in &split_tracks {
        for (i, part) in track_parts.iter().enumerate() {
            weights[i] += part.chars().count().max(1);
        }
    }
    let total_weight: usize = weights.iter().sum::<usize>().max(1);

    let mut out = Vec::with_capacity(num_parts);
    let mut cursor = start_ms;
    for part_idx in 0..num_parts {
        let dur = if part_idx + 1 == num_parts {
            (start_ms + total_dur).saturating_sub(cursor).max(300)
        } else {
            ((total_dur * weights[part_idx] as u64) / total_weight as u64).max(400)
        };
        let texts_for_part: Vec<String> = split_tracks
            .iter()
            .map(|tp| tp.get(part_idx).cloned().unwrap_or_default())
            .collect();
        out.push((cursor, dur, texts_for_part));
        cursor = cursor.saturating_add(dur);
    }

    out
}

/// Split `text` into `parts` balanced word-boundary chunks, preferring comma/clause boundaries
/// near the ideal target split point.
fn split_text_balanced(text: &str, parts: usize) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if parts <= 1 || words.len() <= parts {
        let mut res = vec![text.trim().to_string()];
        while res.len() < parts {
            res.push(String::new());
        }
        return res;
    }

    let total_chars: usize = words.iter().map(|w| w.chars().count() + 1).sum();
    let mut out = Vec::with_capacity(parts);
    let mut start_word = 0usize;

    for p in 0..parts {
        if p + 1 == parts {
            out.push(words[start_word..].join(" "));
            break;
        }
        let remaining_parts = parts - p;
        let remaining_chars: usize = words[start_word..]
            .iter()
            .map(|w| w.chars().count() + 1)
            .sum();
        let target = remaining_chars / remaining_parts;

        let mut acc = 0usize;
        let mut best_end = start_word + 1;
        let mut best_score = usize::MAX;
        let max_end = words.len() - (remaining_parts - 1);

        for end in (start_word + 1)..=max_end {
            acc += words[end - 1].chars().count() + 1;
            let dist = acc.abs_diff(target);
            // Slight bonus for landing right after a comma/semicolon/colon.
            let punct_bonus = if words[end - 1].ends_with([',', ';', ':']) {
                (total_chars / (parts * 6)).min(12)
            } else {
                0
            };
            let score = dist.saturating_sub(punct_bonus);
            if score < best_score {
                best_score = score;
                best_end = end;
            }
        }

        out.push(words[start_word..best_end].join(" "));
        start_word = best_end;
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_split_german_clauses_until_period() {
        let mut acc = SentenceAccumulator::for_delay_ms(8000);
        // First half has no verb yet -> held!
        let r1 = acc.push_fragment(1000, 3200, "Die Bundesregierung hat heute in Berlin", "de");
        assert!(r1.is_empty());

        // Second half finishes the sentence with verb + period -> flushed whole!
        let r2 = acc.push_fragment(3250, 5600, "ein neues Gesetz beschlossen.", "de");
        assert_eq!(r2.len(), 1);
        assert_eq!(r2[0].start_ms, 1000);
        assert_eq!(r2[0].end_ms, 5600);
        assert_eq!(
            r2[0].text,
            "Die Bundesregierung hat heute in Berlin ein neues Gesetz beschlossen."
        );
    }

    #[test]
    fn splits_mid_segment_sentence_boundary_and_carries_next() {
        let mut acc = SentenceAccumulator::for_delay_ms(8000);
        let r1 = acc.push_fragment(1000, 4000, "Danke schön. Und heute sprechen wir", "de");
        assert_eq!(r1.len(), 1);
        assert_eq!(r1[0].text, "Danke schön.");

        let r2 = acc.push_fragment(4050, 5500, "über das Wetter!", "de");
        assert_eq!(r2.len(), 1);
        assert_eq!(r2[0].text, "Und heute sprechen wir über das Wetter!");
    }

    #[test]
    fn does_not_split_abbreviations_or_decimals() {
        let mut acc = SentenceAccumulator::for_delay_ms(8000);
        let r1 = acc.push_fragment(0, 2000, "Dr. Müller sagte 3.14 Prozent", "de");
        assert!(r1.is_empty());

        let r2 = acc.push_fragment(2100, 3200, "sind genug.", "de");
        assert_eq!(r2.len(), 1);
        assert_eq!(r2[0].text, "Dr. Müller sagte 3.14 Prozent sind genug.");
    }

    #[test]
    fn flushes_unpunctuated_speech_after_silence_timeout() {
        let mut acc = SentenceAccumulator::for_delay_ms(8000);
        assert!(acc.push_fragment(1000, 2500, "Hello everyone", "en").is_empty());
        // While speaker is still speaking, do NOT flush early on silence timeout!
        assert!(acc.poll_audio_clock(3500, true).is_none());
        // Once silent for >= 900 ms, flush promptly.
        assert!(acc.poll_audio_clock(3200, false).is_none());
        let flushed = acc.poll_audio_clock(3500, false).unwrap();
        assert_eq!(flushed.text, "Hello everyone");
    }

    #[test]
    fn distributes_long_sentence_cleanly_across_word_boundaries() {
        let cues = distribute_sentence_cues(
            1000,
            6000,
            vec![
                "Die Bundesregierung hat heute in Berlin ein sehr wichtiges neues Gesetz für alle Bürger beschlossen.".into(),
                "Federal hükümet bugün Berlin'de tüm vatandaşlar için çok önemli yeni bir yasa çıkardı.".into(),
            ],
        );
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].0, 1000);
        assert_eq!(cues[0].1 + cues[1].1, 5000);
        assert_eq!(
            format!("{} {}", cues[0].2[1], cues[1].2[1]),
            "Federal hükümet bugün Berlin'de tüm vatandaşlar için çok önemli yeni bir yasa çıkardı."
        );
    }

    #[test]
    fn suppresses_whisper_repeat_loop() {
        let mut acc = SentenceAccumulator::for_delay_ms(7000);
        let r1 = acc.push_fragment(267_200, 267_400, "The green revolution.", "en");
        assert_eq!(r1.len(), 1);
        // Repeating the identical phrase 200 ms later must be suppressed.
        let r2 = acc.push_fragment(267_400, 267_600, "The green revolution.", "en");
        assert!(r2.is_empty());
        let r3 = acc.push_fragment(267_600, 267_800, "The green revolution.", "en");
        assert!(r3.is_empty());
    }

    #[test]
    fn holds_dangling_preposition_with_fake_whisper_period() {
        let mut acc = SentenceAccumulator::for_delay_ms(7000);
        // Whisper often terminates cut-off clauses with a fake `.` after a preposition/auxiliary.
        let r1 = acc.push_fragment(1000, 2400, "are all pushing for.", "en");
        assert!(r1.is_empty());
        let r2 = acc.push_fragment(2450, 3600, "higher prices.", "en");
        assert_eq!(r2.len(), 1);
        assert_eq!(r2[0].text, "are all pushing for higher prices.");
    }
}
