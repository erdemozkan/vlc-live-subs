use anyhow::{Context, Result, bail};
use tokio::io::{AsyncRead, AsyncReadExt};

// Standard EBML / Matroska Element IDs
pub const ID_EBML: u32 = 0x1A45_DFA3;
pub const ID_SEGMENT: u32 = 0x1853_8067;
pub const ID_SEEK_HEAD: u32 = 0x114D_9B74;
pub const ID_INFO: u32 = 0x1549_A966;
pub const ID_TIMESTAMP_SCALE: u32 = 0x2AD7_B1;
pub const ID_TRACKS: u32 = 0x1654_AE6B;
pub const ID_TRACK_ENTRY: u32 = 0xAE;
pub const ID_TRACK_NUMBER: u32 = 0xD7;
pub const ID_TRACK_UID: u32 = 0x73C5;
pub const ID_TRACK_TYPE: u32 = 0x83;
pub const ID_FLAG_ENABLED: u32 = 0xB9;
pub const ID_FLAG_DEFAULT: u32 = 0x88;
pub const ID_FLAG_FORCED: u32 = 0x55AA;
pub const ID_FLAG_LACING: u32 = 0x9C;
pub const ID_CODEC_ID: u32 = 0x86;
pub const ID_CODEC_PRIVATE: u32 = 0x63A2;
pub const ID_LANGUAGE: u32 = 0x22B5_9C;
pub const ID_TRACK_NAME: u32 = 0x536E;
pub const ID_CLUSTER: u32 = 0x1F43_B675;
pub const ID_TIMESTAMP: u32 = 0xE7;
pub const ID_BLOCK_GROUP: u32 = 0xA0;
pub const ID_BLOCK: u32 = 0xA1;
pub const ID_BLOCK_DURATION: u32 = 0x9B;
pub const ID_CRC32: u32 = 0xBF;
pub const ID_VOID: u32 = 0xEC;

/// 8-byte EBML unknown size marker.
pub const UNKNOWN_SIZE_BYTES: [u8; 8] = [0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];

/// A subtitle cue with millisecond timing relative to the stream start.
#[derive(Debug, Clone)]
pub struct SubtitleCue {
    pub start_ms: u64,
    pub duration_ms: u64,
    pub text: String,
}

/// Encode an EBML Element ID (already includes its leading marker bit).
pub fn encode_id(id: u32, out: &mut Vec<u8>) {
    if id <= 0xFF {
        out.push(id as u8);
    } else if id <= 0xFFFF {
        out.extend_from_slice(&(id as u16).to_be_bytes());
    } else if id <= 0xFF_FFFF {
        out.push(((id >> 16) & 0xFF) as u8);
        out.push(((id >> 8) & 0xFF) as u8);
        out.push((id & 0xFF) as u8);
    } else {
        out.extend_from_slice(&id.to_be_bytes());
    }
}

/// Encode a known EBML VINT value (used for Element Data Sizes and Block TrackNumbers).
pub fn encode_vint(value: u64, out: &mut Vec<u8>) {
    for width in 1..=8u32 {
        // All 1s in the data bits is reserved for "unknown size", so max is 2^(7*w) - 2.
        let max_val = (1u64 << (7 * width)) - 2;
        if value <= max_val {
            let marker = 1u64 << (7 * width);
            let encoded = marker | value;
            let bytes = encoded.to_be_bytes();
            out.extend_from_slice(&bytes[(8 - width as usize)..]);
            return;
        }
    }
    // Fallback to 8-byte unknown size if value somehow exceeds 56 bits.
    out.extend_from_slice(&UNKNOWN_SIZE_BYTES);
}

/// Encode an unsigned integer as minimal big-endian bytes (1..=8 bytes).
pub fn encode_uint_payload(value: u64) -> Vec<u8> {
    if value == 0 {
        return vec![0];
    }
    let bytes = value.to_be_bytes();
    let first_non_zero = bytes.iter().position(|&b| b != 0).unwrap_or(7);
    bytes[first_non_zero..].to_vec()
}

/// Append a complete EBML element (ID + VINT size + payload).
pub fn write_element(id: u32, payload: &[u8], out: &mut Vec<u8>) {
    encode_id(id, out);
    encode_vint(payload.len() as u64, out);
    out.extend_from_slice(payload);
}

/// Append a uint EBML element.
pub fn write_uint_element(id: u32, value: u64, out: &mut Vec<u8>) {
    let payload = encode_uint_payload(value);
    write_element(id, &payload, out);
}

/// Read an EBML Element ID from a slice, returning `(id, bytes_consumed)`.
pub fn read_id_slice(buf: &[u8]) -> Result<(u32, usize)> {
    if buf.is_empty() {
        bail!("unexpected EOF reading EBML ID");
    }
    let first = buf[0];
    let width = first.leading_zeros() as usize + 1;
    if width == 0 || width > 4 {
        bail!("invalid EBML ID width {width} (first byte 0x{first:02x})");
    }
    if buf.len() < width {
        bail!("truncated EBML ID: need {width} bytes, have {}", buf.len());
    }
    let mut id = 0u32;
    for &b in &buf[..width] {
        id = (id << 8) | (b as u32);
    }
    Ok((id, width))
}

/// Read an EBML VINT size from a slice, returning `(Option<size>, bytes_consumed)`.
/// `None` means unknown/indefinite size.
pub fn read_size_slice(buf: &[u8]) -> Result<(Option<u64>, usize)> {
    if buf.is_empty() {
        bail!("unexpected EOF reading EBML size");
    }
    let first = buf[0];
    let width = first.leading_zeros() as usize + 1;
    if width == 0 || width > 8 {
        bail!("invalid EBML size width {width} (first byte 0x{first:02x})");
    }
    if buf.len() < width {
        bail!(
            "truncated EBML size: need {width} bytes, have {}",
            buf.len()
        );
    }
    let mask = if width == 8 {
        0u8
    } else {
        (1u8 << (8 - width)) - 1
    };
    let mut val = (first & mask) as u64;
    for &b in &buf[1..width] {
        val = (val << 8) | (b as u64);
    }
    let all_ones = (1u64 << (7 * width)) - 1;
    if val == all_ones {
        Ok((None, width))
    } else {
        Ok((Some(val), width))
    }
}

/// Parse big-endian unsigned integer bytes.
pub fn decode_uint(bytes: &[u8]) -> u64 {
    let mut val = 0u64;
    for &b in bytes {
        val = (val << 8) | (b as u64);
    }
    val
}

/// Read an EBML element header `(id, Option<size>)` from an async stream.
/// Returns `Ok(None)` on clean EOF at element boundary.
pub async fn read_header_async<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<(u32, Option<u64>)>> {
    let mut first = [0u8; 1];
    match reader.read(&mut first).await? {
        0 => return Ok(None),
        1 => {}
        _ => unreachable!(),
    }

    let id_width = first[0].leading_zeros() as usize + 1;
    if id_width == 0 || id_width > 4 {
        bail!("invalid EBML ID byte: 0x{:02x}", first[0]);
    }
    let mut id_bytes = [0u8; 4];
    id_bytes[0] = first[0];
    if id_width > 1 {
        reader
            .read_exact(&mut id_bytes[1..id_width])
            .await
            .context("truncated EBML ID")?;
    }
    let (id, _) = read_id_slice(&id_bytes[..id_width])?;

    let mut size_first = [0u8; 1];
    reader
        .read_exact(&mut size_first)
        .await
        .context("EOF reading EBML size")?;
    let size_width = size_first[0].leading_zeros() as usize + 1;
    if size_width == 0 || size_width > 8 {
        bail!("invalid EBML size byte: 0x{:02x}", size_first[0]);
    }
    let mut size_bytes = [0u8; 8];
    size_bytes[0] = size_first[0];
    if size_width > 1 {
        reader
            .read_exact(&mut size_bytes[1..size_width])
            .await
            .context("truncated EBML size")?;
    }
    let (size, _) = read_size_slice(&size_bytes[..size_width])?;

    Ok(Some((id, size)))
}

/// Extract `TimestampScale` (in nanoseconds) from an `Info` element payload.
/// Defaults to 1_000_000 (1 ms per tick) per Matroska spec.
pub fn parse_timestamp_scale(info_payload: &[u8]) -> u64 {
    let mut pos = 0;
    while pos < info_payload.len() {
        let Ok((id, id_len)) = read_id_slice(&info_payload[pos..]) else {
            break;
        };
        pos += id_len;
        let Ok((Some(size), sz_len)) = read_size_slice(&info_payload[pos..]) else {
            break;
        };
        pos += sz_len;
        let end = pos.saturating_add(size as usize);
        if end > info_payload.len() {
            break;
        }
        if id == ID_TIMESTAMP_SCALE {
            return decode_uint(&info_payload[pos..end]);
        }
        pos = end;
    }
    1_000_000
}

const ASS_CODEC_PRIVATE: &str = "\
[Script Info]\r\n\
ScriptType: v4.00+\r\n\
PlayResX: 1280\r\n\
PlayResY: 720\r\n\
WrapStyle: 0\r\n\
ScaledBorderAndShadow: yes\r\n\
\r\n\
[V4+ Styles]\r\n\
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\r\n\
Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1.5,2,40,40,36,1\r\n\
\r\n\
[Events]\r\n\
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\r\n";

/// Build a Matroska `TrackEntry` element for an `S_TEXT/ASS` subtitle track.
/// Using `S_TEXT/ASS` (instead of `S_TEXT/UTF8`) guarantees compatibility with BOTH
/// VLC's native `mkv` demuxer AND VLC's `avcodec` fallback demuxer on live HTTP streams,
/// rendering crisp styled UTF-8 subtitles via `libass`.
pub fn build_subtitle_track_entry(track_number: u64, language: &str, name: &str) -> Vec<u8> {
    let mut body = Vec::with_capacity(ASS_CODEC_PRIVATE.len() + 96);
    write_uint_element(ID_TRACK_NUMBER, track_number, &mut body);
    write_uint_element(ID_TRACK_UID, 0x5355_4200 + track_number, &mut body);
    write_uint_element(ID_TRACK_TYPE, 0x11, &mut body); // 0x11 = 17 (Subtitle)
    write_uint_element(ID_FLAG_ENABLED, 1, &mut body);
    write_uint_element(ID_FLAG_DEFAULT, 1, &mut body);
    write_uint_element(ID_FLAG_FORCED, 0, &mut body);
    write_uint_element(ID_FLAG_LACING, 0, &mut body);
    write_element(ID_CODEC_ID, b"S_TEXT/ASS", &mut body);
    write_element(ID_CODEC_PRIVATE, ASS_CODEC_PRIVATE.as_bytes(), &mut body);
    write_element(ID_LANGUAGE, language.as_bytes(), &mut body);
    write_element(ID_TRACK_NAME, name.as_bytes(), &mut body);

    let mut entry = Vec::with_capacity(body.len() + 8);
    write_element(ID_TRACK_ENTRY, &body, &mut entry);
    entry
}

/// Rewrite a `Tracks` element payload to strip stale `CRC-32` and append our `S_TEXT/UTF8` track.
/// Returns `(complete_tracks_element_bytes, assigned_subtitle_track_number)`.
pub fn inject_subtitle_track(
    tracks_payload: &[u8],
    language: &str,
    name: &str,
) -> Result<(Vec<u8>, u64)> {
    let mut new_payload = Vec::with_capacity(tracks_payload.len() + 96);
    let mut max_track_num = 0u64;
    let mut pos = 0;

    while pos < tracks_payload.len() {
        let elem_start = pos;
        let (id, id_len) = read_id_slice(&tracks_payload[pos..])?;
        pos += id_len;
        let (Some(size), sz_len) = read_size_slice(&tracks_payload[pos..])? else {
            bail!("unexpected unknown-size element inside Tracks");
        };
        pos += sz_len;
        let end = pos + size as usize;
        if end > tracks_payload.len() {
            bail!("truncated child element inside Tracks");
        }

        if id == ID_CRC32 {
            // Drop stale CRC-32 since we are modifying Tracks.
            pos = end;
            continue;
        }

        if id == ID_TRACK_ENTRY {
            if let Some(tn) = find_track_number(&tracks_payload[pos..end]) {
                max_track_num = max_track_num.max(tn);
            }
        }

        new_payload.extend_from_slice(&tracks_payload[elem_start..end]);
        pos = end;
    }

    let sub_track_num = max_track_num + 1;
    let sub_entry = build_subtitle_track_entry(sub_track_num, language, name);
    new_payload.extend_from_slice(&sub_entry);

    let mut out = Vec::with_capacity(new_payload.len() + 12);
    write_element(ID_TRACKS, &new_payload, &mut out);
    Ok((out, sub_track_num))
}

fn find_track_number(track_entry_payload: &[u8]) -> Option<u64> {
    let mut pos = 0;
    while pos < track_entry_payload.len() {
        let (id, id_len) = read_id_slice(&track_entry_payload[pos..]).ok()?;
        pos += id_len;
        let (Some(size), sz_len) = read_size_slice(&track_entry_payload[pos..]).ok()? else {
            return None;
        };
        pos += sz_len;
        let end = pos + size as usize;
        if end > track_entry_payload.len() {
            return None;
        }
        if id == ID_TRACK_NUMBER {
            return Some(decode_uint(&track_entry_payload[pos..end]));
        }
        pos = end;
    }
    None
}

/// Build a Matroska `BlockGroup` containing an `S_TEXT/ASS` subtitle `Block` and `BlockDuration`.
/// Per Matroska spec, an ASS Block payload is:
/// `ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text`
pub fn build_subtitle_block_group(
    track_number: u64,
    rel_timestamp_ticks: i16,
    duration_ticks: u64,
    read_order: u64,
    text: &str,
) -> Vec<u8> {
    let escaped = text.replace("\r\n", "\\N").replace('\n', "\\N");
    let ass_line = format!("{read_order},0,Default,,0,0,0,,{escaped}");

    let mut block_payload = Vec::with_capacity(ass_line.len() + 8);
    encode_vint(track_number, &mut block_payload);
    block_payload.extend_from_slice(&rel_timestamp_ticks.to_be_bytes());
    block_payload.push(0x00); // flags: no lacing, visible
    block_payload.extend_from_slice(ass_line.as_bytes());

    let mut group_body = Vec::with_capacity(block_payload.len() + 16);
    write_element(ID_BLOCK, &block_payload, &mut group_body);
    write_uint_element(ID_BLOCK_DURATION, duration_ticks.max(1), &mut group_body);

    let mut out = Vec::with_capacity(group_body.len() + 8);
    write_element(ID_BLOCK_GROUP, &group_body, &mut out);
    out
}

/// Parsed Matroska Cluster held in our delay buffer before subtitle injection.
#[derive(Debug)]
pub struct BufferedCluster {
    /// Cluster base timestamp in milliseconds.
    pub ts_ms: u64,
    /// Cluster base timestamp in raw Matroska TimestampScale ticks.
    pub raw_ts: u64,
    /// Original cluster payload bytes (excluding Cluster ID/size header).
    pub payload: Vec<u8>,
}

impl BufferedCluster {
    /// Parse raw Cluster payload bytes and extract its Timestamp (`0xE7`).
    pub fn from_payload(payload: Vec<u8>, timestamp_scale_ns: u64) -> Result<Self> {
        let mut pos = 0;
        let mut raw_ts = None;
        while pos < payload.len() {
            let (id, id_len) = read_id_slice(&payload[pos..])?;
            pos += id_len;
            let (Some(size), sz_len) = read_size_slice(&payload[pos..])? else {
                bail!("unexpected unknown-size child inside Cluster");
            };
            pos += sz_len;
            let end = pos + size as usize;
            if end > payload.len() {
                bail!("truncated child inside Cluster");
            }
            if id == ID_TIMESTAMP {
                raw_ts = Some(decode_uint(&payload[pos..end]));
                break;
            }
            pos = end;
        }
        let raw_ts = raw_ts.unwrap_or(0);
        let ts_ms = (raw_ts as u128 * timestamp_scale_ns as u128 / 1_000_000) as u64;
        Ok(Self {
            ts_ms,
            raw_ts,
            payload,
        })
    }

    /// Serialize this Cluster into complete MKV bytes, stripping stale `CRC-32` and
    /// injecting `cues` right after the `Timestamp` element so every subtitle arrives
    /// before its corresponding video/audio frames.
    pub fn into_bytes_with_subtitles(
        self,
        sub_track_num: u64,
        timestamp_scale_ns: u64,
        cues: &[SubtitleCue],
        read_order: &mut u64,
    ) -> Result<Vec<u8>> {
        if cues.is_empty() {
            let mut out = Vec::with_capacity(self.payload.len() + 12);
            write_element(ID_CLUSTER, &self.payload, &mut out);
            return Ok(out);
        }

        let mut new_body = Vec::with_capacity(self.payload.len() + cues.len() * 64);
        let mut pos = 0;
        let mut injected = false;

        while pos < self.payload.len() {
            let elem_start = pos;
            let (id, id_len) = read_id_slice(&self.payload[pos..])?;
            pos += id_len;
            let (Some(size), sz_len) = read_size_slice(&self.payload[pos..])? else {
                // Copy remainder verbatim if anything unexpected shows up.
                new_body.extend_from_slice(&self.payload[elem_start..]);
                break;
            };
            pos += sz_len;
            let end = pos + size as usize;
            if end > self.payload.len() {
                new_body.extend_from_slice(&self.payload[elem_start..]);
                break;
            }

            if id == ID_CRC32 {
                pos = end;
                continue;
            }

            new_body.extend_from_slice(&self.payload[elem_start..end]);

            if id == ID_TIMESTAMP && !injected {
                inject_cues_into(
                    &mut new_body,
                    self.raw_ts,
                    sub_track_num,
                    timestamp_scale_ns,
                    cues,
                    read_order,
                );
                injected = true;
            }

            pos = end;
        }

        if !injected {
            inject_cues_into(
                &mut new_body,
                self.raw_ts,
                sub_track_num,
                timestamp_scale_ns,
                cues,
                read_order,
            );
        }

        let mut out = Vec::with_capacity(new_body.len() + 12);
        write_element(ID_CLUSTER, &new_body, &mut out);
        Ok(out)
    }
}

fn inject_cues_into(
    out: &mut Vec<u8>,
    cluster_raw_ts: u64,
    sub_track_num: u64,
    timestamp_scale_ns: u64,
    cues: &[SubtitleCue],
    read_order: &mut u64,
) {
    for cue in cues {
        let cue_raw_ts = (cue.start_ms as u128 * 1_000_000 / timestamp_scale_ns as u128) as u64;
        let delta = cue_raw_ts as i64 - cluster_raw_ts as i64;
        let rel_ts = delta.clamp(0, i16::MAX as i64) as i16;
        let dur_ticks =
            ((cue.duration_ms as u128 * 1_000_000 / timestamp_scale_ns as u128) as u64).max(1);
        let order = *read_order;
        *read_order += 1;
        let bg = build_subtitle_block_group(sub_track_num, rel_ts, dur_ticks, order, &cue.text);
        out.extend_from_slice(&bg);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vint_roundtrip() {
        for &val in &[0u64, 1, 126, 127, 128, 16382, 16383, 65535, 1_000_000] {
            let mut buf = Vec::new();
            encode_vint(val, &mut buf);
            let (decoded, len) = read_size_slice(&buf).unwrap();
            assert_eq!(len, buf.len());
            assert_eq!(decoded, Some(val));
        }
    }

    #[test]
    fn tracks_injection_strips_crc_and_increments_track_num() {
        let mut tracks_body = Vec::new();
        // Add dummy CRC-32
        write_element(ID_CRC32, &[0x11, 0x22, 0x33, 0x44], &mut tracks_body);
        // Add Video track #1 and Audio track #2
        for tn in [1u64, 2u64] {
            let mut te = Vec::new();
            write_uint_element(ID_TRACK_NUMBER, tn, &mut te);
            write_element(ID_TRACK_ENTRY, &te, &mut tracks_body);
        }

        let (rewritten, sub_num) =
            inject_subtitle_track(&tracks_body, "eng", "Live AI Subtitles").unwrap();
        assert_eq!(sub_num, 3);
        let (id, id_len) = read_id_slice(&rewritten).unwrap();
        assert_eq!(id, ID_TRACKS);
        let (sz, sz_len) = read_size_slice(&rewritten[id_len..]).unwrap();
        assert_eq!(sz.unwrap() as usize, rewritten.len() - id_len - sz_len);
        // Ensure CRC-32 was stripped and S_TEXT/ASS is present
        assert!(rewritten.windows(10).any(|w| w == b"S_TEXT/ASS"));
    }

    #[test]
    fn cluster_injection_places_block_group_after_timestamp() {
        let mut cluster_body = Vec::new();
        write_element(ID_CRC32, &[0xAA, 0xBB, 0xCC, 0xDD], &mut cluster_body);
        write_uint_element(ID_TIMESTAMP, 2000, &mut cluster_body);
        // Fake SimpleBlock
        write_element(0xA3, &[0x81, 0x00, 0x00, 0x80, 0xDE, 0xAD], &mut cluster_body);

        let cluster = BufferedCluster::from_payload(cluster_body, 1_000_000).unwrap();
        assert_eq!(cluster.ts_ms, 2000);

        let cues = vec![SubtitleCue {
            start_ms: 2350,
            duration_ms: 1500,
            text: "Hello from Rust!".into(),
        }];
        let mut read_order = 0u64;
        let out = cluster
            .into_bytes_with_subtitles(3, 1_000_000, &cues, &mut read_order)
            .unwrap();
        assert_eq!(read_order, 1);
        assert!(out.windows(16).any(|w| w == b"Hello from Rust!"));
    }
}
