use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use tokio::io::{AsyncRead, AsyncReadExt};

use crate::ebml::SubtitleCue;

/// A raw ISO BMFF / MP4 box: `[size][fourcc][payload]`.
#[derive(Debug, Clone)]
pub struct Mp4Box {
    pub fourcc: [u8; 4],
    pub payload: Vec<u8>,
}

impl Mp4Box {
    pub fn encode(&self) -> Vec<u8> {
        let total = (8 + self.payload.len()) as u32;
        let mut out = Vec::with_capacity(total as usize);
        out.extend_from_slice(&total.to_be_bytes());
        out.extend_from_slice(&self.fourcc);
        out.extend_from_slice(&self.payload);
        out
    }
}

pub fn make_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let total = (8 + payload.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    out
}

pub fn make_full_box(fourcc: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let total = (12 + body.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.push(version);
    out.push(((flags >> 16) & 0xFF) as u8);
    out.push(((flags >> 8) & 0xFF) as u8);
    out.push((flags & 0xFF) as u8);
    out.extend_from_slice(body);
    out
}

/// Read the next top-level MP4 box from an async stream.
/// Returns `Ok(None)` on clean EOF at box boundary.
pub async fn read_box_async<R: AsyncRead + Unpin>(reader: &mut R) -> Result<Option<Mp4Box>> {
    let mut header = [0u8; 8];
    match reader.read(&mut header[..1]).await? {
        0 => return Ok(None),
        1 => {}
        _ => unreachable!(),
    }
    reader
        .read_exact(&mut header[1..8])
        .await
        .context("truncated MP4 box header")?;

    let size32 = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    let fourcc = [header[4], header[5], header[6], header[7]];

    let payload_len: usize = if size32 == 1 {
        let mut ext = [0u8; 8];
        reader
            .read_exact(&mut ext)
            .await
            .context("truncated MP4 64-bit box size")?;
        let size64 = u64::from_be_bytes(ext);
        if size64 < 16 {
            bail!("invalid 64-bit MP4 box size {size64}");
        }
        (size64 - 16) as usize
    } else if size32 >= 8 {
        (size32 - 8) as usize
    } else {
        bail!("invalid MP4 box size {size32} for {:?}", fourcc);
    };

    let mut payload = vec![0u8; payload_len];
    reader
        .read_exact(&mut payload)
        .await
        .with_context(|| format!("truncated MP4 box payload for {:?}", fourcc))?;

    Ok(Some(Mp4Box { fourcc, payload }))
}

/// Iterate child boxes inside a container box payload: yields `(fourcc, payload_slice, full_box_slice)`.
fn iter_child_boxes(data: &[u8]) -> Vec<([u8; 4], &[u8], &[u8])> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size32 = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let fourcc = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let (total_size, header_len) = if size32 == 1 && pos + 16 <= data.len() {
            let s64 = u64::from_be_bytes(data[pos + 8..pos + 16].try_into().unwrap()) as usize;
            (s64, 16)
        } else if size32 >= 8 {
            (size32 as usize, 8)
        } else {
            break;
        };
        if total_size < header_len || pos + total_size > data.len() {
            break;
        }
        out.push((
            fourcc,
            &data[pos + header_len..pos + total_size],
            &data[pos..pos + total_size],
        ));
        pos += total_size;
    }
    out
}

/// Specification for a single `tx3g` subtitle track injected into `moov`.
#[derive(Debug, Clone)]
pub struct SubtitleTrackDef {
    /// 3-letter ISO-639-2 tag (e.g. "eng", "tur", "spa", "deu", "und")
    pub language: String,
    /// Human-readable handler name shown in VLC's Subtitles -> Sub Track menu
    pub name: String,
}

/// Parsed metadata from the input `moov` box after injecting one or more `tx3g` tracks.
#[derive(Debug)]
pub struct MoovInfo {
    pub rewritten_moov: Vec<u8>,
    pub sub_track_ids: Vec<u32>,
    pub track_timescales: HashMap<u32, u32>,
}

/// Rewrite a `moov` box payload to add multiple `tx3g` subtitle `trak` + `trex` entries
/// so users can switch languages instantaneously inside VLC's native Subtitles -> Sub Track menu.
pub fn inject_tx3g_tracks_into_moov(
    moov_payload: &[u8],
    tracks: &[SubtitleTrackDef],
) -> Result<MoovInfo> {
    let children = iter_child_boxes(moov_payload);
    let mut track_timescales = HashMap::new();
    let mut max_track_id: u32 = 0;

    for (fourcc, payload, _) in &children {
        if fourcc == b"trak" {
            if let Some((tid, timescale)) = parse_trak_id_and_timescale(payload) {
                max_track_id = max_track_id.max(tid);
                track_timescales.insert(tid, timescale);
            }
        }
    }

    let mut sub_track_ids = Vec::with_capacity(tracks.len());
    let mut sub_traks = Vec::new();
    let mut sub_trexes = Vec::new();
    let mut next_id = max_track_id + 1;

    for def in tracks {
        let tid = next_id;
        next_id += 1;
        sub_track_ids.push(tid);
        sub_traks.extend_from_slice(&build_tx3g_trak(tid, &def.language, &def.name));
        sub_trexes.extend_from_slice(&build_trex(tid));
    }

    let mut new_moov_payload =
        Vec::with_capacity(moov_payload.len() + sub_traks.len() + sub_trexes.len() + 64);
    let mut saw_mvex = false;

    for (fourcc, payload, full_box) in &children {
        if fourcc == b"mvhd" {
            // Update next_track_id (final 4 bytes of mvhd)
            let mut mvhd = payload.to_vec();
            if mvhd.len() >= 4 {
                let len = mvhd.len();
                mvhd[len - 4..len].copy_from_slice(&next_id.to_be_bytes());
            }
            new_moov_payload.extend_from_slice(&make_box(b"mvhd", &mvhd));
        } else if fourcc == b"mvex" {
            saw_mvex = true;
            let mut mvex_body = payload.to_vec();
            mvex_body.extend_from_slice(&sub_trexes);
            new_moov_payload.extend_from_slice(&make_box(b"mvex", &mvex_body));
        } else {
            new_moov_payload.extend_from_slice(full_box);
        }
    }

    new_moov_payload.extend_from_slice(&sub_traks);
    if !saw_mvex && !sub_trexes.is_empty() {
        new_moov_payload.extend_from_slice(&make_box(b"mvex", &sub_trexes));
    }

    Ok(MoovInfo {
        rewritten_moov: make_box(b"moov", &new_moov_payload),
        sub_track_ids,
        track_timescales,
    })
}

fn parse_trak_id_and_timescale(trak_payload: &[u8]) -> Option<(u32, u32)> {
    let mut track_id = None;
    let mut timescale = None;
    for (fourcc, payload, _) in iter_child_boxes(trak_payload) {
        if &fourcc == b"tkhd" && payload.len() >= 24 {
            let version = payload[0];
            let tid_offset = if version == 1 { 20 } else { 12 };
            if payload.len() >= tid_offset + 4 {
                track_id = Some(u32::from_be_bytes(
                    payload[tid_offset..tid_offset + 4].try_into().ok()?,
                ));
            }
        } else if &fourcc == b"mdia" {
            for (mf, mp, _) in iter_child_boxes(payload) {
                if &mf == b"mdhd" && mp.len() >= 16 {
                    let version = mp[0];
                    let ts_offset = if version == 1 { 20 } else { 12 };
                    if mp.len() >= ts_offset + 4 {
                        timescale = Some(u32::from_be_bytes(
                            mp[ts_offset..ts_offset + 4].try_into().ok()?,
                        ));
                    }
                }
            }
        }
    }
    Some((track_id?, timescale.unwrap_or(1000).max(1)))
}

fn build_trex(track_id: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(20);
    body.extend_from_slice(&track_id.to_be_bytes());
    body.extend_from_slice(&1u32.to_be_bytes()); // default_sample_description_index
    body.extend_from_slice(&0u32.to_be_bytes()); // default_sample_duration
    body.extend_from_slice(&0u32.to_be_bytes()); // default_sample_size
    body.extend_from_slice(&0u32.to_be_bytes()); // default_sample_flags
    make_full_box(b"trex", 0, 0, &body)
}

/// Pack a 3-letter ISO-639-2 language code (e.g. "eng") into MP4's 15-bit format.
fn pack_iso639_language(lang: &str) -> u16 {
    let bytes = lang.as_bytes();
    let c0 = bytes.first().copied().unwrap_or(b'u').saturating_sub(0x60) as u16 & 0x1F;
    let c1 = bytes.get(1).copied().unwrap_or(b'n').saturating_sub(0x60) as u16 & 0x1F;
    let c2 = bytes.get(2).copied().unwrap_or(b'd').saturating_sub(0x60) as u16 & 0x1F;
    (c0 << 10) | (c1 << 5) | c2
}

/// Build an ISO 14496-12 / 3GPP TS 26.245 `tx3g` subtitle `trak` box.
fn build_tx3g_trak(track_id: u32, language: &str, name: &str) -> Vec<u8> {
    // 1. tkhd (version 0, flags = 0x000003: track_enabled | track_in_movie)
    let mut tkhd_body = Vec::with_capacity(80);
    tkhd_body.extend_from_slice(&0u32.to_be_bytes()); // creation_time
    tkhd_body.extend_from_slice(&0u32.to_be_bytes()); // modification_time
    tkhd_body.extend_from_slice(&track_id.to_be_bytes());
    tkhd_body.extend_from_slice(&0u32.to_be_bytes()); // reserved
    tkhd_body.extend_from_slice(&0u32.to_be_bytes()); // duration (0 for empty_moov)
    tkhd_body.extend_from_slice(&[0u8; 8]); // reserved
    tkhd_body.extend_from_slice(&0i16.to_be_bytes()); // layer
    tkhd_body.extend_from_slice(&2i16.to_be_bytes()); // alternate_group
    tkhd_body.extend_from_slice(&0u16.to_be_bytes()); // volume (0 for non-audio)
    tkhd_body.extend_from_slice(&0u16.to_be_bytes()); // reserved
    // Unity transformation matrix (9 * i32)
    let matrix: [u32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];
    for m in matrix {
        tkhd_body.extend_from_slice(&m.to_be_bytes());
    }
    tkhd_body.extend_from_slice(&(640u32 << 16).to_be_bytes()); // width (16.16 fixed)
    tkhd_body.extend_from_slice(&(90u32 << 16).to_be_bytes()); // height (16.16 fixed)
    let tkhd = make_full_box(b"tkhd", 0, 0x0000_0003, &tkhd_body);

    // 2. mdhd (version 0, timescale = 1000 Hz -> 1 tick = 1 ms)
    let mut mdhd_body = Vec::with_capacity(20);
    mdhd_body.extend_from_slice(&0u32.to_be_bytes()); // creation_time
    mdhd_body.extend_from_slice(&0u32.to_be_bytes()); // modification_time
    mdhd_body.extend_from_slice(&1000u32.to_be_bytes()); // timescale = 1000 ms/s
    mdhd_body.extend_from_slice(&0u32.to_be_bytes()); // duration
    mdhd_body.extend_from_slice(&pack_iso639_language(language).to_be_bytes());
    mdhd_body.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    let mdhd = make_full_box(b"mdhd", 0, 0, &mdhd_body);

    // 3. hdlr (handler_type = "sbtl")
    let mut hdlr_body = Vec::with_capacity(32 + name.len());
    hdlr_body.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
    hdlr_body.extend_from_slice(b"sbtl");
    hdlr_body.extend_from_slice(&[0u8; 12]); // reserved
    hdlr_body.extend_from_slice(name.as_bytes());
    hdlr_body.push(0); // NUL terminator
    let hdlr = make_full_box(b"hdlr", 0, 0, &hdlr_body);

    // 4. nmhd (null media header for subtitle tracks)
    let nmhd = make_full_box(b"nmhd", 0, 0, &[]);

    // 5. dinf -> dref -> url (self-contained flag = 1)
    let url_box = make_full_box(b"url ", 0, 1, &[]);
    let mut dref_body = Vec::with_capacity(4 + url_box.len());
    dref_body.extend_from_slice(&1u32.to_be_bytes());
    dref_body.extend_from_slice(&url_box);
    let dref = make_full_box(b"dref", 0, 0, &dref_body);
    let dinf = make_box(b"dinf", &dref);

    // 6. stsd -> tx3g sample entry
    let mut ftab_body = Vec::new();
    ftab_body.extend_from_slice(&1u16.to_be_bytes()); // entry count
    ftab_body.extend_from_slice(&1u16.to_be_bytes()); // font ID = 1
    let font_name = b"Arial";
    ftab_body.push(font_name.len() as u8);
    ftab_body.extend_from_slice(font_name);
    let ftab = make_box(b"ftab", &ftab_body);

    let mut tx3g_body = Vec::with_capacity(48 + ftab.len());
    tx3g_body.extend_from_slice(&[0u8; 6]); // reserved
    tx3g_body.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index = 1
    tx3g_body.extend_from_slice(&0x0000_0000u32.to_be_bytes()); // displayFlags (matches FFmpeg mov_text)
    tx3g_body.push(1u8); // horizontal justification: center
    tx3g_body.push(0xFFu8); // vertical justification: bottom (-1)
    tx3g_body.extend_from_slice(&[0, 0, 0, 220]); // high-contrast dark background box RGBA
    tx3g_body.extend_from_slice(&[0u8; 8]); // default text box (top, left, bottom, right)
    // Default style record: startChar(2), endChar(2), fontID(2), faceStyle(1), fontSize(1), RGBA(4)
    tx3g_body.extend_from_slice(&0u16.to_be_bytes());
    tx3g_body.extend_from_slice(&0u16.to_be_bytes());
    tx3g_body.extend_from_slice(&1u16.to_be_bytes());
    tx3g_body.push(1u8); // bold
    tx3g_body.push(36u8); // crisp HD font size
    tx3g_body.extend_from_slice(&[255, 255, 255, 255]); // white opaque
    tx3g_body.extend_from_slice(&ftab);
    let tx3g = make_box(b"tx3g", &tx3g_body);

    let mut stsd_body = Vec::with_capacity(4 + tx3g.len());
    stsd_body.extend_from_slice(&1u32.to_be_bytes()); // entry count = 1
    stsd_body.extend_from_slice(&tx3g);
    let stsd = make_full_box(b"stsd", 0, 0, &stsd_body);

    // Empty sample tables (required for empty_moov fMP4)
    let empty_table = 0u32.to_be_bytes();
    let stts = make_full_box(b"stts", 0, 0, &empty_table);
    let stsc = make_full_box(b"stsc", 0, 0, &empty_table);
    let mut stsz_body = [0u8; 8]; // sample_size=0, sample_count=0
    stsz_body.fill(0);
    let stsz = make_full_box(b"stsz", 0, 0, &stsz_body);
    let stco = make_full_box(b"stco", 0, 0, &empty_table);

    let mut stbl_body = Vec::new();
    stbl_body.extend_from_slice(&stsd);
    stbl_body.extend_from_slice(&stts);
    stbl_body.extend_from_slice(&stsc);
    stbl_body.extend_from_slice(&stsz);
    stbl_body.extend_from_slice(&stco);
    let stbl = make_box(b"stbl", &stbl_body);

    let mut minf_body = Vec::new();
    minf_body.extend_from_slice(&nmhd);
    minf_body.extend_from_slice(&dinf);
    minf_body.extend_from_slice(&stbl);
    let minf = make_box(b"minf", &minf_body);

    let mut mdia_body = Vec::new();
    mdia_body.extend_from_slice(&mdhd);
    mdia_body.extend_from_slice(&hdlr);
    mdia_body.extend_from_slice(&minf);
    let mdia = make_box(b"mdia", &mdia_body);

    // udta/name: the track title players show in their subtitle menu (VLC reads it as the
    // track description, so the menu says "Live AI (Turkish)" rather than just "Track 2").
    let udta = make_box(b"udta", &make_box(b"name", name.as_bytes()));

    let mut trak_body = Vec::new();
    trak_body.extend_from_slice(&tkhd);
    trak_body.extend_from_slice(&mdia);
    trak_body.extend_from_slice(&udta);
    make_box(b"trak", &trak_body)
}

/// Extract the earliest fragment decode timestamp (in ms) from a `moof` box payload.
pub fn parse_moof_timestamp_ms(
    moof_payload: &[u8],
    track_timescales: &HashMap<u32, u32>,
) -> Option<u64> {
    let mut earliest_ms: Option<u64> = None;
    for (fourcc, payload, _) in iter_child_boxes(moof_payload) {
        if &fourcc == b"traf" {
            let mut tid: Option<u32> = None;
            let mut decode_time: Option<u64> = None;
            for (tf, tp, _) in iter_child_boxes(payload) {
                if &tf == b"tfhd" && tp.len() >= 8 {
                    tid = Some(u32::from_be_bytes(tp[4..8].try_into().ok()?));
                } else if &tf == b"tfdt" && tp.len() >= 8 {
                    let version = tp[0];
                    if version == 1 && tp.len() >= 12 {
                        decode_time = Some(u64::from_be_bytes(tp[4..12].try_into().ok()?));
                    } else {
                        decode_time = Some(u32::from_be_bytes(tp[4..8].try_into().ok()?) as u64);
                    }
                }
            }
            if let (Some(tid), Some(dt)) = (tid, decode_time) {
                let ts = track_timescales.get(&tid).copied().unwrap_or(1000).max(1) as u128;
                let ms = (dt as u128 * 1000 / ts) as u64;
                earliest_ms = Some(match earliest_ms {
                    Some(prev) => prev.min(ms),
                    None => ms,
                });
            }
        }
    }
    earliest_ms
}

/// Update `mfhd.sequence_number` inside a `moof` box payload so interleaved fragments
/// keep strictly monotonic sequence numbers.
pub fn rewrite_moof_sequence_number(moof_payload: &mut [u8], seq_num: u32) {
    let mut pos = 0usize;
    while pos + 8 <= moof_payload.len() {
        let size = u32::from_be_bytes([
            moof_payload[pos],
            moof_payload[pos + 1],
            moof_payload[pos + 2],
            moof_payload[pos + 3],
        ]) as usize;
        if size < 8 || pos + size > moof_payload.len() {
            break;
        }
        if &moof_payload[pos + 4..pos + 8] == b"mfhd" && size >= 16 {
            moof_payload[pos + 12..pos + 16].copy_from_slice(&seq_num.to_be_bytes());
            return;
        }
        pos += size;
    }
}

/// Build a standalone `(moof + mdat)` fMP4 fragment for one `tx3g` subtitle cue.
///
/// Crucial VLC 3.x `DemuxFrag` invariant: VLC accumulates Track 3's decode time via
/// `sum(sample_duration)` across fragments rather than trusting `tfdt` jumps across
/// silence gaps. Therefore, whenever `cue.start_ms > *track_cursor_ms`, we prepend
/// a 2-byte empty `[0x00, 0x00]` filler sample of duration `cue.start_ms - *track_cursor_ms`
/// so `sum(sample_duration)` ALWAYS equals `cue.start_ms` to the exact millisecond!
#[allow(dead_code)]
pub fn build_tx3g_subtitle_fragment(
    sub_track_id: u32,
    seq_num: u32,
    cue: &SubtitleCue,
    track_cursor_ms: &mut u64,
) -> Vec<u8> {
    build_tx3g_subtitle_fragment_opts(sub_track_id, seq_num, cue, track_cursor_ms, true)
}

/// Build a standalone `(moof + mdat)` fMP4 fragment for one `tx3g` subtitle sample.
/// When `clear_after` is `false` (used for intermediate 800 ms heartbeat slices of a longer cue),
/// the trailing 1 ms empty clear sample is omitted so back-to-back slices render with zero flicker
/// while allowing VLC to pick up a newly selected subtitle track in <= 1 second.
pub fn build_tx3g_subtitle_fragment_opts(
    sub_track_id: u32,
    seq_num: u32,
    cue: &SubtitleCue,
    track_cursor_ms: &mut u64,
    clear_after: bool,
) -> Vec<u8> {
    let text_bytes = cue.text.as_bytes();
    let text_len = text_bytes.len().min(u16::MAX as usize);
    let frag_base_ms = *track_cursor_ms;
    let gap_ms = cue.start_ms.saturating_sub(frag_base_ms);
    let cue_dur_ms = cue.duration_ms.max(1);

    let mut samples: Vec<(u32, Vec<u8>)> = Vec::with_capacity(3);
    // Optional silent gap filler bridging previous track end -> exact cue.start_ms
    if gap_ms > 0 {
        samples.push((gap_ms as u32, vec![0u8, 0u8]));
    }
    // Actual UTF-8 subtitle cue
    let mut text_sample = Vec::with_capacity(2 + text_len);
    text_sample.extend_from_slice(&(text_len as u16).to_be_bytes());
    text_sample.extend_from_slice(&text_bytes[..text_len]);
    samples.push((cue_dur_ms as u32, text_sample));

    let clear_ms = if clear_after {
        // Trailing 1 ms empty clear sample so VLC hides the caption cleanly at end time
        samples.push((1u32, vec![0u8, 0u8]));
        1u64
    } else {
        0u64
    };

    *track_cursor_ms = frag_base_ms
        .saturating_add(gap_ms)
        .saturating_add(cue_dur_ms)
        .saturating_add(clear_ms);

    encode_tx3g_samples_fragment(sub_track_id, seq_num, frag_base_ms, &samples)
}

/// Build a 1-sample empty (`0x00, 0x00`) `tx3g` filler fragment advancing `*track_cursor_ms`
/// to `target_ts_ms` during long silent/music breaks so Track 3 stays continuously synced.
pub fn build_tx3g_keepalive_fragment(
    sub_track_id: u32,
    seq_num: u32,
    target_ts_ms: u64,
    track_cursor_ms: &mut u64,
) -> Option<Vec<u8>> {
    let frag_base_ms = *track_cursor_ms;
    let gap_ms = target_ts_ms.saturating_sub(frag_base_ms);
    if gap_ms == 0 {
        return None;
    }
    *track_cursor_ms = target_ts_ms;
    let samples = vec![(gap_ms as u32, vec![0u8, 0u8])];
    Some(encode_tx3g_samples_fragment(
        sub_track_id,
        seq_num,
        frag_base_ms,
        &samples,
    ))
}

fn encode_tx3g_samples_fragment(
    sub_track_id: u32,
    seq_num: u32,
    base_decode_time_ms: u64,
    samples: &[(u32, Vec<u8>)],
) -> Vec<u8> {
    let mdat_len: usize = samples.iter().map(|(_, b)| b.len()).sum();
    let mut mdat_payload = Vec::with_capacity(mdat_len);
    for (_, b) in samples {
        mdat_payload.extend_from_slice(b);
    }

    let mfhd = make_full_box(b"mfhd", 0, 0, &seq_num.to_be_bytes());
    let tfhd = make_full_box(b"tfhd", 0, 0x0002_0000, &sub_track_id.to_be_bytes());
    let tfdt = make_full_box(b"tfdt", 1, 0, &base_decode_time_ms.to_be_bytes());

    // trun body = sample_count(4) + data_offset(4) + N * (duration(4) + size(4))
    let trun_body_len = 8 + samples.len() * 8;
    let trun_box_len = 12 + trun_body_len;
    let traf_box_len = 8 + tfhd.len() + tfdt.len() + trun_box_len;
    let moof_box_len = 8 + mfhd.len() + traf_box_len;
    let data_offset = (moof_box_len + 8) as i32;

    let mut trun_body = Vec::with_capacity(trun_body_len);
    trun_body.extend_from_slice(&(samples.len() as u32).to_be_bytes());
    trun_body.extend_from_slice(&data_offset.to_be_bytes());
    for (dur, payload) in samples {
        trun_body.extend_from_slice(&dur.to_be_bytes());
        trun_body.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    }
    let trun = make_full_box(b"trun", 0, 0x0000_0301, &trun_body);

    let mut traf_body = Vec::with_capacity(traf_box_len - 8);
    traf_body.extend_from_slice(&tfhd);
    traf_body.extend_from_slice(&tfdt);
    traf_body.extend_from_slice(&trun);
    let traf = make_box(b"traf", &traf_body);

    let mut moof_body = Vec::with_capacity(moof_box_len - 8);
    moof_body.extend_from_slice(&mfhd);
    moof_body.extend_from_slice(&traf);
    let moof = make_box(b"moof", &moof_body);
    debug_assert_eq!(moof.len(), moof_box_len);

    let mdat = make_box(b"mdat", &mdat_payload);

    let mut out = Vec::with_capacity(moof.len() + mdat.len());
    out.extend_from_slice(&moof);
    out.extend_from_slice(&mdat);
    out
}

/// A buffered media fragment (`moof` + `mdat`) held in our delay ring buffer.
#[derive(Debug)]
pub struct BufferedFragment {
    pub ts_ms: u64,
    pub received_at: std::time::Instant,
    pub moof: Mp4Box,
    pub mdat: Mp4Box,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_packing_eng() {
        assert_eq!(pack_iso639_language("eng"), 0x15C7);
    }

    #[test]
    fn tx3g_fragment_sizes_match() {
        let cue = SubtitleCue {
            start_ms: 2500,
            duration_ms: 1800,
            text: "Hello VLC live fMP4!".into(),
        };
        let mut cursor = 0u64;
        let frag = build_tx3g_subtitle_fragment(3, 7, &cue, &mut cursor);
        assert_eq!(cursor, 2500 + 1800 + 1);
        let boxes = iter_child_boxes(&frag);
        assert_eq!(boxes.len(), 2);
        assert_eq!(&boxes[0].0, b"moof");
        assert_eq!(&boxes[1].0, b"mdat");
        assert!(boxes[1].1.windows(20).any(|w| w == b"Hello VLC live fMP4!"));
    }

    #[test]
    fn injects_multiple_tx3g_tracks_into_moov() {
        // Minimal synthetic moov: mvhd(next_track_id=3) + 2 dummy traks (id=1,2) + mvex
        let mut mvhd_body = vec![0u8; 96];
        mvhd_body[92..96].copy_from_slice(&3u32.to_be_bytes());
        let mvhd = make_full_box(b"mvhd", 0, 0, &mvhd_body);

        let make_dummy_trak = |tid: u32| {
            let mut tkhd_body = vec![0u8; 80];
            tkhd_body[8..12].copy_from_slice(&tid.to_be_bytes());
            let tkhd = make_full_box(b"tkhd", 0, 3, &tkhd_body);
            make_box(b"trak", &tkhd)
        };
        let mvex = make_box(b"mvex", &build_trex(1));

        let mut moov_payload = Vec::new();
        moov_payload.extend_from_slice(&mvhd);
        moov_payload.extend_from_slice(&make_dummy_trak(1));
        moov_payload.extend_from_slice(&make_dummy_trak(2));
        moov_payload.extend_from_slice(&mvex);

        let defs = vec![
            SubtitleTrackDef {
                language: "deu".into(),
                name: "Live AI (Original)".into(),
            },
            SubtitleTrackDef {
                language: "eng".into(),
                name: "Live AI (English)".into(),
            },
            SubtitleTrackDef {
                language: "tur".into(),
                name: "Live AI (Turkish)".into(),
            },
            SubtitleTrackDef {
                language: "spa".into(),
                name: "Live AI (Spanish)".into(),
            },
        ];

        let info = inject_tx3g_tracks_into_moov(&moov_payload, &defs).unwrap();
        assert_eq!(info.sub_track_ids, vec![3, 4, 5, 6]);

        let top = iter_child_boxes(&info.rewritten_moov);
        assert_eq!(top.len(), 1);
        assert_eq!(&top[0].0, b"moov");

        let children = iter_child_boxes(top[0].1);
        let trak_count = children.iter().filter(|(f, _, _)| f == b"trak").count();
        assert_eq!(trak_count, 6); // 2 original + 4 subtitle tracks

        let mvhd_child = children.iter().find(|(f, _, _)| f == b"mvhd").unwrap().1;
        let next_tid = u32::from_be_bytes(mvhd_child[mvhd_child.len() - 4..].try_into().unwrap());
        assert_eq!(next_tid, 7);

        let mvex_child = children.iter().find(|(f, _, _)| f == b"mvex").unwrap().1;
        let trex_count = iter_child_boxes(mvex_child)
            .iter()
            .filter(|(f, _, _)| f == b"trex")
            .count();
        assert_eq!(trex_count, 5); // 1 original + 4 injected
    }
}
