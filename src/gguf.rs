//! Pure-Rust GGUF reader, exact GPU memory fit estimator, and CPU-side single-row
//! quantized embedding decoder (adapted from PWL's `pwl-cli/src/gguf.rs` and `fit.ts`).
//!
//! Keeping `token_embd.weight` quantized on the CPU (dequantizing 1 row per token in <0.01 ms)
//! avoids dequantizing the entire vocabulary into F32 on the GPU — saving ~1.2–2.7 GiB of
//! wired GPU memory on Gemma-3 and Qwen models.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use half::f16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_id(id: u32) -> Self {
        use GgmlType::*;
        match id {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            3 => Q4_1,
            6 => Q5_0,
            7 => Q5_1,
            8 => Q8_0,
            9 => Q8_1,
            10 => Q2K,
            11 => Q3K,
            12 => Q4K,
            13 => Q5K,
            14 => Q6K,
            15 => Q8K,
            other => Unknown(other),
        }
    }

    pub fn name(&self) -> String {
        use GgmlType::*;
        match self {
            F32 => "F32".into(),
            F16 => "F16".into(),
            Q4_0 => "Q4_0".into(),
            Q4_1 => "Q4_1".into(),
            Q5_0 => "Q5_0".into(),
            Q5_1 => "Q5_1".into(),
            Q8_0 => "Q8_0".into(),
            Q8_1 => "Q8_1".into(),
            Q2K => "Q2_K".into(),
            Q3K => "Q3_K".into(),
            Q4K => "Q4_K".into(),
            Q5K => "Q5_K".into(),
            Q6K => "Q6_K".into(),
            Q8K => "Q8_K".into(),
            Unknown(n) => format!("UNKNOWN({n})"),
        }
    }

    /// `(bytes_per_block, elements_per_block)`.
    pub fn block(&self) -> Option<(u64, u64)> {
        use GgmlType::*;
        Some(match self {
            F32 => (4, 1),
            F16 => (2, 1),
            Q4_0 => (18, 32),
            Q4_1 => (20, 32),
            Q5_0 => (22, 32),
            Q5_1 => (24, 32),
            Q8_0 => (34, 32),
            Q8_1 => (36, 32),
            Q2K => (84, 256),
            Q3K => (110, 256),
            Q4K => (144, 256),
            Q5K => (176, 256),
            Q6K => (210, 256),
            Q8K => (292, 256),
            Unknown(_) => return None,
        })
    }

    /// True if this quant type is supported directly by our WGSL GPU matvec kernels.
    pub fn supports_gpu_matvec(&self) -> bool {
        matches!(
            self,
            GgmlType::Q4_0
                | GgmlType::Q4_1
                | GgmlType::Q5_0
                | GgmlType::Q5_1
                | GgmlType::Q8_0
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::F16
        )
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    #[allow(dead_code)]
    Bool(bool),
    String(String),
    #[allow(dead_code)]
    SkippedArray {
        elem_type: u32,
        len: u64,
    },
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::U16(v) => Some(v as u64),
            Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v),
            Value::I8(v) if v >= 0 => Some(v as u64),
            Value::I16(v) if v >= 0 => Some(v as u64),
            Value::I32(v) if v >= 0 => Some(v as u64),
            Value::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub kind: GgmlType,
    pub dims: Vec<u64>,
    /// Absolute byte offset in the GGUF file (`data_start` already added).
    pub offset: u64,
    /// Exact byte size on disk.
    pub size: u64,
}

pub struct GgufFile {
    pub kv: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, TensorInfo>,
    #[allow(dead_code)]
    pub file_size: u64,
}

struct Rdr<R: Read + Seek> {
    r: R,
    pos: u64,
}

impl<R: Read + Seek> Rdr<R> {
    fn take(&mut self, n: usize) -> Result<Vec<u8>> {
        let mut b = vec![0u8; n];
        self.r.read_exact(&mut b)?;
        self.pos += n as u64;
        Ok(b)
    }

    fn skip(&mut self, n: u64) -> Result<()> {
        self.r.seek(SeekFrom::Current(n as i64))?;
        self.pos += n;
        Ok(())
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        if n > 64 * 1024 * 1024 {
            bail!("implausible string length {n} — file is corrupt or not GGUF");
        }
        Ok(String::from_utf8_lossy(&self.take(n)?).into_owned())
    }

    fn value(&mut self, t: u32) -> Result<Value> {
        Ok(match t {
            0 => Value::U8(self.take(1)?[0]),
            1 => Value::I8(self.take(1)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.take(2)?.try_into().unwrap())),
            3 => Value::I16(i16::from_le_bytes(self.take(2)?.try_into().unwrap())),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(self.take(4)?.try_into().unwrap())),
            6 => Value::F32(f32::from_le_bytes(self.take(4)?.try_into().unwrap())),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::String(self.string()?),
            9 => {
                // Skip large metadata arrays (e.g. tokenizer tables, since we use tokenizer.json)
                // cleanly with seek/skip so header parsing takes <5 ms and uses ~0 MB RAM!
                let et = self.u32()?;
                let len = self.u64()?;
                if et == 8 {
                    for _ in 0..len {
                        let slen = self.u64()?;
                        if slen > 64 * 1024 * 1024 {
                            bail!("implausible array string length {slen}");
                        }
                        self.skip(slen)?;
                    }
                } else {
                    let each: u64 = match et {
                        0 | 1 | 7 => 1,
                        2 | 3 => 2,
                        4 | 5 | 6 => 4,
                        10 | 11 | 12 => 8,
                        _ => bail!("unknown GGUF array element type {et}"),
                    };
                    let total = len
                        .checked_mul(each)
                        .ok_or_else(|| anyhow!("GGUF array byte length overflow"))?;
                    self.skip(total)?;
                }
                Value::SkippedArray { elem_type: et, len }
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            12 => Value::F64(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            other => bail!("unknown GGUF value type {other}"),
        })
    }
}

impl GgufFile {
    pub fn read(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let file_size = file.metadata()?.len();
        let mut rd = Rdr {
            r: BufReader::with_capacity(256 * 1024, file),
            pos: 0,
        };

        if rd.take(4)? != b"GGUF" {
            bail!("not a GGUF file (bad magic) — {}", path.display());
        }
        let _version = rd.u32()?;
        let n_tensors = rd.u64()?;
        let n_kv = rd.u64()?;
        if n_tensors > 1_000_000 || n_kv > 100_000 {
            bail!("implausible GGUF header ({n_tensors} tensors, {n_kv} kv)");
        }

        let mut kv = BTreeMap::new();
        for _ in 0..n_kv {
            let k = rd.string()?;
            let t = rd.u32()?;
            let v = rd
                .value(t)
                .with_context(|| format!("reading GGUF key '{k}'"))?;
            kv.insert(k, v);
        }

        let mut raw_tensors = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = rd.string()?;
            let nd = rd.u32()?;
            if nd > 8 {
                bail!("tensor '{name}' claims {nd} dimensions");
            }
            let dims: Vec<u64> = (0..nd).map(|_| rd.u64()).collect::<Result<_>>()?;
            let kind = GgmlType::from_id(rd.u32()?);
            let offset = rd.u64()?;
            let elements = dims
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| anyhow!("tensor '{name}' dims overflow"))?;
            let (blk_bytes, blk_elems) = kind
                .block()
                .ok_or_else(|| anyhow!("tensor '{name}' has unsupported ggml type {}", kind.name()))?;
            if elements % blk_elems != 0 {
                bail!(
                    "tensor '{name}': {elements} elements not divisible by {blk_elems} for {}",
                    kind.name()
                );
            }
            let size = (elements / blk_elems)
                .checked_mul(blk_bytes)
                .ok_or_else(|| anyhow!("tensor '{name}' size overflow"))?;
            raw_tensors.push(TensorInfo {
                name,
                kind,
                dims,
                offset,
                size,
            });
        }

        let align = kv
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32);
        if !align.is_power_of_two() {
            bail!("general.alignment = {align} is not a power of two");
        }
        let data_start = rd
            .pos
            .checked_add(align - 1)
            .map(|v| (v / align) * align)
            .ok_or_else(|| anyhow!("data_start overflow"))?;

        let mut tensors = BTreeMap::new();
        for mut t in raw_tensors {
            t.offset = t
                .offset
                .checked_add(data_start)
                .ok_or_else(|| anyhow!("tensor '{}' offset overflow", t.name))?;
            let end = t
                .offset
                .checked_add(t.size)
                .ok_or_else(|| anyhow!("tensor '{}' end overflow", t.name))?;
            if end > file_size {
                bail!(
                    "tensor '{}' ends at {end} past file size {file_size}",
                    t.name
                );
            }
            tensors.insert(t.name.clone(), t);
        }

        Ok(Self {
            kv,
            tensors,
            file_size,
        })
    }

    pub fn arch(&self) -> &str {
        self.kv
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
    }

    pub fn arch_u64(&self, key: &str) -> Option<u64> {
        self.kv
            .get(&format!("{}.{key}", self.arch()))
            .and_then(|v| v.as_u64())
    }

    pub fn arch_f64(&self, key: &str) -> Option<f64> {
        self.kv
            .get(&format!("{}.{key}", self.arch()))
            .and_then(|v| v.as_f64())
    }

    pub fn arch_str(&self, key: &str) -> Option<&str> {
        self.kv
            .get(&format!("{}.{key}", self.arch()))
            .and_then(|v| v.as_str())
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing GGUF tensor '{name}'"))
    }

    /// Exact pre-load GPU memory fit estimate (ported from PWL's `sdk/src/engine/fit.ts`).
    /// Computed directly from GGUF tensor sizes BEFORE allocating a single GPU buffer!
    pub fn estimate_fit(&self, max_seq_len: u64) -> Result<GpuFitEstimate> {
        let n_layer = self
            .arch_u64("block_count")
            .context("missing block_count in GGUF")?;
        let d_model = self
            .arch_u64("embedding_length")
            .context("missing embedding_length in GGUF")?;
        let n_head = self
            .arch_u64("attention.head_count")
            .context("missing attention.head_count in GGUF")?;
        let n_kv_head = self
            .arch_u64("attention.head_count_kv")
            .unwrap_or(n_head);
        let head_dim = self
            .arch_u64("attention.key_length")
            .or_else(|| {
                self.tensors
                    .get("blk.0.attn_q.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|q_rows| q_rows / n_head)
            })
            .unwrap_or(d_model / n_head);

        let has_untied_head = self.tensors.contains_key("output.weight");
        let mut gpu_weights_bytes: u64 = 0;
        let mut cpu_embed_bytes: u64 = 0;

        for (name, t) in &self.tensors {
            if name == "token_embd.weight" {
                cpu_embed_bytes = t.size;
                // Only upload quantized `token_embd.weight` to GPU if it is ALSO the tied LM head;
                // NEVER dequantize it to F32 on the GPU!
                if !has_untied_head {
                    gpu_weights_bytes += t.size;
                }
            } else {
                gpu_weights_bytes += t.size;
            }
        }

        // F16 KV cache (2 bytes/element): 2 (K+V) * n_layer * n_kv_head * head_dim * 2 bytes
        let kv_bytes_per_token = 2 * n_layer * n_kv_head * head_dim * 2;
        let kv_bytes = (max_seq_len + 2) * kv_bytes_per_token;
        // Reusable scratch + staging + pipeline headroom (~192 MiB for max_seq_len <= 512)
        let scratch_bytes = 192 * 1024 * 1024;

        Ok(GpuFitEstimate {
            gpu_weights_bytes,
            cpu_embed_bytes,
            kv_bytes,
            kv_bytes_per_token,
            total_gpu_bytes: gpu_weights_bytes + kv_bytes + scratch_bytes,
        })
    }
}

#[derive(Debug, Clone)]
pub struct GpuFitEstimate {
    pub gpu_weights_bytes: u64,
    pub cpu_embed_bytes: u64,
    pub kv_bytes: u64,
    #[allow(dead_code)]
    pub kv_bytes_per_token: u64,
    pub total_gpu_bytes: u64,
}

/// Read exact bytes of a tensor from an already-opened GGUF `File`.
pub fn read_tensor_bytes(file: &mut File, t: &TensorInfo) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(t.offset))?;
    let mut buf = vec![0u8; t.size as usize];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

/// Read a tensor whose weights are F32 or F16 (e.g. RMSNorm gains) directly into `Vec<f32>`.
pub fn read_tensor_f32(file: &mut File, t: &TensorInfo) -> Result<Vec<f32>> {
    let raw = read_tensor_bytes(file, t)?;
    match t.kind {
        GgmlType::F32 => {
            let mut out = Vec::with_capacity(raw.len() / 4);
            for chunk in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
            Ok(out)
        }
        GgmlType::F16 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.chunks_exact(2) {
                out.push(f16::from_le_bytes(chunk.try_into().unwrap()).to_f32());
            }
            Ok(out)
        }
        other => bail!(
            "expected F32/F16 tensor for '{}', got {}",
            t.name,
            other.name()
        ),
    }
}

/// CPU-side single-row dequantizer for `token_embd.weight` (PWL Pillar #1).
/// Decodes row `row_idx` of length `cols` (`d_model`) from `table_bytes` into `out` in <0.01 ms.
pub fn dequant_row_f32(
    kind: GgmlType,
    table_bytes: &[u8],
    row_idx: usize,
    cols: usize,
    scale: f32,
    out: &mut Vec<f32>,
) -> Result<()> {
    let (blk_bytes, blk_elems) = kind
        .block()
        .ok_or_else(|| anyhow!("cannot dequantize unsupported type {}", kind.name()))?;
    let blk_bytes = blk_bytes as usize;
    let blk_elems = blk_elems as usize;
    let blocks_per_row = cols / blk_elems;
    let row_bytes = blocks_per_row * blk_bytes;
    let start = row_idx * row_bytes;
    if start + row_bytes > table_bytes.len() {
        bail!(
            "embedding row {row_idx} out of bounds ({start}+{row_bytes} > {})",
            table_bytes.len()
        );
    }
    let row = &table_bytes[start..start + row_bytes];
    let base_len = out.len();
    out.resize(base_len + cols, 0.0);
    let dst = &mut out[base_len..base_len + cols];

    match kind {
        GgmlType::F32 => {
            for (i, ch) in row.chunks_exact(4).enumerate() {
                dst[i] = f32::from_le_bytes(ch.try_into().unwrap()) * scale;
            }
        }
        GgmlType::F16 => {
            for (i, ch) in row.chunks_exact(2).enumerate() {
                dst[i] = f16::from_le_bytes(ch.try_into().unwrap()).to_f32() * scale;
            }
        }
        GgmlType::Q4_0 => {
            for (b, blk) in row.chunks_exact(18).enumerate() {
                let d = read_f16(blk, 0) * scale;
                let o = b * 32;
                for i in 0..16 {
                    let byte = blk[2 + i];
                    dst[o + i] = ((byte & 0x0F) as f32 - 8.0) * d;
                    dst[o + 16 + i] = ((byte >> 4) as f32 - 8.0) * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            for (b, blk) in row.chunks_exact(20).enumerate() {
                let d = read_f16(blk, 0) * scale;
                let m = read_f16(blk, 2) * scale;
                let o = b * 32;
                for i in 0..16 {
                    let byte = blk[4 + i];
                    dst[o + i] = (byte & 0x0F) as f32 * d + m;
                    dst[o + 16 + i] = (byte >> 4) as f32 * d + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (b, blk) in row.chunks_exact(22).enumerate() {
                let d = read_f16(blk, 0) * scale;
                let qh = u32::from_le_bytes(blk[2..6].try_into().unwrap());
                let o = b * 32;
                for i in 0..16 {
                    let byte = blk[6 + i];
                    let x0 = ((byte & 0x0F) as u32) | (((qh >> i) & 1) << 4);
                    let x1 = ((byte >> 4) as u32) | (((qh >> (i + 16)) & 1) << 4);
                    dst[o + i] = (x0 as f32 - 16.0) * d;
                    dst[o + 16 + i] = (x1 as f32 - 16.0) * d;
                }
            }
        }
        GgmlType::Q5_1 => {
            for (b, blk) in row.chunks_exact(24).enumerate() {
                let d = read_f16(blk, 0) * scale;
                let m = read_f16(blk, 2) * scale;
                let qh = u32::from_le_bytes(blk[4..8].try_into().unwrap());
                let o = b * 32;
                for i in 0..16 {
                    let byte = blk[8 + i];
                    let x0 = ((byte & 0x0F) as u32) | (((qh >> i) & 1) << 4);
                    let x1 = ((byte >> 4) as u32) | (((qh >> (i + 16)) & 1) << 4);
                    dst[o + i] = x0 as f32 * d + m;
                    dst[o + 16 + i] = x1 as f32 * d + m;
                }
            }
        }
        GgmlType::Q8_0 => {
            for (b, blk) in row.chunks_exact(34).enumerate() {
                let d = read_f16(blk, 0) * scale;
                let o = b * 32;
                for i in 0..32 {
                    dst[o + i] = (blk[2 + i] as i8) as f32 * d;
                }
            }
        }
        GgmlType::Q4K => {
            for (b, blk) in row.chunks_exact(144).enumerate() {
                let d = read_f16(blk, 0) * scale;
                let dmin = read_f16(blk, 2) * scale;
                let sc = &blk[4..16];
                let qs = &blk[16..144];
                let o = b * 256;
                for j in 0..4 {
                    let (s0, m0) = decode_q4k_scale_min(sc, j * 2);
                    let (s1, m1) = decode_q4k_scale_min(sc, j * 2 + 1);
                    let d1 = d * s0 as f32;
                    let mn1 = dmin * m0 as f32;
                    let d2 = d * s1 as f32;
                    let mn2 = dmin * m1 as f32;
                    let qbase = j * 32;
                    for l in 0..32 {
                        let byte = qs[qbase + l];
                        dst[o + j * 64 + l] = d1 * (byte & 0x0F) as f32 - mn1;
                        dst[o + j * 64 + 32 + l] = d2 * (byte >> 4) as f32 - mn2;
                    }
                }
            }
        }
        GgmlType::Q5K => {
            for (b, blk) in row.chunks_exact(176).enumerate() {
                let d = read_f16(blk, 0) * scale;
                let dmin = read_f16(blk, 2) * scale;
                let sc = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let o = b * 256;
                for j in 0..4 {
                    let (s0, m0) = decode_q4k_scale_min(sc, j * 2);
                    let (s1, m1) = decode_q4k_scale_min(sc, j * 2 + 1);
                    let d1 = d * s0 as f32;
                    let mn1 = dmin * m0 as f32;
                    let d2 = d * s1 as f32;
                    let mn2 = dmin * m1 as f32;
                    let u1 = 1u8 << (j * 2);
                    let u2 = 1u8 << (j * 2 + 1);
                    let qbase = j * 32;
                    for l in 0..32 {
                        let byte = qs[qbase + l];
                        let hi1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let hi2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[o + j * 64 + l] = d1 * ((byte & 0x0F) + hi1) as f32 - mn1;
                        dst[o + j * 64 + 32 + l] = d2 * ((byte >> 4) + hi2) as f32 - mn2;
                    }
                }
            }
        }
        GgmlType::Q6K => {
            for (b, blk) in row.chunks_exact(210).enumerate() {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = read_f16(blk, 208) * scale;
                let o = b * 256;
                for half_i in 0..2 {
                    let ql_h = &ql[half_i * 64..];
                    let qh_h = &qh[half_i * 32..];
                    let sc_h = &sc[half_i * 8..];
                    let oh = o + half_i * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql_h[l] & 0x0F) | (((qh_h[l] >> 0) & 3) << 4)) as i32 - 32;
                        let q2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32 - 32;
                        dst[oh + l] = d * (sc_h[is] as i8) as f32 * q1 as f32;
                        dst[oh + l + 32] = d * (sc_h[is + 2] as i8) as f32 * q2 as f32;
                        dst[oh + l + 64] = d * (sc_h[is + 4] as i8) as f32 * q3 as f32;
                        dst[oh + l + 96] = d * (sc_h[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        other => bail!("CPU embedding dequant not implemented for {}", other.name()),
    }

    Ok(())
}

#[inline]
fn read_f16(buf: &[u8], off: usize) -> f32 {
    f16::from_le_bytes([buf[off], buf[off + 1]]).to_f32()
}

#[inline]
fn decode_q4k_scale_min(sc: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        let a = sc[j + 4];
        let s = (a & 0x0F) | ((sc[j - 4] >> 6) << 4);
        let m = (a >> 4) | ((sc[j] >> 6) << 4);
        (s, m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dequant_q4_0_matches_split_half_nibble_layout() {
        // PWL lesson: element i and i+16 share byte i (low nibble = i, high = i+16).
        let mut blk = vec![0u8; 18];
        blk[0..2].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
        // byte 0: low=10 (+2 -> 4.0), high=5 (-3 -> -6.0)
        blk[2] = (5 << 4) | 10;
        let mut out = Vec::new();
        dequant_row_f32(GgmlType::Q4_0, &blk, 0, 32, 1.0, &mut out).unwrap();
        assert_eq!(out.len(), 32);
        assert!((out[0] - 4.0).abs() < 1e-4);
        assert!((out[16] - (-6.0)).abs() < 1e-4);
    }

    #[test]
    fn dequant_q8_0_scales_correctly() {
        let mut blk = vec![0u8; 34];
        blk[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        blk[2] = (-10i8) as u8;
        blk[3] = 20u8;
        let mut out = Vec::new();
        dequant_row_f32(GgmlType::Q8_0, &blk, 0, 32, 2.0, &mut out).unwrap();
        assert!((out[0] - (-10.0)).abs() < 1e-4);
        assert!((out[1] - 20.0).abs() < 1e-4);
    }
}
