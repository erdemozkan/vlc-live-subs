//! Pure WGSL compute kernels adapted from PWL's verified WebGPU engine (`kquant.ts` &
//! `engine_qwen_stream.ts`) for native cross-platform execution via `wgpu` (Metal / Vulkan / DX12).
//!
//! Includes:
//! - Word-loaded quantized decode matvec (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`)
//!   with both subgroup-shuffle fast path (`enable subgroups;`) and universal workgroup-tree fallback.
//! - Register-tiled 64x32 batched prompt prefill matmul (4x4 register tile per thread).
//! - F16 KV cache packing & online-softmax attention (with Gemma-3 sliding window + softcap).
//! - 2-pass GPU argmax (reads back only 4 bytes per generated token).

use anyhow::{Result, bail};

use crate::gguf::GgmlType;

const COMMON_BITS: &str = r#"
fn kBits(w: u32, sh: u32, mask: u32) -> vec4<f32> {
    return vec4<f32>((vec4<u32>(w) >> (vec4<u32>(0u, 8u, 16u, 24u) + sh)) & vec4<u32>(mask));
}
"#;

const UNALIGNED_LD: &str = r#"
fn kLd(o: u32) -> u32 {
    let i = o >> 2u;
    let s = (o & 3u) * 8u;
    if (s == 0u) { return Wq[i]; }
    return (Wq[i] >> s) | (Wq[i + 1u] << (32u - s));
}
fn kS8(w: u32) -> vec4<f32> {
    return vec4<f32>(vec4<i32>(vec4<u32>(w) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u));
}
fn kBit4(w: u32, i0: u32) -> vec4<f32> {
    return vec4<f32>((vec4<u32>(w) >> (vec4<u32>(0u, 1u, 2u, 3u) + i0)) & vec4<u32>(1u));
}
"#;

const HDR_45: &str = r#"
fn kSc(wo: u32, i: u32) -> u32 {
    return (Wq[wo + 1u + (i >> 2u)] >> ((i & 3u) * 8u)) & 0xffu;
}
fn kHdr(bo: u32, j: u32) -> vec2<f32> {
    let wo = bo >> 2u;
    let dd = unpack2x16float(Wq[wo]);
    var sc: u32;
    var mn: u32;
    if (j < 4u) {
        sc = kSc(wo, j) & 63u;
        mn = kSc(wo, j + 4u) & 63u;
    } else {
        let a = kSc(wo, j + 4u);
        sc = (a & 15u) | ((kSc(wo, j - 4u) >> 6u) << 4u);
        mn = (a >> 4u) | ((kSc(wo, j) >> 6u) << 4u);
    }
    return vec2<f32>(dd.x * f32(sc), dd.y * f32(mn));
}
"#;

const MIX_45: &str = r#"
fn kPair(bo: u32, j: u32, q: u32, h: vec2<f32>) -> mat2x4<f32> {
    let r = kRaw(bo, j, q);
    return mat2x4<f32>(r[0] * h.x - h.y, r[1] * h.x - h.y);
}
"#;

fn is_by_32(kind: GgmlType) -> bool {
    matches!(
        kind,
        GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::F16
    )
}

fn chunk_addr_wgsl(kind: GgmlType) -> &'static str {
    if is_by_32(kind) {
        r#"
fn kBo(r: u32, c: u32, cols: u32) -> u32 { return r * (cols / 32u) * (KBLK / 8u); }
fn kJ(c: u32) -> u32 { return c; }
"#
    } else {
        r#"
fn kBo(r: u32, c: u32, cols: u32) -> u32 { return (r * (cols / 256u) + (c >> 3u)) * KBLK; }
fn kJ(c: u32) -> u32 { return c & 7u; }
"#
    }
}

fn type_chunk_wgsl(kind: GgmlType) -> Result<String> {
    let body = match kind {
        GgmlType::Q4_0 => format!(
            "{UNALIGNED_LD}\n{}",
            r#"
const KBLK: u32 = 144u; // 8 * 18 bytes
fn kHdr(bo: u32, j: u32) -> vec2<f32> {
    return vec2<f32>(unpack2x16float(kLd(bo + j * 18u) & 0xffffu).x, 0.0);
}
fn kRaw(bo: u32, j: u32, q: u32) -> mat2x4<f32> {
    let w = kLd(bo + j * 18u + 2u + q * 4u);
    return mat2x4<f32>(kBits(w, 0u, 15u), kBits(w, 4u, 15u));
}
fn kPair(bo: u32, j: u32, q: u32, h: vec2<f32>) -> mat2x4<f32> {
    let r = kRaw(bo, j, q);
    return mat2x4<f32>((r[0] - 8.0) * h.x, (r[1] - 8.0) * h.x);
}
"#
        ),
        GgmlType::Q4_1 => format!(
            "{UNALIGNED_LD}\n{}",
            r#"
const KBLK: u32 = 160u; // 8 * 20 bytes
fn kHdr(bo: u32, j: u32) -> vec2<f32> {
    return unpack2x16float(kLd(bo + j * 20u));
}
fn kRaw(bo: u32, j: u32, q: u32) -> mat2x4<f32> {
    let w = kLd(bo + j * 20u + 4u + q * 4u);
    return mat2x4<f32>(kBits(w, 0u, 15u), kBits(w, 4u, 15u));
}
fn kPair(bo: u32, j: u32, q: u32, h: vec2<f32>) -> mat2x4<f32> {
    let r = kRaw(bo, j, q);
    return mat2x4<f32>(r[0] * h.x + h.y, r[1] * h.x + h.y);
}
"#
        ),
        GgmlType::Q5_0 => format!(
            "{UNALIGNED_LD}\n{}",
            r#"
const KBLK: u32 = 176u; // 8 * 22 bytes
fn kHdr(bo: u32, j: u32) -> vec2<f32> {
    return vec2<f32>(unpack2x16float(kLd(bo + j * 22u) & 0xffffu).x, 0.0);
}
fn kRaw(bo: u32, j: u32, q: u32) -> mat2x4<f32> {
    let b = bo + j * 22u;
    let hw = kLd(b + 2u);
    let w = kLd(b + 6u + q * 4u);
    return mat2x4<f32>(
        kBits(w, 0u, 15u) + 16.0 * kBit4(hw, q * 4u),
        kBits(w, 4u, 15u) + 16.0 * kBit4(hw, 16u + q * 4u)
    );
}
fn kPair(bo: u32, j: u32, q: u32, h: vec2<f32>) -> mat2x4<f32> {
    let r = kRaw(bo, j, q);
    return mat2x4<f32>((r[0] - 16.0) * h.x, (r[1] - 16.0) * h.x);
}
"#
        ),
        GgmlType::Q5_1 => format!(
            "{UNALIGNED_LD}\n{}",
            r#"
const KBLK: u32 = 192u; // 8 * 24 bytes
fn kHdr(bo: u32, j: u32) -> vec2<f32> {
    return unpack2x16float(kLd(bo + j * 24u));
}
fn kRaw(bo: u32, j: u32, q: u32) -> mat2x4<f32> {
    let b = bo + j * 24u;
    let hw = kLd(b + 4u);
    let w = kLd(b + 8u + q * 4u);
    return mat2x4<f32>(
        kBits(w, 0u, 15u) + 16.0 * kBit4(hw, q * 4u),
        kBits(w, 4u, 15u) + 16.0 * kBit4(hw, 16u + q * 4u)
    );
}
fn kPair(bo: u32, j: u32, q: u32, h: vec2<f32>) -> mat2x4<f32> {
    let r = kRaw(bo, j, q);
    return mat2x4<f32>(r[0] * h.x + h.y, r[1] * h.x + h.y);
}
"#
        ),
        GgmlType::Q8_0 => format!(
            "{UNALIGNED_LD}\n{}",
            r#"
const KBLK: u32 = 272u; // 8 * 34 bytes
fn kHdr(bo: u32, j: u32) -> vec2<f32> {
    return vec2<f32>(unpack2x16float(kLd(bo + j * 34u) & 0xffffu).x, 0.0);
}
fn kRaw(bo: u32, j: u32, q: u32) -> mat2x4<f32> {
    let b = bo + j * 34u + 2u + q * 4u;
    return mat2x4<f32>(kS8(kLd(b)), kS8(kLd(b + 16u)));
}
fn kPair(bo: u32, j: u32, q: u32, h: vec2<f32>) -> mat2x4<f32> {
    let r = kRaw(bo, j, q);
    return mat2x4<f32>(r[0] * h.x, r[1] * h.x);
}
"#
        ),
        GgmlType::F16 => r#"
const KBLK: u32 = 512u; // 8 * 64 bytes
fn kHdr(bo: u32, j: u32) -> vec2<f32> { return vec2<f32>(1.0, 0.0); }
fn kRaw(bo: u32, j: u32, q: u32) -> mat2x4<f32> {
    let w = (bo >> 2u) + j * 16u + q * 2u;
    return mat2x4<f32>(
        vec4<f32>(unpack2x16float(Wq[w]), unpack2x16float(Wq[w + 1u])),
        vec4<f32>(unpack2x16float(Wq[w + 8u]), unpack2x16float(Wq[w + 9u]))
    );
}
fn kPair(bo: u32, j: u32, q: u32, h: vec2<f32>) -> mat2x4<f32> { return kRaw(bo, j, q); }
"#
        .to_string(),
        GgmlType::Q4K => format!(
            "{HDR_45}\n{}\n{MIX_45}",
            r#"
const KBLK: u32 = 144u;
fn kRaw(bo: u32, j: u32, q: u32) -> mat2x4<f32> {
    let qw = (bo >> 2u) + 4u + (j >> 1u) * 8u + q;
    let sh = (j & 1u) * 4u;
    return mat2x4<f32>(kBits(Wq[qw], sh, 15u), kBits(Wq[qw + 4u], sh, 15u));
}
"#
        ),
        GgmlType::Q5K => format!(
            "{HDR_45}\n{}\n{MIX_45}",
            r#"
const KBLK: u32 = 176u;
fn kRaw(bo: u32, j: u32, q: u32) -> mat2x4<f32> {
    let wo = bo >> 2u;
    let qw = wo + 12u + (j >> 1u) * 8u + q;
    let sh = (j & 1u) * 4u;
    let hw = wo + 4u + q;
    return mat2x4<f32>(
        kBits(Wq[qw], sh, 15u) + 16.0 * kBits(Wq[hw], j, 1u),
        kBits(Wq[qw + 4u], sh, 15u) + 16.0 * kBits(Wq[hw + 4u], j, 1u)
    );
}
"#
        ),
        GgmlType::Q6K => format!(
            "{UNALIGNED_LD}\n{}",
            r#"
const KBLK: u32 = 210u;
fn kI8(b: u32) -> f32 { return f32(i32(b << 24u) >> 24u); }
fn kHdr(bo: u32, j: u32) -> vec2<f32> {
    let d = unpack2x16float(kLd(bo + 208u) & 0xffffu).x;
    let sw = kLd(bo + 192u + j * 2u);
    return vec2<f32>(d * kI8(sw & 0xffu), d * kI8((sw >> 8u) & 0xffu));
}
fn kRaw(bo: u32, j: u32, q: u32) -> mat2x4<f32> {
    let hf = j >> 2u;
    let k = j & 3u;
    let ql = bo + hf * 64u + (k & 1u) * 32u + q * 4u;
    let sh = (k >> 1u) * 4u;
    let qh = bo + 128u + hf * 32u + q * 4u;
    let hs = k * 2u;
    return mat2x4<f32>(
        kBits(kLd(ql), sh, 15u) + 16.0 * kBits(kLd(qh), hs, 3u),
        kBits(kLd(ql + 16u), sh, 15u) + 16.0 * kBits(kLd(qh + 16u), hs, 3u)
    );
}
fn kPair(bo: u32, j: u32, q: u32, h: vec2<f32>) -> mat2x4<f32> {
    let r = kRaw(bo, j, q);
    return mat2x4<f32>((r[0] - 32.0) * h.x, (r[1] - 32.0) * h.y);
}
"#
        ),
        other => bail!("unsupported GPU matvec quant type {}", other.name()),
    };
    Ok(format!("{COMMON_BITS}\n{body}\n{}", chunk_addr_wgsl(kind)))
}

fn unit_dot_wgsl(kind: GgmlType) -> Result<String> {
    const UNIT_COMMON: &str = r#"
fn kBytes(w: u32) -> vec4<u32> {
    return (vec4<u32>(w) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u);
}
const ONE4: vec4<f32> = vec4<f32>(1.0);
const BIT0: vec4<u32> = vec4<u32>(0u, 8u, 16u, 24u);
"#;
    match kind {
        GgmlType::Q4K | GgmlType::Q5K => {
            let is_q5 = kind == GgmlType::Q5K;
            let kblk = if is_q5 { 176 } else { 144 };
            let qw_off = if is_q5 { 12 } else { 4 };
            let q5_extra = if is_q5 {
                r#"
        let hw = vec4<u32>(Wq[wo + 4u + w]);
        lo = vec4<f32>((by & vec4<u32>(15u)) | (((hw >> (BIT0 + j0)) & vec4<u32>(1u)) << vec4<u32>(4u)));
        hi = vec4<f32>((by >> vec4<u32>(4u)) | (((hw >> (BIT0 + j0 + 1u)) & vec4<u32>(1u)) << vec4<u32>(4u)));
"#
            } else {
                ""
            };
            Ok(format!(
                r#"
{UNIT_COMMON}
const KBLK: u32 = {kblk}u;
const KUNIT: u32 = 64u;
fn kUBo(r: u32, u: u32, cols: u32) -> u32 {{ return (r * (cols / 256u) + u / 4u) * KBLK; }}
fn kUJ(u: u32) -> u32 {{ return u & 3u; }}
fn kSc(wo: u32, i: u32) -> u32 {{ return (Wq[wo + 1u + (i >> 2u)] >> ((i & 3u) * 8u)) & 0xffu; }}
fn kScMn(wo: u32, j: u32) -> vec2<f32> {{
    if (j < 4u) {{ return vec2<f32>(f32(kSc(wo, j) & 63u), f32(kSc(wo, j + 4u) & 63u)); }}
    let a = kSc(wo, j + 4u);
    return vec2<f32>(f32((a & 15u) | ((kSc(wo, j - 4u) >> 6u) << 4u)), f32((a >> 4u) | ((kSc(wo, j) >> 6u) << 4u)));
}}
fn kUnitDot(bo: u32, i: u32, xo: u32) -> f32 {{
    let wo = bo >> 2u;
    let dd = unpack2x16float(Wq[wo]);
    let j0 = i * 2u;
    let a = kScMn(wo, j0);
    let b = kScMn(wo, j0 + 1u);
    let qw = wo + {qw_off}u + i * 8u;
    var sq = vec2<f32>(0.0);
    var sx = vec2<f32>(0.0);
    for (var w: u32 = 0u; w < 8u; w = w + 1u) {{
        let by = kBytes(Wq[qw + w]);
        var lo = vec4<f32>(by & vec4<u32>(15u));
        var hi = vec4<f32>(by >> vec4<u32>(4u));
        {q5_extra}
        let xa = x[xo + w];
        let xb = x[xo + 8u + w];
        sq = sq + vec2<f32>(dot(lo, xa), dot(hi, xb));
        sx = sx + vec2<f32>(dot(xa, ONE4), dot(xb, ONE4));
    }}
    return dd.x * (a.x * sq.x + b.x * sq.y) - dd.y * (a.y * sx.x + b.y * sx.y);
}}
"#
            ))
        }
        GgmlType::Q6K => Ok(format!(
            r#"
{UNIT_COMMON}
const KBLK: u32 = 210u;
const KUNIT: u32 = 128u;
fn kUBo(r: u32, u: u32, cols: u32) -> u32 {{ return (r * (cols / 256u) + (u >> 1u)) * KBLK; }}
fn kUJ(u: u32) -> u32 {{ return u & 1u; }}
fn kLd(o: u32) -> u32 {{
    let i = o >> 2u;
    let s = (o & 3u) * 8u;
    if (s == 0u) {{ return Wq[i]; }}
    return (Wq[i] >> s) | (Wq[i + 1u] << (32u - s));
}}
fn kI8x4(w: u32) -> vec4<f32> {{
    return vec4<f32>(vec4<i32>(vec4<u32>(w) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u));
}}
fn kUnitDot(bo: u32, hf: u32, xo: u32) -> f32 {{
    let d = unpack2x16float(kLd(bo + 208u) & 0xffffu).x;
    let s0 = kI8x4(kLd(bo + 192u + hf * 8u));
    let s1 = kI8x4(kLd(bo + 196u + hf * 8u));
    let ql = bo + hf * 64u;
    let qh = bo + 128u + hf * 32u;
    var total: f32 = 0.0;
    for (var e: u32 = 0u; e < 2u; e = e + 1u) {{
        var sq = vec4<f32>(0.0);
        var sx = vec4<f32>(0.0);
        for (var q: u32 = e * 4u; q < e * 4u + 4u; q = q + 1u) {{
            let a = kBytes(kLd(ql + q * 4u));
            let b = kBytes(kLd(ql + 32u + q * 4u));
            let hb = kBytes(kLd(qh + q * 4u));
            let q0 = vec4<f32>((a & vec4<u32>(15u)) | ((hb & vec4<u32>(3u)) << vec4<u32>(4u)));
            let q1 = vec4<f32>((b & vec4<u32>(15u)) | (((hb >> vec4<u32>(2u)) & vec4<u32>(3u)) << vec4<u32>(4u)));
            let q2 = vec4<f32>((a >> vec4<u32>(4u)) | (((hb >> vec4<u32>(4u)) & vec4<u32>(3u)) << vec4<u32>(4u)));
            let q3 = vec4<f32>((b >> vec4<u32>(4u)) | ((hb >> vec4<u32>(6u)) << vec4<u32>(4u)));
            let x0 = x[xo + q];
            let x1 = x[xo + 8u + q];
            let x2 = x[xo + 16u + q];
            let x3 = x[xo + 24u + q];
            sq = sq + vec4<f32>(dot(q0, x0), dot(q1, x1), dot(q2, x2), dot(q3, x3));
            sx = sx + vec4<f32>(dot(x0, ONE4), dot(x1, ONE4), dot(x2, ONE4), dot(x3, ONE4));
        }}
        let sc = vec4<f32>(
            select(s0.x, s0.y, e == 1u),
            select(s0.z, s0.w, e == 1u),
            select(s1.x, s1.y, e == 1u),
            select(s1.z, s1.w, e == 1u)
        );
        total = total + dot(sc, sq - 32.0 * sx);
    }}
    return d * total;
}}
"#
        )),
        GgmlType::Q8_0 => Ok(format!(
            r#"
{UNALIGNED_LD}
const KUNIT: u32 = 32u;
fn kUBo(r: u32, u: u32, cols: u32) -> u32 {{ return r * (cols / 32u) * 34u; }}
fn kUJ(u: u32) -> u32 {{ return u; }}
fn kUnitDot(bo: u32, j: u32, xo: u32) -> f32 {{
    let b = bo + j * 34u;
    let wi = b >> 2u;
    var s: f32 = 0.0;
    if ((b & 3u) == 0u) {{
        var prev = Wq[wi];
        let d = unpack2x16float(prev & 0xffffu).x;
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {{
            let next = Wq[wi + 1u + k];
            let word = (prev >> 16u) | (next << 16u);
            s = s + dot(kS8(word), x[xo + k]);
            prev = next;
        }}
        return d * s;
    }} else {{
        let d = unpack2x16float(Wq[wi] >> 16u).x;
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {{
            s = s + dot(kS8(Wq[wi + 1u + k]), x[xo + k]);
        }}
        return d * s;
    }}
}}
"#
        )),
        GgmlType::Q5_0 => Ok(format!(
            r#"
{COMMON_BITS}
{UNALIGNED_LD}
const ONE4: vec4<f32> = vec4<f32>(1.0);
const KUNIT: u32 = 32u;
fn kUBo(r: u32, u: u32, cols: u32) -> u32 {{ return r * (cols / 32u) * 22u; }}
fn kUJ(u: u32) -> u32 {{ return u; }}
fn kUnitDot(bo: u32, j: u32, xo: u32) -> f32 {{
    let b = bo + j * 22u;
    let d = unpack2x16float(kLd(b) & 0xffffu).x;
    let hw = kLd(b + 2u);
    var sq: f32 = 0.0;
    var sx: f32 = 0.0;
    for (var q: u32 = 0u; q < 4u; q = q + 1u) {{
        let w = kLd(b + 6u + q * 4u);
        let lo = kBits(w, 0u, 15u) + 16.0 * kBit4(hw, q * 4u);
        let hi = kBits(w, 4u, 15u) + 16.0 * kBit4(hw, 16u + q * 4u);
        let xa = x[xo + q];
        let xb = x[xo + 4u + q];
        sq = sq + dot(lo, xa) + dot(hi, xb);
        sx = sx + dot(xa + xb, ONE4);
    }}
    return d * (sq - 16.0 * sx);
}}
"#
        )),
        _ => {
            let chunk = type_chunk_wgsl(kind)?;
            Ok(format!(
                r#"
{chunk}
const KUNIT: u32 = 32u;
fn kUBo(r: u32, u: u32, cols: u32) -> u32 {{ return kBo(r, u, cols); }}
fn kUJ(u: u32) -> u32 {{ return kJ(u); }}
fn kUnitDot(bo: u32, j: u32, xo: u32) -> f32 {{
    let h = kHdr(bo, j);
    var s: f32 = 0.0;
    for (var q: u32 = 0u; q < 4u; q = q + 1u) {{
        let w = kPair(bo, j, q, h);
        s = s + dot(w[0], x[xo + q]) + dot(w[1], x[xo + 4u + q]);
    }}
    return s;
}}
"#
            ))
        }
    }
}

/// Unified decode matvec kernel for both layer weights (`row_offset = 0`) and chunked LM heads
/// (`row_offset = chunk_start`).
///
/// - When `use_subgroups == true`: 64 threads/WG = 4 rows x 16 lanes, subgroup-shuffle reduction
///   (dispatch `rows.div_ceil(4)` workgroups).
/// - When `use_subgroups == false`: 256 threads/WG = 32 rows x 8 lanes, workgroup-tree reduction
///   (dispatch `rows.div_ceil(32)` workgroups).
pub fn decode_matvec_wgsl(kind: GgmlType, use_subgroups: bool) -> Result<String> {
    if use_subgroups {
        let unit = unit_dot_wgsl(kind)?;
        Ok(format!(
            r#"
@group(0) @binding(0) var<storage, read> Wq: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: vec4<u32>; // rows, cols, flags (1=bias, 2=add), row_offset
@group(0) @binding(4) var<storage, read> bias: array<f32>;
{unit}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let rows = p.x;
    let cols = p.y;
    let lane = li & 15u;
    let r = wid.x * 4u + (li >> 4u);
    let nu = cols / KUNIT;
    var sum: f32 = 0.0;
    if (r < rows) {{
        for (var u: u32 = lane; u < nu; u = u + 16u) {{
            sum = sum + kUnitDot(kUBo(r, u, cols), kUJ(u), u * (KUNIT / 4u));
        }}
    }}
    sum = sum + subgroupShuffleXor(sum, 8u);
    sum = sum + subgroupShuffleXor(sum, 4u);
    sum = sum + subgroupShuffleXor(sum, 2u);
    sum = sum + subgroupShuffleXor(sum, 1u);
    if (lane == 0u && r < rows) {{
        var v = sum;
        if ((p.z & 1u) != 0u) {{ v = v + bias[r]; }}
        if ((p.z & 2u) != 0u) {{ v = v + y[p.w + r]; }}
        y[p.w + r] = v;
    }}
}}
"#
        ))
    } else {
        let chunk = type_chunk_wgsl(kind)?;
        Ok(format!(
            r#"
@group(0) @binding(0) var<storage, read> Wq: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: vec4<u32>; // rows, cols, flags (1=bias, 2=add), row_offset
@group(0) @binding(4) var<storage, read> bias: array<f32>;
{chunk}
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let rows = p.x;
    let cols = p.y;
    let lane = li & 7u;
    let r = wid.x * 32u + (li >> 3u);
    let nch = cols / 32u;
    var sum: f32 = 0.0;
    if (r < rows) {{
        for (var c: u32 = lane; c < nch; c = c + 8u) {{
            let bo = kBo(r, c, cols);
            let j = kJ(c);
            let h = kHdr(bo, j);
            for (var q: u32 = 0u; q < 4u; q = q + 1u) {{
                let w = kPair(bo, j, q, h);
                sum = sum + dot(w[0], x[c * 8u + q]) + dot(w[1], x[c * 8u + 4u + q]);
            }}
        }}
    }}
    part[li] = sum;
    workgroupBarrier();
    for (var s: u32 = 4u; s > 0u; s = s >> 1u) {{
        if (lane < s) {{ part[li] = part[li] + part[li + s]; }}
        workgroupBarrier();
    }}
    if (lane == 0u && r < rows) {{
        var v = part[li];
        if ((p.z & 1u) != 0u) {{ v = v + bias[r]; }}
        if ((p.z & 2u) != 0u) {{ v = v + y[p.w + r]; }}
        y[p.w + r] = v;
    }}
}}
"#
        ))
    }
}

/// PWL's register-tiled 64x32 batched prompt prefill kernel (128 threads/WG, 4x4 register tile).
/// Dispatch: `(rows.div_ceil(64), n_tokens.div_ceil(32), 1)`.
pub fn prefill_matvec_wgsl(kind: GgmlType) -> Result<String> {
    let chunk = type_chunk_wgsl(kind)?;
    Ok(format!(
        r#"
@group(0) @binding(0) var<storage, read> Wq: array<u32>;
@group(0) @binding(1) var<storage, read> xv: array<vec4<f32>>; // [N, cols/4]
@group(0) @binding(2) var<storage, read_write> y: array<f32>;  // [N, rows]
@group(0) @binding(3) var<uniform> p: vec4<u32>; // rows, cols, hasBias, N
@group(0) @binding(4) var<storage, read> bias: array<f32>;
{chunk}
var<workgroup> Ws: array<vec4<f32>, 576>; // [64 rows][9]
var<workgroup> Xs: array<vec4<f32>, 288>; // [32 positions][9]
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let rows = p.x;
    let cols = p.y;
    let N = p.w;
    let r0 = wid.x * 64u;
    let n0 = wid.y * 32u;
    let nch = cols / 32u;
    let c4r = cols / 4u;
    let rg = li & 15u;
    let pg = li >> 4u;
    var l0 = vec4<f32>(0.0); var l1 = vec4<f32>(0.0); var l2 = vec4<f32>(0.0); var l3 = vec4<f32>(0.0);
    var h0 = vec4<f32>(0.0); var h1 = vec4<f32>(0.0); var h2 = vec4<f32>(0.0); var h3 = vec4<f32>(0.0);
    for (var b: u32 = 0u; b < nch; b = b + 1u) {{
        for (var t: u32 = li; t < 256u; t = t + 128u) {{
            let row = t >> 2u;
            let q = t & 3u;
            let r = r0 + row;
            var w = mat2x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0));
            if (r < rows) {{
                let bo = kBo(r, b, cols);
                let j = kJ(b);
                w = kPair(bo, j, q, kHdr(bo, j));
            }}
            Ws[row * 9u + q] = w[0];
            Ws[row * 9u + 4u + q] = w[1];
        }}
        for (var e: u32 = li; e < 256u; e = e + 128u) {{
            let n = e >> 3u;
            let c = e & 7u;
            let pos = n0 + n;
            var v = vec4<f32>(0.0);
            if (pos < N) {{ v = xv[pos * c4r + b * 8u + c]; }}
            Xs[n * 9u + c] = v;
        }}
        workgroupBarrier();
        for (var c: u32 = 0u; c < 4u; c = c + 1u) {{
            let W = mat4x4<f32>(Ws[rg * 9u + c], Ws[(rg + 16u) * 9u + c], Ws[(rg + 32u) * 9u + c], Ws[(rg + 48u) * 9u + c]);
            l0 = l0 + Xs[pg * 9u + c] * W;
            l1 = l1 + Xs[(pg + 8u) * 9u + c] * W;
            l2 = l2 + Xs[(pg + 16u) * 9u + c] * W;
            l3 = l3 + Xs[(pg + 24u) * 9u + c] * W;
        }}
        for (var c: u32 = 4u; c < 8u; c = c + 1u) {{
            let W = mat4x4<f32>(Ws[rg * 9u + c], Ws[(rg + 16u) * 9u + c], Ws[(rg + 32u) * 9u + c], Ws[(rg + 48u) * 9u + c]);
            h0 = h0 + Xs[pg * 9u + c] * W;
            h1 = h1 + Xs[(pg + 8u) * 9u + c] * W;
            h2 = h2 + Xs[(pg + 16u) * 9u + c] * W;
            h3 = h3 + Xs[(pg + 24u) * 9u + c] * W;
        }}
        workgroupBarrier();
    }}
    let acc = array<vec4<f32>, 4>(l0 + h0, l1 + h1, l2 + h2, l3 + h3);
    for (var j: u32 = 0u; j < 4u; j = j + 1u) {{
        let n = n0 + pg + 8u * j;
        if (n < N) {{
            for (var i: u32 = 0u; i < 4u; i = i + 1u) {{
                let r = r0 + rg + 16u * i;
                if (r < rows) {{
                    var v = acc[j][i];
                    if (p.z == 1u) {{ v = v + bias[r]; }}
                    y[n * rows + r] = v;
                }}
            }}
        }}
    }}
}}
"#
    ))
}

/// Batched RMSNorm (`N` workgroups of 256 threads; works for `N = 1` decode and `N > 1` prefill).
pub const RMSNORM_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: vec4<f32>; // d_model, eps, normAddOne, 0
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n = u32(p.x);
    let row = wg.x * n;
    var ss: f32 = 0.0;
    for (var i: u32 = li; i < n; i = i + 256u) {
        let v = x[row + i];
        ss = ss + v * v;
    }
    part[li] = ss;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (li < s) { part[li] = part[li] + part[li + s]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(part[0] / f32(n) + p.y);
    for (var i: u32 = li; i < n; i = i + 256u) {
        y[row + i] = x[row + i] * inv * (g[i] + p.z);
    }
}
"#;

/// Per-head QK-norm (Gemma-3 / Qwen3): 1 workgroup of 64 threads per `(position, head)`.
pub const RMSNORM_HEADS_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<uniform> p: vec4<f32>; // head_dim, eps, total_heads, normAddOne
var<workgroup> part: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wid.x;
    let hd = u32(p.x);
    if (h >= u32(p.z)) { return; }
    let base = h * hd;
    var ss: f32 = 0.0;
    for (var i: u32 = li; i < hd; i = i + 64u) {
        let v = x[base + i];
        ss = ss + v * v;
    }
    part[li] = ss;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (li < s) { part[li] = part[li] + part[li + s]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(part[0] / f32(hd) + p.y);
    for (var i: u32 = li; i < hd; i = i + 64u) {
        x[base + i] = x[base + i] * inv * (g[i] + p.w);
    }
}
"#;

/// Unified RoPE (works for `N = 1` decode and `N > 1` batched prefill), with NEOX/NORM pairing
/// and per-frequency scale buffer `ff` (supporting Gemma-3 global `rope.scaling = 8`!).
pub const ROPE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> v: array<f32>;
@group(0) @binding(1) var<uniform> p: vec4<u32>;   // nHeads, headDim, ropeDim, pos0
@group(0) @binding(2) var<uniform> pf: vec4<f32>;  // base, N, ropeNorm (0=NEOX, 1=NORM), rotScale
@group(0) @binding(3) var<storage, read> ff: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let nH = p.x;
    let hd = p.y;
    let rd = p.z;
    let pos0 = p.w;
    let hf = rd / 2u;
    let perPos = nH * hf;
    let N = u32(pf.y);
    if (g.x >= perPos * N || pf.z > 1.5) { return; }
    let n = g.x / perPos;
    let idx = g.x % perPos;
    let h = idx / hf;
    let j = idx % hf;
    let base = n * nH * hd + h * hd;
    let freq = (1.0 / pow(pf.x, (2.0 * f32(j)) / f32(rd))) / ff[j];
    let th = f32(pos0 + n) * freq;
    let c = cos(th);
    let s = sin(th);
    var i0 = base + j;
    var i1 = base + j + hf;
    if (pf.z > 0.5) { i0 = base + 2u * j; i1 = base + 2u * j + 1u; }
    let x0 = v[i0];
    let x1 = v[i1];
    v[i0] = (x0 * c - x1 * s) * pf.w;
    v[i1] = (x0 * s + x1 * c) * pf.w;
}
"#;

/// Pack F32 K/V activations straight into the pre-allocated F16 KV cache (half memory vs F32!).
pub const PACK_F16_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> p: vec4<u32>; // num_pairs, dst_word_offset, 0, 0
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.x) { return; }
    dst[p.y + g.x] = pack2x16float(vec2<f32>(src[g.x * 2u], src[g.x * 2u + 1u]));
}
"#;

/// Unified online-softmax causal GQA attention over F16 KV cache (supports `N = 1` decode,
/// `N > 1` batched prefill, Gemma-3 sliding window `p2.y`, and softcap `pf.y`).
/// Dispatch: `n_head * N` workgroups of 64 threads.
pub const ATTN_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> q: array<f32>;       // [N, nH*hd]
@group(0) @binding(1) var<storage, read> kc: array<u32>;      // packed f16 [maxSeq, nKV*hd/2]
@group(0) @binding(2) var<storage, read> vc: array<u32>;      // packed f16 [maxSeq, nKV*hd/2]
@group(0) @binding(3) var<storage, read_write> out: array<f32>; // [N, nH*hd]
@group(0) @binding(4) var<uniform> p: vec4<u32>;  // nH, hd, nKV, pos0
@group(0) @binding(5) var<uniform> p2: vec4<u32>; // N, window (0=all), qRowOffset, 0
@group(0) @binding(6) var<uniform> pf: vec4<f32>; // scale, softcap, 0, 0

fn kAt(i: u32) -> f32 {
    let pair = unpack2x16float(kc[i >> 1u]);
    if ((i & 1u) == 0u) { return pair.x; }
    return pair.y;
}
fn vAt(i: u32) -> f32 {
    let pair = unpack2x16float(vc[i >> 1u]);
    if ((i & 1u) == 0u) { return pair.x; }
    return pair.y;
}

var<workgroup> qs: array<f32, 256>;
var<workgroup> sc: array<f32, 64>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let nH = p.x;
    let hd = p.y;
    let nKV = p.z;
    let pos0 = p.w;
    let N = p2.x;
    let h = wg.x % nH;
    let n = wg.x / nH;
    if (n >= N) { return; }
    let group = nH / nKV;
    let kvh = h / group;
    let kvDim = nKV * hd;
    let hdc = min(hd, 256u);
    let scale = pf.x;
    let qPos = pos0 + p2.z + n;
    let T = qPos + 1u;
    var tS: u32 = 0u;
    if (p2.y > 0u && T > p2.y) { tS = T - p2.y; }
    let qo = (p2.z + n) * nH * hd + h * hd;
    let outo = n * nH * hd + h * hd;
    for (var d: u32 = li; d < hdc; d = d + 64u) { qs[d] = q[qo + d]; }
    workgroupBarrier();
    var acc: array<f32, 4>;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) { acc[k] = 0.0; }
    var m: f32 = -1e30;
    var l: f32 = 0.0;
    for (var t0: u32 = tS; t0 < T; t0 = t0 + 64u) {
        let t = t0 + li;
        var s: f32 = -1e30;
        if (t < T) {
            var dp: f32 = 0.0;
            for (var d: u32 = 0u; d < hdc; d = d + 1u) {
                dp = dp + qs[d] * kAt(t * kvDim + kvh * hd + d);
            }
            s = dp * scale;
            if (pf.y > 0.0) { s = pf.y * tanh(s / pf.y); }
        }
        red[li] = s;
        workgroupBarrier();
        for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
            if (li < st) { red[li] = max(red[li], red[li + st]); }
            workgroupBarrier();
        }
        let mn = max(m, red[0]);
        let corr = exp(m - mn);
        workgroupBarrier();
        var w: f32 = 0.0;
        if (t < T) { w = exp(s - mn); }
        sc[li] = w;
        red[li] = w;
        workgroupBarrier();
        for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
            if (li < st) { red[li] = red[li] + red[li + st]; }
            workgroupBarrier();
        }
        let tsum = red[0];
        let nT = min(64u, T - t0);
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let d = li + k * 64u;
            if (d < hdc) {
                var a = acc[k] * corr;
                for (var j: u32 = 0u; j < nT; j = j + 1u) {
                    a = a + sc[j] * vAt((t0 + j) * kvDim + kvh * hd + d);
                }
                acc[k] = a;
            }
        }
        l = l * corr + tsum;
        m = mn;
        workgroupBarrier();
    }
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let d = li + k * 64u;
        if (d < hdc) { out[outo + d] = acc[k] / l; }
    }
}
"#;

/// SwiGLU (`gate[i] = silu(gate[i]) * up[i]`) in-place for Qwen / Llama.
pub const SILUMUL_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<uniform> p: vec4<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.x) { return; }
    let x = gate[g.x];
    gate[g.x] = (x / (1.0 + exp(-x))) * up[g.x];
}
"#;

/// GeGLU (`gate[i] = gelu_pytorch_tanh(gate[i]) * up[i]`) in-place for Gemma, with PWL's overflow-safe clamp before `tanh`!
pub const GELUMUL_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<uniform> p: vec4<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.x) { return; }
    let x = gate[g.x];
    let c: f32 = 0.7978845608028654;
    let t = clamp(c * (x + 0.044715 * x * x * x), -15.0, 15.0);
    gate[g.x] = 0.5 * x * (1.0 + tanh(t)) * up[g.x];
}
"#;

/// Residual add: `y[yOff + i] += x[i]`.
pub const ADD_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: vec4<u32>; // len, yOff, 0, 0
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.x) { return; }
    y[p.y + g.x] = y[p.y + g.x] + x[g.x];
}
"#;

/// Copy a slice `dst[i] = src[srcOff + i]` (used for P23 `LAST_ONLY` row extraction).
pub const COPY_SLICE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> p: vec4<u32>; // len, srcOff, 0, 0
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.x) { return; }
    dst[g.x] = src[p.y + g.x];
}
"#;

/// Pass 1 of PWL's 2-pass GPU argmax (reads back 4 bytes instead of 1 MB of logits!).
pub const ARGMAX_PASS_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> outV: array<f32>;
@group(0) @binding(2) var<storage, read_write> outI: array<u32>;
@group(0) @binding(3) var<uniform> p: vec4<u32>; // vocab_size, 0, 0, 0
var<workgroup> sv: array<f32, 256>;
var<workgroup> si: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let n = p.x;
    let t = li.x;
    let base = wg.x * 256u * 64u;
    var bv: f32 = -3.4e38;
    var bi: u32 = 0u;
    for (var k: u32 = 0u; k < 64u; k = k + 1u) {
        let i = base + t + k * 256u;
        if (i < n) {
            let v = src[i];
            if (v > bv) { bv = v; bi = i; }
        }
    }
    sv[t] = bv;
    si[t] = bi;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (t < s) {
            if (sv[t + s] > sv[t]) { sv[t] = sv[t + s]; si[t] = si[t + s]; }
        }
        workgroupBarrier();
    }
    if (t == 0u) { outV[wg.x] = sv[0]; outI[wg.x] = si[0]; }
}
"#;

/// Pass 2 of PWL's 2-pass GPU argmax: folds partial workgroup winners into a single `u32`.
pub const ARGMAX_FOLD_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> inV: array<f32>;
@group(0) @binding(1) var<storage, read> inI: array<u32>;
@group(0) @binding(2) var<storage, read_write> outI: array<u32>;
@group(0) @binding(3) var<uniform> p: vec4<u32>; // n_partials, 0, 0, 0
var<workgroup> sv: array<f32, 256>;
var<workgroup> si: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) li: vec3<u32>) {
    let n = p.x;
    let t = li.x;
    var bv: f32 = -3.4e38;
    var bi: u32 = 0u;
    for (var i: u32 = t; i < n; i = i + 256u) {
        if (inV[i] > bv) { bv = inV[i]; bi = inI[i]; }
    }
    sv[t] = bv;
    si[t] = bi;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (t < s) {
            if (sv[t + s] > sv[t]) { sv[t] = sv[t + s]; si[t] = si[t + s]; }
        }
        workgroupBarrier();
    }
    if (t == 0u) { outI[0] = si[0]; }
}
"#;
