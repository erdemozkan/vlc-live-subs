//! Native cross-platform `wgpu` quantized GGUF LLM engine implementing all 4 PWL optimization
//! pillars directly in Rust (Metal on macOS, Vulkan on Linux, DX12/Vulkan on Windows):
//!
//! 1. **CPU-side quantized `token_embd` row lookup** (`<0.01 ms/token`) — NEVER dequantizes the
//!    262k-row vocabulary table into F32 on the GPU (saves ~1.2–2.7 GiB wired Metal RAM vs Candle).
//! 2. **Pre-allocated F16 KV cache + P23 system-prompt KV prefix reuse + P23 `LAST_ONLY` final-layer
//!    prefill** — eliminates per-token KV reallocation churn and skips re-prefilling the shared
//!    subtitle instruction prompt on every cue.
//! 3. **Exact GGUF-header memory fit check + 16 MiB paced sliced uploads (P10)** — computes exact
//!    GPU weights + F16 KV + scratch footprint before touching the GPU and keeps transfer staging
//!    bounded at <= 16 MiB during model load.
//! 4. **Native `wgpu` WGSL kernels + Single ComputePass + Pre-Bound Dynamic-Offset BindGroups** —
//!    executes PWL's verified quantized matvec kernels (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`,
//!    `Q4_K`, `Q5_K`, `Q6_K`, `F16`) with hardware subgroup-shuffle decode, 64x32 register-tiled
//!    batched prefill, 1 single `ComputePass` & 0 `create_bind_group` calls per token, and 4-byte
//!    GPU argmax readback.

use std::collections::HashMap;
use std::fs::File;
use std::num::NonZeroU64;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use wgpu::util::DeviceExt;

use crate::gguf::{GgmlType, GgufFile, dequant_row_f32, read_tensor_bytes, read_tensor_f32};
use crate::wgsl_kernels::{
    ADD_WGSL, ARGMAX_FOLD_WGSL, ARGMAX_PASS_WGSL, ATTN_WGSL, COPY_SLICE_WGSL, GELUMUL_WGSL,
    PACK_F16_WGSL, RMSNORM_HEADS_WGSL, RMSNORM_WGSL, ROPE_WGSL, SILUMUL_WGSL, decode_matvec_wgsl,
    prefill_matvec_wgsl,
};

/// Maximum subtitle prompt + output sequence length in tokens (compact F16 KV cache: ~9–15 MiB!).
pub const MAX_SEQ_LEN: usize = 384;
/// Maximum prompt tokens batched per prefill pass (matches PWL's 64x32 register-tiled kernel).
const MAX_PREFILL_CHUNK: usize = 32;
/// PWL P10: upload GPU buffers in 16 MiB paced slices so driver staging never spikes to model size.
const UPLOAD_SLICE_BYTES: usize = 16 * 1024 * 1024;
/// Pre-allocated uniform ring slots per forward pass (256-byte aligned; 4096 slots = 1 MiB,
/// comfortably enough for 60+ layers + chunked LM head + argmax in a single GPU submit).
const UNIFORM_SLOTS: usize = 4096;
const UNIFORM_STRIDE: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptStyle {
    Gemma3,
    Qwen2,
    Qwen3,
    Llama,
}

struct WeightSpec {
    kind: GgmlType,
    rows: u32,
    cols: u32,
    has_bias: bool,
    bg: wgpu::BindGroup,
}

struct HeadChunkSpec {
    kind: GgmlType,
    rows: u32,
    row_offset: u32,
    bg: wgpu::BindGroup,
}

struct LayerRuntime {
    attn_norm_bg: wgpu::BindGroup,
    wq: WeightSpec,
    wk: WeightSpec,
    wv: WeightSpec,
    wo: WeightSpec,
    q_norm_bg: Option<wgpu::BindGroup>,
    k_norm_bg: Option<wgpu::BindGroup>,
    rope_q_bg: wgpu::BindGroup,
    rope_k_bg: wgpu::BindGroup,
    pack_k_bg: wgpu::BindGroup,
    pack_v_bg: wgpu::BindGroup,
    attn_bg: wgpu::BindGroup,
    post_attn_norm_bg: Option<wgpu::BindGroup>,
    ffn_norm_x_bg: wgpu::BindGroup,
    ffn_norm_last_bg: wgpu::BindGroup,
    w_gate: WeightSpec,
    w_up: WeightSpec,
    w_down: WeightSpec,
    post_ffn_norm_bg: Option<wgpu::BindGroup>,
    rope_base: f32,
    window: u32,
}

struct GlobalBindGroups {
    copy_x_to_last: wgpu::BindGroup,
    add_norm_to_x: wgpu::BindGroup,
    add_proj_to_x: wgpu::BindGroup,
    add_norm_to_last: wgpu::BindGroup,
    add_proj_to_last: wgpu::BindGroup,
    act_mul: wgpu::BindGroup,
    final_norm_x: wgpu::BindGroup,
    final_norm_last: wgpu::BindGroup,
    argmax_pass: wgpu::BindGroup,
    argmax_fold: wgpu::BindGroup,
}

struct UniformRing {
    /// Pre-allocated uniform ring buffer `[UNIFORM_SLOTS * 256]` bytes (dynamic offset bound).
    buf: wgpu::Buffer,
    host: Vec<u8>,
    cursor: usize,
}

impl UniformRing {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("uniform_ring"),
                size: (UNIFORM_SLOTS * UNIFORM_STRIDE) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            host: vec![0u8; UNIFORM_SLOTS * UNIFORM_STRIDE],
            cursor: 0,
        }
    }

    fn reset(&mut self) {
        self.cursor = 0;
    }

    fn push_u32x4(&mut self, vals: [u32; 4]) -> u32 {
        let off = self.cursor * UNIFORM_STRIDE;
        assert!(
            self.cursor < UNIFORM_SLOTS,
            "uniform ring exhausted ({UNIFORM_SLOTS} slots)"
        );
        self.host[off..off + 16].copy_from_slice(bytemuck::cast_slice(&vals));
        self.cursor += 1;
        off as u32
    }

    fn push_f32x4(&mut self, vals: [f32; 4]) -> u32 {
        let off = self.cursor * UNIFORM_STRIDE;
        assert!(
            self.cursor < UNIFORM_SLOTS,
            "uniform ring exhausted ({UNIFORM_SLOTS} slots)"
        );
        self.host[off..off + 16].copy_from_slice(bytemuck::cast_slice(&vals));
        self.cursor += 1;
        off as u32
    }

    fn flush(&self, queue: &wgpu::Queue) {
        let used = self.cursor * UNIFORM_STRIDE;
        if used > 0 {
            queue.write_buffer(&self.buf, 0, &self.host[..used]);
        }
    }

    fn dynamic_binding(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.buf,
            offset: 0,
            size: NonZeroU64::new(16),
        })
    }
}

struct Layouts {
    matvec: wgpu::BindGroupLayout,
    rmsnorm: wgpu::BindGroupLayout,
    rmsnorm_heads: wgpu::BindGroupLayout,
    rope: wgpu::BindGroupLayout,
    unary_rw: wgpu::BindGroupLayout, // pack_f16, add, copy_slice
    act_mul: wgpu::BindGroupLayout,
    attn: wgpu::BindGroupLayout,
    argmax_pass: wgpu::BindGroupLayout,
    argmax_fold: wgpu::BindGroupLayout,
}

struct Pipelines {
    decode_matvec: HashMap<GgmlType, wgpu::ComputePipeline>,
    prefill_matvec: HashMap<GgmlType, wgpu::ComputePipeline>,
    rmsnorm: wgpu::ComputePipeline,
    rmsnorm_heads: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    pack_f16: wgpu::ComputePipeline,
    attn: wgpu::ComputePipeline,
    act_mul: wgpu::ComputePipeline,
    add: wgpu::ComputePipeline,
    copy_slice: wgpu::ComputePipeline,
    argmax_pass: wgpu::ComputePipeline,
    argmax_fold: wgpu::ComputePipeline,
    use_subgroups: bool,
}

pub struct WgpuLlmEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: Pipelines,
    layers: Vec<LayerRuntime>,
    head_chunks: Vec<HeadChunkSpec>,
    globals: GlobalBindGroups,
    /// Input activation buffer (`[MAX_PREFILL_CHUNK, d_model]` f32) written from CPU embeddings.
    x_buf: wgpu::Buffer,
    /// Argmax output `[1]` u32 + 4-byte MAP_READ staging buffer.
    am_out: wgpu::Buffer,
    am_readback: wgpu::Buffer,
    uniforms: UniformRing,
    /// Quantized `token_embd.weight` kept in host RAM for <0.01 ms CPU single-row lookups.
    embed_bytes: Vec<u8>,
    embed_kind: GgmlType,
    embed_scale: f32,
    /// Model dimensions & hyperparameters
    d_model: usize,
    kv_dim: usize,
    d_ff: usize,
    n_head: u32,
    n_kv_head: u32,
    head_dim: u32,
    rope_dim: u32,
    vocab_size: u32,
    rms_eps: f32,
    norm_add_one: f32,
    attn_scale: f32,
    attn_softcap: f32,
    rope_norm: f32,
    prompt_style: PromptStyle,
    /// P23 KV-cache prefix reuse: token IDs currently cached in `[0..kv_seq.len())`.
    kv_seq: Vec<u32>,
    /// Reusable host buffer for CPU-dequantized input embeddings.
    embed_row_tmp: Vec<f32>,
    pub adapter_name: String,
    pub gpu_weights_mb: u64,
    pub kv_cache_mb: u64,
}

/// The graphics card for the LLM. Windows (WARP) and Linux (llvmpipe) also offer a "graphics
/// card" emulated on the processor; it is far too slow for live subtitles, so it counts as none.
pub fn find_gpu() -> Result<wgpu::Adapter> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .context("this computer has no graphics card the AI engine can use")?;
    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        bail!("this computer has no graphics card the AI engine can use (only \"{}\")", info.name);
    }
    Ok(adapter)
}

impl WgpuLlmEngine {
    /// Load a quantized GGUF model onto the native `wgpu` GPU (Metal / Vulkan / DX12)
    /// using PWL's exact fit calculation, 16 MiB paced uploads, CPU-side embeddings,
    /// and pre-bound dynamic-offset bind groups (zero per-token allocations).
    pub fn load(
        gguf_path: &Path,
        label: &str,
        allow_high_memory: bool,
        memory_check: impl FnOnce(&str, u64, bool) -> Result<()>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let gguf = GgufFile::read(gguf_path)?;
        let fit = gguf.estimate_fit(MAX_SEQ_LEN as u64)?;
        let total_gpu_mb = fit.total_gpu_bytes / (1024 * 1024);

        tracing::info!(
            model = label,
            arch = gguf.arch(),
            gpu_weights_mb = fit.gpu_weights_bytes / (1024 * 1024),
            cpu_embed_mb = fit.cpu_embed_bytes / (1024 * 1024),
            kv_f16_mb = fit.kv_bytes / (1024 * 1024),
            total_gpu_mb,
            "PWL exact GGUF memory fit computed before GPU allocation"
        );

        // Enforce RAM safety guard BEFORE touching the GPU!
        memory_check(label, total_gpu_mb, allow_high_memory)?;

        let arch = gguf.arch().to_ascii_lowercase();
        let prompt_style = match arch.as_str() {
            "gemma3" | "gemma2" | "gemma" => PromptStyle::Gemma3,
            "qwen2" => PromptStyle::Qwen2,
            "qwen3" => PromptStyle::Qwen3,
            "llama" | "mistral" => PromptStyle::Llama,
            other => bail!(
                "unsupported GGUF architecture `{other}` (supported: gemma3, qwen2, qwen3, llama)"
            ),
        };

        let n_layer = gguf
            .arch_u64("block_count")
            .context("missing block_count")? as usize;
        let d_model = gguf
            .arch_u64("embedding_length")
            .context("missing embedding_length")? as usize;
        let d_ff = gguf
            .arch_u64("feed_forward_length")
            .context("missing feed_forward_length")? as usize;
        let n_head = gguf
            .arch_u64("attention.head_count")
            .context("missing attention.head_count")? as u32;
        let n_kv_head = gguf
            .arch_u64("attention.head_count_kv")
            .unwrap_or(n_head as u64) as u32;
        let head_dim = gguf
            .arch_u64("attention.key_length")
            .or_else(|| {
                gguf.tensors
                    .get("blk.0.attn_q.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|q_rows| q_rows / n_head as u64)
            })
            .unwrap_or((d_model as u64) / n_head as u64) as u32;
        if head_dim > 256 {
            bail!("head_dim={head_dim} exceeds attention kernel max 256");
        }
        let q_dim = (n_head * head_dim) as usize;
        let kv_dim = (n_kv_head * head_dim) as usize;
        let rope_dim = gguf
            .arch_u64("rope.dimension_count")
            .unwrap_or(head_dim as u64) as u32;
        let rope_base = gguf.arch_f64("rope.freq_base").unwrap_or(10000.0) as f32;
        let rope_local_base = gguf
            .arch_f64("rope.local_freq_base")
            .unwrap_or(10000.0) as f32;
        let rms_eps = gguf
            .arch_f64("attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6) as f32;

        let embd_info = gguf.tensor("token_embd.weight")?;
        let vocab_size = embd_info
            .dims
            .get(1)
            .copied()
            .context("token_embd.weight missing vocab dim")? as u32;

        let is_gemma = matches!(prompt_style, PromptStyle::Gemma3);
        let embed_scale = if is_gemma {
            (d_model as f32).sqrt()
        } else {
            1.0
        };
        let rope_norm = if matches!(prompt_style, PromptStyle::Llama) {
            1.0
        } else {
            0.0
        };
        let swa_pattern: usize = if arch == "gemma3" { 6 } else { 0 };
        let sliding_window = if arch == "gemma3" {
            gguf.arch_u64("attention.sliding_window").unwrap_or(512) as u32
        } else {
            0
        };
        let query_pre_attn_scalar = gguf
            .arch_f64("attention.query_pre_attn_scalar")
            .unwrap_or(head_dim as f64);
        let attn_scale = (1.0 / query_pre_attn_scalar.sqrt()) as f32;
        let attn_softcap = gguf
            .arch_f64("attn_logit_softcapping")
            .or_else(|| gguf.arch_f64("attention.logit_softcapping"))
            .unwrap_or(0.0) as f32;
        let rope_scale_type = gguf.arch_str("rope.scaling.type").unwrap_or("");
        let rope_scale_factor = if rope_scale_type == "yarn" {
            1.0
        } else {
            gguf.arch_f64("rope.scaling.factor").unwrap_or(1.0) as f32
        };

        // Initialize native wgpu device (Metal on macOS, Vulkan/DX12 on Linux/Windows).
        let adapter = find_gpu()?;

        let adapter_info = adapter.get_info();
        let adapter_limits = adapter.limits();
        let adapter_features = adapter.features();
        let use_subgroups = adapter_features.contains(wgpu::Features::SUBGROUP);

        let mut required_features = wgpu::Features::empty();
        if use_subgroups {
            required_features |= wgpu::Features::SUBGROUP;
        }
        let mut required_limits = wgpu::Limits::default();
        required_limits.max_storage_buffer_binding_size = adapter_limits
            .max_storage_buffer_binding_size
            .min(512 * 1024 * 1024);
        required_limits.max_buffer_size = adapter_limits.max_buffer_size.min(1024 * 1024 * 1024);

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("vlc-live-subs-pwl-wgpu"),
            required_features,
            required_limits,
            ..Default::default()
        }))
        .context("failed to create wgpu GPU device")?;

        let max_binding_bytes = device.limits().max_storage_buffer_binding_size as u64;

        // Collect every quant type actually present in the model so we compile only needed shaders.
        let mut used_quants = std::collections::HashSet::new();
        for (name, t) in &gguf.tensors {
            if name.starts_with("blk.") && name.ends_with(".weight") && t.dims.len() == 2 {
                if !t.kind.supports_gpu_matvec() {
                    bail!(
                        "tensor '{name}' uses unsupported quant type {}",
                        t.kind.name()
                    );
                }
                used_quants.insert(t.kind);
            }
        }
        let head_tensor_name = if gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let head_info = gguf.tensor(head_tensor_name)?.clone();
        if !head_info.kind.supports_gpu_matvec() {
            bail!(
                "LM head '{head_tensor_name}' uses unsupported quant type {}",
                head_info.kind.name()
            );
        }
        used_quants.insert(head_info.kind);

        let layouts = create_layouts(&device);
        let pipelines = build_pipelines(&device, &layouts, &used_quants, is_gemma, use_subgroups)?;

        // Pre-allocate reusable scratch buffers + uniform ring BEFORE creating layer bind groups.
        let n_argmax_wg = (vocab_size as usize).div_ceil(256 * 64).max(1);
        let x_buf = make_storage_buf(&device, (MAX_PREFILL_CHUNK * d_model * 4) as u64, "x");
        let norm_buf = make_storage_buf(&device, (MAX_PREFILL_CHUNK * d_model * 4) as u64, "norm");
        let q_buf = make_storage_buf(&device, (MAX_PREFILL_CHUNK * q_dim * 4) as u64, "q");
        let k_buf = make_storage_buf(&device, (MAX_PREFILL_CHUNK * kv_dim * 4) as u64, "k");
        let v_buf = make_storage_buf(&device, (MAX_PREFILL_CHUNK * kv_dim * 4) as u64, "v");
        let attn_out_buf = make_storage_buf(
            &device,
            (MAX_PREFILL_CHUNK * q_dim * 4) as u64,
            "attn_out",
        );
        let proj_buf = make_storage_buf(&device, (MAX_PREFILL_CHUNK * d_model * 4) as u64, "proj");
        let gate_buf = make_storage_buf(&device, (MAX_PREFILL_CHUNK * d_ff * 4) as u64, "gate");
        let up_buf = make_storage_buf(&device, (MAX_PREFILL_CHUNK * d_ff * 4) as u64, "up");
        let last_x_buf = make_storage_buf(&device, (d_model * 4) as u64, "last_x");
        let logits_buf = make_storage_buf(&device, (vocab_size as usize * 4) as u64, "logits");
        let am_vals_buf = make_storage_buf(&device, (n_argmax_wg * 4) as u64, "am_vals");
        let am_idxs_buf = make_storage_buf(&device, (n_argmax_wg * 4) as u64, "am_idxs");
        let am_out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("am_out"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let am_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("am_readback"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let dummy_bias = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dummy_bias"),
            contents: &[0u8; 4],
            usage: wgpu::BufferUsages::STORAGE,
        });
        let uniforms = UniformRing::new(&device);

        let mut file = File::open(gguf_path)?;

        // Auto-detect Gemma's `(1 + w)` vs llama.cpp's pre-folded `w` norm convention (PWL trick!).
        let norm_add_one = if is_gemma {
            let w0 = read_tensor_f32(&mut file, gguf.tensor("blk.0.attn_norm.weight")?)?;
            let mean: f32 = w0.iter().sum::<f32>() / (w0.len().max(1) as f32);
            if mean.abs() < 0.5 { 1.0 } else { 0.0 }
        } else {
            0.0
        };

        // Pillar #1: Keep `token_embd.weight` quantized in host RAM (NEVER F32 on GPU!).
        let embed_kind = embd_info.kind;
        let embed_bytes = read_tensor_bytes(&mut file, embd_info)?;

        // Upload LM head in chunks strictly under `max_storage_buffer_binding_size` (paced 16 MiB)
        // and pre-create their dynamic-offset BindGroups once.
        let head_chunks = upload_head_chunks(
            &device,
            &queue,
            &layouts.matvec,
            &mut file,
            &head_info,
            if head_tensor_name == "token_embd.weight" {
                Some(&embed_bytes)
            } else {
                None
            },
            max_binding_bytes,
            &norm_buf,
            &logits_buf,
            &uniforms,
            &dummy_bias,
        )?;

        let output_norm = upload_f32_tensor(
            &device,
            &queue,
            &read_tensor_f32(&mut file, gguf.tensor("output_norm.weight")?)?,
            "output_norm",
        );

        // Build per-frequency RoPE scaling buffers (supports Gemma-3 global `rope.scaling = 8`!).
        let rope_half = (rope_dim / 2) as usize;
        let rope_ff_host = if let Some(rf) = gguf.tensors.get("rope_freqs.weight") {
            read_tensor_f32(&mut file, rf)?
        } else {
            vec![1.0f32; rope_half]
        };
        let rope_ff = upload_f32_tensor(&device, &queue, &rope_ff_host, "rope_ff");
        let rope_ff_scaled = if (rope_scale_factor - 1.0).abs() > 1e-6 {
            let scaled: Vec<f32> = rope_ff_host.iter().map(|&v| v * rope_scale_factor).collect();
            upload_f32_tensor(&device, &queue, &scaled, "rope_ff_scaled")
        } else {
            upload_f32_tensor(&device, &queue, &rope_ff_host, "rope_ff_scaled")
        };

        // Load all transformer layers with 16 MiB paced uploads, pre-allocated F16 KV caches,
        // and pre-bound dynamic-offset BindGroups (0 allocations per token!).
        let kv_buf_bytes = ((MAX_SEQ_LEN * kv_dim / 2) * 4).max(16) as u64;
        let mut layers = Vec::with_capacity(n_layer);

        for l in 0..n_layer {
            let pfx = format!("blk.{l}");
            let attn_norm = upload_f32_tensor(
                &device,
                &queue,
                &read_tensor_f32(&mut file, gguf.tensor(&format!("{pfx}.attn_norm.weight"))?)?,
                "attn_norm",
            );
            let ffn_norm = upload_f32_tensor(
                &device,
                &queue,
                &read_tensor_f32(&mut file, gguf.tensor(&format!("{pfx}.ffn_norm.weight"))?)?,
                "ffn_norm",
            );
            let q_norm_bg = if let Some(t) = gguf.tensors.get(&format!("{pfx}.attn_q_norm.weight"))
            {
                let buf = upload_f32_tensor(&device, &queue, &read_tensor_f32(&mut file, t)?, "qn");
                Some(make_rmsnorm_heads_bg(
                    &device,
                    &layouts.rmsnorm_heads,
                    &q_buf,
                    &buf,
                    &uniforms,
                ))
            } else {
                None
            };
            let k_norm_bg = if let Some(t) = gguf.tensors.get(&format!("{pfx}.attn_k_norm.weight"))
            {
                let buf = upload_f32_tensor(&device, &queue, &read_tensor_f32(&mut file, t)?, "kn");
                Some(make_rmsnorm_heads_bg(
                    &device,
                    &layouts.rmsnorm_heads,
                    &k_buf,
                    &buf,
                    &uniforms,
                ))
            } else {
                None
            };
            let post_attn_norm_bg =
                if let Some(t) = gguf.tensors.get(&format!("{pfx}.post_attention_norm.weight")) {
                    let buf =
                        upload_f32_tensor(&device, &queue, &read_tensor_f32(&mut file, t)?, "pan");
                    Some(make_rmsnorm_bg(
                        &device,
                        &layouts.rmsnorm,
                        &proj_buf,
                        &buf,
                        &norm_buf,
                        &uniforms,
                    ))
                } else {
                    None
                };
            let post_ffn_norm_bg =
                if let Some(t) = gguf.tensors.get(&format!("{pfx}.post_ffw_norm.weight")) {
                    let buf =
                        upload_f32_tensor(&device, &queue, &read_tensor_f32(&mut file, t)?, "pfn");
                    Some(make_rmsnorm_bg(
                        &device,
                        &layouts.rmsnorm,
                        &proj_buf,
                        &buf,
                        &norm_buf,
                        &uniforms,
                    ))
                } else {
                    None
                };

            let wq = upload_weight_spec(
                &device,
                &queue,
                &layouts.matvec,
                &mut file,
                &gguf,
                &format!("{pfx}.attn_q.weight"),
                Some(&format!("{pfx}.attn_q.bias")),
                &norm_buf,
                &q_buf,
                &uniforms,
                &dummy_bias,
            )?;
            let wk = upload_weight_spec(
                &device,
                &queue,
                &layouts.matvec,
                &mut file,
                &gguf,
                &format!("{pfx}.attn_k.weight"),
                Some(&format!("{pfx}.attn_k.bias")),
                &norm_buf,
                &k_buf,
                &uniforms,
                &dummy_bias,
            )?;
            let wv = upload_weight_spec(
                &device,
                &queue,
                &layouts.matvec,
                &mut file,
                &gguf,
                &format!("{pfx}.attn_v.weight"),
                Some(&format!("{pfx}.attn_v.bias")),
                &norm_buf,
                &v_buf,
                &uniforms,
                &dummy_bias,
            )?;
            let wo = upload_weight_spec(
                &device,
                &queue,
                &layouts.matvec,
                &mut file,
                &gguf,
                &format!("{pfx}.attn_output.weight"),
                Some(&format!("{pfx}.attn_output.bias")),
                &attn_out_buf,
                &proj_buf,
                &uniforms,
                &dummy_bias,
            )?;
            let w_gate = upload_weight_spec(
                &device,
                &queue,
                &layouts.matvec,
                &mut file,
                &gguf,
                &format!("{pfx}.ffn_gate.weight"),
                None,
                &norm_buf,
                &gate_buf,
                &uniforms,
                &dummy_bias,
            )?;
            let w_up = upload_weight_spec(
                &device,
                &queue,
                &layouts.matvec,
                &mut file,
                &gguf,
                &format!("{pfx}.ffn_up.weight"),
                None,
                &norm_buf,
                &up_buf,
                &uniforms,
                &dummy_bias,
            )?;
            let w_down = upload_weight_spec(
                &device,
                &queue,
                &layouts.matvec,
                &mut file,
                &gguf,
                &format!("{pfx}.ffn_down.weight"),
                None,
                &gate_buf,
                &proj_buf,
                &uniforms,
                &dummy_bias,
            )?;

            let k_cache = make_storage_buf(&device, kv_buf_bytes, "k_cache_f16");
            let v_cache = make_storage_buf(&device, kv_buf_bytes, "v_cache_f16");

            let is_local = swa_pattern > 0 && (l % swa_pattern) != (swa_pattern - 1);
            let use_scaled_rope = !is_local && (rope_scale_factor - 1.0).abs() > 1e-6;
            let ff_buf = if use_scaled_rope {
                &rope_ff_scaled
            } else {
                &rope_ff
            };

            let attn_norm_bg = make_rmsnorm_bg(
                &device,
                &layouts.rmsnorm,
                &x_buf,
                &attn_norm,
                &norm_buf,
                &uniforms,
            );
            let ffn_norm_x_bg = make_rmsnorm_bg(
                &device,
                &layouts.rmsnorm,
                &x_buf,
                &ffn_norm,
                &norm_buf,
                &uniforms,
            );
            let ffn_norm_last_bg = make_rmsnorm_bg(
                &device,
                &layouts.rmsnorm,
                &last_x_buf,
                &ffn_norm,
                &norm_buf,
                &uniforms,
            );
            let rope_q_bg = make_rope_bg(&device, &layouts.rope, &q_buf, &uniforms, ff_buf);
            let rope_k_bg = make_rope_bg(&device, &layouts.rope, &k_buf, &uniforms, ff_buf);
            let pack_k_bg =
                make_unary_rw_bg(&device, &layouts.unary_rw, &k_buf, &k_cache, &uniforms);
            let pack_v_bg =
                make_unary_rw_bg(&device, &layouts.unary_rw, &v_buf, &v_cache, &uniforms);
            let attn_bg = make_attn_bg(
                &device,
                &layouts.attn,
                &q_buf,
                &k_cache,
                &v_cache,
                &attn_out_buf,
                &uniforms,
            );

            layers.push(LayerRuntime {
                attn_norm_bg,
                wq,
                wk,
                wv,
                wo,
                q_norm_bg,
                k_norm_bg,
                rope_q_bg,
                rope_k_bg,
                pack_k_bg,
                pack_v_bg,
                attn_bg,
                post_attn_norm_bg,
                ffn_norm_x_bg,
                ffn_norm_last_bg,
                w_gate,
                w_up,
                w_down,
                post_ffn_norm_bg,
                rope_base: if is_local { rope_local_base } else { rope_base },
                window: if is_local { sliding_window } else { 0 },
            });
        }

        let globals = GlobalBindGroups {
            copy_x_to_last: make_unary_rw_bg(
                &device,
                &layouts.unary_rw,
                &x_buf,
                &last_x_buf,
                &uniforms,
            ),
            add_norm_to_x: make_unary_rw_bg(
                &device,
                &layouts.unary_rw,
                &norm_buf,
                &x_buf,
                &uniforms,
            ),
            add_proj_to_x: make_unary_rw_bg(
                &device,
                &layouts.unary_rw,
                &proj_buf,
                &x_buf,
                &uniforms,
            ),
            add_norm_to_last: make_unary_rw_bg(
                &device,
                &layouts.unary_rw,
                &norm_buf,
                &last_x_buf,
                &uniforms,
            ),
            add_proj_to_last: make_unary_rw_bg(
                &device,
                &layouts.unary_rw,
                &proj_buf,
                &last_x_buf,
                &uniforms,
            ),
            act_mul: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("act_mul_bg"),
                layout: &layouts.act_mul,
                entries: &[
                    buf_entry(0, &gate_buf),
                    buf_entry(1, &up_buf),
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: uniforms.dynamic_binding(),
                    },
                ],
            }),
            final_norm_x: make_rmsnorm_bg(
                &device,
                &layouts.rmsnorm,
                &x_buf,
                &output_norm,
                &norm_buf,
                &uniforms,
            ),
            final_norm_last: make_rmsnorm_bg(
                &device,
                &layouts.rmsnorm,
                &last_x_buf,
                &output_norm,
                &norm_buf,
                &uniforms,
            ),
            argmax_pass: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("argmax_pass_bg"),
                layout: &layouts.argmax_pass,
                entries: &[
                    buf_entry(0, &logits_buf),
                    buf_entry(1, &am_vals_buf),
                    buf_entry(2, &am_idxs_buf),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: uniforms.dynamic_binding(),
                    },
                ],
            }),
            argmax_fold: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("argmax_fold_bg"),
                layout: &layouts.argmax_fold,
                entries: &[
                    buf_entry(0, &am_vals_buf),
                    buf_entry(1, &am_idxs_buf),
                    buf_entry(2, &am_out),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: uniforms.dynamic_binding(),
                    },
                ],
            }),
        };

        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        tracing::info!(
            model = label,
            adapter = %adapter_info.name,
            backend = ?adapter_info.backend,
            subgroups = use_subgroups,
            layers = n_layer,
            d_model,
            norm_add_one,
            rope_scale_factor,
            sliding_window,
            gpu_weights_mb = fit.gpu_weights_bytes / (1024 * 1024),
            kv_f16_mb = fit.kv_bytes / (1024 * 1024),
            load_ms = t0.elapsed().as_millis(),
            "loaded PWL-powered native wgpu LLM engine (1-pass, zero-alloc decode)"
        );

        Ok(Self {
            device,
            queue,
            pipelines,
            layers,
            head_chunks,
            globals,
            x_buf,
            am_out,
            am_readback,
            uniforms,
            embed_bytes,
            embed_kind,
            embed_scale,
            d_model,
            kv_dim,
            d_ff,
            n_head,
            n_kv_head,
            head_dim,
            rope_dim,
            vocab_size,
            rms_eps,
            norm_add_one,
            attn_scale,
            attn_softcap,
            rope_norm,
            prompt_style,
            kv_seq: Vec::with_capacity(MAX_SEQ_LEN),
            embed_row_tmp: Vec::with_capacity(MAX_PREFILL_CHUNK * d_model),
            adapter_name: format!("{} ({:?})", adapter_info.name, adapter_info.backend),
            gpu_weights_mb: fit.gpu_weights_bytes / (1024 * 1024),
            kv_cache_mb: fit.kv_bytes / (1024 * 1024),
        })
    }

    pub fn prompt_style(&self) -> PromptStyle {
        self.prompt_style
    }

    /// Generate greedy tokens with P23 KV-cache prefix reuse and P23 `LAST_ONLY` prefill.
    /// Returns `(generated_tokens, reused_prefix_tokens, prefill_ms, decode_ms)`.
    pub fn generate(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        stop_tokens: &[u32],
    ) -> Result<(Vec<u32>, usize, u128, u128)> {
        if prompt_tokens.is_empty() {
            bail!("empty prompt");
        }
        if prompt_tokens.len() + max_new_tokens >= MAX_SEQ_LEN {
            bail!(
                "prompt ({}) + max_new ({}) exceeds MAX_SEQ_LEN ({})",
                prompt_tokens.len(),
                max_new_tokens,
                MAX_SEQ_LEN
            );
        }

        // P23: Longest common prefix already sitting in the F16 KV cache (skips re-prefilling
        // the shared subtitle system prompt on every cue!). Keep at least 1 token to run
        // through the final pass so we get the first output logits.
        let max_reuse = self.kv_seq.len().min(prompt_tokens.len().saturating_sub(1));
        let mut reuse = 0usize;
        while reuse < max_reuse && self.kv_seq[reuse] == prompt_tokens[reuse] {
            reuse += 1;
        }
        self.kv_seq.truncate(reuse);

        // Batched prefill of only the new suffix `prompt_tokens[reuse..]` in chunks <= MAX_PREFILL_CHUNK.
        let t_prefill = Instant::now();
        let mut pos = reuse;
        let mut next_token: u32 = 0;

        while pos < prompt_tokens.len() {
            let chunk_end = (pos + MAX_PREFILL_CHUNK).min(prompt_tokens.len());
            let is_final_chunk = chunk_end == prompt_tokens.len();
            let chunk = &prompt_tokens[pos..chunk_end];
            if let Some(tok) = self.forward_chunk(chunk, pos, is_final_chunk)? {
                next_token = tok;
            }
            self.kv_seq.extend_from_slice(chunk);
            pos = chunk_end;
        }
        let prefill_ms = t_prefill.elapsed().as_millis();

        // Single-token autoregressive decode (1 ComputePass + 1 GPU submit + 4-byte readback/token!).
        let t_decode = Instant::now();
        let mut generated = Vec::with_capacity(max_new_tokens);
        for _ in 0..max_new_tokens {
            if stop_tokens.contains(&next_token) {
                break;
            }
            generated.push(next_token);
            if let Some(keep) = repetition_start(&generated) {
                // Greedy decoding fell into a loop ("o, o, o, ..."): drop the repeats and stop.
                generated.truncate(keep);
                break;
            }
            if pos + 1 >= MAX_SEQ_LEN {
                break;
            }
            let tok = self
                .forward_chunk(&[next_token], pos, true)?
                .ok_or_else(|| anyhow!("decode step did not return token"))?;
            self.kv_seq.push(next_token);
            pos += 1;
            next_token = tok;
        }
        let decode_ms = t_decode.elapsed().as_millis();

        Ok((generated, reuse, prefill_ms, decode_ms))
    }

    /// Forward `tokens` (`1 <= N <= MAX_PREFILL_CHUNK`) starting at `pos0` inside ONE single
    /// `ComputePass` with ZERO `create_bind_group` allocations!
    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        want_logits: bool,
    ) -> Result<Option<u32>> {
        let n = tokens.len();
        debug_assert!(n >= 1 && n <= MAX_PREFILL_CHUNK);

        // Pillar #1: CPU-side quantized embedding lookup (<0.01 ms/token) -> upload `[N, d_model]` f32.
        self.embed_row_tmp.clear();
        for &tok in tokens {
            let tid = (tok as usize).min(self.vocab_size as usize - 1);
            dequant_row_f32(
                self.embed_kind,
                &self.embed_bytes,
                tid,
                self.d_model,
                self.embed_scale,
                &mut self.embed_row_tmp,
            )?;
        }
        self.queue
            .write_buffer(&self.x_buf, 0, bytemuck::cast_slice(&self.embed_row_tmp));

        self.uniforms.reset();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("llm_forward"),
            });

        {
            // ONE single ComputePass for all layers + final norm + chunked LM head + GPU argmax!
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("llm_pass"),
                timestamp_writes: None,
            });

            let n_layers = self.layers.len();
            let u_norm_d = self.uniforms.push_f32x4([
                self.d_model as f32,
                self.rms_eps,
                self.norm_add_one,
                0.0,
            ]);
            let u_pack_kv = self.uniforms.push_u32x4([
                ((n * self.kv_dim) / 2) as u32,
                ((pos0 * self.kv_dim) / 2) as u32,
                0,
                0,
            ]);
            let u_rope_q = self
                .uniforms
                .push_u32x4([self.n_head, self.head_dim, self.rope_dim, pos0 as u32]);
            let u_rope_k = self
                .uniforms
                .push_u32x4([self.n_kv_head, self.head_dim, self.rope_dim, pos0 as u32]);
            let u_attn_1 = self
                .uniforms
                .push_u32x4([self.n_head, self.head_dim, self.n_kv_head, pos0 as u32]);
            let u_attn_f = self
                .uniforms
                .push_f32x4([self.attn_scale, self.attn_softcap, 0.0, 0.0]);
            let u_qn = self.uniforms.push_f32x4([
                self.head_dim as f32,
                self.rms_eps,
                (self.n_head * n as u32) as f32,
                self.norm_add_one,
            ]);
            let u_kn = self.uniforms.push_f32x4([
                self.head_dim as f32,
                self.rms_eps,
                (self.n_kv_head * n as u32) as f32,
                self.norm_add_one,
            ]);

            let kv_pairs = ((n * self.kv_dim) / 2) as u32;
            let q_rope_wg = (self.n_head * (self.rope_dim / 2) * n as u32).div_ceil(64);
            let k_rope_wg = (self.n_kv_head * (self.rope_dim / 2) * n as u32).div_ceil(64);

            for (l_idx, layer) in self.layers.iter().enumerate() {
                // P23 LAST_ONLY: on the final layer of a batched prompt pass, only position N-1
                // feeds into the LM head. After writing KV for all N positions, skip N-1 FFN rows!
                let last_only = want_logits && n > 1 && l_idx + 1 == n_layers;

                // 1. Pre-attention RMSNorm: norm = rmsnorm(x, attn_norm)
                dispatch_dyn(
                    &mut pass,
                    &self.pipelines.rmsnorm,
                    &layer.attn_norm_bg,
                    &[u_norm_d],
                    n as u32,
                );

                // 2. Q, K, V projections
                dispatch_matvec(&mut pass, &self.pipelines, &mut self.uniforms, &layer.wq, n as u32, 0);
                dispatch_matvec(&mut pass, &self.pipelines, &mut self.uniforms, &layer.wk, n as u32, 0);
                dispatch_matvec(&mut pass, &self.pipelines, &mut self.uniforms, &layer.wv, n as u32, 0);

                // 3. Optional per-head QK-norm (Gemma-3 & Qwen3)
                if let (Some(qnbg), Some(knbg)) = (&layer.q_norm_bg, &layer.k_norm_bg) {
                    dispatch_dyn(
                        &mut pass,
                        &self.pipelines.rmsnorm_heads,
                        qnbg,
                        &[u_qn],
                        self.n_head * n as u32,
                    );
                    dispatch_dyn(
                        &mut pass,
                        &self.pipelines.rmsnorm_heads,
                        knbg,
                        &[u_kn],
                        self.n_kv_head * n as u32,
                    );
                }

                // 4. RoPE on Q and K (Gemma-3 local/global base + global scaling=8)
                let uf_rope = self.uniforms.push_f32x4([
                    layer.rope_base,
                    n as f32,
                    self.rope_norm,
                    1.0,
                ]);
                dispatch_dyn(
                    &mut pass,
                    &self.pipelines.rope,
                    &layer.rope_q_bg,
                    &[u_rope_q, uf_rope],
                    q_rope_wg,
                );
                dispatch_dyn(
                    &mut pass,
                    &self.pipelines.rope,
                    &layer.rope_k_bg,
                    &[u_rope_k, uf_rope],
                    k_rope_wg,
                );

                // 5. Pack K and V into pre-allocated F16 KV cache at `pos0`
                let pack_wg = kv_pairs.div_ceil(64);
                dispatch_dyn(
                    &mut pass,
                    &self.pipelines.pack_f16,
                    &layer.pack_k_bg,
                    &[u_pack_kv],
                    pack_wg,
                );
                dispatch_dyn(
                    &mut pass,
                    &self.pipelines.pack_f16,
                    &layer.pack_v_bg,
                    &[u_pack_kv],
                    pack_wg,
                );

                // From here onward, if `last_only` is active, we only compute row `n - 1` (n_eff = 1)!
                let n_eff: usize = if last_only { 1 } else { n };
                let q_row_off: u32 = if last_only { (n - 1) as u32 } else { 0 };
                if last_only {
                    let uc = self.uniforms.push_u32x4([
                        self.d_model as u32,
                        ((n - 1) * self.d_model) as u32,
                        0,
                        0,
                    ]);
                    dispatch_dyn(
                        &mut pass,
                        &self.pipelines.copy_slice,
                        &self.globals.copy_x_to_last,
                        &[uc],
                        (self.d_model as u32).div_ceil(64),
                    );
                }

                // 6. Online-softmax GQA attention over F16 KV cache
                let u_attn_2 = self
                    .uniforms
                    .push_u32x4([n_eff as u32, layer.window, q_row_off, 0]);
                dispatch_dyn(
                    &mut pass,
                    &self.pipelines.attn,
                    &layer.attn_bg,
                    &[u_attn_1, u_attn_2, u_attn_f],
                    self.n_head * n_eff as u32,
                );

                // 7. Output projection: proj = Wo * attn_out
                dispatch_matvec(
                    &mut pass,
                    &self.pipelines,
                    &mut self.uniforms,
                    &layer.wo,
                    n_eff as u32,
                    0,
                );

                // 8. Optional Gemma-3 post_attention_norm + residual add into x (or last_x)
                let add_len = (n_eff * self.d_model) as u32;
                let u_add = self.uniforms.push_u32x4([add_len, 0, 0, 0]);
                let attn_add_bg = if let Some(ref pan_bg) = layer.post_attn_norm_bg {
                    dispatch_dyn(
                        &mut pass,
                        &self.pipelines.rmsnorm,
                        pan_bg,
                        &[u_norm_d],
                        n_eff as u32,
                    );
                    if last_only {
                        &self.globals.add_norm_to_last
                    } else {
                        &self.globals.add_norm_to_x
                    }
                } else if last_only {
                    &self.globals.add_proj_to_last
                } else {
                    &self.globals.add_proj_to_x
                };
                dispatch_dyn(
                    &mut pass,
                    &self.pipelines.add,
                    attn_add_bg,
                    &[u_add],
                    add_len.div_ceil(64),
                );

                // 9. Pre-FFN RMSNorm
                let ffn_norm_bg = if last_only {
                    &layer.ffn_norm_last_bg
                } else {
                    &layer.ffn_norm_x_bg
                };
                dispatch_dyn(
                    &mut pass,
                    &self.pipelines.rmsnorm,
                    ffn_norm_bg,
                    &[u_norm_d],
                    n_eff as u32,
                );

                // 10. FFN gate + up projections
                dispatch_matvec(
                    &mut pass,
                    &self.pipelines,
                    &mut self.uniforms,
                    &layer.w_gate,
                    n_eff as u32,
                    0,
                );
                dispatch_matvec(
                    &mut pass,
                    &self.pipelines,
                    &mut self.uniforms,
                    &layer.w_up,
                    n_eff as u32,
                    0,
                );

                // 11. In-place activation multiply: gate = act(gate) * up
                let act_len = (n_eff * self.d_ff) as u32;
                let u_act = self.uniforms.push_u32x4([act_len, 0, 0, 0]);
                dispatch_dyn(
                    &mut pass,
                    &self.pipelines.act_mul,
                    &self.globals.act_mul,
                    &[u_act],
                    act_len.div_ceil(64),
                );

                // 12. FFN down projection: proj = W_down * gate
                dispatch_matvec(
                    &mut pass,
                    &self.pipelines,
                    &mut self.uniforms,
                    &layer.w_down,
                    n_eff as u32,
                    0,
                );

                // 13. Optional Gemma-3 post_ffw_norm + residual add into x (or last_x)
                let ffn_add_bg = if let Some(ref pfn_bg) = layer.post_ffn_norm_bg {
                    dispatch_dyn(
                        &mut pass,
                        &self.pipelines.rmsnorm,
                        pfn_bg,
                        &[u_norm_d],
                        n_eff as u32,
                    );
                    if last_only {
                        &self.globals.add_norm_to_last
                    } else {
                        &self.globals.add_norm_to_x
                    }
                } else if last_only {
                    &self.globals.add_proj_to_last
                } else {
                    &self.globals.add_proj_to_x
                };
                dispatch_dyn(
                    &mut pass,
                    &self.pipelines.add,
                    ffn_add_bg,
                    &[u_add],
                    add_len.div_ceil(64),
                );
            }

            if want_logits {
                // Final RMSNorm on the single last hidden state
                let final_norm_bg = if n > 1 {
                    &self.globals.final_norm_last
                } else {
                    &self.globals.final_norm_x
                };
                dispatch_dyn(&mut pass, &self.pipelines.rmsnorm, final_norm_bg, &[u_norm_d], 1);

                // Chunked quantized GPU LM head: logits = W_head * norm
                let rows_per_wg = if self.pipelines.use_subgroups { 4u32 } else { 32u32 };
                for chunk in &self.head_chunks {
                    let pipe = self
                        .pipelines
                        .decode_matvec
                        .get(&chunk.kind)
                        .expect("missing head matvec pipeline");
                    let u = self.uniforms.push_u32x4([
                        chunk.rows,
                        self.d_model as u32,
                        0u32,
                        chunk.row_offset,
                    ]);
                    dispatch_dyn(&mut pass, pipe, &chunk.bg, &[u], chunk.rows.div_ceil(rows_per_wg));
                }

                // 2-Pass GPU Argmax -> reduces 262k logits down to a single 4-byte token ID on GPU!
                let n_am_wg = self.vocab_size.div_ceil(256 * 64).max(1);
                let u1 = self.uniforms.push_u32x4([self.vocab_size, 0, 0, 0]);
                dispatch_dyn(
                    &mut pass,
                    &self.pipelines.argmax_pass,
                    &self.globals.argmax_pass,
                    &[u1],
                    n_am_wg,
                );
                let u2 = self.uniforms.push_u32x4([n_am_wg, 0, 0, 0]);
                dispatch_dyn(
                    &mut pass,
                    &self.pipelines.argmax_fold,
                    &self.globals.argmax_fold,
                    &[u2],
                    1,
                );
            }
        }

        if !want_logits {
            self.uniforms.flush(&self.queue);
            self.queue.submit([encoder.finish()]);
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            return Ok(None);
        }

        // Copy ONLY 4 bytes to the MAP_READ staging buffer!
        encoder.copy_buffer_to_buffer(&self.am_out, 0, &self.am_readback, 0, 4);
        self.uniforms.flush(&self.queue);
        self.queue.submit([encoder.finish()]);

        // Read back the 4-byte winning token ID.
        let slice = self.am_readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .context("argmax readback channel dropped")?
            .context("argmax map_async failed")?;
        let token = {
            let view = slice
                .get_mapped_range()
                .context("argmax get_mapped_range failed")?;
            u32::from_le_bytes([view[0], view[1], view[2], view[3]])
        };
        self.am_readback.unmap();

        Ok(Some(token))
    }
}

#[inline]
fn dispatch_dyn<'a>(
    pass: &mut wgpu::ComputePass<'a>,
    pipe: &'a wgpu::ComputePipeline,
    bg: &'a wgpu::BindGroup,
    dyn_offsets: &[u32],
    wg_x: u32,
) {
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, bg, dyn_offsets);
    pass.dispatch_workgroups(wg_x.max(1), 1, 1);
}

#[inline]
fn dispatch_matvec<'a>(
    pass: &mut wgpu::ComputePass<'a>,
    pipelines: &'a Pipelines,
    uniforms: &mut UniformRing,
    w: &'a WeightSpec,
    n: u32,
    row_offset: u32,
) {
    if n == 1 {
        let pipe = pipelines
            .decode_matvec
            .get(&w.kind)
            .expect("missing decode matvec pipeline");
        let flags = if w.has_bias { 1u32 } else { 0 };
        let u = uniforms.push_u32x4([w.rows, w.cols, flags, row_offset]);
        let rows_per_wg = if pipelines.use_subgroups { 4u32 } else { 32u32 };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &w.bg, &[u]);
        pass.dispatch_workgroups(w.rows.div_ceil(rows_per_wg).max(1), 1, 1);
    } else {
        let pipe = pipelines
            .prefill_matvec
            .get(&w.kind)
            .expect("missing prefill matvec pipeline");
        let u = uniforms.push_u32x4([w.rows, w.cols, if w.has_bias { 1 } else { 0 }, n]);
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &w.bg, &[u]);
        pass.dispatch_workgroups(w.rows.div_ceil(64).max(1), n.div_ceil(32).max(1), 1);
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn dyn_uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: NonZeroU64::new(16),
        },
        count: None,
    }
}

fn create_layouts(device: &wgpu::Device) -> Layouts {
    Layouts {
        matvec: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_matvec"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                dyn_uniform_entry(3),
                storage_entry(4, true),
            ],
        }),
        rmsnorm: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_rmsnorm"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                dyn_uniform_entry(3),
            ],
        }),
        rmsnorm_heads: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_rmsnorm_heads"),
            entries: &[
                storage_entry(0, false),
                storage_entry(1, true),
                dyn_uniform_entry(2),
            ],
        }),
        rope: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_rope"),
            entries: &[
                storage_entry(0, false),
                dyn_uniform_entry(1),
                dyn_uniform_entry(2),
                storage_entry(3, true),
            ],
        }),
        unary_rw: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_unary_rw"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, false),
                dyn_uniform_entry(2),
            ],
        }),
        act_mul: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_act_mul"),
            entries: &[
                storage_entry(0, false),
                storage_entry(1, true),
                dyn_uniform_entry(2),
            ],
        }),
        attn: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_attn"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                dyn_uniform_entry(4),
                dyn_uniform_entry(5),
                dyn_uniform_entry(6),
            ],
        }),
        argmax_pass: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_argmax_pass"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, false),
                storage_entry(2, false),
                dyn_uniform_entry(3),
            ],
        }),
        argmax_fold: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_argmax_fold"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                dyn_uniform_entry(3),
            ],
        }),
    }
}

fn buf_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn make_rmsnorm_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    x: &wgpu::Buffer,
    g: &wgpu::Buffer,
    y: &wgpu::Buffer,
    uniforms: &UniformRing,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            buf_entry(0, x),
            buf_entry(1, g),
            buf_entry(2, y),
            wgpu::BindGroupEntry {
                binding: 3,
                resource: uniforms.dynamic_binding(),
            },
        ],
    })
}

fn make_rmsnorm_heads_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    x: &wgpu::Buffer,
    g: &wgpu::Buffer,
    uniforms: &UniformRing,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            buf_entry(0, x),
            buf_entry(1, g),
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uniforms.dynamic_binding(),
            },
        ],
    })
}

fn make_rope_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    v: &wgpu::Buffer,
    uniforms: &UniformRing,
    ff: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            buf_entry(0, v),
            wgpu::BindGroupEntry {
                binding: 1,
                resource: uniforms.dynamic_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uniforms.dynamic_binding(),
            },
            buf_entry(3, ff),
        ],
    })
}

fn make_unary_rw_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    src: &wgpu::Buffer,
    dst: &wgpu::Buffer,
    uniforms: &UniformRing,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            buf_entry(0, src),
            buf_entry(1, dst),
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uniforms.dynamic_binding(),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_attn_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    q: &wgpu::Buffer,
    kc: &wgpu::Buffer,
    vc: &wgpu::Buffer,
    out: &wgpu::Buffer,
    uniforms: &UniformRing,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            buf_entry(0, q),
            buf_entry(1, kc),
            buf_entry(2, vc),
            buf_entry(3, out),
            wgpu::BindGroupEntry {
                binding: 4,
                resource: uniforms.dynamic_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: uniforms.dynamic_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: uniforms.dynamic_binding(),
            },
        ],
    })
}

fn make_storage_buf(device: &wgpu::Device, size: u64, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// PWL P10: upload GPU buffers in 16 MiB paced slices, waiting for the queue between slices so
/// the driver's transfer staging pool never grows to the full model size.
fn upload_sliced(device: &wgpu::Device, queue: &wgpu::Queue, buf: &wgpu::Buffer, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    let mut offset = 0usize;
    while offset < data.len() {
        let end = (offset + UPLOAD_SLICE_BYTES).min(data.len());
        let slice = &data[offset..end];
        let aligned_len = (slice.len() + 3) & !3;
        if aligned_len == slice.len() {
            queue.write_buffer(buf, offset as u64, slice);
        } else {
            let mut tmp = vec![0u8; aligned_len];
            tmp[..slice.len()].copy_from_slice(slice);
            queue.write_buffer(buf, offset as u64, &tmp);
        }
        if data.len() > UPLOAD_SLICE_BYTES {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        offset = end;
    }
}

fn upload_f32_tensor(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    data: &[f32],
    label: &str,
) -> wgpu::Buffer {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    let buf = make_storage_buf(device, bytes.len().max(4) as u64, label);
    upload_sliced(device, queue, &buf, bytes);
    buf
}

/// Upload a quantized weight matrix with +8 bytes slack (PWL's unaligned `kLd` safety rule!)
/// and pre-create its dynamic-offset `BindGroup` once.
#[allow(clippy::too_many_arguments)]
fn upload_weight_spec(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    matvec_layout: &wgpu::BindGroupLayout,
    file: &mut File,
    gguf: &GgufFile,
    name: &str,
    bias_name: Option<&str>,
    x_buf: &wgpu::Buffer,
    y_buf: &wgpu::Buffer,
    uniforms: &UniformRing,
    dummy_bias: &wgpu::Buffer,
) -> Result<WeightSpec> {
    let info = gguf.tensor(name)?;
    if info.dims.len() != 2 {
        bail!("expected 2D weight matrix for '{name}', got {:?}", info.dims);
    }
    let cols = info.dims[0] as u32;
    let rows = info.dims[1] as u32;
    let raw = read_tensor_bytes(file, info)?;
    // Pad by +8 bytes (rounded to 4B) so unaligned `kLd` on the final word never reads OOB.
    let alloc_size = ((raw.len() + 11) & !3) as u64;
    let buf = make_storage_buf(device, alloc_size, name);
    upload_sliced(device, queue, &buf, &raw);

    let bias_opt = if let Some(bname) = bias_name {
        if let Some(bt) = gguf.tensors.get(bname) {
            let bdata = read_tensor_f32(file, bt)?;
            Some(upload_f32_tensor(device, queue, &bdata, bname))
        } else {
            None
        }
    } else {
        None
    };

    let has_bias = bias_opt.is_some();
    let bias_ref = bias_opt.as_ref().unwrap_or(dummy_bias);
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: matvec_layout,
        entries: &[
            buf_entry(0, &buf),
            buf_entry(1, x_buf),
            buf_entry(2, y_buf),
            wgpu::BindGroupEntry {
                binding: 3,
                resource: uniforms.dynamic_binding(),
            },
            buf_entry(4, bias_ref),
        ],
    });

    Ok(WeightSpec {
        kind: info.kind,
        rows,
        cols,
        has_bias,
        bg,
    })
}

/// Upload the quantized LM head (splitting cleanly across `max_storage_buffer_binding_size` chunks)
/// and pre-bind each chunk's dynamic-offset `BindGroup` once.
#[allow(clippy::too_many_arguments)]
fn upload_head_chunks(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    matvec_layout: &wgpu::BindGroupLayout,
    file: &mut File,
    head_info: &crate::gguf::TensorInfo,
    existing_bytes: Option<&[u8]>,
    max_binding_bytes: u64,
    norm_buf: &wgpu::Buffer,
    logits_buf: &wgpu::Buffer,
    uniforms: &UniformRing,
    dummy_bias: &wgpu::Buffer,
) -> Result<Vec<HeadChunkSpec>> {
    let cols = head_info.dims[0] as usize;
    let total_rows = head_info.dims[1] as usize;
    let (blk_bytes, blk_elems) = head_info.kind.block().context("unsupported head type")?;
    let row_bytes = (cols / blk_elems as usize) * blk_bytes as usize;

    // Keep each GPU chunk comfortably below the binding limit (leaving room for +8 B slack).
    let chunk_cap = (max_binding_bytes.min(128 * 1024 * 1024) as usize).saturating_sub(64);
    let rows_per_chunk = (chunk_cap / row_bytes).max(1);

    let owned_bytes;
    let raw: &[u8] = match existing_bytes {
        Some(b) => b,
        None => {
            owned_bytes = read_tensor_bytes(file, head_info)?;
            &owned_bytes
        }
    };

    let mut chunks = Vec::new();
    let mut row_start = 0usize;
    while row_start < total_rows {
        let count = (total_rows - row_start).min(rows_per_chunk);
        let b0 = row_start * row_bytes;
        let b1 = (row_start + count) * row_bytes;
        let slice = &raw[b0..b1];
        let alloc_size = ((slice.len() + 11) & !3) as u64;
        let buf = make_storage_buf(device, alloc_size, "lm_head_chunk");
        upload_sliced(device, queue, &buf, slice);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lm_head_chunk_bg"),
            layout: matvec_layout,
            entries: &[
                buf_entry(0, &buf),
                buf_entry(1, norm_buf),
                buf_entry(2, logits_buf),
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: uniforms.dynamic_binding(),
                },
                buf_entry(4, dummy_bias),
            ],
        });
        chunks.push(HeadChunkSpec {
            kind: head_info.kind,
            rows: count as u32,
            row_offset: row_start as u32,
            bg,
        });
        row_start += count;
    }

    Ok(chunks)
}

fn compile_pipeline(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    wgsl: &str,
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn build_pipelines(
    device: &wgpu::Device,
    layouts: &Layouts,
    used_quants: &std::collections::HashSet<GgmlType>,
    is_gemma: bool,
    use_subgroups: bool,
) -> Result<Pipelines> {
    let mut decode_matvec = HashMap::new();
    let mut prefill_matvec = HashMap::new();
    for &kind in used_quants {
        let dec_src = decode_matvec_wgsl(kind, use_subgroups)?;
        let pre_src = prefill_matvec_wgsl(kind)?;
        decode_matvec.insert(
            kind,
            compile_pipeline(device, &format!("decode_{}", kind.name()), &layouts.matvec, &dec_src),
        );
        prefill_matvec.insert(
            kind,
            compile_pipeline(device, &format!("prefill_{}", kind.name()), &layouts.matvec, &pre_src),
        );
    }

    Ok(Pipelines {
        decode_matvec,
        prefill_matvec,
        rmsnorm: compile_pipeline(device, "rmsnorm", &layouts.rmsnorm, RMSNORM_WGSL),
        rmsnorm_heads: compile_pipeline(
            device,
            "rmsnorm_heads",
            &layouts.rmsnorm_heads,
            RMSNORM_HEADS_WGSL,
        ),
        rope: compile_pipeline(device, "rope", &layouts.rope, ROPE_WGSL),
        pack_f16: compile_pipeline(device, "pack_f16", &layouts.unary_rw, PACK_F16_WGSL),
        attn: compile_pipeline(device, "attn", &layouts.attn, ATTN_WGSL),
        act_mul: compile_pipeline(
            device,
            if is_gemma { "gelumul" } else { "silumul" },
            &layouts.act_mul,
            if is_gemma { GELUMUL_WGSL } else { SILUMUL_WGSL },
        ),
        add: compile_pipeline(device, "add", &layouts.unary_rw, ADD_WGSL),
        copy_slice: compile_pipeline(device, "copy_slice", &layouts.unary_rw, COPY_SLICE_WGSL),
        argmax_pass: compile_pipeline(
            device,
            "argmax_pass",
            &layouts.argmax_pass,
            ARGMAX_PASS_WGSL,
        ),
        argmax_fold: compile_pipeline(
            device,
            "argmax_fold",
            &layouts.argmax_fold,
            ARGMAX_FOLD_WGSL,
        ),
        use_subgroups,
    })
}

/// If the tail of `tokens` is one short pattern (1 to 8 tokens) repeated at least 5 times in a row,
/// the length to keep: everything before the loop plus one copy of the pattern.
pub(crate) fn repetition_start(tokens: &[u32]) -> Option<usize> {
    for period in 1..=8usize {
        // Single tokens repeat legitimately ("1000000" is one token per digit), so a 1-token
        // loop needs 12 copies; longer units need 5 copies spanning at least 10 tokens.
        let repeats = if period == 1 { 12 } else { 5.max(10usize.div_ceil(period)) };
        let need = period * repeats;
        if tokens.len() < need {
            break;
        }
        let tail = &tokens[tokens.len() - need..];
        let unit = &tail[..period];
        if tail.chunks(period).all(|c| c == unit) {
            return Some(tokens.len() - need + period);
        }
    }
    None
}

#[cfg(test)]
mod repetition_tests {
    use super::repetition_start;

    #[test]
    fn loops_are_cut_and_normal_text_is_left_alone() {
        // "O , o , o , o , o , o" style loop with a 2-token unit after a normal start.
        let mut t = vec![10, 11, 12];
        for _ in 0..6 {
            t.extend([20, 21]);
        }
        // 15 tokens; the last 10 are 5 copies of [20, 21]: keep what precedes them plus one copy.
        assert_eq!(repetition_start(&t), Some(7));
        assert_eq!(repetition_start(&[1, 2, 3, 4, 5, 6, 7, 8, 9]), None);
        assert_eq!(repetition_start(&[1, 0, 0, 0, 0, 0, 0, 0]), None, "digits of a number are not a loop");
        let mut zeros = vec![1];
        zeros.extend([0; 12]);
        assert_eq!(repetition_start(&zeros), Some(2), "12 identical tokens are");
    }
}
