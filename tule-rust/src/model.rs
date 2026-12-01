//! Native GQA decoders with dense and routed SwiGLU feed-forward layers.
#[cfg(any(feature = "gpu-vulkan", test))]
mod routed_batch;
mod variants;
use crate::{
    cpu,
    gguf::{self, Catalog, Tensor},
    quant,
    weight_source::{FileWeights, WeightSource},
};
use rayon::prelude::*;
use std::{
    borrow::Cow,
    fs::File,
    io::{self, BufReader},
    path::Path,
    sync::{Mutex, OnceLock, atomic::{AtomicU64, Ordering}},
};

use variants::{Family, FeedForward, QkvTransform, RouterScratch, SwiGlu};

fn bad(s: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s.into())
}
fn size(a: usize, b: usize) -> io::Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| bad("model allocation size overflow"))
}
fn zeros(n: usize) -> io::Result<Vec<f32>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(n)
        .map_err(|_| bad("model/session allocation failed"))?;
    result.resize(n, 0.0);
    Ok(result)
}
fn resize_scratch(values: &mut Vec<f32>, needed: usize) -> io::Result<()> {
    if needed > values.len() {
        values
            .try_reserve_exact(needed - values.len())
            .map_err(|_| bad("decoder scratch allocation failed"))?;
    }
    values.resize(needed, 0.0);
    Ok(())
}
/// Grow retained-prefix storage geometrically, but never request capacity past
/// the configured context. Only newly used positions are zeroed. A maximum
/// context is a limit, not an instruction to commit the entire KV cache eagerly.
fn grow_zeroed(
    values: &mut Vec<f32>,
    needed: usize,
    limit: usize,
    initial: usize,
) -> io::Result<()> {
    if needed > limit {
        return Err(bad("session storage exceeds configured context"));
    }
    if needed > values.capacity() {
        let doubled = values.capacity().checked_mul(2).unwrap_or(limit);
        let target = doubled.max(initial).max(needed).min(limit);
        values
            .try_reserve_exact(target - values.len())
            .map_err(|_| bad("session storage allocation failed"))?;
    }
    values.resize(needed, 0.0);
    Ok(())
}
fn integer(c: &Catalog, name: &str, default: Option<usize>) -> io::Result<usize> {
    if let Some(v) = c.metadata.get(name) {
        return v
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .ok_or_else(|| bad(format!("invalid integer metadata {name}")));
    }
    default.ok_or_else(|| bad(format!("missing metadata {name}")))
}
fn float(c: &Catalog, name: &str, default: f32) -> io::Result<f32> {
    let result = match c.metadata.get(name) {
        Some(v) => {
            v.as_f64()
                .ok_or_else(|| bad(format!("invalid float metadata {name}")))? as f32
        }
        None => default,
    };
    if !result.is_finite() || result <= 0.0 {
        return Err(bad(format!("invalid positive float metadata {name}")));
    }
    Ok(result)
}
fn validate_execution_profile(c: &Catalog, layers: usize, family: Family) -> io::Result<usize> {
    let experts = integer(c, &format!("{}.expert_count", c.architecture), Some(0))?;
    variants::validate_profile(c, layers, family, experts)?;
    Ok(experts)
}
#[derive(Debug, Clone)]
pub struct Config {
    pub n_layer: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub context_length: usize,
    pub vocabulary_size: usize,
    pub rms_epsilon: f32,
    pub rope_base: f32,
}
#[derive(Clone)]
struct Matrix {
    offset: usize,
    bytes: usize,
    width: usize,
    height: usize,
    kind: u32,
}
impl Matrix {
    fn from_tensor(t: &Tensor, width: usize, height: usize, rank: usize) -> io::Result<Self> {
        let wanted = if rank == 1 {
            vec![width as u64]
        } else {
            vec![width as u64, height as u64]
        };
        if t.dimensions != wanted {
            return Err(bad(format!(
                "tensor {} has shape {:?}, expected {:?}",
                t.name, t.dimensions, wanted
            )));
        }
        let stride = quant::row_bytes(t.kind, width)?;
        let bytes = size(stride, height)?;
        if t.bytes != bytes as u64 {
            return Err(bad(format!("tensor {} byte count mismatch", t.name)));
        }
        Ok(Self {
            offset: t
                .offset
                .try_into()
                .map_err(|_| bad("tensor offset exceeds address space"))?,
            bytes,
            width,
            height,
            kind: t.kind,
        })
    }
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    fn descriptor(&self) -> crate::gpu::MatrixDescriptor {
        crate::gpu::MatrixDescriptor {
            offset: self.offset, kind: self.kind, width: self.width, height: self.height,
        }
    }

    fn raw<'a>(&self, weights: &'a [u8]) -> &'a [u8] {
        &weights[self.offset..self.offset + self.bytes]
    }
    fn multiply(&self, weights: &[u8], input: &[f32], out: &mut [f32]) -> io::Result<()> {
        quant::matvec(
            self.kind,
            self.raw(weights),
            self.width,
            self.height,
            input,
            out,
        )
    }
    fn multiply_batch(
        &self,
        weights: &[u8],
        input: &[f32],
        batch: usize,
        out: &mut [f32],
    ) -> io::Result<()> {
        quant::matmul_batch(
            self.kind,
            self.raw(weights),
            self.width,
            self.height,
            input,
            batch,
            out,
        )
    }
    fn row(&self, weights: &dyn WeightSource, row: usize, out: &mut [f32]) -> io::Result<()> {
        if row >= self.height || out.len() != self.width {
            return Err(bad("embedding row out of bounds"));
        }
        let stride = self.bytes / self.height;
        let start = self.offset + row * stride;
        quant::decode_row(self.kind, &weights.read_range(start, stride)?, out)
    }
}
struct Layer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    attention_out: Matrix,
    qkv_transform: QkvTransform,
    ffn: FeedForward,
}
// Vulkan uploads validated encoded ranges and retains the file handle. The
// CPU path fills a single contiguous copy when it first needs its matrices.
struct DenseWeights {
    file: Option<FileWeights>,
    len: usize,
    bytes: OnceLock<Vec<u8>>,
    load: Mutex<()>,
}

impl DenseWeights {
    fn from_file(file: FileWeights, len: usize) -> Self {
        Self { file: Some(file), len, bytes: OnceLock::new(), load: Mutex::new(()) }
    }

    #[cfg(test)]
    fn from_bytes(bytes: Vec<u8>) -> Self {
        Self { file: None, len: bytes.len(), bytes: OnceLock::from(bytes), load: Mutex::new(()) }
    }

    fn full(&self) -> io::Result<&[u8]> {
        if let Some(bytes) = self.bytes.get() { return Ok(bytes); }
        let _load = self.load.lock().map_err(|_| bad("dense weight load lock poisoned"))?;
        if self.bytes.get().is_none() {
            let file = self.file.as_ref().ok_or_else(|| bad("dense weights unavailable"))?;
            let bytes = file.read_range(0, self.len)?.into_owned();
            let _ = self.bytes.set(bytes);
        }
        Ok(self.bytes.get().expect("dense weights filled under load lock"))
    }
}

impl WeightSource for DenseWeights {
    fn read_range(&self, offset: usize, len: usize) -> io::Result<Cow<'_, [u8]>> {
        if let Some(bytes) = self.bytes.get() { return bytes.read_range(offset, len); }
        self.file.as_ref().ok_or_else(|| bad("dense weights unavailable"))?.read_range(offset, len)
    }

    fn read_into(&self, offset: usize, target: &mut [u8]) -> io::Result<()> {
        if let Some(bytes) = self.bytes.get() { return bytes.read_into(offset, target); }
        self.file.as_ref().ok_or_else(|| bad("dense weights unavailable"))?.read_into(offset, target)
    }
}

static MODEL_ID: AtomicU64 = AtomicU64::new(1);
pub struct Model {
    pub catalog: Catalog,
    pub config: Config,
    weights: std::sync::Arc<DenseWeights>,
    embeddings: Matrix,
    output: Matrix,
    output_norm: Vec<f32>,
    output_bias: Option<Vec<f32>>,
    family: Family,
    layers: Vec<Layer>,
    rope_inverse_frequencies: Vec<f32>,
    id: u64,
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    gpu: Option<std::sync::Arc<crate::gpu::GpuBackend>>,
}
impl Model {
    pub fn load(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let catalog = gguf::read(BufReader::new(&file))?;
        Self::from_file(file, catalog)
    }

    pub(crate) fn from_file(file: File, catalog: Catalog) -> io::Result<Self> {
        let family = Family::parse(&catalog.architecture)?;
        let key = |s: &str| format!("{}.{s}", catalog.architecture);
        let int = |name: &str, default| integer(&catalog, &key(name), default);
        let n_layer = int("block_count", None)?;
        if n_layer == 0 || n_layer > catalog.tensors.len() {
            return Err(bad("invalid layer count for tensor inventory"));
        }
        let experts = validate_execution_profile(&catalog, n_layer, family)?;
        let embedding_length = int("embedding_length", None)?;
        let dense_ffn = int("feed_forward_length", None)?;
        let head_count = int("attention.head_count", None)?;
        let head_count_kv = int("attention.head_count_kv", Some(head_count))?;
        if embedding_length == 0
            || dense_ffn == 0
            || head_count == 0
            || head_count_kv == 0
            || head_count % head_count_kv != 0
        {
            return Err(bad("invalid dimensions for grouped-query decoder"));
        }
        let implicit_dim =
            (embedding_length % head_count == 0).then_some(embedding_length / head_count);
        let head_dim = int("attention.key_length", implicit_dim)?;
        let q_width = size(head_dim, head_count)?;
        let kv_width = size(head_dim, head_count_kv)?;
        if head_dim == 0
            || head_dim % 2 != 0
            || (!family.qk_norm() && q_width != embedding_length)
            || int("attention.value_length", Some(head_dim))? != head_dim
            || int("rope.dimension_count", Some(head_dim))? != head_dim
        {
            return Err(bad(
                "decoder requires full-head rotary embeddings and equal key/value head dimensions",
            ));
        }
        if int("attention.sliding_window", Some(0))? != 0 {
            return Err(bad(
                "sliding-window attention is not implemented for this decoder",
            ));
        }
        if let Some(v) = catalog.metadata.get(&key("rope.scaling.type")) {
            if v.as_str() != Some("none") {
                return Err(bad("unsupported RoPE scaling metadata"));
            }
        }
        let uses_experts = family == Family::Qwen3Moe || (family == Family::Llama && experts > 0);
        if uses_experts != (experts > 0) {
            return Err(bad(
                "expert count is inconsistent with the decoder architecture",
            ));
        }
        let used = if uses_experts {
            int("expert_used_count", None)?
        } else {
            0
        };
        if uses_experts && (used == 0 || used > experts) {
            return Err(bad("invalid number of selected experts"));
        }
        let feed_forward_length = if family == Family::Qwen3Moe {
            int(
                "expert_feed_forward_length",
                (dense_ffn % used == 0).then_some(dense_ffn / used),
            )?
        } else {
            dense_ffn
        };
        if feed_forward_length == 0 {
            return Err(bad("empty feed-forward layer"));
        }
        let vocab_default = catalog
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|v| v.len());
        let config = Config {
            n_layer,
            embedding_length,
            feed_forward_length,
            head_count,
            head_count_kv,
            head_dim,
            context_length: int("context_length", None)?,
            vocabulary_size: int("vocab_size", vocab_default)?,
            rms_epsilon: float(&catalog, &key("attention.layer_norm_rms_epsilon"), 1e-5)?,
            rope_base: float(&catalog, &key("rope.freq_base"), 10000.0)?,
        };
        if config.context_length == 0 || config.vocabulary_size == 0 {
            return Err(bad("empty context or vocabulary"));
        }
        let end = catalog
            .tensors
            .iter()
            .map(|t| {
                t.offset
                    .checked_add(t.bytes)
                    .ok_or_else(|| bad("payload overflow"))
            })
            .collect::<io::Result<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap_or(0);
        let payload_len: usize = end
            .try_into()
            .map_err(|_| bad("payload exceeds address space"))?;
        // Enable automatic CPU retention for measured checkpoint profiles.
        let file_type = catalog.metadata.get("general.file_type").and_then(gguf::Value::as_u64);
        let cache_host_matrices = uses_experts && matches!(
            (family, file_type), (Family::Qwen3Moe, Some(15)) | (Family::Llama, Some(2))
        ); // Qwen3 MoE Q4_K_M or Llama MoE Q4_0
        let weights = DenseWeights::from_file(
            FileWeights::for_host_matrices(file, catalog.data_offset, payload_len, cache_host_matrices)?, payload_len,
        );
        let tensor = |name: &str| {
            catalog
                .tensors
                .iter()
                .find(|t| t.name == name)
                .ok_or_else(|| bad(format!("missing tensor {name}")))
        };
        let matrix = |name: &str, w, h| Matrix::from_tensor(tensor(name)?, w, h, 2);
        let vector = |name: &str, n| -> io::Result<Vec<f32>> {
            let t = Matrix::from_tensor(tensor(name)?, n, 1, 1)?;
            let mut out = zeros(n)?;
            quant::decode_row(t.kind, &weights.read_range(t.offset, t.bytes)?, &mut out)?;
            if out.iter().any(|x| !x.is_finite()) {
                return Err(bad(format!("nonfinite vector {name}")));
            }
            Ok(out)
        };
        let optional_vector = |name: &str, n| {
            catalog
                .tensors
                .iter()
                .find(|t| t.name == name)
                .map(|_| vector(name, n))
                .transpose()
        };
        let embeddings = matrix(
            "token_embd.weight",
            embedding_length,
            config.vocabulary_size,
        )?;
        let output = match catalog.tensors.iter().find(|t| t.name == "output.weight") {
            Some(t) => Matrix::from_tensor(t, embedding_length, config.vocabulary_size, 2)?,
            None => embeddings.clone(), // The local Llama 3.2 1B checkpoint ties these weights.
        };
        let output_norm = vector("output_norm.weight", embedding_length)?;
        let output_bias = if family == Family::Qwen2 {
            optional_vector("output.bias", config.vocabulary_size)?
        } else {
            None
        };
        let mut layers = Vec::new();
        for i in 0..n_layer {
            let name = |op: &str| format!("blk.{i}.{op}.weight");
            let transform = if family == Family::Llama {
                QkvTransform::default()
            } else {
                QkvTransform {
                    q_bias: optional_vector(&format!("blk.{i}.attn_q.bias"), q_width)?,
                    k_bias: optional_vector(&format!("blk.{i}.attn_k.bias"), kv_width)?,
                    v_bias: optional_vector(&format!("blk.{i}.attn_v.bias"), kv_width)?,
                    q_norm: family
                        .qk_norm()
                        .then(|| vector(&name("attn_q_norm"), head_dim))
                        .transpose()?,
                    k_norm: family
                        .qk_norm()
                        .then(|| vector(&name("attn_k_norm"), head_dim))
                        .transpose()?,
                }
            };
            let ffn = if uses_experts {
                let bank = |op, w, h| variants::expert_bank(tensor(&name(op))?, w, h, experts);
                let gates = bank("ffn_gate_exps", embedding_length, feed_forward_length)?;
                let ups = bank("ffn_up_exps", embedding_length, feed_forward_length)?;
                let downs = bank("ffn_down_exps", feed_forward_length, embedding_length)?;
                FeedForward::Routed {
                    router: matrix(&name("ffn_gate_inp"), embedding_length, experts)?,
                    experts: gates
                        .into_iter()
                        .zip(ups)
                        .zip(downs)
                        .map(|((gate, up), down)| SwiGlu { gate, up, down })
                        .collect(),
                    used,
                }
            } else {
                FeedForward::Dense(SwiGlu {
                    gate: matrix(&name("ffn_gate"), embedding_length, feed_forward_length)?,
                    up: matrix(&name("ffn_up"), embedding_length, feed_forward_length)?,
                    down: matrix(&name("ffn_down"), feed_forward_length, embedding_length)?,
                })
            };
            layers.push(Layer {
                attn_norm: vector(&name("attn_norm"), embedding_length)?,
                ffn_norm: vector(&name("ffn_norm"), embedding_length)?,
                q: matrix(&name("attn_q"), embedding_length, q_width)?,
                k: matrix(&name("attn_k"), embedding_length, kv_width)?,
                v: matrix(&name("attn_v"), embedding_length, kv_width)?,
                attention_out: matrix(&name("attn_output"), q_width, embedding_length)?,
                qkv_transform: transform,
                ffn,
            });
        }
        let factors = if catalog
            .tensors
            .iter()
            .any(|t| t.name == "rope_freqs.weight")
        {
            vector("rope_freqs.weight", head_dim / 2)?
        } else {
            vec![1.0; head_dim / 2]
        };
        if factors.iter().any(|f| *f <= 0.0) {
            return Err(bad("RoPE frequency factors must be positive"));
        }
        let theta_scale = config.rope_base.powf(-2.0 / head_dim as f32);
        let mut theta = 1.0f32;
        let rope_inverse_frequencies = factors
            .iter()
            .map(|factor| {
                let freq = theta / factor;
                theta *= theta_scale;
                freq
            })
            .collect();
        Ok(Self {
            catalog,
            config,
            weights: std::sync::Arc::new(weights),
            embeddings,
            output,
            output_norm,
            output_bias,
            family,
            layers,
            rope_inverse_frequencies,
            id: MODEL_ID.fetch_add(1, Ordering::Relaxed),
            #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
            gpu: None,
        })
    }
    /// Select native Vulkan matrix execution explicitly. Device or allocation
    /// errors propagate; an explicitly selected backend never falls back to CPU.
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    pub fn set_gpu(&mut self, backend: std::sync::Arc<crate::gpu::GpuBackend>) {
        self.gpu = Some(backend);
    }
    fn compute_matrices(&self) -> Vec<&Matrix> {
        let mut matrices = vec![&self.output];
        for layer in &self.layers {
            matrices.extend([&layer.q, &layer.k, &layer.v, &layer.attention_out]);
            match &layer.ffn {
                FeedForward::Dense(dense) => matrices.extend([&dense.gate, &dense.up, &dense.down]),
                FeedForward::Routed { router, experts, .. } => {
                    matrices.push(router);
                    for expert in experts {
                        matrices.extend([&expert.gate, &expert.up, &expert.down]);
                    }
                }
            }
        }
        matrices
    }

    pub(crate) fn matrix_cache_floor(&self) -> u64 {
        self.compute_matrices()
            .into_iter()
            .map(|matrix| matrix.bytes as u64)
            .max()
            .unwrap_or(0)
    }

    fn resident_qwen_moe(&self) -> bool {
        let c = &self.config;
        self.family == Family::Qwen3Moe
            && (c.embedding_length, c.feed_forward_length, c.head_count, c.head_count_kv, c.head_dim)
                == (2048, 768, 32, 4, 128)
            && self.layers.iter().all(|layer| matches!(&layer.ffn,
                FeedForward::Routed { router, experts, used: 8 } if router.kind == 0 && experts.len() == 128
                    && experts[0].gate.kind == 12 && experts[0].up.kind == 12
                    && matches!(experts[0].down.kind, 12 | 14)))
    }

    /// The resident graph supports validated dense and routed SwiGLU layers. Device-specific
    /// geometry and memory limits are checked during graph preparation.
    pub fn supports_fused_vulkan(&self) -> bool {
        let c = &self.config;
        matches!(c.head_dim, 64 | 128) && c.head_count_kv > 0
            && c.head_count.is_multiple_of(c.head_count_kv)
            && (1..=8).contains(&(c.head_count / c.head_count_kv))
            && (self.layers.iter().all(|l| matches!(l.ffn, FeedForward::Dense(_))) || self.resident_qwen_moe())
    }
    /// Prepare a supported resident graph if its complete weight set fits the
    /// configured budget. An ineligible graph leaves the matrix cache lazy.
    #[cfg(feature = "gpu-vulkan")]
    pub fn try_prepare_resident_vulkan(&self, mapped_budget: Option<u64>) -> io::Result<bool> {
        if let Some(vulkan) = self.vulkan().filter(|_| self.supports_fused_vulkan()) {
            let layers: Vec<_> = self
                .layers
                .iter()
                .map(|layer| {
                    let mut projections = vec![layer.q.descriptor(), layer.k.descriptor(),
                        layer.v.descriptor(), layer.attention_out.descriptor()];
                    let expert_banks = match &layer.ffn {
                        FeedForward::Dense(dense) => {
                            projections.extend([&dense.gate, &dense.up, &dense.down].map(Matrix::descriptor));
                            None
                        }
                        FeedForward::Routed { router, experts, .. } => {
                            projections.push(router.descriptor());
                            // expert_bank validates contiguous planes of equal dimensions and type.
                            Some([&experts[0].gate, &experts[0].up, &experts[0].down].map(|m| {
                                let mut bank = m.descriptor();
                                bank.height *= experts.len();
                                bank
                            }))
                        }
                    };
                    crate::gpu::DenseLayer {
                        projections,
                        expert_banks,
                        gains: [&layer.attn_norm, &layer.ffn_norm],
                        qkv_bias: [&layer.qkv_transform.q_bias, &layer.qkv_transform.k_bias,
                            &layer.qkv_transform.v_bias].map(Option::as_deref),
                        qk_norm: [&layer.qkv_transform.q_norm, &layer.qkv_transform.k_norm]
                            .map(Option::as_deref),
                    }
                })
                .collect();
            return vulkan.prepare_dense(
                self.id, &self.config, &layers, self.embeddings.descriptor(),
                self.output.descriptor(), &self.output_norm, &self.rope_inverse_frequencies,
                self.family != Family::Llama, self.weights.clone(), mapped_budget,
            );
        }
        Ok(false)
    }
    /// Prepare GPU weights before serving. Supported Vulkan shapes use one
    /// device-resident dense graph for each prompt batch or decoded token.
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    pub fn prepare_gpu(&self) -> io::Result<()> {
        let Some(gpu) = &self.gpu else { return Ok(()); };
        #[cfg(feature = "gpu-vulkan")]
        if self.try_prepare_resident_vulkan(None)? { return Ok(()); }
        gpu.preload(self.compute_matrices().into_iter().map(Matrix::descriptor), &self.weights)
    }
    #[cfg(feature = "gpu-vulkan")]
    pub fn vulkan(&self) -> Option<&crate::gpu::VulkanBackend> {
        match self.gpu.as_deref()? {
            crate::gpu::GpuBackend::Vulkan(device) => Some(device),
            #[cfg(feature = "gpu-drivers")]
            crate::gpu::GpuBackend::Driver(_) => None,
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn max_prefill_batch(&self) -> usize {
        self.vulkan().and_then(|gpu| gpu.decoder_batch_limit(self.id)).unwrap_or(128)
    }

    pub fn backend_name(&self) -> &'static str {
        #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
        if let Some(gpu) = &self.gpu {
            return gpu.info().backend;
        }
        "cpu"
    }
    fn multiply(&self, matrix: &Matrix, input: &[f32], output: &mut [f32]) -> io::Result<()> {
        self.multiply_batch(matrix, input, 1, output)
    }
    fn multiply_batch(
        &self,
        matrix: &Matrix,
        input: &[f32],
        batch: usize,
        output: &mut [f32],
    ) -> io::Result<()> {
        #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
        if let Some(gpu) = &self.gpu {
            return gpu.multiply(
                matrix.descriptor(),
                &self.weights,
                input,
                batch,
                output,
            );
        }
        // Avoid materializing the entire sparse checkpoint. CPU readers can
        // share bounded retained copies of frequently reused file ranges.
        if matches!(self.layers[0].ffn, FeedForward::Routed { .. }) {
            let mut project = |encoded: &[u8]| quant::matmul_batch(
                matrix.kind, encoded, matrix.width, matrix.height, input, batch, output);
            if let Some(file) = &self.weights.file {
                return file.with_host_matrix(matrix.offset, matrix.bytes, project);
            }
            return project(&self.weights.read_range(matrix.offset, matrix.bytes)?);
        }
        if batch == 1 {
            matrix.multiply(self.weights.full()?, input, output)
        } else {
            matrix.multiply_batch(self.weights.full()?, input, batch, output)
        }
    }
    fn project_qkv(
        &self,
        layer: &Layer,
        input: &[f32],
        batch: usize,
        q: &mut [f32],
        k: &mut [f32],
        v: &mut [f32],
    ) -> io::Result<()> {
        #[cfg(feature = "gpu-vulkan")]
        if let Some(gpu) = self.vulkan() {
            static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
            let enabled = OVERRIDE.get_or_init(|| {
                match std::env::var("TULEELK_GROUPED_QKV").as_deref() {
                    Ok("0") => Some(false),
                    Ok("1") => Some(true),
                    _ => None,
                }
            });
            let c = &self.config;
            let geometry = (c.embedding_length, c.head_count, c.head_count_kv, c.head_dim);
            let kinds = (layer.q.kind, layer.k.kind, layer.v.kind);
            let device = gpu.info();
            // Other adapters and encoding/shape combinations retain the matrix path
            // until their grouped schedules have been timed on the serving workload.
            let qualified = (device.vendor, device.device) == (0x1002, 0x1586)
                && device.driver.eq_ignore_ascii_case("radv")
                && matches!(
                    (self.family, geometry, kinds),
                    (Family::Qwen2, (896, 14, 2, 64), (6, 6, 6 | 8))
                        | (Family::Qwen3, (1024, 16, 8, 128), (12, 12, 1))
                        | (Family::Qwen3Moe, (2048, 32, 4, 128), (12, 12, 12 | 14))
                        | (Family::Llama, (2048, 32, 8, 64), (8, 8, 8))
                );
            if enabled.unwrap_or(qualified) {
                let jobs = [&layer.q, &layer.k, &layer.v].map(|m| (m.descriptor(), input));
                return gpu.multiply_groups(&jobs, &self.weights, &mut [q, k, v]);
            }
        }
        self.multiply_batch(&layer.q, input, batch, q)?;
        self.multiply_batch(&layer.k, input, batch, k)?;
        self.multiply_batch(&layer.v, input, batch, v)
    }

    pub(crate) fn identity(&self) -> u64 {
        self.id
    }
    pub fn vocabulary_size(&self) -> usize {
        self.config.vocabulary_size
    }
    pub fn context_length(&self) -> usize {
        self.config.context_length
    }
    pub fn encoded_weight_bytes(&self) -> u64 {
        self.catalog.weight_bytes
    }
    pub fn new_session(&self, max_context: usize) -> io::Result<Session> {
        if max_context == 0 || max_context > self.config.context_length {
            return Err(bad(
                "session context must be positive and no larger than model context",
            ));
        }
        let c = &self.config;
        let kv_width = size(c.head_count_kv, c.head_dim)?;
        let kv_len = size(max_context, kv_width)?;
        let scores_len = size(c.head_count, max_context)?;
        // Reject impossible byte totals without trying any huge reservation.
        size(size(kv_len, c.n_layer)?, 2 * std::mem::size_of::<f32>())?;
        size(scores_len, std::mem::size_of::<f32>())?;
        let mut kv = Vec::new();
        for _ in 0..c.n_layer {
            kv.push(Kv {
                keys: Vec::new(),
                values: Vec::new(),
            });
        }
        Ok(Session {
            model_id: self.id,
            max_context,
            position: 0,
            #[cfg(feature = "gpu-vulkan")]
            dense: self.vulkan().map(|vk| vk.new_dense_session(self.id)).transpose()?.flatten(),
            kv,
            x: zeros(c.embedding_length)?,
            norm: zeros(c.embedding_length)?,
            q: zeros(size(c.head_count, c.head_dim)?)?,
            k: zeros(kv_width)?,
            v: zeros(kv_width)?,
            attention: zeros(size(c.head_count, c.head_dim)?)?,
            projected: zeros(c.embedding_length)?,
            gate: zeros(c.feed_forward_length)?,
            up: zeros(c.feed_forward_length)?,
            scores: Vec::new(),
            logits: zeros(c.vocabulary_size)?,
            batch: BatchWorkspace::default(),
            router: RouterScratch::default(),
        })
    }
}
struct Kv {
    keys: Vec<f32>,
    values: Vec<f32>,
}
/// Scratch scales with the explicit prefill chunk, not the configured context.
/// Reusing its allocations avoids rebuilding activations for every chunk.
#[derive(Default)]
struct BatchWorkspace {
    x: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attention: Vec<f32>,
    projected: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
}
impl BatchWorkspace {
    fn resize(&mut self, c: &Config, tokens: usize) -> io::Result<()> {
        let embedding = size(tokens, c.embedding_length)?;
        let kv = size(tokens, size(c.head_count_kv, c.head_dim)?)?;
        let ffn = size(tokens, c.feed_forward_length)?;
        for values in [&mut self.x, &mut self.norm, &mut self.projected] {
            resize_scratch(values, embedding)?;
        }
        let queries = size(tokens, size(c.head_count, c.head_dim)?)?;
        for values in [&mut self.q, &mut self.attention] {
            resize_scratch(values, queries)?;
        }
        for values in [&mut self.k, &mut self.v] {
            resize_scratch(values, kv)?;
        }
        for values in [&mut self.gate, &mut self.up] {
            resize_scratch(values, ffn)?;
        }
        Ok(())
    }
}
pub struct Session {
    model_id: u64,
    max_context: usize,
    position: usize,
    #[cfg(feature = "gpu-vulkan")]
    dense: Option<crate::gpu::DenseSession>,
    kv: Vec<Kv>,
    x: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attention: Vec<f32>,
    projected: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    scores: Vec<f32>,
    logits: Vec<f32>,
    batch: BatchWorkspace,
    router: RouterScratch,
}
impl Session {
    pub fn position(&self) -> usize {
        self.position
    }
    /// Rewind to an already evaluated prefix, retaining its exact K/V values.
    /// Scratch/logits are invalidated; evaluate another token before reading
    /// last_embedding or logits. This never invents positions or truncates input.
    pub fn truncate(&mut self, position: usize) -> io::Result<()> {
        if position > self.position {
            return Err(bad("cannot rewind past evaluated session positions"));
        }
        #[cfg(feature = "gpu-vulkan")]
        if position < self.position {
            if let Some(dense) = &self.dense { dense.truncate(position); }
        }
        let len = size(position, self.k.len())?;
        for kv in &mut self.kv {
            kv.keys.truncate(len);
            kv.values.truncate(len);
        }
        self.position = position;
        self.scores.clear();
        self.norm.fill(0.0);
        self.logits.fill(0.0);
        Ok(())
    }
    /// Retained K/V vector capacity in bytes, excluding allocator overhead,
    /// scores, weights, and activations. This is not an RSS or VRAM reading.
    pub fn kv_capacity_bytes(&self) -> usize {
        #[cfg(feature = "gpu-vulkan")]
        if let Some(dense) = &self.dense { return dense.kv_bytes(); }
        self.kv
            .iter()
            .map(|kv| (kv.keys.capacity() + kv.values.capacity()) * std::mem::size_of::<f32>())
            .sum()
    }
    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn device_kv_capacity_bytes(&self) -> usize {
        self.dense.as_ref().map_or(0, crate::gpu::DenseSession::kv_bytes)
    }
    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn device_kv_row_bytes(&self) -> usize {
        self.dense.as_ref().map_or(0, |session| session.kv_row_bytes)
    }
    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn retained_resident_kv(&self, seen: &mut std::collections::HashSet<usize>) -> Option<(usize, usize)> {
        self.dense.as_ref().map(|session| session.retained_bytes(seen))
    }
    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn reclaimable_device_kv(&self) -> usize {
        self.dense.as_ref().map_or(0, |session| session.reclaimable_bytes())
    }
    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn share_qwen_prefix(&mut self, model: &Model, source: &mut Self, positions: usize) -> io::Result<bool> {
        if self.model_id != source.model_id || self.position != 0 || positions > source.position {
            return Err(bad("invalid Qwen KV fork"));
        }
        let (Some(to), Some(from)) = (&mut self.dense, &mut source.dense) else { return Ok(false); };
        let gpu = model.vulkan().ok_or_else(|| bad("shared Qwen KV requires its original Vulkan device"))?;
        if !gpu.share_qwen_prefix(from, to, source.position, positions)? { return Ok(false); }
        self.position = positions;
        Ok(true)
    }
    pub(crate) fn copy_prefix(
        &mut self, _model: &Model, source: &Self, positions: usize, capacity: usize,
    ) -> io::Result<()> {
        if self.model_id != source.model_id || self.position != 0 || positions > source.position
            || capacity < positions || capacity > self.max_context
        {
            return Err(bad("invalid Llama KV prefix copy"));
        }
        #[cfg(feature = "gpu-vulkan")]
        {
            if let (Some(gpu), Some(from), Some(to)) = (_model.vulkan(), &source.dense, &mut self.dense) {
                gpu.copy_dense_prefix(from, to, positions, capacity)?;
                self.position = positions;
                return Ok(());
            }
            if source.dense.is_some() || self.dense.is_some() {
                return Err(bad("Llama KV prefix copy requires matching backends"));
            }
        }
        let len = size(positions, self.k.len())?;
        let capacity = size(capacity, self.k.len())?;
        for (to, from) in self.kv.iter_mut().zip(&source.kv) {
            for (dst, src) in [(&mut to.keys, &from.keys), (&mut to.values, &from.values)] {
                dst.try_reserve_exact(capacity).map_err(|_| bad("Llama KV prefix allocation failed"))?;
                dst.extend_from_slice(&src[..len]);
            }
        }
        self.position = positions;
        Ok(())
    }
    /// Last-token, final RMS-normalized hidden state; not an embedding-trained model.
    pub fn last_embedding(&self) -> &[f32] {
        &self.norm
    }
    pub fn eval(&mut self, model: &Model, token: u32) -> io::Result<&[f32]> {
        self.eval_logits(model, token).map(|logits| &*logits)
    }

    pub(crate) fn eval_logits(&mut self, model: &Model, token: u32) -> io::Result<&mut [f32]> {
        #[cfg(feature = "gpu-vulkan")]
        let resident = self.run_dense(model, &[token], true)?;
        #[cfg(not(feature = "gpu-vulkan"))]
        let resident = false;
        if !resident {
            self.forward(model, token)?;
            model.multiply(&model.output, &self.norm, &mut self.logits)?;
        } else if model.output_bias.is_none() {
            // Dense readback already checked every score for finiteness.
            return Ok(&mut self.logits);
        }
        if let Some(bias) = &model.output_bias {
            for (x, b) in self.logits.iter_mut().zip(bias) {
                *x += b;
            }
        }
        if self.logits.iter().any(|x| !x.is_finite()) {
            return Err(bad("nonfinite output logits"));
        }
        Ok(&mut self.logits)
    }
    /// Prefill path: identical transformer computation, omitting only the vocabulary projection.
    pub fn eval_no_logits(&mut self, model: &Model, token: u32) -> io::Result<()> {
        self.prefill_no_logits(model, &[token])
    }

    #[cfg(feature = "gpu-vulkan")]
    fn run_dense(&mut self, model: &Model, tokens: &[u32], logits: bool) -> io::Result<bool> {
        let Some(session) = &mut self.dense else { return Ok(false); };
        if self.model_id != model.id { return Err(bad("session belongs to another model")); }
        let vulkan = model.vulkan().ok_or_else(|| bad("dense Vulkan session requires its original device"))?;
        let mut start = self.position;
        for chunk in tokens.chunks(session.batch_limit) {
            vulkan.dense_step(
                session, start, self.max_context, chunk, &mut self.norm,
                logits.then_some(self.logits.as_mut_slice()),
            )?;
            start += chunk.len();
        }
        self.position = start;
        Ok(true)
    }
    /// Evaluate a prefill chunk layer by layer, reusing each encoded matrix
    /// across all tokens with GEMM. Attention includes the retained exact K/V
    /// prefix and only earlier positions in this chunk. No vocabulary projection
    /// is computed. The final token's normalized state is `last_embedding()`.
    /// Callers choose bounded chunks and may cancel between these calls.
    pub fn prefill_no_logits(&mut self, model: &Model, tokens: &[u32]) -> io::Result<()> {
        if self.model_id != model.id {
            return Err(bad("session belongs to another model"));
        }
        let active = self
            .position
            .checked_add(tokens.len())
            .ok_or_else(|| bad("session position overflow"))?;
        if active > self.max_context {
            return Err(bad("session context capacity exceeded"));
        }
        if tokens
            .iter()
            .any(|token| *token as usize >= model.vocabulary_size())
        {
            return Err(bad("token ID exceeds vocabulary"));
        }
        if tokens.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "gpu-vulkan")]
        if self.run_dense(model, tokens, false)? { return Ok(()); }
        if tokens.len() == 1 {
            return self.forward(model, tokens[0]);
        }
        let c = &model.config;
        let start = self.position;
        let count = tokens.len();
        let e = c.embedding_length;
        let kv_width = size(c.head_count_kv, c.head_dim)?;
        self.batch.resize(c, count)?;
        let needed_kv = size(active, kv_width)?;
        let limit_kv = size(self.max_context, kv_width)?;
        let kv_initial = kv_width.checked_mul(32).unwrap_or(limit_kv).min(limit_kv);
        for kv in &mut self.kv {
            grow_zeroed(&mut kv.keys, needed_kv, limit_kv, kv_initial)?;
            grow_zeroed(&mut kv.values, needed_kv, limit_kv, kv_initial)?;
        }
        let limit_scores = size(self.max_context, c.head_count)?;
        grow_zeroed(
            &mut self.scores,
            size(active, c.head_count)?,
            limit_scores,
            c.head_count
                .checked_mul(32)
                .unwrap_or(limit_scores)
                .min(limit_scores),
        )?;
        let b = &mut self.batch;
        for (&token, x) in tokens.iter().zip(b.x.chunks_exact_mut(e)) {
            model.embeddings.row(model.weights.as_ref(), token as usize, x)?;
        }
        for (layer, kv) in model.layers.iter().zip(&mut self.kv) {
            cpu::rms_norm_batch(&b.x, &layer.attn_norm, c.rms_epsilon, &mut b.norm)?;
            model.project_qkv(layer, &b.norm, count, &mut b.q, &mut b.k, &mut b.v)?;
            let query_width = c.head_count * c.head_dim;
            for (i, ((q, k), v)) in
                b.q.chunks_exact_mut(query_width)
                    .zip(b.k.chunks_exact_mut(kv_width))
                    .zip(b.v.chunks_exact_mut(kv_width))
                    .enumerate()
            {
                layer.qkv_transform.apply(q, k, v, c.rms_epsilon);
                rotate(
                    q,
                    c.head_dim,
                    start + i,
                    &model.rope_inverse_frequencies,
                    model.family,
                );
                rotate(
                    k,
                    c.head_dim,
                    start + i,
                    &model.rope_inverse_frequencies,
                    model.family,
                );
            }
            kv.keys[start * kv_width..needed_kv].copy_from_slice(&b.k);
            kv.values[start * kv_width..needed_kv].copy_from_slice(&b.v);
            // K/V for the whole chunk exists now, but each query sees only its
            // causal prefix. Scores reuse O(heads * active) storage, not B times
            // the context window; future positions are never read.
            for (i, (q, out)) in
                b.q.chunks_exact(query_width)
                    .zip(b.attention.chunks_exact_mut(query_width))
                    .enumerate()
            {
                attention(
                    q,
                    &kv.keys,
                    &kv.values,
                    start + i + 1,
                    c.head_count,
                    c.head_count_kv,
                    c.head_dim,
                    active,
                    &mut self.scores,
                    out,
                );
            }
            model.multiply_batch(&layer.attention_out, &b.attention, count, &mut b.projected)?;
            for (x, v) in b.x.iter_mut().zip(&b.projected) {
                *x += v;
            }
            cpu::rms_norm_batch(&b.x, &layer.ffn_norm, c.rms_epsilon, &mut b.norm)?;
            layer.ffn.apply(
                model,
                &b.norm,
                count,
                &mut b.gate,
                &mut b.up,
                &mut b.projected,
                &mut self.router,
            )?;
            for (x, v) in b.x.iter_mut().zip(&b.projected) {
                *x += v;
            }
        }
        cpu::rms_norm_batch(&b.x, &model.output_norm, c.rms_epsilon, &mut b.norm)?;
        if b.norm.iter().any(|x| !x.is_finite()) {
            return Err(bad("nonfinite hidden state"));
        }
        self.x.copy_from_slice(&b.x[(count - 1) * e..]);
        self.norm.copy_from_slice(&b.norm[(count - 1) * e..]);
        self.position = active;
        Ok(())
    }
    fn forward(&mut self, model: &Model, token: u32) -> io::Result<()> {
        if self.model_id != model.id {
            return Err(bad("session belongs to another model"));
        }
        if self.position >= self.max_context {
            return Err(bad("session context capacity exceeded"));
        }
        if token as usize >= model.vocabulary_size() {
            return Err(bad("token ID exceeds vocabulary"));
        }
        let c = &model.config;
        let p = self.position;
        let kv_width = size(c.head_count_kv, c.head_dim)?;
        let active = p
            .checked_add(1)
            .ok_or_else(|| bad("session position overflow"))?;
        let needed_kv = size(active, kv_width)?;
        let limit_kv = size(self.max_context, kv_width)?;
        let kv_initial = kv_width.checked_mul(32).unwrap_or(limit_kv).min(limit_kv);
        for kv in &mut self.kv {
            grow_zeroed(&mut kv.keys, needed_kv, limit_kv, kv_initial)?;
            grow_zeroed(&mut kv.values, needed_kv, limit_kv, kv_initial)?;
        }
        let needed_scores = size(active, c.head_count)?;
        let limit_scores = size(self.max_context, c.head_count)?;
        let initial_scores = c
            .head_count
            .checked_mul(32)
            .unwrap_or(limit_scores)
            .min(limit_scores);
        grow_zeroed(
            &mut self.scores,
            needed_scores,
            limit_scores,
            initial_scores,
        )?;
        model
            .embeddings
            .row(model.weights.as_ref(), token as usize, &mut self.x)?;
        for (layer, kv) in model.layers.iter().zip(&mut self.kv) {
            cpu::rms_norm(&self.x, &layer.attn_norm, c.rms_epsilon, &mut self.norm)?;
            model.project_qkv(layer, &self.norm, 1, &mut self.q, &mut self.k, &mut self.v)?;
            layer
                .qkv_transform
                .apply(&mut self.q, &mut self.k, &mut self.v, c.rms_epsilon);
            rotate(
                &mut self.q,
                c.head_dim,
                p,
                &model.rope_inverse_frequencies,
                model.family,
            );
            rotate(
                &mut self.k,
                c.head_dim,
                p,
                &model.rope_inverse_frequencies,
                model.family,
            );
            kv.keys[p * kv_width..(p + 1) * kv_width].copy_from_slice(&self.k);
            kv.values[p * kv_width..(p + 1) * kv_width].copy_from_slice(&self.v);
            attention(
                &self.q,
                &kv.keys,
                &kv.values,
                p + 1,
                c.head_count,
                c.head_count_kv,
                c.head_dim,
                active,
                &mut self.scores,
                &mut self.attention,
            );
            model.multiply(&layer.attention_out, &self.attention, &mut self.projected)?;
            for (x, v) in self.x.iter_mut().zip(&self.projected) {
                *x += v;
            }
            cpu::rms_norm(&self.x, &layer.ffn_norm, c.rms_epsilon, &mut self.norm)?;
            layer.ffn.apply(
                model,
                &self.norm,
                1,
                &mut self.gate,
                &mut self.up,
                &mut self.projected,
                &mut self.router,
            )?;
            for (x, v) in self.x.iter_mut().zip(&self.projected) {
                *x += v;
            }
        }
        cpu::rms_norm(&self.x, &model.output_norm, c.rms_epsilon, &mut self.norm)?;
        if self.norm.iter().any(|x| !x.is_finite()) {
            return Err(bad("nonfinite hidden state"));
        }
        self.position += 1;
        Ok(())
    }
}
fn rotate(values: &mut [f32], head_dim: usize, position: usize, inverse: &[f32], family: Family) {
    if family == Family::Llama {
        return rope(values, head_dim, position, inverse);
    }
    // NEOX RoPE pairs the first and second half of each Qwen head.
    for head in values.chunks_exact_mut(head_dim) {
        let (left, right) = head.split_at_mut(head_dim / 2);
        for ((a, b), freq) in left.iter_mut().zip(right).zip(inverse) {
            let (sin, cos) = (position as f32 * freq).sin_cos();
            (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
        }
    }
}
fn rope(values: &mut [f32], head_dim: usize, position: usize, inverse: &[f32]) {
    for head in values.chunks_exact_mut(head_dim) {
        for (pair, freq) in head.chunks_exact_mut(2).zip(inverse) {
            let (sin, cos) = (position as f32 * freq).sin_cos();
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * cos - b * sin;
            pair[1] = a * sin + b * cos;
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn attention(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    tokens: usize,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    capacity: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let kv_width = kv_heads * dim;
    let scale = (dim as f32).sqrt().recip();
    let group = heads / kv_heads;
    scores
        .par_chunks_mut(capacity)
        .zip(out.par_chunks_mut(dim))
        .enumerate()
        .for_each(|(head, (scores, out))| {
            let query = &q[head * dim..(head + 1) * dim];
            let kv_head = head / group;
            let mut max = f32::NEG_INFINITY;
            for (p, score) in scores[..tokens].iter_mut().enumerate() {
                let key = &keys[p * kv_width + kv_head * dim..p * kv_width + (kv_head + 1) * dim];
                *score = query.iter().zip(key).fold(0.0, |s, (a, b)| s + a * b) * scale;
                max = max.max(*score);
            }
            let mut sum = 0.0;
            for score in &mut scores[..tokens] {
                *score = (*score - max).exp();
                sum += *score;
            }
            out.fill(0.0);
            for (p, score) in scores[..tokens].iter().enumerate() {
                let weight = score / sum;
                let value =
                    &values[p * kv_width + kv_head * dim..p * kv_width + (kv_head + 1) * dim];
                for (out, v) in out.iter_mut().zip(value) {
                    *out += weight * v;
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tiny_checkpoint() -> std::path::PathBuf {
        fn string(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend((value.len() as u64).to_le_bytes());
            bytes.extend(value.as_bytes());
        }
        let metadata = [
            ("llama.block_count", 1),
            ("llama.embedding_length", 2),
            ("llama.feed_forward_length", 2),
            ("llama.attention.head_count", 1),
            ("llama.attention.head_count_kv", 1),
            ("llama.context_length", 8),
            ("llama.vocab_size", 4),
        ];
        let tensors: Vec<(&str, Vec<u64>, Vec<f32>)> = vec![
            (
                "token_embd.weight",
                vec![2, 4],
                vec![1., 0., 0., 1., -1., 0., 0., -1.],
            ),
            ("output_norm.weight", vec![2], vec![1., 1.]),
            ("rope_freqs.weight", vec![1], vec![2.]),
            ("blk.0.attn_norm.weight", vec![2], vec![1., 1.]),
            ("blk.0.ffn_norm.weight", vec![2], vec![1., 1.]),
            ("blk.0.attn_q.weight", vec![2, 2], vec![1., 0., 0., 1.]),
            ("blk.0.attn_k.weight", vec![2, 2], vec![1., 0., 0., 1.]),
            ("blk.0.attn_v.weight", vec![2, 2], vec![1., 0., 0., 1.]),
            ("blk.0.attn_output.weight", vec![2, 2], vec![1., 0., 0., 1.]),
            ("blk.0.ffn_gate.weight", vec![2, 2], vec![0.; 4]),
            ("blk.0.ffn_up.weight", vec![2, 2], vec![0.; 4]),
            ("blk.0.ffn_down.weight", vec![2, 2], vec![0.; 4]),
        ];
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend((tensors.len() as u64).to_le_bytes());
        bytes.extend((metadata.len() as u64 + 1).to_le_bytes());
        string(&mut bytes, "general.architecture");
        bytes.extend(8u32.to_le_bytes());
        string(&mut bytes, "llama");
        for (name, value) in metadata {
            string(&mut bytes, name);
            bytes.extend(4u32.to_le_bytes());
            bytes.extend((value as u32).to_le_bytes());
        }
        let mut payload = Vec::new();
        for (name, dimensions, values) in tensors {
            while payload.len() % 32 != 0 {
                payload.push(0);
            }
            string(&mut bytes, name);
            bytes.extend((dimensions.len() as u32).to_le_bytes());
            for dimension in dimensions {
                bytes.extend(dimension.to_le_bytes());
            }
            bytes.extend(0u32.to_le_bytes());
            bytes.extend((payload.len() as u64).to_le_bytes());
            for value in values {
                payload.extend(value.to_le_bytes());
            }
        }
        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        bytes.extend(payload);
        let path = std::env::temp_dir().join(format!(
            "tuleelk-model-test-{}-{}.gguf",
            std::process::id(),
            MODEL_ID.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).unwrap();
        path
    }
    #[test]
    fn refuses_silent_execution_metadata_and_unrecognized_tensors() {
        let path = tiny_checkpoint();
        let mut c = gguf::read(File::open(&path).unwrap()).unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(validate_execution_profile(&c, 1, Family::Llama).is_ok());
        c.metadata
            .insert("llama.attention.causal".into(), gguf::Value::Bool(false));
        assert!(validate_execution_profile(&c, 1, Family::Llama)
            .unwrap_err()
            .to_string()
            .contains("causal"));
        c.metadata
            .insert("llama.attention.causal".into(), gguf::Value::Bool(true));
        assert!(validate_execution_profile(&c, 1, Family::Llama).is_ok());
        for key in [
            "llama.attention.scale",
            "llama.embedding_scale",
            "llama.rope.scaling.factor",
        ] {
            c.metadata.insert(key.into(), gguf::Value::Float(2.0));
            assert!(validate_execution_profile(&c, 1, Family::Llama)
                .unwrap_err()
                .to_string()
                .contains(key));
            c.metadata.remove(key);
        }
        c.tensors.push(Tensor {
            name: "blk.0.attn_q_norm.weight".into(),
            dimensions: vec![2],
            kind: 0,
            offset: 0,
            bytes: 8,
        });
        assert!(validate_execution_profile(&c, 1, Family::Llama)
            .unwrap_err()
            .to_string()
            .contains("attn_q_norm"));
    }
    #[test]
    fn complete_tiny_model_tied_head_kv_and_scaled_rope() {
        let path = tiny_checkpoint();
        let model = Model::load(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(model.output.offset, model.embeddings.offset);
        let mut session = model.new_session(2).unwrap();
        let first = session.eval(&model, 0).unwrap().to_vec();
        assert!(first[0] > 1.4 && first[0] < 1.415);
        assert_eq!(first[1], 0.0);
        assert_eq!(first[2], -first[0]);
        let second = session.eval(&model, 1).unwrap().to_vec();
        let r = (0.5f64 + 1e-5).sqrt().recip();
        let a = (-r * r * 0.5f64.sin() / 2.0f64.sqrt()).exp();
        let b = (r * r / 2.0f64.sqrt()).exp();
        let x = r * a / (a + b);
        let y = 1.0 + r * b / (a + b);
        let norm = ((x * x + y * y) / 2.0 + 1e-5).sqrt();
        let expected = [x / norm, y / norm, -x / norm, -y / norm];
        for (actual, expected) in second.iter().zip(expected) {
            assert!(
                (*actual as f64 - expected).abs() < 2e-6,
                "{second:?} vs {expected}"
            );
        }
        assert_eq!(session.position(), 2);
        assert!(session.eval(&model, 0).is_err());
        assert_eq!(session.position(), 2);
        assert!(model.new_session(0).is_err());
        assert!(model.new_session(9).is_err());
    }
    #[cfg(feature = "gpu-vulkan")]
    #[test]
    #[ignore = "requires Qwen3-30B-A3B GGUF and Vulkan"]
    fn qwen_fork_switch_rewind_and_cancellation_preserve_all_scores() -> io::Result<()> {
        let path = std::env::var_os("TULEELK_QWEN_TEST_GGUF").expect("set TULEELK_QWEN_TEST_GGUF");
        let mut model = Model::load(Path::new(&path))?;
        let gpu = std::sync::Arc::new(crate::gpu::GpuBackend::new_vulkan_dense(None)?);
        model.set_gpu(gpu.clone());
        model.prepare_gpu()?;
        let mut a = model.new_session(1024)?;
        let mut b = model.new_session(1024)?;
        let mut plain_a = model.new_session(1024)?;
        let mut plain_b = model.new_session(1024)?;
        let prompt: Vec<_> = (0..522).map(|n| 500 + n % 199).collect();
        a.prefill_no_logits(&model, &prompt[..512])?;
        for &token in &prompt[512..] { a.eval_no_logits(&model, token)?; }
        plain_a.copy_prefix(&model, &a, 522, 640)?;
        plain_b.copy_prefix(&model, &a, 512, 640)?;
        let generation = |s: &Session| s.dense.as_ref().unwrap().binding_generation();
        let original_generation = generation(&a);
        let before = gpu.stats()?;
        if std::env::var_os("TULEELK_QWEN_SHARED_KV").is_some_and(|v| v == "0") {
            assert!(!b.share_qwen_prefix(&model, &mut a, 512)?);
            b.copy_prefix(&model, &a, 512, 640)?;
            assert_eq!(b.eval(&model, 1022)?, plain_b.eval(&model, 1022)?);
            let after = gpu.stats()?;
            assert_eq!(after.qwen_kv_forks, 0);
            assert_eq!(after.qwen_kv_host_saves, 0);
            return Ok(());
        }
        assert!(b.share_qwen_prefix(&model, &mut a, 512)?);
        assert_eq!(generation(&a), original_generation);
        assert_eq!(before.device_kv_bytes, gpu.stats()?.device_kv_bytes);
        let mut seen = std::collections::HashSet::new();
        let retained: usize = [&a, &b, &plain_a, &plain_b].into_iter()
            .map(|s| s.retained_resident_kv(&mut seen).unwrap().1).sum();
        assert_eq!(retained as u64, before.device_kv_bytes);
        let check = |s: &mut Session, plain: &mut Session, token| -> io::Result<()> {
            assert_eq!(s.eval(&model, token)?, plain.eval(&model, token)?, "token {token}");
            Ok(())
        };
        for n in 0..4 {
            let previous = generation(&b);
            check(&mut b, &mut plain_b, 1022 + n)?;
            assert_eq!(generation(&b), previous);
            check(&mut a, &mut plain_a, 2011 + n)?;
        }
        std::thread::scope(|scope| -> io::Result<()> {
            let first = scope.spawn(|| check(&mut a, &mut plain_a, 2051));
            let second = scope.spawn(|| check(&mut b, &mut plain_b, 1062));
            first.join().unwrap()?;
            second.join().unwrap()?;
            Ok(())
        })?;
        // Keep A active across consecutive tokens. A recorded plan can replay
        // twice here while the independent reference uses its own bindings.
        let tokens = [2052, 2053, 2054];
        let expected: Vec<_> = tokens.iter().map(|&id| plain_a.eval(&model, id).map(|row| row.to_vec()))
            .collect::<io::Result<_>>()?;
        let mut stable_generation = None;
        for (token, expected) in tokens.into_iter().zip(expected) {
            assert_eq!(a.eval(&model, token)?, expected.as_slice());
            let current = generation(&a);
            if let Some(initial) = stable_generation { assert_eq!(current, initial); }
            stable_generation = Some(current);
        }
        // The independent histories first produce expected rows without touching
        // the shared bank. Alternate live leaves, then continue the same leaf.
        let left = plain_a.eval(&model, 2055)?.to_vec();
        let right = plain_b.eval(&model, 1063)?.to_vec();
        let again = plain_a.eval(&model, 2056)?.to_vec();
        assert_eq!(a.eval(&model, 2055)?, left);
        let before_alternation = gpu.stats()?;
        assert_eq!(b.eval(&model, 1063)?, right);
        assert_eq!(a.eval(&model, 2056)?, again);
        let after_alternation = gpu.stats()?;
        if std::env::var_os("TULEELK_QWEN_DECODE_PLAN").is_some_and(|v| v == "1") {
            assert_eq!(after_alternation.resident_decode_plan_hits - before_alternation.resident_decode_plan_hits, 2);
            assert_eq!(after_alternation.qwen_kv_switch_plan_hits - before_alternation.qwen_kv_switch_plan_hits, 2);
        }
        let repeat = a.eval(&model, 2057)?.to_vec();
        let after_repeat = gpu.stats()?;
        assert_eq!(after_repeat.qwen_kv_host_readback_bytes, after_alternation.qwen_kv_host_readback_bytes);
        assert_eq!(after_repeat.qwen_kv_host_upload_bytes, after_alternation.qwen_kv_host_upload_bytes);
        assert_eq!(repeat, plain_a.eval(&model, 2057)?);
        let mut nested = model.new_session(1024)?;
        let mut reference = model.new_session(1024)?;
        reference.copy_prefix(&model, &b, 514, 600)?;
        assert!(nested.share_qwen_prefix(&model, &mut b, 514)?);
        check(&mut nested, &mut reference, 88)?;
        drop(nested); // Simulate a cancelled active request before another sibling acquires the bank.
        check(&mut b, &mut plain_b, 903)?;
        let previous = generation(&a);
        a.truncate(499)?;
        assert_eq!(generation(&a), previous);
        plain_a.truncate(499)?;
        check(&mut a, &mut plain_a, 99)?;
        assert!(generation(&a) > previous);
        drop(a); // The original can disappear while B still owns the shared prefix.
        check(&mut b, &mut plain_b, 904)?;
        let after = gpu.stats()?;
        assert_eq!(after.qwen_kv_forks - before.qwen_kv_forks, 2);
        assert!(after.qwen_kv_switches > before.qwen_kv_switches);
        assert!(after.qwen_kv_host_peak_bytes <= after.qwen_kv_host_limit_bytes);
        if after.qwen_kv_host_limit_bytes == 1 << 20 { assert!(after.qwen_kv_host_fallbacks > 0); }
        if after.qwen_kv_host_limit_bytes == 0 {
            assert_eq!(after.qwen_kv_host_saves, 0);
            assert!(after.qwen_kv_host_fallbacks > 0);
        } else {
            assert!(after.qwen_kv_host_saves > 0);
            assert!(after.qwen_kv_host_restores > 0);
            assert!(after.qwen_kv_host_bytes <= after.qwen_kv_host_limit_bytes);
        }
        eprintln!("Qwen bank switches {}, host saves {}, restores {}, peak host bytes {}, allocation fallbacks {}, same-bank plan hits {}",
            after.qwen_kv_switches, after.qwen_kv_host_saves, after.qwen_kv_host_restores, after.qwen_kv_host_peak_bytes, after.qwen_kv_host_fallbacks,
            after_alternation.resident_decode_plan_hits - before_alternation.resident_decode_plan_hits);
        drop((b, plain_a, plain_b, reference));
        let released = gpu.stats()?;
        assert_eq!(released.device_kv_bytes, 0);
        assert_eq!(released.qwen_kv_host_bytes, 0);
        Ok(())
    }

    #[cfg(feature = "gpu-vulkan")]
    #[test]
    #[ignore = "requires Qwen3-30B-A3B GGUF, Vulkan and at least 24 MiB of host KV budget"]
    fn qwen_large_host_tail_is_shared_across_nested_forks_and_restores_exactly() -> io::Result<()> {
        let path = std::env::var_os("TULEELK_QWEN_TEST_GGUF").expect("set TULEELK_QWEN_TEST_GGUF");
        let mut model = Model::load(Path::new(&path))?;
        let gpu = std::sync::Arc::new(crate::gpu::GpuBackend::new_vulkan_dense(None)?);
        model.set_gpu(gpu.clone());
        model.prepare_gpu()?;
        let mut original = model.new_session(1024)?;
        let mut sibling = model.new_session(1024)?;
        let mut nested = model.new_session(1024)?;
        let mut oracle = model.new_session(1024)?;
        let prompt: Vec<_> = (0..696).map(|n| 401 + n % 211).collect();
        original.prefill_no_logits(&model, &prompt[..512])?;
        original.prefill_no_logits(&model, &prompt[512..])?;
        oracle.copy_prefix(&model, &original, 630, 700)?;
        let expected = oracle.eval(&model, 990)?.to_vec();
        assert!(sibling.share_qwen_prefix(&model, &mut original, 512)?);
        sibling.eval_no_logits(&model, 812)?;
        let archived = gpu.stats()?;
        let width = original.device_kv_row_bytes() as u64;
        assert_eq!(archived.qwen_kv_host_bytes, 184 * width);
        assert!(archived.qwen_kv_host_bytes > 16 << 20);
        assert_eq!(archived.qwen_kv_host_readback_bytes, 184 * width);
        assert!(nested.share_qwen_prefix(&model, &mut original, 630)?);
        let after_fork = gpu.stats()?;
        assert_eq!(after_fork.qwen_kv_host_bytes, archived.qwen_kv_host_bytes);
        assert_eq!(after_fork.qwen_kv_transfer_bytes, archived.qwen_kv_transfer_bytes);
        let mut seen = std::collections::HashSet::new();
        let charged: usize = [&original, &nested].into_iter().map(|s| s.retained_resident_kv(&mut seen).unwrap().0).sum();
        assert_eq!(charged as u64, archived.qwen_kv_host_bytes);
        assert_eq!(nested.eval(&model, 990)?, expected);
        let restored = gpu.stats()?;
        assert_eq!(restored.qwen_kv_host_upload_bytes, (630 - 512) * width);
        let mut full_reference = model.new_session(1024)?;
        full_reference.prefill_no_logits(&model, &prompt[..512])?;
        full_reference.prefill_no_logits(&model, &prompt[512..])?;
        let expected = full_reference.eval(&model, 917)?.to_vec();
        assert_eq!(original.eval(&model, 917)?, expected);
        assert_eq!(gpu.stats()?.qwen_kv_host_upload_bytes - restored.qwen_kv_host_upload_bytes, 184 * width);
        eprintln!("Qwen cold shared snapshot {} bytes, nested restore {} bytes, full restore {} bytes",
            archived.qwen_kv_host_bytes, (630 - 512) * width, 184 * width);
        drop((original, sibling, nested, oracle, full_reference));
        assert_eq!(gpu.stats()?.qwen_kv_host_bytes, 0);
        assert_eq!(gpu.stats()?.device_kv_bytes, 0);
        Ok(())
    }

    #[test]
    fn rewind_then_branch_or_shorten_matches_fresh_nonzero_model_bitwise() {
        let path = tiny_checkpoint();
        let model = Model::load(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let mut cached = model.new_session(8).unwrap();
        for token in [0, 1, 2, 3] {
            cached.eval(&model, token).unwrap();
        }
        assert!(cached.truncate(5).is_err());
        assert_eq!(cached.position(), 4);
        for (prefix, next) in [(vec![0, 1], 0), (vec![0], 2), (vec![], 3)] {
            cached.truncate(prefix.len()).unwrap();
            let mut fresh = model.new_session(8).unwrap();
            for token in prefix {
                fresh.eval_no_logits(&model, token).unwrap();
            }
            let actual = cached.eval(&model, next).unwrap().to_vec();
            assert_eq!(actual, fresh.eval(&model, next).unwrap());
            assert_eq!(cached.last_embedding(), fresh.last_embedding());
        }
    }
    #[test]
    fn maximum_context_is_a_limit_not_an_eager_cache_allocation() {
        let path = tiny_checkpoint();
        let mut model = Model::load(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        model.config.context_length = 131072;
        let mut session = model.new_session(131072).unwrap();
        assert_eq!(session.kv_capacity_bytes(), 0);
        assert_eq!(session.scores.capacity(), 0);
        session.eval(&model, 0).unwrap();
        assert_eq!(session.kv[0].keys.len(), 2);
        assert_eq!(session.kv[0].values.len(), 2);
        assert!(session.kv_capacity_bytes() <= 512);
        assert!(session.scores.capacity() <= 32);
        // Small dimensional fixture exercises the actual last valid position
        // without allocating the 1B model's 8 GiB maximum cache.
        session.position = 131071;
        assert!(session
            .eval(&model, 1)
            .unwrap()
            .iter()
            .all(|v| v.is_finite()));
        assert_eq!(session.position(), 131072);
        assert!(session.eval(&model, 0).is_err());
        assert!(session.kv_capacity_bytes() <= 2 * 1024 * 1024);
        assert_eq!(session.scores.len(), 131072);
    }
    #[test]
    fn impossible_context_storage_is_rejected_without_allocating() {
        let path = tiny_checkpoint();
        let mut model = Model::load(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        model.config.context_length = usize::MAX;
        assert!(model.new_session(usize::MAX).is_err());
        let mut data = vec![1.0f32, 2.0];
        assert!(grow_zeroed(&mut data, 9, 8, 2).is_err());
        assert_eq!(data, [1.0, 2.0]);
    }
    #[test]
    fn prefill_without_head_matches_full_eval_and_rejects_other_model() {
        let path = tiny_checkpoint();
        let model = Model::load(&path).unwrap();
        let other = Model::load(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let mut full = model.new_session(2).unwrap();
        let mut prefill = model.new_session(2).unwrap();
        assert!(prefill.eval(&model, 4).is_err());
        assert_eq!(prefill.position(), 0);
        assert!(prefill.eval(&other, 0).is_err());
        assert_eq!(prefill.position(), 0);
        full.eval(&model, 0).unwrap();
        prefill.eval_no_logits(&model, 0).unwrap();
        assert_eq!(full.last_embedding(), prefill.last_embedding());
        assert_eq!(
            full.eval(&model, 1).unwrap(),
            prefill.eval(&model, 1).unwrap()
        );
    }
    /// Dense nonzero attention and SwiGLU fixture with three layers, four query
    /// heads sharing two K/V heads, and distinct learned output weights. The
    /// scalar token-major transformer is the independent execution schedule.
    fn nonzero_gqa_model() -> Model {
        let path = tiny_checkpoint();
        let mut model = Model::load(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        model.config = Config {
            n_layer: 3,
            embedding_length: 8,
            feed_forward_length: 12,
            head_count: 4,
            head_count_kv: 2,
            head_dim: 2,
            context_length: 64,
            vocabulary_size: 13,
            rms_epsilon: 1e-5,
            rope_base: 10000.0,
        };
        let mut weights = Vec::new();
        let mut sequence = 0usize;
        fn matrix(
            weights: &mut Vec<u8>,
            sequence: &mut usize,
            width: usize,
            height: usize,
        ) -> Matrix {
            let offset = weights.len();
            for _ in 0..width * height {
                *sequence += 1;
                let value =
                    ((*sequence as f32 * 0.37).sin() + (*sequence as f32 * 0.13).cos()) * 0.12;
                weights.extend(value.to_le_bytes());
            }
            Matrix {
                offset,
                bytes: width * height * 4,
                width,
                height,
                kind: 0,
            }
        }
        model.embeddings = matrix(&mut weights, &mut sequence, 8, 13);
        model.output = matrix(&mut weights, &mut sequence, 8, 13);
        model.output_norm = vec![1.0, 0.9, 1.2, 1.1, 0.8, 1.3, 1.05, 0.95];
        model.rope_inverse_frequencies = vec![0.7];
        model.layers = (0..3)
            .map(|_| Layer {
                attn_norm: vec![1.1, 0.9, 1.05, 1.2, 0.8, 1.3, 1.0, 0.95],
                ffn_norm: vec![0.95, 1.0, 1.3, 0.8, 1.2, 1.05, 0.9, 1.1],
                q: matrix(&mut weights, &mut sequence, 8, 8),
                k: matrix(&mut weights, &mut sequence, 8, 4),
                v: matrix(&mut weights, &mut sequence, 8, 4),
                attention_out: matrix(&mut weights, &mut sequence, 8, 8),
                qkv_transform: QkvTransform::default(),
                ffn: FeedForward::Dense(SwiGlu {
                    gate: matrix(&mut weights, &mut sequence, 8, 12),
                    up: matrix(&mut weights, &mut sequence, 8, 12),
                    down: matrix(&mut weights, &mut sequence, 12, 8),
                }),
            })
            .collect();
        model.weights = std::sync::Arc::new(DenseWeights::from_bytes(weights));
        model
    }
    fn close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance,
                "index {index}: actual={actual} expected={expected} tolerance={tolerance}"
            );
        }
    }
    #[test]
    fn layer_major_batch_matches_scalar_gqa_swiglu_and_cache_branching() {
        let model = nonzero_gqa_model();
        let prompt = [1, 4, 2, 9, 3, 5, 0, 8, 12, 6, 7, 11];
        let mut scalar = model.new_session(64).unwrap();
        let mut batch = model.new_session(64).unwrap();
        let mut offset = 0;
        for count in [2, 3, 1, 6] {
            let chunk = &prompt[offset..offset + count];
            for &token in chunk {
                scalar.eval_no_logits(&model, token).unwrap();
            }
            batch.prefill_no_logits(&model, chunk).unwrap();
            assert_eq!(batch.position(), scalar.position());
            close(batch.last_embedding(), scalar.last_embedding(), 3e-6);
            for (batch, scalar) in batch.kv.iter().zip(&scalar.kv) {
                close(&batch.keys, &scalar.keys, 2e-6);
                close(&batch.values, &scalar.values, 2e-6);
            }
            offset += count;
        }
        close(
            batch.eval(&model, 10).unwrap(),
            scalar.eval(&model, 10).unwrap(),
            3e-6,
        );
        // Rewind both to an exact retained prefix, then branch across different
        // chunk boundaries. Old future K/V must not be included in attention.
        batch.truncate(3).unwrap();
        scalar.truncate(3).unwrap();
        batch.prefill_no_logits(&model, &[8, 6, 2, 0]).unwrap();
        for token in [8, 6, 2, 0] {
            scalar.eval_no_logits(&model, token).unwrap();
        }
        close(
            batch.eval(&model, 1).unwrap(),
            scalar.eval(&model, 1).unwrap(),
            3e-6,
        );
        // Rewind to zero and fill the exact final valid context position.
        batch.truncate(0).unwrap();
        scalar.truncate(0).unwrap();
        let full: Vec<u32> = (0..64).map(|i| (i * 7 % 13) as u32).collect();
        batch.prefill_no_logits(&model, &full).unwrap();
        for token in full {
            scalar.eval_no_logits(&model, token).unwrap();
        }
        close(batch.last_embedding(), scalar.last_embedding(), 5e-6);
        assert_eq!(batch.position(), 64);
        assert!(batch.prefill_no_logits(&model, &[1]).is_err());
    }
    #[test]
    fn batch_validation_precedes_cache_mutation_and_empty_batch_is_noop() {
        let model = nonzero_gqa_model();
        let other = nonzero_gqa_model();
        let mut batch = model.new_session(4).unwrap();
        batch.prefill_no_logits(&model, &[1, 2]).unwrap();
        let keys: Vec<Vec<f32>> = batch.kv.iter().map(|kv| kv.keys.clone()).collect();
        let before = batch.last_embedding().to_vec();
        batch.prefill_no_logits(&model, &[]).unwrap();
        assert!(batch.prefill_no_logits(&other, &[]).is_err());
        assert!(batch.prefill_no_logits(&model, &[3, 99]).is_err());
        assert!(batch.prefill_no_logits(&model, &[3, 4, 5]).is_err());
        assert_eq!(batch.position(), 2);
        assert_eq!(batch.last_embedding(), before);
        for (kv, before) in batch.kv.iter().zip(keys) {
            assert_eq!(kv.keys, before);
        }
    }
    #[test]
    #[ignore = "requires TULEELK_TEST_MODEL pointing to the local Llama3.2 1B Q8_0 GGUF"]
    fn real_checkpoint_batch_matches_sequential_logits_and_cached_prefix() {
        let path = std::env::var_os("TULEELK_TEST_MODEL").expect("set TULEELK_TEST_MODEL");
        let model = Model::load(Path::new(&path)).unwrap();
        let prompt: Vec<u32> = std::iter::once(128000)
            .chain((0..39).map(|i| 100 + (i * 37 % 2000)))
            .collect();
        let mut scalar = model.new_session(64).unwrap();
        let mut batch = model.new_session(64).unwrap();
        let mut offset = 0;
        for count in [3, 5, 32] {
            for &token in &prompt[offset..offset + count] {
                scalar.eval_no_logits(&model, token).unwrap();
            }
            batch
                .prefill_no_logits(&model, &prompt[offset..offset + count])
                .unwrap();
            let max_hidden = scalar
                .last_embedding()
                .iter()
                .zip(batch.last_embedding())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!(
                "batch={count}, position={}, max_hidden_delta={max_hidden}",
                batch.position()
            );
            assert!(max_hidden < 0.005, "hidden state drift {max_hidden}");
            offset += count;
        }
        let expected = scalar.eval(&model, 198).unwrap().to_vec();
        let actual = batch.eval(&model, 198).unwrap().to_vec();
        let max_logit = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let top = |values: &[f32]| {
            values
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        println!(
            "Q8 1B scalar/batch maximum logit delta={max_logit}, top={} vs {}",
            top(&actual),
            top(&expected)
        );
        assert!(max_logit < 0.005);
        assert_eq!(top(&actual), top(&expected));
        scalar.truncate(7).unwrap();
        batch.truncate(7).unwrap();
        for token in [22, 49, 702, 381] {
            scalar.eval_no_logits(&model, token).unwrap();
        }
        batch
            .prefill_no_logits(&model, &[22, 49, 702, 381])
            .unwrap();
        close(
            batch.eval(&model, 198).unwrap(),
            scalar.eval(&model, 198).unwrap(),
            0.005,
        );
    }
    #[test]
    #[ignore = "requires TULEELK_TEST_MODEL pointing to the local Llama3.2 1B Q8_0 GGUF"]
    fn real_checkpoint_finite_logits_smoke() {
        let path = std::env::var_os("TULEELK_TEST_MODEL").expect("set TULEELK_TEST_MODEL");
        let model = Model::load(Path::new(&path)).unwrap();
        let mut session = model.new_session(8).unwrap();
        let logits = session.eval(&model, 128000).unwrap();
        let top = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, v)| (i, *v))
            .unwrap();
        println!(
            "native BOS top token={} logit={} vocab={}",
            top.0,
            top.1,
            logits.len()
        );
        assert_eq!(logits.len(), 128256);
        assert!(logits.iter().all(|v| v.is_finite()));
        let logits = session.eval(&model, top.0 as u32).unwrap();
        let next = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        println!("native second top token={} logit={}", next.0, next.1);
        assert_eq!(session.position(), 2);
    }
    #[test]
    fn rope_zero_identity_and_scaled_frequency_adjacent_pairs() {
        let original = [1.0, 2.0, 3.0, 4.0];
        let mut x = original;
        rope(&mut x, 4, 0, &[1.0, 0.25]);
        assert_eq!(x, original);
        rope(&mut x, 4, 2, &[1.0, 0.25]);
        let (s, c) = 2.0f32.sin_cos();
        let (s2, c2) = 0.5f32.sin_cos();
        for (a, b) in x.iter().zip([
            c - 2.0 * s,
            s + 2.0 * c,
            3.0 * c2 - 4.0 * s2,
            3.0 * s2 + 4.0 * c2,
        ]) {
            assert!((a - b).abs() < 1e-6);
        }
    }
    #[test]
    fn attention_groups_query_heads_and_ignores_future_capacity() {
        // Four query heads share two KV heads. Only the first two positions are visible.
        // Zero queries imply uniform weights; the enormous third value must not leak.
        let q = [0.0; 8];
        let keys = [0.0; 12];
        let values = [
            1.0, 2.0, 10.0, 20.0, 3.0, 4.0, 30.0, 40.0, 999.0, 999.0, 999.0, 999.0,
        ];
        let mut scores = [0.0; 12];
        let mut out = [0.0; 8];
        attention(&q, &keys, &values, 2, 4, 2, 2, 3, &mut scores, &mut out);
        assert_eq!(out, [2.0, 3.0, 2.0, 3.0, 20.0, 30.0, 20.0, 30.0]);
    }
    #[test]
    fn attention_softmax_scale_and_stability() {
        let q = [1e3, 0.0];
        let keys = [1e3, 0.0, 1e3, 0.0];
        let values = [2.0, 4.0, 6.0, 8.0];
        let mut scores = [0.0; 2];
        let mut out = [0.0; 2];
        attention(&q, &keys, &values, 2, 1, 1, 2, 2, &mut scores, &mut out);
        assert_eq!(out, [4.0, 6.0]);
    }
}
