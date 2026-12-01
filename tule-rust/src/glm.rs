//! Native Rust execution of the published GLM-4 MoE Lite GGUF layout.
//!
//! MLA caches the normalized latent vector and the shared rotary key once per
//! position, not twenty expanded K/V heads. Routing changes which experts run;
//! it never removes experts from the model or changes their encoded weights.
use crate::{
    cpu,
    gguf::{self, Catalog, Tensor},
    quant,
};
use crate::weight_source::{FileWeights, WeightSource};
use rayon::prelude::*;
use std::{
    collections::HashSet,
    fs::File,
    io::{self, BufReader},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

#[cfg(feature = "gpu-vulkan")]
pub(crate) const FULL_PREFILL_BATCH_LIMIT: usize = 256;

fn bad(s: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s.into())
}
fn mul(a: usize, b: usize) -> io::Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| bad("GLM shape size overflow"))
}
fn zeros(n: usize) -> io::Result<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| bad("GLM allocation failed"))?;
    v.resize(n, 0.0);
    Ok(v)
}
fn uint(c: &Catalog, key: &str, default: Option<usize>) -> io::Result<usize> {
    c.metadata
        .get(key)
        .map(|v| {
            v.as_u64()
                .and_then(|n| n.try_into().ok())
                .ok_or_else(|| bad(format!("invalid integer {key}")))
        })
        .unwrap_or_else(|| default.ok_or_else(|| bad(format!("missing metadata {key}"))))
}
fn number(c: &Catalog, key: &str, default: f32) -> io::Result<f32> {
    let n = match c.metadata.get(key) {
        Some(v) => v
            .as_f64()
            .ok_or_else(|| bad(format!("invalid float {key}")))? as f32,
        None => default,
    };
    if !n.is_finite() || n <= 0.0 {
        return Err(bad(format!("invalid positive float {key}")));
    }
    Ok(n)
}

#[derive(Debug, Clone)]
pub struct Config {
    pub n_layer: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub context_length: usize,
    pub vocabulary_size: usize,
    pub head_count: usize,
    pub head_dim: usize,
    pub value_dim: usize,
    pub q_rank: usize,
    pub kv_rank: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub rms_epsilon: f32,
    pub dense_layers: usize,
    pub expert_count: usize,
    pub experts_used: usize,
    pub expert_width: usize,
    pub shared_experts: usize,
    pub expert_weight_scale: f32,
    pub expert_weights_norm: bool,
}
/// Exact view of one encoded compute matrix. Rank-three expert and head
/// tensors appear as individual slices, retaining their original byte offsets.
#[derive(Clone, Debug)]
pub struct MatrixView {
    pub offset: usize,
    pub encoded_bytes: usize,
    pub width: usize,
    pub height: usize,
    pub kind: u32,
}
impl Config {
    pub fn latent_width(&self) -> usize {
        self.kv_rank + self.rope_dim
    }
    fn read(c: &Catalog) -> io::Result<Self> {
        if c.architecture != "glm4moelite" {
            return Err(bad("native GLM handler requires glm4moelite architecture"));
        }
        let prefix = "glm4moelite.";
        let u = |suffix: &str, default| uint(c, &format!("{prefix}{suffix}"), default);
        let f = |suffix: &str, default| number(c, &format!("{prefix}{suffix}"), default);
        let vocab = c
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|v| v.len());
        let config = Self {
            n_layer: u("block_count", None)?,
            embedding_length: u("embedding_length", None)?,
            feed_forward_length: u("feed_forward_length", None)?,
            context_length: u("context_length", None)?,
            vocabulary_size: u("vocab_size", vocab)?,
            head_count: u("attention.head_count", None)?,
            head_dim: u("attention.key_length", None)?,
            value_dim: u("attention.value_length", None)?,
            q_rank: u("attention.q_lora_rank", None)?,
            kv_rank: u("attention.kv_lora_rank", None)?,
            rope_dim: u("rope.dimension_count", None)?,
            rope_base: f("rope.freq_base", 1000000.)?,
            rms_epsilon: f("attention.layer_norm_rms_epsilon", 1e-5)?,
            dense_layers: u("leading_dense_block_count", Some(0))?,
            expert_count: u("expert_count", None)?,
            experts_used: u("expert_used_count", None)?,
            expert_width: u("expert_feed_forward_length", None)?,
            shared_experts: u("expert_shared_count", None)?,
            expert_weight_scale: f("expert_weights_scale", 1.)?,
            expert_weights_norm: match c.metadata.get("glm4moelite.expert_weights_norm") {
                Some(v) => v
                    .as_bool()
                    .ok_or_else(|| bad("invalid expert_weights_norm"))?,
                None => false,
            },
        };
        if [
            config.n_layer,
            config.embedding_length,
            config.feed_forward_length,
            config.context_length,
            config.vocabulary_size,
            config.head_count,
            config.head_dim,
            config.value_dim,
            config.q_rank,
            config.kv_rank,
            config.rope_dim,
            config.expert_count,
            config.experts_used,
            config.expert_width,
            config.shared_experts,
        ]
        .contains(&0)
            || config.n_layer > c.tensors.len()
            || config.dense_layers > config.n_layer
            || config.experts_used > config.expert_count
            || config.rope_dim % 2 != 0
            || config.rope_dim >= config.head_dim
        {
            return Err(bad("invalid GLM dimensions or expert counts"));
        }
        config
            .kv_rank
            .checked_add(config.rope_dim)
            .ok_or_else(|| bad("latent dimension overflow"))?;
        if u("attention.key_length_mla", Some(config.latent_width()))? != config.latent_width()
            || u("attention.value_length_mla", Some(config.kv_rank))? != config.kv_rank
            || u("attention.head_count_kv", Some(config.head_count))? != config.head_count
            || u("expert_gating_func", Some(2))? != 2
            || u("expert_group_count", Some(1))? != 1
            || u("expert_group_used_count", Some(1))? != 1
        {
            return Err(bad(
                "unsupported GLM MLA metadata or router function/grouping",
            ));
        }
        if let Some(v) = c.metadata.get("glm4moelite.attention.causal") {
            if v.as_bool() != Some(true) {
                return Err(bad("GLM requires causal attention"));
            }
        }
        if c.metadata
            .get("glm4moelite.rope.scaling.type")
            .is_some_and(|v| v.as_str() != Some("none"))
        {
            return Err(bad(
                "GLM RoPE scaling requires an implemented scaling handler",
            ));
        }
        const KEYS: &[&str] = &[
            "block_count",
            "embedding_length",
            "feed_forward_length",
            "context_length",
            "vocab_size",
            "attention.head_count",
            "attention.head_count_kv",
            "attention.key_length",
            "attention.value_length",
            "attention.key_length_mla",
            "attention.value_length_mla",
            "attention.q_lora_rank",
            "attention.kv_lora_rank",
            "attention.layer_norm_rms_epsilon",
            "attention.causal",
            "rope.dimension_count",
            "rope.freq_base",
            "rope.scaling.type",
            "leading_dense_block_count",
            "expert_count",
            "expert_used_count",
            "expert_feed_forward_length",
            "expert_shared_count",
            "expert_weights_scale",
            "expert_weights_norm",
            "expert_gating_func",
            "expert_group_count",
            "expert_group_used_count",
        ];
        for key in c.metadata.keys().filter(|k| k.starts_with(prefix)) {
            if !KEYS.contains(&key[prefix.len()..].as_ref()) {
                return Err(bad(format!("unimplemented GLM execution metadata {key}")));
            }
        }
        Ok(config)
    }
}

#[derive(Clone, Debug)]
struct Matrix {
    offset: usize,
    bytes: usize,
    width: usize,
    height: usize,
    kind: u32,
}
impl Matrix {
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    fn descriptor(&self) -> crate::gpu::MatrixDescriptor {
        crate::gpu::MatrixDescriptor {
            offset: self.offset,
            kind: self.kind,
            width: self.width,
            height: self.height,
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    fn entire_head_stack(heads: &[Self]) -> Self {
        // Matrix::stack validates a nonempty, homogeneous, contiguous tensor.
        let mut matrix = heads[0].clone();
        matrix.height *= heads.len();
        matrix.bytes *= heads.len();
        matrix
    }

    fn from_tensor(t: &Tensor, width: usize, height: usize) -> io::Result<Self> {
        if t.dimensions != vec![width as u64, height as u64] {
            return Err(bad(format!(
                "tensor {} shape {:?}, expected [{width},{height}]",
                t.name, t.dimensions
            )));
        }
        Self::checked(t, width, height, 1).map(|mut v| {
            v.bytes = t.bytes as usize;
            v
        })
    }
    fn checked(t: &Tensor, width: usize, height: usize, slices: usize) -> io::Result<Self> {
        let bytes = mul(quant::row_bytes(t.kind, width)?, height)?;
        if t.bytes != mul(bytes, slices)? as u64 {
            return Err(bad(format!("tensor {} byte count mismatch", t.name)));
        }
        Ok(Self {
            offset: t
                .offset
                .try_into()
                .map_err(|_| bad("GLM tensor offset overflow"))?,
            bytes,
            width,
            height,
            kind: t.kind,
        })
    }
    fn stack(t: &Tensor, width: usize, height: usize, slices: usize) -> io::Result<Vec<Self>> {
        if t.dimensions != vec![width as u64, height as u64, slices as u64] {
            return Err(bad(format!(
                "tensor {} has unsupported expert/head layout {:?}",
                t.name, t.dimensions
            )));
        }
        let first = Self::checked(t, width, height, slices)?;
        (0..slices)
            .map(|i| {
                let mut m = first.clone();
                m.offset = m
                    .offset
                    .checked_add(mul(i, m.bytes)?)
                    .ok_or_else(|| bad("tensor slice offset overflow"))?;
                Ok(m)
            })
            .collect()
    }
    fn multiply(
        &self,
        model: &Model,
        input: &[f32],
        batch: usize,
        out: &mut [f32],
    ) -> io::Result<()> {
        #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
        if let Some(gpu) = &model.gpu {
            return gpu.multiply(self.descriptor(), &model.weights, input, batch, out);
        }
        model.weights.with_host_matrix(self.offset, self.bytes, |encoded| {
            quant::matmul_batch(self.kind, encoded, self.width, self.height, input, batch, out)
        })
    }
    fn row(&self, weights: &FileWeights, index: usize, out: &mut [f32]) -> io::Result<()> {
        if index >= self.height || out.len() != self.width {
            return Err(bad("GLM embedding index/shape invalid"));
        }
        let stride = quant::row_bytes(self.kind, self.width)?;
        let start = self.offset + index * stride;
        quant::decode_row(self.kind, weights.read_range(start, stride)?.as_ref(), out)
    }
}
struct Ffn {
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}
impl Ffn {
    #[cfg(feature = "gpu-vulkan")]
    fn descriptors(&self) -> [crate::gpu::MatrixDescriptor; 3] {
        [self.gate.descriptor(), self.up.descriptor(), self.down.descriptor()]
    }

    fn forward(&self, model: &Model, input: &[f32], batch: usize) -> io::Result<Vec<f32>> {
        #[cfg(feature = "gpu-vulkan")]
        if let Some(gpu) = model.batched_vulkan() {
            let mut out = zeros(mul(batch, self.down.height)?)?;
            gpu.swiglu(
                self.descriptors(), &model.weights, input, batch, &mut out,
            )?;
            return Ok(out);
        }
        let mut gate = zeros(mul(batch, self.gate.height)?)?;
        let mut up = zeros(gate.len())?;
        self.gate.multiply(model, input, batch, &mut gate)?;
        self.up.multiply(model, input, batch, &mut up)?;
        gate.iter_mut()
            .zip(up)
            .for_each(|(g, u)| *g = (*g / (1. + (-*g).exp())) * u);
        let mut out = zeros(mul(batch, self.down.height)?)?;
        self.down.multiply(model, &gate, batch, &mut out)?;
        Ok(out)
    }
}
enum FeedForward {
    Dense(Ffn),
    Moe {
        router: Matrix,
        bias: Vec<f32>,
        experts: Vec<Ffn>,
        shared: Ffn,
    },
}
struct Layer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_a_norm: Vec<f32>,
    kv_norm: Vec<f32>,
    q_a: Matrix,
    q_b: Matrix,
    kv_a: Matrix,
    k_b: Vec<Matrix>,
    v_b: Vec<Matrix>,
    out: Matrix,
    ffn: FeedForward,
}

impl Layer {
    #[cfg(feature = "gpu-vulkan")]
    fn device_attention(&self) -> crate::gpu::MlaLayer<'_> {
        crate::gpu::MlaLayer {
            matrices: [
                self.q_a.descriptor(), self.q_b.descriptor(), self.kv_a.descriptor(),
                Matrix::entire_head_stack(&self.k_b).descriptor(),
                Matrix::entire_head_stack(&self.v_b).descriptor(), self.out.descriptor(),
            ],
            gains: [&self.attn_norm, &self.q_a_norm, &self.kv_norm],
        }
    }

    fn host_attention(
        &self,
        model: &Model,
        x: &[f32],
        cache: &mut Vec<f32>,
        batch: usize,
        start: usize,
        max_context: usize,
    ) -> io::Result<Vec<f32>> {
        let c = &model.config;
        let norm = norm_batch(x, &self.attn_norm, c.rms_epsilon)?;
        let mut qa = zeros(mul(batch, c.q_rank)?)?;
        self.q_a.multiply(model, &norm, batch, &mut qa)?;
        let qa = norm_batch(&qa, &self.q_a_norm, c.rms_epsilon)?;
        let mut q = zeros(mul(mul(batch, c.head_count)?, c.head_dim)?)?;
        self.q_b.multiply(model, &qa, batch, &mut q)?;
        let mut kv = zeros(mul(batch, c.latent_width())?)?;
        self.kv_a.multiply(model, &norm, batch, &mut kv)?;
        for (b, row) in kv.chunks_exact_mut(c.latent_width()).enumerate() {
            let normalized = norm_batch(&row[..c.kv_rank], &self.kv_norm, c.rms_epsilon)?;
            row[..c.kv_rank].copy_from_slice(&normalized);
            rope(&mut row[c.kv_rank..], start + b, &model.inverse);
        }
        for (b, query) in q.chunks_exact_mut(c.head_count * c.head_dim).enumerate() {
            for head in query.chunks_exact_mut(c.head_dim) {
                rope(
                    &mut head[c.head_dim - c.rope_dim..],
                    start + b,
                    &model.inverse,
                );
            }
        }
        let absorbed = self.absorb_queries(model, &q, batch)?;
        let needed = mul(start + batch, c.latent_width())?;
        let limit = mul(max_context, c.latent_width())?;
        if needed > cache.capacity() {
            let target = cache.capacity().saturating_mul(2).max(needed).min(limit);
            cache
                .try_reserve_exact(target - cache.len())
                .map_err(|_| bad("GLM latent cache allocation failed"))?;
        }
        cache.resize(needed, 0.);
        cache[start * c.latent_width()..].copy_from_slice(&kv);
        let mut context = zeros(mul(mul(batch, c.head_count)?, c.kv_rank)?)?;
        attention_batch(&absorbed, cache, start, batch, c, &mut context)?;
        self.project_attention(model, &context, batch)
    }

    fn absorb_queries(&self, model: &Model, q: &[f32], batch: usize) -> io::Result<Vec<f32>> {
        let c = &model.config;
        let mut absorbed = zeros(mul(mul(batch, c.head_count)?, c.latent_width())?)?;
        let plain = c.head_dim - c.rope_dim;
        #[cfg(feature = "gpu-vulkan")]
        if let Some(gpu) = model.batched_vulkan() {
            let mut non_rotary = zeros(mul(mul(batch, c.head_count)?, c.kv_rank)?)?;
            gpu.project_heads(
                Matrix::entire_head_stack(&self.k_b).descriptor(), c.head_count,
                c.head_dim, None, &model.weights, q, batch, &mut non_rotary,
            )?;
            for ((dst, query), projected) in absorbed.chunks_exact_mut(c.latent_width())
                .zip(q.chunks_exact(c.head_dim)).zip(non_rotary.chunks_exact(c.kv_rank))
            {
                dst[..c.kv_rank].copy_from_slice(projected);
                dst[c.kv_rank..].copy_from_slice(&query[plain..]);
            }
            return Ok(absorbed);
        }
        let mut head_input = zeros(mul(batch, plain)?)?;
        let mut head_output = zeros(mul(batch, c.kv_rank)?)?;
        for head in 0..c.head_count {
            for b in 0..batch {
                let p = (b * c.head_count + head) * c.head_dim;
                head_input[b * plain..(b + 1) * plain].copy_from_slice(&q[p..p + plain]);
            }
            self.k_b[head].multiply(model, &head_input, batch, &mut head_output)?;
            for b in 0..batch {
                let a = (b * c.head_count + head) * c.latent_width();
                absorbed[a..a + c.kv_rank]
                    .copy_from_slice(&head_output[b * c.kv_rank..(b + 1) * c.kv_rank]);
                let p = (b * c.head_count + head) * c.head_dim + plain;
                absorbed[a + c.kv_rank..a + c.latent_width()].copy_from_slice(&q[p..p + c.rope_dim]);
            }
        }
        Ok(absorbed)
    }

    fn project_attention(&self, model: &Model, context: &[f32], batch: usize) -> io::Result<Vec<f32>> {
        let c = &model.config;
        let mut projected = zeros(mul(batch, c.embedding_length)?)?;
        #[cfg(feature = "gpu-vulkan")]
        if let Some(gpu) = model.batched_vulkan() {
            gpu.project_heads(
                Matrix::entire_head_stack(&self.v_b).descriptor(), c.head_count, c.kv_rank,
                Some(self.out.descriptor()), &model.weights, context, batch, &mut projected,
            )?;
            return Ok(projected);
        }
        let mut expanded = zeros(mul(mul(batch, c.head_count)?, c.value_dim)?)?;
        let mut head_input = zeros(mul(batch, c.kv_rank)?)?;
        let mut values = zeros(mul(batch, c.value_dim)?)?;
        for head in 0..c.head_count {
            for b in 0..batch {
                let p = (b * c.head_count + head) * c.kv_rank;
                head_input[b * c.kv_rank..(b + 1) * c.kv_rank]
                    .copy_from_slice(&context[p..p + c.kv_rank]);
            }
            self.v_b[head].multiply(model, &head_input, batch, &mut values)?;
            for b in 0..batch {
                let p = (b * c.head_count + head) * c.value_dim;
                expanded[p..p + c.value_dim]
                    .copy_from_slice(&values[b * c.value_dim..(b + 1) * c.value_dim]);
            }
        }
        self.out.multiply(model, &expanded, batch, &mut projected)?;
        Ok(projected)
    }
}

#[cfg(feature = "gpu-vulkan")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum VulkanOps {
    Matrix,
    Batched,
    Fused,
    Full,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1u64 << 63);
pub struct Model {
    pub catalog: Catalog,
    pub config: Config,
    weights: std::sync::Arc<FileWeights>,
    embeddings: Matrix,
    output: Matrix,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    inverse: Vec<f32>,
    id: u64,
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    gpu: Option<std::sync::Arc<crate::gpu::GpuBackend>>,
    #[cfg(feature = "gpu-vulkan")]
    vulkan_ops: VulkanOps,
}
impl Model {
    pub fn load(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let catalog = gguf::read(BufReader::new(&file))?;
        Self::from_file(file, catalog)
    }

    pub(crate) fn from_file(file: File, catalog: Catalog) -> io::Result<Self> {
        let config = Config::read(&catalog)?;
        let c = &config;
        let end = catalog
            .tensors
            .iter()
            .map(|t| {
                t.offset
                    .checked_add(t.bytes)
                    .ok_or_else(|| bad("GLM payload overflow"))
            })
            .collect::<io::Result<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap_or(0);
        let payload: usize = end
            .try_into()
            .map_err(|_| bad("GLM payload exceeds address space"))?;
        let weights = FileWeights::new(file, catalog.data_offset, payload)?;
        let tensor = |name: &str| {
            catalog
                .tensors
                .iter()
                .find(|t| t.name == name)
                .ok_or_else(|| bad(format!("missing GLM tensor {name}")))
        };
        let matrix = |name: &str, w, h| Matrix::from_tensor(tensor(name)?, w, h);
        let mut used: HashSet<String> = HashSet::new();
        let mut vector = |name: &str, n| -> io::Result<Vec<f32>> {
            let t = tensor(name)?;
            if t.dimensions != vec![n as u64] || t.bytes != quant::row_bytes(t.kind, n)? as u64 {
                return Err(bad(format!("invalid GLM vector {name}")));
            }
            let start: usize = t
                .offset
                .try_into()
                .map_err(|_| bad("vector offset overflow"))?;
            let mut out = zeros(n)?;
            let data = weights.read_range(start, t.bytes as usize)?;
            quant::decode_row(t.kind, data.as_ref(), &mut out)?;
            if out.iter().any(|v| !v.is_finite()) {
                return Err(bad(format!("nonfinite GLM vector {name}")));
            }
            used.insert(name.to_string());
            Ok(out)
        };
        let embeddings = matrix("token_embd.weight", c.embedding_length, c.vocabulary_size)?;
        let output = if catalog.tensors.iter().any(|t| t.name == "output.weight") {
            matrix("output.weight", c.embedding_length, c.vocabulary_size)?
        } else {
            embeddings.clone()
        };
        let output_norm = vector("output_norm.weight", c.embedding_length)?;
        let mut layers = Vec::new();
        for i in 0..c.n_layer {
            let n = |op: &str| format!("blk.{i}.{op}.weight");
            let ffn = if i < c.dense_layers {
                FeedForward::Dense(Ffn {
                    gate: matrix(&n("ffn_gate"), c.embedding_length, c.feed_forward_length)?,
                    up: matrix(&n("ffn_up"), c.embedding_length, c.feed_forward_length)?,
                    down: matrix(&n("ffn_down"), c.feed_forward_length, c.embedding_length)?,
                })
            } else {
                let gates = Matrix::stack(
                    tensor(&n("ffn_gate_exps"))?,
                    c.embedding_length,
                    c.expert_width,
                    c.expert_count,
                )?;
                let ups = Matrix::stack(
                    tensor(&n("ffn_up_exps"))?,
                    c.embedding_length,
                    c.expert_width,
                    c.expert_count,
                )?;
                let downs = Matrix::stack(
                    tensor(&n("ffn_down_exps"))?,
                    c.expert_width,
                    c.embedding_length,
                    c.expert_count,
                )?;
                let bias_name = format!("blk.{i}.exp_probs_b.bias");
                let bias = if catalog.tensors.iter().any(|t| t.name == bias_name) {
                    vector(&bias_name, c.expert_count)?
                } else {
                    zeros(c.expert_count)?
                };
                let shared_width = mul(c.expert_width, c.shared_experts)?;
                FeedForward::Moe {
                    router: matrix(&n("ffn_gate_inp"), c.embedding_length, c.expert_count)?,
                    bias,
                    experts: gates
                        .into_iter()
                        .zip(ups)
                        .zip(downs)
                        .map(|((gate, up), down)| Ffn { gate, up, down })
                        .collect(),
                    shared: Ffn {
                        gate: matrix(&n("ffn_gate_shexp"), c.embedding_length, shared_width)?,
                        up: matrix(&n("ffn_up_shexp"), c.embedding_length, shared_width)?,
                        down: matrix(&n("ffn_down_shexp"), shared_width, c.embedding_length)?,
                    },
                }
            };
            layers.push(Layer {
                attn_norm: vector(&n("attn_norm"), c.embedding_length)?,
                ffn_norm: vector(&n("ffn_norm"), c.embedding_length)?,
                q_a_norm: vector(&n("attn_q_a_norm"), c.q_rank)?,
                kv_norm: vector(&n("attn_kv_a_norm"), c.kv_rank)?,
                q_a: matrix(&n("attn_q_a"), c.embedding_length, c.q_rank)?,
                q_b: matrix(&n("attn_q_b"), c.q_rank, mul(c.head_count, c.head_dim)?)?,
                kv_a: matrix(&n("attn_kv_a_mqa"), c.embedding_length, c.latent_width())?,
                k_b: Matrix::stack(
                    tensor(&n("attn_k_b"))?,
                    c.head_dim - c.rope_dim,
                    c.kv_rank,
                    c.head_count,
                )?,
                v_b: Matrix::stack(
                    tensor(&n("attn_v_b"))?,
                    c.kv_rank,
                    c.value_dim,
                    c.head_count,
                )?,
                out: matrix(
                    &n("attn_output"),
                    mul(c.head_count, c.value_dim)?,
                    c.embedding_length,
                )?,
                ffn,
            });
        }
        used.insert("token_embd.weight".into());
        if catalog.tensors.iter().any(|t| t.name == "output.weight") {
            used.insert("output.weight".into());
        }
        for (i, layer) in layers.iter().enumerate() {
            let mut ops = vec![
                "attn_q_a",
                "attn_q_b",
                "attn_kv_a_mqa",
                "attn_k_b",
                "attn_v_b",
                "attn_output",
            ];
            match &layer.ffn {
                FeedForward::Dense(_) => ops.extend(["ffn_gate", "ffn_up", "ffn_down"]),
                FeedForward::Moe { .. } => ops.extend([
                    "ffn_gate_inp",
                    "ffn_gate_exps",
                    "ffn_up_exps",
                    "ffn_down_exps",
                    "ffn_gate_shexp",
                    "ffn_up_shexp",
                    "ffn_down_shexp",
                ]),
            };
            for op in ops {
                used.insert(format!("blk.{i}.{op}.weight"));
            }
        }
        if let Some(t) = catalog.tensors.iter().find(|t| !used.contains(&t.name)) {
            return Err(bad(format!("unimplemented GLM tensor {}", t.name)));
        }
        let theta = c.rope_base.powf(-2. / c.rope_dim as f32);
        let mut freq = 1.;
        let inverse = (0..c.rope_dim / 2)
            .map(|_| {
                let value = freq;
                freq *= theta;
                value
            })
            .collect();
        Ok(Self {
            catalog,
            config,
            weights: std::sync::Arc::new(weights),
            embeddings,
            output,
            output_norm,
            layers,
            inverse,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
            gpu: None,
            #[cfg(feature = "gpu-vulkan")]
            vulkan_ops: VulkanOps::Batched,
        })
    }
    pub(crate) fn identity(&self) -> u64 {
        self.id
    }
    pub fn context_length(&self) -> usize {
        self.config.context_length
    }
    pub fn vocabulary_size(&self) -> usize {
        self.config.vocabulary_size
    }
    pub fn encoded_weight_bytes(&self) -> u64 {
        self.catalog.weight_bytes
    }
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    pub fn set_gpu(&mut self, gpu: std::sync::Arc<crate::gpu::GpuBackend>) {
        #[cfg(feature = "gpu-vulkan")]
        if self.vulkan_ops == VulkanOps::Full {
            self.vulkan_ops = VulkanOps::Batched;
        }
        self.gpu = Some(gpu);
    }

    #[cfg(feature = "gpu-vulkan")]
    pub fn set_vulkan_batched(&mut self, enabled: bool) {
        self.vulkan_ops = if enabled { VulkanOps::Batched } else { VulkanOps::Matrix };
    }

    #[cfg(feature = "gpu-vulkan")]
    pub fn batched_vulkan(&self) -> Option<&crate::gpu::VulkanBackend> {
        match (self.vulkan_ops, self.gpu.as_deref()) {
            (VulkanOps::Batched | VulkanOps::Fused, Some(crate::gpu::GpuBackend::Vulkan(gpu))) => Some(gpu),
            _ => None,
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    pub fn set_vulkan_fused(&mut self) -> io::Result<()> {
        let Some(crate::gpu::GpuBackend::Vulkan(_)) = self.gpu.as_deref() else {
            return Err(bad("fused GLM attention requires a Vulkan device"));
        };
        if self.config.kv_rank > 1024 || self.config.latent_width() > 2048 {
            return Err(bad("checkpoint dimensions exceed the fused Vulkan attention kernel"));
        }
        self.vulkan_ops = VulkanOps::Fused;
        Ok(())
    }

    #[cfg(feature = "gpu-vulkan")]
    pub fn fused_vulkan(&self) -> Option<&crate::gpu::VulkanBackend> {
        if self.vulkan_ops == VulkanOps::Fused {
            self.batched_vulkan()
        } else {
            None
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    pub fn full_vulkan(&self) -> Option<&crate::gpu::VulkanBackend> {
        match (self.vulkan_ops, self.gpu.as_deref()) {
            (VulkanOps::Full, Some(crate::gpu::GpuBackend::Vulkan(gpu))) => Some(gpu),
            _ => None,
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    pub fn set_vulkan_full(&mut self, max_context: usize) -> io::Result<()> {
        self.set_vulkan_full_with_shared(max_context, None)
    }

    #[cfg(feature = "gpu-vulkan")]
    pub fn set_vulkan_full_with_shared(&mut self, max_context: usize, host_budget: Option<u64>) -> io::Result<()> {
        self.set_vulkan_full_weight_placement(max_context, host_budget, false)
    }

    /// Prefer expert gate/up banks first. Presets can also place other immutable
    /// weight matrices in the mapped heap until the selected budget is reached.
    #[cfg(feature = "gpu-vulkan")]
    pub fn set_vulkan_full_weight_placement(&mut self, max_context: usize, host_budget: Option<u64>,
                                             include_other_weights: bool) -> io::Result<()> {
        use crate::gpu::{FullFfn, FullLayer};
        let Some(crate::gpu::GpuBackend::Vulkan(gpu)) = self.gpu.as_deref() else {
            return Err(bad("full GLM requires a Vulkan device"));
        };
        let layers = self.layers.iter().map(|layer| {
            let ffn = match &layer.ffn {
                FeedForward::Dense(ffn) => FullFfn::Dense(ffn.descriptors()),
                FeedForward::Moe { router, bias, experts, shared } => {
                    // The loader validated the rank-three expert tensors;
                    // extend each first expert view to span its whole bank.
                    let mut banks = experts[0].descriptors();
                    for bank in &mut banks {
                        bank.height = mul(bank.height, experts.len())?;
                    }
                    FullFfn::Routed { router: router.descriptor(), shared: shared.descriptors(), banks, bias }
                }
            };
            Ok(FullLayer { attention: layer.device_attention(), ffn_gain: &layer.ffn_norm, ffn })
        }).collect::<io::Result<_>>()?;
        gpu.prepare_full(&self.config, max_context, layers, self.embeddings.descriptor(),
            self.output.descriptor(), &self.output_norm, &self.inverse, &self.weights, host_budget, include_other_weights)?;
        self.vulkan_ops = VulkanOps::Full;
        Ok(())
    }

    #[cfg(feature = "gpu-vulkan")]
    pub fn set_vulkan_memory_target(&self, bytes: u64) -> io::Result<()> {
        let Some(crate::gpu::GpuBackend::Vulkan(gpu)) = self.gpu.as_deref() else {
            return Err(bad("GPU VRAM target requires a Vulkan device"));
        };
        gpu.set_memory_target(bytes)
    }

    #[cfg(feature = "gpu-vulkan")]
    pub fn supports_vulkan_shared_weights(&self) -> io::Result<bool> {
        match self.gpu.as_deref() {
            Some(crate::gpu::GpuBackend::Vulkan(gpu)) => gpu.supports_host_weights(),
            _ => Ok(false),
        }
    }

    /// Select routed gate and up matrices for host-mappable Vulkan storage.
    /// Select across layers so smaller budgets still cover the whole network.
    #[cfg(feature = "gpu-vulkan")]
    pub fn set_vulkan_host_expert_budget(&self, budget: u64) -> io::Result<(usize, u64)> {
        let Some(crate::gpu::GpuBackend::Vulkan(gpu)) = self.gpu.as_deref() else {
            return Err(bad("host expert placement requires a Vulkan device"));
        };
        let mut chosen = Vec::new();
        let mut bytes = 0u64;
        for expert in 0..self.config.expert_count {
            for layer in &self.layers {
                let FeedForward::Moe { experts, .. } = &layer.ffn else {
                    continue;
                };
                let ffn = &experts[expert];
                let next = bytes
                    .checked_add(ffn.gate.bytes as u64)
                    .and_then(|value| value.checked_add(ffn.up.bytes as u64))
                    .ok_or_else(|| bad("host expert placement size overflow"))?;
                if next <= budget {
                    chosen.extend([ffn.gate.descriptor(), ffn.up.descriptor()]);
                    bytes = next;
                }
            }
        }
        gpu.place_host_weights(&chosen, budget)?;
        Ok((chosen.len() / 2, bytes))
    }

    fn compute_matrices(&self) -> Vec<Matrix> {
        fn add_ffn(out: &mut Vec<Matrix>, ffn: &Ffn) {
            out.extend([ffn.gate.clone(), ffn.up.clone(), ffn.down.clone()]);
        }
        let mut matrices = vec![self.output.clone()];
        #[cfg(feature = "gpu-vulkan")]
        let grouped = self.batched_vulkan().is_some();
        #[cfg(not(feature = "gpu-vulkan"))]
        let grouped = false;
        for layer in &self.layers {
            matrices.extend([&layer.q_a, &layer.q_b, &layer.kv_a, &layer.out].into_iter().cloned());
            if !grouped {
                matrices.extend(layer.k_b.iter().cloned());
                matrices.extend(layer.v_b.iter().cloned());
            }
            #[cfg(feature = "gpu-vulkan")]
            if grouped {
                matrices.push(Matrix::entire_head_stack(&layer.k_b));
                matrices.push(Matrix::entire_head_stack(&layer.v_b));
            }
            match &layer.ffn {
                FeedForward::Dense(ffn) => add_ffn(&mut matrices, ffn),
                FeedForward::Moe {
                    router,
                    experts,
                    shared,
                    ..
                } => {
                    matrices.push(router.clone());
                    add_ffn(&mut matrices, shared);
                    for expert in experts {
                        add_ffn(&mut matrices, expert);
                    }
                }
            }
        }
        matrices
    }
    pub fn compute_matrix_inventory(&self) -> Vec<MatrixView> {
        self.compute_matrices()
            .into_iter()
            .map(|m| MatrixView {
                offset: m.offset,
                encoded_bytes: m.bytes,
                width: m.width,
                height: m.height,
                kind: m.kind,
            })
            .collect()
    }
    /// Upload every eligible expert, including experts absent from a warmup's
    /// routes. A resident benchmark can call this before starting measurement;
    /// an active expert cache is never reported as the complete model.
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    pub fn prepare_gpu(&self) -> io::Result<()> {
        #[cfg(feature = "gpu-vulkan")]
        if self.full_vulkan().is_some() {
            return Ok(());
        }
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| bad("no GLM GPU backend selected"))?;
        gpu.preload(self.compute_matrices().into_iter().map(|m| m.descriptor()), &self.weights)
    }
    pub fn new_session(&self, max_context: usize) -> io::Result<Session> {
        if max_context == 0 || max_context > self.context_length() {
            return Err(bad("GLM session context exceeds model context"));
        }
        mul(
            mul(
                mul(max_context, self.config.latent_width())?,
                self.config.n_layer,
            )?,
            4,
        )?;
        #[cfg(feature = "gpu-vulkan")]
        let device_latent = self.fused_vulkan().map(|gpu| {
            (0..self.config.n_layer).map(|_| gpu.new_mla_cache()).collect()
        });
        #[cfg(feature = "gpu-vulkan")]
        let full = self.full_vulkan().map(|gpu| gpu.new_full_session(max_context)).transpose()?;
        #[cfg(feature = "gpu-vulkan")]
        let host_layers = if device_latent.is_some() || full.is_some() { 0 } else { self.config.n_layer };
        #[cfg(not(feature = "gpu-vulkan"))]
        let host_layers = self.config.n_layer;
        let latent = (0..host_layers).map(|_| Vec::new()).collect();
        Ok(Session {
            model_id: self.id,
            max_context,
            position: 0,
            latent_width: self.config.latent_width(),
            valid: true,
            latent,
            #[cfg(feature = "gpu-vulkan")]
            device_latent,
            #[cfg(feature = "gpu-vulkan")]
            full,
            last: zeros(self.config.embedding_length)?,
            logits: zeros(self.vocabulary_size())?,
        })
    }
}

pub struct Session {
    model_id: u64,
    max_context: usize,
    position: usize,
    latent_width: usize,
    valid: bool,
    latent: Vec<Vec<f32>>,
    #[cfg(feature = "gpu-vulkan")]
    device_latent: Option<Vec<crate::gpu::MlaCache>>,
    #[cfg(feature = "gpu-vulkan")]
    full: Option<crate::gpu::FullSession>,
    last: Vec<f32>,
    logits: Vec<f32>,
}

#[cfg(feature = "gpu-vulkan")]
enum FullRequest {
    Prefill,
    Embedding,
    Logits { embedding: bool },
    CompactLogits(f32),
    Greedy,
}

impl Session {
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn last_embedding(&self) -> &[f32] {
        &self.last
    }
    pub fn kv_capacity_bytes(&self) -> usize {
        self.latent.iter().map(|v| v.capacity() * 4).sum()
    }
    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn reserve_guest(&mut self, model: &Model, prompt_batch: usize) -> io::Result<bool> {
        match (model.full_vulkan(), &mut self.full) {
            (Some(gpu), Some(session)) => gpu.reserve_full_guest(session, self.max_context, prompt_batch),
            _ => Ok(self.device_latent.is_none()),
        }
    }
    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn reserve_prefill(
        &mut self, model: &Model, prompt: usize, capacity: usize, batch: usize,
    ) -> io::Result<()> {
        if let (Some(gpu), Some(full)) = (model.full_vulkan(), &mut self.full) {
            gpu.reserve_full_prefill(full, self.position, prompt, capacity, self.max_context, batch)?;
        }
        Ok(())
    }
    #[cfg(feature = "gpu-vulkan")]
    pub fn device_kv_capacity_bytes(&self) -> usize {
        self.device_latent.iter().flatten().map(crate::gpu::MlaCache::bytes).sum::<usize>()
            .saturating_add(self.full.as_ref().map_or(0, crate::gpu::FullSession::kv_bytes))
    }
    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn device_kv_row_bytes(&self, model: &Model) -> usize {
        let c = &model.config;
        if self.full.is_some() || self.device_latent.is_some() {
            c.n_layer * crate::gpu::VulkanBackend::mla_kv_row_bytes(c.kv_rank, c.rope_dim)
        } else {
            0
        }
    }
    pub(crate) fn copy_prefix(
        &mut self, _model: &Model, source: &Self, positions: usize, capacity: usize,
    ) -> io::Result<()> {
        if self.model_id != source.model_id || self.position != 0 || !source.valid
            || positions > source.position || capacity < positions || capacity > self.max_context
        {
            return Err(bad("invalid GLM KV prefix copy"));
        }
        #[cfg(feature = "gpu-vulkan")]
        {
            if let (Some(gpu), Some(from), Some(to)) = (_model.full_vulkan(), &source.full, &mut self.full) {
                let capacity = capacity.next_multiple_of(64).min(self.max_context);
                gpu.copy_full_prefix(from, to, positions, capacity)?;
                self.position = positions;
                return Ok(());
            }
            if let (Some(gpu), Some(from), Some(to)) =
                (_model.fused_vulkan(), &source.device_latent, &mut self.device_latent)
            {
                gpu.copy_mla_prefix(from, to, positions, capacity)?;
                self.position = positions;
                return Ok(());
            }
            if source.full.is_some() || self.full.is_some()
                || source.device_latent.is_some() || self.device_latent.is_some()
            {
                return Err(bad("GLM KV prefix copy requires matching backends"));
            }
        }
        let len = mul(positions, self.latent_width)?;
        let capacity = mul(capacity, self.latent_width)?;
        for (to, from) in self.latent.iter_mut().zip(&source.latent) {
            to.try_reserve_exact(capacity).map_err(|_| bad("GLM KV prefix allocation failed"))?;
            to.extend_from_slice(&from[..len]);
        }
        self.position = positions;
        Ok(())
    }
    pub fn truncate(&mut self, position: usize) -> io::Result<()> {
        if !self.valid || position > self.position {
            return Err(bad(
                "cannot rewind invalid GLM session or beyond evaluated positions",
            ));
        }
        for cache in &mut self.latent {
            cache.truncate(mul(position, self.latent_width)?);
        }
        #[cfg(feature = "gpu-vulkan")]
        if let Some(full) = &mut self.full {
            full.rewind();
        }
        self.position = position;
        self.last.fill(0.);
        self.logits.fill(0.);
        Ok(())
    }
    pub fn eval(&mut self, model: &Model, token: u32) -> io::Result<&[f32]> {
        self.eval_logits(model, token).map(|logits| &*logits)
    }

    pub(crate) fn eval_logits(&mut self, model: &Model, token: u32) -> io::Result<&mut [f32]> {
        #[cfg(feature = "gpu-vulkan")]
        if model.full_vulkan().is_some() {
            self.forward_full(model, &[token], FullRequest::Logits { embedding: true })?;
            return Ok(&mut self.logits);
        }
        self.forward_batch(model, &[token])?;
        model
            .output
            .multiply(model, &self.last, 1, &mut self.logits)?;
        if self.logits.iter().any(|x| !x.is_finite()) {
            return Err(bad("nonfinite GLM logits"));
        }
        Ok(&mut self.logits)
    }
    pub fn eval_no_logits(&mut self, model: &Model, token: u32) -> io::Result<()> {
        self.prefill_no_logits(model, &[token])
    }
    /// Layer-major matrix products. Tokens selecting the same expert share one
    /// encoded expert read/GEMM, while each token retains its own routing weights.
    pub fn prefill_no_logits(&mut self, model: &Model, tokens: &[u32]) -> io::Result<()> {
        self.check(model, tokens)?;
        #[cfg(feature = "gpu-vulkan")]
        if model.full_vulkan().is_some() {
            let mut batches = tokens.chunks(128).peekable();
            while let Some(batch) = batches.next() {
                let request = if batches.peek().is_none() { FullRequest::Embedding } else { FullRequest::Prefill };
                self.forward_full(model, batch, request)?;
            }
            return Ok(());
        }
        // Bound temporary activations independently of the declared context.
        // The runtime can choose any smaller request batch; 128 still gives
        // repeated routes enough rows to reuse each encoded expert in GEMM.
        for batch in tokens.chunks(128) {
            self.forward_batch(model, batch)?;
        }
        Ok(())
    }

    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn prefill_for_generation(&mut self, model: &Model, tokens: &[u32]) -> io::Result<()> {
        self.check(model, tokens)?;
        for batch in tokens.chunks(FULL_PREFILL_BATCH_LIMIT) {
            self.forward_full(model, batch, FullRequest::Prefill)?;
        }
        Ok(())
    }

    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn eval_full(
        &mut self,
        model: &Model,
        tokens: &[u32],
        greedy: bool,
    ) -> io::Result<crate::engine::GenerationStep<'_>> {
        if greedy {
            let token = self.forward_full(model, tokens, FullRequest::Greedy)?;
            return Ok(crate::engine::GenerationStep::Greedy(token));
        }
        self.forward_full(model, tokens, FullRequest::Logits { embedding: false })?;
        Ok(crate::engine::GenerationStep::Logits(&mut self.logits))
    }

    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn eval_full_compact(
        &mut self, model: &Model, tokens: &[u32], temperature: f32,
    ) -> io::Result<crate::engine::GenerationStep<'_>> {
        if self.full.as_ref().is_some_and(|session| !session.compact_logits_allowed(self.position)) {
            return self.eval_full(model, tokens, false);
        }
        self.forward_full(model, tokens, FullRequest::CompactLogits(temperature))?;
        Ok(crate::engine::GenerationStep::Logits(&mut self.logits))
    }

    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn eval_full_burst(
        &mut self,
        model: &Model,
        input: u32,
        predictions: &mut [u32],
    ) -> io::Result<usize> {
        self.check(model, &[input])?;
        let gpu = model.full_vulkan().ok_or_else(|| bad("GLM full mode is not enabled"))?;
        let session = self.full.as_mut().ok_or_else(|| bad("GLM full mode requires a fresh session"))?;
        self.valid = false;
        let count = gpu.run_full_greedy_burst(
            session, self.position, self.max_context, input, predictions,
        )?;
        self.position += count;
        self.valid = true;
        Ok(count)
    }

    #[cfg(feature = "gpu-vulkan")]
    fn forward_full(&mut self, model: &Model, tokens: &[u32], request: FullRequest) -> io::Result<u32> {
        use crate::gpu::FullOutput;
        self.check(model, tokens)?;
        let gpu = model.full_vulkan().ok_or_else(|| bad("GLM full mode is not enabled"))?;
        let session = self.full.as_mut().ok_or_else(|| bad("GLM full mode requires a fresh session"))?;
        let mut selected = 0;
        let output = match request {
            FullRequest::Prefill => FullOutput::None,
            FullRequest::Embedding => FullOutput::Embedding(&mut self.last),
            FullRequest::Logits { embedding } => {
                FullOutput::Logits(&mut self.logits, embedding.then_some(&mut self.last))
            }
            FullRequest::CompactLogits(temperature) => FullOutput::CompactLogits(&mut self.logits, temperature),
            FullRequest::Greedy => FullOutput::Greedy(&mut selected),
        };
        self.valid = false;
        gpu.run_full(session, self.position, self.max_context, tokens, output)?;
        if matches!(request, FullRequest::Logits { .. }) && self.logits.iter().any(|x| !x.is_finite()) {
            return Err(bad("nonfinite GLM logits"));
        }
        self.position += tokens.len();
        self.valid = true;
        Ok(selected)
    }
    fn check(&self, model: &Model, tokens: &[u32]) -> io::Result<()> {
        if !self.valid {
            return Err(bad("GLM session invalidated by an earlier forward failure"));
        }
        if self.model_id != model.id {
            return Err(bad("GLM session belongs to another model"));
        }
        #[cfg(feature = "gpu-vulkan")]
        if self.device_latent.is_some() != model.fused_vulkan().is_some() {
            return Err(bad("changing GLM attention modes requires a fresh session"));
        }
        #[cfg(feature = "gpu-vulkan")]
        if self.full.is_some() != model.full_vulkan().is_some() {
            return Err(bad("changing GLM GPU residency requires a fresh session"));
        }
        if self
            .position
            .checked_add(tokens.len())
            .is_none_or(|n| n > self.max_context)
        {
            return Err(bad("GLM session context capacity exceeded"));
        }
        if tokens
            .iter()
            .any(|t| *t as usize >= model.vocabulary_size())
        {
            return Err(bad("GLM token exceeds vocabulary"));
        }
        Ok(())
    }
    fn forward_batch(&mut self, model: &Model, tokens: &[u32]) -> io::Result<()> {
        self.check(model, tokens)?;
        if tokens.is_empty() {
            return Ok(());
        }
        let c = &model.config;
        let batch = tokens.len();
        let emb = c.embedding_length;
        let start = self.position;
        let mut x = zeros(mul(batch, emb)?)?;
        for (token, row) in tokens.iter().zip(x.chunks_exact_mut(emb)) {
            model.embeddings.row(&model.weights, *token as usize, row)?;
        }
        #[cfg(feature = "gpu-vulkan")]
        let device_attention = model.fused_vulkan();
        #[cfg(feature = "gpu-vulkan")]
        let mut factors = Vec::new();
        #[cfg(feature = "gpu-vulkan")]
        if device_attention.is_some() {
            factors = zeros(mul(batch, c.rope_dim)?)?;
            for (b, row) in factors.chunks_exact_mut(c.rope_dim).enumerate() {
                for (pair, freq) in row.chunks_exact_mut(2).zip(&model.inverse) {
                    let (sine, cosine) = ((start + b) as f32 * freq).sin_cos();
                    pair.copy_from_slice(&[cosine, sine]);
                }
            }
        }
        // Incomplete layer writes must never become a reusable prefix.
        self.valid = false;
        for (index, layer) in model.layers.iter().enumerate() {
            #[cfg(feature = "gpu-vulkan")]
            let (projected, routed_inputs) = if let Some(gpu) = device_attention {
                use crate::gpu::{MlaRouter, MlaStep};
                let cache =
                    &mut self.device_latent.as_mut().expect("GPU attention session")[index];
                let mut projected = zeros(mul(batch, emb)?)?;
                let mut prepared = match &layer.ffn {
                    FeedForward::Moe { router, .. } if batch == 1 => {
                        Some((router.descriptor(), zeros(emb)?, zeros(c.expert_count)?))
                    }
                    _ => None,
                };
                let router =
                    prepared
                        .as_mut()
                        .map(|(matrix, normalized, logits)| MlaRouter {
                            matrix: *matrix,
                            gain: &layer.ffn_norm,
                            normalized,
                            logits,
                        });
                let routed = gpu.mla(
                    layer.device_attention(),
                    MlaStep {
                        batch,
                        heads: c.head_count,
                        head_dim: c.head_dim,
                        rank: c.kv_rank,
                        rope_dim: c.rope_dim,
                        start,
                        max_context: self.max_context,
                        epsilon: c.rms_epsilon,
                        factors: &factors,
                    },
                    &model.weights,
                    cache,
                    &x,
                    &mut projected,
                    router,
                )?;
                let routed_inputs = prepared
                    .filter(|_| routed)
                    .map(|(_, norm, logits)| (norm, logits));
                (projected, routed_inputs)
            } else {
                let projected = layer.host_attention(
                    model, &x, &mut self.latent[index], batch, start, self.max_context,
                )?;
                (projected, None)
            };
            #[cfg(not(feature = "gpu-vulkan"))]
            let (projected, routed_inputs) = (
                layer.host_attention(model, &x, &mut self.latent[index], batch, start, self.max_context)?,
                None,
            );
            x.iter_mut().zip(projected).for_each(|(x, p)| *x += p);
            let ffn = match &layer.ffn {
                FeedForward::Dense(dense) => {
                    let norm = norm_batch(&x, &layer.ffn_norm, c.rms_epsilon)?;
                    dense.forward(model, &norm, batch)?
                }
                FeedForward::Moe {
                    router,
                    bias,
                    experts,
                    shared,
                } => {
                    let (norm, logits) = if let Some(inputs) = routed_inputs {
                        inputs
                    } else {
                        let norm = norm_batch(&x, &layer.ffn_norm, c.rms_epsilon)?;
                        let mut logits = zeros(mul(batch, c.expert_count)?)?;
                        router.multiply(model, &norm, batch, &mut logits)?;
                        (norm, logits)
                    };
                    let mut groups = vec![Vec::<(usize, f32)>::new(); c.expert_count];
                    for (b, row) in logits.chunks_exact(c.expert_count).enumerate() {
                        for (expert, weight) in route(
                            row,
                            bias,
                            c.experts_used,
                            c.expert_weights_norm,
                            c.expert_weight_scale,
                        )? {
                            groups[expert].push((b, weight));
                        }
                    }
                    routed_ffn(model, shared, experts, &groups, &norm, batch)?
                }
            };
            x.iter_mut().zip(ffn).for_each(|(x, f)| *x += f);
        }
        cpu::rms_norm(
            &x[(batch - 1) * emb..],
            &model.output_norm,
            c.rms_epsilon,
            &mut self.last,
        )?;
        if self.last.iter().any(|v| !v.is_finite()) {
            return Err(bad("nonfinite GLM hidden state"));
        }
        self.position += batch;
        self.valid = true;
        Ok(())
    }
}
fn gather_expert(norm: &[f32], group: &[(usize, f32)], width: usize, out: &mut [f32]) {
    for ((token, _), dst) in group.iter().zip(out.chunks_exact_mut(width)) {
        dst.copy_from_slice(&norm[token * width..(token + 1) * width]);
    }
}

fn add_expert(result: &mut [f32], group: &[(usize, f32)], width: usize, output: &[f32]) {
    for ((token, weight), src) in group.iter().zip(output.chunks_exact(width)) {
        let dst = &mut result[token * width..(token + 1) * width];
        for (dst, value) in dst.iter_mut().zip(src) {
            *dst += weight * value;
        }
    }
}

fn routed_ffn(
    model: &Model,
    shared: &Ffn,
    experts: &[Ffn],
    groups: &[Vec<(usize, f32)>],
    norm: &[f32],
    batch: usize,
) -> io::Result<Vec<f32>> {
    let width = model.config.embedding_length;
    let active = experts
        .iter()
        .zip(groups)
        .filter(|(_, group)| !group.is_empty());
    #[cfg(feature = "gpu-vulkan")]
    if let Some(gpu) = model.batched_vulkan() {
        let mut matrices = vec![shared.descriptors()];
        let mut batches = vec![batch];
        let mut values = norm.len();
        for (expert, group) in active.clone() {
            matrices.push(expert.descriptors());
            batches.push(group.len());
            values = values
                .checked_add(mul(group.len(), width)?)
                .ok_or_else(|| bad("grouped GLM activation size overflow"))?;
        }
        if model.fused_vulkan().is_some() {
            let routes = active.clone().map(|(_, group)| group.as_slice()).collect::<Vec<_>>();
            let mut output = zeros(norm.len())?;
            if gpu.try_swiglu_routed(&matrices, &model.weights, &batches, &routes, norm, &mut output)? {
                return Ok(output);
            }
        }
        let mut input = zeros(values)?;
        input[..norm.len()].copy_from_slice(norm);
        let mut cursor = norm.len();
        for (_, group) in active.clone() {
            let end = cursor + group.len() * width;
            gather_expert(norm, group, width, &mut input[cursor..end]);
            cursor = end;
        }
        let mut output = zeros(values)?;
        gpu.swiglu_groups(&matrices, &model.weights, &batches, &input, &mut output)?;
        let (combined, routed) = output.split_at_mut(norm.len());
        let mut cursor = 0;
        for (_, group) in active {
            let end = cursor + group.len() * width;
            add_expert(combined, group, width, &routed[cursor..end]);
            cursor = end;
        }
        output.truncate(norm.len());
        return Ok(output);
    }

    let mut result = shared.forward(model, norm, batch)?;
    for (expert, group) in active {
        let mut gathered = zeros(mul(group.len(), width)?)?;
        gather_expert(norm, group, width, &mut gathered);
        let output = expert.forward(model, &gathered, group.len())?;
        add_expert(&mut result, group, width, &output);
    }
    Ok(result)
}

fn norm_batch(input: &[f32], gain: &[f32], epsilon: f32) -> io::Result<Vec<f32>> {
    if gain.is_empty() || input.len() % gain.len() != 0 {
        return Err(bad("GLM normalization shape mismatch"));
    }
    let mut out = zeros(input.len())?;
    for (x, y) in input
        .chunks_exact(gain.len())
        .zip(out.chunks_exact_mut(gain.len()))
    {
        cpu::rms_norm(x, gain, epsilon, y)?;
    }
    Ok(out)
}
fn rope(values: &mut [f32], position: usize, inverse: &[f32]) {
    for (pair, freq) in values.chunks_exact_mut(2).zip(inverse) {
        let (sin, cos) = (position as f32 * freq).sin_cos();
        let (a, b) = (pair[0], pair[1]);
        pair[0] = a * cos - b * sin;
        pair[1] = a * sin + b * cos;
    }
}
/// Top-k selection uses corrected probabilities; the mixture uses the original
/// sigmoid probabilities. Bias is never included in the output weights.
pub(crate) fn route(
    logits: &[f32],
    bias: &[f32],
    topk: usize,
    normalize: bool,
    scale: f32,
) -> io::Result<Vec<(usize, f32)>> {
    if logits.len() != bias.len()
        || topk == 0
        || topk > logits.len()
        || !scale.is_finite()
        || scale <= 0.
        || logits.iter().chain(bias).any(|v| !v.is_finite())
    {
        return Err(bad("invalid GLM router parameters"));
    }
    let probs: Vec<f32> = logits.iter().map(|x| 1. / (1. + (-x).exp())).collect();
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    let compare = |&a: &usize, &b: &usize| {
        (probs[b] + bias[b])
            .total_cmp(&(probs[a] + bias[a]))
            .then(a.cmp(&b))
    };
    if topk < ids.len() {
        ids.select_nth_unstable_by(topk, compare);
        ids.truncate(topk);
    }
    ids.sort_unstable_by(compare);
    let sum = if normalize {
        ids.iter()
            .map(|i| probs[*i])
            .sum::<f32>()
            .max(6.103515625e-5)
    } else {
        1.
    };
    Ok(ids
        .into_iter()
        .map(|i| (i, probs[i] / sum * scale))
        .collect())
}
fn attention_batch(
    q: &[f32],
    latent: &[f32],
    start: usize,
    batch: usize,
    c: &Config,
    out: &mut [f32],
) -> io::Result<()> {
    let width = c.latent_width();
    let rows = mul(batch, c.head_count)?;
    let keys = start
        .checked_add(batch)
        .ok_or_else(|| bad("GLM attention position overflow"))?;
    if q.len() != mul(rows, width)?
        || latent.len() != mul(keys, width)?
        || out.len() != mul(rows, c.kv_rank)?
    {
        return Err(bad("GLM attention shape mismatch"));
    }
    if keys < 64 || rows < 4 {
        attention_scalar(q, latent, start, c, out)
    } else {
        attention_tiled(q, latent, start, c, out)
    }
}

// One latent row is shared across a tile of queries. Each dot and its
// softmax preserve the scalar accumulation order.
fn attention_tiled(
    q: &[f32],
    latent: &[f32],
    start: usize,
    c: &Config,
    out: &mut [f32],
) -> io::Result<()> {
    const QUERIES: usize = 8;
    let width = c.latent_width();
    let rank = c.kv_rank;
    let scale = (c.head_dim as f32).sqrt().recip();
    out.par_chunks_mut(mul(QUERIES, rank)?)
        .enumerate()
        .try_for_each_init(
            || {
                (
                    Vec::<[f32; QUERIES]>::new(),
                    Vec::<[f32; QUERIES]>::new(),
                    Vec::<f32>::new(),
                )
            },
            |(columns, scores, row_scores), (tile, out)| {
                let first = tile * QUERIES;
                let queries = out.len() / rank;
                let query = &q[first * width..(first + queries) * width];
                let keys = start + (first + queries - 1) / c.head_count + 1;
                columns
                    .try_reserve(width.saturating_sub(columns.len()))
                    .map_err(|_| bad("GLM attention query allocation failed"))?;
                scores
                    .try_reserve(keys.saturating_sub(scores.len()))
                    .map_err(|_| bad("GLM attention score allocation failed"))?;
                row_scores
                    .try_reserve(keys.saturating_sub(row_scores.len()))
                    .map_err(|_| bad("GLM attention row allocation failed"))?;
                columns.resize(width, [0.; QUERIES]);
                scores.resize(keys, [0.; QUERIES]);
                row_scores.resize(keys, 0.);
                for (column, transposed) in columns.iter_mut().enumerate() {
                    for (lane, row) in query.chunks_exact(width).enumerate() {
                        transposed[lane] = row[column];
                    }
                }
                for (key, score) in latent.chunks_exact(width).zip(scores.iter_mut()) {
                    let mut dot = [0.; QUERIES];
                    for (&v, col) in key.iter().zip(columns.iter()) {
                        for (acc, query) in dot.iter_mut().zip(col) {
                            *acc += query * v;
                        }
                    }
                    for (value, dot) in score.iter_mut().zip(dot) {
                        *value = dot * scale;
                    }
                }
                for (lane, dst) in out.chunks_exact_mut(rank).enumerate() {
                    let visible = start + (first + lane) / c.head_count + 1;
                    let row = &mut row_scores[..visible];
                    for (score, group) in row.iter_mut().zip(scores.iter()) {
                        *score = group[lane];
                    }
                    finish_attention(row, latent, width, dst)?;
                }
                Ok(())
            },
        )
}

fn attention_scalar(
    q: &[f32],
    latent: &[f32],
    start: usize,
    c: &Config,
    out: &mut [f32],
) -> io::Result<()> {
    let width = c.latent_width();
    let scale = (c.head_dim as f32).sqrt().recip();
    out.par_chunks_exact_mut(c.kv_rank)
        .enumerate()
        .try_for_each(|(query, dst)| -> io::Result<()> {
            let token = query / c.head_count;
            let active = start + token + 1;
            let head = &q[query * width..(query + 1) * width];
            let mut scores = zeros(active)?;
            for (key, score) in latent.chunks_exact(width).zip(&mut scores) {
                *score = head.iter().zip(key).fold(0., |s, (a, b)| s + a * b) * scale;
            }
            finish_attention(&mut scores, latent, width, dst)
        })
}

fn finish_attention(
    scores: &mut [f32],
    latent: &[f32],
    width: usize,
    dst: &mut [f32],
) -> io::Result<()> {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for score in scores.iter_mut() {
        *score = (*score - max).exp();
        sum += *score;
    }
    if !sum.is_finite() || sum <= 0. {
        return Err(bad("nonfinite GLM attention"));
    }
    dst.fill(0.);
    let rank = dst.len();
    for (key, score) in latent.chunks_exact(width).zip(scores) {
        let weight = *score / sum;
        for (output, value) in dst.iter_mut().zip(&key[..rank]) {
            *output += weight * value;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Value;
    use std::collections::BTreeMap;

    fn checkpoint(extra_metadata: bool, extra_tensor: bool) -> std::path::PathBuf {
        fn string(out: &mut Vec<u8>, s: &str) {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        }
        let mut meta: BTreeMap<String, Value> = [
            ("general.architecture", Value::String("glm4moelite".into())),
            ("glm4moelite.block_count", Value::Unsigned(2)),
            ("glm4moelite.embedding_length", Value::Unsigned(4)),
            ("glm4moelite.feed_forward_length", Value::Unsigned(5)),
            ("glm4moelite.context_length", Value::Unsigned(202752)),
            ("glm4moelite.vocab_size", Value::Unsigned(6)),
            ("glm4moelite.attention.head_count", Value::Unsigned(2)),
            ("glm4moelite.attention.key_length", Value::Unsigned(4)),
            ("glm4moelite.attention.value_length", Value::Unsigned(3)),
            ("glm4moelite.attention.q_lora_rank", Value::Unsigned(3)),
            ("glm4moelite.attention.kv_lora_rank", Value::Unsigned(3)),
            ("glm4moelite.rope.dimension_count", Value::Unsigned(2)),
            ("glm4moelite.rope.freq_base", Value::Float(1000000.)),
            (
                "glm4moelite.attention.layer_norm_rms_epsilon",
                Value::Float(1e-5),
            ),
            ("glm4moelite.leading_dense_block_count", Value::Unsigned(1)),
            ("glm4moelite.expert_count", Value::Unsigned(3)),
            ("glm4moelite.expert_used_count", Value::Unsigned(2)),
            ("glm4moelite.expert_feed_forward_length", Value::Unsigned(3)),
            ("glm4moelite.expert_shared_count", Value::Unsigned(1)),
            ("glm4moelite.expert_weights_norm", Value::Bool(true)),
            ("glm4moelite.expert_weights_scale", Value::Float(1.8)),
        ]
        .into_iter()
        .map(|(k, v)| (k.into(), v))
        .collect();
        if extra_metadata {
            meta.insert(
                "glm4moelite.attention.sliding_window".into(),
                Value::Unsigned(128),
            );
        }
        let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        let mut seed = 0usize;
        let mut add = |name: String, dims: Vec<u64>| {
            let len = dims.iter().product::<u64>() as usize;
            seed += 1;
            let values = (0..len)
                .map(|i| {
                    if name.ends_with("norm.weight") {
                        0.85 + ((i + seed) % 5) as f32 * 0.08
                    } else if name.ends_with("exp_probs_b.bias") {
                        [-0.3, 0.2, 0.4][i]
                    } else {
                        (((i * 17 + seed * 11) % 37) as f32 - 18.) * 0.032
                    }
                })
                .collect();
            tensors.push((name, dims, values));
        };
        add("token_embd.weight".into(), vec![4, 6]);
        add("output.weight".into(), vec![4, 6]);
        add("output_norm.weight".into(), vec![4]);
        for i in 0..2 {
            for (op, dims) in [
                ("attn_norm", vec![4]),
                ("ffn_norm", vec![4]),
                ("attn_q_a_norm", vec![3]),
                ("attn_kv_a_norm", vec![3]),
                ("attn_q_a", vec![4, 3]),
                ("attn_q_b", vec![3, 8]),
                ("attn_kv_a_mqa", vec![4, 5]),
                ("attn_k_b", vec![2, 3, 2]),
                ("attn_v_b", vec![3, 3, 2]),
                ("attn_output", vec![6, 4]),
            ] {
                add(format!("blk.{i}.{op}.weight"), dims);
            }
            if i == 0 {
                add(format!("blk.{i}.ffn_gate.weight"), vec![4, 5]);
                add(format!("blk.{i}.ffn_up.weight"), vec![4, 5]);
                add(format!("blk.{i}.ffn_down.weight"), vec![5, 4]);
            } else {
                add(format!("blk.{i}.ffn_gate_inp.weight"), vec![4, 3]);
                add(format!("blk.{i}.exp_probs_b.bias"), vec![3]);
                for op in ["gate", "up"] {
                    add(format!("blk.{i}.ffn_{op}_exps.weight"), vec![4, 3, 3]);
                    add(format!("blk.{i}.ffn_{op}_shexp.weight"), vec![4, 3]);
                }
                add(format!("blk.{i}.ffn_down_exps.weight"), vec![3, 4, 3]);
                add(format!("blk.{i}.ffn_down_shexp.weight"), vec![3, 4]);
            }
        }
        if extra_tensor {
            add("blk.1.attn_q.bias".into(), vec![8]);
        }
        let mut header = b"GGUF".to_vec();
        header.extend(3u32.to_le_bytes());
        header.extend((tensors.len() as u64).to_le_bytes());
        header.extend((meta.len() as u64).to_le_bytes());
        for (k, v) in meta {
            string(&mut header, &k);
            match v {
                Value::String(v) => {
                    header.extend(8u32.to_le_bytes());
                    string(&mut header, &v);
                }
                Value::Unsigned(v) => {
                    header.extend(4u32.to_le_bytes());
                    header.extend((v as u32).to_le_bytes());
                }
                Value::Float(v) => {
                    header.extend(6u32.to_le_bytes());
                    header.extend((v as f32).to_le_bytes());
                }
                Value::Bool(v) => {
                    header.extend(7u32.to_le_bytes());
                    header.push(u8::from(v));
                }
                _ => unreachable!(),
            }
        }
        let mut payload = Vec::new();
        for (name, dims, values) in tensors {
            while payload.len() % 32 != 0 {
                payload.push(0);
            }
            string(&mut header, &name);
            header.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                header.extend(d.to_le_bytes());
            }
            header.extend(0u32.to_le_bytes());
            header.extend((payload.len() as u64).to_le_bytes());
            for v in values {
                payload.extend(v.to_le_bytes());
            }
        }
        while header.len() % 32 != 0 {
            header.push(0);
        }
        header.extend(payload);
        let path = std::env::temp_dir().join(format!(
            "tuleelk-glm-{}-{}.gguf",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, header).unwrap();
        path
    }
    fn tiny() -> Model {
        let path = checkpoint(false, false);
        let model = Model::load(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        model
    }
    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            assert!((a - b).abs() < 2e-5, "index {i}: {a} vs {b}");
        }
    }

    #[test]
    fn router_uses_bias_only_for_selection_and_keeps_all_experts_eligible() {
        let output = route(&[2., 0., -2.], &[-4., 0., 4.], 2, true, 1.8).unwrap();
        assert_eq!(output.iter().map(|v| v.0).collect::<Vec<_>>(), vec![2, 1]);
        let p2 = 1. / (1. + 2f32.exp());
        let p1 = 0.5;
        close(
            &[output[0].1, output[1].1],
            &[p2 / (p2 + p1) * 1.8, p1 / (p2 + p1) * 1.8],
        );
        assert!((output.iter().map(|v| v.1).sum::<f32>() - 1.8).abs() < 1e-6);
        assert_eq!(
            route(&[0., 0., 0.], &[0.; 3], 2, false, 1.).unwrap(),
            vec![(0, 0.5), (1, 0.5)]
        );
        assert!(route(&[f32::NAN], &[0.], 1, true, 1.).is_err());
    }

    fn mm(m: &Model, w: &Matrix, x: &[f32]) -> Vec<f32> {
        let stride = quant::row_bytes(w.kind, w.width).unwrap();
        let mut row = vec![0.; w.width];
        (0..w.height)
            .map(|i| {
                let p = w.offset + i * stride;
                let data = m.weights.read_range(p, stride).unwrap();
                quant::decode_row(w.kind, data.as_ref(), &mut row).unwrap();
                row.iter().zip(x).fold(0., |s, (a, b)| s + a * b)
            })
            .collect()
    }
    fn rms(x: &[f32], gain: &[f32], epsilon: f32) -> Vec<f32> {
        let variance = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let s = 1. / (variance + epsilon).sqrt();
        x.iter().zip(gain).map(|(x, g)| x * s * g).collect()
    }
    fn rotate(v: &mut [f32], position: usize, base: f32) {
        let dim = v.len();
        for i in 0..dim / 2 {
            let phase = position as f32 / base.powf((2 * i) as f32 / dim as f32);
            let (a, b) = (v[2 * i], v[2 * i + 1]);
            v[2 * i] = a * phase.cos() - b * phase.sin();
            v[2 * i + 1] = a * phase.sin() + b * phase.cos();
        }
    }
    fn ffn(m: &Model, w: &Ffn, x: &[f32]) -> Vec<f32> {
        let g = mm(m, &w.gate, x);
        let u = mm(m, &w.up, x);
        let act: Vec<_> = g
            .into_iter()
            .zip(u)
            .map(|(g, u)| g / (1. + (-g).exp()) * u)
            .collect();
        mm(m, &w.down, &act)
    }
    /// Independent, unabsorbed attention oracle: materializes every K/V head
    /// per position instead of multiplying the query into the compressed space.
    fn expanded_reference(m: &Model, tokens: &[u32]) -> Vec<Vec<f32>> {
        let c = &m.config;
        let mut keys = vec![Vec::<Vec<f32>>::new(); c.n_layer];
        let mut values = keys.clone();
        let mut outputs = Vec::new();
        for (p, token) in tokens.iter().enumerate() {
            let mut x = vec![0.; c.embedding_length];
            m.embeddings
                .row(&m.weights, *token as usize, &mut x)
                .unwrap();
            for (il, l) in m.layers.iter().enumerate() {
                let normalized = rms(&x, &l.attn_norm, c.rms_epsilon);
                let qa = rms(&mm(m, &l.q_a, &normalized), &l.q_a_norm, c.rms_epsilon);
                let mut q = mm(m, &l.q_b, &qa);
                let packed = mm(m, &l.kv_a, &normalized);
                let latent = rms(&packed[..c.kv_rank], &l.kv_norm, c.rms_epsilon);
                let mut pe = packed[c.kv_rank..].to_vec();
                rotate(&mut pe, p, c.rope_base);
                let mut key = Vec::new();
                let mut val = Vec::new();
                let nope = c.head_dim - c.rope_dim;
                for h in 0..c.head_count {
                    rotate(
                        &mut q[h * c.head_dim + nope..(h + 1) * c.head_dim],
                        p,
                        c.rope_base,
                    );
                    let kb = &l.k_b[h];
                    let stride = quant::row_bytes(kb.kind, kb.width).unwrap();
                    let mut expanded = vec![0.; nope];
                    for (i, z) in latent.iter().enumerate() {
                        let mut row = vec![0.; nope];
                        let offset = kb.offset + i * stride;
                        let data = m.weights.read_range(offset, stride).unwrap();
                        quant::decode_row(kb.kind, data.as_ref(), &mut row)
                            .unwrap();
                        for (dst, v) in expanded.iter_mut().zip(row) {
                            *dst += z * v;
                        }
                    }
                    key.extend(expanded);
                    key.extend_from_slice(&pe);
                    val.extend(mm(m, &l.v_b[h], &latent));
                }
                keys[il].push(key);
                values[il].push(val);
                let mut attended = vec![0.; c.head_count * c.value_dim];
                for h in 0..c.head_count {
                    let query = &q[h * c.head_dim..(h + 1) * c.head_dim];
                    let mut scores: Vec<f32> = keys[il]
                        .iter()
                        .map(|k| {
                            query
                                .iter()
                                .zip(&k[h * c.head_dim..(h + 1) * c.head_dim])
                                .map(|(a, b)| a * b)
                                .sum::<f32>()
                                / (c.head_dim as f32).sqrt()
                        })
                        .collect();
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    for s in &mut scores {
                        *s = (*s - max).exp();
                    }
                    let sum = scores.iter().sum::<f32>();
                    for (v, s) in values[il].iter().zip(scores) {
                        for (dst, z) in attended[h * c.value_dim..(h + 1) * c.value_dim]
                            .iter_mut()
                            .zip(&v[h * c.value_dim..(h + 1) * c.value_dim])
                        {
                            *dst += s / sum * z;
                        }
                    }
                }
                let attention = mm(m, &l.out, &attended);
                for (x, v) in x.iter_mut().zip(attention) {
                    *x += v;
                }
                let normalized = rms(&x, &l.ffn_norm, c.rms_epsilon);
                let result = match &l.ffn {
                    FeedForward::Dense(w) => ffn(m, w, &normalized),
                    FeedForward::Moe {
                        router,
                        bias,
                        experts,
                        shared,
                    } => {
                        let probabilities: Vec<f32> = mm(m, router, &normalized)
                            .iter()
                            .map(|v| 1. / (1. + (-v).exp()))
                            .collect();
                        let mut sorted: Vec<usize> = (0..c.expert_count).collect();
                        sorted.sort_by(|&a, &b| {
                            (probabilities[b] + bias[b])
                                .total_cmp(&(probabilities[a] + bias[a]))
                                .then(a.cmp(&b))
                        });
                        sorted.truncate(c.experts_used);
                        let sum = if c.expert_weights_norm {
                            sorted
                                .iter()
                                .map(|i| probabilities[*i])
                                .sum::<f32>()
                                .max(6.103515625e-5)
                        } else {
                            1.
                        };
                        let mut result = ffn(m, shared, &normalized);
                        for i in sorted {
                            let expert = ffn(m, &experts[i], &normalized);
                            let weight = probabilities[i] / sum * c.expert_weight_scale;
                            for (y, v) in result.iter_mut().zip(expert) {
                                *y += v * weight;
                            }
                        }
                        result
                    }
                };
                for (x, v) in x.iter_mut().zip(result) {
                    *x += v;
                }
            }
            let hidden = rms(&x, &m.output_norm, c.rms_epsilon);
            outputs.push(mm(m, &m.output, &hidden));
        }
        outputs
    }

    #[test]
    fn tiled_attention_matches_scalar_across_causal_query_tiles() {
        let model = tiny();
        let c = &model.config;
        let start = 505;
        let batch = 40;
        let rows = batch * c.head_count;
        let values = |n| {
            (0..n)
                .map(|i| (((i * 31) % 113) as f32 - 55.) * 0.17)
                .collect::<Vec<_>>()
        };
        let q = values(rows * c.latent_width());
        let kv = values((start + batch) * c.latent_width());
        let mut expected = vec![0.; rows * c.kv_rank];
        let mut actual = vec![0.; expected.len()];
        attention_scalar(&q, &kv, start, c, &mut expected).unwrap();
        attention_batch(&q, &kv, start, batch, c, &mut actual).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn absorbed_mla_matches_expanded_kv_and_moe_reference() {
        let model = tiny();
        let tokens = [0, 3, 1, 5, 2];
        let reference = expanded_reference(&model, &tokens);
        let mut session = model.new_session(202752).unwrap();
        assert_eq!(session.kv_capacity_bytes(), 0);
        for (token, expected) in tokens.into_iter().zip(reference) {
            close(session.eval(&model, token).unwrap(), &expected);
        }
        assert_eq!(session.position(), tokens.len());
        assert!(
            session.kv_capacity_bytes() < 4096,
            "maximum context must not be committed eagerly"
        );
        assert_eq!(
            session.latent[0].len(),
            tokens.len() * model.config.latent_width()
        );
    }
    #[test]
    fn grouped_prefill_and_rewound_prefix_match_scalar_decode() {
        let model = tiny();
        let tokens = [0, 3, 1, 5, 2, 4];
        let mut a = model.new_session(10).unwrap();
        let mut b = model.new_session(10).unwrap();
        a.prefill_no_logits(&model, &tokens[..5]).unwrap();
        for token in &tokens[..5] {
            b.eval_no_logits(&model, *token).unwrap();
        }
        close(a.last_embedding(), b.last_embedding());
        close(
            a.eval(&model, tokens[5]).unwrap(),
            b.eval(&model, tokens[5]).unwrap(),
        );
        a.truncate(2).unwrap();
        a.prefill_no_logits(&model, &[4, 0]).unwrap();
        let mut fresh = model.new_session(10).unwrap();
        fresh.prefill_no_logits(&model, &[0, 3, 4, 0]).unwrap();
        close(a.last_embedding(), fresh.last_embedding());
        for (x, y) in a.latent.iter().zip(fresh.latent) {
            close(x, &y);
        }
    }
    #[test]
    fn grouped_prefill_across_internal_chunk_boundary_matches_decode() {
        let model = tiny();
        let tokens: Vec<u32> = (0..131).map(|i| (i * 5 % 6) as u32).collect();
        let mut batched = model.new_session(202752).unwrap();
        let mut scalar = model.new_session(202752).unwrap();
        batched.prefill_no_logits(&model, &tokens[..130]).unwrap();
        for token in &tokens[..130] {
            scalar.eval_no_logits(&model, *token).unwrap();
        }
        close(
            batched.eval(&model, tokens[130]).unwrap(),
            scalar.eval(&model, tokens[130]).unwrap(),
        );
        for (a, b) in batched.latent.iter().zip(scalar.latent) {
            close(a, &b);
        }
    }
    #[test]
    fn declared_glm_context_last_position_is_usable() {
        let model = tiny();
        let mut session = model.new_session(202752).unwrap();
        // Synthetic zero prefix isolates large-position RoPE and context
        // boundaries without claiming to evaluate 202751 prompt tokens.
        session.position = 202751;
        for latent in &mut session.latent {
            latent.resize(202751 * model.config.latent_width(), 0.);
        }
        assert!(session
            .eval(&model, 0)
            .unwrap()
            .iter()
            .all(|v| v.is_finite()));
        assert_eq!(session.position(), 202752);
        assert!(session.eval(&model, 0).is_err());
    }
    #[test]
    fn session_limits_identity_and_execution_profile_are_checked() {
        let model = tiny();
        let another = tiny();
        let mut session = model.new_session(1).unwrap();
        assert!(session.eval(&model, 6).is_err());
        assert!(session.eval(&another, 0).is_err());
        assert_eq!(session.position(), 0);
        session.eval(&model, 0).unwrap();
        assert!(session.eval(&model, 0).is_err());
        assert_eq!(session.position(), 1);
        for extra in [(true, false), (false, true)] {
            let path = checkpoint(extra.0, extra.1);
            assert!(Model::load(&path).is_err());
            std::fs::remove_file(path).unwrap();
        }
    }
    #[cfg(feature = "gpu-vulkan")]
    #[test]
    #[ignore = "requires an actual hardware Vulkan compute device"]
    fn vulkan_mla_and_grouped_experts_match_expanded_reference() {
        let mut model = tiny();
        let tokens = [0, 3, 1, 5, 2, 4, 0, 3, 1];
        let (last, prefill) = tokens.split_last().unwrap();
        let reference = expanded_reference(&model, &tokens);
        let expected = reference.last().unwrap();
        let gpu = std::sync::Arc::new(crate::gpu::GpuBackend::new_vulkan(None).unwrap());
        model.set_gpu(gpu.clone());
        model.prepare_gpu().unwrap();
        let inventory = model.compute_matrix_inventory();
        let preloaded = gpu.stats().unwrap();
        assert_eq!(preloaded.uploads as usize, inventory.len());
        assert_eq!(
            preloaded.weight_bytes,
            inventory
                .iter()
                .map(|v| v.encoded_bytes as u64)
                .sum::<u64>()
        );
        model.prepare_gpu().unwrap();
        assert_eq!(gpu.stats().unwrap().uploads, preloaded.uploads);
        let mut session = model.new_session(202752).unwrap();
        session.prefill_no_logits(&model, prefill).unwrap();
        close(session.eval(&model, *last).unwrap(), expected);
        let before = gpu.stats().unwrap();
        session.truncate(0).unwrap();
        session.prefill_no_logits(&model, prefill).unwrap();
        close(session.eval(&model, *last).unwrap(), expected);
        let after = gpu.stats().unwrap();
        assert_eq!(
            before.uploads, after.uploads,
            "resident experts and heads must be reused"
        );
        assert!(after.dispatches > before.dispatches);
        let mut legacy = tiny();
        let legacy_gpu = std::sync::Arc::new(crate::gpu::GpuBackend::new_vulkan(None).unwrap());
        legacy.set_gpu(legacy_gpu.clone());
        legacy.set_vulkan_batched(false);
        let mut legacy_session = legacy.new_session(202752).unwrap();
        legacy_session.prefill_no_logits(&legacy, prefill).unwrap();
        close(legacy_session.eval(&legacy, *last).unwrap(), expected);
        assert!(
            before.readbacks < legacy_gpu.stats().unwrap().readbacks,
            "grouped execution must cross the GPU boundary fewer times"
        );
        println!(
            "GLM tiny hardware {} resident {:?}",
            serde_json::to_string(gpu.info()).unwrap(),
            after
        );
    }
    #[cfg(feature = "gpu-vulkan")]
    #[test]
    #[ignore = "requires an actual hardware Vulkan compute device"]
    fn vulkan_fused_attention_grows_and_rewinds_the_device_prefix() {
        let mut model = tiny();
        let gpu = std::sync::Arc::new(crate::gpu::GpuBackend::new_vulkan(None).unwrap());
        model.set_gpu(gpu.clone());
        model.set_vulkan_fused().unwrap();
        let target = 3600 << 20;
        model.set_vulkan_memory_target(target).unwrap();

        let tokens: Vec<_> = (0..147).map(|i| ((i * 5 + i / 5) % 6) as u32).collect();
        let expected = expanded_reference(&model, &tokens);
        let mut session = model.new_session(model.context_length()).unwrap();
        assert_eq!(session.device_kv_capacity_bytes(), 0);
        session.prefill_no_logits(&model, &tokens[..21]).unwrap();
        let initial = session.device_kv_capacity_bytes();
        session.prefill_no_logits(&model, &tokens[21..146]).unwrap();
        close(session.eval(&model, tokens[146]).unwrap(), &expected[146]);
        let capacity = session.device_kv_capacity_bytes();
        assert!(capacity > initial);
        assert_eq!(session.kv_capacity_bytes(), 0);
        let stats = gpu.stats().unwrap();
        assert_eq!(stats.device_kv_bytes, capacity as u64);
        assert_eq!(
            stats.weight_budget_bytes,
            Some(target - stats.memory_headroom_bytes.unwrap() - capacity as u64)
        );
        assert!(stats.mla_steps > 0);
        assert!(stats.routed_gpu_steps > 0);

        let mut branch = tokens[..33].to_vec();
        branch.extend([1, 2, 0, 4, 3]);
        let expected = expanded_reference(&model, &branch);
        session.truncate(33).unwrap();
        session.prefill_no_logits(&model, &branch[33..37]).unwrap();
        close(session.eval(&model, branch[37]).unwrap(), &expected[37]);
        assert_eq!(session.device_kv_capacity_bytes(), capacity);
        drop(session);
        assert_eq!(gpu.stats().unwrap().device_kv_bytes, 0);
    }

    #[cfg(feature = "gpu-vulkan")]
    #[test]
    #[ignore = "requires an actual hardware Vulkan compute device"]
    fn vulkan_full_greedy_burst_matches_scalar_and_can_discard_its_tail() {
        use crate::engine::GenerationStep;
        let mut model = tiny();
        let gpu = std::sync::Arc::new(crate::gpu::GpuBackend::new_vulkan(None).unwrap());
        model.set_gpu(gpu.clone());
        model.set_vulkan_full(model.context_length()).unwrap();
        let prompt = [0, 1, 3, 4, 2, 5, 1];
        let mut serial = model.new_session(model.context_length()).unwrap();
        let mut batched = model.new_session(model.context_length()).unwrap();
        let prepare = |session: &mut Session| {
            session.prefill_for_generation(&model, &prompt[..6]).unwrap();
            match session.eval_full(&model, &prompt[6..], true).unwrap() {
                GenerationStep::Greedy(token) => token,
                _ => unreachable!(),
            }
        };
        let first = prepare(&mut serial);
        let mut expected = [0; 4];
        let mut token = first;
        for next in &mut expected {
            match serial.eval_full(&model, &[token], true).unwrap() {
                GenerationStep::Greedy(value) => { *next = value; token = value; }
                _ => unreachable!(),
            }
        }
        assert_eq!(prepare(&mut batched), first);
        let before = gpu.stats().unwrap();
        let mut selected = [0; 4];
        assert_eq!(batched.eval_full_burst(&model, first, &mut selected).unwrap(), 4);
        assert_eq!(selected, expected);
        let after = gpu.stats().unwrap();
        assert_eq!(after.readbacks - before.readbacks, 1);
        assert_eq!(after.activation_readback_bytes - before.activation_readback_bytes, 16);
        assert_eq!(after.device_token_reuses - before.device_token_reuses, 4);

        batched.truncate(prompt.len() + 1).unwrap();
        let mut branch = prompt.to_vec();
        branch.extend([first, 3]);
        close(batched.eval(&model, 3).unwrap(), expanded_reference(&model, &branch).last().unwrap());
    }

    #[cfg(feature = "gpu-vulkan")]
    #[test]
    #[ignore = "requires an actual hardware Vulkan compute device"]
    fn vulkan_prefix_forks_keep_both_glm_histories_correct() {
        for full in [false, true] {
            let mut model = tiny();
            let gpu = std::sync::Arc::new(crate::gpu::GpuBackend::new_vulkan(None).unwrap());
            model.set_gpu(gpu.clone());
            if full {
                model.set_vulkan_full(model.context_length()).unwrap();
            } else {
                model.set_vulkan_fused().unwrap();
            }
            model.set_vulkan_memory_target(3600 << 20).unwrap();
            let prompt: Vec<_> = (0..79).map(|i| ((i * 5 + i / 5) % 6) as u32).collect();
            let mut parent = model.new_session(model.context_length()).unwrap();
            parent.prefill_no_logits(&model, &prompt[..78]).unwrap();
            let mut child = model.new_session(model.context_length()).unwrap();
            child.copy_prefix(&model, &parent, 41, 60).unwrap();
            assert_eq!(child.position(), 41);
            assert!(child.device_kv_capacity_bytes() > 0);
            let mut branch = prompt[..41].to_vec();
            branch.extend([4, 1, 0]);
            child.prefill_no_logits(&model, &branch[41..43]).unwrap();
            close(child.eval(&model, branch[43]).unwrap(), expanded_reference(&model, &branch).last().unwrap());
            close(parent.eval(&model, prompt[78]).unwrap(), expanded_reference(&model, &prompt).last().unwrap());
            let parent_bytes = parent.device_kv_capacity_bytes();
            drop(child);
            assert_eq!(gpu.stats().unwrap().device_kv_bytes, parent_bytes as u64);
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    #[test]
    #[ignore = "requires an actual hardware Vulkan compute device"]
    fn vulkan_full_short_guest_respects_cache_and_memory_budget() {
        let mut model = tiny();
        let gpu = std::sync::Arc::new(crate::gpu::GpuBackend::new_vulkan(None).unwrap());
        model.set_gpu(gpu.clone());
        model.set_vulkan_memory_target(512 << 20).unwrap();
        model.set_vulkan_full(model.context_length()).unwrap();

        let mut main = model.new_session(model.context_length()).unwrap();
        main.prefill_for_generation(&model, &[0; 32]).unwrap();
        main.eval_full(&model, &[1], true).unwrap();
        let before = gpu.stats().unwrap();

        let mut guest = model.new_session(8).unwrap();
        assert!(guest.reserve_guest(&model, 3).unwrap());
        let guest_bytes = guest.device_kv_capacity_bytes() as u64;
        assert!(guest_bytes > 0);
        assert_eq!(gpu.stats().unwrap().device_kv_bytes, before.device_kv_bytes + guest_bytes);
        guest.prefill_for_generation(&model, &[1, 2, 3]).unwrap();
        drop(guest);
        let after = gpu.stats().unwrap();
        assert_eq!(after.device_kv_bytes, before.device_kv_bytes);
        assert_eq!(after.evictions, before.evictions);

        // The 256 MiB headroom floor applies to this tiny checkpoint.
        let tight = (256 << 20) + after.weight_bytes + after.workspace_bytes + after.device_kv_bytes;
        model.set_vulkan_memory_target(tight).unwrap();
        let mut refused = model.new_session(8).unwrap();
        assert!(!refused.reserve_guest(&model, 3).unwrap());
        assert_eq!(gpu.stats().unwrap().device_kv_bytes, before.device_kv_bytes);
        assert_eq!(main.position(), 33);
        let mut sequence = vec![0; 32];
        sequence.extend([1, 2]);
        close(
            main.eval(&model, 2).unwrap(),
            expanded_reference(&model, &sequence).last().unwrap(),
        );
    }

    #[cfg(feature = "gpu-vulkan")]
    #[test]
    #[ignore = "requires an actual hardware Vulkan compute device"]
    fn vulkan_full_weight_read_failure_can_retry() {
        let path = checkpoint(false, false);
        let original = std::fs::read(&path).unwrap();
        let mut model = Model::load(&path).unwrap();
        let gpu = std::sync::Arc::new(crate::gpu::GpuBackend::new_vulkan(None).unwrap());
        model.set_gpu(gpu.clone());
        let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.set_len(model.catalog.data_offset + 1).unwrap();
        let error = model.set_vulkan_full(model.context_length()).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        assert!(model.full_vulkan().is_none());
        assert_eq!(gpu.stats().unwrap().matrices, 0);

        std::fs::write(&path, original).unwrap();
        drop(file);
        std::fs::remove_file(path).unwrap();
        model.set_vulkan_full(model.context_length()).unwrap();
        assert!(gpu.stats().unwrap().matrices > 0);
    }

    #[cfg(feature = "gpu-vulkan")]
    #[test]
    #[ignore = "requires an actual hardware Vulkan compute device"]
    fn vulkan_full_keeps_routing_and_greedy_feedback_on_device() {
        let mut model = tiny();
        let gpu = std::sync::Arc::new(crate::gpu::GpuBackend::new_vulkan(None).unwrap());
        model.set_gpu(gpu.clone());
        model.set_vulkan_memory_target(512 << 20).unwrap();
        model.set_vulkan_full(model.context_length()).unwrap();
        let mut tokens = vec![0, 1, 3, 4, 2, 5, 1];
        let argmax = |row: &[f32]| {
            row.iter().copied().enumerate()
                .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0))).unwrap().0 as u32
        };
        let best = argmax(expanded_reference(&model, &tokens).last().unwrap());
        let mut session = model.new_session(model.context_length()).unwrap();
        let before = gpu.stats().unwrap();
        session.prefill_for_generation(&model, &tokens[..tokens.len() - 1]).unwrap();
        let after_prefill = gpu.stats().unwrap();
        assert_eq!(after_prefill.full_graph_submissions - before.full_graph_submissions, 1);
        assert_eq!(after_prefill.readbacks, before.readbacks);
        let step = session.eval_full(&model, &tokens[tokens.len() - 1..], true).unwrap();
        assert!(matches!(step, crate::engine::GenerationStep::Greedy(t) if t == best));
        tokens.push(best);
        let next = argmax(expanded_reference(&model, &tokens).last().unwrap());
        let before = gpu.stats().unwrap();
        let step = session.eval_full(&model, &[best], true).unwrap();
        assert!(matches!(step, crate::engine::GenerationStep::Greedy(t) if t == next));
        let after = gpu.stats().unwrap();
        assert_eq!(after.activation_upload_bytes, before.activation_upload_bytes);
        assert_eq!(after.graph_control_upload_bytes, before.graph_control_upload_bytes);
        assert_eq!(after.activation_readback_bytes - before.activation_readback_bytes, 4);
        assert_eq!(after.device_token_reuses - before.device_token_reuses, 1);
        assert_eq!(after.uploads, before.uploads);
        assert_eq!(after.host_weight_bytes, 0);
        assert_eq!(session.kv_capacity_bytes(), 0);

        let mut other = model.new_session(model.context_length()).unwrap();
        close(other.eval(&model, 3).unwrap(), &expanded_reference(&model, &[3])[0]);
        drop(other);
        tokens.push(next);
        let third = argmax(expanded_reference(&model, &tokens).last().unwrap());
        let before = gpu.stats().unwrap();
        let step = session.eval_full(&model, &[next], true).unwrap();
        assert!(matches!(step, crate::engine::GenerationStep::Greedy(t) if t == third));
        let after = gpu.stats().unwrap();
        assert_eq!(after.activation_upload_bytes, before.activation_upload_bytes);
        assert_eq!(after.graph_control_upload_bytes - before.graph_control_upload_bytes, 64);
        assert!(gpu.set_weight_budget(Some(after.weight_bytes - 1)).is_err());

        session.truncate(2).unwrap();
        close(session.eval(&model, 5).unwrap(), &expanded_reference(&model, &[0, 1, 5])[2]);
        assert!(session.device_kv_capacity_bytes() > 0);
        drop(session);
        assert_eq!(gpu.stats().unwrap().device_kv_bytes, 0);

        let mut batched = model.new_session(model.context_length()).unwrap();
        let prompt = &tokens[..tokens.len() - 2];
        let before = gpu.stats().unwrap();
        let step = batched.eval_full(&model, prompt, true).unwrap();
        assert!(matches!(step, crate::engine::GenerationStep::Greedy(t) if t == best));
        let after_prompt = gpu.stats().unwrap();
        assert_eq!(after_prompt.full_graph_submissions - before.full_graph_submissions, 1);
        let step = batched.eval_full(&model, &[best], true).unwrap();
        assert!(matches!(step, crate::engine::GenerationStep::Greedy(t) if t == next));
        let after_next = gpu.stats().unwrap();
        assert_eq!(after_next.graph_control_upload_bytes, after_prompt.graph_control_upload_bytes);
        assert_eq!(after_next.device_token_reuses - after_prompt.device_token_reuses, 1);
    }

    #[cfg(feature = "gpu-vulkan")]
    #[test]
    #[ignore = "requires an actual hardware Vulkan compute device"]
    fn vulkan_full_rotary_window_preserves_feedback_and_rewind() {
        const WINDOW: usize = 4096;
        let cpu_model = tiny();
        let mut model = tiny();
        let gpu = std::sync::Arc::new(crate::gpu::GpuBackend::new_vulkan(None).unwrap());
        model.set_gpu(gpu.clone());
        model.set_vulkan_memory_target(512 << 20).unwrap();
        let context = model.context_length();
        model.set_vulkan_full(context).unwrap();

        let mut cpu = cpu_model.new_session(context).unwrap();
        let mut session = model.new_session(context).unwrap();
        let prefix: Vec<_> = (0..WINDOW - 1).map(|i| ((i * 5 + i / 7) % 6) as u32).collect();
        for chunk in prefix.chunks(128) {
            cpu.prefill_no_logits(&cpu_model, chunk).unwrap();
            session.prefill_no_logits(&model, chunk).unwrap();
        }
        let argmax = |logits: &[f32]| {
            logits.iter().enumerate()
                .max_by(|(i, a), (j, b)| a.total_cmp(b).then(j.cmp(i))).unwrap().0 as u32
        };
        let first = argmax(cpu.eval(&cpu_model, 1).unwrap());
        let old_window = session.eval_full(&model, &[1], true).unwrap();
        assert!(matches!(old_window, crate::engine::GenerationStep::Greedy(t) if t == first));

        let before = gpu.stats().unwrap();
        let next = argmax(cpu.eval(&cpu_model, first).unwrap());
        let new_window = session.eval_full(&model, &[first], true).unwrap();
        assert!(matches!(new_window, crate::engine::GenerationStep::Greedy(t) if t == next));
        let after = gpu.stats().unwrap();
        assert_eq!(after.device_token_reuses - before.device_token_reuses, 1);
        assert_eq!(after.graph_control_upload_bytes - before.graph_control_upload_bytes, 64);
        assert_eq!(
            after.activation_upload_bytes - before.activation_upload_bytes,
            (WINDOW * model.config.rope_dim * 4) as u64
        );

        cpu.truncate(WINDOW - 4).unwrap();
        session.truncate(WINDOW - 4).unwrap();
        let suffix = [2, 4, 1, 3, 0, 5, 3, 2, 1];
        cpu.prefill_no_logits(&cpu_model, &suffix).unwrap();
        session.prefill_no_logits(&model, &suffix).unwrap();
        let mut other = model.new_session(context).unwrap();
        close(other.eval(&model, 2).unwrap(), &expanded_reference(&cpu_model, &[2])[0]);
        close(session.eval(&model, 5).unwrap(), cpu.eval(&cpu_model, 5).unwrap());
    }

    #[cfg(feature = "gpu-vulkan")]
    #[test]
    #[ignore = "requires an actual hardware Vulkan compute device"]
    fn vulkan_grouped_ffn_preserves_order_and_budget_fallback() {
        let model = tiny();
        let FeedForward::Moe {
            shared, experts, ..
        } = &model.layers[1].ffn
        else {
            panic!("expected a routed layer");
        };
        let groups = [shared, &experts[0], &experts[1]];
        let descriptors = groups.map(Ffn::descriptors);
        let batch_sizes = [5, 1, 3];
        let width = model.config.embedding_length;
        let input: Vec<f32> = (0..batch_sizes.iter().sum::<usize>() * width)
            .map(|i| i as f32 * 0.13 - 1.)
            .collect();
        let gpu = crate::gpu::VulkanBackend::new().unwrap();
        let mut expected = vec![0.; input.len()];
        let mut offset = 0;
        for (matrices, batch) in descriptors.into_iter().zip(batch_sizes) {
            let end = offset + batch * width;
            gpu.swiglu(
                matrices,
                &model.weights,
                &input[offset..end],
                batch,
                &mut expected[offset..end],
            )
            .unwrap();
            offset = end;
        }

        let before = gpu.stats().unwrap();
        let mut output = vec![0.; expected.len()];
        gpu.swiglu_groups(
            &descriptors,
            &model.weights,
            &batch_sizes,
            &input,
            &mut output,
        )
        .unwrap();
        close(&output, &expected);
        assert_eq!(gpu.stats().unwrap().readbacks - before.readbacks, 1);

        let single_group_bytes = groups
            .iter()
            .map(|f| f.gate.bytes + f.up.bytes + f.down.bytes)
            .max()
            .unwrap() as u64;
        gpu.set_weight_budget(Some(single_group_bytes)).unwrap();
        let before = gpu.stats().unwrap();
        output.fill(f32::NAN);
        gpu.swiglu_groups(
            &descriptors,
            &model.weights,
            &batch_sizes,
            &input,
            &mut output,
        )
        .unwrap();
        close(&output, &expected);
        let after = gpu.stats().unwrap();
        assert_eq!(after.readbacks - before.readbacks, groups.len() as u64);
        assert!(after.weight_bytes <= single_group_bytes);
    }

    #[test]
    #[ignore = "loads the original 19 GB GLM checkpoint; set TULEELK_GLM_GGUF"]
    fn real_glm_checkpoint_native_logits() {
        let path = std::env::var("TULEELK_GLM_GGUF").expect("TULEELK_GLM_GGUF required");
        let model = Model::load(Path::new(&path)).unwrap();
        assert_eq!(model.config.expert_count, 64);
        assert_eq!(model.config.experts_used, 4);
        assert_eq!(model.context_length(), 202752);
        assert_eq!(model.encoded_weight_bytes(), 19_009_178_112);
        let mut session = model.new_session(model.context_length()).unwrap();
        let logits = session.eval(&model, 154822).unwrap();
        assert_eq!(logits.len(), 154880);
        assert!(logits.iter().all(|v| v.is_finite()));
        let mut ranked: Vec<usize> = (0..logits.len()).collect();
        ranked.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        eprintln!(
            "GLM native token154822 top16 {:?}",
            ranked[..16]
                .iter()
                .map(|i| (*i, logits[*i]))
                .collect::<Vec<_>>()
        );
    }
}
