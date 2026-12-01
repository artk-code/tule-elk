//! Native text decoder for the Inkling 2 and fixed-depth Inkling 2 Loop GGUF graphs.
use crate::{
    gguf::{self, Catalog, Tensor, Value},
    quant,
    weight_source::{FileWeights, WeightSource},
};
use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufReader},
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

pub(crate) const DEFAULT_PREFILL_BATCH: usize = 128;
pub(crate) const MAX_PREFILL_BATCH: usize = 2048;

pub(crate) mod kv;
mod cpu_feedback;
pub(crate) mod router_math;
mod session;
pub use session::Session;
#[cfg(feature = "gpu-vulkan")]
pub(crate) use session::ArchivedSession;
#[cfg(test)]
mod tests;

fn bad(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn product(a: usize, b: usize) -> io::Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| bad("Inkling tensor size overflow"))
}

fn zeros(n: usize) -> io::Result<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(io::Error::other)?;
    v.resize(n, 0.);
    Ok(v)
}

struct Config {
    emb: usize,
    context: usize,
    vocab: usize,
    padded: usize,
    layers: usize,
    head_dim: usize,
    local_dim: usize,
    heads: Vec<usize>,
    kv_heads: Vec<usize>,
    local: Vec<bool>,
    sw: usize,
    extent: usize,
    rel: usize,
    conv: usize,
    block: usize,
    experts: usize,
    used: Vec<usize>,
    ffn: Vec<usize>,
    scale: f32,
    beta: f32,
    linear_beta: f32,
    eps: f32,
    qclip: f32,
    rclip: f32,
    log_floor: f32,
    log_alpha: f32,
    softcap: f32,
    start: usize,
    end: usize,
    passes: usize,
    rank: usize,
}

impl Config {
    fn read(c: &Catalog) -> io::Result<Self> {
        let get = |key: &str| c.metadata.get(&format!("{}.{key}", c.architecture));
        let num = |v: &Value| {
            v.as_u64()
                .filter(|&n| n > 0 && n <= u32::MAX as u64)
                .and_then(|n| usize::try_from(n).ok())
        };
        let u = |key: &str| {
            get(key)
                .and_then(num)
                .ok_or_else(|| bad(format!("invalid Inkling {key}")))
        };
        let f = |key: &str, default: Option<f32>| -> io::Result<f32> {
            let value = match get(key) {
                Some(v) => v.as_f64().map(|x| x as f32),
                None => default,
            };
            value
                .filter(|x| x.is_finite())
                .ok_or_else(|| bad(format!("invalid Inkling {key}")))
        };
        let layers = u("block_count")?;
        // The GGUF graph uses one reference cache slot per layer visit.
        const MAX_VISITS: usize = 512;
        if layers > c.tensors.len() || layers > MAX_VISITS {
            return Err(bad("invalid Inkling physical layer count"));
        }
        if get("nextn_predict_layers").is_some_and(|v| v.as_u64() != Some(0)) {
            return Err(bad("Inkling next-token prediction layers are unsupported"));
        }
        let per_layer = |key: &str| -> io::Result<Vec<usize>> {
            match get(key) {
                Some(Value::Array(arr)) if arr.len() == layers => arr
                    .iter()
                    .map(|x| num(x).ok_or_else(|| bad(format!("invalid {key} layer"))))
                    .collect(),
                _ => Ok(vec![u(key)?; layers]),
            }
        };
        let local = match get("attention.sliding_window_pattern") {
            Some(Value::Array(a)) if a.len() == layers => a
                .iter()
                .map(|x| match x {
                    Value::Bool(b) => Ok(*b),
                    _ => Err(bad("invalid Inkling attention window pattern")),
                })
                .collect::<io::Result<Vec<_>>>()?,
            _ => return Err(bad("missing Inkling attention window pattern")),
        };
        let head_dim = u("attention.key_length")?;
        let local_dim = if get("attention.key_length_swa").is_some() {
            u("attention.key_length_swa")?
        } else {
            head_dim
        };
        if u("attention.value_length")? != head_dim
            || get("attention.value_length_swa").is_some_and(|v| num(v) != Some(local_dim))
        {
            return Err(bad("Inkling key and value dimensions must agree"));
        }
        let (start, end, passes, rank) = match c.architecture.as_str() {
            "inkling2" => (0, 0, 1, 0),
            "inkling2_loop" => {
                if get("loop.varying").is_some_and(|v| !matches!(v, Value::Bool(false))) {
                    return Err(bad(
                        "variable-pass Inkling research checkpoints are unsupported",
                    ));
                }
                // The fixed-loop reference requires a nonempty prelude.
                (
                    u("loop.start")?,
                    u("loop.end")?,
                    u("loop.count")?,
                    u("loop.gate_rank")?,
                )
            }
            _ => return Err(bad("unsupported Inkling architecture")),
        };
        let t = Self {
            emb: u("embedding_length")?,
            context: u("context_length")?,
            vocab: u("vocab_size_unpadded")?,
            padded: u("vocab_size")?,
            layers,
            head_dim,
            local_dim,
            heads: per_layer("attention.head_count")?,
            kv_heads: per_layer("attention.head_count_kv")?,
            local,
            sw: u("attention.sliding_window")?,
            extent: u("attention.relative_extent")?,
            rel: u("attention.relative_length")?,
            conv: u("shortconv.l_cache")?,
            block: u("attn_res.block_size")?,
            experts: u("expert_count")?,
            used: per_layer("expert_used_count")?,
            ffn: per_layer("expert_feed_forward_length")?,
            scale: f("expert_weights_scale", Some(1.))?,
            beta: f("activation.situ_beta", None)?,
            linear_beta: f("activation.situ_linear_beta", None)?,
            eps: f("attention.layer_norm_rms_epsilon", None)?,
            qclip: f("attention.qk_clip", None)?,
            rclip: f("attention.relative_clip", None)?,
            log_floor: u("attention.log_scale_floor")? as f32,
            log_alpha: f("attention.log_scale_alpha", None)?,
            softcap: f("final_logit_softcapping", Some(0.))?,
            start,
            end,
            passes,
            rank,
        };
        if t.vocab > t.padded
            || t.extent > i32::MAX as usize
            || t.sw > i32::MAX as usize
            || !(2..=64).contains(&t.conv)
            || t.eps <= 0.
            || t.qclip <= 0.
            || t.rclip <= 0.
            || t.beta <= 0.
            || t.linear_beta <= 0.
            || t.log_alpha < 0.
            || t.softcap < 0.
            || c.metadata
                .get("tokenizer.ggml.tokens")
                .is_none_or(|v| !matches!(v,Value::Array(a) if a.len()==t.vocab))
            || (t.rank > 0
                && (t.passes < 2
                    || t.end <= t.start
                    || t.end > layers
                    || t.start % t.block != 0
                    || t.end % t.block != 0))
            || t.heads.iter().zip(&t.kv_heads).any(|(h, k)| h % k != 0)
            || t.used.iter().any(|&n| n > t.experts)
            || product(t.passes - 1, t.end - t.start)?
                .checked_add(t.layers)
                .is_none_or(|n| n > MAX_VISITS)
        {
            return Err(bad("invalid Inkling dimensions or loop configuration"));
        }
        for i in 0..layers {
            let kv = product(t.dim(i), t.kv_heads[i])?;
            let channels = kv
                .checked_add(t.emb)
                .ok_or_else(|| bad("Inkling convolution channel overflow"))?;
            let state = product(product(channels, 2)?, t.conv - 1)?;
            if state > u32::MAX as usize {
                return Err(bad("Inkling convolution state exceeds the GGUF limit"));
            }
        }
        Ok(t)
    }

    fn dim(&self, i: usize) -> usize {
        if self.local[i] {
            self.local_dim
        } else {
            self.head_dim
        }
    }
    fn visits(&self) -> usize {
        self.layers + (self.passes - 1) * (self.end - self.start)
    }
    fn physical(&self, slot: usize) -> usize {
        if slot < self.layers {
            slot
        } else {
            self.start + (slot - self.layers) % (self.end - self.start)
        }
    }
}

/// Per-stage overrides allow a measured prompt schedule to be replayed one edge at a time.
pub(crate) fn prompt_scheduling_stage(name: &str) -> bool {
    std::env::var_os(name)
        .or_else(|| std::env::var_os("TULEELK_INKLING_PROMPT_BRIDGE"))
        .is_some_and(|v| v == "1")
}

#[cfg(feature = "gpu-vulkan")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExpertHandoff { Disabled, Ordered, Fused }

#[cfg(feature = "gpu-vulkan")]
pub(crate) fn expert_handoff() -> ExpertHandoff {
    static MODE: std::sync::OnceLock<ExpertHandoff> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("TULEELK_INKLING_EXPERT_HANDOFF").as_deref() {
        Ok("1") => ExpertHandoff::Ordered,
        Ok("fused") => ExpertHandoff::Fused,
        _ => ExpertHandoff::Disabled,
    })
}

/// Use the same arithmetic for routing across batch shapes and placement fallbacks.
pub(crate) fn deterministic_router() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("TULEELK_INKLING_DETERMINISTIC_ROUTER")
        .is_some_and(|value| value == "1"))
}

#[derive(Clone, Copy)]
struct Matrix {
    off: usize,
    kind: u32,
    w: usize,
    h: usize,
    bytes: usize,
}

impl Matrix {
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    fn descriptor(self) -> crate::gpu::MatrixDescriptor {
        crate::gpu::MatrixDescriptor {
            offset: self.off,
            kind: self.kind,
            width: self.w,
            height: self.h,
        }
    }
    fn part(self, index: usize, count: usize) -> Self {
        let stride = self.bytes / count;
        Self {
            off: self.off + index * stride,
            h: self.h / count,
            bytes: stride,
            ..self
        }
    }
    fn row(self, model: &Model, idx: usize, out: &mut [f32]) -> io::Result<()> {
        let stride = self.bytes / self.h;
        quant::decode_row(
            self.kind,
            &model.weights.read_range(self.off + idx * stride, stride)?,
            out,
        )
    }
    fn project(self, m: &Model, input: &[f32]) -> io::Result<Vec<f32>> {
        let batch = input.len() / self.w;
        let mut out = zeros(product(batch, self.h)?)?;
        #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
        if let Some(gpu) = &m.gpu {
            gpu.multiply(self.descriptor(), &m.weights, input, batch, &mut out)?;
            return Ok(out);
        }
        m.weights.with_host_matrix(self.off, self.bytes, |encoded| {
            quant::matmul_batch(self.kind, encoded, self.w, self.h, input, batch, &mut out)
        })?;
        Ok(out)
    }
}

struct Loader<'a> {
    tensors: HashMap<&'a str, &'a Tensor>,
    weights: &'a FileWeights,
    payload_len: u64,
}
impl Loader<'_> {
    fn matrix(&self, name: &str, dims: &[usize]) -> io::Result<Matrix> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| bad(format!("missing Inkling tensor {name}")))?;
        let trimmed = |shape: &[usize]| shape.iter().rposition(|&n| n != 1).map_or(1, |i| i + 1);
        let shape = t
            .dimensions
            .iter()
            .map(|&n| usize::try_from(n).map_err(|_| bad("Inkling shape too large")))
            .collect::<io::Result<Vec<_>>>()?;
        if shape.is_empty() || shape[..trimmed(&shape)] != dims[..trimmed(dims)] {
            return Err(bad(format!(
                "Inkling {name} has dimensions {shape:?} expected {dims:?}"
            )));
        }
        let w = dims[0];
        let h = dims[1..].iter().try_fold(1, |n, &x| product(n, x))?;
        let bytes = product(quant::row_bytes(t.kind, w)?, h)?;
        if t.bytes != bytes as u64
            || t.offset
                .checked_add(t.bytes)
                .is_none_or(|end| end > self.payload_len)
        {
            return Err(bad(format!("invalid tensor payload range for {name}")));
        }
        Ok(Matrix {
            off: t
                .offset
                .try_into()
                .map_err(|_| bad("tensor offset overflow"))?,
            kind: t.kind,
            w,
            h,
            bytes,
        })
    }
    // A nonfinite router entry can silently change expert membership while
    // leaving the final vocabulary scores finite. Validate before GPU upload.
    fn router(&self, name: &str, dims: &[usize]) -> io::Result<Matrix> {
        let matrix = self.matrix(name, dims)?;
        let stride = matrix.bytes / matrix.h;
        let mut row = zeros(matrix.w)?;
        for index in 0..matrix.h {
            let encoded = self.weights.read_range(matrix.off + index * stride, stride)?;
            quant::decode_row(matrix.kind, &encoded, &mut row)?;
            if row.iter().any(|value| !value.is_finite()) {
                return Err(bad(format!("nonfinite Inkling tensor {name} in expert row {index}")));
            }
        }
        Ok(matrix)
    }

    fn array(&self, name: &str, dims: &[usize]) -> io::Result<Vec<f32>> {
        let m = self.matrix(name, dims)?;
        let mut v = zeros(product(m.w, m.h)?)?;
        quant::decode_row(m.kind, &self.weights.read_range(m.off, m.bytes)?, &mut v)?;
        if v.iter().any(|x| !x.is_finite()) {
            return Err(bad(format!("nonfinite Inkling tensor {name}")));
        }
        Ok(v)
    }
}

struct Control {
    cpu: Option<cpu_feedback::Packed>,
    down: Matrix,
    gain: Matrix,
    forget: Matrix,
}
struct Feedback {
    query: Vec<f32>,
    ctrl: Vec<Control>,
}
/// A complete tap spans contiguous channels in the CPU convolution.
fn convolution_taps(channel_major: &[f32], taps: usize) -> Vec<f32> {
    let mut weights = Vec::with_capacity(channel_major.len());
    for tap in 0..taps {
        weights.extend(channel_major.chunks_exact(taps).map(|channel| channel[tap]));
    }
    weights
}

struct Layer {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    gate: Matrix,
    rel: Matrix,
    sink: Matrix,
    rel_bias: Vec<f32>,
    clip_q: Vec<f32>,
    clip_rel: Vec<f32>,
    norms: Vec<Vec<f32>>,
    dyn_taps: Option<[Matrix; 2]>,
    conv: [Vec<f32>; 4],
    attn_query: Vec<f32>,
    ffn_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    router: Matrix,
    ordered_router_weights: std::sync::OnceLock<Vec<f32>>,
    router_bias: Vec<f32>,
    up: Matrix,
    down: Matrix,
    feedback: Option<Feedback>,
}

impl Layer {
    fn load(loader: &Loader<'_>, c: &Config, i: usize) -> io::Result<Self> {
        let name = |n: &str| format!("blk.{i}.{n}.weight");
        let m = |n: &str, s: &[usize]| loader.matrix(&name(n), s);
        let a = |n: &str, s: &[usize]| loader.array(&name(n), s);
        let e = c.emb;
        let convolution = |name, channels| {
            a(name, &[c.conv, channels]).map(|values| convolution_taps(&values, c.conv))
        };
        let d = c.dim(i);
        let h = c.heads[i];
        let kh = c.kv_heads[i];
        let q = product(d, h)?;
        let kv = product(d, kh)?;
        let w = c.ffn[i];
        let (norms, dyn_taps) = if c.local[i] {
            (vec![a("attn_norm", &[e])?], None)
        } else {
            (
                ["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"]
                    .iter()
                    .map(|n| a(n, &[e]))
                    .collect::<io::Result<_>>()?,
                Some([
                    m("attn_k_conv_proj", &[e, product(c.conv, kh)?])?,
                    m("attn_v_conv_proj", &[e, product(c.conv, kh)?])?,
                ]),
            )
        };
        let feedback = if i >= c.start && i < c.end {
            let mut ctrl = vec![];
            for part in ["q", "k", "v", "ffn"] {
                let down = m(&format!("loop_{part}_ctrl_down"), &[product(2, e)?, c.rank])?;
                let gain = m(&format!("loop_{part}_ctrl_gain"), &[c.rank, e])?;
                let forget = m(&format!("loop_{part}_ctrl_forget"), &[c.rank, e])?;
                let cpu = cpu_feedback::Packed::load(loader.weights, down, gain, forget)?;
                ctrl.push(Control {
                    down,
                    gain,
                    forget,
                    cpu,
                });
            }
            Some(Feedback {
                query: a("loop_msg_query", &[e, 4])?,
                ctrl,
            })
        } else {
            None
        };
        let bias = format!("blk.{i}.exp_probs_b.bias");
        Ok(Self {
            q: m("attn_q", &[e, q])?,
            k: m("attn_k", &[e, kv])?,
            v: m("attn_v", &[e, kv])?,
            o: m("attn_output", &[q, e])?,
            gate: m("attn_gate", &[e, q])?,
            rel: m("attn_rel", &[e, product(c.rel, h)?])?,
            sink: m("attn_sink_proj", &[e, h])?,
            rel_bias: a(
                "attn_rel_bias",
                &[c.rel, if c.local[i] { c.sw } else { c.extent }],
            )?,
            clip_q: a("attn_q_clip", &[d, h])?,
            clip_rel: a("attn_rel_clip", &[c.rel, h])?,
            norms,
            dyn_taps,
            conv: [
                convolution("attn_k_conv", kv)?,
                convolution("attn_v_conv", kv)?,
                convolution("attn_post_conv", e)?,
                convolution("ffn_post_conv", e)?,
            ],
            attn_query: if i == 0 {
                vec![]
            } else {
                a("attn_res_query", &[e, if c.local[i] { 1 } else { 3 }])?
            },
            ffn_query: a("ffn_res_query", &[e])?,
            ffn_norm: a("ffn_norm", &[e])?,
            ordered_router_weights: Default::default(),
            router: loader.router(&name("ffn_gate_inp"), &[e, c.experts])?,
            router_bias: if loader.tensors.contains_key(bias.as_str()) {
                loader.array(&bias, &[c.experts])?
            } else {
                vec![0.; c.experts]
            },
            up: m("ffn_gate_up_exps", &[e, product(2, w)?, c.experts])?,
            down: m("ffn_down_exps", &[w, e, c.experts])?,
            feedback,
        })
    }
}

pub struct Model {
    pub catalog: Catalog,
    pub(crate) prefill_batch: usize,
    config: Config,
    weights: Arc<FileWeights>,
    layers: Vec<Layer>,
    embed: Matrix,
    embed_norm: Vec<f32>,
    out: Matrix,
    out_norm: Vec<f32>,
    out_query: Vec<f32>,
    id: u64,
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    gpu: Option<Arc<crate::gpu::GpuBackend>>,
}

impl Model {
    /// Working-room estimate for two in-flight prefill chunks: their packed K/V
    /// growth across loop visits and eight F32 embedding-sized activation planes.
    pub(crate) fn prefix_working_reserve(&self, batch: usize) -> u64 {
        let c = &self.config;
        let kv_row = (0..c.visits()).fold(0u64, |bytes, slot| {
            let i = c.physical(slot);
            bytes.saturating_add((c.dim(i) as u64).saturating_mul(c.kv_heads[i] as u64).saturating_mul(4))
        });
        let activations = (c.emb as u64).saturating_mul(8 * 4);
        kv_row.saturating_add(activations).saturating_mul(batch as u64).saturating_mul(2).max(1 << 30)
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let catalog = gguf::read(BufReader::new(&file))?;
        Self::from_file(file, catalog)
    }

    pub(crate) fn from_file(file: File, catalog: Catalog) -> io::Result<Self> {
        let len = file
            .metadata()?
            .len()
            .checked_sub(catalog.data_offset)
            .ok_or_else(|| bad("bad Inkling payload offset"))?;
        let weights = Arc::new(FileWeights::new(
            file,
            catalog.data_offset,
            len.try_into()
                .map_err(|_| bad("Inkling payload too large"))?,
        )?);
        let config = Config::read(&catalog)?;
        let loader = Loader {
            tensors: catalog
                .tensors
                .iter()
                .map(|t| (t.name.as_str(), t))
                .collect(),
            weights: &weights,
            payload_len: len,
        };
        let e = config.emb;
        let v = config.padded;
        let embed = loader.matrix("token_embd.weight", &[e, v])?;
        let out = loader.matrix("output.weight", &[e, v])?;
        // The output's padded rows have no token IDs.
        let out = Matrix {
            h: config.vocab,
            bytes: product(out.bytes / v, config.vocab)?,
            ..out
        };
        let out_norm = loader.array("output_norm.weight", &[e])?;
        let out_query = loader.array("output_res_query.weight", &[e])?;
        let embed_norm = loader.array("token_embd_norm.weight", &[e])?;
        let layers = (0..config.layers)
            .map(|i| Layer::load(&loader, &config, i))
            .collect::<io::Result<_>>()?;
        static IDS: AtomicU64 = AtomicU64::new(1);
        Ok(Self {
            catalog,
            prefill_batch: DEFAULT_PREFILL_BATCH,
            config,
            weights,
            layers,
            embed,
            embed_norm,
            out,
            out_norm,
            out_query,
            id: IDS.fetch_add(1, Ordering::Relaxed),
            #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
            gpu: None,
        })
    }
    pub fn context_length(&self) -> usize {
        self.config.context
    }
    pub(crate) fn supports_decode_overlap(&self) -> bool {
        #[cfg(feature = "gpu-vulkan")]
        if let Some(crate::gpu::GpuBackend::Vulkan(device)) = self.gpu.as_deref() {
            let info = device.info();
            return (info.vendor, info.device) == (0x1002, 0x1586)
                && info.driver.eq_ignore_ascii_case("radv")
                && self.config.emb == 2304 && self.config.experts == 128
                && device.stats().is_ok_and(|stats| stats.weight_budget_bytes.is_none());
        }
        false
    }

    pub fn vocabulary_size(&self) -> usize {
        self.config.vocab
    }
    pub(crate) fn identity(&self) -> u64 {
        self.id
    }
    pub fn encoded_weight_bytes(&self) -> u64 {
        self.catalog.weight_bytes
    }
    pub fn new_session(&self, max_context: usize) -> io::Result<Session> {
        Session::new(self, max_context)
    }
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    pub fn set_gpu(&mut self, gpu: Arc<crate::gpu::GpuBackend>) {
        self.gpu = Some(gpu);
    }
    fn compute_matrices(&self) -> impl Iterator<Item = Matrix> + '_ {
        let count = self.config.experts;
        std::iter::once(self.out).chain(self.layers.iter().flat_map(move |layer| {
            let attention = [
                layer.q,
                layer.k,
                layer.v,
                layer.o,
                layer.gate,
                layer.rel,
                layer.sink,
                layer.router,
            ];
            let controls = layer
                .feedback
                .iter()
                .flat_map(|feedback| &feedback.ctrl)
                .filter(|c| {
                    c.cpu.is_none() || cpu_feedback::placement() != cpu_feedback::Placement::All
                })
                .flat_map(|control| [control.down, control.gain, control.forget]);
            let experts = (0..count)
                .flat_map(move |id| [layer.up.part(id, count), layer.down.part(id, count)]);
            attention
                .into_iter()
                .chain(layer.dyn_taps.iter().flatten().copied())
                .chain(controls)
                .chain(experts)
        }))
    }

    pub(crate) fn matrix_cache_floor(&self) -> u64 {
        self.compute_matrices()
            .map(|matrix| matrix.bytes as u64)
            .max()
            .unwrap_or(0)
    }

    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    pub fn prepare_gpu(&self) -> io::Result<()> {
        let Some(gpu) = &self.gpu else { return Ok(()) };
        #[cfg(feature = "gpu-vulkan")]
        #[allow(irrefutable_let_patterns)]
        if let crate::gpu::GpuBackend::Vulkan(device) = gpu.as_ref() {
            let banks = self.layers.iter().flat_map(|l| [l.up, l.down])
                .map(|matrix| (matrix.descriptor(), matrix.bytes));
            device.preload_inkling_planes(banks, self.config.experts, &self.weights)?;
        }
        gpu.preload(
            self.compute_matrices().map(|matrix| matrix.descriptor()),
            &self.weights,
        )
    }
    pub fn backend_name(&self) -> &'static str {
        #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
        if let Some(gpu) = &self.gpu {
            return gpu.info().backend;
        }
        "cpu"
    }
}
