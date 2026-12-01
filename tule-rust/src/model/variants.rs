use super::{bad, size, Catalog, Matrix, Model, Tensor};
use std::{collections::HashSet, io};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Family {
    Llama,
    Qwen2,
    Qwen3,
    Qwen3Moe,
}

impl Family {
    pub(super) fn parse(name: &str) -> io::Result<Self> {
        match name {
            "llama" => Ok(Self::Llama),
            "qwen2" => Ok(Self::Qwen2),
            "qwen3" => Ok(Self::Qwen3),
            "qwen3moe" => Ok(Self::Qwen3Moe),
            _ => Err(bad(format!("unimplemented native architecture {name}"))),
        }
    }
    pub(super) fn qk_norm(self) -> bool {
        matches!(self, Self::Qwen3 | Self::Qwen3Moe)
    }
}

pub(super) fn validate_profile(
    c: &Catalog,
    layers: usize,
    family: Family,
    experts: usize,
) -> io::Result<()> {
    let prefix = format!("{}.", c.architecture);
    let keys = [
        "block_count",
        "context_length",
        "embedding_length",
        "feed_forward_length",
        "vocab_size",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "attention.value_length",
        "attention.layer_norm_rms_epsilon",
        "attention.sliding_window",
        "attention.causal",
        "expert_count",
        "rope.freq_base",
        "rope.dimension_count",
        "rope.scaling.type",
    ];
    for key in c.metadata.keys() {
        if let Some(suffix) = key.strip_prefix(&prefix) {
            let router_key = experts > 0
                && matches!(suffix, "expert_used_count" | "expert_weights_scale")
                || family == Family::Qwen3Moe && suffix == "expert_feed_forward_length";
            if !keys.contains(&suffix) && !router_key {
                return Err(bad(format!(
                    "native {} does not implement execution metadata {key}",
                    c.architecture
                )));
            }
        }
    }
    // These graph families normalize the selected softmax weights to one.
    if let Some(value) = c.metadata.get(&format!("{prefix}expert_weights_scale")) {
        if !matches!(value.as_f64(), Some(0.) | Some(1.)) {
            return Err(bad("scaled expert routing is unsupported for this decoder"));
        }
    }
    if let Some(v) = c.metadata.get(&format!("{prefix}attention.causal")) {
        if v.as_bool() != Some(true) {
            return Err(bad("native decoder requires causal attention"));
        }
    }
    let mut allowed: HashSet<String> = ["token_embd.weight", "output.weight", "output_norm.weight"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    if family == Family::Llama {
        allowed.insert("rope_freqs.weight".into());
    }
    if family == Family::Qwen2 {
        allowed.insert("output.bias".into());
    }
    for i in 0..layers {
        let mut layer_names = vec![
            "attn_norm.weight",
            "ffn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
        ];
        if family != Family::Llama {
            layer_names.extend(["attn_q.bias", "attn_k.bias", "attn_v.bias"]);
        }
        if family.qk_norm() {
            layer_names.extend(["attn_q_norm.weight", "attn_k_norm.weight"]);
        }
        if experts == 0 {
            layer_names.extend(["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"]);
        } else {
            layer_names.extend([
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ]);
        }
        allowed.extend(layer_names.into_iter().map(|op| format!("blk.{i}.{op}")));
    }
    if let Some(t) = c.tensors.iter().find(|t| !allowed.contains(&t.name)) {
        return Err(bad(format!(
            "native {} does not implement tensor {}",
            c.architecture, t.name
        )));
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct QkvTransform {
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
}

impl QkvTransform {
    pub(super) fn apply(&self, q: &mut [f32], k: &mut [f32], v: &mut [f32], epsilon: f32) {
        for (values, bias) in [
            (&mut *q, &self.q_bias),
            (&mut *k, &self.k_bias),
            (v, &self.v_bias),
        ] {
            if let Some(bias) = bias {
                for (x, b) in values.iter_mut().zip(bias) {
                    *x += b;
                }
            }
        }
        for (values, gain) in [(q, &self.q_norm), (k, &self.k_norm)] {
            if let Some(gain) = gain {
                for head in values.chunks_exact_mut(gain.len()) {
                    let mean = head.iter().map(|v| v * v).sum::<f32>() / head.len() as f32;
                    let scale = (mean + epsilon).sqrt().recip();
                    for (v, w) in head.iter_mut().zip(gain) {
                        *v = *v * scale * w;
                    }
                }
            }
        }
    }
}

pub(super) struct SwiGlu {
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

impl SwiGlu {
    fn apply(
        &self,
        model: &Model,
        input: &[f32],
        batch: usize,
        gate: &mut [f32],
        up: &mut [f32],
        out: &mut [f32],
    ) -> io::Result<()> {
        model.multiply_batch(&self.gate, input, batch, gate)?;
        model.multiply_batch(&self.up, input, batch, up)?;
        for (g, u) in gate.iter_mut().zip(up) {
            *g = (*g / (1. + (-*g).exp())) * *u;
        }
        model.multiply_batch(&self.down, gate, batch, out)
    }
}

pub(super) enum FeedForward {
    Dense(SwiGlu),
    Routed {
        router: Matrix,
        experts: Vec<SwiGlu>,
        used: usize,
    },
}

#[derive(Default)]
pub(super) struct RouterScratch {
    logits: Vec<f32>,
    ids: Vec<usize>,
    expert_out: Vec<f32>,
    routes: Vec<(usize, f32)>,
    #[cfg(feature = "gpu-vulkan")]
    grouped: super::routed_batch::RoutedBatch,
}

impl FeedForward {
    pub(super) fn apply(
        &self,
        model: &Model,
        input: &[f32],
        batch: usize,
        gate: &mut [f32],
        up: &mut [f32],
        out: &mut [f32],
        scratch: &mut RouterScratch,
    ) -> io::Result<()> {
        let (router, experts, used) = match self {
            Self::Dense(dense) => return dense.apply(model, input, batch, gate, up, out),
            Self::Routed {
                router,
                experts,
                used,
            } => (router, experts, *used),
        };
        let width = router.width;
        let ffn = experts[0].gate.height;
        super::resize_scratch(&mut scratch.logits, size(batch, experts.len())?)?;
        super::resize_scratch(&mut scratch.expert_out, width)?;
        scratch.ids.clear();
        scratch
            .ids
            .try_reserve(experts.len())
            .map_err(|_| bad("expert selection allocation failed"))?;
        model.multiply_batch(router, input, batch, &mut scratch.logits)?;
        scratch.routes.clear();
        scratch
            .routes
            .try_reserve(size(batch, used)?)
            .map_err(|_| bad("selected expert allocation failed"))?;
        for logits in scratch.logits.chunks_exact_mut(experts.len()) {
            if logits.iter().any(|v| !v.is_finite()) {
                return Err(bad("nonfinite expert routing logits"));
            }
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.;
            for v in logits.iter_mut() {
                *v = (*v - max).exp();
                sum += *v;
            }
            for v in logits.iter_mut() {
                *v /= sum;
            }
            scratch.ids.clear();
            scratch.ids.extend(0..experts.len());
            let order = |&a: &usize, &b: &usize| logits[b].total_cmp(&logits[a]).then(a.cmp(&b));
            if used < experts.len() {
                scratch.ids.select_nth_unstable_by(used, order);
                scratch.ids.truncate(used);
            }
            scratch.ids.sort_unstable_by(order);
            // Match the minimum FP16-normal denominator in the reference graph.
            let selected_sum = scratch
                .ids
                .iter()
                .map(|&i| logits[i])
                .sum::<f32>()
                .max(1.0 / 16384.0);
            scratch.routes.extend(
                scratch
                    .ids
                    .iter()
                    .map(|&id| (id, logits[id] / selected_sum)),
            );
        }
        #[cfg(feature = "gpu-vulkan")]
        if let Some(gpu) = model.vulkan() {
            static GROUPED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            // Oversized packed activations can still run one expert at a time.
            let fits = input.len() as u64 <= gpu.info().max_matrix_bytes / 4 / used as u64;
            static DEVICE_ROUTES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let grouped = fits && *GROUPED.get_or_init(|| {
                std::env::var_os("TULEELK_MOE_GROUPED_SWIGLU").is_none_or(|v| v != "0")
            });
            if grouped && *DEVICE_ROUTES.get_or_init(|| std::env::var_os("TULEELK_QWEN_DEVICE_ROUTES").is_none_or(|v| v != "0"))
                && model.family == Family::Qwen3Moe && width == 2048 && ffn == 768 && used == 8 && experts.len() == 128
                && model.catalog.metadata.get("general.file_type").and_then(crate::gguf::Value::as_u64) == Some(15)
                && gpu.info().device == 0x1586 && gpu.info().vendor == 0x1002
                && gpu.info().driver.eq_ignore_ascii_case("radv") {
                let groups = scratch.grouped.partition(&scratch.routes, experts.len());
                let mut matrices = Vec::new();
                let mut slots = Vec::new();
                for (expert, picks) in experts.iter().zip(groups) {
                    if picks.is_empty() { continue; }
                    matrices.push([&expert.gate, &expert.up, &expert.down].map(Matrix::descriptor));
                    slots.push(picks.as_slice());
                }
                if gpu.try_swiglu_ranked(&matrices, &model.weights, &slots, &scratch.routes, used, input, out)? {
                    return Ok(());
                }
            }
            if grouped
                && scratch.grouped.apply(
                    input,
                    out,
                    &scratch.routes,
                    used,
                    experts.len(),
                    width,
                    |groups, packed, result| {
                        let mut matrices = Vec::new();
                        let mut batches = Vec::new();
                        for (group, expert) in groups.iter().zip(experts) {
                            if !group.is_empty() {
                                matrices.push(
                                    [&expert.gate, &expert.up, &expert.down]
                                        .map(Matrix::descriptor),
                                );
                                batches.push(group.len());
                            }
                        }
                        gpu.try_independent_swiglu_groups(
                            &matrices,
                            &model.weights,
                            &batches,
                            packed,
                            result,
                        )
                    },
                )?
            {
                return Ok(());
            }
        }
        for ((token, outputs), selected) in input
            .chunks_exact(width)
            .zip(out.chunks_exact_mut(width))
            .zip(scratch.routes.chunks_exact(used))
        {
            outputs.fill(0.);
            for &(id, weight) in selected {
                experts[id].apply(
                    model,
                    token,
                    1,
                    &mut gate[..ffn],
                    &mut up[..ffn],
                    &mut scratch.expert_out,
                )?;
                for (result, value) in outputs.iter_mut().zip(&scratch.expert_out) {
                    *result += weight * value;
                }
            }
        }
        Ok(())
    }
}

pub(super) fn expert_bank(
    t: &Tensor,
    width: usize,
    height: usize,
    experts: usize,
) -> io::Result<Vec<Matrix>> {
    let bytes = size(crate::quant::row_bytes(t.kind, width)?, height)?;
    if t.dimensions != [width as u64, height as u64, experts as u64]
        || t.bytes != size(bytes, experts)? as u64
    {
        return Err(bad(format!(
            "expert bank {} has invalid shape or storage",
            t.name
        )));
    }
    let offset = usize::try_from(t.offset).map_err(|_| bad("expert bank exceeds address space"))?;
    (0..experts)
        .map(|i| {
            Ok(Matrix {
                offset: offset
                    .checked_add(size(bytes, i)?)
                    .ok_or_else(|| bad("expert offset overflow"))?,
                bytes,
                width,
                height,
                kind: t.kind,
            })
        })
        .collect()
}
