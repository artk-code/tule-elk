//! Hand the raw prompt attention projection to the resident expert kernels.
//! The host still owns the canonical history used by a fork or rewind.
use super::*;

pub(super) enum LayerOutput {
    Complete(Vec<f32>),
    Attention(Vec<f32>),
}

pub(super) fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("TULEELK_INKLING_PROMPT_BRIDGE").is_some_and(|v| v == "1")
            && std::env::var_os("TULEELK_INKLING_GPU_PREFILL").is_some_and(|v| v == "1")
            && std::env::var_os("TULEELK_INKLING_FUSED_EXPERTS").is_none_or(|v| v != "0")
    })
}

impl Model {
    pub(super) fn try_prompt_layer(
        &self,
        i: usize,
        cache: &mut Cache,
        start: usize,
        inputs: &[Vec<f32>],
        cur: &[f32],
        blocks: &mut Vec<Block>,
    ) -> io::Result<Option<LayerOutput>> {
        let _span = profile::enter(profile::Phase::PromptAttentionExperts);
        let c = &self.config;
        let l = &self.layers[i];
        let gpu = projections::vulkan(self).expect("resident Vulkan attention");
        let q = self.query_inputs(l, &inputs[0]);
        let batch = q.batch;
        let keep = c.conv - 1;
        let tails = Convolution::tail_ranges(start, batch, keep);
        let sources = if inputs.len() == 1 {
            [inputs[0].as_slice(); 2]
        } else {
            [inputs[1].as_slice(), inputs[2].as_slice()]
        };
        let kv = self.kv_inputs(l, sources, &cache.conv, &tails);
        let frame = self.attention_view(i, start, &cache.keys, &cache.values);
        let Some(attention) = gpu.inkling_attention_prefill_deferred(
            &mut cache.device,
            &frame.vulkan_frame((self.id, i)),
            &q,
            &kv,
            l.o.descriptor(),
            &self.weights,
        )?
        else {
            return Ok(None);
        };

        let new_block = i
            .is_multiple_of(c.block)
            .then(|| Block::new(cur.to_vec(), c.emb));
        static TAIL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let tail = *TAIL.get_or_init(|| {
            crate::inkling::prompt_scheduling_stage("TULEELK_INKLING_PROMPT_BRIDGE_TAIL")
        });
        let bridge = crate::gpu::InklingPromptBridge {
            attention: &attention,
            residual: new_block.is_none().then_some(cur),
            blocks: blocks
                .iter()
                .chain(new_block.iter())
                .map(Block::values)
                .collect(),
            query: &l.ffn_query,
            gain: &l.ffn_norm,
            weights: &l.conv[2],
            history: &cache.conv[2].history,
            tail: tail.then_some(crate::gpu::InklingPromptTail {
                weights: &l.conv[3],
                history: &cache.conv[3].history,
                ranges: &tails,
            }),
            epsilon: c.eps,
            layer: (self.id, i),
        };
        let banks: [_; 128] = std::array::from_fn(|id| {
            [
                l.up.part(id, 128).descriptor(),
                l.down.part(id, 128).descriptor(),
            ]
        });
        let mut residual = zeros(cur.len())?;
        let mut experts = zeros(if tail {
            tails.iter().map(|r| r.len()).sum::<usize>() * c.emb
        } else {
            cur.len()
        })?;
        let used = gpu.try_inkling_prefill_bridge(
            l.router.descriptor(),
            &banks,
            &l.router_bias,
            [c.beta, c.linear_beta],
            if c.scale == 0. { 1. } else { c.scale },
            &bridge,
            &mut residual,
            &mut experts,
        )?;
        let mut host = crate::gpu::InklingDeviceKvOutput::default();
        let mut raw = Vec::new();
        let conv_rows = attention.finish(gpu, &mut host, (!used).then_some(&mut raw))?;
        cache.commit_attention_kv(&mut host, c.dim(i) * c.kv_heads[i], batch, keep, start, &tails)?;
        if !used {
            if raw.len() != cur.len() {
                return Err(bad("invalid prompt attention fallback"));
            }
            let attn = cache.conv[2].apply(&raw, c.emb, &l.conv[2], None, start);
            return Ok(Some(LayerOutput::Attention(attn)));
        }
        if conv_rows.len() != tails.iter().map(|r| r.len()).sum::<usize>() * c.emb {
            return Err(bad("invalid prompt attention convolution checkpoints"));
        }
        cache.conv[2].append_tails(&conv_rows, c.emb, keep, start, &tails);
        if let Some(block) = new_block {
            blocks.push(block);
        }
        if tail {
            cache.conv[3].append_tails(&experts, c.emb, keep, start, &tails);
        } else {
            let convolved = cache.conv[3].apply(&experts, c.emb, &l.conv[3], None, start);
            add(&mut residual, &convolved);
        }
        Ok(Some(LayerOutput::Complete(residual)))
    }
}
