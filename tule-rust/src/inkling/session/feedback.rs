use super::super::cpu_feedback::{Placement, placement};
use super::{Control, Model, bad, normalize, projections};
use rayon::prelude::*;
use std::io;

#[cfg(feature = "gpu-vulkan")]
pub(super) fn lookahead_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::inkling::prompt_scheduling_stage("TULEELK_INKLING_FEEDBACK_LOOKAHEAD")
    })
}

#[cfg(feature = "gpu-vulkan")]
pub(super) fn attention_bridge_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::inkling::prompt_scheduling_stage("TULEELK_INKLING_FEEDBACK_ATTENTION_BRIDGE")
            && device_blend_enabled()
            && fused_enabled()
    })
}

#[cfg(feature = "gpu-vulkan")]
pub(super) fn shared_current_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TULEELK_INKLING_SHARED_FEEDBACK_CURRENT").is_some_and(|v|v=="1"))
}
#[cfg(feature = "gpu-vulkan")]
fn pair_scales(inputs: &[Vec<f32>], messages: &[Vec<f32>], width: usize) -> Vec<Vec<f32>> {
    inputs
        .iter()
        .zip(messages)
        .map(|(cur, msg)| {
            cur.par_chunks_exact(width)
                .zip(msg.par_chunks_exact(width))
                .map(|(c, m)| [c, m].map(|x| super::norm_scale(x, 1e-6)))
                .collect::<Vec<_>>()
                .into_flattened()
        })
        .collect()
}

#[cfg(feature = "gpu-vulkan")]
pub(super) fn prepare_attention(
    model: &Model,
    layer: usize,
    inputs: &[Vec<f32>],
    messages: &[Vec<f32>],
    controls: &[Control],
    gains: [&[f32]; 3],
) -> io::Result<Option<crate::gpu::InklingPromptFeedback>> {
    if !matches!(inputs.len(), 1|3)
        || controls.len() != 3
        || messages.len() != 3
        || (placement() == Placement::All && controls.iter().all(|c| c.cpu.is_some()))
    {
        return Ok(None);
    }
    let _span = super::profile::enter(super::profile::Phase::PromptFeedbackAttention);
    let gpu = projections::vulkan(model).expect("resident Vulkan feedback");
    let desc: Vec<_> = controls
        .iter()
        .map(|c| {
            [
                c.down.descriptor(),
                c.gain.descriptor(),
                c.forget.descriptor(),
            ]
        })
        .collect();
    let width = model.config.emb;
    let scales = if inputs.len()==1 {
        let common: Vec<_> = inputs[0].par_chunks_exact(width).map(|x|super::norm_scale(x,1e-6)).collect();
        messages.iter().map(|m| {
            m.par_chunks_exact(width).zip(&common).map(|(row,&c)|[c, super::norm_scale(row,1e-6)])
                .collect::<Vec<_>>().into_flattened()
        }).collect()
    } else { pair_scales(inputs,messages,width) };
    gpu.try_inkling_feedback_attention(
        &desc,
        &scales,
        inputs,
        messages,
        &model.weights,
        gains,
        model.config.eps,
        (model.id, layer),
    )
}

#[cfg(feature = "gpu-vulkan")]
pub(super) fn try_ffn(
    model: &Model,
    i: usize,
    input: &mut Vec<f32>,
    messages: &[Vec<f32>],
    controls: &[Control],
) -> io::Result<Option<Vec<f32>>> {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| {
        crate::inkling::prompt_scheduling_stage("TULEELK_INKLING_FEEDBACK_FFN_BRIDGE")
            && device_blend_enabled()
            && fused_enabled()
            && super::prompt_bridge::enabled()
    }) {
        return Ok(None);
    }
    let c = &model.config;
    if controls.len() != 1
        || c.experts != 128
        || c.used[i] != 8
        || input.len() / c.emb < 8
        || (placement() == Placement::All && controls[0].cpu.is_some())
    {
        return Ok(None);
    }
    let Some(gpu) = projections::vulkan(model) else {
        return Ok(None);
    };
    let _span = super::profile::enter(super::profile::Phase::PromptFeedbackExperts);
    let l = &model.layers[i];
    let inputs = std::slice::from_ref(input);
    let control = &controls[0];
    let desc = [[
        control.down.descriptor(),
        control.gain.descriptor(),
        control.forget.descriptor(),
    ]];
    let scales = pair_scales(inputs, messages, c.emb);
    let Some(plane) = gpu.try_inkling_feedback_ffn(
        &desc,
        &scales,
        inputs,
        messages,
        &model.weights,
        &l.ffn_norm,
        c.eps,
        (model.id, i),
    )?
    else {
        return Ok(None);
    };
    let banks: [_; 128] = std::array::from_fn(|id| {
        [
            l.up.part(id, 128).descriptor(),
            l.down.part(id, 128).descriptor(),
        ]
    });
    let mut out = super::zeros(input.len())?;
    if gpu.try_inkling_prefill_from_feedback(
        l.router.descriptor(),
        &banks,
        &l.router_bias,
        [c.beta, c.linear_beta],
        if c.scale == 0. { 1. } else { c.scale },
        &plane,
        &mut out,
    )? {
        return Ok(Some(out));
    }
    // The controller has already applied the gain and normalization. Continue from those rows.
    plane.finish(gpu, std::slice::from_mut(input))?;
    model.experts(i, input).map(Some)
}

pub(super) fn apply(
    model: &Model,
    inputs: &mut [Vec<f32>],
    messages: &[Vec<f32>],
    controls: &[Control],
) -> io::Result<()> {
    let _span = super::profile::enter(super::profile::Phase::Feedback);
    let count = inputs.len();
    debug_assert_eq!(messages.len(), count);
    debug_assert_eq!(controls.len(), count);
    let width = model.config.emb;
    let host = placement();
    let use_host = (host == Placement::All
        || (host == Placement::Decode && inputs[0].len() == width))
        && controls.iter().all(|c| c.cpu.is_some());
    #[cfg(feature = "gpu-vulkan")]
    let gpu = projections::vulkan(model).filter(|_| !use_host && fused_enabled());
    #[cfg(feature = "gpu-vulkan")]
    let desc: Vec<_> = if gpu.is_some() {
        controls
            .iter()
            .map(|c| {
                [
                    c.down.descriptor(),
                    c.gain.descriptor(),
                    c.forget.descriptor(),
                ]
            })
            .collect()
    } else {
        Vec::new()
    };
    #[cfg(feature = "gpu-vulkan")]
    let blend_gpu = gpu.filter(|_| inputs[0].len() / width >= 8 && device_blend_enabled());
    #[cfg(feature = "gpu-vulkan")]
    if let Some(gpu) = blend_gpu {
        let scales = pair_scales(inputs, messages, width);
        if gpu.try_inkling_feedback_scaled_in_place(&desc, &scales, inputs, messages, &model.weights)? {
            return Ok(());
        }
    }
    let pair_timer = use_host.then(|| super::profile::enter(super::profile::Phase::FeedbackCpuPair));
    let pairs: Vec<Vec<f32>> = inputs
        .iter()
        .zip(messages)
        .map(|(input, msg)| {
            let mut pair = Vec::with_capacity(2 * input.len());
            for (cur, m) in input.chunks_exact(width).zip(msg.chunks_exact(width)) {
                let start = pair.len();
                pair.extend_from_slice(cur);
                pair.extend_from_slice(m);
                normalize(&mut pair[start..], width, None, 1e-6);
            }
            pair
        })
        .collect();
    drop(pair_timer);
    #[cfg(feature = "gpu-vulkan")]
    if let Some(gpu) = blend_gpu {
        let mut output: Vec<_> = inputs
            .iter()
            .map(|x| super::zeros(x.len()))
            .collect::<io::Result<_>>()?;
        let mut slices: Vec<_> = output.iter_mut().map(Vec::as_mut_slice).collect();
        if gpu.try_inkling_feedback_blend(
            &desc,
            &pairs,
            inputs,
            messages,
            &model.weights,
            &mut slices,
        )? {
            for (target, computed) in inputs.iter_mut().zip(output) {
                *target = computed;
            }
            return Ok(());
        }
    }
    if use_host {
        let run = |i: usize| {
            controls[i]
                .cpu
                .as_ref()
                .expect("resident CPU controller")
                .project(&pairs[i])
        };
        let projection_timer = super::profile::enter(super::profile::Phase::FeedbackCpuProjection);
        let results: Vec<_> = if count == 1 {
            vec![run(0)?]
        } else {
            (0..count)
                .into_par_iter()
                .map(run)
                .collect::<io::Result<_>>()?
        };
        drop(projection_timer);
        let _blend_timer = super::profile::enter(super::profile::Phase::Blend);
        if inputs[0].len() == width && width >= 1024 {
            inputs.par_iter_mut().zip(messages).zip(&results).for_each(|((cur, msg), gates)| {
                let (gain, forget) = gates.split_at(width);
                cur.par_chunks_mut(512)
                    .zip(msg.par_chunks(512))
                    .zip(gain.par_chunks(512))
                    .zip(forget.par_chunks(512))
                    .for_each(|(((cur, msg), gain), forget)| blend_values(cur, msg, gain, forget));
            });
            return Ok(());
        }
        for ((cur, msg), result) in inputs.iter_mut().zip(messages).zip(results) {
            let apply = |(t, row): (usize, &mut [f32])| {
                let (gain, forget) = result[2 * t * width..2 * (t + 1) * width].split_at(width);
                blend_values(row, &msg[t * width..(t + 1) * width], gain, forget);
            };
            if cur.len() >= width.saturating_mul(8) {
                cur.par_chunks_exact_mut(width).enumerate().for_each(apply);
            } else {
                cur.chunks_exact_mut(width).enumerate().for_each(apply);
            }
        }
        return Ok(());
    }
    #[cfg(feature = "gpu-vulkan")]
    if let Some(gpu) = gpu {
        let mut gains = Vec::with_capacity(2 * count);
        for x in inputs.iter() {
            gains.push(super::zeros(x.len())?);
            gains.push(super::zeros(x.len())?);
        }
        let mut slices: Vec<_> = gains.iter_mut().map(Vec::as_mut_slice).collect();
        if gpu.try_inkling_feedback(&desc, &pairs, &model.weights, &mut slices)? {
            for ((cur, msg), g) in inputs.iter_mut().zip(messages).zip(gains.chunks_exact(2)) {
                blend(width, cur, msg, &g[0], &g[1]);
            }
            return Ok(());
        }
    }
    for (((cur, msg), p), ctrl) in inputs.iter_mut().zip(messages).zip(&pairs).zip(controls) {
        let gate = ctrl.down.project(model, p)?;
        let projected =
            projections::project(model, &[(ctrl.gain, &gate[..]), (ctrl.forget, &gate[..])])?;
        let [gain, forget] = projected.as_slice() else {
            return Err(bad("missing feedback projection"));
        };
        blend(width, cur, msg, gain, forget);
    }
    Ok(())
}

#[cfg(feature = "gpu-vulkan")]
fn fused_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var_os("TULEELK_INKLING_FUSED_FEEDBACK").is_none_or(|v| v != "0"))
}

#[cfg(feature = "gpu-vulkan")]
fn device_blend_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var_os("TULEELK_INKLING_DEVICE_BLEND").is_none_or(|v| v != "0"))
}

fn blend(width: usize, input: &mut [f32], msg: &[f32], gain: &[f32], forget: &[f32]) {
    let _span = super::profile::enter(super::profile::Phase::Blend);
    if input.len() >= width.saturating_mul(8) {
        input
            .par_chunks_exact_mut(width)
            .zip(msg.par_chunks_exact(width))
            .zip(gain.par_chunks_exact(width))
            .zip(forget.par_chunks_exact(width))
            .for_each(|(((cur, m), g), f)| blend_values(cur, m, g, f));
    } else {
        blend_values(input, msg, gain, forget);
    }
}

fn blend_values(input: &mut [f32], msg: &[f32], gain: &[f32], forget: &[f32]) {
    for (((cur, &m), &g), &f) in input.iter_mut().zip(msg).zip(gain).zip(forget) {
        *cur = (*cur - f.tanh() * *cur) + g.tanh() * m;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parallel_blending_keeps_per_channel_values_exact() {
        let v: Vec<_> = (0..300)
            .map(|i| ((i * 57) % 199) as f32 / 21. - 4.)
            .collect();
        let (msg, gain, forget) = (&v[..150], &v[1..151], &v[2..152]);
        let mut expected = v[3..153].to_vec();
        let mut actual = expected.clone();
        blend_values(&mut expected, msg, gain, forget);
        blend(15, &mut actual, msg, gain, forget);
        assert_eq!(expected, actual);
    }
}
