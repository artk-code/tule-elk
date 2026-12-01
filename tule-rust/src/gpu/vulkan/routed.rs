//! Shared input gather and weighted expert reduction for the fused GLM path.
use super::{device_error, invalid, ExpertDispatch};
use std::io;

pub(super) enum Routing<'a> {
    Shared(&'a [&'a [(usize, f32)]]),
    Ranked { slots: &'a [&'a [usize]], routes: &'a [(usize, f32)], used: usize },
}

pub(super) struct RoutedLayout {
    ranked: bool,
    input_width: u32,
    output_width: u32,
    tokens: u32,
    gather: Vec<u32>,
    combine: Vec<u32>,
}

impl RoutedLayout {
    pub(super) fn new(groups: &[ExpertDispatch], routes: &[&[(usize, f32)]]) -> io::Result<Self> {
        let first = &groups[0];
        let input_width = first.projections[0].matrix.width as u32;
        let output_width = first.projections[2].matrix.height as u32;
        let mut gather = Vec::new();
        let mut combine_rows = vec![Vec::new(); first.batch];
        for token in 0..first.batch as u32 {
            gather.extend([token * input_width, token, 0, 0]);
        }
        for (group, picks) in groups[1..].iter().zip(routes) {
            if group.batch != picks.len()
                || group.projections[0].matrix.width != input_width as usize
                || group.projections[2].matrix.height != output_width as usize
            {
                return Err(invalid("Vulkan routed expert shape mismatch"));
            }
            for (row, &(token, weight)) in picks.iter().enumerate() {
                let picks = combine_rows
                    .get_mut(token)
                    .filter(|_| weight.is_finite())
                    .ok_or_else(|| invalid("Vulkan expert route is out of bounds or nonfinite"))?;
                let output_row = (group.output_offset / 4) as u32 + row as u32 * output_width;
                gather.extend([
                    (group.input_offset / 4) as u32 + row as u32 * input_width,
                    token as u32,
                    output_row,
                    weight.to_bits(),
                ]);
                picks.push(output_row);
            }
        }
        let mut combine = vec![0; first.batch + 1];
        for (token, picks) in combine_rows.into_iter().enumerate() {
            combine[token] = combine.len() as u32;
            combine.extend(picks);
        }
        combine[first.batch] = combine.len() as u32;
        Ok(Self {
            ranked: false,
            input_width,
            output_width,
            tokens: first.batch as u32,
            gather,
            combine,
        })
    }

    pub(super) fn ranked(groups: &[ExpertDispatch], slots: &[&[usize]], routes: &[(usize, f32)], used: usize) -> io::Result<Self> {
        if used == 0 || !routes.len().is_multiple_of(used) || groups.len() != slots.len() {
            return Err(invalid("invalid ranked routes"));
        }
        let tokens = routes.len() / used;
        let input_width = groups[0].projections[0].matrix.width as u32;
        let output_width = groups[0].projections[2].matrix.height as u32;
        let mut gather = Vec::with_capacity(4 * routes.len());
        let mut combine = vec![0; tokens + 1 + routes.len()];
        for token in 0..=tokens {
            combine[token] = (tokens + 1 + token * used) as u32;
        }
        for (group, &picks) in groups.iter().zip(slots) {
            if group.batch != picks.len() { return Err(invalid("expert group size mismatch")); }
            for (row, &slot) in picks.iter().enumerate() {
                let &(_, weight) = routes.get(slot).ok_or_else(|| invalid("invalid expert slot"))?;
                let output = (group.output_offset / 4) as u32 + row as u32 * output_width;
                gather.extend([(group.input_offset / 4) as u32 + row as u32 * input_width,
                    (slot / used) as u32, output, weight.to_bits()]);
                // Store in the router's top-k order even when execution is grouped by expert.
                combine[tokens + 1 + slot] = output;
            }
        }
        Ok(Self { ranked: true, input_width, output_width, tokens: tokens as u32, gather, combine })
    }

    pub(super) fn sizes(&self) -> [u64; 4] {
        [
            u64::from(self.input_width) * u64::from(self.tokens) * 4,
            self.gather.len() as u64 * 4,
            self.combine.len() as u64 * 4,
            u64::from(self.output_width) * u64::from(self.tokens) * 4,
        ]
    }

    pub(super) fn upload_bytes(&self) -> u64 {
        self.sizes()[..3].iter().sum()
    }

    pub(super) fn is_single_token(&self) -> bool { self.tokens == 1 }

    pub(super) fn single_token_weight(&self, slot: usize) -> u32 {
        if !self.ranked && slot == 0 {
            1.0f32.to_bits()
        } else {
            self.gather[slot * 4 + 3]
        }
    }

    pub(super) fn gather_groups(&self) -> [u32; 3] {
        [
            self.input_width.div_ceil(128),
            (self.gather.len() / 4) as u32,
            1,
        ]
    }

    pub(super) fn scale_groups(&self) -> [u32; 3] {
        [
            self.output_width.div_ceil(128),
            (self.gather.len() / 4) as u32,
            1,
        ]
    }

    pub(super) fn combine_groups(&self) -> [u32; 3] {
        [self.output_width.div_ceil(128), self.tokens, 1]
    }
}

pub(super) struct RoutedWorkspace {
    pub gather: wgpu::ComputePipeline,
    pub scale: wgpu::ComputePipeline,
    pub combine: wgpu::ComputePipeline,
    pub buffers: [wgpu::Buffer; 4],
    pub parameters: wgpu::Buffer,
}

const LABELS: [&str; 4] = [
    "GLM shared FFN input",
    "GLM expert gather map",
    "GLM expert combine map",
    "GLM combined FFN",
];

fn storage(device: &wgpu::Device, index: usize, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(LABELS[index]),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

impl RoutedWorkspace {
    pub(super) fn new(device: &wgpu::Device, sizes: [u64; 4]) -> io::Result<Self> {
        let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tule Elk GLM expert gather and reduction"),
            source: wgpu::ShaderSource::Wgsl(include_str!("routed.wgsl").into()),
        });
        let pipeline = |name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let result = Self {
            gather: pipeline("gather"),
            scale: pipeline("scale_experts"),
            combine: pipeline("combine"),
            buffers: std::array::from_fn(|i| storage(device, i, sizes[i])),
            parameters: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GLM routed expert shape"),
                size: 32,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };
        if let Some(error) = pollster::block_on(validation_scope.pop()) {
            return Err(device_error(format!(
                "Vulkan GLM expert data movement compilation failed: {error}"
            )));
        }
        Ok(result)
    }

    pub(super) fn reserve(&mut self, device: &wgpu::Device, sizes: [u64; 4]) {
        for (i, (buffer, size)) in self.buffers.iter_mut().zip(sizes).enumerate() {
            if buffer.size() < size {
                *buffer = storage(device, i, size);
            }
        }
    }

    pub(super) fn upload(
        &self,
        queue: &wgpu::Queue,
        layout: &RoutedLayout,
        input: &[f32],
    ) -> io::Result<()> {
        let [input_buffer, gather, combine, _] = &self.buffers;
        super::write_rows(
            queue,
            input_buffer,
            layout.sizes()[0],
            input.iter().copied(),
        )?;
        let write_u32 = |buffer, values: &[u32]| {
            let bytes: Vec<_> = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            queue.write_buffer(buffer, 0, &bytes);
        };
        write_u32(gather, &layout.gather);
        write_u32(combine, &layout.combine);
        write_u32(
            &self.parameters,
            &[
                layout.input_width,
                layout.output_width,
                layout.tokens,
                (layout.gather.len() / 4) as u32,
                u32::from(layout.ranked), 0, 0, 0,
            ],
        );
        Ok(())
    }

    pub(super) fn bytes(&self) -> u64 {
        32 + self.buffers.iter().map(wgpu::Buffer::size).sum::<u64>()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{MatrixDescriptor, VulkanBackend};
    use std::sync::Arc;

    #[test]
    #[ignore = "requires a Vulkan compute device"]
    fn ranked_experts_preserve_token_identity_without_a_shared_expert() {
        let gpu = VulkanBackend::with_device(None).unwrap();
        let width = 8;
        let mut bytes = Vec::new();
        let mut matrices = Vec::new();
        for expert in 0..4 {
            matrices.push(std::array::from_fn(|projection| {
                let matrix = MatrixDescriptor { offset: bytes.len(), kind: 0, width, height: width };
                for i in 0..width * width {
                    let value = if i % (width + 1) == 0 { (1 + expert + projection) as f32 } else { 0.0 };
                    bytes.extend(value.to_le_bytes());
                }
                matrix
            }));
        }
        let weights = Arc::new(bytes);
        // Every group has one row, but those rows belong to two different tokens.
        let input: Vec<_> = (1..=2 * width).map(|i| i as f32 / 8.0).collect();
        let routes = [(3, 0.75), (1, 0.25), (0, 0.625), (2, 0.375)];
        let slots: [&[usize]; 4] = [&[2], &[1], &[3], &[0]];
        let mut reference = vec![0.0; input.len()];
        for (slot, &(expert, weight)) in routes.iter().enumerate() {
            let token = slot / 2;
            let range = token * width..(token + 1) * width;
            let mut projected = vec![0.0; width];
            gpu.swiglu(matrices[expert], &weights, &input[range.clone()], 1, &mut projected).unwrap();
            for (dst, value) in reference[range].iter_mut().zip(projected) { *dst += weight * value; }
        }
        let mut output = vec![0.0; input.len()];
        assert!(gpu.try_swiglu_ranked(&matrices, &weights, &slots, &routes, 2, &input, &mut output).unwrap());
        assert_eq!(output, reference);
        gpu.set_weight_budget(Some((3 * width * width * 4) as u64)).unwrap();
        assert!(!gpu.try_swiglu_ranked(&matrices, &weights, &slots, &routes, 2, &input, &mut output).unwrap());
    }
}
