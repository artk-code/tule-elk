use super::{
    buffer_range, device_error, invalid, memory_headroom, Dispatch, DispatchGroups, DispatchSink, Inner,
    full::profile::ATTENTION_PROJECTION_LABELS, Projection, VulkanBackend,
};
use crate::{gpu::MatrixDescriptor, weight_source::WeightSource};
use std::{
    io,
    num::NonZeroU64,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

pub(crate) struct MlaLayer<'a> {
    pub matrices: [MatrixDescriptor; 6],
    pub gains: [&'a [f32]; 3],
}

pub(crate) struct MlaRouter<'a> {
    pub matrix: MatrixDescriptor,
    pub gain: &'a [f32],
    pub normalized: &'a mut [f32],
    pub logits: &'a mut [f32],
}

pub(crate) struct MlaStep<'a> {
    pub batch: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub rank: usize,
    pub rope_dim: usize,
    pub start: usize,
    pub max_context: usize,
    pub epsilon: f32,
    pub factors: &'a [f32],
}

/// A cache belongs to one layer in one session. The active prefix length lives
/// in the session, so a rewind only changes what future kernels can read.
pub(crate) struct MlaCache {
    owner: Arc<AtomicU64>,
    pub(super) storage: Option<KvStorage>,
}

pub(super) struct KvStorage {
    owner: Arc<AtomicU64>,
    pub(super) buffer: wgpu::Buffer,
    pub(super) row_bytes: u64,
}

impl Drop for KvStorage {
    fn drop(&mut self) {
        self.owner.fetch_sub(self.buffer.size(), Ordering::Relaxed);
    }
}

impl MlaCache {
    pub(crate) fn bytes(&self) -> usize {
        self.storage
            .as_ref()
            .map_or(0, |storage| storage.buffer.size() as usize)
    }

    pub(super) fn grow(
        &self,
        inner: &mut Inner,
        row_bytes: u64,
        step: &MlaStep<'_>,
        projection_weights: u64,
    ) -> io::Result<Option<KvStorage>> {
        self.grow_rows(
            inner, row_bytes, step.start, step.start + step.batch, step.max_context,
            projection_weights,
        )
    }

    pub(super) fn grow_rows(
        &self,
        inner: &mut Inner,
        row_bytes: u64,
        start: usize,
        end: usize,
        max_context: usize,
        projection_weights: u64,
    ) -> io::Result<Option<KvStorage>> {
        let old = self.bytes() as u64;
        if !Arc::ptr_eq(&self.owner, &inner.kv_bytes) || start as u64 * row_bytes > old {
            return Err(invalid(
                "Vulkan cache belongs to another device or has an incomplete prefix",
            ));
        }
        let needed = end as u64;
        let prior_rows = old / row_bytes;
        if needed <= prior_rows {
            return Ok(None);
        }
        let capacity = needed.max(32).max(prior_rows.saturating_mul(2));
        let mut ceiling = (max_context as u64).min(inner.max_matrix_bytes / row_bytes);
        if let Some(target) = inner.memory_target {
            // Count both buffers until the device has copied the old prefix.
            let room = target
                .saturating_sub(memory_headroom(target))
                .saturating_sub(inner.kv_bytes.load(Ordering::Relaxed))
                .saturating_sub(projection_weights);
            ceiling = ceiling.min(room / row_bytes);
        }
        if ceiling < needed {
            return Err(invalid(
                "Vulkan KV growth exceeds the GPU VRAM target or device buffer limit",
            ));
        }
        let bytes = capacity.min(ceiling) * row_bytes;
        self.owner.fetch_add(bytes, Ordering::Relaxed);
        inner.evict_until(0, |_| false);
        let allocation_scope = inner.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffer = inner.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tule Elk demand-allocated KV"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let storage = KvStorage {
            owner: self.owner.clone(),
            buffer,
            row_bytes,
        };
        if let Some(error) = pollster::block_on(allocation_scope.pop()) {
            return Err(device_error(format!(
                "failed to allocate Vulkan KV buffer: {error}"
            )));
        }
        Ok(Some(storage))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MlaKvFormat {
    F32,
    PackedF16,
}

impl MlaKvFormat {
    fn row_bytes(self, width: usize) -> usize {
        width * match self {
            Self::F32 => 4,
            Self::PackedF16 => 2,
        }
    }

    pub(super) fn requested(rank: usize, rope_dim: usize) -> Self {
        // Reduced cache precision can change the model's logits.
        // Pack a complete pair of channels per storage word. This also
        // guarantees that device-to-device prefix copies align to four bytes.
        if rank % 2 == 0
            && rope_dim % 2 == 0
            && std::env::var_os("TULEELK_MLA_KV").is_some_and(|value| value == "f16")
        {
            Self::PackedF16
        } else {
            Self::F32
        }
    }

    fn shaders(self) -> [&'static str; 2] {
        match self {
            Self::F32 => [
                concat!(include_str!("mla_cache_f32.wgsl"), include_str!("mla.wgsl")),
                concat!(
                    include_str!("mla_decode_cache_f32.wgsl"),
                    include_str!("mla_decode.wgsl")
                ),
            ],
            Self::PackedF16 => [
                concat!(include_str!("mla_cache_f16.wgsl"), include_str!("mla.wgsl")),
                concat!(
                    include_str!("mla_decode_cache_f16.wgsl"),
                    include_str!("mla_decode.wgsl")
                ),
            ],
        }
    }
}

pub(super) struct MlaWorkspace {
    kv_format: MlaKvFormat,
    normalize_input: wgpu::ComputePipeline,
    normalize_query: wgpu::ComputePipeline,
    pub(super) normalize_ffn: wgpu::ComputePipeline,
    cache_keys: wgpu::ComputePipeline,
    attend: wgpu::ComputePipeline,
    attend_decode: Option<wgpu::ComputePipeline>,
    attend_paired_short: Option<wgpu::ComputePipeline>,
    attend_grouped: Option<wgpu::ComputePipeline>,
    attend_grouped_decode: Option<wgpu::ComputePipeline>,
    grouped_decode_enabled: bool,
    attend_tiled: Option<wgpu::ComputePipeline>,
    merge: wgpu::ComputePipeline,
    upload: wgpu::Buffer,
    pub(super) storage: [wgpu::Buffer; 8],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ShortDecode {
    Disabled,
    PerHead,
    Paired,
}

pub(super) struct MlaGrid {
    pub batch: u32,
    pub rows: u32,
    pub shards: u32,
    pub shard_size: u32,
    pub short_decode: ShortDecode,
    pub(super) grouped_prefill: bool,
    pub(super) grouped_decode: bool,
}

pub(super) const LONG_DECODE_SHARDS: usize = 256;

impl MlaGrid {
    pub(super) fn new(batch: usize, heads: usize, keys: usize) -> Self {
        Self::new_with_tiles(batch, heads, keys, 4)
    }

    pub(super) fn new_with_tiles(batch: usize, heads: usize, keys: usize, target: usize) -> Self {
        let rows = batch * heads;
        // Keep independent workgroups for decode, with bounded scratch for
        // wider prompt batches.
        let max_shards = (1024 / rows).clamp(1, 64);
        let tiles = keys.div_ceil(16);
        let tiles_per_shard = tiles.div_ceil(tiles.div_ceil(target).min(max_shards));
        Self {
            batch: batch as u32,
            rows: rows as u32,
            shards: tiles.div_ceil(tiles_per_shard) as u32,
            shard_size: (tiles_per_shard * 16) as u32,
            short_decode: ShortDecode::Disabled,
            grouped_prefill: false,
            grouped_decode: false,
        }
    }

    pub(super) fn with_attention_shape(mut self, rank: usize, rope_dim: usize, head_dim: usize, paired: bool) -> Self {
        // One invocation writes four aligned latent columns. The query and
        // all scores in the shard must fit in workgroup memory.
        let short = self.batch == 1
            && self.shard_size <= 64
            && (4..=512).contains(&rank)
            && rank % 4 == 0
            && rope_dim % 4 == 0
            && rope_dim <= 2048 - rank
            && head_dim % 4 == 0;
        let shares_latent_rows = rank == 512
            && rope_dim == 64
            && head_dim == 256
            && self.rows % (self.batch * 4) == 0;
        // Small grids have too few paired workgroups to fill Strix Halo. The
        // short shader's cache layout and output shape stay valid across the switch.
        self.short_decode = if !short {
            ShortDecode::Disabled
        } else if paired && shares_latent_rows && self.shards * self.shard_size >= 512 {
            ShortDecode::Paired
        } else {
            ShortDecode::PerHead
        };
        self.grouped_prefill = self.batch >= 16 && shares_latent_rows;
        self.grouped_decode = self.batch == 1 && !short && shares_latent_rows;
        self
    }

    pub(super) fn with_long_decode(mut self, keys: usize, max_shards: usize) -> Self {
        // A 64-key shard fits the vectorized single-token kernel. Keep its
        // scratch bounded to a fixed number of shards for very long contexts.
        let shards = keys.div_ceil(64);
        if self.batch == 1 && self.shard_size > 64 && shards <= max_shards {
            self.shards = shards as u32;
            self.shard_size = 64;
        }
        self
    }

    pub(super) fn uniform(
        &self,
        step: &MlaStep<'_>,
        embedding: usize,
        query_rank: usize,
        factor_offset: u32,
    ) -> [u32; 16] {
        [
            self.batch,
            step.heads as u32,
            step.head_dim as u32,
            query_rank as u32,
            step.rank as u32,
            step.rope_dim as u32,
            step.start as u32,
            self.shards,
            self.shard_size,
            embedding as u32,
            (step.head_dim as f32).sqrt().recip().to_bits(),
            step.epsilon.to_bits(),
            factor_offset,
            0,
            0,
            0,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::{LONG_DECODE_SHARDS, MlaGrid, ShortDecode};

    #[test]
    fn short_decode_uses_aligned_single_token_shards() {
        let decode = |keys| MlaGrid::new(1, 20, keys).with_attention_shape(512, 64, 256, true);
        assert_eq!(decode(35).short_decode, ShortDecode::PerHead);
        assert_eq!(decode(447).short_decode, ShortDecode::PerHead);
        assert_eq!(decode(512).short_decode, ShortDecode::Paired);
        assert_eq!(MlaGrid::new(1, 20, 2048).with_attention_shape(512, 64, 256, false).short_decode,
                   ShortDecode::PerHead);

        // A recorded plan needs the kernel choice as well as its shard count.
        let short = decode(2624);
        let long = decode(3265);
        assert_eq!(short.shards, long.shards);
        assert_eq!(short.short_decode, ShortDecode::Paired);
        assert_eq!(long.short_decode, ShortDecode::Disabled);
        assert!(!short.grouped_decode);
        assert!(long.grouped_decode);

        let prefill = MlaGrid::new(64, 20, 10240).with_attention_shape(512, 64, 256, true);
        let unaligned_rope = MlaGrid::new(1, 20, 64).with_attention_shape(512, 62, 256, true);
        assert_eq!(prefill.short_decode, ShortDecode::Disabled);
        assert!(prefill.grouped_prefill);
        assert_eq!(unaligned_rope.short_decode, ShortDecode::Disabled);
        assert!(!unaligned_rope.grouped_decode);
    }

    #[test]
    fn long_decode_shares_the_fast_kernel_with_a_fixed_scratch_limit() {
        let grid = |keys| MlaGrid::new_with_tiles(1, 20, keys, 2)
            .with_long_decode(keys, LONG_DECODE_SHARDS)
            .with_attention_shape(512, 64, 256, false);
        let last = 64 * LONG_DECODE_SHARDS;
        assert_eq!(grid(11_135).shards, 174);
        assert_eq!(grid(last).short_decode, ShortDecode::PerHead);
        assert_eq!(grid(last).shards, LONG_DECODE_SHARDS as u32);
        assert_eq!(grid(last + 1).short_decode, ShortDecode::Disabled);
        assert_eq!(MlaGrid::new(1, 20, 11_135).with_long_decode(11_135, 0)
            .with_attention_shape(512, 64, 256, true).short_decode, ShortDecode::Disabled);
    }
}

pub(super) struct MlaBindings<'a> {
    pub input: wgpu::BindingResource<'a>,
    pub gains: wgpu::BindingResource<'a>,
    pub factors: wgpu::BindingResource<'a>,
    pub parameters: wgpu::BindingResource<'a>,
    pub cache: &'a wgpu::Buffer,
    pub output: Option<&'a wgpu::Buffer>,
}

const STORAGE_LABELS: [&str; 8] = [
    "GLM normalized rows",
    "GLM query latent",
    "GLM query heads",
    "GLM new latent rows",
    "GLM absorbed query heads",
    "GLM attended latent",
    "GLM attention split workspace",
    "GLM router logits",
];

fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

#[allow(unsafe_code)]
fn fragment_mla_pipeline(device: &wgpu::Device) -> Option<wgpu::ComputePipeline> {
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let entries = [0, 1, 2, 3, 4, 5].map(|binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: if binding == 5 {
                wgpu::BufferBindingType::Uniform
            } else {
                wgpu::BufferBindingType::Storage { read_only: binding < 4 }
            },
            min_binding_size: None,
            has_dynamic_offset: false,
        },
        count: None,
    });
    let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Tule Elk MLA fragment bindings"),
        entries: &entries,
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Tule Elk MLA fragment layout"),
        bind_group_layouts: &[Some(&group)],
        immediate_size: 0,
    });
    // The selector requires a 512+64 F16 cache padded to a 64-key block.
    // The shader masks keys beyond the causal prefix and bounds its tail writes.
    let module = unsafe {
        device.create_shader_module_passthrough(wgpu::include_spirv_raw!("mla_fragment.spv"))
    };
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Tule Elk MLA fragment accumulation"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let validation = pollster::block_on(validation.pop());
    let internal = pollster::block_on(internal.pop());
    if let Some(error) = validation.or(internal) {
        eprintln!("Vulkan fragment MLA unavailable ({error}), using the WGSL matrix kernel");
        None
    } else {
        eprintln!("Vulkan cooperative MLA fragment accumulation selected");
        Some(pipeline)
    }
}

impl MlaWorkspace {
    pub(super) fn new(
        inner: &Inner,
        sizes: [u64; 8],
        upload_bytes: u64,
        kv_format: MlaKvFormat,
    ) -> io::Result<Self> {
        if kv_format == MlaKvFormat::PackedF16 {
            match Self::create(inner, sizes, upload_bytes, kv_format) {
                Ok(workspace) => return Ok(workspace),
                Err(error) => eprintln!("Vulkan packed MLA cache unavailable ({error})"),
            }
        }
        Self::create(inner, sizes, upload_bytes, MlaKvFormat::F32)
    }

    fn create(
        inner: &Inner,
        sizes: [u64; 8],
        upload_bytes: u64,
        kv_format: MlaKvFormat,
    ) -> io::Result<Self> {
        let device = &inner.device;
        let internal_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let [attention_source, decode_source] = kv_format.shaders();
        let preparation = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tule Elk GLM attention preparation"),
            source: wgpu::ShaderSource::Wgsl(include_str!("mla_prep.wgsl").into()),
        });
        let attention = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tule Elk GLM causal attention"),
            source: wgpu::ShaderSource::Wgsl(attention_source.into()),
        });
        let pipeline = |module: &wgpu::ShaderModule, name: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let cache_entry = match kv_format {
            MlaKvFormat::F32 => "cache_keys",
            MlaKvFormat::PackedF16 => "cache_keys_f16",
        };
        let mut workspace = Self {
            kv_format,
            normalize_input: pipeline(&preparation, "normalize_input"),
            normalize_query: pipeline(&preparation, "normalize_query"),
            normalize_ffn: pipeline(&preparation, "normalize_ffn"),
            cache_keys: pipeline(&preparation, cache_entry),
            attend: pipeline(&attention, "attend"),
            attend_decode: None,
            attend_paired_short: None,
            attend_grouped: None,
            attend_grouped_decode: None,
            grouped_decode_enabled: kv_format == MlaKvFormat::PackedF16
                && std::env::var_os("TULEELK_MLA_GROUPED_DECODE").is_none_or(|value| value != "0"),
            attend_tiled: None,
            merge: pipeline(&attention, "merge"),
            upload: upload_buffer(device, upload_bytes),
            storage: std::array::from_fn(|i| storage(device, STORAGE_LABELS[i], sizes[i])),
        };
        let validation = pollster::block_on(validation_scope.pop());
        let internal = pollster::block_on(internal_scope.pop());
        if let Some(error) = validation.or(internal) {
            return Err(device_error(format!(
                "Vulkan GLM attention compilation failed: {error}"
            )));
        }

        let adapter = device.adapter_info();
        if device.features().contains(wgpu::Features::SUBGROUP)
            && adapter.subgroup_min_size >= 32
            && adapter.subgroup_max_size <= 128
            && std::env::var_os("TULEELK_MLA_FAST_DECODE").is_none_or(|value| value != "0")
        {
            // Keep the generic pipeline available if an adapter rejects the
            // specialized subgroup shader despite advertising its features.
            let internal_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
            let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Tule Elk short-context MLA decode"),
                source: wgpu::ShaderSource::Wgsl(decode_source.into()),
            });
            let decode = pipeline(&shader, "attend_decode");
            let validation = pollster::block_on(validation_scope.pop());
            let internal = pollster::block_on(internal_scope.pop());
            if let Some(error) = validation.or(internal) {
                eprintln!("Vulkan short-context MLA shader compilation failed ({error})");
            } else {
                workspace.attend_decode = Some(decode);
            }
        }
        if std::env::var_os("TULEELK_MLA_GROUP_HEADS").is_none_or(|value| value != "0") {
            let compile_variant = |base: &str, source: &str, entry: &str| {
                let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
                let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(entry),
                    source: wgpu::ShaderSource::Wgsl(format!("{base}\n{source}").into()),
                });
                let grouped = pipeline(&shader, entry);
                let validation = pollster::block_on(validation.pop());
                let internal = pollster::block_on(internal.pop());
                if let Some(error) = validation.or(internal) {
                    eprintln!("Vulkan {entry} shader compilation failed ({error})");
                    None
                } else {
                    Some(grouped)
                }
            };
            workspace.attend_grouped = compile_variant(
                attention_source, include_str!("mla_grouped.wgsl"), "attend_grouped",
            );
            if workspace.grouped_decode_enabled
                && (adapter.vendor, adapter.device) == (0x1002, 0x1586)
                && device.features().contains(wgpu::Features::SUBGROUP)
                && matches!(adapter.subgroup_min_size, 32 | 64)
                && matches!(adapter.subgroup_max_size, 32 | 64)
            {
                if workspace.attend_decode.is_some() {
                    workspace.attend_paired_short = compile_variant(
                        decode_source, include_str!("mla_paired_short.wgsl"), "attend_paired_short",
                    );
                }
                workspace.attend_grouped_decode = compile_variant(
                    attention_source, include_str!("mla_grouped_decode.wgsl"), "attend_grouped_decode",
                );
            }
        }
        if kv_format == MlaKvFormat::PackedF16
            && std::env::var_os("TULEELK_MLA_PREFILL").is_some_and(|value| value == "matrix")
            && device.features().contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        {
            let internal_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
            let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let native = if inner.fragment_mla { fragment_mla_pipeline(device) } else { None };
            let tiled = native.unwrap_or_else(|| {
                let shader = device.create_shader_module(wgpu::include_wgsl!("mla_tiled.wgsl"));
                pipeline(&shader, "attend_tiled")
            });
            let validation = pollster::block_on(validation_scope.pop());
            let internal = pollster::block_on(internal_scope.pop());
            if let Some(error) = validation.or(internal) {
                eprintln!("Vulkan matrix MLA shader compilation failed ({error})");
            } else {
                workspace.attend_tiled = Some(tiled);
            }
        }
        Ok(workspace)
    }

    pub(super) fn reserve(&mut self, device: &wgpu::Device, sizes: [u64; 8], upload_bytes: u64) {
        for (i, (buffer, size)) in self.storage.iter_mut().zip(sizes).enumerate() {
            if buffer.size() < size {
                *buffer = storage(device, STORAGE_LABELS[i], size);
            }
        }
        if self.upload.size() < upload_bytes {
            self.upload = upload_buffer(device, upload_bytes);
        }
    }

    pub(super) fn bytes(&self) -> u64 {
        self.storage.iter().map(wgpu::Buffer::size).sum::<u64>() + self.upload.size()
    }

    pub(super) fn has_fast_decode(&self) -> bool {
        self.attend_decode.is_some()
    }

    pub(super) fn has_paired_short(&self) -> bool {
        self.attend_paired_short.is_some()
    }

    pub(super) fn kv_row_bytes(&self, width: usize) -> usize {
        self.kv_format.row_bytes(width)
    }

    pub(super) fn encode<D: DispatchSink>(
        &self,
        inner: &Inner,
        pass: &mut D,
        grid: &MlaGrid,
        bindings: MlaBindings<'_>,
        detailed_projections: bool,
        project: impl Fn(&mut D, usize, &wgpu::Buffer, &wgpu::Buffer),
    ) -> u64 {
        let [normalized, qa, q, kv, plain, context, partials, _] = &self.storage;
        let MlaBindings {
            input,
            gains,
            factors,
            parameters,
            cache,
            output,
        } = bindings;
        pass.stage(if detailed_projections { "attention input norm" } else { "attention projections" });
        let batch = [grid.batch, 1, 1];
        inner.dispatch_resources(
            pass,
            &self.normalize_input,
            [
                (0, input),
                (1, gains.clone()),
                (3, normalized.as_entire_binding()),
                (4, parameters.clone()),
            ],
            batch,
        );
        let project_stage = |pass: &mut D, index, input, output| {
            if detailed_projections {
                pass.stage(ATTENTION_PROJECTION_LABELS[index]);
            }
            project(pass, index, input, output);
        };
        let write_cache = |pass: &mut D| {
            if detailed_projections {
                pass.stage("attention cache write");
            }
            let cache_binding = match self.kv_format {
                MlaKvFormat::F32 => 3,
                MlaKvFormat::PackedF16 => 6,
            };
            inner.dispatch_resources(
                pass,
                &self.cache_keys,
                [
                    (0, kv.as_entire_binding()),
                    (1, gains.clone()),
                    (2, factors.clone()),
                    (cache_binding, cache.as_entire_binding()),
                    (4, parameters.clone()),
                ],
                batch,
            );
        };
        let Some(output) = output else {
            project_stage(pass, 2, normalized, kv);
            write_cache(pass);
            return 3;
        };
        project_stage(pass, 0, normalized, qa);
        project_stage(pass, 2, normalized, kv);
        if detailed_projections {
            pass.stage("attention query norm");
        }
        inner.dispatch_resources(
            pass,
            &self.normalize_query,
            [
                (0, qa.as_entire_binding()),
                (1, gains.clone()),
                (3, normalized.as_entire_binding()),
                (4, parameters.clone()),
            ],
            batch,
        );
        project_stage(pass, 1, normalized, q);
        project_stage(pass, 3, q, plain);
        write_cache(pass);
        let split = grid.shards > 1;
        let tiled = self.attend_tiled.as_ref().filter(|_| {
            grid.grouped_prefill
                && !split
                && cache.size() >= u64::from(grid.shard_size.next_multiple_of(64)) * 576 * 2
        });
        let share_heads = grid.grouped_prefill || (grid.grouped_decode && self.grouped_decode_enabled);
        let (attend, rows) = if let Some(tiled) = tiled {
            (tiled, grid.rows.div_ceil(16))
        } else if let Some(decode) = self.attend_grouped_decode.as_ref().filter(|_| grid.grouped_decode) {
            (decode, grid.rows / 4)
        } else if let Some(grouped) = self.attend_grouped.as_ref().filter(|_| share_heads) {
            (grouped, grid.rows / 4)
        } else if let Some(paired) = self.attend_paired_short.as_ref().filter(|_| grid.short_decode == ShortDecode::Paired) {
            (paired, grid.rows / 2)
        } else if grid.short_decode != ShortDecode::Disabled {
            (self.attend_decode.as_ref().unwrap_or(&self.attend), grid.rows)
        } else {
            (&self.attend, grid.rows)
        };
        pass.stage("causal attention");
        inner.dispatch_resources(
            pass,
            attend,
            [
                (0, plain.as_entire_binding()),
                (1, q.as_entire_binding()),
                (2, factors),
                (3, cache.as_entire_binding()),
                (
                    4,
                    if split { partials } else { context }.as_entire_binding(),
                ),
                (5, parameters.clone()),
            ],
            DispatchGroups::CausalAttention([rows, grid.shards, 1]),
        );
        if split {
            inner.dispatch_resources(
                pass,
                &self.merge,
                [
                    (4, context.as_entire_binding()),
                    (5, parameters),
                    (6, partials.as_entire_binding()),
                ],
                [grid.rows, 1, 1],
            );
        }
        if !detailed_projections {
            pass.stage("attention output");
        }
        project_stage(pass, 4, context, q);
        project_stage(pass, 5, q, output);
        10 + u64::from(split)
    }
}

fn upload_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("GLM packed attention input and uniforms"),
        size,
        usage: wgpu::BufferUsages::UNIFORM
            | wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Pack the short, read-only inputs behind one queue write. Each subrange
/// starts at its device-required alignment and binds at its actual size.
struct MlaUpload {
    ranges: [(u64, u64); 11],
    bytes: u64,
}

impl MlaUpload {
    fn new(
        input: u64,
        gains: u64,
        factors: u64,
        storage_alignment: u64,
        uniform_alignment: u64,
    ) -> Self {
        let mut end = 0u64;
        let sizes = [input, gains, factors, 64, 32, 32, 32, 32, 32, 32, 32];
        let ranges = std::array::from_fn(|i| {
            let alignment = if i < 3 {
                storage_alignment
            } else {
                uniform_alignment
            };
            let offset = end.div_ceil(alignment) * alignment;
            end = offset + sizes[i];
            (offset, sizes[i])
        });
        Self { ranges, bytes: end }
    }

    fn binding<'a>(&self, buffer: &'a wgpu::Buffer, index: usize) -> wgpu::BindingResource<'a> {
        let (offset, size) = self.ranges[index];
        buffer_range(buffer, offset, size)
    }

    fn write(
        &self,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
        input: &[f32],
        gains: impl IntoIterator<Item = f32>,
        factors: &[f32],
        step: [u32; 16],
        dispatches: &[Dispatch],
    ) -> io::Result<()> {
        let mut staging = queue
            .write_buffer_with(buffer, 0, NonZeroU64::new(self.bytes).unwrap())
            .ok_or_else(|| device_error("Vulkan packed attention staging allocation failed"))?;
        staging.slice(..).fill(0);
        let range = |i| {
            let (offset, bytes) = self.ranges[i];
            offset as usize..(offset + bytes) as usize
        };
        let mut write_floats = |i, rows: &mut dyn Iterator<Item = f32>| {
            let (words, _) = staging.slice(range(i)).into_chunks::<4>();
            for (bytes, value) in words.into_iter().zip(rows) {
                bytes.write(value.to_le_bytes());
            }
        };
        write_floats(0, &mut input.iter().copied());
        write_floats(1, &mut gains.into_iter());
        write_floats(2, &mut factors.iter().copied());
        let (words, _) = staging.slice(range(3)).into_chunks::<4>();
        for (bytes, value) in words.into_iter().zip(step) {
            bytes.write(value.to_le_bytes());
        }
        for (i, dispatch) in dispatches.iter().enumerate() {
            staging.slice(range(i + 4)).copy_from_slice(&dispatch.parameters);
        }
        Ok(())
    }
}

impl VulkanBackend {
    pub(crate) fn mla_kv_row_bytes(rank: usize, rope: usize) -> usize {
        MlaKvFormat::requested(rank, rope).row_bytes(rank + rope)
    }

    pub(crate) fn copy_mla_prefix(
        &self,
        source: &[MlaCache],
        destination: &mut [MlaCache],
        positions: usize,
        capacity: usize,
    ) -> io::Result<()> {
        if positions == 0 || source.len() != destination.len() {
            return Err(invalid("invalid Vulkan KV prefix copy"));
        }
        let mut inner = self.lock()?;
        inner.check_device()?;
        let overhead = inner.full.as_ref().map_or_else(
            || inner.dense.as_ref().map_or(0, |graph| inner.stats.weight_bytes + graph.workspace_bytes()),
            |graph| graph.required_bytes(),
        );
        let mut capacity = capacity;
        if let Some(target) = inner.memory_target {
            let row_bytes: u64 = source.iter().filter_map(|cache| cache.storage.as_ref())
                .map(|storage| storage.row_bytes).sum();
            if row_bytes == 0 {
                return Err(invalid("missing source KV buffers"));
            }
            let remaining = target.saturating_sub(memory_headroom(target) + overhead
                + inner.kv_bytes.load(Ordering::Relaxed));
            capacity = capacity.min((remaining / row_bytes) as usize);
            if capacity < positions {
                return Err(invalid("Vulkan KV prefix copy exceeds the GPU VRAM target"));
            }
        }
        let mut encoder = inner.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Tule Elk KV prefix copy"),
        });
        let mut copies = Vec::with_capacity(source.len());
        for (from, to) in source.iter().zip(destination.iter()) {
            let from = from.storage.as_ref().ok_or_else(|| invalid("missing source KV buffer"))?;
            let size = from.row_bytes * positions as u64;
            if size > from.buffer.size() || to.storage.is_some() || !Arc::ptr_eq(&from.owner, &inner.kv_bytes) {
                return Err(invalid("Vulkan KV prefix copy exceeds source or destination"));
            }
            let to = to.grow_rows(&mut inner, from.row_bytes, 0, capacity, capacity, overhead)?
                .ok_or_else(|| invalid("Vulkan KV prefix copy requires a new buffer"))?;
            encoder.copy_buffer_to_buffer(&from.buffer, 0, &to.buffer, 0, size);
            copies.push(to);
        }
        inner.queue.submit(Some(encoder.finish()));
        inner.wait_for_queue()?;
        for (cache, storage) in destination.iter_mut().zip(copies) {
            cache.storage = Some(storage);
        }
        Ok(())
    }

    pub(crate) fn new_mla_cache(&self) -> MlaCache {
        MlaCache {
            owner: self.kv_bytes.clone(),
            storage: None,
        }
    }

    pub(crate) fn mla(
        &self,
        layer: MlaLayer<'_>,
        step: MlaStep<'_>,
        weights: &Arc<impl WeightSource + 'static>,
        cache: &mut MlaCache,
        input: &[f32],
        output: &mut [f32],
        router: Option<MlaRouter<'_>>,
    ) -> io::Result<bool> {
        let weights: Arc<dyn WeightSource> = weights.clone();
        self.lock()?
            .execute_mla(layer, step, &weights, cache, input, output, router)
    }
}

impl Inner {
    fn execute_mla(
        &mut self,
        layer: MlaLayer<'_>,
        step: MlaStep<'_>,
        weights: &Arc<dyn WeightSource>,
        cache: &mut MlaCache,
        input: &[f32],
        output: &mut [f32],
        router: Option<MlaRouter<'_>>,
    ) -> io::Result<bool> {
        let MlaStep {
            batch,
            heads,
            head_dim,
            rank,
            rope_dim,
            start,
            max_context,
            epsilon,
            factors,
        } = step;
        let [query_a, query_b, key_value, key_absorb, values, projection] = layer.matrices;
        let shape_error = || invalid("Vulkan GLM attention shape exceeds the supported dimensions");
        let width = rank.checked_add(rope_dim).ok_or_else(shape_error)?;
        let rows = batch.checked_mul(heads).ok_or_else(shape_error)?;
        let keys = start.checked_add(batch).ok_or_else(shape_error)?;
        let query_width = heads.checked_mul(head_dim).ok_or_else(shape_error)?;
        let embedding = query_a.width;
        let query_rank = query_a.height;
        if rows == 0
            || rows > self.max_workgroups as usize
            || keys > max_context
            || max_context > u32::MAX as usize / width.max(1)
            || rank == 0
            || rank > 1024
            || width > 2048
            || rope_dim == 0
            || rope_dim % 2 != 0
            || head_dim <= rope_dim
            || query_b.width != query_rank
            || query_b.height != query_width
            || key_value.width != embedding
            || key_value.height != width
            || key_absorb.width != head_dim - rope_dim
            || key_absorb.height != heads * rank
            || values.width != rank
            || projection.width != values.height
            || projection.height != embedding
            || layer.gains.map(<[f32]>::len) != [embedding, query_rank, rank]
            || batch.checked_mul(rope_dim) != Some(factors.len())
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(shape_error());
        }
        let bytes = self.activation_bytes(embedding, batch)?;
        if bytes / 4 != input.len() as u64 || input.len() != output.len() {
            return Err(shape_error());
        }
        let projections = [
            Projection::dense(query_a),
            Projection::dense(query_b),
            Projection::dense(key_value),
            Projection::grouped(key_absorb, heads, head_dim)?,
            Projection::grouped(values, heads, rank)?,
            Projection::dense(projection),
        ];
        let projection_weights =
            Self::encoded_bytes(layer.matrices.iter().enumerate().filter_map(|(i, matrix)| {
                (!layer.matrices[..i].contains(matrix) && !self.host_placement.contains(matrix))
                    .then_some(matrix)
            }))?;
        if self
            .weight_budget()
            .is_some_and(|budget| projection_weights > budget)
        {
            return Err(invalid(
                "Vulkan GLM attention weights exceed the device weight-cache budget",
            ));
        }

        // Reserve the prefix first. If the routing matrix cannot coexist with
        // attention under this budget, the caller can route in a separate step.
        let grown = cache.grow(self, width as u64 * 4, &step, projection_weights)?;
        let storage = grown
            .as_ref()
            .or(cache.storage.as_ref())
            .expect("allocated MLA cache");
        let router = if let Some(router) = router {
            let logits_bytes = self.activation_bytes(router.matrix.height, batch)?;
            if router.matrix.width != embedding
                || router.gain.len() != embedding
                || router.normalized.len() != input.len()
                || logits_bytes / 4 != router.logits.len() as u64
            {
                return Err(shape_error());
            }
            let extra = if layer.matrices.contains(&router.matrix)
                || self.host_placement.contains(&router.matrix)
            {
                0
            } else {
                Self::encoded_bytes([&router.matrix])?
            };
            let fits = self
                .weight_budget()
                .is_none_or(|budget| extra <= budget.saturating_sub(projection_weights));
            (fits && 2 * bytes + logits_bytes <= self.max_matrix_bytes)
                .then_some((router, logits_bytes))
        } else {
            None
        };
        let readback_bytes = bytes + router.as_ref().map_or(0, |(_, logits)| bytes + logits);
        let router_matrix = router.as_ref().map(|(router, _)| router.matrix);
        let matrices: Vec<_> = layer.matrices.into_iter().chain(router_matrix).collect();
        let grid = MlaGrid::new(batch, heads, keys).with_attention_shape(rank, rope_dim, head_dim, false);
        let sizes = [
            self.activation_bytes(embedding.max(query_rank), batch)?,
            self.activation_bytes(query_rank, batch)?,
            self.activation_bytes(query_width.max(values.height), batch)?,
            self.activation_bytes(width, batch)?,
            self.activation_bytes(rank, rows)?,
            self.activation_bytes(rank, rows)?,
            if grid.shards > 1 {
                self.activation_bytes(rank + 2, rows * grid.shards as usize)?
            } else {
                4
            },
            router.as_ref().map_or(4, |(_, bytes)| *bytes),
        ];
        let gains_bytes = self.activation_bytes(
            embedding + query_rank + rank + embedding * usize::from(router.is_some()),
            1,
        )?;
        let factors_bytes = self.activation_bytes(rope_dim, batch)?;
        let uploads = MlaUpload::new(
            bytes,
            gains_bytes,
            factors_bytes,
            self.storage_alignment,
            self.uniform_alignment,
        );
        if uploads.bytes > self.device.limits().max_buffer_size {
            return Err(shape_error());
        }
        for &matrix in &matrices {
            self.upload(matrix, weights, |key| matrices.contains(key))?;
        }
        let dispatches = projections
            .into_iter()
            .chain(router_matrix.map(Projection::dense))
            .map(|p| self.dispatch(p, batch))
            .collect::<io::Result<Vec<_>>>()?;
        self.workspace(4, bytes, readback_bytes, [0; 2]);
        if let Some(workspace) = &mut self.mla {
            workspace.reserve(&self.device, sizes, uploads.bytes);
        } else {
            self.mla = Some(MlaWorkspace::new(
                self,
                sizes,
                uploads.bytes,
                MlaKvFormat::F32,
            )?);
        }
        let workspace = self.mla.as_ref().expect("allocated MLA workspace");
        let [normalized, .., logits] = &workspace.storage;
        let io = self
            .workspace
            .as_ref()
            .expect("allocated activation workspace");
        let fields = grid.uniform(&step, embedding, query_rank, 0);
        uploads.write(
            &self.queue,
            &workspace.upload,
            input,
            layer
                .gains
                .into_iter()
                .flatten()
                .chain(router.iter().flat_map(|(route, _)| route.gain))
                .copied(),
            factors,
            fields,
            &dispatches,
        )?;
        let bind = |i| uploads.binding(&workspace.upload, i);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Tule Elk device-resident GLM attention block"),
            });
        if let Some(previous) = cache
            .storage
            .as_ref()
            .filter(|_| grown.is_some() && start != 0)
        {
            encoder.copy_buffer_to_buffer(
                &previous.buffer,
                0,
                &storage.buffer,
                0,
                (start * width * 4) as u64,
            );
        }
        let mut pass = encoder.begin_compute_pass(&Default::default());
        let project = |pass: &mut wgpu::ComputePass<'_>,
                       i: usize,
                       input: &wgpu::Buffer,
                       output: &wgpu::Buffer| {
            let dispatch = &dispatches[i];
            self.dispatch_resources(
                pass,
                &dispatch.pipeline,
                [
                    (0, self.matrices[&matrices[i]].binding()),
                    (1, input.as_entire_binding()),
                    (2, output.as_entire_binding()),
                    (3, bind(i + 4)),
                ],
                dispatch.groups,
            );
        };
        let attention_dispatches = workspace.encode(
            self,
            &mut pass,
            &grid,
            MlaBindings {
                input: bind(0),
                gains: bind(1),
                factors: bind(2),
                parameters: bind(3),
                cache: &storage.buffer,
                output: Some(&io.output),
            },
            false,
            project,
        );
        let routed = router.is_some();
        if routed {
            self.dispatch_resources(
                &mut pass,
                &workspace.normalize_ffn,
                [
                    (0, bind(0)),
                    (1, bind(1)),
                    (3, normalized.as_entire_binding()),
                    (4, bind(3)),
                    (5, io.output.as_entire_binding()),
                ],
                [grid.batch, 1, 1],
            );
            project(&mut pass, 6, normalized, logits);
        }
        drop(pass);
        if let Some((_, logits_bytes)) = &router {
            encoder.copy_buffer_to_buffer(normalized, 0, &io.readback, bytes, bytes);
            encoder.copy_buffer_to_buffer(logits, 0, &io.readback, 2 * bytes, *logits_bytes);
        }
        encoder.copy_buffer_to_buffer(&io.output, 0, &io.readback, 0, bytes);
        self.queue.submit(Some(encoder.finish()));
        if let Some((router, _)) = router {
            self.readback_rows(
                &io.readback,
                readback_bytes,
                &mut [output, router.normalized, router.logits],
            )?;
        } else {
            self.readback(&io.readback, bytes, output)?;
        }
        if let Some(storage) = grown {
            cache.storage = Some(storage);
        }
        self.stats.dispatches += attention_dispatches + 2 * u64::from(routed);
        self.stats.mla_steps += 1;
        self.stats.readbacks += 1;
        self.stats.activation_upload_bytes += bytes + gains_bytes + factors_bytes;
        self.stats.activation_readback_bytes += readback_bytes;
        Ok(routed)
    }
}
