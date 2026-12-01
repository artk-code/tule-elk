//! Signed INT8 cooperative Q4_K and Q6_K projections for dense Llama.
use super::{DispatchSink, Inner, MatrixDescriptor, full::BoundProjection};
use ash::{khr, vk};
use wgpu::{Buffer, ComputePipeline};

const TOKEN_TILE: usize = 128;
const INPUT_GROUP: usize = 32;
const PACK_GROUPS: usize = 16;

const ACTIVATION_PLANES: usize = 3;
const DECODE_ROWS: usize = 8;

pub(super) fn requested() -> bool {
    std::env::var_os("TULEELK_DENSE_Q4_GATE").is_some_and(|value| value == "3")
}

#[allow(unsafe_code)]
pub(super) fn supported(adapter: &wgpu::Adapter) -> bool {
    let limits = adapter.limits();
    let features = adapter.features();
    let info = adapter.get_info();
    if limits.max_compute_workgroup_storage_size < 41 * 1024
        || limits.max_compute_invocations_per_workgroup < 512
        || limits.max_compute_workgroup_size_x < 512
        || info.subgroup_min_size != 32
        || !matches!(info.subgroup_max_size, 32 | 64)
        || !features.contains(wgpu::Features::PASSTHROUGH_SHADERS)
    {
        return false;
    }

    // The adapter guard pins the Vulkan instance and the physical device.
    let Some(hal) = (unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }) else {
        return false;
    };
    let shared = hal.shared_instance();
    let instance = shared.raw_instance();
    let physical = hal.raw_physical_device();
    if unsafe { instance.get_physical_device_properties(physical) }.api_version < vk::API_VERSION_1_3 {
        return false;
    }
    let mut int8 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut int8);
    unsafe { instance.get_physical_device_features2(physical, &mut features) };
    if int8.shader_int8 != vk::TRUE {
        return false;
    }
    // The caller already checked wgpu exposes the cooperative matrix extension.
    let cooperative = khr::cooperative_matrix::Instance::new(shared.entry(), instance);
    unsafe { cooperative.get_physical_device_cooperative_matrix_properties(physical) }.is_ok_and(|properties| {
        properties.iter().any(|p| {
            p.scope == vk::ScopeKHR::SUBGROUP
                && (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
                && p.a_type == vk::ComponentTypeKHR::SINT8
                && p.b_type == vk::ComponentTypeKHR::SINT8
                && p.c_type == vk::ComponentTypeKHR::SINT32
                && p.result_type == vk::ComponentTypeKHR::SINT32
                && p.saturating_accumulation == vk::FALSE
        })
    })
}

pub(super) struct DenseQuant {
    pack: ComputePipeline,
    q4: ComputePipeline,
    q6: Option<ComputePipeline>,
    decode: Option<ComputePipeline>,
}

impl DenseQuant {
    pub(super) fn new(inner: &Inner) -> Option<Self> {
        let device = &inner.device;
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let pack = Self::packer(device);
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Llama signed quantized projection"),
            entries: &[
                entry(0, storage(true)),
                entry(1, storage(true)),
                entry(2, storage(false)),
                entry(3, wgpu::BufferBindingType::Uniform),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Llama signed quantized projection"),
            bind_group_layouts: &[Some(&group)],
            immediate_size: 0,
        });
        let q4 = Self::prefill_pipeline(device, &layout, wgpu::include_spirv_raw!("dense_q4.spv"));
        let internal = pollster::block_on(internal.pop());
        let validation = pollster::block_on(validation.pop());
        if let Some(error) = internal.or(validation) {
            eprintln!("Vulkan dense signed Q4_K unavailable ({error})");
            return None;
        }
        eprintln!("Tule Elk selected signed Q4_K gate/up ({ACTIVATION_PLANES} activation planes)");
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let q6 = Self::prefill_pipeline(device, &layout, wgpu::include_spirv_raw!("dense_q6.spv"));
        let internal = pollster::block_on(internal.pop());
        let validation = pollster::block_on(validation.pop());
        let q6 = if let Some(error) = internal.or(validation) {
            eprintln!("Vulkan dense signed Q6_K down unavailable ({error})");
            eprintln!("Tule Elk selected signed Q4_K down");
            None
        } else {
            eprintln!("Tule Elk selected signed Q4_K and Q6_K down");
            Some(q6)
        };
        let decode = Self::decode_pipeline(inner);
        Some(Self { pack, q4, q6, decode })
    }

    #[allow(unsafe_code)]
    fn prefill_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        shader: wgpu::ShaderModuleDescriptorPassthrough<'_>,
    ) -> ComputePipeline {
        // We bind only whole validated quant blocks and pack complete input
        // groups. The embedded shaders bound tail accesses with the uniform.
        let module = unsafe { device.create_shader_module_passthrough(shader) };
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Llama signed INT8 cooperative projection"),
            layout: Some(layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    fn packer(device: &wgpu::Device) -> ComputePipeline {
        let module = device.create_shader_module(wgpu::include_wgsl!("pack_expert_activations.wgsl"));
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Llama packed projection input"),
            layout: None,
            module: &module,
            entry_point: Some("pack_expert_activations"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("PLANES", ACTIVATION_PLANES as f64)],
                ..Default::default()
            },
            cache: None,
        })
    }

    pub(super) fn accepts_gate(&self, matrix: MatrixDescriptor, batch: usize) -> bool {
        matrix.kind == 12 && Self::aligned(matrix)
            && (batch >= 32 || (batch == 1 && self.decode.is_some()))
    }

    pub(super) fn accepts_down(&self, matrix: MatrixDescriptor, batch: usize) -> bool {
        Self::aligned(matrix) && match (batch, matrix.kind) {
            (1, 12) => self.decode.is_some(),
            (32.., 12) => true,
            (32.., 14) => self.q6.is_some(),
            _ => false,
        }
    }

    pub(super) fn accepts_attention(matrix: MatrixDescriptor, batch: usize) -> bool {
        batch >= 32 && matrix.height >= 4096
            && matrix.kind == 12 && Self::aligned(matrix)
    }

    pub(super) fn needs_scratch(&self, batch: usize) -> bool {
        // A small prefill can be followed by packed decode in the same scratch.
        batch >= 32 || self.decode.is_some()
    }

    pub(super) fn packed_width(width: usize) -> usize {
        (width / INPUT_GROUP) * (2 + 8 * ACTIVATION_PLANES)
    }

    fn aligned(matrix: MatrixDescriptor) -> bool {
        matrix.height > 0 && matrix.width > 0 && matrix.width.is_multiple_of(INPUT_GROUP * PACK_GROUPS)
    }

    pub(super) fn encode_pack(
        &self,
        inner: &Inner,
        pass: &mut impl DispatchSink,
        input: &Buffer,
        packed: &Buffer,
        width: usize,
        batch: usize,
    ) {
        inner.dispatch_buffers(
            pass, &self.pack, &[(0, input), (1, packed)],
            [(width / (INPUT_GROUP * PACK_GROUPS)) as u32, batch as u32, 1],
        );
    }

    pub(super) fn encode_projection(
        &self,
        inner: &Inner,
        pass: &mut impl DispatchSink,
        projection: &BoundProjection,
        uniforms: &Buffer,
        packed: &Buffer,
        output: &Buffer,
        batch: usize,
    ) {
        let (kernel, rows, tokens) = match (batch, projection.matrix.kind) {
            (1, _) => (self.decode.as_ref().expect("packed decode"), DECODE_ROWS, 1),
            (_, 14) => (self.q6.as_ref().expect("signed Q6_K projection"), 64, TOKEN_TILE),
            _ => (&self.q4, 128, TOKEN_TILE),
        };
        inner.dispatch_resources(
            pass,
            kernel,
            [
                (0, inner.matrices[&projection.matrix].binding()),
                (1, packed.as_entire_binding()),
                (2, output.as_entire_binding()),
                (3, projection.parameters(uniforms)),
            ],
            [projection.matrix.height.div_ceil(rows) as u32, batch.div_ceil(tokens) as u32, 1],
        );
    }

    fn decode_pipeline(inner: &Inner) -> Option<ComputePipeline> {
        if !inner.accelerated_packed_dot {
            return None;
        }
        let device = &inner.device;
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let source = concat!(
            "requires packed_4x8_integer_dot_product;\n",
            include_str!("../quant_matmul.wgsl"),
            include_str!("quant_dot.wgsl"),
            include_str!("quant_k_words.wgsl"),
            include_str!("dense_q4_decode.wgsl"),
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Llama packed Q4_K decode"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let project = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Llama Q4_K packed single-token projection"),
            layout: None,
            module: &module,
            entry_point: Some("q4_decode"),
            compilation_options: Default::default(),
            cache: None,
        });
        let internal = pollster::block_on(internal.pop());
        let validation = pollster::block_on(validation.pop());
        if let Some(error) = internal.or(validation) {
            eprintln!("Vulkan dense packed Q4_K decode unavailable ({error})");
            return None;
        }
        eprintln!("Tule Elk selected packed Q4_K decode for gate/up and down");
        Some(project)
    }
}
