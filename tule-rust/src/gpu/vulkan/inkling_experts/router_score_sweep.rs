//! Verify the actual shader's intermediate bits independently of expert selection.
use super::*;
use wgpu::util::DeviceExt;

#[test]
#[ignore = "requires native Vulkan FP64 and TULEELK_INKLING_DETERMINISTIC_ROUTER=1"]
fn deterministic_router_score_sweep_matches_cpu() {
    let gpu = VulkanBackend::new().unwrap();
    let inner = gpu.lock().unwrap();
    assert!(inner.device.features().contains(wgpu::Features::SHADER_F64));
    let mut input = Vec::new();
    for i in 0..=1048576 {
        input.push(i as f32 * (208. / 1048576.) - 104.);
    }
    for exponent in 0..255 {
        for m in 0..512 {
            let x = f32::from_bits((exponent << 23) | ((m * 0x4000 + m * 31) & 0x7fffff));
            input.extend([x, -x]);
        }
    }
    for center in [-88.72284_f32, 16.635532, 17., -87.33655, 0.25, -0.25] {
        input.extend((center.to_bits() - 8192..=center.to_bits() + 8192).map(f32::from_bits));
    }

    let shader = inner
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("../inkling_host_exp.wgsl"),
                    include_str!("router_deterministic.wgsl"),
                    r#"
@group(0) @binding(0) var<storage,read> xs: array<f32>;
@group(0) @binding(1) var<storage,read_write> bits_out: array<vec4<u32>>;
@compute @workgroup_size(128)
fn check(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= arrayLength(&xs) { return; }
    let p = router_probability(xs[i]);
    let other = router_probability(xs[arrayLength(&xs)-1u-i]);
    let mass = router_add(router_add(p, other), bitcast<u32>(1e-20f));
    let weight = router_weight(p, mass, xs[i]);
    bits_out[i] = vec4<u32>(p, router_add(p, bitcast<u32>(xs[i])), mass, bitcast<u32>(weight));
}
"#
                )
                .into(),
            ),
        });
    let kernel = pipeline(&inner.device, &shader, None, "check", None);
    let source = inner
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&input),
            usage: BufferUsages::STORAGE,
        });
    let bytes = input.len() as u64 * 16;
    let buffer = |usage| {
        inner.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(BufferUsages::STORAGE | BufferUsages::COPY_SRC);
    let read = buffer(BufferUsages::COPY_DST | BufferUsages::MAP_READ);
    let mut enc = inner.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        inner.dispatch_buffers(
            &mut pass,
            &kernel,
            &[(0, &source), (1, &out)],
            [(input.len() as u32).div_ceil(128), 1, 1],
        );
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, bytes);
    inner.submit_checked(Some(enc)).unwrap();
    inner.with_readback(&read,bytes,|data|{
        let mut mismatch=[0usize; 4];
        for (i,slot) in data.chunks_exact(16).enumerate() {
            let score=crate::inkling::router_math::probability(input[i]);
            let other=crate::inkling::router_math::probability(input[input.len()-1-i]);
            let mass=score+other+1e-20;
            let weight=crate::inkling::router_math::weight(score,mass,input[i]);
            let expected=[score,score+input[i],mass,weight].map(f32::to_bits);
            for k in 0..4 {
                let got=u32::from_le_bytes(slot[k*4..k*4+4].try_into().unwrap());
                if got!=expected[k] {
                    if mismatch[k]<3 {
                        eprintln!("index={i} x={} k={k} expected={:08x} got={got:08x}",input[i],expected[k]);
                    }
                    mismatch[k]+=1;
                }
            }
        }
        eprintln!("Full deterministic GPU score sweep: {} rows, mismatches in probability/bias score/mass/weight {mismatch:?}",input.len());
        assert_eq!(mismatch,[0;4]);
        Ok(())
    }).unwrap();
}
