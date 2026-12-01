//! Exercise the production GPU selectors with identical, already projected logits.
use super::*;
use wgpu::util::DeviceExt;

const EXPERTS: usize = 128;
const USED: usize = 8;
const SCALE: f32 = 8.0;
type Row = [f32; EXPERTS];
// Bank, token, output slot, and the raw bits of the normalized weight.
type Route = [u32; 4];

struct Oracle<'a> {
    inner: &'a Inner,
    canonical: bool,
    decode: ComputePipeline,
    choose: ComputePipeline,
    layout: ComputePipeline,
    scatter: ComputePipeline,
}

impl<'a> Oracle<'a> {
    fn new(inner: &'a Inner, canonical: bool) -> Self {
        let shader = |text: &'static str| {
            inner
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: None,
                    source: wgpu::ShaderSource::Wgsl(text.into()),
                })
        };
        let (single, batch) = if canonical {
            assert!(inner.device.features().contains(wgpu::Features::SHADER_F64));
            (DETERMINISTIC_SELECT_SHADER, DETERMINISTIC_COMPACT_SHADER)
        } else {
            (SELECT_SHADER, COMPACT_SHADER)
        };
        let single = shader(single);
        let batch = shader(batch);
        let make = |module, entry| pipeline(&inner.device, module, None, entry, None);
        Self {
            inner,
            canonical,
            decode: make(&single, "select_experts"),
            choose: make(&batch, "choose"),
            layout: make(&batch, "layout_tiles"),
            scatter: make(&batch, "scatter"),
        }
    }

    fn buffer(&self, words: &[u32]) -> Buffer {
        self.inner
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(words),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            })
    }

    fn run(&self, rows: &[Row], bias: &Row, tile: Option<usize>) -> Vec<Vec<Route>> {
        let n = rows.len();
        assert!(tile.is_some() || n == 1);
        let tile_rows = tile.unwrap_or(0);
        let records = n * USED + EXPERTS * tile_rows.saturating_sub(1);
        let mut controls = vec![u32::MAX; HEADER_WORDS + 4 * records];
        controls[..HEADER_WORDS].fill(0);
        controls[9] = n as u32;
        controls[10] = SCALE.to_bits();
        controls[11] = tile_rows as u32;
        if tile.is_none() {
            controls.extend(bias.map(f32::to_bits));
        }
        let controls = self.buffer(&controls);
        let logits = self.buffer(bytemuck::cast_slice(rows));
        let mut plan = vec![0u32; 3 * EXPERTS + 4 * n * USED];
        plan[..EXPERTS].copy_from_slice(&bias.map(f32::to_bits));
        let plan = self.buffer(&plan);
        let indirect = self.buffer(&[0; 6]);
        let bytes = (records * 16) as u64;
        let read = self.inner.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .inner
            .device
            .create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            if tile.is_none() {
                self.inner.dispatch_buffers(
                    &mut pass,
                    &self.decode,
                    &[(0, &logits), (1, &controls)],
                    [1, 1, 1],
                );
            } else {
                self.inner.dispatch_buffers(
                    &mut pass,
                    &self.choose,
                    &[(0, &logits), (1, &controls), (2, &plan)],
                    [n as u32, 1, 1],
                );
                if tile_rows > 0 {
                    self.inner.dispatch_buffers(
                        &mut pass,
                        &self.layout,
                        &[(1, &controls), (2, &plan), (3, &indirect)],
                        [1, 1, 1],
                    );
                    self.inner.dispatch_buffers(
                        &mut pass,
                        &self.scatter,
                        &[(1, &controls), (2, &plan)],
                        [(n * USED).div_ceil(128) as u32, 1, 1],
                    );
                }
            }
        }
        encoder.copy_buffer_to_buffer(&controls, (HEADER_WORDS * 4) as u64, &read, 0, bytes);
        self.inner.submit_checked(Some(encoder)).unwrap();
        self.inner
            .with_readback(&read, bytes, |bytes| {
                let mut out = vec![vec![[u32::MAX; 4]; USED]; n];
                let mut last_bank = None;
                let mut padding = false;
                let mut suffix = false;
                for (index, chunk) in bytes.chunks_exact(16).enumerate() {
                    let record: Route = std::array::from_fn(|i| {
                        u32::from_le_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap())
                    });
                    let [bank, token, slot, weight] = record;
                    if bank == u32::MAX {
                        if !suffix {
                            assert!(tile_rows > 0 && index % tile_rows == 0);
                            suffix = true;
                        }
                        assert_eq!(record, [u32::MAX; 4]);
                        continue;
                    }
                    assert!(!suffix, "record after compact plan");
                    if tile_rows > 0 {
                        if last_bank != Some(bank) {
                            assert_eq!(index % tile_rows, 0, "misaligned expert group");
                            assert!(last_bank.is_none_or(|previous| previous < bank));
                            last_bank = Some(bank);
                            padding = false;
                        }
                        if token == u32::MAX {
                            assert_eq!(record, [bank, u32::MAX, 0, 0], "invalid padding");
                            padding = true;
                            continue;
                        }
                        assert!(!padding, "active row after expert group padding");
                    }
                    assert!(bank < 128 && (token as usize) < n);
                    assert_eq!(slot / USED as u32, token);
                    assert!(f32::from_bits(weight).is_finite());
                    let rank = slot as usize % USED;
                    assert_eq!(
                        out[token as usize][rank],
                        [u32::MAX; 4],
                        "duplicate slot {slot}"
                    );
                    out[token as usize][rank] = [bank, 0, rank as u32, weight];
                }
                assert!(
                    out.iter().flatten().all(|route| route[0] < EXPERTS as u32),
                    "missing rank"
                );
                Ok(out)
            })
            .unwrap()
    }
}

fn scalar(row: &Row, bias: &Row, canonical: bool) -> Vec<Route> {
    let p = if canonical {
        row.map(crate::inkling::router_math::probability)
    } else {
        row.map(|x| 1. / (1. + (-x).exp()))
    };
    let mut ids = std::array::from_fn::<_, EXPERTS, _>(|i| i);
    ids.sort_unstable_by(|&a, &b| {
        (p[b] + bias[b])
            .total_cmp(&(p[a] + bias[a]))
            .then(a.cmp(&b))
    });
    let sum: f32 = ids[..USED].iter().map(|&i| p[i]).sum();
    ids[..USED]
        .iter()
        .enumerate()
        .map(|(rank, &id)| {
            [
                id as u32,
                0,
                rank as u32,
                (if canonical {
                    crate::inkling::router_math::weight(p[id], sum + 1e-20, SCALE)
                } else {
                    p[id] / (sum + 1e-20) * SCALE
                })
                .to_bits(),
            ]
        })
        .collect()
}

fn captured() -> (Row, Vec<Row>, Vec<[u32; USED]>, [[u32; USED]; 3]) {
    let bytes = include_bytes!("../../../../tests/fixtures/inkling/router-layer7.bin");
    let mut words = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let bias = std::array::from_fn(|_| f32::from_bits(words.next().unwrap()));
    let mut rows = Vec::new();
    let mut ids = Vec::new();
    for _ in 0..6 {
        rows.push(std::array::from_fn(|_| {
            f32::from_bits(words.next().unwrap())
        }));
        ids.push(std::array::from_fn(|_| words.next().unwrap()));
    }
    let weights = std::array::from_fn(|_| std::array::from_fn(|_| words.next().unwrap()));
    assert_eq!(words.next(), None);
    (bias, rows, ids, weights)
}

fn random(seed: &mut u32) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    *seed
}

fn check(oracle: &Oracle, name: &str, rows: &[Row], bias: &Row, ids: Option<&[[u32; USED]]>) {
    let mut seed = 0xb9cf_5a33;
    let mut max_weight_ulp = 0;
    let mut mismatched_weights = 0;
    let mut singles = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let expected = scalar(row, bias, oracle.canonical);
        let gpu = oracle
            .run(std::slice::from_ref(row), bias, None)
            .pop()
            .unwrap();
        if let Some(ids) = ids {
            assert_eq!(
                std::array::from_fn::<_, USED, _>(|rank| gpu[rank][0]),
                ids[i],
                "{name} capture {i}"
            );
        }
        for (actual, expected) in gpu.iter().zip(&expected) {
            assert_eq!(
                actual[..3],
                expected[..3],
                "{name} scalar selection row {i}"
            );
            max_weight_ulp = max_weight_ulp.max(actual[3].abs_diff(expected[3]));
            mismatched_weights += usize::from(actual[3] != expected[3]);
        }
        assert_eq!(oracle.run(std::slice::from_ref(row), bias, None)[0], gpu);
        singles.push(gpu);
    }
    eprintln!(
        "router oracle {name}: {}/{} weights differ from host, max ULP {max_weight_ulp}",
        mismatched_weights,
        rows.len() * USED
    );
    // Vulkan exp and reciprocal permit rounding differences from Rust libm.
    assert!(
        max_weight_ulp <= if oracle.canonical { 0 } else { 8 },
        "{name}: host/GPU weights differ by {max_weight_ulp} ULP"
    );
    let mut order: Vec<_> = (0..67).map(|i| i % rows.len()).collect();
    for _ in 0..5 {
        for i in (1..order.len()).rev() {
            let j = random(&mut seed) as usize % (i + 1);
            order.swap(i, j);
        }
        let arranged: Vec<_> = order.iter().map(|&i| rows[i]).collect();
        for tile in [0, 8, 16, 32] {
            let groups = oracle.run(&arranged, bias, Some(tile));
            for (routes, &i) in groups.iter().zip(&order) {
                assert_eq!(routes, &singles[i], "{name} row {i} tile {tile}");
            }
        }
    }
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn inkling_router_reproduces_captured_ranks_and_compact_weight_bits() {
    let gpu = VulkanBackend::new().unwrap();
    let inner = gpu.lock().unwrap();
    check_fixtures(&Oracle::new(&inner, false));
}
fn check_fixtures(oracle: &Oracle) {
    let (bias, rows, ids, weights) = captured();
    // The historical live weights were produced by the legacy selector.
    if !oracle.canonical {
        for (row, recorded) in rows[3..].iter().zip(weights) {
            let actual = oracle.run(std::slice::from_ref(row), &bias, None);
            assert_eq!(
                std::array::from_fn::<_, USED, _>(|rank| actual[0][rank][3]),
                recorded,
                "recorded Tule weight bits"
            );
        }
    }
    check(oracle, "physical layer 7", &rows, &bias, Some(&ids));
    let mut seed = 0x2679_42da;
    let mut rows: Vec<Row> = (0..24)
        .map(|_| std::array::from_fn(|_| (random(&mut seed) as i32 as f32) / 134_217_728.))
        .collect();
    rows.push(std::array::from_fn(|i| if i % 2 == 0 { 0.0 } else { -0.0 }));
    let mut boundary = [-3.0; EXPERTS];
    for i in [0, 9, 30, 51, 72, 93, 114] {
        boundary[i] = 4.0;
    }
    boundary[3] = 0.0;
    boundary[105] = -0.0;
    rows.push(boundary);
    rows.push([-104.0; EXPERTS]);
    rows.push(std::array::from_fn(|i| match i % 4 {
        0 => -100.0,
        1 => f32::MAX,
        2 => f32::MIN,
        _ => 100.0,
    }));
    check(oracle, "random and tied", &rows, &[0.; EXPERTS], None);
    // 0.5 + the bias differs by one representable float at the selection boundary.
    let mut bias = [0.; EXPERTS];
    bias[105] = f32::EPSILON / 2.0;
    check(oracle, "one ULP at rank eight", &[boundary], &bias, None);
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn router_sigmoid_rounding_probe() {
    let gpu = VulkanBackend::new().unwrap();
    let inner = gpu.lock().unwrap();
    check_cutoff(&Oracle::new(&inner, false));
}

#[test]
#[ignore = "requires hardware Vulkan and TULEELK_INKLING_DETERMINISTIC_ROUTER=1"]
fn deterministic_inkling_router_matches_canonical_host_weight_bits_and_cutoffs() {
    let gpu = VulkanBackend::new().unwrap();
    let inner = gpu.lock().unwrap();
    let oracle = Oracle::new(&inner, true);
    check_fixtures(&oracle);
    check_cutoff(&oracle);

    // Exercise the f32 normal/subnormal boundary and both saturation branches.
    let biases = std::array::from_fn(|i| if i % 13 == 0 { -0.0 } else { 0.0 });
    let extreme = [-88.73_f32, -88.72, -88.0, -87.33, -17., 0., 17., 17.01]
        .map(|base| std::array::from_fn(|i| f32::from_bits(base.to_bits().wrapping_add(i as u32))));
    let mut separated = [-100.; EXPERTS];
    separated[..7].fill(16.);
    separated[8] = -88.5;
    separated[77] = -88.0;
    let increasing = std::array::from_fn(|i| -88.72 + (i as f32 / 127.) * 1.22);
    for row in [&separated, &increasing] {
        let expected = scalar(row, &biases, true);
        let actual = oracle.run(std::slice::from_ref(row), &biases, None);
        eprintln!(
            "subnormal cutoff CPU/GPU bank {}/{} weight bits {:08x}/{:08x}",
            expected[7][0], actual[0][7][0], expected[7][3], actual[0][7][3]
        );
    }
    check(
        &oracle,
        "subnormal selection",
        &[separated, increasing],
        &biases,
        None,
    );
    check(&oracle, "saturation and denormals", &extreme, &biases, None);
}

fn check_cutoff(oracle: &Oracle) {
    let mut seed = 0xffac_b13d;
    let mut rows = Vec::new();
    for _ in 0..2048 {
        let x = (random(&mut seed) as i32 as f32) / 268_435_456.0;
        let mut row = [-20.; EXPERTS];
        row[..7].fill(16.);
        row[8] = x;
        row[77] = x.next_up();
        rows.push(row);
    }
    let bias = [0.; EXPERTS];
    let compact = oracle.run(&rows, &bias, Some(8));
    let mut shuffled: Vec<_> = (0..rows.len()).collect();
    for i in (1..shuffled.len()).rev() {
        let j = random(&mut seed) as usize % (i + 1);
        shuffled.swap(i, j);
    }
    let permuted: Vec<_> = shuffled.iter().map(|&i| rows[i]).collect();
    for tile in [0, 32] {
        let actual = oracle.run(&permuted, &bias, Some(tile));
        for (routes, &i) in actual.iter().zip(&shuffled) {
            assert_eq!(routes, &compact[i], "row {i}, tile {tile}");
        }
    }
    let mut differences = vec![];
    for (i, (actual, row)) in compact.iter().zip(&rows).enumerate() {
        let cpu = scalar(row, &bias, oracle.canonical);
        if oracle.canonical {
            assert_eq!(
                actual,
                &cpu,
                "canonical routes for one-ULP row {i}, logit bits {:08x}",
                row[8].to_bits()
            );
        }
        if actual[7][0] != cpu[7][0] {
            differences.push((i, row[8].to_bits(), cpu[7][0], actual[7][0]));
        }
    }
    for i in [0, 5, 10, 122, 488, 1297, 2047]
        .into_iter()
        .chain(differences.iter().take(8).map(|x| x.0))
    {
        assert_eq!(
            oracle.run(std::slice::from_ref(&rows[i]), &bias, None)[0],
            compact[i]
        );
    }
    // These two rows previously disagreed in opposite directions between Rust
    // and Radeon even though both Vulkan paths agreed, including weight bits.
    assert_eq!(rows[5][8].to_bits(), 0xbf9aaa21);
    assert_eq!(rows[10][8].to_bits(), 0xc061e63b);
    assert_eq!(scalar(&rows[5], &bias, oracle.canonical)[7][0], 8);
    assert_eq!(scalar(&rows[10], &bias, oracle.canonical)[7][0], 77);
    if oracle.canonical {
        assert!(
            differences.is_empty(),
            "canonical sigmoid cutoff mismatches: {:?}",
            differences.first()
        );
    }
    eprintln!(
        "router sigmoid one-ULP probes: {} / {} differing cutoff picks; first {:?}",
        differences.len(),
        rows.len(),
        &differences[..differences.len().min(8)]
    );
}
