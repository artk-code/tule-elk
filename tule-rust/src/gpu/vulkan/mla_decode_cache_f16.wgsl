@group(0) @binding(3) var<storage, read> cache: array<vec2<u32>>;

fn cache_vector(index: u32) -> vec4<f32> {
    let halves = cache[index];
    return vec4<f32>(unpack2x16float(halves.x), unpack2x16float(halves.y));
}
