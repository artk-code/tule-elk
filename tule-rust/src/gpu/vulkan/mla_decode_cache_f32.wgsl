@group(0) @binding(3) var<storage, read> cache: array<vec4<f32>>;

fn cache_vector(index: u32) -> vec4<f32> {
    return cache[index];
}
