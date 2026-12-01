const CACHE_COLUMNS: u32 = 1u;

@group(0) @binding(3) var<storage, read> cache: array<f32>;

fn cache_word(index: u32) -> vec2<f32> {
    return vec2<f32>(cache[index], 0.0);
}
