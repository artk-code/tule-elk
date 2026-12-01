const CACHE_COLUMNS: u32 = 2u;

@group(0) @binding(3) var<storage, read> cache: array<u32>;

fn cache_word(index: u32) -> vec2<f32> {
    return unpack2x16float(cache[index]);
}
