// Standard controller layout packs current then message into one binding.
@group(0) @binding(3) var<storage, read> raw: array<f32>;
fn current_at(i: u32) -> f32 { return raw[i]; }
fn message_at(i: u32, n: u32) -> f32 { return raw[n+i]; }
