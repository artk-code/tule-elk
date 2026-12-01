// All three controllers read the one current plane published by local attention mixing.
@group(0) @binding(3) var<storage, read> message: array<f32>;
@group(0) @binding(5) var<storage, read> current: array<f32>;
fn current_at(i: u32) -> f32 { return current[i]; }
fn message_at(i: u32, n: u32) -> f32 { return message[i]; }
