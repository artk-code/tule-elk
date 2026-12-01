struct Parameters {
    start: u32, batch: u32, heads: u32, kv_heads: u32,
    window: u32, extent: u32, capacity: u32, shards: u32,
    span: u32, first: u32, ring: u32, gate_offset: u32,
    log_alpha: f32, log_floor: f32, rel_offset: u32, sink_offset: u32,
}
