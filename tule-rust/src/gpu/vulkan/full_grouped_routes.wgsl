// Collect token/route slots per expert, then compact them into four-row tiles.
// Shared slots use expert index zero in this table.
struct Shape {
    embedding: u32,
    batch: u32,
    experts: u32,
    top: u32,
}

struct Pick {
    expert: u32,
    weight: f32,
}

@group(0) @binding(0) var<uniform> s: Shape;
@group(0) @binding(1) var<storage, read> picks: array<Pick>;
@group(0) @binding(2) var<storage, read_write> routes: array<u32>;
@group(0) @binding(3) var<storage, read_write> dispatch: array<u32>;

const EXPERTS: u32 = 65u;
override ROUTE_TILE_ROWS: u32 = 4u;
override GATE_PROJECTION_ROWS: u32 = 4u;
override DOWN_PROJECTION_ROWS: u32 = 4u;
override EXACT_DOWN_PROJECTION_ROWS: u32 = 0u;
override WIDE_GATE_PROJECTION_ROWS: u32 = 0u;
override WIDE_DOWN_PROJECTION_ROWS: u32 = 0u;
const WIDE_TILE_ROWS: u32 = 8u;
const INVALID_SLOT: u32 = 0xffffffffu;
var<workgroup> counts: array<u32, EXPERTS>;

@compute @workgroup_size(128)
fn group_experts(@builtin(local_invocation_index) expert: u32) {
    if expert < EXPERTS {
        let slots = s.top + 1u;
        var n = 0u;
        for (var token = 0u; token < s.batch; token++) {
            let first = token * slots;
            if expert == 0u {
                routes[1u + token] = first;
                n += 1u;
            } else {
                for (var slot = 1u; slot < slots; slot++) {
                    if picks[first + slot].expert + 1u == expert {
                        routes[1u + expert * s.batch + n] = first + slot;
                        n += 1u;
                        break;
                    }
                }
            }
        }
        counts[expert] = n;
    }
    workgroupBarrier();

    let base = 1u + EXPERTS * s.batch;
    if expert < EXPERTS {
        var tile = 0u;
        var wide_tile = 0u;
        let wide_enabled = WIDE_GATE_PROJECTION_ROWS != 0u || WIDE_DOWN_PROJECTION_ROWS != 0u;
        for (var i = 0u; i < expert; i++) {
            tile += (counts[i] + ROUTE_TILE_ROWS - 1u) / ROUTE_TILE_ROWS;
            if wide_enabled {
                wide_tile += (counts[i] + WIDE_TILE_ROWS - 1u) / WIDE_TILE_ROWS;
            }
        }
        let first = 1u + expert * s.batch;
        for (var i = 0u; i < counts[expert]; i += ROUTE_TILE_ROWS) {
            let dest = base + tile * (ROUTE_TILE_ROWS + 1u);
            routes[dest] = expert;
            for (var row = 0u; row < ROUTE_TILE_ROWS; row++) {
                var slot = INVALID_SLOT;
                if i + row < counts[expert] { slot = routes[first + i + row]; }
                routes[dest + 1u + row] = slot;
            }
            tile += 1u;
        }
        if wide_enabled {
            let total_slots = s.batch * (s.top + 1u);
            let max_short_tiles = (total_slots + ROUTE_TILE_ROWS - 1u) / ROUTE_TILE_ROWS + EXPERTS;
            let wide_base = base + max_short_tiles * (ROUTE_TILE_ROWS + 1u);
            for (var i = 0u; i < counts[expert]; i += WIDE_TILE_ROWS) {
                let dest = wide_base + wide_tile * (WIDE_TILE_ROWS + 1u);
                routes[dest] = expert;
                for (var row = 0u; row < WIDE_TILE_ROWS; row++) {
                    var slot = INVALID_SLOT;
                    if i + row < counts[expert] { slot = routes[first + i + row]; }
                    routes[dest + 1u + row] = slot;
                }
                wide_tile += 1u;
            }
        }
        if expert == EXPERTS - 1u {
            routes[0] = base;
            dispatch[0] = 1536u / GATE_PROJECTION_ROWS;
            dispatch[1] = tile;
            dispatch[2] = 1u;
            dispatch[3] = 2048u / DOWN_PROJECTION_ROWS;
            dispatch[4] = tile;
            dispatch[5] = 1u;
            if EXACT_DOWN_PROJECTION_ROWS != 0u {
                dispatch[12] = 2048u / max(1u, EXACT_DOWN_PROJECTION_ROWS);
                dispatch[13] = tile;
                dispatch[14] = 1u;
            }
            if WIDE_GATE_PROJECTION_ROWS != 0u {
                dispatch[6] = 1536u / max(1u, WIDE_GATE_PROJECTION_ROWS);
                dispatch[7] = wide_tile;
                dispatch[8] = 1u;
            }
            if WIDE_DOWN_PROJECTION_ROWS != 0u {
                dispatch[9] = 2048u / max(1u, WIDE_DOWN_PROJECTION_ROWS);
                dispatch[10] = wide_tile;
                dispatch[11] = 1u;
            }
        }
    }
}
