@group(0) @binding(0) var<storage, read> shared_weights: array<u32>;
@group(0) @binding(1) var<storage, read> routed_weights: array<u32>;
@group(0) @binding(2) var<storage, read> shared_up: array<u32>;
@group(0) @binding(3) var<storage, read> routed_up: array<u32>;

fn weight_word(bank: u32, index: u32) -> u32 {
    switch bank {
        case 0u: { return shared_weights[index]; }
        case 1u: { return routed_weights[index]; }
        case 2u: { return shared_up[index]; }
        default: { return routed_up[index]; }
    }
}
