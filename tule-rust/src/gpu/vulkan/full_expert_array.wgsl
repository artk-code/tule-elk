struct EncodedBank {
    words: array<u32>,
}

@group(0) @binding(0) var<storage, read> weights: binding_array<EncodedBank, 4>;

fn weight_word(bank: u32, index: u32) -> u32 {
    return weights[bank].words[index];
}
