// Packed four-column weight loads shared by dense and routed GEMMs.
fn q4_word(bank: u32, start: u32, group: u32, column: u32) -> u32 {
    let word = weight_word(bank, start / 4u + 4u + (group / 2u) * 8u + column);
    return (word >> (4u * (group % 2u))) & 0x0f0f0f0fu;
}

fn unaligned_word(bank: u32, byte: u32) -> u32 {
    // A Q6_K block is 210 bytes. Weight words start at offsets 0 or 2
    // within a storage word, and both paths use fixed shifts.
    let offset = byte / 4u;
    let word = weight_word(bank, offset);
    if (byte & 2u) == 0u { return word; }
    return (word >> 16u) | (weight_word(bank, offset + 1u) << 16u);
}

fn q6_word(bank: u32, start: u32, group: u32, column: u32) -> u32 {
    let half = group / 4u;
    let quarter = group % 4u;
    let low = unaligned_word(bank, start + half * 64u + (quarter % 2u) * 32u + 4u * column);
    let high = unaligned_word(bank, start + 128u + half * 32u + 4u * column);
    let q = ((low >> ((quarter / 2u) * 4u)) & 0x0f0f0f0fu)
        | (((high >> (quarter * 2u)) & 0x03030303u) << 4u);
    // Flip the six-bit sign and sign-extend each byte independently.
    let signed = q ^ 0x20202020u;
    return signed | ((signed & 0x20202020u) * 6u);
}
