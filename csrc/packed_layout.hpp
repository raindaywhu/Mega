#pragma once
// Included inside mega. Physical page pitch may include index/scale planes.
__aicore__ inline uint64_t packed_offset(unsigned id, unsigned width,
                                         unsigned page, uint64_t pitch) {
    if (!pitch || pitch == static_cast<uint64_t>(width) * page)
        return static_cast<uint64_t>(id) * width;
    const unsigned shift = page == 64 ? 6 : 7;
    return (id >> shift) * pitch + (id & (page - 1)) * width;
}

__aicore__ inline unsigned packed_ub_width(unsigned width) {
    return width == 528 ? 544 : (width == 288 ? 320 : width);
}

// Positive finite scales only. Poison invalid encodings rather than silently
// accepting the wrong scale format. UE8M0 zero denotes 2^-127.
__aicore__ inline uint16_t scale_bits(unsigned byte, bool ue8m0) {
    if (ue8m0) return byte == 255 ? 0x7fc0u : (byte ? byte << 7 : 0x40u);
    if (byte >= 127) return 0x7fc0u;
    if (byte >= 8) return ((byte >> 3) + 120u) * 128u + (byte & 7u) * 16u;
    if (!byte) return 0;
    const unsigned e = byte >= 4 ? 2 : (byte >= 2 ? 1 : 0);
    return ((118u + e) << 7) + ((byte - (1u << e)) << (7 - e));
}

// The 528 B transfer puts the last 32 B at offset 512. The 16 scale bytes
// start at 528. Expand forwards there, backwards for the 288 B in-place tail.
__aicore__ inline void expand_packed_scales(__ubuf__ uint8_t* row, unsigned width) {
    if (width == 528) {
        auto* out = reinterpret_cast<__ubuf__ uint16_t*>(row + 512);
        for (unsigned j = 0; j < 16; ++j) out[j] = scale_bits(row[528+j], true);
    } else if (width == 288) {
        auto* out = reinterpret_cast<__ubuf__ uint16_t*>(row + 256);
        for (int j = 31; j >= 0; --j) out[j] = scale_bits(row[256+j], false);
    }
}
