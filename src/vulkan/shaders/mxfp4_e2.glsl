// Lossless 2-bit delta-packed E8M0 exponent plane helper for MXFP4 SoA ffn_up_exps (nb = 24).
// Each row stores a single 8-byte uvec2 instead of 24 bytes (3x smaller, zero numerical drift).
#ifndef MXFP4_E2_GLSL
#define MXFP4_E2_GLSL

layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer U2R_E2 { uvec2 v[]; };

uint mxfp4_e2_unpack(uvec2 pk, uint blk) {
    uint lo = pk.x & 0xFFu;
    uint word = blk < 12u ? (pk.x >> (8u + 8u * (blk >> 2u))) : (pk.y >> (8u * ((blk - 12u) >> 2u)));
    return lo + ((word >> (2u * (blk & 3u))) & 3u);
}

uint mxfp4_e2_at(uint64_t ebase, uint row, uint blk) {
    uvec2 pk = U2R_E2(ebase + uint64_t(row) * 8ul).v[0];
    return mxfp4_e2_unpack(pk, blk);
}

#endif
