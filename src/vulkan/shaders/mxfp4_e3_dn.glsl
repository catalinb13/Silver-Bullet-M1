// Lossless 3-bit delta-packed E8M0 exponent plane helper for MXFP4 SoA ffn_down_exps (nb = 128).
// Each row stores 13 u32 words (52 bytes instead of 128 bytes):
//   w[0]: bits 0..7 = base_e (lo)
//   w[1..12]: 128 x 3-bit deltas (384 bits = 12 u32), LSB-first
// Saves 58,368 B/expert = 28.5 MiB/layer = 427.5 MiB across 15 layers, zero numerical drift.
#ifndef MXFP4_E3_DN_GLSL
#define MXFP4_E3_DN_GLSL

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer U32_E3_DN { uint v[]; };

uint mxfp4_e3_dn_at(uint64_t ebase, uint row, uint blk) {
    uint64_t rb = ebase + uint64_t(row) * 52ul;
    uint lo = U32_E3_DN(rb).v[0] & 0xFFu;
    uint bit = blk * 3u;
    uint wi = bit >> 5u;
    uint sh = bit & 31u;
    uint d = U32_E3_DN(rb + 4ul).v[wi] >> sh;
    if (sh > 29u) d |= U32_E3_DN(rb + 4ul).v[wi + 1u] << (32u - sh);
    return lo + (d & 7u);
}

#endif
