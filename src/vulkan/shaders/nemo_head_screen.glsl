// Shared helpers for the RaBitQ 2-bit screened Q5_K output head (NemoChonk 3072-dim).
// Algorithm adapted from Gufo's nemochonk_head_screen.{hpp,hip} (MIT).
#ifndef NEMO_HEAD_SCREEN_GLSL
#define NEMO_HEAD_SCREEN_GLSL

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer HS_U4R { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer HS_U32R { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer HS_U32W { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer HS_F32R { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer HS_F32W { float v[]; };

const uint HS_COLS = 3072u;
const uint HS_WORDS = 96u;        // 3072 / 32
const uint HS_PREFIX_WORDS = 64u; // first 2048 values
const uint HS_SIGN_WORDS = 32u;   // remaining 1024 values
const uint HS_REST_WORDS = 128u;  // 32 sign + 96 second-bit
const uint HS_PLANES = 5u;
const int HS_INPUT_MAX = 15;
const float HS_SIGMAS = 8.3256;   // exp(-z^2 / 2) = 2^-50
const float HS_ROUNDING = 2e-5;
const float HS_STEP = 0.996;
const uint HS_MAX_T = 4u;
const uint HS_Q_STRIDE = 512u;
const uint HS_LMAX_OFF = HS_MAX_T * HS_Q_STRIDE; // 2048

uint hs_key(float f) {
    uint u = floatBitsToUint(f == 0.0 ? 0.0 : f);
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

float hs_unkey(uint k) {
    return uintBitsToFloat((k & 0x80000000u) != 0u ? (k & 0x7FFFFFFFu) : ~k);
}

uint hs_random(uint r, uint i) {
    uint h = (r * HS_COLS + i + 1u) * 0x9E3779B9u;
    h ^= h >> 16u;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13u;
    h *= 0xC2B2AE35u;
    h ^= h >> 16u;
    return h;
}

uint hs_sign_bit(uint r, uint i) {
    return hs_random(r, i) & 0x80000000u;
}

int hs_dither(float v, uint i) {
    float u = float(hs_random(2u, i) >> 8u) * uintBitsToFloat(0x33800000u); // 2^-24
    int q = int(floor(v + u));
    return clamp(q, -HS_INPUT_MAX, HS_INPUT_MAX);
}

float hs_flip(float v, uint sign) {
    return uintBitsToFloat(floatBitsToUint(v) ^ sign);
}

int hs_plane_weight(uint b) {
    return b == (HS_PLANES - 1u) ? -16 : (1 << int(b));
}

// Extract 4 signed/unsigned Q5_K nibbles + high bits at index `k` (0..3) into vec4.
vec4 hs_q5_vec(uint q0, uint h) {
    uint m = (q0 & 0x0F0F0F0Fu) | ((h & 0x01010101u) << 4u);
    return vec4(unpack8(m));
}

// Unpack the 8 (scale, min) pairs of a Q5_K block header.
void hs_q5_scales(uvec4 hdr, uint j, out float sc, out float mn) {
    if (j < 4u) {
        // Exact GGUF get_scale_min_k4 layout via hdr bytes.
        sc = float((j == 0u ? hdr.y : j == 1u ? (hdr.y >> 8u) : j == 2u ? (hdr.y >> 16u) : (hdr.y >> 24u)) & 63u);
        mn = float((j == 0u ? hdr.z : j == 1u ? (hdr.z >> 8u) : j == 2u ? (hdr.z >> 16u) : (hdr.z >> 24u)) & 63u);
    } else {
        uint b4 = (hdr.z >> (8u * (j - 4u))) & 0xFFu;
        uint b0 = (hdr.y >> (8u * (j - 4u))) & 0xFFu;
        uint b8 = (hdr.w >> (8u * (j - 4u))) & 0xFFu;
        sc = float((b8 & 0x0Fu) | ((b0 >> 6u) << 4u));
        mn = float((b8 >> 4u) | ((b4 >> 6u) << 4u));
    }
}

// Exact Q5_K single-row dot product against an f32 vector x (cols = 3072, nb = 12 blocks).
float hs_q5k_dot_row(uint64_t w_base, uint row, uint cols, HS_F32R x, uint x_off) {
    uint nb = cols >> 8u;
    uint64_t rbase = w_base + uint64_t(row) * uint64_t(nb) * 176ul;
    float acc = 0.0;
    for (uint i = 0u; i < nb; i++) {
        uint64_t b = rbase + uint64_t(i) * 176ul;
        uvec4 hdr = HS_U4R(b).v[0];
        vec2 dm = unpackHalf2x16(hdr.x);
        float d = dm.x, dmin = dm.y;
        uint xb = x_off + i * 256u;
        float bsum = 0.0;
        for (uint g = 0u; g < 4u; g++) {
            float sc0, m0, sc1, m1;
            hs_q5_scales(hdr, 2u * g, sc0, m0);
            hs_q5_scales(hdr, 2u * g + 1u, sc1, m1);
            float d0 = d * sc0, min0 = dmin * m0;
            float d1 = d * sc1, min1 = dmin * m1;
            uint sh0 = 2u * g, sh1 = 2u * g + 1u;
            uvec4 qh0 = HS_U4R(b + 16ul).v[0];
            uvec4 qh1 = HS_U4R(b + 16ul).v[1];
            uvec4 qs0 = HS_U4R(b + 48ul).v[2u * g];
            uvec4 qs1 = HS_U4R(b + 48ul).v[2u * g + 1u];
            uint qha0[4] = uint[4](qh0.x, qh0.y, qh0.z, qh0.w);
            uint qha1[4] = uint[4](qh1.x, qh1.y, qh1.z, qh1.w);
            uint qsa0[4] = uint[4](qs0.x, qs0.y, qs0.z, qs0.w);
            uint qsa1[4] = uint[4](qs1.x, qs1.y, qs1.z, qs1.w);
            float s0 = 0.0, s1 = 0.0, sum0 = 0.0, sum1 = 0.0;
            [[unroll]] for (uint k = 0u; k < 4u; k++) {
                uint q_lo = (qsa0[k] & 0x0F0F0F0Fu) | (((qha0[k] >> sh0) & 0x01010101u) << 4u);
                uint q_hi = ((qsa0[k] >> 4u) & 0x0F0F0F0Fu) | (((qha0[k] >> sh1) & 0x01010101u) << 4u);
                vec4 w0 = vec4(unpack8(q_lo));
                vec4 w1 = vec4(unpack8(q_hi));
                vec4 x0 = vec4(x.v[xb + 64u * g + 4u * k], x.v[xb + 64u * g + 4u * k + 1u], x.v[xb + 64u * g + 4u * k + 2u], x.v[xb + 64u * g + 4u * k + 3u]);
                vec4 x1 = vec4(x.v[xb + 64u * g + 32u + 4u * k], x.v[xb + 64u * g + 32u + 4u * k + 1u], x.v[xb + 64u * g + 32u + 4u * k + 2u], x.v[xb + 64u * g + 32u + 4u * k + 3u]);
                s0 += dot(w0, x0); sum0 += (x0.x + x0.y) + (x0.z + x0.w);
                s1 += dot(w1, x1); sum1 += (x1.x + x1.y) + (x1.z + x1.w);
            }
            [[unroll]] for (uint k = 0u; k < 4u; k++) {
                uint q_lo = (qsa1[k] & 0x0F0F0F0Fu) | (((qha1[k] >> sh0) & 0x01010101u) << 4u);
                uint q_hi = ((qsa1[k] >> 4u) & 0x0F0F0F0Fu) | (((qha1[k] >> sh1) & 0x01010101u) << 4u);
                vec4 w0 = vec4(unpack8(q_lo));
                vec4 w1 = vec4(unpack8(q_hi));
                vec4 x0 = vec4(x.v[xb + 64u * g + 16u + 4u * k], x.v[xb + 64u * g + 16u + 4u * k + 1u], x.v[xb + 64u * g + 16u + 4u * k + 2u], x.v[xb + 64u * g + 16u + 4u * k + 3u]);
                vec4 x1 = vec4(x.v[xb + 64u * g + 48u + 4u * k], x.v[xb + 64u * g + 48u + 4u * k + 1u], x.v[xb + 64u * g + 48u + 4u * k + 2u], x.v[xb + 64u * g + 48u + 4u * k + 3u]);
                s0 += dot(w0, x0); sum0 += (x0.x + x0.y) + (x0.z + x0.w);
                s1 += dot(w1, x1); sum1 += (x1.x + x1.y) + (x1.z + x1.w);
            }
            bsum = fma(d0, s0, fma(-min0, sum0, fma(d1, s1, fma(-min1, sum1, bsum))));
        }
        acc += bsum;
    }
    return acc;
}

// Dequantize one Q5_K row (cols = 3072) into shared `a[3072]` using 256 threads.
void hs_q5k_load_row(uint64_t w_base, uint row, uint cols, uint tid, inout float dst_val[12]) {
    uint nb = cols >> 8u;
    uint64_t rbase = w_base + uint64_t(row) * uint64_t(nb) * 176ul;
    // tid in 0..255 maps to 12 elements (one per super-block `i = 0..11`).
    for (uint i = 0u; i < nb; i++) {
        uint64_t b = rbase + uint64_t(i) * 176ul;
        uvec4 hdr = HS_U4R(b).v[0];
        vec2 dm = unpackHalf2x16(hdr.x);
        uint g = tid >> 6u;       // 0..3
        uint sub = tid & 63u;     // 0..63
        uint half_ = sub >> 5u;   // 0=lo nibble, 1=hi nibble
        uint pos = sub & 31u;     // 0..31 within the 32-element half
        float sc, mn;
        hs_q5_scales(hdr, 2u * g + half_, sc, mn);
        uint qbyte_idx = g * 32u + pos;
        uint qword = HS_U32R(b + 48ul).v[qbyte_idx >> 2u];
        uint qbyte = (qword >> (8u * (qbyte_idx & 3u))) & 0xFFu;
        uint q4 = half_ == 0u ? (qbyte & 0x0Fu) : (qbyte >> 4u);
        uint qhword = HS_U32R(b + 16ul).v[pos >> 2u];
        uint qhbyte = (qhword >> (8u * (pos & 3u))) & 0xFFu;
        uint sh = 2u * g + half_;
        uint q5 = q4 | (((qhbyte >> sh) & 1u) << 4u);
        dst_val[i] = dm.x * sc * float(q5) - dm.y * mn;
    }
}

#endif
