//! Lossless 2-bit delta-packing for MXFP4 E8M0 exponent planes (`ffn_up_exps`, `cols = 768`, `nb = 24`).
//!
//! For each row of 24 E8M0 exponents `e[0..24]`, when `max(e) - min(e) <= 3`, the entire row packs
//! losslessly into a single `[u32; 2]` (`8` bytes instead of `24` bytes — a 3× reduction):
//!   * `w0`: byte 0 = `base_e`, bytes 1..3 = 2-bit deltas for blocks `0..4`, `4..8`, `8..12`
//!   * `w1`: bytes 0..2 = 2-bit deltas for blocks `12..16`, `16..20`, `20..24`, byte 3 = `0`
//!
//! Across NemoChonk Nano 95B-A7B Q3_K_XL's 28 MXFP4 `ffn_up_exps` layers (`512` experts × `4096` rows),
//! packing `24 -> 8` bytes/row saves **896.0 MiB** of RAM and active MoE scale bandwidth with zero
//! numerical drift.
//!
//! Idea adapted from Gufo's `TryPackMxfp4E2` (Technique T6, MIT).

pub const NEMO_UP_NB: usize = 24;
pub const NEMO_UP_COLS: usize = NEMO_UP_NB * 32;
pub const NEMO_UP_ROW_BYTES_E2: usize = NEMO_UP_NB * 16 + 8;

/// Lossless 3-bit delta-packed E8M0 layout for `ffn_down_exps` (`cols = 4096`, `nb = 128`).
/// Saves `128 - 52 = 76` bytes/row = `58,368` B/expert = `28.5 MiB/layer` (`427.5 MiB` across 15 layers).
pub const NEMO_DN_NB: usize = 128;
pub const NEMO_DN_COLS: usize = NEMO_DN_NB * 32;
pub const NEMO_DN_E_BYTES_E3: usize = 52;
pub const NEMO_DN_ROW_BYTES_E3: usize = NEMO_DN_NB * 16 + NEMO_DN_E_BYTES_E3;

/// Byte stride of one E2-packed `ffn_up_exps` expert matrix (`rows x 768`, MXFP4 SoA + 2-bit E8M0).
#[inline]
pub const fn e2_stride(rows: usize) -> usize {
    rows * NEMO_UP_ROW_BYTES_E2
}

/// Byte stride of one E3-packed `ffn_down_exps` expert matrix (`rows x 4096`, MXFP4 SoA + 3-bit E8M0).
#[inline]
pub const fn e3_dn_stride(rows: usize) -> usize {
    rows * NEMO_DN_ROW_BYTES_E3
}

/// True if `(cols, rows, stride)` identifies an E2-packed MXFP4 SoA `ffn_up_exps` tensor.
#[inline]
pub const fn is_e2_layout(cols: usize, rows: usize, stride: usize) -> bool {
    cols == NEMO_UP_COLS && rows > 0 && stride == e2_stride(rows)
}

/// True if `(cols, rows, stride)` identifies an E3-packed MXFP4 SoA `ffn_down_exps` tensor.
#[inline]
pub const fn is_e3_dn_layout(cols: usize, rows: usize, stride: usize) -> bool {
    cols == NEMO_DN_COLS && rows > 0 && stride == e3_dn_stride(rows)
}

/// Losslessly pack a 128-exponent `ffn_down_exps` row into 13 `u32` words (52 bytes).
/// Returns `None` if `max(e) - min(e) > 7`.
#[inline]
pub fn pack_row_128_e3(e: &[u8; NEMO_DN_NB]) -> Option<[u32; 13]> {
    let mut lo = u8::MAX;
    let mut hi = 0u8;
    for &x in e {
        if x < lo { lo = x; }
        if x > hi { hi = x; }
    }
    if hi - lo > 7 { return None; }
    let mut out = [0u32; 13];
    out[0] = lo as u32;
    for (i, &x) in e.iter().enumerate() {
        let d = (x - lo) as u32;
        let bit = i * 3;
        let wi = 1 + (bit >> 5);
        let sh = bit & 31;
        out[wi] |= d << sh;
        if sh > 29 { out[wi + 1] |= d >> (32 - sh); }
    }
    Some(out)
}

/// Unpack a 13-word E3 `ffn_down_exps` row back into 128 exact E8M0 exponent bytes.
#[inline]
pub fn unpack_row_128_e3(pk: [u32; 13]) -> [u8; NEMO_DN_NB] {
    let lo = (pk[0] & 0xFF) as u8;
    let mut out = [0u8; NEMO_DN_NB];
    for (i, slot) in out.iter_mut().enumerate() {
        let bit = i * 3;
        let wi = 1 + (bit >> 5);
        let sh = bit & 31;
        let mut d = pk[wi] >> sh;
        if sh > 29 { d |= pk[wi + 1] << (32 - sh); }
        *slot = lo + ((d & 7) as u8);
    }
    out
}

/// Try to losslessly pack a single 24-exponent row into `[u32; 2]`.
/// Returns `None` if any exponent exceeds `min_e + 3` (caller keeps the layer unpacked).
#[inline]
pub fn pack_row_24(e: &[u8; NEMO_UP_NB]) -> Option<[u32; 2]> {
    let mut lo = u8::MAX;
    let mut hi = 0u8;
    for &x in e {
        if x < lo { lo = x; }
        if x > hi { hi = x; }
    }
    if hi - lo > 3 {
        return None;
    }
    let mut w0 = lo as u32;
    let mut w1 = 0u32;
    for c in 0..3 {
        let mut byte = 0u32;
        for j in 0..4 {
            byte |= ((e[c * 4 + j] - lo) as u32) << (2 * j);
        }
        w0 |= byte << (8 * (c + 1));
    }
    for c in 0..3 {
        let mut byte = 0u32;
        for j in 0..4 {
            byte |= ((e[(c + 3) * 4 + j] - lo) as u32) << (2 * j);
        }
        w1 |= byte << (8 * c);
    }
    Some([w0, w1])
}

/// Unpack a single `[u32; 2]` word back into 24 exact E8M0 exponent bytes.
#[inline]
pub fn unpack_row_24(pk: [u32; 2]) -> [u8; NEMO_UP_NB] {
    let lo = (pk[0] & 0xFF) as u8;
    let mut out = [0u8; NEMO_UP_NB];
    for c in 0..3 {
        let byte = (pk[0] >> (8 * (c + 1))) & 0xFF;
        for j in 0..4 {
            out[c * 4 + j] = lo + (((byte >> (2 * j)) & 3) as u8);
        }
    }
    for c in 0..3 {
        let byte = (pk[1] >> (8 * c)) & 0xFF;
        for j in 0..4 {
            out[(c + 3) * 4 + j] = lo + (((byte >> (2 * j)) & 3) as u8);
        }
    }
    out
}

/// Try to pack an entire SoA exponent plane (`rows * 24` bytes per expert, `n_expert` experts).
/// Returns `Some(packed_words)` (`n_expert * rows * 2` `u32`s) if 100% of rows fit losslessly.
pub fn try_pack_plane(e_bytes: &[u8], rows: usize, n_expert: usize) -> Option<Vec<u32>> {
    let expect = n_expert.checked_mul(rows)?.checked_mul(NEMO_UP_NB)?;
    if e_bytes.len() != expect {
        return None;
    }
    let mut out = Vec::with_capacity(n_expert * rows * 2);
    for chunk in e_bytes.chunks_exact(NEMO_UP_NB) {
        let arr: &[u8; NEMO_UP_NB] = chunk.try_into().ok()?;
        let pk = pack_row_24(arr)?;
        out.push(pk[0]);
        out.push(pk[1]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_lossless_and_rejects_outliers() {
        let mut e = [120u8; NEMO_UP_NB];
        for i in 0..NEMO_UP_NB {
            e[i] = 120 + (i % 4) as u8;
        }
        let pk = pack_row_24(&e).expect("span 3 should pack");
        assert_eq!(unpack_row_24(pk), e);

        let mut bad = e;
        bad[17] = 124; // span = 4
        assert_eq!(pack_row_24(&bad), None);

        let plane: Vec<u8> = [e, e].concat();
        let packed = try_pack_plane(&plane, 2, 1).expect("2 valid rows pack");
        assert_eq!(packed.len(), 4);
        assert_eq!(unpack_row_24([packed[0], packed[1]]), e);
        assert_eq!(unpack_row_24([packed[2], packed[3]]), e);

        let bad_plane: Vec<u8> = [e, bad].concat();
        assert_eq!(try_pack_plane(&bad_plane, 2, 1), None);

        let mut dn = [118u8; NEMO_DN_NB];
        for (i, v) in dn.iter_mut().enumerate() { *v = 118 + (i % 8) as u8; }
        let pk_dn = pack_row_128_e3(&dn).expect("span 7 should pack");
        assert_eq!(unpack_row_128_e3(pk_dn), dn);
        let mut dn_bad = dn;
        dn_bad[127] = 126; // span = 8
        assert_eq!(pack_row_128_e3(&dn_bad), None);
        assert!(is_e3_dn_layout(NEMO_DN_COLS, 768, e3_dn_stride(768)));
        assert_eq!(e3_dn_stride(768) % 16, 0);
    }
}
