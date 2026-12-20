// c842 XEN_DS41_WOA_FP8: the wo_a exchange in its act_quant form. wo_b is an fp8 Linear, so the layer runs fq_fp8_rows_bf16 (the reference
// act_quant round trip, blocks of 32) on the gathered wo_a rows before wo_b. Those fq values are exactly (e4m3 code, e8m0 block scale); the
// gather therefore carries 1 byte per element + 1 scale byte per 32 elements (4.3 MB instead of 8.4 MB a card at 512 rows) and the receiver
// decodes the exact fq values. Bit identical to gathering bf16 and calling fq_fp8_rows_bf16 on the full rows: every 32-block lies inside a
// slice (wo_a_slice = 2048 = 64 blocks), so the round trip is block-local and decode(encode(x)) == fq_fp8_block(x) bit for bit.
// Host gate: tests/host/ds41_woa_fp8.cpp (all 256 e4m3 codes, edge blocks, random bf16 rows, the slice layout).
#pragma once

#include <cstdint>

#include "attn_core.hpp"

namespace xenithium::ds41::attn {

// one 32-element block of bf16 bits -> 32 e4m3 codes + 1 e8m0 scale: exactly fq_fp8_block's amax / round_scale / clamp / q_e4m3 choice.
inline void fq_fp8_enc_block(const uint16_t *x, uint8_t *codes, uint8_t *scale) {
  float t[32];
  float amax = 0.f;
  for (int i = 0; i < 32; ++i) {
    t[i] = bf16f(x[i]);
    amax = fmax_(amax, fabs_(t[i]));
  }
  amax = fmax_(amax, 1e-4f);
  const float s = round_scale(amax, 1.0f / 448.0f);
  *scale = e8m0_byte(s);
  for (int i = 0; i < 32; ++i) {
    float tt = t[i] / s;
    tt = tt > 448.f ? 448.f : (tt < -448.f ? -448.f : tt);
    const float q = q_e4m3(tt);
    // sign from tt: a negative value that rounds to zero is -0.0 in fq_fp8_block (q_e4m3 returns -0.0) and keeps the sign bit there;
    // q < 0 would miss it (-0.0 < 0 is false)
    codes[i] = static_cast<uint8_t>((tt < 0.f ? 0x80u : 0u) | e4m3_byte(fabs_(q)));
  }
}

// the inverse: 32 e4m3 codes + their e8m0 scale -> the fq_fp8_block bf16 bits (bfround(q_e4m3(t) * s) with the same q and s).
inline void fq_fp8_dec_block(const uint8_t *codes, uint8_t scale, uint16_t *out) {
  const float s = e8m0_val(scale);
  for (int i = 0; i < 32; ++i) {
    const uint8_t c = codes[i];
    float v = e4m3_val(static_cast<uint8_t>(c & 0x7fu));
    if (c & 0x80u) v = -v;
    out[i] = f2bf(v * s);
  }
}

// row layout of the packed exchange: one slice of n elements is its n e4m3 codes followed by its n/32 e8m0 scale bytes; a gathered
// full row of `ranks` slices is the slices back to back. wo_a_slice = o_groups * o_lora / ranks and every slice is a multiple of 32.
inline int64_t fq_fp8_slice_bytes(int64_t slice_n) { return slice_n + slice_n / 32; }

// kernel bodies (shared with the host test): pack block b of a row of an [rows][n] bf16 matrix into its [rows][n + n/32] bytes.
inline void fq_fp8_pack_block(const uint16_t *row_x, uint8_t *row_packed, int n, int b) {
  fq_fp8_enc_block(row_x + static_cast<int64_t>(b) * 32, row_packed + static_cast<int64_t>(b) * 32, row_packed + n + b);
}

// unpack block bfull of a gathered full row (slice_n codes+scales per sender slice) into the [full_n] bf16 row.
inline void fq_fp8_unpack_block(const uint8_t *row_packed, int slice_n, int bfull, uint16_t *row_out) {
  const int nb_s = slice_n / 32;
  const int s = bfull / nb_s, b = bfull - s * nb_s;
  const uint8_t *base = row_packed + static_cast<int64_t>(s) * fq_fp8_slice_bytes(slice_n);
  fq_fp8_dec_block(base + static_cast<int64_t>(b) * 32, base[slice_n + b], row_out + static_cast<int64_t>(s) * slice_n + static_cast<int64_t>(b) * 32);
}

}  // namespace xenithium::ds41::attn
