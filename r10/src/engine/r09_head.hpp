#pragma once
// R09: output layer in bit planes. Same bits as the 12-bit tiles (c12_format.hpp), only sorted: A = exponent code, sign, highest mantissa bit (6 bits per weight), B = second mantissa bit,
// C = the other five. A or A + B alone give every logit with a proven error bound; only the few rows that can still win are then computed from all bits (r09_head.cuh).
// Quad = 16 rows x 64 columns, 32 lanes with the lane order of the 12-bit tiles. Words of a lane: A 0-3: exponent codes of tile i (as word 2 of a 12-bit tile), 4: signs, 5: mantissa bit 6;
// B: mantissa bit 5; C 0-3: mantissa bits 3-0 in the places of the codes, 4: mantissa bit 4. Single bits: tile i, register j, half h at bit 4 i + j + 16 h.
// Behind the A words of a tile row: two quads of plain BF16, the error of the weights along HD_P main directions of the hidden states (first for A, second for A + B).
#include <cmath>
#include <cstring>
#include <vector>
#include "c12_format.hpp"
namespace canon {
static constexpr int HD_P = 64;
struct HeadHost { std::vector<uint32_t> A, B, C; std::vector<float> err; int nq = 0, stride = 0; };      // err [2][M][2]: bound = err0 * |x outside the directions| + err1 * |x|
inline HeadHost head_planes(const C12Host& H) {
    HeadHost O; const int R = H.M / 16; O.nq = H.K / 64; O.stride = O.nq * 192 + 2 * 512;
    if (H.C12 * 16 != H.K || H.M % 16) { std::fprintf(stderr, "FATAL: output matrix with an unexpected shape\n"); std::exit(60); }
    O.A.assign(size_t(R) * O.stride, 0u); O.B.assign(size_t(R) * O.nq * 32, 0u); O.C.assign(size_t(R) * O.nq * 160, 0u);
    #pragma omp parallel for schedule(static)
    for (int tr = 0; tr < R; tr++) for (int qd = 0; qd < O.nq; qd++) for (int l = 0; l < 32; l++) {
        const uint32_t* q = H.q.data() + size_t(tr) * H.stride_w + qd * 384 + l; uint32_t *a = O.A.data() + size_t(tr) * O.stride + qd * 192 + l, *b = O.B.data() + (size_t(tr) * O.nq + qd) * 32 + l, *c = O.C.data() + (size_t(tr) * O.nq + qd) * 160 + l;
        for (int i = 0; i < 4; i++) {
            const uint32_t u = q[i * 96], v = q[i * 96 + 32]; a[i * 32] = q[i * 96 + 64]; uint32_t n = 0;
            for (int j = 0; j < 4; j++) {
                const uint32_t w = j & 2 ? v : u, sm = j & 1 ? c12_rotl(w, 24) : w;
                for (int h = 0; h < 2; h++) { const uint32_t x = (sm >> (16 * h)) & 0xffffu; const int p = 4 * i + j + 16 * h; a[4 * 32] |= (x >> 15) << p; a[5 * 32] |= (x >> 6 & 1u) << p; b[0] |= (x >> 5 & 1u) << p; c[4 * 32] |= (x >> 4 & 1u) << p; n |= (x & 15u) << (4 * j + 16 * h); }
            }
            c[i * 32] = n;
        }
    }
    return O;
}
// value of one weight from the planes: sign and mantissa bits (as in 0x807f), code
inline uint32_t head_sm(const HeadHost& O, int r, int k, uint32_t& code) {
    int lane, reg, hi; cg_tile_pos(r & 15, k & 15, lane, reg, hi); const int tr = r >> 4, qd = k >> 6, i = (k >> 4) & 3, p = 4 * i + reg + 16 * hi, s = 4 * reg + 16 * hi;
    const uint32_t *a = O.A.data() + size_t(tr) * O.stride + qd * 192 + lane, *b = O.B.data() + (size_t(tr) * O.nq + qd) * 32 + lane, *c = O.C.data() + (size_t(tr) * O.nq + qd) * 160 + lane;
    code = (a[i * 32] >> s) & 15u; return (a[4 * 32] >> p & 1u) << 15 | (a[5 * 32] >> p & 1u) << 6 | (b[0] >> p & 1u) << 5 | (c[4 * 32] >> p & 1u) << 4 | (c[i * 32] >> s & 15u);
}
inline bool head_verify(const HeadHost& O, const C12Host& H) {
    bool ok = true;
    #pragma omp parallel for schedule(static) reduction(&&:ok)
    for (int r = 0; r < H.M; r++) for (int k = 0; k < H.K; k++) {
        int lane, reg, hi; cg_tile_pos(r & 15, k & 15, lane, reg, hi); const uint32_t *t = H.q.data() + size_t(r >> 4) * H.stride_w + (k >> 4) * 96, w = t[(reg >> 1) * 32 + lane], sm = (((reg & 1) ? c12_rotl(w, 24) : w) >> (16 * hi)) & 0x807fu, cd = (t[64 + lane] >> (reg * 4 + hi * 16)) & 15u; uint32_t c;
        if (head_sm(O, r, k, c) != sm || c != cd) ok = false;
    }
    return ok;
}
inline uint16_t head_bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
inline float head_f32(uint32_t b) { const uint32_t u = b << 16; float f; std::memcpy(&f, &u, 4); return f; }
// The rough value of a weight: the bits of A (or A + B), the rest replaced by the middle of what it can be. P [HD_P][K]: orthonormal directions. Fills the plain quads and the bounds.
inline void head_bounds(HeadHost& O, const C12Host& H, const float* P) {
    const int K = H.K, M = H.M; O.err.assign(size_t(M) * 4, 0.0f);
    #pragma omp parallel
    {
        std::vector<float> E(K);
        #pragma omp for schedule(dynamic, 64)
        for (int r = 0; r < M; r++) {
            const uint8_t* base = H.base.data() + size_t(r >> 4) * O.nq; const float back = H.rsc[r];
            for (int V = 0; V < 2; V++) {
                double e2 = 0, w2 = 0, q2 = 0;
                for (int k = 0; k < K; k++) {
                    uint32_t c; const uint32_t sm = head_sm(O, r, k, c), ex = c ? ((base[k >> 6] & 127u) + c) << 7 : 0u, keep = V ? 0x8060u : 0x8040u, mid = V ? 0x10u : 0x20u;
                    const float w = head_f32(sm | ex), q = head_f32((sm & keep) | mid | ex); E[k] = (w - q) * back; e2 += double(E[k]) * E[k]; w2 += double(w * back) * (w * back); q2 += double(q * back) * (q * back);
                }
                double p2 = 0, d2 = 0;
                for (int j = 0; j < HD_P; j++) {
                    const float* p = P + size_t(j) * K; double s = 0;
                    #pragma omp simd reduction(+:s)
                    for (int k = 0; k < K; k++) s += double(E[k]) * p[k];
                    const uint16_t b = head_bf(float(s / back)); const double t = double(head_f32(b)) * back; p2 += s * s; d2 += (t - s) * (t - s);
                    int lane, reg, hi; cg_tile_pos(r & 15, j & 15, lane, reg, hi); O.A[size_t(r >> 4) * O.stride + O.nq * 192 + V * 512 + (j >> 4) * 128 + reg * 32 + lane] |= uint32_t(b) << (16 * hi);
                }
                O.err[size_t(V) * M * 2 + r * 2] = float(std::sqrt(std::max(0.0, e2 - p2) + 1e-4 * e2) * 1.00001);
                O.err[size_t(V) * M * 2 + r * 2 + 1] = float(std::sqrt(d2) + std::sqrt(p2) / 256 + 2.6e-4 * (std::sqrt(w2) + std::sqrt(q2) + 1.01 * std::sqrt(p2)));      // rounding: of the stored error, of x along the directions, of the two sums (352 and 356 steps, over the exact and over the short weights with the part along the directions: canon rounding as R_CANON).
            }
        }
    }
}
}  // namespace canon
