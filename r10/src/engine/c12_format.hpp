#pragma once
// R08: lossless 12-bit BF16 weights + one canonical (batch-invariant) matmul for every token count.
//
// Y[t][r] = sum_k W[r][k] X[t][k].  The value of Y[t][r] depends only on W[r] and X[t]:
//   a = one m16n8k16 tensor-core chain over all columns in ascending order (weights inside the exponent window),
//   e = the row's other weights ("exceptions") added one by one in ascending order with fmaf, starting from +0,   y = a * rsc + e.
// Every kernel does exactly this, whatever the batch size; the exceptions never touch the running sum, so the main loop does not wait for them.
//
// Tile = 16 rows x 16 columns.  12-bit tile = 384 B = 3 words per lane, already in the lane's tensor-core fragment order:
//   word0: sign+mantissa of a0 in place (mask 807F807F) and of a1 in the exponent gaps (rotated left by 8); word1: same for a2,a3;
//   word2: 4-bit exponent codes, a_j low half at bits 4j, high half at 16+4j. code c>0 -> exponent base+c, c==0 -> +0. Unpacking = rotate, mask, add.
//   base: one byte per 16 rows x 64 columns: bits 0-6 base, bit 7 set if the 1024 weights contain a code 0. Weights outside base+1..base+15 live in a per-row outlier list (col<<16 | bf16 bits).
// Rows whose weights are all far smaller or larger than their 15 neighbours (nearly dead neurons) are stored with their exponents shifted by a whole number;
// the row sum is multiplied by that power of two (rsc) before the exceptions, which keep their original bits, are added.
// Columns >= C12*16 are stored as plain BF16 tiles (512 B, 4 words per lane), used for the near-zero neurons of the FFN matrices.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

namespace canon {

struct C12Mat {
    const uint32_t* q = nullptr;      // tiles
    const uint8_t* base = nullptr;    // [tile rows][K/64]
    const uint32_t* ooff = nullptr;   // [M+1]
    const uint32_t* oent = nullptr;
    const float* rsc = nullptr;       // [M] row factors, null when all are 1
    int32_t M = 0, K = 0, C12 = 0;    // C12: 12-bit tiles per tile row (multiple of 4)
    int32_t stride_w = 0;             // words per tile row
    const uint32_t *h = nullptr, *x = nullptr, *xo = nullptr;      // R09: set when the exponent part has variable length (r09_c11.hpp); q and stride_w then describe that form
};
// ---------- host side ----------
struct C12Host { std::vector<uint32_t> q, ooff, oent; std::vector<uint8_t> base; std::vector<int> shift; std::vector<float> rsc; int M, K, C12, stride_w; uint64_t bytes() const { return q.size() * 4 + base.size() + ooff.size() * 4 + oent.size() * 4; } };

inline uint32_t c12_rotl(uint32_t v, int n) { return (v << n) | (v >> (32 - n)); }
inline void cg_tile_pos(int r, int k, int& lane, int& reg, int& hi) {   // r,k in 0..15
    lane = (r & 7) * 4 + (k >> 2); reg = (r >> 3) + (k & 2); hi = k & 1;      // a lane needs four neighbouring inputs: one 8-byte read
}
inline C12Host c12_encode(const uint16_t* W, int M, int K, int C12 = -1) {
    C12Host H; H.M = M; H.K = K; const int R = (M + 15) / 16, C = K / 16, Q = K / 64;
    if (K % 64) { std::fprintf(stderr, "c12: K %d not a multiple of 64\n", K); std::exit(60); }
    H.C12 = C12 < 0 ? C : C12; H.stride_w = H.C12 * 96 + (C - H.C12) * 128;
    H.q.assign(static_cast<size_t>(R) * H.stride_w, 0u); H.base.assign(static_cast<size_t>(R) * Q, 0);
    std::vector<std::vector<uint32_t>> ol(M); H.shift.assign(M, 0);
    #pragma omp parallel for schedule(static)
    for (int tr = 0; tr < R; tr++) {
        uint32_t* row = H.q.data() + static_cast<size_t>(tr) * H.stride_w;
        const int rn = std::min(16, M - tr * 16);
        auto fit = [&](int qd, int& bs, uint32_t* miss) {          // best exponent window of 16 rows x 64 columns
            int hist[512] = {0}, cs[513] = {0};
            for (int r = 0; r < rn; r++) for (int k = 0; k < 64; k++) { const int e = (W[static_cast<size_t>(tr * 16 + r) * K + qd * 64 + k] >> 7) & 255; if (e) hist[std::min(511, std::max(0, e + H.shift[tr * 16 + r]))]++; }
            for (int e = 0; e < 512; e++) cs[e + 1] = cs[e] + hist[e];
            int bestn = -1; for (int b = 0; b <= 127; b++) { const int n = cs[b + 16] - cs[b + 1]; if (n >= bestn) { bestn = n; bs = b; } }
            if (miss) for (int r = 0; r < rn; r++) for (int k = 0; k < 64; k++) { const uint16_t v = W[static_cast<size_t>(tr * 16 + r) * K + qd * 64 + k]; const int c = ((v >> 7) & 255) + H.shift[tr * 16 + r] - bs; miss[r] += v != 0 && (!((v >> 7) & 255) || c < 1 || c > 15); }
        };
        if (H.C12 == C) {                                              // matrices with raw columns are not shifted
            uint32_t miss[16] = {0}; int b0; for (int qd = 0; qd * 4 < H.C12; qd++) fit(qd, b0, miss);
            int med[16]; std::vector<int> ok;
            for (int r = 0; r < rn; r++) { int h[256] = {0}, n = 0, c = 0; for (int k = 0; k < H.C12 * 16; k++) { const int e = (W[static_cast<size_t>(tr * 16 + r) * K + k] >> 7) & 255; if (e) { h[e]++; n++; } } int e = 0; while (e < 255 && c + h[e] <= n / 2) c += h[e++]; med[r] = n ? e : -1; if (miss[r] <= 200 && n) ok.push_back(e); }
            if (!ok.empty()) { std::sort(ok.begin(), ok.end()); const int ref = ok[ok.size() / 2]; for (int r = 0; r < rn; r++) if (miss[r] > 200 && med[r] > 0) H.shift[tr * 16 + r] = std::max(-100, std::min(100, ref - med[r])); }
        }
        for (int qd = 0; qd < Q; qd++) {
            const bool raw = qd * 4 >= H.C12;
            int bs = 0;
            if (!raw) fit(qd, bs, nullptr);
            bool zero = false;      // padding rows (rn < 16) are never written out, so their codes do not matter
            for (int r = 0; r < rn; r++) for (int k = 0; k < 64; k++) {
                const uint16_t v = W[static_cast<size_t>(tr * 16 + r) * K + qd * 64 + k];
                const int c = qd * 4 + (k >> 4); int lane, reg, hi; cg_tile_pos(r, k & 15, lane, reg, hi);
                if (raw) { row[H.C12 * 96 + (c - H.C12) * 128 + reg * 32 + lane] |= static_cast<uint32_t>(v) << (16 * hi); continue; }
                if (v == 0) { zero = true; continue; }
                const int code = ((v >> 7) & 255) + H.shift[tr * 16 + r] - bs;
                if (!((v >> 7) & 255) || code < 1 || code > 15) { zero = true; ol[tr * 16 + r].push_back((static_cast<uint32_t>(qd * 64 + k) << 16) | v); continue; }
                uint32_t* t = row + c * 96;
                const uint32_t sm = static_cast<uint32_t>(v & 0x807fu) << (16 * hi);
                t[(reg >> 1) * 32 + lane] |= (reg & 1) ? c12_rotl(sm, 8) : sm;
                t[64 + lane] |= static_cast<uint32_t>(code) << (reg * 4 + hi * 16);
            }
            if (!raw) H.base[static_cast<size_t>(tr) * Q + qd] = static_cast<uint8_t>(bs | (zero ? 128 : 0));
        }
    }
    H.ooff.resize(M + 1); H.ooff[0] = 0;
    for (int r = 0; r < M; r++) H.ooff[r + 1] = H.ooff[r] + static_cast<uint32_t>(ol[r].size());
    H.rsc.resize(M); for (int r = 0; r < M; r++) H.rsc[r] = std::ldexp(1.0f, -H.shift[r]);
    H.oent.reserve(H.ooff[M] + 1);
    for (int r = 0; r < M; r++) H.oent.insert(H.oent.end(), ol[r].begin(), ol[r].end());
    if (H.oent.empty()) H.oent.push_back(0);
    return H;
}
// Full restore; used to prove at load time that every weight keeps its original bits.
inline bool c12_verify(const C12Host& H, const uint16_t* W) {
    bool ok = true;
    #pragma omp parallel for schedule(static) reduction(&&:ok)
    for (int r = 0; r < H.M; r++) {
        const uint32_t* row = H.q.data() + static_cast<size_t>(r / 16) * H.stride_w; uint32_t o = H.ooff[r];
        for (int k = 0; k < H.K; k++) {
            int lane, reg, hi; cg_tile_pos(r & 15, k & 15, lane, reg, hi); const int c = k >> 4; uint16_t v;
            if (c >= H.C12) v = static_cast<uint16_t>(row[H.C12 * 96 + (c - H.C12) * 128 + reg * 32 + lane] >> (16 * hi));
            else {
                const uint32_t* t = row + c * 96; const uint32_t w = t[(reg >> 1) * 32 + lane], sm = (((reg & 1) ? c12_rotl(w, 24) : w) >> (16 * hi)) & 0x807fu, cd = (t[64 + lane] >> (reg * 4 + hi * 16)) & 15u;
                const uint8_t bb = H.base[static_cast<size_t>(r / 16) * (H.K / 64) + (k >> 6)];
                v = cd ? static_cast<uint16_t>(sm | (((bb & 127u) + cd - H.shift[r]) << 7)) : 0;
                if (!cd && (sm || !(bb & 128))) ok = false;      // the kernel only looks for zeros where the flag says so
                if (o < H.ooff[r + 1] && (H.oent[o] >> 16) == static_cast<uint32_t>(k)) { if (v) ok = false; v = static_cast<uint16_t>(H.oent[o++]); }
            }
            if (v != W[static_cast<size_t>(r) * H.K + k]) ok = false;
        }
        if (o != H.ooff[r + 1] || H.rsc[r] != std::ldexp(1.0f, -H.shift[r])) ok = false;
    }
    return ok;
}

}  // namespace canon
