#pragma once
// R09: the 12-bit matrices with a variable-length exponent part, about 11 bits per weight. Lossless; the kernels rebuild the 4-bit exponent codes of c12_format.hpp
// exactly and then do the same arithmetic, so no result can change.
//
// Quad = 16 rows x 64 columns (1024 weights), lane layout as before; a lane owns 32 weights: weight (tile i, nibble n of the code word) is bit 4n + i of the lane's bit planes.
// Fixed part, 320 words: for tile i the two sign+mantissa words at i*64 and i*64+32, then the planes P0 (256+lane) and P1 (288+lane) of a 2-bit mark.
//   mark 0..2: code = c0 + mark.  mark 3: a 3-bit value v follows in the extra stream: code = c0 - 8 + v for v > 0, c0 + 3 for v = 0.
//   In 4 bits: u = 8 + mark, or v if v > 0; code = u + c0 - 8 (mod 16).
// Extra stream of a quad, X words: first the patches (16 bits each: lane, tile, nibble, code xor) for codes none of the above can say, then three bit planes of the values v, each
//   floor(32 X' / 3) bits long (X': words after the patches), all lanes one after the other, a lane's values in the order of their bits in the planes.
// Header, one word per quad and one more at the end of a tile row: bits 0-6 exponent base, 7 the quad contains code 0, 8-11 c0, 12-17 number of patches, 18-31 first word of the
//   extra stream, counted from the start of the tile row's part (xo). 63 patches: the quad is irregular, its extra stream is the 128 code words of the 12-bit format, marks unused.
#include "c12_format.hpp"

namespace canon {
struct C11Host { std::vector<uint32_t> q, h, x, xo; int stride_w = 0; bool ok = false; uint64_t bytes() const { return (q.size() + h.size() + x.size() + xo.size()) * 4; } };
static constexpr int C11_Q = 320;
inline int c11_row(int lane, int nib) { return (lane >> 2) + 8 * (nib & 1); }      // row within the tile of a code

inline C11Host c11_from_c12(const C12Host& H) {
    C11Host O; const int R = (H.M + 15) / 16, C = H.K / 16, NQ = H.K / 64, n12 = H.C12 / 4; if (H.C12 % 4) return O;
    O.stride_w = n12 * C11_Q + (C - H.C12) * 128; O.q.assign(static_cast<size_t>(R) * O.stride_w, 0u); O.h.assign(static_cast<size_t>(R) * (NQ + 1), 0u); O.xo.assign(R, 0u);
    std::vector<std::vector<uint32_t>> xr(R); bool ok = true;
    #pragma omp parallel for schedule(static) reduction(&&:ok)
    for (int tr = 0; tr < R; tr++) {
        const uint32_t* row = H.q.data() + static_cast<size_t>(tr) * H.stride_w; uint32_t* out = O.q.data() + static_cast<size_t>(tr) * O.stride_w; std::vector<uint32_t>& x = xr[tr];
        for (int qd = 0; qd <= NQ; qd++) {
            uint32_t& hd = O.h[static_cast<size_t>(tr) * (NQ + 1) + qd]; if (x.size() > 16383) { ok = false; break; } hd = static_cast<uint32_t>(x.size()) << 18; if (qd >= n12) continue;
            const uint32_t* p = row + qd * 384; uint32_t* o = out + qd * C11_Q; int hist[16] = {0};
            for (int i = 0; i < 4; i++) for (int l = 0; l < 32; l++) { o[i * 64 + l] = p[i * 96 + l]; o[i * 64 + 32 + l] = p[i * 96 + 32 + l]; for (int n = 0; n < 8; n++) if (tr * 16 + c11_row(l, n) < H.M) hist[(p[i * 96 + 64 + l] >> (4 * n)) & 15]++; }
            int c0 = 1; long best = 1l << 40;
            for (int c = 0; c <= 13; c++) { long cost = 0, rare = 0; for (int v = 0; v < 16; v++) { const int d = v - c; if (d >= 0 && d < 3) continue; cost += 3l * hist[v]; if (d < -7 || d > 3) { cost += 16l * hist[v]; rare += hist[v]; } } if (rare > 62) cost += 1l << 30; if (cost < best) { best = cost; c0 = c; } }
            hd |= H.base[static_cast<size_t>(tr) * NQ + qd];
            if (best > 128 * 32) { hd |= 63u << 12; for (int i = 0; i < 4; i++) for (int l = 0; l < 32; l++) x.push_back(p[i * 96 + 64 + l]); continue; }
            std::vector<uint32_t> patch; std::vector<uint8_t> v3;
            for (int l = 0; l < 32; l++) for (int b = 0; b < 32; b++) {
                const int i = b & 3, n = b >> 2, code = (p[i * 96 + 64 + l] >> (4 * n)) & 15, d = code - c0; uint32_t mark = 3;
                if (tr * 16 + c11_row(l, n) >= H.M) mark = 0;              // rows that only fill up the last tile row are never written out
                else if (d >= 0 && d < 3) mark = d;
                else { int v = 0; if (d >= -7 && d < 0) v = d + 8; else if (d != 3) patch.push_back(static_cast<uint32_t>(l | i << 5 | n << 7 | ((code ^ ((c0 + 3) & 15)) << 10))); v3.push_back(static_cast<uint8_t>(v)); }
                o[256 + l] |= (mark & 1) << b; o[288 + l] |= (mark >> 1) << b;
            }
            hd |= static_cast<uint32_t>(c0) << 8 | static_cast<uint32_t>(patch.size()) << 12;
            for (size_t k = 0; k < patch.size(); k += 2) x.push_back(patch[k] | (k + 1 < patch.size() ? patch[k + 1] << 16 : 0u));
            const size_t X = (v3.size() * 3 + 31) / 32, L = 32 * X / 3, b0 = x.size() * 32; x.resize(x.size() + X, 0u);
            for (size_t k = 0; k < v3.size(); k++) for (int j = 0; j < 3; j++) { const size_t b = b0 + j * L + k; x[b >> 5] |= static_cast<uint32_t>((v3[k] >> j) & 1) << (b & 31); }
        }
        const size_t raw = static_cast<size_t>(C - H.C12) * 128; if (raw) std::memcpy(out + static_cast<size_t>(n12) * C11_Q, row + static_cast<size_t>(H.C12) * 96, raw * 4);
    }
    size_t n = 0; for (int tr = 0; tr < R; tr++) { O.xo[tr] = static_cast<uint32_t>(n); n += (xr[tr].size() + 7) & ~size_t(7); }
    O.x.assign(n + 128, 0u); for (int tr = 0; tr < R; tr++) std::copy(xr[tr].begin(), xr[tr].end(), O.x.begin() + O.xo[tr]);
    O.ok = ok && n < (size_t(1) << 32); return O;
}
// Rebuilds the 12-bit tiles; the caller compares them with the originals (which c12_verify has compared with the weights).
inline bool c11_verify(const C11Host& O, const C12Host& H) {
    const int R = (H.M + 15) / 16, C = H.K / 16, NQ = H.K / 64, n12 = H.C12 / 4; bool ok = true;
    #pragma omp parallel for schedule(static) reduction(&&:ok)
    for (int tr = 0; tr < R; tr++) {
        const uint32_t *row = H.q.data() + static_cast<size_t>(tr) * H.stride_w, *in = O.q.data() + static_cast<size_t>(tr) * O.stride_w, *h = O.h.data() + static_cast<size_t>(tr) * (NQ + 1);
        for (int qd = 0; qd < n12; qd++) {
            const uint32_t *p = row + qd * 384, *o = in + qd * C11_Q, *x = O.x.data() + O.xo[tr] + (h[qd] >> 18); const int c0 = (h[qd] >> 8) & 15, np = (h[qd] >> 12) & 63, nw = (h[qd + 1] >> 18) - (h[qd] >> 18); uint32_t c[4][32] = {};
            if ((h[qd] & 255u) != H.base[static_cast<size_t>(tr) * NQ + qd]) ok = false;
            if (np == 63) { if (nw != 128) ok = false; else std::memcpy(c, x, 512); }
            else {
                const int X = nw - (np + 1) / 2, L = 32 * X / 3; int k = 0; if (X < 0) { ok = false; continue; }
                for (int l = 0; l < 32; l++) for (int b = 0; b < 32; b++) {
                    uint32_t u = 8 + (((o[256 + l] >> b) & 1) | ((o[288 + l] >> b) & 1) << 1);
                    if (u == 11) { uint32_t v = 0; for (int j = 0; j < 3; j++) { const int at = (np + 1) / 2 * 32 + j * L + k; v |= ((x[at >> 5] >> (at & 31)) & 1) << j; } k++; if (v) u = v; }
                    c[b & 3][l] |= ((u + c0 + 8) & 15) << (4 * (b >> 2));
                }
                if (k > L) ok = false;
                for (int j = 0; j < np; j++) { const uint32_t e = (x[j >> 1] >> (16 * (j & 1))) & 0xffffu; c[(e >> 5) & 3][e & 31] ^= (e >> 10) << (4 * ((e >> 7) & 7)); }
            }
            for (int i = 0; i < 4; i++) for (int l = 0; l < 32; l++) { ok = ok && o[i * 64 + l] == p[i * 96 + l] && o[i * 64 + 32 + l] == p[i * 96 + 32 + l];
                for (int n = 0; n < 8; n++) if (tr * 16 + c11_row(l, n) < H.M && (((c[i][l] ^ p[i * 96 + 64 + l]) >> (4 * n)) & 15)) ok = false; }
        }
        if (C > H.C12 && std::memcmp(in + static_cast<size_t>(n12) * C11_Q, row + static_cast<size_t>(H.C12) * 96, static_cast<size_t>(C - H.C12) * 512)) ok = false;
    }
    return ok;
}
}  // namespace canon
