#pragma once
// R09: reading the format of r09_c11.hpp. c11_load starts the loads of a quad, c11_codes turns marks and extra stream into the 4-bit codes of the 12-bit format;
// everything after that is the code of the 12-bit kernels.
namespace nc422 {
struct C11Extra { uint32_t z[2], x[4], h; int nw; };                       // marks, extra words (word k in register k / 32 of lane k % 32), header, number of extra words
// hd, hd1: headers of this quad and the next, already here. Raw quads: kind 2 as before.
__device__ __forceinline__ void c11_load(const C12Mat& m, const uint32_t* row, const uint32_t* xrow, uint32_t hd, uint32_t hd1, int qd, int lane, CgQuad& o, C11Extra& e) {
    const int n12 = m.C12 >> 2; e.nw = 0; e.h = hd;
    if (qd < n12) {
        const uint32_t* p = row + qd * 320 + lane;
        #pragma unroll
        for (int i = 0; i < 4; i++) { o.w[i][0] = __ldg(p + i * 64); o.w[i][1] = __ldg(p + i * 64 + 32); }
        e.z[0] = __ldg(p + 256); e.z[1] = __ldg(p + 288);
        o.kind = (hd >> 7) & 1; o.base = (hd & 127u) * 0x00800080u;
        const int a = hd >> 18; e.nw = (hd1 >> 18) - a; const uint32_t* x = xrow + a + lane;
        if (lane < e.nw) e.x[0] = __ldg(x);
        if (e.nw > 32) { if (lane + 32 < e.nw) e.x[1] = __ldg(x + 32); if (e.nw > 64) { if (lane + 64 < e.nw) e.x[2] = __ldg(x + 64); if (lane + 96 < e.nw) e.x[3] = __ldg(x + 96); } }
    } else {
        o.kind = 2; o.base = 0u; const uint32_t* p = row + n12 * 320 + (qd - n12) * 512 + lane;
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) o.w[i][j] = __ldg(p + i * 128 + j * 32);
    }
}
__device__ __forceinline__ uint32_t c11_word(const C11Extra& e, uint32_t k) {      // word k of the extra stream; k differs from lane to lane
    uint32_t r = __shfl_sync(0xffffffffu, e.x[0], k & 31);
    if (e.nw > 32) { const uint32_t s = __shfl_sync(0xffffffffu, e.x[1], k & 31); if (k & 32) r = s;
        if (e.nw > 64) { const uint32_t u = __shfl_sync(0xffffffffu, e.x[2], k & 31), v = __shfl_sync(0xffffffffu, e.x[3], k & 31); if (k & 64) r = (k & 32) ? v : u; } }
    return r;
}
__device__ __forceinline__ uint32_t c11_sel(uint32_t m, uint32_t a, uint32_t b) { return (a & m) | (b & ~m); }
__device__ __forceinline__ void c11_codes(CgQuad& o, const C11Extra& e, int lane) {
    const uint32_t np = (e.h >> 12) & 63u;
    if (np == 63u) { o.w[0][2] = e.x[0]; o.w[1][2] = e.x[1]; o.w[2][2] = e.x[2]; o.w[3][2] = e.x[3]; return; }
    const uint32_t E = e.z[0] & e.z[1]; const int cnt = __popc(E); const uint32_t lt = (1u << lane) - 1u; int s = 0;      // s: values of the lanes before this one
    #pragma unroll
    for (int b = 0; b < 6; b++) s += __popc(__ballot_sync(0xffffffffu, (cnt & (1 << b)) != 0) & lt) << b;
    const uint32_t pw = (np + 1) >> 1, L = ((e.nw - pw) * 32u * 43691u) >> 17;             // x / 3 for x < 2^16
    // Where the bits of a byte go (Hacker's Delight, expand): mv[i], destinations of the bits that move up by 1 << i, for all four bytes side by side; sh: how far whole bytes move
    uint32_t mv[3], m = E, mk = (~E << 1) & 0xfefefefeu;
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        uint32_t mp = mk ^ ((mk << 1) & 0xfefefefeu); mp ^= (mp << 2) & 0xfcfcfcfcu; mp ^= (mp << 4) & 0xf0f0f0f0u;
        mv[i] = mp & m; if (i < 2) { m = (m ^ mv[i]) | (mv[i] >> (1 << i)); mk &= ~mp; }
    }
    const int sh1 = __popc(~E & 0xffu), sh2 = __popc(~E & 0xffffu), sh3 = __popc(~E & 0xffffffu);
    uint32_t V[3];
    #pragma unroll
    for (int j = 0; j < 3; j++) {
        const uint32_t pos = pw * 32u + j * L + s, c = __funnelshift_r(c11_word(e, pos >> 5), c11_word(e, (pos >> 5) + 1), pos & 31);
        uint32_t x = c11_sel(0xffu, c, c << sh1); x = c11_sel(0xffffu, x, c << sh2); x = c11_sel(0xffffffu, x, sh3 > 31 ? 0u : c << sh3);
        x = c11_sel(mv[2], x << 4, x); x = c11_sel(mv[1], x << 2, x); x = c11_sel(mv[0], x << 1, x); V[j] = x & E;
    }
    // u in bit planes, then + c0 - 8 (mod 16)
    const uint32_t U3 = ~(V[0] | V[1] | V[2]), U2 = V[2], U1 = V[1] | (e.z[1] & U3), U0 = V[0] | (e.z[0] & U3), k = (e.h >> 8) ^ 8u;
    const uint32_t K0 = 0u - (k & 1u), K1 = 0u - ((k >> 1) & 1u), K2 = 0u - ((k >> 2) & 1u), K3 = 0u - ((k >> 3) & 1u);
    const uint32_t c1 = U0 & K0, c2 = (U1 & K1) | (c1 & (U1 | K1)), c3 = (U2 & K2) | (c2 & (U2 | K2));
    const uint32_t S0 = U0 ^ K0, S1 = U1 ^ K1 ^ c1, S2 = U2 ^ K2 ^ c2, S3 = U3 ^ K3 ^ c3;
    // planes -> nibbles
    const uint32_t A0 = c11_sel(0x55555555u, S0, S1 << 1), A1 = c11_sel(0x55555555u, S0 >> 1, S1), B0 = c11_sel(0x55555555u, S2, S3 << 1), B1 = c11_sel(0x55555555u, S2 >> 1, S3);
    o.w[0][2] = c11_sel(0x33333333u, A0, B0 << 2); o.w[2][2] = c11_sel(0x33333333u, A0 >> 2, B0); o.w[1][2] = c11_sel(0x33333333u, A1, B1 << 2); o.w[3][2] = c11_sel(0x33333333u, A1 >> 2, B1);
    for (uint32_t j = 0; j < np; j++) {                                    // a few per quad
        const uint32_t t = __shfl_sync(0xffffffffu, e.x[0], j >> 1) >> (16 * (j & 1)), a = (t >> 5) & 3u, y = (t & 31u) == static_cast<uint32_t>(lane) ? ((t >> 10) & 15u) << (4 * ((t >> 7) & 7u)) : 0u;
        o.w[0][2] ^= a == 0 ? y : 0u; o.w[1][2] ^= a == 1 ? y : 0u; o.w[2][2] ^= a == 2 ? y : 0u; o.w[3][2] ^= a == 3 ? y : 0u;
    }
}
}  // namespace nc422
