#pragma once
// R08: batch-invariant MoE. A token's contribution from an expert depends only on that token's latent and the expert's weights:
//  - every (expert, tokens) job uses the same tensor-core accumulation (ascending columns, one running sum);
//    BN (8..128 tokens per job) only changes how many columns are computed side by side.
//  - neurons whose W2 column is entirely +-0 are treated as 0 for every job size, so FP8 block scales never depend on the path.
//  - per-token sums over experts are 64-bit fixed-point integers: grouping and order of experts cannot change them.
// Activation sparsity (only W2 columns that some token of the job needs are read) skips products that are exactly zero.
#include "canon.hpp"
#include "native_format.hpp"
#include "native_kernels.cuh"

namespace nc422 {
using namespace canon;
static constexpr float CAN_FIX = 68719476736.0f;          // 2^36: range +-1.3e8, step 1.5e-11

__device__ __forceinline__ uint8_t can_fp8(float x) { return static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(x, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3)); }

// clamped ReLU^2 of an FP32 sum. rule bit 1: tanh as the official kernel computes it (FlashInfer 0.7.6.post1, moe_swap_ab_kernel.py: 2 sigmoid(2x) - 1 with fast exp and approximate
// reciprocal); these are the instructions CuTe 4.8.0 generates for it, one by one (study/cutedsl). Without the bit: tanhf, as up to a36c.
__device__ __forceinline__ float can_act(float a, int rule) {
    if (rule & 2) {
        float v;
        asm("{ .reg .f32 u; mul.rn.f32 u, %1, 0f3D800000; mul.rn.f32 u, u, 0fC0000000; mul.rn.f32 u, u, 0f3FB8AA3B; ex2.approx.ftz.f32 u, u; add.rn.f32 u, u, 0f3F800000; rcp.approx.ftz.f32 u, u; "
            "fma.rn.f32 u, u, 0f40000000, 0fBF800000; mul.rn.f32 u, u, 0f41800000; max.f32 u, u, 0f00000000; mul.rn.f32 %0, u, u; }" : "=f"(v) : "f"(a));
        return v;
    }
    const float c = fmaxf(0.0f, 16.0f * tanhf(a * (1.0f / 16.0f))); return c * c;
}
// exponent byte of the scale of 32 values with the largest value m: m / 448 rounded up to a power of two
__device__ __forceinline__ uint32_t can_exp(float m) { return m > 0.0f ? ((__float_as_uint(m * (1.0f / 448.0f)) + 0x7fffffu) >> 23) & 0xffu : 0u; }
static constexpr uint32_t CAN_REDO = 0x80u;               // added to a scale in hs (scales end at 127): the uncomputed rows of this group might raise it: can_fix_kernel computes all 32 (r10_rule.cuh)

// four 2-bit steps -> four bytes; scales are stored as a base plus steps (native_format.hpp)
__device__ __forceinline__ uint32_t can_steps(uint32_t c) { c = (c | (c << 12)) & 0x000F000Fu; return (c | (c << 6)) & 0x03030303u; }
// position of the n-th (0-based) set bit
__device__ __forceinline__ int can_nth(uint32_t m, int n) {
    int p = 0;
    #pragma unroll
    for (int w = 16; w > 0; w >>= 1) { const int c = __popc(m & ((1u << w) - 1u)); if (n >= c) { n -= c; p += w; m >>= w; } }
    return p;
}
__device__ __forceinline__ float cp2_max32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
// grid (tiles, n): W1 of one tile (whole groups of 32 neurons, at most 128 used ones, packed densely: a row's result does not depend on its place),
// clamped ReLU^2, then FP8 with one power-of-two scale per group; neurons whose W2 column is all zero count as 0.
// he [n][BN][7168], hs [n][BN][224]; um [n][224]: neurons that are non-zero for any token of the job. The FP32 activations never leave shared memory.
template <int NT>
__global__ __launch_bounds__(256, NT == 4 ? 3 : 2) void can_w1_kernel(const CanJob* __restrict__ jobs, int n_jobs, const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf,
                                                                                 uint8_t* __restrict__ he, uint8_t* __restrict__ hs, uint32_t* __restrict__ um, const uint8_t* __restrict__ x_eb, int rule) {
    constexpr int BN = NT * 8, KS = 4, TR = BN >= 128 ? 32 : BN == 64 ? 16 : 8, LD = CAN_TROWS + 4; constexpr bool STAGE = NT > 2;
    const int jb = blockIdx.y;
    if (jb >= n_jobs) return;
    const CanJob& J = jobs[jb];
    if (static_cast<int>(blockIdx.x) >= J.n_tiles) return;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, K = J.K, r16 = wid * 16, g0 = J.tile[blockIdx.x], ng = J.tile[blockIdx.x + 1] - g0;
    __shared__ uint2 s_mr[CAN_TGRP];                            // mask of the computed rows, first row in the tile
    __shared__ uint32_t s_used[CAN_TGRP], s_us[CAN_TGRP];       // s_us: neurons with output weights
    __shared__ __align__(16) uint32_t s_buf[STAGE ? 2 * KS * BN * 8 : TR * LD];      // inputs while multiplying, activations afterwards
    __shared__ uint8_t s_SFB[STAGE ? 2 : 1][STAGE ? KS : 1][BN];
    static_assert(TR * LD <= (STAGE ? 2 * KS * BN * 8 : TR * LD), "buffer");
    auto s_B = [&](int b, int ks, int tk, int w) -> uint32_t& { return s_buf[((b * KS + ks) * 2 + (w >> 2)) * BN * 4 + tk * 4 + (w & 3)]; };      // 8 tokens x 4 words: 32 different banks
    float* s_v = reinterpret_cast<float*>(s_buf);
    if (threadIdx.x < CAN_TGRP) { s_mr[threadIdx.x] = static_cast<int>(threadIdx.x) < ng ? __ldg(reinterpret_cast<const uint2*>(J.meta1) + g0 + threadIdx.x) : make_uint2(0u, 0x7fffffffu); s_us[threadIdx.x] = static_cast<int>(threadIdx.x) < ng ? __ldg(J.meta + 2 * (g0 + threadIdx.x)) : 0u; s_used[threadIdx.x] = 0u; }
    __syncthreads();
    const uint32_t base = s_mr[0].y; const int na = static_cast<int>(s_mr[ng - 1].y - base) + __popc(s_mr[ng - 1].x);
    auto find = [&](int r) {
        if (r >= na) return -1;
        int lo = 0;
        #pragma unroll
        for (int w = 8; w > 0; w >>= 1) if (lo + w < ng && static_cast<int>(s_mr[lo + w].y - base) <= r) lo += w;
        return (g0 + lo) * 32 + can_nth(s_mr[lo].x, r - static_cast<int>(s_mr[lo].y - base));
    };
    const int n0 = find(r16 + g), n1 = find(r16 + g + 8); const bool l0 = n0 >= 0, l1 = n1 >= 0, any = r16 < na;
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    const int p0 = J.save ? static_cast<int>(base) + r16 + g : n0, p1 = J.save ? static_cast<int>(base) + r16 + g + 8 : n1;      // place of the row in memory
    const uint8_t *w0 = J.w1 + static_cast<size_t>(l0 ? p0 : 0) * 768, *w1 = J.w1 + static_cast<size_t>(l1 ? p1 : 0) * 768;
    const int nr = t == 0 ? (l0 ? p0 : -1) : t == 1 ? (l1 ? p1 : -1) : -1;               // lanes 0 and 1 of a group carry the scales of its two rows
    uint32_t sc[3] = {0u, 0u, 0u}, sb = 0u; const uint8_t* sx = nullptr;
    if (nr >= 0) {
        sb = __ldg(J.s1 + nr); const uint32_t* q = reinterpret_cast<const uint32_t*>(J.s1 + J.nb + static_cast<size_t>(nr) * 12);
        sc[0] = __ldg(q); sc[1] = __ldg(q + 1); sc[2] = __ldg(q + 2);
        if (sb == 0x80u) sx = J.s1 + J.p1 + static_cast<size_t>(sc[0]) * 48;
        sb *= 0x01010101u;
    }
    struct WS { uint4 v0, v1; uint32_t sf4; }; struct XD { uint32_t b[KS][NT][2], sf[NT]; };
    auto loadw = [&](int b0, WS& o) {
        // R09: the step after this one is requested now; with one step under way the memory was not kept busy (210 -> 230 GB/s, moe_bench.cu)
        if (b0 + KS < 48) { if (l0) asm volatile("prefetch.global.L1 [%0];" :: "l"(w0 + (b0 + KS + t) * 16)); if (l1) asm volatile("prefetch.global.L1 [%0];" :: "l"(w1 + (b0 + KS + t) * 16)); }
        const uint4 z = make_uint4(0, 0, 0, 0);
        o.v0 = l0 ? __ldg(reinterpret_cast<const uint4*>(w0 + (b0 + t) * 16)) : z; o.v1 = l1 ? __ldg(reinterpret_cast<const uint4*>(w1 + (b0 + t) * 16)) : z;
        o.sf4 = sx ? __ldg(reinterpret_cast<const uint32_t*>(sx + b0)) : sb + can_steps(((b0 < 16 ? sc[0] : b0 < 32 ? sc[1] : sc[2]) >> ((b0 & 15) * 2)) & 0xffu);
    };
    auto loadx = [&](int b0, XD& o) {
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            const int c = n * 8 + g; const bool in = c < K; const size_t id = in ? J.ids[c] : 0;
            const uint32_t* p = reinterpret_cast<const uint32_t*>(x_q + id * MOE_LATENT + b0 * 32) + t;
            #pragma unroll
            for (int ks = 0; ks < KS; ks++) { o.b[ks][n][0] = in ? __ldg(p + ks * 8) : 0u; o.b[ks][n][1] = in ? __ldg(p + ks * 8 + 4) : 0u; }
            o.sf[n] = in && t == 0 ? __ldg(reinterpret_cast<const uint32_t*>(x_sf + id * 48 + b0)) : 0u;
        }
    };
    constexpr int NP = STAGE ? KS * BN * 2 / 256 : 1;
    struct XS { int4 v[NP]; uint8_t s[NP]; };
    auto fetch = [&](int b0, XS& o) {
        #pragma unroll
        for (int i = 0; i < NP; i++) {
            const int idx = threadIdx.x + i * 256, sub = idx & 1, tk = (idx >> 1) % BN, ks = (idx >> 1) / BN; const bool in = tk < K; const size_t id = in ? J.ids[tk] : 0;
            o.v[i] = in ? __ldg(reinterpret_cast<const int4*>(x_q + id * MOE_LATENT + (b0 + ks) * 32 + sub * 16)) : make_int4(0, 0, 0, 0);
            o.s[i] = in && sub == 0 ? __ldg(x_sf + id * 48 + b0 + ks) : 0u;
        }
    };
    auto stage = [&](int b, const XS& o) {
        #pragma unroll
        for (int i = 0; i < NP; i++) {
            const int idx = threadIdx.x + i * 256, sub = idx & 1, tk = (idx >> 1) % BN, ks = (idx >> 1) / BN;
            if (sub == 0) s_SFB[b][ks][tk] = o.s[i];
            *reinterpret_cast<int4*>(&s_B(b, ks, tk, sub * 4)) = o.v[i];
        }
    };
    WS cur, nxt; XD xc, xn; XS xs;
    if (any) { loadw(0, cur); if (!STAGE) loadx(0, xc); }
    if (STAGE) { fetch(0, xs); stage(0, xs); __syncthreads(); }
    for (int b0 = 0; b0 < 48; b0 += KS) {
        const int bf = STAGE ? (b0 / KS) & 1 : 0; const bool more = b0 + KS < 48;
        if (any && more) { loadw(b0 + KS, nxt); if (!STAGE) loadx(b0 + KS, xn); }
        if (STAGE && more) fetch(b0 + KS, xs);
        if (any) {
            #pragma unroll
            for (int ks = 0; ks < KS; ks++) {
                const int sl = g * 4 + ks, sh = (t & 1) * 16;
                const uint32_t x0 = __shfl_sync(0xffffffffu, cur.v0.x, sl), y0 = __shfl_sync(0xffffffffu, cur.v0.y, sl), z0 = __shfl_sync(0xffffffffu, cur.v0.z, sl), q0 = __shfl_sync(0xffffffffu, cur.v0.w, sl);
                const uint32_t x1 = __shfl_sync(0xffffffffu, cur.v1.x, sl), y1 = __shfl_sync(0xffffffffu, cur.v1.y, sl), z1 = __shfl_sync(0xffffffffu, cur.v1.z, sl), q1 = __shfl_sync(0xffffffffu, cur.v1.w, sl);
                const uint32_t a0 = nat_unpack4(((t < 2 ? x0 : y0) >> sh) & 0xffffu), a1 = nat_unpack4(((t < 2 ? x1 : y1) >> sh) & 0xffffu);
                const uint32_t a2 = nat_unpack4(((t < 2 ? z0 : q0) >> sh) & 0xffffu), a3 = nat_unpack4(((t < 2 ? z1 : q1) >> sh) & 0xffffu), sfa = (cur.sf4 >> (ks * 8)) & 0xffu;
                #pragma unroll
                for (int n = 0; n < NT; n++) {
                    const int c = n * 8 + g;
                    uint32_t b0r, b1r, sfb;
                    if (STAGE) { b0r = s_B(bf, ks, c, t); b1r = s_B(bf, ks, c, 4 + t); sfb = t == 0 ? static_cast<uint32_t>(s_SFB[bf][STAGE ? ks : 0][c]) : 0u; }
                    else { b0r = xc.b[ks][n][0]; b1r = xc.b[ks][n][1]; sfb = t == 0 ? (xc.sf[n] >> (ks * 8)) & 0xffu : 0u; }
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                                 : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0r), "r"(b1r), "r"(sfa), "r"(sfb));
                }
            }
            cur = nxt; if (!STAGE) xc = xn;
        }
        if (STAGE) { if (more) stage(bf ^ 1, xs); __syncthreads(); }
    }
    // activations and scales, TR tokens at a time
    for (int c0 = 0; c0 < K; c0 += TR) {
        #pragma unroll
        for (int n = 0; n < TR / 8; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const int c = n * 8 + t * 2 + (i & 1), r = r16 + g + (i < 2 ? 0 : 8);
                float a = 0.0f;                                 // acc[c0 / 8 + n][i]
                #pragma unroll
                for (int m = 0; m < NT / (TR / 8); m++) if (c0 == m * TR) a = acc[m * (TR / 8) + n][i];
                s_v[c * LD + r] = can_act(a, rule);
            }
        __syncthreads();
        for (int i = wid; i < TR * ng; i += 8) {
            const int c = c0 + i / ng, q = i - i / ng * ng;
            if (c >= K) break;
            const uint2 mr = s_mr[q]; const uint32_t us = s_us[q]; const bool on = (mr.x >> lane) & 1u;
            const float va = on ? s_v[(c - c0) * LD + static_cast<int>(mr.y - base) + __popc(mr.x & ((1u << lane) - 1u))] : 0.0f, v = (us >> lane) & 1u ? va : 0.0f;
            float m = cp2_max32(v); bool redo = false;
            if ((rule & 1) && us != 0xffffffffu && m > 0.0f) {      // no used value above zero: every product is zero, the scale does not matter
                if (mr.x != us) m = cp2_max32(va);
                redo = mr.x != 0xffffffffu && can_exp(m) < __ldg(x_eb + J.ids[c]);
            }
            const uint32_t e = can_exp(m);
            const float inv = e ? __uint_as_float((254u - e) << 23) : 0.0f;
            const uint8_t b = can_fp8(v * inv);
            he[(static_cast<size_t>(jb) * BN + c) * MOE_HIDDEN + (g0 + q) * 32 + lane] = b;
            const uint32_t u = __ballot_sync(0xffffffffu, b != 0);
            if (lane == 0) { hs[(static_cast<size_t>(jb) * BN + c) * 224 + g0 + q] = static_cast<uint8_t>(redo ? CAN_REDO | e : e); if (u) atomicOr(&s_used[q], u); }
        }
        __syncthreads();
    }
    if (static_cast<int>(threadIdx.x) < ng) um[jb * 224 + g0 + threadIdx.x] = s_used[threadIdx.x];
}

// 16 rows x 8 tokens per warp and fragment, turned in shared memory (buf: 144 floats of this warp) so that every lane writes four neighbouring rows at once
template <int NT>
__device__ __forceinline__ void can_w2_store(float* __restrict__ out, int K, const float (&acc)[NT][4], float* buf) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int n = 0; n < NT; n++) {
        if (n * 8 >= K) break;
        #pragma unroll
        for (int q = 0; q < 2; q++) { float* b = buf + (t * 2 + q) * 16 + g; b[0] = acc[n][q]; b[8] = acc[n][2 + q]; }
        __syncwarp();
        if (n * 8 + g < K) *reinterpret_cast<float4*>(out + static_cast<size_t>(n * 8 + g) * MOE_LATENT + t * 4) = *reinterpret_cast<const float4*>(buf + g * 16 + t * 4);
        __syncwarp();
    }
}
__device__ __forceinline__ void can_async16(const void* sh, const void* gl, bool on) {      // 16 bytes to shared memory, zeros when off
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(sh))), "l"(gl), "r"(on ? 16 : 0));
}
__device__ __forceinline__ uint32_t can_sel(uint32_t a, uint32_t b, uint32_t m) { return (a & m) | (b & ~m); }
// W2. Block = WARPS*16 rows x NT*8 tokens, all 7168 columns in ascending order. Eight groups of 32 columns are staged at a time, double buffered:
// inactive columns are filled with zeros without reading them. Every column sits at a fixed place, so putting a tensor-core fragment together takes
// a few merges and one shift (native_format.hpp keeps the columns rotated for this).
template <int NT, int WARPS, int SPAN>
__global__ __launch_bounds__(WARPS * 32, 1) void can_w2_kernel(const CanJob* __restrict__ jobs, int n_jobs, const uint8_t* __restrict__ he, const uint8_t* __restrict__ hs, const uint32_t* __restrict__ um, float* __restrict__ part) {
    constexpr int BN = NT * 8, TH = WARPS * 32, PC = WARPS / 2, WP = SPAN * 32 * PC, XP = SPAN * BN * 2, ROUNDS = 224 / SPAN, QR = 56 / SPAN;      // QR: rounds per column quarter (scales are stored per quarter)
    const int jb = blockIdx.y;
    if (jb >= n_jobs) return;
    const CanJob& J = jobs[jb];
    const int tid = threadIdx.x, K = J.K, sec = blockIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, rb = (sec * WARPS + wid) * 16;
    const uint8_t *xq = he + static_cast<size_t>(jb) * BN * MOE_HIDDEN, *xs = hs + static_cast<size_t>(jb) * BN * 224;
    __shared__ __align__(16) uint4 s_W[2][SPAN][32 * PC], s_B[2][SPAN][2][BN];
    __shared__ uint32_t s_u[224]; __shared__ uint2 s_mr[224];
    uint4 sc = make_uint4(0u, 0u, 0u, 0u), scn = sc; const uint8_t* sx = nullptr; uint32_t sb = 0u;
    for (int i = tid; i < 224; i += TH) { s_u[i] = __ldg(um + jb * 224 + i); s_mr[i] = __ldg(reinterpret_cast<const uint2*>(J.meta) + i); }
    const uint4* sp = reinterpret_cast<const uint4*>(J.s2 + static_cast<size_t>(rb + g + (t == 1 ? 8 : 0)) * 64);        // lanes 0 and 1 of a group carry the scales of its two rows
    if (t < 2) scn = __ldg(sp);
    __syncthreads();
    // place of (column c, 16-byte piece p) inside a group: the four columns a warp reads together lie in different banks
    auto place = [](int c, int p) { return ((c >> 2) & 3) + 4 * (p & 1) + 8 * ((p >> 1) + (PC / 2) * ((c & 3) + 4 * (c >> 4))); };
    auto fetch = [&](int r, int buf, uint2 o[NT]) {
        #pragma unroll
        for (int i = 0; i < (WP + TH - 1) / TH; i++) {
            const int x = tid + i * TH; if (WP % TH && x >= WP) break;
            const int p = x % PC, c = (x / PC) & 31, j = x / (PC * 32), bb = r * SPAN + j; const uint32_t bit = 1u << c;
            const bool on = (s_u[bb] & bit) != 0u; const uint2 mr = s_mr[bb];
            can_async16(&s_W[buf][j][place(c, p)], J.w2c + static_cast<size_t>(on ? mr.y + __popc(mr.x & (bit - 1u)) : 0u) * 768 + sec * (WARPS * 8) + p * 16, on);
        }
        #pragma unroll
        for (int i = 0; i < (XP + TH - 1) / TH; i++) {
            const int x = tid + i * TH; if (XP % TH && x >= XP) break;
            const int tk = x % BN, sub = (x / BN) & 1, j = x / (BN * 2), bb = r * SPAN + j; const bool on = tk < K && s_u[bb] != 0u;
            can_async16(&s_B[buf][j][sub][tk], xq + (on ? static_cast<size_t>(tk) * MOE_HIDDEN + bb * 32 + sub * 16 : 0), on);
        }
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            const int c = n * 8 + g; o[n] = make_uint2(0u, 0u);
            if (t == 0 && c < K) { const uint8_t* q = xs + static_cast<size_t>(c) * 224 + r * SPAN; if (SPAN == 8) o[n] = __ldg(reinterpret_cast<const uint2*>(q)); else o[n].x = __ldg(reinterpret_cast<const uint32_t*>(q)); }
        }
    };
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    uint2 sf[NT], sn[NT];
    fetch(0, 0, sf); asm volatile("cp.async.wait_all;"); __syncthreads();
    const uint32_t M0 = __funnelshift_lc(0x3cu, 0x3cu, 4 * g), M2 = __funnelshift_lc(0x3c0000u, 0x3c0000u, 4 * g), M01 = __funnelshift_lc(0x3c3cu, 0x3c3cu, 4 * g);
    const int lp = place(t * 4, wid >> 1);
    for (int r = 0; r < ROUNDS; r++) {
        if (r + 1 < ROUNDS) fetch(r + 1, (r + 1) & 1, sn);
        const int rq = r % QR, cq = rq * SPAN;
        if (rq == 0 && t < 2) { sc = scn; sb = (sc.w >> 16) & 0xffu; sx = sc.w >> 24 ? J.s2 + NAT_P2 + static_cast<size_t>(sc.x) * 56 : nullptr; if (r + QR < ROUNDS) scn = __ldg(sp + r / QR + 1); }
        const uint32_t cw = (cq < 16 ? sc.x : cq < 32 ? sc.y : cq < 48 ? sc.z : sc.w) >> (2 * (cq & 15));
        #pragma unroll
        for (int j = 0; j < SPAN; j++) {
            const uint2* w = reinterpret_cast<const uint2*>(&s_W[r & 1][j][lp]) + (wid & 1);
            uint32_t a[4];
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                uint2 v[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) v[i] = w[2 * (4 * PC) * (i + 4 * h)];
                const uint32_t x = can_sel(can_sel(v[0].x, v[1].x, M0), can_sel(v[2].x, v[3].x, M2), M01), y = can_sel(can_sel(v[0].y, v[1].y, M0), can_sel(v[2].y, v[3].y, M2), M01);
                a[h * 2] = __funnelshift_rc(x, x, 4 * g) & 0x3c3c3c3cu; a[h * 2 + 1] = __funnelshift_rc(y, y, 4 * g) & 0x3c3c3c3cu;
            }
            const uint32_t sfa = sx ? __ldg(sx + cq + j) : sb + ((cw >> (2 * j)) & 3u);
            #pragma unroll
            for (int n = 0; n < NT; n++) {
                const int c = n * 8 + g; const uint32_t b0r = reinterpret_cast<const uint32_t*>(&s_B[r & 1][j][0][c])[t], b1r = reinterpret_cast<const uint32_t*>(&s_B[r & 1][j][1][c])[t], sfb = ((j < 4 ? sf[n].x : sf[n].y) >> (8 * (j & 3))) & 0xffu;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                             "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                             : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
                             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0r), "r"(b1r), "r"(sfa), "r"(sfb));
            }
        }
        #pragma unroll
        for (int n = 0; n < NT; n++) sf[n] = sn[n];
        asm volatile("cp.async.wait_all;"); __syncthreads();
    }
    can_w2_store(part + static_cast<size_t>(J.row) * MOE_LATENT + rb, K, acc, reinterpret_cast<float*>(&s_W[0][0][0]) + wid * 144);
}
// W1 for many tokens (NT*8 per job): same tiles, same products in the same order as can_w1_kernel, arranged for throughput. A block computes two tiles so that they share the inputs
// and enough warps are present to hide latencies; inputs arrive by asynchronous copies in four stages, and warps only wait for each other when a stage is reused.
// grid ((tiles + 1) / 2, n)
template <int NT>
__global__ __launch_bounds__(512, 1) void can_w1x_kernel(const CanJob* __restrict__ jobs, int n_jobs, const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf,
                                                         uint8_t* __restrict__ he, uint8_t* __restrict__ hs, uint32_t* __restrict__ um, const uint8_t* __restrict__ x_eb, int rule) {
    constexpr int BN = NT * 8, KS = 4, ROUNDS = 48 / KS, TR = 64, LD = CAN_TROWS + 4, XW = 4 * KS * BN * 8, VW = 2 * TR * LD, NP = KS * BN * 2 / 512;
    static_assert(NP >= 1 && NP * 512 == KS * BN * 2 && BN % TR == 0, "shape");
    const int jb = blockIdx.y;
    if (jb >= n_jobs) return;
    const CanJob& J = jobs[jb]; const int tl0 = blockIdx.x * 2;
    if (tl0 >= J.n_tiles) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, K = J.K, half = wid >> 3, w8 = wid & 7, r16 = w8 * 16;
    __shared__ uint2 s_mr[2][CAN_TGRP]; __shared__ uint32_t s_used[2][CAN_TGRP], s_us[2][CAN_TGRP]; __shared__ int s_id[BN]; __shared__ volatile int s_prog[16];
    __shared__ __align__(16) uint32_t s_buf[XW > VW ? XW : VW]; __shared__ __align__(16) uint32_t s_sf[BN][12];
    const bool have = tl0 + half < J.n_tiles; const int g0 = have ? J.tile[tl0 + half] : 0, ng = have ? J.tile[tl0 + half + 1] - g0 : 0;
    { const int h = (tid >> 4) & 1, i = tid & 15; if (tid < 32) { const bool on = tl0 + h < J.n_tiles && i < J.tile[tl0 + h + 1] - J.tile[tl0 + h]; s_mr[h][i] = on ? __ldg(reinterpret_cast<const uint2*>(J.meta1) + J.tile[tl0 + h] + i) : make_uint2(0u, 0x7fffffffu); s_us[h][i] = on ? __ldg(J.meta + 2 * (J.tile[tl0 + h] + i)) : 0u; s_used[h][i] = 0u; } }
    if (tid < BN) s_id[tid] = tid < K ? J.ids[tid] : -1;
    if (lane == 0) s_prog[wid] = -1;
    __syncthreads();
    for (int i = tid; i < BN * 3; i += 512) { const int c = i / 3, p = i % 3, id = s_id[c]; can_async16(&s_sf[c][p * 4], x_sf + static_cast<size_t>(id < 0 ? 0 : id) * 48 + p * 16, id >= 0); }
    const uint2* mrs = s_mr[half]; const uint32_t base = mrs[0].y; const int na = have ? static_cast<int>(mrs[ng - 1].y - base) + __popc(mrs[ng - 1].x) : 0;
    auto find = [&](int r) {
        if (r >= na) return -1;
        int lo = 0;
        #pragma unroll
        for (int w = 8; w > 0; w >>= 1) if (lo + w < ng && static_cast<int>(mrs[lo + w].y - base) <= r) lo += w;
        return (g0 + lo) * 32 + can_nth(mrs[lo].x, r - static_cast<int>(mrs[lo].y - base));
    };
    const int n0 = find(r16 + g), n1 = find(r16 + g + 8); const bool l0 = n0 >= 0, l1 = n1 >= 0, any = r16 < na;
    // inputs: every thread copies NP pieces of 16 bytes per stage: [stage][ks][half of 32][token][4 words]
    const uint8_t* xp[NP]; uint32_t xd[NP]; bool xo[NP];
    #pragma unroll
    for (int i = 0; i < NP; i++) {
        const int idx = tid + i * 512, tk = idx % BN, sub = (idx / BN) & 1, ks = idx / (BN * 2), id = s_id[tk];
        xo[i] = id >= 0; xp[i] = x_q + static_cast<size_t>(id < 0 ? 0 : id) * MOE_LATENT + ks * 32 + sub * 16;
        xd[i] = static_cast<uint32_t>(__cvta_generic_to_shared(&s_buf[((ks * 2 + sub) * BN + tk) * 4]));
    }
    auto issue = [&](int r) {
        if (r < ROUNDS) {
            #pragma unroll
            for (int i = 0; i < NP; i++) asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(xd[i] + (r & 3) * (KS * BN * 32)), "l"(xp[i] + r * (KS * 32)), "r"(xo[i] ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    const int p0 = J.save ? static_cast<int>(base) + r16 + g : n0, p1 = J.save ? static_cast<int>(base) + r16 + g + 8 : n1;      // place of the row in memory
    const uint8_t *w0 = J.w1 + static_cast<size_t>(l0 ? p0 : 0) * 768 + t * 16, *w1 = J.w1 + static_cast<size_t>(l1 ? p1 : 0) * 768 + t * 16;
    const int nr = t == 0 ? (l0 ? p0 : -1) : t == 1 ? (l1 ? p1 : -1) : -1;               // lanes 0 and 1 of a group carry the scales of its two rows
    uint32_t sc[3] = {0u, 0u, 0u}, sb = 0u; const uint8_t* sx = nullptr;
    if (nr >= 0) {
        sb = __ldg(J.s1 + nr); const uint32_t* q = reinterpret_cast<const uint32_t*>(J.s1 + J.nb + static_cast<size_t>(nr) * 12);
        sc[0] = __ldg(q); sc[1] = __ldg(q + 1); sc[2] = __ldg(q + 2);
        if (sb == 0x80u) sx = J.s1 + J.p1 + static_cast<size_t>(sc[0]) * 48;
        sb *= 0x01010101u;
    }
    const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
    auto lw = [&](int r, uint4& a, uint4& b) { a = l0 ? __ldg(reinterpret_cast<const uint4*>(w0 + r * 64)) : zz; b = l1 ? __ldg(reinterpret_cast<const uint4*>(w1 + r * 64)) : zz; };
    auto pf = [&](int r) { if (l0) asm volatile("prefetch.global.L1 [%0];" :: "l"(w0 + r * 64)); if (l1) asm volatile("prefetch.global.L1 [%0];" :: "l"(w1 + r * 64)); };
    if (any) { pf(0); pf(2); }
    issue(0); issue(1); asm volatile("cp.async.wait_all;"); __syncthreads();
    for (int r = 0; r < ROUNDS; r++) {
        while (!__all_sync(0xffffffffu, s_prog[lane & 15] >= r - 1)) {}       // everyone has begun stage r - 1: stage r has arrived and the buffer of stage r - 2 is free
        __threadfence_block();
        issue(r + 2);
        if (any && !(r & 1) && r + 4 < ROUNDS) pf(r + 4);
        uint4 v0 = zz, v1 = zz; if (any) lw(r, v0, v1);
        asm volatile("cp.async.wait_group 1;"); __syncwarp(); __threadfence_block();
        if (lane == 0) s_prog[wid] = r;
        if (any) {
            const uint32_t sf4 = sx ? __ldg(reinterpret_cast<const uint32_t*>(sx + r * KS)) : sb + can_steps((sc[r >> 2] >> ((r & 3) * 8)) & 0xffu);
            // lane ks of a group holds 32 weights of step ks; lane t needs two half words of every step
            auto pick = [](const uint4& v, int d) { const uint32_t a = d < 2 ? v.x : v.y, b = d < 2 ? v.z : v.w; return d & 1 ? (a >> 16) | (b & 0xffff0000u) : (a & 0xffffu) | (b << 16); };
            uint32_t xf[NT];
            #pragma unroll
            for (int n = 0; n < NT; n++) xf[n] = s_sf[n * 8 + g][r];
            uint32_t m0[4], m1[4];                               // from lane t ^ d
            m0[0] = pick(v0, t); m1[0] = pick(v1, t);
            #pragma unroll
            for (int d = 1; d < 4; d++) { m0[d] = __shfl_sync(0xffffffffu, pick(v0, t ^ d), lane ^ d); m1[d] = __shfl_sync(0xffffffffu, pick(v1, t ^ d), lane ^ d); }
            #pragma unroll
            for (int ks = 0; ks < KS; ks++) {
                const int d = ks ^ t; const uint32_t p = d == 0 ? m0[0] : d == 1 ? m0[1] : d == 2 ? m0[2] : m0[3], q = d == 0 ? m1[0] : d == 1 ? m1[1] : d == 2 ? m1[2] : m1[3];
                const uint32_t a0 = nat_unpack4(p & 0xffffu), a1 = nat_unpack4(q & 0xffffu), a2 = nat_unpack4(p >> 16), a3 = nat_unpack4(q >> 16), sfa = (sf4 >> (ks * 8)) & 0xffu;
                const uint32_t* x = s_buf + (((r & 3) * KS + ks) * 2 * BN + g) * 4 + t;
                #pragma unroll
                for (int n = 0; n < NT; n++)
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                                 : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x[n * 32]), "r"(x[n * 32 + BN * 4]), "r"(sfa), "r"((xf[n] >> (ks * 8)) & 0xffu));
            }
        }
    }
    __syncthreads();
    // activations and scales, TR tokens at a time
    float* s_v = reinterpret_cast<float*>(s_buf) + half * TR * LD;
    #pragma unroll
    for (int m = 0; m < BN / TR; m++) {
        const int c0 = m * TR;
        if (c0 >= K) break;
        #pragma unroll
        for (int n = 0; n < TR / 8; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                s_v[(n * 8 + t * 2 + (i & 1)) * LD + r16 + g + (i < 2 ? 0 : 8)] = can_act(acc[m * (TR / 8) + n][i], rule);
            }
        __syncthreads();
        for (int q = 0; q < ng; q++) {
            const uint2 mr = mrs[q]; const uint32_t us = s_us[half][q]; const bool on = (mr.x >> lane) & 1u, uo = (us >> lane) & 1u; const float* pv = s_v + w8 * LD + (on ? static_cast<int>(mr.y - base) + __popc(mr.x & ((1u << lane) - 1u)) : 0);
            uint8_t* ph = he + (static_cast<size_t>(jb) * BN + c0 + w8) * MOE_HIDDEN + (g0 + q) * 32 + lane; uint32_t used = 0u;
            for (int c = c0 + w8; c < c0 + TR && c < K; c += 8, pv += 8 * LD, ph += 8 * MOE_HIDDEN) {
                const float va = on ? *pv : 0.0f, v = uo ? va : 0.0f; float mx = cp2_max32(v); bool redo = false;
                if ((rule & 1) && us != 0xffffffffu && mx > 0.0f) { if (mr.x != us) mx = cp2_max32(va); redo = mr.x != 0xffffffffu && can_exp(mx) < __ldg(x_eb + J.ids[c]); }
                const uint32_t e = can_exp(mx);
                const float inv = e ? __uint_as_float((254u - e) << 23) : 0.0f;
                const uint8_t b = can_fp8(v * inv);
                *ph = b; used |= b != 0 ? 1u : 0u;
                if (lane == 0) hs[(static_cast<size_t>(jb) * BN + c) * 224 + g0 + q] = static_cast<uint8_t>(redo ? CAN_REDO | e : e);
            }
            used = __ballot_sync(0xffffffffu, used != 0u); if (lane == 0 && used) atomicOr(&s_used[half][q], used);
        }
        __syncthreads();
    }
    if (w8 == 0 && lane < ng) um[jb * 224 + g0 + lane] = s_used[half][lane];
}

// W2 for many tokens (NT*8 per job): same products in the same order as can_w2_kernel, arranged for throughput: 256 rows per block, two groups of 32 columns per stage, five stages,
// warps only wait for each other when a stage is reused. grid (6, n)
template <int NT>
__global__ __launch_bounds__(512, 1) void can_w2x_kernel(const CanJob* __restrict__ jobs, int n_jobs, const uint8_t* __restrict__ he, const uint8_t* __restrict__ hs, const uint32_t* __restrict__ um, float* __restrict__ part) {
    constexpr int BN = NT * 8, WARPS = 16, PC = WARPS / 2, SPAN = 2, ST = 5, SF = 3, ROUNDS = 224 / SPAN, NP = SPAN * BN * 2 / 512;
    static_assert(NP >= 1 && SPAN * 32 * PC == 512, "shape");
    const int jb = blockIdx.y;
    if (jb >= n_jobs) return;
    const CanJob& J = jobs[jb];
    const int tid = threadIdx.x, K = J.K, sec = blockIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, rb = (sec * WARPS + wid) * 16;
    const uint8_t *xq = he + static_cast<size_t>(jb) * BN * MOE_HIDDEN, *xs = hs + static_cast<size_t>(jb) * BN * 224;
    __shared__ __align__(16) uint4 s_W[ST][SPAN][32 * PC], s_B[ST][SPAN][2][BN];
    __shared__ uint32_t s_sf[SF][BN]; __shared__ uint32_t s_u[224]; __shared__ uint2 s_mr[224]; __shared__ volatile int s_prog[WARPS];
    if (tid < 224) { s_u[tid] = __ldg(um + jb * 224 + tid); s_mr[tid] = __ldg(reinterpret_cast<const uint2*>(J.meta) + tid); }
    if (lane == 0) s_prog[wid] = -1;
    uint4 sc = make_uint4(0u, 0u, 0u, 0u), scn = sc; const uint8_t* sx = nullptr; uint32_t sb = 0u;
    const uint4* sp = reinterpret_cast<const uint4*>(J.s2 + static_cast<size_t>(rb + g + (t == 1 ? 8 : 0)) * 64);        // lanes 0 and 1 of a group carry the scales of its two rows
    if (t < 2) scn = __ldg(sp);
    __syncthreads();
    // place of (column c, 16-byte piece p) inside a group: the four columns a warp reads together lie in different banks
    auto place = [](int c, int p) { return ((c >> 2) & 3) + 4 * (p & 1) + 8 * ((p >> 1) + (PC / 2) * ((c & 3) + 4 * (c >> 4))); };
    const int wp = tid & (PC - 1), wc = (tid / PC) & 31, wj = tid / (PC * 32); const uint32_t bit = 1u << wc;
    const uint8_t* wq = J.w2c + sec * (WARPS * 8) + wp * 16; const uint32_t wd = static_cast<uint32_t>(__cvta_generic_to_shared(&s_W[0][wj][place(wc, wp)]));
    auto issue = [&](int r) {
        if (r < ROUNDS) {
            const uint32_t st = r % ST; const int bb = r * SPAN + wj; const bool on = (s_u[bb] & bit) != 0u; const uint2 mr = s_mr[bb];
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(wd + st * static_cast<uint32_t>(sizeof(s_W[0]))), "l"(wq + static_cast<size_t>(on ? mr.y + __popc(mr.x & (bit - 1u)) : 0u) * 768), "r"(on ? 16 : 0));
            #pragma unroll
            for (int i = 0; i < NP; i++) {
                const int x = tid + i * 512, tk = x % BN, sub = (x / BN) & 1, j = x / (BN * 2), b = r * SPAN + j; const bool o = tk < K && s_u[b] != 0u;
                can_async16(&s_B[st][j][sub][tk], xq + (o ? static_cast<size_t>(tk) * MOE_HIDDEN + b * 32 + sub * 16 : 0), o);
            }
            if (tid < BN && !(r & 1)) asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_sf[(r >> 1) % SF][tid]))), "l"(xs + (tid < K ? static_cast<size_t>(tid) * 224 + r * SPAN : 0)), "r"(tid < K ? 4 : 0));
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    issue(0); issue(1); asm volatile("cp.async.wait_all;"); issue(2); __syncthreads();
    const uint32_t M0 = __funnelshift_lc(0x3cu, 0x3cu, 4 * g), M2 = __funnelshift_lc(0x3c0000u, 0x3c0000u, 4 * g), M01 = __funnelshift_lc(0x3c3cu, 0x3c3cu, 4 * g);
    const int lp = place(t * 4, wid >> 1); uint32_t xf[NT];
    for (int r = 0; r < ROUNDS; r++) {
        while (!__all_sync(0xffffffffu, s_prog[lane & (WARPS - 1)] >= r - 1)) {}       // everyone has begun stage r - 1: stage r has arrived and the buffers up to stage r - 2 are free
        __threadfence_block();
        issue(r + 3);
        asm volatile("cp.async.wait_group 2;"); __syncwarp(); __threadfence_block();      // stage r + 1 has arrived
        if (lane == 0) s_prog[wid] = r;
        if (!(r & 1))
            #pragma unroll
            for (int n = 0; n < NT; n++) xf[n] = s_sf[(r >> 1) % SF][n * 8 + g];        // scales of four groups
        const int rq = r % 28, cq = rq * SPAN;                   // scales are stored per quarter of the columns
        if (rq == 0 && t < 2) { sc = scn; sb = (sc.w >> 16) & 0xffu; sx = sc.w >> 24 ? J.s2 + NAT_P2 + static_cast<size_t>(sc.x) * 56 : nullptr; if (r + 28 < ROUNDS) scn = __ldg(sp + r / 28 + 1); }
        const uint32_t cw = (cq < 16 ? sc.x : cq < 32 ? sc.y : cq < 48 ? sc.z : sc.w) >> (2 * (cq & 15));
        #pragma unroll
        for (int j = 0; j < SPAN; j++) {
            if (s_u[r * SPAN + j] == 0u) continue;               // only zeros
            const uint2* w = reinterpret_cast<const uint2*>(&s_W[r % ST][j][lp]) + (wid & 1);
            uint32_t a[4];
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                uint2 v[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) v[i] = w[2 * (4 * PC) * (i + 4 * h)];
                const uint32_t x = can_sel(can_sel(v[0].x, v[1].x, M0), can_sel(v[2].x, v[3].x, M2), M01), y = can_sel(can_sel(v[0].y, v[1].y, M0), can_sel(v[2].y, v[3].y, M2), M01);
                a[h * 2] = __funnelshift_rc(x, x, 4 * g) & 0x3c3c3c3cu; a[h * 2 + 1] = __funnelshift_rc(y, y, 4 * g) & 0x3c3c3c3cu;
            }
            const uint32_t sfa = sx ? __ldg(sx + cq + j) : sb + ((cw >> (2 * j)) & 3u);
            const uint32_t *b0 = reinterpret_cast<const uint32_t*>(&s_B[r % ST][j][0][g]) + t, *b1 = reinterpret_cast<const uint32_t*>(&s_B[r % ST][j][1][g]) + t; const uint32_t fs = ((r & 1) * 2 + j) * 8;
            #pragma unroll
            for (int n = 0; n < NT; n++)
                asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                             "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                             : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
                             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0[n * 32]), "r"(b1[n * 32]), "r"(sfa), "r"((xf[n] >> fs) & 0xffu));
        }
    }
    __syncthreads();
    can_w2_store(part + static_cast<size_t>(J.row) * MOE_LATENT + rb, K, acc, reinterpret_cast<float*>(&s_W[0][0][0]) + wid * 144);
}

// ents grouped per token (host plan); sum[token] is int64 fixed point. *bad counts values outside the safe range.
__global__ void can_acc_kernel(const int32_t* __restrict__ toks, const int32_t* __restrict__ start, const CanAcc* __restrict__ ents, int n_tok,
                               const float* __restrict__ part, long long* __restrict__ sum, uint32_t* __restrict__ bad) {
    const int u = blockIdx.x, col = blockIdx.y * 256 + threadIdx.x;
    if (u >= n_tok) return;
    long long s = 0; bool ov = false;
    for (int i = start[u]; i < start[u + 1]; i++) {
        const float v = __ldg(part + static_cast<size_t>(ents[i].row) * MOE_LATENT + col) * ents[i].w;
        ov |= !(fabsf(v) < 1.0e6f);
        s += __float2ll_rn(v * CAN_FIX);
    }
    sum[static_cast<size_t>(toks[u]) * MOE_LATENT + col] += s;
    if (ov) atomicAdd(bad, 1u);
}
__global__ void can_sum_kernel(const int32_t* __restrict__ start, const CanAcc* __restrict__ ents, int T, const float* __restrict__ part, float* __restrict__ out, uint32_t* __restrict__ bad) {
    const int t = blockIdx.x, col = blockIdx.y * 256 + threadIdx.x;
    if (t >= T) return;
    long long s = 0; bool ov = false;
    for (int i = start[t]; i < start[t + 1]; i++) {
        const float v = __ldg(part + static_cast<size_t>(ents[i].row) * MOE_LATENT + col) * ents[i].w;
        ov |= !(fabsf(v) < 1.0e6f);
        s += __float2ll_rn(v * CAN_FIX);
    }
    out[static_cast<size_t>(t) * MOE_LATENT + col] = __ll2float_rn(s) * (1.0f / CAN_FIX);
    if (ov) atomicAdd(bad, 1u);
}
__global__ void can_out_kernel(const long long* __restrict__ sum, float* __restrict__ out, int n) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) out[i] = __ll2float_rn(sum[i]) * (1.0f / CAN_FIX);
}

template <int NT>
static void can_w2_run(const CanJob* jobs, int n, const uint8_t* he, const uint8_t* hs, const uint32_t* um, float* part, cudaStream_t st) {
    if constexpr (NT <= 4) can_w2_kernel<NT, 8, 8><<<dim3(12, n), 256, 0, st>>>(jobs, n, he, hs, um, part);
    else if constexpr (NT == 8) can_w2_kernel<NT, 16, 4><<<dim3(6, n), 512, 0, st>>>(jobs, n, he, hs, um, part);
    else can_w2x_kernel<NT><<<dim3(6, n), 512, 0, st>>>(jobs, n, he, hs, um, part);
}
}  // namespace nc422
#include "r09_w2.cuh"
namespace nc422 {
using namespace canon;
// R09: up to this many warps of 8 tokens per expert, W2 runs on the used columns only (same bits; at more tokens nearly every column is used and the plain kernel is as fast)
static int w2_sparse_nt = 2;
struct W2Scratch { uint16_t* gl = nullptr; uint2* cl = nullptr; uint8_t* xc = nullptr; static constexpr int JOBS = 128; int rows;
    void init() { if (gl) return; if (cudaMalloc(&gl, JOBS * W2_GL * sizeof(uint16_t)) || cudaMalloc(&cl, sizeof(uint2) * JOBS * W2_NS * W2_U * 4) || cudaMalloc(&xc, static_cast<size_t>(rows) * W2_XR)) { std::fprintf(stderr, "FATAL: no memory for the W2 plan\n"); std::exit(2); } } };
static W2Scratch w2s[2] = {{nullptr, nullptr, nullptr, 2048}, {nullptr, nullptr, nullptr, 1024}};      // rows: tokens of all jobs together
}  // namespace nc422
