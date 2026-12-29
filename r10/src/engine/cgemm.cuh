#pragma once
// R08: canonical 12-bit matmul kernels. Format and value definition: c12_format.hpp. Three kernels, one arithmetic.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>
#include "canon.hpp"

namespace nc422 {
using namespace canon;
struct C12Job { C12Mat m; void* Y; int32_t f32; int32_t pad; int32_t act = 0, pad2 = 0; };
static constexpr int CG_MAXJ = 8;
struct C12Jobs { C12Job j[CG_MAXJ]; int32_t start[CG_MAXJ + 1]; int32_t n; };   // start: tile rows (small) or 128-row groups (large)

// kind of a quad (same for the whole warp): 0 packed without zeros, 1 packed with zeros, 2 plain BF16
template <int KIND>
__device__ __forceinline__ uint32_t cg_dec(uint32_t sm, uint32_t code, uint32_t base) {       // sm and code already rotated into place
    const uint32_t e = code & 0x07800780u, v = (sm & 0x807f807fu) | e;
    if (KIND == 0) return v + base;                                                           // base: exponent base in both halves
    return v + (((e + 0x07800780u) >> 11) & 0x00010001u) * (base & 0xffffu);
}
__device__ __forceinline__ uint32_t cg_rotl(uint32_t v, int n) { return __funnelshift_l(v, v, n); }
template <bool B> struct CgFlag { static constexpr bool value = B; };
template <int V> struct CgKind { static constexpr int value = V; };
struct CgQuad { uint32_t w[4][4]; uint32_t base; int kind; };       // four consecutive tiles
__device__ __forceinline__ void cg_load(const C12Mat& m, const uint32_t* row, const uint8_t* rbase, int qd, int lane, CgQuad& o) {
    if (qd * 4 < m.C12) {
        const uint32_t* p = row + qd * 384 + lane;
        #pragma unroll
        for (int i = 0; i < 4; i++) { o.w[i][0] = __ldg(p + i * 96); o.w[i][1] = __ldg(p + i * 96 + 32); o.w[i][2] = __ldg(p + i * 96 + 64); }
        const uint32_t b = __ldg(rbase + qd); o.kind = b >> 7; o.base = (b & 127u) * 0x00800080u;
    } else {
        o.kind = 2; o.base = 0u;
        const uint32_t* p = row + m.C12 * 96 + (qd * 4 - m.C12) * 128 + lane;
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) o.w[i][j] = __ldg(p + i * 128 + j * 32);
    }
}
template <int KIND>
__device__ __forceinline__ void cg_frag(const CgQuad& o, int i, uint32_t a[4]) {
    if (KIND == 2) { a[0] = o.w[i][0]; a[1] = o.w[i][1]; a[2] = o.w[i][2]; a[3] = o.w[i][3]; }
    else {
        const uint32_t c = o.w[i][2], u = o.w[i][0], v = o.w[i][1];
        a[0] = cg_dec<KIND>(u, cg_rotl(c, 7), o.base); a[1] = cg_dec<KIND>(cg_rotl(u, 24), cg_rotl(c, 3), o.base);
        a[2] = cg_dec<KIND>(v, cg_rotl(c, 31), o.base); a[3] = cg_dec<KIND>(cg_rotl(v, 24), cg_rotl(c, 27), o.base);
    }
}
__device__ __forceinline__ void cg_frags(const CgQuad& o, uint32_t a[4][4]) {
    #pragma unroll
    for (int i = 0; i < 4; i++) { if (o.kind == 0) cg_frag<0>(o, i, a[i]); else if (o.kind == 1) cg_frag<1>(o, i, a[i]); else cg_frag<2>(o, i, a[i]); }
}
}  // namespace nc422
#include "r09_c11.cuh"
namespace nc422 {
// the weights of a warp's tile row, quad by quad, in either format
template <int V> struct CgRow {      // V 0: 12-bit tiles, 1: variable-length exponents; 2-4: bit planes (r09_head.cuh)
    const C12Mat& m; const uint32_t* row; const uint8_t* rbase; const uint32_t *hrow, *xrow; uint32_t H[2]; int nq, lane, step = 1;      // step: quads between two loads of this warp
    struct Quad { CgQuad w; C11Extra x; };
    __device__ __forceinline__ CgRow(const C12Mat& m_, int tr, int lane_) : m(m_), lane(lane_) {
        nq = m.K >> 6; row = m.q + static_cast<size_t>(tr) * m.stride_w; rbase = m.base + static_cast<size_t>(tr) * nq;
        if (V) { hrow = m.h + static_cast<size_t>(tr) * (nq + 1); xrow = m.x + __ldg(m.xo + tr); H[0] = lane <= nq ? __ldg(hrow + lane) : 0u; H[1] = lane + 32 <= nq ? __ldg(hrow + lane + 32) : 0u; }
    }
    __device__ __forceinline__ uint32_t head(int q) const { return __shfl_sync(0xffffffffu, (q >> 5) & 1 ? H[1] : H[0], q & 31); }       // q is the same for all lanes
    __device__ __forceinline__ void load(int qd, Quad& o) {
        if (V) {
            c11_load(m, row, xrow, head(qd), head(qd + 1), qd, lane, o.w, o.x);
            if ((qd & 31) >= 8 && (qd & 31) < 8 + step) { const int b = (qd >> 5) + 1, i = b * 32 + lane; const uint32_t v = i <= nq ? __ldg(hrow + i) : 0u; if (b & 1) H[1] = v; else H[0] = v; }      // 32 headers at a time, long before they are needed
        } else cg_load(m, row, rbase, qd, lane, o.w);
    }
    __device__ __forceinline__ void ready(Quad& o) const { 
#ifndef C11_NODEC
        if (V && o.w.kind != 2) c11_codes(o.w, o.x, lane);
#else
        if (V && o.w.kind != 2) for (int i = 0; i < 4; i++) o.w.w[i][2] = o.x.z[i >> 1] + o.x.x[0];
#endif
     }
};
// Study: priority in the L2 cache of weights (W), inputs (X), results (S) and inputs by column (T). 0: as always, 1: evict first, 2: evict last, 3: leave unchanged. Never changes a value.
#ifndef CGP_W
#define CGP_W 0
#endif
#ifndef CGP_X
#define CGP_X 0
#endif
#ifndef CGP_S
#define CGP_S 0
#endif
#ifndef CGP_T
#define CGP_T 0
#endif
template <int P> __device__ __forceinline__ unsigned long long cg_policy() { unsigned long long p = 0;
    if constexpr (P == 1) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); else if constexpr (P == 2) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); else if constexpr (P == 3) asm("createpolicy.fractional.L2::evict_unchanged.b64 %0, 1.0;" : "=l"(p)); return p; }
template <int P> __device__ __forceinline__ void cg_cp16p(uint32_t sh, const void* g, unsigned long long pol) {
    if constexpr (P) asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(sh), "l"(g), "l"(pol)); else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sh), "l"(g)); }
__device__ __forceinline__ void cg_cp16(uint32_t sh, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sh), "l"(g)); }
__device__ __forceinline__ void cg_mma(float acc[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Exceptions of a thread's two rows (g and g + 8 of its tile row), summed on their own in ascending column order. Runs after the main loop: every lane has its own rows,
// so the lanes work side by side. Two entries at a time, to have both inputs on the way together. XT: inputs by column ([column][token], stride S), or null: read X.
template <int NT>
__device__ __forceinline__ void cg_exceptions(const C12Mat& m, int tr, int lane, int tb, int T, const __nv_bfloat16* X, const __nv_bfloat16* XT, int S, float ex[NT][4]) {
    const int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int n = 0; n < NT; n++) ex[n][0] = ex[n][1] = ex[n][2] = ex[n][3] = 0.0f;
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        const int r = tr * 16 + g + h * 8;
        if (r >= m.M) continue;
        uint32_t o = __ldg(m.ooff + r); const uint32_t end = __ldg(m.ooff + r + 1);
        while (o < end) {
            const bool two = o + 1 < end; const uint32_t a = __ldg(m.oent + o), b = two ? __ldg(m.oent + o + 1) : 0u; o += 2;
            uint32_t va[NT], vb[NT];
            auto get = [&](uint32_t en, uint32_t* v) {
                const size_t c = en >> 16;
                #pragma unroll
                for (int n = 0; n < NT; n++) {
                    const int k = tb + n * 8 + t * 2;
                    if (XT) v[n] = __ldg(reinterpret_cast<const uint32_t*>(XT + c * S + k));
                    else {
                        const uint16_t* x = reinterpret_cast<const uint16_t*>(X) + static_cast<size_t>(k) * m.K + c;
                        const uint32_t p = k < T ? __ldg(x) : 0u, q = k + 1 < T ? __ldg(x + m.K) : 0u; v[n] = p | q << 16;
                    }
                }
            };
            auto add = [&](uint32_t en, const uint32_t* v) {
                const float w = __uint_as_float(en << 16);
                #pragma unroll
                for (int n = 0; n < NT; n++) { ex[n][h * 2] = fmaf(w, __uint_as_float(v[n] << 16), ex[n][h * 2]); ex[n][h * 2 + 1] = fmaf(w, __uint_as_float(v[n] & 0xffff0000u), ex[n][h * 2 + 1]); }
            };
            get(a, va); if (two) get(b, vb);
            add(a, va); if (two) add(b, vb);
        }
    }
}
#ifndef CGF_AY
#define CGF_AY(a) (a)
#endif
// Activation of the feed-forward layers, a function of the rounded BF16 value alone: bit for bit clamped_relu2_kernel of kernels_v4_v62.cu (canon_test compares all 65,536 inputs)
__device__ __forceinline__ __nv_bfloat16 cg_relu2(__nv_bfloat16 b) { const float a = fmaxf(0.0f, 16.0f * tanhf(__bfloat162float(b) * (1.0f / 16.0f))); return __float2bfloat16(a * a); }
__global__ void cg_act_kernel(__nv_bfloat16* __restrict__ x, size_t n) { for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) x[i] = cg_relu2(x[i]); }
template <int NT, bool ACT = false>      // ACT: the job may ask for the activation
__device__ __forceinline__ void cg_store(const C12Job& J, int tr, int lane, int tb, int T, const float acc[NT][4], const __nv_bfloat16* X, const __nv_bfloat16* XT = nullptr, int S = 0) {      // tb: first token of the sums
    const int g = lane >> 2, t = lane & 3; float ex[NT][4];
#if CGP_S
    const unsigned long long pol = cg_policy<CGP_S>();
#endif
#ifndef CGX_NOEX
    cg_exceptions<NT>(J.m, tr, lane, tb, T, X, XT, S, ex);
#else
    for (int n = 0; n < NT; n++) for (int q = 0; q < 4; q++) ex[n][q] = 0.0f;
#endif
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        const int r = tr * 16 + g + h * 8;
        if (r >= J.m.M) continue;
        const float f = J.m.rsc ? __ldg(J.m.rsc + r) : 1.0f;
        #pragma unroll
        for (int n = 0; n < NT; n++)
            #pragma unroll
            for (int q = 0; q < 2; q++) {
                const int col = tb + n * 8 + t * 2 + q;
                if (col >= T) continue;
#ifdef CGX_NOST
                if (acc[n][h * 2 + q] != 123.0f) continue;
#endif
                const size_t at = CGF_AY(static_cast<size_t>(col) * (J.m.M + J.pad) + r); const float v = acc[n][h * 2 + q] * f + ex[n][h * 2 + q];
#if CGP_S
                if (J.f32) asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(static_cast<float*>(J.Y) + at), "f"(v), "l"(pol) : "memory");
                else { const __nv_bfloat16 b = __float2bfloat16(v); const unsigned short bu = __bfloat16_as_ushort(b); asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(static_cast<__nv_bfloat16*>(J.Y) + at), "h"(bu), "l"(pol) : "memory"); }
#else
                if (J.f32) static_cast<float*>(J.Y)[at] = v; else { __nv_bfloat16 b = __float2bfloat16(v); if (ACT) if (J.act) b = cg_relu2(b); static_cast<__nv_bfloat16*>(J.Y)[at] = b; }
#endif
            }
    }
}
// Inputs by column for the exceptions of long batches: XT[column][token], stride S (multiple of 64). grid (S / 64, K / 64), 256 threads
__global__ void cg_columns_kernel(const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ XT, int T, int K, int S) {
    __shared__ __align__(16) uint16_t s[64][64]; const int tb = blockIdx.x * 64, cb = blockIdx.y * 64;
    #pragma unroll
    for (int i = 0; i < 2; i++) { const int r = threadIdx.x / 8 + i * 32, c = threadIdx.x % 8 * 8; *reinterpret_cast<uint4*>(&s[r][c]) = tb + r < T ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(tb + r) * K + cb + c)) : make_uint4(0, 0, 0, 0); }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = threadIdx.x / 8 + i * 32, r = threadIdx.x % 8 * 8;
        *reinterpret_cast<uint4*>(XT + static_cast<size_t>(cb + c) * S + tb + r) = make_uint4(s[r][c] | s[r + 1][c] << 16, s[r + 2][c] | s[r + 3][c] << 16, s[r + 4][c] | s[r + 5][c] << 16, s[r + 6][c] | s[r + 7][c] << 16);
    }
}

// Up to 32 tokens: a warp walks one tile row for NT*8 tokens, the next 64 columns are loaded ahead into registers. The memory does the rest: hundreds of warps run at once.
template <int NT, int V>
__global__ void cg_small_kernel(const C12Jobs js, const __nv_bfloat16* __restrict__ X, int T) {
    const int trg = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (trg >= js.start[js.n]) return;
    int j = 0; while (trg >= js.start[j + 1]) j++;
    const C12Job& J = js.j[j]; const C12Mat& m = J.m;
    const int tr = trg - js.start[j], lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, tb = blockIdx.y * NT * 8;
    CgRow<V> R(m, tr, lane); const int nq = m.K >> 6;
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    struct Q { typename CgRow<V>::Quad w; uint32_t b[4][NT][2]; };
    auto load = [&](int qd, Q& o) {
        if (qd >= nq) return;
        R.load(qd, o.w);
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            const int col = tb + n * 8 + g;
            const uint2* p = reinterpret_cast<const uint2*>(X + static_cast<size_t>(col) * m.K + qd * 64 + t * 4);
            #pragma unroll
            for (int i = 0; i < 4; i++) { const uint2 v = col < T ? __ldg(p + i * 4) : make_uint2(0u, 0u); o.b[i][n][0] = v.x; o.b[i][n][1] = v.y; }
        }
    };
    auto step = [&](int qd, Q& c) {
        if (qd >= nq) return;
        R.ready(c.w);
        uint32_t a[4][4]; cg_frags(c.w.w, a);
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int n = 0; n < NT; n++) cg_mma(acc[n], a[i], c.b[i][n][0], c.b[i][n][1]);
    };
    Q A, B;                                                   // used in turn: copying one would wait for its loads
    load(0, A);
    for (int qd = 0; qd < nq; qd += 2) { load(qd + 1, B); step(qd, A); load(qd + 2, A); step(qd + 1, B); }
    cg_store<NT>(J, tr, lane, tb, T, acc, X);
}

// R09. Few rows: W warps share a tile row and take its quads in turn. Loading and decoding overlap; only the sums go from warp to warp, through shared memory, in the order of the columns.
template <int NT, int V, int W>
__global__ void cg_turn_kernel(const C12Jobs js, const __nv_bfloat16* __restrict__ X, int T) {
    const int wid = threadIdx.x >> 5, rw = wid / W, me = wid % W, trg = blockIdx.x * ((blockDim.x >> 5) / W) + rw;
    if (trg >= js.start[js.n]) return;
    int j = 0; while (trg >= js.start[j + 1]) j++;
    const C12Job& J = js.j[j]; const C12Mat& m = J.m;
    const int tr = trg - js.start[j], lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, tb = blockIdx.y * NT * 8;
    __shared__ float s_acc[8 / W][NT][4][32]; __shared__ volatile int s_turn[8 / W];
    if (me == 0 && lane == 0) s_turn[rw] = 0;
    __syncthreads();
    CgRow<V> R(m, tr, lane); R.step = W; const int nq = m.K >> 6; float acc[NT][4];
    struct Q { typename CgRow<V>::Quad w; uint32_t b[4][NT][2]; };
    auto load = [&](int qd, Q& o) {
        if (qd >= nq) return;
        R.load(qd, o.w);
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            const int col = tb + n * 8 + g; const uint2* p = reinterpret_cast<const uint2*>(X + static_cast<size_t>(col) * m.K + qd * 64 + t * 4);
            #pragma unroll
            for (int i = 0; i < 4; i++) { const uint2 v = col < T ? __ldg(p + i * 4) : make_uint2(0u, 0u); o.b[i][n][0] = v.x; o.b[i][n][1] = v.y; }
        }
    };
    auto step = [&](int qd, Q& c) {
        if (qd >= nq) return;
        uint32_t a[4][4]; R.ready(c.w); cg_frags(c.w.w, a);
        while (!__all_sync(0xffffffffu, s_turn[rw] == qd)) {}
        __threadfence_block();
        #pragma unroll
        for (int n = 0; n < NT; n++)
            #pragma unroll
            for (int k = 0; k < 4; k++) acc[n][k] = qd ? s_acc[rw][n][k][lane] : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int n = 0; n < NT; n++) cg_mma(acc[n], a[i], c.b[i][n][0], c.b[i][n][1]);
        if (qd + 1 < nq) {
            #pragma unroll
            for (int n = 0; n < NT; n++)
                #pragma unroll
                for (int k = 0; k < 4; k++) s_acc[rw][n][k][lane] = acc[n][k];
            __threadfence_block(); __syncwarp();
            if (lane == 0) s_turn[rw] = qd + 1;
        }
    };
    Q A, B; load(me, A);
    for (int qd = me; qd < nq; qd += 2 * W) { load(qd + W, B); step(qd, A); load(qd + 2 * W, A); step(qd + W, B); }
    if ((nq - 1) % W == me) cg_store<NT>(J, tr, lane, tb, T, acc, X);
}

}  // namespace nc422
#include "r09_share.cuh"
namespace nc422 {
// R09: matrices with variable-length exponents back into plain 12-bit tiles, for the long path. One warp per quad; the exponent bases are a separate array already.
__global__ void c11_expand_kernel(const C12Mat m, uint32_t* __restrict__ out, int stride) {
    const int nq = m.K >> 6, n12 = m.C12 >> 2, R = (m.M + 15) >> 4, lane = threadIdx.x & 31, wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, NW = (gridDim.x * blockDim.x) >> 5;
    for (int i = wid; i < R * nq; i += NW) {
        const int tr = i / nq, qd = i % nq; const uint32_t *h = m.h + static_cast<size_t>(tr) * (nq + 1) + qd, *row = m.q + static_cast<size_t>(tr) * m.stride_w;
        CgQuad o; C11Extra e; const uint32_t h0 = __ldg(h), h1 = __ldg(h + 1); c11_load(m, row, m.x + __ldg(m.xo + tr), h0, h1, qd, lane, o, e);
        if (qd < n12) {
            c11_codes(o, e, lane); uint32_t* p = out + static_cast<size_t>(tr) * stride + qd * 384 + lane;
            for (int k = 0; k < 4; k++) { p[k * 96] = o.w[k][0]; p[k * 96 + 32] = o.w[k][1]; p[k * 96 + 64] = o.w[k][2]; }
        } else { uint32_t* p = out + static_cast<size_t>(tr) * stride + n12 * 384 + (qd - n12) * 512 + lane; for (int k = 0; k < 4; k++) for (int j = 0; j < 4; j++) p[k * 128 + j * 32] = o.w[k][j]; }
    }
}
// Ring of expanded matrices, used in stream order on stream 0 only. Entries are found by address: matrices must not be freed while the ring is in use. A layer's matrices stay long enough for all chunks of a long prompt.
struct C11Ring {
    static constexpr size_t CAP = size_t(480) << 20; uint8_t* buf = nullptr; size_t at = 0; struct E { const uint32_t* key; size_t a, b; }; std::vector<E> es;
    // the matrices of one call must not overwrite each other: unless all are here already, all are placed again, one after the other
    void begin(const CgOut* o, int n) {
        size_t sum = 0; bool all = true; for (int i = 0; i < n; i++) if (o[i].m->h) { sum += static_cast<size_t>(o[i].m->M + 15) * o[i].m->K * 2 + 256; all &= std::any_of(es.begin(), es.end(), [&](const E& e) { return e.key == o[i].m->q; }); }
        if (sum > CAP / 2) { std::fprintf(stderr, "FATAL: matrices too large to expand together\n"); std::exit(2); }
        if (!all) for (int i = 0; i < n; i++) es.erase(std::remove_if(es.begin(), es.end(), [&](const E& e) { return e.key == o[i].m->q; }), es.end());
    }
    C12Mat get(const C12Mat& m, cudaStream_t st) {
        if (!m.h) return m;
        if (st != mst::main_st) { std::fprintf(stderr, "FATAL: long products must stay on the main stream\n"); std::exit(2); }
        if (!buf && cudaMalloc(&buf, CAP) != cudaSuccess) { std::fprintf(stderr, "FATAL: no memory for expanded matrices\n"); std::exit(2); }
        const int stride = m.C12 * 96 + (m.K / 16 - m.C12) * 128, R = (m.M + 15) / 16; const size_t n = (static_cast<size_t>(R) * stride * 4 + 255) & ~size_t(255);
        if (n > CAP) { std::fprintf(stderr, "FATAL: matrix too large to expand\n"); std::exit(2); }
        C12Mat r = m; r.h = r.x = r.xo = nullptr; r.stride_w = stride;
        for (const E& e : es) if (e.key == m.q) { r.q = reinterpret_cast<const uint32_t*>(buf + e.a); return r; }
        if (at + n > CAP) at = 0;
        const size_t a = at, b = at + n; es.erase(std::remove_if(es.begin(), es.end(), [&](const E& e) { return e.a < b && a < e.b; }), es.end()); es.push_back(E{m.q, a, b}); at = b;
        c11_expand_kernel<<<std::min(480, (R * (m.K >> 6) + 7) / 8), 256, 0, st>>>(m, reinterpret_cast<uint32_t*>(buf + a), stride);
        r.q = reinterpret_cast<const uint32_t*>(buf + a); return r;
    }
};
static C11Ring c11_ring;

// Middle sizes: block = WARPS*16 rows x NT*8 tokens; X goes through shared memory, 64 columns at a time, double buffered.
// BLOCKS: blocks that must fit on one SM at the same time (bounds the registers); it hides the memory latency.
template <int NT, int WARPS, int BLOCKS, int V>
__global__ __launch_bounds__(WARPS * 32, BLOCKS) void cg_mid_kernel(const C12Jobs js, const __nv_bfloat16* __restrict__ X, int T) {
    constexpr int BT = NT * 8, NP = (BT * 8 + WARPS * 32 - 1) / (WARPS * 32);      // tokens per block; 16-byte pieces of X per thread and step
    int j = 0; while (static_cast<int>(blockIdx.y) >= js.start[j + 1]) j++;
    const C12Job& J = js.j[j]; const C12Mat& m = J.m;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, tb = blockIdx.x * BT;
    const int tr = (blockIdx.y - js.start[j]) * WARPS + wid; const bool live = tr * 16 < m.M;
    CgRow<V> R(m, live ? tr : 0, lane); const int nq = m.K >> 6;
    __shared__ __align__(16) __nv_bfloat16 s_X[2][BT][72];
    const int xr0 = threadIdx.x >> 3, xc0 = (threadIdx.x & 7) * 8;
    auto loadx = [&](int qd, uint4 o[NP]) {
        #pragma unroll
        for (int i = 0; i < NP; i++) { const int r = xr0 + i * WARPS * 4; o[i] = r < BT && tb + r < T ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(tb + r) * m.K + qd * 64 + xc0)) : make_uint4(0, 0, 0, 0); }
    };
    auto store = [&](int b, const uint4 o[NP]) {
        #pragma unroll
        for (int i = 0; i < NP; i++) if (xr0 + i * WARPS * 4 < BT) *reinterpret_cast<uint4*>(&s_X[b][xr0 + i * WARPS * 4][xc0]) = o[i];
    };
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    typename CgRow<V>::Quad cur, nxt; uint4 xb[NP];
    if (live) R.load(0, cur);
    loadx(0, xb); store(0, xb); __syncthreads();
    for (int qd = 0; qd < nq; qd++) {
        const bool more = qd + 1 < nq;
        if (more) { if (live) R.load(qd + 1, nxt); loadx(qd + 1, xb); }
        if (live) {
            const __nv_bfloat16 (*sx)[72] = s_X[qd & 1]; R.ready(cur);
            uint32_t a[4][4]; cg_frags(cur.w, a);
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int n = 0; n < NT; n++) { const uint2 b = *reinterpret_cast<const uint2*>(&sx[n * 8 + g][i * 16 + t * 4]); cg_mma(acc[n], a[i], b.x, b.y); }
            cur = nxt;
        }
        if (more) store((qd + 1) & 1, xb);
        __syncthreads();
    }
    if (live) cg_store<NT>(J, tr, lane, tb, T, acc, X);
}

// Long batches: block = 256 rows x 128 tokens on its own SM, warp = 32 rows x 64 tokens. Weights and inputs stream into shared memory with asynchronous copies,
// already in the order the lanes need. Four stages of 32 columns; instead of stopping all warps at a barrier after each, a warp publishes the stage it
// has begun and may run one stage ahead of the slowest.
struct CgLong { static constexpr int RG = 8, TG = 2, NB = 8, WARPS = RG * TG, TH = WARPS * 32, NT = TG * NB, BT = NT * 8, TR = RG * 2, ROWS = TR * 16, KMAX = 11264; };       // KMAX: room for the exponent bases in shared memory
__global__ __launch_bounds__(CgLong::TH, 1) void cg_long_kernel(const C12Jobs js, const __nv_bfloat16* __restrict__ X, int T, const __nv_bfloat16* __restrict__ XT, int S) {
    constexpr int TG = CgLong::TG, NB = CgLong::NB, WARPS = CgLong::WARPS, TH = CgLong::TH, NT = CgLong::NT, BT = CgLong::BT, TR = CgLong::TR;
    constexpr int NW = TR * 64 / TH, NX = 4 * BT / TH;                      // 16-byte pieces per thread and stage
    const int tb0 = (blockIdx.z * gridDim.x + blockIdx.x) * BT;              // slices of up to 1024 tokens one after the other: the inputs of a slice stay in the L2 cache
    static_assert(TR * 64 % TH == 0 && 4 * BT % TH == 0 && NX == 1 && NW == 2, "shape");
    if (tb0 >= T) return;
    int j = 0; while (static_cast<int>(blockIdx.y) >= js.start[j + 1]) j++;
    const C12Job& J = js.j[j]; const C12Mat& m = J.m;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, tb = (blockIdx.z * gridDim.x + blockIdx.x) * BT, rg = wid / TG, tg = wid % TG;
    const int tr0 = (blockIdx.y - js.start[j]) * TR, n12 = m.C12 / 2, ns = m.K / 32, nb = m.K >> 6;
    __shared__ __align__(16) uint32_t s_W[4][TR][256];                      // two tiles of a tile row, up to 4 words per lane each
    __shared__ __align__(16) uint32_t s_X[4][2][NT][64];                    // [stage][tile][8 tokens][lane * 2]
    __shared__ uint8_t s_base[TR][CgLong::KMAX / 64]; __shared__ volatile int s_prog[WARPS];
    if (lane == 0) s_prog[wid] = -1;
    for (int i = tid; i < TR * nb; i += TH) { const int r = i / nb, c = i % nb; s_base[r][c] = (tr0 + r) * 16 < m.M ? __ldg(m.base + static_cast<size_t>(tr0 + r) * nb + c) : 0u; }
    if (tb + BT > T) for (int i = tid; i < 4 * 2 * NT * 64; i += TH) (&s_X[0][0][0][0])[i] = 0u;
    if ((tr0 + TR) * 16 > m.M) for (int i = tid; i < 4 * TR * 256; i += TH) (&s_W[0][0][0])[i] = 0u;
    const uint32_t sW = static_cast<uint32_t>(__cvta_generic_to_shared(&s_W[0][0][0])), sX = static_cast<uint32_t>(__cvta_generic_to_shared(&s_X[0][0][0][0]));
    // weights: 64 pieces per tile row; inputs: 4 neighbouring lanes read 64 bytes of one token
    const int wr = tid >> 6, wc = tid & 63; const bool on0 = (tr0 + wr) * 16 < m.M, on1 = (tr0 + wr + TR / 2) * 16 < m.M;
    const uint32_t *pw0 = m.q + static_cast<size_t>(on0 ? tr0 + wr : 0) * m.stride_w + wc * 4, *pw1 = m.q + static_cast<size_t>(on1 ? tr0 + wr + TR / 2 : 0) * m.stride_w + wc * 4;
    const uint32_t dw = sW + (wr * 256 + wc * 4) * 4;
    const int xk = tid >> 2, xh = tid & 3; const bool ox = tb + xk < T; const __nv_bfloat16* px = X + static_cast<size_t>(ox ? tb + xk : 0) * m.K + xh * 8;
    const uint32_t dx = sX + (((xh >> 1) * NT + (xk >> 3)) * 64 + (xk & 7) * 8 + (xh & 1) * 4) * 4;
    auto issue = [&](int q) {
        if (q < ns) {
            const uint32_t st = q & 3; const bool raw = q >= n12, w = raw || wc < 48;
            if (on0 && w) cg_cp16(dw + st * (TR * 1024), pw0);
            if (on1 && w) cg_cp16(dw + st * (TR * 1024) + TR / 2 * 1024, pw1);
            if (ox) cg_cp16(dx + st * (2 * NT * 256), px);
            pw0 += raw ? 256 : 192; pw1 += raw ? 256 : 192; px += 32;
        }
        asm volatile("cp.async.commit_group;");
    };
    __syncthreads();
    float acc[2][NB][4];
    #pragma unroll
    for (int n = 0; n < NB; n++)
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[0][n][i] = acc[1][n][i] = 0.0f;
    // Stage q may start once every warp has begun stage q - 1: the copies of stage q are then complete and nobody needs the buffer of stage q - 2 any more.
    issue(0); issue(1); asm volatile("cp.async.wait_all;"); __syncthreads();
    for (int q = 0; q < ns; q++) {
        while (!__all_sync(0xffffffffu, s_prog[lane & (WARPS - 1)] >= q - 1)) {}
        issue(q + 2);                                                          // may overwrite stage q - 2: every warp has published q - 1, after its last read of it
        asm volatile("cp.async.wait_group 1;"); __syncwarp(); __threadfence_block();
        if (lane == 0) s_prog[wid] = q;
        const uint32_t *w = s_W[q & 3][rg * 2] + lane, *x = &s_X[q & 3][0][tg * NB][0];
        const uint32_t b0 = s_base[rg * 2][q >> 1], b1 = s_base[rg * 2 + 1][q >> 1];
        auto run = [&](auto kind) {
            constexpr int KD = decltype(kind)::value;
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                uint32_t a[2][4];
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    const uint32_t* p = w + h * 256; const uint32_t base = ((h ? b1 : b0) & 127u) * 0x00800080u;
                    if (KD == 2) { a[h][0] = p[i * 128]; a[h][1] = p[i * 128 + 32]; a[h][2] = p[i * 128 + 64]; a[h][3] = p[i * 128 + 96]; }
                    else {
                        const uint32_t u = p[i * 96], v = p[i * 96 + 32], c = p[i * 96 + 64];
                        a[h][0] = cg_dec<KD>(u, cg_rotl(c, 7), base); a[h][1] = cg_dec<KD>(cg_rotl(u, 24), cg_rotl(c, 3), base);
                        a[h][2] = cg_dec<KD>(v, cg_rotl(c, 31), base); a[h][3] = cg_dec<KD>(cg_rotl(v, 24), cg_rotl(c, 27), base);
                    }
                }
                #pragma unroll
                for (int n = 0; n < NB; n++) {
                    const uint2 y = *reinterpret_cast<const uint2*>(&x[(i * NT + n) * 64 + lane * 2]);
                    cg_mma(acc[0][n], a[0], y.x, y.y); cg_mma(acc[1][n], a[1], y.x, y.y);
                }
            }
        };
        if (q >= n12) run(CgKind<2>{}); else if ((b0 | b1) & 128u) run(CgKind<1>{}); else run(CgKind<0>{});
    }
    cg_store<NB>(J, tr0 + rg * 2, lane, tb + tg * NB * 8, T, acc[0], X, XT, S); cg_store<NB>(J, tr0 + rg * 2 + 1, lane, tb + tg * NB * 8, T, acc[1], X, XT, S);
}

}  // namespace nc422
#include "r09_flat.cuh"
namespace nc422 {
int cg_flat_mode = 1;                          // long products: 0: from 12-bit tiles as before, 1: measured best, 2, 3: always the large or the half block
// One format for all matrices of a call here. All matrices share X and K. The path only changes speed, never a value.
int cg_plan_mode = 0;                          // study: kernels for 33-64 tokens. 0: measured best, 1: as in a6, 2: two token blocks
static C12Mat cg_rows(const C12Mat& m, int r0, int n) {      // rows r0 .. r0 + n - 1; r0 a multiple of 16
    const int tr = r0 / 16, nq = m.K / 64; C12Mat v = m; v.M = n; v.q += static_cast<size_t>(tr) * m.stride_w; v.base += static_cast<size_t>(tr) * nq; v.ooff += r0; if (v.rsc) v.rsc += r0; if (v.h) { v.h += static_cast<size_t>(tr) * (nq + 1); v.xo += tr; } return v;
}
static bool cg_act_in = false;                // the last product applied the activation itself
static void gpu_cgemm_run(const CgOut* outs, int cnt, const __nv_bfloat16* X, int T, cudaStream_t st, int force) {
    if (!force && outs[0].m->h && T > 40 && T <= 64 && cg_plan_mode == 0) {      // 768 tile rows fill all SMs once; a few more would leave most of them idle in a second round (split_bench.cu: 610 -> 586 us)
        int tl = 0; for (int i = 0; i < cnt; i++) tl += (outs[i].m->M + 15) / 16;
        if (tl > 800 && tl < 1000) {
            C12Mat keep[2][CG_MAXJ]; CgOut a[2][CG_MAXJ]; int n[2] = {}, t = 0;
            for (int i = 0; i < cnt; i++) {
                const C12Mat& m = *outs[i].m; const int k = (m.M + 15) / 16, u = std::clamp(768 - t, 0, k); t += k;
                for (int p = 0; p < 2; p++) { const int r0 = p ? u * 16 : 0, c = p ? m.M - r0 : std::min(u * 16, m.M); if (c <= 0) continue; keep[p][n[p]] = cg_rows(m, r0, c); a[p][n[p]] = CgOut{&keep[p][n[p]], static_cast<char*>(outs[i].Y) + static_cast<size_t>(r0) * (outs[i].f32 ? 4 : 2), outs[i].f32, outs[i].gap + m.M - c}; n[p]++; }
            }
            gpu_cgemm_run(a[0], n[0], X, T, st, 500); gpu_cgemm_run(a[1], n[1], X, T, st, 0); return;
        }
    }
    C12Jobs js; js.n = cnt; js.start[0] = 0; int mt = 0; const int K = outs[0].m->K; bool nv = outs[0].m->h != nullptr;
    for (int i = 0; i < cnt; i++) mt += outs[i].m->M;
    // force: 1 small, 2 middle with 64 tokens per block, 3 middle with 32, 4 long
    int path = force ? force : T <= 16 || mt < 256 || (T <= 32 && mt < 8192) || (T <= 64 && mt <= 4096) || (mt < 1024 && T <= 256) ? 1 : T <= 64 ? 3 : T >= 192 && mt >= 1024 && K <= CgLong::KMAX ? 4 : 2;
    if (path == 4 && K > CgLong::KMAX) { std::fprintf(stderr, "FATAL: matmul with K > %d on the long path\n", CgLong::KMAX); std::exit(2); }
    // new format: one block takes all tokens (up to 64), so every weight is decoded once; measured choice of kernel (c11_bench.cu)
    const int nt = (T + 7) / 8, tiles = (mt + 15) / 16; int plan = 0;                      // plan: 1, 2, 4: warps per tile row; 5, 6: middle with 4 or 8 warps per block; 7, 8: one block per SM, 1 or 2 warps per row
    if (nv && !force && nt <= 8 && !(T > 32 && cg_plan_mode == 2)) {
        bool plain = true; for (int i = 0; i < cnt; i++) plain &= outs[i].m->C12 * 16 == K;                    // no columns stored as BF16
        if (tiles <= 80) plan = T <= 16 ? 3 : 4;                              // half of a router with half of the latent rows: more warps per row hide the latency
        else if (T <= 16) plan = tiles >= 900 ? 3 : tiles >= 500 || tiles <= 160 ? 4 : 2;      // 900 and more: 540 -> 530 us (split_bench.cu)
        else if (T <= 32) plan = tiles >= 500 || tiles <= 160 || K > 8000 ? 4 : tiles >= 256 ? 1 : 2;      // 297 tile rows: 227 -> 174 us
        else if (cg_plan_mode == 1) plan = T > 48 ? 0 : tiles <= 160 || K > 8000 ? 2 : tiles >= 1000 ? 5 : tiles >= 500 ? 6 : tiles >= 300 ? 1 : 5;      // as in a6
        else if (plain && (tiles <= 250 || (tiles >= 1000 && T <= 48))) plan = 8;
        else if (plain && (K > 8000 || (T <= 48 && tiles >= 900))) plan = 7;                       // round_bench.cu: 5632 x 15440 615 -> 574 us (34 tokens), 11264 columns 467 -> 442
        else if (T <= 48) plan = tiles <= 160 || K > 8000 ? 2 : tiles >= 500 ? 6 : tiles >= 300 ? 1 : 5;
        else plan = 5;
        if (plan) path = 1;
    }
    if (force >= 100) { plan = force / 100; path = 1; }                    // 7, 8: one block per SM, one or two warps per row
    using FlatA = CgFlat<8, 2, 4, 2>; using FlatB = CgFlat<4, 1, 6, 4>;
    const int flat = path != 4 || static_cast<size_t>(mt + 16 * cnt) * K * 2 > FlatRing::CAP ? 0 : cg_flat_mode == 1 ? (mt * static_cast<size_t>(K) >= 40000000u ? 2 : 3) : cg_flat_mode;
    const int rows = plan == 5 ? 64 : plan == 6 ? 128 : path == 1 ? 16 : path == 4 ? (flat == 3 ? FlatB::ROWS : CgLong::ROWS) : 128;
    if (flat) flat_ring.begin(outs, cnt); else if (path == 4) c11_ring.begin(outs, cnt);
    for (int i = 0; i < cnt; i++) {
        js.j[i].m = flat ? flat_ring.get(*outs[i].m, st) : path == 4 ? c11_ring.get(*outs[i].m, st) : *outs[i].m; js.j[i].Y = outs[i].Y; js.j[i].f32 = outs[i].f32; js.j[i].pad = outs[i].gap; js.j[i].act = outs[i].act;
        js.start[i + 1] = js.start[i] + (outs[i].m->M + rows - 1) / rows;
    }
    if (path == 4) nv = false;
    const int R = js.start[cnt]; for (int k = cnt + 1; k <= CG_MAXJ; k++) js.start[k] = R;
    const int B = (R + 3) / 4;
    if (plan) {
        auto fly = [&](auto nn) { constexpr int N = decltype(nn)::value;
            if constexpr (N >= 3) if (plan == 7 || plan == 8) {
                auto share = [&](auto ww) { constexpr int W = decltype(ww)::value; const int rb = std::min(CgShare<N, W>::WMAX / W, (R + 47) / 48); cg_share_kernel<N, W><<<dim3((R + rb - 1) / rb, 1), rb * W * 32, 0, st>>>(js, X, T); };
                if (plan == 7) share(CgKind<1>{}); else share(CgKind<2>{}); return; }
            {
                if (plan == 1) cg_small_kernel<N, true><<<dim3(B, 1), 128, 0, st>>>(js, X, T); else if (plan == 2) cg_turn_kernel<N, true, 2><<<dim3((R + 1) / 2, 1), 128, 0, st>>>(js, X, T);
                else if (plan == 4) cg_turn_kernel<N, true, 4><<<dim3(R, 1), 128, 0, st>>>(js, X, T);
                else if (plan == 3) cg_turn_kernel<N, true, 8><<<dim3(R, 1), 256, 0, st>>>(js, X, T);
                else if constexpr (N >= 5) { if (plan == 5) cg_mid_kernel<N, 4, 4, true><<<dim3(1, R), 128, 0, st>>>(js, X, T); else cg_mid_kernel<N, 8, 2, true><<<dim3(1, R), 256, 0, st>>>(js, X, T); }
            } };
        if (nt == 1) fly(CgKind<1>{}); else if (nt == 2) fly(CgKind<2>{}); else if (nt == 3) fly(CgKind<3>{}); else if (nt == 4) fly(CgKind<4>{}); else if (nt == 5) fly(CgKind<5>{}); else if (nt == 6) fly(CgKind<6>{}); else if (nt == 7) fly(CgKind<7>{}); else fly(CgKind<8>{});
        return;
    }
    auto go = [&](auto v) {
        constexpr bool V = decltype(v)::value;
        if (path == 2) cg_mid_kernel<8, 8, 2, V><<<dim3((T + 63) / 64, R), 256, 0, st>>>(js, X, T);
        else if (path == 3) cg_mid_kernel<4, 8, 3, V><<<dim3((T + 31) / 32, R), 256, 0, st>>>(js, X, T);
        else if (T <= 8) cg_small_kernel<1, V><<<dim3(B, 1), 128, 0, st>>>(js, X, T);
        else if (T <= 16) cg_small_kernel<2, V><<<dim3(B, 1), 128, 0, st>>>(js, X, T);
        else cg_small_kernel<4, V><<<dim3(B, (T + 31) / 32), 128, 0, st>>>(js, X, T);
    };
    if (path != 4) { if (nv) go(CgFlag<true>{}); else go(CgFlag<false>{}); return; }
    // Exceptions read their inputs column by column: worth a copy in that order when there are many weights, otherwise read in place. Same values.
    const int nb = (T + CgLong::BT - 1) / CgLong::BT, S = nb * CgLong::BT; const size_t w = static_cast<size_t>(mt) * K, need = static_cast<size_t>(S) * K;
    const __nv_bfloat16* by_col = nullptr;
    if (w > (T <= 1024 ? 20000000u : 21000000u)) {
        static __nv_bfloat16* xt = nullptr; static size_t cap = 0;
        if (st != mst::main_st) { std::fprintf(stderr, "FATAL: long products share one buffer and must stay on the main stream\n"); std::exit(2); }
        if (need > cap) {                                // sized once for the largest call of the engine (1024 tokens of 11264)
            if (xt) { cudaDeviceSynchronize(); cudaFree(xt); }
            cap = std::max(need, static_cast<size_t>(1024) * CgLong::KMAX); if (cudaMalloc(&xt, cap * sizeof(__nv_bfloat16)) != cudaSuccess) { std::fprintf(stderr, "FATAL: no memory for the column buffer\n"); std::exit(2); }
        }
        cg_columns_kernel<<<dim3(S / 64, K / 64), 256, 0, st>>>(X, xt, T, K, S); by_col = xt;
    }
    const dim3 grid(std::min(8, nb), R, (nb + 7) / 8); static_assert(FlatA::BT == CgLong::BT && FlatB::BT == CgLong::BT, "tokens");
    cg_act_in = flat >= 2;
    if (flat == 2) { cg_flat_kernel<FlatA><<<grid, FlatA::TH, 0, st>>>(js, X, T, by_col, S); return; }
    if (flat == 3) { cg_flat_kernel<FlatB><<<grid, FlatB::TH, 0, st>>>(js, X, T, by_col, S); return; }
    cg_long_kernel<<<grid, CgLong::TH, 0, st>>>(js, X, T, by_col, S);      // z: slices of 1024 tokens
}
inline void gpu_cgemm(std::initializer_list<CgOut> outs, const __nv_bfloat16* X, int T, cudaStream_t st = mst::main_st, int force = 0) {
    CgOut a[2][CG_MAXJ]; int n[2] = {0, 0}; for (const CgOut& o : outs) { const int k = o.m->h != nullptr; a[k][n[k]++] = o; }
    const CgOut& f = *outs.begin(); for (const CgOut& o : outs) if (o.act && (outs.size() > 1 || o.f32 || o.gap)) { std::fprintf(stderr, "FATAL: activation only for a single BF16 result\n"); std::exit(2); }
    cg_act_in = false; for (int k = 0; k < 2; k++) if (n[k]) gpu_cgemm_run(a[k], n[k], X, T, st, force);
    if (f.act && !cg_act_in) { const size_t v = static_cast<size_t>(T) * f.m->M; cg_act_kernel<<<static_cast<int>(std::min<size_t>(65536, (v + 255) / 256)), 256, 0, st>>>(static_cast<__nv_bfloat16*>(f.Y), v); }
}
}  // namespace nc422
