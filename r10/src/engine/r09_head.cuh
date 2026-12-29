#pragma once
// R09: output layer for greedy steps in two passes over bit planes (r09_head.hpp). The result (best row, its place among all) is the one of the complete product:
//   1. rough logits of all rows from 6 or 7 of 12 bits; 2. nearly exact logits of the five best rough rows -> a value the winner must reach (the larger one of both nodes);
//   3. nearly exact logits of all rows whose rough logit plus error bound reaches it. If two rows are closer than the rounding of the sums, the complete product decides.
#include "r09_head.hpp"
#include "cgemm.cuh"
#include "r09_small.cuh"
namespace nc422 {
using namespace canon;
__device__ __forceinline__ uint32_t hd_rot(uint32_t v, int n) { return __funnelshift_l(v, v, n & 31); }
template <int V> struct HdQuad { uint32_t c[4], s, m6, m5, n[4], m4, w[V == 4 ? 1 : 4][4]; uint32_t base; int kind; };
template <int V> __device__ __forceinline__ void hd_frag(const HdQuad<V>& o, int i, uint32_t a[4]) {
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        const int p = 4 * i + j; const uint32_t e = hd_rot(o.c[i], 7 - 4 * j) & 0x07800780u;
        uint32_t v = (hd_rot(o.s, 15 - p) & 0x80008000u) | (hd_rot(o.m6, 6 - p) & 0x00400040u);
        if (V == 2) v |= 0x00200020u; else v |= hd_rot(o.m5, 5 - p) & 0x00200020u;
        if (V == 3) v |= 0x00100010u;
        if (V == 4) v |= (hd_rot(o.m4, 4 - p) & 0x00100010u) | ((o.n[i] >> (4 * j)) & 0x000f000fu);
        a[j] = o.kind == 0 ? v + e + o.base * 0x00800080u : v + e + (((e + 0x07800780u) >> 11) & 0x00010001u) * (o.base << 7);
    }
}
template <int V> __device__ __forceinline__ void cg_frags(const HdQuad<V>& o, uint32_t a[4][4]) {
    if constexpr (V != 4) if (o.kind == 2) {
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) a[i][j] = o.w[i][j];
        return; }
    #pragma unroll
    for (int i = 0; i < 4; i++) hd_frag<V>(o, i, a[i]);
}
template <int V> struct HdRow {
    const uint32_t *a, *b, *c; const uint8_t* rbase; int nqp, step = 1;
    struct Quad { HdQuad<V> w; };
    __device__ __forceinline__ HdRow(const C12Mat& m, int tr, int lane) { nqp = m.C12 >> 2; a = m.q + static_cast<size_t>(tr) * m.stride_w + lane; b = m.x + static_cast<size_t>(tr) * nqp * 32 + lane; c = m.xo + static_cast<size_t>(tr) * nqp * 160 + lane; rbase = m.base + static_cast<size_t>(tr) * nqp; }
    __device__ __forceinline__ void load(int qd, Quad& q) const {
        HdQuad<V>& o = q.w;
        if (V == 4 || qd < nqp) {
            const uint32_t* p = a + qd * 192;
            #pragma unroll
            for (int i = 0; i < 4; i++) o.c[i] = __ldg(p + i * 32);
            o.s = __ldg(p + 128); o.m6 = __ldg(p + 160); if (V >= 3) o.m5 = __ldg(b + qd * 32);
            if (V == 4) { const uint32_t* z = c + qd * 160;
                #pragma unroll
                for (int i = 0; i < 4; i++) o.n[i] = __ldg(z + i * 32);
                o.m4 = __ldg(z + 128); }
            const uint32_t e = __ldg(rbase + qd); o.kind = e >> 7; o.base = e & 127u;
        } else if constexpr (V != 4) {
            const uint32_t* p = a + nqp * 192 + (V == 3 ? 512 : 0); o.kind = 2;
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) o.w[i][j] = __ldg(p + i * 128 + j * 32);
        }
    }
    __device__ __forceinline__ void ready(Quad&) const {}
};
template <> struct CgRow<2> : HdRow<2> { using HdRow<2>::HdRow; };
template <> struct CgRow<3> : HdRow<3> { using HdRow<3>::HdRow; };
template <> struct CgRow<4> : HdRow<4> { using HdRow<4>::HdRow; };
// V 4: complete logits, X [T][K]; V 2, 3: rough ones, X [T][K + 64] from hd_ext_kernel
template <int V> static void gpu_head_run(const C12Mat& m, float* Y, const __nv_bfloat16* X, int T, cudaStream_t st, int how = 0, bool dirs = true) {      // dirs false: rough, without the part along the directions, X [T][K]
    C12Jobs js; js.n = 1; js.j[0].m = m; if (V != 4 && dirs) js.j[0].m.K += HD_P; js.j[0].Y = Y; js.j[0].f32 = 1; js.j[0].pad = 0; js.start[0] = 0; const int nt = (T + 7) / 8, tiles = m.M / 16;
    if (T > 64) { gpu_head_run<V>(m, Y, X, 64, st, how, dirs); gpu_head_run<V>(m, Y + static_cast<size_t>(64) * m.M, X + static_cast<size_t>(64) * js.j[0].m.K, T - 64, st, how, dirs); return; }      // rows are independent
    auto small = [&](auto nn) { constexpr int N = decltype(nn)::value; for (int k = 1; k <= CG_MAXJ; k++) js.start[k] = tiles; cg_small_kernel<N, V><<<dim3((tiles + 3) / 4, 1), 128, 0, st>>>(js, X, T); };
    auto mid = [&](auto nn) { constexpr int N = decltype(nn)::value; for (int k = 1; k <= CG_MAXJ; k++) js.start[k] = tiles / 4; cg_mid_kernel<N, 4, 4, V><<<dim3(1, tiles / 4), 128, 0, st>>>(js, X, T); };
    if (nt == 1) small(CgKind<1>{}); else if (nt == 2) small(CgKind<2>{}); else if (nt == 3) small(CgKind<3>{}); else if (nt == 4) { if (how) mid(CgKind<4>{}); else small(CgKind<4>{}); }
    else if (nt == 5) mid(CgKind<5>{}); else if (nt == 6) mid(CgKind<6>{}); else if (nt == 7) mid(CgKind<7>{}); else mid(CgKind<8>{});
}
// x and its part along the directions side by side: Z [T][K + 64]; px [T][65] in host memory: that part and |x|^2. grid (8, T), 256 threads: 8 directions each. K multiple of 512
__global__ void hd_ext_kernel(const __nv_bfloat16* __restrict__ X, const float* __restrict__ P, __nv_bfloat16* __restrict__ Z, float* __restrict__ px, int K) {
    const int t = blockIdx.y, d0 = blockIdx.x * 8, tid = threadIdx.x, W = K + HD_P; const __nv_bfloat16* x = X + static_cast<size_t>(t) * K; float s[8] = {}, n = 0.0f; __shared__ float s_s[8][9];
    for (int c = tid * 2; c < K; c += 512) {
        const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(x + c)); const float a = __uint_as_float(w << 16), b = __uint_as_float(w & 0xffff0000u);
        if ((c >> 9 & 7) == blockIdx.x) *reinterpret_cast<uint32_t*>(Z + static_cast<size_t>(t) * W + c) = w;
        n += a * a + b * b;
        #pragma unroll
        for (int j = 0; j < 8; j++) { const float2 p = __ldg(reinterpret_cast<const float2*>(P + static_cast<size_t>(d0 + j) * K + c)); s[j] += a * p.x + b * p.y; }
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) {
        n += __shfl_xor_sync(0xffffffffu, n, o);
        #pragma unroll
        for (int j = 0; j < 8; j++) s[j] += __shfl_xor_sync(0xffffffffu, s[j], o); }
    if ((tid & 31) == 0) { for (int j = 0; j < 8; j++) s_s[tid >> 5][j] = s[j]; s_s[tid >> 5][8] = n; }
    __syncthreads();
    if (tid < 9) { float a = 0.0f; for (int w = 0; w < 8; w++) a += s_s[w][tid]; if (tid < 8) { Z[static_cast<size_t>(t) * W + K + d0 + tid] = __float2bfloat16(a); px[t * (HD_P + 1) + d0 + tid] = a; } else if (!blockIdx.x) px[t * (HD_P + 1) + HD_P] = a; }
}
// a warp's share of the logit of row r in plain FP32 sums; blocks of 128 threads
__device__ __forceinline__ float hd_row_part(const C12Mat& m, const __nv_bfloat16* x, int r) {
    const int tr = r >> 4, rr = r & 15, lane = threadIdx.x & 31, t4 = lane & 3, L = (rr & 7) * 4 + t4, j0 = rr >> 3, nq = m.K >> 6;
    const uint32_t *A = m.q + static_cast<size_t>(tr) * m.stride_w + L, *B = m.x + static_cast<size_t>(tr) * nq * 32 + L, *C = m.xo + static_cast<size_t>(tr) * nq * 160 + L; const uint8_t* rb = m.base + static_cast<size_t>(tr) * nq;
    float s = 0.0f;
    for (int qd = threadIdx.x >> 2; qd < nq; qd += 32) {
        uint32_t c[4], n[4]; uint2 y[4]; const uint32_t *p = A + qd * 192, *z = C + qd * 160;
        #pragma unroll
        for (int i = 0; i < 4; i++) { c[i] = __ldg(p + i * 32); n[i] = __ldg(z + i * 32); y[i] = __ldg(reinterpret_cast<const uint2*>(x + qd * 64 + i * 16 + t4 * 4)); }
        const uint32_t sg = __ldg(p + 128), m6 = __ldg(p + 160), m5 = __ldg(B + qd * 32), m4 = __ldg(z + 128), bs = __ldg(rb + qd) & 127u;
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int j = j0 + (k & 2), h = (k & 1) * 16, q = 4 * i + j + h, f = 4 * j + h; const uint32_t cd = (c[i] >> f) & 15u;
                const uint32_t v = (sg >> q & 1u) << 15 | (m6 >> q & 1u) << 6 | (m5 >> q & 1u) << 5 | (m4 >> q & 1u) << 4 | (n[i] >> f & 15u) | (bs + cd) << 7, u = k & 2 ? y[i].y : y[i].x;
                if (cd) s += __uint_as_float(v << 16) * __uint_as_float(k & 1 ? u & 0xffff0000u : u << 16);
            }
    }
    if (m.rsc) s *= m.rsc[r];
    for (uint32_t o = m.ooff[r] + threadIdx.x; o < m.ooff[r + 1]; o += 128) { const uint32_t w = m.oent[o]; s += __uint_as_float(w << 16) * __bfloat162float(x[w >> 16]); }
    #pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}
// Logits of single rows. Entry: token << 17 | row; ids: instead the five numbers per token from t5_join_kernel. grid n, 128 threads
__global__ void hd_rows_kernel(const C12Mat m, const __nv_bfloat16* __restrict__ X, const uint32_t* __restrict__ list, const int32_t* __restrict__ ids, float* __restrict__ val) {
    const int e = blockIdx.x; const uint32_t en = ids ? static_cast<uint32_t>(e / 5) << 17 | static_cast<uint32_t>(ids[e]) : list[e]; const float s = hd_row_part(m, X + static_cast<size_t>(en >> 17) * m.K, en & 0x1ffffu);
    __shared__ float s_s[4]; if ((threadIdx.x & 31) == 0) s_s[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) val[e] = s_s[0] + s_s[1] + s_s[2] + s_s[3];
}
// the same for the candidates of a draft (draft_head.cuh). grid (cap, T), 128 threads
__global__ void hd_cand_kernel(const C12Mat m, const __nv_bfloat16* __restrict__ X, const int32_t* __restrict__ cnt, const int32_t* __restrict__ cand, float* __restrict__ val) {
    const int t = blockIdx.y, c = blockIdx.x, cap = gridDim.x; if (c >= cnt[t]) { if (threadIdx.x == 0) val[t * cap + c] = -INFINITY; return; }
    const float s = hd_row_part(m, X + static_cast<size_t>(t) * m.K, cand[t * cap + c]);
    __shared__ float s_s[4]; if ((threadIdx.x & 31) == 0) s_s[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) val[t * cap + c] = s_s[0] + s_s[1] + s_s[2] + s_s[3];
}
// The value of the complete product for single (token, row) pairs, bit for bit: the same chain of tensor-core instructions with one token. A warp per entry
__global__ void hd_canon_kernel(const C12Mat m, const __nv_bfloat16* __restrict__ X, const uint32_t* __restrict__ list, int n, float* __restrict__ val) {
    const int e = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, tt = lane & 3; if (e >= n) return;
    const uint32_t en = __ldg(list + e); const int r = en & 0x1ffffu, rr = r & 15, nq = m.K >> 6; const __nv_bfloat16* x = X + static_cast<size_t>(en >> 17) * m.K;
    CgRow<4> R(m, r >> 4, lane); float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; typename CgRow<4>::Quad q[2]; uint2 b[2][4];
    auto load = [&](int qd, int s) { if (qd >= nq) return; R.load(qd, q[s]);
        #pragma unroll
        for (int i = 0; i < 4; i++) b[s][i] = lane < 4 ? __ldg(reinterpret_cast<const uint2*>(x + qd * 64 + i * 16 + tt * 4)) : make_uint2(0u, 0u); };
    auto step = [&](int s) { uint32_t a[4][4]; cg_frags(q[s].w, a);
        #pragma unroll
        for (int i = 0; i < 4; i++) cg_mma(acc, a[i], b[s][i].x, b[s][i].y); };
    load(0, 0); for (int qd = 0; qd < nq; qd += 2) { load(qd + 1, 1); step(0); load(qd + 2, 0); if (qd + 1 < nq) step(1); }
    if (lane != (rr & 7) * 4) return;
    float ex = 0.0f; for (uint32_t o = __ldg(m.ooff + r), z = __ldg(m.ooff + r + 1); o < z; o++) { const uint32_t w = __ldg(m.oent + o); ex = fmaf(__uint_as_float(w << 16), __bfloat162float(x[w >> 16]), ex); }
    const float f = m.rsc ? __ldg(m.rsc + r) : 1.0f; val[e] = acc[(rr >> 3) * 2] * f + ex;
}
struct HdLim { float need, xr, xn, pad; };                    // of a token: value to reach, |x| outside the directions, |x|
// rows that may still win -> list (cnt[0]: how many, also when there is no room). grid (M / 8192, T), 256 threads
__global__ void hd_select_kernel(const float* __restrict__ Y, const float2* __restrict__ err, const HdLim* __restrict__ lim, int M, uint32_t* __restrict__ cnt, uint32_t* __restrict__ list, uint32_t cap) {
    const int t = blockIdx.y, r0 = blockIdx.x * 8192 + threadIdx.x * 2; const HdLim L = lim[t]; const float* y = Y + static_cast<size_t>(t) * M;
    #pragma unroll 4
    for (int i = 0; i < 16; i++) {
        const int r = r0 + i * 512; const float2 v = __ldg(reinterpret_cast<const float2*>(y + r)); const float4 e = __ldg(reinterpret_cast<const float4*>(err + r));
        const bool a = !(v.x + e.x * L.xr + e.y * L.xn < L.need), b = !(v.y + e.z * L.xr + e.w * L.xn < L.need);
        if (a | b) { const uint32_t k = atomicAdd(cnt, static_cast<uint32_t>(a) + b); if (a && k < cap) list[k] = static_cast<uint32_t>(t) << 17 | r; if (b && k + a < cap) list[k + a] = static_cast<uint32_t>(t) << 17 | (r + 1); }
    }
}
// R09: random choice. The winner of a draw has the largest logit + temp * g (g = -log(-log(1-u)), a fixed function of seed, position and token: full_sampler.hpp), among the tokens within
// temp * log(1/min_p) of the best one. So a row matters only if it can be the best one, or if it can pass min_p and win the draw.
struct HdDraw { uint64_t h; float need, low, race, temp, xr, xn; int on, pad; };      // of a token: the best logit is at least need; low: smallest logit that can pass; race: somebody who passes has at least this logit + temp * g
__device__ __forceinline__ float hd_gumbel(uint64_t h, uint32_t id) {
    uint64_t z = (h ^ static_cast<uint64_t>(id)) + 0x9e3779b97f4a7c15ull; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z = (z ^ (z >> 31)) >> 11;
    return -logf(z < (1ull << 52) ? -log1pf(-static_cast<float>(z) * 0x1p-53f) : -logf(static_cast<float>((1ull << 53) - z) * 0x1p-53f));
}
__global__ void hd_draw_kernel(const float* __restrict__ Y, const float2* __restrict__ err, const HdDraw* __restrict__ dr, uint32_t base, int M, uint32_t* __restrict__ cnt, uint32_t* __restrict__ list, uint32_t cap) {
    const int t = blockIdx.y, r0 = blockIdx.x * 8192 + threadIdx.x; const HdDraw L = dr[t]; const float* y = Y + static_cast<size_t>(t) * M;
    for (int i = 0; i < 32; i++) {
        const int r = r0 + i * 256; const float2 e = __ldg(err + r); const float ub = __ldg(y + r) + e.x * L.xr + e.y * L.xn;
        if (!(ub < L.need) || (L.on && !(ub < L.low) && !(ub + L.temp * hd_gumbel(L.h, base + r) < L.race))) { const uint32_t k = atomicAdd(cnt, 1u); if (k < cap) list[k] = static_cast<uint32_t>(t) << 17 | r; }
    }
}
// Host side of the greedy choice. first() ... limits() ... [larger value of both nodes] ... second() ... result(); the caller waits for stream 0 where noted.
struct HeadPick {
    static constexpr uint32_t CAP = 65536; static constexpr float R_CANON = 2.6e-4f, R_PLAIN = 1e-5f;      // rounding of a logit, as a share of |w| |x|: tensor-core chain, plain sums. R10, measured (mma_align.cu, mma_err.cu): a step cuts each of its 17 terms at 2^-25 of the largest one and rounds once: at most 2.5 * 2^-22 of |accumulator| + sum |products| (largest found: 2.34; R09 assumed 1). 356 steps * 3 * 2^-22
    C12Mat m; const float* P = nullptr; const float2* err[2] = {}; std::vector<float> wn; float wmax = 0; int V = 2, T = 0; bool on = false;
    __nv_bfloat16* Z = nullptr; float *h_px = nullptr, *d_px, *h_v5 = nullptr, *d_v5, *h_val = nullptr, *d_val, *d_vals = nullptr; HdLim *h_lim = nullptr, *d_lim; uint32_t *h_l3 = nullptr, *d_l3; float *h_v3 = nullptr, *d_v3; static constexpr int CAP3 = 8192; uint32_t *d_cnt = nullptr, *h_cnt = nullptr, *d_list = nullptr, *h_list = nullptr; int32_t* d_ids = nullptr;
    static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::fprintf(stderr, "[output layer] %s: %s\n", w, cudaGetErrorString(e)); std::exit(2); } }
    template <class X> void both(X*& h, X*& d, size_t n) { ck(cudaHostAlloc(&h, n * sizeof(X), cudaHostAllocMapped), "host"); ck(cudaHostGetDevicePointer(&d, h, 0), "map"); }
    void alloc(int maxT) {
        ck(cudaMalloc(&Z, size_t(maxT) * (m.K + HD_P) * 2), "z"); both(h_px, d_px, size_t(maxT) * (HD_P + 1)); both(h_v5, d_v5, size_t(maxT) * 5); both(h_val, d_val, CAP); both(h_lim, d_lim, maxT); both(h_l3, d_l3, CAP3); both(h_v3, d_v3, CAP3);
        ck(cudaMalloc(&d_cnt, 256), "n"); ck(cudaMalloc(&d_list, CAP * 4), "list"); ck(cudaMallocHost(&h_list, CAP * 4), "list h"); ck(cudaMallocHost(&h_cnt, 256), "n h"); ck(cudaMalloc(&d_ids, size_t(maxT) * 20), "ids"); ck(cudaMalloc(&d_vals, size_t(maxT) * 20), "vals"); on = true;
    }
    void first(const __nv_bfloat16* X, int T_, float* Y, cudaStream_t st = mst::main_st) {                 // then: wait
        T = T_; V = T <= 8 ? 2 : 3;
        hd_ext_kernel<<<dim3(8, T), 256, 0, st>>>(X, P, Z, d_px, m.K);
        if (V == 2) gpu_head_run<2>(m, Y, Z, T, st); else gpu_head_run<3>(m, Y, Z, T, st);
        gpu_top5(Y, m.M, T, d_ids, d_vals, st); hd_rows_kernel<<<T * 5, 128, 0, st>>>(m, X, nullptr, d_ids, d_v5); ck(cudaGetLastError(), "first pass");
    }
    void limits(float* need) {
        for (int t = 0; t < T; t++) { const float* p = h_px + size_t(t) * (HD_P + 1); double q = 0; for (int j = 0; j < HD_P; j++) q += double(p[j]) * p[j]; const double n2 = p[HD_P]; h_lim[t].xn = float(std::sqrt(n2) * 1.00001); h_lim[t].xr = float(std::sqrt(std::max(0.0, n2 - q) + 1.5e-4 * n2) * 1.00001);
            float b = -INFINITY; for (int k = 0; k < 5; k++) b = std::max(b, h_v5[t * 5 + k]); need[t] = b - (R_CANON + R_PLAIN) * 2.0f * wmax * h_lim[t].xn; }
    }
    uint32_t second(const __nv_bfloat16* X, const float* need, const float* Y, cudaStream_t st = mst::main_st) {      // waits once; then: wait. More than CAP: give up
        for (int t = 0; t < T; t++) h_lim[t].need = need[t];
        ck(cudaMemsetAsync(d_cnt, 0, 4, st), "zero"); hd_select_kernel<<<dim3(m.M / 8192, T), 256, 0, st>>>(Y, err[V == 3], d_lim, m.M, d_cnt, d_list, CAP);
        ck(cudaMemcpyAsync(h_cnt, d_cnt, 4, cudaMemcpyDeviceToHost, st), "count"); ck(cudaStreamSynchronize(st), "wait"); const uint32_t n = h_cnt[0]; if (n > CAP) return n;
        if (n) { hd_rows_kernel<<<static_cast<int>(n), 128, 0, st>>>(m, X, d_list, nullptr, d_val); ck(cudaMemcpyAsync(h_list, d_list, n * 4, cudaMemcpyDeviceToHost, st), "list"); } ck(cudaGetLastError(), "second pass"); return n;
    }
    struct Win { int32_t id; float val, unsure; };                 // unsure: largest upper limit of any other row
    void result(uint32_t n, Win* w) const {                        // best local row per token; -inf if no local row can win
        for (int t = 0; t < T; t++) w[t] = Win{0, -INFINITY, -INFINITY};
        for (uint32_t i = 0; i < n; i++) { const int t = h_list[i] >> 17, r = h_list[i] & 0x1ffffu; const float v = h_val[i]; Win& a = w[t]; if (v > a.val || (v == a.val && r < a.id)) { if (a.val > -INFINITY) a.unsure = std::max(a.unsure, a.val + slack(a.id, t)); a.id = r; a.val = v; } else a.unsure = std::max(a.unsure, v + slack(r, t)); }
    }
    // Tokens with open[t] != 0: the value of the complete product for every local row that can still be the best one (lo: largest lower limit of both nodes), then the best of them. n: from second(). false: too many
    bool third(const __nv_bfloat16* X, const uint8_t* open, const float* lo, uint32_t n, Win* w, cudaStream_t st = mst::main_st) {
        int k = 0; for (int t = 0; t < T; t++) w[t] = Win{0, -INFINITY, -INFINITY};
        for (uint32_t i = 0; i < n; i++) { const int t = h_list[i] >> 17; if (open[t] && h_val[i] + slack(h_list[i] & 0x1ffffu, t) >= lo[t]) { if (k == CAP3) return false; h_l3[k++] = h_list[i]; } }
        if (!k) return true;
        hd_canon_kernel<<<(k + 3) / 4, 128, 0, st>>>(m, X, d_l3, k, d_v3); ck(cudaGetLastError(), "third pass"); ck(cudaStreamSynchronize(st), "wait");
        for (int i = 0; i < k; i++) { const int t = h_l3[i] >> 17, r = h_l3[i] & 0x1ffffu; if (h_v3[i] > w[t].val || (h_v3[i] == w[t].val && r < w[t].id)) { w[t].id = r; w[t].val = h_v3[i]; } }
        return true;
    }
    // Random choice. draw_first() - wait - draw_offer() - [both nodes exchange their offers] - draw_list() -> for every token all local rows that can matter, with the value of the complete product.
    struct Ask { uint64_t h; float temp, minp_d; int on, pad; };              // minp_d: log(1 / min_p), infinite without min_p; on: 0 greedy
    static constexpr int DRAW_MSG = 11, DRAW_CAP = 12; static constexpr float DRAW_D = 1.0f;      // DRAW_D: the best logit is taken to be at most need + DRAW_D; the caller checks it at the end
    struct Cand { int32_t row; float v; }; HdDraw *h_dr = nullptr, *d_dr; int32_t* h_ids = nullptr;
    static double gumbel(uint64_t h, uint32_t id) { uint64_t z = (h ^ static_cast<uint64_t>(id)) + 0x9e3779b97f4a7c15ull; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z ^= z >> 31; return -std::log(-std::log1p(-static_cast<double>(z >> 11) * 0x1.0p-53)); }
    void draw_first(const __nv_bfloat16* X, int T_, float* Y, cudaStream_t st = mst::main_st) {
        if (!h_dr) { both(h_dr, d_dr, 256); ck(cudaMallocHost(&h_ids, 256 * 20), "ids h"); }
        first(X, T_, Y, st); ck(cudaMemcpyAsync(h_ids, d_ids, size_t(T) * 20, cudaMemcpyDeviceToHost, st), "ids");
    }
    void draw_offer(const Ask* a, uint32_t base, float* msg) {
        float need[256]; limits(need);
        for (int t = 0; t < T; t++) { float* o = msg + t * DRAW_MSG; o[0] = need[t]; for (int k = 0; k < 5; k++) { const int r = h_ids[t * 5 + k]; const float lo = h_v5[t * 5 + k] - slack(r, t); o[1 + 2 * k] = lo; o[2 + 2 * k] = a[t].on ? static_cast<float>(lo + a[t].temp * gumbel(a[t].h, base + r)) : -INFINITY; } }
    }
    // need [T]: best logit is at least this (both nodes). out [T][DRAW_CAP], n [T]. false: too many. Waits by itself
    bool draw_list(const __nv_bfloat16* X, const Ask* a, uint32_t base, const float* m0, const float* m1, const float* Y, float* need, Cand* out, int* n, uint32_t& looked, cudaStream_t st = mst::main_st) {
        float sure[256];
        for (int t = 0; t < T; t++) {
            const float *p = m0 + t * DRAW_MSG, *q = m1 + t * DRAW_MSG; need[t] = std::max(p[0], q[0]); const float eps = 1e-3f * a[t].temp + 1e-4f, wid = a[t].temp * a[t].minp_d; sure[t] = need[t] + DRAW_D - wid + eps; float race = -INFINITY;
            for (const float* m : {p, q}) for (int k = 0; k < 5; k++) if (m[1 + 2 * k] >= sure[t]) race = std::max(race, m[2 + 2 * k]);
            HdDraw& d = h_dr[t]; d.h = a[t].h; d.need = need[t]; d.low = need[t] - wid - eps; d.race = race - eps; d.temp = a[t].temp; d.xr = h_lim[t].xr; d.xn = h_lim[t].xn; d.on = a[t].on; n[t] = 0;
        }
        ck(cudaMemsetAsync(d_cnt, 0, 4, st), "zero"); hd_draw_kernel<<<dim3(m.M / 8192, T), 256, 0, st>>>(Y, err[V == 3], d_dr, base, m.M, d_cnt, d_list, CAP);
        ck(cudaMemcpyAsync(h_cnt, d_cnt, 4, cudaMemcpyDeviceToHost, st), "count"); ck(cudaStreamSynchronize(st), "wait"); const uint32_t c = looked = h_cnt[0]; if (c > CAP) return false; if (!c) return true;
        hd_rows_kernel<<<static_cast<int>(c), 128, 0, st>>>(m, X, d_list, nullptr, d_val); ck(cudaMemcpyAsync(h_list, d_list, c * 4, cudaMemcpyDeviceToHost, st), "list"); ck(cudaGetLastError(), "draw"); ck(cudaStreamSynchronize(st), "wait");
        float top[256], race[256]; for (int t = 0; t < T; t++) top[t] = need[t], race[t] = h_dr[t].race;
        static std::vector<float> g; g.resize(c);
        for (uint32_t i = 0; i < c; i++) { const int t = h_list[i] >> 17, r = h_list[i] & 0x1ffffu; const float lo = h_val[i] - slack(r, t); top[t] = std::max(top[t], lo); if (a[t].on) { g[i] = static_cast<float>(a[t].temp * gumbel(a[t].h, base + r)); if (lo >= sure[t]) race[t] = std::max(race[t], lo + g[i] - (1e-3f * a[t].temp + 1e-4f)); } }
        int k = 0;
        for (uint32_t i = 0; i < c; i++) { const int t = h_list[i] >> 17, r = h_list[i] & 0x1ffffu; const float hi = h_val[i] + slack(r, t); if (hi >= top[t] || (a[t].on && hi >= h_dr[t].low && hi + g[i] >= race[t])) { if (n[t] == DRAW_CAP || k == CAP3) return false; out[t * DRAW_CAP + n[t]++] = Cand{r, 0.0f}; k++; } }
        k = 0; for (int t = 0; t < T; t++) for (int i = 0; i < n[t]; i++) h_l3[k++] = static_cast<uint32_t>(t) << 17 | static_cast<uint32_t>(out[t * DRAW_CAP + i].row); if (!k) return true;
        hd_canon_kernel<<<(k + 3) / 4, 128, 0, st>>>(m, X, d_l3, k, d_v3); ck(cudaGetLastError(), "draw 3"); ck(cudaStreamSynchronize(st), "wait");
        k = 0; for (int t = 0; t < T; t++) for (int i = 0; i < n[t]; i++) out[t * DRAW_CAP + i].v = h_v3[k++]; return true;
    }
    float slack(int r, int t) const { return (R_CANON + R_PLAIN) * wn[r] * h_lim[t].xn; }
};
}  // namespace nc422
