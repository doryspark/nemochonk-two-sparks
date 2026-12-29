#pragma once
// Output layer for DRAFT tokens only. A draft is a proposal: the main model always checks it with its complete output layer, so a miss here costs
// speed, never correctness. First pass: logits of a rank-k approximation (W A)(B h) of the output layer. Second pass: the exact weights of the best rows.
//   A [5632][k], B [k][5632] come from a file made offline (study/head); W A is computed at load time from the verified weights.
#include "c12_format.hpp"
#include "canon.hpp"
namespace nc422 {
static int dh_want = 32;      // R09: wanted candidates; each costs the reading of 8 rows (one of 16 that share their words), study switch /dev/shm/nc422_draft_cand
static constexpr int DH_CAP = 128, DH_GRP = 2048, DH_ROWS = 131072;      // candidate slots, groups of 64 rows

// grid (64, T), 256 threads: best first-pass logit of every group of 64 rows
__global__ void dh_group_kernel(const float* __restrict__ y, float* __restrict__ gm) {
    const int g = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 4, lane = threadIdx.x & 31; const float* p = y + static_cast<size_t>(blockIdx.y) * DH_ROWS;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float m = fmaxf(p[(g + i) * 64 + lane], p[(g + i) * 64 + 32 + lane]);
        #pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) gm[static_cast<size_t>(blockIdx.y) * DH_GRP + g + i] = m;
    }
}
// grid T, 256 threads: threshold = want-th largest group maximum, found bit by bit
__global__ void dh_thresh_kernel(const float* __restrict__ gm, float* __restrict__ thr, int32_t* __restrict__ cnt, int want) {
    const int t = blockIdx.x; __shared__ int32_t s_n[8]; __shared__ uint32_t s_lo; uint32_t v[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) { const int b = __float_as_int(gm[static_cast<size_t>(t) * DH_GRP + threadIdx.x * 8 + i]); v[i] = b < 0 ? ~static_cast<uint32_t>(b) : static_cast<uint32_t>(b) | 0x80000000u; }
    uint32_t lo = 0;
    for (int bit = 31; bit >= 8; bit--) {
        const uint32_t c = lo | (1u << bit); int n = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) n += v[i] >= c;
        #pragma unroll
        for (int o = 16; o; o >>= 1) n += __shfl_xor_sync(0xffffffffu, n, o);
        if ((threadIdx.x & 31) == 0) s_n[threadIdx.x >> 5] = n;
        __syncthreads();
        if (threadIdx.x == 0) { int a = 0; for (int i = 0; i < 8; i++) a += s_n[i]; s_lo = a >= want ? c : lo; }
        __syncthreads();
        lo = s_lo;
        __syncthreads();
    }
    if (threadIdx.x == 0) { const uint32_t b = lo & 0x80000000u ? lo & 0x7fffffffu : ~lo; thr[t] = __int_as_float(static_cast<int>(b)); cnt[t] = 0; }
}
// grid (64, T), 256 threads
__global__ void dh_pick_kernel(const float* __restrict__ y, const float* __restrict__ thr, int32_t* __restrict__ cnt, int32_t* __restrict__ cand) {
    const int t = blockIdx.y; const float th = thr[t]; const float* p = y + static_cast<size_t>(t) * DH_ROWS;
    for (int i = blockIdx.x * 2048 + threadIdx.x; i < (blockIdx.x + 1) * 2048; i += 256) if (p[i] >= th) { const int k = atomicAdd(cnt + t, 1); if (k < DH_CAP) cand[t * DH_CAP + k] = i; }
}
// exact logit of one row for one token. grid (DH_CAP, T), 128 threads
__global__ void dh_exact_kernel(const canon::C12Mat m, const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ cnt, const int32_t* __restrict__ cand, float* __restrict__ val) {
    const int t = blockIdx.y, c = blockIdx.x;
    if (c >= cnt[t]) { if (threadIdx.x == 0) val[t * DH_CAP + c] = -INFINITY; return; }
    const int r = cand[t * DH_CAP + c], tr = r >> 4, rr = r & 15; const uint32_t* row = m.q + static_cast<size_t>(tr) * m.stride_w; const uint8_t* rb = m.base + static_cast<size_t>(tr) * (m.K >> 6);
    const __nv_bfloat16* h = x + static_cast<size_t>(t) * m.K; float s = 0.0f;
    for (int k = threadIdx.x; k < m.K; k += 128) {
        const int ct = k >> 4, kk = k & 15, lane = (rr & 7) * 4 + (kk >> 2), reg = (rr >> 3) + (kk & 2), hi = kk & 1; uint32_t v;
        if (ct >= m.C12) v = (row[m.C12 * 96 + (ct - m.C12) * 128 + reg * 32 + lane] >> (16 * hi)) & 0xffffu;
        else {
            const uint32_t* q = row + ct * 96; const uint32_t w = q[(reg >> 1) * 32 + lane], sm = (((reg & 1) ? (w >> 8) | (w << 24) : w) >> (16 * hi)) & 0x807fu, cd = (q[64 + lane] >> (reg * 4 + hi * 16)) & 15u;
            v = cd ? sm | (((rb[k >> 6] & 127u) + cd) << 7) : 0u;
        }
        s += __int_as_float(static_cast<int>(v << 16)) * __bfloat162float(h[k]);
    }
    if (m.rsc) s *= m.rsc[r];
    for (uint32_t o = m.ooff[r] + threadIdx.x; o < m.ooff[r + 1]; o += 128) { const uint32_t e = m.oent[o]; s += __int_as_float(static_cast<int>(e << 16)) * __bfloat162float(h[e >> 16]); }
    #pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    __shared__ float s_s[4];
    if ((threadIdx.x & 31) == 0) s_s[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) val[t * DH_CAP + c] = s_s[0] + s_s[1] + s_s[2] + s_s[3];
}
struct DraftHead {
    int k = 0; bool half = false; canon::C12Mat A, B;      // half: A from 6 of 12 bits per weight (canon::rough)
    __nv_bfloat16* d_p = nullptr; float *d_gm = nullptr, *d_thr = nullptr, *d_val = nullptr; int32_t *d_cnt = nullptr, *d_cand = nullptr;
    int32_t* h_cand = nullptr; float* h_val = nullptr;
    bool on() const { return k > 0; }
    static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::fprintf(stderr, "[draft head] %s: %s\n", w, cudaGetErrorString(e)); std::exit(2); } }
    void alloc(int k_, int maxT) {
        ck(cudaMalloc(&d_p, static_cast<size_t>(maxT) * k_ * 2), "p"); ck(cudaMalloc(&d_gm, static_cast<size_t>(maxT) * DH_GRP * 4), "gm"); ck(cudaMalloc(&d_thr, maxT * 4), "thr"); ck(cudaMalloc(&d_cnt, maxT * 4), "cnt");
        ck(cudaMalloc(&d_val, static_cast<size_t>(maxT) * DH_CAP * 4), "val"); ck(cudaMalloc(&d_cand, static_cast<size_t>(maxT) * DH_CAP * 4), "cand");
        ck(cudaMallocHost(&h_val, static_cast<size_t>(maxT) * DH_CAP * 4), "hv"); ck(cudaMallocHost(&h_cand, static_cast<size_t>(maxT) * DH_CAP * 4), "hc"); k = k_;
    }
    // best local row and its exact logit for each of T hidden vectors; y: scratch [T][131072]
    void run(const canon::C12Mat& W, const __nv_bfloat16* x, int T, float* y, int32_t* id, float* val) {
        canon::cgemm({{&B, d_p, false}}, x, T); if (half) canon::rough(A, y, d_p, T); else canon::cgemm({{&A, y, true}}, d_p, T);
        dh_group_kernel<<<dim3(64, T), 256, 0, mst::main_st>>>(y, d_gm); dh_thresh_kernel<<<T, 256, 0, mst::main_st>>>(d_gm, d_thr, d_cnt, dh_want); dh_pick_kernel<<<dim3(64, T), 256, 0, mst::main_st>>>(y, d_thr, d_cnt, d_cand);
        if (canon::head_mat()) canon::head_cand(x, T, DH_CAP, d_cnt, d_cand, d_val); else dh_exact_kernel<<<dim3(DH_CAP, T), 128, 0, mst::main_st>>>(W, x, d_cnt, d_cand, d_val);
        ck(cudaGetLastError(), "launch");
        ck(cudaMemcpyAsync(h_val, d_val, static_cast<size_t>(T) * DH_CAP * 4, cudaMemcpyDeviceToHost, mst::main_st), "dv"); ck(cudaMemcpy(h_cand, d_cand, static_cast<size_t>(T) * DH_CAP * 4, cudaMemcpyDeviceToHost), "dc");
        for (int t = 0; t < T; t++) {
            id[t] = 0; val[t] = -INFINITY;
            for (int c = 0; c < DH_CAP; c++) { const float v = h_val[t * DH_CAP + c]; const int r = h_cand[t * DH_CAP + c]; if (v > val[t] || (v == val[t] && v > -INFINITY && r < id[t])) { val[t] = v; id[t] = r; } }
        }
    }
};
}  // namespace nc422
