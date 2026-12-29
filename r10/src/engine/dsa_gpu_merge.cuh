#pragma once
// R07 V7.13: exact global Top-2048 merge on the GPU, reading both nodes' candidate rows straight from the mapped RDMA slots.
// Same order as the CPU merge (higher score, then lower position) and same output (this node's survivors, ascending local ids).
// The cut is found by 11-bit histogram refinement of the unique 64-bit key (score order, inverted position), so ties need no special case.
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>
#include "cp2_kernels.cuh"

namespace nc422 {
static constexpr int GM_MAX_LOCAL = 131072;                 // local keys covered by the 16 KiB shared bitmap (256K global tokens)
__device__ __forceinline__ uint32_t gm_ord(float f) {
    uint32_t u = __float_as_uint(f); if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// block.x = token t, all tokens have n_pos = start_pos + t + 1 > DSA_TOPK. 256 threads.
__global__ void dsa_gpu_merge_kernel(const Cp2ScorePos* __restrict__ mine_all, const Cp2ScorePos* __restrict__ peer_all, int start_pos, int rank,
                                     int32_t* __restrict__ ids_all, int32_t* __restrict__ n_sel_all) {
    const int t = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, n_pos = start_pos + t + 1;
    const int l0 = (n_pos + 1) / 2, l1 = n_pos / 2, n_local = rank == 0 ? l0 : l1;
    const int nm = min(n_local, DSA_TOPK), np = min(rank == 0 ? l1 : l0, DSA_TOPK);
    const Cp2ScorePos* mine = mine_all + static_cast<size_t>(t) * DSA_TOPK;
    const Cp2ScorePos* peer = peer_all + static_cast<size_t>(t) * DSA_TOPK;
    __shared__ uint32_t s_h[2048], s_bits[GM_MAX_LOCAL / 32], s_w[8], s_x[8];
    __shared__ uint64_t s_prefix; __shared__ int s_need, s_done;

    uint32_t om[8], op[8], lo = 0xffffffffu, hi = 0u; int gm[8], gp[8];                 // each thread owns 8 + 8 candidates
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int j = i * 256 + tid;
        gm[i] = gp[i] = -1; om[i] = op[i] = 0u;
        if (j < nm) { const Cp2ScorePos c = mine[j]; om[i] = gm_ord(c.score); gm[i] = c.global_pos; lo = min(lo, om[i]); hi = max(hi, om[i]); }
        if (j < np) { const Cp2ScorePos c = peer[j]; op[i] = gm_ord(c.score); gp[i] = c.global_pos; lo = min(lo, op[i]); hi = max(hi, op[i]); }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) { lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, off)); hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, off)); }
    if (lane == 0) { s_w[wid] = lo; s_x[wid] = hi; }
    if (tid == 0) { s_prefix = 0; s_need = DSA_TOPK; s_done = 0; }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; i++) { lo = min(lo, s_w[i]); hi = max(hi, s_x[i]); }
    auto key = [lo](uint32_t o, int p) { return (static_cast<uint64_t>(o - lo) << 32) | (0xffffffffu - static_cast<uint32_t>(p)); };

    int s = 64 - __clz(hi - lo);                            // significant key bits = 32 + bits(hi - lo)
    uint64_t thr = 0;
    while (true) {
        const int s2 = max(0, s - 11); const uint32_t mask = (1u << (s - s2)) - 1u;
        for (int i = tid; i < 2048; i += 256) s_h[i] = 0u;
        const uint64_t prefix = s_prefix;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (gm[i] >= 0) { const uint64_t k = key(om[i], gm[i]); if ((s >= 64 ? 0 : (k >> s)) == prefix) atomicAdd(&s_h[static_cast<uint32_t>(k >> s2) & mask], 1u); }
            if (gp[i] >= 0) { const uint64_t k = key(op[i], gp[i]); if ((s >= 64 ? 0 : (k >> s)) == prefix) atomicAdd(&s_h[static_cast<uint32_t>(k >> s2) & mask], 1u); }
        }
        __syncthreads();
        if (tid == 0) {
            int need = s_need, b = static_cast<int>(mask);
            while (static_cast<int>(s_h[b]) < need) need -= static_cast<int>(s_h[b--]);
            s_done = static_cast<int>(s_h[b]) == need; s_need = need; s_prefix = (prefix << (s - s2)) | static_cast<uint64_t>(b);
        }
        __syncthreads();
        thr = s_prefix << s2; const int done = s_done;
        __syncthreads();                                    // everyone has read the shared cells before the next round rewrites them
        s = s2;
        if (done) break;
    }

    const int nw = (n_local + 31) >> 5;
    for (int i = tid; i < nw; i += 256) s_bits[i] = 0u;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; i++) if (gm[i] >= 0 && key(om[i], gm[i]) >= thr) atomicOr(&s_bits[gm[i] >> 6], 1u << ((gm[i] >> 1) & 31));
    __syncthreads();
    const int per = (nw + 255) >> 8, w0 = tid * per, w1 = min(nw, w0 + per);            // contiguous words -> ascending ids
    uint32_t c = 0;
    for (int w = w0; w < w1; w++) c += __popc(s_bits[w]);
    uint32_t inc = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const uint32_t v = __shfl_up_sync(0xffffffffu, inc, off); if (lane >= off) inc += v; }
    if (lane == 31) s_w[wid] = inc;
    __syncthreads();
    uint32_t o = inc - c, tot = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) { if (i < wid) o += s_w[i]; tot += s_w[i]; }
    int32_t* ids = ids_all + static_cast<size_t>(t) * DSA_TOPK;
    for (int w = w0; w < w1; w++) for (uint32_t b = s_bits[w]; b; b &= b - 1u) ids[o++] = w * 32 + __ffs(b) - 1;
    if (tid == 0) n_sel_all[t] = static_cast<int>(tot);
}
}  // namespace nc422
