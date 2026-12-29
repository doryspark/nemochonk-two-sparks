#pragma once
// R07 Phase 1: Batched / Query-Tiled DSA Prefill & Attention Kernels for Blackwell sm_121a.
// - Bit-for-bit identical FP8 E4M3 KV & Indexer quantization (batched over T tokens).
// - Query-tiled FP8 Tensor Core Indexer (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32)
//   sharing every paged IK row across 32 queries, with strict per-query causal boundary n_keys[q].
// - Batched 2-pass Radix Top-2048 selector with exact tie-breaking (score > other || (score == other && idx < other_idx))
//   and overflow-proof finalize_threshold (>16,384 ties/near-ties).
// - Multi-head fused BF16 Tensor Core Flash-MQA (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32)
//   loading each FP8 KV row ONCE for all 32 Q heads (sharded) or 16 Q heads (replicated),
//   exploiting exact power-of-2 FP8->BF16 dequantization (zero K/V rounding loss).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <climits>
#include "kernels_v4.cuh"
#include "cp2_kernels.cuh"

namespace nc422 {

static constexpr int DSA_BATCH_QB = 64;            // Max queries per batched indexer/Top-K sub-batch
static constexpr size_t DSA_IDX_SCORES_POOL_FLOATS = 4u << 20;  // 16 MiB fixed score pool (safe up to 1M ctx!)

struct DsaBatchedScratch {
    // Quantized IQ batch: [MAX_CHUNK, 1024] FP8 + [MAX_CHUNK, 8] FP32 scales (~528 KiB for MAX_CHUNK=512)
    uint8_t* iq_fp8_batch = nullptr;
    float* iq_scales_batch = nullptr;
    int max_chunk_cap = 0;

    // Query-group batched Indexer + Top-K workspace (~19.5 MiB fixed!)
    float* idx_scores_pool = nullptr;    // [DSA_IDX_SCORES_POOL_FLOATS] (16 MiB)
    uint32_t* hist1_batch = nullptr;     // [DSA_BATCH_QB * 4096] (512 KiB)
    uint32_t* hist2_batch = nullptr;     // [DSA_BATCH_QB * 4096] (512 KiB)
    TopKMeta* meta_batch = nullptr;      // [DSA_BATCH_QB]
    int32_t* topk_ids_batch = nullptr;   // [DSA_BATCH_QB * DSA_TOPK] (256 KiB)
    int32_t* eq_ids_batch = nullptr;     // [DSA_BATCH_QB * 16384] (2 MiB)
    int32_t* d_q_t_idx = nullptr;        // [MAX_CHUNK]
    int32_t* d_q_n_keys = nullptr;       // [MAX_CHUNK]
    int32_t* d_q_out_slot = nullptr;     // [MAX_CHUNK] (slot in tk_tx_dev for sharded)

    // Per-token metadata for batched MQA (up to max_chunk_cap tokens)
    int32_t* d_mqa_n_sel = nullptr;      // [MAX_CHUNK]
    int32_t* d_rep_topk_all = nullptr;   // [MAX_CHUNK * DSA_TOPK] (4 MiB for 512, replicated mode only!)

    // Host pinned staging for small metadata vectors (sized to max_chunk -> zero async race!)
    int32_t* h_q_t_idx = nullptr;
    int32_t* h_q_n_keys = nullptr;
    int32_t* h_q_out_slot = nullptr;
    int32_t* h_mqa_n_sel = nullptr;

    void init(int max_chunk, bool alloc_rep_topk) {
        max_chunk_cap = max_chunk;
        auto ck = [](cudaError_t e, const char* m) {
            if (e != cudaSuccess) {
                std::fprintf(stderr, "[DsaBatchedScratch] CUDA %s: %s\n", m, cudaGetErrorString(e));
                std::exit(2);
            }
        };
        ck(cudaMalloc(&iq_fp8_batch, static_cast<size_t>(max_chunk) * 1024), "iq_fp8_b");
        ck(cudaMalloc(&iq_scales_batch, static_cast<size_t>(max_chunk) * 8 * sizeof(float)), "iq_sc_b");
        ck(cudaMalloc(&idx_scores_pool, DSA_IDX_SCORES_POOL_FLOATS * sizeof(float)), "idx_pool");
        ck(cudaMalloc(&hist1_batch, static_cast<size_t>(DSA_BATCH_QB) * 4096 * sizeof(uint32_t)), "h1_b");
        ck(cudaMalloc(&hist2_batch, static_cast<size_t>(DSA_BATCH_QB) * 4096 * sizeof(uint32_t)), "h2_b");
        ck(cudaMalloc(&meta_batch, static_cast<size_t>(DSA_BATCH_QB) * sizeof(TopKMeta)), "meta_b");
        ck(cudaMalloc(&topk_ids_batch, static_cast<size_t>(DSA_BATCH_QB) * DSA_TOPK * sizeof(int32_t)), "tk_b");
        ck(cudaMalloc(&eq_ids_batch, static_cast<size_t>(DSA_BATCH_QB) * 16384 * sizeof(int32_t)), "eq_b");
        ck(cudaMalloc(&d_q_t_idx, static_cast<size_t>(max_chunk) * sizeof(int32_t)), "qt");
        ck(cudaMalloc(&d_q_n_keys, static_cast<size_t>(max_chunk) * sizeof(int32_t)), "qnk");
        ck(cudaMalloc(&d_q_out_slot, static_cast<size_t>(max_chunk) * sizeof(int32_t)), "qos");
        ck(cudaMalloc(&d_mqa_n_sel, static_cast<size_t>(max_chunk) * sizeof(int32_t)), "mqa_nsel");
        if (alloc_rep_topk) {
            ck(cudaMalloc(&d_rep_topk_all, static_cast<size_t>(max_chunk) * DSA_TOPK * sizeof(int32_t)), "rep_tk");
        }
        ck(cudaMallocHost(&h_q_t_idx, static_cast<size_t>(max_chunk) * sizeof(int32_t)), "hqt");
        ck(cudaMallocHost(&h_q_n_keys, static_cast<size_t>(max_chunk) * sizeof(int32_t)), "hqnk");
        ck(cudaMallocHost(&h_q_out_slot, static_cast<size_t>(max_chunk) * sizeof(int32_t)), "hqos");
        ck(cudaMallocHost(&h_mqa_n_sel, static_cast<size_t>(max_chunk) * sizeof(int32_t)), "hmqa");
    }

    void destroy() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto ch = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        cf(iq_fp8_batch); cf(iq_scales_batch); cf(idx_scores_pool);
        cf(hist1_batch); cf(hist2_batch); cf(meta_batch); cf(topk_ids_batch); cf(eq_ids_batch);
        cf(d_q_t_idx); cf(d_q_n_keys); cf(d_q_out_slot); cf(d_mqa_n_sel); cf(d_rep_topk_all);
        ch(h_q_t_idx); ch(h_q_n_keys); ch(h_q_out_slot); ch(h_mqa_n_sel);
    }
};

// ============================================================================
// 1. Batched FP8 Quantize + KV/Idx Write (ONE launch for all T tokens!)
// ============================================================================
template <bool SHARDED, int PAGE_SHIFT, int PAGE_MASK>
__global__ void dsa_quantize_paged_batched_kernel(
    const __nv_bfloat16* __restrict__ k_all,
    const __nv_bfloat16* __restrict__ v_all,
    const __nv_bfloat16* __restrict__ iq_all,
    const __nv_bfloat16* __restrict__ ik_all,
    uint8_t* const* __restrict__ kv_pages,
    uint8_t* const* __restrict__ idx_pages,
    uint8_t* __restrict__ iq_fp8_batch,
    float* __restrict__ iq_scales_batch,
    int start_pos, int rank) {
    const int bid = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = start_pos + t;

    if constexpr (SHARDED) {
        const bool write_local = ((pos & 1) == rank);
        if (!write_local && bid < 5) return;
    }

    const __nv_bfloat16* k = k_all + static_cast<size_t>(t) * 256;
    const __nv_bfloat16* v = v_all + static_cast<size_t>(t) * 256;
    const __nv_bfloat16* iq = iq_all + static_cast<size_t>(t) * 1024;
    const __nv_bfloat16* ik = ik_all + static_cast<size_t>(t) * 128;

    float val = 0.0f, floor_val = 0.0f;
    if (bid < 2) val = __bfloat162float(k[bid * 128 + tid]);
    else if (bid < 4) val = __bfloat162float(v[(bid - 2) * 128 + tid]);
    else if (bid == 4) { val = __bfloat162float(ik[tid]); floor_val = 0.0f; }
    else { val = __bfloat162float(iq[(bid - 5) * 128 + tid]); floor_val = 0.0f; }

    __shared__ float smax[4];
    float am = cp2_warp_max(fabsf(val));
    if ((tid & 31) == 0) smax[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) smax[0] = cp2_ceil_pow2_scale(fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3])), floor_val);
    __syncthreads();
    float sc = smax[0];
    uint8_t q8 = cp2_f32_to_fp8(sc > 0.0f ? (val / sc) : 0.0f);

    const int lpos = SHARDED ? (pos >> 1) : pos;
    if (bid < 4) {
        uint8_t* row = kv_pages[lpos >> PAGE_SHIFT] + static_cast<size_t>(lpos & PAGE_MASK) * DSA_KV_ROW_BYTES;
        row[bid * 128 + tid] = q8;
        if (tid == 0) reinterpret_cast<float*>(row + 512)[bid] = sc;
    } else if (bid == 4) {
        uint8_t* row = idx_pages[lpos >> PAGE_SHIFT] + static_cast<size_t>(lpos & PAGE_MASK) * DSA_IDX_ROW_BYTES;
        row[tid] = q8;
        if (tid == 0) *reinterpret_cast<float*>(row + 128) = sc;
    } else {
        iq_fp8_batch[static_cast<size_t>(t) * 1024 + (bid - 5) * 128 + tid] = q8;
        if (tid == 0) iq_scales_batch[static_cast<size_t>(t) * 8 + (bid - 5)] = sc;
    }
}

// ============================================================================
// 2. Query-Tiled FP8 Tensor Core Indexer Scores (32 queries share every IK load!)
// ============================================================================
template <int PAGE_SHIFT, int PAGE_MASK>
__global__ void dsa_index_scores_tiled_fp8tc_kernel(
    const uint8_t* __restrict__ iq_fp8_batch,
    const float* __restrict__ iq_scales_batch,
    const __nv_bfloat16* __restrict__ iw_all,
    uint8_t* const* __restrict__ idx_pages,
    const int32_t* __restrict__ q_t_idx,
    const int32_t* __restrict__ q_n_keys,
    int qb, int max_n_keys, int score_stride,
    float* __restrict__ scores_batch) {

    const int bm = blockIdx.y * 32;
    const int bn = blockIdx.x * 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int th = lane & 3;
    const int wm = wid >> 1;   // 0..1 -> 16 queries each
    const int wn = wid & 1;    // 0..1 -> 16 keys each (2 x m16n8)

    __shared__ uint32_t s_K[32][33];   // 32 keys x 128 FP8 bytes (+1 pad -> zero bank conflicts!)
    __shared__ float    s_ik_sc[32];
    __shared__ uint32_t s_Q[32][33];   // 32 queries x 128 FP8 bytes (+1 pad -> zero bank conflicts!)
    __shared__ float    s_sw[32][8];   // 32 queries x 8 effective weights = 1 KB

    // Load 32 IK rows ONCE into shared memory (each warp loads 8 rows, coalesced 128B/row!)
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int kl = wid * 8 + r;
        int p = bn + kl;
        if (p < max_n_keys) {
            const uint8_t* ik_row = idx_pages[p >> PAGE_SHIFT] + static_cast<size_t>(p & PAGE_MASK) * DSA_IDX_ROW_BYTES;
            s_K[kl][lane] = reinterpret_cast<const uint32_t*>(ik_row)[lane];
            if (lane == 0) s_ik_sc[kl] = *reinterpret_cast<const float*>(ik_row + 128);
        } else {
            s_K[kl][lane] = 0u;
            if (lane == 0) s_ik_sc[kl] = 0.0f;
        }
    }

    // Load effective head weights sw[q_l][0..7]
    for (int idx = tid; idx < 32 * 8; idx += 128) {
        int ql = idx >> 3;
        int h = idx & 7;
        int q = bm + ql;
        if (q < qb) {
            int t = q_t_idx[q];
            s_sw[ql][h] = __bfloat162float(iw_all[static_cast<size_t>(t) * 8 + h]) * (1.0f / 32.0f) * iq_scales_batch[static_cast<size_t>(t) * 8 + h];
        } else {
            s_sw[ql][h] = 0.0f;
        }
    }
    __syncthreads();

    float total[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    for (int h = 0; h < 8; h++) {
        // Load 32 queries' head h (128 bytes/query, coalesced!)
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int ql = wid * 8 + r;
            int q = bm + ql;
            if (q < qb) {
                int t = q_t_idx[q];
                const uint32_t* q_ptr = reinterpret_cast<const uint32_t*>(iq_fp8_batch + static_cast<size_t>(t) * 1024 + h * 128);
                s_Q[ql][lane] = q_ptr[lane];
            } else {
                s_Q[ql][lane] = 0u;
            }
        }
        __syncthreads();

        float d[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const int r0 = wm * 16 + g;
        const int r1 = r0 + 8;

        #pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            uint32_t a0 = s_Q[r0][ks * 8 + th];
            uint32_t a1 = s_Q[r1][ks * 8 + th];
            uint32_t a2 = s_Q[r0][ks * 8 + 4 + th];
            uint32_t a3 = s_Q[r1][ks * 8 + 4 + th];
            #pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                int c = wn * 16 + nt * 8 + g;
                uint32_t b0 = s_K[c][ks * 8 + th];
                uint32_t b1 = s_K[c][ks * 8 + 4 + th];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(d[nt][0]), "+f"(d[nt][1]), "+f"(d[nt][2]), "+f"(d[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }

        const float sw0 = s_sw[r0][h];
        const float sw1 = s_sw[r1][h];
        #pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            total[nt][0] += fmaxf(d[nt][0], 0.0f) * sw0;
            total[nt][1] += fmaxf(d[nt][1], 0.0f) * sw0;
            total[nt][2] += fmaxf(d[nt][2], 0.0f) * sw1;
            total[nt][3] += fmaxf(d[nt][3], 0.0f) * sw1;
        }
        __syncthreads();
    }

    const int q0 = bm + wm * 16 + g;
    const int q1 = q0 + 8;
    const int nk0 = (q0 < qb) ? q_n_keys[q0] : 0;
    const int nk1 = (q1 < qb) ? q_n_keys[q1] : 0;

    #pragma unroll
    for (int nt = 0; nt < 2; nt++) {
        const int kl0 = wn * 16 + nt * 8 + th * 2;
        const int kl1 = kl0 + 1;
        const int p0 = bn + kl0;
        const int p1 = bn + kl1;
        const float sc0 = s_ik_sc[kl0];
        const float sc1 = s_ik_sc[kl1];
        if (q0 < qb) {
            if (p0 < nk0) scores_batch[static_cast<size_t>(q0) * score_stride + p0] = total[nt][0] * sc0;
            if (p1 < nk0) scores_batch[static_cast<size_t>(q0) * score_stride + p1] = total[nt][1] * sc1;
        }
        if (q1 < qb) {
            if (p0 < nk1) scores_batch[static_cast<size_t>(q1) * score_stride + p0] = total[nt][2] * sc0;
            if (p1 < nk1) scores_batch[static_cast<size_t>(q1) * score_stride + p1] = total[nt][3] * sc1;
        }
    }
}

// ============================================================================
// 3. Batched Exact 2-Pass Radix Top-2048 Selector (handles n_q <= 2048 & overflow!)
// ============================================================================
__global__ void dsa_topk_batched_hist12_kernel(
    const float* __restrict__ scores_batch, int score_stride,
    const int32_t* __restrict__ q_n_keys,
    uint32_t* __restrict__ hist1_batch,
    int32_t* __restrict__ topk_ids_batch) {
    const int q = blockIdx.y;
    const int n = q_n_keys[q];
    if (n <= DSA_TOPK) {
        if (blockIdx.x == 0) {
            int32_t* out = topk_ids_batch + static_cast<size_t>(q) * DSA_TOPK;
            for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = i;
        }
        return;
    }
    const float* s = scores_batch + static_cast<size_t>(q) * score_stride;
    uint32_t* h = hist1_batch + static_cast<size_t>(q) * 4096;
    __shared__ uint32_t sh[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        atomicAdd(&sh[cp2_f2ord(s[i]) >> 20], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        if (sh[i]) atomicAdd(&h[i], sh[i]);
    }
}

// Largest bin b (from the top) where the count of the bins above b plus h[b] reaches need; acc = count above b; -1 if never. 128 threads, result valid on thread 0.
__device__ __forceinline__ int dsa_find_bin(const uint32_t* h, uint32_t need, uint32_t* s_c, uint32_t& acc) {
    uint32_t c = 0;
    #pragma unroll
    for (int i = 0; i < 32; i++) c += h[threadIdx.x * 32 + i];
    s_c[threadIdx.x] = c;
    __syncthreads();
    acc = 0;
    if (threadIdx.x != 0) return -1;
    int g = 127;
    while (g >= 0 && acc + s_c[g] < need) acc += s_c[g--];
    if (g < 0) return -1;
    for (int b = g * 32 + 31; b >= g * 32; b--) { if (acc + h[b] >= need) return b; acc += h[b]; }
    return -1;
}
__global__ void dsa_topk_batched_find12_kernel(
    const int32_t* __restrict__ q_n_keys,
    const uint32_t* __restrict__ hist1_batch,
    TopKMeta* __restrict__ meta_batch) {
    const int q = blockIdx.x;
    if (q_n_keys[q] <= DSA_TOPK) return;
    __shared__ uint32_t s_c[128]; uint32_t acc;
    const int b = dsa_find_bin(hist1_batch + static_cast<size_t>(q) * 4096, DSA_TOPK, s_c, acc);
    if (threadIdx.x != 0) return;
    TopKMeta* m = meta_batch + q;
    m->thresh_bin12 = b < 0 ? 0u : static_cast<uint32_t>(b); m->gt_count = b < 0 ? 0u : acc; m->out_cnt = 0; m->eq_cnt = 0;
}

// position in the output list for every lane with sel set; one atomic per warp
__device__ __forceinline__ uint32_t dsa_take(uint32_t* cnt, bool sel) {
    const uint32_t m = __ballot_sync(0xffffffffu, sel); if (!m) return 0;
    const int first = __ffs(m) - 1, lane = threadIdx.x & 31; uint32_t p = 0;
    if (lane == first) p = atomicAdd(cnt, static_cast<uint32_t>(__popc(m)));
    return __shfl_sync(0xffffffffu, p, first) + __popc(m & ((1u << lane) - 1u));
}

__global__ void dsa_topk_batched_hist24_kernel(
    const float* __restrict__ scores_batch, int score_stride,
    const int32_t* __restrict__ q_n_keys,
    TopKMeta* __restrict__ meta_batch,
    uint32_t* __restrict__ hist2_batch,
    int32_t* __restrict__ topk_ids_batch) {
    const int q = blockIdx.y;
    const int n = q_n_keys[q];
    if (n <= DSA_TOPK) return;
    const float* s = scores_batch + static_cast<size_t>(q) * score_stride;
    TopKMeta* m = meta_batch + q;
    uint32_t* h2 = hist2_batch + static_cast<size_t>(q) * 4096;
    int32_t* out = topk_ids_batch + static_cast<size_t>(q) * DSA_TOPK;
    const uint32_t tb12 = m->thresh_bin12;

    __shared__ uint32_t sh[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i - lane < n; i += gridDim.x * blockDim.x) {      // whole warps
        const bool in = i < n; const uint32_t o = in ? cp2_f2ord(s[i]) : 0u, b12 = o >> 20; const bool up = in && b12 > tb12;
        const uint32_t p = dsa_take(&m->out_cnt, up);
        if (up) { if (p < DSA_TOPK) out[p] = i; }
        else if (in && b12 == tb12) atomicAdd(&sh[(o >> 8) & 0xfffu], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        if (sh[i]) atomicAdd(&h2[i], sh[i]);
    }
}

__global__ void dsa_topk_batched_find24_kernel(
    const int32_t* __restrict__ q_n_keys,
    const uint32_t* __restrict__ hist2_batch,
    TopKMeta* __restrict__ meta_batch) {
    const int q = blockIdx.x;
    if (q_n_keys[q] <= DSA_TOPK) return;
    TopKMeta* m = meta_batch + q;
    __shared__ uint32_t s_c[128]; uint32_t acc;
    const int b = dsa_find_bin(hist2_batch + static_cast<size_t>(q) * 4096, DSA_TOPK - m->gt_count, s_c, acc);
    if (threadIdx.x != 0) return;
    m->thresh_bin24 = (m->thresh_bin12 << 12) | (b < 0 ? 0u : static_cast<uint32_t>(b)); m->gt24_count = m->gt_count + (b < 0 ? 0u : acc);
}

__global__ void dsa_topk_batched_col24_kernel(
    const float* __restrict__ scores_batch, int score_stride,
    const int32_t* __restrict__ q_n_keys,
    TopKMeta* __restrict__ meta_batch,
    int32_t* __restrict__ topk_ids_batch,
    int32_t* __restrict__ eq_ids_batch, int max_eq) {
    const int q = blockIdx.y;
    const int n = q_n_keys[q];
    if (n <= DSA_TOPK) return;
    const float* s = scores_batch + static_cast<size_t>(q) * score_stride;
    TopKMeta* m = meta_batch + q;
    int32_t* out = topk_ids_batch + static_cast<size_t>(q) * DSA_TOPK;
    int32_t* eq = eq_ids_batch + static_cast<size_t>(q) * max_eq;
    const uint32_t tb12 = m->thresh_bin12, tb24 = m->thresh_bin24;
    const int lane = threadIdx.x & 31;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i - lane < n; i += gridDim.x * blockDim.x) {
        const bool in = i < n; const uint32_t o = in ? cp2_f2ord(s[i]) : 0u; const bool eq12 = in && (o >> 20) == tb12, up = eq12 && (o >> 8) > tb24;
        const uint32_t p = dsa_take(&m->out_cnt, up);
        if (eq12) {
            uint32_t b24 = o >> 8;
            if (up) {
                if (p < DSA_TOPK) out[p] = i;
            } else if (b24 == tb24) {
                uint32_t ep = atomicAdd(&m->eq_cnt, 1u);
                if (static_cast<int>(ep) < max_eq) eq[ep] = i;
            }
        }
    }
}

__global__ void dsa_topk_batched_finalize_kernel(
    const float* __restrict__ scores_batch, int score_stride,
    const int32_t* __restrict__ q_n_keys,
    TopKMeta* __restrict__ meta_batch,
    int32_t* __restrict__ topk_ids_batch,
    int32_t* __restrict__ eq_ids_batch, int max_eq) {
    const int q = blockIdx.x;
    const int n_local = q_n_keys[q];
    if (n_local <= DSA_TOPK) return;

    const float* s = scores_batch + static_cast<size_t>(q) * score_stride;
    TopKMeta* m = meta_batch + q;
    int32_t* out = topk_ids_batch + static_cast<size_t>(q) * DSA_TOPK;
    int32_t* eq = eq_ids_batch + static_cast<size_t>(q) * max_eq;

    int need = DSA_TOPK - static_cast<int>(m->out_cnt);
    if (need <= 0) return;
    const uint32_t tb24 = m->thresh_bin24;
    const bool overflow = (static_cast<int>(m->eq_cnt) > max_eq);
    auto better = [&](int a, int b) { float sa = s[a], sb = s[b]; return (sa > sb) || (sa == sb && a < b); };
    int32_t* dst = out + m->out_cnt;
    if (!overflow && m->eq_cnt <= 2048u) {                      // place = number of better ties; every thread ranks its own ties
        __shared__ float s_v[2048]; __shared__ int32_t s_i[2048];
        const int n_eq = static_cast<int>(m->eq_cnt);
        for (int i = threadIdx.x; i < n_eq; i += blockDim.x) { const int a = eq[i]; s_i[i] = a; s_v[i] = s[a]; }
        __syncthreads();
        for (int i = threadIdx.x; i < n_eq; i += blockDim.x) {
            int r = 0; const int a = s_i[i]; const float sa = s_v[i];
            for (int k = 0; k < n_eq; k++) { const float sb = s_v[k]; r += sb > sa || (sb == sa && s_i[k] < a); }
            if (r < need) dst[r] = a;
        }
        return;
    }
    if (threadIdx.x != 0) return;
    if (!overflow) {
        int n_eq = static_cast<int>(m->eq_cnt);
        int init = min(need, n_eq);
        for (int i = 0; i < init; i++) dst[i] = eq[i];
        for (int i = init / 2 - 1; i >= 0; i--) {
            int cur = i;
            while (true) {
                int l = 2 * cur + 1, r = 2 * cur + 2, w = cur;
                if (l < init && better(dst[w], dst[l])) w = l;
                if (r < init && better(dst[w], dst[r])) w = r;
                if (w == cur) break;
                int tmp = dst[cur]; dst[cur] = dst[w]; dst[w] = tmp; cur = w;
            }
        }
        for (int i = init; i < n_eq; i++) {
            if (better(eq[i], dst[0])) {
                dst[0] = eq[i];
                int cur = 0;
                while (true) {
                    int l = 2 * cur + 1, r = 2 * cur + 2, w = cur;
                    if (l < init && better(dst[w], dst[l])) w = l;
                    if (r < init && better(dst[w], dst[r])) w = r;
                    if (w == cur) break;
                    int tmp = dst[cur]; dst[cur] = dst[w]; dst[w] = tmp; cur = w;
                }
            }
        }
    } else {
        int filled = 0;
        for (int idx = 0; idx < n_local; idx++) {
            if ((threshold_order(s[idx]) >> 8) != tb24) continue;
            if (filled < need) {
                dst[filled++] = idx;
                if (filled == need) {
                    for (int i = need / 2 - 1; i >= 0; i--) {
                        int cur = i;
                        while (true) {
                            int l = 2 * cur + 1, r = 2 * cur + 2, w = cur;
                            if (l < need && better(dst[w], dst[l])) w = l;
                            if (r < need && better(dst[w], dst[r])) w = r;
                            if (w == cur) break;
                            int tmp = dst[cur]; dst[cur] = dst[w]; dst[w] = tmp; cur = w;
                        }
                    }
                }
            } else if (better(idx, dst[0])) {
                dst[0] = idx;
                int cur = 0;
                while (true) {
                    int l = 2 * cur + 1, r = 2 * cur + 2, w = cur;
                    if (l < need && better(dst[w], dst[l])) w = l;
                    if (r < need && better(dst[w], dst[r])) w = r;
                    if (w == cur) break;
                    int tmp = dst[cur]; dst[cur] = dst[w]; dst[w] = tmp; cur = w;
                }
            }
        }
    }
}

__global__ void cp2_pack_topk_padded_batched_kernel(
    const float* __restrict__ scores_batch, int score_stride,
    const int32_t* __restrict__ topk_ids_batch,
    const int32_t* __restrict__ q_n_keys,
    const int32_t* __restrict__ q_out_slot,
    int rank, Cp2ScorePos* __restrict__ out_all) {
    const int q = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= DSA_TOPK) return;
    const int n_local = q_n_keys[q];
    const int local_k = (n_local < DSA_TOPK) ? n_local : DSA_TOPK;
    Cp2ScorePos* out_pairs = out_all + static_cast<size_t>(q_out_slot[q]) * DSA_TOPK;
    if (i < local_k) {
        const float* s = scores_batch + static_cast<size_t>(q) * score_stride;
        const int32_t* ids = topk_ids_batch + static_cast<size_t>(q) * DSA_TOPK;
        int lid = ids[i];
        out_pairs[i].score = s[lid];
        out_pairs[i].global_pos = (lid << 1) | rank;
    } else {
        out_pairs[i].score = -INFINITY;
        out_pairs[i].global_pos = INT32_MAX;
    }
}

__global__ void dsa_scatter_topk_ids_batched_kernel(
    const int32_t* __restrict__ topk_ids_batch,
    const int32_t* __restrict__ q_t_idx,
    int32_t* __restrict__ dst_all) {
    const int q = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= DSA_TOPK) return;
    int t = q_t_idx[q];
    dst_all[static_cast<size_t>(t) * DSA_TOPK + i] = topk_ids_batch[static_cast<size_t>(q) * DSA_TOPK + i];
}

static inline void dsa_launch_topk_select_batched(
    DsaBatchedScratch& bs, const int32_t* d_n_keys_sub, int qb, int max_n_keys, int score_stride, cudaStream_t stream = mst::main_st) {
    if (qb <= 0) return;
    if (max_n_keys <= DSA_TOPK) {
        dsa_topk_batched_hist12_kernel<<<dim3(1, qb), 256, 0, stream>>>(
            bs.idx_scores_pool, score_stride, d_n_keys_sub, bs.hist1_batch, bs.topk_ids_batch);
        return;
    }
    int grid = (max_n_keys + 255) / 256;
    if (grid > 64) grid = 64;
    cudaMemsetAsync(bs.hist1_batch, 0, static_cast<size_t>(qb) * 4096 * sizeof(uint32_t), stream);
    cudaMemsetAsync(bs.hist2_batch, 0, static_cast<size_t>(qb) * 4096 * sizeof(uint32_t), stream);
    dsa_topk_batched_hist12_kernel<<<dim3(grid, qb), 256, 0, stream>>>(
        bs.idx_scores_pool, score_stride, d_n_keys_sub, bs.hist1_batch, bs.topk_ids_batch);
    dsa_topk_batched_find12_kernel<<<qb, 128, 0, stream>>>(d_n_keys_sub, bs.hist1_batch, bs.meta_batch);
    dsa_topk_batched_hist24_kernel<<<dim3(grid, qb), 256, 0, stream>>>(
        bs.idx_scores_pool, score_stride, d_n_keys_sub, bs.meta_batch, bs.hist2_batch, bs.topk_ids_batch);
    dsa_topk_batched_find24_kernel<<<qb, 128, 0, stream>>>(d_n_keys_sub, bs.hist2_batch, bs.meta_batch);
    dsa_topk_batched_col24_kernel<<<dim3(grid, qb), 256, 0, stream>>>(
        bs.idx_scores_pool, score_stride, d_n_keys_sub, bs.meta_batch, bs.topk_ids_batch, bs.eq_ids_batch, 16384);
    dsa_topk_batched_finalize_kernel<<<qb, 128, 0, stream>>>(
        bs.idx_scores_pool, score_stride, d_n_keys_sub, bs.meta_batch, bs.topk_ids_batch, bs.eq_ids_batch, 16384);
}

// ============================================================================
// 4. Multi-Head Fused BF16 Tensor Core Flash-MQA (ONE KV load for ALL Q heads!)
// ============================================================================

// Helper: unpack 4 FP8 E4M3 bytes * power-of-2 scale -> 4 BF16 (exact, zero rounding loss!)
__device__ __forceinline__ void dequant_fp8x4_to_bf16x4(uint32_t u32, float sc, __nv_bfloat16* dst) {
    dst[0] = __float2bfloat16(cp2_fp8_to_f32(u32 & 0xffu) * sc);
    dst[1] = __float2bfloat16(cp2_fp8_to_f32((u32 >> 8) & 0xffu) * sc);
    dst[2] = __float2bfloat16(cp2_fp8_to_f32((u32 >> 16) & 0xffu) * sc);
    dst[3] = __float2bfloat16(cp2_fp8_to_f32((u32 >> 24) & 0xffu) * sc);
}

// Sharded CP=2 (H = 32 Q heads, D = 256, BK = 16, 4 warps = 128 threads, ~36 KB static smem)
// Grid: dim3(T), writes directly to d_cp2_head_oml [T, 32, 258] (ZERO split-reduce needed for T >= 16!)
__global__ void cp2_mqa_fp8_tc_batched_kernel(
    const __nv_bfloat16* __restrict__ q_full_all,   // [T, 32 * 256]
    uint8_t* const* __restrict__ local_kv_pages,
    const int32_t* __restrict__ local_ids_all,      // [T, DSA_TOPK]
    const int32_t* __restrict__ n_sel_all,          // [T]
    float* __restrict__ head_oml_all) {             // [T, 32, 258]

    const int t = blockIdx.x;
    const int n_sel = n_sel_all[t];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int th = lane & 3;
    const int wh = wid >> 1;   // 0 -> heads 0..15, 1 -> heads 16..31
    const int wd = wid & 1;    // 0 -> dims 0..127 (and k_cols 0..7), 1 -> dims 128..255 (and k_cols 8..15)

    float* oml_t = head_oml_all + static_cast<size_t>(t) * 32 * 258;
    if (n_sel <= 0) {
        for (int i = tid; i < 32 * 258; i += 128) {
            int rem = i % 258;
            oml_t[i] = (rem == 256) ? -INFINITY : 0.0f;
        }
        return;
    }

    __shared__ __nv_bfloat16 s_Q[32][264];    // 16.5 KB (+8 pad -> zero bank conflicts!)
    __shared__ __nv_bfloat16 s_K[16][264];    // 8.25 KB (+8 pad -> zero bank conflicts!)
    __shared__ __nv_bfloat16 s_V[256][24];    // 12 KB (+8 pad -> zero bank conflicts!)
    __shared__ __nv_bfloat16 s_P[32][16];     // 1 KB
    __shared__ float s_m_half[32][2];
    __shared__ float s_l_half[32][2];

    // Load Q [32, 256] BF16 (16 KB) ONCE using vectorized 128-bit loads!
    const __nv_bfloat16* q_base = q_full_all + static_cast<size_t>(t) * 8192;
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int h = wid * 8 + r;
        *reinterpret_cast<uint4*>(&s_Q[h][lane * 8]) = *reinterpret_cast<const uint4*>(q_base + h * 256 + lane * 8);
    }

    float acc_O[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; nt++) {
        acc_O[nt][0] = 0.0f; acc_O[nt][1] = 0.0f; acc_O[nt][2] = 0.0f; acc_O[nt][3] = 0.0f;
    }
    float m_row0 = -INFINITY, m_row1 = -INFINITY;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    const int32_t* ids_t = local_ids_all + static_cast<size_t>(t) * DSA_TOPK;
    const int d_off = lane * 8;
    const int half = lane >> 4;  // 0 for d=0..127, 1 for d=128..255

    for (int j_base = 0; j_base < n_sel; j_base += 16) {
        // Load 16 KV rows (4 warps x 4 rows each; each lane loads 8B K + 8B V = 256B/row coalesced!)
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            int kl = wid * 4 + r;
            int j = j_base + kl;
            if (j < n_sel) {
                int lid = ids_t[j];
                const uint8_t* row = local_kv_pages[lid >> CP2_LOCAL_SHIFT] + static_cast<size_t>(lid & CP2_LOCAL_MASK) * DSA_KV_ROW_BYTES;
                const float* sc = reinterpret_cast<const float*>(row + 512);
                float k_sc = sc[half];
                float v_sc = sc[2 + half];
                uint2 k8 = *reinterpret_cast<const uint2*>(row + d_off);
                uint2 v8 = *reinterpret_cast<const uint2*>(row + 256 + d_off);
                alignas(16) __nv_bfloat16 kb[8], vb[8];
                dequant_fp8x4_to_bf16x4(k8.x, k_sc, kb);
                dequant_fp8x4_to_bf16x4(k8.y, k_sc, kb + 4);
                dequant_fp8x4_to_bf16x4(v8.x, v_sc, vb);
                dequant_fp8x4_to_bf16x4(v8.y, v_sc, vb + 4);
                *reinterpret_cast<uint4*>(&s_K[kl][d_off]) = *reinterpret_cast<const uint4*>(kb);
                #pragma unroll
                for (int e = 0; e < 8; e++) s_V[d_off + e][kl] = vb[e];
            } else {
                *reinterpret_cast<uint4*>(&s_K[kl][d_off]) = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int e = 0; e < 8; e++) s_V[d_off + e][kl] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        // 1) S = Q @ K^T: each warp computes [16 heads] x [8 keys] via BF16 MMA
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int h0 = wh * 16 + g;
        const int h1 = h0 + 8;
        const int k_row = wd * 8 + g;
        #pragma unroll
        for (int dk = 0; dk < 256; dk += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[h0][dk + th * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[h1][dk + th * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[h0][dk + 8 + th * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[h1][dk + 8 + th * 2]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[k_row][dk + th * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[k_row][dk + 8 + th * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }

        const int kc0 = wd * 8 + th * 2;
        const int kc1 = kc0 + 1;
        const bool v0 = (j_base + kc0 < n_sel);
        const bool v1 = (j_base + kc1 < n_sel);
        s[0] = v0 ? (s[0] * (1.0f / 16.0f)) : -INFINITY;
        s[1] = v1 ? (s[1] * (1.0f / 16.0f)) : -INFINITY;
        s[2] = v0 ? (s[2] * (1.0f / 16.0f)) : -INFINITY;
        s[3] = v1 ? (s[3] * (1.0f / 16.0f)) : -INFINITY;

        // 2) Online Softmax across wd=0 and wd=1
        float m0 = fmaxf(s[0], s[1]);
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
        float m1 = fmaxf(s[2], s[3]);
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
        if (th == 0) {
            s_m_half[h0][wd] = m0;
            s_m_half[h1][wd] = m1;
        }
        __syncthreads();

        float m_blk0 = fmaxf(s_m_half[h0][0], s_m_half[h0][1]);
        float m_blk1 = fmaxf(s_m_half[h1][0], s_m_half[h1][1]);
        float m_new0 = fmaxf(m_row0, m_blk0);
        float m_new1 = fmaxf(m_row1, m_blk1);

        float p0 = (v0 && m_new0 > -INFINITY) ? expf(s[0] - m_new0) : 0.0f;
        float p1 = (v1 && m_new0 > -INFINITY) ? expf(s[1] - m_new0) : 0.0f;
        float p2 = (v0 && m_new1 > -INFINITY) ? expf(s[2] - m_new1) : 0.0f;
        float p3 = (v1 && m_new1 > -INFINITY) ? expf(s[3] - m_new1) : 0.0f;

        s_P[h0][kc0] = __float2bfloat16(p0);
        s_P[h0][kc1] = __float2bfloat16(p1);
        s_P[h1][kc0] = __float2bfloat16(p2);
        s_P[h1][kc1] = __float2bfloat16(p3);

        float l0 = p0 + p1;
        l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        float l1 = p2 + p3;
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        if (th == 0) {
            s_l_half[h0][wd] = l0;
            s_l_half[h1][wd] = l1;
        }

        float alpha0 = (m_row0 == -INFINITY) ? 0.0f : expf(m_row0 - m_new0);
        float alpha1 = (m_row1 == -INFINITY) ? 0.0f : expf(m_row1 - m_new1);
        #pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            acc_O[nt][0] *= alpha0;
            acc_O[nt][1] *= alpha0;
            acc_O[nt][2] *= alpha1;
            acc_O[nt][3] *= alpha1;
        }
        __syncthreads();

        l_row0 = l_row0 * alpha0 + s_l_half[h0][0] + s_l_half[h0][1];
        l_row1 = l_row1 * alpha1 + s_l_half[h1][0] + s_l_half[h1][1];
        m_row0 = m_new0;
        m_row1 = m_new1;

        // 3) O += P @ V: [16 heads, 16 keys] x [16 keys, 128 dims] via BF16 MMA
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_P[h0][th * 2]);
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_P[h1][th * 2]);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_P[h0][8 + th * 2]);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_P[h1][8 + th * 2]);
        #pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            int dc = wd * 128 + nt * 8 + g;
            uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&s_V[dc][th * 2]);
            uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&s_V[dc][8 + th * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(acc_O[nt][0]), "+f"(acc_O[nt][1]), "+f"(acc_O[nt][2]), "+f"(acc_O[nt][3])
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1)
            );
        }
        __syncthreads();
    }

    // Write (O, m, l) directly to head_oml_all[t, h, 0..257]
    const int h0 = wh * 16 + g;
    const int h1 = h0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 16; nt++) {
        int c0 = wd * 128 + nt * 8 + th * 2;
        oml_t[h0 * 258 + c0]     = acc_O[nt][0];
        oml_t[h0 * 258 + c0 + 1] = acc_O[nt][1];
        oml_t[h1 * 258 + c0]     = acc_O[nt][2];
        oml_t[h1 * 258 + c0 + 1] = acc_O[nt][3];
    }
    if (wd == 0 && th == 0) {
        oml_t[h0 * 258 + 256] = m_row0;
        oml_t[h0 * 258 + 257] = l_row0;
        oml_t[h1 * 258 + 256] = m_row1;
        oml_t[h1 * 258 + 257] = l_row1;
    }
}

// Replicated Mode (H = 16 Q heads, D = 256, BK = 32, 4 warps = 128 threads, ~43.5 KB static smem)
// Grid: dim3(T), writes directly to d_attn_mid [T, 16, 256] BF16!
// If topk_ids_all == nullptr or n_pos <= DSA_TOPK (dense causal), attends directly to 0..n_sel-1 without reading topk_ids!
__global__ void dsa_mqa_fp8_tc_rep_batched_kernel(
    const __nv_bfloat16* __restrict__ q_all,        // [T, 16 * 256]
    uint8_t* const* __restrict__ kv_pages,
    const int32_t* __restrict__ topk_ids_all,       // [T, DSA_TOPK] (used when start_pos + t + 1 > DSA_TOPK)
    int start_pos,
    __nv_bfloat16* __restrict__ attn_mid_all) {     // [T, 16 * 256]

    const int t = blockIdx.x;
    const int n_pos = start_pos + t + 1;
    const bool use_topk = (n_pos > DSA_TOPK);
    const int n_sel = use_topk ? DSA_TOPK : n_pos;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..3 -> dims wid*64..+63 (8 N-tiles), and k_cols wid*8..+7
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int th = lane & 3;

    __shared__ __nv_bfloat16 s_Q[16][264];    // 8.25 KB (+8 pad -> zero bank conflicts!)
    __shared__ __nv_bfloat16 s_K[32][264];    // 16.5 KB (+8 pad -> zero bank conflicts!)
    __shared__ __nv_bfloat16 s_V[256][40];    // 20 KB (+8 pad -> zero bank conflicts!)
    __shared__ __nv_bfloat16 s_P[16][32];     // 1 KB
    __shared__ float s_m_q[16][4];
    __shared__ float s_l_q[16][4];

    const __nv_bfloat16* q_base = q_all + static_cast<size_t>(t) * 4096;
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        int h = wid * 4 + r;
        *reinterpret_cast<uint4*>(&s_Q[h][lane * 8]) = *reinterpret_cast<const uint4*>(q_base + h * 256 + lane * 8);
    }

    float acc_O[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        acc_O[nt][0] = 0.0f; acc_O[nt][1] = 0.0f; acc_O[nt][2] = 0.0f; acc_O[nt][3] = 0.0f;
    }
    float m_row0 = -INFINITY, m_row1 = -INFINITY;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    const int32_t* ids_t = use_topk ? (topk_ids_all + static_cast<size_t>(t) * DSA_TOPK) : nullptr;
    const int d_off = lane * 8;
    const int half = lane >> 4;

    for (int j_base = 0; j_base < n_sel; j_base += 32) {
        // Load 32 KV rows (4 warps x 8 rows each)
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int kl = wid * 8 + r;
            int j = j_base + kl;
            if (j < n_sel) {
                int slot = ids_t ? ids_t[j] : j;
                const uint8_t* row = kv_pages[slot >> KV_PAGE_SHIFT] + static_cast<size_t>(slot & KV_PAGE_MASK) * DSA_KV_ROW_BYTES;
                const float* sc = reinterpret_cast<const float*>(row + 512);
                float k_sc = sc[half];
                float v_sc = sc[2 + half];
                uint2 k8 = *reinterpret_cast<const uint2*>(row + d_off);
                uint2 v8 = *reinterpret_cast<const uint2*>(row + 256 + d_off);
                alignas(16) __nv_bfloat16 kb[8], vb[8];
                dequant_fp8x4_to_bf16x4(k8.x, k_sc, kb);
                dequant_fp8x4_to_bf16x4(k8.y, k_sc, kb + 4);
                dequant_fp8x4_to_bf16x4(v8.x, v_sc, vb);
                dequant_fp8x4_to_bf16x4(v8.y, v_sc, vb + 4);
                *reinterpret_cast<uint4*>(&s_K[kl][d_off]) = *reinterpret_cast<const uint4*>(kb);
                #pragma unroll
                for (int e = 0; e < 8; e++) s_V[d_off + e][kl] = vb[e];
            } else {
                *reinterpret_cast<uint4*>(&s_K[kl][d_off]) = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int e = 0; e < 8; e++) s_V[d_off + e][kl] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        // 1) S = Q @ K^T: warp wid computes [16 heads] x [keys wid*8..wid*8+7]
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int h0 = g;
        const int h1 = g + 8;
        const int k_row = wid * 8 + g;
        #pragma unroll
        for (int dk = 0; dk < 256; dk += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[h0][dk + th * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[h1][dk + th * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[h0][dk + 8 + th * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[h1][dk + 8 + th * 2]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[k_row][dk + th * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[k_row][dk + 8 + th * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }

        const int kc0 = wid * 8 + th * 2;
        const int kc1 = kc0 + 1;
        const bool v0 = (j_base + kc0 < n_sel);
        const bool v1 = (j_base + kc1 < n_sel);
        s[0] = v0 ? (s[0] * (1.0f / 16.0f)) : -INFINITY;
        s[1] = v1 ? (s[1] * (1.0f / 16.0f)) : -INFINITY;
        s[2] = v0 ? (s[2] * (1.0f / 16.0f)) : -INFINITY;
        s[3] = v1 ? (s[3] * (1.0f / 16.0f)) : -INFINITY;

        float m0 = fmaxf(s[0], s[1]);
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
        float m1 = fmaxf(s[2], s[3]);
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
        if (th == 0) {
            s_m_q[h0][wid] = m0;
            s_m_q[h1][wid] = m1;
        }
        __syncthreads();

        float m_blk0 = fmaxf(fmaxf(s_m_q[h0][0], s_m_q[h0][1]), fmaxf(s_m_q[h0][2], s_m_q[h0][3]));
        float m_blk1 = fmaxf(fmaxf(s_m_q[h1][0], s_m_q[h1][1]), fmaxf(s_m_q[h1][2], s_m_q[h1][3]));
        float m_new0 = fmaxf(m_row0, m_blk0);
        float m_new1 = fmaxf(m_row1, m_blk1);

        float p0 = (v0 && m_new0 > -INFINITY) ? expf(s[0] - m_new0) : 0.0f;
        float p1 = (v1 && m_new0 > -INFINITY) ? expf(s[1] - m_new0) : 0.0f;
        float p2 = (v0 && m_new1 > -INFINITY) ? expf(s[2] - m_new1) : 0.0f;
        float p3 = (v1 && m_new1 > -INFINITY) ? expf(s[3] - m_new1) : 0.0f;

        s_P[h0][kc0] = __float2bfloat16(p0);
        s_P[h0][kc1] = __float2bfloat16(p1);
        s_P[h1][kc0] = __float2bfloat16(p2);
        s_P[h1][kc1] = __float2bfloat16(p3);

        float l0 = p0 + p1;
        l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        float l1 = p2 + p3;
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        if (th == 0) {
            s_l_q[h0][wid] = l0;
            s_l_q[h1][wid] = l1;
        }

        float alpha0 = (m_row0 == -INFINITY) ? 0.0f : expf(m_row0 - m_new0);
        float alpha1 = (m_row1 == -INFINITY) ? 0.0f : expf(m_row1 - m_new1);
        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            acc_O[nt][0] *= alpha0;
            acc_O[nt][1] *= alpha0;
            acc_O[nt][2] *= alpha1;
            acc_O[nt][3] *= alpha1;
        }
        __syncthreads();

        l_row0 = l_row0 * alpha0 + s_l_q[h0][0] + s_l_q[h0][1] + s_l_q[h0][2] + s_l_q[h0][3];
        l_row1 = l_row1 * alpha1 + s_l_q[h1][0] + s_l_q[h1][1] + s_l_q[h1][2] + s_l_q[h1][3];
        m_row0 = m_new0;
        m_row1 = m_new1;

        // 2) O += P @ V: 2 K-steps (k0=0, 16) x 8 N-tiles (dims wid*64..+63)
        #pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 16) {
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_P[h0][k0 + th * 2]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_P[h1][k0 + th * 2]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_P[h0][k0 + 8 + th * 2]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_P[h1][k0 + 8 + th * 2]);
            #pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                int dc = wid * 64 + nt * 8 + g;
                uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&s_V[dc][k0 + th * 2]);
                uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&s_V[dc][k0 + 8 + th * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(acc_O[nt][0]), "+f"(acc_O[nt][1]), "+f"(acc_O[nt][2]), "+f"(acc_O[nt][3])
                    : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1)
                );
            }
        }
        __syncthreads();
    }

    __nv_bfloat16* out_t = attn_mid_all + static_cast<size_t>(t) * 4096;
    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    const int h0 = g;
    const int h1 = g + 8;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        int c0 = wid * 64 + nt * 8 + th * 2;
        out_t[h0 * 256 + c0]     = __float2bfloat16(acc_O[nt][0] * inv_l0);
        out_t[h0 * 256 + c0 + 1] = __float2bfloat16(acc_O[nt][1] * inv_l0);
        out_t[h1 * 256 + c0]     = __float2bfloat16(acc_O[nt][2] * inv_l1);
        out_t[h1 * 256 + c0 + 1] = __float2bfloat16(acc_O[nt][3] * inv_l1);
    }
}

}  // namespace nc422
