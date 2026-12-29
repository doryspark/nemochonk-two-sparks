#pragma once
// R05 Engine V5.4 Experimental CP=2 (Token-Interleaved Sharded Main DSA KV + Indexer) CUDA Kernels.
// - Token-interleaved even/odd sharding: owner = global_pos & 1, local_pos = global_pos >> 1
// - Local page = 4,096 tokens (CP2_LOCAL_SHIFT = 12) => 8,192 global tokens/page, exact 50% KV+Idx RAM!
// - Hardware FP8 E4M3 quantization bit-for-bit identical to kernels_v4.cu!
// - Exact Global Top-2048 tie-breaking: (score > other) || (score == other && global_pos < other_pos).
// - Asymmetric Half-Head (O, m, l) Reduce-Scatter + numerically stable Online-Softmax merge (handles empty shard!).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include "kernels_v4.cuh"

namespace nc422 {

static constexpr int CP2_LOCAL_PAGE_TOKENS = 4096;
static constexpr int CP2_LOCAL_SHIFT = 12;
static constexpr int CP2_LOCAL_MASK = CP2_LOCAL_PAGE_TOKENS - 1;
static constexpr int CP2_SPLITS = 8;

struct Cp2ScorePos {
    float score;
    int32_t global_pos;
};

__device__ __forceinline__ float cp2_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float cp2_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float cp2_block_sum_256(float v) {
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = cp2_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        out = cp2_warp_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float cp2_fp8_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v; v.__x = b; return static_cast<float>(v);
}

__device__ __forceinline__ uint8_t cp2_f32_to_fp8(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(x, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float cp2_ceil_pow2_scale(float max_abs, float floor_val) {
    float v = fmaxf(max_abs, floor_val) * (1.0f / 448.0f);
    uint32_t u = (__float_as_uint(v) + 0x7fffffu) & 0x7f800000u;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint32_t cp2_f2ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Quantize K, V, IK (only if write_local == true, into local_pos = pos >> 1) and ALWAYS quantize IQ!
__global__ void cp2_quantize_paged_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ iq, const __nv_bfloat16* __restrict__ ik,
    uint8_t* const* __restrict__ local_kv_pages, uint8_t* const* __restrict__ local_idx_pages,
    uint8_t* __restrict__ iq_fp8, float* __restrict__ iq_scales,
    int local_pos, bool write_local) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    if (!write_local && bid < 5) return;

    float val = 0.0f, floor_val = 0.0f;
    if (bid < 2) val = __bfloat162float(k[bid * 128 + tid]);
    else if (bid < 4) val = __bfloat162float(v[(bid - 2) * 128 + tid]);
    else if (bid == 4) { val = __bfloat162float(ik[tid]); floor_val = 1e-10f; }
    else { val = __bfloat162float(iq[(bid - 5) * 128 + tid]); floor_val = 1e-10f; }

    __shared__ float smax[4];
    float am = cp2_warp_max(fabsf(val));
    if ((tid & 31) == 0) smax[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) smax[0] = cp2_ceil_pow2_scale(fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3])), floor_val);
    __syncthreads();
    float sc = smax[0];
    uint8_t q8 = cp2_f32_to_fp8(sc > 0.0f ? (val / sc) : 0.0f);

    if (bid < 4) {
        uint8_t* row = local_kv_pages[local_pos >> CP2_LOCAL_SHIFT] + static_cast<size_t>(local_pos & CP2_LOCAL_MASK) * DSA_KV_ROW_BYTES;
        row[bid * 128 + tid] = q8;
        if (tid == 0) reinterpret_cast<float*>(row + 512)[bid] = sc;
    } else if (bid == 4) {
        uint8_t* row = local_idx_pages[local_pos >> CP2_LOCAL_SHIFT] + static_cast<size_t>(local_pos & CP2_LOCAL_MASK) * DSA_IDX_ROW_BYTES;
        row[tid] = q8;
        if (tid == 0) *reinterpret_cast<float*>(row + 128) = sc;
    } else {
        iq_fp8[(bid - 5) * 128 + tid] = q8;
        if (tid == 0) iq_scales[bid - 5] = sc;
    }
}

// Fast shared-memory vectorized Indexer score kernel over n_local sharded tokens (exact match to kernels_v4.cu!)
__global__ void cp2_index_scores_paged_kernel(
    const uint8_t* __restrict__ iq_fp8, const float* __restrict__ iq_scales,
    const __nv_bfloat16* __restrict__ iw, uint8_t* const* __restrict__ local_idx_pages,
    int n_local, float* __restrict__ scores_out) {
    __shared__ uint8_t sq[8 * 128];
    __shared__ float sw[8];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) sq[i] = iq_fp8[i];
    if (threadIdx.x < 8) sw[threadIdx.x] = __bfloat162float(iw[threadIdx.x]) * (1.0f / 32.0f) * iq_scales[threadIdx.x];
    __syncthreads();

    int p = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (p >= n_local) return;
    int lane = threadIdx.x & 31;
    const uint8_t* ik_row = local_idx_pages[p >> CP2_LOCAL_SHIFT] + static_cast<size_t>(p & CP2_LOCAL_MASK) * DSA_IDX_ROW_BYTES;
    float ik_sc = *reinterpret_cast<const float*>(ik_row + 128);
    uint32_t k_u32 = reinterpret_cast<const uint32_t*>(ik_row)[lane];
    float k0 = cp2_fp8_to_f32(k_u32 & 0xffu);
    float k1 = cp2_fp8_to_f32((k_u32 >> 8) & 0xffu);
    float k2 = cp2_fp8_to_f32((k_u32 >> 16) & 0xffu);
    float k3 = cp2_fp8_to_f32((k_u32 >> 24) & 0xffu);

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 8; h++) {
        uint32_t q_u32 = reinterpret_cast<const uint32_t*>(sq + h * 128)[lane];
        float d = cp2_warp_sum(cp2_fp8_to_f32(q_u32 & 0xffu) * k0 +
                               cp2_fp8_to_f32((q_u32 >> 8) & 0xffu) * k1 +
                               cp2_fp8_to_f32((q_u32 >> 16) & 0xffu) * k2 +
                               cp2_fp8_to_f32((q_u32 >> 24) & 0xffu) * k3);
        if (lane == 0) total += fmaxf(d, 0.0f) * sw[h];
    }
    if (lane == 0) scores_out[p] = total * ik_sc;
}

// 2-Pass Radix Histogram Top-2048 selector on local shard
__global__ void cp2_iota_kernel(int32_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = i;
}
__global__ void cp2_hist12_kernel(const float* __restrict__ s, int n, uint32_t* __restrict__ h) {
    __shared__ uint32_t sh[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        atomicAdd(&sh[cp2_f2ord(s[i]) >> 20], 1u);
    __syncthreads();
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) if (sh[i]) atomicAdd(&h[i], sh[i]);
}
__global__ void cp2_find12_kernel(const uint32_t* __restrict__ h, TopKMeta* __restrict__ m) {
    if (threadIdx.x != 0) return;
    uint32_t acc = 0;
    for (int b = 4095; b >= 0; b--) {
        if (acc + h[b] >= DSA_TOPK) { m->thresh_bin12 = b; m->gt_count = acc; m->out_cnt = 0; m->eq_cnt = 0; return; }
        acc += h[b];
    }
    m->thresh_bin12 = 0; m->gt_count = 0; m->out_cnt = 0; m->eq_cnt = 0;
}
__global__ void cp2_hist24_kernel(const float* __restrict__ s, int n, TopKMeta* __restrict__ m, uint32_t* __restrict__ h2, int32_t* __restrict__ out) {
    const uint32_t tb12 = m->thresh_bin12;
    __shared__ uint32_t sh[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uint32_t o = cp2_f2ord(s[i]), b12 = o >> 20;
        if (b12 > tb12) { uint32_t p = atomicAdd(&m->out_cnt, 1u); if (p < DSA_TOPK) out[p] = i; }
        else if (b12 == tb12) atomicAdd(&sh[(o >> 8) & 0xfffu], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) if (sh[i]) atomicAdd(&h2[i], sh[i]);
}
__global__ void cp2_find24_kernel(const uint32_t* __restrict__ h2, TopKMeta* __restrict__ m) {
    if (threadIdx.x != 0) return;
    uint32_t rem = DSA_TOPK - m->gt_count, acc = 0;
    for (int b = 4095; b >= 0; b--) {
        if (acc + h2[b] >= rem) { m->thresh_bin24 = (m->thresh_bin12 << 12) | b; m->gt24_count = m->gt_count + acc; return; }
        acc += h2[b];
    }
    m->thresh_bin24 = m->thresh_bin12 << 12; m->gt24_count = m->gt_count;
}
__global__ void cp2_col24_kernel(const float* __restrict__ s, int n, TopKMeta* __restrict__ m, int32_t* __restrict__ out, int32_t* __restrict__ eq, int max_eq) {
    const uint32_t tb12 = m->thresh_bin12, tb24 = m->thresh_bin24;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uint32_t o = cp2_f2ord(s[i]);
        if ((o >> 20) == tb12) {
            uint32_t b24 = o >> 8;
            if (b24 > tb24) { uint32_t p = atomicAdd(&m->out_cnt, 1u); if (p < DSA_TOPK) out[p] = i; }
            else if (b24 == tb24) { uint32_t ep = atomicAdd(&m->eq_cnt, 1u); if (static_cast<int>(ep) < max_eq) eq[ep] = i; }
        }
    }
}
__global__ void cp2_fin_eq_kernel(const float* __restrict__ s, int n_local, TopKMeta* __restrict__ m, int32_t* __restrict__ out, int32_t* __restrict__ eq, int max_eq) {
    if (threadIdx.x != 0) return;
    int need = DSA_TOPK - static_cast<int>(m->out_cnt);
    if (need <= 0) return;
    const uint32_t tb24 = m->thresh_bin24;
    const bool overflow = (static_cast<int>(m->eq_cnt) > max_eq);
    auto better = [&](int a, int b) { float sa = s[a], sb = s[b]; return (sa > sb) || (sa == sb && a < b); };
    int32_t* dst = out + m->out_cnt;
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
                int t = dst[cur]; dst[cur] = dst[w]; dst[w] = t; cur = w;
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
                    int t = dst[cur]; dst[cur] = dst[w]; dst[w] = t; cur = w;
                }
            }
        }
    } else {
        // Exact overflow-proof full scan of all candidates in threshold bin tb24 (handles >16,384 ties/near-ties!)
        int filled = 0;
        for (int idx = 0; idx < n_local; idx++) {
            if ((cp2_f2ord(s[idx]) >> 8) != tb24) continue;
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
                            int t = dst[cur]; dst[cur] = dst[w]; dst[w] = t; cur = w;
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
                    int t = dst[cur]; dst[cur] = dst[w]; dst[w] = t; cur = w;
                }
            }
        }
    }
}

static inline void cp2_launch_topk_select(DsaScratchV4& sc, int n_local, cudaStream_t stream = 0) {
    if (n_local <= 0) return;
    if (n_local <= DSA_TOPK) {
        cp2_iota_kernel<<<(n_local + 255) / 256, 256, 0, stream>>>(sc.topk_ids, n_local);
        return;
    }
    int grid = (n_local + 255) / 256;
    if (grid > 128) grid = 128;
    cudaMemsetAsync(sc.hist1, 0, 4096 * sizeof(uint32_t), stream);
    cudaMemsetAsync(sc.hist2, 0, 4096 * sizeof(uint32_t), stream);
    cp2_hist12_kernel<<<grid, 256, 0, stream>>>(sc.idx_scores, n_local, sc.hist1);
    cp2_find12_kernel<<<1, 1, 0, stream>>>(sc.hist1, sc.meta);
    cp2_hist24_kernel<<<grid, 256, 0, stream>>>(sc.idx_scores, n_local, sc.meta, sc.hist2, sc.topk_ids);
    cp2_find24_kernel<<<1, 1, 0, stream>>>(sc.hist2, sc.meta);
    cp2_col24_kernel<<<grid, 256, 0, stream>>>(sc.idx_scores, n_local, sc.meta, sc.topk_ids, sc.eq_ids, 16384);
    cp2_fin_eq_kernel<<<1, 1, 0, stream>>>(sc.idx_scores, n_local, sc.meta, sc.topk_ids, sc.eq_ids, 16384);
}

// Pack local top-K (or pad with -INF, INT_MAX) into slot of batched RDMA TX buffer!
__global__ void cp2_pack_topk_padded_kernel(const float* __restrict__ scores, const int32_t* __restrict__ local_ids,
                                            int local_k, int rank, Cp2ScorePos* __restrict__ out_pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < DSA_TOPK) {
        if (i < local_k) {
            int lid = local_ids[i];
            out_pairs[i].score = scores[lid];
            out_pairs[i].global_pos = (lid << 1) | rank;
        } else {
            out_pairs[i].score = -INFINITY;
            out_pairs[i].global_pos = INT32_MAX;
        }
    }
}

// Batched Q assemble: combine local [T, 4096] + peer [T, 4096] -> q_full [T, 8192] (heads 0..15 from rank0, 16..31 from rank1)
__global__ void cp2_assemble_q_full_kernel(const __nv_bfloat16* __restrict__ q_local,
                                           const __nv_bfloat16* __restrict__ q_peer,
                                           __nv_bfloat16* __restrict__ q_full, int T, int rank) {
    int t = blockIdx.x;
    const __nv_bfloat16* h0 = (rank == 0) ? (q_local + static_cast<size_t>(t) * 4096) : (q_peer + static_cast<size_t>(t) * 4096);
    const __nv_bfloat16* h1 = (rank == 0) ? (q_peer + static_cast<size_t>(t) * 4096) : (q_local + static_cast<size_t>(t) * 4096);
    __nv_bfloat16* dst = q_full + static_cast<size_t>(t) * 8192;
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        dst[i] = h0[i];
        dst[4096 + i] = h1[i];
    }
}

// Local Split-K FP8 MQA across all 32 Q heads on local surviving token IDs (handles n_sel == 0!)
__global__ void cp2_mqa_fp8_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_full,
    uint8_t* const* __restrict__ local_kv_pages,
    const int32_t* __restrict__ local_ids, int n_sel,
    float* __restrict__ split_out, float* __restrict__ split_ml) {
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int d = threadIdx.x;
    const int half = d >> 7;
    const float q_val = __bfloat162float(q_full[h * 256 + d]);

    int start = (n_sel * sp) / CP2_SPLITS;
    int end = (n_sel * (sp + 1)) / CP2_SPLITS;
    float m = -INFINITY, denom = 0.0f, acc_v = 0.0f;
    for (int j = start; j < end; j++) {
        int lid = local_ids[j];
        const uint8_t* row = local_kv_pages[lid >> CP2_LOCAL_SHIFT] + static_cast<size_t>(lid & CP2_LOCAL_MASK) * DSA_KV_ROW_BYTES;
        const float* sc = reinterpret_cast<const float*>(row + 512);
        float k_val = cp2_fp8_to_f32(row[d]) * sc[half];
        float v_val = cp2_fp8_to_f32(row[256 + d]) * sc[2 + half];
        float dot = cp2_block_sum_256(q_val * k_val) * (1.0f / 16.0f);
        float m_new = fmaxf(m, dot);
        float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        float w = expf(dot - m_new);
        denom = denom * alpha + w;
        acc_v = acc_v * alpha + w * v_val;
        m = m_new;
    }
    int slot_idx = h * CP2_SPLITS + sp;
    split_out[slot_idx * 256 + d] = acc_v;
    if (d == 0) { split_ml[slot_idx * 2 + 0] = m; split_ml[slot_idx * 2 + 1] = denom; }
}

__global__ void cp2_reduce_local_splits_kernel(
    const float* __restrict__ split_out, const float* __restrict__ split_ml,
    float* __restrict__ head_oml) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    float m_max = -INFINITY;
    #pragma unroll
    for (int sp = 0; sp < CP2_SPLITS; sp++) {
        float m = split_ml[(h * CP2_SPLITS + sp) * 2 + 0];
        if (m > m_max) m_max = m;
    }
    float total_d = 0.0f, total_v = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < CP2_SPLITS; sp++) {
        int idx = h * CP2_SPLITS + sp;
        float m = split_ml[idx * 2 + 0];
        float den = split_ml[idx * 2 + 1];
        if (den > 0.0f) {
            float sc = expf(m - m_max);
            total_d += den * sc;
            total_v += split_out[idx * 256 + d] * sc;
        }
    }
    head_oml[h * 258 + d] = total_v;
    if (d == 0) {
        head_oml[h * 258 + 256] = m_max;
        head_oml[h * 258 + 257] = total_d;
    }
}

// Pack peer's 16 heads across all T tokens into contiguous RDMA TX buffer: [T, 16, 258]
__global__ void cp2_pack_peer_oml_batched_kernel(const float* __restrict__ head_oml_all,
                                                 float* __restrict__ tx_out, int T, int send_head_base) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    const float* src = head_oml_all + (static_cast<size_t>(t) * 32 + send_head_base + h) * 258;
    float* dst = tx_out + (static_cast<size_t>(t) * 16 + h) * 258;
    for (int i = threadIdx.x; i < 258; i += blockDim.x) dst[i] = src[i];
}

// Batched Online-Softmax Merge of local 16 heads + received peer 16 heads -> d_attn_mid [T, 16, 256] BF16!
__global__ void cp2_merge_peer_oml_batched_kernel(const float* __restrict__ head_oml_all,
                                                  const float* __restrict__ peer_oml_rx,
                                                  __nv_bfloat16* __restrict__ attn_mid_all,
                                                  int T, int keep_head_base) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    const float* my = head_oml_all + (static_cast<size_t>(t) * 32 + keep_head_base + h) * 258;
    const float* pr = peer_oml_rx + (static_cast<size_t>(t) * 16 + h) * 258;
    float m1 = my[256], l1 = my[257];
    float m2 = pr[256], l2 = pr[257];
    float v1 = my[d], v2 = pr[d];
    float m = fmaxf(m1, m2);
    float s1 = (l1 > 0.0f) ? expf(m1 - m) : 0.0f;
    float s2 = (l2 > 0.0f) ? expf(m2 - m) : 0.0f;
    float denom = l1 * s1 + l2 * s2;
    float out = (denom > 0.0f) ? ((v1 * s1 + v2 * s2) / denom) : 0.0f;
    attn_mid_all[(static_cast<size_t>(t) * 16 + h) * 256 + d] = __float2bfloat16(out);
}

}  // namespace nc422
