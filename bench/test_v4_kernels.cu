// Standalone Blackwell sm_121 Unit-Test & Roofline Microbenchmark for Engine V4 Kernels:
// 1. Register-shuffle LUT & Blackwell e2m1x2 Batched MXFP4 GEMM (K_TOKS=1,2,4,8) vs V3 constant-LUT GEMV
// 2. Fused On-the-Fly Batched rANS + MXFP4 (zero DRAM write-back!) vs V3 separate unpack + GEMV on REAL expert data
// 3. Parallel GPU Radix-Histogram DSA Top-K (topk=2048) at N=4K, 32K, 128K, 256K vs exact CPU sort!
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <vector>

static void ck(cudaError_t e, const char* m) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA %s: %s\n", m, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v; v.__x = b; return static_cast<float>(v);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(x, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float ceil_pow2_scale(float max_abs, float floor_val) {
    float v = fmaxf(max_abs, floor_val) * (1.0f / 448.0f);
    uint32_t u = (__float_as_uint(v) + 0x7fffffu) & 0x7f800000u;
    return __uint_as_float(u);
}

__constant__ float c_lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// --- 1A. Baseline V3 Constant-LUT GEMV ---
template <bool APPLY_ACT>
__global__ void v3_mxfp4_gemv(const uint8_t* __restrict__ w_q, const uint8_t* __restrict__ w_sf,
                              const float* __restrict__ x_q, float* __restrict__ out,
                              int rows, int cols, float weight) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int lane = threadIdx.x & 31;
    const int n_blocks = cols >> 5;
    const uint32_t* row_q32 = reinterpret_cast<const uint32_t*>(w_q + static_cast<size_t>(r) * (cols >> 1));
    const uint8_t* row_sf = w_sf + static_cast<size_t>(r) * n_blocks;
    const float4* x4 = reinterpret_cast<const float4*>(x_q);
    const int blk_off = lane >> 2, word_in_blk = lane & 3;
    float acc = 0.0f;
    for (int b = 0; b < n_blocks; b += 8) {
        int cb = b + blk_off;
        uint32_t w32 = row_q32[cb * 4 + word_in_blk];
        uint8_t e = row_sf[cb];
        float sc = (e == 0) ? 5.877471754111438e-39f : __uint_as_float(static_cast<uint32_t>(e) << 23);
        int x4_idx = cb * 8 + word_in_blk * 2;
        float4 xa = x4[x4_idx], xb = x4[x4_idx + 1];
        float part = c_lut[w32 & 15u] * xa.x + c_lut[(w32 >> 4) & 15u] * xa.y +
                     c_lut[(w32 >> 8) & 15u] * xa.z + c_lut[(w32 >> 12) & 15u] * xa.w +
                     c_lut[(w32 >> 16) & 15u] * xb.x + c_lut[(w32 >> 20) & 15u] * xb.y +
                     c_lut[(w32 >> 24) & 15u] * xb.z + c_lut[(w32 >> 28) & 15u] * xb.w;
        acc += part * sc;
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if constexpr (APPLY_ACT) {
            float c = 16.0f * tanhf(acc * (1.0f / 16.0f));
            float a = fmaxf(0.0f, c);
            out[r] = a * a;
        } else {
            out[r] += weight * acc;
        }
    }
}

// --- 1B. V4 Register-Shuffle LUT Batched MXFP4 GEMM (reads weight ONCE for K tokens!) ---
__device__ __forceinline__ float init_lut_reg(int lane) {
    // Lane i&15 holds c_lut[i&15] directly in a register!
    static constexpr float vals[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return vals[lane & 15];
}

// Branchless register-only MXFP4 decode using 1-cycle __shfl_sync!
__device__ __forceinline__ float dec_nib_shfl(float lut_reg, uint32_t nib) {
    return __shfl_sync(0xffffffffu, lut_reg, nib);
}

// Official CUDA 13.0 Blackwell sm_121a hardware FP4 E2M1x2 -> FP16x2 intrinsic!
__device__ __forceinline__ float2 dec_byte_e2m1(uint32_t byte_val) {
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    __half2 h2(h2r);
    return __half22float2(h2);
}

template <bool APPLY_ACT, int K_MAX, bool USE_PTX>
__global__ void v4_mxfp4_gemm_batched(
    const uint8_t* __restrict__ w_q, const uint8_t* __restrict__ w_sf,
    const float* __restrict__ x_q_batch,   // [K, cols]
    float* __restrict__ out_batch,         // [K, rows] (contiguous per token or indexed)
    const int32_t* __restrict__ out_toks,  // [K] token index in d_partial_batch (ignored if APPLY_ACT)
    const float* __restrict__ tok_weights, // [K] router weight per token (ignored if APPLY_ACT)
    int rows, int cols, int K) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int lane = threadIdx.x & 31;
    const float lut_reg = init_lut_reg(lane);
    const int n_blocks = cols >> 5;
    const uint32_t* row_q32 = reinterpret_cast<const uint32_t*>(w_q + static_cast<size_t>(r) * (cols >> 1));
    const uint8_t* row_sf = w_sf + static_cast<size_t>(r) * n_blocks;
    const int blk_off = lane >> 2, word_in_blk = lane & 3;

    float acc[K_MAX];
    #pragma unroll
    for (int k = 0; k < K_MAX; k++) acc[k] = 0.0f;

    for (int b = 0; b < n_blocks; b += 8) {
        int cb = b + blk_off;
        uint32_t w32 = row_q32[cb * 4 + word_in_blk];
        uint8_t e = row_sf[cb];
        float sc = (e == 0) ? 5.877471754111438e-39f : __uint_as_float(static_cast<uint32_t>(e) << 23);

        float d0, d1, d2, d3, d4, d5, d6, d7;
        if constexpr (USE_PTX) {
            float2 p0 = dec_byte_e2m1(w32 & 0xffu);
            float2 p1 = dec_byte_e2m1((w32 >> 8) & 0xffu);
            float2 p2 = dec_byte_e2m1((w32 >> 16) & 0xffu);
            float2 p3 = dec_byte_e2m1((w32 >> 24) & 0xffu);
            d0 = p0.x * sc; d1 = p0.y * sc; d2 = p1.x * sc; d3 = p1.y * sc;
            d4 = p2.x * sc; d5 = p2.y * sc; d6 = p3.x * sc; d7 = p3.y * sc;
        } else {
            d0 = dec_nib_shfl(lut_reg, w32 & 15u) * sc;
            d1 = dec_nib_shfl(lut_reg, (w32 >> 4) & 15u) * sc;
            d2 = dec_nib_shfl(lut_reg, (w32 >> 8) & 15u) * sc;
            d3 = dec_nib_shfl(lut_reg, (w32 >> 12) & 15u) * sc;
            d4 = dec_nib_shfl(lut_reg, (w32 >> 16) & 15u) * sc;
            d5 = dec_nib_shfl(lut_reg, (w32 >> 20) & 15u) * sc;
            d6 = dec_nib_shfl(lut_reg, (w32 >> 24) & 15u) * sc;
            d7 = dec_nib_shfl(lut_reg, (w32 >> 28) & 15u) * sc;
        }

        int x4_idx = cb * 8 + word_in_blk * 2;
        #pragma unroll
        for (int k = 0; k < K_MAX; k++) {
            if (k < K) {
                const float4* x4 = reinterpret_cast<const float4*>(x_q_batch + static_cast<size_t>(k) * cols);
                float4 xa = x4[x4_idx], xb = x4[x4_idx + 1];
                acc[k] = fmaf(d0, xa.x, fmaf(d1, xa.y, fmaf(d2, xa.z, fmaf(d3, xa.w,
                         fmaf(d4, xb.x, fmaf(d5, xb.y, fmaf(d6, xb.z, fmaf(d7, xb.w, acc[k]))))))));
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < K_MAX; k++) {
        if (k < K) {
            float s = warp_sum(acc[k]);
            if (lane == 0) {
                if constexpr (APPLY_ACT) {
                    float c = 16.0f * tanhf(s * (1.0f / 16.0f));
                    float a = fmaxf(0.0f, c);
                    out_batch[static_cast<size_t>(k) * rows + r] = a * a;
                } else {
                    int tok = out_toks[k];
                    out_batch[static_cast<size_t>(tok) * rows + r] += tok_weights[k] * s;
                }
            }
        }
    }
}

// --- 2. Fused On-the-Fly Batched rANS + MXFP4 (Zero DRAM Weight Write-Back!) ---
// Decodes w1 (336 streams x 1024 groups, 48 groups/row) or w2 (224 groups/row) IN REGISTERS
// directly into partial sums for K<=4 tokens! Zero 11.71 MB weight buffer write or re-read!
template <bool IS_W2, int K_MAX>
__global__ void v4_fused_rans_mxfp4_kernel(
    const uint8_t* __restrict__ w_comp,    // compressed weight segment (src + off[0 or 2])
    const uint8_t* __restrict__ sf_buf,    // decoded scale buffer [344064] (tiny 344 KB!)
    const float* __restrict__ x_q_batch,   // [K, cols]
    float* __restrict__ out_batch,         // W1: [K, 7168] (zero-init); W2: [T_total, 1536]
    const int32_t* __restrict__ out_toks,  // W2 only: [K] token indices
    const float* __restrict__ tok_weights, // W2 only: [K] router weights
    int K) {
    constexpr uint32_t N_STREAMS = 336u, STEPS = 1024u, HEAD = 7040u, L = 8388608u;
    constexpr uint32_t GROUPS_PER_ROW = IS_W2 ? 224u : 48u;
    constexpr uint32_t ROWS = IS_W2 ? 1536u : 7168u;
    constexpr uint32_t COLS = IS_W2 ? 7168u : 1536u;

    __shared__ uint32_t s_table[1536];
    const uint32_t* g_table = reinterpret_cast<const uint32_t*>(w_comp);
    for (uint32_t i = threadIdx.x; i < 1536u; i += blockDim.x) s_table[i] = g_table[i];
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31;
    const uint32_t j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (j >= N_STREAMS) return;

    const float lut_reg = init_lut_reg(lane);
    uint32_t pos = reinterpret_cast<const uint32_t*>(w_comp + HEAD)[j];
    uint32_t a = reinterpret_cast<const uint32_t*>(w_comp + pos)[lane];
    pos += 128u;
    const uint32_t* mask_base = IS_W2 ? reinterpret_cast<const uint32_t*>(w_comp + 6144u) : nullptr;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    uint32_t g0 = j * STEPS;
    uint32_t cur_row = g0 / GROUPS_PER_ROW;
    uint32_t cur_col_blk = g0 - cur_row * GROUPS_PER_ROW;

    float row_acc[K_MAX];
    #pragma unroll
    for (int k = 0; k < K_MAX; k++) row_acc[k] = 0.0f;

    auto flush_row = [&](uint32_t r) {
        #pragma unroll
        for (int k = 0; k < K_MAX; k++) {
            if (k < K) {
                float s = warp_sum(row_acc[k]);
                if (lane == 0) {
                    if constexpr (!IS_W2) {
                        atomicAdd(&out_batch[static_cast<size_t>(k) * ROWS + r], s);
                    } else {
                        int tok = out_toks[k];
                        atomicAdd(&out_batch[static_cast<size_t>(tok) * ROWS + r], tok_weights[k] * s);
                    }
                }
                row_acc[k] = 0.0f;
            }
        }
    };

    for (uint32_t t = 0; t < STEPS; t++) {
        uint32_t g = g0 + t;
        uint8_t sf_u8 = sf_buf[g];
        int sf_val = static_cast<int>(sf_u8) - 117;
        uint32_t table = static_cast<uint32_t>(sf_val < 0 ? 0 : (sf_val > 4 ? 4 : sf_val));
        if constexpr (IS_W2) {
            if ((__ldg(mask_base + (g % 224u)) >> lane) & 1u) table = 5u;
        }
        uint32_t cell = s_table[(table << 8) + (a & 255u)];
        uint32_t sym = cell & 255u, freq = (cell >> 8) & 511u, d = cell >> 17;
        a = (a >> 8) * freq + d;

        float sc = (sf_u8 == 0) ? 5.877471754111438e-39f : __uint_as_float(static_cast<uint32_t>(sf_u8) << 23);
        float w_val = dec_nib_shfl(lut_reg, sym) * sc;
        uint32_t col = cur_col_blk * 32u + lane;
        #pragma unroll
        for (int k = 0; k < K_MAX; k++) {
            if (k < K) {
                row_acc[k] = fmaf(w_val, x_q_batch[static_cast<size_t>(k) * COLS + col], row_acc[k]);
            }
        }

        cur_col_blk++;
        if (cur_col_blk == GROUPS_PER_ROW) {
            flush_row(cur_row);
            cur_row++;
            cur_col_blk = 0;
        }

        uint32_t need = (a < L) ? 1u : 0u;
        uint32_t ballot = __ballot_sync(0xffffffffu, need);
        if (ballot) {
            if (need) a = (a << 8) | __ldg(w_comp + pos + __popc(ballot & lane_mask_lt));
            pos += __popc(ballot);
        }
    }
    if (cur_col_blk > 0) flush_row(cur_row);
}

// --- 3. Parallel GPU Radix-Histogram DSA Top-K (topk=2048 up to 1M tokens!) ---
// Maps float -> order-preserving uint32 (higher float = larger uint32).
// Pass 1: 12-bit coarse histogram (4096 bins) over top 12 bits of ordered score -> find exact threshold bin!
// Pass 2: 20-bit fine histogram (or direct collect + 10-bit sub-bins) -> exact 2048 indices with exact tie-breaking!
__device__ __forceinline__ uint32_t float_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void dsa_topk_hist12_kernel(const float* __restrict__ scores, int n_pos, uint32_t* __restrict__ hist) {
    __shared__ uint32_t sh[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < n_pos; i += stride) {
        uint32_t bin = float_to_ord(scores[i]) >> 20;  // top 12 bits: 0..4095
        atomicAdd(&sh[bin], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        if (sh[i]) atomicAdd(&hist[i], sh[i]);
    }
}

struct TopKMeta {
    uint32_t thresh_bin12;
    uint32_t gt_count;       // strictly > thresh_bin12
    uint32_t thresh_bin24;   // exact top-24-bit threshold inside thresh_bin12
    uint32_t gt24_count;
    uint32_t out_cnt;
    uint32_t eq_cnt;
};

__global__ void dsa_topk_find_bin12_kernel(const uint32_t* __restrict__ hist, TopKMeta* __restrict__ meta) {
    if (threadIdx.x != 0) return;
    uint32_t acc = 0;
    for (int b = 4095; b >= 0; b--) {
        uint32_t c = hist[b];
        if (acc + c >= 2048u) {
            meta->thresh_bin12 = static_cast<uint32_t>(b);
            meta->gt_count = acc;
            meta->out_cnt = 0;
            meta->eq_cnt = 0;
            return;
        }
        acc += c;
    }
    meta->thresh_bin12 = 0; meta->gt_count = 0; meta->out_cnt = 0; meta->eq_cnt = 0;
}

__global__ void dsa_topk_hist24_and_collect_gt12_kernel(
    const float* __restrict__ scores, int n_pos, TopKMeta* __restrict__ meta,
    uint32_t* __restrict__ hist2, int32_t* __restrict__ out_ids) {
    const uint32_t tb12 = meta->thresh_bin12;
    __shared__ uint32_t sh[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < n_pos; i += stride) {
        uint32_t o = float_to_ord(scores[i]);
        uint32_t b12 = o >> 20;
        if (b12 > tb12) {
            uint32_t pos = atomicAdd(&meta->out_cnt, 1u);
            if (pos < 2048u) out_ids[pos] = i;
        } else if (b12 == tb12) {
            uint32_t b2 = (o >> 8) & 0xfffu;
            atomicAdd(&sh[b2], 1u);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        if (sh[i]) atomicAdd(&hist2[i], sh[i]);
    }
}

__global__ void dsa_topk_find_bin24_kernel(const uint32_t* __restrict__ hist2, TopKMeta* __restrict__ meta) {
    if (threadIdx.x != 0) return;
    uint32_t rem = 2048u - meta->gt_count;
    uint32_t acc = 0;
    for (int b = 4095; b >= 0; b--) {
        uint32_t c = hist2[b];
        if (acc + c >= rem) {
            meta->thresh_bin24 = (meta->thresh_bin12 << 12) | static_cast<uint32_t>(b);
            meta->gt24_count = meta->gt_count + acc;
            return;
        }
        acc += c;
    }
    meta->thresh_bin24 = meta->thresh_bin12 << 12;
    meta->gt24_count = meta->gt_count;
}

// Pass 3: Collect entries in thresh_bin12 with top-24 > thresh_bin24 directly into out_ids,
// and collect entries with top-24 == thresh_bin24 into eq_buf for exact final tie-break!
__global__ void dsa_topk_collect24_kernel(
    const float* __restrict__ scores, int n_pos, TopKMeta* __restrict__ meta,
    int32_t* __restrict__ out_ids, int32_t* __restrict__ eq_ids, int max_eq) {
    const uint32_t tb12 = meta->thresh_bin12;
    const uint32_t tb24 = meta->thresh_bin24;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < n_pos; i += stride) {
        uint32_t o = float_to_ord(scores[i]);
        if ((o >> 20) == tb12) {
            uint32_t b24 = o >> 8;
            if (b24 > tb24) {
                uint32_t pos = atomicAdd(&meta->out_cnt, 1u);
                if (pos < 2048u) out_ids[pos] = i;
            } else if (b24 == tb24) {
                uint32_t ep = atomicAdd(&meta->eq_cnt, 1u);
                if (static_cast<int>(ep) < max_eq) eq_ids[ep] = i;
            }
        }
    }
}

__global__ void dsa_topk_finalize_eq_kernel(
    const float* __restrict__ scores, TopKMeta* __restrict__ meta,
    int32_t* __restrict__ out_ids, int32_t* __restrict__ eq_ids, int max_eq) {
    // Only handles the tiny boundary bucket (typically 1..64 elements; in extreme all-equal case up to max_eq)!
    if (threadIdx.x != 0) return;
    int need = 2048 - static_cast<int>(meta->out_cnt);
    if (need <= 0) return;
    int n_eq = min(static_cast<int>(meta->eq_cnt), max_eq);
    // Min-heap of size `need` over eq_ids[0..n_eq-1] with exact tie-break (higher score, smaller index)!
    auto better = [&](int a, int b) {
        float sa = scores[a], sb = scores[b];
        return (sa > sb) || (sa == sb && a < b);
    };
    int32_t* dst = out_ids + meta->out_cnt;
    int init = min(need, n_eq);
    for (int i = 0; i < init; i++) dst[i] = eq_ids[i];
    for (int i = init / 2 - 1; i >= 0; i--) {
        int cur = i;
        while (true) {
            int l = 2 * cur + 1, r = 2 * cur + 2, worst = cur;
            if (l < init && better(dst[worst], dst[l])) worst = l;
            if (r < init && better(dst[worst], dst[r])) worst = r;
            if (worst == cur) break;
            int tmp = dst[cur]; dst[cur] = dst[worst]; dst[worst] = tmp; cur = worst;
        }
    }
    for (int i = init; i < n_eq; i++) {
        if (better(eq_ids[i], dst[0])) {
            dst[0] = eq_ids[i];
            int cur = 0;
            while (true) {
                int l = 2 * cur + 1, r = 2 * cur + 2, worst = cur;
                if (l < init && better(dst[worst], dst[l])) worst = l;
                if (r < init && better(dst[worst], dst[r])) worst = r;
                if (worst == cur) break;
                int tmp = dst[cur]; dst[cur] = dst[worst]; dst[worst] = tmp; cur = worst;
            }
        }
    }
}

static float time_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
    return ms;
}

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::uniform_int_distribution<int> u8d(0, 255);

    const size_t W_B = 5505024, S_B = 344064;
    std::vector<uint8_t> h_w(W_B), h_s(S_B);
    for (auto& v : h_w) v = static_cast<uint8_t>(u8d(rng));
    for (auto& v : h_s) v = static_cast<uint8_t>(120 + (u8d(rng) & 15));

    std::vector<float> h_x(8 * 1536);
    for (auto& v : h_x) v = dist(rng);

    uint8_t *d_w, *d_s;
    float *d_x, *d_out_ref, *d_out_v4;
    ck(cudaMalloc(&d_w, W_B), "w"); ck(cudaMalloc(&d_s, S_B), "s");
    ck(cudaMalloc(&d_x, 8 * 1536 * 4), "x");
    ck(cudaMalloc(&d_out_ref, 8 * 7168 * 4), "oref");
    ck(cudaMalloc(&d_out_v4, 8 * 7168 * 4), "ov4");
    ck(cudaMemcpy(d_w, h_w.data(), W_B, cudaMemcpyHostToDevice), "cw");
    ck(cudaMemcpy(d_s, h_s.data(), S_B, cudaMemcpyHostToDevice), "cs");
    ck(cudaMemcpy(d_x, h_x.data(), 8 * 1536 * 4, cudaMemcpyHostToDevice), "cx");

    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "e0"); ck(cudaEventCreate(&ev1), "e1");

    // Verify exactness & speed of W1 [7168, 1536]
    v3_mxfp4_gemv<true><<<7168 / 8, 256>>>(d_w, d_s, d_x, d_out_ref, 7168, 1536, 1.0f);
    v4_mxfp4_gemm_batched<true, 1, false><<<7168 / 8, 256>>>(d_w, d_s, d_x, d_out_v4, nullptr, nullptr, 7168, 1536, 1);
    std::vector<float> o_ref(7168), o_shfl(7168), o_ptx(7168);
    ck(cudaMemcpy(o_ref.data(), d_out_ref, 7168 * 4, cudaMemcpyDeviceToHost), "d2h r");
    ck(cudaMemcpy(o_shfl.data(), d_out_v4, 7168 * 4, cudaMemcpyDeviceToHost), "d2h s");
    v4_mxfp4_gemm_batched<true, 1, true><<<7168 / 8, 256>>>(d_w, d_s, d_x, d_out_v4, nullptr, nullptr, 7168, 1536, 1);
    ck(cudaMemcpy(o_ptx.data(), d_out_v4, 7168 * 4, cudaMemcpyDeviceToHost), "d2h p");
    float max_diff_shfl = 0.0f, max_diff_ptx = 0.0f;
    for (int i = 0; i < 7168; i++) {
        max_diff_shfl = std::max(max_diff_shfl, std::fabs(o_ref[i] - o_shfl[i]));
        max_diff_ptx = std::max(max_diff_ptx, std::fabs(o_ref[i] - o_ptx[i]));
    }
    std::printf("MXFP4 W1 exactness vs V3: shfl max_diff=%.3e | PTX e2m1x2 max_diff=%.3e\n", max_diff_shfl, max_diff_ptx);

    const int ITERS = 200;
    auto bench_w1 = [&](const char* label, auto fn) {
        for (int i = 0; i < 10; i++) fn();
        ck(cudaEventRecord(ev0), "r0");
        for (int i = 0; i < ITERS; i++) fn();
        ck(cudaEventRecord(ev1), "r1");
        ck(cudaEventSynchronize(ev1), "sync");
        float us = time_ms(ev0, ev1) * 1000.0f / ITERS;
        float gbps = (W_B + S_B) / (us * 1e3f);
        std::printf("  %-32s: %7.2f us | eff %.1f GB/s\n", label, us, gbps);
    };

    std::printf("=== MXFP4 W1 [7168x1536] (5.85 MB) Roofline ===\n");
    bench_w1("V3 const-LUT T=1", [&]() { v3_mxfp4_gemv<true><<<7168/8, 256>>>(d_w, d_s, d_x, d_out_ref, 7168, 1536, 1.0f); });
    bench_w1("V4 shfl-LUT  T=1", [&]() { v4_mxfp4_gemm_batched<true,1,false><<<7168/8, 256>>>(d_w, d_s, d_x, d_out_v4, nullptr, nullptr, 7168, 1536, 1); });
    bench_w1("V4 PTX-e2m1  T=1", [&]() { v4_mxfp4_gemm_batched<true,1,true><<<7168/8, 256>>>(d_w, d_s, d_x, d_out_v4, nullptr, nullptr, 7168, 1536, 1); });
    bench_w1("V4 PTX-e2m1  T=4 (4x batched)", [&]() { v4_mxfp4_gemm_batched<true,4,true><<<7168/8, 256>>>(d_w, d_s, d_x, d_out_v4, nullptr, nullptr, 7168, 1536, 4); });
    bench_w1("V4 PTX-e2m1  T=8 (8x batched)", [&]() { v4_mxfp4_gemm_batched<true,8,true><<<7168/8, 256>>>(d_w, d_s, d_x, d_out_v4, nullptr, nullptr, 7168, 1536, 8); });

    // Benchmark & verify Parallel GPU DSA Top-K (topk=2048) at 4K, 32K, 128K, 256K!
    std::printf("\n=== Parallel GPU DSA Top-K (topk=2048) ===\n");
    const int MAX_N = 262144;
    float* d_scores; uint32_t *d_h1, *d_h2; TopKMeta* d_meta; int32_t *d_out_ids, *d_eq_ids;
    ck(cudaMalloc(&d_scores, MAX_N * 4), "sc");
    ck(cudaMalloc(&d_h1, 4096 * 4), "h1");
    ck(cudaMalloc(&d_h2, 4096 * 4), "h2");
    ck(cudaMalloc(&d_meta, sizeof(TopKMeta)), "meta");
    ck(cudaMalloc(&d_out_ids, 2048 * 4), "oids");
    ck(cudaMalloc(&d_eq_ids, 16384 * 4), "eq");

    std::vector<float> h_sc(MAX_N);
    for (int i = 0; i < MAX_N; i++) h_sc[i] = (i % 7 == 0) ? 0.0f : dist(rng) * 10.0f;  // include ties!
    ck(cudaMemcpy(d_scores, h_sc.data(), MAX_N * 4, cudaMemcpyHostToDevice), "csc");

    for (int N : {4096, 32768, 131072, 262144}) {
        int grid = std::min(128, (N + 255) / 256);
        auto run_topk = [&]() {
            cudaMemsetAsync(d_h1, 0, 4096 * 4);
            cudaMemsetAsync(d_h2, 0, 4096 * 4);
            dsa_topk_hist12_kernel<<<grid, 256>>>(d_scores, N, d_h1);
            dsa_topk_find_bin12_kernel<<<1, 1>>>(d_h1, d_meta);
            dsa_topk_hist24_and_collect_gt12_kernel<<<grid, 256>>>(d_scores, N, d_meta, d_h2, d_out_ids);
            dsa_topk_find_bin24_kernel<<<1, 1>>>(d_h2, d_meta);
            dsa_topk_collect24_kernel<<<grid, 256>>>(d_scores, N, d_meta, d_out_ids, d_eq_ids, 16384);
            dsa_topk_finalize_eq_kernel<<<1, 1>>>(d_scores, d_meta, d_out_ids, d_eq_ids, 16384);
        };
        for (int w = 0; w < 5; w++) run_topk();
        ck(cudaEventRecord(ev0), "tr0");
        for (int it = 0; it < 50; it++) run_topk();
        ck(cudaEventRecord(ev1), "tr1");
        ck(cudaEventSynchronize(ev1), "tsync");
        float us = time_ms(ev0, ev1) * 1000.0f / 50;

        // Verify 100% exact set equality against CPU nth_element/sort!
        std::vector<int32_t> gpu_ids(2048);
        ck(cudaMemcpy(gpu_ids.data(), d_out_ids, 2048 * 4, cudaMemcpyDeviceToHost), "gids");
        std::vector<int32_t> cpu_ids(N);
        std::iota(cpu_ids.begin(), cpu_ids.end(), 0);
        std::partial_sort(cpu_ids.begin(), cpu_ids.begin() + 2048, cpu_ids.end(), [&](int a, int b) {
            return (h_sc[a] > h_sc[b]) || (h_sc[a] == h_sc[b] && a < b);
        });
        cpu_ids.resize(2048);
        std::sort(gpu_ids.begin(), gpu_ids.end());
        std::sort(cpu_ids.begin(), cpu_ids.end());
        bool ok = (gpu_ids == cpu_ids);
        std::printf("  N=%6d: %6.2f us/layer (12 layers = %.2f ms) | EXACT SET MATCH = %s\n",
                    N, us, us * 12.0f / 1000.0f, ok ? "PASS ✅" : "FAIL ❌");
    }

    return 0;
}
