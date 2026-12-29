#pragma once
// R07 V7.6: multi-expert kernels on the native layout. W1 is read in place (rows of dead neurons skipped);
// W2 is column-major and only columns with a non-zero activation in some token are read (idea: vLLM "Ergo" activation sparsity).
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "kernels_v4.cuh"

namespace nc422 {
static constexpr int NAT_K = 8;
struct NatDesc {
    const uint8_t *w1, *s1, *s2t;      // s1 row-major [7168][48]; s2t transposed [224][1536] (both decoded)
    const uint32_t* meta;              // [224]{alive mask, rank}
    const uint8_t* w2c;                // [n_alive][768] nibbles
    int32_t K, tok[NAT_K];
    float wt[NAT_K];
};

__device__ __forceinline__ float2 nat_dec(uint32_t b) {
    __half2 h(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(b), __NV_E2M1));
    return __half22float2(h);
}
__device__ __forceinline__ float nat_sc(uint32_t e) { return e == 0u ? 5.877471754111438e-39f : __uint_as_float(e << 23); }

template <int K_MAX>
__global__ void nat_w1_kernel(const NatDesc* __restrict__ ds, int n, const float* __restrict__ lat, float* __restrict__ hid) {
    const int e = blockIdx.y, r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (e >= n) return;
    const NatDesc& d = ds[e];
    const int K = d.K;
    float* o = hid + static_cast<size_t>(e) * K_MAX * MOE_HIDDEN + r;
    if (!((d.meta[(r >> 5) * 2] >> (r & 31)) & 1u)) {     // W2 column all zero: this neuron cannot contribute
        if (lane < K_MAX) o[static_cast<size_t>(lane) * MOE_HIDDEN] = 0.0f;
        return;
    }
    const uint32_t* wq = reinterpret_cast<const uint32_t*>(d.w1 + static_cast<size_t>(r) * 768) + lane;
    const uint8_t* sf = d.s1 + static_cast<size_t>(r) * 48 + (lane >> 2);
    uint32_t w[6]; float sc[6];
    #pragma unroll
    for (int b = 0; b < 6; b++) { w[b] = __ldg(wq + b * 32); sc[b] = nat_sc(__ldg(sf + b * 8)); }
    float acc[K_MAX];
    #pragma unroll
    for (int k = 0; k < K_MAX; k++) acc[k] = 0.0f;
    #pragma unroll
    for (int b = 0; b < 6; b++) {
        const float2 p0 = nat_dec(w[b] & 255u), p1 = nat_dec((w[b] >> 8) & 255u), p2 = nat_dec((w[b] >> 16) & 255u), p3 = nat_dec(w[b] >> 24);
        const int xi = b * 256 + lane * 8;
        #pragma unroll
        for (int k = 0; k < K_MAX; k++) {
            if (K_MAX > 1 && k >= K) break;
            const float4* x = reinterpret_cast<const float4*>(lat + static_cast<size_t>(d.tok[k]) * MOE_LATENT + xi);
            const float4 a = __ldg(x), c = __ldg(x + 1);
            acc[k] += (p0.x * a.x + p0.y * a.y + p1.x * a.z + p1.y * a.w + p2.x * c.x + p2.y * c.y + p3.x * c.z + p3.y * c.w) * sc[b];
        }
    }
    #pragma unroll
    for (int k = 0; k < K_MAX; k++) {
        float v = acc[k];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        const float c = fmaxf(0.0f, 16.0f * tanhf(v * (1.0f / 16.0f)));
        if (lane == 0) o[static_cast<size_t>(k) * MOE_HIDDEN] = c * c;
    }
}

// grid (6 row strips * 4 column quarters, n). A block's 8 warps take 7 column groups each of one 256-row strip.
template <int K_MAX>
__global__ void nat_w2_kernel(const NatDesc* __restrict__ ds, int n, const float* __restrict__ hid, float* __restrict__ part) {
    const int e = blockIdx.y, strip = blockIdx.x / 4, quarter = blockIdx.x & 3, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (e >= n) return;
    const NatDesc& d = ds[e];
    __shared__ float s_red[8][256];
    float acc[K_MAX][8];
    #pragma unroll
    for (int k = 0; k < K_MAX; k++)
        #pragma unroll
        for (int i = 0; i < 8; i++) acc[k][i] = 0.0f;
    const float* h0 = hid + static_cast<size_t>(e) * K_MAX * MOE_HIDDEN;
    const int g0 = (quarter * 8 + wid) * 7;
    for (int g = g0; g < g0 + 7; g++) {
        const uint32_t mask = __ldg(d.meta + g * 2), rank = __ldg(d.meta + g * 2 + 1);
        if (!mask) continue;
        float x[K_MAX]; bool nz = false;
        #pragma unroll
        for (int k = 0; k < K_MAX; k++) { x[k] = __ldg(h0 + static_cast<size_t>(k) * MOE_HIDDEN + g * 32 + lane); nz |= x[k] != 0.0f; }
        uint32_t act = __ballot_sync(0xffffffffu, nz) & mask;
        if (!act) continue;
        const uint2 se = __ldg(reinterpret_cast<const uint2*>(d.s2t + g * 1536 + strip * 256) + lane);
        float sc[8];
        #pragma unroll
        for (int i = 0; i < 4; i++) { sc[i] = nat_sc((se.x >> (8 * i)) & 255u); sc[4 + i] = nat_sc((se.y >> (8 * i)) & 255u); }
        const uint32_t* cp = reinterpret_cast<const uint32_t*>(d.w2c + static_cast<size_t>(rank) * 768 + strip * 128) + lane;
        while (act) {
            int c[4]; uint32_t w[4]; int m = 0;
            #pragma unroll
            for (int q = 0; q < 4; q++) {          // issue up to four column reads before consuming them
                c[q] = act ? __ffs(act) - 1 : -1;
                if (c[q] >= 0) { act &= act - 1u; w[q] = __ldg(cp + __popc(mask & ((1u << c[q]) - 1u)) * 192); m = q + 1; }
            }
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q >= m) break;
                const float2 p0 = nat_dec(w[q] & 255u), p1 = nat_dec((w[q] >> 8) & 255u), p2 = nat_dec((w[q] >> 16) & 255u), p3 = nat_dec(w[q] >> 24);
                const float v[8] = {p0.x * sc[0], p0.y * sc[1], p1.x * sc[2], p1.y * sc[3], p2.x * sc[4], p2.y * sc[5], p3.x * sc[6], p3.y * sc[7]};
                #pragma unroll
                for (int k = 0; k < K_MAX; k++) {
                    const float xc = __shfl_sync(0xffffffffu, x[k], c[q]);
                    #pragma unroll
                    for (int i = 0; i < 8; i++) acc[k][i] = fmaf(v[i], xc, acc[k][i]);
                }
            }
        }
    }
    float* o = part + ((static_cast<size_t>(e) * K_MAX) * 4 + quarter) * MOE_LATENT + strip * 256;
    #pragma unroll
    for (int k = 0; k < K_MAX; k++) {
        #pragma unroll
        for (int i = 0; i < 8; i++) s_red[wid][lane * 8 + i] = acc[k][i];
        __syncthreads();
        float s = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; q++) s += s_red[q][threadIdx.x];
        o[static_cast<size_t>(k) * 4 * MOE_LATENT + threadIdx.x] = s;
        __syncthreads();
    }
}

template <int K_MAX>
__global__ void nat_accum_kernel(const NatDesc* __restrict__ ds, int n, const float* __restrict__ part, float* __restrict__ out) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= MOE_LATENT) return;
    for (int e = 0; e < n; e++)
        for (int k = 0; k < ds[e].K; k++) {
            const float* p = part + (static_cast<size_t>(e) * K_MAX + k) * 4 * MOE_LATENT + col;
            out[static_cast<size_t>(ds[e].tok[k]) * MOE_LATENT + col] += ds[e].wt[k] * (p[0] + p[MOE_LATENT] + p[2 * MOE_LATENT] + p[3 * MOE_LATENT]);
        }
}

// Row-major [1536][224] -> transposed [224][1536] scales, for s2 that stays rANS coded.
__global__ void nat_transpose_s2_kernel(const uint8_t* __restrict__ in, uint8_t* __restrict__ out, size_t stride, int n) {
    const int e = blockIdx.y, r = blockIdx.x * 32 + (threadIdx.x >> 3), w = threadIdx.x & 7;   // 8 threads per row, 28 bytes each
    if (e >= n || r >= 1536) return;
    const uint8_t* i = in + e * stride + r * 224 + w * 28;
    for (int g = 0; g < 28; g++) out[e * stride + static_cast<size_t>(w * 28 + g) * 1536 + r] = i[g];
}

// Every desc must have K <= K_MAX. hid: [n][K_MAX][7168], part: [n][K_MAX][4][1536].
template <int K_MAX>
static void gpu_native_experts(const NatDesc* d, int n, const float* lat_q, float* hid, float* part, float* out, cudaStream_t st = mst::main_st) {
    if (n <= 0) return;
    nat_w1_kernel<K_MAX><<<dim3(MOE_HIDDEN / 8, n), 256, 0, st>>>(d, n, lat_q, hid);
    gpu_mxfp8_quant_batch(hid, hid, n * K_MAX, MOE_HIDDEN, st);
    nat_w2_kernel<K_MAX><<<dim3(24, n), 256, 0, st>>>(d, n, hid, part);
    nat_accum_kernel<K_MAX><<<MOE_LATENT / 256, 256, 0, st>>>(d, n, part, out);
}

// ---------- Large token batches: several (expert, up to 64/128 tokens) jobs per launch on the block-scaled tensor cores ----------
static constexpr int NAT_TC_MAXK = 128;
struct NatTcJob { const uint8_t *w1, *s1, *w2, *s2; int32_t K, ids[NAT_TC_MAXK]; float weights[NAT_TC_MAXK]; };

__device__ __forceinline__ uint32_t nat_unpack4(uint32_t p16) {
    uint32_t lo = (p16 & 0x000Fu) | ((p16 & 0x00F0u) << 4);
    uint32_t hi = ((p16 & 0x0F00u) << 8) | ((p16 & 0xF000u) << 12);
    return (lo | hi) << 2;
}

template <bool APPLY_ACT, int N_TILES, int WARPS, int SPLIT_K>
__global__ void nat_tc_kernel(
    const NatTcJob* __restrict__ jobs, int n_jobs,
    const uint8_t* __restrict__ x_q_all, const uint8_t* __restrict__ x_sf_all,
    float* __restrict__ out_all) {
    constexpr int rows = APPLY_ACT ? MOE_HIDDEN : MOE_LATENT, cols = APPLY_ACT ? MOE_LATENT : MOE_HIDDEN;
    const int jb = blockIdx.z;
    if (jb >= n_jobs) return;
    const NatTcJob& tb = jobs[jb];
    const uint8_t* __restrict__ w_q = APPLY_ACT ? tb.w1 : tb.w2;
    const uint8_t* __restrict__ w_sf = APPLY_ACT ? tb.s1 : tb.s2;
    const uint8_t* __restrict__ x_q = APPLY_ACT ? x_q_all : x_q_all + static_cast<size_t>(jb) * (N_TILES * 8) * cols;
    const uint8_t* __restrict__ x_sf = APPLY_ACT ? x_sf_all : x_sf_all + static_cast<size_t>(jb) * (N_TILES * 8) * (cols >> 5);
    float* __restrict__ out = APPLY_ACT ? out_all + static_cast<size_t>(jb) * (N_TILES * 8) * rows
                                        : out_all + (static_cast<size_t>(jb) * SPLIT_K + blockIdx.y) * (N_TILES * 8) * rows;

    constexpr int BN = N_TILES * 8;
    constexpr int K_STEP = 4;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_base = (blockIdx.x * WARPS + wid) * 16;
    if (row_base >= rows) return;
    const int n_blocks = cols >> 5;
    const int blk_per_split = n_blocks / SPLIT_K;
    const int b_start = blockIdx.y * blk_per_split;
    const int b_end = b_start + blk_per_split;
    const size_t row_q_stride = static_cast<size_t>(cols >> 1);
    const int K = tb.K;

    __shared__ uint32_t s_B[K_STEP][BN][8];
    __shared__ uint8_t  s_SFB[K_STEP][BN];

    float acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; nt++) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint8_t* wq_r0 = w_q + static_cast<size_t>(row_base + g) * row_q_stride;
    const uint8_t* wq_r1 = w_q + static_cast<size_t>(row_base + g + 8) * row_q_stride;
    const uint8_t* wsf_r0 = w_sf + static_cast<size_t>(row_base + g) * n_blocks;
    const uint8_t* wsf_r1 = w_sf + static_cast<size_t>(row_base + g + 8) * n_blocks;

    const int total_vec4 = K_STEP * BN * 2;
    for (int b0 = b_start; b0 < b_end; b0 += K_STEP) {
        uint4 v0 = *reinterpret_cast<const uint4*>(wq_r0 + (b0 + t) * 16);
        uint4 v1 = *reinterpret_cast<const uint4*>(wq_r1 + (b0 + t) * 16);
        uint32_t sf4 = (t == 0) ? *reinterpret_cast<const uint32_t*>(wsf_r0 + b0)
                                : ((t == 1) ? *reinterpret_cast<const uint32_t*>(wsf_r1 + b0) : 0u);

        for (int idx = threadIdx.x; idx < total_vec4; idx += WARPS * 32) {
            int sub = idx & 1;
            int tmp = idx >> 1;
            int tok_l = tmp % BN;
            int ks = tmp / BN;
            int cb = b0 + ks;
            int4 v = make_int4(0, 0, 0, 0);
            if (tok_l < K) {
                int src_tok = APPLY_ACT ? tb.ids[tok_l] : tok_l;
                v = *reinterpret_cast<const int4*>(x_q + static_cast<size_t>(src_tok) * cols + cb * 32 + sub * 16);
                if (sub == 0) s_SFB[ks][tok_l] = x_sf[static_cast<size_t>(src_tok) * n_blocks + cb];
            } else if (sub == 0) {
                s_SFB[ks][tok_l] = 0u;
            }
            *reinterpret_cast<int4*>(&s_B[ks][tok_l][sub * 4]) = v;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < K_STEP; ks++) {
            int src_lane = g * 4 + ks;
            uint32_t x0 = __shfl_sync(0xffffffffu, v0.x, src_lane);
            uint32_t y0 = __shfl_sync(0xffffffffu, v0.y, src_lane);
            uint32_t z0 = __shfl_sync(0xffffffffu, v0.z, src_lane);
            uint32_t w0 = __shfl_sync(0xffffffffu, v0.w, src_lane);
            uint32_t x1 = __shfl_sync(0xffffffffu, v1.x, src_lane);
            uint32_t y1 = __shfl_sync(0xffffffffu, v1.y, src_lane);
            uint32_t z1 = __shfl_sync(0xffffffffu, v1.z, src_lane);
            uint32_t w1 = __shfl_sync(0xffffffffu, v1.w, src_lane);
            uint32_t r0_lo = (t < 2) ? x0 : y0;
            uint32_t r0_hi = (t < 2) ? z0 : w0;
            uint32_t r1_lo = (t < 2) ? x1 : y1;
            uint32_t r1_hi = (t < 2) ? z1 : w1;
            int shift16 = (t & 1) * 16;
            uint32_t a0 = nat_unpack4((r0_lo >> shift16) & 0xffffu);
            uint32_t a1 = nat_unpack4((r1_lo >> shift16) & 0xffffu);
            uint32_t a2 = nat_unpack4((r0_hi >> shift16) & 0xffffu);
            uint32_t a3 = nat_unpack4((r1_hi >> shift16) & 0xffffu);
            uint32_t sfa = (sf4 >> (ks * 8)) & 0xffu;

            #pragma unroll
            for (int nt = 0; nt < N_TILES; nt++) {
                int col = nt * 8 + g;
                uint32_t b0_r = s_B[ks][col][t];
                uint32_t b1_r = s_B[ks][col][4 + t];
                uint32_t sfb = (t == 0) ? static_cast<uint32_t>(s_SFB[ks][col]) : 0u;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_r), "r"(b1_r), "r"(sfa), "r"(sfb)
                );
            }
        }
        __syncthreads();
    }

    auto act_fn = [](float s) {
        float c = 16.0f * tanhf(s * (1.0f / 16.0f));
        float a = fmaxf(0.0f, c);
        return a * a;
    };

    #pragma unroll
    for (int nt = 0; nt < N_TILES; nt++) {
        const int c0 = nt * 8 + t * 2, r = row_base + g;
        #pragma unroll
        for (int q = 0; q < 2; q++) if (c0 + q < K) {
            float* o = out + static_cast<size_t>(c0 + q) * rows + r;
            o[0] = APPLY_ACT ? act_fn(acc[nt][q]) : acc[nt][q];
            o[8] = APPLY_ACT ? act_fn(acc[nt][2 + q]) : acc[nt][2 + q];
        }
    }
}

// Alive-column W2 -> ordinary row-major [1536][3584 B] nibbles (dead columns become +0), several experts per launch.
struct NatExpand { const uint32_t* meta; const uint8_t* w2c; uint8_t* dst; };
__global__ void nat_expand_w2_kernel(const NatExpand* __restrict__ xs, int n) {
    const int e = blockIdx.y, lane = threadIdx.x & 31, id = blockIdx.x * 8 + (threadIdx.x >> 5);   // 1 warp = 256 rows x 32 columns
    if (e >= n || id >= 6 * 224) return;
    const int g = id % 224, strip = id / 224;
    const uint32_t mask = xs[e].meta[g * 2], rank = xs[e].meta[g * 2 + 1];
    const uint32_t* cp = reinterpret_cast<const uint32_t*>(xs[e].w2c + static_cast<size_t>(rank) * 768 + strip * 128) + lane;
    uint32_t in[32];
    #pragma unroll
    for (int c = 0; c < 32; c++) in[c] = ((mask >> c) & 1u) ? __ldg(cp + __popc(mask & ((1u << c) - 1u)) * 192) : 0u;
    // 8x8 nibble transpose of each 8-column group
    uint4 o[8]; uint32_t* ow = reinterpret_cast<uint32_t*>(o); (void)ow;
    #pragma unroll
    for (int q = 0; q < 4; q++) {
        uint32_t a[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) a[i] = in[q * 8 + i];
        #pragma unroll
        for (int i = 0; i < 8; i += 2) { uint32_t x = ((a[i] >> 4) ^ a[i + 1]) & 0x0f0f0f0fu; a[i + 1] ^= x; a[i] ^= x << 4; }
        #pragma unroll
        for (int i = 0; i < 8; i++) if (!(i & 2)) { uint32_t x = ((a[i] >> 8) ^ a[i + 2]) & 0x00ff00ffu; a[i + 2] ^= x; a[i] ^= x << 8; }
        #pragma unroll
        for (int i = 0; i < 4; i++) { uint32_t x = ((a[i] >> 16) ^ a[i + 4]) & 0x0000ffffu; a[i + 4] ^= x; a[i] ^= x << 16; }
        #pragma unroll
        for (int i = 0; i < 8; i++) { if (q == 0) o[i].x = a[i]; else if (q == 1) o[i].y = a[i]; else if (q == 2) o[i].z = a[i]; else o[i].w = a[i]; }
    }
    uint8_t* d = xs[e].dst + static_cast<size_t>(strip * 256 + lane * 8) * 3584 + g * 16;
    #pragma unroll
    for (int i = 0; i < 8; i++) *reinterpret_cast<uint4*>(d + i * 3584) = o[i];
}
static void gpu_nat_expand_w2(const NatExpand* xs, int n, cudaStream_t st = mst::main_st) { if (n > 0) nat_expand_w2_kernel<<<dim3(168, n), 256, 0, st>>>(xs, n); }

// partial[tok] += weight * expert output, always in job order for a given token -> deterministic.
template <int BN>
__global__ void nat_tc_accum_kernel(const NatTcJob* __restrict__ jobs, int n_jobs, const float* __restrict__ part, float* __restrict__ out) {
    const int col = threadIdx.x + blockIdx.y * 256, p = blockIdx.x;
    for (int j = 0; j < n_jobs; j++)
        for (int k = 0; k < jobs[j].K; k++) {
            const int tok = jobs[j].ids[k];
            if ((tok & 127) != p) continue;
            const float* q = part + (static_cast<size_t>(j) * 4 * BN + k) * MOE_LATENT + col;
            const size_t s = static_cast<size_t>(BN) * MOE_LATENT;
            out[static_cast<size_t>(tok) * MOE_LATENT + col] += jobs[j].weights[k] * (q[0] + q[s] + q[2 * s] + q[3 * s]);
        }
}

// hid: [n][BN][7168] f32, he/hs: E4M3 + block scales, part: [n][4][BN][1536]. BN must be >= every job's K.
template <int BN>
static void gpu_nat_tc_jobs(const NatTcJob* jobs, int n, const uint8_t* lat_e4m3, const uint8_t* lat_sf, float* hid, uint8_t* he, uint8_t* hs,
                            float* part, float* out, cudaStream_t st = mst::main_st) {
    if (n <= 0) return;
    nat_tc_kernel<true, BN / 8, 4, 1><<<dim3(MOE_HIDDEN / 64, 1, n), 128, 0, st>>>(jobs, n, lat_e4m3, lat_sf, hid);
    gpu_mxfp8_quant_dual(hid, nullptr, he, hs, n * BN, MOE_HIDDEN, st);
    nat_tc_kernel<false, BN / 8, 4, 4><<<dim3(MOE_LATENT / 64, 4, n), 128, 0, st>>>(jobs, n, he, hs, part);
    nat_tc_accum_kernel<BN><<<dim3(128, MOE_LATENT / 256), 256, 0, st>>>(jobs, n, part, out);
}

// rANS s2 decoded straight into the transposed layout.
__global__ void nat_unpack_s2t_kernel(const RansSegDesc* __restrict__ segs, int n_segs) {
    constexpr uint32_t L = 8388608u;
    const int seg = blockIdx.y;
    if (seg >= n_segs) return;
    const uint8_t* __restrict__ src = segs[seg].src;
    uint8_t* __restrict__ dst = segs[seg].pair;
    __shared__ uint32_t s_table[256];
    for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) s_table[i] = reinterpret_cast<const uint32_t*>(src)[i];
    __syncthreads();
    const uint32_t lane = threadIdx.x & 31, j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (j >= 42u) return;
    uint32_t pos = reinterpret_cast<const uint32_t*>(src + 1024u)[j], a = reinterpret_cast<const uint32_t*>(src + pos)[lane];
    pos += 128u;
    uint32_t i0 = 32u * j * 256u + lane, r = i0 / 224u, b = i0 % 224u;
    for (uint32_t t = 0; t < 256u; t++) {
        const uint32_t cell = s_table[a & 255u];
        a = (a >> 8) * ((cell >> 8) & 511u) + (cell >> 17);
        dst[b * 1536u + r] = static_cast<uint8_t>(cell & 255u);
        b += 32u; if (b >= 224u) { b -= 224u; r++; }
        const uint32_t need = (a < L) ? 1u : 0u, bal = __ballot_sync(0xffffffffu, need);
        if (bal) { if (need) a = (a << 8) | __ldg(src + pos + __popc(bal & ((1u << lane) - 1u))); pos += __popc(bal); }
    }
}
static void gpu_nat_unpack_s2t(const RansSegDesc* d, int n, cudaStream_t st = mst::main_st) { if (n > 0) nat_unpack_s2t_kernel<<<dim3(6, n), 256, 0, st>>>(d, n); }

// ---------- W2 straight from the column layout into the tensor cores (no row-major copy) ----------
// grid (6 strips, 4 column quarters, n jobs), 16 warps x 16 rows = one 256-row strip. job.w2 = alive columns, job.s2 = row-major scales.
template <int N_TILES>
__global__ void nat_tc_w2c_kernel(const NatTcJob* __restrict__ jobs, const uint32_t* const* __restrict__ metas, int n_jobs,
                                  const uint8_t* __restrict__ x_q_all, const uint8_t* __restrict__ x_sf_all, float* __restrict__ out_all) {
    constexpr int BN = N_TILES * 8, KS = 4;
    const int jb = blockIdx.z;
    if (jb >= n_jobs) return;
    const int K = jobs[jb].K, strip = blockIdx.x, quarter = blockIdx.y;
    const uint8_t* __restrict__ w2c = jobs[jb].w2;
    const uint32_t* __restrict__ meta = metas[jb];
    const uint8_t* __restrict__ xq = x_q_all + static_cast<size_t>(jb) * BN * MOE_HIDDEN;
    const uint8_t* __restrict__ xs = x_sf_all + static_cast<size_t>(jb) * BN * 224;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, row_base = strip * 256 + wid * 16;
    const uint8_t* sf0 = jobs[jb].s2 + static_cast<size_t>(row_base + g + (t == 1 ? 8 : 0)) * 224;
    __shared__ uint32_t s_B[KS][BN][8];
    __shared__ uint8_t s_SFB[KS][BN];
    __shared__ uint32_t s_W[KS * 32][32];
    float acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; nt++) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f; }
    for (int b0 = quarter * 56; b0 < quarter * 56 + 56; b0 += KS) {
        #pragma unroll
        for (int q = 0; q < 8; q++) {                       // 128 columns / 16 warps
            const int c = wid * 8 + q, gg = b0 + (c >> 5), cc = c & 31;
            const uint32_t mask = __ldg(meta + gg * 2);
            s_W[c][lane] = ((mask >> cc) & 1u)
                ? __ldg(reinterpret_cast<const uint32_t*>(w2c + static_cast<size_t>(__ldg(meta + gg * 2 + 1) + __popc(mask & ((1u << cc) - 1u))) * 768 + strip * 128) + lane) : 0u;
        }
        for (int idx = threadIdx.x; idx < KS * BN * 2; idx += 512) {
            const int sub = idx & 1, tok = (idx >> 1) % BN, ks = (idx >> 1) / BN;
            int4 v = make_int4(0, 0, 0, 0);
            if (tok < K) v = *reinterpret_cast<const int4*>(xq + static_cast<size_t>(tok) * MOE_HIDDEN + (b0 + ks) * 32 + sub * 16);
            if (sub == 0) s_SFB[ks][tok] = tok < K ? xs[static_cast<size_t>(tok) * 224 + b0 + ks] : 0u;
            *reinterpret_cast<int4*>(&s_B[ks][tok][sub * 4]) = v;
        }
        const uint32_t sf4 = t < 2 ? __ldg(reinterpret_cast<const uint32_t*>(sf0 + b0)) : 0u;
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < KS; ks++) {
            uint32_t a[4] = {0u, 0u, 0u, 0u};               // a0: row g cols 4t.., a1: row g+8, a2: row g cols 16+4t.., a3: row g+8
            #pragma unroll
            for (int h = 0; h < 2; h++)
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    const uint2 w = *reinterpret_cast<const uint2*>(&s_W[ks * 32 + h * 16 + t * 4 + i][wid * 2]);
                    a[h * 2] |= ((w.x >> (4 * g)) & 15u) << (8 * i + 2);
                    a[h * 2 + 1] |= ((w.y >> (4 * g)) & 15u) << (8 * i + 2);
                }
            const uint32_t sfa = (sf4 >> (ks * 8)) & 0xffu;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; nt++) {
                const int col = nt * 8 + g;
                const uint32_t b0r = s_B[ks][col][t], b1r = s_B[ks][col][4 + t], sfb = (t == 0) ? static_cast<uint32_t>(s_SFB[ks][col]) : 0u;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0r), "r"(b1r), "r"(sfa), "r"(sfb));
            }
        }
        __syncthreads();
    }
    float* __restrict__ out = out_all + (static_cast<size_t>(jb) * 4 + quarter) * BN * MOE_LATENT;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; nt++) {
        const int c0 = nt * 8 + t * 2;
        #pragma unroll
        for (int q = 0; q < 2; q++) if (c0 + q < K) {
            float* o = out + static_cast<size_t>(c0 + q) * MOE_LATENT + row_base + g;
            o[0] = acc[nt][q]; o[8] = acc[nt][2 + q];
        }
    }
}

// Row-major -> transposed s2, tile = 32 rows x 224 groups through shared memory. in/out: [n][344064].
__global__ void nat_s2_transpose_kernel(const uint8_t* __restrict__ in, uint8_t* __restrict__ out, int n) {
    const int e = blockIdx.y, r0 = blockIdx.x * 32;
    if (e >= n) return;
    __shared__ uint8_t s[32][224];
    const uint32_t* i = reinterpret_cast<const uint32_t*>(in + static_cast<size_t>(e) * 344064 + r0 * 224);
    for (int q = threadIdx.x; q < 1792; q += blockDim.x) reinterpret_cast<uint32_t*>(&s[0][0])[q] = __ldg(i + q);
    __syncthreads();
    uint8_t* o = out + static_cast<size_t>(e) * 344064 + r0;
    for (int q = threadIdx.x; q < 1792; q += blockDim.x) {
        const int gr = q >> 3, r = (q & 7) * 4;
        *reinterpret_cast<uint32_t*>(o + gr * 1536 + r) = s[r][gr] | (s[r + 1][gr] << 8) | (s[r + 2][gr] << 16) | (static_cast<uint32_t>(s[r + 3][gr]) << 24);
    }
}
static void gpu_nat_s2_transpose(const uint8_t* in, uint8_t* out, int n, cudaStream_t st = mst::main_st) {
    if (n > 0) nat_s2_transpose_kernel<<<dim3(48, n), 256, 0, st>>>(in, out, n);
}

// Host-built accumulation plan: contributions grouped per token, fixed order inside a token -> parallel and deterministic.
struct NatAcc { uint32_t row; float w; };      // row = index of the first 1536-float split row in `part`
__global__ void nat_acc_kernel(const int32_t* __restrict__ toks, const int32_t* __restrict__ start, const NatAcc* __restrict__ ents, int n_tok,
                               const float* __restrict__ part, uint32_t split_stride, float* __restrict__ out) {
    const int u = blockIdx.x, col = blockIdx.y * 256 + threadIdx.x;
    if (u >= n_tok) return;
    float* o = out + static_cast<size_t>(toks[u]) * MOE_LATENT + col;
    float s = *o;
    for (int i = start[u]; i < start[u + 1]; i++) {
        const float* p = part + static_cast<size_t>(ents[i].row) * MOE_LATENT + col;
        const size_t d = static_cast<size_t>(split_stride) * MOE_LATENT;
        const float a = __ldg(p), b = __ldg(p + d), c = __ldg(p + 2 * d), e = __ldg(p + 3 * d);
        s += ents[i].w * (a + b + c + e);
    }
    *o = s;
}

template <int BN>
static void gpu_nat_tc_w1w2(const NatTcJob* jobs, const uint32_t* const* metas, int n, const uint8_t* lat_e4m3, const uint8_t* lat_sf,
                            float* hid, uint8_t* he, uint8_t* hs, float* part, cudaStream_t st = mst::main_st) {
    if (n <= 0) return;
    nat_tc_kernel<true, BN / 8, 8, 1><<<dim3(MOE_HIDDEN / 128, 1, n), 256, 0, st>>>(jobs, n, lat_e4m3, lat_sf, hid);
    gpu_mxfp8_quant_dual(hid, nullptr, he, hs, n * BN, MOE_HIDDEN, st);
    nat_tc_w2c_kernel<BN / 8><<<dim3(6, 4, n), 512, 0, st>>>(jobs, metas, n, he, hs, part);
}

template <int K_MAX>
static void gpu_native_sparse(const NatDesc* d, int n, const float* lat_q, float* hid, float* part, cudaStream_t st = mst::main_st) {
    if (n <= 0) return;
    nat_w1_kernel<K_MAX><<<dim3(MOE_HIDDEN / 8, n), 256, 0, st>>>(d, n, lat_q, hid);
    gpu_mxfp8_quant_batch(hid, hid, n * K_MAX, MOE_HIDDEN, st);
    nat_w2_kernel<K_MAX><<<dim3(24, n), 256, 0, st>>>(d, n, hid, part);
}
static void gpu_nat_acc(const int32_t* toks, const int32_t* start, const NatAcc* ents, int n_tok, const float* part, uint32_t split_stride, float* out, cudaStream_t st = mst::main_st) {
    if (n_tok > 0) nat_acc_kernel<<<dim3(n_tok, MOE_LATENT / 256), 256, 0, st>>>(toks, start, ents, n_tok, part, split_stride, out);
}
}  // namespace nc422
