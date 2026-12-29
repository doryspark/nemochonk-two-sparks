// Benchmark V3 separate rANS unpack + V4 PTX-e2m1 MXFP4 vs V4 Fused On-the-Fly rANS+MXFP4 on a REAL compressed expert!
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

static void ck(cudaError_t e, const char* m) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", m, cudaGetErrorString(e)); std::exit(1); }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float init_lut_reg(int lane) {
    static constexpr float vals[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return vals[lane & 15];
}

__device__ __forceinline__ float2 dec_byte_e2m1(uint32_t byte_val) {
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    __half2 h2(h2r);
    return __half22float2(h2);
}

struct RansSegDesc { const uint8_t* src; uint8_t* pair; uint8_t which; };

__global__ void unpack_scales_k(const RansSegDesc* __restrict__ segs, int n_segs) {
    constexpr uint32_t W_B = 5505024u, N_STREAMS = 42u, STEPS = 256u, HEAD = 1024u, L = 8388608u;
    const int seg_id = blockIdx.y;
    const RansSegDesc sd = segs[seg_id];
    const uint8_t* __restrict__ src = sd.src;
    uint8_t* __restrict__ dst = sd.pair + W_B;
    __shared__ uint32_t s_table[256];
    const uint32_t* g_table = reinterpret_cast<const uint32_t*>(src);
    for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) s_table[i] = g_table[i];
    __syncthreads();
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (j >= N_STREAMS) return;
    uint32_t pos = reinterpret_cast<const uint32_t*>(src + HEAD)[j];
    uint32_t a = reinterpret_cast<const uint32_t*>(src + pos)[lane];
    pos += 128u;
    const uint32_t lml = (1u << lane) - 1u;
    for (uint32_t t = 0; t < STEPS; t++) {
        uint32_t g = j * STEPS + t;
        uint32_t cell = s_table[a & 255u];
        uint32_t sym = cell & 255u, freq = (cell >> 8) & 511u, d = cell >> 17;
        a = (a >> 8) * freq + d;
        dst[32u * g + lane] = static_cast<uint8_t>(sym);
        uint32_t need = (a < L) ? 1u : 0u;
        uint32_t ballot = __ballot_sync(0xffffffffu, need);
        if (ballot) {
            if (need) a = (a << 8) | __ldg(src + pos + __popc(ballot & lml));
            pos += __popc(ballot);
        }
    }
}

__global__ void unpack_weights_k(const RansSegDesc* __restrict__ segs, int n_segs) {
    constexpr uint32_t W_B = 5505024u, N_STREAMS = 336u, STEPS = 1024u, HEAD = 7040u, L = 8388608u;
    const int seg_id = blockIdx.y;
    const RansSegDesc sd = segs[seg_id];
    const uint8_t* __restrict__ src = sd.src;
    uint8_t* __restrict__ pair = sd.pair;
    const bool is_w2 = (sd.which == 2);
    __shared__ uint32_t s_table[1536];
    const uint32_t* g_table = reinterpret_cast<const uint32_t*>(src);
    for (uint32_t i = threadIdx.x; i < 1536u; i += blockDim.x) s_table[i] = g_table[i];
    __syncthreads();
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (j >= N_STREAMS) return;
    uint32_t pos = reinterpret_cast<const uint32_t*>(src + HEAD)[j];
    uint32_t a = reinterpret_cast<const uint32_t*>(src + pos)[lane];
    pos += 128u;
    const uint32_t* mask_base = is_w2 ? reinterpret_cast<const uint32_t*>(src + 6144u) : nullptr;
    const uint32_t lml = (1u << lane) - 1u;
    for (uint32_t t = 0; t < STEPS; t++) {
        uint32_t g = j * STEPS + t;
        int sf_val = static_cast<int>(pair[W_B + g]) - 117;
        uint32_t table = static_cast<uint32_t>(sf_val < 0 ? 0 : (sf_val > 4 ? 4 : sf_val));
        if (is_w2 && ((__ldg(mask_base + (g % 224u)) >> lane) & 1u)) table = 5u;
        uint32_t cell = s_table[(table << 8) + (a & 255u)];
        uint32_t sym = cell & 255u, freq = (cell >> 8) & 511u, d = cell >> 17;
        a = (a >> 8) * freq + d;
        uint32_t hi = __shfl_down_sync(0xffffffffu, sym, 1);
        uint32_t b0 = sym | (hi << 4);
        uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 2);
        uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 4);
        uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 6);
        if ((lane & 7u) == 0u) reinterpret_cast<uint32_t*>(pair + 16u * g)[lane >> 3] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        uint32_t need = (a < L) ? 1u : 0u;
        uint32_t ballot = __ballot_sync(0xffffffffu, need);
        if (ballot) {
            if (need) a = (a << 8) | __ldg(src + pos + __popc(ballot & lml));
            pos += __popc(ballot);
        }
    }
}

template <int K_MAX>
__global__ void v4_gemm_e2m1(const uint8_t* __restrict__ w_q, const uint8_t* __restrict__ w_sf,
                             const float* __restrict__ x_q_batch, float* __restrict__ out_batch,
                             int rows, int cols, int K) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int lane = threadIdx.x & 31;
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
        float2 p0 = dec_byte_e2m1(w32 & 0xffu);
        float2 p1 = dec_byte_e2m1((w32 >> 8) & 0xffu);
        float2 p2 = dec_byte_e2m1((w32 >> 16) & 0xffu);
        float2 p3 = dec_byte_e2m1((w32 >> 24) & 0xffu);
        int x4_idx = cb * 8 + word_in_blk * 2;
        #pragma unroll
        for (int k = 0; k < K_MAX; k++) {
            if (k < K) {
                const float4* x4 = reinterpret_cast<const float4*>(x_q_batch + static_cast<size_t>(k) * cols);
                float4 xa = x4[x4_idx], xb = x4[x4_idx + 1];
                float part = p0.x * xa.x + p0.y * xa.y + p1.x * xa.z + p1.y * xa.w +
                             p2.x * xb.x + p2.y * xb.y + p3.x * xb.z + p3.y * xb.w;
                acc[k] += part * sc;
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < K_MAX; k++) {
        if (k < K) {
            float s = warp_sum(acc[k]);
            if (lane == 0) out_batch[static_cast<size_t>(k) * rows + r] = s;
        }
    }
}

template <int K_MAX>
__global__ void fused_rans_w1_k(const uint8_t* __restrict__ w_comp, const uint8_t* __restrict__ sf_buf,
                                const float* __restrict__ x_q_batch, float* __restrict__ out_batch, int K) {
    constexpr uint32_t N_STREAMS = 336u, STEPS = 1024u, HEAD = 7040u, L = 8388608u;
    constexpr uint32_t GPR = 48u, ROWS = 7168u, COLS = 1536u;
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
    const uint32_t lml = (1u << lane) - 1u;

    uint32_t g0 = j * STEPS;
    uint32_t cur_row = g0 / GPR;
    uint32_t cur_blk = g0 - cur_row * GPR;
    float row_acc[K_MAX];
    #pragma unroll
    for (int k = 0; k < K_MAX; k++) row_acc[k] = 0.0f;

    auto flush = [&](uint32_t r) {
        #pragma unroll
        for (int k = 0; k < K_MAX; k++) {
            if (k < K) {
                float s = warp_sum(row_acc[k]);
                if (lane == 0) atomicAdd(&out_batch[static_cast<size_t>(k) * ROWS + r], s);
                row_acc[k] = 0.0f;
            }
        }
    };

    for (uint32_t t = 0; t < STEPS; t++) {
        uint32_t g = g0 + t;
        uint8_t sf_u8 = sf_buf[g];
        int sf_val = static_cast<int>(sf_u8) - 117;
        uint32_t table = static_cast<uint32_t>(sf_val < 0 ? 0 : (sf_val > 4 ? 4 : sf_val));
        uint32_t cell = s_table[(table << 8) + (a & 255u)];
        uint32_t sym = cell & 255u, freq = (cell >> 8) & 511u, d = cell >> 17;
        a = (a >> 8) * freq + d;

        float sc = (sf_u8 == 0) ? 5.877471754111438e-39f : __uint_as_float(static_cast<uint32_t>(sf_u8) << 23);
        float w_val = __shfl_sync(0xffffffffu, lut_reg, sym) * sc;
        uint32_t col = cur_blk * 32u + lane;
        #pragma unroll
        for (int k = 0; k < K_MAX; k++) {
            if (k < K) row_acc[k] = fmaf(w_val, x_q_batch[static_cast<size_t>(k) * COLS + col], row_acc[k]);
        }
        cur_blk++;
        if (cur_blk == GPR) { flush(cur_row); cur_row++; cur_blk = 0; }

        uint32_t need = (a < L) ? 1u : 0u;
        uint32_t ballot = __ballot_sync(0xffffffffu, need);
        if (ballot) {
            if (need) a = (a << 8) | __ldg(w_comp + pos + __popc(ballot & lml));
            pos += __popc(ballot);
        }
    }
    if (cur_blk > 0) flush(cur_row);
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;  // OFFSET LENGTH SHARD
    const char* shard = argv[3];
    std::ifstream f(shard, std::ios::binary);
    uint64_t fpos = std::strtoull(argv[1], nullptr, 10);
    uint64_t comp_z = std::strtoull(argv[2], nullptr, 10);

    uint8_t* comp_host = reinterpret_cast<uint8_t*>(
        mmap(nullptr, (comp_z + 4095ull) & ~4095ull, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    madvise(comp_host, comp_z, MADV_HUGEPAGE);
    f.seekg(fpos);
    f.read(reinterpret_cast<char*>(comp_host), comp_z);

    int32_t sizes[4];
    std::memcpy(sizes, comp_host, 16);
    uint32_t off[4], cur = 128u;
    for (int j = 0; j < 4; j++) { off[j] = cur; cur += std::abs(sizes[j]); }

    uint8_t* d_pair; RansSegDesc* d_sd;
    float *d_x, *d_out1, *d_out2;
    ck(cudaMalloc(&d_pair, 5849088), "pair");
    ck(cudaMalloc(&d_sd, 2 * sizeof(RansSegDesc)), "sd");
    ck(cudaMalloc(&d_x, 4 * 1536 * 4), "x");
    ck(cudaMalloc(&d_out1, 4 * 7168 * 4), "o1");
    ck(cudaMalloc(&d_out2, 4 * 7168 * 4), "o2");

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hx(4 * 1536);
    for (auto& v : hx) v = dist(rng);
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "cx");

    RansSegDesc h_s{comp_host + off[1], d_pair, 1};
    RansSegDesc h_w{comp_host + off[0], d_pair, 0};
    ck(cudaMemcpy(d_sd, &h_s, sizeof(h_s), cudaMemcpyHostToDevice), "cs");
    ck(cudaMemcpy(d_sd + 1, &h_w, sizeof(h_w), cudaMemcpyHostToDevice), "cw");

    // Unpack scales once
    unpack_scales_k<<<dim3(7, 1), 192>>>(d_sd, 1);
    unpack_weights_k<<<dim3(42, 1), 256>>>(d_sd + 1, 1);
    v4_gemm_e2m1<4><<<7168 / 8, 256>>>(d_pair, d_pair + 5505024, d_x, d_out1, 7168, 1536, 4);

    ck(cudaMemset(d_out2, 0, 4 * 7168 * 4), "z2");
    fused_rans_w1_k<4><<<42, 256>>>(comp_host + off[0], d_pair + 5505024, d_x, d_out2, 4);

    std::vector<float> o1(4 * 7168), o2(4 * 7168);
    ck(cudaMemcpy(o1.data(), d_out1, o1.size() * 4, cudaMemcpyDeviceToHost), "d1");
    ck(cudaMemcpy(o2.data(), d_out2, o2.size() * 4, cudaMemcpyDeviceToHost), "d2");
    float max_diff = 0.0f, max_ref = 0.0f;
    for (size_t i = 0; i < o1.size(); i++) {
        max_diff = std::max(max_diff, std::fabs(o1[i] - o2[i]));
        max_ref = std::max(max_ref, std::fabs(o1[i]));
    }
    std::printf("Fused rANS+MXFP4 W1 (T=4) vs Separate Unpack+GEMM: max_abs=%.3e (rel=%.3e)\n",
                max_diff, max_diff / (max_ref + 1e-9f));

    cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
    auto bench = [&](const char* name, auto fn) {
        for (int i = 0; i < 5; i++) fn();
        ck(cudaEventRecord(e0), "r0");
        for (int i = 0; i < 50; i++) fn();
        ck(cudaEventRecord(e1), "r1");
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0; ck(cudaEventElapsedTime(&ms, e0, e1), "el");
        std::printf("  %-36s: %7.2f us (W1 only; x2 = %.2f us/expert)\n", name, ms * 1000.0f / 50, ms * 2000.0f / 50);
    };

    bench("Separate: unpack_s + unpack_w + e2m1 T=1", [&]() {
        unpack_scales_k<<<dim3(7,1), 192>>>(d_sd, 1);
        unpack_weights_k<<<dim3(42,1), 256>>>(d_sd + 1, 1);
        v4_gemm_e2m1<1><<<7168/8, 256>>>(d_pair, d_pair + 5505024, d_x, d_out1, 7168, 1536, 1);
    });
    bench("Fused:    unpack_s + fused_rans T=1", [&]() {
        unpack_scales_k<<<dim3(7,1), 192>>>(d_sd, 1);
        cudaMemsetAsync(d_out2, 0, 1 * 7168 * 4);
        fused_rans_w1_k<1><<<42, 256>>>(comp_host + off[0], d_pair + 5505024, d_x, d_out2, 1);
    });
    bench("Separate: unpack_s + unpack_w + e2m1 T=4", [&]() {
        unpack_scales_k<<<dim3(7,1), 192>>>(d_sd, 1);
        unpack_weights_k<<<dim3(42,1), 256>>>(d_sd + 1, 1);
        v4_gemm_e2m1<4><<<7168/8, 256>>>(d_pair, d_pair + 5505024, d_x, d_out1, 7168, 1536, 4);
    });
    bench("Fused:    unpack_s + fused_rans T=4", [&]() {
        unpack_scales_k<<<dim3(7,1), 192>>>(d_sd, 1);
        cudaMemsetAsync(d_out2, 0, 4 * 7168 * 4);
        fused_rans_w1_k<4><<<42, 256>>>(comp_host + off[0], d_pair + 5505024, d_x, d_out2, 4);
    });
    return 0;
}
