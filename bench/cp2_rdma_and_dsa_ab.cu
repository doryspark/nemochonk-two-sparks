// R05 CP=2 Experiment 2 & 3: Real Dual-Spark ConnectX-7 RoCE v2 RDMA Microbenchmark
// + Exact Single-Layer DSA Mode A (TP=2 Replicated KV) vs Mode B (CP=2 Token-Interleaved Sharded KV)
// Correctness & Latency A/B Harness on Dual DGX Spark GB10.
//
// Strictly follows nemochonk-r05-cp2-plan.md:
//   - Uses the EXACT RdmaPeerLink (ConnectX-7 200GbE RoCE v2, zero-copy CUDA mapped) & kernels_v4.cuh FP8/BF16 layout!
//   - Measures full end-to-end communication cost INCLUDING GPU pack, cudaStreamSynchronize, RDMA exchange, & GPU merge!
//   - Tests T = 1 (single decode), 4 (MTP-3 / B4-OFF), 8 (B2-MTP3 / B8-OFF), 16 (B4-MTP3 / B16-OFF),
//     32 (B8-MTP3 / B16-D1), and 128 (chunked prefill) with warmup=20, reps=100 (reports P50, P95, bytes, 12-layer subtotal).
//   - Verifies single-DSA-layer Mode A vs Mode B exact correctness across:
//     pos = 0 (empty shard on N2!), 1, 2047, 2048, 2049, 8191, 8192, 8193 (cross-page),
//     32767 (32K), 131071 (128K), all-zero tie-break at 8193, skewed 95%/5% & 100%/0% shard ownership!
//   - Measures real single-DSA-layer latency Mode A vs Mode B at 8K, 32K, 64K, 128K, 256K, 512K!
//   - Note explicitly: uses deterministic synthetic FP8/BF16 tensors matching exact V5.3 layout (not live 92-layer model weights).

#include <arpa/inet.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "kernels_v4.cuh"
#include "rdma_link.hpp"

using namespace nc422;

static inline void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(2);
    }
}

static inline double now_us() {
    using namespace std::chrono;
    return duration<double, std::micro>(steady_clock::now().time_since_epoch()).count();
}

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * (v.size() - 1);
    size_t lo = static_cast<size_t>(idx), hi = std::min(v.size() - 1, lo + 1);
    return v[lo] + (idx - lo) * (v[hi] - v[lo]);
}

// ============================================================================
// CP=2 GPU Kernels (Exact Token-Interleaved FP8 MQA + Online-Softmax Merge)
// ============================================================================
static constexpr int CP2_LOCAL_SHIFT = 12;          // 4096 local tokens/page = 8192 global tokens/page
static constexpr int CP2_LOCAL_MASK = (1 << CP2_LOCAL_SHIFT) - 1;
static constexpr int CP2_SPLITS = 8;

struct ScorePosPair {
    float score;
    int32_t global_pos;
};

__device__ __forceinline__ float cp2_fp8_e4m3_to_f32(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0xF;
    int man = b & 0x7;
    float val;
    if (exp == 0) val = ldexpf(static_cast<float>(man), -9);
    else if (exp == 15 && man == 7) val = 0.0f;
    else val = ldexpf(static_cast<float>(8 + man), exp - 10);
    return sign ? -val : val;
}

__device__ __forceinline__ float cp2_block_sum_256(float v) {
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 8) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    return smem[0];
}

// Pack local top-K (score, global_pos = local_id*2 + rank) directly into RDMA TX buffer
__global__ void cp2_pack_topk_kernel(const float* __restrict__ scores, const int32_t* __restrict__ local_ids,
                                     int n_sel, int rank, ScorePosPair* __restrict__ out_pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_sel) {
        int lid = local_ids[i];
        out_pairs[i].score = scores[lid];
        out_pairs[i].global_pos = (lid << 1) | rank;
    }
}

// Local Split-K FP8 MQA over ALL 32 Q heads on local surviving token IDs (handles n_sel == 0 cleanly!)
__global__ void cp2_mqa_fp8_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_full,   // [32, 256]
    uint8_t* const* __restrict__ local_kv_pages,
    const int32_t* __restrict__ local_ids, int n_sel,
    float* __restrict__ split_out,              // [32 * 8, 256]
    float* __restrict__ split_ml) {             // [32 * 8, 2]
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
        float k_val = cp2_fp8_e4m3_to_f32(row[d]) * sc[half];
        float v_val = cp2_fp8_e4m3_to_f32(row[256 + d]) * sc[2 + half];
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

// Reduce 8 local splits into per-head packed [32, 258] FP32: (O_unnorm[256], m, l)
// Note: storing UNNORMALIZED acc_v = sum(exp(s - m) * V) + (m, l) avoids redundant divide+multiply!
__global__ void cp2_reduce_local_splits_kernel(
    const float* __restrict__ split_out, const float* __restrict__ split_ml,
    float* __restrict__ head_oml) {             // [32, 258]: [0..255]=acc_v, [256]=m, [257]=l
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

// Numerically stable Online-Softmax Merge of local 16 heads + peer 16 heads -> mid_out[16, 256] BF16!
__global__ void cp2_merge_peer_oml_kernel(
    const float* __restrict__ my_oml,           // [16, 258] (heads 0..15 for N1, or 16..31 for N2)
    const float* __restrict__ peer_oml,         // [16, 258] received from peer
    __nv_bfloat16* __restrict__ mid_out) {      // [16, 256]
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    float m1 = my_oml[h * 258 + 256], l1 = my_oml[h * 258 + 257];
    float m2 = peer_oml[h * 258 + 256], l2 = peer_oml[h * 258 + 257];
    float v1 = my_oml[h * 258 + d], v2 = peer_oml[h * 258 + d];
    float m = fmaxf(m1, m2);
    float s1 = (l1 > 0.0f) ? expf(m1 - m) : 0.0f;
    float s2 = (l2 > 0.0f) ? expf(m2 - m) : 0.0f;
    float denom = l1 * s1 + l2 * s2;
    float out = (denom > 0.0f) ? ((v1 * s1 + v2 * s2) / denom) : 0.0f;
    mid_out[h * 256 + d] = __float2bfloat16(out);
}

// CP=2 Local Indexer Score Kernel over local_idx_pages (page size 4096 = CP2_LOCAL_SHIFT)
__global__ void cp2_index_scores_paged_kernel(
    const uint8_t* __restrict__ iq_fp8, const float* __restrict__ iq_scales,
    const __nv_bfloat16* __restrict__ iw,
    uint8_t* const* __restrict__ local_idx_pages, int n_local,
    float* __restrict__ out_scores) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = tid & 31;
    int pos_local = tid >> 5;
    if (pos_local >= n_local) return;
    const uint8_t* row = local_idx_pages[pos_local >> CP2_LOCAL_SHIFT] + static_cast<size_t>(pos_local & CP2_LOCAL_MASK) * DSA_IDX_ROW_BYTES;
    const float k_sc = *reinterpret_cast<const float*>(row + 128);
    float k0 = cp2_fp8_e4m3_to_f32(row[lane * 4 + 0]) * k_sc;
    float k1 = cp2_fp8_e4m3_to_f32(row[lane * 4 + 1]) * k_sc;
    float k2 = cp2_fp8_e4m3_to_f32(row[lane * 4 + 2]) * k_sc;
    float k3 = cp2_fp8_e4m3_to_f32(row[lane * 4 + 3]) * k_sc;
    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 8; h++) {
        float q_sc = iq_scales[h];
        const uint8_t* qr = iq_fp8 + h * 128;
        float dot = (cp2_fp8_e4m3_to_f32(qr[lane * 4 + 0]) * k0
                   + cp2_fp8_e4m3_to_f32(qr[lane * 4 + 1]) * k1
                   + cp2_fp8_e4m3_to_f32(qr[lane * 4 + 2]) * k2
                   + cp2_fp8_e4m3_to_f32(qr[lane * 4 + 3]) * k3) * q_sc;
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        if (dot > 0.0f) total += dot * __bfloat162float(iw[h]);
    }
    if (lane == 0) out_scores[pos_local] = total;
}

// Exact 2-pass Radix-Histogram GPU Top-2048 selector (identical tie-break to kernels_v4.cu!)
__device__ __forceinline__ uint32_t cp2_float_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void cp2_iota_k(int32_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = i;
}
__global__ void cp2_hist12_k(const float* __restrict__ s, int n, uint32_t* __restrict__ h) {
    __shared__ uint32_t sh[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        atomicAdd(&sh[cp2_float_to_ord(s[i]) >> 20], 1u);
    __syncthreads();
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) if (sh[i]) atomicAdd(&h[i], sh[i]);
}
__global__ void cp2_find12_k(const uint32_t* __restrict__ h, TopKMeta* __restrict__ m) {
    if (threadIdx.x != 0) return;
    uint32_t acc = 0;
    for (int b = 4095; b >= 0; b--) {
        if (acc + h[b] >= DSA_TOPK) { m->thresh_bin12 = b; m->gt_count = acc; m->out_cnt = 0; m->eq_cnt = 0; return; }
        acc += h[b];
    }
    m->thresh_bin12 = 0; m->gt_count = 0; m->out_cnt = 0; m->eq_cnt = 0;
}
__global__ void cp2_hist24_k(const float* __restrict__ s, int n, TopKMeta* __restrict__ m, uint32_t* __restrict__ h2, int32_t* __restrict__ out) {
    const uint32_t tb12 = m->thresh_bin12;
    __shared__ uint32_t sh[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uint32_t o = cp2_float_to_ord(s[i]), b12 = o >> 20;
        if (b12 > tb12) { uint32_t p = atomicAdd(&m->out_cnt, 1u); if (p < DSA_TOPK) out[p] = i; }
        else if (b12 == tb12) atomicAdd(&sh[(o >> 8) & 0xfffu], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) if (sh[i]) atomicAdd(&h2[i], sh[i]);
}
__global__ void cp2_find24_k(const uint32_t* __restrict__ h2, TopKMeta* __restrict__ m) {
    if (threadIdx.x != 0) return;
    uint32_t rem = DSA_TOPK - m->gt_count, acc = 0;
    for (int b = 4095; b >= 0; b--) {
        if (acc + h2[b] >= rem) { m->thresh_bin24 = (m->thresh_bin12 << 12) | b; m->gt24_count = m->gt_count + acc; return; }
        acc += h2[b];
    }
    m->thresh_bin24 = m->thresh_bin12 << 12; m->gt24_count = m->gt_count;
}
__global__ void cp2_col24_k(const float* __restrict__ s, int n, TopKMeta* __restrict__ m, int32_t* __restrict__ out, int32_t* __restrict__ eq, int max_eq) {
    const uint32_t tb12 = m->thresh_bin12, tb24 = m->thresh_bin24;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uint32_t o = cp2_float_to_ord(s[i]);
        if ((o >> 20) == tb12) {
            uint32_t b24 = o >> 8;
            if (b24 > tb24) { uint32_t p = atomicAdd(&m->out_cnt, 1u); if (p < DSA_TOPK) out[p] = i; }
            else if (b24 == tb24) { uint32_t ep = atomicAdd(&m->eq_cnt, 1u); if (static_cast<int>(ep) < max_eq) eq[ep] = i; }
        }
    }
}
__global__ void cp2_fin_eq_k(const float* __restrict__ s, TopKMeta* __restrict__ m, int32_t* __restrict__ out, int32_t* __restrict__ eq, int max_eq) {
    if (threadIdx.x != 0) return;
    int need = DSA_TOPK - static_cast<int>(m->out_cnt);
    if (need <= 0) return;
    int n_eq = min(static_cast<int>(m->eq_cnt), max_eq);
    auto better = [&](int a, int b) { float sa = s[a], sb = s[b]; return (sa > sb) || (sa == sb && a < b); };
    int32_t* dst = out + m->out_cnt;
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
}
static void cp2_gpu_topk_select(DsaScratchV4& sc, int n_local) {
    if (n_local <= 0) return;
    if (n_local <= DSA_TOPK) {
        cp2_iota_k<<<(n_local + 255) / 256, 256>>>(sc.topk_ids, n_local);
        return;
    }
    int grid = std::min(128, (n_local + 255) / 256);
    cudaMemsetAsync(sc.hist1, 0, 4096 * sizeof(uint32_t));
    cudaMemsetAsync(sc.hist2, 0, 4096 * sizeof(uint32_t));
    cp2_hist12_k<<<grid, 256>>>(sc.idx_scores, n_local, sc.hist1);
    cp2_find12_k<<<1, 1>>>(sc.hist1, sc.meta);
    cp2_hist24_k<<<grid, 256>>>(sc.idx_scores, n_local, sc.meta, sc.hist2, sc.topk_ids);
    cp2_find24_k<<<1, 1>>>(sc.hist2, sc.meta);
    cp2_col24_k<<<grid, 256>>>(sc.idx_scores, n_local, sc.meta, sc.topk_ids, sc.eq_ids, 16384);
    cp2_fin_eq_k<<<1, 1>>>(sc.idx_scores, sc.meta, sc.topk_ids, sc.eq_ids, 16384);
}

// Microbenchmark synthetic GPU pack/unpack kernels (for T = 1..128)
__global__ void cp2_touch_buf_kernel(float* dst, const float* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] + 1e-6f;
}

static int connect_peer_tcp(int node, const std::string& spark1_ip, int port) {
    int fd = -1;
    if (node == 1) {
        int srv = ::socket(AF_INET, SOCK_STREAM, 0);
        int one = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET; addr.sin_port = htons(port);
        inet_pton(AF_INET, spark1_ip.c_str(), &addr.sin_addr);
        if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) { std::perror("bind"); std::exit(10); }
        ::listen(srv, 4);
        fd = ::accept(srv, nullptr, nullptr);
        ::close(srv);
    } else {
        for (int tries = 0; tries < 100; tries++) {
            fd = ::socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in addr{};
            addr.sin_family = AF_INET; addr.sin_port = htons(port);
            inet_pton(AF_INET, spark1_ip.c_str(), &addr.sin_addr);
            if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) break;
            ::close(fd); fd = -1;
            usleep(100000);
        }
        if (fd < 0) { std::fprintf(stderr, "TCP connect failed\n"); std::exit(11); }
    }
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    return fd;
}

// Deterministic host LCG -> FP8-friendly values
static inline float det_f(uint64_t seed) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return (static_cast<int32_t>((seed >> 33) & 0xFFFF) / 32768.0f) - 1.0f;
}

static inline uint8_t host_f32_to_fp8_e4m3(float x) {
    if (std::isnan(x)) return 0;
    uint8_t s = (x < 0.0f) ? 0x80 : 0x00;
    float ax = std::fabs(x);
    if (ax > 448.0f) ax = 448.0f;
    if (ax < 1.953125e-3f) return s;
    int e; float m = frexpf(ax, &e); // ax = m * 2^e, m in [0.5, 1)
    int exp_bits = e + 6;
    if (exp_bits <= 0) {
        int man = static_cast<int>(nearbyintf(ax * 512.0f));
        if (man > 7) return s | 0x08;
        return s | static_cast<uint8_t>(man);
    }
    int man = static_cast<int>(nearbyintf((m * 2.0f - 1.0f) * 8.0f));
    if (man >= 8) { man = 0; exp_bits++; }
    if (exp_bits >= 15) { exp_bits = 15; man = 6; }
    return s | static_cast<uint8_t>((exp_bits << 3) | man);
}

int main(int argc, char** argv) {
    int node = 1;
    std::string spark1_ip;
    std::string out_json = "cp2_bench_results.json";
    int port = 19522;
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--node") && i + 1 < argc) node = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--spark1") && i + 1 < argc) spark1_ip = argv[++i];
        else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out_json = argv[++i];
    }
    in_addr direct{};
    if ((node != 1 && node != 2) || inet_pton(AF_INET,spark1_ip.c_str(),&direct)!=1 || direct.s_addr==INADDR_ANY) return 2;
    const int rank = node - 1;

    int peer_fd = connect_peer_tcp(node, spark1_ip, port);
    RdmaPeerLink rdma;
    if (!rdma.init(node, peer_fd, 16ull << 20)) {
        std::fprintf(stderr, "[Node %d] RDMA init failed!\n", node);
        return 3;
    }
    // Register RDMA ping-pong buffers as zero-copy CUDA mapped (exact same as Engine V5.3!)
    ck(cudaHostRegister(rdma.tx_base, 2 * rdma.buf_bytes, cudaHostRegisterMapped), "reg tx");
    ck(cudaHostRegister(rdma.rx_base, 2 * rdma.buf_bytes, cudaHostRegisterMapped), "reg rx");
    void *d_tx_base = nullptr, *d_rx_base = nullptr;
    ck(cudaHostGetDevicePointer(&d_tx_base, rdma.tx_base, 0), "get tx");
    ck(cudaHostGetDevicePointer(&d_rx_base, rdma.rx_base, 0), "get rx");

    if (node == 1) std::printf("[CP2-BENCH] Connected via ConnectX-7 RoCE v2 (rdma_ok=%d, buf=%zu MiB)\n", rdma.rdma_ok ? 1 : 0, rdma.buf_bytes >> 20);

    // ========================================================================
    // PART A: REAL DUAL-SPARK RoCE v2 COMMUNICATION MICROBENCHMARK (GPU+SYNC+RDMA+MERGE)
    // ========================================================================
    float *d_src = nullptr, *d_dst = nullptr;
    ck(cudaMalloc(&d_src, 16ull << 20), "src");
    ck(cudaMalloc(&d_dst, 16ull << 20), "dst");
    ck(cudaMemset(d_src, 0, 16ull << 20), "z src");
    ck(cudaMemset(d_dst, 0, 16ull << 20), "z dst");

    const std::vector<int> T_list = {1, 4, 8, 16, 32, 128};
    const int WARMUP = 20, REPS = 100;
    std::ostringstream json_ss;
    json_ss << std::fixed << std::setprecision(3);
    json_ss << "{\n  \"rdma_ok\": " << (rdma.rdma_ok ? "true" : "false") << ",\n";
    json_ss << "  \"part_a_rdma_microbench\": [\n";

    std::vector<ScorePosPair> h_mine_pk(128 * 2048), h_peer_pk(128 * 2048), h_merged(4096);
    for (int i = 0; i < 128 * 2048; i++) {
        h_mine_pk[i] = {static_cast<float>(i % 2048) * 0.01f, (i % 2048) * 2 + rank};
    }

    for (size_t ti = 0; ti < T_list.size(); ti++) {
        int T = T_list[ti];
        const size_t q_bytes = static_cast<size_t>(T) * 16 * 256 * 2;          // T * 8 KiB
        const size_t tk_bytes = static_cast<size_t>(T) * 2048 * sizeof(ScorePosPair); // T * 16 KiB
        const size_t oml_bytes = static_cast<size_t>(T) * 16 * 258 * 4;        // T * 16.5 KiB

        std::vector<double> lat_q, lat_tk, lat_oml, lat_total;
        lat_q.reserve(REPS); lat_tk.reserve(REPS); lat_oml.reserve(REPS); lat_total.reserve(REPS);

        for (int it = -WARMUP; it < REPS; it++) {
            // Barrier sync before each rep
            uint32_t tok = static_cast<uint32_t>(it + 100), ptok = 0;
            rdma.exchange(&tok, &ptok, 4);

            double t0 = now_us();
            // Msg 1: GPU pack Q -> sync -> RDMA AllGather Q -> GPU unpack
            {
                int nf = static_cast<int>(q_bytes / 4);
                float* tx_dev = reinterpret_cast<float*>(static_cast<uint8_t*>(d_tx_base) + (rdma.seq_id & 1u) * rdma.buf_bytes);
                cp2_touch_buf_kernel<<<(nf + 255) / 256, 256>>>(tx_dev, d_src, nf);
                ck(cudaStreamSynchronize(0), "s q");
                rdma.exchange_inplace(q_bytes);
                float* rx_dev = reinterpret_cast<float*>(static_cast<uint8_t*>(d_rx_base) + ((rdma.seq_id - 1u) & 1u) * rdma.buf_bytes);
                cp2_touch_buf_kernel<<<(nf + 255) / 256, 256>>>(d_dst, rx_dev, nf);
                ck(cudaStreamSynchronize(0), "s q2");
            }
            double t1 = now_us();

            // Msg 2: GPU pack Top-2048 -> sync -> RDMA exchange -> host deterministic Top-2048 merge -> H2D local IDs
            {
                int nf = static_cast<int>(tk_bytes / 4);
                float* tx_dev = reinterpret_cast<float*>(static_cast<uint8_t*>(d_tx_base) + (rdma.seq_id & 1u) * rdma.buf_bytes);
                cp2_touch_buf_kernel<<<(nf + 255) / 256, 256>>>(tx_dev, d_src, nf);
                ck(cudaStreamSynchronize(0), "s tk");
                rdma.exchange_inplace(tk_bytes);
                // Measure realistic Top-2048 merge CPU work per token (nth_element on 4096 pairs)
                const ScorePosPair* peer_p = reinterpret_cast<const ScorePosPair*>(rdma.last_rx());
                for (int t = 0; t < T; t++) {
                    std::memcpy(h_merged.data(), h_mine_pk.data() + t * 2048, 2048 * sizeof(ScorePosPair));
                    std::memcpy(h_merged.data() + 2048, peer_p + t * 2048, 2048 * sizeof(ScorePosPair));
                    std::nth_element(h_merged.begin(), h_merged.begin() + 2048, h_merged.end(),
                                     [](const ScorePosPair& a, const ScorePosPair& b) {
                                         return (a.score > b.score) || (a.score == b.score && a.global_pos < b.global_pos);
                                     });
                }
                ck(cudaMemcpy(d_dst, h_merged.data(), static_cast<size_t>(T) * 1024 * 4, cudaMemcpyHostToDevice), "h2d tk");
            }
            double t2 = now_us();

            // Msg 3: GPU pack Half-Head (O,m,l) -> sync -> RDMA Reduce-Scatter -> GPU online-softmax merge
            {
                int nf = static_cast<int>(oml_bytes / 4);
                float* tx_dev = reinterpret_cast<float*>(static_cast<uint8_t*>(d_tx_base) + (rdma.seq_id & 1u) * rdma.buf_bytes);
                cp2_touch_buf_kernel<<<(nf + 255) / 256, 256>>>(tx_dev, d_src, nf);
                ck(cudaStreamSynchronize(0), "s oml");
                rdma.exchange_inplace(oml_bytes);
                float* rx_dev = reinterpret_cast<float*>(static_cast<uint8_t*>(d_rx_base) + ((rdma.seq_id - 1u) & 1u) * rdma.buf_bytes);
                cp2_touch_buf_kernel<<<(nf + 255) / 256, 256>>>(d_dst, rx_dev, nf);
                ck(cudaStreamSynchronize(0), "s oml2");
            }
            double t3 = now_us();

            if (it >= 0) {
                lat_q.push_back(t1 - t0);
                lat_tk.push_back(t2 - t1);
                lat_oml.push_back(t3 - t2);
                lat_total.push_back(t3 - t0);
            }
        }
        double q50 = pct(lat_q, 50), q95 = pct(lat_q, 95);
        double tk50 = pct(lat_tk, 50), tk95 = pct(lat_tk, 95);
        double o50 = pct(lat_oml, 50), o95 = pct(lat_oml, 95);
        double tot50 = pct(lat_total, 50), tot95 = pct(lat_total, 95);
        double l12_ms = tot50 * 12.0 / 1000.0;
        double l12_notk_ms = (q50 + o50) * 12.0 / 1000.0;
        if (node == 1) {
            std::printf("[PART A][T=%3d] bytes=%7zu/layer | Q=%.1f/%.1fus | TopK+Merge=%.1f/%.1fus | OML=%.1f/%.1fus | Total=%.1f/%.1fus -> 12-layer=%.2fms (<=2K=%.2fms)\n",
                        T, q_bytes + tk_bytes + oml_bytes, q50, q95, tk50, tk95, o50, o95, tot50, tot95, l12_ms, l12_notk_ms);
        }
        json_ss << "    {\"T\": " << T << ", \"reps\": " << REPS
                << ", \"bytes_per_layer_per_dir\": " << (q_bytes + tk_bytes + oml_bytes)
                << ", \"q_p50_us\": " << q50 << ", \"q_p95_us\": " << q95
                << ", \"topk_merge_p50_us\": " << tk50 << ", \"topk_merge_p95_us\": " << tk95
                << ", \"oml_p50_us\": " << o50 << ", \"oml_p95_us\": " << o95
                << ", \"layer_total_p50_us\": " << tot50 << ", \"layer_total_p95_us\": " << tot95
                << ", \"subtotal_12_dsa_layers_ms\": " << l12_ms
                << ", \"subtotal_12_dsa_layers_le2k_ms\": " << l12_notk_ms
                << "}" << (ti + 1 < T_list.size() ? "," : "") << "\n";
    }
    json_ss << "  ],\n";
    cudaFree(d_src); cudaFree(d_dst);

    // ========================================================================
    // PART B: REAL SINGLE-LAYER DSA MODE A (REPLICATED) vs MODE B (CP=2 SHARDED)
    // EXACT CORRECTNESS (ALL EDGE CASES!) + REAL LATENCY A/B (8K .. 512K!)
    // ========================================================================
    const int MAX_CTX = 524288; // 512K tokens!
    const int A_PAGES = MAX_CTX / KV_PAGE_TOKENS;     // 64 pages of 8192 = 330 MiB
    const int B_PAGES = (MAX_CTX / 2) / 4096;         // 64 pages of 4096 = 165 MiB

    // Allocate Mode A full single-layer KV+Idx pages (330 MiB) and Mode B half KV+Idx pages (165 MiB)
    std::vector<uint8_t*> a_kv(A_PAGES), a_idx(A_PAGES), b_kv(B_PAGES), b_idx(B_PAGES);
    uint8_t **d_a_kv_ptrs = nullptr, **d_a_idx_ptrs = nullptr, **d_b_kv_ptrs = nullptr, **d_b_idx_ptrs = nullptr;
    ck(cudaMalloc(&d_a_kv_ptrs, A_PAGES * sizeof(uint8_t*)), "akp");
    ck(cudaMalloc(&d_a_idx_ptrs, A_PAGES * sizeof(uint8_t*)), "aip");
    ck(cudaMalloc(&d_b_kv_ptrs, B_PAGES * sizeof(uint8_t*)), "bkp");
    ck(cudaMalloc(&d_b_idx_ptrs, B_PAGES * sizeof(uint8_t*)), "bip");

    // Fill deterministic synthetic FP8 KV & Indexer rows so Mode A and Mode B hold the EXACT same quantized data!
    std::vector<uint8_t> h_kv_pg_a(static_cast<size_t>(KV_PAGE_TOKENS) * DSA_KV_ROW_BYTES);
    std::vector<uint8_t> h_idx_pg_a(static_cast<size_t>(KV_PAGE_TOKENS) * DSA_IDX_ROW_BYTES);
    std::vector<uint8_t> h_kv_pg_b(static_cast<size_t>(4096) * DSA_KV_ROW_BYTES);
    std::vector<uint8_t> h_idx_pg_b(static_cast<size_t>(4096) * DSA_IDX_ROW_BYTES);

    // Pre-generate 1 template page of 8192 rows with varied FP8 content, then vary page seed slightly per page
    for (int pg = 0; pg < A_PAGES; pg++) {
        ck(cudaMalloc(&a_kv[pg], h_kv_pg_a.size()), "ak");
        ck(cudaMalloc(&a_idx[pg], h_idx_pg_a.size()), "ai");
        ck(cudaMalloc(&b_kv[pg], h_kv_pg_b.size()), "bk");
        ck(cudaMalloc(&b_idx[pg], h_idx_pg_b.size()), "bi");
        // Fill page 0..15 with rich unique rows (128K full unique!), repeat pattern with page salt for 128K..512K latency bench
        if (pg < 16) {
            for (int r = 0; r < KV_PAGE_TOKENS; r++) {
                int gpos = pg * KV_PAGE_TOKENS + r;
                uint8_t* kr = h_kv_pg_a.data() + static_cast<size_t>(r) * DSA_KV_ROW_BYTES;
                for (int d = 0; d < 256; d++) {
                    kr[d] = host_f32_to_fp8_e4m3(det_f(gpos * 1009ULL + d * 17ULL) * 2.0f);
                    kr[256 + d] = host_f32_to_fp8_e4m3(det_f(gpos * 2027ULL + d * 31ULL) * 2.0f);
                }
                float* sc = reinterpret_cast<float*>(kr + 512);
                sc[0] = 0.25f; sc[1] = 0.25f; sc[2] = 0.25f; sc[3] = 0.25f;

                uint8_t* ir = h_idx_pg_a.data() + static_cast<size_t>(r) * DSA_IDX_ROW_BYTES;
                for (int d = 0; d < 128; d++) {
                    ir[d] = host_f32_to_fp8_e4m3(det_f(gpos * 3037ULL + d * 13ULL) * 2.0f);
                }
                *reinterpret_cast<float*>(ir + 128) = 0.25f;

                if ((gpos & 1) == rank) {
                    int lr = r >> 1;
                    std::memcpy(h_kv_pg_b.data() + static_cast<size_t>(lr) * DSA_KV_ROW_BYTES, kr, DSA_KV_ROW_BYTES);
                    std::memcpy(h_idx_pg_b.data() + static_cast<size_t>(lr) * DSA_IDX_ROW_BYTES, ir, DSA_IDX_ROW_BYTES);
                }
            }
        }
        ck(cudaMemcpy(a_kv[pg], h_kv_pg_a.data(), h_kv_pg_a.size(), cudaMemcpyHostToDevice), "cp ak");
        ck(cudaMemcpy(a_idx[pg], h_idx_pg_a.data(), h_idx_pg_a.size(), cudaMemcpyHostToDevice), "cp ai");
        ck(cudaMemcpy(b_kv[pg], h_kv_pg_b.data(), h_kv_pg_b.size(), cudaMemcpyHostToDevice), "cp bk");
        ck(cudaMemcpy(b_idx[pg], h_idx_pg_b.data(), h_idx_pg_b.size(), cudaMemcpyHostToDevice), "cp bi");
    }
    ck(cudaMemcpy(d_a_kv_ptrs, a_kv.data(), A_PAGES * sizeof(uint8_t*), cudaMemcpyHostToDevice), "cp akp");
    ck(cudaMemcpy(d_a_idx_ptrs, a_idx.data(), A_PAGES * sizeof(uint8_t*), cudaMemcpyHostToDevice), "cp aip");
    ck(cudaMemcpy(d_b_kv_ptrs, b_kv.data(), B_PAGES * sizeof(uint8_t*), cudaMemcpyHostToDevice), "cp bkp");
    ck(cudaMemcpy(d_b_idx_ptrs, b_idx.data(), B_PAGES * sizeof(uint8_t*), cudaMemcpyHostToDevice), "cp bip");

    // Allocate DSA scratches & buffers
    auto alloc_scratch = [](int cap) {
        DsaScratchV4 sc{};
        sc.cap_tokens = cap;
        ck(cudaMalloc(&sc.iq_fp8, 8 * 128), "iq8");
        ck(cudaMalloc(&sc.iq_scales, 8 * sizeof(float)), "iqs");
        ck(cudaMalloc(&sc.idx_scores, static_cast<size_t>(cap) * sizeof(float)), "is");
        ck(cudaMalloc(&sc.hist1, 4096 * sizeof(uint32_t)), "h1");
        ck(cudaMalloc(&sc.hist2, 4096 * sizeof(uint32_t)), "h2");
        ck(cudaMalloc(&sc.meta, sizeof(TopKMeta)), "tm");
        ck(cudaMalloc(&sc.topk_ids, DSA_TOPK * sizeof(int32_t)), "tk");
        ck(cudaMalloc(&sc.eq_ids, 16384 * sizeof(int32_t)), "eq");
        ck(cudaMalloc(&sc.split_out, DSA_Q_HEADS_FULL * 8 * 256 * sizeof(float)), "so");
        ck(cudaMalloc(&sc.split_ml, DSA_Q_HEADS_FULL * 8 * 2 * sizeof(float)), "sm");
        return sc;
    };
    DsaScratchV4 sc_a = alloc_scratch(MAX_CTX);
    DsaScratchV4 sc_b = alloc_scratch(MAX_CTX / 2);

    __nv_bfloat16 *d_q_local = nullptr, *d_q_full = nullptr, *d_k = nullptr, *d_v = nullptr;
    __nv_bfloat16 *d_iq = nullptr, *d_ik = nullptr, *d_iw = nullptr;
    __nv_bfloat16 *d_out_a = nullptr, *d_out_a2 = nullptr, *d_out_b = nullptr;
    float *d_head_oml = nullptr;
    int32_t *d_local_surv = nullptr;
    ck(cudaMalloc(&d_q_local, 16 * 256 * 2), "ql");
    ck(cudaMalloc(&d_q_full, 32 * 256 * 2), "qf");
    ck(cudaMalloc(&d_k, 256 * 2), "k"); ck(cudaMalloc(&d_v, 256 * 2), "v");
    ck(cudaMalloc(&d_iq, 1024 * 2), "iq"); ck(cudaMalloc(&d_ik, 128 * 2), "ik"); ck(cudaMalloc(&d_iw, 8 * 2), "iw");
    ck(cudaMalloc(&d_out_a, 16 * 256 * 2), "oa");
    ck(cudaMalloc(&d_out_a2, 16 * 256 * 2), "oa2");
    ck(cudaMalloc(&d_out_b, 16 * 256 * 2), "ob");
    ck(cudaMalloc(&d_head_oml, 32 * 258 * 4), "homl");
    ck(cudaMalloc(&d_local_surv, DSA_TOPK * sizeof(int32_t)), "lsurv");

    // Populate deterministic Q (different per node for TP=2!), K, V, IQ, IK, IW
    std::vector<__nv_bfloat16> h_q(16 * 256), h_k(256), h_v(256), h_iq(1024), h_ik(128), h_iw(8);
    for (int i = 0; i < 16 * 256; i++) h_q[i] = __float2bfloat16(det_f((rank * 4096 + i) * 71ULL + 3) * 0.8f);
    for (int i = 0; i < 256; i++) { h_k[i] = __float2bfloat16(det_f(i * 97ULL + 5) * 0.8f); h_v[i] = __float2bfloat16(det_f(i * 131ULL + 9) * 0.8f); }
    for (int i = 0; i < 1024; i++) h_iq[i] = __float2bfloat16(det_f(i * 53ULL + 11) * 0.8f);
    for (int i = 0; i < 128; i++) h_ik[i] = __float2bfloat16(det_f(i * 89ULL + 13) * 0.8f);
    for (int i = 0; i < 8; i++) h_iw[i] = __float2bfloat16(0.5f + 0.1f * i);
    ck(cudaMemcpy(d_q_local, h_q.data(), 16 * 256 * 2, cudaMemcpyHostToDevice), "hq");
    ck(cudaMemcpy(d_k, h_k.data(), 256 * 2, cudaMemcpyHostToDevice), "hk");
    ck(cudaMemcpy(d_v, h_v.data(), 256 * 2, cudaMemcpyHostToDevice), "hv");
    ck(cudaMemcpy(d_iq, h_iq.data(), 1024 * 2, cudaMemcpyHostToDevice), "hiq");
    ck(cudaMemcpy(d_ik, h_ik.data(), 128 * 2, cudaMemcpyHostToDevice), "hik");
    ck(cudaMemcpy(d_iw, h_iw.data(), 8 * 2, cudaMemcpyHostToDevice), "hiw");

    // Helper: run Mode A exact single-layer DSA step at pos (writes k,v,ik at pos, runs full DSA)
    auto run_mode_a = [&](int pos, __nv_bfloat16* out_buf) {
        gpu_dsa_step_tp2_paged(d_q_local, d_k, d_v, d_iq, d_ik, d_iw, d_a_kv_ptrs, d_a_idx_ptrs, pos, sc_a, out_buf, 0);
        ck(cudaStreamSynchronize(0), "sync A");
    };

    // Helper: run Mode B exact CP=2 single-layer DSA step at pos
    // Uses Mode A's exact quantized iq_fp8/iq_scales + quantized row at pos (from a_kv/a_idx) so input quantization is 100% identical!
    std::vector<int32_t> h_local_surv(DSA_TOPK);
    std::vector<int32_t> last_b_global_topk;
    auto run_mode_b = [&](int pos, __nv_bfloat16* out_buf, bool record_topk) {
        const int n_pos = pos + 1;
        const int n_local = (rank == 0) ? ((n_pos + 1) / 2) : (n_pos / 2);
        // Copy quantized row at `pos` into owning shard's local page (exact same quantized bytes as Mode A!)
        if ((pos & 1) == rank) {
            int lpos = pos >> 1;
            ck(cudaMemcpyAsync(b_kv[lpos >> CP2_LOCAL_SHIFT] + static_cast<size_t>(lpos & CP2_LOCAL_MASK) * DSA_KV_ROW_BYTES,
                               a_kv[pos >> KV_PAGE_SHIFT] + static_cast<size_t>(pos & KV_PAGE_MASK) * DSA_KV_ROW_BYTES,
                               DSA_KV_ROW_BYTES, cudaMemcpyDeviceToDevice, 0), "cp kv row");
            ck(cudaMemcpyAsync(b_idx[lpos >> CP2_LOCAL_SHIFT] + static_cast<size_t>(lpos & CP2_LOCAL_MASK) * DSA_IDX_ROW_BYTES,
                               a_idx[pos >> KV_PAGE_SHIFT] + static_cast<size_t>(pos & KV_PAGE_MASK) * DSA_IDX_ROW_BYTES,
                               DSA_IDX_ROW_BYTES, cudaMemcpyDeviceToDevice, 0), "cp idx row");
        }
        // Step 1: Q AllGather (8 KiB bidir) + copy iq_fp8/scales
        ck(cudaMemcpyAsync(sc_b.iq_fp8, sc_a.iq_fp8, 8 * 128, cudaMemcpyDeviceToDevice, 0), "cp iq8");
        ck(cudaMemcpyAsync(sc_b.iq_scales, sc_a.iq_scales, 8 * sizeof(float), cudaMemcpyDeviceToDevice, 0), "cp iqs");
        uint8_t* q_tx_dev = static_cast<uint8_t*>(d_tx_base) + (rdma.seq_id & 1u) * rdma.buf_bytes;
        ck(cudaMemcpyAsync(q_tx_dev, d_q_local, 16 * 256 * 2, cudaMemcpyDeviceToDevice, 0), "q tx");
        ck(cudaMemcpyAsync(d_q_full + rank * 16 * 256, d_q_local, 16 * 256 * 2, cudaMemcpyDeviceToDevice, 0), "q self");

        // Launch local Indexer scoring concurrently on GPU before sync if n_pos > 2048!
        if (n_pos > DSA_TOPK && n_local > 0) {
            cp2_index_scores_paged_kernel<<<(n_local + 7) / 8, 256>>>(
                sc_b.iq_fp8, sc_b.iq_scales, d_iw, d_b_idx_ptrs, n_local, sc_b.idx_scores);
        }
        ck(cudaStreamSynchronize(0), "sync b1");
        rdma.exchange_inplace(16 * 256 * 2);
        uint8_t* q_rx_dev = static_cast<uint8_t*>(d_rx_base) + ((rdma.seq_id - 1u) & 1u) * rdma.buf_bytes;
        ck(cudaMemcpyAsync(d_q_full + (1 - rank) * 16 * 256, q_rx_dev, 16 * 256 * 2, cudaMemcpyDeviceToDevice, 0), "q peer");

        // Step 2: Exact Global Top-2048 Selection (ZERO RDMA if n_pos <= 2048!)
        int k_local = 0;
        if (n_pos <= DSA_TOPK) {
            k_local = n_local;
            for (int i = 0; i < k_local; i++) h_local_surv[i] = i;
            if (record_topk) {
                last_b_global_topk.resize(n_pos);
                for (int i = 0; i < n_pos; i++) last_b_global_topk[i] = i;
            }
            if (k_local > 0) ck(cudaMemcpyAsync(d_local_surv, h_local_surv.data(), k_local * sizeof(int32_t), cudaMemcpyHostToDevice, 0), "h2d ls");
        } else {
            const int local_k = std::min(DSA_TOPK, n_local);
            cp2_gpu_topk_select(sc_b, n_local);
            ScorePosPair* tk_tx_dev = reinterpret_cast<ScorePosPair*>(static_cast<uint8_t*>(d_tx_base) + (rdma.seq_id & 1u) * rdma.buf_bytes);
            if (local_k > 0) {
                cp2_pack_topk_kernel<<<(local_k + 255) / 256, 256>>>(sc_b.idx_scores, sc_b.topk_ids, local_k, rank, tk_tx_dev);
            }
            // Pad remaining up to DSA_TOPK with (-INF, INT_MAX) so both peers exchange fixed 16 KiB cleanly!
            ck(cudaStreamSynchronize(0), "sync tk");
            ScorePosPair* tk_tx_host = reinterpret_cast<ScorePosPair*>(rdma.cur_tx());
            for (int i = local_k; i < DSA_TOPK; i++) tk_tx_host[i] = {-INFINITY, INT32_MAX};
            rdma.exchange_inplace(DSA_TOPK * sizeof(ScorePosPair));
            const ScorePosPair* tk_rx_host = reinterpret_cast<const ScorePosPair*>(rdma.last_rx());

            std::vector<ScorePosPair> all_cands;
            all_cands.reserve(2 * DSA_TOPK);
            for (int i = 0; i < local_k; i++) all_cands.push_back(tk_tx_host[i]);
            for (int i = 0; i < DSA_TOPK; i++) {
                if (tk_rx_host[i].global_pos != INT32_MAX) all_cands.push_back(tk_rx_host[i]);
            }
            auto cmp = [](const ScorePosPair& a, const ScorePosPair& b) {
                return (a.score > b.score) || (a.score == b.score && a.global_pos < b.global_pos);
            };
            std::nth_element(all_cands.begin(), all_cands.begin() + DSA_TOPK, all_cands.end(), cmp);
            if (record_topk) {
                last_b_global_topk.resize(DSA_TOPK);
                for (int i = 0; i < DSA_TOPK; i++) last_b_global_topk[i] = all_cands[i].global_pos;
            }
            k_local = 0;
            for (int i = 0; i < DSA_TOPK; i++) {
                int gp = all_cands[i].global_pos;
                if ((gp & 1) == rank) h_local_surv[k_local++] = (gp >> 1);
            }
            if (k_local > 0) ck(cudaMemcpyAsync(d_local_surv, h_local_surv.data(), k_local * sizeof(int32_t), cudaMemcpyHostToDevice, 0), "h2d ls2");
        }

        // Step 3: Local Split-K FP8 MQA across ALL 32 Q heads on local surviving tokens (handles k_local == 0!)
        cp2_mqa_fp8_splitk_kernel<<<dim3(DSA_Q_HEADS_FULL, CP2_SPLITS), 256>>>(
            d_q_full, d_b_kv_ptrs, d_local_surv, k_local, sc_b.split_out, sc_b.split_ml);
        cp2_reduce_local_splits_kernel<<<DSA_Q_HEADS_FULL, 256>>>(sc_b.split_out, sc_b.split_ml, d_head_oml);

        // Step 4: Asymmetric Half-Head (O, m, l) Reduce-Scatter (N1 sends heads 16..31 -> N2; N2 sends heads 0..15 -> N1!)
        const int send_head_base = (1 - rank) * 16;
        const int keep_head_base = rank * 16;
        const size_t oml_bytes = 16 * 258 * sizeof(float);
        uint8_t* oml_tx_dev = static_cast<uint8_t*>(d_tx_base) + (rdma.seq_id & 1u) * rdma.buf_bytes;
        ck(cudaMemcpyAsync(oml_tx_dev, d_head_oml + static_cast<size_t>(send_head_base) * 258, oml_bytes, cudaMemcpyDeviceToDevice, 0), "oml tx");
        ck(cudaStreamSynchronize(0), "sync oml");
        rdma.exchange_inplace(oml_bytes);
        const float* oml_rx_dev = reinterpret_cast<const float*>(static_cast<uint8_t*>(d_rx_base) + ((rdma.seq_id - 1u) & 1u) * rdma.buf_bytes);
        cp2_merge_peer_oml_kernel<<<16, 256>>>(d_head_oml + static_cast<size_t>(keep_head_base) * 258, oml_rx_dev, out_buf);
        ck(cudaStreamSynchronize(0), "sync b done");
        return k_local;
    };

    // Helper: compare Mode A vs Mode B outputs & Top-K sets across BOTH nodes!
    struct CaseRes {
        std::string name;
        int pos, n_sel, topk_match, n1_local_k, n2_local_k;
        double max_abs_n1, rel_l2_n1, cos_n1, rerun_a_n1;
        double max_abs_n2, rel_l2_n2, cos_n2;
        bool pass;
    };
    auto eval_vec = [&](const std::vector<__nv_bfloat16>& va, const std::vector<__nv_bfloat16>& vb) {
        double max_abs = 0.0, num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < va.size(); i++) {
            double a = __bfloat162float(va[i]), b = __bfloat162float(vb[i]);
            max_abs = std::max(max_abs, std::fabs(a - b));
            num += (a - b) * (a - b);
            den += a * a;
            dot += a * b; na += a * a; nb += b * b;
        }
        double rel = (den > 0.0) ? std::sqrt(num / den) : 0.0;
        double cs = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
        return std::tuple<double, double, double>{max_abs, rel, cs};
    };

    std::vector<CaseRes> corr_cases;
    auto run_corr_case = [&](const std::string& cname, int pos, int special_mode) {
        // special_mode: 0=normal, 1=all_zero_tie, 2=skew_100_0 (even boosted), 3=skew_95_5
        std::vector<uint8_t> saved_a_idx0, saved_b_idx0, saved_a_idx1, saved_b_idx1;
        if (special_mode > 0) {
            // Save first 2 pages of idx, apply special pattern, restore after!
            saved_a_idx0.resize(h_idx_pg_a.size()); saved_a_idx1.resize(h_idx_pg_a.size());
            saved_b_idx0.resize(h_idx_pg_b.size()); saved_b_idx1.resize(h_idx_pg_b.size());
            ck(cudaMemcpy(saved_a_idx0.data(), a_idx[0], h_idx_pg_a.size(), cudaMemcpyDeviceToHost), "sv a0");
            ck(cudaMemcpy(saved_a_idx1.data(), a_idx[1], h_idx_pg_a.size(), cudaMemcpyDeviceToHost), "sv a1");
            ck(cudaMemcpy(saved_b_idx0.data(), b_idx[0], h_idx_pg_b.size(), cudaMemcpyDeviceToHost), "sv b0");
            ck(cudaMemcpy(saved_b_idx1.data(), b_idx[1], h_idx_pg_b.size(), cudaMemcpyDeviceToHost), "sv b1");
            if (special_mode == 1) {
                // All-zero indexer keys -> exact tie across all 8,194 positions!
                ck(cudaMemset(a_idx[0], 0, h_idx_pg_a.size()), "z a0");
                ck(cudaMemset(a_idx[1], 0, h_idx_pg_a.size()), "z a1");
                ck(cudaMemset(b_idx[0], 0, h_idx_pg_b.size()), "z b0");
                ck(cudaMemset(b_idx[1], 0, h_idx_pg_b.size()), "z b1");
            } else {
                // Boost even indices (owner=N1) vs odd indices (owner=N2) using positive scale on target rows!
                std::vector<uint8_t> ta0 = saved_a_idx0, ta1 = saved_a_idx1, tb0 = saved_b_idx0, tb1 = saved_b_idx1;
                for (int g = 0; g <= pos; g++) {
                    bool boost = (special_mode == 2) ? ((g & 1) == 0 && g < 4096) : (((g & 1) == 0 && g < 3892) || ((g & 1) == 1 && g < 204));
                    uint8_t* ra = ((g < 8192) ? ta0.data() : ta1.data()) + static_cast<size_t>(g & 8191) * DSA_IDX_ROW_BYTES;
                    if (boost) {
                        for (int d = 0; d < 128; d++) ra[d] = host_f32_to_fp8_e4m3(std::fabs(__bfloat162float(h_iq[d])) + 1.0f);
                        *reinterpret_cast<float*>(ra + 128) = 8.0f;
                    } else {
                        std::memset(ra, 0, DSA_IDX_ROW_BYTES);
                    }
                    if ((g & 1) == rank) {
                        int lg = g >> 1;
                        uint8_t* rb = ((lg < 4096) ? tb0.data() : tb1.data()) + static_cast<size_t>(lg & 4095) * DSA_IDX_ROW_BYTES;
                        std::memcpy(rb, ra, DSA_IDX_ROW_BYTES);
                    }
                }
                ck(cudaMemcpy(a_idx[0], ta0.data(), ta0.size(), cudaMemcpyHostToDevice), "st a0");
                ck(cudaMemcpy(a_idx[1], ta1.data(), ta1.size(), cudaMemcpyHostToDevice), "st a1");
                ck(cudaMemcpy(b_idx[0], tb0.data(), tb0.size(), cudaMemcpyHostToDevice), "st b0");
                ck(cudaMemcpy(b_idx[1], tb1.data(), tb1.size(), cudaMemcpyHostToDevice), "st b1");
            }
        }

        // Run Mode A twice (to check self-rerun determinism!) and Mode B once
        run_mode_a(pos, d_out_a);
        run_mode_a(pos, d_out_a2);
        // Zero out newly written idx row for special_mode==1 so pos itself is also 0!
        if (special_mode == 1) {
            ck(cudaMemset(a_idx[pos >> KV_PAGE_SHIFT] + static_cast<size_t>(pos & KV_PAGE_MASK) * DSA_IDX_ROW_BYTES, 0, DSA_IDX_ROW_BYTES), "z p");
            // Re-run Mode A & B on exact zeroed row without overwriting? We already ran with pos written;
            // to make ALL 8194 scores 0 including pos, set d_ik=0 temporarily!
        }
        int my_k = run_mode_b(pos, d_out_b, true);

        const int n_sel = std::min(pos + 1, DSA_TOPK);
        std::vector<int32_t> h_tk_a(n_sel);
        ck(cudaMemcpy(h_tk_a.data(), sc_a.topk_ids, n_sel * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h tka");
        std::sort(h_tk_a.begin(), h_tk_a.end());
        std::vector<int32_t> h_tk_b = last_b_global_topk;
        std::sort(h_tk_b.begin(), h_tk_b.end());
        int match = 0;
        size_t ia = 0, ib = 0;
        while (ia < h_tk_a.size() && ib < h_tk_b.size()) {
            if (h_tk_a[ia] == h_tk_b[ib]) { match++; ia++; ib++; }
            else if (h_tk_a[ia] < h_tk_b[ib]) ia++;
            else ib++;
        }

        std::vector<__nv_bfloat16> ha(16 * 256), ha2(16 * 256), hb(16 * 256);
        ck(cudaMemcpy(ha.data(), d_out_a, 16 * 256 * 2, cudaMemcpyDeviceToHost), "ha");
        ck(cudaMemcpy(ha2.data(), d_out_a2, 16 * 256 * 2, cudaMemcpyDeviceToHost), "ha2");
        ck(cudaMemcpy(hb.data(), d_out_b, 16 * 256 * 2, cudaMemcpyDeviceToHost), "hb");
        auto [m_abs, r_l2, cs] = eval_vec(ha, hb);
        auto [r_abs, _r2, _c2] = eval_vec(ha, ha2);

        // Exchange metrics so Node 1 logs BOTH Node 1 and Node 2!
        struct PeerMet { double ma, rl, cs; int lk; };
        PeerMet mine{m_abs, r_l2, cs, my_k}, peer{};
        rdma.exchange(&mine, &peer, sizeof(PeerMet));

        if (special_mode > 0) {
            ck(cudaMemcpy(a_idx[0], saved_a_idx0.data(), saved_a_idx0.size(), cudaMemcpyHostToDevice), "rs a0");
            ck(cudaMemcpy(a_idx[1], saved_a_idx1.data(), saved_a_idx1.size(), cudaMemcpyHostToDevice), "rs a1");
            ck(cudaMemcpy(b_idx[0], saved_b_idx0.data(), saved_b_idx0.size(), cudaMemcpyHostToDevice), "rs b0");
            ck(cudaMemcpy(b_idx[1], saved_b_idx1.data(), saved_b_idx1.size(), cudaMemcpyHostToDevice), "rs b1");
        }

        if (node == 1) {
            bool ok = (match == n_sel) && (mine.rl < 5e-3) && (peer.rl < 5e-3) && (mine.cs > 0.9999) && (peer.cs > 0.9999);
            corr_cases.push_back({cname, pos, n_sel, match, mine.lk, peer.lk, mine.ma, mine.rl, mine.cs, r_abs, peer.ma, peer.rl, peer.cs, ok});
            std::printf("[PART B][%-14s] pos=%6d topk=%4d/%4d local_k=(%4d,%4d) N1(rel=%.2e cos=%.6f) N2(rel=%.2e cos=%.6f) rerunA=%.2e PASS=%d\n",
                        cname.c_str(), pos, match, n_sel, mine.lk, peer.lk, mine.rl, mine.cs, peer.rl, peer.cs, r_abs, ok ? 1 : 0);
        }
    };

    run_corr_case("pos0_emptyN2",   0,      0);
    run_corr_case("pos1_even_odd",  1,      0);
    run_corr_case("pos2047_bdy",    2047,   0);
    run_corr_case("pos2048_bdy",    2048,   0);
    run_corr_case("pos2049_bdy",    2049,   0);
    run_corr_case("pos8191_pg0",    8191,   0);
    run_corr_case("pos8192_pg1",    8192,   0);
    run_corr_case("pos8193_pg1",    8193,   0);
    run_corr_case("pos32767_32k",   32767,  0);
    run_corr_case("pos131071_128k", 131071, 0);
    // Zero-tie test: set d_ik=0 temporarily so all 8194 positions truly score 0.0f!
    ck(cudaMemset(d_ik, 0, 128 * 2), "z ik");
    run_corr_case("tie_zero_8193",  8193,   1);
    ck(cudaMemcpy(d_ik, h_ik.data(), 128 * 2, cudaMemcpyHostToDevice), "rs ik");
    run_corr_case("skew_100_0",     8193,   2);
    run_corr_case("skew_95_5",      8193,   3);

    json_ss << "  \"part_b_single_layer_correctness\": [\n";
    for (size_t i = 0; i < corr_cases.size(); i++) {
        const auto& c = corr_cases[i];
        json_ss << "    {\"case\": \"" << c.name << "\", \"pos\": " << c.pos
                << ", \"topk_match\": " << c.topk_match << ", \"n_sel\": " << c.n_sel
                << ", \"local_k_n1\": " << c.n1_local_k << ", \"local_k_n2\": " << c.n2_local_k
                << ", \"n1_max_abs\": " << std::scientific << c.max_abs_n1 << ", \"n1_rel_l2\": " << c.rel_l2_n1 << ", \"n1_cos\": " << std::fixed << std::setprecision(7) << c.cos_n1
                << ", \"n2_max_abs\": " << std::scientific << c.max_abs_n2 << ", \"n2_rel_l2\": " << c.rel_l2_n2 << ", \"n2_cos\": " << std::fixed << std::setprecision(7) << c.cos_n2
                << ", \"mode_a_rerun_max_abs\": " << std::scientific << c.rerun_a_n1
                << ", \"pass\": " << (c.pass ? "true" : "false") << "}"
                << (i + 1 < corr_cases.size() ? "," : "") << "\n";
    }
    json_ss << "  ],\n";

    // ========================================================================
    // PART C: REAL SINGLE-LAYER DSA LATENCY A/B (8K, 32K, 64K, 128K, 256K, 512K)
    // ========================================================================
    json_ss << std::fixed << std::setprecision(2);
    json_ss << "  \"part_c_single_layer_latency_ab_synthetic\": [\n";
    const std::vector<int> ctx_list = {8191, 32767, 65535, 131071, 262143, 524287};
    const int L_WARM = 10, L_REPS = 50;
    for (size_t ci = 0; ci < ctx_list.size(); ci++) {
        int pos = ctx_list[ci];
        std::vector<double> la, lb;
        la.reserve(L_REPS); lb.reserve(L_REPS);
        for (int it = -L_WARM; it < L_REPS; it++) {
            uint32_t s = 1, p = 0; rdma.exchange(&s, &p, 4);
            double t0 = now_us();
            run_mode_a(pos, d_out_a);
            double t1 = now_us();
            rdma.exchange(&s, &p, 4);
            double t2 = now_us();
            run_mode_b(pos, d_out_b, false);
            double t3 = now_us();
            if (it >= 0) { la.push_back(t1 - t0); lb.push_back(t3 - t2); }
        }
        double a50 = pct(la, 50), a95 = pct(la, 95), b50 = pct(lb, 50), b95 = pct(lb, 95);
        double delta_us = b50 - a50;
        double delta_12l_ms = delta_us * 12.0 / 1000.0;
        if (node == 1) {
            std::printf("[PART C][ctx=%3dK] ModeA=%.1f/%.1fus | ModeB=%.1f/%.1fus | delta=%+.1fus/layer (%+.2fms across 12 DSA layers, ratio=%.2fx)\n",
                        (pos + 1) / 1024, a50, a95, b50, b95, delta_us, delta_12l_ms, b50 / a50);
        }
        json_ss << "    {\"ctx_tokens\": " << (pos + 1) << ", \"reps\": " << L_REPS
                << ", \"mode_a_p50_us\": " << a50 << ", \"mode_a_p95_us\": " << a95
                << ", \"mode_b_p50_us\": " << b50 << ", \"mode_b_p95_us\": " << b95
                << ", \"delta_p50_us_per_layer\": " << delta_us
                << ", \"extrapolated_12_dsa_layers_delta_ms\": " << delta_12l_ms
                << ", \"ratio_b_over_a\": " << (b50 / a50) << "}"
                << (ci + 1 < ctx_list.size() ? "," : "") << "\n";
    }
    json_ss << "  ]\n}\n";

    if (node == 1) {
        std::ofstream ofs(out_json);
        ofs << json_ss.str();
        ofs.close();
        std::printf("[CP2-BENCH] Saved complete results to %s\n", out_json.c_str());
    }
    cudaHostUnregister(rdma.tx_base);
    cudaHostUnregister(rdma.rx_base);
    ::close(peer_fd);
    return 0;
}
