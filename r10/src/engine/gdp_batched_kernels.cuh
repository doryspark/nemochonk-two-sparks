#pragma once
// R07 V7.5: batched GDP (linear attention) prefill. Same arithmetic, same reduction order as the
// per-token kernels; every (head, value-row) state is independent, so one launch can walk all T tokens.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "kernels_v4.cuh"
#include "cp2_kernels.cuh"

namespace nc422 {

struct GdpBatchedScratch {
    float* meta = nullptr;   // [T, 20, 8] = q,k0,k1,k2 scale, 3 rates, decay
    float* raw = nullptr;    // [T, 20, 64] un-gated reads
    bool init(int T) {
        return cudaMalloc(&meta, static_cast<size_t>(T) * GDP_HEADS_LOCAL * 16 * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&raw, static_cast<size_t>(T) * GDP_HEADS_LOCAL * 64 * sizeof(float)) == cudaSuccess;
    }
    void destroy() { if (meta) cudaFree(meta); if (raw) cudaFree(raw); meta = raw = nullptr; }
};

// Out-of-place causal conv (kernel 4) + SiLU. win = [C, 3] last raw inputs, updated afterwards.
__global__ void gdp_conv_batched_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                        const __nv_bfloat16* __restrict__ win, __nv_bfloat16* __restrict__ out, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    __nv_bfloat16 a[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int tt = t - 3 + i;
        if (tt >= 0) a[i] = x[static_cast<size_t>(tt) * C + c];
        else a[i] = win[c * 3 + i + t];
    }
    float z = __bfloat162float(a[0]) * __bfloat162float(w[4 * c + 0]) + __bfloat162float(a[1]) * __bfloat162float(w[4 * c + 1]) +
              __bfloat162float(a[2]) * __bfloat162float(w[4 * c + 2]) + __bfloat162float(a[3]) * __bfloat162float(w[4 * c + 3]);
    out[static_cast<size_t>(t) * C + c] = __float2bfloat16(z / (1.0f + expf(-z)));
}

__global__ void gdp_conv_window_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ win, int C, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;   // requires T >= 3
    if (c >= C) return;
    for (int i = 0; i < 3; i++) win[c * 3 + i] = x[static_cast<size_t>(T - 3 + i) * C + c];
}

__global__ void gdp_meta_batched_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ dec, const __nv_bfloat16* __restrict__ beta,
                                        const __nv_bfloat16* __restrict__ A_log, const __nv_bfloat16* __restrict__ dt_bias,
                                        float* __restrict__ meta) {
    const int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const __nv_bfloat16* vec = (wid == 0) ? q + static_cast<size_t>(t) * 2560 + h * 128
                                          : k + static_cast<size_t>(t) * 7680 + (h * 3 + wid - 1) * 128;
    float v0 = __bfloat162float(vec[lane * 4 + 0]), v1 = __bfloat162float(vec[lane * 4 + 1]);
    float v2 = __bfloat162float(vec[lane * 4 + 2]), v3 = __bfloat162float(vec[lane * 4 + 3]);
    float sc = rsqrtf(cp2_warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) + 1e-6f);
    if (wid == 0) sc *= (1.0f / sqrtf(128.0f));
    float* m = meta + (static_cast<size_t>(t) * GDP_HEADS_LOCAL + h) * 8;
    if (lane == 0) {
        m[wid] = sc;
        if (wid < 3) m[4 + wid] = 1.0f / (1.0f + expf(-__bfloat162float(beta[static_cast<size_t>(t) * 60 + h * 3 + wid])));
        else {
            float a = __bfloat162float(dec[static_cast<size_t>(t) * 20 + h]) + __bfloat162float(dt_bias[h]);
            float sp = (a > 20.0f) ? a : log1pf(expf(a));
            m[7] = expf(fmaxf(-20.0f, -expf(__bfloat162float(A_log[h])) * sp));
        }
    }
}

// Block = half a head (32 value rows); 4 warps x 8 rows, state held in registers for all T tokens.
__device__ __forceinline__ void gdp_recur_body(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                                              const __nv_bfloat16* __restrict__ v, const float* __restrict__ meta,
                                              float* __restrict__ ssm_state, float* __restrict__ raw, int T, int h) {
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x & 1) * 32 + (threadIdx.x >> 5) * 8;
    float4* S = reinterpret_cast<float4*>(ssm_state + static_cast<size_t>(h) * 64 * 128 + r0 * 128 + lane * 4);
    float4 s[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) s[i] = S[i * 32];
    auto ld = [lane](const __nv_bfloat16* p, float sc) -> float4 {
        uint2 u = __ldg(reinterpret_cast<const uint2*>(p + lane * 4));
        float4 f;   // BF16 -> FP32 is a 16-bit shift
        f.x = __uint_as_float(u.x << 16) * sc; f.y = __uint_as_float(u.x & 0xffff0000u) * sc;
        f.z = __uint_as_float(u.y << 16) * sc; f.w = __uint_as_float(u.y & 0xffff0000u) * sc;
        return f;
    };
    for (int t = 0; t < T; t++) {
        const float* m = meta + (static_cast<size_t>(t) * GDP_HEADS_LOCAL + h) * 8;
        const __nv_bfloat16* kt = k + static_cast<size_t>(t) * 7680 + h * 3 * 128;
        const __nv_bfloat16* vt = v + static_cast<size_t>(t) * 3840 + h * 3 * 64 + r0;
        const float decay = __ldg(m + 7);
        #pragma unroll
        for (int i = 0; i < 8; i++) { s[i].x *= decay; s[i].y *= decay; s[i].z *= decay; s[i].w *= decay; }
        #pragma unroll
        for (int u = 0; u < 3; u++) {
            const float4 kk = ld(kt + u * 128, __ldg(m + 1 + u));
            const float rate = __ldg(m + 4 + u);
            float d[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) d[i] = s[i].x * kk.x + s[i].y * kk.y + s[i].z * kk.z + s[i].w * kk.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                #pragma unroll
                for (int i = 0; i < 8; i++) d[i] += __shfl_xor_sync(0xffffffffu, d[i], off);
            }
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                float diff = (__bfloat162float(vt[u * 64 + i]) - d[i]) * rate;
                s[i].x = fmaf(diff, kk.x, s[i].x); s[i].y = fmaf(diff, kk.y, s[i].y);
                s[i].z = fmaf(diff, kk.z, s[i].z); s[i].w = fmaf(diff, kk.w, s[i].w);
            }
        }
        const float4 qq = ld(q + static_cast<size_t>(t) * 2560 + h * 128, __ldg(m));
        float d[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) d[i] = s[i].x * qq.x + s[i].y * qq.y + s[i].z * qq.z + s[i].w * qq.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int i = 0; i < 8; i++) d[i] += __shfl_xor_sync(0xffffffffu, d[i], off);
        }
        if (lane < 8) {
            float o = d[0];
            #pragma unroll
            for (int i = 1; i < 8; i++) if (lane == i) o = d[i];
            raw[(static_cast<size_t>(t) * GDP_HEADS_LOCAL + h) * 64 + r0 + lane] = o;
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) S[i * 32] = s[i];
}

__global__ void gdp_recurrence_batched_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                                              const __nv_bfloat16* __restrict__ v, const float* __restrict__ meta,
                                              float* __restrict__ ssm_state, float* __restrict__ raw, int T) {
    gdp_recur_body(q, k, v, meta, ssm_state, raw, T, blockIdx.x >> 1);
}

__global__ void gdp_post_batched_kernel(const float* __restrict__ raw, const __nv_bfloat16* __restrict__ gate,
                                        const __nv_bfloat16* __restrict__ o_norm_w, __nv_bfloat16* __restrict__ out) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;      // 1 warp per (t, head)
    const int h = blockIdx.x * (blockDim.x >> 5) + wid, t = blockIdx.y;
    if (h >= GDP_HEADS_LOCAL) return;
    const size_t b = (static_cast<size_t>(t) * GDP_HEADS_LOCAL + h) * 64;
    float x[2];
    for (int i = 0; i < 2; i++) {
        float rd = __bfloat162float(__float2bfloat16(raw[b + lane + 32 * i]));
        float g = __bfloat162float(gate[b + lane + 32 * i]);
        x[i] = rd * (g / (1.0f + expf(-g)));
    }
    float inv = rsqrtf(cp2_warp_sum(x[0] * x[0] + x[1] * x[1]) / 64.0f + 1e-5f);
    for (int i = 0; i < 2; i++)
        out[b + lane + 32 * i] = __float2bfloat16(x[i] * inv * __bfloat162float(o_norm_w[h * 64 + lane + 32 * i]));
}

// q/k/v are raw projections; qs/ks/vs receive post-conv values (must not alias).
static void gpu_gdp_batched_tp2(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                                __nv_bfloat16* qs, __nv_bfloat16* ks, __nv_bfloat16* vs,
                                const __nv_bfloat16* dec, const __nv_bfloat16* beta, const __nv_bfloat16* gate,
                                const __nv_bfloat16* qw, const __nv_bfloat16* kw, const __nv_bfloat16* vw,
                                const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* o_norm_w,
                                __nv_bfloat16* win, float* state, const GdpBatchedScratch& sc, __nv_bfloat16* mid_out,
                                int T, cudaStream_t st = mst::main_st) {
    gdp_conv_batched_kernel<<<dim3(10, T), 256, 0, st>>>(q, qw, win, qs, 2560);
#ifdef GDP_DEBUG
    { cudaError_t e = cudaDeviceSynchronize(); std::printf("stage 1 err %d\n", (int)e); }
#endif
    gdp_conv_batched_kernel<<<dim3(30, T), 256, 0, st>>>(k, kw, win + 2560 * 3, ks, 7680);
#ifdef GDP_DEBUG
    { cudaError_t e = cudaDeviceSynchronize(); std::printf("stage 2 err %d\n", (int)e); }
#endif
    gdp_conv_batched_kernel<<<dim3(15, T), 256, 0, st>>>(v, vw, win + (2560 + 7680) * 3, vs, 3840);
#ifdef GDP_DEBUG
    { cudaError_t e = cudaDeviceSynchronize(); std::printf("stage 3 err %d\n", (int)e); }
#endif
    gdp_conv_window_kernel<<<10, 256, 0, st>>>(q, win, 2560, T);
#ifdef GDP_DEBUG
    { cudaError_t e = cudaDeviceSynchronize(); std::printf("stage 4 err %d\n", (int)e); }
#endif
    gdp_conv_window_kernel<<<30, 256, 0, st>>>(k, win + 2560 * 3, 7680, T);
#ifdef GDP_DEBUG
    { cudaError_t e = cudaDeviceSynchronize(); std::printf("stage 5 err %d\n", (int)e); }
#endif
    gdp_conv_window_kernel<<<15, 256, 0, st>>>(v, win + (2560 + 7680) * 3, 3840, T);
#ifdef GDP_DEBUG
    { cudaError_t e = cudaDeviceSynchronize(); std::printf("stage 6 err %d\n", (int)e); }
#endif
    gdp_meta_batched_kernel<<<dim3(GDP_HEADS_LOCAL, T), 128, 0, st>>>(qs, ks, dec, beta, A_log, dt_bias, sc.meta);
#ifdef GDP_DEBUG
    { cudaError_t e = cudaDeviceSynchronize(); std::printf("stage 7 err %d\n", (int)e); }
#endif
    gdp_recurrence_batched_kernel<<<GDP_HEADS_LOCAL * 2, 128, 0, st>>>(qs, ks, vs, sc.meta, state, sc.raw, T);
#ifdef GDP_DEBUG
    { cudaError_t e = cudaDeviceSynchronize(); std::printf("stage 8 err %d\n", (int)e); }
#endif
    gdp_post_batched_kernel<<<dim3((GDP_HEADS_LOCAL + 7) / 8, T), 256, 0, st>>>(sc.raw, gate, o_norm_w, mid_out);
#ifdef GDP_DEBUG
    { cudaError_t e = cudaDeviceSynchronize(); std::printf("stage 9 err %d\n", (int)e); }
#endif
}


// ---------- One token for each of n different requests in one launch (decode of many users) ----------
// win/state (and optional snapshot targets) are the request's layer-0 pointers; `layer` advances them.
struct GdpTok { int32_t t; int32_t pad; __nv_bfloat16* win; float* state; __nv_bfloat16* win_snap; float* state_snap; };
static constexpr size_t GDP_WIN_N = static_cast<size_t>(GDP_CONV_CH_LOCAL) * 3, GDP_STATE_N = static_cast<size_t>(GDP_HEADS_LOCAL) * 64 * 128;

__global__ void gdp_multi_conv_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v,
                                      const __nv_bfloat16* __restrict__ qw, const __nv_bfloat16* __restrict__ kw, const __nv_bfloat16* __restrict__ vw,
                                      const GdpTok* __restrict__ tk, int n, int layer) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (blockIdx.y >= n || c >= GDP_CONV_CH_LOCAL) return;
    const GdpTok g = tk[blockIdx.y];
    __nv_bfloat16* win = g.win + layer * GDP_WIN_N + static_cast<size_t>(c) * 3;
    __nv_bfloat16* x; const __nv_bfloat16* w;
    if (c < 2560) { x = q + static_cast<size_t>(g.t) * 2560 + c; w = qw + 4 * c; }
    else if (c < 2560 + 7680) { c -= 2560; x = k + static_cast<size_t>(g.t) * 7680 + c; w = kw + 4 * c; }
    else { c -= 2560 + 7680; x = v + static_cast<size_t>(g.t) * 3840 + c; w = vw + 4 * c; }
    const __nv_bfloat16 a = win[0], b = win[1], d = win[2], e = *x;
    float z = __bfloat162float(a) * __bfloat162float(w[0]) + __bfloat162float(b) * __bfloat162float(w[1]) +
              __bfloat162float(d) * __bfloat162float(w[2]) + __bfloat162float(e) * __bfloat162float(w[3]);
    win[0] = b; win[1] = d; win[2] = e;
    *x = __float2bfloat16(z / (1.0f + expf(-z)));
}

__global__ void gdp_multi_recur_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                                       const float* __restrict__ meta, const GdpTok* __restrict__ tk, int n, int layer, float* __restrict__ raw) {
    if (blockIdx.y >= n) return;
    const GdpTok g = tk[blockIdx.y];
    const size_t t = g.t;
    gdp_recur_body(q + t * 2560, k + t * 7680, v + t * 3840, meta + t * GDP_HEADS_LOCAL * 8, g.state + layer * GDP_STATE_N, raw + t * GDP_HEADS_LOCAL * 64, 1, blockIdx.x >> 1);
}

__global__ void gdp_multi_snap_kernel(const GdpTok* __restrict__ tk, int n, int layer) {
    if (blockIdx.y >= n || !tk[blockIdx.y].state_snap) return;
    const GdpTok g = tk[blockIdx.y];
    size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < GDP_STATE_N / 4) { reinterpret_cast<uint4*>(g.state_snap + layer * GDP_STATE_N)[i] = reinterpret_cast<const uint4*>(g.state + layer * GDP_STATE_N)[i]; return; }
    i -= GDP_STATE_N / 4;
    if (i < GDP_WIN_N / 8) reinterpret_cast<uint4*>(g.win_snap + layer * GDP_WIN_N)[i] = reinterpret_cast<const uint4*>(g.win + layer * GDP_WIN_N)[i];
}

// toks: device array sorted by wave (a wave holds at most one token per request); wave_start[w]..wave_start[w+1].
static void gpu_gdp_multi_tp2(__nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v, const __nv_bfloat16* dec, const __nv_bfloat16* beta,
                              const __nv_bfloat16* gate, const __nv_bfloat16* qw, const __nv_bfloat16* kw, const __nv_bfloat16* vw,
                              const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* o_norm_w,
                              const GdpTok* toks, const int* wave_start, int n_waves, const bool* wave_snap, int layer, int T,
                              const GdpBatchedScratch& sc, __nv_bfloat16* mid_out, cudaStream_t st = mst::main_st) {
    for (int w = 0; w < n_waves; w++) {
        const GdpTok* tw = toks + wave_start[w]; const int n = wave_start[w + 1] - wave_start[w];
        gdp_multi_conv_kernel<<<dim3(55, n), 256, 0, st>>>(q, k, v, qw, kw, vw, tw, n, layer);
        gdp_meta_batched_kernel<<<dim3(GDP_HEADS_LOCAL, T), 128, 0, st>>>(q, k, dec, beta, A_log, dt_bias, sc.meta);
        gdp_multi_recur_kernel<<<dim3(GDP_HEADS_LOCAL * 2, n), 128, 0, st>>>(q, k, v, sc.meta, tw, n, layer, sc.raw);
        if (wave_snap[w]) gdp_multi_snap_kernel<<<dim3(181, n), 256, 0, st>>>(tw, n, layer);
    }
    gdp_post_batched_kernel<<<dim3((GDP_HEADS_LOCAL + 7) / 8, T), 256, 0, st>>>(sc.raw, gate, o_norm_w, mid_out);
}
}  // namespace nc422
