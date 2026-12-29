#pragma once
// The three residual streams. One kernel applies a layer's output (sum of both nodes) and at once computes the normalized inputs that the following layers read,
// so the streams travel through memory once instead of up to three times. Every part of it can be left out; the arithmetic of a token never changes.
#include "canon.hpp"
#include "kernels_v4_v62.cuh"
namespace nc422 {
using namespace canon;
constexpr int WD_TH = 704, WD_KN = D_MODEL / 4 / WD_TH;                  // a thread handles 4 neighbouring values at a time, two times
static_assert(WD_KN * WD_TH * 4 == D_MODEL && NUM_WIDE == 3, "shape");
__device__ __forceinline__ float wd_get(uint2 u, int j) { const uint32_t x = j < 2 ? u.x : u.y; return __uint_as_float(j & 1 ? x & 0xffff0000u : x << 16); }
__device__ __forceinline__ uint2 wd_pack(const __nv_bfloat16* b) { return *reinterpret_cast<const uint2*>(b); }
// official mode: each node's half is rounded to BF16 before the two are added, as in the official all-reduce (gemm_rs_ar.py)
template <bool HB> __device__ __forceinline__ float wd_half(float x) { return HB ? __bfloat162float(__float2bfloat16(x)) : x; }
template <bool WR, int NR, bool HB>      // write, number of reads, halves rounded; one token
__device__ __forceinline__ void wd_token(__nv_bfloat16* __restrict__ wide_all, const WideWrite& w, const WideRead& r0, const WideRead& r1, size_t t) {
    const int tid = threadIdx.x;
    __nv_bfloat16* wide = wide_all + t * NUM_WIDE * D_MODEL; __shared__ float sm[WD_TH / 32];
    const WideRead rd[2] = {r0, r1};
    float ww[3], wr[3], f[2][3];
    #pragma unroll
    for (int s = 0; s < 3; s++) {
        if (WR) { ww[s] = 2.0f / (1.0f + expf(-__bfloat162float(w.write[s]))); wr[s] = fmaf(1.0f / (1.0f + expf(__bfloat162float(w.ret[s]))), -0.1f, 1.0f); }
        #pragma unroll
        for (int q = 0; q < NR; q++) f[q][s] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(rd[q].logit[s])))));
    }
    uint2 v[2][WD_KN]; float ss[2] = {0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < WD_KN; k++) {
        const int i = (k * WD_TH + tid) * 4; const size_t at = t * D_MODEL + i;
        float d[4], y[3][4]; uint2 a[3];
        if (WR) {
            const float4 m = *reinterpret_cast<const float4*>(w.mine + at), p = *reinterpret_cast<const float4*>(w.peer + at);
            d[0] = __bfloat162float(__float2bfloat16(wd_half<HB>(m.x) + wd_half<HB>(p.x))); d[1] = __bfloat162float(__float2bfloat16(wd_half<HB>(m.y) + wd_half<HB>(p.y))); d[2] = __bfloat162float(__float2bfloat16(wd_half<HB>(m.z) + wd_half<HB>(p.z))); d[3] = __bfloat162float(__float2bfloat16(wd_half<HB>(m.w) + wd_half<HB>(p.w)));
            if (w.extra) { const uint2 e = *reinterpret_cast<const uint2*>(w.extra + at);
                #pragma unroll
                for (int j = 0; j < 4; j++) d[j] += wd_get(e, j); }
        }
        #pragma unroll
        for (int s = 0; s < 3; s++) a[s] = *reinterpret_cast<const uint2*>(wide + s * D_MODEL + i);
        #pragma unroll
        for (int s = 0; s < 3; s++) {
            if (WR) { __align__(8) __nv_bfloat16 b[4];
                #pragma unroll
                for (int j = 0; j < 4; j++) { b[j] = __float2bfloat16(fmaf(d[j], ww[s], wd_get(a[s], j) * wr[s])); y[s][j] = __bfloat162float(b[j]); }
                *reinterpret_cast<uint2*>(wide + s * D_MODEL + i) = wd_pack(b);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; j++) y[s][j] = wd_get(a[s], j);
            }
        }
        #pragma unroll
        for (int q = 0; q < NR; q++) { __align__(8) __nv_bfloat16 o[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) { o[j] = __float2bfloat16(fmaf(f[q][2], y[2][j], fmaf(f[q][1], y[1][j], f[q][0] * y[0][j]))); const float x = __bfloat162float(o[j]); ss[q] = fmaf(x, x, ss[q]); }
            v[q][k] = wd_pack(o); }
    }
    #pragma unroll
    for (int q = 0; q < NR; q++) {
        float z = ss[q];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
        if ((tid & 31) == 0) sm[tid >> 5] = z;
        __syncthreads(); z = 0.0f;
        for (int i = 0; i < WD_TH / 32; i++) z += sm[i];                  // fixed order
        __syncthreads();
        const float inv = rsqrtf(z / static_cast<float>(D_MODEL) + 1e-5f);
        #pragma unroll
        for (int k = 0; k < WD_KN; k++) { const int i = (k * WD_TH + tid) * 4; const uint2 n = __ldg(reinterpret_cast<const uint2*>(rd[q].norm + i)); __align__(8) __nv_bfloat16 b[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) b[j] = __float2bfloat16(wd_get(v[q][k], j) * inv * wd_get(n, j));
            *reinterpret_cast<uint2*>(rd[q].out + t * D_MODEL + i) = wd_pack(b); }
    }
}
template <bool WR, int NR, bool HB>      // one block per token
__global__ __launch_bounds__(WD_TH) void wide_step_kernel(__nv_bfloat16* __restrict__ wide_all, const WideWrite w, const WideRead r0, const WideRead r1) { wd_token<WR, NR, HB>(wide_all, w, r0, r1, blockIdx.x); }
// R09: a few blocks that go through all tokens. It is bound by the memory: next to a dense product (bound by the tensor cores) it needs only some of the SMs.
template <bool WR, int NR, bool HB>
__global__ __launch_bounds__(WD_TH) void wide_few_kernel(__nv_bfloat16* __restrict__ wide_all, const WideWrite w, const WideRead r0, const WideRead r1, int T) {
    for (int t = blockIdx.x; t < T; t += gridDim.x) { wd_token<WR, NR, HB>(wide_all, w, r0, r1, t); __syncthreads(); }
}
template <bool HB>
static void gpu_wide_few_h(__nv_bfloat16* wide, const WideWrite& w, const WideRead& a, const WideRead& b, int T, int G, cudaStream_t st) {      // w.mine must be set
    if (b.out) wide_few_kernel<true, 2, HB><<<std::min(G, T), WD_TH, 0, st>>>(wide, w, a, b, T); else wide_few_kernel<true, 1, HB><<<std::min(G, T), WD_TH, 0, st>>>(wide, w, a, b, T);
}
template <bool HB>
static void gpu_wide_step_h(__nv_bfloat16* wide, const WideWrite& w, const WideRead& a, const WideRead& b, int T, cudaStream_t st) {
    if (w.mine) { if (b.out) wide_step_kernel<true, 2, HB><<<T, WD_TH, 0, st>>>(wide, w, a, b); else wide_step_kernel<true, 1, HB><<<T, WD_TH, 0, st>>>(wide, w, a, b); }
    else { if (b.out) wide_step_kernel<false, 2, false><<<T, WD_TH, 0, st>>>(wide, w, a, b); else wide_step_kernel<false, 1, false><<<T, WD_TH, 0, st>>>(wide, w, a, b); }
}
static void gpu_wide_few(__nv_bfloat16* wide, const WideWrite& w, const WideRead& a, const WideRead& b, int T, int G, cudaStream_t st) { if (canon::calc_mode & CM_HALF) gpu_wide_few_h<true>(wide, w, a, b, T, G, st); else gpu_wide_few_h<false>(wide, w, a, b, T, G, st); }
static void gpu_wide_step(__nv_bfloat16* wide, const WideWrite& w, const WideRead& a, const WideRead& b, int T, cudaStream_t st) { if (canon::calc_mode & CM_HALF) gpu_wide_step_h<true>(wide, w, a, b, T, st); else gpu_wide_step_h<false>(wide, w, a, b, T, st); }
}  // namespace nc422
