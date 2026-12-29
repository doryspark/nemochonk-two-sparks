#pragma once
// R09 draft layer, kernels. Both Sparks run the same draft passes; each holds half of the large matrices (see r09_draft.inc).
// The layer has no position encoding, so its cache is a ring with the last DR_RING positions of a request: row = position % DR_RING.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
namespace r09 {
static constexpr int DR_D = 5632, DR_WMAX = 4096, DR_RING = DR_WMAX + 128, DR_CH = 128, DR_NCH = DR_WMAX / DR_CH, DR_HEADS = 16, DR_ROWS = 512, DR_EMIT = 64;
struct DrRow { __nv_bfloat16* ring; int32_t src, tok, row, n; };          // src: row of the hidden-state buffer; tok: next token; row: ring row of this position; n: positions the attention sees (own row included)

__device__ __forceinline__ float dr_sum(float v, float* s) {
    #pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    __syncthreads();
    float a = 0; 
    #pragma unroll
    for (int i = 0; i < 8; i++) a += s[i];
    return a;
}
// out[t] = rms-normalized row of base, chosen by src or tok. grid T, 256 threads
__global__ void dr_pick_kernel(const __nv_bfloat16* __restrict__ base, const DrRow* __restrict__ rows, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out, bool by_tok) {
    const int t = blockIdx.x; const DrRow r = rows[t]; const __nv_bfloat16* x = base + static_cast<size_t>(by_tok ? r.tok : r.src) * DR_D; __shared__ float s_s[8]; float v[22], ss = 0;
    #pragma unroll
    for (int i = 0; i < 22; i++) { v[i] = __bfloat162float(x[i * 256 + threadIdx.x]); ss += v[i] * v[i]; }
    const float inv = rsqrtf(dr_sum(ss, s_s) / static_cast<float>(DR_D) + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 22; i++) out[static_cast<size_t>(t) * DR_D + i * 256 + threadIdx.x] = __float2bfloat16(v[i] * inv * __bfloat162float(w[i * 256 + threadIdx.x]));
}
// res[t] = base[t] + ((mine + peer) + extra); xn[t] = normalized res[t]. base and extra may be null. grid T, 256 threads
__global__ void dr_join_kernel(const float* __restrict__ mine, const float* __restrict__ peer, const __nv_bfloat16* extra, const __nv_bfloat16* base, __nv_bfloat16* res, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* xn) {
    const size_t o = static_cast<size_t>(blockIdx.x) * DR_D; __shared__ float s_s[8]; float v[22], ss = 0;
    auto rb = [](float x) { return __bfloat162float(__float2bfloat16(x)); };
    #pragma unroll
    for (int i = 0; i < 22; i++) {
        const size_t k = o + i * 256 + threadIdx.x; float s = rb(mine[k] + peer[k]);
        if (extra) s = rb(s + __bfloat162float(extra[k]));
        if (base) s = rb(__bfloat162float(base[k]) + s);
        v[i] = s; ss += s * s; if (res) res[k] = __float2bfloat16(s);
    }
    const float inv = rsqrtf(dr_sum(ss, s_s) / static_cast<float>(DR_D) + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 22; i++) xn[o + i * 256 + threadIdx.x] = __float2bfloat16(v[i] * inv * __bfloat162float(w[i * 256 + threadIdx.x]));
}
// grid T, 256 threads
__global__ void dr_store_kernel(const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v, const DrRow* __restrict__ rows) {
    const int t = blockIdx.x, d = threadIdx.x; const DrRow r = rows[t]; __nv_bfloat16* p = r.ring + static_cast<size_t>(r.row) * 512;
    p[d] = k[static_cast<size_t>(t) * 256 + d]; p[256 + d] = v[static_cast<size_t>(t) * 256 + d];
}
// Attention, first half: every block takes 128 cached positions for one token and all 16 local heads (one shared key/value head). grid (chunks, T), 256 threads
__global__ void dr_attn_kernel(const __nv_bfloat16* __restrict__ q, const DrRow* __restrict__ rows, float* __restrict__ part, float* __restrict__ ml) {
    const int c = blockIdx.x, t = blockIdx.y, me = threadIdx.x; const DrRow R = rows[t]; const int i0 = c * DR_CH, n = min(DR_CH, R.n - i0);
    float* mo = ml + (static_cast<size_t>(t) * DR_NCH + c) * DR_HEADS * 2;
    if (n <= 0) { if (me < DR_HEADS) { mo[me * 2] = -INFINITY; mo[me * 2 + 1] = 0.0f; } return; }
    __shared__ float s_q[DR_HEADS][256], s_p[DR_HEADS][256], s_r[DR_HEADS][8];
    #pragma unroll
    for (int h = 0; h < DR_HEADS; h++) s_q[h][me] = __bfloat162float(q[static_cast<size_t>(t) * DR_HEADS * 256 + h * 256 + me]);
    __syncthreads();
    float a[DR_HEADS], m[DR_HEADS];
    #pragma unroll
    for (int h = 0; h < DR_HEADS; h++) a[h] = 0.0f;
    if (me < n) {
        int r = R.row - i0 - me; if (r < 0) r += DR_RING;
        const uint4* kp = reinterpret_cast<const uint4*>(R.ring + static_cast<size_t>(r) * 512);
        for (int b = 0; b < 32; b++) {
            const uint4 u = kp[b]; const uint32_t w[4] = {u.x, u.y, u.z, u.w};
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                const float x = __int_as_float(static_cast<int>(e & 1 ? w[e >> 1] & 0xffff0000u : w[e >> 1] << 16));
                #pragma unroll
                for (int h = 0; h < DR_HEADS; h++) a[h] += x * s_q[h][b * 8 + e];
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < DR_HEADS; h++) {
        a[h] = me < n ? a[h] * 0.0625f : -INFINITY; float v = a[h];
        #pragma unroll
        for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if ((me & 31) == 0) s_r[h][me >> 5] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int h = 0; h < DR_HEADS; h++) {
        float v = s_r[h][0];
        #pragma unroll
        for (int i = 1; i < 8; i++) v = fmaxf(v, s_r[h][i]);
        m[h] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int h = 0; h < DR_HEADS; h++) {
        const float p = me < n ? expf(a[h] - m[h]) : 0.0f; s_p[h][me] = p; float v = p;
        #pragma unroll
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if ((me & 31) == 0) s_r[h][me >> 5] = v;
    }
    __syncthreads();
    if (me < DR_HEADS) { float z = 0; for (int i = 0; i < 8; i++) z += s_r[me][i]; mo[me * 2] = m[me]; mo[me * 2 + 1] = z; }
    #pragma unroll
    for (int h = 0; h < DR_HEADS; h++) a[h] = 0.0f;
    for (int i = 0; i < n; i++) {
        int r = R.row - i0 - i; if (r < 0) r += DR_RING;
        const float x = __bfloat162float(R.ring[static_cast<size_t>(r) * 512 + 256 + me]);
        #pragma unroll
        for (int h = 0; h < DR_HEADS; h++) a[h] += x * s_p[h][i];
    }
    float* o = part + ((static_cast<size_t>(t) * DR_NCH + c) * DR_HEADS) * 256 + me;
    #pragma unroll
    for (int h = 0; h < DR_HEADS; h++) o[h * 256] = a[h];
}
// second half: join the pieces. grid (16, T), 256 threads
__global__ void dr_attn_join_kernel(const DrRow* __restrict__ rows, const float* __restrict__ part, const float* __restrict__ ml, __nv_bfloat16* __restrict__ mid) {
    const int h = blockIdx.x, t = blockIdx.y, nc = (rows[t].n + DR_CH - 1) / DR_CH; float M = -INFINITY, z = 0, a = 0;
    for (int c = 0; c < nc; c++) M = fmaxf(M, ml[((static_cast<size_t>(t) * DR_NCH + c) * DR_HEADS + h) * 2]);
    for (int c = 0; c < nc; c++) { const size_t i = (static_cast<size_t>(t) * DR_NCH + c) * DR_HEADS + h; const float f = expf(ml[i * 2] - M); z += f * ml[i * 2 + 1]; a += f * part[i * 256 + threadIdx.x]; }
    mid[static_cast<size_t>(t) * DR_HEADS * 256 + h * 256 + threadIdx.x] = __float2bfloat16(a / z);
}
}  // namespace r09
