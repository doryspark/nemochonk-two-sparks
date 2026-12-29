// R10: the image encoder's attention, same numbers as vision_bidir_attn_kernel, bit for bit, in another order of work. Included at the end of kernels_v4_v62.cu (same compiler flags).
// Why the numbers are the same: a product of two BF16 is exact in FP32, the dot product is summed in the same tree (lanes 16, 8, 4, 2, 1 apart, then the four quarters from left to right), the running maximum is a maximum
// (any order), and acc = fma(acc, alpha, round(w * v)) goes over the keys in the same order. Only the work is split differently.
namespace nc422 {
#ifndef VA_G
#define VA_G 3
#endif
#ifndef VA_J
#define VA_J 2
#endif
#ifndef VA_K
#define VA_K 24
#endif
static constexpr int VA_T = VA_G * 128, VA_Q = VA_G * 32 * VA_J;
__device__ __forceinline__ float va_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float va_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float va_at(const uint32_t* w, int i) { return i & 1 ? va_hi(w[i >> 1]) : va_lo(w[i >> 1]); }
__device__ __forceinline__ void va_cp(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(d))), "l"(s)); }
// A block holds VA_Q queries of one head and goes over all keys, VA_K at a time. A lane keeps VA_J queries, a quarter (32) of their dimensions, and the sums for the same dimensions of the answer in registers for the whole time;
// keys and values are read once for all lanes of a warp. So little is loaded per multiplication, and nothing is unpacked twice.
__global__ __launch_bounds__(VA_T) void vision_attn_fast_kernel(const uint32_t* __restrict__ q, const uint4* __restrict__ k, const uint4* __restrict__ v, int N, uint2* __restrict__ out, int h0) {
    __shared__ uint4 kv[2][2][VA_K][16]; __shared__ float part[VA_K][4][VA_J][VA_G * 32];      // the four quarters of a dot product, then weight and factor in the first two places. Neighbouring lanes use neighbouring words: no two of them the same bank
    const int h = blockIdx.y + h0, q0 = blockIdx.x * VA_Q, t = threadIdx.x, lane = t & 31, w = t >> 5, quarter = w & 3, col = (w >> 2) * 32 + lane, mine = col * VA_J; const float scale = rsqrtf(128.0f);
    float qp[VA_J][32], acc[VA_J][32], den[VA_J], m[VA_J];
    #pragma unroll
    for (int j = 0; j < VA_J; j++) { const int n = q0 + mine + j; den[j] = 0; m[j] = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 16; i++) { const uint32_t u = n < N ? q[(static_cast<size_t>(n) * 16 + h) * 64 + quarter * 16 + i] : 0u; qp[j][2 * i] = va_lo(u); qp[j][2 * i + 1] = va_hi(u); acc[j][2 * i] = acc[j][2 * i + 1] = 0; } }
    auto fetch = [&](int k0, int side) {                         // the next keys are on their way while these are used
        for (int c = t; c < VA_K * 16; c += VA_T) { const int n = k0 + (c >> 4); const size_t a = (static_cast<size_t>(n) * 16 + h) * 16 + (c & 15);
            if (n < N) { va_cp(&kv[side][0][c >> 4][c & 15], k + a); va_cp(&kv[side][1][c >> 4][c & 15], v + a); } }
        asm volatile("cp.async.commit_group;"); };
    fetch(0, 0);
    for (int k0 = 0, side = 0; k0 < N; k0 += VA_K, side ^= 1) {
        asm volatile("cp.async.wait_group 0;"); __syncthreads(); if (k0 + VA_K < N) fetch(k0 + VA_K, side ^ 1);
        const auto ks = kv[side][0]; const auto vs = kv[side][1]; const int nk = min(VA_K, N - k0);
        for (int key = 0; key < nk; key++) {                     // dot products
            uint32_t x[16];
            #pragma unroll
            for (int i = 0; i < 4; i++) { const uint4 u = ks[key][quarter * 4 + i]; x[4 * i] = u.x; x[4 * i + 1] = u.y; x[4 * i + 2] = u.z; x[4 * i + 3] = u.w; }
            float s[VA_J][3];                                    // the tree over 8 places, walked so that few sums wait
            #pragma unroll
            for (int o = 0; o < 8; o++) { const int i = (o & 1) << 2 | (o & 2) | o >> 2; const float x0 = va_at(x, i), x1 = va_at(x, i + 16), x2 = va_at(x, i + 8), x3 = va_at(x, i + 24);
                #pragma unroll
                for (int j = 0; j < VA_J; j++) {
                    float e = fmaf(qp[j][i], x0, qp[j][i + 16] * x1) + fmaf(qp[j][i + 8], x2, qp[j][i + 24] * x3);
                    if (o & 1) { e = s[j][0] + e; if (o & 2) { e = s[j][1] + e; if (o & 4) part[key][quarter][j][col] = s[j][2] + e; else s[j][2] = e; } else s[j][1] = e; } else s[j][0] = e;
                } }
        }
        __syncthreads();
        if (quarter < VA_J) {                                    // weights: one query per lane, key after key
            const int j = quarter % VA_J; float mx = m[j];
            for (int key = 0; key < nk; key++) {
                const float dot = (part[key][0][j][col] + part[key][1][j][col] + part[key][2][j][col] + part[key][3][j][col]) * scale, mn = fmaxf(mx, dot);
                part[key][0][j][col] = expf(dot - mn); part[key][1][j][col] = mx == -INFINITY ? 0.0f : expf(mx - mn); mx = mn;
            }
            m[j] = mx;
        }
        __syncthreads();
        for (int key = 0; key < nk; key++) {                     // sums
            uint32_t z[16]; float2 u[VA_J];
            #pragma unroll
            for (int j = 0; j < VA_J; j++) { u[j] = make_float2(part[key][0][j][col], part[key][1][j][col]); den[j] = fmaf(den[j], u[j].y, u[j].x); }
            #pragma unroll
            for (int i = 0; i < 4; i++) {  const uint4 g = vs[key][quarter * 4 + i]; z[4 * i] = g.x; z[4 * i + 1] = g.y; z[4 * i + 2] = g.z; z[4 * i + 3] = g.w;
                #pragma unroll
                for (int d = 8 * i; d < 8 * i + 8; d++) { const float f = va_at(z, d);
                    #pragma unroll
                    for (int j = 0; j < VA_J; j++) { const float a = u[j].x * f; acc[j][d] = fmaf(acc[j][d], u[j].y, a); } } }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < VA_J; j++) { const int n = q0 + mine + j; if (n < N) { __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out) + (static_cast<size_t>(n) * 16 + h) * 128 + quarter * 32;
        #pragma unroll
        for (int d = 0; d < 32; d++) o[d] = __float2bfloat16(acc[j][d] / den[j]); } }
}
void gpu_vision_attn_fast(const __nv_bfloat16* d_q, const __nv_bfloat16* d_k, const __nv_bfloat16* d_v, int N, __nv_bfloat16* d_out, cudaStream_t stream, int h0, int h1) {
    vision_attn_fast_kernel<<<dim3((N + VA_Q - 1) / VA_Q, h1 - h0), VA_T, 0, stream>>>(reinterpret_cast<const uint32_t*>(d_q), reinterpret_cast<const uint4*>(d_k), reinterpret_cast<const uint4*>(d_v), N, reinterpret_cast<uint2*>(d_out), h0);
}

// decode_planes (codec.hpp) for BF16, on the GPU: 128 numbers per group, header u32 = lowest exponent | width << 8 | offset / 16 << 12, then sign and fraction bytes, then bit planes of the exponent
__global__ void vision_planes_kernel(const uint8_t* __restrict__ in, uint32_t groups, uint16_t* __restrict__ out) {      // 128 threads
    const uint32_t t = threadIdx.x, row = t >> 5, l = t & 31;
    for (uint32_t g = blockIdx.x; g < groups; g += gridDim.x) {
        const uint32_t v = reinterpret_cast<const uint32_t*>(in)[g], width = v >> 8 & 15u; const uint8_t* s = in + (v >> 12) * 16u; uint32_t e = v & 255u; const uint32_t f = s[4 * l + row];
        for (uint32_t p = 0; p < width; p++) e += (reinterpret_cast<const uint32_t*>(s + 128 + 16 * p)[row] >> l & 1u) << p;
        out[static_cast<size_t>(g) * 128 + t] = static_cast<uint16_t>((f & 127u) | (f & 128u) << 8 | e << 7);
    }
}
void gpu_vision_planes(const uint8_t* in, uint32_t count, void* out, cudaStream_t stream) { const uint32_t g = count / 128; vision_planes_kernel<<<min(g, 4096u), 128, 0, stream>>>(in, g, static_cast<uint16_t*>(out)); }
}  // namespace nc422
