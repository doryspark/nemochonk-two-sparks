#pragma once
// R09: small kernels of every step that took far longer than their data needs.
#include <cstdint>
namespace nc422 {
// Best five of each row of logits, same result as batch_top5_exact_kernel: larger value first, equal values: smaller number first; -inf and NaN never count (number 0, value -inf).
// Keys: value in an order that can be compared as an integer, then the inverted number. 0 marks an empty place. -0 counts as +0.
__device__ __forceinline__ uint64_t t5_key(float v, uint32_t i) { if (!(v > -INFINITY)) return 0ull; const uint32_t b = static_cast<uint32_t>(__float_as_int(v + 0.0f)); return static_cast<uint64_t>(b & 0x80000000u ? ~b : b | 0x80000000u) << 32 | (0xffffffffu - i); }
__device__ __forceinline__ void t5_put(uint64_t (&k)[5], uint64_t x) {
    #pragma unroll
    for (int j = 0; j < 5; j++) { const uint64_t a = k[j]; k[j] = a > x ? a : x; x = a > x ? x : a; }
}
// the five largest of the lists of all threads of a block, in s_out of thread 0
template <int NW> __device__ __forceinline__ void t5_block(uint64_t (&k)[5], uint64_t* s_w, uint64_t (&out)[5]) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5; int at = 0;
    #pragma unroll
    for (int r = 0; r < 5; r++) {
        const uint64_t mine = at < 5 ? k[at] : 0ull; uint64_t m = mine;
        #pragma unroll
        for (int o = 16; o; o >>= 1) { const uint64_t q = __shfl_xor_sync(0xffffffffu, m, o); m = q > m ? q : m; }
        if (NW > 1) {
            if (lane == 0) s_w[wid] = m;
            __syncthreads();
            #pragma unroll
            for (int w = 0; w < NW; w++) { const uint64_t q = s_w[w]; m = q > m ? q : m; }
            __syncthreads();
        }
        out[r] = m; if (mine == m && m) at++;
    }
}
// grid (n / 8192, T), 256 threads: thread reads 32 values
__global__ void t5_part_kernel(const float* __restrict__ y, int n, uint64_t* __restrict__ part) {
    const int b0 = blockIdx.x * 8192; const uint4* p = reinterpret_cast<const uint4*>(y + static_cast<size_t>(blockIdx.y) * n + b0); uint64_t k[5] = {0, 0, 0, 0, 0}, o[5]; __shared__ uint64_t s_w[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int a = i * 256 + threadIdx.x; const uint4 v = __ldg(p + a); const uint32_t id = b0 + a * 4;
        t5_put(k, t5_key(__uint_as_float(v.x), id)); t5_put(k, t5_key(__uint_as_float(v.y), id + 1)); t5_put(k, t5_key(__uint_as_float(v.z), id + 2)); t5_put(k, t5_key(__uint_as_float(v.w), id + 3));
    }
    t5_block<8>(k, s_w, o);
    if (threadIdx.x < 5) part[(blockIdx.y * gridDim.x + blockIdx.x) * 5 + threadIdx.x] = o[threadIdx.x];
}
// grid T, 32 threads; np parts per row
__global__ void t5_join_kernel(const uint64_t* __restrict__ part, int np, int32_t* __restrict__ ids, float* __restrict__ vals) {
    uint64_t k[5] = {0, 0, 0, 0, 0}, o[5]; const uint64_t* p = part + static_cast<size_t>(blockIdx.x) * np * 5;
    for (int i = threadIdx.x; i < np * 5; i += 32) t5_put(k, __ldg(p + i));
    t5_block<1>(k, nullptr, o);
    if (threadIdx.x < 5) { const uint64_t m = o[threadIdx.x]; const uint32_t h = static_cast<uint32_t>(m >> 32); ids[blockIdx.x * 5 + threadIdx.x] = m ? static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(m)) : 0; vals[blockIdx.x * 5 + threadIdx.x] = m ? __int_as_float(static_cast<int>(h & 0x80000000u ? h & 0x7fffffffu : ~h)) : -INFINITY; }
}
static uint64_t* t5_buf = nullptr; static int t5_rows = 0;
// n: multiple of 8192
static void gpu_top5(const float* y, int n, int T, int32_t* ids, float* vals, cudaStream_t st = mst::main_st) {
    const int np = n / 8192;
    if (T > t5_rows) { if (t5_buf) cudaFree(t5_buf); t5_rows = std::max(T, 128); if (n % 8192 || cudaMalloc(&t5_buf, static_cast<size_t>(t5_rows) * np * 40) != cudaSuccess) { std::fprintf(stderr, "FATAL: best five\n"); std::exit(2); } }
    t5_part_kernel<<<dim3(np, T), 256, 0, st>>>(y, n, t5_buf); t5_join_kernel<<<T, 32, 0, st>>>(t5_buf, np, ids, vals);
}
// Two halves of the router's logits (FP32 [T][256]) and of the latents (BF16 [T][768]), node 1's first, put together: L [T][512], X [T][1536] in FP32. grid T, 256 threads
// The same for a group of a long prompt; the latents come as FP8 with one scale byte per 32 values. a, b: [T][256] logits, [T][768] latents, [T][24] scales. grid T, 256 threads
__global__ void pf_join_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ L, uint8_t* __restrict__ X, uint8_t* __restrict__ S) {
    const size_t T = gridDim.x, t = blockIdx.x; const int i = threadIdx.x; L[t * 512 + i] = a[t * 256 + i]; L[t * 512 + 256 + i] = b[t * 256 + i];
    #pragma unroll
    for (int h = 0; h < 2; h++) { const uint32_t* p = reinterpret_cast<const uint32_t*>((h ? b : a) + T * 256);
        if (i < 192) reinterpret_cast<uint32_t*>(X + t * 1536 + h * 768)[i] = p[t * 192 + i];
        if (i < 6) reinterpret_cast<uint32_t*>(S + t * 48 + h * 24)[i] = p[T * 192 + t * 6 + i]; }
}
__global__ void moe_join_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ L, float* __restrict__ X) {
    const int T = gridDim.x, t = blockIdx.x, i = threadIdx.x; L[t * 512 + i] = a[t * 256 + i]; L[t * 512 + 256 + i] = b[t * 256 + i];
    const __nv_bfloat16 *p = reinterpret_cast<const __nv_bfloat16*>(a + T * 256) + t * 768, *q = reinterpret_cast<const __nv_bfloat16*>(b + T * 256) + t * 768;
    #pragma unroll
    for (int k = i; k < 768; k += 256) { X[t * 1536 + k] = __bfloat162float(p[k]); X[t * 1536 + 768 + k] = __bfloat162float(q[k]); }
}
// Study: 64-bit fingerprint of the residual of token blockIdx.x (all NUM_WIDE x D_MODEL values, position by position). 256 threads
__device__ __forceinline__ uint64_t rh_mix(uint64_t x) { x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 27; x *= 0x94d049bb133111ebull; return x ^ (x >> 31); }
__global__ void row_hash_kernel(const __nv_bfloat16* __restrict__ wide, uint64_t* __restrict__ out) {
    constexpr int N = NUM_WIDE * D_MODEL / 2; const uint32_t* p = reinterpret_cast<const uint32_t*>(wide + static_cast<size_t>(blockIdx.x) * NUM_WIDE * D_MODEL); uint64_t h = 0; __shared__ uint64_t s[8];
    for (int i = threadIdx.x; i < N; i += 256) h += rh_mix((static_cast<uint64_t>(i + 1) << 32) | p[i]);
    #pragma unroll
    for (int o = 16; o; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = h;
    __syncthreads();
    if (threadIdx.x == 0) out[blockIdx.x] = s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
}
}  // namespace nc422
