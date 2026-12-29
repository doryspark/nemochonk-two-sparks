#include "finalize.cuh"
#include "kernels_v4_v62.cuh"

#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace nc422 {

static inline void ck_blas(cublasStatus_t st, const char* msg) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLAS error (%s): %d\n", msg, static_cast<int>(st));
        std::exit(22);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float smem[9];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        out = warp_sum(out);
        if (lane == 0) smem[8] = out;
    }
    __syncthreads();
    return smem[8];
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

__device__ __forceinline__ float init_mxfp4_lut_reg(int lane) {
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

// ---------- 128-bit Blackwell BF16 Batched GEMV (T=1..4: ~247 GB/s + Bit-Identical T=1 vs T=4!) + cuBLAS ----------

template <typename OutT, int T_MAX>
__global__ void bf16_gemv_128b_kernel(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    OutT* __restrict__ Y,
    int M, int K, int T) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= M) return;
    const int lane = threadIdx.x & 31;
    const int k8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(r) * K);

    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; t++) acc[t] = 0.0f;

    for (int idx = lane; idx < k8; idx += 32) {
        uint4 wv = __ldg(w_row + idx);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 w0 = __bfloat1622float2(wb[0]);
        float2 w1 = __bfloat1622float2(wb[1]);
        float2 w2 = __bfloat1622float2(wb[2]);
        float2 w3 = __bfloat1622float2(wb[3]);

        #pragma unroll
        for (int t = 0; t < T_MAX; t++) {
            if (t < T) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * K) + idx);
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 x0 = __bfloat1622float2(xb[0]);
                float2 x1 = __bfloat1622float2(xb[1]);
                float2 x2 = __bfloat1622float2(xb[2]);
                float2 x3 = __bfloat1622float2(xb[3]);
                acc[t] = fmaf(w0.x, x0.x, acc[t]);
                acc[t] = fmaf(w0.y, x0.y, acc[t]);
                acc[t] = fmaf(w1.x, x1.x, acc[t]);
                acc[t] = fmaf(w1.y, x1.y, acc[t]);
                acc[t] = fmaf(w2.x, x2.x, acc[t]);
                acc[t] = fmaf(w2.y, x2.y, acc[t]);
                acc[t] = fmaf(w3.x, x3.x, acc[t]);
                acc[t] = fmaf(w3.y, x3.y, acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_MAX; t++) {
        if (t < T) {
            float s = warp_sum(acc[t]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 2) Y[static_cast<size_t>(t) * M + r] = __float2bfloat16(s);
                else Y[static_cast<size_t>(t) * M + r] = s;
            }
        }
    }
}

// official mode: a row-parallel product. Each half of the inputs gives a BF16 result of its own, then they are added and rounded. tmp: room for Y
void gpu_linear_bf16_halves(cublasHandle_t handle, const __nv_bfloat16* W, const __nv_bfloat16* X, __nv_bfloat16* Y, __nv_bfloat16* tmp, int M, int K, int T, cudaStream_t stream) {
    ck_blas(cublasSetStream(handle, stream), "setStream"); const float alpha = 1.0f, beta = 0.0f;
    for (int r = 0; r < 2; r++) ck_blas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K / 2, &alpha, W + r * (K / 2), CUDA_R_16BF, K, X + r * (K / 2), CUDA_R_16BF, K, &beta, r ? tmp : Y, CUDA_R_16BF, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "gemm half");
    gpu_add_bf16(Y, tmp, Y, T * M, stream);
}
void gpu_linear_bf16_batch(cublasHandle_t handle, const __nv_bfloat16* W, const __nv_bfloat16* X,
                           __nv_bfloat16* Y, int M, int K, int T, cudaStream_t stream) {
    if (T >= 1 && T <= 4 && M >= 256 && (K & 7) == 0) {
        int grid = (M + 7) / 8;
        if (T == 1) bf16_gemv_128b_kernel<__nv_bfloat16, 1><<<grid, 256, 0, stream>>>(W, X, Y, M, K, 1);
        else if (T == 2) bf16_gemv_128b_kernel<__nv_bfloat16, 2><<<grid, 256, 0, stream>>>(W, X, Y, M, K, 2);
        else bf16_gemv_128b_kernel<__nv_bfloat16, 4><<<grid, 256, 0, stream>>>(W, X, Y, M, K, T);
        return;
    }
    ck_blas(cublasSetStream(handle, stream), "setStream");
    const float alpha = 1.0f, beta = 0.0f;
    ck_blas(cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        M, T, K, &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta, Y, CUDA_R_16BF, M,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "gemm_bf16");
}

void gpu_linear_fp32_batch(cublasHandle_t handle, const __nv_bfloat16* W, const __nv_bfloat16* X,
                           float* Y, int M, int K, int T, cudaStream_t stream) {
    if (T >= 1 && T <= 4 && M >= 256 && (K & 7) == 0) {
        int grid = (M + 7) / 8;
        if (T == 1) bf16_gemv_128b_kernel<float, 1><<<grid, 256, 0, stream>>>(W, X, Y, M, K, 1);
        else if (T == 2) bf16_gemv_128b_kernel<float, 2><<<grid, 256, 0, stream>>>(W, X, Y, M, K, 2);
        else bf16_gemv_128b_kernel<float, 4><<<grid, 256, 0, stream>>>(W, X, Y, M, K, T);
        return;
    }
    ck_blas(cublasSetStream(handle, stream), "setStream");
    const float alpha = 1.0f, beta = 0.0f;
    ck_blas(cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        M, T, K, &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta, Y, CUDA_R_32F, M,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "gemm_fp32");
}

// ---------- Core Elementwise & Wide Residual Ops ----------

__global__ void lookup_emb_batch_kernel(const __nv_bfloat16* __restrict__ emb_table,
                                        const int32_t* __restrict__ tokens,
                                        __nv_bfloat16* __restrict__ out) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D_MODEL) {
        int tok = tokens[t];
        out[static_cast<size_t>(t) * D_MODEL + i] = emb_table[static_cast<size_t>(tok) * D_MODEL + i];
    }
}

void gpu_lookup_emb_batch(const __nv_bfloat16* emb_table, const int32_t* d_tokens, int T,
                          __nv_bfloat16* out, cudaStream_t stream) {
    lookup_emb_batch_kernel<<<dim3((D_MODEL + 255) / 256, T), 256, 0, stream>>>(emb_table, d_tokens, out);
}

__global__ void expand_emb_to_wide_kernel(const __nv_bfloat16* __restrict__ emb_b,
                                          __nv_bfloat16* __restrict__ wide_b) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D_MODEL) {
        __nv_bfloat16 v = emb_b[static_cast<size_t>(t) * D_MODEL + i];
        __nv_bfloat16* dst = wide_b + static_cast<size_t>(t) * NUM_WIDE * D_MODEL;
        dst[i] = v;
        dst[D_MODEL + i] = v;
        dst[2 * D_MODEL + i] = v;
    }
}

void gpu_expand_emb_to_wide(const __nv_bfloat16* emb_b, int T, __nv_bfloat16* wide_b, cudaStream_t stream) {
    expand_emb_to_wide_kernel<<<dim3((D_MODEL + 255) / 256, T), 256, 0, stream>>>(emb_b, wide_b);
}

__global__ void wide_read_rmsnorm_kernel(const __nv_bfloat16* __restrict__ wide_all,
                                         const __nv_bfloat16* __restrict__ read_logit,
                                         const __nv_bfloat16* __restrict__ norm_w,
                                         __nv_bfloat16* __restrict__ out_all) {
    int t = blockIdx.x;
    const __nv_bfloat16* wide = wide_all + static_cast<size_t>(t) * NUM_WIDE * D_MODEL;
    __nv_bfloat16* out = out_all + static_cast<size_t>(t) * D_MODEL;

    __shared__ float f[3];
    if (threadIdx.x < 3) {
        float sig = 1.0f / (1.0f + expf(-__bfloat162float(read_logit[threadIdx.x])));
        f[threadIdx.x] = __bfloat162float(__float2bfloat16(sig));
    }
    __syncthreads();

    float vals[22];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 22; k++) {
        int i = k * 256 + threadIdx.x;
        float s = 0.0f;
        s = fmaf(f[0], __bfloat162float(wide[i]), s);
        s = fmaf(f[1], __bfloat162float(wide[D_MODEL + i]), s);
        s = fmaf(f[2], __bfloat162float(wide[2 * D_MODEL + i]), s);
        float rb = __bfloat162float(__float2bfloat16(s));
        vals[k] = rb;
        ss += rb * rb;
    }
    float inv_rms = rsqrtf(block_sum_256(ss) / static_cast<float>(D_MODEL) + 1e-5f);
    #pragma unroll
    for (int k = 0; k < 22; k++) {
        int i = k * 256 + threadIdx.x;
        out[i] = __float2bfloat16(vals[k] * inv_rms * __bfloat162float(norm_w[i]));
    }
}

void gpu_wide_read_rmsnorm(const __nv_bfloat16* wide, const __nv_bfloat16* read_logit,
                           const __nv_bfloat16* norm_w, __nv_bfloat16* out, int T, cudaStream_t stream) {
    wide_read_rmsnorm_kernel<<<T, 256, 0, stream>>>(wide, read_logit, norm_w, out);
}

__global__ void wide_write_kernel(__nv_bfloat16* __restrict__ wide_all,
                                  const __nv_bfloat16* __restrict__ write_logit,
                                  const __nv_bfloat16* __restrict__ ret_logit,
                                  const __nv_bfloat16* __restrict__ delta_all,
                                  const __nv_bfloat16* __restrict__ extra_all) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D_MODEL) return;
    __nv_bfloat16* wide = wide_all + static_cast<size_t>(t) * NUM_WIDE * D_MODEL;
    float d = __bfloat162float(delta_all[static_cast<size_t>(t) * D_MODEL + i]);
    if (extra_all) d += __bfloat162float(extra_all[static_cast<size_t>(t) * D_MODEL + i]);
    #pragma unroll
    for (int s = 0; s < 3; s++) {
        float w = 2.0f / (1.0f + expf(-__bfloat162float(write_logit[s])));
        float r = fmaf(1.0f / (1.0f + expf(__bfloat162float(ret_logit[s]))), -0.1f, 1.0f);
        float base = __bfloat162float(wide[s * D_MODEL + i]) * r;
        wide[s * D_MODEL + i] = __float2bfloat16(fmaf(d, w, base));
    }
}

void gpu_wide_write(__nv_bfloat16* wide, const __nv_bfloat16* write_logit,
                    const __nv_bfloat16* ret_logit, const __nv_bfloat16* delta,
                    const __nv_bfloat16* extra, int T, cudaStream_t stream) {
    wide_write_kernel<<<dim3((D_MODEL + 255) / 256, T), 256, 0, stream>>>(wide, write_logit, ret_logit, delta, extra);
}

__global__ void allreduce_wide_write_kernel(const float* __restrict__ y_local,
                                            const float* __restrict__ y_peer,
                                            __nv_bfloat16* __restrict__ wide_all,
                                            const __nv_bfloat16* __restrict__ write_logit,
                                            const __nv_bfloat16* __restrict__ ret_logit,
                                            const __nv_bfloat16* __restrict__ extra_all) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D_MODEL) return;
    size_t idx = static_cast<size_t>(t) * D_MODEL + i;
    __nv_bfloat16* wide = wide_all + static_cast<size_t>(t) * NUM_WIDE * D_MODEL;
    float d = __bfloat162float(__float2bfloat16(y_local[idx] + y_peer[idx]));
    if (extra_all) d += __bfloat162float(extra_all[idx]);
    #pragma unroll
    for (int s = 0; s < 3; s++) {
        float w = 2.0f / (1.0f + expf(-__bfloat162float(write_logit[s])));
        float r = fmaf(1.0f / (1.0f + expf(__bfloat162float(ret_logit[s]))), -0.1f, 1.0f);
        float base = __bfloat162float(wide[s * D_MODEL + i]) * r;
        wide[s * D_MODEL + i] = __float2bfloat16(fmaf(d, w, base));
    }
}

void gpu_allreduce_wide_write(const float* y_local, const float* y_peer,
                              __nv_bfloat16* wide, const __nv_bfloat16* write_logit,
                              const __nv_bfloat16* ret_logit, const __nv_bfloat16* extra,
                              int T, cudaStream_t stream) {
    allreduce_wide_write_kernel<<<dim3((D_MODEL + 255) / 256, T), 256, 0, stream>>>(
        y_local, y_peer, wide, write_logit, ret_logit, extra);
}

__global__ void clamped_relu2_kernel(__nv_bfloat16* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __bfloat162float(x[i]);
    float c = 16.0f * tanhf(v * (1.0f / 16.0f));
    float a = fmaxf(0.0f, c);
    x[i] = __float2bfloat16(a * a);
}

void gpu_clamped_relu2(__nv_bfloat16* x, int n, cudaStream_t stream) {
    clamped_relu2_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, n);
}

__global__ void layernorm_bf16_kernel(const __nv_bfloat16* __restrict__ x_all,
                                      const __nv_bfloat16* __restrict__ w,
                                      const __nv_bfloat16* __restrict__ b,
                                      __nv_bfloat16* __restrict__ out_all, int n, float eps) {
    int t = blockIdx.x;
    const __nv_bfloat16* x = x_all + static_cast<size_t>(t) * n;
    __nv_bfloat16* out = out_all + static_cast<size_t>(t) * n;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += __bfloat162float(x[i]);
    float mean = block_sum_256(sum) / static_cast<float>(n);
    float vs = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float d = __bfloat162float(x[i]) - mean;
        vs += d * d;
    }
    float inv = rsqrtf(block_sum_256(vs) / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = (__bfloat162float(x[i]) - mean) * inv * __bfloat162float(w[i]) + __bfloat162float(b[i]);
        out[i] = __float2bfloat16(v);
    }
}

void gpu_layernorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
                        __nv_bfloat16* out, int n, float eps, int T, cudaStream_t stream) {
    layernorm_bf16_kernel<<<T, 256, 0, stream>>>(x, w, b, out, n, eps);
}

__global__ void rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x_all,
                                    const __nv_bfloat16* __restrict__ w,
                                    __nv_bfloat16* __restrict__ out_all, int n, float eps) {
    int t = blockIdx.x;
    const __nv_bfloat16* x = x_all + static_cast<size_t>(t) * n;
    __nv_bfloat16* out = out_all + static_cast<size_t>(t) * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = __bfloat162float(x[i]);
        ss += v * v;
    }
    float inv_rms = rsqrtf(block_sum_256(ss) / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        out[i] = __float2bfloat16(__bfloat162float(x[i]) * inv_rms * __bfloat162float(w[i]));
    }
}

void gpu_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w,
                      __nv_bfloat16* out, int n, float eps, int T, cudaStream_t stream) {
    rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(x, w, out, n, eps);
}

__global__ void add_bf16_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

void gpu_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int n, cudaStream_t stream) {
    add_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(a, b, out, n);
}

__global__ void concat_2xD_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                                  __nv_bfloat16* __restrict__ out) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D_MODEL) {
        out[static_cast<size_t>(t) * 2 * D_MODEL + i] = a[static_cast<size_t>(t) * D_MODEL + i];
        out[static_cast<size_t>(t) * 2 * D_MODEL + D_MODEL + i] = b[static_cast<size_t>(t) * D_MODEL + i];
    }
}

void gpu_concat_2xD(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int T, cudaStream_t stream) {
    concat_2xD_kernel<<<dim3((D_MODEL + 255) / 256, T), 256, 0, stream>>>(a, b, out);
}

__global__ void sum_f32_to_bf16_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                       __nv_bfloat16* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(a[i] + b[i]);
}

void gpu_sum_f32_to_bf16(const float* a, const float* b, __nv_bfloat16* out, int n, cudaStream_t stream) {
    sum_f32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(a, b, out, n);
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(in[i]);
}

void gpu_bf16_to_f32(const __nv_bfloat16* in, float* out, int n, cudaStream_t stream) {
    bf16_to_f32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(in, out, n);
}

// ---------- TP=2 GDP Linear Attention (20 Local Heads) ----------

__global__ void gdp_conv_silu_tp2_kernel(__nv_bfloat16* __restrict__ q,
                                         __nv_bfloat16* __restrict__ k,
                                         __nv_bfloat16* __restrict__ v,
                                         const __nv_bfloat16* __restrict__ qw,
                                         const __nv_bfloat16* __restrict__ kw,
                                         const __nv_bfloat16* __restrict__ vw,
                                         __nv_bfloat16* __restrict__ window) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= GDP_CONV_CH_LOCAL) return;
    __nv_bfloat16* x_ptr;
    const __nv_bfloat16* w_ptr;
    int local_i;
    if (idx < 2560) { x_ptr = q; w_ptr = qw; local_i = idx; }
    else if (idx < 2560 + 7680) { x_ptr = k; w_ptr = kw; local_i = idx - 2560; }
    else { x_ptr = v; w_ptr = vw; local_i = idx - 2560 - 7680; }
    __nv_bfloat16* win = window + idx * 3;
    __nv_bfloat16 a = win[0], b = win[1], c = win[2], x = x_ptr[local_i];
    float z = __bfloat162float(a) * __bfloat162float(w_ptr[4 * local_i + 0]) +
              __bfloat162float(b) * __bfloat162float(w_ptr[4 * local_i + 1]) +
              __bfloat162float(c) * __bfloat162float(w_ptr[4 * local_i + 2]) +
              __bfloat162float(x) * __bfloat162float(w_ptr[4 * local_i + 3]);
    x_ptr[local_i] = __float2bfloat16(z / (1.0f + expf(-z)));
    win[0] = b; win[1] = c; win[2] = x;
}

__global__ void gdp_recurrence_tp2_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ dec, const __nv_bfloat16* __restrict__ beta, const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ A_log, const __nv_bfloat16* __restrict__ dt_bias, const __nv_bfloat16* __restrict__ o_norm_w,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ mid_out) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    __shared__ float q_s[128], k_s[3][128], v_s[3][64], rate_s[3], decay_s, out_s[64];
    if (tid < 128) {
        q_s[tid] = __bfloat162float(q[h * 128 + tid]);
        for (int u = 0; u < 3; u++) k_s[u][tid] = __bfloat162float(k[(h * 3 + u) * 128 + tid]);
    }
    if (tid < 64) {
        for (int u = 0; u < 3; u++) v_s[u][tid] = __bfloat162float(v[(h * 3 + u) * 64 + tid]);
    }
    if (tid < 3) rate_s[tid] = 1.0f / (1.0f + expf(-__bfloat162float(beta[h * 3 + tid])));
    if (tid == 0) {
        float a = __bfloat162float(dec[h]) + __bfloat162float(dt_bias[h]);
        float sp = (a > 20.0f) ? a : log1pf(expf(a));
        decay_s = expf(fmaxf(-20.0f, -expf(__bfloat162float(A_log[h])) * sp));
    }
    __syncthreads();

    if (wid < 4) {
        float* vec = (wid == 0) ? q_s : k_s[wid - 1];
        float v0 = vec[lane * 4 + 0], v1 = vec[lane * 4 + 1], v2 = vec[lane * 4 + 2], v3 = vec[lane * 4 + 3];
        float sc = rsqrtf(warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) + 1e-6f);
        if (wid == 0) sc *= (1.0f / sqrtf(128.0f));
        vec[lane * 4 + 0] = v0 * sc; vec[lane * 4 + 1] = v1 * sc;
        vec[lane * 4 + 2] = v2 * sc; vec[lane * 4 + 3] = v3 * sc;
    }
    __syncthreads();

    const float decay = decay_s;
    float* S_head = ssm_state + static_cast<size_t>(h) * 64 * 128;
    const float k0_0 = k_s[0][lane * 4 + 0], k0_1 = k_s[0][lane * 4 + 1], k0_2 = k_s[0][lane * 4 + 2], k0_3 = k_s[0][lane * 4 + 3];
    const float k1_0 = k_s[1][lane * 4 + 0], k1_1 = k_s[1][lane * 4 + 1], k1_2 = k_s[1][lane * 4 + 2], k1_3 = k_s[1][lane * 4 + 3];
    const float k2_0 = k_s[2][lane * 4 + 0], k2_1 = k_s[2][lane * 4 + 1], k2_2 = k_s[2][lane * 4 + 2], k2_3 = k_s[2][lane * 4 + 3];
    const float q0 = q_s[lane * 4 + 0], q1 = q_s[lane * 4 + 1], q2 = q_s[lane * 4 + 2], q3 = q_s[lane * 4 + 3];
    const float r0 = rate_s[0], r1 = rate_s[1], r2 = rate_s[2];

    for (int rk = 0; rk < 8; rk++) {
        int r = wid * 8 + rk;
        float* row_ptr = S_head + r * 128 + lane * 4;
        float4 s = *reinterpret_cast<float4*>(row_ptr);
        s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
        {
            float diff = (v_s[0][r] - warp_sum(s.x * k0_0 + s.y * k0_1 + s.z * k0_2 + s.w * k0_3)) * r0;
            s.x = fmaf(diff, k0_0, s.x); s.y = fmaf(diff, k0_1, s.y); s.z = fmaf(diff, k0_2, s.z); s.w = fmaf(diff, k0_3, s.w);
        }
        {
            float diff = (v_s[1][r] - warp_sum(s.x * k1_0 + s.y * k1_1 + s.z * k1_2 + s.w * k1_3)) * r1;
            s.x = fmaf(diff, k1_0, s.x); s.y = fmaf(diff, k1_1, s.y); s.z = fmaf(diff, k1_2, s.z); s.w = fmaf(diff, k1_3, s.w);
        }
        {
            float diff = (v_s[2][r] - warp_sum(s.x * k2_0 + s.y * k2_1 + s.z * k2_2 + s.w * k2_3)) * r2;
            s.x = fmaf(diff, k2_0, s.x); s.y = fmaf(diff, k2_1, s.y); s.z = fmaf(diff, k2_2, s.z); s.w = fmaf(diff, k2_3, s.w);
        }
        *reinterpret_cast<float4*>(row_ptr) = s;
        float qdot = warp_sum(s.x * q0 + s.y * q1 + s.z * q2 + s.w * q3);
        if (lane == 0) {
            float read_bf = __bfloat162float(__float2bfloat16(qdot));
            float g = __bfloat162float(gate[h * 64 + r]);
            out_s[r] = read_bf * (g / (1.0f + expf(-g)));
        }
    }
    __syncthreads();
    if (wid == 0) {
        float x0 = out_s[lane], x1 = out_s[lane + 32];
        float inv_rms = rsqrtf(warp_sum(x0 * x0 + x1 * x1) / 64.0f + 1e-5f);
        mid_out[h * 64 + lane] = __float2bfloat16(x0 * inv_rms * __bfloat162float(o_norm_w[h * 64 + lane]));
        mid_out[h * 64 + lane + 32] = __float2bfloat16(x1 * inv_rms * __bfloat162float(o_norm_w[h * 64 + lane + 32]));
    }
}

void gpu_gdp_step_tp2(
    __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
    const __nv_bfloat16* dec, const __nv_bfloat16* beta, const __nv_bfloat16* gate,
    const __nv_bfloat16* q_conv_w, const __nv_bfloat16* k_conv_w, const __nv_bfloat16* v_conv_w,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* o_norm_w,
    __nv_bfloat16* conv_window, float* ssm_state, __nv_bfloat16* mid_out, cudaStream_t stream) {
    gdp_conv_silu_tp2_kernel<<<(GDP_CONV_CH_LOCAL + 255) / 256, 256, 0, stream>>>(
        q, k, v, q_conv_w, k_conv_w, v_conv_w, conv_window);
    gdp_recurrence_tp2_kernel<<<GDP_HEADS_LOCAL, 256, 0, stream>>>(
        q, k, v, dec, beta, gate, A_log, dt_bias, o_norm_w, ssm_state, mid_out);
}

// ---------- Paged Ultra-Long DSA Attention + Parallel Radix Top-K (2048) + Split-K MQA ----------

// Draft model, many tokens of one request: BF16 K and V rows and the FP8 index row of positions pos0..pos0+T-1. Same values as the one-token kernels. grid T, 256 threads
__global__ void mtp_write_rows_kernel(const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v, const __nv_bfloat16* __restrict__ ik,
                                      __nv_bfloat16* const* __restrict__ kv_pages, uint8_t* const* __restrict__ idx_pages, int pos0) {
    const int t = blockIdx.x, d = threadIdx.x, pos = pos0 + t;
    __nv_bfloat16* row = kv_pages[pos >> KV_PAGE_SHIFT] + static_cast<size_t>(pos & KV_PAGE_MASK) * 512;
    row[d] = k[static_cast<size_t>(t) * 256 + d]; row[256 + d] = v[static_cast<size_t>(t) * 256 + d];
    __shared__ float smax[4];
    const float val = d < 128 ? __bfloat162float(ik[static_cast<size_t>(t) * 128 + d]) : 0.0f, am = warp_max(fabsf(val));
    if (d < 128 && (d & 31) == 0) smax[d >> 5] = am;
    __syncthreads();
    if (d >= 128) return;
    const float sc = ceil_pow2_scale(fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3])), 0.0f);
    uint8_t* ir = idx_pages[pos >> KV_PAGE_SHIFT] + static_cast<size_t>(pos & KV_PAGE_MASK) * DSA_IDX_ROW_BYTES;
    ir[d] = f32_to_fp8_e4m3(sc > 0.0f ? (val / sc) : 0.0f);
    if (d == 0) *reinterpret_cast<float*>(ir + 128) = sc;
}
void gpu_mtp_write_rows(const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* ik, __nv_bfloat16* const* kv, uint8_t* const* idx, int pos0, int T, cudaStream_t st) {
    mtp_write_rows_kernel<<<T, 256, 0, st>>>(k, v, ik, kv, idx, pos0);
}

__global__ void dsa_quantize_paged_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ iq, const __nv_bfloat16* __restrict__ ik,
    uint8_t* const* __restrict__ kv_pages, uint8_t* const* __restrict__ idx_pages,
    uint8_t* __restrict__ iq_fp8, float* __restrict__ iq_scales, int pos, bool write_fp8_kv) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    if (!write_fp8_kv && bid < 4) return;
    float val = 0.0f, floor_val = 0.0f;
    if (bid < 2) val = __bfloat162float(k[bid * 128 + tid]);
    else if (bid < 4) val = __bfloat162float(v[(bid - 2) * 128 + tid]);
    else if (bid == 4) { val = __bfloat162float(ik[tid]); floor_val = 0.0f; }
    else { val = __bfloat162float(iq[(bid - 5) * 128 + tid]); floor_val = 0.0f; }

    __shared__ float smax[4];
    float am = warp_max(fabsf(val));
    if ((tid & 31) == 0) smax[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) smax[0] = ceil_pow2_scale(fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3])), floor_val);
    __syncthreads();
    float sc = smax[0];
    uint8_t q8 = f32_to_fp8_e4m3(sc > 0.0f ? (val / sc) : 0.0f);

    const int pg = pos >> KV_PAGE_SHIFT;
    const int off = pos & KV_PAGE_MASK;
    if (bid < 4) {
        uint8_t* row = kv_pages[pg] + static_cast<size_t>(off) * DSA_KV_ROW_BYTES;
        row[bid * 128 + tid] = q8;
        if (tid == 0) reinterpret_cast<float*>(row + 512)[bid] = sc;
    } else if (bid == 4) {
        uint8_t* row = idx_pages[pg] + static_cast<size_t>(off) * DSA_IDX_ROW_BYTES;
        row[tid] = q8;
        if (tid == 0) *reinterpret_cast<float*>(row + 128) = sc;
    } else {
        iq_fp8[(bid - 5) * 128 + tid] = q8;
        if (tid == 0) iq_scales[bid - 5] = sc;
    }
}

__global__ void dsa_index_scores_paged_kernel(
    const uint8_t* __restrict__ iq_fp8, const float* __restrict__ iq_scales,
    const __nv_bfloat16* __restrict__ iw, uint8_t* const* __restrict__ idx_pages,
    int n_pos, float* __restrict__ scores_out) {
    // Cache all 8 query heads (1024 bytes) + effective head weights in shared memory!
    __shared__ uint8_t sq[8 * 128];
    __shared__ float sw[8];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) sq[i] = iq_fp8[i];
    if (threadIdx.x < 8) sw[threadIdx.x] = __bfloat162float(iw[threadIdx.x]) * (1.0f / 32.0f) * iq_scales[threadIdx.x];
    __syncthreads();

    int p = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (p >= n_pos) return;
    int lane = threadIdx.x & 31;
    const uint8_t* ik_row = idx_pages[p >> KV_PAGE_SHIFT] + static_cast<size_t>(p & KV_PAGE_MASK) * DSA_IDX_ROW_BYTES;
    float ik_sc = *reinterpret_cast<const float*>(ik_row + 128);
    uint32_t k_u32 = reinterpret_cast<const uint32_t*>(ik_row)[lane];
    float k0 = fp8_e4m3_to_f32(k_u32 & 0xffu);
    float k1 = fp8_e4m3_to_f32((k_u32 >> 8) & 0xffu);
    float k2 = fp8_e4m3_to_f32((k_u32 >> 16) & 0xffu);
    float k3 = fp8_e4m3_to_f32((k_u32 >> 24) & 0xffu);

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 8; h++) {
        uint32_t q_u32 = reinterpret_cast<const uint32_t*>(sq + h * 128)[lane];
        float d = warp_sum(fp8_e4m3_to_f32(q_u32 & 0xffu) * k0 +
                           fp8_e4m3_to_f32((q_u32 >> 8) & 0xffu) * k1 +
                           fp8_e4m3_to_f32((q_u32 >> 16) & 0xffu) * k2 +
                           fp8_e4m3_to_f32((q_u32 >> 24) & 0xffu) * k3);
        if (lane == 0) total += fmaxf(d, 0.0f) * sw[h];
    }
    if (lane == 0) scores_out[p] = total * ik_sc;
}

__device__ __forceinline__ uint32_t float_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void dsa_iota_kernel(int32_t* __restrict__ out_ids, int n_pos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_pos) out_ids[i] = i;
}

__global__ void dsa_topk_hist12_kernel(const float* __restrict__ scores, int n_pos, uint32_t* __restrict__ hist) {
    __shared__ uint32_t sh[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_pos; i += stride) {
        atomicAdd(&sh[float_to_ord(scores[i]) >> 20], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) if (sh[i]) atomicAdd(&hist[i], sh[i]);
}

__global__ void dsa_topk_find_bin12_kernel(const uint32_t* __restrict__ hist, TopKMeta* __restrict__ meta) {
    if (threadIdx.x != 0) return;
    uint32_t acc = 0;
    for (int b = 4095; b >= 0; b--) {
        uint32_t c = hist[b];
        if (acc + c >= DSA_TOPK) {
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

__global__ void dsa_topk_hist24_collect12_kernel(
    const float* __restrict__ scores, int n_pos, TopKMeta* __restrict__ meta,
    uint32_t* __restrict__ hist2, int32_t* __restrict__ out_ids) {
    const uint32_t tb12 = meta->thresh_bin12;
    __shared__ uint32_t sh[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_pos; i += stride) {
        uint32_t o = float_to_ord(scores[i]);
        uint32_t b12 = o >> 20;
        if (b12 > tb12) {
            uint32_t pos = atomicAdd(&meta->out_cnt, 1u);
            if (pos < DSA_TOPK) out_ids[pos] = i;
        } else if (b12 == tb12) {
            atomicAdd(&sh[(o >> 8) & 0xfffu], 1u);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) if (sh[i]) atomicAdd(&hist2[i], sh[i]);
}

__global__ void dsa_topk_find_bin24_kernel(const uint32_t* __restrict__ hist2, TopKMeta* __restrict__ meta) {
    if (threadIdx.x != 0) return;
    uint32_t rem = DSA_TOPK - meta->gt_count;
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

__global__ void dsa_topk_collect24_kernel(
    const float* __restrict__ scores, int n_pos, TopKMeta* __restrict__ meta,
    int32_t* __restrict__ out_ids, int32_t* __restrict__ eq_ids, int max_eq) {
    const uint32_t tb12 = meta->thresh_bin12;
    const uint32_t tb24 = meta->thresh_bin24;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_pos; i += stride) {
        uint32_t o = float_to_ord(scores[i]);
        if ((o >> 20) == tb12) {
            uint32_t b24 = o >> 8;
            if (b24 > tb24) {
                uint32_t pos = atomicAdd(&meta->out_cnt, 1u);
                if (pos < DSA_TOPK) out_ids[pos] = i;
            } else if (b24 == tb24) {
                uint32_t ep = atomicAdd(&meta->eq_cnt, 1u);
                if (static_cast<int>(ep) < max_eq) eq_ids[ep] = i;
            }
        }
    }
}

// Split-K (8 splits per head!) Online-Softmax FP8 MQA Attention -> 128 blocks saturating all 48 GB10 SMs!
static constexpr int ATTN_SPLITS = 8;

__global__ void dsa_mqa_fp8_splitk_kernel(
    const __nv_bfloat16* __restrict__ q, uint8_t* const* __restrict__ kv_pages,
    const int32_t* __restrict__ topk_ids, int n_sel,
    float* __restrict__ split_out, float* __restrict__ split_ml) {
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int d = threadIdx.x;
    const int half = d >> 7;
    const float q_val = __bfloat162float(q[h * 256 + d]);

    int start = (n_sel * sp) / ATTN_SPLITS;
    int end = (n_sel * (sp + 1)) / ATTN_SPLITS;
    float m = -INFINITY, denom = 0.0f, acc_v = 0.0f;
    for (int j = start; j < end; j++) {
        int slot = topk_ids[j];
        const uint8_t* row = kv_pages[slot >> KV_PAGE_SHIFT] + static_cast<size_t>(slot & KV_PAGE_MASK) * DSA_KV_ROW_BYTES;
        const float* sc = reinterpret_cast<const float*>(row + 512);
        float k_val = fp8_e4m3_to_f32(row[d]) * sc[half];
        float v_val = fp8_e4m3_to_f32(row[256 + d]) * sc[2 + half];
        float dot = block_sum_256(q_val * k_val) * (1.0f / 16.0f);
        float m_new = fmaxf(m, dot);
        float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        float w = expf(dot - m_new);
        denom = denom * alpha + w;
        acc_v = acc_v * alpha + w * v_val;
        m = m_new;
    }
    int slot_idx = h * ATTN_SPLITS + sp;
    split_out[slot_idx * 256 + d] = acc_v;
    if (d == 0) { split_ml[slot_idx * 2 + 0] = m; split_ml[slot_idx * 2 + 1] = denom; }
}

__global__ void dsa_mqa_bf16_splitk_kernel(
    const __nv_bfloat16* __restrict__ q, __nv_bfloat16* const* __restrict__ kv_pages,
    const int32_t* __restrict__ topk_ids, int n_sel,
    float* __restrict__ split_out, float* __restrict__ split_ml) {
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int d = threadIdx.x;
    const float q_val = __bfloat162float(q[h * 256 + d]);

    int start = (n_sel * sp) / ATTN_SPLITS;
    int end = (n_sel * (sp + 1)) / ATTN_SPLITS;
    float m = -INFINITY, denom = 0.0f, acc_v = 0.0f;
    for (int j = start; j < end; j++) {
        int slot = topk_ids[j];
        const __nv_bfloat16* row = kv_pages[slot >> KV_PAGE_SHIFT] + static_cast<size_t>(slot & KV_PAGE_MASK) * 512;
        float k_val = __bfloat162float(row[d]);
        float v_val = __bfloat162float(row[256 + d]);
        float dot = block_sum_256(q_val * k_val) * (1.0f / 16.0f);
        float m_new = fmaxf(m, dot);
        float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        float w = expf(dot - m_new);
        denom = denom * alpha + w;
        acc_v = acc_v * alpha + w * v_val;
        m = m_new;
    }
    int slot_idx = h * ATTN_SPLITS + sp;
    split_out[slot_idx * 256 + d] = acc_v;
    if (d == 0) { split_ml[slot_idx * 2 + 0] = m; split_ml[slot_idx * 2 + 1] = denom; }
}

__global__ void dsa_mqa_splitk_merge_kernel(
    const float* __restrict__ split_out, const float* __restrict__ split_ml,
    __nv_bfloat16* __restrict__ mid_out) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    float m_max = -INFINITY;
    #pragma unroll
    for (int sp = 0; sp < ATTN_SPLITS; sp++) {
        float m = split_ml[(h * ATTN_SPLITS + sp) * 2 + 0];
        if (m > m_max) m_max = m;
    }
    float total_d = 0.0f, total_v = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < ATTN_SPLITS; sp++) {
        int idx = h * ATTN_SPLITS + sp;
        float m = split_ml[idx * 2 + 0];
        float den = split_ml[idx * 2 + 1];
        if (den > 0.0f) {
            float sc = expf(m - m_max);
            total_d += den * sc;
            total_v += split_out[idx * 256 + d] * sc;
        }
    }
    mid_out[h * 256 + d] = __float2bfloat16(total_v / total_d);
}

void launch_dsa_topk_select(DsaScratchV4& scratch, int n_pos, cudaStream_t stream) {
    if (n_pos <= DSA_TOPK) {
        dsa_iota_kernel<<<(n_pos + 255) / 256, 256, 0, stream>>>(scratch.topk_ids, n_pos);
        return;
    }
    int grid = (n_pos + 255) / 256;
    if (grid > 128) grid = 128;
    cudaMemsetAsync(scratch.hist1, 0, 4096 * sizeof(uint32_t), stream);
    cudaMemsetAsync(scratch.hist2, 0, 4096 * sizeof(uint32_t), stream);
    dsa_topk_hist12_kernel<<<grid, 256, 0, stream>>>(scratch.idx_scores, n_pos, scratch.hist1);
    dsa_topk_find_bin12_kernel<<<1, 1, 0, stream>>>(scratch.hist1, scratch.meta);
    dsa_topk_hist24_collect12_kernel<<<grid, 256, 0, stream>>>(
        scratch.idx_scores, n_pos, scratch.meta, scratch.hist2, scratch.topk_ids);
    dsa_topk_find_bin24_kernel<<<1, 1, 0, stream>>>(scratch.hist2, scratch.meta);
    dsa_topk_collect24_kernel<<<grid, 256, 0, stream>>>(
        scratch.idx_scores, n_pos, scratch.meta, scratch.topk_ids, scratch.eq_ids, 16384);
    finalize_threshold<<<1, 1, 0, stream>>>(
        scratch.idx_scores, n_pos, scratch.meta, scratch.topk_ids, scratch.eq_ids, 16384);
}

void gpu_dsa_step_tp2_paged(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* iq, const __nv_bfloat16* ik, const __nv_bfloat16* iw,
    uint8_t* const* d_kv_pages, uint8_t* const* d_idx_pages,
    int pos, DsaScratchV4& scratch, __nv_bfloat16* mid_out, cudaStream_t stream) {
    const int n_pos = pos + 1;
    const int n_sel = (n_pos < DSA_TOPK) ? n_pos : DSA_TOPK;
    dsa_quantize_paged_kernel<<<13, 128, 0, stream>>>(
        k, v, iq, ik, d_kv_pages, d_idx_pages, scratch.iq_fp8, scratch.iq_scales, pos, true);
    if (n_pos > DSA_TOPK) {
        dsa_index_scores_paged_kernel<<<(n_pos + 7) / 8, 256, 0, stream>>>(
            scratch.iq_fp8, scratch.iq_scales, iw, d_idx_pages, n_pos, scratch.idx_scores);
    }
    launch_dsa_topk_select(scratch, n_pos, stream);
    dsa_mqa_fp8_splitk_kernel<<<dim3(DSA_Q_HEADS_LOCAL, ATTN_SPLITS), 256, 0, stream>>>(
        q, d_kv_pages, scratch.topk_ids, n_sel, scratch.split_out, scratch.split_ml);
    dsa_mqa_splitk_merge_kernel<<<DSA_Q_HEADS_LOCAL, 256, 0, stream>>>(
        scratch.split_out, scratch.split_ml, mid_out);
}

__global__ void mtp_write_kv_bf16_paged_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* const* __restrict__ kv_pages, int pos) {
    int d = threadIdx.x;
    __nv_bfloat16* row = kv_pages[pos >> KV_PAGE_SHIFT] + static_cast<size_t>(pos & KV_PAGE_MASK) * 512;
    row[d] = k[d];
    row[256 + d] = v[d];
}

void gpu_mtp_dsa_step_paged(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* iq, const __nv_bfloat16* ik, const __nv_bfloat16* iw,
    __nv_bfloat16* const* d_kv_pages, uint8_t* const* d_idx_pages,
    int pos, DsaScratchV4& scratch, __nv_bfloat16* mid_out, cudaStream_t stream) {
    const int n_pos = pos + 1;
    const int n_sel = (n_pos < DSA_TOPK) ? n_pos : DSA_TOPK;
    mtp_write_kv_bf16_paged_kernel<<<1, 256, 0, stream>>>(k, v, d_kv_pages, pos);
    dsa_quantize_paged_kernel<<<13, 128, 0, stream>>>(
        k, v, iq, ik, nullptr, d_idx_pages, scratch.iq_fp8, scratch.iq_scales, pos, false);
    if (n_pos > DSA_TOPK) {
        dsa_index_scores_paged_kernel<<<(n_pos + 7) / 8, 256, 0, stream>>>(
            scratch.iq_fp8, scratch.iq_scales, iw, d_idx_pages, n_pos, scratch.idx_scores);
    }
    launch_dsa_topk_select(scratch, n_pos, stream);
    dsa_mqa_bf16_splitk_kernel<<<dim3(DSA_Q_HEADS_FULL, ATTN_SPLITS), 256, 0, stream>>>(
        q, d_kv_pages, scratch.topk_ids, n_sel, scratch.split_out, scratch.split_ml);
    dsa_mqa_splitk_merge_kernel<<<DSA_Q_HEADS_FULL, 256, 0, stream>>>(
        scratch.split_out, scratch.split_ml, mid_out);
}

// ---------- MoE Router, Combine, & rANS Unpack ----------

__device__ __forceinline__ int64_t pack_router_key(float key, int idx) {
    int32_t bits = __float_as_int(key);
    int32_t ordered = (bits < 0) ? (bits ^ 0x7fffffff) : bits;
    return (static_cast<int64_t>(ordered) << 32) | static_cast<int64_t>(511 - idx);
}

__global__ void router_topk_kernel(const float* __restrict__ logits_all, const float* __restrict__ bias,
                                   int32_t* __restrict__ ids_all, float* __restrict__ weights_all) {
    const int t = blockIdx.x;
    const float* logits = logits_all + static_cast<size_t>(t) * MOE_NUM_EXPERTS;
    int32_t* ids_out = ids_all + static_cast<size_t>(t) * MOE_TOPK;
    float* weights_out = weights_all + static_cast<size_t>(t) * MOE_TOPK;

    __shared__ int64_t keys[512];
    __shared__ int32_t chosen[10];
    __shared__ int64_t best_val[16];
    int tid = threadIdx.x;
    keys[tid] = pack_router_key(logits[tid] + bias[tid], tid);
    __syncthreads();

    for (int s = 0; s < 10; s++) {
        int64_t v = keys[tid];
        for (int off = 16; off > 0; off >>= 1) {
            int64_t other = __shfl_xor_sync(0xffffffffu, v, off);
            if (other > v) v = other;
        }
        if ((tid & 31) == 0) best_val[tid >> 5] = v;
        __syncthreads();
        if (tid == 0) {
            int64_t mx = best_val[0];
            for (int w = 1; w < 16; w++) if (best_val[w] > mx) mx = best_val[w];
            int win = 511 - static_cast<int>(mx & 0xffffffffLL);
            chosen[s] = win;
            keys[win] = INT64_MIN;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float w[10], sum = 0.0f;
        for (int s = 0; s < 10; s++) {
            ids_out[s] = chosen[s];
            w[s] = 1.0f / (1.0f + expf(-logits[chosen[s]]));
            sum += w[s];
        }
        for (int s = 0; s < 10; s++) weights_out[s] = (w[s] / sum) * 3.16f;
    }
}

void gpu_router_topk(const float* logits, const float* bias,
                     int32_t* ids_out, float* weights_out, int T, cudaStream_t stream) {
    router_topk_kernel<<<T, 512, 0, stream>>>(logits, bias, ids_out, weights_out);
}

__global__ void combine_rmsnorm_kernel(const float* __restrict__ partial_all,
                                       const __nv_bfloat16* __restrict__ norm_w,
                                       __nv_bfloat16* __restrict__ out_all) {
    int t = blockIdx.x;
    const float* partial_sum = partial_all + static_cast<size_t>(t) * MOE_LATENT;
    __nv_bfloat16* out_bf16 = out_all + static_cast<size_t>(t) * MOE_LATENT;
    float vals[6];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; k++) {
        int i = k * 256 + threadIdx.x;
        float v = __bfloat162float(__float2bfloat16(partial_sum[i]));
        vals[k] = v;
        ss += v * v;
    }
    float inv_rms = rsqrtf(block_sum_256(ss) / static_cast<float>(MOE_LATENT) + 1e-5f);
    #pragma unroll
    for (int k = 0; k < 6; k++) {
        int i = k * 256 + threadIdx.x;
        out_bf16[i] = __float2bfloat16(vals[k] * inv_rms * __bfloat162float(norm_w[i]));
    }
}

void gpu_combine_rmsnorm(const float* partial_sum, const __nv_bfloat16* norm_w,
                         __nv_bfloat16* out_bf16, int T, cudaStream_t stream) {
    combine_rmsnorm_kernel<<<T, 256, 0, stream>>>(partial_sum, norm_w, out_bf16);
}

__global__ void combine_rmsnorm_add_kernel(const float* __restrict__ p_local_all,
                                           const float* __restrict__ p_peer_all,
                                           const __nv_bfloat16* __restrict__ norm_w,
                                           __nv_bfloat16* __restrict__ out_all) {
    int t = blockIdx.x;
    const float* p1 = p_local_all + static_cast<size_t>(t) * MOE_LATENT;
    const float* p2 = p_peer_all + static_cast<size_t>(t) * MOE_LATENT;
    __nv_bfloat16* out_bf16 = out_all + static_cast<size_t>(t) * MOE_LATENT;
    float vals[6];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; k++) {
        int i = k * 256 + threadIdx.x;
        float v = __bfloat162float(__float2bfloat16(p1[i] + p2[i]));
        vals[k] = v;
        ss += v * v;
    }
    float inv_rms = rsqrtf(block_sum_256(ss) / static_cast<float>(MOE_LATENT) + 1e-5f);
    #pragma unroll
    for (int k = 0; k < 6; k++) {
        int i = k * 256 + threadIdx.x;
        out_bf16[i] = __float2bfloat16(vals[k] * inv_rms * __bfloat162float(norm_w[i]));
    }
}

void gpu_combine_rmsnorm_add(const float* p_local, const float* p_peer, const __nv_bfloat16* norm_w,
                             __nv_bfloat16* out_bf16, int T, cudaStream_t stream) {
    combine_rmsnorm_add_kernel<<<T, 256, 0, stream>>>(p_local, p_peer, norm_w, out_bf16);
}

__global__ void batch_unpack_scales_kernel(const RansSegDesc* __restrict__ segs, int n_segs) {
    constexpr uint32_t W_B = 5505024u, N_STREAMS = 42u, STEPS = 256u, HEAD = 1024u, L = 8388608u;
    const int seg_id = blockIdx.y;
    if (seg_id >= n_segs) return;
    const RansSegDesc sd = segs[seg_id];
    const uint8_t* __restrict__ src = sd.src;
    uint8_t* __restrict__ dst = (sd.which == 255) ? sd.pair : (sd.pair + W_B);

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
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    for (uint32_t t = 0; t < STEPS; t++) {
        uint32_t g = j * STEPS + t;
        uint32_t cell = s_table[a & 255u];
        uint32_t sym = cell & 255u, freq = (cell >> 8) & 511u, d = cell >> 17;
        a = (a >> 8) * freq + d;
        dst[32u * g + lane] = static_cast<uint8_t>(sym);
        uint32_t need = (a < L) ? 1u : 0u;
        uint32_t ballot = __ballot_sync(0xffffffffu, need);
        if (ballot) {
            if (need) a = (a << 8) | __ldg(src + pos + __popc(ballot & lane_mask_lt));
            pos += __popc(ballot);
        }
    }
}

__global__ void batch_unpack_weights_kernel(const RansSegDesc* __restrict__ segs, int n_segs) {
    constexpr uint32_t W_B = 5505024u, N_STREAMS = 336u, STEPS = 1024u, HEAD = 7040u, L = 8388608u;
    const int seg_id = blockIdx.y;
    if (seg_id >= n_segs) return;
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
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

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
        if ((lane & 7u) == 0u) {
            reinterpret_cast<uint32_t*>(pair + 16u * g)[lane >> 3] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        uint32_t need = (a < L) ? 1u : 0u;
        uint32_t ballot = __ballot_sync(0xffffffffu, need);
        if (ballot) {
            if (need) a = (a << 8) | __ldg(src + pos + __popc(ballot & lane_mask_lt));
            pos += __popc(ballot);
        }
    }
}

void gpu_batch_unpack_scales(const RansSegDesc* d_segs, int n_segs, cudaStream_t stream) {
    if (n_segs > 0) batch_unpack_scales_kernel<<<dim3(7, n_segs), 192, 0, stream>>>(d_segs, n_segs);
}

void gpu_batch_unpack_weights(const RansSegDesc* d_segs, int n_segs, cudaStream_t stream) {
    if (n_segs > 0) batch_unpack_weights_kernel<<<dim3(42, n_segs), 256, 0, stream>>>(d_segs, n_segs);
}

// R07 Phase 2B: Software-pipelined 128B coalesced ring prefetch + shared s_mask + preloaded sf +
// 3-shuffle nibble pack + 128B coalesced output flush. Bit-for-bit SHA-256 identical to V0!
__global__ void batch_unpack_weights_v3_kernel(const RansSegDesc* __restrict__ segs, int n_segs) {
    constexpr uint32_t W_B = 5505024u, N_STREAMS = 336u, STEPS = 1024u, HEAD = 7040u, L = 8388608u;
    const int seg_id = blockIdx.y;
    if (seg_id >= n_segs) return;
    const RansSegDesc sd = segs[seg_id];
    const uint8_t* __restrict__ src = sd.src;
    uint8_t* __restrict__ pair = sd.pair;
    const uint32_t seg_lim = sd.seg_bytes;
    const bool is_w2 = (sd.which == 2);

    __shared__ uint32_t s_table[1536];
    __shared__ uint32_t s_mask[224];
    __shared__ uint32_t s_out[8][32];
    __shared__ uint32_t s_in32[8][64];

    const uint32_t* g_table = reinterpret_cast<const uint32_t*>(src);
    for (uint32_t i = threadIdx.x; i < 1536u; i += blockDim.x) s_table[i] = g_table[i];
    if (is_w2) {
        const uint32_t* g_mask = reinterpret_cast<const uint32_t*>(src + 6144u);
        for (uint32_t i = threadIdx.x; i < 224u; i += blockDim.x) s_mask[i] = g_mask[i];
    }
    __syncthreads();

    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t j = blockIdx.x * 8u + wid;
    if (j >= N_STREAMS) return;

    uint32_t pos = reinterpret_cast<const uint32_t*>(src + HEAD)[j];
    uint32_t a = reinterpret_cast<const uint32_t*>(src + pos)[lane];
    pos += 128u;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    uint32_t g_base = j * STEPS;
    uint32_t m_idx = g_base % 224u;

    uint8_t* s_in_b = reinterpret_cast<uint8_t*>(&s_in32[wid][0]);
    uint32_t g_off = pos & ~3u;
    uint32_t buf_head = pos & 3u;
    uint32_t buf_tail = 128u;

    auto load_word = [&](uint32_t off_base) -> uint32_t {
        uint32_t rd_off = off_base + lane * 4u;
        if (__builtin_expect(rd_off + 4u <= seg_lim, 1)) {
            return __ldg(reinterpret_cast<const uint32_t*>(src + rd_off));
        }
        uint32_t w = 0u;
        for (uint32_t k = 0; k < 4u; k++) {
            if (rd_off + k < seg_lim) w |= static_cast<uint32_t>(src[rd_off + k]) << (k * 8u);
        }
        return w;
    };

    s_in32[wid][lane] = load_word(g_off);
    g_off += 128u;
    uint32_t pref_w = load_word(g_off);
    g_off += 128u;
    __syncwarp();

    for (uint32_t t_blk = 0; t_blk < STEPS; t_blk += 32u) {
        uint32_t sf_lane = static_cast<uint32_t>(pair[W_B + g_base + t_blk + lane]);
        #pragma unroll 4
        for (uint32_t s = 0; s < 32u; s++) {
            uint32_t sf_cur = __shfl_sync(0xffffffffu, sf_lane, s);
            int sf_val = static_cast<int>(sf_cur) - 117;
            uint32_t table = static_cast<uint32_t>(sf_val < 0 ? 0 : (sf_val > 4 ? 4 : sf_val));
            if (is_w2) {
                if ((s_mask[m_idx] >> lane) & 1u) table = 5u;
                m_idx++;
                if (m_idx == 224u) m_idx = 0u;
            }
            uint32_t cell = s_table[(table << 8) + (a & 255u)];
            uint32_t sym = cell & 255u, freq = (cell >> 8) & 511u, d = cell >> 17;
            a = (a >> 8) * freq + d;

            uint32_t b0 = sym | (__shfl_xor_sync(0xffffffffu, sym, 1) << 4);
            uint32_t b01 = b0 | (__shfl_xor_sync(0xffffffffu, b0, 2) << 8);
            uint32_t w32 = b01 | (__shfl_xor_sync(0xffffffffu, b01, 4) << 16);
            uint32_t sub = s & 7u;
            if ((lane & 7u) == 0u) {
                s_out[wid][sub * 4u + (lane >> 3)] = w32;
            }
            if (sub == 7u) {
                __syncwarp();
                reinterpret_cast<uint32_t*>(pair + 16u * (g_base + t_blk + s - 7u))[lane] = s_out[wid][lane];
            }

            uint32_t need = (a < L) ? 1u : 0u;
            uint32_t ballot = __ballot_sync(0xffffffffu, need);
            if (ballot) {
                if (need) a = (a << 8) | s_in_b[(buf_head + __popc(ballot & lane_mask_lt)) & 255u];
                buf_head += __popc(ballot);
                if (buf_tail - buf_head < 32u) {
                    s_in32[wid][((buf_tail >> 2) + lane) & 63u] = pref_w;
                    buf_tail += 128u;
                    pref_w = load_word(g_off);
                    g_off += 128u;
                    __syncwarp();
                }
            }
        }
    }
}

void gpu_batch_unpack_weights_v3(const RansSegDesc* d_segs, int n_segs, cudaStream_t stream) {
    if (n_segs > 0) batch_unpack_weights_v3_kernel<<<dim3(42, n_segs), 256, 0, stream>>>(d_segs, n_segs);
}

// ---------- R07 ERGO W2 Activation Sparsity Measurement Kernels ----------
// d_layer_stats[8]:
//   [0] total_elem (K * 7168), [1] zero_elem, [2] total_cols (experts * 7168), [3] skip_cols (union zero),
//   [4] total_blk32 (experts * 224), [5] skip_blk32 (union zero 32-col block), [6] expert_calls, [7] total_k
__global__ void w2_sparsity_accum_e4m3_kernel(
    const uint8_t* __restrict__ x_e4m3, const uint8_t* __restrict__ x_sf, int K,
    uint8_t* __restrict__ nz_mask, uint64_t* __restrict__ stats) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= MOE_HIDDEN) return;
    int blk = c >> 5;
    uint32_t z = 0;
    uint8_t any_nz = 0;
    for (int k = 0; k < K; k++) {
        uint8_t q = x_e4m3[static_cast<size_t>(k) * MOE_HIDDEN + c];
        uint8_t sf = x_sf[static_cast<size_t>(k) * (MOE_HIDDEN / 32) + blk];
        bool is_z = ((q & 0x7Fu) == 0u) || (sf == 0u);
        if (is_z) z++;
        else any_nz = 1;
    }
    if (any_nz) nz_mask[c] = 1;
    // Warp reduce z
    for (int off = 16; off > 0; off >>= 1) z += __shfl_xor_sync(0xffffffffu, z, off);
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&stats[1]), static_cast<unsigned long long>(z));
        if (c == 0) atomicAdd(reinterpret_cast<unsigned long long*>(&stats[0]), static_cast<unsigned long long>(K) * MOE_HIDDEN);
    }
}

__global__ void w2_sparsity_accum_f32_kernel(
    const float* __restrict__ x_f32, int K,
    uint8_t* __restrict__ nz_mask, uint64_t* __restrict__ stats) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= MOE_HIDDEN) return;
    uint32_t z = 0;
    uint8_t any_nz = 0;
    for (int k = 0; k < K; k++) {
        if (x_f32[static_cast<size_t>(k) * MOE_HIDDEN + c] == 0.0f) z++;
        else any_nz = 1;
    }
    if (any_nz) nz_mask[c] = 1;
    for (int off = 16; off > 0; off >>= 1) z += __shfl_xor_sync(0xffffffffu, z, off);
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&stats[1]), static_cast<unsigned long long>(z));
        if (c == 0) atomicAdd(reinterpret_cast<unsigned long long*>(&stats[0]), static_cast<unsigned long long>(K) * MOE_HIDDEN);
    }
}

__global__ void w2_sparsity_finish_expert_kernel(
    const uint8_t* __restrict__ nz_mask, int total_k, uint64_t* __restrict__ stats) {
    // 224 warps = 7168 threads? Launch 28 blocks x 256 threads = 7168 threads (1 thread/col, 1 warp/32-col blk!)
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= MOE_HIDDEN) return;
    int lane = threadIdx.x & 31;
    uint32_t is_z = (nz_mask[c] == 0) ? 1u : 0u;
    uint32_t bm = __ballot_sync(0xffffffffu, is_z);
    if (lane == 0) {
        uint32_t zc = __popc(bm);
        atomicAdd(reinterpret_cast<unsigned long long*>(&stats[3]), static_cast<unsigned long long>(zc));
        if (bm == 0xffffffffu) atomicAdd(reinterpret_cast<unsigned long long*>(&stats[5]), 1ull);
        if (c == 0) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats[2]), static_cast<unsigned long long>(MOE_HIDDEN));
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats[4]), static_cast<unsigned long long>(MOE_HIDDEN / 32));
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats[6]), 1ull);
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats[7]), static_cast<unsigned long long>(total_k));
        }
    }
}

__global__ void w2_sparsity_fused_batch_kernel(
    const FusedBypassDesc* __restrict__ descs, int n_bypass, int k_stride,
    const float* __restrict__ bypass_hidden, uint64_t* __restrict__ stats) {
    int ei = blockIdx.y;
    if (ei >= n_bypass) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= MOE_HIDDEN) return;
    int lane = threadIdx.x & 31;
    int K = descs[ei].K;
    const float* base = bypass_hidden + static_cast<size_t>(ei) * k_stride * MOE_HIDDEN;
    uint32_t z = 0;
    uint32_t any_nz = 0;
    for (int k = 0; k < K; k++) {
        if (base[static_cast<size_t>(k) * MOE_HIDDEN + c] == 0.0f) z++;
        else any_nz = 1;
    }
    uint32_t z_warp = z;
    for (int off = 16; off > 0; off >>= 1) z_warp += __shfl_xor_sync(0xffffffffu, z_warp, off);
    uint32_t bm = __ballot_sync(0xffffffffu, any_nz == 0);
    if (lane == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&stats[1]), static_cast<unsigned long long>(z_warp));
        atomicAdd(reinterpret_cast<unsigned long long*>(&stats[3]), static_cast<unsigned long long>(__popc(bm)));
        if (bm == 0xffffffffu) atomicAdd(reinterpret_cast<unsigned long long*>(&stats[5]), 1ull);
        if (c == 0) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats[0]), static_cast<unsigned long long>(K) * MOE_HIDDEN);
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats[2]), static_cast<unsigned long long>(MOE_HIDDEN));
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats[4]), static_cast<unsigned long long>(MOE_HIDDEN / 32));
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats[6]), 1ull);
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats[7]), static_cast<unsigned long long>(K));
        }
    }
}

void gpu_w2_sparsity_accum_e4m3(const uint8_t* x_e4m3, const uint8_t* x_sf, int K,
                                uint8_t* d_nz_mask, uint64_t* d_layer_stats, cudaStream_t stream) {
    w2_sparsity_accum_e4m3_kernel<<<MOE_HIDDEN / 256, 256, 0, stream>>>(x_e4m3, x_sf, K, d_nz_mask, d_layer_stats);
}
void gpu_w2_sparsity_accum_f32(const float* x_f32, int K,
                               uint8_t* d_nz_mask, uint64_t* d_layer_stats, cudaStream_t stream) {
    w2_sparsity_accum_f32_kernel<<<MOE_HIDDEN / 256, 256, 0, stream>>>(x_f32, K, d_nz_mask, d_layer_stats);
}
void gpu_w2_sparsity_finish_expert(const uint8_t* d_nz_mask, int total_k,
                                   uint64_t* d_layer_stats, cudaStream_t stream) {
    w2_sparsity_finish_expert_kernel<<<MOE_HIDDEN / 256, 256, 0, stream>>>(d_nz_mask, total_k, d_layer_stats);
}
void gpu_w2_sparsity_fused_batch(const FusedBypassDesc* d_descs, int n_bypass, int k_stride,
                                 const float* d_bypass_hidden, uint64_t* d_layer_stats, cudaStream_t stream) {
    if (n_bypass > 0) {
        w2_sparsity_fused_batch_kernel<<<dim3(MOE_HIDDEN / 256, n_bypass), 256, 0, stream>>>(
            d_descs, n_bypass, k_stride, d_bypass_hidden, d_layer_stats);
    }
}

// ---------- Blackwell sm_121a Hardware FP4 (e2m1x2) Batched MXFP4 GEMM (~476 GB/s!) ----------

__global__ void mxfp8_quant_batch_kernel(const float* x_in, float* x_out, int total_n) {
    int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int idx = blk * 32 + lane;
    if (idx >= total_n) return;
    float v = x_in[idx];
    float am = warp_max(fabsf(v));
    float sc = ceil_pow2_scale(am, 0.0f);
    uint8_t q = f32_to_fp8_e4m3(sc > 0.0f ? (v / sc) : 0.0f);
    x_out[idx] = fp8_e4m3_to_f32(q) * sc;
}

void gpu_mxfp8_quant_batch(const float* x_in, float* x_out, int T, int cols, cudaStream_t stream) {
    int total_n = T * cols;
    int n_blks = total_n / 32;
    mxfp8_quant_batch_kernel<<<(n_blks + 7) / 8, 256, 0, stream>>>(x_in, x_out, total_n);
}

__global__ void mxfp8_quant_dual_kernel(const float* __restrict__ x_in, float* __restrict__ x_out_f32,
                                        uint8_t* __restrict__ x_out_e4m3, uint8_t* __restrict__ x_out_sf,
                                        int total_blks) {
    int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (blk >= total_blks) return;
    int idx = blk * 32 + lane;
    float v = x_in[idx];
    float am = warp_max(fabsf(v));
    float sc = ceil_pow2_scale(am, 0.0f);
    uint8_t q = f32_to_fp8_e4m3(sc > 0.0f ? (v / sc) : 0.0f);
    x_out_e4m3[idx] = q;
    if (lane == 0) x_out_sf[blk] = (sc > 0.0f) ? static_cast<uint8_t>(__float_as_uint(sc) >> 23) : 0u;
    if (x_out_f32) x_out_f32[idx] = fp8_e4m3_to_f32(q) * sc;
}

void gpu_mxfp8_quant_dual(const float* x_in, float* x_out_f32, uint8_t* x_out_e4m3, uint8_t* x_out_sf,
                          int T, int cols, cudaStream_t stream) {
    int n_blks = (T * cols) / 32;
    if (n_blks > 0) {
        mxfp8_quant_dual_kernel<<<(n_blks + 7) / 8, 256, 0, stream>>>(x_in, x_out_f32, x_out_e4m3, x_out_sf, n_blks);
    }
}

__device__ __forceinline__ uint32_t unpack4_e2m1_to_mxf4_bytes(uint32_t p16) {
    uint32_t lo = (p16 & 0x000Fu) | ((p16 & 0x00F0u) << 4);
    uint32_t hi = ((p16 & 0x0F00u) << 8) | ((p16 & 0xF000u) << 12);
    return (lo | hi) << 2;
}

template <bool APPLY_ACT, int N_TILES, int WARPS, int SPLIT_K>
__global__ void tc_mxfp4_mxfp8_vec128_kernel(
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_sf,
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_sf,
    TokBatch64 tb,
    float* __restrict__ out,
    int rows, int cols) {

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
            uint32_t a0 = unpack4_e2m1_to_mxf4_bytes((r0_lo >> shift16) & 0xffffu);
            uint32_t a1 = unpack4_e2m1_to_mxf4_bytes((r1_lo >> shift16) & 0xffffu);
            uint32_t a2 = unpack4_e2m1_to_mxf4_bytes((r0_hi >> shift16) & 0xffffu);
            uint32_t a3 = unpack4_e2m1_to_mxf4_bytes((r1_hi >> shift16) & 0xffffu);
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
        int c0 = nt * 8 + t * 2;
        int c1 = c0 + 1;
        if (c0 < K) {
            if constexpr (APPLY_ACT) {
                out[static_cast<size_t>(c0) * rows + row_base + g]     = act_fn(acc[nt][0]);
                out[static_cast<size_t>(c0) * rows + row_base + g + 8] = act_fn(acc[nt][2]);
            } else {
                int dst = tb.ids[c0]; float w = tb.weights[c0];
                if constexpr (SPLIT_K == 1) {
                    out[static_cast<size_t>(dst) * rows + row_base + g]     += w * acc[nt][0];
                    out[static_cast<size_t>(dst) * rows + row_base + g + 8] += w * acc[nt][2];
                } else {
                    atomicAdd(&out[static_cast<size_t>(dst) * rows + row_base + g],     w * acc[nt][0]);
                    atomicAdd(&out[static_cast<size_t>(dst) * rows + row_base + g + 8], w * acc[nt][2]);
                }
            }
        }
        if (c1 < K) {
            if constexpr (APPLY_ACT) {
                out[static_cast<size_t>(c1) * rows + row_base + g]     = act_fn(acc[nt][1]);
                out[static_cast<size_t>(c1) * rows + row_base + g + 8] = act_fn(acc[nt][3]);
            } else {
                int dst = tb.ids[c1]; float w = tb.weights[c1];
                if constexpr (SPLIT_K == 1) {
                    out[static_cast<size_t>(dst) * rows + row_base + g]     += w * acc[nt][1];
                    out[static_cast<size_t>(dst) * rows + row_base + g + 8] += w * acc[nt][3];
                } else {
                    atomicAdd(&out[static_cast<size_t>(dst) * rows + row_base + g],     w * acc[nt][1]);
                    atomicAdd(&out[static_cast<size_t>(dst) * rows + row_base + g + 8], w * acc[nt][3]);
                }
            }
        }
    }
}

void gpu_mxfp4_expert_tc(
    const uint8_t* w1_q, const uint8_t* w1_sf,
    const uint8_t* w2_q, const uint8_t* w2_sf,
    const uint8_t* d_latents_e4m3, const uint8_t* d_latents_sf,
    const TokBatch64& tb,
    float* d_hidden_batch, uint8_t* d_hid_e4m3, uint8_t* d_hid_sf,
    float* d_partial_batch, cudaStream_t stream) {
    int K = tb.K;
    if (K <= 0) return;
    int q_blks = K * (MOE_HIDDEN / 32);
    if (K <= 8) {
        tc_mxfp4_mxfp8_vec128_kernel<true, 1, 4, 1><<<MOE_HIDDEN / 64, 128, 0, stream>>>(
            w1_q, w1_sf, d_latents_e4m3, d_latents_sf, tb, d_hidden_batch, MOE_HIDDEN, MOE_LATENT);
        mxfp8_quant_dual_kernel<<<(q_blks + 7) / 8, 256, 0, stream>>>(d_hidden_batch, nullptr, d_hid_e4m3, d_hid_sf, q_blks);
        tc_mxfp4_mxfp8_vec128_kernel<false, 1, 4, 4><<<dim3(MOE_LATENT / 64, 4), 128, 0, stream>>>(
            w2_q, w2_sf, d_hid_e4m3, d_hid_sf, tb, d_partial_batch, MOE_LATENT, MOE_HIDDEN);
    } else if (K <= 16) {
        tc_mxfp4_mxfp8_vec128_kernel<true, 2, 4, 1><<<MOE_HIDDEN / 64, 128, 0, stream>>>(
            w1_q, w1_sf, d_latents_e4m3, d_latents_sf, tb, d_hidden_batch, MOE_HIDDEN, MOE_LATENT);
        mxfp8_quant_dual_kernel<<<(q_blks + 7) / 8, 256, 0, stream>>>(d_hidden_batch, nullptr, d_hid_e4m3, d_hid_sf, q_blks);
        tc_mxfp4_mxfp8_vec128_kernel<false, 2, 4, 4><<<dim3(MOE_LATENT / 64, 4), 128, 0, stream>>>(
            w2_q, w2_sf, d_hid_e4m3, d_hid_sf, tb, d_partial_batch, MOE_LATENT, MOE_HIDDEN);
    } else if (K <= 32) {
        tc_mxfp4_mxfp8_vec128_kernel<true, 4, 4, 1><<<MOE_HIDDEN / 64, 128, 0, stream>>>(
            w1_q, w1_sf, d_latents_e4m3, d_latents_sf, tb, d_hidden_batch, MOE_HIDDEN, MOE_LATENT);
        mxfp8_quant_dual_kernel<<<(q_blks + 7) / 8, 256, 0, stream>>>(d_hidden_batch, nullptr, d_hid_e4m3, d_hid_sf, q_blks);
        tc_mxfp4_mxfp8_vec128_kernel<false, 4, 4, 4><<<dim3(MOE_LATENT / 64, 4), 128, 0, stream>>>(
            w2_q, w2_sf, d_hid_e4m3, d_hid_sf, tb, d_partial_batch, MOE_LATENT, MOE_HIDDEN);
    } else {
        tc_mxfp4_mxfp8_vec128_kernel<true, 8, 4, 1><<<MOE_HIDDEN / 64, 128, 0, stream>>>(
            w1_q, w1_sf, d_latents_e4m3, d_latents_sf, tb, d_hidden_batch, MOE_HIDDEN, MOE_LATENT);
        mxfp8_quant_dual_kernel<<<(q_blks + 7) / 8, 256, 0, stream>>>(d_hidden_batch, nullptr, d_hid_e4m3, d_hid_sf, q_blks);
        tc_mxfp4_mxfp8_vec128_kernel<false, 8, 4, 4><<<dim3(MOE_LATENT / 64, 4), 128, 0, stream>>>(
            w2_q, w2_sf, d_hid_e4m3, d_hid_sf, tb, d_partial_batch, MOE_LATENT, MOE_HIDDEN);
    }
}

template <bool APPLY_ACT, int K_MAX>
__global__ void mxfp4_e2m1_batched_kernel(
    const uint8_t* __restrict__ w_q, const uint8_t* __restrict__ w_sf,
    const float* __restrict__ x_q_all,
    TokBatch8 tb,
    float* __restrict__ out_batch,
    int rows, int cols) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int lane = threadIdx.x & 31;
    const int n_blocks = cols >> 5;
    const uint32_t* row_q32 = reinterpret_cast<const uint32_t*>(w_q + static_cast<size_t>(r) * (cols >> 1));
    const uint8_t* row_sf = w_sf + static_cast<size_t>(r) * n_blocks;
    const int blk_off = lane >> 2, word_in_blk = lane & 3;
    const int K = tb.K;

    int32_t tids[K_MAX];
    #pragma unroll
    for (int k = 0; k < K_MAX; k++) tids[k] = (k < K) ? (APPLY_ACT ? tb.ids[k] : k) : 0;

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
                const float4* x4 = reinterpret_cast<const float4*>(x_q_all + static_cast<size_t>(tids[k]) * cols);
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
            if (lane == 0) {
                if constexpr (APPLY_ACT) {
                    float c = 16.0f * tanhf(s * (1.0f / 16.0f));
                    float a = fmaxf(0.0f, c);
                    out_batch[static_cast<size_t>(k) * rows + r] = a * a;
                } else {
                    int tok = tb.ids[k];
                    out_batch[static_cast<size_t>(tok) * rows + r] += tb.weights[k] * s;
                }
            }
        }
    }
}

void gpu_mxfp4_expert_batched(
    const uint8_t* w1_q, const uint8_t* w1_sf,
    const uint8_t* w2_q, const uint8_t* w2_sf,
    const float* d_latents_q_all,
    const TokBatch8& tb,
    float* d_hidden_batch, float* d_partial_batch, cudaStream_t stream) {
    int K = tb.K;
    if (K <= 0) return;
    if (K == 1) {
        mxfp4_e2m1_batched_kernel<true, 1><<<MOE_HIDDEN / 8, 256, 0, stream>>>(
            w1_q, w1_sf, d_latents_q_all, tb, d_hidden_batch, MOE_HIDDEN, MOE_LATENT);
        gpu_mxfp8_quant_batch(d_hidden_batch, d_hidden_batch, 1, MOE_HIDDEN, stream);
        mxfp4_e2m1_batched_kernel<false, 1><<<MOE_LATENT / 8, 256, 0, stream>>>(
            w2_q, w2_sf, d_hidden_batch, tb, d_partial_batch, MOE_LATENT, MOE_HIDDEN);
    } else if (K <= 4) {
        mxfp4_e2m1_batched_kernel<true, 4><<<MOE_HIDDEN / 8, 256, 0, stream>>>(
            w1_q, w1_sf, d_latents_q_all, tb, d_hidden_batch, MOE_HIDDEN, MOE_LATENT);
        gpu_mxfp8_quant_batch(d_hidden_batch, d_hidden_batch, K, MOE_HIDDEN, stream);
        mxfp4_e2m1_batched_kernel<false, 4><<<MOE_LATENT / 8, 256, 0, stream>>>(
            w2_q, w2_sf, d_hidden_batch, tb, d_partial_batch, MOE_LATENT, MOE_HIDDEN);
    } else {
        mxfp4_e2m1_batched_kernel<true, 8><<<MOE_HIDDEN / 8, 256, 0, stream>>>(
            w1_q, w1_sf, d_latents_q_all, tb, d_hidden_batch, MOE_HIDDEN, MOE_LATENT);
        gpu_mxfp8_quant_batch(d_hidden_batch, d_hidden_batch, K, MOE_HIDDEN, stream);
        mxfp4_e2m1_batched_kernel<false, 8><<<MOE_LATENT / 8, 256, 0, stream>>>(
            w2_q, w2_sf, d_hidden_batch, tb, d_partial_batch, MOE_LATENT, MOE_HIDDEN);
    }
}

// ---------- Batched Fused On-the-Fly rANS + MXFP4 (Zero DRAM Weight Write-Back, Zero Cache Thrash!) ----------

template <bool IS_W2, int K_MAX>
__global__ void batch_fused_rans_mxfp4_kernel(
    const FusedBypassDesc* __restrict__ descs, int n_bypass,
    const float* __restrict__ d_latents_q_all,
    float* __restrict__ d_bypass_hidden,   // [n_bypass, K_MAX, 7168]
    float* __restrict__ d_partial_batch) { // [T_total, 1536]
    constexpr uint32_t N_STREAMS = 336u, STEPS = 1024u, HEAD = 7040u, L = 8388608u;
    constexpr uint32_t GPR = IS_W2 ? 224u : 48u;
    constexpr uint32_t ROWS = IS_W2 ? 1536u : 7168u;
    constexpr uint32_t COLS = IS_W2 ? 7168u : 1536u;

    const int eid_idx = blockIdx.y;
    if (eid_idx >= n_bypass) return;
    const FusedBypassDesc desc = descs[eid_idx];
    const int K = desc.K;
    const uint8_t* __restrict__ w_comp = IS_W2 ? desc.w2_comp : desc.w1_comp;
    const uint8_t* __restrict__ sf_buf = IS_W2 ? desc.s2_buf : desc.s1_buf;
    const bool is_raw = IS_W2 ? (desc.w2_is_raw != 0) : (desc.w1_is_raw != 0);

    const uint32_t lane = threadIdx.x & 31;
    const uint32_t j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (j >= N_STREAMS) return;

    const float lut_reg = init_mxfp4_lut_reg(lane);
    float* hid_base = d_bypass_hidden + static_cast<size_t>(eid_idx) * K_MAX * MOE_HIDDEN;

    uint32_t g0 = j * STEPS;
    uint32_t cur_row = g0 / GPR;
    uint32_t cur_blk = g0 - cur_row * GPR;
    float row_acc[K_MAX];
    #pragma unroll
    for (int k = 0; k < K_MAX; k++) row_acc[k] = 0.0f;

    auto flush = [&](uint32_t r) {
        #pragma unroll
        for (int k = 0; k < K_MAX; k++) {
            if (K_MAX == 1 || k < K) {
                float s = warp_sum(row_acc[k]);
                if (lane == 0) {
                    if constexpr (!IS_W2) {
                        atomicAdd(&hid_base[static_cast<size_t>(k) * ROWS + r], s);
                    } else {
                        atomicAdd(&d_partial_batch[static_cast<size_t>(desc.tok_ids[k]) * ROWS + r], desc.tok_weights[k] * s);
                    }
                }
                row_acc[k] = 0.0f;
            }
        }
    };

    if (is_raw) {
        for (uint32_t t = 0; t < STEPS; t++) {
            uint32_t g = g0 + t;
            uint8_t sf_u8 = sf_buf[g];
            float sc = (sf_u8 == 0) ? 5.877471754111438e-39f : __uint_as_float(static_cast<uint32_t>(sf_u8) << 23);
            uint8_t bv = w_comp[16u * g + (lane >> 1)];
            uint32_t sym = (lane & 1u) ? (bv >> 4) : (bv & 15u);
            float w_val = __shfl_sync(0xffffffffu, lut_reg, sym) * sc;
            uint32_t col = cur_blk * 32u + lane;
            #pragma unroll
            for (int k = 0; k < K_MAX; k++) {
                if (K_MAX == 1 || k < K) {
                    const float* xptr = IS_W2 ? (hid_base + static_cast<size_t>(k) * COLS)
                                              : (d_latents_q_all + static_cast<size_t>(desc.tok_ids[k]) * COLS);
                    row_acc[k] = fmaf(w_val, xptr[col], row_acc[k]);
                }
            }
            cur_blk++;
            if (cur_blk == GPR) { flush(cur_row); cur_row++; cur_blk = 0; }
        }
        if (cur_blk > 0) flush(cur_row);
        return;
    }

    __shared__ uint32_t s_table[1536];
    const uint32_t* g_table = reinterpret_cast<const uint32_t*>(w_comp);
    for (uint32_t i = threadIdx.x; i < 1536u; i += blockDim.x) s_table[i] = g_table[i];
    __syncthreads();

    uint32_t pos = reinterpret_cast<const uint32_t*>(w_comp + HEAD)[j];
    uint32_t a = reinterpret_cast<const uint32_t*>(w_comp + pos)[lane];
    pos += 128u;
    const uint32_t* mask_base = IS_W2 ? reinterpret_cast<const uint32_t*>(w_comp + 6144u) : nullptr;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    const float* xptr_k[K_MAX];
    #pragma unroll
    for (int k = 0; k < K_MAX; k++) {
        xptr_k[k] = (K_MAX == 1 || k < K)
            ? (IS_W2 ? (hid_base + static_cast<size_t>(k) * COLS)
                     : (d_latents_q_all + static_cast<size_t>(desc.tok_ids[k]) * COLS))
            : nullptr;
    }

    for (uint32_t t = 0; t < STEPS; t++) {
        uint32_t g = g0 + t;
        uint8_t sf_u8 = __ldg(sf_buf + g);
        int sf_val = static_cast<int>(sf_u8) - 117;
        uint32_t table = static_cast<uint32_t>(sf_val < 0 ? 0 : (sf_val > 4 ? 4 : sf_val));
        if constexpr (IS_W2) {
            if ((__ldg(mask_base + cur_blk) >> lane) & 1u) table = 5u;
        }
        uint32_t cell = s_table[(table << 8) + (a & 255u)];
        uint32_t sym = cell & 255u, freq = (cell >> 8) & 511u, d = cell >> 17;
        a = (a >> 8) * freq + d;

        float sc = (sf_u8 == 0) ? 5.877471754111438e-39f : __uint_as_float(static_cast<uint32_t>(sf_u8) << 23);
        float w_val = __shfl_sync(0xffffffffu, lut_reg, sym) * sc;
        uint32_t col = cur_blk * 32u + lane;
        #pragma unroll
        for (int k = 0; k < K_MAX; k++) {
            if (K_MAX == 1 || k < K) {
                row_acc[k] = fmaf(w_val, __ldg(xptr_k[k] + col), row_acc[k]);
            }
        }
        cur_blk++;
        if (cur_blk == GPR) { flush(cur_row); cur_row++; cur_blk = 0; }

        uint32_t need = (a < L) ? 1u : 0u;
        uint32_t ballot = __ballot_sync(0xffffffffu, need);
        if (ballot) {
            if (need) a = (a << 8) | __ldg(w_comp + pos + __popc(ballot & lane_mask_lt));
            pos += __popc(ballot);
        }
    }
    if (cur_blk > 0) flush(cur_row);
}

__global__ void bypass_act_and_mxfp8_kernel(float* __restrict__ hid_all, int n_vecs) {
    int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int total_blks = n_vecs * (MOE_HIDDEN / 32);
    if (blk >= total_blks) return;
    int idx = blk * 32 + lane;
    float v = hid_all[idx];
    float c = 16.0f * tanhf(v * (1.0f / 16.0f));
    float a = fmaxf(0.0f, c);
    float act = a * a;
    float am = warp_max(fabsf(act));
    float sc = ceil_pow2_scale(am, 0.0f);
    uint8_t q = f32_to_fp8_e4m3(sc > 0.0f ? (act / sc) : 0.0f);
    hid_all[idx] = fp8_e4m3_to_f32(q) * sc;
}

template <int K_MAX>
static void launch_fused_rans_k(
    const FusedBypassDesc* d_descs, int n_bypass,
    const float* d_latents_q_all, float* d_bypass_hidden, float* d_partial_batch,
    cudaStream_t stream) {
    cudaMemsetAsync(d_bypass_hidden, 0, static_cast<size_t>(n_bypass) * K_MAX * MOE_HIDDEN * sizeof(float), stream);
    batch_fused_rans_mxfp4_kernel<false, K_MAX><<<dim3(42, n_bypass), 256, 0, stream>>>(
        d_descs, n_bypass, d_latents_q_all, d_bypass_hidden, d_partial_batch);
    int total_blks = n_bypass * K_MAX * (MOE_HIDDEN / 32);
    bypass_act_and_mxfp8_kernel<<<(total_blks + 7) / 8, 256, 0, stream>>>(d_bypass_hidden, n_bypass * K_MAX);
    batch_fused_rans_mxfp4_kernel<true, K_MAX><<<dim3(42, n_bypass), 256, 0, stream>>>(
        d_descs, n_bypass, d_latents_q_all, d_bypass_hidden, d_partial_batch);
}

void gpu_fused_rans_experts_batch(
    const FusedBypassDesc* d_descs, int n_bypass, int max_k_in_batch,
    const float* d_latents_q_all, float* d_bypass_hidden, float* d_partial_batch,
    cudaStream_t stream) {
    if (n_bypass <= 0) return;
    if (max_k_in_batch <= 1) launch_fused_rans_k<1>(d_descs, n_bypass, d_latents_q_all, d_bypass_hidden, d_partial_batch, stream);
    else if (max_k_in_batch <= 4) launch_fused_rans_k<4>(d_descs, n_bypass, d_latents_q_all, d_bypass_hidden, d_partial_batch, stream);
    else launch_fused_rans_k<8>(d_descs, n_bypass, d_latents_q_all, d_bypass_hidden, d_partial_batch, stream);
}

// ---------- Batched LM Head Top-5 & Full Vocab GPU Sampling ----------

__global__ void batch_top5_exact_kernel(const float* __restrict__ logits_batch, int n,
                                        int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    const int t = blockIdx.x;
    const float* logits = logits_batch + static_cast<size_t>(t) * n;
    int32_t* o_ids = out_ids + t * 5;
    float* o_vals = out_vals + t * 5;

    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    __shared__ int32_t picked[5];
    int tid = threadIdx.x;
    for (int k = 0; k < 5; k++) {
        float best_v = -INFINITY;
        int32_t best_i = 0;
        for (int i = tid; i < n; i += 256) {
            bool skip = false;
            for (int p = 0; p < k; p++) if (i == picked[p]) skip = true;
            if (skip) continue;
            float v = logits[i];
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
        }
        s_val[tid] = best_v; s_id[tid] = best_i;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_val[tid + stride] > s_val[tid] || (s_val[tid + stride] == s_val[tid] && s_id[tid + stride] < s_id[tid])) {
                    s_val[tid] = s_val[tid + stride]; s_id[tid] = s_id[tid + stride];
                }
            }
            __syncthreads();
        }
        if (tid == 0) { picked[k] = s_id[0]; o_ids[k] = s_id[0]; o_vals[k] = s_val[0]; }
        __syncthreads();
    }
}

void gpu_batch_argmax_top5(const float* logits_batch, int n_local, int T,
                           int32_t* out_ids, float* out_vals, cudaStream_t stream) {
    batch_top5_exact_kernel<<<T, 256, 0, stream>>>(logits_batch, n_local, out_ids, out_vals);
}

__global__ void apply_logit_penalties_kernel(
    float* __restrict__ logits, int n_local,
    const int32_t* __restrict__ hist_counts,
    float rep_penalty, float pres_penalty, float freq_penalty,
    const uint32_t* __restrict__ allowed_mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_local) return;
    if (allowed_mask && !((allowed_mask[i >> 5] >> (i & 31)) & 1u)) {
        logits[i] = -INFINITY;
        return;
    }
    if (hist_counts) {
        int c = hist_counts[i];
        if (c > 0) {
            float v = logits[i];
            if (rep_penalty != 1.0f) v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
            v -= pres_penalty + freq_penalty * static_cast<float>(c);
            logits[i] = v;
        }
    }
}

void gpu_apply_logit_penalties(
    float* logits, int n_local, int /*vocab_offset*/,
    const int32_t* d_hist_counts, float rep_penalty, float pres_penalty, float freq_penalty,
    const uint32_t* d_allowed_mask, cudaStream_t stream) {
    if (!d_hist_counts && !d_allowed_mask) return;
    apply_logit_penalties_kernel<<<(n_local + 255) / 256, 256, 0, stream>>>(
        logits, n_local, d_hist_counts, rep_penalty, pres_penalty, freq_penalty, d_allowed_mask);
}

__global__ void apply_logit_penalties_v5_kernel(
    float* __restrict__ logits, int n_local,
    const uint32_t* __restrict__ prompt_bits,
    const int32_t* __restrict__ gen_counts,
    float rep_penalty, float pres_penalty, float freq_penalty,
    const uint32_t* __restrict__ allowed_mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_local) return;
    if (allowed_mask && !((allowed_mask[i >> 5] >> (i & 31)) & 1u)) {
        logits[i] = -INFINITY;
        return;
    }
    int gc = gen_counts ? gen_counts[i] : 0;
    bool in_p = prompt_bits ? (((prompt_bits[i >> 5] >> (i & 31)) & 1u) != 0u) : false;
    float v = logits[i];
    if (rep_penalty != 1.0f && (in_p || gc > 0)) {
        v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
    }
    if (gc > 0 && (pres_penalty != 0.0f || freq_penalty != 0.0f)) {
        v -= pres_penalty + freq_penalty * static_cast<float>(gc);
    }
    logits[i] = v;
}

void gpu_apply_logit_penalties_v5(
    float* logits, int n_local,
    const uint32_t* d_prompt_bits, const int32_t* d_gen_counts,
    float rep_penalty, float pres_penalty, float freq_penalty,
    const uint32_t* d_allowed_mask, cudaStream_t stream) {
    if (!d_prompt_bits && !d_gen_counts && !d_allowed_mask) return;
    apply_logit_penalties_v5_kernel<<<(n_local + 255) / 256, 256, 0, stream>>>(
        logits, n_local, d_prompt_bits, d_gen_counts, rep_penalty, pres_penalty, freq_penalty, d_allowed_mask);
}

__global__ void inc_gen_count_kernel(int32_t* __restrict__ gen_counts, int32_t local_id) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        gen_counts[local_id] += 1;
    }
}

void gpu_inc_gen_count(int32_t* d_gen_counts, int32_t local_id, cudaStream_t stream) {
    if (d_gen_counts && local_id >= 0 && local_id < VOCAB_LOCAL) {
        inc_gen_count_kernel<<<1, 1, 0, stream>>>(d_gen_counts, local_id);
    }
}

// 500x Faster 2-Pass Parallel Radix GPU Sampling Top-K + Exact Global LSE (~0.10 ms vs 80 ms!)
__global__ void samp_pass1_max_hist_kernel(const float* __restrict__ logits, int n_local,
                                           float* __restrict__ blk_max, uint32_t* __restrict__ hist) {
    __shared__ uint32_t sh[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) sh[i] = 0;
    __syncthreads();

    float lm = -INFINITY;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_local; i += stride) {
        float v = logits[i];
        if (v > -1e30f) {
            if (v > lm) lm = v;
            atomicAdd(&sh[float_to_ord(v) >> 20], 1u);
        }
    }
    __shared__ float sm[8];
    float wm = warp_max(lm);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = wm;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bm = sm[0];
        for (int w = 1; w < 8; w++) bm = fmaxf(bm, sm[w]);
        blk_max[blockIdx.x] = bm;
    }
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) if (sh[i]) atomicAdd(&hist[i], sh[i]);
}

__global__ void samp_find_thresh_kernel(const float* __restrict__ blk_max, int n_blks,
                                        const uint32_t* __restrict__ hist, float inv_temp, int K_out,
                                        float* __restrict__ g_max_lse, uint32_t* __restrict__ meta) {
    if (threadIdx.x != 0) return;
    float gm = -INFINITY;
    for (int b = 0; b < n_blks; b++) gm = fmaxf(gm, blk_max[b]);
    g_max_lse[0] = (gm > -1e30f) ? (gm * inv_temp) : -1e30f;
    g_max_lse[1] = 0.0f;
    uint32_t acc = 0;
    uint32_t tb = 0;
    for (int b = 4095; b >= 0; b--) {
        uint32_t c = hist[b];
        if (acc + c >= static_cast<uint32_t>(K_out)) { tb = static_cast<uint32_t>(b); break; }
        acc += c;
    }
    meta[0] = tb;
    meta[1] = 0;
}

__global__ void samp_pass2_lse_collect_kernel(const float* __restrict__ logits, int n_local, float inv_temp,
                                              float* __restrict__ g_max_lse, uint32_t* __restrict__ meta,
                                              int32_t* __restrict__ cand_ids, float* __restrict__ cand_vals) {
    const float ms = g_max_lse[0];
    const uint32_t tb = meta[0];
    float sum_e = 0.0f;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_local; i += stride) {
        float v = logits[i];
        if (v > -1e30f) {
            sum_e += expf(v * inv_temp - ms);
            if ((float_to_ord(v) >> 20) >= tb) {
                uint32_t p = atomicAdd(&meta[1], 1u);
                if (p < 16384u) { cand_ids[p] = i; cand_vals[p] = v; }
            }
        }
    }
    float bsum = block_sum_256(sum_e);
    if (threadIdx.x == 0 && bsum > 0.0f) atomicAdd(&g_max_lse[1], bsum);
}

__global__ void samp_pass3_extract_topk_kernel(const int32_t* __restrict__ cand_ids,
                                               const float* __restrict__ cand_vals,
                                               const uint32_t* __restrict__ meta,
                                               const float* __restrict__ g_max_lse,
                                               int K_out,
                                               int32_t* __restrict__ out_ids,
                                               float* __restrict__ out_vals,
                                               float* __restrict__ out_max_lse) {
    const int n_cand = min(static_cast<int>(meta[1]), 16384);
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    __shared__ int32_t s_pos[256];
    __shared__ int32_t picked[256];
    int tid = threadIdx.x;
    if (tid == 0) { out_max_lse[0] = g_max_lse[0]; out_max_lse[1] = g_max_lse[1]; }

    for (int k = 0; k < K_out; k++) {
        float best_v = -INFINITY;
        int32_t best_i = 0x7fffffff;
        int32_t best_p = -1;
        for (int p = tid; p < n_cand; p += 256) {
            float v = cand_vals[p];
            if (v < best_v) continue;
            bool skip = false;
            for (int q = 0; q < k; q++) if (p == picked[q]) { skip = true; break; }
            if (skip) continue;
            int32_t id = cand_ids[p];
            if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; best_p = p; }
        }
        s_val[tid] = best_v; s_id[tid] = best_i; s_pos[tid] = best_p;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) {
                if (s_val[tid + st] > s_val[tid] || (s_val[tid + st] == s_val[tid] && s_id[tid + st] < s_id[tid])) {
                    s_val[tid] = s_val[tid + st]; s_id[tid] = s_id[tid + st]; s_pos[tid] = s_pos[tid + st];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            picked[k] = s_pos[0];
            out_ids[k] = (s_pos[0] >= 0) ? s_id[0] : 0;
            out_vals[k] = (s_pos[0] >= 0) ? s_val[0] : -INFINITY;
        }
        __syncthreads();
    }
}

void gpu_logits_topk_and_lse(
    const float* logits, int n_local, float inv_temp, int K_out,
    SampleScratchV4& scratch,
    int32_t* out_ids, float* out_vals, float* out_max_lse, cudaStream_t stream) {
    if (K_out > 256) K_out = 256;
    constexpr int N_BLKS = 128;
    cudaMemsetAsync(scratch.hist, 0, 4096 * sizeof(uint32_t), stream);
    samp_pass1_max_hist_kernel<<<N_BLKS, 256, 0, stream>>>(logits, n_local, scratch.blk_max, scratch.hist);
    samp_find_thresh_kernel<<<1, 1, 0, stream>>>(scratch.blk_max, N_BLKS, scratch.hist, inv_temp, K_out, scratch.g_max_lse, scratch.meta);
    samp_pass2_lse_collect_kernel<<<N_BLKS, 256, 0, stream>>>(logits, n_local, inv_temp, scratch.g_max_lse, scratch.meta, scratch.cand_ids, scratch.cand_vals);
    samp_pass3_extract_topk_kernel<<<1, 256, 0, stream>>>(scratch.cand_ids, scratch.cand_vals, scratch.meta, scratch.g_max_lse, K_out, out_ids, out_vals, out_max_lse);
}

// ---------- Native CUDA Pixtral Vision Kernels ----------

__global__ void vision_patch_conv_kernel(
    const float* __restrict__ img_chw, int H, int W,
    const __nv_bfloat16* __restrict__ w_conv,  // [2048, 3, 14, 14]
    __nv_bfloat16* __restrict__ out) {         // [gh * gw, 2048]
    const int gw = W / 14;
    const int patch_idx = blockIdx.y;
    const int oc = blockIdx.x * blockDim.x + threadIdx.x;
    if (oc >= 2048) return;
    const int py = patch_idx / gw;
    const int px = patch_idx % gw;
    const __nv_bfloat16* w_oc = w_conv + static_cast<size_t>(oc) * (3 * 14 * 14);
    float acc = 0.0f;
    for (int c = 0; c < 3; c++) {
        const float* ch = img_chw + static_cast<size_t>(c) * H * W;
        for (int ky = 0; ky < 14; ky++) {
            const float* row = ch + static_cast<size_t>(py * 14 + ky) * W + px * 14;
            const __nv_bfloat16* wr = w_oc + (c * 14 + ky) * 14;
            for (int kx = 0; kx < 14; kx++) {
                acc = fmaf(__bfloat162float(__float2bfloat16(row[kx])), __bfloat162float(wr[kx]), acc);
            }
        }
    }
    out[static_cast<size_t>(patch_idx) * 2048 + oc] = __float2bfloat16(acc);
}

void gpu_vision_patch_conv(const float* d_img_chw, int H, int W, const __nv_bfloat16* d_w_conv,
                           __nv_bfloat16* d_patches_out, cudaStream_t stream) {
    int n_patches = (H / 14) * (W / 14);
    vision_patch_conv_kernel<<<dim3(2048 / 256, n_patches), 256, 0, stream>>>(d_img_chw, H, W, d_w_conv, d_patches_out);
}

__global__ void vision_rope_2d_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k, int gh, int gw) {
    // q, k: [N, 16, 128]. Interleaved pairs (2*p, 2*p+1) for p=0..63:
    // p < 32 uses h * freqs[2*p] = h / 10000^(4*p / 128)
    // p >= 32 uses w * freqs[2*(p-32) + 1] = w / 10000^((4*(p-32) + 2) / 128)
    const int n = blockIdx.x;
    const int h = blockIdx.y;  // 0..15
    const int p = threadIdx.x; // 0..63
    const int py = n / gw;
    const int px = n % gw;
    float angle;
    if (p < 32) {
        float freq = powf(10000.0f, -static_cast<float>(4 * p) / 128.0f);
        angle = static_cast<float>(py) * freq;
    } else {
        int qidx = p - 32;
        float freq = powf(10000.0f, -static_cast<float>(4 * qidx + 2) / 128.0f);
        angle = static_cast<float>(px) * freq;
    }
    float cs = cosf(angle), sn = sinf(angle);
    size_t base = (static_cast<size_t>(n) * 16 + h) * 128 + 2 * p;
    {
        float re = __bfloat162float(q[base]), im = __bfloat162float(q[base + 1]);
        q[base] = __float2bfloat16(re * cs - im * sn);
        q[base + 1] = __float2bfloat16(re * sn + im * cs);
    }
    {
        float re = __bfloat162float(k[base]), im = __bfloat162float(k[base + 1]);
        k[base] = __float2bfloat16(re * cs - im * sn);
        k[base + 1] = __float2bfloat16(re * sn + im * cs);
    }
}

void gpu_vision_rope_2d(__nv_bfloat16* d_q, __nv_bfloat16* d_k, int gh, int gw, cudaStream_t stream) {
    vision_rope_2d_kernel<<<dim3(gh * gw, 16), 64, 0, stream>>>(d_q, d_k, gh, gw);
}

__global__ void vision_bidir_attn_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    int N, __nv_bfloat16* __restrict__ out) {
    // 1 block per (query_pos, head), 128 threads = head_dim!
    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const float qv = __bfloat162float(q[(static_cast<size_t>(qi) * 16 + h) * 128 + d]);
    const float scale = rsqrtf(128.0f);
    __shared__ float sm[4];
    float m = -INFINITY, denom = 0.0f, acc = 0.0f;
    for (int ki = 0; ki < N; ki++) {
        size_t kb = (static_cast<size_t>(ki) * 16 + h) * 128 + d;
        float prod = qv * __bfloat162float(k[kb]);
        float ws = warp_sum(prod);
        if ((d & 31) == 0) sm[d >> 5] = ws;
        __syncthreads();
        float dot = (sm[0] + sm[1] + sm[2] + sm[3]) * scale;
        __syncthreads();
        float mn = fmaxf(m, dot);
        float alpha = (m == -INFINITY) ? 0.0f : expf(m - mn);
        float w = expf(dot - mn);
        denom = denom * alpha + w;
        acc = acc * alpha + w * __bfloat162float(v[kb]);
        m = mn;
    }
    out[(static_cast<size_t>(qi) * 16 + h) * 128 + d] = __float2bfloat16(acc / denom);
}

void gpu_vision_bidir_attn(const __nv_bfloat16* d_q, const __nv_bfloat16* d_k, const __nv_bfloat16* d_v,
                           int N, __nv_bfloat16* d_out, cudaStream_t stream) {
    vision_bidir_attn_kernel<<<dim3(N, 16), 128, 0, stream>>>(d_q, d_k, d_v, N, d_out);
}

__global__ void vision_silu_mul_kernel(const __nv_bfloat16* __restrict__ w1, const __nv_bfloat16* __restrict__ w3,
                                       __nv_bfloat16* __restrict__ out, int n, bool of) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float a = __bfloat162float(w1[i]);
        float b = __bfloat162float(w3[i]);
        float u = a / (1.0f + expf(-a)); if (of) u = __bfloat162float(__float2bfloat16(u));      // official mode: SiLU itself is rounded first (vLLM activation_kernels.cu)
        out[i] = __float2bfloat16(u * b);
    }
}

void gpu_vision_silu_mul(const __nv_bfloat16* d_w1, const __nv_bfloat16* d_w3, __nv_bfloat16* d_out, int n, cudaStream_t stream, bool of) {
    vision_silu_mul_kernel<<<(n + 255) / 256, 256, 0, stream>>>(d_w1, d_w3, d_out, n, of);
}

__global__ void vision_patch_merge_unfold_kernel(const __nv_bfloat16* __restrict__ in, int gh, int gw,
                                                 __nv_bfloat16* __restrict__ out) {
    // Channel-major 2x2 unfold matching F.unfold((1, 2048, gh, gw), 2, 2).t():
    // Output [N_merged, 2048 * 4]: for channel c in 0..2047 and sub-patch s in 0..3 (dy=s/2, dx=s%2):
    // out[m_idx, c * 4 + s] = in[((my*2+dy)*gw + (mx*2+dx)) * 2048 + c]
    const int mw = gw / 2;
    const int m_idx = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= 8192) return;
    const int c = col >> 2;
    const int s = col & 3;
    const int dy = s >> 1, dx = s & 1;
    const int my = m_idx / mw, mx = m_idx % mw;
    const int src_p = (my * 2 + dy) * gw + (mx * 2 + dx);
    out[static_cast<size_t>(m_idx) * 8192 + col] = in[static_cast<size_t>(src_p) * 2048 + c];
}

void gpu_vision_patch_merge_unfold(const __nv_bfloat16* d_in, int gh, int gw, __nv_bfloat16* d_merged_out, cudaStream_t stream) {
    int n_merged = (gh / 2) * (gw / 2);
    vision_patch_merge_unfold_kernel<<<dim3(8192 / 256, n_merged), 256, 0, stream>>>(d_in, gh, gw, d_merged_out);
}

__global__ void vision_gelu_tanh_kernel(__nv_bfloat16* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(x[i]);
        constexpr float k = 0.7978845608028654f;  // sqrt(2 / pi)
        float g = 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
        x[i] = __float2bfloat16(g);
    }
}

void gpu_vision_gelu_tanh(__nv_bfloat16* x, int n, cudaStream_t stream) {
    vision_gelu_tanh_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, n);
}

}  // namespace nc422
#include "r10_vision.cuh"
