// Microbenchmark: Custom 128-bit vectorized Blackwell BF16 GEMV (T=1..4) vs cuBLAS GemmEx!
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// 128-bit (8x BF16 per load) BF16 GEMV for T = 1..4!
// Each block has 8 warps (256 threads), computing 8 output rows!
// X [T, K] is loaded into shared memory ONCE per block (for K <= 11264, T <= 4: <= 90 KB; wait: for K > 5632 and T=4 use direct L2 cache reads!)
// Actually: 8 warps share the EXACT SAME X[t, k] -> L1/L2 cache hit is 100%, ZERO shared memory limit for ANY K (even 11264)!
template <typename OutT, int T_MAX>
__global__ void bf16_gemv_128b_kernel(
    const __nv_bfloat16* __restrict__ W,  // [M, K] row-major
    const __nv_bfloat16* __restrict__ X,  // [T, K] row-major
    OutT* __restrict__ Y,                 // [T, M] row-major (same layout as cuBLAS col-major M x T!)
    int M, int K, int T) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= M) return;
    const int lane = threadIdx.x & 31;
    const int k8 = K >> 3;  // K must be multiple of 8 (all our K: 1280, 1536, 3584, 4096, 5632, 7168, 8192, 11264 are multiples of 256!)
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

int main() {
    cublasHandle_t h; cublasCreate(&h);
    struct Shape { const char* name; int M, K; };
    Shape shapes[] = {
        {"LM_HEAD", 131072, 5632},
        {"FFN_W1 ", 11264, 5632},
        {"GDP_WK ", 7680, 5632},
        {"DSA_WQ ", 4096, 5632},
        {"SH_W1  ", 3584, 5632},
        {"WO_5632", 5632, 4096},
    };
    for (auto sh : shapes) {
        size_t w_n = (size_t)sh.M * sh.K;
        __nv_bfloat16 *dW, *dX; float *dY_ref, *dY_new;
        cudaMalloc(&dW, w_n * 2);
        cudaMalloc(&dX, 4 * sh.K * 2);
        cudaMalloc(&dY_ref, 4 * sh.M * 4);
        cudaMalloc(&dY_new, 4 * sh.M * 4);
        std::vector<__nv_bfloat16> hW(w_n), hX(4 * sh.K);
        for (size_t i = 0; i < w_n; i++) hW[i] = __float2bfloat16(((int)(i % 17) - 8) * 0.05f);
        for (size_t i = 0; i < hX.size(); i++) hX[i] = __float2bfloat16(((int)(i % 13) - 6) * 0.1f);
        cudaMemcpy(dW, hW.data(), w_n * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);

        for (int T : {1, 4}) {
            float alpha = 1.0f, beta = 0.0f;
            auto run_cublas = [&]() {
                cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, sh.M, T, sh.K, &alpha,
                             dW, CUDA_R_16BF, sh.K, dX, CUDA_R_16BF, sh.K,
                             &beta, dY_ref, CUDA_R_32F, sh.M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            };
            auto run_custom = [&]() {
                if (T == 1) bf16_gemv_128b_kernel<float, 1><<<(sh.M + 7) / 8, 256>>>(dW, dX, dY_new, sh.M, sh.K, 1);
                else bf16_gemv_128b_kernel<float, 4><<<(sh.M + 7) / 8, 256>>>(dW, dX, dY_new, sh.M, sh.K, 4);
            };
            run_cublas(); run_custom(); cudaDeviceSynchronize();

            std::vector<float> yr(T * sh.M), yn(T * sh.M);
            cudaMemcpy(yr.data(), dY_ref, T * sh.M * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(yn.data(), dY_new, T * sh.M * 4, cudaMemcpyDeviceToHost);
            double num = 0, den = 0;
            for (size_t i = 0; i < yr.size(); i++) {
                double d = yr[i] - yn[i]; num += d * d; den += (double)yr[i] * yr[i];
            }
            double rel = std::sqrt(num / (den + 1e-12));

            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            int iters = (sh.M > 20000) ? 10 : 50;
            cudaEventRecord(a);
            for (int it = 0; it < iters; it++) run_cublas();
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms_cb = 0; cudaEventElapsedTime(&ms_cb, a, b); ms_cb /= iters;

            cudaEventRecord(a);
            for (int it = 0; it < iters; it++) run_custom();
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms_cu = 0; cudaEventElapsedTime(&ms_cu, a, b); ms_cu /= iters;

            double gb = (double)w_n * 2.0 / 1e9;
            printf("%s T=%d | cuBLAS=%6.3f ms (%5.1f GB/s) | Custom128b=%6.3f ms (%5.1f GB/s) | speedup=%.2fx | rel=%.2e\n",
                   sh.name, T, ms_cb, gb / (ms_cb / 1e3), ms_cu, gb / (ms_cu / 1e3), ms_cb / ms_cu, rel);
            cudaEventDestroy(a); cudaEventDestroy(b);
        }
        cudaFree(dW); cudaFree(dX); cudaFree(dY_ref); cudaFree(dY_new);
    }
    cublasDestroy(h);
    return 0;
}
