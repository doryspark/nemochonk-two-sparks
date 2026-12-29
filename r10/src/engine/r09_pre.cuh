#pragma once
// R09: reads the first columns of matrices that are needed next into the L2 cache while the GPU has nothing else to read. Changes no value; a matrix that is already on its way is simply read faster.
#include "canon.hpp"
namespace nc422 {
using namespace canon;
struct PreMat { const uint32_t *q, *x, *xo, *h; int32_t rows, stride_w, words, nh; };      // tile rows; words of each row's fixed part to read
static constexpr int PRE_MAX = 6;
struct PreJobs { PreMat m[PRE_MAX]; int32_t start[PRE_MAX + 1]; int32_t n; float share; };
__device__ __forceinline__ void pre_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
#ifndef PRE_STEP
#define PRE_STEP 32      // words between two requests
#endif
// a warp per tile row, all matrices one after the other. MODE 0: prefetch instruction, 1: real loads
template <int MODE>
__global__ void pre_kernel(const PreJobs js) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (r >= js.start[js.n]) return;
    int j = 0; while (r >= js.start[j + 1]) j++;
    const PreMat& m = js.m[j]; const int tr = r - js.start[j]; const uint32_t* q = m.q + static_cast<size_t>(tr) * m.stride_w; uint32_t s = 0;
    auto get = [&](const uint32_t* p, int n) {
        p = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(p) & ~uintptr_t(15));
        if (MODE == 0) for (int w = lane * PRE_STEP; w < n; w += 32 * PRE_STEP) pre_l2(p + w);
        else for (int w = lane * 4; w < n; w += 128) { const uint4 v = __ldg(reinterpret_cast<const uint4*>(p + w)); s += v.x ^ v.y ^ v.z ^ v.w; }
    };
    get(q, m.words);
    if (m.x) { const uint32_t a = __ldg(m.xo + tr), b = tr + 1 < m.rows ? __ldg(m.xo + tr + 1) : a; get(m.x + a, static_cast<int>((b - a) * js.share)); get(m.h + static_cast<size_t>(tr) * m.nh, m.nh); }
    if (MODE && s == 0x12345678u) asm volatile("trap;");
}
// bytes: how much to read in total
static void gpu_pre(const C12Mat* const* ms, int n, size_t bytes, cudaStream_t st, int mode = 0) {
    PreJobs js; js.n = 0; js.start[0] = 0; double all = 0; for (int i = 0; i < n; i++) all += double((ms[i]->M + 15) / 16) * ms[i]->stride_w * 4;
    js.share = static_cast<float>(std::min(1.0, bytes / all));
    for (int i = 0; i < n && js.n < PRE_MAX; i++) { const C12Mat& m = *ms[i]; const int R = (m.M + 15) / 16; js.m[js.n] = PreMat{m.q, m.h ? m.x : nullptr, m.xo, m.h, R, m.stride_w, static_cast<int>(m.stride_w * js.share), (m.K >> 6) + 1}; js.start[js.n + 1] = js.start[js.n] + R; js.n++; }
    if (mode == 0) pre_kernel<0><<<(js.start[js.n] + 3) / 4, 128, 0, st>>>(js); else pre_kernel<1><<<(js.start[js.n] + 3) / 4, 128, 0, st>>>(js);
}
}  // namespace nc422
