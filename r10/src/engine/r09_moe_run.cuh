#pragma once
// Launches the experts of one class (8 .. 128 tokens side by side)
#include "canon_moe.cuh"
#include "r09_moe.cuh"
#include "r10_rule.cuh"
namespace nc422 {
using namespace canon;
static int moe_new128 = 1;      // 0: the kernels of R08 for 128 tokens per job
struct MxOrder { uint8_t* x = nullptr; int rows = 0; }; static MxOrder mxo;      // the latents in the byte order mx_w1c_kernel wants
__global__ void mx_order_kernel(const uint4* __restrict__ a, uint4* __restrict__ b) {      // 96 threads = one token
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; const uint4 v = a[i];
    b[i] = make_uint4(__byte_perm(v.x, v.y, 0x6420), __byte_perm(v.x, v.y, 0x7531), __byte_perm(v.z, v.w, 0x6420), __byte_perm(v.z, v.w, 0x7531));
}
static void gpu_moe_order(const uint8_t* lq, int first, int rows, int cap, cudaStream_t st) {
    if (!mxo.x) { if (cudaMalloc(&mxo.x, static_cast<size_t>(cap) * MOE_LATENT)) { std::fprintf(stderr, "FATAL: no memory for the ordered latents\n"); std::exit(2); } mxo.rows = cap; }
    if (first + rows > mxo.rows) { std::fprintf(stderr, "FATAL: too many latents\n"); std::exit(2); }
    const size_t o = static_cast<size_t>(first) * MOE_LATENT; mx_order_kernel<<<rows, 96, 0, st>>>(reinterpret_cast<const uint4*>(lq + o), reinterpret_cast<uint4*>(mxo.x + o));
}
template <int NT>
static void can_run(const CanJob* jobs, int n, const uint8_t* lq, const uint8_t* lsf, uint8_t* he, uint8_t* hs, uint32_t* um, float* part, cudaStream_t st, int lane) {
    if constexpr (NT == 16) if (moe_new128 && mxo.x) {      // same bits, other order of the activations in between
        mx_w1(jobs, n, mxo.x, lsf, he, hs, um, rb.eb, moe_rule, st); can_fix<128, true>(jobs, n, lq, lsf, he, hs, st, lane); mx_w2(jobs, n, he, hs, um, part, st); return; }
    if constexpr (NT == 16) can_w1x_kernel<NT><<<dim3((CAN_MAXT + 1) / 2, n), 512, 0, st>>>(jobs, n, lq, lsf, he, hs, um, rb.eb, moe_rule);
    else can_w1_kernel<NT><<<dim3(CAN_MAXT, n), 256, 0, st>>>(jobs, n, lq, lsf, he, hs, um, rb.eb, moe_rule);
    can_fix<NT * 8, false>(jobs, n, lq, lsf, he, hs, st, lane);
    if constexpr (NT <= 4) if (NT <= w2_sparse_nt && n <= W2Scratch::JOBS && n * NT * 8 <= w2s[lane].rows) {
        W2Scratch& w = w2s[lane]; w.init();
        w2_pack_kernel<<<dim3(NT * 8, n), 256, 0, st>>>(jobs, he, um, NT * 8, w.gl, w.cl, w.xc);
        w2_sparse_kernel<NT><<<dim3(12, n), 128, 0, st>>>(jobs, hs, w.gl, w.cl, w.xc, part);
        return;
    }
    can_w2_run<NT>(jobs, n, he, hs, um, part, st);
}
static void gpu_can_jobs(int BN, const CanJob* jobs, int n, const uint8_t* lq, const uint8_t* lsf, uint8_t* he, uint8_t* hs, uint32_t* um, float* part, cudaStream_t st = mst::main_st, int lane = 0) {
    switch (BN) {
        case 8: can_run<1>(jobs, n, lq, lsf, he, hs, um, part, st, lane); break;
        case 16: can_run<2>(jobs, n, lq, lsf, he, hs, um, part, st, lane); break;
        case 32: can_run<4>(jobs, n, lq, lsf, he, hs, um, part, st, lane); break;
        case 64: can_run<8>(jobs, n, lq, lsf, he, hs, um, part, st, lane); break;
        default: can_run<16>(jobs, n, lq, lsf, he, hs, um, part, st, lane); break;
    }
}
}  // namespace nc422
