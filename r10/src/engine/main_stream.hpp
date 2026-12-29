#pragma once
// R09: the stream of the critical path. nullptr: the default stream, as before. Otherwise a stream of the highest priority: the GPU then starts the short kernels every later layer waits for
// before the waiting blocks of the experts (prio_bench.cu), and the experts fill the pauses of the exchanges. Changed only while the GPU is idle.
// The default stream orders blocking copies with its kernels; an own stream does not, so blocking copies and fills go through the functions below.
#include <cuda_runtime.h>
namespace mst {
inline cudaStream_t main_st = nullptr;
inline cudaError_t ms_memcpy(void* d, const void* s, size_t n, cudaMemcpyKind k) {
    if (!main_st) return cudaMemcpy(d, s, n, k);
    const cudaError_t e = cudaMemcpyAsync(d, s, n, k, main_st); return e != cudaSuccess ? e : cudaStreamSynchronize(main_st);
}
inline cudaError_t ms_memset(void* d, int v, size_t n) { return main_st ? cudaMemsetAsync(d, v, n, main_st) : cudaMemset(d, v, n); }
}  // namespace mst
#define cudaMemcpy mst::ms_memcpy
#define cudaMemset mst::ms_memset
