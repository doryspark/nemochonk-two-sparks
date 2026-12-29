#pragma once
// R09: while the nodes exchange a layer's output the GPU has nothing to do. This kernel uses the pause to bring the first columns of the next dense matrices into the L2 cache (24 MB).
// It writes nothing: results cannot change. The dense kernels walk all tile rows side by side from column 0, so the first columns of every tile row are the ones needed first.
namespace nc422 {
using namespace canon;
struct PfJob { const uint32_t* q[4]; int32_t rows[5]; int32_t stride_w[4]; int32_t n, quads; };      // rows: tile rows before matrix i; quads: 64-column pieces (1536 bytes) per tile row
__global__ void l2_ahead_kernel(const PfJob p) {
    const int lines = p.quads * 12;                                    // 128-byte lines per tile row
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x, n = static_cast<int64_t>(p.rows[p.n]) * lines; i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(i / p.rows[p.n]), r = static_cast<int>(i - static_cast<int64_t>(c) * p.rows[p.n]); int j = 0; while (r >= p.rows[j + 1]) j++;      // first line of every row, then the second ...
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p.q[j] + static_cast<size_t>(r - p.rows[j]) * p.stride_w[j] + c * 32));
    }
}
static size_t gpu_l2_ahead(std::initializer_list<const C12Mat*> ms, size_t bytes, cudaStream_t st) {
    PfJob p{}; int k = 1 << 30;
    for (const C12Mat* m : ms) { if (p.n == 4) break; p.q[p.n] = m->q; p.stride_w[p.n] = m->stride_w; p.rows[p.n + 1] = p.rows[p.n] + (m->M + 15) / 16; k = std::min(k, m->C12 / 4); p.n++; }
    if (!p.n) return 0;
    p.quads = static_cast<int>(std::min<size_t>(k, bytes / 1536 / p.rows[p.n])); if (p.quads < 1) return 0;
    const int64_t n = static_cast<int64_t>(p.rows[p.n]) * p.quads * 12;
    l2_ahead_kernel<<<static_cast<int>(std::min<int64_t>(384, (n + 255) / 256)), 256, 0, st>>>(p);
    return static_cast<size_t>(p.rows[p.n]) * p.quads * 1536;
}
}  // namespace nc422
