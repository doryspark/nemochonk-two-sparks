#pragma once
// R08: turns dense BF16 matrices into the 12-bit format while loading, proves every bit restores, and places them in device slabs.
// FFN pairs (up rows = neurons, down columns = neurons) are stored with one shared neuron order (descending mean exponent of the up rows), which
// moves the near-zero neurons to the end. The order is applied to both matrices, so the product is the same sum over the same weights.
#include <cuda_runtime.h>
#include <numeric>
#include <vector>
#include "c12_format.hpp"
#include "r09_c11.hpp"

namespace canon {
struct C12Store {
    static constexpr size_t SLAB = 256u << 20;
    size_t slab = SLAB;                                      // 0: every array gets its own allocation of the exact size
    std::vector<uint8_t*> slabs; size_t used = SLAB, bytes12 = 0, bytes16 = 0, n_out = 0; int n_mat = 0, n11 = 0; bool allow11 = true;
    void ck(cudaError_t e) { if (e != cudaSuccess) { std::fprintf(stderr, "[c12] CUDA %s\n", cudaGetErrorString(e)); std::exit(2); } }
    template <class T> const T* put(const std::vector<T>& v) {
        const size_t b = (v.size() * sizeof(T) + 255) & ~size_t(255); uint8_t* d;
        if (b > slab) { ck(cudaMalloc(&d, b)); slabs.insert(slabs.begin(), d); }
        else { if (used + b > SLAB) { ck(cudaMalloc(&d, SLAB)); slabs.push_back(d); used = 0; } d = slabs.back() + used; used += b; }
        ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); bytes12 += b; return reinterpret_cast<const T*>(d);
    }
    C12Mat add(const uint16_t* W, int M, int K, bool raw_tail) {
        int c12 = K / 16;
        if (raw_tail) c12 = tail(W, M, K);
        const C12Host H = c12_encode(W, M, K, c12);
        if (!c12_verify(H, W)) { std::fprintf(stderr, "FATAL: 12-bit weights do not restore the original bits\n"); std::exit(38); }
        // R09: the exponent part with variable length where that is clearly smaller; compared code by code with the form just proven
        C12Mat m; bool c11 = false;
        if (allow11) { const C11Host O = c11_from_c12(H); if (O.ok && O.bytes() * 100 < (H.q.size() * 4 + H.base.size()) * 97) {
            if (!c11_verify(O, H)) { std::fprintf(stderr, "FATAL: variable-length weights do not restore the original bits\n"); std::exit(38); }
            c11 = true; m.q = put(O.q); m.h = put(O.h); m.x = put(O.x); m.xo = put(O.xo); m.stride_w = O.stride_w; n11++; } }
        if (!c11) { m.q = put(H.q); m.stride_w = H.stride_w; }
        m.base = put(H.base); m.ooff = put(H.ooff); m.oent = put(H.oent); int ns = 0; for (int v : H.shift) ns += v != 0; if (ns) m.rsc = put(H.rsc); m.M = M; m.K = K; m.C12 = H.C12;
        uint32_t hot = 0, rows = 0; for (int r = 0; r < M; r++) { const uint32_t n = H.ooff[r + 1] - H.ooff[r]; hot = std::max(hot, n); rows += n > 200; }
        if (hot > 200 || ns) std::printf("[c12] matrix %d (%d x %d): %u rows with more than 200 outliers, most in one row %u; %d rows shifted\n", n_mat, M, K, rows, hot, ns);
        bytes16 += static_cast<size_t>(M) * K * 2; n_out += H.ooff[M]; n_mat++; return m;
    }
    // number of 12-bit tiles per row that minimises bytes when an outlier is charged 16 bytes; whole 64-column quads
    static int tail(const uint16_t* W, int M, int K) {
        const int Q = K / 64; std::vector<double> c(Q, 0.0);
        #pragma omp parallel for schedule(static)
        for (int q = 0; q < Q; q++) {
            double n = 0;
            for (int tr = 0; tr < (M + 15) / 16; tr += 4) {            // a quarter of the tile rows is enough to choose
                int hist[256] = {0}, cs[257] = {0}, best = -1, tot = 0;
                for (int r = tr * 16; r < std::min(M, tr * 16 + 16); r++) for (int k = 0; k < 64; k++) { const uint16_t v = W[static_cast<size_t>(r) * K + q * 64 + k]; if (v) { hist[(v >> 7) & 255]++; tot++; } }
                for (int e = 0; e < 256; e++) cs[e + 1] = cs[e] + hist[e];
                for (int b = 0; b <= 127; b++) best = std::max(best, cs[b + 16] - cs[b + 1]);
                n += 16.0 * (tot - best) - 512.0;                      // 512 B saved per 16 x 64 block
            }
            c[q] = n;
        }
        double s = 0, bs = 0; int bq = 0;
        for (int q = 0; q < Q; q++) { s += c[q]; if (s < bs) { bs = s; bq = q + 1; } }
        return bq * 4;
    }
    static std::vector<int> neuron_order(const uint16_t* U, int M, int K) {
        std::vector<long long> key(M); std::vector<int> p(M); std::iota(p.begin(), p.end(), 0);
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < M; r++) { long long s = 0; for (int k = 0; k < K; k++) s += (U[static_cast<size_t>(r) * K + k] >> 7) & 255; key[r] = s; }
        std::stable_sort(p.begin(), p.end(), [&](int a, int b) { return key[a] > key[b]; });
        return p;
    }
    void add_pair(const uint16_t* U, int N, int KU, const uint16_t* D, int MD, C12Mat& mu, C12Mat& md) {     // U [N][KU], D [MD][N]
        const std::vector<int> p = neuron_order(U, N, KU);
        std::vector<uint16_t> t(static_cast<size_t>(N) * KU);
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < N; r++) std::memcpy(t.data() + static_cast<size_t>(r) * KU, U + static_cast<size_t>(p[r]) * KU, static_cast<size_t>(KU) * 2);
        mu = add(t.data(), N, KU, false);
        t.resize(static_cast<size_t>(MD) * N);
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < MD; r++) for (int k = 0; k < N; k++) t[static_cast<size_t>(r) * N + k] = D[static_cast<size_t>(r) * N + p[k]];
        md = add(t.data(), MD, N, true);
    }
    void destroy() { for (uint8_t* p : slabs) cudaFree(p); slabs.clear(); used = SLAB; }
};
}  // namespace canon
