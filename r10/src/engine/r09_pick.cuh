#pragma once
// R09: the GPU part of r09_pick.hpp. One block of 1,024 threads per row of logits; best: values of batch_top5 (5 per row), base: id of the first token of this node.
#include "r09_pick.hpp"
namespace nc422 {
__global__ void pick_kernel(const float* __restrict__ X, const float* __restrict__ best, const PickRow* __restrict__ rows, int V, int base, PickHead* __restrict__ out, PickCand* __restrict__ lists) {
    const int t = blockIdx.x, me = threadIdx.x; constexpr int N = 1024; const PickRow r = rows[t]; const float mx = best[t * 5]; X += static_cast<size_t>(t) * V; PickHead& O = out[t];
    __shared__ float ss[N][4]; __shared__ int si[N][4]; __shared__ int hist[PICK_BINS + 1]; __shared__ int s_cut, s_n;
    float s[4] = {INFINITY, INFINITY, INFINITY, INFINITY}; int id[4] = {-1, -1, -1, -1};
    auto put = [&](float v, int i) { if (v < s[3]) { int k = 3; while (k > 0 && v < s[k - 1]) { s[k] = s[k - 1]; id[k] = id[k - 1]; k--; } s[k] = v; id[k] = i; } };
    if (me == 0) { O.mx = mx; O.rest = 0; O.cut = 0; O.n = 0; }
    if (r.mode == 1) {
        for (int i = me; i < V; i += N) {
            const float x = X[i], d = (mx - x) * r.inv_t; if (!(x > -1e30f) || !(d < 80.0f)) continue;
            uint64_t z = (r.h ^ static_cast<uint64_t>(static_cast<uint32_t>(base + i))) + 0x9e3779b97f4a7c15ull; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z = (z ^ (z >> 31)) >> 11;
            const float e = z < (1ull << 52) ? -log1pf(-static_cast<float>(z) * 0x1p-53f) : -logf(static_cast<float>((1ull << 53) - z) * 0x1p-53f);
            put(e * expf(d), i);
        }
        for (int k = 0; k < 4; k++) { ss[me][k] = s[k]; si[me][k] = id[k]; }
        for (int h = N / 2; h; h >>= 1) { __syncthreads(); if (me < h) { for (int k = 0; k < 4; k++) put(ss[me + h][k], si[me + h][k]); for (int k = 0; k < 4; k++) { ss[me][k] = s[k]; si[me][k] = id[k]; } } }
        if (me == 0) for (int k = 0; k < 4; k++) { O.s[k] = s[k]; O.id[k] = id[k] < 0 ? -1 : base + id[k]; O.v[k] = id[k] < 0 ? 0.0f : X[id[k]]; }
    } else if (r.mode == 2) {
        if (me <= PICK_BINS) hist[me] = 0; if (me == 0) s_n = 0; __syncthreads();
        for (int i = me; i < V; i += N) { const float d = (mx - X[i]) * r.inv_t; atomicAdd(&hist[d < PICK_BINS / PICK_W ? static_cast<int>(d * PICK_W) : PICK_BINS], 1); }
        __syncthreads();
        if (me == 0) {                                                       // how far down the list has to go, within its size
            float all = 0; if (r.mass > 0) for (int b = PICK_BINS - 1; b >= 0; b--) all += hist[b] * expf(-(b + 0.5f) / PICK_W);
            int b = 0, n = 0; float m = 0;
            for (; b < PICK_BINS; b++) {
                if (r.top_k && n > r.top_k) break; if (r.minp_d > 0 && b >= r.minp_d * PICK_W + 1) break; if (r.mass > 0 && all - m < r.mass * all) break;
                if (n + hist[b] > PICK_CAP) break;
                n += hist[b]; m += hist[b] * expf(-(b + 0.5f) / PICK_W);
            }
            s_cut = b;
        }
        __syncthreads(); const int cut = s_cut; float rest = 0;
        for (int i = me; i < V; i += N) {
            const float x = X[i], d = (mx - x) * r.inv_t; const int b = d < PICK_BINS / PICK_W ? static_cast<int>(d * PICK_W) : PICK_BINS;
            if (b < cut) { const int k = atomicAdd(&s_n, 1); if (k < PICK_CAP) lists[r.li * PICK_CAP + k] = PickCand{base + i, x}; } else if (d < 80.0f) rest += expf(-d);
        }
        ss[me][0] = rest; for (int h = N / 2; h; h >>= 1) { __syncthreads(); if (me < h) ss[me][0] += ss[me + h][0]; }
        __syncthreads(); if (me == 0) { O.rest = ss[0][0]; O.cut = cut / PICK_W; O.n = s_n; }
    }
}
}  // namespace nc422
