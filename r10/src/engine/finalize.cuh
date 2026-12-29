#pragma once
#include "kernels_v4.cuh"

namespace nc422 {
static __device__ __forceinline__ uint32_t threshold_order(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static __global__ void finalize_threshold(const float* __restrict__ s, int n_local, TopKMeta* __restrict__ m, int32_t* __restrict__ out, int32_t* __restrict__ eq, int max_eq) {
    if (threadIdx.x != 0) return;
    int need = DSA_TOPK - static_cast<int>(m->out_cnt);
    if (need <= 0) return;
    const uint32_t tb24 = m->thresh_bin24;
    const bool overflow = (static_cast<int>(m->eq_cnt) > max_eq);
    auto better = [&](int a, int b) { float sa = s[a], sb = s[b]; return (sa > sb) || (sa == sb && a < b); };
    int32_t* dst = out + m->out_cnt;
    if (!overflow) {
        int n_eq = static_cast<int>(m->eq_cnt);
        int init = min(need, n_eq);
        for (int i = 0; i < init; i++) dst[i] = eq[i];
        for (int i = init / 2 - 1; i >= 0; i--) {
            int cur = i;
            while (true) {
                int l = 2 * cur + 1, r = 2 * cur + 2, w = cur;
                if (l < init && better(dst[w], dst[l])) w = l;
                if (r < init && better(dst[w], dst[r])) w = r;
                if (w == cur) break;
                int t = dst[cur]; dst[cur] = dst[w]; dst[w] = t; cur = w;
            }
        }
        for (int i = init; i < n_eq; i++) {
            if (better(eq[i], dst[0])) {
                dst[0] = eq[i];
                int cur = 0;
                while (true) {
                    int l = 2 * cur + 1, r = 2 * cur + 2, w = cur;
                    if (l < init && better(dst[w], dst[l])) w = l;
                    if (r < init && better(dst[w], dst[r])) w = r;
                    if (w == cur) break;
                    int t = dst[cur]; dst[cur] = dst[w]; dst[w] = t; cur = w;
                }
            }
        }
    } else {
        // Exact overflow-proof full scan of all candidates in threshold bin tb24 (handles >16,384 ties/near-ties!)
        int filled = 0;
        for (int idx = 0; idx < n_local; idx++) {
            if ((threshold_order(s[idx]) >> 8) != tb24) continue;
            if (filled < need) {
                dst[filled++] = idx;
                if (filled == need) {
                    for (int i = need / 2 - 1; i >= 0; i--) {
                        int cur = i;
                        while (true) {
                            int l = 2 * cur + 1, r = 2 * cur + 2, w = cur;
                            if (l < need && better(dst[w], dst[l])) w = l;
                            if (r < need && better(dst[w], dst[r])) w = r;
                            if (w == cur) break;
                            int t = dst[cur]; dst[cur] = dst[w]; dst[w] = t; cur = w;
                        }
                    }
                }
            } else if (better(idx, dst[0])) {
                dst[0] = idx;
                int cur = 0;
                while (true) {
                    int l = 2 * cur + 1, r = 2 * cur + 2, w = cur;
                    if (l < need && better(dst[w], dst[l])) w = l;
                    if (r < need && better(dst[w], dst[r])) w = r;
                    if (w == cur) break;
                    int t = dst[cur]; dst[cur] = dst[w]; dst[w] = t; cur = w;
                }
            }
        }
    }
}

}  // namespace nc422
