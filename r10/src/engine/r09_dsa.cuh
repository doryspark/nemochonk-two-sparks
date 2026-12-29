#pragma once
// R09: the best 2,048 positions of every token without writing all scores to memory. A sixteenth of the positions gives a cautious limit for each token; the scores of all positions are then
// compared with it where they arise and only candidates (about 3,000 of 60,000) are kept; the last step picks exactly the best 2,048 of them: higher score first, then the smaller position.
// If a token has too few or too many candidates, *bad is set and the caller runs the complete method: the result is the same set in all cases.
namespace nc422 {
static constexpr int PK_CAP = 4096, PK_STEP = 16, PK_WANT = 3072;
struct PkCand { float score; int32_t pos; };
// Scores are sums of inner products cut off at zero, so in real text many positions share the score 0. The limit is therefore a score and a position: of equal scores only the earlier positions
// count, just as in the final choice. ord: score as an ordered integer; last: last position that counts among equal scores.
struct PkLim { uint32_t ord; int32_t last; };
// sample i stands for one key out of i * step .. i * step + step - 1, at a varying place, so that text with a regular line length is not sampled unevenly (step: a power of two)
__device__ __forceinline__ int pk_key(int i, int step) { return i * step + static_cast<int>((static_cast<uint32_t>(i) * 0x9E3779B1u >> 20) & static_cast<uint32_t>(step - 1)); }
// grid (key blocks of 256 * per keys, tiles), 256 threads. SAMPLE: position i stands for key pk_key(i), scores go to out [query][stride]; otherwise the keys within lim[query] go to cand.
template <bool SAMPLE, bool OF>
__global__ __launch_bounds__(256, 2) void dsau_pick_kernel(const uint8_t* __restrict__ iq, const float* __restrict__ iq_sc, const __nv_bfloat16* __restrict__ iw, const DsaTile* __restrict__ tiles,
                                   const int32_t* __restrict__ q_t, const int32_t* __restrict__ q_nk, int per, int step, int stride, float* __restrict__ out, const PkLim* __restrict__ lim, uint32_t* __restrict__ cnt, PkCand* __restrict__ cand, int rank) {
    const DsaTile& TL = tiles[blockIdx.y]; const int b0 = blockIdx.x * 256 * per, qn = TL.qn, nkt = SAMPLE ? TL.nk / step : TL.nk;
    if (b0 >= nkt) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, th = lane & 3;
    __shared__ __align__(16) uint32_t s_Q[8][32][36];         // 36: 8 rows x 4 words of a fragment lie in 32 different banks
    __shared__ float s_w[8][32]; __shared__ PkLim s_lim[32]; __shared__ int32_t s_nk[32];
    for (int i = wid; i < qn * 8; i += 8) {                   // row i: head i % 8 of query i / 8
        const int q = i >> 3, h = i & 7, t = q_t[TL.q0 + q];
        s_Q[h][q][lane] = reinterpret_cast<const uint32_t*>(iq + static_cast<size_t>(t) * 1024 + h * 128)[lane];
        if (lane == 0) { s_w[h][q] = __bfloat162float(iw[static_cast<size_t>(t) * 8 + h]) * (1.0f / 32.0f) * iq_sc[static_cast<size_t>(t) * 8 + h]; if (h == 0) { s_nk[q] = q_nk[TL.q0 + q]; if (!SAMPLE) s_lim[q] = lim[TL.q0 + q]; } }
    }
    __syncthreads();
    const int qa = g, qb = g + 8;                              // rows of this lane inside a half of 16 queries
    auto key = [&](int p) { return SAMPLE ? pk_key(p, step) : p; };
    for (int it = 0; it < per; it++) {
        const int kb = b0 + (it * 8 + wid) * 32;
        if (kb >= nkt) break;
        uint32_t b[4][4][2]; float ks[4][2];
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            const int p = key(kb + n * 8 + g), p2 = key(kb + n * 8 + th * 2), p3 = key(kb + n * 8 + th * 2 + 1);
            const uint8_t* row = TL.idx[p >> CP2_LOCAL_SHIFT] + static_cast<size_t>(p & CP2_LOCAL_MASK) * DSA_IDX_ROW_BYTES;
            const bool in = p < TL.nk;
            #pragma unroll
            for (int k = 0; k < 4; k++) { b[n][k][0] = in ? reinterpret_cast<const uint32_t*>(row)[k * 8 + th] : 0u; b[n][k][1] = in ? reinterpret_cast<const uint32_t*>(row)[k * 8 + 4 + th] : 0u; }
            ks[n][0] = p2 < TL.nk ? *reinterpret_cast<const float*>(TL.idx[p2 >> CP2_LOCAL_SHIFT] + static_cast<size_t>(p2 & CP2_LOCAL_MASK) * DSA_IDX_ROW_BYTES + 128) : 0.0f;
            ks[n][1] = p3 < TL.nk ? *reinterpret_cast<const float*>(TL.idx[p3 >> CP2_LOCAL_SHIFT] + static_cast<size_t>(p3 & CP2_LOCAL_MASK) * DSA_IDX_ROW_BYTES + 128) : 0.0f;
        }
        for (int m = 0; m * 16 < qn; m++) {
            float tot[4][4];
            #pragma unroll
            for (int n = 0; n < 4; n++) tot[n][0] = tot[n][1] = tot[n][2] = tot[n][3] = 0.0f;
            __nv_bfloat162 hs[4][4][2]; float dp[4][4], w0p = 0.0f, w1p = 0.0f;
            if (OF)
                #pragma unroll
                for (int n = 0; n < 4; n++)
                    #pragma unroll
                    for (int k = 0; k < 4; k++) { hs[n][k][0] = hs[n][k][1] = __floats2bfloat162_rn(0.0f, 0.0f); dp[n][k] = 0.0f; }
            const bool two = m * 16 + 8 < qn, one = m * 16 + qa < qn, twob = m * 16 + qb < qn;
            for (int h = 0; h < 8; h++) {
                float d[4][4];
                #pragma unroll
                for (int n = 0; n < 4; n++) d[n][0] = d[n][1] = d[n][2] = d[n][3] = 0.0f;
                const uint32_t *ra = s_Q[h][m * 16 + qa], *rb = s_Q[h][m * 16 + qb];
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    const uint32_t a0 = one ? ra[k * 8 + th] : 0u, a2 = one ? ra[k * 8 + 4 + th] : 0u, a1 = two && twob ? rb[k * 8 + th] : 0u, a3 = two && twob ? rb[k * 8 + 4 + th] : 0u;
                    #pragma unroll
                    for (int n = 0; n < 4; n++)
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                                     : "+f"(d[n][0]), "+f"(d[n][1]), "+f"(d[n][2]), "+f"(d[n][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b[n][k][0]), "r"(b[n][k][1]));
                }
                const float w0 = one ? s_w[h][m * 16 + qa] : 0.0f, w1 = twob ? s_w[h][m * 16 + qb] : 0.0f;
                if (OF && TL.bf) {
                    if (h & 1) dsau_bf_add(hs, dp, d, h >> 1 & 1, w0p, w0, w1p, w1);
                    else { w0p = w0; w1p = w1;
                        #pragma unroll
                        for (int n = 0; n < 4; n++) { dp[n][0] = d[n][0]; dp[n][1] = d[n][1]; dp[n][2] = d[n][2]; dp[n][3] = d[n][3]; } }
                    continue;
                }
                #pragma unroll
                for (int n = 0; n < 4; n++) { tot[n][0] += fmaxf(d[n][0], 0.0f) * w0; tot[n][1] += fmaxf(d[n][1], 0.0f) * w0; tot[n][2] += fmaxf(d[n][2], 0.0f) * w1; tot[n][3] += fmaxf(d[n][3], 0.0f) * w1; }
            }
            if (OF && TL.bf)
                #pragma unroll
                for (int n = 0; n < 4; n++) { tot[n][0] = dsau_bf_sum(hs[n][0][0], hs[n][0][1]); tot[n][1] = dsau_bf_sum(hs[n][1][0], hs[n][1][1]); tot[n][2] = dsau_bf_sum(hs[n][2][0], hs[n][2][1]); tot[n][3] = dsau_bf_sum(hs[n][3][0], hs[n][3][1]); }
            if (SAMPLE) {
                #pragma unroll
                for (int r = 0; r < 2; r++) {
                    const int q = m * 16 + (r ? qb : qa); if (q >= qn) continue;
                    float* o = out + static_cast<size_t>(TL.q0 + q) * stride + kb + th * 2; const int nk = s_nk[q];
                    #pragma unroll
                    for (int n = 0; n < 4; n++) { const int i = n * 8 + th * 2;
                        if (key(kb + i) < nk) o[n * 8] = tot[n][r * 2] * ks[n][0]; if (key(kb + i + 1) < nk) o[n * 8 + 1] = tot[n][r * 2 + 1] * ks[n][1]; }
                }
                continue;
            }
            uint32_t hit = 0u;                                 // bit r * 8 + n * 2 + j
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                const bool on = r ? twob : one; const int q = m * 16 + (r ? qb : qa), nk = on ? s_nk[q] : 0; const uint32_t lo = on ? s_lim[q].ord : 0u; const int last = on ? s_lim[q].last : 0;
                #pragma unroll
                for (int n = 0; n < 4; n++) {
                    const int p = kb + n * 8 + th * 2; tot[n][r * 2] *= ks[n][0]; tot[n][r * 2 + 1] *= ks[n][1];
                    hit |= (p < nk && cp2_f2ord(tot[n][r * 2]) >= lo + (p > last) ? 1u : 0u) << (r * 8 + n * 2) | (p + 1 < nk && cp2_f2ord(tot[n][r * 2 + 1]) >= lo + (p + 1 > last) ? 1u : 0u) << (r * 8 + n * 2 + 1);
                }
            }
            if (!__any_sync(0xffffffffu, hit != 0u)) continue;
            // the four lanes of a row share its query: one of them reserves places for all four, for both rows at once
            uint32_t c = __popc(hit & 0xffu) | __popc(hit >> 8) << 16, x1 = __shfl_xor_sync(0xffffffffu, c, 1), s2 = c + x1, x2 = __shfl_xor_sync(0xffffffffu, s2, 2), all = s2 + x2;
            const uint32_t before = (th & 1 ? x1 : 0u) + (th & 2 ? x2 : 0u); uint32_t at0 = 0u, at1 = 0u;
            if (th == 0 && (all & 0xffffu)) at0 = atomicAdd(cnt + TL.q0 + m * 16 + qa, all & 0xffffu);
            if (th == 0 && (all >> 16)) at1 = atomicAdd(cnt + TL.q0 + m * 16 + qb, all >> 16);
            at0 = __shfl_sync(0xffffffffu, at0, lane & ~3) + (before & 0xffffu); at1 = __shfl_sync(0xffffffffu, at1, lane & ~3) + (before >> 16);
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                uint32_t at = r ? at1 : at0; float2* o = reinterpret_cast<float2*>(cand + static_cast<size_t>(TL.q0 + m * 16 + (r ? qb : qa)) * PK_CAP);
                #pragma unroll
                for (int i = 0; i < 8; i++) if (hit >> (r * 8 + i) & 1u) { if (at < static_cast<uint32_t>(PK_CAP)) o[at] = make_float2(tot[i >> 1][r * 2 + (i & 1)], __int_as_float(((kb + (i >> 1) * 8 + th * 2 + (i & 1)) << 1) | rank)); at++; }
            }
        }
    }
}
// block = query. Limit = the sample of the wanted rank (score, then position); no limit when all positions fit. 256 threads
__global__ void dsau_limit_kernel(const float* __restrict__ smp, int stride, int step, const int32_t* __restrict__ q_nk, PkLim* __restrict__ lim, uint32_t* __restrict__ cnt) {
    const int q = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, nk = q_nk[q];
    if (tid == 0) cnt[q] = 0u;
    if (nk <= PK_CAP) { if (tid == 0) lim[q] = PkLim{0u, INT32_MAX}; return; }
    const int n = nk / step, want = (PK_WANT + step - 1) / step; const float* s = smp + static_cast<size_t>(q) * stride;
    __shared__ uint32_t s_h[2048], s_lo[8], s_hi[8]; __shared__ int s_f[3];
    uint32_t lo = 0xffffffffu, hi = 0u;
    for (int i = tid; i < n; i += 256) { const uint32_t o = cp2_f2ord(s[i]); lo = min(lo, o); hi = max(hi, o); }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) { lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, off)); hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, off)); }
    if (lane == 0) { s_lo[wid] = lo; s_hi[wid] = hi; }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; i++) { lo = min(lo, s_lo[i]); hi = max(hi, s_hi[i]); }
    int need = want, in = n; uint32_t base = lo, span = hi - lo;       // the sample is the need-th best of the in samples with values base .. base + span
    #pragma unroll
    for (int round = 0; round < 3; round++) {
        if (span == 0u) break;
        const int sh = max(0, 21 - __clz(span));               // at most 2048 bins
        for (int i = tid; i < 2048; i += 256) s_h[i] = 0u;
        __syncthreads();
        for (int i = tid; i < n; i += 256) { const uint32_t o = cp2_f2ord(s[i]); if (o >= base && o - base <= span) atomicAdd(&s_h[(o - base) >> sh], 1u); }
        __syncthreads();
        dsau_find_bin(s_h, s_lo, need, s_f);
        base += static_cast<uint32_t>(s_f[0]) << sh; span = (1u << sh) - 1u; need = s_f[1]; in = s_f[2];
        __syncthreads();
    }
    int last = INT32_MAX;
    if (in > need) {                                           // several samples have this score: the need-th of them in the order of positions, rounded up to a bin
        const int sh = max(0, 21 - __clz(static_cast<uint32_t>(n)));
        for (int i = tid; i < 2048; i += 256) s_h[i] = 0u;
        __syncthreads();
        for (int i = tid; i < n; i += 256) if (cp2_f2ord(s[i]) == base) atomicAdd(&s_h[2047 - (i >> sh)], 1u);
        __syncthreads();
        dsau_find_bin(s_h, s_lo, need, s_f);
        last = ((2048 - s_f[0]) << sh) * step - 1;
    }
    if (tid == 0) lim[q] = PkLim{base, last};
}
// block = query: exactly the best min(2048, keys) candidates, in any order, padded as the old packing did. 256 threads, 16 candidates each
__global__ void dsau_best_kernel(const PkCand* __restrict__ cand, const uint32_t* __restrict__ cnt, const int32_t* __restrict__ q_nk, const int32_t* __restrict__ q_slot, Cp2ScorePos* __restrict__ out_all, uint32_t* bad) {
    const int q = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, K = min(q_nk[q], DSA_TOPK), n = static_cast<int>(cnt[q]);
    if (n < K || n > PK_CAP) { if (tid == 0) { atomicAdd(bad, 1u); atomicAdd(bad + (n < K ? 1 : 2), 1u); } return; }
    __shared__ uint32_t s_h[2048], s_w[8], s_x[8]; __shared__ int s_f[3];
    const PkCand* c = cand + static_cast<size_t>(q) * PK_CAP; uint32_t o[16], lo = 0xffffffffu, hi = 0u; float v[16]; int g[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) { const int j = i * 256 + tid; g[i] = -1; o[i] = 0u; v[i] = 0.0f; if (j < n) { const float2 x = *reinterpret_cast<const float2*>(c + j); v[i] = x.x; g[i] = __float_as_int(x.y); o[i] = cp2_f2ord(x.x); lo = min(lo, o[i]); hi = max(hi, o[i]); } }
    uint64_t thr = 0;
    if (n > K) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) { lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, off)); hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, off)); }
        if (lane == 0) { s_w[wid] = lo; s_x[wid] = hi; }
        uint64_t prefix = 0; int need = K;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; i++) { lo = min(lo, s_w[i]); hi = max(hi, s_x[i]); }
        int s = 64 - __clz(hi - lo);                            // significant key bits
        while (true) {
            const int s2 = max(0, s - 11); const uint32_t mask = (1u << (s - s2)) - 1u;
            for (int i = tid; i < 2048; i += 256) s_h[i] = 0u;
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < 16; i++) if (g[i] >= 0) { const uint64_t k = static_cast<uint64_t>(o[i] - lo) << 32 | (0xffffffffu - static_cast<uint32_t>(g[i])); if ((s >= 64 ? 0 : (k >> s)) == prefix) atomicAdd(&s_h[static_cast<uint32_t>(k >> s2) & mask], 1u); }
            __syncthreads();
            dsau_find_bin(s_h, s_w, need, s_f);
            prefix = (prefix << (s - s2)) | static_cast<uint64_t>(s_f[0]); need = s_f[1]; thr = prefix << s2; const bool done = s_f[2] == need;
            __syncthreads();                                    // everyone has read the shared cells before the next round rewrites them
            s = s2; if (done) break;
        }
    }
    uint32_t m = 0u;
    #pragma unroll
    for (int i = 0; i < 16; i++) if (g[i] >= 0 && (n <= K || (static_cast<uint64_t>(o[i] - lo) << 32 | (0xffffffffu - static_cast<uint32_t>(g[i]))) >= thr)) m |= 1u << i;
    uint32_t inc = __popc(m); const uint32_t own = inc;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const uint32_t x = __shfl_up_sync(0xffffffffu, inc, off); if (lane >= off) inc += x; }
    if (lane == 31) s_w[wid] = inc;
    __syncthreads();
    uint32_t at = inc - own;
    #pragma unroll
    for (int i = 0; i < 8; i++) if (i < wid) at += s_w[i];
    Cp2ScorePos* out = out_all + static_cast<size_t>(q_slot[q]) * DSA_TOPK;
    #pragma unroll
    for (int i = 0; i < 16; i++) if (m >> i & 1u) *reinterpret_cast<float2*>(out + at++) = make_float2(v[i], __int_as_float(g[i]));
    for (int i = K + tid; i < DSA_TOPK; i += 256) { out[i].score = -INFINITY; out[i].global_pos = INT32_MAX; }
}
}  // namespace nc422
