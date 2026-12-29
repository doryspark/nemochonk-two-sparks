#pragma once
// R08: one DSA path for prefill, decode, MTP verification and many users (sharded KV: this node holds every second position).
// Tokens come in groups; a group is a run of consecutive tokens of one request with its own page tables.
//  - index scores: always the FP8 tensor-core kernel, 32 queries x 32 keys per block, queries of one block belong to one group.
//  - attention: the ascending list of selected rows is cut into fixed segments of 128 rows. Every segment is accumulated from zero in steps of 16
//    rows, then folded in ascending order into (m, l, O). Small batches run the segments of a token side by side, large batches one after the
//    other in a single block; both execute the same fold (dsau_fold), so the bits agree.
#include "canon.hpp"
#include "dsa_batched_kernels.cuh"
#include "dsa_gpu_merge.cuh"

namespace nc422 {
using namespace canon;
static constexpr int DSAU_SEG = 128, DSAU_MAXSEG = DSA_TOPK / DSAU_SEG;

// grid (13, T), 128 threads
__global__ void dsau_quant_kernel(const __nv_bfloat16* __restrict__ k_all, const __nv_bfloat16* __restrict__ v_all, const __nv_bfloat16* __restrict__ iq_all, const __nv_bfloat16* __restrict__ ik_all,
                                  const DsaGrp* __restrict__ gs, const uint8_t* __restrict__ grp_of, uint8_t* __restrict__ iq_fp8, float* __restrict__ iq_sc, int rank) {
    const int bid = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const DsaGrp& g = gs[grp_of[t]]; const int pos = g.pos0 + t - g.t0, lp = pos >> 1;
    if ((pos & 1) != rank && bid < 5) return;
    float val;      // R10: no lower limit for the scale of index rows either, like the official code (until f2: 1e-10)
    if (bid < 2) val = __bfloat162float(k_all[static_cast<size_t>(t) * 256 + bid * 128 + tid]);
    else if (bid < 4) val = __bfloat162float(v_all[static_cast<size_t>(t) * 256 + (bid - 2) * 128 + tid]);
    else if (bid == 4) val = __bfloat162float(ik_all[static_cast<size_t>(t) * 128 + tid]);
    else val = __bfloat162float(iq_all[static_cast<size_t>(t) * 1024 + (bid - 5) * 128 + tid]);
    __shared__ float sm[4];
    const float am = cp2_warp_max(fabsf(val));
    if ((tid & 31) == 0) sm[tid >> 5] = am;
    __syncthreads();
    const float sc = cp2_ceil_pow2_scale(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])), 0.0f);
    const uint8_t q8 = cp2_f32_to_fp8(sc > 0.0f ? (val / sc) : 0.0f);
    if (bid < 4) {
        uint8_t* row = g.kv[lp >> CP2_LOCAL_SHIFT] + static_cast<size_t>(lp & CP2_LOCAL_MASK) * DSA_KV_ROW_BYTES;
        row[bid * 128 + tid] = q8;
        if (tid == 0) reinterpret_cast<float*>(row + 512)[bid] = sc;
    } else if (bid == 4) {
        uint8_t* row = g.idx[lp >> CP2_LOCAL_SHIFT] + static_cast<size_t>(lp & CP2_LOCAL_MASK) * DSA_IDX_ROW_BYTES;
        row[tid] = q8;
        if (tid == 0) *reinterpret_cast<float*>(row + 128) = sc;
    } else {
        iq_fp8[static_cast<size_t>(t) * 1024 + (bid - 5) * 128 + tid] = q8;
        if (tid == 0) iq_sc[static_cast<size_t>(t) * 8 + bid - 5] = sc;
    }
}

// tile: up to 32 queries of one group; nk = largest key count among them
struct DsaTile { int32_t q0, qn, nk, bf; uint8_t* const* idx; };      // bf: scores in BF16 (official mode)
// Official mode, as DeepGEMM's sm100_mqa_logits with BF16 sums: s[pair] = bf16(bf16(max(d, 0)) * w + s[pair]) for the head pairs (0 1) (4 5) and (2 3) (6 7), then two additions, each rounded. Scales are powers of two, so it does not
// matter that the one of the key comes last. hs[n][lane][j]: halves = first and second head of a pair, j: which of the two sums. p: d of the head before
__device__ __forceinline__ void dsau_bf_add(__nv_bfloat162 (&hs)[4][4][2], const float (&p)[4][4], const float (&d)[4][4], int j, float w0a, float w0b, float w1a, float w1b) {
    const __nv_bfloat162 W0 = __floats2bfloat162_rn(w0a, w0b), W1 = __floats2bfloat162_rn(w1a, w1b);
    #pragma unroll
    for (int n = 0; n < 4; n++)
        #pragma unroll
        for (int k = 0; k < 4; k++) hs[n][k][j] = __hfma2(__floats2bfloat162_rn(fmaxf(p[n][k], 0.0f), fmaxf(d[n][k], 0.0f)), k < 2 ? W0 : W1, hs[n][k][j]);
}
__device__ __forceinline__ float dsau_bf_sum(__nv_bfloat162 a, __nv_bfloat162 b) { const __nv_bfloat162 u = __hadd2(a, b); return __bfloat162float(__hadd(__low2bfloat16(u), __high2bfloat16(u))); }
static constexpr int DSAU_MAX_LOCAL = 262144;             // keys one round of the bitmap covers (512K global tokens): 32 KiB bitmap + 8 KiB histogram of shared memory. R10: longer contexts take several rounds
// Block = all heads of up to 32 queries, held once in shared memory; every warp then walks over its own tiles of 32 keys without any synchronisation.
// score = (sum over heads h = 0..7 of max(<q_h, key>, 0) * w_h) * key scale;  <q_h, key> = four m16n8k32 steps in ascending order.
// grid (key blocks of 256 * per keys, tiles), 256 threads
template <bool OF>      // official mode
__global__ __launch_bounds__(256, 2) void dsau_scores_kernel(const uint8_t* __restrict__ iq, const float* __restrict__ iq_sc, const __nv_bfloat16* __restrict__ iw, const DsaTile* __restrict__ tiles,
                                   const int32_t* __restrict__ q_t, const int32_t* __restrict__ q_nk, int per, int stride, float* __restrict__ scores) {
    const DsaTile& TL = tiles[blockIdx.y]; const int b0 = blockIdx.x * 256 * per, qn = TL.qn;
    if (b0 >= TL.nk) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, th = lane & 3;
    __shared__ __align__(16) uint32_t s_Q[8][32][36];         // 36: 8 rows x 4 words of a fragment lie in 32 different banks
    __shared__ float s_w[8][32]; __shared__ int32_t s_nk[32];
    for (int i = wid; i < qn * 8; i += 8) {                   // row i: head i % 8 of query i / 8
        const int q = i >> 3, h = i & 7, t = q_t[TL.q0 + q];
        s_Q[h][q][lane] = reinterpret_cast<const uint32_t*>(iq + static_cast<size_t>(t) * 1024 + h * 128)[lane];
        if (lane == 0) { s_w[h][q] = __bfloat162float(iw[static_cast<size_t>(t) * 8 + h]) * (1.0f / 32.0f) * iq_sc[static_cast<size_t>(t) * 8 + h]; if (h == 0) s_nk[q] = q_nk[TL.q0 + q]; }
    }
    __syncthreads();
    const int qa = g, qb = g + 8;                              // rows of this lane inside a half of 16 queries
    for (int it = 0; it < per; it++) {
        const int kb = b0 + (it * 8 + wid) * 32;
        if (kb >= TL.nk) break;
        uint32_t b[4][4][2]; float ks[4][2];
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            const int p = kb + n * 8 + g, p2 = kb + n * 8 + th * 2;
            const uint8_t* row = TL.idx[p >> CP2_LOCAL_SHIFT] + static_cast<size_t>(p & CP2_LOCAL_MASK) * DSA_IDX_ROW_BYTES;
            const uint8_t* r2 = TL.idx[p2 >> CP2_LOCAL_SHIFT] + static_cast<size_t>(p2 & CP2_LOCAL_MASK) * DSA_IDX_ROW_BYTES;
            const bool in = p < TL.nk;
            #pragma unroll
            for (int k = 0; k < 4; k++) { b[n][k][0] = in ? reinterpret_cast<const uint32_t*>(row)[k * 8 + th] : 0u; b[n][k][1] = in ? reinterpret_cast<const uint32_t*>(row)[k * 8 + 4 + th] : 0u; }
            ks[n][0] = p2 < TL.nk ? *reinterpret_cast<const float*>(r2 + 128) : 0.0f; ks[n][1] = p2 + 1 < TL.nk ? *reinterpret_cast<const float*>(r2 + DSA_IDX_ROW_BYTES + 128) : 0.0f;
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
            for (int h = 0; h < 8; h++) {
                float d[4][4];
                #pragma unroll
                for (int n = 0; n < 4; n++) d[n][0] = d[n][1] = d[n][2] = d[n][3] = 0.0f;
                const uint32_t *ra = s_Q[h][m * 16 + qa], *rb = s_Q[h][m * 16 + qb];
                const bool two = m * 16 + 8 < qn, one = m * 16 + qa < qn, twob = m * 16 + qb < qn;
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
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                const int q = m * 16 + (r ? qb : qa);
                if (q >= qn) continue;
                const int nk = s_nk[q]; float* o = scores + static_cast<size_t>(TL.q0 + q) * stride + kb + th * 2;
                #pragma unroll
                for (int n = 0; n < 4; n++) {
                    const int p = kb + n * 8 + th * 2; const float v0 = tot[n][r * 2] * ks[n][0], v1 = tot[n][r * 2 + 1] * ks[n][1];
                    if (p + 1 < nk) *reinterpret_cast<float2*>(o + n * 8) = make_float2(v0, v1); else if (p < nk) o[n * 8] = v0;
                }
            }
        }
    }
}


// R09: histogram of 2048 bins, 256 threads: f[0] = bin that holds the need-th largest entry, f[1] = its place inside the bin, f[2] = entries of the bin. The histogram holds at least need entries.
__device__ __forceinline__ void dsau_find_bin(const uint32_t* s_h, uint32_t* s_w, int need, int* f) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31; const uint32_t* h = s_h + tid * 8; uint32_t c = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) c += h[i];
    uint32_t inc = c;                                          // this thread and the ones above it in the warp
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const uint32_t v = __shfl_down_sync(0xffffffffu, inc, off); if (lane + off < 32) inc += v; }
    if (lane == 0) s_w[wid] = inc;
    __syncthreads();
    int above = static_cast<int>(inc - c);
    #pragma unroll
    for (int i = 1; i < 8; i++) if (i > wid) above += static_cast<int>(s_w[i]);
    if (above < need && above + static_cast<int>(c) >= need) { int nd = need - above, b = 7; while (static_cast<int>(h[b]) < nd) nd -= static_cast<int>(h[b--]); f[0] = tid * 8 + b; f[1] = nd; f[2] = static_cast<int>(h[b]); }
    __syncthreads();
}
// block.x = token t at global position pos_of[t]; row_of[t] = its candidate row in both RDMA slots, or -1 when n_pos <= DSA_TOPK. 256 threads.
__global__ void dsau_merge_kernel(const Cp2ScorePos* __restrict__ mine_all, const Cp2ScorePos* __restrict__ peer_all, const int32_t* __restrict__ pos_of, const int32_t* __restrict__ row_of, int rank,
                                     int32_t* __restrict__ ids_all, int32_t* __restrict__ n_sel_all) {
    const int t = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, n_pos = pos_of[t] + 1, rw = row_of[t];
    const int l0 = (n_pos + 1) / 2, l1 = n_pos / 2, n_local = rank == 0 ? l0 : l1;
    if (rw < 0) {                                           // short context: attend to everything
        int32_t* o = ids_all + static_cast<size_t>(t) * DSA_TOPK;
        for (int i = tid; i < n_local; i += 256) o[i] = i;
        if (tid == 0) n_sel_all[t] = n_local;
        return;
    }
    const int nm = min(n_local, DSA_TOPK), np = min(rank == 0 ? l1 : l0, DSA_TOPK);
    const Cp2ScorePos* mine = mine_all + static_cast<size_t>(rw) * DSA_TOPK;
    const Cp2ScorePos* peer = peer_all + static_cast<size_t>(rw) * DSA_TOPK;
    __shared__ uint32_t s_h[2048], s_bits[DSAU_MAX_LOCAL / 32], s_w[8], s_x[8];
    __shared__ int s_f[3];

    uint32_t om[8], op[8], lo = 0xffffffffu, hi = 0u; int gm[8], gp[8];                 // each thread owns 8 + 8 candidates
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int j = i * 256 + tid;
        gm[i] = gp[i] = -1; om[i] = op[i] = 0u;
        if (j < nm) { const Cp2ScorePos c = mine[j]; om[i] = gm_ord(c.score); gm[i] = c.global_pos; lo = min(lo, om[i]); hi = max(hi, om[i]); }
        if (j < np) { const Cp2ScorePos c = peer[j]; op[i] = gm_ord(c.score); gp[i] = c.global_pos; lo = min(lo, op[i]); hi = max(hi, op[i]); }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) { lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, off)); hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, off)); }
    if (lane == 0) { s_w[wid] = lo; s_x[wid] = hi; }
    uint64_t prefix = 0; int need = DSA_TOPK;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; i++) { lo = min(lo, s_w[i]); hi = max(hi, s_x[i]); }
    auto key = [lo](uint32_t o, int p) { return (static_cast<uint64_t>(o - lo) << 32) | (0xffffffffu - static_cast<uint32_t>(p)); };

    int s = 64 - __clz(hi - lo);                            // significant key bits = 32 + bits(hi - lo)
    uint64_t thr = 0;
    while (true) {
        const int s2 = max(0, s - 11); const uint32_t mask = (1u << (s - s2)) - 1u;
        for (int i = tid; i < 2048; i += 256) s_h[i] = 0u;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (gm[i] >= 0) { const uint64_t k = key(om[i], gm[i]); if ((s >= 64 ? 0 : (k >> s)) == prefix) atomicAdd(&s_h[static_cast<uint32_t>(k >> s2) & mask], 1u); }
            if (gp[i] >= 0) { const uint64_t k = key(op[i], gp[i]); if ((s >= 64 ? 0 : (k >> s)) == prefix) atomicAdd(&s_h[static_cast<uint32_t>(k >> s2) & mask], 1u); }
        }
        __syncthreads();
        dsau_find_bin(s_h, s_w, need, s_f);
        prefix = (prefix << (s - s2)) | static_cast<uint64_t>(s_f[0]); need = s_f[1]; thr = prefix << s2; const bool done = s_f[2] == need;
        __syncthreads();                                    // everyone has read the shared cells before the next round rewrites them
        s = s2;
        if (done) break;
    }

    int32_t* ids = ids_all + static_cast<size_t>(t) * DSA_TOPK; uint32_t done_sel = 0;
    for (int k0 = 0; k0 < n_local; k0 += DSAU_MAX_LOCAL) {       // keys k0 .. k0 + DSAU_MAX_LOCAL - 1, in ascending order
        const int nw = (min(n_local - k0, DSAU_MAX_LOCAL) + 31) >> 5;
        for (int i = tid; i < nw; i += 256) s_bits[i] = 0u;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; i++) if (gm[i] >= 0 && static_cast<uint32_t>((gm[i] >> 1) - k0) < static_cast<uint32_t>(DSAU_MAX_LOCAL) && key(om[i], gm[i]) >= thr) { const int k = (gm[i] >> 1) - k0; atomicOr(&s_bits[k >> 5], 1u << (k & 31)); }
        __syncthreads();
        const int per = (nw + 255) >> 8, w0 = min(nw, tid * per), w1 = min(nw, w0 + per);            // contiguous words -> ascending ids
        uint32_t c = 0;
        for (int w = w0; w < w1; w++) c += __popc(s_bits[w]);
        uint32_t inc = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) { const uint32_t v = __shfl_up_sync(0xffffffffu, inc, off); if (lane >= off) inc += v; }
        if (lane == 31) s_w[wid] = inc;
        __syncthreads();
        uint32_t o = done_sel + inc - c;
        #pragma unroll
        for (int i = 0; i < 8; i++) { if (i < wid) o += s_w[i]; done_sel += s_w[i]; }
        for (int w = w0; w < w1; w++) for (uint32_t b = s_bits[w]; b; b &= b - 1u) ids[o++] = k0 + w * 32 + __ffs(b) - 1;
        __syncthreads();                                         // everyone has read the shared cells before the next round rewrites them
    }
    if (tid == 0) n_sel_all[t] = static_cast<int>(done_sel);
}

struct SegAcc { float O[16][4]; float m0, m1, l0, l1; };
__device__ __forceinline__ void dsau_clear(SegAcc& a) {
    #pragma unroll
    for (int n = 0; n < 16; n++) a.O[n][0] = a.O[n][1] = a.O[n][2] = a.O[n][3] = 0.0f;
    a.m0 = a.m1 = -INFINITY; a.l0 = a.l1 = 0.0f;
}
// weight pair for folding segment (m) into the running value (M); m == -inf only for empty segments, which are never folded
__device__ __forceinline__ void dsau_w(float& M, float m, float& a, float& b) {
    const float n = fmaxf(M, m); a = M == -INFINITY ? 0.0f : expf(M - n); b = expf(m - n); M = n;
}
__device__ __forceinline__ float dsau_mix(float A, float a, float B, float b) { return fmaf(B, b, A * a); }

// Queries [T][16][256] and results [T][16][258] of heads 0-15 (h[0]) and 16-31 (h[1]); st: values from one token to the next. One buffer for all 32 heads: h[1] = h[0] + 16 heads, st = 32 heads.
struct MqaQ { const __nv_bfloat16* h[2]; int st; __device__ __forceinline__ const __nv_bfloat16* at(int t, int k) const { return h[k >> 4] + static_cast<size_t>(t) * st + (k & 15) * 256; } };
struct MqaO { float* h[2]; int st; __device__ __forceinline__ float* at(int t, int k) const { return h[k >> 4] + static_cast<size_t>(t) * st + (k & 15) * 258; } };
// PAR: grid (T, DSAU_MAXSEG), one segment per block, result to seg_oml [T][MAXSEG][32][258]; else grid (T, 1), folded result to oml [T][32][258].
template <bool PAR, bool OF>
__global__ void dsau_mqa_kernel(const MqaQ Q, const DsaGrp* __restrict__ gs, const uint8_t* __restrict__ grp_of,
                                const int32_t* __restrict__ ids_all, const int32_t* __restrict__ nsel_all, float* __restrict__ oml) {
    const int t = blockIdx.x, n_sel = nsel_all[t], tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, th = lane & 3, wh = wid >> 1, wd = wid & 1;
    const int seg0 = PAR ? static_cast<int>(blockIdx.y) : 0, n_seg = (n_sel + DSAU_SEG - 1) / DSAU_SEG;
    float* out = oml + (PAR ? static_cast<size_t>(t) * DSAU_MAXSEG + seg0 : static_cast<size_t>(t)) * 32 * 258;
    if (seg0 >= n_seg) {
        if (!PAR) for (int i = tid; i < 32 * 258; i += 128) out[i] = (i % 258 == 256) ? -INFINITY : 0.0f;
        return;
    }
    const DsaGrp& G = gs[grp_of[t]];
    __shared__ __nv_bfloat16 s_Q[32][264], s_K[16][264], s_V[256][24], s_P[32][16];
    __shared__ float s_m[32][2], s_l[32][2];
    #pragma unroll
    for (int r = 0; r < 8; r++) { const int h = wid * 8 + r; *reinterpret_cast<uint4*>(&s_Q[h][lane * 8]) = *reinterpret_cast<const uint4*>(Q.at(t, h) + lane * 8); }
    const int32_t* ids = ids_all + static_cast<size_t>(t) * DSA_TOPK;
    const int doff = lane * 8, half = lane >> 4, h0 = wh * 16 + g, h1 = h0 + 8, kr = wd * 8 + g, kc0 = kr - g + th * 2, kc1 = kc0 + 1;
    SegAcc R, A;
    if (!PAR) dsau_clear(R);
    for (int seg = seg0; seg < (PAR ? seg0 + 1 : n_seg); seg++) {
        dsau_clear(A);
        const int je = min(n_sel, (seg + 1) * DSAU_SEG);
        for (int jb = seg * DSAU_SEG; jb < je; jb += 16) {
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                const int kl = wid * 4 + r, j = jb + kl;
                alignas(16) __nv_bfloat16 kb[8], vb[8];
                if (j < je) {
                    const int lid = ids[j];
                    const uint8_t* row = G.kv[lid >> CP2_LOCAL_SHIFT] + static_cast<size_t>(lid & CP2_LOCAL_MASK) * DSA_KV_ROW_BYTES;
                    const float *sc = reinterpret_cast<const float*>(row + 512), ks = sc[half], vs = sc[2 + half];
                    const uint2 k8 = *reinterpret_cast<const uint2*>(row + doff), v8 = *reinterpret_cast<const uint2*>(row + 256 + doff);
                    dequant_fp8x4_to_bf16x4(k8.x, ks, kb); dequant_fp8x4_to_bf16x4(k8.y, ks, kb + 4);
                    dequant_fp8x4_to_bf16x4(v8.x, vs, vb); dequant_fp8x4_to_bf16x4(v8.y, vs, vb + 4);
                } else {
                    *reinterpret_cast<uint4*>(kb) = make_uint4(0u, 0u, 0u, 0u); *reinterpret_cast<uint4*>(vb) = make_uint4(0u, 0u, 0u, 0u);
                }
                *reinterpret_cast<uint4*>(&s_K[kl][doff]) = *reinterpret_cast<const uint4*>(kb);
                #pragma unroll
                for (int e = 0; e < 8; e++) s_V[doff + e][kl] = vb[e];
            }
            __syncthreads();
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dk = 0; dk < 256; dk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[h0][dk + th * 2]), a1 = *reinterpret_cast<const uint32_t*>(&s_Q[h1][dk + th * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[h0][dk + 8 + th * 2]), a3 = *reinterpret_cast<const uint32_t*>(&s_Q[h1][dk + 8 + th * 2]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[kr][dk + th * 2]), b1 = *reinterpret_cast<const uint32_t*>(&s_K[kr][dk + 8 + th * 2]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                             : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const bool v0 = jb + kc0 < je, v1 = jb + kc1 < je;
            s[0] = v0 ? s[0] * (1.0f / 16.0f) : -INFINITY; s[1] = v1 ? s[1] * (1.0f / 16.0f) : -INFINITY;
            s[2] = v0 ? s[2] * (1.0f / 16.0f) : -INFINITY; s[3] = v1 ? s[3] * (1.0f / 16.0f) : -INFINITY;
            float x0 = fmaxf(s[0], s[1]), x1 = fmaxf(s[2], s[3]);
            #pragma unroll
            for (int o = 1; o < 4; o <<= 1) { x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, o)); x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, o)); }
            if (th == 0) { s_m[h0][wd] = x0; s_m[h1][wd] = x1; }
            __syncthreads();
            const float n0 = fmaxf(A.m0, fmaxf(s_m[h0][0], s_m[h0][1])), n1 = fmaxf(A.m1, fmaxf(s_m[h1][0], s_m[h1][1]));
            const float p0 = v0 ? expf(s[0] - n0) : 0.0f, p1 = v1 ? expf(s[1] - n0) : 0.0f, p2 = v0 ? expf(s[2] - n1) : 0.0f, p3 = v1 ? expf(s[3] - n1) : 0.0f;
            const __nv_bfloat16 b0 = __float2bfloat16(p0), b1 = __float2bfloat16(p1), b2 = __float2bfloat16(p2), b3 = __float2bfloat16(p3);
            s_P[h0][kc0] = b0; s_P[h0][kc1] = b1; s_P[h1][kc0] = b2; s_P[h1][kc1] = b3;
            // the denominator uses the same rounded weights as the numerator, so the weights sum to one exactly as applied
            float y0 = OF ? p0 + p1 : __bfloat162float(b0) + __bfloat162float(b1), y1 = OF ? p2 + p3 : __bfloat162float(b2) + __bfloat162float(b3);      // R10, official mode: the weights before rounding, as vLLM's sparse_mqa_triton.py
            #pragma unroll
            for (int o = 1; o < 4; o <<= 1) { y0 += __shfl_xor_sync(0xffffffffu, y0, o); y1 += __shfl_xor_sync(0xffffffffu, y1, o); }
            if (th == 0) { s_l[h0][wd] = y0; s_l[h1][wd] = y1; }
            const float a0 = A.m0 == -INFINITY ? 0.0f : expf(A.m0 - n0), a1 = A.m1 == -INFINITY ? 0.0f : expf(A.m1 - n1);
            #pragma unroll
            for (int n = 0; n < 16; n++) { A.O[n][0] *= a0; A.O[n][1] *= a0; A.O[n][2] *= a1; A.O[n][3] *= a1; }
            __syncthreads();
            A.l0 = fmaf(A.l0, a0, s_l[h0][0] + s_l[h0][1]); A.l1 = fmaf(A.l1, a1, s_l[h1][0] + s_l[h1][1]); A.m0 = n0; A.m1 = n1;
            const uint32_t q0 = *reinterpret_cast<const uint32_t*>(&s_P[h0][th * 2]), q1 = *reinterpret_cast<const uint32_t*>(&s_P[h1][th * 2]);
            const uint32_t q2 = *reinterpret_cast<const uint32_t*>(&s_P[h0][8 + th * 2]), q3 = *reinterpret_cast<const uint32_t*>(&s_P[h1][8 + th * 2]);
            #pragma unroll
            for (int n = 0; n < 16; n++) {
                const int dc = wd * 128 + n * 8 + g;
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&s_V[dc][th * 2]), u1 = *reinterpret_cast<const uint32_t*>(&s_V[dc][8 + th * 2]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                             : "+f"(A.O[n][0]), "+f"(A.O[n][1]), "+f"(A.O[n][2]), "+f"(A.O[n][3]) : "r"(q0), "r"(q1), "r"(q2), "r"(q3), "r"(u0), "r"(u1));
            }
            __syncthreads();
        }
        if (!PAR) {
            float a, b, c, d;
            dsau_w(R.m0, A.m0, a, b); dsau_w(R.m1, A.m1, c, d);
            R.l0 = dsau_mix(R.l0, a, A.l0, b); R.l1 = dsau_mix(R.l1, c, A.l1, d);
            #pragma unroll
            for (int n = 0; n < 16; n++) {
                R.O[n][0] = dsau_mix(R.O[n][0], a, A.O[n][0], b); R.O[n][1] = dsau_mix(R.O[n][1], a, A.O[n][1], b);
                R.O[n][2] = dsau_mix(R.O[n][2], c, A.O[n][2], d); R.O[n][3] = dsau_mix(R.O[n][3], c, A.O[n][3], d);
            }
        }
    }
    const SegAcc& F = PAR ? A : R;
    #pragma unroll
    for (int n = 0; n < 16; n++) {
        const int c0 = wd * 128 + n * 8 + th * 2;
        out[h0 * 258 + c0] = F.O[n][0]; out[h0 * 258 + c0 + 1] = F.O[n][1]; out[h1 * 258 + c0] = F.O[n][2]; out[h1 * 258 + c0 + 1] = F.O[n][3];
    }
    if (wd == 0 && th == 0) { out[h0 * 258 + 256] = F.m0; out[h0 * 258 + 257] = F.l0; out[h1 * 258 + 256] = F.m1; out[h1 * 258 + 257] = F.l1; }
}
// grid (T, 32), 256 threads: same fold as above, reading the segments from memory
__global__ void dsau_fold_kernel(const float* __restrict__ seg_oml, const int32_t* __restrict__ nsel, const MqaO oml) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x, n_seg = (nsel[t] + DSAU_SEG - 1) / DSAU_SEG;
    float M = -INFINITY, L = 0.0f, O = 0.0f;
    for (int s = 0; s < n_seg; s++) {
        const float* p = seg_oml + ((static_cast<size_t>(t) * DSAU_MAXSEG + s) * 32 + h) * 258; float a, b;
        dsau_w(M, __ldg(p + 256), a, b); L = dsau_mix(L, a, __ldg(p + 257), b); O = dsau_mix(O, a, __ldg(p + d), b);
    }
    float* o = oml.at(t, h);
    o[d] = O;
    if (d == 0) { o[256] = M; o[257] = L; }
}
// Attention for large batches: the arithmetic of dsau_mqa_kernel<false>, but four segments of a token are computed side by side by four teams of four warps. Each team folds its
// segments into the result in global memory when the segment before has been folded, so the order of all sums is the same. grid (T), 512 threads
struct TeamAcc { float O[16][4]; float m0, m1, l0, l1; };
__device__ __forceinline__ void mqa_dq(uint2 q, float sc, uint32_t o[4]) {             // 8 FP8 values times a power of two -> 8 bf16 values (exact)
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const uint32_t w = i ? q.y : q.x;
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            const __half2 h(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(j ? w >> 16 : w & 0xffffu), __NV_E4M3)); const float2 f = __half22float2(h);
            o[i * 2 + j] = (__float_as_uint(f.x * sc) >> 16) | (__float_as_uint(f.y * sc) & 0xffff0000u);
        }
    }
}
template <bool OF>
__global__ __launch_bounds__(512, 1) void dsau_mqa4_kernel(const MqaQ Q, const DsaGrp* __restrict__ gs, const uint8_t* __restrict__ grp_of,
                                const int32_t* __restrict__ ids_all, const int32_t* __restrict__ nsel_all, const MqaO oml) {
    constexpr int TM = 4;
    const int t = blockIdx.x, n_sel = nsel_all[t], tid = threadIdx.x, team = tid >> 7, wid = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, th = lane & 3, wh = wid >> 1, wd = wid & 1;
    const int n_seg = (n_sel + DSAU_SEG - 1) / DSAU_SEG;
    if (n_seg == 0) { for (int i = tid; i < 32 * 258; i += 512) oml.at(t, i / 258)[i % 258] = (i % 258 == 256) ? -INFINITY : 0.0f; return; }
    const DsaGrp& G = gs[grp_of[t]];
    __shared__ __align__(16) __nv_bfloat16 s_Q[32][264], s_Kt[TM][16][264], s_Pt[TM][32][24]; __shared__ __align__(16) uint32_t s_Vt[TM][8][264];       // V: [pair of rows][column]; no two lanes of a warp share a bank
    __shared__ float s_mt[TM][32][2], s_lt[TM][32][2]; __shared__ volatile int s_done;           // segments folded by all four warps, times 4
    auto s_K = s_Kt[team]; auto s_V = s_Vt[team]; auto s_P = s_Pt[team]; auto s_m = s_mt[team]; auto s_l = s_lt[team];
    auto bar = [&] { switch (team) { case 0: asm volatile("bar.sync 1, 128;"); break; case 1: asm volatile("bar.sync 2, 128;"); break; case 2: asm volatile("bar.sync 3, 128;"); break; default: asm volatile("bar.sync 4, 128;"); } };
    #pragma unroll
    for (int r = 0; r < 2; r++) { const int h = (tid >> 5) * 2 + r; *reinterpret_cast<uint4*>(&s_Q[h][lane * 8]) = *reinterpret_cast<const uint4*>(Q.at(t, h) + lane * 8); }
    if (tid == 0) s_done = 0;
    __syncthreads();
    const int32_t* ids = ids_all + static_cast<size_t>(t) * DSA_TOPK;
    const int doff = lane * 8, half = lane >> 4, h0 = wh * 16 + g, h1 = h0 + 8, kr = wd * 8 + g, kc0 = kr - g + th * 2, kc1 = kc0 + 1;
    TeamAcc A;
    for (int seg = team; seg < n_seg; seg += TM) {
        #pragma unroll
        for (int n = 0; n < 16; n++) A.O[n][0] = A.O[n][1] = A.O[n][2] = A.O[n][3] = 0.0f;
        A.m0 = A.m1 = -INFINITY; A.l0 = A.l1 = 0.0f;
        const int je = min(n_sel, (seg + 1) * DSAU_SEG);
        for (int jb = seg * DSAU_SEG; jb < je; jb += 16) {
            #pragma unroll
            for (int r2 = 0; r2 < 2; r2++) {
                uint32_t vb[2][4];
                #pragma unroll
                for (int o = 0; o < 2; o++) {
                    const int kl = wid * 4 + r2 * 2 + o, j = jb + kl; uint32_t kb[4] = {0u, 0u, 0u, 0u}; vb[o][0] = vb[o][1] = vb[o][2] = vb[o][3] = 0u;
                    if (j < je) {
                        const int lid = ids[j];
                        const uint8_t* row = G.kv[lid >> CP2_LOCAL_SHIFT] + static_cast<size_t>(lid & CP2_LOCAL_MASK) * DSA_KV_ROW_BYTES;
                        const float *sc = reinterpret_cast<const float*>(row + 512);
                        mqa_dq(*reinterpret_cast<const uint2*>(row + doff), sc[half], kb); mqa_dq(*reinterpret_cast<const uint2*>(row + 256 + doff), sc[2 + half], vb[o]);
                    }
                    *reinterpret_cast<uint4*>(&s_K[kl][doff]) = make_uint4(kb[0], kb[1], kb[2], kb[3]);
                }
                uint4* pv = reinterpret_cast<uint4*>(&s_V[wid * 2 + r2][doff]);
                auto lo = [](uint32_t a, uint32_t b) { return (a & 0xffffu) | (b << 16); }; auto hi = [](uint32_t a, uint32_t b) { return (a >> 16) | (b & 0xffff0000u); };
                pv[0] = make_uint4(lo(vb[0][0], vb[1][0]), hi(vb[0][0], vb[1][0]), lo(vb[0][1], vb[1][1]), hi(vb[0][1], vb[1][1]));
                pv[1] = make_uint4(lo(vb[0][2], vb[1][2]), hi(vb[0][2], vb[1][2]), lo(vb[0][3], vb[1][3]), hi(vb[0][3], vb[1][3]));
            }
            bar();
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dk = 0; dk < 256; dk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[h0][dk + th * 2]), a1 = *reinterpret_cast<const uint32_t*>(&s_Q[h1][dk + th * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[h0][dk + 8 + th * 2]), a3 = *reinterpret_cast<const uint32_t*>(&s_Q[h1][dk + 8 + th * 2]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[kr][dk + th * 2]), b1 = *reinterpret_cast<const uint32_t*>(&s_K[kr][dk + 8 + th * 2]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                             : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const bool v0 = jb + kc0 < je, v1 = jb + kc1 < je;
            s[0] = v0 ? s[0] * (1.0f / 16.0f) : -INFINITY; s[1] = v1 ? s[1] * (1.0f / 16.0f) : -INFINITY;
            s[2] = v0 ? s[2] * (1.0f / 16.0f) : -INFINITY; s[3] = v1 ? s[3] * (1.0f / 16.0f) : -INFINITY;
            float x0 = fmaxf(s[0], s[1]), x1 = fmaxf(s[2], s[3]);
            #pragma unroll
            for (int o = 1; o < 4; o <<= 1) { x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, o)); x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, o)); }
            if (th == 0) { s_m[h0][wd] = x0; s_m[h1][wd] = x1; }
            bar();
            const float n0 = fmaxf(A.m0, fmaxf(s_m[h0][0], s_m[h0][1])), n1 = fmaxf(A.m1, fmaxf(s_m[h1][0], s_m[h1][1]));
            const float p0 = v0 ? expf(s[0] - n0) : 0.0f, p1 = v1 ? expf(s[1] - n0) : 0.0f, p2 = v0 ? expf(s[2] - n1) : 0.0f, p3 = v1 ? expf(s[3] - n1) : 0.0f;
            const __nv_bfloat16 b0 = __float2bfloat16(p0), b1 = __float2bfloat16(p1), b2 = __float2bfloat16(p2), b3 = __float2bfloat16(p3);
            s_P[h0][kc0] = b0; s_P[h0][kc1] = b1; s_P[h1][kc0] = b2; s_P[h1][kc1] = b3;
            // the denominator uses the same rounded weights as the numerator, so the weights sum to one exactly as applied
            float y0 = OF ? p0 + p1 : __bfloat162float(b0) + __bfloat162float(b1), y1 = OF ? p2 + p3 : __bfloat162float(b2) + __bfloat162float(b3);      // R10, official mode: the weights before rounding, as vLLM's sparse_mqa_triton.py
            #pragma unroll
            for (int o = 1; o < 4; o <<= 1) { y0 += __shfl_xor_sync(0xffffffffu, y0, o); y1 += __shfl_xor_sync(0xffffffffu, y1, o); }
            if (th == 0) { s_l[h0][wd] = y0; s_l[h1][wd] = y1; }
            const float a0 = A.m0 == -INFINITY ? 0.0f : expf(A.m0 - n0), a1 = A.m1 == -INFINITY ? 0.0f : expf(A.m1 - n1);
            #pragma unroll
            for (int n = 0; n < 16; n++) { A.O[n][0] *= a0; A.O[n][1] *= a0; A.O[n][2] *= a1; A.O[n][3] *= a1; }
            bar();
            A.l0 = fmaf(A.l0, a0, s_l[h0][0] + s_l[h0][1]); A.l1 = fmaf(A.l1, a1, s_l[h1][0] + s_l[h1][1]); A.m0 = n0; A.m1 = n1;
            const uint32_t q0 = *reinterpret_cast<const uint32_t*>(&s_P[h0][th * 2]), q1 = *reinterpret_cast<const uint32_t*>(&s_P[h1][th * 2]);
            const uint32_t q2 = *reinterpret_cast<const uint32_t*>(&s_P[h0][8 + th * 2]), q3 = *reinterpret_cast<const uint32_t*>(&s_P[h1][8 + th * 2]);
            #pragma unroll
            for (int n = 0; n < 16; n++) {
                const int dc = wd * 128 + n * 8 + g;
                const uint32_t u0 = s_V[th][dc], u1 = s_V[4 + th][dc];
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                             : "+f"(A.O[n][0]), "+f"(A.O[n][1]), "+f"(A.O[n][2]), "+f"(A.O[n][3]) : "r"(q0), "r"(q1), "r"(q2), "r"(q3), "r"(u0), "r"(u1));
            }
            bar();
        }
        // fold in ascending order of the segments
        while (!__all_sync(0xffffffffu, s_done >= seg * 4)) {}
        __threadfence_block();
        float *r0 = oml.at(t, h0), *r1 = oml.at(t, h1); float M0 = -INFINITY, M1 = -INFINITY, L0 = 0.0f, L1 = 0.0f, a, b, c, d;
        if (seg) { M0 = r0[256]; L0 = r0[257]; M1 = r1[256]; L1 = r1[257]; __syncwarp(); }
        bar();                                                   // the other warp has read the maxima, too
        dsau_w(M0, A.m0, a, b); dsau_w(M1, A.m1, c, d); L0 = dsau_mix(L0, a, A.l0, b); L1 = dsau_mix(L1, c, A.l1, d);
        #pragma unroll
        for (int n = 0; n < 16; n++) {
            float2 *p = reinterpret_cast<float2*>(r0 + wd * 128 + n * 8 + th * 2), *q = reinterpret_cast<float2*>(r1 + wd * 128 + n * 8 + th * 2); const float2 z = make_float2(0.0f, 0.0f), e = seg ? *p : z, f = seg ? *q : z;
            *p = make_float2(dsau_mix(e.x, a, A.O[n][0], b), dsau_mix(e.y, a, A.O[n][1], b)); *q = make_float2(dsau_mix(f.x, c, A.O[n][2], d), dsau_mix(f.y, c, A.O[n][3], d));
        }
        if (wd == 0 && th == 0) { r0[256] = M0; r0[257] = L0; r1[256] = M1; r1[257] = L1; }
        __syncwarp(); __threadfence_block();
        if (lane == 0) atomicAdd(const_cast<int*>(&s_done), 1);
    }
}
static constexpr int DSAU_PAR_T = 24;      // up to this many tokens the segments run side by side (buffer: 24 x 16 x 32 x 258 floats = 12.1 MiB)
template <bool OF>
static void gpu_dsau_mqa_of(const MqaQ& Q, const DsaGrp* gs, const uint8_t* grp_of, const int32_t* ids, const int32_t* nsel, float* seg_oml, const MqaO& oml, int T, int force, cudaStream_t st) {
    if (force == 1 || (force == 0 && T <= DSAU_PAR_T)) {
        dsau_mqa_kernel<true, OF><<<dim3(T, DSAU_MAXSEG), 128, 0, st>>>(Q, gs, grp_of, ids, nsel, seg_oml);
        dsau_fold_kernel<<<dim3(T, 32), 256, 0, st>>>(seg_oml, nsel, oml);
    } else dsau_mqa4_kernel<OF><<<T, 512, 0, st>>>(Q, gs, grp_of, ids, nsel, oml);
}
static void gpu_dsau_mqa(const MqaQ& Q, const DsaGrp* gs, const uint8_t* grp_of, const int32_t* ids, const int32_t* nsel, float* seg_oml, const MqaO& oml, int T, int force = 0, cudaStream_t st = mst::main_st) {
    if (canon::calc_mode & CM_DENOM) gpu_dsau_mqa_of<true>(Q, gs, grp_of, ids, nsel, seg_oml, oml, T, force, st); else gpu_dsau_mqa_of<false>(Q, gs, grp_of, ids, nsel, seg_oml, oml, T, force, st);
}
}  // namespace nc422
