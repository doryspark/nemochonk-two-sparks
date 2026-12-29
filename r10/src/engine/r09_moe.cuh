#pragma once
// R09: expert kernels for 128 tokens per job (long prompts). Work copy; mx_bench.cu compares them bit for bit with can_w1x_kernel / can_w2x_kernel.
#include "canon_moe.cuh"
namespace nc422 {
using namespace canon;
#ifdef MXA_SLEEP
#define MX_WAIT __nanosleep(MXA_SLEEP)
#else
#define MX_WAIT {}
#endif
#ifdef MXA_SAMEW
#define MXR(r) ((r) & 3)
#else
#define MXR(r) (r)
#endif
#ifdef MXA_SAMEB
#define MXRB(r) ((r) & 3)
#else
#define MXRB(r) (r)
#endif
#ifdef MX_LOOPCLK
#define MXT_BEGIN long long tw_[3] = {0, 0, 0}, ta_ = clock64(), tb_
#define MXT(i) do { tb_ = clock64(); tw_[i] += tb_ - ta_; ta_ = tb_; } while (0)
#else
#define MXT_BEGIN
#define MXT(i)
#endif
#ifdef MX_CLK
__device__ long long mx_clk[4096 * 8];
#define MX_BEGIN long long ck_[6]; ck_[0] = clock64()
#define MX_(i) ck_[i] = clock64()
#define MX_END do { if (threadIdx.x == 0) { long long* o_ = mx_clk + (blockIdx.y * gridDim.x + blockIdx.x) * 8; for (int i_ = 0; i_ < 6; i_++) o_[i_] = ck_[i_]; unsigned sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); o_[6] = sm_; o_[7] = 1; } } while (0)
#else
#define MX_BEGIN
#define MX_(i)
#define MX_END
#endif
template <int NT>
__global__ __launch_bounds__(512, 1) void mx_w1_kernel(const CanJob* __restrict__ jobs, int n_jobs, const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf,
                                                         uint8_t* __restrict__ he, uint8_t* __restrict__ hs, uint32_t* __restrict__ um) {
    constexpr int BN = NT * 8, KS = 4, ROUNDS = 48 / KS, TR = 64, LD = CAN_TROWS + 4, XW = 4 * KS * BN * 8, VW = 2 * TR * LD, NP = KS * BN * 2 / 512;
    static_assert(NP >= 1 && NP * 512 == KS * BN * 2 && BN % TR == 0, "shape");
    const int jb = blockIdx.y; MX_BEGIN;
    if (jb >= n_jobs) return;
    const CanJob& J = jobs[jb]; const int tl0 = blockIdx.x * 2;
    if (tl0 >= J.n_tiles) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, K = J.K, half = wid >> 3, w8 = wid & 7, r16 = w8 * 16;
    __shared__ uint2 s_mr[2][CAN_TGRP]; __shared__ uint32_t s_used[2][CAN_TGRP]; __shared__ int s_id[BN]; __shared__ volatile int s_prog[16];
    __shared__ __align__(16) uint32_t s_buf[XW > VW ? XW : VW]; __shared__ __align__(16) uint32_t s_sf[BN][12];
    const bool have = tl0 + half < J.n_tiles; const int g0 = have ? J.tile[tl0 + half] : 0, ng = have ? J.tile[tl0 + half + 1] - g0 : 0;
    { const int h = (tid >> 4) & 1, i = tid & 15; if (tid < 32) { const bool on = tl0 + h < J.n_tiles && i < J.tile[tl0 + h + 1] - J.tile[tl0 + h]; s_mr[h][i] = on ? __ldg(reinterpret_cast<const uint2*>(J.meta) + J.tile[tl0 + h] + i) : make_uint2(0u, 0x7fffffffu); s_used[h][i] = 0u; } }
    if (tid < BN) s_id[tid] = tid < K ? J.ids[tid] : -1;
    if (lane == 0) s_prog[wid] = -1;
    __syncthreads();
    for (int i = tid; i < BN * 3; i += 512) { const int c = i / 3, p = i % 3, id = s_id[c]; can_async16(&s_sf[c][p * 4], x_sf + static_cast<size_t>(id < 0 ? 0 : id) * 48 + p * 16, id >= 0); }
    const uint2* mrs = s_mr[half]; const uint32_t base = mrs[0].y; const int na = have ? static_cast<int>(mrs[ng - 1].y - base) + __popc(mrs[ng - 1].x) : 0;
    auto find = [&](int r) {
        if (r >= na) return -1;
        int lo = 0;
        #pragma unroll
        for (int w = 8; w > 0; w >>= 1) if (lo + w < ng && static_cast<int>(mrs[lo + w].y - base) <= r) lo += w;
        return (g0 + lo) * 32 + can_nth(mrs[lo].x, r - static_cast<int>(mrs[lo].y - base));
    };
    const int n0 = find(r16 + g), n1 = find(r16 + g + 8); const bool l0 = n0 >= 0, l1 = n1 >= 0, any = r16 < na;
    // inputs: every thread copies NP pieces of 16 bytes per stage: [stage][ks][half of 32][token][4 words]
    const uint8_t* xp[NP]; uint32_t xd[NP]; bool xo[NP];
    #pragma unroll
    for (int i = 0; i < NP; i++) {
        const int idx = tid + i * 512, tk = idx >> 3, sub = idx & 1, ks = (idx >> 1) & 3, id = s_id[tk];
        xo[i] = id >= 0; xp[i] = x_q + static_cast<size_t>(id < 0 ? 0 : id) * MOE_LATENT + ks * 32 + sub * 16;
        xd[i] = static_cast<uint32_t>(__cvta_generic_to_shared(&s_buf[(ks * BN * 2 + tk * 2 + sub) * 4]));
    }
    auto issue = [&](int r) {
        if (r < ROUNDS) {
            #pragma unroll
            for (int i = 0; i < NP; i++) asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(xd[i] + (r & 3) * (KS * BN * 32)), "l"(xp[i] + r * (KS * 32)), "r"(xo[i] ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    const int p0 = J.save ? static_cast<int>(base) + r16 + g : n0, p1 = J.save ? static_cast<int>(base) + r16 + g + 8 : n1;      // place of the row in memory
    const uint8_t *w0 = J.w1 + static_cast<size_t>(l0 ? p0 : 0) * 768 + t * 16, *w1 = J.w1 + static_cast<size_t>(l1 ? p1 : 0) * 768 + t * 16;
    const int nr = t == 0 ? (l0 ? p0 : -1) : t == 1 ? (l1 ? p1 : -1) : -1;               // lanes 0 and 1 of a group carry the scales of its two rows
    uint32_t sc[3] = {0u, 0u, 0u}, sb = 0u; const uint8_t* sx = nullptr;
    if (nr >= 0) {
        sb = __ldg(J.s1 + nr); const uint32_t* q = reinterpret_cast<const uint32_t*>(J.s1 + J.nb + static_cast<size_t>(nr) * 12);
        sc[0] = __ldg(q); sc[1] = __ldg(q + 1); sc[2] = __ldg(q + 2);
        if (sb == 0x80u) sx = J.s1 + J.p1 + static_cast<size_t>(sc[0]) * 48;
        sb *= 0x01010101u;
    }
    const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
    auto lw = [&](int r, uint4& a, uint4& b) { a = l0 ? __ldg(reinterpret_cast<const uint4*>(w0 + r * 64)) : zz; b = l1 ? __ldg(reinterpret_cast<const uint4*>(w1 + r * 64)) : zz; };
    auto pf = [&](int r) { if (l0) asm volatile("prefetch.global.L1 [%0];" :: "l"(w0 + r * 64)); if (l1) asm volatile("prefetch.global.L1 [%0];" :: "l"(w1 + r * 64)); };
    MX_(1); if (any) { pf(0); pf(2); }
    issue(0); issue(1); asm volatile("cp.async.wait_all;"); __syncthreads();
    MX_(2);
    for (int r = 0; r < ROUNDS; r++) {
        while (!__all_sync(0xffffffffu, s_prog[lane & 15] >= r - 1)) MX_WAIT;       // everyone has begun stage r - 1: stage r has arrived and the buffer of stage r - 2 is free
        __threadfence_block();
        issue(r + 2);
        if (any && !(r & 1) && r + 4 < ROUNDS) pf(r + 4);
        uint4 v0 = zz, v1 = zz; if (any) lw(r, v0, v1);
        asm volatile("cp.async.wait_group 1;"); __syncwarp(); __threadfence_block();
        if (lane == 0) s_prog[wid] = r;
        if (any) {
            const uint32_t sf4 = sx ? __ldg(reinterpret_cast<const uint32_t*>(sx + r * KS)) : sb + can_steps((sc[r >> 2] >> ((r & 3) * 8)) & 0xffu);
            // lane ks of a group holds 32 weights of step ks; lane t needs two half words of every step
            auto pick = [](const uint4& v, int d) { const uint32_t a = d & 1 ? v.y : v.x, b = d & 1 ? v.w : v.z; return d & 2 ? b : a; };
            uint32_t xf[NT];
            #pragma unroll
            for (int n = 0; n < NT; n++) xf[n] = s_sf[n * 8 + g][r];
            uint32_t m0[4], m1[4];                               // from lane t ^ d
            m0[0] = pick(v0, t); m1[0] = pick(v1, t);
            #pragma unroll
            for (int d = 1; d < 4; d++) { m0[d] = __shfl_sync(0xffffffffu, pick(v0, t ^ d), lane ^ d); m1[d] = __shfl_sync(0xffffffffu, pick(v1, t ^ d), lane ^ d); }
            #pragma unroll
            for (int ks = 0; ks < KS; ks++) {
                const int d = ks ^ t; const uint32_t p = d == 0 ? m0[0] : d == 1 ? m0[1] : d == 2 ? m0[2] : m0[3], q = d == 0 ? m1[0] : d == 1 ? m1[1] : d == 2 ? m1[2] : m1[3];
                const uint32_t a0 = nat_unpack4(p & 0xffffu), a1 = nat_unpack4(q & 0xffffu), a2 = nat_unpack4(p >> 16), a3 = nat_unpack4(q >> 16), sfa = (sf4 >> (ks * 8)) & 0xffu;
                const uint2* x = reinterpret_cast<const uint2*>(s_buf + ((r & 3) * KS + ks) * 8 * BN) + g * 4 + t;
                #pragma unroll
                for (int n = 0; n < NT; n++) { const uint2 xx = x[n * 32];
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                                 : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(xx.x), "r"(xx.y), "r"(sfa), "r"((xf[n] >> (ks * 8)) & 0xffu)); }
            }
        }
    }
    MX_(3); __syncthreads(); MX_(4);
    // activations and scales, TR tokens at a time
    float* s_v = reinterpret_cast<float*>(s_buf) + half * TR * LD;
    #pragma unroll
    for (int m = 0; m < BN / TR; m++) {
        const int c0 = m * TR;
        if (c0 >= K) break;
        #pragma unroll
        for (int n = 0; n < TR / 8; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const float a = acc[m * (TR / 8) + n][i], v = fmaxf(0.0f, 16.0f * tanhf(a * (1.0f / 16.0f)));
                s_v[(n * 8 + t * 2 + (i & 1)) * LD + r16 + g + (i < 2 ? 0 : 8)] = v * v;
            }
        __syncthreads();
        for (int q = 0; q < ng; q++) {
            const uint2 mr = mrs[q]; const bool on = (mr.x >> lane) & 1u; const float* pv = s_v + w8 * LD + (on ? static_cast<int>(mr.y - base) + __popc(mr.x & ((1u << lane) - 1u)) : 0);
            uint8_t* ph = he + static_cast<size_t>(jb) * BN * MOE_HIDDEN + (static_cast<size_t>(g0 + q) * BN + c0 + w8) * 32 + lane; uint32_t used = 0u;
            for (int c = c0 + w8; c < c0 + TR && c < K; c += 8, pv += 8 * LD, ph += 8 * 32) {
                const float v = on ? *pv : 0.0f, mx = cp2_max32(v);
                const uint32_t e = mx > 0.0f ? ((__float_as_uint(mx * (1.0f / 448.0f)) + 0x7fffffu) >> 23) & 0xffu : 0u;      // ceil to a power of two
                const float inv = e ? __uint_as_float((254u - e) << 23) : 0.0f;
                const uint8_t b = can_fp8(v * inv);
                *ph = b; used |= b != 0 ? 1u : 0u;
                if (lane == 0) hs[static_cast<size_t>(jb) * BN * 224 + (((g0 + q) >> 2) * BN + c) * 4 + ((g0 + q) & 3)] = static_cast<uint8_t>(e);
            }
            used = __ballot_sync(0xffffffffu, used != 0u); if (lane == 0 && used) atomicOr(&s_used[half][q], used);
        }
        __syncthreads();
    }
    if (w8 == 0 && lane < ng) um[jb * 224 + g0 + lane] = s_used[half][lane];
    MX_(5); MX_END;
}
template <int NT>
__global__ __launch_bounds__(512, 1) void mx_w2_kernel(const CanJob* __restrict__ jobs, int n_jobs, const uint8_t* __restrict__ he, const uint8_t* __restrict__ hs, const uint32_t* __restrict__ um, float* __restrict__ part) {
    constexpr int BN = NT * 8, WARPS = 16, PC = WARPS / 2, SPAN = 2, ST = 5, SF = 3, ROUNDS = 224 / SPAN, NP = SPAN * BN * 2 / 512;
    static_assert(NP >= 1 && SPAN * 32 * PC == 512, "shape");
    const int jb = blockIdx.y; MX_BEGIN;
    if (jb >= n_jobs) return;
    const CanJob& J = jobs[jb];
    const int tid = threadIdx.x, K = J.K, sec = blockIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, rb = (sec * WARPS + wid) * 16;
    const uint8_t *xq = he + static_cast<size_t>(jb) * BN * MOE_HIDDEN, *xs = hs + static_cast<size_t>(jb) * BN * 224;
    __shared__ __align__(16) uint4 s_W[ST][SPAN][32 * PC], s_B[ST][SPAN][BN][2];
    __shared__ uint32_t s_sf[SF][BN]; __shared__ uint32_t s_u[224]; __shared__ uint2 s_mr[224]; __shared__ volatile int s_prog[WARPS];
    if (tid < 224) { s_u[tid] = __ldg(um + jb * 224 + tid); s_mr[tid] = __ldg(reinterpret_cast<const uint2*>(J.meta) + tid); }
    if (lane == 0) s_prog[wid] = -1;
    uint4 sc = make_uint4(0u, 0u, 0u, 0u), scn = sc; const uint8_t* sx = nullptr; uint32_t sb = 0u;
    const uint4* sp = reinterpret_cast<const uint4*>(J.s2 + static_cast<size_t>(rb + g + (t == 1 ? 8 : 0)) * 64);        // lanes 0 and 1 of a group carry the scales of its two rows
    if (t < 2) scn = __ldg(sp);
    __syncthreads();
    // place of (column c, 16-byte piece p) inside a group: the four columns a warp reads together lie in different banks
    auto place = [](int c, int p) { return (c >> 3) + 4 * (p & 1) + 8 * ((p >> 1) + (PC / 2) * (c & 7)); };
    const int wp = tid & (PC - 1), wc = (tid / PC) & 31, wj = tid / (PC * 32); const uint32_t bit = 1u << wc;
    const uint8_t* wq = J.w2c + sec * (WARPS * 8) + wp * 16; const uint32_t wd = static_cast<uint32_t>(__cvta_generic_to_shared(&s_W[0][wj][place(wc, wp)]));
    auto issue = [&](int r) {
        if (r < ROUNDS) {
#ifdef MXA_NOCP
            asm volatile("cp.async.commit_group;"); return;
#endif
            const uint32_t st = r % ST; const int bb = MXR(r) * SPAN + wj; const bool on = (s_u[bb] & bit) != 0u; const uint2 mr = s_mr[bb];
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(wd + st * static_cast<uint32_t>(sizeof(s_W[0]))), "l"(wq + static_cast<size_t>(on ? mr.y + __popc(mr.x & (bit - 1u)) : 0u) * 768), "r"(on ? 16 : 0));
            #pragma unroll
            for (int i = 0; i < NP; i++) {
                const int x = tid + i * 512, tk = (x >> 1) % BN, sub = x & 1, j = x / (BN * 2), b = MXRB(r) * SPAN + j; const bool o = tk < K && s_u[b] != 0u;
                can_async16(&s_B[st][j][tk][sub], xq + (o ? (static_cast<size_t>(b) * BN + tk) * 32 + sub * 16 : 0), o);
            }
            if (tid < BN && !(r & 1)) asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_sf[(r >> 1) % SF][tid]))), "l"(xs + (tid < K ? (r * SPAN) * BN + tid * 4 : 0)), "r"(tid < K ? 4 : 0));
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    MX_(1); issue(0); issue(1); asm volatile("cp.async.wait_all;"); issue(2); __syncthreads();
    const uint32_t M0 = __funnelshift_lc(0x3cu, 0x3cu, 4 * g), M2 = __funnelshift_lc(0x3c0000u, 0x3c0000u, 4 * g), M01 = __funnelshift_lc(0x3c3cu, 0x3c3cu, 4 * g);
    const int lp = place(t * 8, wid >> 1); uint32_t xf[NT];
    MX_(2);
    for (int r = 0; r < ROUNDS; r++) {
        while (!__all_sync(0xffffffffu, s_prog[lane & (WARPS - 1)] >= r - 1)) MX_WAIT;       // everyone has begun stage r - 1: stage r has arrived and the buffers up to stage r - 2 are free
        __threadfence_block();
        issue(r + 3);
        asm volatile("cp.async.wait_group 2;"); __syncwarp(); __threadfence_block();      // stage r + 1 has arrived
        if (lane == 0) s_prog[wid] = r;
        if (!(r & 1))
            #pragma unroll
            for (int n = 0; n < NT; n++) xf[n] = s_sf[(r >> 1) % SF][n * 8 + g];        // scales of four groups
        const int rq = r % 28, cq = rq * SPAN;                   // scales are stored per quarter of the columns
        if (rq == 0 && t < 2) { sc = scn; sb = (sc.w >> 16) & 0xffu; sx = sc.w >> 24 ? J.s2 + NAT_P2 + static_cast<size_t>(sc.x) * 56 : nullptr; if (r + 28 < ROUNDS) scn = __ldg(sp + r / 28 + 1); }
        const uint32_t cw = (cq < 16 ? sc.x : cq < 32 ? sc.y : cq < 48 ? sc.z : sc.w) >> (2 * (cq & 15));
        #pragma unroll
        for (int j = 0; j < SPAN; j++) {
            if (s_u[r * SPAN + j] == 0u) continue;               // only zeros
            const uint2* w = reinterpret_cast<const uint2*>(&s_W[r % ST][j][lp]) + (wid & 1);
            uint32_t a[4];
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                uint2 v[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) v[i] = w[2 * (4 * PC) * (i + 4 * h)];
                const uint32_t x = can_sel(can_sel(v[0].x, v[1].x, M0), can_sel(v[2].x, v[3].x, M2), M01), y = can_sel(can_sel(v[0].y, v[1].y, M0), can_sel(v[2].y, v[3].y, M2), M01);
                a[h * 2] = __funnelshift_rc(x, x, 4 * g) & 0x3c3c3c3cu; a[h * 2 + 1] = __funnelshift_rc(y, y, 4 * g) & 0x3c3c3c3cu;
            }
#ifdef MXA_NOW
            a[0] = lane + r; a[1] = lane ^ r; a[2] = lane * 3 + r; a[3] = r;
#endif
            const uint32_t sfa = sx ? __ldg(sx + cq + j) : sb + ((cw >> (2 * j)) & 3u);
            const uint2* b0 = reinterpret_cast<const uint2*>(&s_B[r % ST][j][g][0]) + t; const uint32_t fs = ((r & 1) * 2 + j) * 8;
            #pragma unroll
            for (int n = 0; n < NT; n++) { const uint2 xx = b0[n * 32];
                asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                             "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                             : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
                             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(xx.x), "r"(xx.y), "r"(sfa), "r"((xf[n] >> fs) & 0xffu)); }
        }
    }
    MX_(3); __syncthreads(); MX_(4);
    can_w2_store(part + static_cast<size_t>(J.row) * MOE_LATENT + rb, K, acc, reinterpret_cast<float*>(&s_W[0][0][0]) + wid * 144); MX_(5); MX_END;
}
// W2 for 128 tokens, second design. A warp takes 32 rows x 64 tokens. What an SM has to do per 16 tensor instructions (64 cycles): 8 loads of inputs (16), the weights of two tile rows
// (one 16-byte load per lane, then three exchanges between lanes: 16), copies (15) - before, the loads alone took 48 and the integer instructions almost as long as the products.
// Lane t of a row takes columns 8t .. 8t+7 and the rows of a tile are permuted (rp): the order inside one tensor instruction changes no bit, and rows are independent.
#define MX_MMA(A, W0, W1, W2, W3, X, SW, SX, B) asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 " \
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {" #B ", 0};" \
    : "+f"((A)[0]), "+f"((A)[1]), "+f"((A)[2]), "+f"((A)[3]) : "r"(W0), "r"(W1), "r"(W2), "r"(W3), "r"((X).x), "r"((X).y), "r"(SW), "r"(SX))      // B: byte (0 or 1) of the input scales; the others are ignored
// 8 lanes hold one column each (8 nibbles = rows in x, 8 more in y); afterwards lane g holds row rp(g) of all 8 columns, nibbles in the order 0 4 1 5 2 6 3 7
#ifndef MXB_WHEN
#define MXB_WHEN(w, n) (((w) & 7) == (n))
#endif
template <int V> struct MxInt { static constexpr int value = V; };
__device__ __forceinline__ void mx_turn(uint32_t& x, uint32_t& y, int lane, uint32_t m4, int sr, int sl, uint32_t ps, uint32_t p1, uint32_t p2, uint32_t qs, uint32_t q1, uint32_t q2) {
    uint32_t s = can_sel(x >> sr, y << sl, 0x0f0f0f0fu), r = __shfl_sync(0xffffffffu, s, lane ^ 16);      // lane bit 2 of g <-> nibble bit 0
    x = can_sel(x, r << sr, m4); y = can_sel(y, r >> sl, m4);
    s = __byte_perm(x, y, ps); r = __shfl_sync(0xffffffffu, s, lane ^ 4); x = __byte_perm(x, r, p1); y = __byte_perm(y, r, p2);      // bit 0 <-> nibble bit 1
    s = __byte_perm(x, y, qs); r = __shfl_sync(0xffffffffu, s, lane ^ 8); x = __byte_perm(x, r, q1); y = __byte_perm(y, r, q2);      // bit 1 <-> nibble bit 2
}
__global__ __launch_bounds__(512, 1) void mx_w2b_kernel(const CanJob* __restrict__ jobs, int n_jobs, const uint8_t* __restrict__ he, const uint8_t* __restrict__ hs, float* __restrict__ part) {
    constexpr int BN = 128, WARPS = 16, SPAN = 2, ST = 5, SF = 3, ROUNDS = 224 / SPAN, NT = 8, GB = 32 * 8 * 16;      // GB: bytes of the weights (and of the inputs) of a group of 32 columns
    const int jb = blockIdx.y; MX_BEGIN;
    if (jb >= n_jobs) return;
    const CanJob& J = jobs[jb];
    const int tid = threadIdx.x, K = J.K, sec = blockIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, pc = wid & 7, th = wid >> 3, rb = sec * 256 + pc * 32, rp = (g >> 2) + 2 * (g & 1) + 4 * ((g >> 1) & 1);
    __shared__ __align__(16) uint8_t s_W[ST][SPAN][GB], s_B[ST][SPAN][GB];
    __shared__ uint32_t s_sf[SF][BN]; __shared__ uint2 s_mr[224]; __shared__ volatile int s_prog[WARPS];
    if (tid < 224) s_mr[tid] = __ldg(reinterpret_cast<const uint2*>(J.meta) + tid);
    if (lane == 0) s_prog[wid] = -1;
    const uint4 *sp0 = reinterpret_cast<const uint4*>(J.s2 + static_cast<size_t>(rb + rp + (t == 1 ? 8 : 0)) * 64), *sp1 = sp0 + 64;      // lanes 0 and 1 of a group carry the scales of its two rows; 16 rows further: the second tile row
    __syncthreads();
    // copies: weights in 16-byte pieces of a column (4 columns per warp), inputs token by token
    const int wp = tid & 7, wc = (tid >> 3) & 31, wj = tid >> 8; const uint32_t incl = (2u << wc) - 1u;
    const uint8_t* wq = J.w2c + sec * 128 + wp * 16; const uint32_t wd = static_cast<uint32_t>(__cvta_generic_to_shared(&s_W[0][wj][wp * 512 + (wc ^ (4 * (wp & 1))) * 16])), bd = static_cast<uint32_t>(__cvta_generic_to_shared(&s_B[0][wj][(tid & 255) * 16]));
    const uint8_t* xq = he + static_cast<size_t>(jb) * BN * MOE_HIDDEN + tid * 16; const uint8_t* xs = hs + static_cast<size_t>(jb) * BN * 224 + tid * 4; int isl = 0;
    auto issue = [&](int r) {
        if (r < ROUNDS) {
            const uint2 mr = s_mr[r * SPAN + wj]; const int c = max(static_cast<int>(mr.y + __popc(mr.x & incl)) - 1, 0);      // an unused column gets the weights of the one before it: its inputs are zero
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(wd + isl * (SPAN * GB)), "l"(wq + static_cast<size_t>(c) * 768));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(bd + isl * (SPAN * GB)), "l"(xq)); xq += SPAN * BN * 32;
            if (tid < BN && !(r & 1)) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_sf[(r >> 1) % SF][tid]))), "l"(xs)); xs += BN * 4; }
            isl = isl == ST - 1 ? 0 : isl + 1;
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[2][NT][4];
    #pragma unroll
    for (int i = 0; i < 2 * NT * 4; i++) acc[i / (NT * 4)][i / 4 % NT][i % 4] = 0.0f;
    // The copies of stage r + 3 are spread over stage r, a few warps at a time: all at once they block the way of the loads from shared memory for almost half a stage.
    uint32_t cd[2] = {0u, 0u}; const uint8_t* cs[2] = {nullptr, nullptr}; bool cp_on = false;
    auto plan = [&](int r) {
        cp_on = r < ROUNDS; if (!cp_on) return;
        const uint2 mr = s_mr[r * SPAN + wj]; const int c = max(static_cast<int>(mr.y + __popc(mr.x & incl)) - 1, 0);
        cd[0] = wd + isl * (SPAN * GB); cs[0] = wq + static_cast<size_t>(c) * 768; cd[1] = bd + isl * (SPAN * GB); cs[1] = xq; xq += SPAN * BN * 32;
        if (tid < BN && !(r & 1)) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_sf[(r >> 1) % SF][tid]))), "l"(xs)); xs += BN * 4; }
        isl = isl == ST - 1 ? 0 : isl + 1;
    };
    MX_(1); issue(0); issue(1); asm volatile("cp.async.wait_all;"); issue(2); __syncthreads();
    // constants of the exchanges
    const bool b2 = lane & 16, b0 = lane & 4, b1 = lane & 8; const uint32_t m4 = b2 ? 0xf0f0f0f0u : 0x0f0f0f0fu; const int sr = b2 ? 0 : 4, sl = b2 ? 4 : 0, un = 2 + 8 * (g & 3);
    const uint32_t ps4 = b0 ? 0x6420u : 0x7531u, p1 = b0 ? 0x3514u : 0x5240u, p2 = b0 ? 0x3716u : 0x7260u;      // bytes to send (odd ones or even ones of x, y), then where the received ones go
    const uint32_t qs = b1 ? 0x5410u : 0x7632u, q1 = b1 ? 0x3254u : 0x5410u, q2 = b1 ? 0x3276u : 0x7610u;
    const int lc = (t * 8 + g) ^ (4 * (pc & 1)); uint32_t xf[NT]; uint4 sc0 = make_uint4(0u, 0u, 0u, 0u), sc1 = sc0; const uint8_t *sx0 = nullptr, *sx1 = nullptr; int cur = 0; MX_(2);
#ifdef MX_LOOPCLK
    long long tw[3] = {0, 0, 0}, t0_ = clock64(), t1_;
#define MXL_(i) do { t1_ = clock64(); tw[i] += t1_ - t0_; t0_ = t1_; } while (0)
#else
#define MXL_(i)
#endif
    for (int r = 0; r < ROUNDS; r++) {
        while (!__all_sync(0xffffffffu, s_prog[lane & (WARPS - 1)] >= r - 1)) {} MXL_(0);      // everyone has begun stage r - 1: stage r has arrived and the buffers up to stage r - 2 are free
#ifdef MXB_BURST
        issue(r + 3);
        asm volatile("cp.async.wait_group 2;"); __syncwarp(); __threadfence_block();      // stage r + 1 has arrived
#else
        plan(r + 3); asm volatile("cp.async.wait_group 1;"); __syncwarp(); __threadfence_block();      // stage r + 1 has arrived: its copies were committed at the end of stage r - 2
#endif
        if (lane == 0) s_prog[wid] = r; MXL_(1);
        #pragma unroll
        for (int n = 0; n < NT; n++) xf[n] = r & 1 ? xf[n] >> 16 : s_sf[(r >> 1) % SF][th * 64 + n * 8 + g];      // scales of four groups
        const int rq = r % 28, cq = rq * SPAN;                   // scales are stored per quarter of the columns
        if (rq == 0 && t < 2) { const int q = r / 28; sc0 = __ldg(sp0 + q); sc1 = __ldg(sp1 + q); sx0 = sc0.w >> 24 ? J.s2 + NAT_P2 + static_cast<size_t>(sc0.x) * 56 : nullptr; sx1 = sc1.w >> 24 ? J.s2 + NAT_P2 + static_cast<size_t>(sc1.x) * 56 : nullptr; }
        auto step = [&](auto jc) {
            constexpr int j = decltype(jc)::value;
            const uint4 v = *reinterpret_cast<const uint4*>(&s_W[cur][j][pc * 512 + lc * 16]);
            uint32_t w[4] = {__funnelshift_rc(v.x, v.x, un), __funnelshift_rc(v.y, v.y, un), __funnelshift_rc(v.z, v.z, un), __funnelshift_rc(v.w, v.w, un)};
            mx_turn(w[0], w[1], lane, m4, sr, sl, ps4, p1, p2, qs, q1, q2); mx_turn(w[2], w[3], lane, m4, sr, sl, ps4, p1, p2, qs, q1, q2);
            uint32_t a[2][4];
            #pragma unroll
            for (int h = 0; h < 2; h++) { a[h][0] = (w[h * 2] << 2) & 0x3c3c3c3cu; a[h][1] = (w[h * 2 + 1] << 2) & 0x3c3c3c3cu; a[h][2] = (w[h * 2] >> 2) & 0x3c3c3c3cu; a[h][3] = (w[h * 2 + 1] >> 2) & 0x3c3c3c3cu; }
            const int sh = 2 * ((cq + j) & 15);
            const uint32_t sa = sx0 ? __ldg(sx0 + cq + j) : ((sc0.w >> 16) & 0xffu) + (((cq < 16 ? sc0.x : cq < 32 ? sc0.y : cq < 48 ? sc0.z : sc0.w) >> sh) & 3u);
            const uint32_t sb = sx1 ? __ldg(sx1 + cq + j) : ((sc1.w >> 16) & 0xffu) + (((cq < 16 ? sc1.x : cq < 32 ? sc1.y : cq < 48 ? sc1.z : sc1.w) >> sh) & 3u);
            const uint2* b = reinterpret_cast<const uint2*>(&s_B[cur][j][th * 2048]) + lane;
            #pragma unroll
            for (int n = 0; n < NT; n++) {
#ifndef MXB_BURST
                if (cp_on && MXB_WHEN(wid, n)) asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(cd[j]), "l"(cs[j]));
#endif
                const uint2 y = b[n * 32];
                if (j == 0) { MX_MMA(acc[0][n], a[0][0], a[0][1], a[0][2], a[0][3], y, sa, xf[n], 0); MX_MMA(acc[1][n], a[1][0], a[1][1], a[1][2], a[1][3], y, sb, xf[n], 0); }
                else { MX_MMA(acc[0][n], a[0][0], a[0][1], a[0][2], a[0][3], y, sa, xf[n], 1); MX_MMA(acc[1][n], a[1][0], a[1][1], a[1][2], a[1][3], y, sb, xf[n], 1); }
            }
        };
        step(MxInt<0>{}); step(MxInt<1>{});
        cur = cur == ST - 1 ? 0 : cur + 1; MXL_(2);
#ifndef MXB_BURST
        asm volatile("cp.async.commit_group;");
#endif
    }
    MX_(3); __syncthreads(); MX_(4);
#ifdef MX_LOOPCLK
    if (lane == 0 && blockIdx.x == 2 && blockIdx.y == 3) printf("warp %d: waiting for others %lld, for copies %lld, work %lld\n", wid, tw[0], tw[1], tw[2]);
#endif
    float* buf = reinterpret_cast<float*>(&s_W[0][0][0]) + wid * 144;
    #pragma unroll
    for (int h = 0; h < 2; h++)
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            const int c = th * 64 + n * 8; if (c >= K) break;
            #pragma unroll
            for (int q = 0; q < 2; q++) { float* b = buf + (t * 2 + q) * 16 + rp; b[0] = acc[h][n][q]; b[8] = acc[h][n][2 + q]; }
            __syncwarp();
            if (c + g < K) *reinterpret_cast<float4*>(part + static_cast<size_t>(J.row + c + g) * MOE_LATENT + rb + h * 16 + t * 4) = *reinterpret_cast<const float4*>(buf + g * 16 + t * 4);
            __syncwarp();
        }
    MX_(5); MX_END;
}
// W2 for 128 tokens, third design. Next to 8 tensor instructions (32 cycles) an SM has room for about 40 others (alu_test.cu); the first design had 109. So: the weights are turned (rows <-> columns)
// once when they arrive, straight from global memory to registers to shared memory, and two warps use them; every load brings only what its lane needs; no special cases inside the loop.
__device__ __forceinline__ uint32_t mx_l32(uint32_t a) { uint32_t v; asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
template <int O> __device__ __forceinline__ uint2 mx_l64(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0, %1}, [%2+%3];" : "=r"(v.x), "=r"(v.y) : "r"(a), "n"(O)); return v; }
template <int O> __device__ __forceinline__ uint4 mx_l128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4+%5];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a), "n"(O)); return v; }
template <int O> __device__ __forceinline__ void mx_s32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0+%1], %2;" :: "r"(a), "n"(O), "r"(v)); }
__device__ __forceinline__ uint32_t mx_rot(uint32_t x, int n) { return __funnelshift_rc(x, x, n); }
#define MX_MMB(A, W0, W1, W2, W3, X, SW, SX, B) asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 " \
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {" #B ", 0}, %11, {" #B ", 0};" \
    : "+f"((A)[0]), "+f"((A)[1]), "+f"((A)[2]), "+f"((A)[3]) : "r"(W0), "r"(W1), "r"(W2), "r"(W3), "r"((X).x), "r"((X).y), "r"(SW), "r"(SX))      // the same byte of both scales
template <int N, int E> struct MxFor { template <class F> static __device__ __forceinline__ void go(F&& f) { f(MxInt<N>{}); MxFor<N + 1, E>::go(f); } };
template <int E> struct MxFor<E, E> { template <class F> static __device__ __forceinline__ void go(F&&) {} };
__global__ __launch_bounds__(512, 1) void mx_w2c_kernel(const CanJob* __restrict__ jobs, int n_jobs, const uint8_t* __restrict__ he, const uint8_t* __restrict__ hs, float* __restrict__ part) {
    constexpr int BN = 128, WARPS = 16, ROUNDS = 112, NT = 8, SW = 3, SB = 8, GB = 4096;      // a stage: 2 groups of 32 columns; rings of SW stages of turned weights and SB stages of inputs; GB: bytes of a group of either
    const int jb = blockIdx.y; MX_BEGIN;
    if (jb >= n_jobs) return;
    const CanJob& J = jobs[jb];
    const int tid = threadIdx.x, K = J.K, sec = blockIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, pc = wid & 7, th = wid >> 3, rb = sec * 256 + pc * 32;
    struct Sh { uint8_t W[SW][2][GB], B[SB][2][GB]; uint32_t sf[4][BN]; uint2 mr[232]; int prog[WARPS]; };
    __shared__ __align__(16) Sh S; const uint32_t S0 = static_cast<uint32_t>(__cvta_generic_to_shared(&S));
    if (tid < 232) S.mr[tid] = tid < 224 ? __ldg(reinterpret_cast<const uint2*>(J.meta) + tid) : make_uint2(0u, 0u);
    if (lane == 0) const_cast<volatile int*>(S.prog)[wid] = -1;
    const uint4 *sp0 = reinterpret_cast<const uint4*>(J.s2 + static_cast<size_t>(rb + 2 * g + (t == 1 ? 1 : 0)) * 64), *sp1 = sp0 + 64;      // lanes 0 and 1 of a group carry the scales of its rows 2 g and 2 g + 1; sp1: the second tile row
    __syncthreads();
    // weights: a warp brings 4 columns (quad m of group j), a lane 8 rows of them, and stores 4 words: rows 2 k, 2 k + 1 of the 4 columns
    const int pj = tid >> 8, pm = wid & 7, pp = lane >> 2, pw = lane & 3; const uint32_t below = (1u << (4 * pm)) - 1u;
    const uint8_t* wq = J.w2c + sec * 128 + lane * 4; const uint32_t mra = S0 + static_cast<uint32_t>(offsetof(Sh, mr)) + pj * 8;
    const uint32_t cell = ((pw & 1) * 16 + (pm >> 1)) ^ pp, wa0 = S0 + pj * GB + pp * 512 + cell * 16 + ((pw >> 1) * 2 + (pm & 1)) * 4, wa1 = S0 + pj * GB + pp * 512 + (cell ^ 4) * 16 + ((pw >> 1) * 2 + (pm & 1)) * 4;
    auto loadw = [&](int r, uint32_t (&v)[4]) {
        const uint2 mr = mx_l64<0>(mra + r * 16); uint32_t c = mr.y + __popc(mr.x & below); const uint32_t b = mr.x >> (4 * pm);      // an unused column: the weights of the next one; its inputs are zero
        v[0] = __ldg(reinterpret_cast<const uint32_t*>(wq + static_cast<size_t>(c) * 768)); c += b & 1u; v[1] = __ldg(reinterpret_cast<const uint32_t*>(wq + static_cast<size_t>(c) * 768)); c += (b >> 1) & 1u;
        v[2] = __ldg(reinterpret_cast<const uint32_t*>(wq + static_cast<size_t>(c) * 768)); c += (b >> 2) & 1u; v[3] = __ldg(reinterpret_cast<const uint32_t*>(wq + static_cast<size_t>(c) * 768));
    };
    // a stored word has row i of column k at bit 2 + 8 k + 4 i (mod 32); the result k: rows 2 k and 2 k + 1, column c at bits 8 c + 2 and 8 c + 6
    auto turn = [&](uint32_t o, const uint32_t (&v)[4]) {
        const uint32_t m0 = 0x000003fcu, m1 = 0x0003fc00u, m2 = 0x03fc0000u, m3 = 0xfc000003u, a = v[0], b = v[1], c = v[2], d = v[3];
        const uint32_t x = can_sel(can_sel(a, b, m0), can_sel(c, d, m2), m0 | m1), y = can_sel(can_sel(a, b, m1), can_sel(c, d, m3), m1 | m2), z = can_sel(can_sel(a, b, m2), can_sel(c, d, m0), m2 | m3), w = can_sel(can_sel(a, b, m3), can_sel(c, d, m1), m3 | m0);
        mx_s32<0>(wa0 + o, x); mx_s32<0>(wa1 + o, mx_rot(y, 8)); mx_s32<128>(wa0 + o, mx_rot(z, 16)); mx_s32<128>(wa1 + o, mx_rot(w, 24));
    };
    const uint8_t* xq = he + static_cast<size_t>(jb) * BN * MOE_HIDDEN + tid * 16; const uint8_t* xs = hs + static_cast<size_t>(jb) * BN * 224 + tid * 4;
    const uint32_t bd = S0 + static_cast<uint32_t>(offsetof(Sh, B)) + tid * 16, fd = S0 + static_cast<uint32_t>(offsetof(Sh, sf)) + tid * 4;
    auto loadb = [&](int r) { asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(bd + (r & (SB - 1)) * (2 * GB)), "l"(xq)); xq += 2 * GB; };
    auto loadf = [&](int d) { if (tid < BN) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(fd + (d & 3) * (BN * 4)), "l"(xs)); } xs += BN * 4; };      // scales of the inputs of two stages
    float acc[2][NT][4];
    #pragma unroll
    for (int i = 0; i < 2 * NT * 4; i++) acc[i / (NT * 4)][i / 4 % NT][i % 4] = 0.0f;
    uint32_t v[2][4]; MX_(1);
    #pragma unroll
    for (int r = 0; r < SB - 2; r++) loadb(r);
    loadf(0); loadf(1); loadf(2); loadw(0, v[0]); loadw(1, v[1]); turn(0, v[0]); loadw(2, v[0]); asm volatile("cp.async.wait_all;"); __syncthreads(); MX_(2);
    const uint32_t pa = S0 + static_cast<uint32_t>(offsetof(Sh, prog)), pl = pa + (lane & (WARPS - 1)) * 4, wr = S0 + pc * 512 + (lane ^ pc) * 16, br = S0 + static_cast<uint32_t>(offsetof(Sh, B)) + th * 2048 + lane * 8, fr = S0 + static_cast<uint32_t>(offsetof(Sh, sf)) + th * 256 + g * 4;
    uint32_t xf[NT], wo = 0u;                                    // wo: place of this stage in the ring of weights
    auto stage = [&](int r, auto hc, uint32_t (&vn)[4], uint32_t (&sf4)[2]) {      // r: number of the stage, hc: its place in the pair; vn: weights of stage r + 1, waiting in registers
        constexpr int H = decltype(hc)::value;
        while (!__all_sync(0xffffffffu, static_cast<int>(mx_l32(pl)) >= r - 1)) {}      // everyone has begun stage r - 1: weights and inputs of stage r are in place, nobody needs those of stage r - 2
        loadb(r + SB - 2); if (H == 0) loadf((r >> 1) + 3);
        asm volatile("cp.async.commit_group;"); const uint32_t wn = wo == (SW - 1) * 2 * GB ? 0u : wo + 2 * GB; turn(wn, vn); loadw(r + 3, vn);
        asm volatile("cp.async.wait_group %0;" :: "n"(SB - 3)); __syncwarp(); __threadfence_block();      // the inputs of stage r + 1 are here
        if (lane == 0) mx_s32<0>(pa + wid * 4, r);
        if (H == 0) MxFor<0, NT>::go([&](auto n) { constexpr int N = decltype(n)::value; asm volatile("ld.shared.u32 %0, [%1+%2];" : "=r"(xf[N]) : "r"(fr + ((r >> 1) & 3) * (BN * 4)), "n"(N * 32)); });
        else {
            #pragma unroll
            for (int n = 0; n < NT; n++) xf[n] >>= 16;
            sf4[0] >>= 16; sf4[1] >>= 16;
        }
        const uint32_t wa = wr + wo, bo = br + (r & (SB - 1)) * (2 * GB);
        MxFor<0, 2>::go([&](auto jc) {
            constexpr int j = decltype(jc)::value; const uint4 w = mx_l128<j * GB>(wa); constexpr uint32_t M = 0x3c3c3c3cu;
            const uint32_t a0 = w.x & M, a1 = mx_rot(w.x, 4) & M, a2 = w.y & M, a3 = mx_rot(w.y, 4) & M, c0 = w.z & M, c1 = mx_rot(w.z, 4) & M, c2 = w.w & M, c3 = mx_rot(w.w, 4) & M;
            MxFor<0, NT>::go([&](auto nc) {
                constexpr int n = decltype(nc)::value; const uint2 y = mx_l64<j * GB + n * 256>(bo);
                if (j == 0) { MX_MMB(acc[0][n], a0, a1, a2, a3, y, sf4[0], xf[n], 0); MX_MMB(acc[1][n], c0, c1, c2, c3, y, sf4[1], xf[n], 0); }
                else { MX_MMB(acc[0][n], a0, a1, a2, a3, y, sf4[0], xf[n], 1); MX_MMB(acc[1][n], c0, c1, c2, c3, y, sf4[1], xf[n], 1); }
            });
        });
        wo = wn;
    };
    int d = 0;
    for (int q = 0; q < 4; q++) {                                // the scales of the weights: a base and 2-bit steps per quarter (56 groups) and row
        uint4 sc[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)}; if (t < 2) { sc[0] = __ldg(sp0 + q); sc[1] = __ldg(sp1 + q); }
        uint32_t sb[2]; const uint8_t* sx[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) { sb[h] = ((sc[h].w >> 16) & 0xffu) * 0x01010101u; sx[h] = sc[h].w >> 24 ? J.s2 + NAT_P2 + static_cast<size_t>(sc[h].x) * 56 : nullptr; }
        const bool ex = __any_sync(0xffffffffu, sx[0] != nullptr || sx[1] != nullptr);
        for (int e = 0; e < 14; e++, d++) {
            uint32_t sf4[2];
            #pragma unroll
            for (int h = 0; h < 2; h++) { sf4[h] = sb[h] + can_steps(sc[h].x & 0xffu); sc[h].x = __funnelshift_r(sc[h].x, sc[h].y, 8); sc[h].y = __funnelshift_r(sc[h].y, sc[h].z, 8); sc[h].z = __funnelshift_r(sc[h].z, sc[h].w, 8); sc[h].w >>= 8; }
            if (ex) { if (sx[0]) sf4[0] = __ldg(reinterpret_cast<const uint32_t*>(sx[0]) + e); if (sx[1]) sf4[1] = __ldg(reinterpret_cast<const uint32_t*>(sx[1]) + e); }
            stage(2 * d, MxInt<0>{}, v[1], sf4); stage(2 * d + 1, MxInt<1>{}, v[0], sf4);
        }
    }
    MX_(3); asm volatile("cp.async.wait_all;"); __syncthreads(); MX_(4);
    float* buf = reinterpret_cast<float*>(&S) + wid * 144;
    #pragma unroll
    for (int h = 0; h < 2; h++)
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            const int c = th * 64 + n * 8;
            #pragma unroll
            for (int q = 0; q < 2; q++) { float* b = buf + (t * 2 + q) * 16 + 2 * g; b[0] = acc[h][n][q]; b[1] = acc[h][n][2 + q]; }
            __syncwarp();
            if (c + g < K) *reinterpret_cast<float4*>(part + static_cast<size_t>(J.row + c + g) * MOE_LATENT + rb + h * 16 + t * 4) = *reinterpret_cast<const float4*>(buf + g * 16 + t * 4);
            __syncwarp();
        }
    MX_(5); MX_END;
}
// W1 for 128 tokens, same principles. A block takes two W1 tiles (each at most 128 used neurons), a warp 32 rows x 64 tokens. xp: the latents with the 8 bytes of every lane in the order
// 0 2 4 6 1 3 5 7 (canon: mx_order), so that the two nibbles of a weight byte go to two different words without any shuffling.
// Results: activations go to the place of their neuron, then a thread takes 32 neurons of one token at once (maximum, scale, FP8), not one neuron of one token.
__device__ __forceinline__ uint32_t mx_fp8x2(float a, float b) { uint16_t v; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(v) : "f"(b), "f"(a)); return v; }      // a in the low byte
__global__ __launch_bounds__(512, 1) void mx_w1c_kernel(const CanJob* __restrict__ jobs, int n_jobs, const uint8_t* __restrict__ xp, const uint8_t* __restrict__ x_sf, uint8_t* __restrict__ he, uint8_t* __restrict__ hs, const uint8_t* __restrict__ x_eb, int rule) {
    constexpr int BN = 128, WARPS = 16, ROUNDS = 24, NT = 8, SR = 5, GB = 4096;      // a stage: 2 groups of 32 columns; rings of SR stages of inputs and 3 pairs of stages of weights
    const int jb = blockIdx.y, tl0 = blockIdx.x * 2; MX_BEGIN;
    if (jb >= n_jobs) return;
    const CanJob& J = jobs[jb];
    if (tl0 >= J.n_tiles) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, K = J.K, th = wid >> 3, rk = wid & 7;      // rk: rows 32 rk .. of the 256
    struct Sh { uint8_t W[3][2][2][GB], B[SR][2][GB]; uint32_t sf[BN][12]; uint2 mr[2][CAN_TGRP]; int id[BN], prog[WARPS]; uint32_t us[2][CAN_TGRP]; };      // us: neurons with output weights, mr: rows that are computed
    __shared__ __align__(16) Sh S; const uint32_t S0 = static_cast<uint32_t>(__cvta_generic_to_shared(&S)); volatile Sh& V = S;
    const int g0[2] = {J.tile[tl0], tl0 + 1 < J.n_tiles ? J.tile[tl0 + 1] : 0}, ng[2] = {J.tile[tl0 + 1] - g0[0], tl0 + 1 < J.n_tiles ? J.tile[tl0 + 2] - g0[1] : 0};
    if (tid < 2 * CAN_TGRP) { const int h = tid >> 4, i = tid & 15; const uint2 m = i < ng[h] ? __ldg(reinterpret_cast<const uint2*>(J.meta1) + g0[h] + i) : make_uint2(0u, 0x7fffffffu); V.mr[h][i].x = m.x; V.mr[h][i].y = m.y; V.us[h][i] = i < ng[h] ? __ldg(J.meta + 2 * (g0[h] + i)) : 0u; }
    if (tid < BN) V.id[tid] = tid < K ? J.ids[tid] : J.ids[0];
    if (lane == 0) V.prog[wid] = -1;
    __syncthreads();
    for (int i = tid; i < BN * 3; i += 512) { const int c = i / 3, q = i % 3; asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(S0 + static_cast<uint32_t>(offsetof(Sh, sf)) + c * 48 + q * 16), "l"(x_sf + static_cast<size_t>(V.id[c]) * 48 + q * 16)); }
    // neuron of a row (0 .. 255) of the block, -1: none
    auto find = [&](int row) {
        const int h = row >> 7, r = row & 127, n = ng[h]; if (!n) return -1; const uint32_t base = V.mr[h][0].y; if (r >= static_cast<int>(V.mr[h][n - 1].y - base) + __popc(V.mr[h][n - 1].x)) return -1;
        int lo = 0;
        #pragma unroll
        for (int w = 8; w > 0; w >>= 1) if (lo + w < n && static_cast<int>(V.mr[h][lo + w].y - base) <= r) lo += w;
        return (g0[h] + lo) * 32 + can_nth(V.mr[h][lo].x, r - static_cast<int>(V.mr[h][lo].y - base));
    };
    // copies: weights 64 bytes of a row (four neighbouring lanes) for two stages, inputs 64 bytes of a token for one stage; the L2 cache gets the weights as whole lines before that
    auto place = [&](int row, int n) { return n < 0 ? 0 : J.save ? static_cast<int>(V.mr[row >> 7][0].y) + (row & 127) : n; };      // of a row in memory
    const int cn0 = place(tid >> 2, find(tid >> 2)), cn1 = place((tid >> 2) + 128, find((tid >> 2) + 128)); const uint8_t *wq0 = J.w1 + static_cast<size_t>(cn0) * 768 + (tid & 3) * 16, *wq1 = J.w1 + static_cast<size_t>(cn1) * 768 + (tid & 3) * 16;
    const uint8_t* xq = xp + static_cast<size_t>(V.id[tid >> 2]) * MOE_LATENT + (tid & 3) * 16;
    const uint32_t wd = S0 + (tid & 3) * GB + (tid >> 2) * 16, bd = S0 + static_cast<uint32_t>(offsetof(Sh, B)) + ((tid >> 1) & 1) * GB + (tid >> 2) * 32 + (tid & 1) * 16;
    auto loadw = [&](uint32_t o) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(wd + o), "l"(wq0)); asm volatile("cp.async.ca.shared.global [%0+2048], [%1], 16;" :: "r"(wd + o), "l"(wq1)); wq0 += 64; wq1 += 64; };
    auto loadb = [&](uint32_t o) { asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(bd + o), "l"(xq)); xq += 64; };
    auto ahead = [&](int by) { asm volatile("prefetch.global.L2 [%0];" :: "l"(wq0 + by)); asm volatile("prefetch.global.L2 [%0];" :: "l"(wq1 + by)); };
    ahead(0); ahead(128); ahead(256); loadw(0); loadb(0); loadb(2 * GB); loadb(4 * GB);      // before the scales are read: both take a trip to memory
    // rows of this lane: two tile rows of 16, rows g and g + 8 of each; lanes 0 and 1 of a group carry the scales
    int nr[2][2]; uint32_t sb[2] = {0u, 0u}, sc[2][3] = {{0u, 0u, 0u}, {0u, 0u, 0u}}; const uint8_t* sx[2] = {nullptr, nullptr};
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        nr[h][0] = find(rk * 32 + h * 16 + g); nr[h][1] = find(rk * 32 + h * 16 + g + 8); const int n = t == 0 ? nr[h][0] : t == 1 ? nr[h][1] : -1;
        if (n >= 0) {
            const int p = place(rk * 32 + h * 16 + g + (t ? 8 : 0), n); const uint32_t b = __ldg(J.s1 + p); const uint32_t* q = reinterpret_cast<const uint32_t*>(J.s1 + J.nb + static_cast<size_t>(p) * 12); sc[h][0] = __ldg(q); sc[h][1] = __ldg(q + 1); sc[h][2] = __ldg(q + 2);
            if (b == 0x80u) sx[h] = J.s1 + J.p1 + static_cast<size_t>(sc[h][0]) * 48;
            sb[h] = b * 0x01010101u;
        }
    }
    const bool ex = __any_sync(0xffffffffu, sx[0] != nullptr || sx[1] != nullptr);
    float acc[2][NT][4];
    #pragma unroll
    for (int i = 0; i < 2 * NT * 4; i++) acc[i / (NT * 4)][i / 4 % NT][i % 4] = 0.0f;
    MX_(1); asm volatile("cp.async.wait_all;"); __syncthreads(); MX_(2);
    const uint32_t pa = S0 + static_cast<uint32_t>(offsetof(Sh, prog)), pl = pa + (lane & (WARPS - 1)) * 4, wr = S0 + rk * 512 + lane * 4, br = S0 + static_cast<uint32_t>(offsetof(Sh, B)) + th * 2048 + lane * 8, fr = S0 + static_cast<uint32_t>(offsetof(Sh, sf)) + (th * 64 + g) * 48;
    MXT_BEGIN; uint32_t xf[NT], ro = 0u, io = 3 * 2 * GB, wo = 0u;          // ro: this stage in the ring of inputs, io: the next one to load, wo: this pair in the ring of weights
    auto stage = [&](int r, auto hc, uint32_t (&sf4)[2]) {
        constexpr int H = decltype(hc)::value;
        MXT(0); while (!__all_sync(0xffffffffu, static_cast<int>(mx_l32(pl)) >= r - 1)) {} MXT(1);      // everyone has begun stage r - 1: stage r is complete, nobody needs stage r - 2
        if (r + 3 < ROUNDS) loadb(io); io = io == (SR - 1) * 2 * GB ? 0u : io + 2 * GB;
        if (H == 0 && r + 2 < ROUNDS) { if (!(r & 2) && r + 12 < ROUNDS) ahead(320); loadw(wo == 2 * 4 * GB ? 0u : wo + 4 * GB); }
        asm volatile("cp.async.commit_group;"); if (H) asm volatile("cp.async.wait_group 1;"); else asm volatile("cp.async.wait_group 2;"); __syncwarp(); __threadfence_block(); MXT(2);      // stage r + 1 is here
        if (lane == 0) mx_s32<0>(pa + wid * 4, r);
        if (H == 0) MxFor<0, NT>::go([&](auto n) { constexpr int N = decltype(n)::value; asm volatile("ld.shared.u32 %0, [%1+%2];" : "=r"(xf[N]) : "r"(fr + (r >> 1) * 4), "n"(N * 384)); });
        else {
            #pragma unroll
            for (int n = 0; n < NT; n++) xf[n] >>= 16;
            sf4[0] >>= 16; sf4[1] >>= 16;
        }
        const uint32_t wa = wr + wo, bo = br + ro;
        MxFor<0, 2>::go([&](auto jc) {
            constexpr int j = decltype(jc)::value; constexpr uint32_t M = 0x3c3c3c3cu; uint32_t a[2][4];
            MxFor<0, 4>::go([&](auto qc) { constexpr int q = decltype(qc)::value; uint32_t w; asm volatile("ld.shared.u32 %0, [%1+%2];" : "=r"(w) : "r"(wa), "n"((2 * H + j) * GB + q * 128)); a[q >> 1][q & 1] = (w << 2) & M; a[q >> 1][2 + (q & 1)] = (w >> 2) & M; });
            MxFor<0, NT>::go([&](auto nc) {
                constexpr int n = decltype(nc)::value; const uint2 y = mx_l64<j * GB + n * 256>(bo);
                if (j == 0) { MX_MMB(acc[0][n], a[0][0], a[0][1], a[0][2], a[0][3], y, sf4[0], xf[n], 0); MX_MMB(acc[1][n], a[1][0], a[1][1], a[1][2], a[1][3], y, sf4[1], xf[n], 0); }
                else { MX_MMB(acc[0][n], a[0][0], a[0][1], a[0][2], a[0][3], y, sf4[0], xf[n], 1); MX_MMB(acc[1][n], a[1][0], a[1][1], a[1][2], a[1][3], y, sf4[1], xf[n], 1); }
            });
        });
        ro = ro == (SR - 1) * 2 * GB ? 0u : ro + 2 * GB; if (H) wo = wo == 2 * 4 * GB ? 0u : wo + 4 * GB;
    };
    for (int d = 0; d < ROUNDS / 2; d++) {
        uint32_t sf4[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) { sf4[h] = sb[h] + can_steps(sc[h][0] & 0xffu); sc[h][0] = __funnelshift_r(sc[h][0], sc[h][1], 8); sc[h][1] = __funnelshift_r(sc[h][1], sc[h][2], 8); sc[h][2] >>= 8; }
        if (ex) { if (sx[0]) sf4[0] = __ldg(reinterpret_cast<const uint32_t*>(sx[0]) + d); if (sx[1]) sf4[1] = __ldg(reinterpret_cast<const uint32_t*>(sx[1]) + d); }
        stage(2 * d, MxInt<0>{}, sf4); stage(2 * d + 1, MxInt<1>{}, sf4);
    }
    MX_(3);
#ifdef MX_LOOPCLK
    if (lane == 0 && blockIdx.x == 5 && blockIdx.y == 3) printf("W1 warp %d: work %lld, waiting for others %lld, copies %lld\n", wid, tw_[0], tw_[1], tw_[2]);
#endif
    #pragma unroll
    for (int h = 0; h < 2; h++)
        #pragma unroll
        for (int n = 0; n < NT; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) acc[h][n][i] = can_act(acc[h][n][i], rule);
    __syncthreads(); MX_(4);
    // P tokens at a time: [tile][token][place of the neuron in the groups of the tile]
    const int nm = max(ng[0], ng[1]), P = nm <= 5 ? 64 : nm <= 10 ? 32 : 16, LD = nm * 32 + 4; float* sv = reinterpret_cast<float*>(&S); const int half = rk >> 2;
    int at[2][2];
    #pragma unroll
    for (int i = 0; i < 4; i++) { const int n = nr[i >> 1][i & 1]; at[i >> 1][i & 1] = n >= 0 ? half * P * LD + n - g0[half] * 32 : -1; }
    for (int c0 = 0; c0 < K; c0 += P) {
        for (int i = tid; i < 2 * P * LD / 4; i += 512) reinterpret_cast<uint4*>(sv)[i] = make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            const int c = th * 64 + n * 8 + t * 2 - c0; if (c < 0 || c >= P) continue;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                if (at[h][0] >= 0) { sv[c * LD + at[h][0]] = acc[h][n][0]; sv[(c + 1) * LD + at[h][0]] = acc[h][n][1]; }
                if (at[h][1] >= 0) { sv[c * LD + at[h][1]] = acc[h][n][2]; sv[(c + 1) * LD + at[h][1]] = acc[h][n][3]; }
            }
        }
        __syncthreads();
        for (int x = tid; x < (ng[0] + ng[1]) * P; x += 512) {
            const int gq = x / P, k = x % P, h = gq >= ng[0], q = h ? gq - ng[0] : gq, grp = g0[h] + q; if (c0 + k >= K) continue;
            const uint4* pv = reinterpret_cast<const uint4*>(sv + (h * P + k) * LD + q * 32); float v[32], mx = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; i++) { const uint4 f = pv[i]; v[i * 4] = __uint_as_float(f.x); v[i * 4 + 1] = __uint_as_float(f.y); v[i * 4 + 2] = __uint_as_float(f.z); v[i * 4 + 3] = __uint_as_float(f.w); }
            #pragma unroll
            for (int i = 0; i < 32; i++) mx = fmaxf(mx, v[i]);
            const uint32_t us = V.us[h][q], ma = V.mr[h][q].x; bool redo = false;
            if (ma != us) {                                      // rows that are only there for the scale
                const float all = mx; mx = 0.0f;
                #pragma unroll
                for (int i = 0; i < 32; i++) { v[i] = (us >> i) & 1u ? v[i] : 0.0f; mx = fmaxf(mx, v[i]); }
                if ((rule & 1) && mx > 0.0f) mx = all;
            }
            if ((rule & 1) && ma != 0xffffffffu && mx > 0.0f) redo = can_exp(mx) < __ldg(x_eb + V.id[c0 + k]);
            const uint32_t e = can_exp(mx);
            const float inv = e ? __uint_as_float((254u - e) << 23) : 0.0f; uint4 o[2]; uint32_t* ow = reinterpret_cast<uint32_t*>(o);
            #pragma unroll
            for (int i = 0; i < 8; i++) ow[i] = mx_fp8x2(v[i * 4] * inv, v[i * 4 + 1] * inv) | mx_fp8x2(v[i * 4 + 2] * inv, v[i * 4 + 3] * inv) << 16;
            uint4* ph = reinterpret_cast<uint4*>(he + static_cast<size_t>(jb) * BN * MOE_HIDDEN + (static_cast<size_t>(grp) * BN + c0 + k) * 32); ph[0] = o[0]; ph[1] = o[1];
            hs[static_cast<size_t>(jb) * BN * 224 + ((grp >> 2) * BN + c0 + k) * 4 + (grp & 3)] = static_cast<uint8_t>(redo ? CAN_REDO | e : e);
        }
        __syncthreads();
    }
    MX_(5); MX_END;
}
static void mx_w1(const CanJob* j, int n, const uint8_t* xp, const uint8_t* ls, uint8_t* he, uint8_t* hs, uint32_t* um, const uint8_t* eb, int rule, cudaStream_t st = mst::main_st) { mx_w1c_kernel<<<dim3((CAN_MAXT + 1) / 2, n), 512, 0, st>>>(j, n, xp, ls, he, hs, eb, rule); }
static void mx_w2(const CanJob* j, int n, const uint8_t* he, const uint8_t* hs, const uint32_t* um, float* part, cudaStream_t st = mst::main_st) { mx_w2c_kernel<<<dim3(6, n), 512, 0, st>>>(j, n, he, hs, part); }
}  // namespace nc422
