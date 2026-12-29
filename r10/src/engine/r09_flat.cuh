#pragma once
// R09: long products from plain BF16 tiles. The compressed weights of a layer are unpacked once per long chunk anyway; here they are unpacked into exactly the words the tensor cores take
// ([tile row][16 columns][lane][4 words]), so that the kernel has no decoding, no table of exponents and one code path. An SM runs 8 tensor instructions in 32 cycles and has room for about 40
// others in that time; the older kernel needed about 59. Same arithmetic, same bits.
namespace nc422 {
template <bool V>
__global__ void cg_flatten_kernel(const C12Mat m, uint4* __restrict__ out) {      // one warp per 64 columns of a tile row
    const int nq = m.K >> 6, R = (m.M + 15) >> 4, lane = threadIdx.x & 31, wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, NW = (gridDim.x * blockDim.x) >> 5;
    for (int i = wid; i < R * nq; i += NW) {
        const int tr = i / nq, qd = i % nq; const uint32_t* row = m.q + static_cast<size_t>(tr) * m.stride_w; CgQuad o; uint32_t a[4][4];
        if (V) { C11Extra e; const uint32_t* h = m.h + static_cast<size_t>(tr) * (nq + 1) + qd; const uint32_t h0 = __ldg(h), h1 = __ldg(h + 1); c11_load(m, row, m.x + __ldg(m.xo + tr), h0, h1, qd, lane, o, e); if (o.kind != 2) c11_codes(o, e, lane); }
        else cg_load(m, row, m.base + static_cast<size_t>(tr) * nq, qd, lane, o);
        cg_frags(o, a); uint4* p = out + (static_cast<size_t>(i) * 4) * 32 + lane;
        #pragma unroll
        for (int k = 0; k < 4; k++) p[k * 32] = make_uint4(a[k][0], a[k][1], a[k][2], a[k][3]);
    }
}
// Ring of unpacked matrices, used in stream order on stream 0 only (see C11Ring)
struct FlatRing {
    static constexpr size_t CAP = size_t(288) << 20; uint8_t* buf = nullptr; size_t at = 0; struct E { const uint32_t* key; int M, K; size_t a, b; };      // known by address and shape: call forget() before a matrix is freed or overwritten
    static bool is(const E& e, const C12Mat& m) { return e.key == m.q && e.M == m.M && e.K == m.K; }
    void forget() { es.clear(); at = 0; }
    std::vector<E> es;
    static size_t bytes(const C12Mat& m) { return static_cast<size_t>((m.M + 15) / 16) * 16 * m.K * 2; }
    void begin(const CgOut* o, int n) {
        size_t sum = 0; bool all = true; for (int i = 0; i < n; i++) { sum += bytes(*o[i].m); all &= std::any_of(es.begin(), es.end(), [&](const E& e) { return is(e, *o[i].m); }); }
        if (sum > CAP) { std::fprintf(stderr, "FATAL: matrices too large to unpack together\n"); std::exit(2); }
        if (!all && at + sum > CAP) at = 0;                        // the matrices of a call lie side by side and never overwrite each other
        if (!all) for (int i = 0; i < n; i++) es.erase(std::remove_if(es.begin(), es.end(), [&](const E& e) { return is(e, *o[i].m); }), es.end());
    }
    C12Mat get(const C12Mat& m, cudaStream_t st) {
        if (st != mst::main_st) { std::fprintf(stderr, "FATAL: long products must stay on the main stream\n"); std::exit(2); }
        if (!buf && cudaMalloc(&buf, CAP) != cudaSuccess) { std::fprintf(stderr, "FATAL: no memory for unpacked matrices\n"); std::exit(2); }
        const size_t n = bytes(m); C12Mat r = m; r.h = r.x = r.xo = nullptr; r.stride_w = m.K * 8;      // words per tile row
        for (const E& e : es) if (is(e, m)) { r.q = reinterpret_cast<const uint32_t*>(buf + e.a); return r; }
        if (at + n > CAP) at = 0;
        const size_t a = at, b = at + n; es.erase(std::remove_if(es.begin(), es.end(), [&](const E& e) { return e.a < b && a < e.b; }), es.end()); es.push_back(E{m.q, m.M, m.K, a, b}); at = b;
        const int g = std::min(480, ((m.M + 15) / 16 * (m.K >> 6) + 7) / 8); uint4* p = reinterpret_cast<uint4*>(buf + a);
        if (m.h) cg_flatten_kernel<true><<<g, 256, 0, st>>>(m, p); else cg_flatten_kernel<false><<<g, 256, 0, st>>>(m, p);
        r.q = reinterpret_cast<const uint32_t*>(buf + a); return r;
    }
};
static FlatRing flat_ring;

#ifdef CGL_CLK
__device__ long long cg_clk[2048 * 128];
#define CGF_CK(i) ck[i] = clock64()
#else
#define CGF_CK(i)
#endif
template <int O> __device__ __forceinline__ uint4 cg_l128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+%5];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a), "n"(O)); return v; }
template <int O> __device__ __forceinline__ uint2 cg_l64(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2+%3];" : "=r"(v.x), "=r"(v.y) : "r"(a), "n"(O)); return v; }
__device__ __forceinline__ int cg_lprog(uint32_t a) { int v; asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ void cg_sprog(uint32_t a, int v) { asm volatile("st.volatile.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
template <int I, int N> struct CgFor { template <class F> __device__ __forceinline__ static void go(F&& f) { f(CgKind<I>{}); if constexpr (I + 1 < N) CgFor<I + 1, N>::go(f); } };

// RG: warps over the rows (32 rows each); C: tiles of 16 columns per stage; P: stages in the ring, AH: stages requested ahead. <8, 2, 4, 2> fills an SM, <4, 1, 6, 4> leaves room for a second block.
template <int RG_, int C_, int P_, int AH_> struct CgFlat { static constexpr int RG = RG_, C = C_, P = P_, AH = AH_, TG = 2, NB = 8, WARPS = RG * TG, TH = WARPS * 32, BT = 128, TR = RG * 2, ROWS = TR * 16, WB = TR * 512 * C, XB = 4096 * C, BLOCKS = 16 / WARPS;
    static_assert(P >= AH + 2 && AH >= 2 && 4 * C == RG, "ring"); };
#ifndef CGF_AW      // study: rows of weights or tokens that share their data, to see what the memory costs
#define CGF_AW(r) (r)
#endif
#ifndef CGF_AX
#define CGF_AX(t) (t)
#endif
#ifndef CGF_WSTEP
#define CGF_WSTEP pw[i] += 512 * C
#endif
#ifndef CGF_XSTEP
#define CGF_XSTEP px += 32 * C
#endif
template <class L>
__global__ __launch_bounds__(L::TH, L::BLOCKS) void cg_flat_kernel(const C12Jobs js, const __nv_bfloat16* __restrict__ X, int T, const __nv_bfloat16* __restrict__ XT, int S) {
    constexpr int C = L::C, P = L::P, AH = L::AH, NB = L::NB, WARPS = L::WARPS, TR = L::TR, WB = L::WB, XB = L::XB, SB = WB + XB;
    const int tb = (blockIdx.z * gridDim.x + blockIdx.x) * L::BT; if (tb >= T) return;      // slices of 1024 tokens one after the other: the inputs of a slice stay in the L2 cache
#ifdef CGL_CLK
    long long ck[6]; ck[0] = clock64();
#endif
    int j = 0; while (static_cast<int>(blockIdx.y) >= js.start[j + 1]) j++;
    const C12Job& J = js.j[j]; const C12Mat& m = J.m;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, rg = wid >> 1, tg = wid & 1, tr0 = (blockIdx.y - js.start[j]) * TR, ns = m.K / (16 * C);
    struct Sh { uint8_t b[P][SB]; int prog[WARPS]; }; __shared__ __align__(16) Sh s; const uint32_t S0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s)), pa = S0 + P * SB;
    if (lane == 0) cg_sprog(pa + wid * 4, -1);
    // a thread copies C pieces of weights (a warp: whole tiles) and one of the inputs (2 C neighbouring lanes: 32 C bytes of a token)
    const int xk = tid / (2 * C), xh = tid % (2 * C); const bool ox = tb + xk < T;
    if (tb + L::BT > T && !ox) for (int i = 0; i < P; i++) *reinterpret_cast<uint4*>(s.b[i] + WB + (xh >> 1) * 4096 + xk * 32 + (xh & 1) * 16) = make_uint4(0u, 0u, 0u, 0u);
    if ((tr0 + TR) * 16 > m.M) for (int i = tid; i < P * TR * 32 * C; i += L::TH) { const int p = i / (TR * 32 * C), q = i - p * (TR * 32 * C); if ((tr0 + q / (32 * C)) * 16 >= m.M) *reinterpret_cast<uint4*>(s.b[p] + q * 16) = make_uint4(0u, 0u, 0u, 0u); }
    const uint8_t* pw[C]; bool ow[C];
    #pragma unroll
    for (int i = 0; i < C; i++) { const int p = tid + i * L::TH, r = p / (32 * C); ow[i] = (tr0 + r) * 16 < m.M; pw[i] = reinterpret_cast<const uint8_t*>(m.q + static_cast<size_t>(ow[i] ? CGF_AW(tr0 + r) : 0) * m.stride_w) + (p % (32 * C)) * 16; }
    const uint8_t* px = reinterpret_cast<const uint8_t*>(X + static_cast<size_t>(ox ? CGF_AX(tb + xk) : 0) * m.K) + xh * 16;
    const uint32_t dw = S0 + tid * 16, dx = S0 + WB + (xh >> 1) * 4096 + xk * 32 + (xh & 1) * 16;
    const unsigned long long polw = cg_policy<CGP_W>(), polx = cg_policy<CGP_X>();
    auto issue = [&](int q, uint32_t o) {
#ifdef CGF_NOCP
        if (q < AH) {
#else
        if (q < ns) {
#endif
            #pragma unroll
            for (int i = 0; i < C; i++) { if (ow[i]) cg_cp16p<CGP_W>(dw + o + i * L::TH * 16, pw[i], polw); CGF_WSTEP; }
            if (ox) cg_cp16p<CGP_X>(dx + o, px, polx); CGF_XSTEP;
        }
        asm volatile("cp.async.commit_group;");
    };
    __syncthreads();
#ifdef CGF_LAG      // the second block of every SM starts later: afterwards one of the two computes while the other writes its results
    if (L::BLOCKS == 2) { const int b = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x; if (b >= 48 && b < 96) { const long long c0 = clock64(), d = static_cast<long long>(ns) * CGF_LAG; while (clock64() - c0 < d) {} } }
#endif
    float acc[2][NB][4];
    #pragma unroll
    for (int i = 0; i < 2 * NB * 4; i++) acc[i / (NB * 4)][i / 4 % NB][i % 4] = 0.0f;
#ifdef CGF_L2      // stages ahead at which a line of weights is called into the L2 cache: by one of the 8 blocks that use it, so an SM adds only a few instructions per stage
    // a stage holds TR tile rows x C tiles x 512 bytes = TR * C * 4 lines; a block takes every 8th of them
    constexpr int LN = TR * C * 4 / 8; const uint8_t* pl2 = nullptr; int pl_in = 1 << 30;
    if (tid < LN) { const int ln = tid * 8 + (blockIdx.x & 7), r = ln / (C * 4); if ((tr0 + r) * 16 < m.M) { pl2 = reinterpret_cast<const uint8_t*>(m.q + static_cast<size_t>(CGF_AW(tr0 + r)) * m.stride_w) + (ln % (C * 4)) * 128; pl_in = ns; } }
    if (tid < LN) for (int q = AH; q < CGF_L2; q++) if (q < pl_in) asm volatile("prefetch.global.L2 [%0];" :: "l"(pl2 + static_cast<size_t>(q) * 512 * C));
#endif
#ifdef CGF_L2X     // the same for the inputs: every 128 tokens are shared by the blocks of all rows; 32 C bytes of a token per stage
    const uint8_t* px2 = nullptr; int px_in = 1 << 30; { if (tid < L::BT && (static_cast<int>(blockIdx.y) & 3) == (tid & 3) && tb + tid < T) { px2 = reinterpret_cast<const uint8_t*>(X + static_cast<size_t>(tb + tid) * m.K); px_in = ns; } }
#endif
    CGF_CK(1);
    #pragma unroll
    for (int q = 0; q < AH; q++) issue(q, q * SB);
    asm volatile("cp.async.wait_all;"); __syncthreads(); CGF_CK(2);
    // Stage q may start once every warp has begun stage q - 1: the copies of stage q are then complete and nobody needs the buffer of stage q - 2 any more.
    const uint32_t pl = pa + (lane & (WARPS - 1)) * 4, wr = S0 + rg * 1024 * C + lane * 16, xr = S0 + WB + tg * 2048 + lane * 8; uint32_t ro = 0u, io = AH * SB;
    for (int q = 0; q < ns; q++) {
        while (!__all_sync(0xffffffffu, cg_lprog(pl) >= q - 1)) {}
        issue(q + AH, io); io = io == (P - 1) * SB ? 0u : io + SB;
#ifdef CGF_L2
        if (tid < LN && q + CGF_L2 < pl_in) asm volatile("prefetch.global.L2 [%0];" :: "l"(pl2 + static_cast<size_t>(q + CGF_L2) * 512 * C));
#endif
#ifdef CGF_L2X
        if (!(q & (4 / C - 1)) && q + CGF_L2X < px_in) asm volatile("prefetch.global.L2 [%0];" :: "l"(px2 + static_cast<size_t>(q + CGF_L2X) * 32 * C));
#endif
        asm volatile("cp.async.wait_group %0;" :: "n"(AH - 1)); __syncwarp(); __threadfence_block();
        if (lane == 0) cg_sprog(pa + wid * 4, q);
        const uint32_t wa = wr + ro, xa = xr + ro;
        CgFor<0, C>::go([&](auto ic) {
            constexpr int i = decltype(ic)::value; const uint4 u = cg_l128<i * 512>(wa), v = cg_l128<i * 512 + 512 * C>(wa); const uint32_t a0[4] = {u.x, u.y, u.z, u.w}, a1[4] = {v.x, v.y, v.z, v.w};
            CgFor<0, NB>::go([&](auto nc) { constexpr int n = decltype(nc)::value; const uint2 y = cg_l64<i * 4096 + n * 256>(xa); cg_mma(acc[0][n], a0, y.x, y.y); cg_mma(acc[1][n], a1, y.x, y.y); });
        });
        ro = ro == (P - 1) * SB ? 0u : ro + SB;
    }
    CGF_CK(3);
    cg_store<NB, true>(J, tr0 + rg * 2, lane, tb + tg * NB * 8, T, acc[0], X, XT, S); CGF_CK(4); cg_store<NB, true>(J, tr0 + rg * 2 + 1, lane, tb + tg * NB * 8, T, acc[1], X, XT, S); CGF_CK(5);
#ifdef CGL_CLK
    if (lane == 0) { const int b = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x; if (b < 2048) { long long* o = cg_clk + b * 128 + wid * 8; for (int i = 0; i < 6; i++) o[i] = ck[i]; unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); o[6] = sm; } }
#endif
}
}  // namespace nc422
