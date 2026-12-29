#pragma once
// R09: dense kernel for 17-64 tokens. One block per SM holds all tile rows the SM has to do (up to 24 warps), so every row is under way from start to end. The rows share the inputs
// through a ring in shared memory; the fixed part of the weights arrives there by asynchronous copies. Registers hold only sums, extra words and the fragment in use.
// W warps take turns on a row (few rows per SM). Only matrices without plain BF16 columns. Same arithmetic, same bits.
namespace nc422 {
// WMAX warps per block, inputs of RING quads in shared memory (102,400 bytes per SM: inputs RING * NT KB, weights 2.5 KB per warp, sums half a KB per row and NT if W > 1), AHEAD quads requested early
template <int NT, int W> struct CgShare {
    static constexpr int WMAX = W == 1 ? (NT > 6 ? 20 : 24) : NT > 6 ? 10 : 12, RING = W == 1 ? 4 : NT > 6 ? 6 : 8, AHEAD = 2 * W;
    static_assert(RING * NT * 1024 + WMAX * 2560 + (W > 1 ? WMAX / W * NT * 512 : 0) + 256 <= 102400, "shared memory");
};
template <int NT, int W>
__global__ __launch_bounds__(CgShare<NT, W>::WMAX * 32, 1) void cg_share_kernel(const C12Jobs js, const __nv_bfloat16* __restrict__ X, int T) {
    constexpr int WMAX = CgShare<NT, W>::WMAX, RING = CgShare<NT, W>::RING, AHEAD = CgShare<NT, W>::AHEAD;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, rw = wid / W, me = wid % W, RB = (blockDim.x >> 5) / W, trg = blockIdx.x * RB + rw, AR = min(RB, js.start[js.n] - static_cast<int>(blockIdx.x) * RB);
    __shared__ __align__(16) uint32_t s_W[WMAX][2][320]; __shared__ __align__(16) uint32_t s_X[RING][4][NT][64];
    __shared__ volatile int s_turn[WMAX], s_xq[RING]; __shared__ float s_acc[W > 1 ? WMAX / W : 1][NT][4][32];
    if (tid < WMAX) s_turn[tid] = 0; if (tid < RING) s_xq[tid] = -1;
    if (T < NT * 8) for (int i = tid; i < RING * 4 * NT * 64; i += blockDim.x) (&s_X[0][0][0][0])[i] = 0u;
    __syncthreads();
    if (rw >= AR) return;                                                   // no barrier after this point
    int j = 0; while (trg >= js.start[j + 1]) j++;
    const C12Job& J = js.j[j]; const C12Mat& m = J.m; const int tr = trg - js.start[j];
    CgRow<true> R(m, tr, lane); R.step = W; const int nq = m.K >> 6;
    const uint32_t sW = static_cast<uint32_t>(__cvta_generic_to_shared(&s_W[wid][0][0])), sX = static_cast<uint32_t>(__cvta_generic_to_shared(&s_X[0][0][0][0]));
    // weights of quad qd into stage st: 80 pieces of 16 bytes; extra words straight into registers
    auto issue_w = [&](int qd, int st, C11Extra& e, uint32_t& hd) {
        if (qd >= nq) return;
        hd = R.head(qd); const int a = hd >> 18; e.h = hd; e.nw = (R.head(qd + 1) >> 18) - a;
        if ((qd & 31) >= 8 && (qd & 31) < 8 + W) { const int b = (qd >> 5) + 1, i = b * 32 + lane; const uint32_t v = i <= nq ? __ldg(R.hrow + i) : 0u; if (b & 1) R.H[1] = v; else R.H[0] = v; }
        const uint32_t *p = R.row + qd * 320, *x = R.xrow + a + lane;
        #pragma unroll
        for (int k = 0; k < 3; k++) { const int c = lane + k * 32; if (c < 80) cg_cp16(sW + st * 1280 + c * 16, p + c * 4); }
        if (lane < e.nw) e.x[0] = __ldg(x);
        if (e.nw > 32) { if (lane + 32 < e.nw) e.x[1] = __ldg(x + 32); if (e.nw > 64) { if (lane + 64 < e.nw) e.x[2] = __ldg(x + 64); if (lane + 96 < e.nw) e.x[3] = __ldg(x + 96); } }
    };
    auto mine_x = [&](int q) { return q < nq && q % W == me && (q / W) % AR == rw; };
    auto issue_x = [&](int q) {                                             // inputs of quad q: 8 pieces per token
        const int s = q % RING;
        #pragma unroll
        for (int k = 0; k < NT * 2; k++) {
            const int p = k * 32 + lane, tk = p >> 3, c = p & 7;
            if (tk < T) cg_cp16(sX + (((s * 4 + (c >> 1)) * NT + (tk >> 3)) * 64 + (tk & 7) * 8 + (c & 1) * 4) * 4, X + static_cast<size_t>(tk) * m.K + q * 64 + c * 8);
        }
    };
    float acc[NT][4]; C11Extra ea, eb; uint32_t ha, hb;
    #pragma unroll
    for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    // the first inputs and weights
    for (int q = 0; q < AHEAD; q++) if (mine_x(q)) issue_x(q);
    issue_w(me, 0, ea, ha);
    asm volatile("cp.async.commit_group;"); 
    int pub = -1; bool first = true;
    auto step = [&](int qd, int st, C11Extra& e, uint32_t hd, C11Extra& en, uint32_t& hn) {
        if (qd >= nq) return;
        issue_w(qd + W, st ^ 1, en, hn);
        const int qx = qd + AHEAD, was = pub; pub = -1;
        if (mine_x(qx)) {                                                   // the slot is free once every row has finished quad qx - RING
            while (!__all_sync(0xffffffffu, lane >= AR || s_turn[lane] > qx - RING)) {}
            __threadfence_block(); issue_x(qx); pub = qx;
        }
        asm volatile("cp.async.commit_group;"); asm volatile("cp.async.wait_group 1;"); __syncwarp(); __threadfence_block();
        if (first) { if (lane == 0) for (int q = 0; q < AHEAD; q++) if (mine_x(q)) s_xq[q % RING] = q; first = false; }
        else if (was >= 0 && lane == 0) s_xq[was % RING] = was;
        CgQuad o; o.base = (hd & 127u) * 0x00800080u; o.kind = (hd >> 7) & 1; const uint32_t* w = &s_W[wid][st][lane];
        e.z[0] = w[256]; e.z[1] = w[288]; c11_codes(o, e, lane);
        while (!__all_sync(0xffffffffu, s_turn[rw] == qd && s_xq[qd % RING] == qd)) {}
        __threadfence_block();
        if (W > 1 && qd) {
            #pragma unroll
            for (int n = 0; n < NT; n++)
                #pragma unroll
                for (int k = 0; k < 4; k++) acc[n][k] = s_acc[W > 1 ? rw : 0][n][k][lane];
        }
        const uint32_t* xs = &s_X[qd % RING][0][0][lane * 2];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            uint32_t a[4]; o.w[i][0] = w[i * 64]; o.w[i][1] = w[i * 64 + 32];
            if (o.kind) cg_frag<1>(o, i, a); else cg_frag<0>(o, i, a);
            #pragma unroll
            for (int n = 0; n < NT; n++) { const uint2 y = *reinterpret_cast<const uint2*>(xs + (i * NT + n) * 64); cg_mma(acc[n], a, y.x, y.y); }
        }
        if (W > 1 && qd + 1 < nq) {
            #pragma unroll
            for (int n = 0; n < NT; n++)
                #pragma unroll
                for (int k = 0; k < 4; k++) s_acc[W > 1 ? rw : 0][n][k][lane] = acc[n][k];
        }
        __threadfence_block(); __syncwarp();
        if (lane == 0) s_turn[rw] = qd + 1;
    };
    for (int qd = me; qd < nq; qd += 2 * W) { step(qd, 0, ea, ha, eb, hb); step(qd + W, 1, eb, hb, ea, ha); }
    if ((nq - 1) % W == me) cg_store<NT>(J, tr, lane, 0, T, acc, X);
}
}  // namespace nc422
