#pragma once
// R09: second matrix of an expert (W2), only the columns with a non-zero input are staged and multiplied.
// Same bits as can_w2_kernel: (1) one tensor-core instruction adds 32 products and their order does not matter, (2) a group of 32 columns without input adds exactly nothing (both: mma_sem.cu).
// Every active column keeps its place inside a word (column & 3), so the stored rotation of the words still fits. Groups of 32 columns are never mixed: each has its own scales.
// What limits the speed (w2_bench.cu, mma_lat.cu): an SM has 100 KB of shared memory, so blocks must be small enough for four at once; and an SM issues four instructions per cycle, so the
// loop around each tensor-core instruction must be short; and shared memory delivers 64 bytes per cycle, so the weights are turned (rows <-> columns) once when they arrive and every lane reads
// just its 4 bytes. A group takes one or two units of 16 columns at fixed places; empty places hold a zero input and the number of some other column (zero times any weight adds nothing).
namespace nc422 {
using namespace canon;
static constexpr int W2_U = 8, W2_NS = 63, W2_GL = 8 + W2_NS * W2_U, W2_XR = W2_NS * W2_U * 16;       // units per stage, most stages, 16-bit words of plan per job, bytes of a token's inputs
// plan of a job: [0] stages; [8 + 8 r + u] unit u of stage r: group << 1 | (group has two units) << 9 | (last group of the stage) << 11. A stage stays inside one column quarter (56 groups) and 16 groups.
// cl: [stage][8 units][4 quads][4] 16-bit column numbers; xc: inputs of a token in the same order. grid (tokens per job, n), 256 threads
__global__ void w2_pack_kernel(const CanJob* __restrict__ jobs, const uint8_t* __restrict__ he, const uint32_t* __restrict__ um, int BN, uint16_t* __restrict__ gl, uint2* __restrict__ cl, uint8_t* __restrict__ xc) {
    const int j = blockIdx.y, tk = blockIdx.x, b = threadIdx.x; const CanJob& J = jobs[j];
    if (tk >= J.K) return;
    __shared__ uint8_t s_n[256]; __shared__ uint8_t s_at[256][2], s_end[4][64]; __shared__ int s_ns[4];      // place of a group: stage inside its quarter, unit
    uint32_t r[4]; int nq = 0; const uint32_t m = b < 224 ? __ldg(um + j * 224 + b) : 0u;
    #pragma unroll
    for (int k = 0; k < 4; k++) { r[k] = (m >> k) & 0x11111111u; nq = max(nq, __popc(r[k])); }
    s_n[b] = static_cast<uint8_t>(nq > 4 ? 2 : nq > 0);
    __syncthreads();
    if (b >= 224 && (b & 7) == 0) {                                      // four threads, a quarter each, cut the groups into stages
        const int q = (b - 224) >> 3; int s = -1, u = W2_U, b0 = 0;
        for (int i = 0; i < 56; i++) {
            const int w = s_n[q * 56 + i]; if (!w) continue;
            if (u + w > W2_U || i - b0 >= 16) { if (s >= 0) s_end[q][s] = static_cast<uint8_t>(u); s++; u = 0; b0 = i; }
            s_at[q * 56 + i][0] = static_cast<uint8_t>(s); s_at[q * 56 + i][1] = static_cast<uint8_t>(u); u += w;
        }
        if (s >= 0) s_end[q][s] = static_cast<uint8_t>(u);
        s_ns[q] = s + 1;
    }
    __syncthreads();
    uint16_t* G = gl + j * W2_GL; const int n0 = s_ns[0], n1 = n0 + s_ns[1], n2 = n1 + s_ns[2], ns = n2 + s_ns[3];
    if (tk == 0) {
        if (b == 0) G[0] = static_cast<uint16_t>(ns);
        for (int i = b; i < ns * W2_U; i += 256) {                       // unused units
            const int s = i >> 3, q = (s >= n0) + (s >= n1) + (s >= n2), l = s - (q == 0 ? 0 : q == 1 ? n0 : q == 2 ? n1 : n2);
            if ((i & 7) >= s_end[q][l]) { G[8 + i] = 0xffffu;
                #pragma unroll
                for (int k = 0; k < 4; k++) cl[(j * W2_NS * W2_U + i) * 4 + k] = make_uint2(0u, 0u); }
        }
    }
    if (!nq) return;
    const int q = b / 56, at = ((q == 0 ? 0 : q == 1 ? n0 : q == 2 ? n1 : n2) + s_at[b][0]) * W2_U + s_at[b][1], w = nq > 4 ? 2 : 1;
    if (tk == 0) { const uint16_t e = static_cast<uint16_t>(b << 1 | (w - 1) << 9 | (s_at[b][1] + w == s_end[q][s_at[b][0]]) << 11); G[8 + at] = e; if (w == 2) G[9 + at] = e; }
    const uint2 mr = __ldg(reinterpret_cast<const uint2*>(J.meta) + b); const size_t row = static_cast<size_t>(j) * BN + tk;
    const uint32_t* p = reinterpret_cast<const uint32_t*>(he + row * MOE_HIDDEN + b * 32); uint32_t* o = reinterpret_cast<uint32_t*>(xc + row * W2_XR + at * 16);
    const uint32_t any = mr.y + __popc(mr.x & ((1u << (__ffs(m) - 1)) - 1u));
    for (int i = 0; i < 4 * w; i++) {
        uint32_t v = 0u, c4[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) { c4[k] = any; if (r[k]) { const int c = __ffs(r[k]) - 1; r[k] &= r[k] - 1u; v |= __ldg(p + (c >> 2)) & (0xffu << (8 * k)); c4[k] = mr.y + __popc(mr.x & ((1u << (c + k)) - 1u)); } }
        o[i] = v; if (tk == 0) cl[(j * W2_NS * W2_U + at) * 4 + i] = make_uint2(c4[0] | c4[1] << 16, c4[2] | c4[3] << 16);
    }
}
__device__ __forceinline__ uint32_t w2_l8(uint32_t a) { uint32_t v; asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ uint32_t w2_l16(uint32_t a) { uint32_t v; asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
template <int O> __device__ __forceinline__ uint32_t w2_l32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1+%2];" : "=r"(v) : "r"(a), "n"(O)); return v; }
template <int O> __device__ __forceinline__ uint2 w2_l64(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0, %1}, [%2+%3];" : "=r"(v.x), "=r"(v.y) : "r"(a), "n"(O)); return v; }
template <int N, int NT, int S> struct W2B { static __device__ __forceinline__ void go(uint32_t ba, uint32_t (&bq)[NT][2], int f) { bq[N][f] = w2_l32<S * N>(ba); W2B<N + 1, NT, S>::go(ba, bq, f); } };
template <int NT, int S> struct W2B<NT, NT, S> { static __device__ __forceinline__ void go(uint32_t, uint32_t (&)[NT][2], int) {} };
template <bool V> struct W2Flag { static constexpr bool value = V; };
// Block = 128 rows x NT*8 tokens: 4 warps of 32 rows (two tensor-core tiles of 16 rows, which share the inputs, the addresses and the loop). grid (12, n), 128 threads
template <int NT>
__global__ __launch_bounds__(128, 4) void w2_sparse_kernel(const CanJob* __restrict__ jobs, const uint8_t* __restrict__ hs, const uint16_t* __restrict__ gl, const uint2* __restrict__ cl, const uint8_t* __restrict__ xc, float* __restrict__ part) {
    constexpr int BN = NT * 8, TH = 128;
    struct Sh { uint4 W[2][W2_U * 64], B[2][W2_U * BN], f[14 * BN]; uint16_t g[W2_GL]; uint32_t base; };
    __shared__ __align__(16) Sh S;
    const int jb = blockIdx.y, tid = threadIdx.x, sec = blockIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, rb = sec * 128 + wid * 32;
    const CanJob& J = jobs[jb]; const int K = J.K;
    if (tid == 0) *const_cast<volatile uint32_t*>(&S.base) = static_cast<uint32_t>(__cvta_generic_to_shared(&S));
    // Weights arrive in whole pieces of 64 bytes (the 128 rows of this block), two stages ahead: four neighbouring threads take a quad, thread t of them 32 rows
    const uint8_t* wq = J.w2c + sec * 64 + t * 16; const uint2* C = cl + jb * (W2_NS * W2_U * 4) + (tid >> 2);
    uint2 cn = __ldg(C); uint4 v[2][4];                                  // column numbers of the next stage to request; weights on their way
    const uint2 c1 = __ldg(C + W2_U * 4);
    const uint4* sp = reinterpret_cast<const uint4*>(J.s2 + static_cast<size_t>(rb + 2 * g + (t == 1 ? 1 : 0)) * 64);      // lanes 0 and 1 of a group carry the scales of their rows
    for (int x = tid; x < W2_GL / 8; x += TH) can_async16(reinterpret_cast<uint4*>(S.g) + x, gl + jb * W2_GL + x * 8, true);
    for (int x = tid; x < 14 * BN; x += TH) { const int tk = x / 14; can_async16(&S.f[x], hs + (tk < K ? (static_cast<size_t>(jb) * BN + tk) * 224 + (x % 14) * 16 : 0), tk < K); }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u); uint4 sc[2] = {z4, z4}, scn[2] = {z4, z4}; if (t < 2) { scn[0] = __ldg(sp); scn[1] = __ldg(sp + 64); }
    constexpr int NB = (W2_U * BN + TH - 1) / TH; const uint8_t* bs[NB]; uint32_t bd[NB]; bool bon[NB];
    #pragma unroll
    for (int i = 0; i < NB; i++) { const int x = tid + i * TH, bt = x % BN, bu = x / BN; bon[i] = bt < K && x < W2_U * BN; bs[i] = xc + (bon[i] ? (static_cast<size_t>(jb) * BN + bt) * W2_XR + bu * 16 : 0); bd[i] = ((bt & 7) + 8 * (bu + W2_U * (bt >> 3))) * 16; }
    asm volatile("cp.async.wait_all;"); __syncthreads();
    const uint32_t S0 = *const_cast<volatile uint32_t*>(&S.base); const int ns = S.g[0];      // read back so that the compiler keeps the address instead of computing it again and again
    const uint32_t B0 = S0 + static_cast<uint32_t>(offsetof(Sh, B));
    auto loadw = [&](int r, uint4 (&o)[4], uint2 c) {
        if (r >= ns) return;
        o[0] = __ldg(reinterpret_cast<const uint4*>(wq + (c.x & 0xffffu) * 768u)); o[1] = __ldg(reinterpret_cast<const uint4*>(wq + (c.x >> 16) * 768u));
        o[2] = __ldg(reinterpret_cast<const uint4*>(wq + (c.y & 0xffffu) * 768u)); o[3] = __ldg(reinterpret_cast<const uint4*>(wq + (c.y >> 16) * 768u));
    };
    const uint32_t wo = S0 + t * 2048 + (tid >> 2) * 32;
    // word j of the output: rows 2 j and 2 j + 1, the weights of column k at bits 8 k + 2 and 8 k + 6. A stored word has row i of column k at bit 2 + 8 k + 4 i (mod 32)
    auto turn = [](uint32_t at, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        const uint32_t m0 = 0x000003fcu, m1 = 0x0003fc00u, m2 = 0x03fc0000u, m3 = 0xfc000003u;
        const uint32_t x = can_sel(can_sel(a, b, m0), can_sel(c, d, m2), m0 | m1), y = can_sel(can_sel(a, b, m1), can_sel(c, d, m3), m1 | m2), z = can_sel(can_sel(a, b, m2), can_sel(c, d, m0), m2 | m3), w = can_sel(can_sel(a, b, m3), can_sel(c, d, m1), m3 | m0);
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(at), "r"(x), "r"(__funnelshift_rc(y, y, 8)), "r"(__funnelshift_rc(z, z, 16)), "r"(__funnelshift_rc(w, w, 24)) : "memory");
    };
    auto put = [&](int r, const uint4 (&o)[4]) {
        const uint32_t at = wo + (r & 1) * (W2_U * 1024);
        turn(at, o[0].x, o[1].x, o[2].x, o[3].x); turn(at + 16, o[0].y, o[1].y, o[2].y, o[3].y); turn(at + 1024, o[0].z, o[1].z, o[2].z, o[3].z); turn(at + 1040, o[0].w, o[1].w, o[2].w, o[3].w);
    };
    auto loadb = [&](int r) {
        #pragma unroll
        for (int i = 0; i < NB; i++) if (tid + i * TH < W2_U * BN) asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(B0 + bd[i] + (r & 1) * (W2_U * BN * 16)), "l"(bs[i] + (bon[i] ? r * (W2_U * 16) : 0)), "r"(bon[i] ? 16 : 0));
    };
    float acc[2][NT][4];
    #pragma unroll
    for (int h = 0; h < 2; h++)
        #pragma unroll
        for (int n = 0; n < NT; n++) acc[h][n][0] = acc[h][n][1] = acc[h][n][2] = acc[h][n][3] = 0.0f;
    const uint32_t w0 = S0 + wid * 2048 + t * 32 + g * 4, b1 = B0 + (4 * g + t) * 4, f0 = S0 + static_cast<uint32_t>(offsetof(Sh, f)) + g * 224, u0 = S0 + static_cast<uint32_t>(offsetof(Sh, g)) + 16;
    const uint8_t* sx[2] = {nullptr, nullptr}; uint32_t sb[2] = {0u, 0u}; int cur = -1; const bool t0 = t == 0; bool ex = false;
    if (ns) { loadb(0); loadw(0, v[0], cn); loadw(1, v[1], c1); put(0, v[0]); cn = ns > 2 ? __ldg(C + 2 * W2_U * 4) : cn; }
    asm volatile("cp.async.wait_all;"); __syncthreads();
    for (int r = 0; r < ns; r += 1) {
        // one step: stage r is complete in shared memory; stage r + 1 has been requested into v[(r + 1) & 1]
        auto step = [&](uint4 (&nx)[4], uint4 (&fr)[4]) {
            loadw(r + 2, fr, cn); if (r + 3 < ns) cn = __ldg(C + (r + 3) * (W2_U * 4));
            if (r + 1 < ns) { loadb(r + 1); put(r + 1, nx); }
        };
        if (r & 1) step(v[0], v[1]); else step(v[1], v[0]);
        uint32_t ua = u0 + r * (W2_U * 2), wa = w0 + (r & 1) * (W2_U * 1024), ba = b1 + (r & 1) * (W2_U * BN * 16), e = w2_l16(ua);
        const int b0 = (e >> 1) & 255u, qr = b0 >= 168 ? 3 : b0 >= 112 ? 2 : b0 >= 56, c0 = b0 - qr * 56;
        if (qr != cur) {
            #pragma unroll
            for (int h = 0; h < 2; h++) if (t < 2) { sc[h] = qr == cur + 1 ? scn[h] : __ldg(sp + h * 64 + qr); if (qr < 3) scn[h] = __ldg(sp + h * 64 + qr + 1); sb[h] = (sc[h].w >> 16) & 0xffu; sx[h] = sc[h].w >> 24 ? J.s2 + NAT_P2 + static_cast<size_t>(sc[h].x) * 56 - qr * 56 : nullptr; }
            cur = qr; ex = __any_sync(0xffffffffu, sx[0] != nullptr || sx[1] != nullptr);
        }
        // 2-bit scale steps of the (at most 16) groups of this stage in one word, group b at bit 2 b mod 32
        const uint32_t m = (1u << (2 * (c0 & 15))) - 1u; uint32_t cw[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) { const uint4& q = sc[h]; const uint32_t x = can_sel(c0 < 16 ? q.y : c0 < 32 ? q.z : q.w, c0 < 16 ? q.x : c0 < 32 ? q.y : c0 < 48 ? q.z : q.w, m); cw[h] = __funnelshift_rc(x, x, 16 * (qr & 1)); }
        auto run = [&](auto EX) {
            for (;;) {
                uint32_t a[2][4], bq[NT][2], sfa[2]; const uint32_t b = (e >> 1) & 255u;
                #pragma unroll
                for (int h = 0; h < 2; h++) { sfa[h] = sb[h] + (__funnelshift_rc(cw[h], 0u, e & 31u) & 3u); if (decltype(EX)::value && sx[h]) sfa[h] = __ldg(sx[h] + b); }
                auto half = [&](int f) {
                    #pragma unroll
                    for (int h = 0; h < 2; h++) { const uint32_t x = h ? w2_l32<1024>(wa) : w2_l32<0>(wa); a[h][f * 2] = x & 0x3c3c3c3cu; a[h][f * 2 + 1] = __funnelshift_rc(x, x, 4) & 0x3c3c3c3cu; }
                    W2B<0, NT, 128 * W2_U>::go(ba, bq, f);
                    wa += 128; ba += 128; ua += 2;
                };
                half(0);
                if (e & 0x200u) half(1); else {
                    a[0][2] = a[0][3] = a[1][2] = a[1][3] = 0u;
                    #pragma unroll
                    for (int n = 0; n < NT; n++) bq[n][1] = 0u; }
                #pragma unroll
                for (int n = 0; n < NT; n++) {
                    const uint32_t sfb = t0 ? w2_l8(f0 + b + n * 1792) : 0u;
                    #pragma unroll
                    for (int h = 0; h < 2; h++)
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                                     : "+f"(acc[h][n][0]), "+f"(acc[h][n][1]), "+f"(acc[h][n][2]), "+f"(acc[h][n][3])
                                     : "r"(a[h][0]), "r"(a[h][1]), "r"(a[h][2]), "r"(a[h][3]), "r"(bq[n][0]), "r"(bq[n][1]), "r"(sfa[h]), "r"(sfb));
                }
                if (e & 0x800u) break;
                e = w2_l16(ua);
            }
        };
        if (ex) run(W2Flag<true>{}); else run(W2Flag<false>{});
        asm volatile("cp.async.wait_all;"); __syncthreads();
    }
    // 32 rows x 8 tokens per warp and fragment, turned in shared memory so that every lane writes four neighbouring rows at once
    float* out = part + static_cast<size_t>(J.row) * MOE_LATENT + rb; float* buf = reinterpret_cast<float*>(&S) + wid * 256;
    #pragma unroll
    for (int n = 0; n < NT; n++) {
        if (n * 8 >= K) break;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            #pragma unroll
            for (int q = 0; q < 2; q++) { float* b = buf + (t * 2 + q) * 16 + 2 * g; b[0] = acc[h][n][q]; b[1] = acc[h][n][2 + q]; }
            __syncwarp();
            if (n * 8 + g < K) *reinterpret_cast<float4*>(out + static_cast<size_t>(n * 8 + g) * MOE_LATENT + h * 16 + t * 4) = *reinterpret_cast<const float4*>(buf + g * 16 + t * 4);
            __syncwarp();
        }
    }
}
}  // namespace nc422
