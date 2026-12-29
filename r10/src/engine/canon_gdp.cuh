#pragma once
// R08: one GDP path for prefill, decode, MTP verification and many users. A group is a run of consecutive tokens of one request.
// State lives in registers across the run. Runs with drafts leave it unwritten until the accepted length is known (gdp_commit); n = 1 or 1024 execute the same instructions per token.
#include "canon.hpp"
#include "gdp_batched_kernels.cuh"

namespace nc422 {
using namespace canon;

// grid (28, T/16), 128 threads: causal conv + SiLU, out of place. A thread walks 4 channels over 16 tokens and keeps the last three inputs. grp_of[t] = group of token t
static constexpr int GDP_CONV_BT = 16;
__global__ void gdpu_conv_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                                 const __nv_bfloat16* __restrict__ qw, const __nv_bfloat16* __restrict__ kw, const __nv_bfloat16* __restrict__ vw,
                                 __nv_bfloat16* __restrict__ qs, __nv_bfloat16* __restrict__ ks, __nv_bfloat16* __restrict__ vs,
                                 const GdpGrp* __restrict__ gs, const uint8_t* __restrict__ grp_of, int layer, int T) {
    static_assert(GDP_CONV_CH_LOCAL == 14080, "channels");
    int c = blockIdx.x * 512 + threadIdx.x * 4; const int t0 = blockIdx.y * GDP_CONV_BT, t1 = min(T, t0 + GDP_CONV_BT);
    if (c >= GDP_CONV_CH_LOCAL) return;
    const size_t wo = layer * GDP_WIN_N + static_cast<size_t>(c) * 3;
    const __nv_bfloat16 *x, *w; __nv_bfloat16* o; int C;
    if (c < 2560) { x = q; w = qw; o = qs; C = 2560; } else if (c < 10240) { c -= 2560; x = k; w = kw; o = ks; C = 7680; } else { c -= 10240; x = v; w = vw; o = vs; C = 3840; }
    auto un = [](uint2 u, float f[4]) { f[0] = __uint_as_float(u.x << 16); f[1] = __uint_as_float(u.x & 0xffff0000u); f[2] = __uint_as_float(u.y << 16); f[3] = __uint_as_float(u.y & 0xffff0000u); };
    float W[4][4], h[4][4];                                   // W[channel][tap], h[tap][channel]
    #pragma unroll
    for (int i = 0; i < 4; i++) un(__ldg(reinterpret_cast<const uint2*>(w + 4 * (c + i))), W[i]);
    for (int t = t0; t < t1; t++) {
        const GdpGrp& g = gs[grp_of ? grp_of[t] : 0]; const int i = t - g.t0;
        if (t == t0 || i == 0) {
            const __nv_bfloat16* win = g.win + wo;
            #pragma unroll
            for (int j = 0; j < 3; j++) {
                const int b = i - 3 + j;
                if (b >= 0) un(__ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(g.t0 + b) * C + c)), h[j]);
                else {
                    #pragma unroll
                    for (int a = 0; a < 4; a++) h[j][a] = __bfloat162float(win[a * 3 + b + 3]);
                }
            }
        }
        un(__ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(t) * C + c)), h[3]);
        __nv_bfloat16 r[4];
        #pragma unroll
        for (int a = 0; a < 4; a++) {
            const float z = fmaf(h[3][a], W[a][3], fmaf(h[2][a], W[a][2], fmaf(h[1][a], W[a][1], h[0][a] * W[a][0])));
            r[a] = __float2bfloat16(z / (1.0f + expf(-z)));
        }
        *reinterpret_cast<uint2*>(o + static_cast<size_t>(t) * C + c) = *reinterpret_cast<const uint2*>(r);
        #pragma unroll
        for (int j = 0; j < 3; j++)
            #pragma unroll
            for (int a = 0; a < 4; a++) h[j][a] = h[j + 1][a];
    }
}
// window after the first n tokens starting at t0
__device__ __forceinline__ void gdpu_win_body(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, int t0, int n, __nv_bfloat16* wbase, int layer) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= GDP_CONV_CH_LOCAL) return;
    __nv_bfloat16* win = wbase + layer * GDP_WIN_N + static_cast<size_t>(c) * 3;
    const __nv_bfloat16* x; int C;
    if (c < 2560) { x = q; C = 2560; } else if (c < 10240) { c -= 2560; x = k; C = 7680; } else { c -= 10240; x = v; C = 3840; }
    const __nv_bfloat16 old[3] = {win[0], win[1], win[2]};
    #pragma unroll
    for (int j = 0; j < 3; j++) { const int b = n - 3 + j; win[j] = b >= 0 ? x[static_cast<size_t>(t0 + b) * C + c] : old[b + 3]; }
}
// grid (55, groups)
__global__ void gdpu_win_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                                const GdpGrp* __restrict__ gs, int layer) {
    const GdpGrp& g = gs[blockIdx.y];
    if (!g.defer) gdpu_win_body(q, k, v, g.t0, g.n, g.win, layer);
}
// grid (55, requests, layers)
__global__ void gdpu_win_commit_kernel(GdpJournal j, GdpCommit c, int l0) {
    const GdpKeep& g = c.g[blockIdx.y]; const int l = l0 + blockIdx.z; const size_t o = static_cast<size_t>(l) * JR_T;
    gdpu_win_body(j.q + o * 2560, j.k + o * 7680, j.v + o * 3840, g.t0, g.n, g.win, l);
}
// The recurrence of one head and token: S <- decay S, then for u = 0 1 2: S += rate_u (v_u - S k_u) k_u^T, output S q (k_u, q normalized).
// Computed with one round of inner products: p_u = S_old k_u, p_q = S_old q for the raw vectors, then
//   d_u = decay s_u p_u + sum_{j<u} e_j s_u (k_j.k_u),  e_u = (v_u - d_u) rate_u s_u,  out = decay s_q p_q + sum e_u s_q (k_u.q),  S = decay S + sum e_u k_u^T.
// Same values in exact arithmetic, a quarter of the dependent steps. Everything without S is prepared per token here.
struct GdpMeta { float a[4]; float e[3], decay; float g01, g02, g12, h0; float h1, h2, pad[2]; };
static_assert(sizeof(GdpMeta) == 64, "meta");
// grid (heads, T), 32 threads
__global__ void gdpu_meta_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ dec, const __nv_bfloat16* __restrict__ beta,
                                 const __nv_bfloat16* __restrict__ A_log, const __nv_bfloat16* __restrict__ dt_bias, float* __restrict__ meta) {
    const int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    float x[4][4];                                            // k0 k1 k2 q
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        const __nv_bfloat16* p = u < 3 ? k + static_cast<size_t>(t) * 7680 + (h * 3 + u) * 128 : q + static_cast<size_t>(t) * 2560 + h * 128;
        const uint2 w = __ldg(reinterpret_cast<const uint2*>(p + lane * 4));
        x[u][0] = __uint_as_float(w.x << 16); x[u][1] = __uint_as_float(w.x & 0xffff0000u); x[u][2] = __uint_as_float(w.y << 16); x[u][3] = __uint_as_float(w.y & 0xffff0000u);
    }
    auto dot = [&](int a, int b) { return cp2_warp_sum(fmaf(x[a][3], x[b][3], fmaf(x[a][2], x[b][2], fmaf(x[a][1], x[b][1], x[a][0] * x[b][0])))); };
    float s[4];
    #pragma unroll
    for (int u = 0; u < 4; u++) s[u] = rsqrtf(dot(u, u) + 1e-6f);
    s[3] *= 1.0f / sqrtf(128.0f);
    const float k01 = dot(0, 1), k02 = dot(0, 2), k12 = dot(1, 2), q0 = dot(0, 3), q1 = dot(1, 3), q2 = dot(2, 3);
    if (lane != 0) return;
    const float a = __bfloat162float(dec[static_cast<size_t>(t) * 20 + h]) + __bfloat162float(dt_bias[h]), sp = (a > 20.0f) ? a : log1pf(expf(a));
    GdpMeta m; m.decay = expf(fmaxf(-20.0f, -expf(__bfloat162float(A_log[h])) * sp));
    #pragma unroll
    for (int u = 0; u < 4; u++) m.a[u] = m.decay * s[u];
    #pragma unroll
    for (int u = 0; u < 3; u++) m.e[u] = s[u] / (1.0f + expf(-__bfloat162float(beta[static_cast<size_t>(t) * 60 + h * 3 + u])));
    m.g01 = s[1] * k01; m.g02 = s[2] * k02; m.g12 = s[2] * k12; m.h0 = s[3] * q0; m.h1 = s[3] * q1; m.h2 = s[3] * q2; m.pad[0] = m.pad[1] = 0.0f;
    reinterpret_cast<GdpMeta*>(meta)[static_cast<size_t>(t) * GDP_HEADS_LOCAL + h] = m;
}
// 128 threads (tid) for half a head (hb), 8 rows of S per warp, no synchronisation between warps. OUT: compute the outputs; without it only the state is advanced, by the same operations
template <bool OUT>
__device__ __forceinline__ void gdpu_recur_body(int hb, int tid, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                                                const float* __restrict__ meta, int t0, int n, float* state, bool store, int layer, float* __restrict__ raw) {
    constexpr int NU = OUT ? 4 : 3;
    const int h = hb >> 1, lane = tid & 31, r0 = (hb & 1) * 32 + (tid >> 5) * 8, own = r0 + (lane >> 2);   // own: row this lane solves
    const size_t so = layer * GDP_STATE_N + static_cast<size_t>(h) * 64 * 128 + r0 * 128 + lane * 4;
    float4* S = reinterpret_cast<float4*>(state + so);
    float s[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++) { const float4 f = S[i * 32]; s[i][0] = f.x; s[i][1] = f.y; s[i][2] = f.z; s[i][3] = f.w; }
    struct In { uint2 x[4]; __nv_bfloat16 v[3]; float4 m[4]; };
    auto fetch = [&](size_t t, In& o) {
        const __nv_bfloat16 *kt = k + t * 7680 + h * 384 + lane * 4, *vt = v + t * 3840 + h * 192 + own;
        #pragma unroll
        for (int u = 0; u < 3; u++) { o.x[u] = __ldg(reinterpret_cast<const uint2*>(kt + u * 128)); o.v[u] = vt[u * 64]; }
        if (OUT) o.x[3] = __ldg(reinterpret_cast<const uint2*>(q + t * 2560 + h * 128 + lane * 4));
        const float4* m = reinterpret_cast<const float4*>(meta) + (t * GDP_HEADS_LOCAL + h) * 4;
        #pragma unroll
        for (int i = 0; i < 4; i++) o.m[i] = __ldg(m + i);
    };
    auto put = [&](float4* D) {
        #pragma unroll
        for (int i = 0; i < 8; i++) D[i * 32] = make_float4(s[i][0], s[i][1], s[i][2], s[i][3]);
    };
    const bool b16 = lane & 16, b8 = lane & 8, b4 = lane & 4;
    auto step = [&](const In& cur, int i0) {
        const size_t t = t0 + i0;
        float x[4][4], d[4];
        #pragma unroll
        for (int u = 0; u < NU; u++) { x[u][0] = __uint_as_float(cur.x[u].x << 16); x[u][1] = __uint_as_float(cur.x[u].x & 0xffff0000u); x[u][2] = __uint_as_float(cur.x[u].y << 16); x[u][3] = __uint_as_float(cur.x[u].y & 0xffff0000u); }
        #pragma unroll
        for (int u = 0; u < NU; u++) {                        // rows are shared out while summing over the lanes: 16, 8, 4 halve the rows, 2, 1 finish the sum of row own
            float p[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) p[i] = fmaf(s[i][3], x[u][3], fmaf(s[i][2], x[u][2], fmaf(s[i][1], x[u][1], s[i][0] * x[u][0])));
            #pragma unroll
            for (int i = 0; i < 4; i++) { const float a = b16 ? p[i + 4] : p[i], b = b16 ? p[i] : p[i + 4]; p[i] = a + __shfl_xor_sync(0xffffffffu, b, 16); }
            #pragma unroll
            for (int i = 0; i < 2; i++) { const float a = b8 ? p[i + 2] : p[i], b = b8 ? p[i] : p[i + 2]; p[i] = a + __shfl_xor_sync(0xffffffffu, b, 8); }
            { const float a = b4 ? p[1] : p[0], b = b4 ? p[0] : p[1]; p[0] = a + __shfl_xor_sync(0xffffffffu, b, 4); }
            p[0] += __shfl_xor_sync(0xffffffffu, p[0], 2); p[0] += __shfl_xor_sync(0xffffffffu, p[0], 1);
            d[u] = p[0];
        }
        const float4 A = cur.m[0], E = cur.m[1], G = cur.m[2], H = cur.m[3];
        const float e0 = (__bfloat162float(cur.v[0]) - A.x * d[0]) * E.x;
        const float e1 = (__bfloat162float(cur.v[1]) - fmaf(e0, G.x, A.y * d[1])) * E.y;
        const float e2 = (__bfloat162float(cur.v[2]) - fmaf(e1, G.z, fmaf(e0, G.y, A.z * d[2]))) * E.z;
        if (OUT && (lane & 3) == 0) raw[(t * GDP_HEADS_LOCAL + h) * 64 + own] = fmaf(e2, H.y, fmaf(e1, H.x, fmaf(e0, G.w, A.w * d[3])));
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float c0 = __shfl_sync(0xffffffffu, e0, i * 4), c1 = __shfl_sync(0xffffffffu, e1, i * 4), c2 = __shfl_sync(0xffffffffu, e2, i * 4);
            #pragma unroll
            for (int j = 0; j < 4; j++) s[i][j] = fmaf(s[i][j], E.w, fmaf(c2, x[2][j], fmaf(c1, x[1][j], c0 * x[0][j])));
        }
    };
    // Inputs are fetched two tokens ahead into three buffers used in turn (copying a buffer would wait for its loads).
    In A, B, C;
    fetch(t0, A); if (n > 1) fetch(t0 + 1, B);
    for (int i = 0; i < n; i += 3) {
        if (i + 2 < n) fetch(t0 + i + 2, C);
        step(A, i);
        if (i + 3 < n) fetch(t0 + i + 3, A);
        if (i + 1 < n) step(B, i + 1);
        if (i + 4 < n) fetch(t0 + i + 4, B);
        if (i + 2 < n) step(C, i + 2);
    }
    if (store) put(S);
}
// grid (40 * 128 / threads, groups)
#ifdef GDP_REC_LT      // threads per block, blocks per SM
#define GDP_REC_BOUNDS __launch_bounds__(GDP_REC_LT, GDP_REC_LN)
#else
#define GDP_REC_BOUNDS
#endif
__global__ GDP_REC_BOUNDS void gdpu_recur_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                                  const float* __restrict__ meta, const GdpGrp* __restrict__ gs, int layer, float* __restrict__ raw) {
    const GdpGrp& g = gs[blockIdx.y]; const int i = blockIdx.x * blockDim.x + threadIdx.x;      // R09: any multiple of 128 threads; few large blocks leave whole SMs to the matrices that run at the same time
    gdpu_recur_body<true>(i >> 7, i & 127, q, k, v, meta, g.t0, g.n, g.state, !g.defer, layer, raw);
}
// grid (40, requests, layers)
__global__ void gdpu_recur_commit_kernel(GdpJournal j, GdpCommit c, int l0) {
    const GdpKeep& g = c.g[blockIdx.y]; const int l = l0 + blockIdx.z; const size_t o = static_cast<size_t>(l) * JR_T;
    gdpu_recur_body<false>(blockIdx.x, threadIdx.x, nullptr, j.ks + o * 7680, j.vs + o * 3840, j.meta + o * GDP_HEADS_LOCAL * 16, g.t0, g.n, g.state, true, l, nullptr);
}
static void gpu_gdp_commit(const GdpCommit& c, const GdpJournal& j, int layers, cudaStream_t st, int l0 = 0) {
    gdpu_win_commit_kernel<<<dim3(55, c.n_g, layers), 256, 0, st>>>(j, c, l0);
    gdpu_recur_commit_kernel<<<dim3(GDP_HEADS_LOCAL * 2, c.n_g, layers), 128, 0, st>>>(j, c, l0);
}
// grp_of may be null when there is a single group. qs/ks/vs must not alias q/k/v.
static void gpu_gdp_groups(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* qs, __nv_bfloat16* ks, __nv_bfloat16* vs,
                           const __nv_bfloat16* dec, const __nv_bfloat16* beta, const __nv_bfloat16* gate, const __nv_bfloat16* qw, const __nv_bfloat16* kw, const __nv_bfloat16* vw,
                           const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* o_norm_w, const GdpGrp* gs, int n_g, const uint8_t* grp_of,
                           int layer, int T, const GdpBatchedScratch& sc, __nv_bfloat16* mid_out, cudaStream_t st = mst::main_st) {
    gdpu_conv_kernel<<<dim3(28, (T + GDP_CONV_BT - 1) / GDP_CONV_BT), 128, 0, st>>>(q, k, v, qw, kw, vw, qs, ks, vs, gs, grp_of, layer, T);
    gdpu_win_kernel<<<dim3(55, n_g), 256, 0, st>>>(q, k, v, gs, layer);
    gdpu_meta_kernel<<<dim3(GDP_HEADS_LOCAL, T), 32, 0, st>>>(qs, ks, dec, beta, A_log, dt_bias, sc.meta);
    const int rt = T >= 512 ? 256 : 128;      // long prompts: matrices run next to this one and need whole SMs
    gdpu_recur_kernel<<<dim3(GDP_HEADS_LOCAL * 2 * 128 / rt, n_g), rt, 0, st>>>(qs, ks, vs, sc.meta, gs, layer, sc.raw);
    gdp_post_batched_kernel<<<dim3((GDP_HEADS_LOCAL + 7) / 8, T), 256, 0, st>>>(sc.raw, gate, o_norm_w, mid_out);
}
}  // namespace nc422
