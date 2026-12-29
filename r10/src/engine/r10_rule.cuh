#pragma once
// R10: the official rule for the scale of 32 activations (see nat_rows in native_format.hpp).
// Official (FlashInfer 0.7.6.post1, moe_swap_ab_kernel.py): the scale is the largest of all 32 activations / 448, rounded up to a power of two. Up to a36c, neurons whose W2 column is +-0 were
// treated as 0 before the maximum. Now: W1 rows of unused neurons with a norm above nat_tau are computed like the used ones. For the remaining rows |w| <= tau holds, so
//   |sum| <= |w| |x| (1 + error of the accumulation) and activation <= (|sum| (1 + d) + n)^2 =: B, d and n: errors of the tanh formula (rule_test.cu checks all FP32 numbers).
// If the scale of the computed values already covers B, no uncomputed row can raise it: the scale is the official one. Otherwise the kernel marks the group and can_fix_kernel computes all 32 rows.
#include "canon_moe.cuh"
namespace nc422 {
using namespace canon;
static constexpr float RULE_D = 1.002f, RULE_N = 2.0e-5f;       // margins: FP32 accumulation of 1,536 products and the norms below (1.8e-4 at most), tanh formula: absolute error of 16 tanh
static int moe_rule = 3; struct RuleBuf { uint8_t* eb = nullptr; int rows = 0; uint32_t* n = nullptr; float* xn = nullptr; }; static RuleBuf rb;      // xn: norm of every latent, with the margin RULE_D

// exponent byte of the scale that B would need, for every token. 256 threads = one token
__global__ void can_bound_kernel(const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf, uint8_t* __restrict__ eb, float* __restrict__ xn, float tau) {
    const size_t row = blockIdx.x; const int tid = threadIdx.x; float s = 0.0f; __shared__ float w[8];
    if (tid < 192) {                                              // 6 threads per block of 32 values would not divide: 8 values each
        const uint2 v = reinterpret_cast<const uint2*>(x_q + row * MOE_LATENT)[tid]; const int e = 2 * (static_cast<int>(x_sf[row * 48 + (tid >> 2)]) - 127) + 127;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint32_t b = ((i < 4 ? v.x : v.y) >> (8 * (i & 3))) & 0x7fu, x = b >> 3, m = b & 7u;      // E4M3 without its sign
            const float a = x ? static_cast<float>(8u + m) * __uint_as_float((x + 127u - 7u - 3u) << 23) : static_cast<float>(m) * 0.001953125f; s += a * a;
        }
        if (s > 0.0f) s *= e <= 0 ? 1.2e-38f : e >= 255 ? 3.4e38f : __uint_as_float(static_cast<uint32_t>(e) << 23);
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((tid & 31) == 0) w[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        for (int i = 1; i < 8; i++) s += w[i];
        const float nx = sqrtf(s) * RULE_D, a = tau * nx + RULE_N, B = a * a; xn[row] = nx; uint32_t e = B < 1.0e30f ? can_exp(B) : 254u; eb[row] = static_cast<uint8_t>(e < 254u ? e : 254u);
    }
}

// Looks for marked groups and computes them in full. MX: layout of the kernels for 128 tokens. Block = 8 warps; a warp computes 32 rows for one token (in all 8 columns of its two fragments).
template <int BN, bool MX>
__global__ __launch_bounds__(256) void can_fix_kernel(const CanJob* __restrict__ jobs, int n_jobs, const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf, uint8_t* __restrict__ he, uint8_t* __restrict__ hs, uint32_t* __restrict__ count, int rule) {
    const int jb = blockIdx.y, lane = threadIdx.x & 31, wid = threadIdx.x >> 5, g = lane >> 2, t = lane & 3; const CanJob& J = jobs[jb]; const int K = J.K;
    __shared__ float s_v[8][32]; uint32_t* hw = reinterpret_cast<uint32_t*>(hs + static_cast<size_t>(jb) * BN * 224); constexpr int W = BN * 56;      // words of 4 scales
    for (int o = (blockIdx.x * 8 + wid) * 32; o < W; o += gridDim.x * 256) {
        const uint32_t v = hw[o + lane]; const bool in = (MX ? (o + lane) % BN : (o + lane) / 56) < K; uint32_t hit = 0u;
        #pragma unroll
        for (int b = 0; b < 4; b++) hit |= ((v >> (8 * b + 7)) & 1u) << b;
        if (!in) hit = 0u;                                        // rows behind the last token keep old bytes
        for (uint32_t some = __ballot_sync(0xffffffffu, hit != 0u); some; some &= some - 1u) {
            const int src = __ffs(some) - 1, idx = o + src;
            for (uint32_t bits = __shfl_sync(0xffffffffu, hit, src); bits; bits &= bits - 1u) {
                const int b = __ffs(bits) - 1, c = MX ? idx % BN : idx / 56, grp = MX ? idx / BN * 4 + b : idx % 56 * 4 + b; const size_t id = J.ids[c];
                float acc[2][4]; const uint8_t *xq = x_q + id * MOE_LATENT, *xs = x_sf + id * 48;
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int n0 = grp * 32 + h * 16 + g, nr = t == 0 ? n0 : t == 1 ? n0 + 8 : -1; acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.0f;
                    const uint8_t *w0 = J.w1 + static_cast<size_t>(n0) * 768, *w1 = w0 + 8 * 768; uint32_t base = 0u; const uint8_t *cd = nullptr, *sx = nullptr;
                    if (nr >= 0) { base = J.s1[nr]; cd = J.s1 + 7168 + static_cast<size_t>(nr) * 12; if (base == 0x80u) sx = J.s1 + NAT_P1 + static_cast<size_t>(*reinterpret_cast<const uint32_t*>(cd)) * 48; }
                    for (int ks = 0; ks < 48; ks++) {
                        const uint16_t *a = reinterpret_cast<const uint16_t*>(w0 + ks * 16), *q = reinterpret_cast<const uint16_t*>(w1 + ks * 16); const uint32_t* x = reinterpret_cast<const uint32_t*>(xq + ks * 32);
                        const uint32_t a0 = nat_unpack4(__ldg(a + t)), a1 = nat_unpack4(__ldg(q + t)), a2 = nat_unpack4(__ldg(a + 4 + t)), a3 = nat_unpack4(__ldg(q + 4 + t)), b0 = __ldg(x + t), b1 = __ldg(x + 4 + t);
                        const uint32_t sfa = nr < 0 ? 0u : sx ? __ldg(sx + ks) : base + ((__ldg(cd + (ks >> 2)) >> (2 * (ks & 3))) & 3u), sfb = t == 0 ? __ldg(xs + ks) : 0u;
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                                     : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
                    }
                }
                if (t == 0) { s_v[wid][g] = acc[0][0]; s_v[wid][g + 8] = acc[0][2]; s_v[wid][g + 16] = acc[1][0]; s_v[wid][g + 24] = acc[1][2]; }
                __syncwarp();
                const float y = can_act(s_v[wid][lane], rule); const uint32_t e = can_exp(cp2_max32(y)); const float inv = e ? __uint_as_float((254u - e) << 23) : 0.0f;
                const uint8_t f = (J.meta[2 * grp] >> lane) & 1u ? can_fp8(y * inv) : 0u; uint8_t* ho = he + static_cast<size_t>(jb) * BN * MOE_HIDDEN;
                if (MX) ho[(static_cast<size_t>(grp) * BN + c) * 32 + lane] = f; else ho[static_cast<size_t>(c) * MOE_HIDDEN + grp * 32 + lane] = f;
                if (lane == 0) { reinterpret_cast<uint8_t*>(hw)[idx * 4 + b] = static_cast<uint8_t>(e); atomicAdd(count, 1u); }
                __syncwarp();
            }
        }
    }
}
static void gpu_moe_bound(const uint8_t* lq, const uint8_t* lsf, int first, int rows, int cap, float tau, cudaStream_t st) {
    if (!rb.eb) { if (cudaMalloc(&rb.eb, cap) || cudaMalloc(&rb.xn, static_cast<size_t>(cap) * 4) || cudaMalloc(&rb.n, 8) || cudaMemset(rb.n, 0, 8)) { std::fprintf(stderr, "FATAL: no memory for the scale check\n"); std::exit(2); } rb.rows = cap; }
    if (first + rows > rb.rows) { std::fprintf(stderr, "FATAL: too many latents for the scale check\n"); std::exit(2); }
    can_bound_kernel<<<rows, 256, 0, st>>>(lq + static_cast<size_t>(first) * MOE_LATENT, lsf + static_cast<size_t>(first) * 48, rb.eb + first, rb.xn + first, tau);
}
// ---- W1 rows on the SSD (r10_save.hpp). First kernel: looks at every marked group again, with the largest norm among its own missing rows instead of the common limit tau; what still cannot be proved goes
// on a list. Second kernel: returns at once when the list is empty; otherwise block 0 calls the CPU, all blocks wait for its answer and compute the listed groups in full.
template <int BN, bool MX>
__global__ __launch_bounds__(256) void can_want_kernel(const CanJob* __restrict__ jobs, uint8_t* __restrict__ hs, const float* __restrict__ xn, const float* __restrict__ gn, uint32_t* __restrict__ cnt, uint32_t* __restrict__ want, uint32_t cap) {
    const int jb = blockIdx.y; const CanJob& J = jobs[jb]; const int K = J.K; uint32_t* hw = reinterpret_cast<uint32_t*>(hs + static_cast<size_t>(jb) * BN * 224); constexpr int W = BN * 56;
    for (int o = blockIdx.x * 256 + threadIdx.x; o < W; o += gridDim.x * 256) {
        const int c = MX ? o % BN : o / 56; if (c >= K) continue;
        const uint32_t v = hw[o]; if (!(v & 0x80808080u)) continue;
        #pragma unroll
        for (int b = 0; b < 4; b++) if ((v >> (8 * b + 7)) & 1u) {
            const int grp = MX ? o / BN * 4 + b : o % 56 * 4 + b; const uint32_t e = (v >> (8 * b)) & 0x7fu; const float a = gn[static_cast<size_t>(J.gid) * 224 + grp] * xn[J.ids[c]] + RULE_N, B = a * a;
            if (can_exp(B) <= e) { reinterpret_cast<uint8_t*>(hw)[o * 4 + b] = static_cast<uint8_t>(e); continue; }
            const uint32_t i = atomicAdd(cnt, 1u); if (i < cap) { want[2 * i] = J.gid << 8 | static_cast<uint32_t>(grp); want[2 * i + 1] = static_cast<uint32_t>(jb) << 16 | static_cast<uint32_t>(c); }
        }
    }
}
template <int BN, bool MX>
__global__ __launch_bounds__(256) void can_fetch_kernel(const CanJob* __restrict__ jobs, const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf, uint8_t* __restrict__ he, uint8_t* __restrict__ hs, uint32_t* cnt, uint32_t sq, SaveBox* box,
                                                        const uint32_t* want, const uint32_t* slot, const uint8_t* stage, uint32_t cap, uint32_t* __restrict__ count, int rule) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, g = lane >> 2, t = lane & 3; const uint32_t n = cnt[sq & 255u];
    if (blockIdx.x == 0 && threadIdx.x == 0) cnt[(sq + 128u) & 255u] = 0u;      // for a later call
    if (!n) return;
    if (threadIdx.x == 0) {
        if (blockIdx.x == 0) { *const_cast<volatile uint32_t*>(&box->turn) = 0u; *const_cast<volatile uint32_t*>(&box->count) = n; __threadfence_system(); *const_cast<volatile uint32_t*>(&box->post) = sq; atomicAdd(count + 1, n); }
        while (*const_cast<volatile uint32_t*>(&box->done) != sq) {}      // the CPU answers or ends the engine
        __threadfence_system();
    }
    __syncthreads();
    __shared__ float s_v[8][32]; if (n > cap || (n > SV_PART && blockIdx.x)) return;
    const uint32_t step = n > SV_PART ? 8u : gridDim.x * 8u;
    for (uint32_t part = 0; part * SV_PART < n; part++) {
    if (part) {      // the places of the last part may be used again
        __syncthreads();
        if (threadIdx.x == 0) { __threadfence_system(); *const_cast<volatile uint32_t*>(&box->turn) = part; while (*const_cast<volatile uint32_t*>(&box->ready) != part + 1) {} __threadfence_system(); }
        __syncthreads();
    }
    const uint32_t end = n < (part + 1) * SV_PART ? n : (part + 1) * SV_PART;
    for (uint32_t i = part * SV_PART + blockIdx.x * 8 + wid; i < end; i += step) {
        const uint32_t w0_ = *const_cast<const volatile uint32_t*>(want + 2 * i), w1_ = *const_cast<const volatile uint32_t*>(want + 2 * i + 1), sl = *const_cast<const volatile uint32_t*>(slot + i);
        const int grp = w0_ & 255u, jb = w1_ >> 16, c = w1_ & 0xffffu; const CanJob& J = jobs[jb]; const size_t id = J.ids[c]; const uint8_t *xq = x_q + id * MOE_LATENT, *xs = x_sf + id * 48;
        const uint32_t m1 = J.meta1[2 * grp], rank = J.meta1[2 * grp + 1]; const uint8_t* sb = stage + static_cast<size_t>(sl) * SV_SLOT + ((static_cast<uint32_t>(grp) * 32u - rank) * 816u & 4095u);
        auto row = [&](int k, bool& mem) { const uint32_t below = (1u << k) - 1u; mem = (m1 >> k) & 1u; return mem ? J.w1 + static_cast<size_t>(rank + __popc(m1 & below)) * 768 : sb + static_cast<size_t>(__popc(~m1 & below)) * 816; };
        float acc[2][4];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.0f; const int k0 = h * 16 + g, kr = t == 0 ? k0 : t == 1 ? k0 + 8 : -1; bool i0, i1, ir = false; const uint8_t *r0 = row(k0, i0), *r1 = row(k0 + 8, i1), *rr = kr >= 0 ? row(kr, ir) : nullptr;
            uint32_t base = 0u; const uint8_t *cd = nullptr, *sx = nullptr; bool sm = true;
            if (kr >= 0) { if (ir) { const uint32_t p = rank + __popc(m1 & ((1u << kr) - 1u)); base = J.s1[p]; cd = J.s1 + J.nb + static_cast<size_t>(p) * 12; if (base == 0x80u) sx = J.s1 + J.p1 + static_cast<size_t>(*reinterpret_cast<const uint32_t*>(cd)) * 48; } else { sm = false; sx = rr + 768; } }
            for (int ks = 0; ks < 48; ks++) {
                auto half = [&](const uint8_t* r, bool mem, int at) { const uint16_t* a = reinterpret_cast<const uint16_t*>(r + ks * 16) + at; return static_cast<uint32_t>(mem ? *a : *const_cast<const volatile uint16_t*>(a)); };
                const uint32_t* x = reinterpret_cast<const uint32_t*>(xq + ks * 32);
                const uint32_t a0 = nat_unpack4(half(r0, i0, t)), a1 = nat_unpack4(half(r1, i1, t)), a2 = nat_unpack4(half(r0, i0, 4 + t)), a3 = nat_unpack4(half(r1, i1, 4 + t)), b0 = __ldg(x + t), b1 = __ldg(x + 4 + t);
                const uint32_t sfa = kr < 0 ? 0u : sx ? (sm ? static_cast<uint32_t>(__ldg(sx + ks)) : static_cast<uint32_t>(*const_cast<const volatile uint8_t*>(sx + ks))) : base + ((__ldg(cd + (ks >> 2)) >> (2 * (ks & 3))) & 3u), sfb = t == 0 ? __ldg(xs + ks) : 0u;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                             "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                             : "+f"(acc[h][0]), "+f"(acc[h][1]), "+f"(acc[h][2]), "+f"(acc[h][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
            }
        }
        if (t == 0) { s_v[wid][g] = acc[0][0]; s_v[wid][g + 8] = acc[0][2]; s_v[wid][g + 16] = acc[1][0]; s_v[wid][g + 24] = acc[1][2]; }
        __syncwarp();
        const float y = can_act(s_v[wid][lane], rule); const uint32_t e = can_exp(cp2_max32(y)); const float inv = e ? __uint_as_float((254u - e) << 23) : 0.0f;
        const uint8_t f = (J.meta[2 * grp] >> lane) & 1u ? can_fp8(y * inv) : 0u; uint8_t* ho = he + static_cast<size_t>(jb) * BN * MOE_HIDDEN; uint8_t* hb = hs + static_cast<size_t>(jb) * BN * 224;
        if (MX) ho[(static_cast<size_t>(grp) * BN + c) * 32 + lane] = f; else ho[static_cast<size_t>(c) * MOE_HIDDEN + grp * 32 + lane] = f;
        if (lane == 0) { hb[MX ? ((grp >> 2) * BN + c) * 4 + (grp & 3) : c * 224 + grp] = static_cast<uint8_t>(e); atomicAdd(count, 1u); }
        __syncwarp();
    }
    }
}
static CanSave sv; static uint32_t sv_seq[2] = {0, 0};
template <int BN, bool MX> static void can_fix(const CanJob* jobs, int n, const uint8_t* lq, const uint8_t* lsf, uint8_t* he, uint8_t* hs, cudaStream_t st, int lane = 0) {
    if (sv.cap) {
        const uint32_t q = ++sv_seq[lane] ? sv_seq[lane] : ++sv_seq[lane]; uint32_t *cnt = sv.cnt + lane * 256, *want = sv.want + static_cast<size_t>(lane) * sv.cap * 2;
        can_want_kernel<BN, MX><<<dim3(BN >= 64 ? 4 : 2, n), 256, 0, st>>>(jobs, hs, rb.xn, sv.gn, cnt + (q & 255u), want, static_cast<uint32_t>(sv.cap));
        can_fetch_kernel<BN, MX><<<BN >= 64 ? 32 : 4, 256, 0, st>>>(jobs, lq, lsf, he, hs, cnt, q, sv.box + lane, want, sv.slot + static_cast<size_t>(lane) * sv.cap, sv.stage, static_cast<uint32_t>(sv.cap), rb.n, moe_rule); return;
    }
    if (moe_rule & 1) can_fix_kernel<BN, MX><<<dim3(BN >= 64 ? 4 : 2, n), 256, 0, st>>>(jobs, n, lq, lsf, he, hs, rb.n, moe_rule);
}
}  // namespace nc422
