// Compile with --fmad=false (see canon.hpp). The shared kernel headers are instantiated under their own namespace here.
#include <cstddef>
#include "canon.hpp"
#include "../shared/study.hpp"
#include <vector>
#include <unistd.h>
#define nc422 nc422c
#include "kernels_v4_v62.cuh"
#include "cgemm.cuh"
#include "r09_head.cuh"
#include "canon_moe.cuh"
#include "r09_moe_run.cuh"
#include "canon_gdp.cuh"
#include "canon_dsa.cuh"
#include "r09_dsa.cuh"
#include "canon_wide.cuh"

namespace canon {
using namespace nc422c;
static void ck(cudaError_t e, const char* m) { if (e != cudaSuccess) { std::fprintf(stderr, "[canon] CUDA %s: %s\n", m, cudaGetErrorString(e)); std::exit(2); } }

// A rejected launch leaves old data in the output buffer; it must never pass unnoticed.
static void launched(const char* m) { ck(cudaPeekAtLastError(), m); }
void relu2(__nv_bfloat16* x, size_t n, cudaStream_t st) { cg_act_kernel<<<static_cast<int>(std::min<size_t>(65536, (n + 255) / 256)), 256, 0, st>>>(x, n); launched("relu2"); }
void cgemm(std::initializer_list<CgOut> outs, const __nv_bfloat16* X, int T, cudaStream_t st, int force) { gpu_cgemm(outs, X, T, st, force); launched("cgemm"); }

static HeadPick hp; static uint32_t hp_n = 0; static C12Mat hp_pre;
bool head_load(const uint16_t* W, int M, int K, const float* dirs, int max_t) {
    if (M % 8192 || K % 512) return false;
    for (int a = 0; a < HD_P; a++) for (int b = 0; b <= a; b++) { double s = 0; for (int k = 0; k < K; k++) s += double(dirs[size_t(a) * K + k]) * dirs[size_t(b) * K + k]; if (std::fabs(s - (a == b)) > 1e-6) { std::fprintf(stderr, "FATAL: directions of the output layer are not orthonormal\n"); std::exit(38); } }
    C12Host H = c12_encode(W, M, K); if (!c12_verify(H, W)) { std::fprintf(stderr, "FATAL: 12-bit weights do not restore the original bits\n"); std::exit(38); }
    HeadHost O = head_planes(H); if (!head_verify(O, H)) { std::fprintf(stderr, "FATAL: bit planes do not restore the original bits\n"); std::exit(38); }
    head_bounds(O, H, dirs); std::vector<uint32_t>().swap(H.q);
    auto up = [&](const void* p, size_t n) { uint8_t* d; ck(cudaMalloc(&d, (n + 255) & ~size_t(255)), "output layer"); ck(cudaMemcpy(d, p, n, cudaMemcpyHostToDevice), "output layer"); return d; };
    C12Mat m; m.M = M; m.K = K; m.C12 = K / 16; m.stride_w = O.stride; m.q = (const uint32_t*)up(O.A.data(), O.A.size() * 4); std::vector<uint32_t>().swap(O.A); m.x = (const uint32_t*)up(O.B.data(), O.B.size() * 4); std::vector<uint32_t>().swap(O.B); m.xo = (const uint32_t*)up(O.C.data(), O.C.size() * 4); std::vector<uint32_t>().swap(O.C);
    m.base = up(H.base.data(), H.base.size()); m.ooff = (const uint32_t*)up(H.ooff.data(), H.ooff.size() * 4); m.oent = (const uint32_t*)up(H.oent.data(), H.oent.size() * 4); bool sh = false; for (int v : H.shift) sh |= v != 0; if (sh) m.rsc = (const float*)up(H.rsc.data(), H.rsc.size() * 4);
    hp.P = (const float*)up(dirs, size_t(HD_P) * K * 4); for (int v = 0; v < 2; v++) hp.err[v] = (const float2*)up(O.err.data() + size_t(v) * M * 2, size_t(M) * 8);
    hp.wn.resize(M);
    #pragma omp parallel for
    for (int r = 0; r < M; r++) { double s = 0; for (int k = 0; k < K; k++) { const double v = head_f32(W[size_t(r) * K + k]); s += v * v; } hp.wn[r] = float(std::sqrt(s) * 1.00001); }
    hp.wmax = *std::max_element(hp.wn.begin(), hp.wn.end()); hp.m = m; hp.alloc(max_t); hp_pre = m; hp_pre.x = hp_pre.xo = nullptr; return true;
}
const C12Mat* head_mat() { return hp.on ? &hp_pre : nullptr; }
void head_full(float* Y, const __nv_bfloat16* X, int T, cudaStream_t st) { gpu_head_run<4>(hp.m, Y, X, T, st); launched("output layer"); }
void head_cand(const __nv_bfloat16* X, int T, int cap, const int32_t* cnt, const int32_t* cand, float* val, cudaStream_t st) { hd_cand_kernel<<<dim3(cap, T), 128, 0, st>>>(hp.m, X, cnt, cand, val); launched("output layer candidates"); }
void head_first(const __nv_bfloat16* X, int T, float* Y, cudaStream_t st) { hp.first(X, T, Y, st); }
void head_limits(float* need) { hp.limits(need); }
bool head_second(const __nv_bfloat16* X, const float* need, const float* Y, cudaStream_t st) { hp_n = hp.second(X, need, Y, st); return hp_n <= HeadPick::CAP; }
void head_result(HeadWin* w) { static_assert(sizeof(HeadWin) == sizeof(HeadPick::Win), "win"); hp.result(hp_n, reinterpret_cast<HeadPick::Win*>(w)); }
float head_slack(int row, int t) { return hp.slack(row, t); }
bool head_third(const __nv_bfloat16* X, const uint8_t* open, const float* lo, HeadWin* w) { return hp.third(X, open, lo, hp_n, reinterpret_cast<HeadPick::Win*>(w)); }
static_assert(sizeof(HeadAsk) == sizeof(HeadPick::Ask) && sizeof(HeadCand) == sizeof(HeadPick::Cand) && HEAD_DRAW_MSG == HeadPick::DRAW_MSG && HEAD_DRAW_CAP == HeadPick::DRAW_CAP && HEAD_DRAW_D == HeadPick::DRAW_D, "draw");
void head_draw_first(const __nv_bfloat16* X, int T, float* Y, cudaStream_t st) { hp.draw_first(X, T, Y, st); }
void head_draw_offer(const HeadAsk* a, uint32_t base, float* msg) { hp.draw_offer(reinterpret_cast<const HeadPick::Ask*>(a), base, msg); }
bool head_draw_list(const __nv_bfloat16* X, const HeadAsk* a, uint32_t base, const float* mine, const float* peer, const float* Y, float* need, HeadCand* out, int* n, uint32_t& looked, cudaStream_t st) { return hp.draw_list(X, reinterpret_cast<const HeadPick::Ask*>(a), base, mine, peer, Y, need, reinterpret_cast<HeadPick::Cand*>(out), n, looked, st); }
C12Mat rough_load(const uint16_t* W, int M, int K) {
    const C12Host H = c12_encode(W, M, K); HeadHost O = head_planes(H); const size_t R = M / 16; const int w = O.nq * 192; for (size_t r = 1; r < R; r++) std::memmove(O.A.data() + r * w, O.A.data() + r * O.stride, size_t(w) * 4); O.A.resize(R * w);
    auto up = [&](const void* p, size_t n) { uint8_t* d; ck(cudaMalloc(&d, (n + 255) & ~size_t(255)), "rough"); ck(cudaMemcpy(d, p, n, cudaMemcpyHostToDevice), "rough"); return d; };
    C12Mat m; m.M = M; m.K = K; m.C12 = K / 16; m.stride_w = w; m.q = (const uint32_t*)up(O.A.data(), O.A.size() * 4); m.base = up(H.base.data(), H.base.size()); m.ooff = (const uint32_t*)up(H.ooff.data(), H.ooff.size() * 4); m.oent = (const uint32_t*)up(H.oent.data(), H.oent.size() * 4);
    bool sh = false; for (int v : H.shift) sh |= v != 0; if (sh) m.rsc = (const float*)up(H.rsc.data(), H.rsc.size() * 4); return m;
}
void rough(const C12Mat& m, float* Y, const __nv_bfloat16* X, int T, cudaStream_t st) { gpu_head_run<2>(m, Y, X, T, st, 0, false); launched("rough product"); }

void long_layer() { nc422c::flat_ring.at = 0; }

void gdp(const GdpIO& io, const GdpW& w, const GdpGrp* gs, int n_g, const uint8_t* grp_of, int layer, int T, cudaStream_t st) {
    GdpBatchedScratch sc; sc.meta = io.meta; sc.raw = io.raw;
    gpu_gdp_groups(io.q, io.k, io.v, io.qs, io.ks, io.vs, io.dec, io.beta, io.gate, w.qw, w.kw, w.vw, w.A_log, w.dt_bias, w.o_norm, gs, n_g, grp_of, layer, T, sc, io.out, st);
    launched("gdp");
}
void wide_step_few(__nv_bfloat16* wide, const WideWrite& w, const WideRead& a, const WideRead& b, int T, int blocks, cudaStream_t st) { gpu_wide_few(wide, w, a, b, T, blocks, st); launched("wide step"); }
void wide_step(__nv_bfloat16* wide, const WideWrite& w, const WideRead& a, const WideRead& b, int T, cudaStream_t st) { gpu_wide_step(wide, w, a, b, T, st); launched("wide step"); }
void gdp_commit(const GdpCommit& c, const GdpJournal& j, int n_layers, cudaStream_t st) {
    if (c.n_g > 0) gpu_gdp_commit(c, j, n_layers, st);
    launched("gdp commit");
}
void gdp_commit_part(const GdpCommit& c, const GdpJournal& j, int first, int n, cudaStream_t st) { if (c.n_g > 0 && n > 0) gpu_gdp_commit(c, j, n, st, first); launched("gdp commit part"); }

int dsa_pick_min = 1;                           // R09: from so many queries on, candidates are picked while the scores arise (0 = never)
static PkCand* pk_cand = nullptr; static uint32_t *pk_cnt = nullptr, *pk_bad = nullptr, *pk_bad_d = nullptr; static PkLim* pk_lim = nullptr; static uint32_t pk_few = 0, pk_many = 0; static int pk_max = 0; unsigned long long dsa_picks = 0, dsa_redone = 0;
static DsaBatchedScratch ds; static float* d_seg = nullptr; static DsaTile *h_tiles = nullptr, *d_tiles = nullptr;
void dsa_init(int max_chunk) {
    if (d_seg) return;
    ds.init(max_chunk, false);
    ck(cudaMalloc(&d_seg, static_cast<size_t>(DSAU_PAR_T) * DSAU_MAXSEG * 32 * 258 * sizeof(float)), "seg");
    pk_max = max_chunk; ck(cudaMalloc(&pk_cand, static_cast<size_t>(max_chunk) * PK_CAP * sizeof(PkCand)), "pk"); ck(cudaMalloc(&pk_cnt, max_chunk * 4), "pk n"); ck(cudaMalloc(&pk_lim, max_chunk * sizeof(PkLim)), "pk l");
    ck(cudaHostAlloc(&pk_bad, 64, cudaHostAllocMapped), "pk b"); pk_bad[0] = pk_bad[1] = pk_bad[2] = 0; ck(cudaHostGetDevicePointer(&pk_bad_d, pk_bad, 0), "pk bd");
    ck(cudaMallocHost(&h_tiles, max_chunk * sizeof(DsaTile)), "ht"); ck(cudaMalloc(&d_tiles, max_chunk * sizeof(DsaTile)), "dt");
}
void dsa_quant(const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* iq, const __nv_bfloat16* ik, const DsaGrp* gs, const uint8_t* grp_of, int T, int rank, cudaStream_t st) {
    dsau_quant_kernel<<<dim3(13, T), 128, 0, st>>>(k, v, iq, ik, gs, grp_of, ds.iq_fp8_batch, ds.iq_scales_batch, rank);
}
int dsa_select(const __nv_bfloat16* iw, const DsaGrp* hg, int n_g, int T, int rank, void* tk_out, int32_t* h_row, cudaStream_t st, bool complete) {
    struct Launch { int q0, nq, t0, nt, nk; };
    static thread_local std::vector<Launch> ls; ls.clear();
    for (int t = 0; t < T; t++) h_row[t] = -1;
    // stride: keys of the largest query, so the score pool is divided evenly
    int nk_all = 0;
    for (int g = 0; g < n_g; g++) { const int np = hg[g].pos0 + hg[g].n; nk_all = std::max(nk_all, rank == 0 ? (np + 1) / 2 : np / 2); }
    int cand_q = 0; for (int g = 0; g < n_g; g++) cand_q += hg[g].n; const bool pick = !complete && dsa_pick_min && cand_q >= dsa_pick_min && cand_q <= pk_max && (nk_all > DSA_TOPK || cand_q >= 128);
    const int stride = std::max(32, (nk_all + 31) / 32 * 32), lim = pick ? pk_max : std::max(1, std::min<int>(DSA_BATCH_QB, static_cast<int>(DSA_IDX_SCORES_POOL_FLOATS / stride)));
    int nq = 0, nt = 0;
    for (int g = 0; g < n_g; g++)
        for (int i = 0; i < hg[g].n; i++) {
            const int np = hg[g].pos0 + i + 1;
            if (np <= DSA_TOPK) continue;
            const int nk = rank == 0 ? (np + 1) / 2 : np / 2;
            if (ls.empty() || ls.back().nq >= lim) ls.push_back({nq, 0, nt, 0, 0});
            Launch& L = ls.back();
            const int bf = (calc_mode & CM_SCORE) && (np < DSA_FP32_FROM || np > dsa_dec_from[hg[g].pad]);      // np - 1 is the position of this token
            if (L.nt == 0 || h_tiles[nt - 1].idx != hg[g].idx || h_tiles[nt - 1].qn >= 32 || h_tiles[nt - 1].bf != bf) { h_tiles[nt++] = DsaTile{L.nq, 0, 0, bf, hg[g].idx}; L.nt++; }
            DsaTile& tl = h_tiles[nt - 1]; tl.qn++; tl.nk = std::max(tl.nk, nk);
            ds.h_q_t_idx[nq] = hg[g].t0 + i; ds.h_q_n_keys[nq] = nk; ds.h_q_out_slot[nq] = nq; h_row[hg[g].t0 + i] = nq;
            L.nq++; nq++; L.nk = std::max(L.nk, nk);
        }
    if (!nq) return 0;
    const bool of = (calc_mode & CM_SCORE) != 0;
    ck(cudaMemcpyAsync(ds.d_q_t_idx, ds.h_q_t_idx, nq * 4, cudaMemcpyHostToDevice, st), "qt"); ck(cudaMemcpyAsync(ds.d_q_n_keys, ds.h_q_n_keys, nq * 4, cudaMemcpyHostToDevice, st), "qk");
    ck(cudaMemcpyAsync(ds.d_q_out_slot, ds.h_q_out_slot, nq * 4, cudaMemcpyHostToDevice, st), "qo"); ck(cudaMemcpyAsync(d_tiles, h_tiles, nt * sizeof(DsaTile), cudaMemcpyHostToDevice, st), "ti");
    if (pick) {
        const Launch& L = ls[0]; const int step = PK_STEP, ss = (L.nk / step + 32) / 32 * 32;      // the samples live in the score pool
        const int fit = static_cast<int>(DSA_IDX_SCORES_POOL_FLOATS / ss);      // queries whose samples fit
        if (fit < 32) { std::fprintf(stderr, "FATAL: score samples do not fit\n"); std::exit(2); }
        pk_bad[0] = pk_bad[1] = pk_bad[2] = 0; dsa_picks++;
        // R10: with long contexts the queries take turns with the pool, tiles stay whole. Fewer samples per query instead (as before) gave limits so vague that nearly every pass over 130,000 tokens needed the complete method
        for (int a = 0; a < L.nt;) {
            int b = a; const int q0 = h_tiles[a].q0; while (b < L.nt && h_tiles[b].q0 + h_tiles[b].qn - q0 <= fit) b++;
            const int nqs = h_tiles[b - 1].q0 + h_tiles[b - 1].qn - q0;
            if (L.nk > PK_CAP) { if (of) dsau_pick_kernel<true, true><<<dim3((ss + 255) / 256, b - a), 256, 0, st>>>(ds.iq_fp8_batch, ds.iq_scales_batch, iw, d_tiles + a, ds.d_q_t_idx, ds.d_q_n_keys, 1, step, ss, ds.idx_scores_pool - static_cast<ptrdiff_t>(q0) * ss, nullptr, nullptr, nullptr, rank); else dsau_pick_kernel<true, false><<<dim3((ss + 255) / 256, b - a), 256, 0, st>>>(ds.iq_fp8_batch, ds.iq_scales_batch, iw, d_tiles + a, ds.d_q_t_idx, ds.d_q_n_keys, 1, step, ss, ds.idx_scores_pool - static_cast<ptrdiff_t>(q0) * ss, nullptr, nullptr, nullptr, rank); }
            dsau_limit_kernel<<<nqs, 256, 0, st>>>(ds.idx_scores_pool, ss, step, ds.d_q_n_keys + q0, pk_lim + q0, pk_cnt + q0); a = b;
        }
        const int per = std::max(1, std::min({8, L.nk / 4096, static_cast<int>(static_cast<size_t>(L.nk) * L.nt / 98304)}));      // large blocks load their queries less often; enough blocks to keep all SMs busy
        if (of) dsau_pick_kernel<false, true><<<dim3((L.nk + 256 * per - 1) / (256 * per), L.nt), 256, 0, st>>>(ds.iq_fp8_batch, ds.iq_scales_batch, iw, d_tiles, ds.d_q_t_idx, ds.d_q_n_keys, per, 1, 0, nullptr, pk_lim, pk_cnt, pk_cand, rank); else dsau_pick_kernel<false, false><<<dim3((L.nk + 256 * per - 1) / (256 * per), L.nt), 256, 0, st>>>(ds.iq_fp8_batch, ds.iq_scales_batch, iw, d_tiles, ds.d_q_t_idx, ds.d_q_n_keys, per, 1, 0, nullptr, pk_lim, pk_cnt, pk_cand, rank);
        dsau_best_kernel<<<nq, 256, 0, st>>>(pk_cand, pk_cnt, ds.d_q_n_keys, ds.d_q_out_slot, static_cast<Cp2ScorePos*>(tk_out), pk_bad_d);
        launched("dsa pick"); return nq;
    }
    for (const Launch& L : ls) {
        const int per = L.nk <= 16384 ? 1 : 2;
        if (of) dsau_scores_kernel<true><<<dim3((L.nk + 256 * per - 1) / (256 * per), L.nt), 256, 0, st>>>(ds.iq_fp8_batch, ds.iq_scales_batch, iw, d_tiles + L.t0, ds.d_q_t_idx + L.q0, ds.d_q_n_keys + L.q0, per, stride, ds.idx_scores_pool); else dsau_scores_kernel<false><<<dim3((L.nk + 256 * per - 1) / (256 * per), L.nt), 256, 0, st>>>(ds.iq_fp8_batch, ds.iq_scales_batch, iw, d_tiles + L.t0, ds.d_q_t_idx + L.q0, ds.d_q_n_keys + L.q0, per, stride, ds.idx_scores_pool);
        dsa_launch_topk_select_batched(ds, ds.d_q_n_keys + L.q0, L.nq, L.nk, stride, st);
        cp2_pack_topk_padded_batched_kernel<<<dim3((DSA_TOPK + 255) / 256, L.nq), 256, 0, st>>>(ds.idx_scores_pool, stride, ds.topk_ids_batch, ds.d_q_n_keys + L.q0, ds.d_q_out_slot + L.q0, rank, static_cast<Cp2ScorePos*>(tk_out));
    }
    launched("dsa select");
    return nq;
}
// after the GPU has finished the last dsa_select: true if some token must be done again with the complete method
bool dsa_select_failed() {
    static unsigned long long asked = 0; static bool force = false; if (asked++ % 64 == 0) force = study_access("/dev/shm/nc422_test_pick", F_OK) == 0;      // a test asks for the complete method after every third choice
    const bool f = *static_cast<volatile uint32_t*>(pk_bad) != 0 || (force && asked % 3 == 0); if (!f) return false;
    pk_few += pk_bad[1]; pk_many += pk_bad[2]; pk_bad[0] = pk_bad[1] = pk_bad[2] = 0;
    if (++dsa_redone <= 5 || dsa_redone % 100 == 0) std::fprintf(stderr, "[DSA] complete method after %llu of %llu quick selections; tokens with too few candidates %u, too many %u\n", dsa_redone, dsa_picks, pk_few, pk_many); return true;
}
void dsa_merge(const void* mine, const void* peer, const int32_t* d_pos, const int32_t* d_row, int rank, int32_t* ids, int32_t* nsel, int T, cudaStream_t st) {
    dsau_merge_kernel<<<T, 256, 0, st>>>(static_cast<const Cp2ScorePos*>(mine), static_cast<const Cp2ScorePos*>(peer), d_pos, d_row, rank, ids, nsel);
    launched("dsa merge");
}
void dsa_mqa(const __nv_bfloat16* q, const DsaGrp* gs, const uint8_t* grp_of, const int32_t* ids, const int32_t* nsel, float* oml, int T, cudaStream_t st, int force) { gpu_dsau_mqa(MqaQ{{q, q + 4096}, 8192}, gs, grp_of, ids, nsel, d_seg, MqaO{{oml, oml + 16 * 258}, 32 * 258}, T, force, st); launched("dsa attention"); }
void dsa_mqa_split(const __nv_bfloat16* q0, const __nv_bfloat16* q1, const DsaGrp* gs, const uint8_t* grp_of, const int32_t* ids, const int32_t* nsel, float* o0, float* o1, int T, cudaStream_t st, int force) {
    gpu_dsau_mqa(MqaQ{{q0, q1}, 4096}, gs, grp_of, ids, nsel, d_seg, MqaO{{o0, o1}, 16 * 258}, T, force, st); launched("dsa attention"); }

int& moe_sparse_nt = nc422c::w2_sparse_nt; int& moe_new128 = nc422c::moe_new128;
void moe_order(const uint8_t* lq, int first, int rows, int cap, cudaStream_t st) { gpu_moe_order(lq, first, rows, cap, st); launched("moe order"); }
 int& dense_plan_mode = nc422c::cg_plan_mode;
int& moe_rule = nc422c::moe_rule;
int calc_mode = CM_PRECISE; int32_t dsa_dec_from[32] = {};
void set_mode(int bits) { calc_mode = bits; nc422c::moe_rule = 1 | (bits & CM_TANH ? 2 : 0); }      // the scale rule is the official one in both modes
void moe_bound(const uint8_t* lq, const uint8_t* ls, int first, int rows, int cap, float tau, cudaStream_t st) { gpu_moe_bound(lq, ls, first, rows, cap, tau, st); launched("scale check"); }
void moe_save(const CanSave& s) { nc422c::sv = s; if (!(nc422c::moe_rule & 1)) { std::fprintf(stderr, "FATAL: W1 rows on the SSD need the official scale rule\n"); std::exit(2); } }
void moe_fixed(uint32_t out[2]) { out[0] = out[1] = 0; if (nc422c::rb.n) { cudaMemcpy(out, nc422c::rb.n, 8, cudaMemcpyDeviceToHost); cudaMemset(nc422c::rb.n, 0, 8); } }
void moe_jobs(int BN, const CanJob* j, int n, const uint8_t* lq, const uint8_t* ls, uint8_t* he, uint8_t* hs, uint32_t* um, float* part, cudaStream_t st, int lane) { gpu_can_jobs(BN, j, n, lq, ls, he, hs, um, part, st, lane); launched("moe"); }
void moe_acc(const int32_t* toks, const int32_t* start, const CanAcc* ents, int n_tok, const float* part, long long* sum, uint32_t* bad, cudaStream_t st) {
    can_acc_kernel<<<dim3(n_tok, MOE_LATENT / 256), 256, 0, st>>>(toks, start, ents, n_tok, part, sum, bad);
    launched("moe sum");
}
void moe_sum(const int32_t* start, const CanAcc* ents, int T, const float* part, float* out, uint32_t* bad, cudaStream_t st) {
    can_sum_kernel<<<dim3(T, MOE_LATENT / 256), 256, 0, st>>>(start, ents, T, part, out, bad);
    launched("moe sum of a layer");
}
void moe_out(const long long* sum, float* out, int n, cudaStream_t st) { can_out_kernel<<<std::min(256, (n + 255) / 256), 256, 0, st>>>(sum, out, n); }
}  // namespace canon
