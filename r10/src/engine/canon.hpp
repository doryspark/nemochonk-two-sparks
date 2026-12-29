#pragma once
#include "main_stream.hpp"
// R08 canonical (batch-invariant) operations. Contract of every function here: the bits written for a token depend only on that token's
// inputs and its own request's history, never on how many or which other tokens share the call, on their order, or on the chosen fast path.
// Everything lives in canon.cu, which is compiled without automatic multiply-add contraction; fused operations are written as fmaf.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <initializer_list>
#include <array>
#include "c12_format.hpp"

namespace canon {
// ---- matmul: Y[t][r] = sum_k W[r][k] X[t][k]; all outputs share X
struct CgOut { const C12Mat* m; void* Y; bool f32; int gap = 0; int act = 0; };      // gap: unused values between the rows of two tokens; act: 1 = clamped relu2 of the rounded value (BF16 results only)      // gap: places between two tokens of Y besides the rows of m (m is a part of a matrix)
void cgemm(std::initializer_list<CgOut> outs, const __nv_bfloat16* X, int T, cudaStream_t st = mst::main_st, int force = 0);   // force: 1 small, 2 large path (tests)

// ---- R09: output layer in bit planes (r09_head.hpp): the same weights, sorted by how much each bit matters. head_full = cgemm with the original matrix, bit for bit.
// Greedy choice without the complete product: head_first, wait, head_limits (need: value the winner of a token must reach; take the larger one of both nodes), head_second, wait, head_result.
struct HeadWin { int32_t id; float val, unsure; };                 // best local row; unsure: largest upper limit of any other local row. val - slack must exceed it, otherwise only head_full can tell
bool head_load(const uint16_t* W, int M, int K, const float* dirs, int max_t);      // dirs [64][K]: orthonormal main directions of the inputs; checks every weight against the original
const C12Mat* head_mat();                                          // null: not loaded
void head_full(float* Y, const __nv_bfloat16* X, int T, cudaStream_t st = mst::main_st);
void head_cand(const __nv_bfloat16* X, int T, int cap, const int32_t* cnt, const int32_t* cand, float* val, cudaStream_t st = mst::main_st);      // nearly exact logits of cand [T][cap]
void head_first(const __nv_bfloat16* X, int T, float* Y, cudaStream_t st = mst::main_st);
void head_limits(float* need);
bool head_second(const __nv_bfloat16* X, const float* need, const float* Y, cudaStream_t st = mst::main_st);      // false: too many rows are left
void head_result(HeadWin* w); float head_slack(int row, int t);
bool head_third(const __nv_bfloat16* X, const uint8_t* open, const float* lo, HeadWin* w);      // tokens still open: values of the complete product (same bits) for all rows that reach lo; val -inf: no local row. false: too many rows
// Random choice (temperature, min_p) without the complete product: head_draw_first, wait, head_draw_offer, exchange, head_draw_list -> all local rows that can be the best one or win the draw, with their exact values
struct HeadAsk { uint64_t h; float temp, minp_d; int on, pad; };   // h: hash of seed and position; minp_d: log(1 / min_p), infinite without; on 0: only the best row is wanted
struct HeadCand { int32_t row; float v; };
static constexpr int HEAD_DRAW_MSG = 11, HEAD_DRAW_CAP = 12; static constexpr float HEAD_DRAW_D = 1.0f;
void head_draw_first(const __nv_bfloat16* X, int T, float* Y, cudaStream_t st = mst::main_st);
void head_draw_offer(const HeadAsk* a, uint32_t base, float* msg);
bool head_draw_list(const __nv_bfloat16* X, const HeadAsk* a, uint32_t base, const float* mine, const float* peer, const float* Y, float* need, HeadCand* out, int* n, uint32_t& looked, cudaStream_t st = mst::main_st);
C12Mat rough_load(const uint16_t* W, int M, int K);                // for drafts only: products from 6 of the 12 bits of every weight, without any bound. M multiple of 64
void rough(const C12Mat& m, float* Y, const __nv_bfloat16* X, int T, cudaStream_t st = mst::main_st);

// ---- residual streams: apply a layer's output (mine + peer, optional extra; mine null: nothing to write), then compute up to two normalized inputs from the result (b.out may be null)
struct WideWrite { const float *mine, *peer; const __nv_bfloat16 *write, *ret, *extra; };
struct WideRead { const __nv_bfloat16 *logit, *norm; __nv_bfloat16* out; };
void wide_step(__nv_bfloat16* wide, const WideWrite& w, const WideRead& a, const WideRead& b, int T, cudaStream_t st = mst::main_st);
void wide_step_few(__nv_bfloat16* wide, const WideWrite& w, const WideRead& a, const WideRead& b, int T, int blocks, cudaStream_t st);      // R09: the same in a few blocks, to run next to dense products

// ---- gated delta attention. A group is a run of consecutive tokens of one request; pointers are for layer 0.
struct GdpGrp { int32_t t0, n; __nv_bfloat16* win; float* state; int32_t defer, pad; };   // defer: leave window and state as they are, gdp_commit advances them later
struct GdpW { const __nv_bfloat16 *qw, *kw, *vw, *A_log, *dt_bias, *o_norm; };
struct GdpIO { const __nv_bfloat16 *q, *k, *v, *dec, *beta, *gate; __nv_bfloat16 *qs, *ks, *vs; float *meta, *raw; __nv_bfloat16* out; };   // qs/ks/vs, meta [T,20,8], raw [T,20,64]: scratch
void gdp(const GdpIO& io, const GdpW& w, const GdpGrp* d_grps, int n_grp, const uint8_t* d_grp_of, int layer, int T, cudaStream_t st = mst::main_st);
// Rollback of rejected drafts without state snapshots. The journal keeps the recurrence inputs of a deferred pass: per layer JR_T tokens. gdp_commit repeats
// the recurrence over the first n tokens of every request (same code as gdp, so the same bits) and writes window and state of all layers.
static constexpr int JR_T = 96, JR_G = 32;      // R10: up to 32 requests in a pass (before: 64 tokens, 16 requests)
struct GdpJournal { __nv_bfloat16 *q, *k, *v, *ks, *vs; float* meta; };                  // k, v: before, ks, vs: after the convolution
struct GdpKeep { int32_t t0, n; __nv_bfloat16* win; float* state; };
struct GdpCommit { int32_t n_g; GdpKeep g[JR_G]; };
void gdp_commit(const GdpCommit& c, const GdpJournal& j, int n_layers, cudaStream_t st = mst::main_st);
void gdp_commit_part(const GdpCommit& c, const GdpJournal& j, int first, int n, cudaStream_t st);      // layers first .. first + n - 1 only

// ---- sparse attention over the sharded KV cache
struct DsaGrp { int32_t t0, n, pos0, pad; uint8_t* const* kv; uint8_t* const* idx; };   // pos0: global position of token t0
void dsa_init(int max_chunk);
void dsa_quant(const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* iq, const __nv_bfloat16* ik, const DsaGrp* d_grps, const uint8_t* d_grp_of, int T, int rank, cudaStream_t st = mst::main_st);
// local top-2048 candidates of every token with more than 2048 positions -> rows of tk_out (order of appearance); returns the number of rows, fills h_row[t] (-1: none)
int dsa_select(const __nv_bfloat16* iw, const DsaGrp* h_grps, int n_grp, int T, int rank, void* tk_out, int32_t* h_row, cudaStream_t st = mst::main_st, bool complete = false);
bool dsa_select_failed();      // R09: ask once the GPU has finished dsa_select and before its result is used; true: call dsa_select again with complete = true
extern int dsa_pick_min; extern unsigned long long dsa_picks, dsa_redone;
void dsa_merge(const void* mine, const void* peer, const int32_t* d_pos, const int32_t* d_row, int rank, int32_t* d_ids, int32_t* d_nsel, int T, cudaStream_t st = mst::main_st);
void relu2(__nv_bfloat16* x, size_t n, cudaStream_t st = mst::main_st);      // R09: the activation CgOut.act stands for
// R09: the same with queries [T][16][256] and results [T][16][258] of heads 0-15 and 16-31 in separate buffers
void dsa_mqa_split(const __nv_bfloat16* q0, const __nv_bfloat16* q1, const DsaGrp* d_grps, const uint8_t* d_grp_of, const int32_t* d_ids, const int32_t* d_nsel, float* o0, float* o1, int T, cudaStream_t st = mst::main_st, int force = 0);
void dsa_mqa(const __nv_bfloat16* q_full, const DsaGrp* d_grps, const uint8_t* d_grp_of, const int32_t* d_ids, const int32_t* d_nsel, float* oml, int T, cudaStream_t st = mst::main_st, int force = 0);

// ---- mixture of experts on the native layout
static constexpr int CAN_MAXK = 128;
static constexpr int CAN_TROWS = 128, CAN_TGRP = 16, CAN_MAXT = 78;      // W1 tile: at most so many used neurons / neuron groups; most tiles of an expert
struct CanJob { const uint8_t *w1, *s1, *w2c, *s2; const uint32_t *meta, *meta1; int32_t K, n_tiles, row; int32_t ids[CAN_MAXK]; uint8_t tile[CAN_MAXT + 2]; uint32_t save, gid; int32_t nb, p1; };   // tile[i]: first group of W1 tile i, tile[n_tiles] = 224; row: first row of the results in part
// meta: 224 x {mask of used neurons (W2 column not +-0), rank}; meta1: the same for the W1 rows that are computed (native_format.hpp, nat_rows)
// Cuts the 224 groups of 32 neurons into runs with at most CAN_TROWS computed rows; meta: the table meta1
inline int can_tiles(const uint32_t* meta, uint8_t* tile) {
    int n = 0, rows = CAN_TROWS + 1, grps = 0;
    for (int g = 0; g < 224; g++) {
        const int c = __builtin_popcount(meta[2 * g]);
        if (rows + c > CAN_TROWS || grps == CAN_TGRP) { tile[n++] = static_cast<uint8_t>(g); rows = 0; grps = 0; }
        rows += c; grps++;
    }
    tile[n] = 224; return n;
}
struct CanAcc { uint32_t row; float w; };
void long_layer();      // R09: a layer of a long prompt begins: its unpacked matrices start at the front of the buffer, so that all of them fit
void moe_order(const uint8_t* lat_e4m3, int first, int rows, int cap, cudaStream_t st);      // R09: before moe_jobs with BN = 128: the latents once more in the byte order of the kernel for 128 tokens; cap: rows of the buffer
// R10: two ways to calculate, chosen when the engine starts (NC422_MODE) and never changed while it runs. "precise": fewer roundings, the default. "official": rounds where the official vLLM code does.
enum : int { CM_SCORE = 1, CM_DENOM = 2, CM_HALF = 4, CM_SILU = 8, CM_IMG_HALF = 16, CM_TANH = 32, CM_PRECISE = 0, CM_OFFICIAL = 63 };
// CM_SCORE: index scores in BF16 step by step; FP32 only for prompt tokens that see 65,536 positions or more. CM_DENOM: attention weights are rounded in the numerator only. CM_HALF: the two nodes' halves are rounded to BF16 before they
// are added. CM_SILU: SiLU of the image encoder rounded before the product. CM_IMG_HALF: its two row-parallel products as two rounded halves. CM_TANH: tanh inside the experts as the official kernel has it.
extern int calc_mode; void set_mode(int bits);      // also sets moe_rule
static constexpr int DSA_FP32_FROM = 65536; extern int32_t dsa_dec_from[32];      // per slot: position from which on tokens were generated, not read (both nodes)
extern int& moe_rule;        // R10. Bit 0: the scale of 32 activations counts unused neurons as well (official rule), bit 1: tanh as the official kernel computes it. 0 = a36c
void moe_bound(const uint8_t* lat_e4m3, const uint8_t* lat_sf, int first, int rows, int cap, float tau, cudaStream_t st);      // R10: before moe_jobs: what W1 rows with a norm up to tau can reach at most for these latents
// R10, W1 rows on the SSD (r10_save.hpp): the kernels ask for groups through a box in memory that both sides see, and wait. Two sets, one per stream.
static constexpr uint32_t SV_SLOT = 32768;
struct alignas(64) SaveBox { uint32_t post, count, turn; uint32_t fill[13]; uint32_t done, ready; uint32_t fill2[14]; };      // post: number of the call that waits; done: number of the call that is answered
static constexpr uint32_t SV_PART = 2048;      // groups in memory at the same time per stream. A longer list goes in parts, computed by one block: turn = parts it has used up, ready = parts that are there
struct CanSave { const float* gn = nullptr; const uint8_t* stage = nullptr; SaveBox* box = nullptr; uint32_t *want = nullptr, *slot = nullptr, *cnt = nullptr; int cap = 0; };      // want: {place of the expert << 8 | group, job << 16 | token}
void moe_save(const CanSave& s);
void moe_fixed(uint32_t out[2]);      // R10: groups that had to be computed in full since the last call, passes of the check
extern int& moe_new128;      // R09: 0 = the kernels of R08 for 128 tokens. he and hs need 65,536 and 4,096 bytes of slack behind the last row
extern int& moe_sparse_nt; extern int& dense_plan_mode;      // R09: W2 on used columns only up to this many warps of 8 tokens (0 = never)
void moe_jobs(int BN, const CanJob* d_jobs, int n, const uint8_t* lat_e4m3, const uint8_t* lat_sf, uint8_t* he, uint8_t* hs, uint32_t* um, float* part, cudaStream_t st, int lane = 0);      // lane: work space, one per stream in use (0, 1)
void moe_acc(const int32_t* d_toks, const int32_t* d_start, const CanAcc* d_ents, int n_tok, const float* part, long long* sum, uint32_t* d_bad, cudaStream_t st);
void moe_sum(const int32_t* d_start, const CanAcc* d_ents, int T, const float* part, float* out, uint32_t* d_bad, cudaStream_t st);      // all entries of T tokens at once: same result as moe_acc + moe_out
void moe_out(const long long* sum, float* out, int n, cudaStream_t st);
}  // namespace canon
