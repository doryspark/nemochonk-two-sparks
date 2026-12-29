#pragma once
#include "main_stream.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace nc422 {

static constexpr int D_MODEL = 5632;
static constexpr int NUM_WIDE = 3;
static constexpr int GDP_HEADS_LOCAL = 20;
static constexpr int GDP_K_DIM = 128;
static constexpr int GDP_V_DIM = 64;
static constexpr int GDP_CONV_CH_LOCAL = 2560 + 7680 + 3840;  // 14080
static constexpr int DSA_Q_HEADS_LOCAL = 16;
static constexpr int DSA_Q_HEADS_FULL = 32;
static constexpr int DSA_HEAD_DIM = 256;
static constexpr int DSA_KV_ROW_BYTES = 528;    // 256 FP8 K + 256 FP8 V + 4 FP32 scales
static constexpr int DSA_IDX_ROW_BYTES = 132;   // 128 FP8 K + 1 FP32 scale
static constexpr int DSA_TOPK = 2048;
static constexpr int KV_PAGE_TOKENS = 8192;     // 8K tokens/page (power of 2: pos >> 13, pos & 8191)
static constexpr int KV_PAGE_SHIFT = 13;
static constexpr int KV_PAGE_MASK = KV_PAGE_TOKENS - 1;
static constexpr int MAX_KV_PAGES = 128;        // Up to 128 * 8192 = 1,048,576 (1M) tokens!
static constexpr int MOE_NUM_EXPERTS = 512;
static constexpr int MOE_TOPK = 10;
static constexpr int MOE_LATENT = 1536;
static constexpr int MOE_HIDDEN = 7168;
static constexpr int VOCAB_SIZE = 262144;
static constexpr int VOCAB_LOCAL = 131072;      // TP=2 exact half vocab per Spark
#ifndef NC422_MAX_CHUNK
#define NC422_MAX_CHUNK 512
#endif
static constexpr int MAX_CHUNK = NC422_MAX_CHUNK;           // Chunked prefill max batch size (512/1024/2048)
static constexpr int BYPASS_K_MAX = 8;          // Templated K=1 / K=4 / K=8 fused rANS+MXFP4 (zero register bloat!)

struct RansSegDesc {
    const uint8_t* src;
    uint8_t* pair;
    uint8_t which;      // 0=w1, 1=s1, 2=w2, 3=s2
    uint32_t seg_bytes; // compressed segment length (for bounds-safe 128B prefetch in V3)
};

struct FusedBypassDesc {
    const uint8_t* w1_comp;   // compressed w1 segment (or raw if w1_raw)
    const uint8_t* w2_comp;   // compressed w2 segment (or raw if w2_raw)
    uint8_t* s1_buf;          // [344064] decoded w1 scales
    uint8_t* s2_buf;          // [344064] decoded w2 scales
    int32_t tok_ids[BYPASS_K_MAX];       // up to 12 tokens routed to this expert
    float tok_weights[BYPASS_K_MAX];     // router weights
    int32_t K;                // 1..12
    uint8_t w1_is_raw;
    uint8_t w2_is_raw;
};

struct SampleScratchV4 {
    uint32_t* hist;         // [4096]
    float* blk_max;         // [128]
    float* g_max_lse;       // [2] = {g_max_scaled, sum_exp_scaled}
    uint32_t* meta;         // [2] = {thresh_bin12, cand_cnt}
    int32_t* cand_ids;      // [16384]
    float* cand_vals;       // [16384]
};

struct TopKMeta {
    uint32_t thresh_bin12;
    uint32_t gt_count;
    uint32_t thresh_bin24;
    uint32_t gt24_count;
    uint32_t out_cnt;
    uint32_t eq_cnt;
};

struct DsaScratchV4 {
    uint8_t* iq_fp8;        // [8 * 128]
    float* iq_scales;       // [8]
    float* idx_scores;      // dynamically sized up to cap_tokens
    int cap_tokens;
    uint32_t* hist1;        // [4096]
    uint32_t* hist2;        // [4096]
    TopKMeta* meta;         // [1]
    int32_t* topk_ids;      // [DSA_TOPK]
    int32_t* eq_ids;        // [16384]
    // Split-K attention merge workspace: [DSA_Q_HEADS_FULL * 8 * (256 + 2)]
    float* split_out;       // [32 * 8 * 256]
    float* split_ml;        // [32 * 8 * 2] (m, denom)
};

// --- Core Linear & Residual Ops ---
void gpu_linear_bf16_batch(cublasHandle_t handle, const __nv_bfloat16* W, const __nv_bfloat16* X,
                           __nv_bfloat16* Y, int M, int K, int T, cudaStream_t stream = mst::main_st);
void gpu_linear_bf16_halves(cublasHandle_t handle, const __nv_bfloat16* W, const __nv_bfloat16* X, __nv_bfloat16* Y, __nv_bfloat16* tmp, int M, int K, int T, cudaStream_t stream = mst::main_st);
void gpu_linear_fp32_batch(cublasHandle_t handle, const __nv_bfloat16* W, const __nv_bfloat16* X,
                           float* Y, int M, int K, int T, cudaStream_t stream = mst::main_st);

void gpu_lookup_emb_batch(const __nv_bfloat16* emb_table, const int32_t* d_tokens, int T,
                          __nv_bfloat16* out, cudaStream_t stream = mst::main_st);
void gpu_expand_emb_to_wide(const __nv_bfloat16* emb_b, int T, __nv_bfloat16* wide_b, cudaStream_t stream = mst::main_st);
void gpu_wide_read_rmsnorm(const __nv_bfloat16* wide, const __nv_bfloat16* read_logit,
                           const __nv_bfloat16* norm_w, __nv_bfloat16* out, int T, cudaStream_t stream = mst::main_st);
void gpu_wide_write(__nv_bfloat16* wide, const __nv_bfloat16* write_logit,
                    const __nv_bfloat16* ret_logit, const __nv_bfloat16* delta,
                    const __nv_bfloat16* extra, int T, cudaStream_t stream = mst::main_st);
void gpu_allreduce_wide_write(const float* y_local, const float* y_peer,
                              __nv_bfloat16* wide, const __nv_bfloat16* write_logit,
                              const __nv_bfloat16* ret_logit, const __nv_bfloat16* extra,
                              int T, cudaStream_t stream = mst::main_st);
void gpu_clamped_relu2(__nv_bfloat16* x, int n, cudaStream_t stream = mst::main_st);
void gpu_layernorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
                        __nv_bfloat16* out, int n, float eps, int T, cudaStream_t stream = mst::main_st);
void gpu_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w,
                      __nv_bfloat16* out, int n, float eps, int T, cudaStream_t stream = mst::main_st);
void gpu_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int n, cudaStream_t stream = mst::main_st);
void gpu_concat_2xD(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int T, cudaStream_t stream = mst::main_st);
void gpu_sum_f32_to_bf16(const float* a, const float* b, __nv_bfloat16* out, int n, cudaStream_t stream = mst::main_st);
void gpu_bf16_to_f32(const __nv_bfloat16* in, float* out, int n, cudaStream_t stream = mst::main_st);

// --- TP=2 GDP Linear Attention ---
void gpu_gdp_step_tp2(
    __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
    const __nv_bfloat16* dec, const __nv_bfloat16* beta, const __nv_bfloat16* gate,
    const __nv_bfloat16* q_conv_w, const __nv_bfloat16* k_conv_w, const __nv_bfloat16* v_conv_w,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* o_norm_w,
    __nv_bfloat16* conv_window, float* ssm_state, __nv_bfloat16* mid_out, cudaStream_t stream = mst::main_st);

// --- Paged Ultra-Long DSA Attention (Up to 1M Tokens, Parallel Radix Top-K = 2048!) ---
void launch_dsa_topk_select(DsaScratchV4&, int, cudaStream_t);

void gpu_dsa_step_tp2_paged(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* iq, const __nv_bfloat16* ik, const __nv_bfloat16* iw,
    uint8_t* const* d_kv_pages, uint8_t* const* d_idx_pages,
    int pos, DsaScratchV4& scratch, __nv_bfloat16* mid_out, cudaStream_t stream = mst::main_st);

void gpu_mtp_write_rows(const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* ik, __nv_bfloat16* const* kv, uint8_t* const* idx, int pos0, int T, cudaStream_t st = mst::main_st);
void gpu_mtp_dsa_step_paged(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* iq, const __nv_bfloat16* ik, const __nv_bfloat16* iw,
    __nv_bfloat16* const* d_kv_pages, uint8_t* const* d_idx_pages,
    int pos, DsaScratchV4& scratch, __nv_bfloat16* mid_out, cudaStream_t stream = mst::main_st);

// --- MoE Router, Combine, rANS Unpack, Blackwell e2m1x2 Batched MXFP4, & Fused On-the-Fly rANS+MXFP4 ---
void gpu_router_topk(const float* logits, const float* bias,
                     int32_t* ids_out, float* weights_out, int T, cudaStream_t stream = mst::main_st);
void gpu_combine_rmsnorm(const float* partial_sum, const __nv_bfloat16* norm_w,
                         __nv_bfloat16* out_bf16, int T, cudaStream_t stream = mst::main_st);
void gpu_combine_rmsnorm_add(const float* p_local, const float* p_peer, const __nv_bfloat16* norm_w,
                             __nv_bfloat16* out_bf16, int T, cudaStream_t stream = mst::main_st);

void gpu_batch_unpack_scales(const RansSegDesc* d_segs, int n_segs, cudaStream_t stream = mst::main_st);
void gpu_batch_unpack_weights(const RansSegDesc* d_segs, int n_segs, cudaStream_t stream = mst::main_st);

void gpu_mxfp8_quant_batch(const float* x_in, float* x_out, int T, int cols, cudaStream_t stream = mst::main_st);

struct TokBatch8 {
    int32_t ids[8];
    float weights[8];
    int32_t K;
};

// Runs ONE cached (or MTP direct-comp_pool) MXFP4 expert for K tokens (1..8) reading weights ONCE!
// Passed by value in kernel args (zero H2D memcpy, zero race condition!)
void gpu_mxfp4_expert_batched(
    const uint8_t* w1_q, const uint8_t* w1_sf,
    const uint8_t* w2_q, const uint8_t* w2_sf,
    const float* d_latents_q_all,   // [T_total, 1536] already MXFP8-quantized!
    const TokBatch8& tb,
    float* d_hidden_batch,          // [8, 7168] scratch
    float* d_partial_batch,         // [T_total, 1536] accumulator
    cudaStream_t stream = mst::main_st);

// Runs `n_bypass` cache-bypass experts IN ONE BATCHED LAUNCH without writing 11.71 MB weights to DRAM!
// max_k_in_batch selects specialized K_MAX=1 (zero-loop, max occupancy), K_MAX=4, or K_MAX=8!
void gpu_fused_rans_experts_batch(
    const FusedBypassDesc* d_descs,
    int n_bypass,
    int max_k_in_batch,
    const float* d_latents_q_all,   // [T_total, 1536] already MXFP8-quantized!
    float* d_bypass_hidden,         // [n_bypass * K_STRIDE * 7168] scratch
    float* d_partial_batch,         // [T_total, 1536] accumulator
    cudaStream_t stream = mst::main_st);

// --- Batched LM Head Top-K & Lossless Sampling ---
void gpu_apply_logit_penalties(
    float* logits, int n_local, int vocab_offset,
    const int32_t* d_hist_counts,   // [n_local] token frequency in history (or nullptr)
    float rep_penalty, float pres_penalty, float freq_penalty,
    const uint32_t* d_allowed_mask, // bitmask [n_local / 32] (or nullptr)
    cudaStream_t stream = mst::main_st);

// V5 canonical vLLM-order penalties: repetition_penalty on (prompt | gen),
// frequency_penalty & presence_penalty on gen_counts > 0 only.
void gpu_apply_logit_penalties_v5(
    float* logits, int n_local,
    const uint32_t* d_prompt_bits,  // [n_local / 32] bitmask of prompt tokens (or nullptr)
    const int32_t* d_gen_counts,    // [n_local] generated token counts (or nullptr)
    float rep_penalty, float pres_penalty, float freq_penalty,
    const uint32_t* d_allowed_mask, // bitmask [n_local / 32] (or nullptr)
    cudaStream_t stream = mst::main_st);

void gpu_inc_gen_count(int32_t* d_gen_counts, int32_t local_id, cudaStream_t stream = mst::main_st);

// Extract exact top-K (K <= 256) logits + indices AND local log-sum-exp in ~0.10 ms via Parallel Radix Filter!
void gpu_logits_topk_and_lse(
    const float* logits, int n_local, float inv_temp, int K_out,
    SampleScratchV4& scratch,
    int32_t* out_ids, float* out_vals, float* out_max_lse,  // out_max_lse[2] = {max_scaled, sum_exp_scaled}
    cudaStream_t stream = mst::main_st);

// Fast batch top-5 for T <= 4 (greedy MTP verify!)
void gpu_batch_argmax_top5(
    const float* logits_batch, int n_local, int T,
    int32_t* out_ids, float* out_vals, cudaStream_t stream = mst::main_st);

// --- Native CUDA Pixtral Vision Kernels ---
void gpu_vision_patch_conv(
    const float* d_img_chw, int H, int W, const __nv_bfloat16* d_w_conv,
    __nv_bfloat16* d_patches_out, cudaStream_t stream = mst::main_st);
void gpu_vision_rope_2d(
    __nv_bfloat16* d_q, __nv_bfloat16* d_k, int gh, int gw, cudaStream_t stream = mst::main_st);
void gpu_vision_bidir_attn(
    const __nv_bfloat16* d_q, const __nv_bfloat16* d_k, const __nv_bfloat16* d_v,
    int N, __nv_bfloat16* d_out, cudaStream_t stream = mst::main_st);
void gpu_vision_attn_fast(const __nv_bfloat16* d_q, const __nv_bfloat16* d_k, const __nv_bfloat16* d_v, int N, __nv_bfloat16* d_out, cudaStream_t stream = mst::main_st, int h0 = 0, int h1 = 16);
void gpu_vision_planes(const uint8_t* in, uint32_t count, void* out, cudaStream_t stream = mst::main_st);
void gpu_vision_silu_mul(
    const __nv_bfloat16* d_w1, const __nv_bfloat16* d_w3, __nv_bfloat16* d_out, int n, cudaStream_t stream = mst::main_st, bool of = false);      // of: official mode (R10)
void gpu_vision_patch_merge_unfold(
    const __nv_bfloat16* d_in, int gh, int gw, __nv_bfloat16* d_merged_out, cudaStream_t stream = mst::main_st);
void gpu_vision_gelu_tanh(__nv_bfloat16* x, int n, cudaStream_t stream = mst::main_st);

}  // namespace nc422
