#pragma once
#include "main_stream.hpp"

#include "kernels_v4.cuh"

namespace nc422 {

void gpu_mxfp8_quant_dual(const float* x_in, float* x_out_f32, uint8_t* x_out_e4m3, uint8_t* x_out_sf,
                          int T, int cols, cudaStream_t stream = mst::main_st);

struct TokBatch64 {
    int32_t ids[64];
    float weights[64];
    int32_t K;
};

// Blackwell sm_121a hardware MXFP4 (E2M1) x MXFP8 (E4M3) block-scaled Tensor Core GEMM for K tokens (4..64)
// reading weights ONCE per up to 64 tokens (coalesced LDG.128 + W2 Split-K=4)!
void gpu_mxfp4_expert_tc(
    const uint8_t* w1_q, const uint8_t* w1_sf,
    const uint8_t* w2_q, const uint8_t* w2_sf,
    const uint8_t* d_latents_e4m3,  // [T_total, 1536] E4M3
    const uint8_t* d_latents_sf,    // [T_total, 48] UE8M0
    const TokBatch64& tb,
    float* d_hidden_batch,          // [64, 7168] FP32 scratch
    uint8_t* d_hid_e4m3,            // [64, 7168] E4M3 scratch
    uint8_t* d_hid_sf,              // [64, 224] UE8M0 scratch
    float* d_partial_batch,         // [T_total, 1536] accumulator
    cudaStream_t stream = mst::main_st);

void gpu_batch_unpack_weights_v3(const RansSegDesc* d_segs, int n_segs, cudaStream_t stream = mst::main_st);

// R07 ERGO W2 Activation Sparsity Counters (diagnostic only, default unused!)
void gpu_w2_sparsity_accum_e4m3(const uint8_t* x_e4m3, const uint8_t* x_sf, int K,
                                uint8_t* d_nz_mask, uint64_t* d_layer_stats, cudaStream_t stream = mst::main_st);
void gpu_w2_sparsity_accum_f32(const float* x_f32, int K,
                               uint8_t* d_nz_mask, uint64_t* d_layer_stats, cudaStream_t stream = mst::main_st);
void gpu_w2_sparsity_finish_expert(const uint8_t* d_nz_mask, int total_k,
                                   uint64_t* d_layer_stats, cudaStream_t stream = mst::main_st);
void gpu_w2_sparsity_fused_batch(const FusedBypassDesc* d_descs, int n_bypass, int k_stride,
                                 const float* d_bypass_hidden, uint64_t* d_layer_stats, cudaStream_t stream = mst::main_st);

}  // namespace nc422
