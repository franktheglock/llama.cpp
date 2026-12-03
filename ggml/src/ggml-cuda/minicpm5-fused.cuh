#pragma once

#include "common.cuh"

// Returns true unless GGML_CUDA_MINICPM5_FUSED=0 is set in the environment.
bool ggml_cuda_minicpm5_fused_enabled();

// GQA-16 Q8_0 FlashAttention decode / small-batch verify kernel (D=128, Q8_0 K/V).
bool ggml_cuda_should_use_fattn_gqa_q8(const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_gqa_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Fused MoE down-projection + router weighted reduction + shared expert down + residual add.
// Handles n_tokens <= 8 for Q4_K / Q6_K down weights (K == 512).
bool ggml_cuda_should_use_moe_down_fused(
    const ggml_tensor * down_exps,
    const ggml_tensor * routed_act,
    const ggml_tensor * ids,
    const ggml_tensor * weights,
    const ggml_tensor * down_shexp,
    const ggml_tensor * shexp_act,
    const ggml_tensor * residual,
    const ggml_tensor * dst);

void ggml_cuda_op_moe_down_fused(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor *         down_exps,
    const ggml_tensor *         routed_act,
    const ggml_tensor *         ids,
    const ggml_tensor *         weights,
    const ggml_tensor *         down_shexp,
    const ggml_tensor *         shexp_act,
    const ggml_tensor *         residual,
    ggml_tensor *               dst);

// Fused RMSNorm + Q8_1 quantization + 4-way Q/K/V/Gate projection (Q4_K / Q6_K, n_tokens == 1).
bool ggml_cuda_should_use_rms_norm_qkv_gate_fused(
    const ggml_tensor * inp,
    const ggml_tensor * norm_w,
    const ggml_tensor * const w[4],
    const ggml_tensor * const dst[4]);

void ggml_cuda_op_rms_norm_qkv_gate_fused(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor *         inp,
    const ggml_tensor *         norm_w,
    float                       eps,
    const ggml_tensor * const   w[4],
    ggml_tensor * const         dst[4]);

// Fused sigmoid(gate) * x -> Q8_1 + Q4_K output projection (+ optional residual add), n_tokens == 1.
bool ggml_cuda_should_use_sigmoid_mul_mmvq_fused(
    const ggml_tensor * x,
    const ggml_tensor * gate,
    const ggml_tensor * w,
    const ggml_tensor * residual,
    const ggml_tensor * dst);

void ggml_cuda_op_sigmoid_mul_mmvq_fused(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor *         x,
    const ggml_tensor *         gate,
    const ggml_tensor *         w,
    const ggml_tensor *         residual,
    ggml_tensor *               dst);

// Fused MoE routed + shared gate/up + SwiGLU (Q4_K, K=2048, n_tokens == 1, 8 warps/block).
bool ggml_cuda_should_use_moe_gate_up_fused(
    const ggml_tensor * up_exps,
    const ggml_tensor * gate_exps,
    const ggml_tensor * inp,
    const ggml_tensor * ids,
    const ggml_tensor * shared_up,
    const ggml_tensor * shared_gate,
    const ggml_tensor * routed_dst,
    const ggml_tensor * shared_dst,
    ggml_glu_op         glu_op);

void ggml_cuda_op_moe_gate_up_fused(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor *         up_exps,
    const ggml_tensor *         gate_exps,
    const ggml_tensor *         inp,
    const ggml_tensor *         ids,
    const ggml_tensor *         shared_up,
    const ggml_tensor *         shared_gate,
    ggml_tensor *               routed_dst,
    ggml_tensor *               shared_dst);
