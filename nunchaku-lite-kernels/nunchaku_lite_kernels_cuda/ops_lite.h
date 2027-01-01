#pragma once

#include <optional>
#include <string>
#include <vector>

#include "interop/torch.h"
#include "kernels/awq/gemm_awq.h"
#include "kernels/awq/gemv_awq.h"
#include "kernels/zgemm/zgemm.h"

namespace nunchaku_lite::ops {

std::vector<torch::Tensor> fused_cross_head_qk_norm_rope(torch::Tensor q,
                                                         torch::Tensor k,
                                                         std::optional<torch::Tensor> q_weight,
                                                         std::optional<torch::Tensor> k_weight,
                                                         std::optional<torch::Tensor> q_cos,
                                                         std::optional<torch::Tensor> q_sin,
                                                         std::optional<torch::Tensor> k_cos,
                                                         std::optional<torch::Tensor> k_sin,
                                                         int64_t q_heads,
                                                         int64_t k_heads,
                                                         int64_t head_dim,
                                                         double eps,
                                                         bool interleaved);

void per_head_qk_norm_rope3d_(torch::Tensor q,
                              torch::Tensor k,
                              std::optional<torch::Tensor> q_weight,
                              std::optional<torch::Tensor> k_weight,
                              torch::Tensor cos_t,
                              torch::Tensor sin_t,
                              torch::Tensor cos_h,
                              torch::Tensor sin_h,
                              torch::Tensor cos_w,
                              torch::Tensor sin_w,
                              double q_scale,
                              double eps);

torch::Tensor add_rmsnorm_modulate_(torch::Tensor x,
                                    torch::Tensor residual,
                                    std::optional<torch::Tensor> weight,
                                    torch::Tensor one_plus_scale,
                                    torch::Tensor shift,
                                    double eps);

torch::Tensor silu_mul(torch::Tensor gate_up);

torch::Tensor moe_w4a4(torch::Tensor x,
                       torch::Tensor token_ids,
                       torch::Tensor probs,
                       torch::Tensor offsets,
                       torch::Tensor qweight_gate,
                       torch::Tensor wscales_gate,
                       torch::Tensor qweight_up,
                       torch::Tensor wscales_up,
                       torch::Tensor qweight_down,
                       torch::Tensor wscales_down,
                       std::optional<torch::Tensor> gains,
                       int64_t d_expert,
                       std::string activation,
                       bool fp4,
                       bool hadamard);

torch::Tensor fused_rms_norm_modulate(torch::Tensor x,
                                      std::optional<torch::Tensor> norm_weight,
                                      torch::Tensor scale,
                                      torch::Tensor shift,
                                      double eps);

torch::Tensor fused_affine_modulate(torch::Tensor x, torch::Tensor scale, torch::Tensor shift);

inline Tensor as_tensor(std::optional<torch::Tensor> &tensor) {
    return tensor.has_value() ? from_torch(tensor.value()) : Tensor{};
}

inline void gemm_w4a4(std::optional<torch::Tensor> act,
                      std::optional<torch::Tensor> wgt,
                      std::optional<torch::Tensor> out,
                      std::optional<torch::Tensor> qout,
                      std::optional<torch::Tensor> ascales,
                      std::optional<torch::Tensor> wscales,
                      std::optional<torch::Tensor> oscales,
                      std::optional<torch::Tensor> poolout,
                      std::optional<torch::Tensor> lora_act_in,
                      std::optional<torch::Tensor> lora_up,
                      std::optional<torch::Tensor> lora_down,
                      std::optional<torch::Tensor> lora_act_out,
                      std::optional<torch::Tensor> norm_q,
                      std::optional<torch::Tensor> norm_k,
                      std::optional<torch::Tensor> rotary_emb,
                      std::optional<torch::Tensor> bias,
                      std::optional<torch::Tensor> smooth_factor,
                      std::optional<torch::Tensor> out_vk,
                      std::optional<torch::Tensor> out_linearattn,
                      bool act_unsigned,
                      std::vector<float> lora_scales,
                      bool fuse_silu,
                      bool fp4,
                      float alpha,
                      std::optional<torch::Tensor> wcscales,
                      std::optional<torch::Tensor> out_q,
                      std::optional<torch::Tensor> out_k,
                      std::optional<torch::Tensor> out_v,
                      int attn_tokens) {
    TorchOpContext ctx;
    nunchaku::kernels::gemm_w4a4(as_tensor(act),
                                 as_tensor(wgt),
                                 as_tensor(out),
                                 as_tensor(qout),
                                 as_tensor(ascales),
                                 as_tensor(wscales),
                                 as_tensor(oscales),
                                 as_tensor(poolout),
                                 as_tensor(lora_act_in),
                                 as_tensor(lora_up),
                                 as_tensor(lora_down),
                                 as_tensor(lora_act_out),
                                 as_tensor(norm_q),
                                 as_tensor(norm_k),
                                 as_tensor(rotary_emb),
                                 as_tensor(bias),
                                 as_tensor(smooth_factor),
                                 as_tensor(out_vk),
                                 as_tensor(out_linearattn),
                                 act_unsigned,
                                 lora_scales,
                                 fuse_silu,
                                 fp4,
                                 alpha,
                                 as_tensor(wcscales),
                                 as_tensor(out_q),
                                 as_tensor(out_k),
                                 as_tensor(out_v),
                                 attn_tokens);
}

inline void quantize_w4a4_act_fuse_lora(std::optional<torch::Tensor> input,
                                        std::optional<torch::Tensor> output,
                                        std::optional<torch::Tensor> oscales,
                                        std::optional<torch::Tensor> lora_down,
                                        std::optional<torch::Tensor> lora_act_out,
                                        std::optional<torch::Tensor> smooth,
                                        bool fuse_glu,
                                        bool fp4) {
    TorchOpContext ctx;
    nunchaku::kernels::quantize_w4a4_act_fuse_lora(as_tensor(input),
                                                   as_tensor(output),
                                                   as_tensor(oscales),
                                                   as_tensor(lora_down),
                                                   as_tensor(lora_act_out),
                                                   as_tensor(smooth),
                                                   fuse_glu,
                                                   fp4);
}

inline void quantize_w4a4_act_hadamard_fuse_lora(std::optional<torch::Tensor> input,
                                                 std::optional<torch::Tensor> output,
                                                 std::optional<torch::Tensor> oscales,
                                                 std::optional<torch::Tensor> lora_down,
                                                 std::optional<torch::Tensor> lora_act_out,
                                                 std::optional<torch::Tensor> smooth,
                                                 bool fuse_glu,
                                                 bool fp4) {
    TorchOpContext ctx;
    nunchaku::kernels::quantize_w4a4_act_hadamard_fuse_lora(as_tensor(input),
                                                            as_tensor(output),
                                                            as_tensor(oscales),
                                                            as_tensor(lora_down),
                                                            as_tensor(lora_act_out),
                                                            as_tensor(smooth),
                                                            fuse_glu,
                                                            fp4);
}

inline torch::Tensor gemv_awq(torch::Tensor in_feats,
                              torch::Tensor kernel,
                              torch::Tensor scaling_factors,
                              torch::Tensor zeros,
                              int64_t m,
                              int64_t n,
                              int64_t k,
                              int64_t group_size) {
    TorchOpContext ctx;
    Tensor result = ::gemv_awq(from_torch(in_feats.contiguous()),
                               from_torch(kernel.contiguous()),
                               from_torch(scaling_factors.contiguous()),
                               from_torch(zeros.contiguous()),
                               static_cast<int>(m),
                               static_cast<int>(n),
                               static_cast<int>(k),
                               static_cast<int>(group_size));
    return to_torch(result);
}

inline torch::Tensor awq_gemm_w4a16_g128_int16(torch::Tensor in_feats,
                                               torch::Tensor kernel,
                                               torch::Tensor scaling_factors,
                                               torch::Tensor zeros) {
    TorchOpContext ctx;
    Tensor result = ::awq_gemm_w4a16_g128_int16(from_torch(in_feats.contiguous()),
                                                from_torch(kernel.contiguous()),
                                                from_torch(scaling_factors.contiguous()),
                                                from_torch(zeros.contiguous()));
    return to_torch(result);
}

inline torch::Tensor awq_gemm_w4a16_g64_int32(torch::Tensor in_feats,
                                              torch::Tensor kernel,
                                              torch::Tensor scaling_factors,
                                              torch::Tensor zeros) {
    TorchOpContext ctx;
    Tensor result = ::awq_gemm_w4a16_g64_int32(from_torch(in_feats.contiguous()),
                                               from_torch(kernel.contiguous()),
                                               from_torch(scaling_factors.contiguous()),
                                               from_torch(zeros.contiguous()));
    return to_torch(result);
}

inline void attention_fp16(torch::Tensor q,
                           torch::Tensor k,
                           torch::Tensor v,
                           torch::Tensor o,
                           double scale) {
    TorchOpContext ctx;
    nunchaku::kernels::attention_fp16(from_torch(q), from_torch(k), from_torch(v), from_torch(o), scale);
}

} // namespace nunchaku_lite::ops
