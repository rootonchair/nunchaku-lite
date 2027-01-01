#include <torch/extension.h>

#include "ops_lite.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def_submodule("ops")
        .def("gemm_w4a4", nunchaku_lite::ops::gemm_w4a4)
        .def("quantize_w4a4_act_fuse_lora", nunchaku_lite::ops::quantize_w4a4_act_fuse_lora)
        .def("quantize_w4a4_act_hadamard_fuse_lora", nunchaku_lite::ops::quantize_w4a4_act_hadamard_fuse_lora)
        .def("awq_gemm_w4a16_g128_int16", nunchaku_lite::ops::awq_gemm_w4a16_g128_int16)
        .def("awq_gemm_w4a16_g64_int32", nunchaku_lite::ops::awq_gemm_w4a16_g64_int32)
        .def("gemv_awq", nunchaku_lite::ops::gemv_awq)
        .def("fused_cross_head_qk_norm_rope", nunchaku_lite::ops::fused_cross_head_qk_norm_rope)
        .def("per_head_qk_norm_rope3d_", nunchaku_lite::ops::per_head_qk_norm_rope3d_)
        .def("add_rmsnorm_modulate_", nunchaku_lite::ops::add_rmsnorm_modulate_)
        .def("silu_mul", nunchaku_lite::ops::silu_mul)
        .def("moe_w4a4", nunchaku_lite::ops::moe_w4a4)
        .def("fused_rms_norm_modulate", nunchaku_lite::ops::fused_rms_norm_modulate)
        .def("fused_affine_modulate", nunchaku_lite::ops::fused_affine_modulate)
        .def("attention_fp16", nunchaku_lite::ops::attention_fp16);
}
