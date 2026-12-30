"""SVDQW4A4Linear must accept what the nn.Linear it replaces accepts: any leading shape, and float32 under autocast."""

import pytest
import torch

from nunchaku_lite import linear as linear_mod
from nunchaku_lite.linear import SVDQW4A4Linear


@pytest.fixture
def kernel_inputs(monkeypatch):
    seen = []

    def quantize(x, **kwargs):
        seen.append(x)
        return x, None, None

    def gemm(act, out, **kwargs):
        assert out.shape[0] == act.shape[0] and out.dtype == act.dtype
        out.copy_(act.sum(-1, keepdim=True))

    monkeypatch.setattr(linear_mod, "svdq_quantize_w4a4_act_fuse_lora_cuda", quantize)
    monkeypatch.setattr(linear_mod, "svdq_quantize_w4a4_act_hadamard_fuse_lora_cuda", quantize)
    monkeypatch.setattr(linear_mod, "svdq_gemm_w4a4_cuda", gemm)
    return seen


@pytest.mark.parametrize("precision, rotation", [("nvfp4", None), ("int4", None), ("int4", "hadamard")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("leading_shape", [(5,), (2, 5), (2, 1, 5), (2, 3, 1, 5)])
def test_any_shape_and_float32_reach_the_kernel_flat_in_the_layer_dtype(
    kernel_inputs, precision, rotation, dtype, leading_shape
):
    layer = SVDQW4A4Linear(64, 128, precision=precision, input_rotation=rotation)
    x = torch.randn(*leading_shape, 64, dtype=dtype)

    out = layer(x)

    flat = x.reshape(-1, 64).to(torch.bfloat16)
    assert kernel_inputs[0].dtype == torch.bfloat16
    assert torch.equal(kernel_inputs[0], flat)
    assert out.shape == (*leading_shape, 128) and out.dtype == torch.bfloat16
    assert torch.equal(out[..., 0], flat.sum(-1).reshape(leading_shape))  # rows stay in order


def test_matching_input_is_not_copied(kernel_inputs):
    x = torch.randn(1, 5, 64, dtype=torch.bfloat16)
    SVDQW4A4Linear(64, 128)(x)
    assert kernel_inputs[0].data_ptr() == x.data_ptr()
