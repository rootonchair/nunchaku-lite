"""The native activation quantizer ignores strides, so the wrappers must hand it contiguous input."""

import types

import pytest
import torch

from nunchaku_lite.linear import SVDQW4A4Linear
from nunchaku_lite.ops import quantize as quantize_mod


@pytest.fixture
def kernel_inputs(monkeypatch):
    seen = []

    def record(input, *args):
        seen.append(input)

    ops = types.SimpleNamespace(quantize_w4a4_act_fuse_lora=record, quantize_w4a4_act_hadamard_fuse_lora=record)
    monkeypatch.setattr(quantize_mod, "get_ops", lambda: ops)
    return seen


@pytest.mark.parametrize("precision", ["int4", "nvfp4"])
@pytest.mark.parametrize("rotation", [None, "hadamard"])
def test_channel_slice_reaches_the_kernel_contiguous(kernel_inputs, precision, rotation):
    layer = SVDQW4A4Linear(64, 128, precision=precision, input_rotation=rotation)
    gated = torch.randn(1, 5, 128, dtype=torch.bfloat16)
    x = gated[..., :64].reshape(5, 64)  # what a SwiGLU block passes to its output projection
    assert not x.is_contiguous()

    layer.quantize(x)

    assert kernel_inputs[0].is_contiguous()
    assert torch.equal(kernel_inputs[0], x)


def test_contiguous_input_is_not_copied(kernel_inputs):
    x = torch.randn(5, 64, dtype=torch.bfloat16)
    SVDQW4A4Linear(64, 128).quantize(x)
    assert kernel_inputs[0].data_ptr() == x.data_ptr()
