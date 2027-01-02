import pytest
import torch

from nunchaku_lite.ops import moe as moe_mod
from nunchaku_lite.ops.moe import moe_w4a4_cuda
from nunchaku_lite.ops.mps import pack_svdq_weight
from nunchaku_lite.ops.quantize import hadamard_rotate

FP4_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _has_native_op() -> bool:
    try:
        from nunchaku_lite.ops.backend import get_ops

        return hasattr(get_ops(), "moe_w4a4")
    except Exception:  # noqa: BLE001 - feature probe: any failure means "unavailable", so skip
        return False


requires_native_op = pytest.mark.skipif(
    not torch.cuda.is_available() or not _has_native_op(),
    reason="needs CUDA and a kernel build with moe_w4a4",
)


# --- wrapper (CPU) ----------------------------------------------------------------------


def _call(**kwargs):
    t = torch.zeros(1)
    options = {"d_expert": 256, "activation": "swiglu", **kwargs}
    return moe_w4a4_cuda(torch.zeros(4, 2, 128), *[t] * 9, **options)


def test_wrapper_passes_contiguous_input_and_flags(monkeypatch):
    seen = []

    class Ops:
        def moe_w4a4(self, *args):
            seen.extend(args)
            return "out"

    monkeypatch.setattr(moe_mod, "get_ops", lambda: Ops())
    t = torch.zeros(1)
    x = torch.zeros(2, 4, 128).transpose(0, 1)
    assert moe_w4a4_cuda(x, t, t, t, t, t, t, t, t, t, d_expert=256, activation="swiglu", hadamard=True) == "out"
    assert seen[0].is_contiguous() and seen[0].shape == (4, 2, 128)
    assert seen[-5:] == [None, 256, "swiglu", False, True]


def test_wrapper_reports_old_backend(monkeypatch):
    monkeypatch.setattr(moe_mod, "get_ops", lambda: object())
    with pytest.raises(NotImplementedError, match="moe_w4a4"):
        _call()


def test_wrapper_rejects_unsupported_arguments():
    with pytest.raises(ValueError, match="only supported for INT4"):
        _call(fp4=True, hadamard=True)
    with pytest.raises(ValueError, match="activation must be"):
        _call(activation="gelu")
    with pytest.raises(ValueError, match="multiples of 128"):
        _call(d_expert=200)


# --- native op --------------------------------------------------------------------------


def _row_gain(x):
    """Power of two that brings the largest value of every row between 1024 and 2048."""
    largest = x.abs().amax(-1, keepdim=True)
    return torch.where(largest > 0, torch.exp2(10 - largest.clamp_min(1e-30).log2().floor()), 1.0)


def _round_activation(x, mode, gain=1.0):
    """4-bit rounding of the kernel, in float32: groups of 16 (NVFP4, after multiplying with gain) or 64 channels."""
    if mode == "int4_hadamard":
        x = hadamard_rotate(x)
    groups = x.reshape(-1, 16 if mode == "nvfp4" else 64)
    largest = groups.abs().amax(-1, keepdim=True)
    if mode != "nvfp4":
        scale = (largest / 7).clamp_min(1e-12)
        return ((groups / scale).round().clamp(-8, 7) * scale).view(x.shape)
    values = FP4_VALUES.to(x)
    groups = (x * gain).reshape(-1, 16)
    scale = (groups.abs().amax(-1, keepdim=True) / 6).clamp_max(448).to(torch.float8_e4m3fn).float()
    codes = torch.bucketize((groups / scale.clamp_min(1e-12)).abs(), (values[1:] + values[:-1]) / 2)
    return (values[codes] * groups.sign() * scale).view(x.shape) / gain


def _random_weight(experts, n, k, mode):
    """Random codes and scales: packed tensors for the kernel, and the (rotated) float weight (experts, n, k)."""
    codes = torch.randint(0, 16, (experts * n, k), device="cuda")
    packed = pack_svdq_weight(codes)
    if mode == "nvfp4":
        values = torch.cat([FP4_VALUES, -FP4_VALUES]).cuda()[codes]
        scale = (torch.rand(experts * n, k // 16, device="cuda") * 0.03 + 0.01).to(torch.float8_e4m3fn)
        weight = values.view(experts * n, k // 16, 16) * scale.float().unsqueeze(-1)
        packed_scale = scale.view(experts * n // 128, 1, 4, 4, 8, k // 64, 4).permute(0, 5, 1, 4, 3, 2, 6).contiguous()
    else:
        values = ((codes ^ 8) - 8).float()
        scale = (torch.rand(experts * n, k // 64, device="cuda") * 0.02 + 0.005).to(torch.bfloat16)
        weight = values.view(experts * n, k // 64, 64) * scale.float().unsqueeze(-1)
        packed_scale = scale.view(experts, n, k // 64).transpose(1, 2).contiguous()
    return packed, packed_scale, weight.view(experts, n, k)


def _input_without_rounding_ties(tokens, heads, channels, mode):
    """Values (after the rotation, if any) about a quarter step away from every rounding threshold.

    On a threshold, the last bit of a float decides between two codes, and that bit depends on the GPU.
    """
    if mode == "nvfp4":
        x = FP4_VALUES.cuda()[torch.randint(0, 7, (tokens, heads, channels), device="cuda")] + 0.125
    else:
        x = torch.randint(0, 7, (tokens, heads, channels), device="cuda") + 0.25
    x = x * (torch.randint(0, 2, x.shape, device="cuda") * 2 - 1)
    x[..., :: 16 if mode == "nvfp4" else 64] = 6.0 if mode == "nvfp4" else 7.0
    if mode == "int4_hadamard":
        x = hadamard_rotate(x)  # its own inverse
    return x.to(torch.bfloat16)


@requires_native_op
@pytest.mark.parametrize(
    "heads,d_head,d_expert,activation",
    [(2, 128, 128, "swiglu7"), (2, 256, 1280, "swiglu7"), (2, 512, 2048, "swiglu7"),
     (2, 256, 1280, "swiglu"), (1, 2048, 768, "swiglu"), (1, 4096, 3072, "swiglu")],
)  # fmt: skip
@pytest.mark.parametrize("mode", ["nvfp4", "int4", "int4_hadamard"])
def test_native_op_matches_pytorch(mode, heads, d_head, d_expert, activation):
    major = torch.cuda.get_device_capability()[0]
    if major < (12 if mode == "nvfp4" else 8):
        pytest.skip(f"{mode} experts need a newer GPU")
    torch.manual_seed(0)
    tokens = 300
    counts = [300, 0, 1, 129, 128, 17]  # a full and several partial tiles, and an expert without tokens
    experts = len(counts)
    token_ids = torch.cat([torch.randperm(tokens)[:c] for c in counts]).int().cuda()
    offsets = torch.tensor([0, *counts]).cumsum(0).cuda()
    probs = torch.rand(len(token_ids), device="cuda")
    gains = torch.rand(experts, 3, device="cuda") + 0.5
    x = _input_without_rounding_ties(tokens, heads, d_head, mode)
    gate, up = (_random_weight(experts, d_expert, d_head, mode) for _ in range(2))
    down = _random_weight(experts, d_head, d_expert, mode)

    y = moe_w4a4_cuda(
        x, token_ids, probs, offsets, *gate[:2], *up[:2], *down[:2],
        d_expert=d_expert, activation=activation, gains=gains, fp4=mode == "nvfp4", hadamard=mode == "int4_hadamard",
    )  # fmt: skip

    expected = torch.zeros_like(x, dtype=torch.float32)
    for e in range(experts):
        pairs = slice(int(offsets[e]), int(offsets[e + 1]))
        ids, head = token_ids[pairs].long(), e // (experts // heads)
        if len(ids) == 0:
            continue
        rounded = _round_activation(x[ids, head].float(), mode, _row_gain(x[ids, head].float()))
        g, u = rounded @ gate[2][e].T * gains[e, 0], rounded @ up[2][e].T * gains[e, 1]
        if activation == "swiglu7":
            g, u = g.clamp_max(7), u.clamp(-7, 7)
            hidden = g * torch.sigmoid(1.702 * g) * (u + 1)
        else:
            hidden = torch.nn.functional.silu(g) * u
        hidden = _round_activation(hidden, mode, 32.0 if activation == "swiglu7" else 1.0)
        expected[:, head].index_add_(0, ids, hidden @ down[2][e].T * gains[e, 2] * probs[pairs, None])
    assert y.dtype == torch.float32 and y.shape == x.shape
    assert (y - expected).norm() / expected.norm() < 5e-3


@requires_native_op
@pytest.mark.parametrize("size", [1e-3, 1e-2, 1.0])
def test_nvfp4_keeps_the_precision_of_small_inputs(size):
    if torch.cuda.get_device_capability()[0] < 12:
        pytest.skip("nvfp4 experts need a newer GPU")
    torch.manual_seed(0)
    tokens, d_head, d_expert = 256, 512, 2048
    x = (torch.randn(tokens, 1, d_head, device="cuda") * size).to(torch.bfloat16)
    gate, up = (_random_weight(1, d_expert, d_head, "nvfp4") for _ in range(2))
    down = _random_weight(1, d_head, d_expert, "nvfp4")
    token_ids, offsets = torch.arange(tokens, device="cuda").int(), torch.tensor([0, tokens], device="cuda")
    y = moe_w4a4_cuda(
        x, token_ids, torch.ones(tokens, device="cuda"), offsets, *gate[:2], *up[:2], *down[:2],
        d_expert=d_expert, activation="swiglu7", fp4=True,
    )[:, 0]  # fmt: skip
    g, u = (x[:, 0].float() @ w[2][0].T for w in (gate, up))
    g, u = g.clamp_max(7), u.clamp(-7, 7)
    unrounded = (g * torch.sigmoid(1.702 * g) * (u + 1)) @ down[2][0].T
    assert (y - unrounded).norm() / unrounded.norm() < 0.25


@requires_native_op
def test_native_op_without_pairs_returns_zeros():
    x = torch.ones(3, 2, 128, device="cuda", dtype=torch.bfloat16)
    w = _random_weight(2, 128, 128, "int4")[:2]
    none, offsets = torch.zeros(0, device="cuda"), torch.zeros(3, device="cuda").long()
    y = moe_w4a4_cuda(x, none.int(), none, offsets, *w, *w, *w, d_expert=128, activation="swiglu")
    assert y.shape == x.shape and not y.any()


@requires_native_op
def test_native_op_rejects_wrong_weight_size():
    x = torch.ones(3, 2, 128, device="cuda", dtype=torch.bfloat16)
    w = _random_weight(2, 128, 128, "int4")[:2]
    none, offsets = torch.zeros(0, device="cuda"), torch.zeros(3, device="cuda").long()
    with pytest.raises(RuntimeError, match="qweight_gate must hold"):
        moe_w4a4_cuda(x, none.int(), none, offsets, *w, *w, *w, d_expert=256, activation="swiglu")
