"""Mixture-of-experts feed-forward wrapper exposed by the active backend."""

import torch

from .backend import get_ops

ACTIVATIONS = ("swiglu", "swiglu7")


def moe_w4a4_cuda(
    x: torch.Tensor,
    token_ids: torch.Tensor,
    probs: torch.Tensor,
    offsets: torch.Tensor,
    qweight_gate: torch.Tensor,
    wscales_gate: torch.Tensor,
    qweight_up: torch.Tensor,
    wscales_up: torch.Tensor,
    qweight_down: torch.Tensor,
    wscales_down: torch.Tensor,
    d_expert: int,
    activation: str,
    gains: torch.Tensor | None = None,
    fp4: bool = False,
    hadamard: bool = False,
) -> torch.Tensor:
    """Run all W4A4 SwiGLU experts of a mixture-of-experts layer in one call.

    Every head owns ``experts / heads`` experts, which see only that head's channels. For each routed
    (token ``t``, expert ``e``) pair, with ``head = e // (experts / heads)``::

        g, u = x[t, head] @ gate[e].T, x[t, head] @ up[e].T
        h = activation(g, u)
        y[t, head] += prob * (h @ down[e].T)

    with ``activation``

    - ``"swiglu"``: ``silu(g) * u``;
    - ``"swiglu7"`` (MAGI-2): the same with both inputs clamped,
      ``min(g, 7) * sigmoid(1.702 * min(g, 7)) * (clamp(u, -7, 7) + 1)``.

    ``x`` and ``h`` are rounded to 4 bits like the input of any other W4A4 layer. For NVFP4, every row of ``x``
    is first multiplied with a power of two (and divided by it afterwards), and so is ``h`` of ``"swiglu7"``,
    because the E4M3 scales of very small values would be too coarse.

    Args:
        x: bf16 activations with shape ``(tokens, heads, d_head)``.
        token_ids: int32 token of every routed pair, sorted by expert, with shape ``(pairs,)``.
        probs: float32 routing weight of every pair.
        offsets: int64 tensor with shape ``(experts + 1,)``; the pairs of expert ``e`` are
            ``offsets[e]:offsets[e + 1]``.
        qweight_gate: Packed gate weights, ``(experts, d_expert, d_head / 2)`` bytes: the W4A4 linear layout
            of one expert after another.
        wscales_gate: Weight scales. NVFP4: packed E4M3, ``(experts, d_expert, d_head / 16)``. INT4: bf16,
            ``(experts, d_head / 64, d_expert)``, in plain channel order.
        qweight_up: Packed up weights, like ``qweight_gate``.
        wscales_up: Scales of the up weights, like ``wscales_gate``.
        qweight_down: Packed down weights, ``(experts, d_head, d_expert / 2)`` bytes.
        wscales_down: Scales of the down weights.
        d_expert: Hidden size of an expert. ``d_head`` and ``d_expert`` must be multiples of 128.
        activation: ``"swiglu"`` or ``"swiglu7"``.
        gains: Optional float32 ``(experts, 3)`` factors for the gate, up and down weights, for weights whose
            scales do not fit E4M3.
        fp4: Use NVFP4 (compute capability 12.0 and later) instead of INT4.
        hadamard: Rotate every 64 channels of ``x`` and ``h`` by ``H64 / 8`` before rounding (INT4 only). The
            weights must be packed from ``hadamard_rotate(weight)``.

    Returns:
        float32 tensor with the shape of ``x``.

    Raises:
        ValueError: If the activation is unknown, the rotation is combined with NVFP4, or a size is not a
            multiple of 128.
        NotImplementedError: If the active kernel backend predates this op.
    """

    if activation not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
    if fp4 and hadamard:
        raise ValueError("The Hadamard rotation is only supported for INT4 experts.")
    if x.shape[-1] % 128 != 0 or d_expert % 128 != 0:
        raise ValueError(f"d_head and d_expert must be multiples of 128, got {x.shape[-1]} and {d_expert}")
    op = getattr(get_ops(), "moe_w4a4", None)
    if op is None:
        raise NotImplementedError(
            "The active Nunchaku Lite kernel backend has no moe_w4a4 op. "
            'W4A4 experts need a kernel build that includes it: run "pip install ./nunchaku-lite-kernels".'
        )
    return op(
        x.contiguous(),
        token_ids,
        probs,
        offsets,
        qweight_gate,
        wscales_gate,
        qweight_up,
        wscales_up,
        qweight_down,
        wscales_down,
        gains,
        d_expert,
        activation,
        fp4,
        hadamard,
    )
