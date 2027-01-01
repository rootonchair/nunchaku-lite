"""Time the W4A4 mixture-of-experts op with random weights and random routing."""

import argparse
import statistics

import torch

from nunchaku_lite.ops import moe_w4a4_cuda


def make_routes(tokens: int, heads: int, experts_per_head: int, top_k: int):
    chosen = torch.rand(heads, tokens, experts_per_head, device="cuda").topk(top_k).indices
    experts = (chosen + torch.arange(heads, device="cuda").view(-1, 1, 1) * experts_per_head).flatten()
    token_ids = torch.arange(tokens, device="cuda").view(1, -1, 1).expand(heads, -1, top_k).flatten()
    order = experts.argsort(stable=True)
    offsets = torch.zeros(heads * experts_per_head + 1, dtype=torch.int64, device="cuda")
    offsets[1:] = experts.bincount(minlength=heads * experts_per_head).cumsum(0)
    return token_ids[order].int(), torch.full((len(order),), 1 / top_k, device="cuda"), offsets


def make_weight(experts: int, n: int, k: int, fp4: bool):
    qweight = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, device="cuda")
    if fp4:
        return qweight, torch.full((experts, n, k // 16), 0.01, device="cuda").to(torch.float8_e4m3fn)
    return qweight, torch.full((experts, k // 64, n), 0.01, device="cuda", dtype=torch.bfloat16)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=16384)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--experts-per-head", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--d-head", type=int, default=512)
    parser.add_argument("--d-expert", type=int, default=2048)
    parser.add_argument("--activation", default="swiglu7", choices=("swiglu", "swiglu7"))
    parser.add_argument("--modes", default="nvfp4,int4,int4_hadamard")
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()

    experts = args.heads * args.experts_per_head
    x = torch.randn(args.tokens, args.heads, args.d_head, device="cuda").to(torch.bfloat16)
    routes = make_routes(args.tokens, args.heads, args.experts_per_head, args.top_k)
    flop = 6 * len(routes[0]) * args.d_head * args.d_expert
    for mode in args.modes.split(","):
        fp4 = mode == "nvfp4"
        if fp4 and torch.cuda.get_device_capability()[0] < 12:
            print(f"{mode:14s} skipped: needs compute capability 12.0")
            continue
        shapes = [(args.d_expert, args.d_head)] * 2 + [(args.d_head, args.d_expert)]
        weights = [t for n, k in shapes for t in make_weight(experts, n, k, fp4)]
        options = {"d_expert": args.d_expert, "activation": args.activation}
        options |= {"fp4": fp4, "hadamard": mode == "int4_hadamard"}
        timings = []
        for step in range(args.repeat + 2):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            moe_w4a4_cuda(x, *routes, *weights, **options)
            end.record()
            torch.cuda.synchronize()
            if step >= 2:
                timings.append(start.elapsed_time(end))
        median = statistics.median(timings)
        print(f"{mode:14s} {median:8.2f} ms  {flop / median / 1e9:6.0f} TFLOP/s")


if __name__ == "__main__":
    main()
