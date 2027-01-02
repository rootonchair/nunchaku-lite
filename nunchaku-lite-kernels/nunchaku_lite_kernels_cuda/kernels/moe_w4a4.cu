// Grouped W4A4 GEMMs for mixture-of-experts layers with SwiGLU experts.
//
// moe_w4a4(x, token_ids, probs, offsets, weights..., gains, d_expert, activation, fp4, hadamard) -> y
//   Every head has its own experts and sees its own slice of the channels:
//     h = act(x[t, head] @ gate[e], x[t, head] @ up[e]),   y[t, head] += prob * (h @ down[e])
//     swiglu(g, u)  = g * sigmoid(g) * u
//     swiglu7(g, u) = min(g, 7) * sigmoid(1.702 * min(g, 7)) * (clamp(u, -7, 7) + 1)
//   for all routed (token t, expert e) pairs. Activations are rounded to 4 bits before both GEMMs.
//
// A layer runs in three steps:
//   1. quantize_rows rounds every (token, head) row of the input once, however many experts read it;
//   2. expert_gemm<GATE_UP> writes the rounded hidden activations of a batch of tiles to scratch memory;
//   3. expert_gemm<DOWN> projects them down and scatter-adds the result, weighted by the routing probability.
// A tile is up to 128 pairs of one expert. A block computes 64 or 128 output channels of a tile: each of its 8 warps
// holds 16 pairs, and all of them share one copy of the weights, because fetching weights is what limits the speed.
//
// Modes: NVFP4 (groups of 16, sm_120 and later), INT4 (groups of 64), INT4 with a 64-point Hadamard rotation of the
// activations. Weights use the nunchaku W4A4 packing (rows in blocks of 128), one expert after another.

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/arange.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/minimum.h>
#include <ATen/ops/ones.h>
#include <ATen/ops/repeat_interleave.h>
#include <ATen/ops/zeros_like.h>
#include <c10/cuda/CUDAException.h>
#include <torch/types.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

namespace nunchaku_lite::ops {
namespace {

enum Mode { NVFP4 = 0, INT4 = 1, INT4_HADAMARD = 2 };
enum Step { GATE_UP = 0, DOWN = 1 };
enum Activation { SWIGLU = 0, SWIGLU7 = 1 };

constexpr int WARPS             = 8;
constexpr int TILE_ROWS         = WARPS * 16;
constexpr int64_t SCRATCH_BYTES = int64_t(256) << 20; // hidden activations of the tiles that run together

// Measured fastest shapes. packs: output channels of a block / 16. buffers: with 2, the next weights are converted and
// stored while the current ones are in use.
template<Mode MODE, Step STEP> struct Shape {
    static constexpr int PACKS   = STEP == GATE_UP ? 4 : 8;
    static constexpr int BUFFERS = MODE == NVFP4 ? 1 : 2;
};

struct Args {
    const __nv_bfloat16 *x;     // [tokens, heads, d_head]
    float *y;                   // [tokens, heads, d_head], accumulated into
    const int32_t *token_ids;   // [pairs] token of every (token, expert) pair, sorted by expert
    const float *probs;         // [pairs]
    const int32_t *tile_expert; // [tiles]
    const int32_t *tile_start;  // [tiles] first pair
    const int32_t *tile_end;    // [tiles] end of the pairs
    const uint4 *w_gate, *w_up, *w_down;
    const void *s_gate, *s_up, *s_down; // NVFP4: packed E4M3 scales; INT4: bf16 [expert, K / 64, N]
    const float *gains;                 // [experts, 3] extra scale of gate, up and down
    uint32_t *xq, *xs;                  // [tokens * heads, d_head / 8] codes, [tokens * heads, d_head / 64] scales
    float *xf;                          // NVFP4: [tokens * heads] factor of every rounded row
    uint32_t *hq, *hs;                  // [tiles of a launch * TILE_ROWS, d_expert / 8] and / 64
    float hidden_gain;                  // the hidden activations are rounded after multiplying with this
    int heads, experts_per_head, d_head, d_expert, first_tile;
};

#define DEV __device__ __forceinline__ static

DEV float rcp(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

DEV float exp2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

template<Activation ACT> DEV float activate(float gate, float up) {
    float slope = 1.442695041f; // log2(e)
    if constexpr (ACT == SWIGLU7) {
        slope *= 1.702f;
        gate = fminf(gate, 7.0f);
        up   = fmaxf(fminf(up, 7.0f), -7.0f) + 1.0f;
    }
    return gate * rcp(1.0f + exp2_approx(-slope * gate)) * up;
}

DEV uint32_t pack_fp4(float lo, float hi) {
    uint32_t r = 0;
#if __CUDA_ARCH__ >= 1200
    asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }"
                 : "=r"(r)
                 : "f"(hi), "f"(lo));
#endif
    return r;
}

DEV uint32_t pack_int4(float lo, float hi) {
    int a, b;
    uint32_t r;
    asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(a) : "f"(lo));
    asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(b) : "f"(hi));
    asm volatile("cvt.pack.sat.s4.s32.b32 %0, %1, %2, 0;" : "=r"(r) : "r"(b), "r"(a));
    return r;
}

DEV uint32_t pack_fp8x4(float a, float b, float c, float d) {
    uint16_t lo = 0, hi = 0;
#if __CUDA_ARCH__ >= 900
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
#endif
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

// 16 x 64 values of one lane: row 0 is lane / 4, row 1 is lane / 4 + 8; v[row][i] holds channels
// i * 8 + lane % 4 * 2 + {0, 1}.
struct Frag {
    float2 v[2][8];
};

// Integer MMAs are slow on sm_120, FP8 MMAs are not, and E4M3 represents every INT4 value exactly. Older GPUs run
// integer MMAs at full speed.
#ifndef INT4_VIA_FP8
#define INT4_VIA_FP8 (__CUDA_ARCH__ >= 1200)
#endif

DEV uint32_t prmt(uint32_t lo, uint32_t hi, uint32_t selector) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(selector));
    return r;
}

// The four INT4 values in the low 16 bits of x as four E4M3 bytes.
DEV uint32_t int4_to_fp8(uint32_t x) {
    const uint32_t index    = x & 0x7777;
    const uint32_t positive = prmt(0x44403800, 0x4E4C4A48, index); // 0 .. 7
    const uint32_t negative = prmt(0xCACCCED0, 0xB8C0C4C8, index); // -8 .. -1
    const uint32_t mask     = prmt(0x0000FF00, 0, (x >> 3) & 0x1111);
    return (positive & ~mask) | (negative & mask);
}

DEV void hadamard64(Frag &f, int lane) {
#pragma unroll
    for (int r = 0; r < 2; r++) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float2 a  = f.v[r][i];
            f.v[r][i] = make_float2((a.x + a.y) * 0.125f, (a.x - a.y) * 0.125f);
        }
#pragma unroll
        for (int bit = 1; bit <= 2; bit *= 2) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                float2 a = f.v[r][i];
                float ox = __shfl_xor_sync(~0u, a.x, bit), oy = __shfl_xor_sync(~0u, a.y, bit);
                f.v[r][i] = (lane & bit) ? make_float2(ox - a.x, oy - a.y) : make_float2(a.x + ox, a.y + oy);
            }
        }
#pragma unroll
        for (int step = 1; step < 8; step *= 2) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                if (i & step)
                    continue;
                float2 a = f.v[r][i], b = f.v[r][i + step];
                f.v[r][i]        = make_float2(a.x + b.x, a.y + b.y);
                f.v[r][i + step] = make_float2(a.x - b.x, a.y - b.y);
            }
        }
    }
}

// The value of a positive E4M3 byte.
DEV float e4m3_value(uint32_t byte) {
    return byte < 8 ? float(byte) * (1.0f / 512.0f) : __uint_as_float((byte << 20) + 0x3C000000u);
}

// 2^n, exactly.
DEV float power_of_two(int n) { return __uint_as_float(uint32_t(n + 127) << 23); }

// Rounds 16 x 64 values to 4 bits. A row of 64 channels becomes 8 consecutive words of codes (lane quad, word = lane %
// 4 and
// + 4) and one scale word: four E4M3 scales (NVFP4) or one float (INT4).
template<Mode MODE> DEV void quantize(Frag f, int lane, uint32_t *const (&q)[2], uint32_t *const (&s)[2]) {
    if constexpr (MODE == INT4_HADAMARD)
        hadamard64(f, lane);
    constexpr bool FP4     = MODE == NVFP4;
    constexpr int GROUPS   = FP4 ? 4 : 1;
    constexpr int PER      = 8 / GROUPS;
    constexpr float INV_QM = FP4 ? 1.0f / 6.0f : 1.0f / 7.0f;
#pragma unroll
    for (int r = 0; r < 2; r++) {
        float scale[4];
        uint32_t stored = 0;   // NVFP4: the scales as E4M3
        uint32_t mine[2] = {}; // byte i % 4 of word i / 4: this lane's two channels of word i
#pragma unroll
        for (int g = 0; g < GROUPS; g++) {
            float m = 0.0f;
#pragma unroll
            for (int i = 0; i < PER; i++)
                m = fmaxf(m, fmaxf(fabsf(f.v[r][g * PER + i].x), fabsf(f.v[r][g * PER + i].y)));
            m        = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
            m        = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
            scale[g] = fmaxf(m * INV_QM, 1e-12f);
        }
        if constexpr (FP4)
            stored = pack_fp8x4(scale[0], scale[1], scale[2], scale[3]);
#pragma unroll
        for (int g = 0; g < GROUPS; g++) {
            // E4M3 keeps 3 bits of the mantissa: divide by what the MMA will multiply with, not by the exact scale
            const float used = FP4 ? e4m3_value((stored >> (8 * g)) & 0x7F) : scale[g];
            const float inv  = used > 0.0f ? rcp(used) : 0.0f;
#pragma unroll
            for (int i = 0; i < PER; i++) {
                const float2 a = f.v[r][g * PER + i];
                const int w    = g * PER + i;
                mine[w / 4] |= (FP4 ? pack_fp4(a.x * inv, a.y * inv) : pack_int4(a.x * inv, a.y * inv)) << (w % 4 * 8);
            }
        }
        // 4 x 4 byte transpose between the lanes of a quad: lane i collects words i and i + 4
        uint32_t words[2] = {};
#pragma unroll
        for (int other = 0; other < 4; other++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const uint32_t theirs = other ? __shfl_xor_sync(~0u, mine[h], other) : mine[h];
                words[h] |= ((theirs >> (lane % 4 * 8)) & 0xFF) << ((lane ^ other) % 4 * 8);
            }
        if (q[r] != nullptr) {
            q[r][lane % 4]     = words[0];
            q[r][lane % 4 + 4] = words[1];
            if (lane % 4 == 0)
                *s[r] = FP4 ? stored : __float_as_uint(scale[0]);
        }
    }
}

template<Mode MODE> __global__ void quantize_rows(Args args, int64_t rows) { // one warp per 16 rows, block = 4 warps
    const int lane = threadIdx.x % 32, K = args.d_head;
    const int64_t first = (int64_t(blockIdx.x) * 4 + threadIdx.x / 32) * 16 + lane / 4;
    // E4M3 scales reach from 0.002 to 448, so small rows would lose their precision. NVFP4 rows are first multiplied
    // with a power of two that brings the largest value between 1024 and 2048: then the largest scale is below 342.
    float gain[2] = {1.0f, 1.0f};
    if constexpr (MODE == NVFP4) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int64_t row = first + r * 8;
            const bool on     = row < rows;
            float m           = 0.0f;
            for (int i = lane % 4; on && i < K / 8; i += 4) { // 8 channels at a time
                const uint4 v = reinterpret_cast<const uint4 *>(args.x + row * K)[i];
                const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int j = 0; j < 4; j++)
                    m = fmaxf(m, fmaxf(__uint_as_float((words[j] << 16) & 0x7FFF0000u),
                                       __uint_as_float(words[j] & 0x7FFF0000u)));
            }
            m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
            m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
            const int exponent = int(__float_as_uint(m) >> 23) - 127; // -127: zero, 128: infinite
            const int up       = exponent == -127 || exponent == 128 ? 0 : (exponent < -110 ? 120 : 10 - exponent);
            gain[r]            = power_of_two(up);
            if (on && lane % 4 == 0)
                args.xf[row] = power_of_two(-up);
        }
    }
    for (int k = 0; k < K / 64; k++) {
        Frag f;
        uint32_t *q[2], *s[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int64_t row = first + r * 8;
            const bool on     = row < rows;
            q[r]              = on ? args.xq + row * (K / 8) + k * 8 : nullptr;
            s[r]              = args.xs + row * (K / 64) + k;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                f.v[r][i] = make_float2(0.0f, 0.0f);
                if (on) {
                    const __nv_bfloat162 v =
                        *reinterpret_cast<const __nv_bfloat162 *>(args.x + row * K + k * 64 + i * 8 + lane % 4 * 2);
                    f.v[r][i] = make_float2(__bfloat162float(v.x) * gain[r], __bfloat162float(v.y) * gain[r]);
                }
            }
        }
        quantize<MODE>(f, lane, q, s);
    }
}

// 16 x 64 activation operand of an MMA.
struct Act {
    uint32_t q[4];      // row 0, row 1, row 0 + 32 channels, row 1 + 32 channels
    uint32_t fp8[2][4]; // INT4 through FP8: the operands of two m16n8k32 MMAs
    uint32_t scale;     // NVFP4
    float rows[2];      // INT4
};

// PACKS * 16 output channels x 64 input channels of packed weights, shared by the warps of a block.
template<int PACKS> struct Weights {
#if INT4_VIA_FP8
    uint4 w[2][PACKS * 32]; // INT4: E4M3 bytes, [0] and [1] for the two m16n8k32 MMAs; NVFP4 uses [0] only
#else
    uint4 w[1][PACKS * 32];
#endif
    uint32_t s[128];
};

template<Mode MODE, int PACKS>
DEV void mma(const Act &a,
             const Weights<PACKS> &m,
             int p,
             int pack,
             int lane,
             float *c) { // c[0..3]: channels 0-7, c[4..7]: 8-15
    const uint4 w = m.w[0][p * 32 + lane];
    if constexpr (MODE == NVFP4) {
#if __CUDA_ARCH__ >= 1200
        const uint32_t ws = m.s[lane * 4 + pack / 2];
#define NVFP4_CALL(C, X, Y, ID)                                                                                        \
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 " \
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {0, 0}, {%11}, {0, %12};"     \
                 : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3])                                                      \
                 : "r"(a.q[0]), "r"(a.q[1]), "r"(a.q[2]), "r"(a.q[3]), "r"(X), "r"(Y), "r"(a.scale), "r"(ws), "n"(ID))
        float *hi = c + 4;
        if (pack % 2 == 0) {
            NVFP4_CALL(c, w.x, w.y, 0);
            NVFP4_CALL(hi, w.z, w.w, 1);
        } else {
            NVFP4_CALL(c, w.x, w.y, 2);
            NVFP4_CALL(hi, w.z, w.w, 3);
        }
#else
        __trap();
#endif
    } else {
        const __nv_bfloat162 *scales = reinterpret_cast<const __nv_bfloat162 *>(m.s) + pack * 8 + lane % 4;
#if INT4_VIA_FP8
        const uint4 w2 = m.w[1][p * 32 + lane];
#endif
#pragma unroll
        for (int h = 0; h < 2; h++) {
#if INT4_VIA_FP8
            float d[4] = {};
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint4 v = i ? w2 : w;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                             "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(a.fp8[i][0]), "r"(a.fp8[i][1]), "r"(a.fp8[i][2]), "r"(a.fp8[i][3]),
                               "r"(h ? v.z : v.x), "r"(h ? v.w : v.y));
            }
#else
            int d[4] = {};
#if __CUDA_ARCH__ >= 800 // checked before the launch
            asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
                         "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
                         : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                         : "r"(a.q[0]), "r"(a.q[1]), "r"(a.q[2]), "r"(a.q[3]), "r"(h ? w.z : w.x), "r"(h ? w.w : w.y),
                           "r"(0));
#endif
#endif
            const __nv_bfloat162 s = scales[h * 4];
            const float s0 = __bfloat162float(s.x), s1 = __bfloat162float(s.y);
            c[h * 4 + 0] += float(d[0]) * (a.rows[0] * s0);
            c[h * 4 + 1] += float(d[1]) * (a.rows[0] * s1);
            c[h * 4 + 2] += float(d[2]) * (a.rows[1] * s0);
            c[h * 4 + 3] += float(d[3]) * (a.rows[1] * s1);
        }
    }
}

// The [N, K] matrices of one expert and one block of 128 output channels.
struct Matrix {
    const uint4 *w;
    const uint32_t *s;
    int stride; // words of scales between two groups of 64 input channels
};

template<Mode MODE> DEV Matrix matrix(const uint4 *w, const void *s, int64_t expert, int N, int K, int block) {
    const int64_t at = (expert * (N / 128) + block) * (K / 64);
    if constexpr (MODE == NVFP4)
        return {w + at * 256, static_cast<const uint32_t *>(s) + at * 128, 128};
    else
        return {w + at * 256, static_cast<const uint32_t *>(s) + (expert * (K / 64) * N + block * 128) / 2, N / 2};
}

struct Fetch { // one thread's part of a Weights, on its way from global to shared memory
    uint4 w;
    uint32_t s;
};

template<Mode MODE, int PACKS> DEV Fetch fetch(const Matrix &m, int k, int first_pack, int thread) {
    static_assert(WARPS >= PACKS && WARPS >= 4, "every thread fetches at most one piece");
    Fetch f;
    if (thread < PACKS * 32)
        f.w = m.w[k * 256 + first_pack * 32 + thread];
    if (thread < (MODE == NVFP4 ? 128 : 64))
        f.s = m.s[int64_t(k) * m.stride + thread];
    return f;
}

template<Mode MODE, int PACKS> DEV void put(Weights<PACKS> &m, const Fetch &f, int thread) {
    if (thread < PACKS * 32) {
#if INT4_VIA_FP8
        if constexpr (MODE != NVFP4) {
            const uint4 w  = f.w;
            m.w[0][thread] = make_uint4(int4_to_fp8(w.x), int4_to_fp8(w.y), int4_to_fp8(w.z), int4_to_fp8(w.w));
            m.w[1][thread] = make_uint4(int4_to_fp8(w.x >> 16), int4_to_fp8(w.y >> 16), int4_to_fp8(w.z >> 16),
                                        int4_to_fp8(w.w >> 16));
        } else
#endif
            m.w[0][thread] = f.w;
    }
    if (thread < (MODE == NVFP4 ? 128 : 64))
        m.s[thread] = f.s;
}

template<Mode MODE, Step STEP, Activation ACT> __global__ void expert_gemm(Args args) {
    constexpr int PACKS = Shape<MODE, STEP>::PACKS, BUFFERS = Shape<MODE, STEP>::BUFFERS;
    constexpr int MATS = STEP == GATE_UP ? 2 : 1;
    const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
    const int K = STEP == GATE_UP ? args.d_head : args.d_expert, N = STEP == GATE_UP ? args.d_expert : args.d_head;

    // The channel blocks of a tile run next to each other, and so do the tiles of an expert: activations and weights
    // are read from the L2 cache after their first use.
    const int per_tile   = N / (PACKS * 16);
    const int local_tile = blockIdx.x / per_tile, tile = args.first_tile + local_tile, part = blockIdx.x % per_tile;
    const int block = part / (8 / PACKS), first_pack = part % (8 / PACKS) * PACKS;
    const int64_t expert = args.tile_expert[tile];
    const int head       = int(expert) / args.experts_per_head;
    const int start = args.tile_start[tile] + warp * 16, end = args.tile_end[tile];

    bool on[2];
    int64_t x_row[2];
    const uint32_t *q[2], *qs[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const int row = lane / 4 + r * 8, pair = start + row;
        on[r]            = pair < end;
        x_row[r]         = on[r] ? int64_t(args.token_ids[pair]) * args.heads + head : 0;
        const int64_t in = STEP == GATE_UP ? x_row[r] : int64_t(local_tile) * TILE_ROWS + warp * 16 + row;
        q[r]             = (STEP == GATE_UP ? args.xq : args.hq) + in * (K / 8) + lane % 4;
        qs[r]            = (STEP == GATE_UP ? args.xs : args.hs) + in * (K / 64);
    }
    const Matrix mats[2] = {matrix<MODE>(STEP == GATE_UP ? args.w_gate : args.w_down,
                                         STEP == GATE_UP ? args.s_gate : args.s_down, expert, N, K, block),
                            matrix<MODE>(args.w_up, args.s_up, expert, N, K, block)};

    __shared__ Weights<PACKS> shared[BUFFERS][MATS];
    float c[MATS][PACKS][8] = {};
    Fetch next[MATS];
    Act act;
    const auto load = [&](int k) { // starts fetching group k of the weights and activations
#pragma unroll
        for (int m = 0; m < MATS; m++)
            next[m] = fetch<MODE, PACKS>(mats[m], k, first_pack, thread);
#pragma unroll
        for (int r = 0; r < 2; r++) {
            act.q[r]     = on[r] ? q[r][k * 8] : 0;
            act.q[r + 2] = on[r] ? q[r][k * 8 + 4] : 0;
            if constexpr (MODE != NVFP4)
                act.rows[r] = on[r] ? __uint_as_float(qs[r][k]) : 0.0f;
        }
        if constexpr (MODE == NVFP4)
            act.scale =
                on[lane % 2] ? qs[lane % 2][k] : 0; // the MMA reads row 0 from lane 0 and row 1 from lane 1 of a quad
    };
    load(0);
    for (int k = 0; k < K / 64; k++) {
        Weights<PACKS>(&weights)[MATS] = shared[k % BUFFERS];
        if (BUFFERS == 1 && k > 0)
            __syncthreads(); // every warp is done with the previous group
#pragma unroll
        for (int m = 0; m < MATS; m++)
            put<MODE>(weights[m], next[m], thread);
        Act a = act;
        if (k + 1 < K / 64)
            load(k + 1);
        __syncthreads();
        if (start >= end)
            continue; // an idle warp still takes part in the barriers
#if INT4_VIA_FP8
        if constexpr (MODE != NVFP4)
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 4; j++)
                    a.fp8[i][j] = int4_to_fp8(a.q[j] >> (16 * i));
#endif
#pragma unroll
        for (int m = 0; m < MATS; m++)
#pragma unroll
            for (int p = 0; p < PACKS; p++)
                mma<MODE>(a, weights[m], p, first_pack + p, lane, c[m][p]);
    }
    if (start >= end)
        return;

    const int channel = block * 128 + first_pack * 16;
    if constexpr (STEP == GATE_UP) {
        float gain_gate[2], gain_up[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const float row = MODE == NVFP4 && on[r] ? args.xf[x_row[r]] : 1.0f;
            gain_gate[r]    = args.gains[expert * 3] * row;
            gain_up[r]      = args.gains[expert * 3 + 1] * row;
        }
#pragma unroll
        for (int g = 0; g < PACKS / 4; g++) { // 64 hidden channels
            Frag hidden;
#pragma unroll
            for (int p = 0; p < 4; p++)
#pragma unroll
                for (int j = 0; j < 4; j++) { // channels 0-7 row 0, row 1, channels 8-15 row 0, row 1
                    const float *gate = c[0][g * 4 + p] + j * 2, *up = c[1][g * 4 + p] + j * 2;
                    const float gg = gain_gate[j % 2], gu = gain_up[j % 2];
                    hidden.v[j % 2][p * 2 + j / 2] =
                        make_float2(activate<ACT>(gate[0] * gg, up[0] * gu) * args.hidden_gain,
                                    activate<ACT>(gate[1] * gg, up[1] * gu) * args.hidden_gain);
                }
            uint32_t *hq[2], *hs[2];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int64_t row = int64_t(local_tile) * TILE_ROWS + warp * 16 + lane / 4 + r * 8;
                hq[r]             = on[r] ? args.hq + row * (N / 8) + (channel + g * 64) / 8 : nullptr;
                hs[r]             = args.hs + row * (N / 64) + channel / 64 + g;
            }
            quantize<MODE>(hidden, lane, hq, hs);
        }
    } else {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            if (!on[r])
                continue;
            const float s = args.probs[start + lane / 4 + r * 8] * args.gains[expert * 3 + 2] / args.hidden_gain;
            float *dst    = args.y + x_row[r] * N + channel + lane % 4 * 2;
#pragma unroll
            for (int p = 0; p < PACKS; p++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const float *v = c[0][p] + h * 4 + r * 2;
                    float *to      = dst + p * 16 + h * 8;
#if __CUDA_ARCH__ >= 900
                    asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" ::"l"(to), "f"(v[0] * s),
                                 "f"(v[1] * s)
                                 : "memory");
#else
                    atomicAdd(to, v[0] * s);
                    atomicAdd(to + 1, v[1] * s);
#endif
                }
        }
    }
}

template<Mode MODE, Activation ACT>
void launch(Args args, int64_t rows, int tiles, int tiles_per_launch, cudaStream_t stream) {
    const auto blocks = [](int count, int channels, int packs) {
        return dim3(unsigned(count) * (channels / (packs * 16)));
    };
    // swiglu7 stays below 56, so 32 times its values still fit the E4M3 scales, and small ones keep their precision.
    // swiglu has no limit.
    args.hidden_gain = MODE == NVFP4 && ACT == SWIGLU7 ? 32.0f : 1.0f;
    quantize_rows<MODE><<<dim3((rows + 63) / 64), dim3(128), 0, stream>>>(args, rows);
    for (int first = 0; first < tiles; first += tiles_per_launch) {
        const int count = std::min(tiles - first, tiles_per_launch);
        args.first_tile = first;
        expert_gemm<MODE, GATE_UP, ACT>
            <<<blocks(count, args.d_expert, Shape<MODE, GATE_UP>::PACKS), dim3(WARPS * 32), 0, stream>>>(args);
        expert_gemm<MODE, DOWN, SWIGLU>
            <<<blocks(count, args.d_head, Shape<MODE, DOWN>::PACKS), dim3(WARPS * 32), 0, stream>>>(args);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void check_tensor(const torch::Tensor &t, const torch::Tensor &x, int64_t bytes, const char *name) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device(), name, " must be on the same CUDA device as x");
    TORCH_CHECK(t.is_contiguous() && reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0, name,
                " must be contiguous and 16-byte aligned");
    TORCH_CHECK(int64_t(t.nbytes()) == bytes, name, " must hold ", bytes, " bytes, got ", t.nbytes());
}

} // namespace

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
                       bool hadamard) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 3,
                "x must be a bf16 CUDA tensor [tokens, heads, d_head]");
    TORCH_CHECK(activation == "swiglu" || activation == "swiglu7", "activation must be swiglu or swiglu7, got ",
                activation);
    TORCH_CHECK(!(fp4 && hadamard), "the Hadamard rotation is only supported for INT4");
    const auto *device = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(!fp4 || device->major >= 12, "NVFP4 needs compute capability 12.0 or later");
    TORCH_CHECK(device->major >= 8, "W4A4 experts need compute capability 8.0 or later");
    const int64_t heads = x.size(1), d_head = x.size(2), rows = x.size(0) * heads, pairs = token_ids.numel();
    TORCH_CHECK(d_head > 0 && d_head % 128 == 0 && d_expert > 0 && d_expert % 128 == 0,
                "d_head and d_expert must be multiples of 128");
    TORCH_CHECK(offsets.dim() == 1 && offsets.scalar_type() == torch::kInt64, "offsets must be int64 [experts + 1]");
    const int64_t experts = offsets.numel() - 1;
    TORCH_CHECK(heads > 0 && experts > 0 && experts % heads == 0,
                "the number of experts must be a multiple of the number of heads");
    TORCH_CHECK(pairs < (int64_t(1) << 31), "too many (token, expert) pairs");
    TORCH_CHECK(token_ids.scalar_type() == torch::kInt32 && probs.scalar_type() == torch::kFloat32,
                "token_ids must be int32 and probs float32");
    check_tensor(x, x, rows * d_head * 2, "x");
    check_tensor(token_ids, x, pairs * 4, "token_ids");
    check_tensor(probs, x, pairs * 4, "probs");
    const int64_t weight_bytes = experts * d_head * d_expert / 2,
                  scale_bytes  = experts * d_head * d_expert / (fp4 ? 16 : 32);
    check_tensor(qweight_gate, x, weight_bytes, "qweight_gate");
    check_tensor(qweight_up, x, weight_bytes, "qweight_up");
    check_tensor(qweight_down, x, weight_bytes, "qweight_down");
    check_tensor(wscales_gate, x, scale_bytes, "wscales_gate");
    check_tensor(wscales_up, x, scale_bytes, "wscales_up");
    check_tensor(wscales_down, x, scale_bytes, "wscales_down");
    if (gains.has_value()) {
        TORCH_CHECK(gains->scalar_type() == torch::kFloat32, "gains must be float32");
        check_tensor(*gains, x, experts * 3 * 4, "gains");
    } else {
        gains = at::ones({experts, 3}, x.options().dtype(torch::kFloat32));
    }
    auto y = at::zeros_like(x, x.options().dtype(torch::kFloat32));
    if (pairs == 0 || rows == 0)
        return y;

    offsets             = offsets.to(x.device());
    const auto on_cpu   = offsets.cpu().contiguous();
    const int64_t *ends = on_cpu.data_ptr<int64_t>();
    TORCH_CHECK(ends[0] == 0 && ends[experts] == pairs, "offsets must start at 0 and end at the number of pairs");
    int64_t tiles = 0;
    for (int64_t e = 0; e < experts; e++) {
        TORCH_CHECK(ends[e] <= ends[e + 1], "offsets must not decrease");
        tiles += (ends[e + 1] - ends[e] + TILE_ROWS - 1) / TILE_ROWS;
    }

    // Split the pairs of every expert into tiles. This runs on the GPU: a table copied from the CPU would wait behind
    // every upload that another stream has queued (streamed weights, for example).
    const auto begins      = offsets.slice(0, 0, experts);
    const auto ends_gpu    = offsets.slice(0, 1);
    const auto per_expert  = (ends_gpu - begins + (TILE_ROWS - 1)).floor_divide(TILE_ROWS);
    const auto first_tiles = per_expert.cumsum(0) - per_expert;
    // The expert of every tile: expert e, per_expert[e] times. The std::optional makes `tiles` the size of the result;
    // a plain integer would be a repeat count.
    const auto tile_expert = at::repeat_interleave(per_expert, std::optional<int64_t>(tiles));
    const auto number      = at::arange(tiles, offsets.options()) - first_tiles.index_select(0, tile_expert);
    const auto tile_start  = begins.index_select(0, tile_expert) + number * TILE_ROWS;
    const auto tile_end    = at::minimum(tile_start + TILE_ROWS, ends_gpu.index_select(0, tile_expert));
    const auto table_gpu   = at::cat({tile_expert, tile_start, tile_end}).to(torch::kInt32);

    const int64_t tile_bytes   = TILE_ROWS * (d_expert / 2 + d_expert / 16);
    const int tiles_per_launch = int(std::min(tiles, std::max<int64_t>(1, SCRATCH_BYTES / tile_bytes)));
    const auto scratch         = [&](int64_t n, int64_t channels) {
        return at::empty({n, channels}, x.options().dtype(torch::kInt32));
    };
    const auto xq = scratch(rows, d_head / 8), xs = scratch(rows, d_head / 64);
    const auto xf = at::empty({fp4 ? rows : 1}, x.options().dtype(torch::kFloat32));
    const auto hq = scratch(int64_t(tiles_per_launch) * TILE_ROWS, d_expert / 8),
               hs = scratch(int64_t(tiles_per_launch) * TILE_ROWS, d_expert / 64);

    Args args;
    args.x           = static_cast<const __nv_bfloat16 *>(x.data_ptr());
    args.y           = y.data_ptr<float>();
    args.token_ids   = token_ids.data_ptr<int32_t>();
    args.probs       = probs.data_ptr<float>();
    args.tile_expert = table_gpu.data_ptr<int32_t>();
    args.tile_start  = args.tile_expert + tiles;
    args.tile_end    = args.tile_start + tiles;
    args.w_gate      = static_cast<const uint4 *>(qweight_gate.data_ptr());
    args.w_up        = static_cast<const uint4 *>(qweight_up.data_ptr());
    args.w_down      = static_cast<const uint4 *>(qweight_down.data_ptr());
    args.s_gate      = wscales_gate.data_ptr();
    args.s_up        = wscales_up.data_ptr();
    args.s_down      = wscales_down.data_ptr();
    args.gains       = gains->data_ptr<float>();
    args.xq          = static_cast<uint32_t *>(xq.data_ptr());
    args.xs          = static_cast<uint32_t *>(xs.data_ptr());
    args.xf          = xf.data_ptr<float>();
    args.hq          = static_cast<uint32_t *>(hq.data_ptr());
    args.hs          = static_cast<uint32_t *>(hs.data_ptr());
    args.heads = int(heads), args.experts_per_head = int(experts / heads), args.d_head = int(d_head),
    args.d_expert     = int(d_expert);
    args.first_tile   = 0;
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto pick   = [&](auto swiglu, auto swiglu7) { return activation == "swiglu7" ? swiglu7 : swiglu; };
    const auto run    = fp4        ? pick(launch<NVFP4, SWIGLU>, launch<NVFP4, SWIGLU7>)
                        : hadamard ? pick(launch<INT4_HADAMARD, SWIGLU>, launch<INT4_HADAMARD, SWIGLU7>)
                                   : pick(launch<INT4, SWIGLU>, launch<INT4, SWIGLU7>);
    run(args, rows, int(tiles), tiles_per_launch, stream);
    return y;
}

} // namespace nunchaku_lite::ops
