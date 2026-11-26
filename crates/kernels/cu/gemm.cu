// Skinny GEMM for decode: y[8][N] = x[8][K] * W^T, W in bf16, on tensor cores.
//
// A decode step multiplies every weight matrix by at most eight activation rows (the last
// sampled token and its drafted successors), so the work is bound by how fast the weights
// stream out of HBM. The kernel is built around that:
//
//  * W is stored pre-shuffled ("packed") so that a warp reads one contiguous run per 16
//    output rows and 32 input columns (bf16, 1 KiB) or 128 input columns (fp8, 2 KiB), each
//    lane owning exactly the bytes of its mma A fragments. A warp's loads are served one
//    after the other, so a run is laid out to arrive with a single cache miss: the first
//    load touches all of its cache lines and the rest hit L1. See pack_bf16 and pack_fp8.
//  * The eight activation rows live in shared memory as bf16, already laid out as mma B
//    fragments ("fragment layout", see frag_index), so the batch costs no extra weight
//    traffic: one m16n8k16 mma produces 16 outputs for all eight rows.
//  * Wide matrices with few rows are split along K across the warps of a block and reduced
//    in a fixed order, so results are bit-reproducible run to run.
//  * Everything a block does before streaming is a handful of independent wide loads per
//    thread: GPU threads do not reorder around a pending load, so a serial per-element
//    prologue would cost more than the GEMM itself on the smaller matrices.
//
// The element-wise neighbours of each GEMM are fused into it: the residual add, the SiLU
// gating of the MLP, and RMSNorm. The norm is split in two, using that its per-row scale
// commutes with the product: W (r x.w) = r W (x.w). The GEMM that *produces* a residual
// emits x.w in fragment layout together with per-tile sums of squares; the GEMM that
// *consumes* it only reduces those sums to r and scales its outputs.
#include "common.cuh"

// Input columns kept in shared memory at once, in 32-column chunks (8704 columns, 136 KiB).
#define WIN_CH 272

__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3,
                                         u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    float d0, d1, d2, d3;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
    c0 = d0; c1 = d1; c2 = d2; c3 = d3;
}

// Row of the matrix behind slot `i` (0..15) of tile `tile`. Normally 16 * tile + i. With
// `half` > 0 the matrix is two stacked halves of `half` rows (gate_proj on up_proj) and a
// tile holds eight rows of the first half followed by the same eight rows of the second, so
// that one lane ends up with a gate output and its up output. Returns false past the end.
__device__ __forceinline__ bool packed_row(size_t tile, int i, int N, int half, size_t& row) {
    if (half > 0) {
        const size_t r = tile * 8 + (i & 7);
        row = r + (i >= 8 ? (size_t)half : 0);
        return r < (size_t)half;
    }
    row = tile * 16 + i;
    return row < (size_t)N;
}

// Packs row-major bf16 W[N][K] into the layout the GEMM streams.
//
// Output is a sequence of tiles (16 rows), each a sequence of chunks (32 columns), each
// chunk 1024 bytes: lane L = 4*g + t owns the 32 bytes at offset 32*L, holding
//   W[row g][32c+8t .. 32c+8t+8)   then   W[row g+8][32c+8t .. 32c+8t+8).
// Rows past N are zero.
extern "C" __global__ void pack_bf16(const u16* __restrict__ raw, u16* __restrict__ out, int N, int K, int half) {
    const size_t nch = (size_t)(K >> 5);
    const size_t ntiles = half > 0 ? (size_t)((half + 7) >> 3) : (size_t)((N + 15) >> 4);
    const size_t total = ntiles * nch * 512;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const size_t chunk = i >> 9;
        const int within = (int)(i & 511);
        const int lane = within >> 4;
        const int e = within & 15;             // [row half (1)][column (3)]
        const size_t tile = chunk / nch;
        const size_t col = (chunk % nch) * 32 + (lane & 3) * 8 + (e & 7);
        size_t row;
        const bool valid = packed_row(tile, (lane >> 2) + (e >> 3) * 8, N, half, row);
        out[i] = valid ? raw[row * (size_t)K + col] : (u16)0;
    }
}

// ---------------------------------------------------------------------------------------
// FP8 weights
// ---------------------------------------------------------------------------------------
//
// Weights stored as e4m3 with one scale per 128x128 block (the layout of the official FP8
// checkpoints) are streamed at half the bytes and multiplied on the fp8 tensor-core path:
// one m16n8k32 mma per 32 columns and 16 rows. That mma wants fp8 on both sides, so each
// activation is split into two fp8 terms: the value truncated to e4m3 (four significant
// bits) and the remainder rounded to e4m3 (four more), i.e. the eight significant bits bf16
// carries. Activations are scaled per row and 128-column block by a power of two so that
// the largest lands in [128, 256); that scale and the weight block's scale are applied to
// the block's partial sum.
//
// The split is computed once per GEMM, not once per thread block: the blocks share it out,
// write the terms to a scratch buffer and meet at a barrier before streaming. An SM issues
// about one warp instruction per cycle, so anything per-block and per-element in front of
// the stream costs more than the stream.

__device__ __forceinline__ void mma_e4m3(float& c0, float& c1, float& c2, float& c3,
                                         u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    float d0, d1, d2, d3;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
    c0 = d0; c1 = d1; c2 = d2; c3 = d3;
}

// Truncates |v| < 256 to e4m3, returns the code and leaves the remainder in v.
__device__ __forceinline__ u32 fp8_split(float& v) {
    const u32 bits = __float_as_uint(v);
    const u32 sign = (bits >> 24) & 0x80u;
    const int e = (int)((bits >> 23) & 0xffu) - 120;
    if (e >= 1) {
        v -= __uint_as_float(bits & 0xfff00000u);
        return sign | ((u32)e << 3) | ((bits >> 20) & 7u);
    }
    // subnormal range: multiples of 2^-9
    const int m = (int)(fabsf(v) * 512.0f);
    v -= copysignf((float)m * (1.0f / 512.0f), v);
    return sign | (u32)m;
}

// Rounds |v| < 240 to the nearest e4m3.
__device__ __forceinline__ u32 fp8_round(float v) {
    const u32 bits = __float_as_uint(v);
    if (((bits >> 23) & 0xffu) >= 121u) {
        // Half an ulp of the 3-bit mantissa, then truncate (a carry bumps the exponent).
        float r = __uint_as_float(bits + 0x00080000u);
        return fp8_split(r);
    }
    const int m = (int)(fabsf(v) * 512.0f + 0.5f);
    if (m >= 8) return ((bits >> 24) & 0x80u) | 0x08u;      // rounds up to the smallest normal
    return ((bits >> 24) & 0x80u) | (u32)m;
}

// The fp8 layout (K a multiple of 128): a run is 128 columns, again 2048 bytes with 64 per
// lane, holding for each of the run's four 32-column chunks c
//   W[row g][32c+8t .. 32c+8t+8)   then   W[row g+8][32c+8t .. 32c+8t+8)
// at one byte per weight. A run is exactly one 128-column scale block.
extern "C" __global__ void pack_fp8(const u8* __restrict__ raw, u8* __restrict__ out, int N, int K, int half) {
    const size_t nrun = (size_t)(K >> 7);
    const size_t ntiles = half > 0 ? (size_t)((half + 7) >> 3) : (size_t)((N + 15) >> 4);
    const size_t total = ntiles * nrun * 2048;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const size_t run = i >> 11;
        const int within = (int)(i & 2047);
        const int lane = within >> 6;
        const int e = within & 63;             // [chunk (2)][row half (1)][column (3)]
        const size_t tile = run / nrun;
        const size_t col = (run % nrun) * 128 + (e >> 4) * 32 + (lane & 3) * 8 + (e & 7);
        size_t row;
        const bool valid = packed_row(tile, (lane >> 2) + ((e >> 3) & 1) * 8, N, half, row);
        out[i] = valid ? raw[row * (size_t)K + col] : (u8)0;
    }
}

// Block scales for quantising a bf16 matrix ourselves (used for the draft head only).
// grid (K / 128, N / 128), 256 threads: scale = max|w| / 240 of the 128x128 block.
extern "C" __global__ void fp8_block_scale(const u16* __restrict__ raw, float* __restrict__ scale, int N, int K) {
    __shared__ u32 wmax[8];
    const int bx = blockIdx.x, by = blockIdx.y;
    u32 mx = 0;
    for (int e = threadIdx.x; e < 128 * 128; e += blockDim.x) {
        const size_t row = (size_t)by * 128 + (e >> 7), col = (size_t)bx * 128 + (e & 127);
        const u32 h = raw[row * (size_t)K + col] & 0x7fffu;
        mx = h > mx ? h : mx;
    }
    for (int o = 16; o > 0; o >>= 1) {
        const u32 other = __shfl_xor_sync(0xffffffffu, mx, o);
        mx = other > mx ? other : mx;
    }
    if ((threadIdx.x & 31) == 0) wmax[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 0; w < 8; ++w) mx = wmax[w] > mx ? wmax[w] : mx;
        const float m = bf2f((u16)mx);
        scale[(size_t)by * (K >> 7) + bx] = (m > 0.0f ? m : 1.0f) / 240.0f;
    }
}

// out[row][col] = e4m3(raw[row][col] / scale[block]), rounded to nearest.
extern "C" __global__ void fp8_quantize(const u16* __restrict__ raw, const float* __restrict__ scale,
                                        u8* __restrict__ out, int N, int K) {
    const size_t total = (size_t)N * K;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const size_t row = i / (size_t)K, col = i - row * (size_t)K;
        out[i] = (u8)fp8_round(bf2f(raw[i]) / scale[(row >> 7) * (size_t)(K >> 7) + (col >> 7)]);
    }
}

// ---------------------------------------------------------------------------------------
// Hot-vocabulary draft head
// ---------------------------------------------------------------------------------------
//
// Drafting only needs a good guess of the next token, and most of the LM head's rows are
// tokens that will not occur in a given conversation. The draft head is a small fp8 matrix
// whose rows are copies of LM-head rows for a set of "hot" tokens, all quantised with one
// scale per 128-column block so that any row can be replaced at any time.

// Largest bf16 magnitude (as its bit pattern) per 128-column block of a packed bf16 matrix.
extern "C" __global__ void absmax_cols(const uint4* __restrict__ packed, u32* __restrict__ out, int N, int K) {
    const size_t nch = (size_t)(K >> 5);
    const size_t total = (size_t)((N + 15) >> 4) * nch * 64;      // uint4 units
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const uint4 q = packed[i];
        const u32 w4[4] = {q.x, q.y, q.z, q.w};
        u32 mx = 0;
        for (int e = 0; e < 4; ++e) {
            const u32 lo = w4[e] & 0x7fffu, hi = (w4[e] >> 16) & 0x7fffu;
            mx = lo > mx ? lo : mx;
            mx = hi > mx ? hi : mx;
        }
        atomicMax(out + ((i >> 6) % nch) / 4, mx);
    }
}

// hot[slot] = e4m3(lm_head[toks[slot]] / scale) for `count` slots from `start`; `lm` is the
// packed bf16 LM head, `hot` a packed fp8 matrix. One block per slot.
extern "C" __global__ void hot_set_rows(const u16* __restrict__ lm, u8* __restrict__ hot,
                                        const float* __restrict__ scale, const int* __restrict__ toks,
                                        int start, int K) {
    const int slot = start + blockIdx.x;
    const size_t row = (size_t)toks[slot];
    const size_t nch = (size_t)(K >> 5), nrun = (size_t)(K >> 7);
    const size_t src_tile = row >> 4, dst_tile = (size_t)slot >> 4;
    const int si = (int)(row & 15), di = slot & 15;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const int t = (k & 31) >> 3, e = k & 7;
        const size_t src = (((src_tile * nch + (k >> 5)) << 9) + (((si & 7) * 4 + t) << 4)) + (si >> 3) * 8 + e;
        const size_t dst = (((dst_tile * nrun + (k >> 7)) << 11) + (((di & 7) * 4 + t) << 6)) +
                           ((k & 127) >> 5) * 16 + (di >> 3) * 8 + e;
        hot[dst] = (u8)fp8_round(bf2f(lm[src]) / scale[k >> 7]);
    }
}

// SCALE: the input is an un-normalised residual times its norm weight; `xpart` holds the
//        sums of squares of the residual per 16 columns and row ([K/16][8]) and the outputs
//        are multiplied by rsqrt(mean square + eps) of their row.
// POST:  0  y[m][n] = result                 (f32, row stride ldy)
//        1  y[m][n] += result                (residual add)
//        2  yfrag receives silu(gate) * up in fragment layout (N/2 columns), for a matrix
//           packed with `half` = N/2
// EMIT:  (POST 0/1) the new y is also written to yfrag as y[m][n] * aux[n] in fragment
//        layout, and its sums of squares to ypart, ready for a SCALE consumer.
//
// `claim` points to a zeroed counter from which blocks draw units of work, so that blocks
// that start late or run on a busy SM simply take fewer units.
struct GemmArgs {
    const uint4* W;
    const uint4* xfrag;
    const float* xpart;
    float* y;
    u32* claim;
    const float* aux;
    u16* yfrag;
    float* ypart;
    const float* sw;      // fp8 only: block scales, [N / 128][K / 128]
    uint4* x8;            // fp8 only: scratch for the activations' fp8 terms, K * 16 bytes
    float* sx8;           // fp8 only: scratch for their scales, [K / 128][MAXB]
    int N, K, ldy, P;
    float eps;
};

// WF: weight format, 0 = bf16, 1 = e4m3 with block scales.
// UN: 32-column chunks a bf16 warp requests before consuming them.
template <int WF, int SCALE, int POST, int EMIT, int UN>
__device__ __forceinline__ void gemm_impl(const GemmArgs& a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nthreads = blockDim.x, nwarps = nthreads >> 5;
    const int N = a.N, K = a.K, P = a.P;
    const int nch = K >> 5;
    const int ntiles = (N + 15) >> 4;
    const int win_ch = nch < WIN_CH ? nch : WIN_CH;
    const int nwin = (nch + win_ch - 1) / win_ch;

    // [win_ch][32 lanes] B fragments: bf16 pairs, or for fp8 the two terms of eight columns.
    uint4* xs = (uint4*)smem_raw;
    float* sxs = (float*)(smem_raw + (size_t)win_ch * 512);        // fp8: [K / 128][MAXB] scales
    float* red = sxs + (WF ? (K >> 7) * MAXB : 0);                 // [nwarps][32][4] partial sums
    float* scratch = red + nwarps * 128;                           // [MAXB][nwarps]
    float* rs = scratch + MAXB * nwarps;                           // [MAXB] 1/rms per row
    int* unit = (int*)(rs + MAXB);

    if (SCALE) {
        const int nt = K >> 4;
        float4 p0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), p1 = p0;
        if (tid < nt) {
            p0 = ((const float4*)a.xpart)[tid * 2];
            p1 = ((const float4*)a.xpart)[tid * 2 + 1];
        }
        const float v[MAXB] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        for (int m = 0; m < MAXB; ++m) {
            const float s = warp_sum(v[m]);
            if (lane == 0) scratch[m * nwarps + warp] = s;
        }
        __syncthreads();
        if (tid < MAXB) {
            float s = 0.0f;
            for (int w = 0; w < nwarps; ++w) s += scratch[tid * nwarps + w];
            rs[tid] = rsqrtf(s / (float)K + a.eps);
        }
    }
    const uint4* xsrc = WF ? a.x8 : a.xfrag;
    if (WF) {
        // Split the activations into fp8 terms. Two (128-column block, row) pairs per warp,
        // sixteen lanes each, a lane converting one uint4 (eight values): one load per lane,
        // and the pair's maximum is a shuffle away. The warps of the grid share the pairs.
        const int npairs = (K >> 7) * MAXB;
        for (int base = blockIdx.x * nwarps + warp; base * 2 < npairs; base += gridDim.x * nwarps) {
            const int pair = base * 2 + (lane >> 4);
            const int kb = pair >> 3, m = pair & 7, u = lane & 15;
            const size_t at = (size_t)kb * 128 + (u >> 2) * 32 + m * 4 + (u & 3);
            const uint4 q = a.xfrag[at];
            const u32 w4[4] = {q.x, q.y, q.z, q.w};
            u32 mx = 0;
            for (int e = 0; e < 4; ++e) {
                const u32 lo = w4[e] & 0x7fffu, hi = (w4[e] >> 16) & 0x7fffu;
                mx = lo > mx ? lo : mx;
                mx = hi > mx ? hi : mx;
            }
            for (int o = 8; o > 0; o >>= 1) {
                const u32 other = __shfl_xor_sync(0xffffffffu, mx, o);
                mx = other > mx ? other : mx;
            }
            // Power of two that puts the largest magnitude in [128, 256).
            int emax = (int)(mx >> 7) - 127;
            emax = emax < -100 ? -100 : emax;
            const float mult = __uint_as_float((u32)(134 - emax) << 23);
            if (u == 0) a.sx8[kb * MAXB + m] = __uint_as_float((u32)(120 + emax) << 23);
            u32 t0[2] = {0, 0}, t1[2] = {0, 0};
            for (int e = 0; e < 4; ++e) {
                float v0 = bf2f((u16)(w4[e] & 0xffffu)) * mult;
                float v1 = bf2f((u16)(w4[e] >> 16)) * mult;
                const int sh = (e & 1) * 16;
                t0[e >> 1] |= (fp8_split(v0) | (fp8_split(v1) << 8)) << sh;
                t1[e >> 1] |= (fp8_round(v0) | (fp8_round(v1) << 8)) << sh;
            }
            a.x8[at] = make_uint4(t0[0], t0[1], t1[0], t1[1]);
        }
        // Barrier: every block of the grid is resident (one per SM), so wait for all.
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            atomicAdd(a.claim + 1, 1u);
            while (*(volatile u32*)(a.claim + 1) < gridDim.x) {}
        }
        __syncthreads();
        for (int i = tid; i < (K >> 7) * MAXB; i += nthreads) sxs[i] = a.sx8[i];
    }
    // Each thread copies a contiguous piece, so that one miss brings in all of it.
    auto fill = [&](const uint4* src, int cnt) {
        const int per = (cnt + nthreads - 1) / nthreads;
        const int end = (tid + 1) * per < cnt ? (tid + 1) * per : cnt;
        for (int i = tid * per; i < end; ++i) xs[i] = src[i];
    };
    if (nwin == 1) fill(xsrc, win_ch * 32);
    __syncthreads();

    const int tpr = nwarps / P;        // tiles per unit of work
    const int sub = warp % P;          // which K sub-slice of the tile this warp sums
    const int tslot = warp / P;

    while (true) {
        if (tid == 0) *unit = (int)atomicAdd(a.claim, 1u);
        __syncthreads();
        const int round = *unit;
        if ((long long)round * tpr >= ntiles) break;
        const int tile = round * tpr + tslot;
        const bool live = tile < ntiles && tslot < tpr;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

        for (int w = 0; w < nwin; ++w) {
            const int wc0 = w * win_ch;
            const int wc1 = wc0 + win_ch < nch ? wc0 + win_ch : nch;
            if (nwin > 1) {
                fill(xsrc + (size_t)wc0 * 32, (wc1 - wc0) * 32);
                __syncthreads();
            }
            if (live && WF) {
                // One run = one 128-column weight block = four chunks.
                const int n4 = (wc1 - wc0) >> 2;
                int gq = (wc0 >> 2) + (n4 * sub) / P;
                const int gend = (wc0 >> 2) + (n4 * (sub + 1)) / P;
                const uint4* wp = a.W + ((size_t)tile * (nch >> 2) + gq) * 128 + lane * 4;
                const uint4* xp = xs + (gq * 4 - wc0) * 32 + lane;
                // Rows of a tile share a weight block; a paired tile has a gate block for its
                // low rows and the matching up block (second half of the table) for its high.
                const int kb = K >> 7;
                const float* swl = a.sw + (size_t)(POST == 2 ? tile >> 4 : tile >> 3) * kb;
                const float* swh = POST == 2 ? swl + (size_t)(N >> 8) * kb : swl;
                const float2* sxp = (const float2*)sxs + (lane & 3);
                for (; gq < gend; ++gq) {
                    // The four weight loads share cache lines, so they are requested together;
                    // activations come from shared memory right before use (a 1024-thread
                    // block leaves 64 registers per thread).
                    const uint4 w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
                    // Eight mma (four chunks, two terms each), then the block's scales.
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    uint4 x = xp[0];
                    mma_e4m3(d0, d1, d2, d3, w0.x, w0.z, w0.y, w0.w, x.x, x.y);
                    mma_e4m3(d0, d1, d2, d3, w0.x, w0.z, w0.y, w0.w, x.z, x.w);
                    x = xp[32];
                    mma_e4m3(d0, d1, d2, d3, w1.x, w1.z, w1.y, w1.w, x.x, x.y);
                    mma_e4m3(d0, d1, d2, d3, w1.x, w1.z, w1.y, w1.w, x.z, x.w);
                    x = xp[64];
                    mma_e4m3(d0, d1, d2, d3, w2.x, w2.z, w2.y, w2.w, x.x, x.y);
                    mma_e4m3(d0, d1, d2, d3, w2.x, w2.z, w2.y, w2.w, x.z, x.w);
                    x = xp[96];
                    mma_e4m3(d0, d1, d2, d3, w3.x, w3.z, w3.y, w3.w, x.x, x.y);
                    mma_e4m3(d0, d1, d2, d3, w3.x, w3.z, w3.y, w3.w, x.z, x.w);
                    const float2 sv = sxp[gq * 4];
                    const float sl = swl[gq], sh = swh[gq];
                    c0 += d0 * (sv.x * sl);
                    c1 += d1 * (sv.y * sl);
                    c2 += d2 * (sv.x * sh);
                    c3 += d3 * (sv.y * sh);
                    wp += 128;
                    xp += 128;
                }
            }
            if (live && !WF) {
                const int n = wc1 - wc0;
                int c = wc0 + (n * sub) / P;
                const int cend = wc0 + (n * (sub + 1)) / P;
                const uint4* wp = a.W + ((size_t)tile * nch + c) * 64 + lane * 2;
                const uint4* xp = xs + (c - wc0) * 32 + lane;
                for (; c + UN <= cend; c += UN) {
                    uint4 lo[UN], hi[UN], xv[UN];
                    for (int u = 0; u < UN; ++u) {
                        lo[u] = wp[u * 64];
                        hi[u] = wp[u * 64 + 1];
                    }
                    for (int u = 0; u < UN; ++u) xv[u] = xp[u * 32];
                    for (int u = 0; u < UN; ++u) {
                        mma_bf16(c0, c1, c2, c3, lo[u].x, hi[u].x, lo[u].y, hi[u].y, xv[u].x, xv[u].y);
                        mma_bf16(c0, c1, c2, c3, lo[u].z, hi[u].z, lo[u].w, hi[u].w, xv[u].z, xv[u].w);
                    }
                    wp += 64 * UN;
                    xp += 32 * UN;
                }
                for (; c < cend; ++c) {
                    const uint4 l0 = wp[0], h0 = wp[1];
                    const uint4 x0 = xp[0];
                    mma_bf16(c0, c1, c2, c3, l0.x, h0.x, l0.y, h0.y, x0.x, x0.y);
                    mma_bf16(c0, c1, c2, c3, l0.z, h0.z, l0.w, h0.w, x0.z, x0.w);
                    wp += 64;
                    xp += 32;
                }
            }
            if (nwin > 1) __syncthreads();
        }

        if (P > 1) {
            float* mine = red + (warp * 32 + lane) * 4;
            mine[0] = c0; mine[1] = c1; mine[2] = c2; mine[3] = c3;
            __syncthreads();
            if (sub == 0 && live) {
                c0 = c1 = c2 = c3 = 0.0f;
                for (int s = 0; s < P; ++s) {
                    const float* r = red + ((warp + s) * 32 + lane) * 4;
                    c0 += r[0]; c1 += r[1]; c2 += r[2]; c3 += r[3];
                }
            }
        }
        if (live && sub == 0) {
            // This lane holds outputs n0 and n0 + 8 for rows m0 and m0 + 1.
            const int g = lane >> 2;
            const int m0 = (lane & 3) * 2;
            if (SCALE) {
                const float r0 = rs[m0], r1 = rs[m0 + 1];
                c0 *= r0; c1 *= r1; c2 *= r0; c3 *= r1;
            }
            if (POST == 2) {
                // c0/c1 are gate outputs, c2/c3 the matching up outputs.
                const int k = tile * 8 + g;
                if (k < (N >> 1)) {
                    u16* dst = a.yfrag + ((k >> 5) << 8) + (k & 31);
                    dst[m0 << 5] = f2bf(silu(c0) * c2);
                    dst[(m0 + 1) << 5] = f2bf(silu(c1) * c3);
                }
            } else {
                const int n0 = tile * 16 + g;
                const bool lo_ok = n0 < N, hi_ok = n0 + 8 < N;
                float* y0 = a.y + (size_t)m0 * a.ldy;
                float* y1 = y0 + a.ldy;
                if (POST == 1) {
                    if (lo_ok) { c0 += y0[n0]; c1 += y1[n0]; }
                    if (hi_ok) { c2 += y0[n0 + 8]; c3 += y1[n0 + 8]; }
                }
                if (lo_ok) { y0[n0] = c0; y1[n0] = c1; } else { c0 = c1 = 0.0f; }
                if (hi_ok) { y0[n0 + 8] = c2; y1[n0 + 8] = c3; } else { c2 = c3 = 0.0f; }
                if (EMIT) {
                    if (lo_ok) {
                        const float w = a.aux[n0];
                        u16* dst = a.yfrag + ((n0 >> 5) << 8) + (n0 & 31);
                        dst[m0 << 5] = f2bf(c0 * w);
                        dst[(m0 + 1) << 5] = f2bf(c1 * w);
                    }
                    if (hi_ok) {
                        const float w = a.aux[n0 + 8];
                        u16* dst = a.yfrag + (((n0 + 8) >> 5) << 8) + ((n0 + 8) & 31);
                        dst[m0 << 5] = f2bf(c2 * w);
                        dst[(m0 + 1) << 5] = f2bf(c3 * w);
                    }
                    // Sums of squares over the tile's 16 columns, per row.
                    float q0 = c0 * c0 + c2 * c2, q1 = c1 * c1 + c3 * c3;
                    for (int o = 4; o < 32; o <<= 1) {
                        q0 += __shfl_xor_sync(0xffffffffu, q0, o);
                        q1 += __shfl_xor_sync(0xffffffffu, q1, o);
                    }
                    if (g == 0) {
                        a.ypart[tile * MAXB + m0] = q0;
                        a.ypart[tile * MAXB + m0 + 1] = q1;
                    }
                }
            }
        }
        __syncthreads();
    }
}

#define GEMM_ENTRY(name, WF, SCALE, POST, EMIT)                                                       \
    extern "C" __global__ void name(const uint4* W, const uint4* xfrag, const float* xpart, float* y, \
                                    u32* claim, const float* aux, u16* yfrag, float* ypart,           \
                                    const float* sw, uint4* x8, float* sx8, int N, int K, int ldy,    \
                                    int P, float eps) {                                               \
        const GemmArgs a = {W, xfrag, xpart, y, claim, aux, yfrag, ypart, sw, x8, sx8, N, K, ldy, P, eps}; \
        gemm_impl<WF, SCALE, POST, EMIT, 4>(a);                                                       \
    }

// bf16 weights
GEMM_ENTRY(gemm_store, 0, 0, 0, 0)        // plain: fragment input, f32 output
GEMM_ENTRY(gemm_scale_store, 0, 1, 0, 0)  // normed input projections and the LM head
GEMM_ENTRY(gemm_scale_silu, 0, 1, 2, 0)   // gate/up projection of the MLP
GEMM_ENTRY(gemm_add_emit, 0, 0, 1, 1)     // output projections back into the residual
GEMM_ENTRY(gemm_store_emit, 0, 0, 0, 1)   // a projection that starts a residual (MTP fc)
// e4m3 weights with block scales
GEMM_ENTRY(gemm8_store, 1, 0, 0, 0)
GEMM_ENTRY(gemm8_scale_store, 1, 1, 0, 0)
GEMM_ENTRY(gemm8_scale_silu, 1, 1, 2, 0)
GEMM_ENTRY(gemm8_add_emit, 1, 0, 1, 1)
GEMM_ENTRY(gemm8_store_emit, 1, 0, 0, 1)

// Zeroes the work counters of a step.
extern "C" __global__ void zero_u32(u32* p, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = 0u;
}

extern "C" __global__ void fill_u16(u16* p, size_t n, int value) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = (u16)value;
}
