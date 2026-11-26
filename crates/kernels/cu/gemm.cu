// Skinny GEMM for decode: y[8][N] = x[8][K] * W^T, W in bf16, on tensor cores.
//
// A decode step multiplies every weight matrix by at most eight activation rows (the last
// sampled token and its drafted successors), so the work is bound by how fast the weights
// stream out of HBM. The kernel is built around that:
//
//  * W is stored pre-shuffled ("packed") so that a warp reads one contiguous 1 KiB run per
//    32 input columns and 16 output rows, with every lane loading exactly the 32 bytes its
//    two mma A fragments need. See pack_bf16 for the layout.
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

// Packs row-major bf16 W[N][K] into the layout the GEMM streams.
//
// Output is a sequence of tiles (16 rows), each a sequence of chunks (32 columns), each
// chunk 1024 bytes: for lane L = 4*g + t, 32 bytes at offset 32*L holding
//   W[r(g)][32c+8t .. 32c+8t+8)   then   W[r(g+8)][32c+8t .. 32c+8t+8).
// Normally r(i) = 16T + i. With `half` > 0 the matrix is two stacked halves of `half` rows
// (gate_proj on up_proj) and a tile holds eight rows of the first half followed by the same
// eight rows of the second, so that one lane ends up with a gate output and its up output.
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
        const int e = within & 15;
        const size_t tile = chunk / nch;
        const size_t c = chunk % nch;
        const int g = lane >> 2, hi = e >> 3;
        size_t row;
        bool valid;
        if (half > 0) {
            const size_t r = tile * 8 + g;
            valid = r < (size_t)half;
            row = r + (hi ? (size_t)half : 0);
        } else {
            row = tile * 16 + g + hi * 8;
            valid = row < (size_t)N;
        }
        const size_t col = c * 32 + (lane & 3) * 8 + (e & 7);
        out[i] = valid ? raw[row * (size_t)K + col] : (u16)0;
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
    int N, K, ldy, P;
    float eps;
};

// UN: 32-column chunks whose loads a warp issues before consuming them.
template <int SCALE, int POST, int EMIT, int UN>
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

    uint4* xs = (uint4*)smem_raw;                                  // [win_ch][32 lanes] B fragments
    float* red = (float*)(smem_raw + (size_t)win_ch * 512);        // [nwarps][32][4] partial sums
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
    if (nwin == 1) {
        for (int i = tid; i < win_ch * 32; i += nthreads) xs[i] = a.xfrag[i];
    }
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
                const int cnt = (wc1 - wc0) * 32;
                const uint4* src = a.xfrag + (size_t)wc0 * 32;
                for (int i = tid; i < cnt; i += nthreads) xs[i] = src[i];
                __syncthreads();
            }
            if (live) {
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

#define GEMM_ENTRY(name, SCALE, POST, EMIT, UN)                                                       \
    extern "C" __global__ void name(const uint4* W, const uint4* xfrag, const float* xpart, float* y, \
                                    u32* claim, const float* aux, u16* yfrag, float* ypart, int N,    \
                                    int K, int ldy, int P, float eps) {                               \
        const GemmArgs a = {W, xfrag, xpart, y, claim, aux, yfrag, ypart, N, K, ldy, P, eps};         \
        gemm_impl<SCALE, POST, EMIT, UN>(a);                                                          \
    }

GEMM_ENTRY(gemm_store, 0, 0, 0, 4)        // plain: fragment input, f32 output
GEMM_ENTRY(gemm_scale_store, 1, 0, 0, 4)  // normed input projections and the LM head
GEMM_ENTRY(gemm_scale_silu, 1, 2, 0, 4)   // gate/up projection of the MLP
GEMM_ENTRY(gemm_add_emit, 0, 1, 1, 4)     // output projections back into the residual
GEMM_ENTRY(gemm_store_emit, 0, 0, 1, 4)   // a projection that starts a residual (MTP fc)

// Zeroes the work counters of a step.
extern "C" __global__ void zero_u32(u32* p, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = 0u;
}

extern "C" __global__ void fill_u16(u16* p, size_t n, int value) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = (u16)value;
}
