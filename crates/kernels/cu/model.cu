// Everything in a decode step that is not a GEMM: embedding lookup, the Gated DeltaNet
// recurrence, full attention over the KV cache, the MTP head's input and top-k selection.
//
// The kernels are written so that a thread issues a few independent loads rather than a
// long dependent chain: with eight rows the arithmetic is trivial and memory latency is
// what the step pays for.
#include "common.cuh"

// Position of activation x[m][k] in a fragment-layout bf16 buffer (the GEMM's input):
// 32-column chunks, each holding the eight rows' 32 values back to back.
__device__ __forceinline__ int frag_index(int m, int k) { return ((k >> 5) << 8) + (m << 5) + (k & 31); }

// ---------------------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------------------

// Starts the residual stream: out[m][:] = table[ids[m]][:] for m < nb, zero for the unused
// rows. Like a GEMM with an emitting epilogue it also writes out * w1 in fragment layout
// and the sums of squares per 16 columns, for the first layer's norm. One block per row,
// one thread per 16 columns (dim a multiple of 16, at most 1024 * 16).
extern "C" __global__ void embed(const int* __restrict__ ids, const u16* __restrict__ table,
                                 float* __restrict__ out, const float* __restrict__ w1,
                                 u16* __restrict__ frag, float* __restrict__ part, int nb, int dim) {
    const int m = blockIdx.x, t = threadIdx.x;
    if (t * 16 >= dim) return;
    const int k0 = t * 16;
    float v[16];
    if (m < nb) {
        const uint4* row = (const uint4*)(table + (size_t)ids[m] * dim + k0);
        const uint4 r0 = row[0], r1 = row[1];
        const u32 w[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        for (int e = 0; e < 8; ++e) {
            v[2 * e] = bf2f((u16)(w[e] & 0xffffu));
            v[2 * e + 1] = bf2f((u16)(w[e] >> 16));
        }
    } else {
        for (int e = 0; e < 16; ++e) v[e] = 0.0f;
    }
    float* o = out + (size_t)m * dim + k0;
    u16* f = frag + frag_index(m, k0);
    float ss = 0.0f;
    for (int e = 0; e < 16; ++e) {
        o[e] = v[e];
        f[e] = f2bf(v[e] * w1[k0 + e]);
        ss += v[e] * v[e];
    }
    part[t * MAXB + m] = ss;
}

// Input of the MTP head's fc layer, in fragment layout with 2*dim columns:
//   [ rmsnorm_e(table[ids[m]]) | rmsnorm_h(h) ],  h = rmsnorm_src(hid[m]) or hid[m] itself
// when `src1` is null. One block per row.
extern "C" __global__ void mtp_input(const int* __restrict__ ids, const u16* __restrict__ table,
                                     const float* __restrict__ hid, const float* __restrict__ src1,
                                     const float* __restrict__ we1, const float* __restrict__ wh1,
                                     u16* __restrict__ out, int nb, int dim, float eps) {
    __shared__ float scratch[32];
    const int m = blockIdx.x;
    if (m >= nb) {
        for (int k = threadIdx.x; k < 2 * dim; k += blockDim.x) out[frag_index(m, k)] = 0;
        return;
    }
    const u16* row = table + (size_t)ids[m] * dim;
    const float* h = hid + (size_t)m * dim;
    float se = 0.0f, sh = 0.0f;
    for (int k = threadIdx.x; k < dim; k += blockDim.x) {
        const float e = bf2f(row[k]);
        se += e * e;
        sh += h[k] * h[k];
    }
    se = block_sum(se, scratch);
    sh = block_sum(sh, scratch);
    const float re = rsqrtf(se / (float)dim + eps);
    float r1 = 1.0f;
    if (src1 != nullptr) {
        r1 = rsqrtf(sh / (float)dim + eps);
        float s2 = 0.0f;
        for (int k = threadIdx.x; k < dim; k += blockDim.x) {
            const float v = h[k] * r1 * src1[k];
            s2 += v * v;
        }
        sh = block_sum(s2, scratch);
    }
    const float rh = rsqrtf(sh / (float)dim + eps);
    for (int k = threadIdx.x; k < dim; k += blockDim.x) {
        const float hv = src1 != nullptr ? h[k] * r1 * src1[k] : h[k];
        out[frag_index(m, k)] = f2bf(bf2f(row[k]) * re * we1[k]);
        out[frag_index(m, dim + k)] = f2bf(hv * rh * wh1[k]);
    }
}

// ---------------------------------------------------------------------------------------
// Gated DeltaNet
// ---------------------------------------------------------------------------------------
//
// One block (1024 threads) per value head. Head dims are 128.
//
// The recurrent state on the device is only ever the *committed* one. A step first folds in
// the rows of the previous step that were accepted (`commit` of them; their rank-one updates
// were saved in `upd_in`), then runs the new rows speculatively on a shared-memory copy and
// saves their updates to `upd_out`. Rejected drafts therefore never need to be rolled back.
// The causal-conv history works the same way: `cs_in` holds the three inputs before the
// previous step, `proj_prev` that step's raw inputs.
//
// proj row layout: q | k | v (the conv input, 2*key_dim + value_dim) | z | b | a.
// Output goes to a fragment-layout buffer of value_dim columns.
#define GD 128
#define GCH (3 * GD)   // conv channels a head reads: its q, k and v

extern "C" __global__ void gdn_step(const float* __restrict__ proj, const float* __restrict__ proj_prev,
                                    const float* __restrict__ cs_in, float* __restrict__ cs_out,
                                    float* __restrict__ S, const float* __restrict__ upd_in,
                                    float* __restrict__ upd_out, const float* __restrict__ convw,
                                    const float* __restrict__ neg_a, const float* __restrict__ dt_bias,
                                    const float* __restrict__ normw, u16* __restrict__ out,
                                    int nb, int commit, int ldp, int key_dim, int value_dim, int ratio,
                                    float eps) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* Ss = (float*)smem_raw;                  // [GD k][GD v] state
    float* seq = Ss + GD * GD;                     // [3 + MAXB][GCH] conv inputs
    float* cw = seq + (3 + MAXB) * GCH;            // [GCH][4] conv weights
    float* uk = cw + GCH * 4;                      // [MAXB][GD] committed keys
    float* ud = uk + MAXB * GD;                    // [MAXB][GD] committed deltas
    float* ug = ud + MAXB * GD;                    // [MAXB] committed decays
    float* gb = ug + MAXB;                         // [MAXB][2] this step's decay and beta
    float* cv = gb + MAXB * 2;                     // [GCH] conv outputs of the current row
    float* part = cv + GCH;                        // [8][GD] partial column sums
    float* scratch = part + 8 * GD;                // [32]

    const int h = blockIdx.x, hk = h / ratio, tid = threadIdx.x;
    const int nvh = value_dim / GD;
    const int conv_dim = 2 * key_dim + value_dim;
    const int upd_ld = 1 + 2 * GD;
    const int chbase[3] = {hk * GD, key_dim + hk * GD, 2 * key_dim + h * GD};

    // Conv inputs for this head's channels: three committed ones, the accepted rows of the
    // previous step (their index shifts by `commit`), then this step's rows.
    for (int e = tid; e < (3 + nb) * GCH; e += 1024) {
        const int r = e / GCH, c = e - r * GCH;
        const int ch = chbase[c / GD] + (c % GD);
        const int idx = commit + r;
        float v;
        if (idx < 3) v = cs_in[(size_t)idx * conv_dim + ch];
        else if (idx < 3 + commit) v = proj_prev[(size_t)(idx - 3) * ldp + ch];
        else v = proj[(size_t)(idx - 3 - commit) * ldp + ch];
        seq[e] = v;
        // The first three are the history the next step starts from (q/k channels are
        // written by every head of the group with identical values).
        if (r < 3) cs_out[(size_t)r * conv_dim + ch] = v;
    }
    if (tid < GCH) {
        const float4 w = *(const float4*)(convw + (size_t)(chbase[tid / GD] + (tid % GD)) * 4);
        cw[tid * 4 + 0] = w.x; cw[tid * 4 + 1] = w.y; cw[tid * 4 + 2] = w.z; cw[tid * 4 + 3] = w.w;
    }
    for (int e = tid; e < commit * 2 * GD; e += 1024) {
        const int i = e / (2 * GD), c = e - i * 2 * GD;
        const float v = upd_in[((size_t)i * nvh + h) * upd_ld + 1 + c];
        if (c < GD) uk[i * GD + c] = v; else ud[i * GD + c - GD] = v;
    }
    if (tid < commit) ug[tid] = upd_in[((size_t)tid * nvh + h) * upd_ld];
    if (tid < nb) {
        const float* p = proj + (size_t)tid * ldp;
        gb[tid * 2] = __expf(neg_a[h] * softplusf(p[conv_dim + value_dim + nvh + h] + dt_bias[h]));
        gb[tid * 2 + 1] = sigmoidf(p[conv_dim + value_dim + h]);
    }
    __syncthreads();

    // Fold the accepted updates into the state and take a working copy: each thread owns 16
    // consecutive elements of one k row (four float4).
    {
        float4* Sg = (float4*)(S + (size_t)h * GD * GD) + tid * 4;
        const float4 s4[4] = {Sg[0], Sg[1], Sg[2], Sg[3]};
        const int j = tid >> 3;
        const int v0 = (tid & 7) * 16;
        for (int q = 0; q < 4; ++q) {
            float s[4] = {s4[q].x, s4[q].y, s4[q].z, s4[q].w};
            for (int e = 0; e < 4; ++e) {
                const int v = v0 + q * 4 + e;
                // Same operation order as the speculative update below, so that a committed
                // row leaves exactly the state it produced when it was drafted.
                for (int i = 0; i < commit; ++i)
                    s[e] = __fmaf_rn(uk[i * GD + j], ud[i * GD + v], __fmul_rn(s[e], ug[i]));
                Ss[j * GD + v] = s[e];
            }
            if (commit > 0) Sg[q] = make_float4(s[0], s[1], s[2], s[3]);
        }
    }
    __syncthreads();

    const float qscale = rsqrtf((float)GD);
    const int v = tid & (GD - 1), pt = tid >> 7;   // column, and which eighth of the k range
    for (int i = 0; i < nb; ++i) {
        // Causal conv + SiLU for q, k, v; l2 norms of q (warps 0-3) and k (warps 4-7).
        if (tid < GCH) {
            const float* sq = seq + i * GCH + tid;
            const float acc = cw[tid * 4] * sq[0] + cw[tid * 4 + 1] * sq[GCH] + cw[tid * 4 + 2] * sq[2 * GCH] +
                              cw[tid * 4 + 3] * sq[3 * GCH];
            cv[tid] = silu(acc);
        }
        if (tid < 2 * GD) {
            const float o = cv[tid];
            const float s = warp_sum(o * o);
            if ((tid & 31) == 0) scratch[tid >> 5] = s;
        }
        __syncthreads();
        const float rq = rsqrtf(scratch[0] + scratch[1] + scratch[2] + scratch[3] + 1e-6f) * qscale;
        const float rk = rsqrtf(scratch[4] + scratch[5] + scratch[6] + scratch[7] + 1e-6f);
        const float g = gb[i * 2], beta = gb[i * 2 + 1];

        float kv = 0.0f;
        for (int j = pt * 16; j < pt * 16 + 16; ++j) kv += Ss[j * GD + v] * g * (cv[GD + j] * rk);
        part[pt * GD + v] = kv;
        __syncthreads();
        kv = 0.0f;
        for (int q = 0; q < 8; ++q) kv += part[q * GD + v];
        const float delta = (cv[2 * GD + v] - kv) * beta;
        __syncthreads();
        float o = 0.0f;
        for (int j = pt * 16; j < pt * 16 + 16; ++j) {
            const float kn = cv[GD + j] * rk;
            const float s = __fmaf_rn(kn, delta, __fmul_rn(Ss[j * GD + v], g));
            Ss[j * GD + v] = s;
            o += s * (cv[j] * rq);
        }
        part[pt * GD + v] = o;
        __syncthreads();
        if (tid < GD) {
            o = 0.0f;
            for (int q = 0; q < 8; ++q) o += part[q * GD + v];
            float* u = upd_out + ((size_t)i * nvh + h) * upd_ld;
            if (tid == 0) u[0] = g;
            u[1 + tid] = cv[GD + tid] * rk;
            u[1 + GD + tid] = delta;
            const float var = warp_sum(o * o);
            if ((tid & 31) == 0) scratch[8 + (tid >> 5)] = var;
        }
        __syncthreads();
        if (tid < GD) {
            const float var = scratch[8] + scratch[9] + scratch[10] + scratch[11];
            const float z = proj[(size_t)i * ldp + conv_dim + h * GD + tid];
            out[frag_index(i, h * GD + tid)] = f2bf(o * rsqrtf(var / (float)GD + eps) * normw[tid] * silu(z));
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------
// Full attention
// ---------------------------------------------------------------------------------------
//
// Attention over the cache is two more skinny GEMMs on tensor cores, with the cache playing
// the role of the weights and the step's rows that of the activations:
//
//   attn_prep    writes the rows' keys and values into the cache and lays the normalised,
//                rotated queries out as mma B fragments
//   attn_scores  scores[q][t] = Q K^T        (16 positions x 32 dims per load pair)
//   attn_soft    causal softmax per query; the probabilities become B fragments (bf16, as
//                in the reference implementation)
//   attn_mix     out[q][d] = P V             (V is cached transposed, [dim][position], so
//                that a warp streams 16 dims x 32 positions), gated and written in
//                fragment layout for the output projection
//
// Every position is read once per kv head for all rows and query heads of the group.
//
// proj row layout: for each of the nh query heads [query(256) | gate(256)], then k for each
// kv head, then v for each kv head. Head dim is 256; RoPE rotates the first 64 dims.
#define HD 256
#define ROT 32
#define MAXG 8          // query heads per kv head
#define QCH (HD / 32)   // 32-dim chunks of a head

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

__device__ __forceinline__ float rope_apply(const float* v, int d, float pos, const float* __restrict__ inv_freq) {
    if (d >= 2 * ROT) return v[d];
    const int f = d < ROT ? d : d - ROT;
    float s, c;
    sincosf(pos * inv_freq[f], &s, &c);
    return d < ROT ? v[d] * c - v[d + ROT] * s : v[d] * c + v[d - ROT] * s;
}

// grid (kv heads, rows), 256 threads (one per head dim).
//   Kc    [nkv][max_ctx][HD] bf16
//   Vt    [nkv][HD][max_ctx] bf16
//   qfrag [nkv][G][QCH][MAXB][32] bf16
extern "C" __global__ void attn_prep(const float* __restrict__ proj, u16* __restrict__ Kc,
                                     u16* __restrict__ Vt, u16* __restrict__ qfrag,
                                     const float* __restrict__ knorm1, const float* __restrict__ qnorm1,
                                     const float* __restrict__ inv_freq, int pos0, int ldp, int nh, int nkv,
                                     int max_ctx, float eps) {
    __shared__ float tmp[MAXG + 1][HD];
    __shared__ float wred[MAXG + 1][8];
    const int kh = blockIdx.x, i = blockIdx.y, d = threadIdx.x;
    const int warp = d >> 5, lane = d & 31;
    const int G = nh / nkv;
    const int pos = pos0 + i;
    const float* p = proj + (size_t)i * ldp;
    float x[MAXG + 1];
    for (int g = 0; g < G; ++g) x[g] = p[(kh * G + g) * 2 * HD + d];
    x[G] = p[nh * 2 * HD + kh * HD + d];
    const float v = p[nh * 2 * HD + nkv * HD + kh * HD + d];
    for (int g = 0; g <= G; ++g) {
        const float s = warp_sum(x[g] * x[g]);
        if (lane == 0) wred[g][warp] = s;
    }
    __syncthreads();
    for (int g = 0; g <= G; ++g) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += wred[g][w];
        tmp[g][d] = x[g] * rsqrtf(s / (float)HD + eps) * (g < G ? qnorm1[d] : knorm1[d]);
    }
    __syncthreads();
    u16* qf = qfrag + (size_t)kh * G * QCH * MAXB * 32;
    for (int g = 0; g < G; ++g)
        qf[((g * QCH + (d >> 5)) * MAXB + i) * 32 + (d & 31)] = f2bf(rope_apply(tmp[g], d, (float)pos, inv_freq));
    if (pos < max_ctx) {
        Kc[((size_t)kh * max_ctx + pos) * HD + d] = f2bf(rope_apply(tmp[G], d, (float)pos, inv_freq));
        Vt[((size_t)kh * HD + d) * max_ctx + pos] = f2bf(v);
    }
}

// grid (kv heads, ceil(T / 512)), 1024 threads: a warp scores 16 positions against every
// query of the group.  scores [nkv * G][MAXB][max_ctx] f32, already scaled.
extern "C" __global__ void attn_scores(const uint4* __restrict__ Kc, const uint4* __restrict__ qfrag,
                                       float* __restrict__ scores, int T, int max_ctx, int G, float scaling) {
    __shared__ __align__(16) uint4 qs[MAXG * QCH * 32];
    const int kh = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint4* qf = qfrag + (size_t)kh * G * QCH * 32;
    for (int i = tid; i < G * QCH * 32; i += blockDim.x) qs[i] = qf[i];
    __syncthreads();
    const int p0 = (blockIdx.y * 32 + warp) * 16;
    if (p0 >= T) return;
    const int g = lane >> 2, t4 = lane & 3, m0 = t4 * 2;
    const uint4* klo = Kc + ((size_t)kh * max_ctx + p0 + g) * (HD / 8) + t4;
    const uint4* khi = klo + 8 * (HD / 8);
    // A 1024-thread block leaves 64 registers per thread: keep one accumulator set per query
    // and stream the key chunks two at a time.
    float acc[MAXG][4];
    for (int q = 0; q < G; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.0f;
    for (int c = 0; c < QCH; c += 2) {
        const uint4 l0 = klo[4 * c], h0 = khi[4 * c];
        const uint4 l1 = klo[4 * c + 4], h1 = khi[4 * c + 4];
        for (int q = 0; q < G; ++q) {
            const uint4 x0 = qs[(q * QCH + c) * 32 + lane];
            const uint4 x1 = qs[(q * QCH + c + 1) * 32 + lane];
            mma_bf16(acc[q][0], acc[q][1], acc[q][2], acc[q][3], l0.x, h0.x, l0.y, h0.y, x0.x, x0.y);
            mma_bf16(acc[q][0], acc[q][1], acc[q][2], acc[q][3], l0.z, h0.z, l0.w, h0.w, x0.z, x0.w);
            mma_bf16(acc[q][0], acc[q][1], acc[q][2], acc[q][3], l1.x, h1.x, l1.y, h1.y, x1.x, x1.y);
            mma_bf16(acc[q][0], acc[q][1], acc[q][2], acc[q][3], l1.z, h1.z, l1.w, h1.w, x1.z, x1.w);
        }
    }
    for (int q = 0; q < G; ++q) {
        float* s0 = scores + ((size_t)(kh * G + q) * MAXB + m0) * max_ctx + p0 + g;
        float* s1 = s0 + max_ctx;
        s0[0] = acc[q][0] * scaling;
        s1[0] = acc[q][1] * scaling;
        s0[8] = acc[q][2] * scaling;
        s1[8] = acc[q][3] * scaling;
    }
}

// grid (kv heads * G, MAXB rows), 1024 threads: causal softmax of one query over positions
// [t0, pos0 + row], written as bf16 probabilities for the positions [0, 32 * ceil(T / 32)).
//   pfrag [nkv][G][max_ctx / 32][MAXB][32] bf16
extern "C" __global__ void attn_soft(const float* __restrict__ scores, u16* __restrict__ pfrag, int pos0,
                                     int t0, int nb, int T, int max_ctx, int G) {
    __shared__ float scratch[32];
    const int q = blockIdx.x, m = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kh = q / G, g = q % G;
    const int end = m < nb ? pos0 + m + 1 : 0;
    const int span = ((T + 31) >> 5) << 5;
    const float* s = scores + ((size_t)q * MAXB + m) * max_ctx;
    u16* pf = pfrag + (((size_t)kh * G + g) * (max_ctx >> 5)) * MAXB * 32 + m * 32;

    float mx = -INFINITY;
    for (int t = t0 + tid; t < end; t += blockDim.x) mx = fmaxf(mx, s[t]);
    mx = warp_max(mx);
    if (lane == 0) scratch[warp] = mx;
    __syncthreads();
    mx = scratch[0];
    for (int w = 1; w < 32; ++w) mx = fmaxf(mx, scratch[w]);
    __syncthreads();
    float sum = 0.0f;
    for (int t = t0 + tid; t < end; t += blockDim.x) sum += __expf(s[t] - mx);
    sum = block_sum(sum, scratch);
    const float inv = 1.0f / sum;
    for (int t = tid; t < span; t += blockDim.x) {
        const float pr = (t >= t0 && t < end) ? __expf(s[t] - mx) * inv : 0.0f;
        pf[(size_t)(t >> 5) * MAXB * 32 + (t & 31)] = f2bf(pr);
    }
}

// grid (kv heads, HD / 16), 1024 threads: a block owns 16 output dims of every head of the
// group; its warps take one 32-position chunk each per window of 1024 positions.
extern "C" __global__ void attn_mix(const uint4* __restrict__ Vt, const uint4* __restrict__ pfrag,
                                    const float* __restrict__ proj, u16* __restrict__ out, int T,
                                    int max_ctx, int ldp, int nh, int nkv) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint4* ws = (uint4*)smem_raw;            // [G][32 chunks][32 lanes]; later [1024][G][4] f32
    const int kh = blockIdx.x, d0 = blockIdx.y * 16;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int G = nh / nkv;
    const int g = lane >> 2, t4 = lane & 3, m0 = t4 * 2;
    const int nch = (T + 31) >> 5, nwin = (nch + 31) >> 5;
    const int cap = max_ctx >> 5;
    const uint4* pf = pfrag + (size_t)kh * G * cap * 32;
    const uint4* vlo = Vt + ((size_t)kh * HD + d0 + g) * (max_ctx >> 3) + t4;
    const uint4* vhi = vlo + (size_t)8 * (max_ctx >> 3);
    float acc[MAXG][4];
    for (int q = 0; q < G; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.0f;

    for (int w = 0; w < nwin; ++w) {
        for (int i = tid; i < G * 1024; i += blockDim.x) {
            const int q = i >> 10, r = i & 1023;
            ws[i] = pf[((size_t)q * cap + w * 32) * 32 + r];
        }
        __syncthreads();
        const int c = w * 32 + warp;
        if (c < nch) {
            const uint4 lo = vlo[4 * c], hi = vhi[4 * c];
            for (int q = 0; q < G; ++q) {
                const uint4 xb = ws[q * 1024 + warp * 32 + lane];
                mma_bf16(acc[q][0], acc[q][1], acc[q][2], acc[q][3], lo.x, hi.x, lo.y, hi.y, xb.x, xb.y);
                mma_bf16(acc[q][0], acc[q][1], acc[q][2], acc[q][3], lo.z, hi.z, lo.w, hi.w, xb.z, xb.w);
            }
        }
        __syncthreads();
    }

    float* red = (float*)smem_raw;
    for (int q = 0; q < G; ++q)
        for (int e = 0; e < 4; ++e) red[(tid * G + q) * 4 + e] = acc[q][e];
    __syncthreads();
    if (warp == 0) {
        for (int q = 0; q < G; ++q) {
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int w = 0; w < 32; ++w)
                for (int e = 0; e < 4; ++e) c[e] += red[((w * 32 + lane) * G + q) * 4 + e];
            const int head = kh * G + q;
            for (int e = 0; e < 4; ++e) {
                const int m = m0 + (e & 1), d = d0 + g + (e >> 1) * 8;
                const float gate = proj[(size_t)m * ldp + head * 2 * HD + HD + d];
                out[frag_index(m, head * HD + d)] = f2bf(c[e] * sigmoidf(gate));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Top-k
// ---------------------------------------------------------------------------------------
//
// One block (1024 threads) per row: the k largest logits in descending order, ties broken
// towards the lower token id. Each thread owns the tokens congruent to it and keeps its
// best remaining candidate; each round picks the block-wide best and only its owner rescans.
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

#define SCAN 16
// With `map`, the reported ids are map[index] (the draft head's slot -> token table).
extern "C" __global__ void topk(const float* __restrict__ logits, float* __restrict__ out_val,
                                int* __restrict__ out_idx, const int* __restrict__ map, int vocab, int k,
                                int ld_out) {
    __shared__ float wv[32];
    __shared__ int wi[32];
    __shared__ int winner;
    const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const int stride = blockDim.x;
    const float* lg = logits + (size_t)m * vocab;
    float last_v = INFINITY;
    int last_i = -1;
    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    bool rescan = true;
    for (int r = 0; r < k; ++r) {
        if (rescan) {
            best_v = -INFINITY;
            best_i = 0x7fffffff;
            for (int i0 = tid; i0 < vocab; i0 += SCAN * stride) {
                // Issue the loads of a group together, then rank them.
                float vals[SCAN];
                for (int u = 0; u < SCAN; ++u) {
                    const int i = i0 + u * stride;
                    vals[u] = i < vocab ? lg[i] : -INFINITY;
                }
                for (int u = 0; u < SCAN; ++u) {
                    const int i = i0 + u * stride;
                    const float v = vals[u];
                    // Only tokens after this thread's previous pick, in (value desc, id asc)
                    // order.
                    if (i >= vocab || better(v, i, last_v, last_i) || (v == last_v && i == last_i)) continue;
                    if (better(v, i, best_v, best_i)) {
                        best_v = v;
                        best_i = i;
                    }
                }
            }
            rescan = false;
        }
        float v = best_v;
        int idx = best_i;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (better(ov, oi, v, idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            wv[tid >> 5] = v;
            wi[tid >> 5] = idx;
        }
        __syncthreads();
        if (tid < 32) {
            v = wv[lane];
            idx = wi[lane];
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v, o);
                const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
                if (better(ov, oi, v, idx)) {
                    v = ov;
                    idx = oi;
                }
            }
            if (tid == 0) {
                out_val[(size_t)m * ld_out + r] = v;
                out_idx[(size_t)m * ld_out + r] = map != nullptr ? map[idx] : idx;
                winner = idx;
            }
        }
        __syncthreads();
        if (winner == best_i) {
            last_v = best_v;
            last_i = best_i;
            rescan = true;
        }
        __syncthreads();
    }
}

// Candidates for the top `k` of each row in one pass plus one filtered pass: the k-th best of
// the 1024 per-thread maxima is a lower bound on the k-th best logit, so every top-k token is
// "not worse" than it, and few others are. Row m of `out` is [count, 0, (value bits, id) x cap];
// a count above `cap` means the list is incomplete. Needs 1024 threads and k <= 1024.
extern "C" __global__ void topk_cand(const float* __restrict__ logits, int* __restrict__ out, int vocab, int k,
                                     int cap) {
    __shared__ float sv[1024];
    __shared__ int si[1024];
    __shared__ float thr_v;
    __shared__ int thr_i;
    __shared__ int count;
    const int m = blockIdx.x, tid = threadIdx.x;
    const int stride = blockDim.x;
    const float* lg = logits + (size_t)m * vocab;
    int* row = out + (size_t)m * (2 + 2 * cap);
    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    for (int i0 = tid; i0 < vocab; i0 += SCAN * stride) {
        float vals[SCAN];
        for (int u = 0; u < SCAN; ++u) {
            const int i = i0 + u * stride;
            vals[u] = i < vocab ? lg[i] : -INFINITY;
        }
        for (int u = 0; u < SCAN; ++u) {
            const int i = i0 + u * stride;
            if (i < vocab && better(vals[u], i, best_v, best_i)) {
                best_v = vals[u];
                best_i = i;
            }
        }
    }
    sv[tid] = best_v;
    si[tid] = best_i;
    if (tid == 0) count = 0;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < stride; ++j) rank += better(sv[j], si[j], best_v, best_i) ? 1 : 0;
    if (rank == k - 1) {
        thr_v = best_v;
        thr_i = best_i;
    }
    __syncthreads();
    const float tv = thr_v;
    const int ti = thr_i;
    for (int i0 = tid; i0 < vocab; i0 += SCAN * stride) {
        float vals[SCAN];
        for (int u = 0; u < SCAN; ++u) {
            const int i = i0 + u * stride;
            vals[u] = i < vocab ? lg[i] : -INFINITY;
        }
        for (int u = 0; u < SCAN; ++u) {
            const int i = i0 + u * stride;
            if (i >= vocab || better(tv, ti, vals[u], i)) continue;
            const int slot = atomicAdd(&count, 1);
            if (slot < cap) {
                row[2 + 2 * slot] = __float_as_int(vals[u]);
                row[3 + 2 * slot] = i;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        row[0] = count;
        row[1] = 0;
    }
}
