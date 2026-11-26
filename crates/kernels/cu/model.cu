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
// proj row layout: for each of the nh query heads [query(256) | gate(256)], then k for each
// kv head, then v for each kv head. Head dim is 256; RoPE rotates the first 64 dims.
#define HD 256
#define ROT 32

__device__ __forceinline__ float rope_apply(const float* v, int d, float pos, const float* __restrict__ inv_freq) {
    if (d >= 2 * ROT) return v[d];
    const int f = d < ROT ? d : d - ROT;
    float s, c;
    sincosf(pos * inv_freq[f], &s, &c);
    return d < ROT ? v[d] * c - v[d + ROT] * s : v[d] * c + v[d - ROT] * s;
}

// Writes this step's keys and values into the cache. grid (kv heads, rows), 256 threads.
extern "C" __global__ void attn_kv_write(const float* __restrict__ proj, u16* __restrict__ Kc,
                                         u16* __restrict__ Vc, const float* __restrict__ knorm1,
                                         const float* __restrict__ inv_freq, int pos0, int ldp,
                                         int nh, int nkv, int max_ctx, float eps) {
    __shared__ float tmp[HD];
    __shared__ float scratch[32];
    const int kh = blockIdx.x, i = blockIdx.y, d = threadIdx.x;
    const int pos = pos0 + i;
    if (pos >= max_ctx) return;
    const float* p = proj + (size_t)i * ldp + nh * 2 * HD;
    const float k = p[kh * HD + d];
    const float v = p[nkv * HD + kh * HD + d];
    const float ss = block_sum(k * k, scratch);
    tmp[d] = k * rsqrtf(ss / (float)HD + eps) * knorm1[d];
    __syncthreads();
    const size_t at = ((size_t)kh * max_ctx + pos) * HD + d;
    Kc[at] = f2bf(rope_apply(tmp, d, (float)pos, inv_freq));
    Vc[at] = f2bf(v);
}

// Attention for one (kv head, row): all query heads of the group share a pass over K and V.
// grid (kv heads, rows), 1024 threads. Positions [t0, pos0 + row] are attended, 1024 per
// pass with a running (online) softmax. Output goes to a fragment-layout buffer.
#define MAXG 8
#define APASS 1024
extern "C" __global__ void attn_step(const float* __restrict__ proj, const u16* __restrict__ Kc,
                                     const u16* __restrict__ Vc, const float* __restrict__ qnorm1,
                                     const float* __restrict__ inv_freq, u16* __restrict__ out,
                                     int pos0, int t0, int ldp, int nh, int nkv, int max_ctx, float eps) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* qsm = (float*)smem_raw;                 // [MAXG][HD] normalised, rotated queries
    float* sc = qsm + MAXG * HD;                   // [MAXG][APASS] weights of the current pass
    float* red = sc + MAXG * APASS;                // [32 warps][HD] partial outputs of one head
    float* wred = red + 32 * HD;                   // [MAXG][32]
    float* tmp = wred + MAXG * 32;                 // [MAXG][HD]

    const int kh = blockIdx.x, i = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int G = nh / nkv;
    const int pos = pos0 + i;
    const int T = pos + 1;
    const float* p = proj + (size_t)i * ldp;

    // Queries: norm over the head, then RoPE. Threads 0..255 own one dim of every head.
    float q[MAXG];
    if (tid < HD) {
        for (int g = 0; g < G; ++g) q[g] = p[(kh * G + g) * 2 * HD + tid];
        for (int g = 0; g < G; ++g) {
            const float s = warp_sum(q[g] * q[g]);
            if (lane == 0) wred[g * 32 + warp] = s;
        }
    }
    __syncthreads();
    if (tid < HD) {
        const float w1 = qnorm1[tid];
        for (int g = 0; g < G; ++g) {
            float s = 0.0f;
            for (int w = 0; w < 8; ++w) s += wred[g * 32 + w];
            tmp[g * HD + tid] = q[g] * rsqrtf(s / (float)HD + eps) * w1;
        }
    }
    __syncthreads();
    if (tid < HD)
        for (int g = 0; g < G; ++g) qsm[g * HD + tid] = rope_apply(tmp + g * HD, tid, (float)pos, inv_freq);
    __syncthreads();

    const uint4* Kh = (const uint4*)(Kc + (size_t)kh * max_ctx * HD);
    const uint4* Vh = (const uint4*)(Vc + (size_t)kh * max_ctx * HD);
    const float scaling = rsqrtf((float)HD);
    float run_max[MAXG], denom[MAXG], acc[MAXG];
    for (int g = 0; g < G; ++g) {
        run_max[g] = -INFINITY;
        denom[g] = 0.0f;
        acc[g] = 0.0f;
    }

    for (int base = t0; base < T; base += APASS) {
        // Scores: one position per thread.
        const int t = base + tid;
        float s[MAXG];
        for (int g = 0; g < G; ++g) s[g] = 0.0f;
        if (t < T) {
            const uint4* kr = Kh + (size_t)t * (HD / 8);
            for (int d8 = 0; d8 < HD / 8; d8 += 4) {
                const uint4 kk[4] = {kr[d8], kr[d8 + 1], kr[d8 + 2], kr[d8 + 3]};
                for (int u = 0; u < 4; ++u) {
                    const u32 w[4] = {kk[u].x, kk[u].y, kk[u].z, kk[u].w};
                    const int d0 = (d8 + u) * 8;
                    for (int e = 0; e < 4; ++e) {
                        const float k0 = bf2f((u16)(w[e] & 0xffffu));
                        const float k1 = bf2f((u16)(w[e] >> 16));
                        const int d = d0 + e * 2;
                        for (int g = 0; g < G; ++g) s[g] += qsm[g * HD + d] * k0 + qsm[g * HD + d + 1] * k1;
                    }
                }
            }
        }
        for (int g = 0; g < G; ++g) {
            s[g] = t < T ? s[g] * scaling : -INFINITY;
            const float m = warp_max(s[g]);
            if (lane == 0) wred[g * 32 + warp] = m;
        }
        __syncthreads();
        float scale[MAXG];
        for (int g = 0; g < G; ++g) {
            float m = run_max[g];
            for (int w = 0; w < 32; ++w) m = fmaxf(m, wred[g * 32 + w]);
            scale[g] = __expf(run_max[g] - m);     // exp(-inf) = 0 on the first pass
            run_max[g] = m;
            const float wgt = t < T ? __expf(s[g] - m) : 0.0f;
            sc[g * APASS + tid] = wgt;
            s[g] = warp_sum(wgt);
        }
        __syncthreads();
        if (lane == 0)
            for (int g = 0; g < G; ++g) wred[g * 32 + warp] = s[g];
        __syncthreads();
        for (int g = 0; g < G; ++g) {
            float l = 0.0f;
            for (int w = 0; w < 32; ++w) l += wred[g * 32 + w];
            denom[g] = denom[g] * scale[g] + l;
            acc[g] *= scale[g];
        }

        // Weighted values: lane = which eight dims, warp = which positions (t = warp mod 32).
        const int n = T - base < APASS ? T - base : APASS;
        float o[MAXG][8];
        for (int g = 0; g < G; ++g)
            for (int e = 0; e < 8; ++e) o[g][e] = 0.0f;
        for (int j = warp; j < n; j += 32) {
            const uint4 vv = Vh[(size_t)(base + j) * (HD / 8) + lane];
            const u32 w[4] = {vv.x, vv.y, vv.z, vv.w};
            float val[8];
            for (int e = 0; e < 4; ++e) {
                val[2 * e] = bf2f((u16)(w[e] & 0xffffu));
                val[2 * e + 1] = bf2f((u16)(w[e] >> 16));
            }
            for (int g = 0; g < G; ++g) {
                const float wgt = sc[g * APASS + j];
                for (int e = 0; e < 8; ++e) o[g][e] += wgt * val[e];
            }
        }
        for (int g = 0; g < G; ++g) {
            __syncthreads();
            for (int e = 0; e < 8; ++e) red[warp * HD + lane * 8 + e] = o[g][e];
            __syncthreads();
            if (tid < HD) {
                float sum = 0.0f;
                for (int w = 0; w < 32; ++w) sum += red[w * HD + tid];
                acc[g] += sum;
            }
        }
        __syncthreads();
    }

    if (tid < HD) {
        for (int g = 0; g < G; ++g) {
            const int head = kh * G + g;
            const float gate = p[head * 2 * HD + HD + tid];
            out[frag_index(i, head * HD + tid)] = f2bf(acc[g] / denom[g] * sigmoidf(gate));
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
extern "C" __global__ void topk(const float* __restrict__ logits, float* __restrict__ out_val,
                                int* __restrict__ out_idx, int vocab, int k, int ld_out) {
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
                out_idx[(size_t)m * ld_out + r] = idx;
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
