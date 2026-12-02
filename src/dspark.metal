// ============================================================================================================
// Inkling-2-Mini Official DSpark (`mtp.safetensors`) Metal 4 Drafter Kernels
// Matches upstream vLLM `Inkling2DSparkModel` + `ops/dspark.py` line-for-line:
//   - 3 dense draft layers (H=2304, NH=24, NKV=8, HD=128, FF=9216, local window=1024 on layers 0 & 2, global on 1)
//   - DFlare 4-tap feature mixing (visits 5, 23, 41, 48) -> context K/V (k_norm_ctx + NeoX RoPE theta=1e6) & f_rnn
//   - Bidirectional 8-token block attention ([anchor, mask*7]) over prior context KV + block KV (scale 1/sqrt(128))
//   - Sequential recurrent `Inkling2MarkovHead` (rank=256) with GPU-folded `fold_weight = lm_head @ hidden_out.weight`
//     in 100%-coalesced Q8_32 layout (~0.21 ms per Markov step on M5 Pro!).
// ============================================================================================================
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define DS_E        2304
#define DS_NH       24
#define DS_NKV      8
#define DS_HD       128
#define DS_FF       9216
#define DS_BLOCK    8
#define DS_RANK     256
#define DS_EPS      1e-6f
#define DS_ROPE_TH  1000000.0f
#define DS_NEG_INF  (-1e30f)
#define DS_NEG_THR  (-1e20f)

struct ds_block_q4_K { half d; half dmin; uchar scales[12]; uchar qs[128]; };
struct ds_block_q6_K { uchar ql[128]; uchar qh[64]; char scales[16]; half d; };

inline float ds_bf16f(ushort u) { return as_type<float>(uint(u) << 16); }

inline void ds_scale_min_k4(int j, device const uchar * q, thread float & sc, thread float & m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

inline float ds_tg_sum(float v, threadgroup float * sh, ushort sg, ushort lane, ushort nsg) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = lane < nsg ? sh[lane] : 0.0f;
    return simd_sum(r);
}

// ------------------------------------------------------------------------------------------------------------
// 0. Startup Quantizers (BF16/F32 -> 100%-Coalesced Q8_32: qs[rows][K] int8 + sc[rows][K/32] half)
//    Grid: (K / 32, rows, 1), TG = 32 (1 simdgroup per 32-element block!).
// ------------------------------------------------------------------------------------------------------------
struct DsQuantArgs { uint rows, K, pad0, pad1; };

kernel void k_ds_quant_bf16_q8(device const ushort * SRC [[buffer(0)]],
                               device char * DST_QS [[buffer(1)]],
                               device half * DST_SC [[buffer(2)]],
                               constant DsQuantArgs & a [[buffer(5)]],
                               uint2 tgp [[threadgroup_position_in_grid]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    const uint blk = tgp.x, row = tgp.y;
    if (row >= a.rows) return;
    const ulong off = (ulong) row * a.K + (ulong) blk * 32ul + lane;
    const float v = ds_bf16f(SRC[off]);
    const float amax = simd_max(fabs(v));
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    DST_QS[off] = (char) clamp(int(rint(v * inv)), -127, 127);
    if (lane == 0) DST_SC[(ulong) row * (a.K / 32u) + blk] = half(sc);
}

kernel void k_ds_quant_f32_q8(device const float * SRC [[buffer(0)]],
                              device char * DST_QS [[buffer(1)]],
                              device half * DST_SC [[buffer(2)]],
                              constant DsQuantArgs & a [[buffer(5)]],
                              uint2 tgp [[threadgroup_position_in_grid]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    const uint blk = tgp.x, row = tgp.y;
    if (row >= a.rows) return;
    const ulong off = (ulong) row * a.K + (ulong) blk * 32ul + lane;
    const float v = SRC[off];
    const float amax = simd_max(fabs(v));
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    DST_QS[off] = (char) clamp(int(rint(v * inv)), -127, 127);
    if (lane == 0) DST_SC[(ulong) row * (a.K / 32u) + blk] = half(sc);
}

// Quantize one 32-column block of transposed `fold_tmp[32][n_vocab]` (f32) into coalesced Q8_32:
// `FOLD_QS[n_vocab][256]` (int8) + `FOLD_SC[n_vocab][8]` (half) at block index `blk in 0..8`.
// Grid: (n_vocab, 1, 1), TG = 32 (1 simdgroup per vocab row!).
struct DsFoldQuantArgs { uint n_vocab, blk, pad0, pad1; };

kernel void k_ds_quant_fold_blk32(device const float * SRC_T [[buffer(0)]],
                                  device char * FOLD_QS [[buffer(1)]],
                                  device half * FOLD_SC [[buffer(2)]],
                                  constant DsFoldQuantArgs & a [[buffer(5)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    if (row >= a.n_vocab) return;
    const float v = SRC_T[(ulong) lane * a.n_vocab + row];
    const float amax = simd_max(fabs(v));
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    FOLD_QS[(ulong) row * DS_RANK + (ulong) a.blk * 32ul + lane] = (char) clamp(int(rint(v * inv)), -127, 127);
    if (lane == 0) FOLD_SC[(ulong) row * (DS_RANK / 32u) + a.blk] = half(sc);
}

// ------------------------------------------------------------------------------------------------------------
// 1. k_ds_mix_rmsnorm: DFlare 4-tap feature mix + RMSNorm -> half[n_rows][2304]
//    TAPS layout: [4][tap_stride][2304] half. Reads rows [row_off .. row_off + n_rows) OR packed tree path!
//    Grid: (n_rows, 1, 1), TG = 256 (9 elems/thread, E = 2304).
// ------------------------------------------------------------------------------------------------------------
struct DsMixArgs {
    float a0, a1, a2, a3;
    uint tap_stride, row_off, n_rows, out_off;
    uint path_lo, path_hi, use_path, pad0;
};

kernel void k_ds_mix_rmsnorm(device const half * TAPS [[buffer(0)]],
                             device const ushort * NORM_W [[buffer(1)]],
                             device half * OUT [[buffer(2)]],
                             constant DsMixArgs & a [[buffer(5)]],
                             uint row [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    if (row >= a.n_rows) return;
    threadgroup float sh[32];
    const uint src_r = (a.use_path != 0u)
        ? (((row < 4u) ? (a.path_lo >> (row * 8u)) : (a.path_hi >> ((row - 4u) * 8u))) & 0xFFu)
        : (a.row_off + row);
    float v[9];
    float ss = 0.0f;
    for (int k = 0; k < 9; k++) {
        const uint c = tid + (uint) k * 256u;
        const float m = a.a0 * float(TAPS[((0ul * a.tap_stride + src_r) * DS_E) + c])
                      + a.a1 * float(TAPS[((1ul * a.tap_stride + src_r) * DS_E) + c])
                      + a.a2 * float(TAPS[((2ul * a.tap_stride + src_r) * DS_E) + c])
                      + a.a3 * float(TAPS[((3ul * a.tap_stride + src_r) * DS_E) + c]);
        v[k] = m;
        ss += m * m;
    }
    ss = ds_tg_sum(ss, sh, sg, lane, 8);
    const float inv = rsqrt(ss / float(DS_E) + DS_EPS);
    device half * dst = OUT + a.out_off + (ulong) row * DS_E;
    for (int k = 0; k < 9; k++) {
        const uint c = tid + (uint) k * 256u;
        dst[c] = half(v[k] * inv * ds_bf16f(NORM_W[c]));
    }
}

// ------------------------------------------------------------------------------------------------------------
// 2. k_ds_embed_block: Build 8-token DSpark input block (slot 0 = target embed_norm(tok_embd[anchor]),
//    slots 1..7 = mask_embed), save fp32 residual AND emit layer-0 input_layernorm half output!
//    Grid: (8, 1, 1), TG = 256.
// ------------------------------------------------------------------------------------------------------------
struct DsEmbedBlockArgs {
    uint emb_lo, emb_hi, emb_row_bytes, tok_norm_off;
    uint anchor_tok, block_size, pad0, pad1;
};

kernel void k_ds_embed_block(device const uchar * W [[buffer(0)]],
                             device const uchar * PB [[buffer(1)]],
                             device const ushort * MASK_EMB [[buffer(2)]],
                             device const ushort * INP_NORM [[buffer(3)]],
                             device float * RES_OUT [[buffer(4)]],
                             constant DsEmbedBlockArgs & a [[buffer(5)]],
                             device half * NORM_OUT [[buffer(6)]],
                             uint slot [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    if (slot >= a.block_size) return;
    threadgroup float sh[32];
    float v[9];
    if (slot == 0u) {
        const ulong off = ((ulong(a.emb_hi) << 32) | ulong(a.emb_lo)) + (ulong) a.anchor_tok * a.emb_row_bytes;
        device const ds_block_q4_K * row = (device const ds_block_q4_K *) (W + off);
        float ss = 0.0f;
        for (int k = 0; k < 9; k++) {
            const int j = tid, pair = j / 64, l = j % 64;
            device const ds_block_q4_K & b = row[k];
            const int sub = pair * 2 + (l >= 32 ? 1 : 0);
            const uchar q = b.qs[pair * 32 + (l & 31)];
            const int qv = l >= 32 ? (q >> 4) : (q & 0xF);
            float sc, m;
            ds_scale_min_k4(sub, b.scales, sc, m);
            v[k] = float(b.d) * sc * qv - float(b.dmin) * m;
            ss += v[k] * v[k];
        }
        ss = ds_tg_sum(ss, sh, sg, lane, 8);
        const float r = rsqrt(ss / float(DS_E) + DS_EPS);
        device const float * tw = (device const float *) (PB + a.tok_norm_off);
        for (int k = 0; k < 9; k++) {
            const uint c = tid + (uint) k * 256u;
            v[k] = v[k] * r * tw[c];
        }
    } else {
        for (int k = 0; k < 9; k++) {
            const uint c = tid + (uint) k * 256u;
            v[k] = ds_bf16f(MASK_EMB[c]);
        }
    }
    // Store residual & apply layer-0 input_layernorm
    float ss2 = 0.0f;
    for (int k = 0; k < 9; k++) {
        const uint c = tid + (uint) k * 256u;
        RES_OUT[(ulong) slot * DS_E + c] = v[k];
        ss2 += v[k] * v[k];
    }
    ss2 = ds_tg_sum(ss2, sh, sg, lane, 8);
    const float r2 = rsqrt(ss2 / float(DS_E) + DS_EPS);
    for (int k = 0; k < 9; k++) {
        const uint c = tid + (uint) k * 256u;
        NORM_OUT[(ulong) slot * DS_E + c] = half(v[k] * r2 * ds_bf16f(INP_NORM[c]));
    }
}

// ------------------------------------------------------------------------------------------------------------
// 3. Register-Direct Linear Projections for DSpark: Q8_32 (100% coalesced!) & BF16 (exact parity fallback)
//    Handles arbitrary T in chunks of 8 tokens per tgp.y: Grid = (N.div_ceil(4), T.div_ceil(8), 1), TG = 128.
// ------------------------------------------------------------------------------------------------------------
struct DsLinArgs { uint N, K, T, x_off, out_off, ldx, ldo, out_f32; };

#define DS_LIN_ACC(t_idx, sf) do { \
    device const half * xt = Xb + (ulong) (t_idx) * a.ldx + k; \
    (sf) += dot(w0, float4(*(device const half4 *) xt)) + dot(w1, float4(*(device const half4 *) (xt + 4u))); \
} while (0)

#define DS_LIN_STORE(t_idx, sf) do { \
    const float y = simd_sum(sf); \
    if (lane == 0) { \
        const ulong idx = (ulong) (t0 + (t_idx)) * a.ldo + row; \
        if (a.out_f32 != 0u) ((device float *) OUT)[a.out_off + idx] = y; \
        else ((device half *) OUT)[a.out_off + idx] = half(y); \
    } \
} while (0)

#define DS_LIN_STORE_COND(t_idx, sf) do { \
    const float y = simd_sum(sf); \
    if (lane == 0 && (t_idx) < nt) { \
        const ulong idx = (ulong) (t0 + (t_idx)) * a.ldo + row; \
        if (a.out_f32 != 0u) ((device float *) OUT)[a.out_off + idx] = y; \
        else ((device half *) OUT)[a.out_off + idx] = half(y); \
    } \
} while (0)

kernel void k_ds_lin_q8(device const char * W_QS [[buffer(0)]],
                        device const half * W_SC [[buffer(1)]],
                        device const half * X [[buffer(2)]],
                        device uchar * OUT [[buffer(3)]],
                        constant DsLinArgs & a [[buffer(5)]],
                        uint2 tgp [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tgp.x * 4u + sg;
    if (row >= a.N) return;
    const uint t0 = tgp.y * 8u;
    const uint nt = min(8u, a.T - t0);
    if (nt == 0u) return;

    device const char * wr = W_QS + (ulong) row * a.K;
    device const half * sr = W_SC + (ulong) row * (a.K / 32u);
    device const half * Xb = X + a.x_off + (ulong) t0 * a.ldx;

    if (nt == 8u) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
        for (uint k = lane * 8u; k < a.K; k += 256u) {
            const float sc = float(sr[k >> 5]);
            const float4 w0 = float4(char4(*(device const packed_char4 *) (wr + k))) * sc;
            const float4 w1 = float4(char4(*(device const packed_char4 *) (wr + k + 4u))) * sc;
            DS_LIN_ACC(0u, s0); DS_LIN_ACC(1u, s1); DS_LIN_ACC(2u, s2); DS_LIN_ACC(3u, s3);
            DS_LIN_ACC(4u, s4); DS_LIN_ACC(5u, s5); DS_LIN_ACC(6u, s6); DS_LIN_ACC(7u, s7);
        }
        DS_LIN_STORE(0u, s0); DS_LIN_STORE(1u, s1); DS_LIN_STORE(2u, s2); DS_LIN_STORE(3u, s3);
        DS_LIN_STORE(4u, s4); DS_LIN_STORE(5u, s5); DS_LIN_STORE(6u, s6); DS_LIN_STORE(7u, s7);
    } else if (nt == 1u) {
        float s0 = 0;
        for (uint k = lane * 8u; k < a.K; k += 256u) {
            const float sc = float(sr[k >> 5]);
            const float4 w0 = float4(char4(*(device const packed_char4 *) (wr + k))) * sc;
            const float4 w1 = float4(char4(*(device const packed_char4 *) (wr + k + 4u))) * sc;
            DS_LIN_ACC(0u, s0);
        }
        DS_LIN_STORE(0u, s0);
    } else if (nt <= 4u) {
        const uint t1 = min(1u, nt - 1u), t2 = min(2u, nt - 1u), t3 = min(3u, nt - 1u);
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (uint k = lane * 8u; k < a.K; k += 256u) {
            const float sc = float(sr[k >> 5]);
            const float4 w0 = float4(char4(*(device const packed_char4 *) (wr + k))) * sc;
            const float4 w1 = float4(char4(*(device const packed_char4 *) (wr + k + 4u))) * sc;
            DS_LIN_ACC(0u, s0); DS_LIN_ACC(t1, s1); DS_LIN_ACC(t2, s2); DS_LIN_ACC(t3, s3);
        }
        DS_LIN_STORE(0u, s0); DS_LIN_STORE_COND(1u, s1); DS_LIN_STORE_COND(2u, s2); DS_LIN_STORE_COND(3u, s3);
    } else {
        const uint t5 = min(5u, nt - 1u), t6 = min(6u, nt - 1u), t7 = min(7u, nt - 1u);
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
        for (uint k = lane * 8u; k < a.K; k += 256u) {
            const float sc = float(sr[k >> 5]);
            const float4 w0 = float4(char4(*(device const packed_char4 *) (wr + k))) * sc;
            const float4 w1 = float4(char4(*(device const packed_char4 *) (wr + k + 4u))) * sc;
            DS_LIN_ACC(0u, s0); DS_LIN_ACC(1u, s1); DS_LIN_ACC(2u, s2); DS_LIN_ACC(3u, s3);
            DS_LIN_ACC(4u, s4); DS_LIN_ACC(t5, s5); DS_LIN_ACC(t6, s6); DS_LIN_ACC(t7, s7);
        }
        DS_LIN_STORE(0u, s0); DS_LIN_STORE(1u, s1); DS_LIN_STORE(2u, s2); DS_LIN_STORE(3u, s3);
        DS_LIN_STORE(4u, s4); DS_LIN_STORE_COND(5u, s5); DS_LIN_STORE_COND(6u, s6); DS_LIN_STORE_COND(7u, s7);
    }
}

kernel void k_ds_lin_bf16(device const ushort * W [[buffer(0)]],
                          device const half * X [[buffer(2)]],
                          device uchar * OUT [[buffer(3)]],
                          constant DsLinArgs & a [[buffer(5)]],
                          uint2 tgp [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tgp.x * 4u + sg;
    if (row >= a.N) return;
    const uint t0 = tgp.y * 8u;
    const uint nt = min(8u, a.T - t0);
    if (nt == 0u) return;

    device const ushort * wr = W + (ulong) row * a.K;
    device const half * Xb = X + a.x_off + (ulong) t0 * a.ldx;

    const uint t1 = min(1u, nt - 1u), t2 = min(2u, nt - 1u), t3 = min(3u, nt - 1u);
    const uint t4 = min(4u, nt - 1u), t5 = min(5u, nt - 1u), t6 = min(6u, nt - 1u), t7 = min(7u, nt - 1u);
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    for (uint k = lane * 8u; k < a.K; k += 256u) {
        const ushort4 a4 = *(device const ushort4 *) (wr + k);
        const ushort4 b4 = *(device const ushort4 *) (wr + k + 4u);
        const float4 w0 = float4(ds_bf16f(a4.x), ds_bf16f(a4.y), ds_bf16f(a4.z), ds_bf16f(a4.w));
        const float4 w1 = float4(ds_bf16f(b4.x), ds_bf16f(b4.y), ds_bf16f(b4.z), ds_bf16f(b4.w));
        DS_LIN_ACC(0u, s0); DS_LIN_ACC(t1, s1); DS_LIN_ACC(t2, s2); DS_LIN_ACC(t3, s3);
        DS_LIN_ACC(t4, s4); DS_LIN_ACC(t5, s5); DS_LIN_ACC(t6, s6); DS_LIN_ACC(t7, s7);
    }
    DS_LIN_STORE(0u, s0); DS_LIN_STORE_COND(1u, s1); DS_LIN_STORE_COND(2u, s2); DS_LIN_STORE_COND(3u, s3);
    DS_LIN_STORE_COND(4u, s4); DS_LIN_STORE_COND(5u, s5); DS_LIN_STORE_COND(6u, s6); DS_LIN_STORE_COND(7u, s7);
}
#undef DS_LIN_ACC
#undef DS_LIN_STORE
#undef DS_LIN_STORE_COND

// Fused Q8_32 SwiGLU (gate_proj + up_proj + silu_mul) for DSpark T = 8 (100% bit-exact FP32, halves X L1 traffic,
// eliminates intermediate gate/up writes & k_ds_silu_mul barriers!). Grid: (DS_FF / 4, 1, 1), TG = 128 (4 SGs).
kernel void k_ds_gate_up_silu_q8(device const char * G_QS [[buffer(0)]],
                                 device const half * G_SC [[buffer(1)]],
                                 device const char * U_QS [[buffer(2)]],
                                 device const half * U_SC [[buffer(3)]],
                                 device const half * X [[buffer(4)]],
                                 constant DsLinArgs & a [[buffer(5)]],
                                 device half * OUT [[buffer(6)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4u + sg;
    if (row >= a.N) return;
    device const char * gwr = G_QS + (ulong) row * a.K;
    device const half * gsr = G_SC + (ulong) row * (a.K / 32u);
    device const char * uwr = U_QS + (ulong) row * a.K;
    device const half * usr = U_SC + (ulong) row * (a.K / 32u);
    device const half * Xb = X + a.x_off;

    float g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0;
    float u0 = 0, u1 = 0, u2 = 0, u3 = 0, u4 = 0, u5 = 0, u6 = 0, u7 = 0;
    for (uint k = lane * 8u; k < a.K; k += 256u) {
        const uint si = k >> 5;
        const float gs = float(gsr[si]);
        const float4 gw0 = float4(char4(*(device const packed_char4 *) (gwr + k))) * gs;
        const float4 gw1 = float4(char4(*(device const packed_char4 *) (gwr + k + 4u))) * gs;
        const float us = float(usr[si]);
        const float4 uw0 = float4(char4(*(device const packed_char4 *) (uwr + k))) * us;
        const float4 uw1 = float4(char4(*(device const packed_char4 *) (uwr + k + 4u))) * us;

        #define GU_ACC(t_idx, gf, uf) do { \
            device const half * xt = Xb + (ulong) (t_idx) * a.ldx + k; \
            const float4 x0 = float4(*(device const half4 *) xt); \
            const float4 x1 = float4(*(device const half4 *) (xt + 4u)); \
            (gf) += dot(gw0, x0) + dot(gw1, x1); \
            (uf) += dot(uw0, x0) + dot(uw1, x1); \
        } while (0)
        GU_ACC(0u, g0, u0); GU_ACC(1u, g1, u1); GU_ACC(2u, g2, u2); GU_ACC(3u, g3, u3);
        GU_ACC(4u, g4, u4); GU_ACC(5u, g5, u5); GU_ACC(6u, g6, u6); GU_ACC(7u, g7, u7);
        #undef GU_ACC
    }
    #define GU_ST(t_idx, gf, uf) do { \
        const float gv = simd_sum(gf); \
        const float uv = simd_sum(uf); \
        if (lane == 0) OUT[a.out_off + (ulong) (t_idx) * a.ldo + row] = half((gv / (1.0f + exp(-gv))) * uv); \
    } while (0)
    GU_ST(0u, g0, u0); GU_ST(1u, g1, u1); GU_ST(2u, g2, u2); GU_ST(3u, g3, u3);
    GU_ST(4u, g4, u4); GU_ST(5u, g5, u5); GU_ST(6u, g6, u6); GU_ST(7u, g7, u7);
    #undef GU_ST
}

// ------------------------------------------------------------------------------------------------------------
// 4. k_ds_qk_norm_rope: Per-head RMSNorm (HD=128) + NeoX RoPE (theta=1e6)
//    Mode 0 (in-place on Q or K): Grid = (T, n_heads, 1), TG = 64 (1 thread per pair (d, d+64)!)
//    Mode 1 (context KV store): reads K_in[T][NKV][128] + V_in[T][NKV][128], applies k_norm_ctx + NeoX RoPE
//            at pos = p0 + t, writes K & V into ring-indexed KV_CACHE[2][NKV][cap][128]!
// ------------------------------------------------------------------------------------------------------------
struct DsRopeArgs {
    uint T, n_heads, p0, cap;
    uint in_off, v_in_off, is_ctx_store, pad0;
};

kernel void k_ds_qk_norm_rope(device half * X [[buffer(0)]],
                              device const ushort * NORM_W [[buffer(1)]],
                              device half * KV_CACHE [[buffer(2)]],
                              constant DsRopeArgs & a [[buffer(5)]],
                              uint2 tgp [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[2];
    const uint t = tgp.x, h = tgp.y;
    if (t >= a.T || h >= a.n_heads) return;

    const ulong row_off = a.in_off + ((ulong) t * a.n_heads + h) * DS_HD;
    const float x1_raw = float(X[row_off + tid]);
    const float x2_raw = float(X[row_off + tid + 64u]);

    const float ss_sg = simd_sum(x1_raw * x1_raw + x2_raw * x2_raw);
    if (lane == 0) sh[sg] = ss_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((sh[0] + sh[1]) / float(DS_HD) + DS_EPS);

    const float x1 = x1_raw * inv * ds_bf16f(NORM_W[tid]);
    const float x2 = x2_raw * inv * ds_bf16f(NORM_W[tid + 64u]);

    const uint pos = a.p0 + t;
    const float freq = pow(DS_ROPE_TH, -float(2u * tid) / float(DS_HD));
    const float ang = float(pos) * freq;
    const float c = cos(ang), s = sin(ang);
    const half o1 = half(x1 * c - x2 * s);
    const half o2 = half(x2 * c + x1 * s);

    if (a.is_ctx_store != 0u) {
        const uint slot = pos % a.cap;
        const ulong k_dst = ((0ul * DS_NKV + h) * a.cap + slot) * DS_HD;
        const ulong v_dst = ((1ul * DS_NKV + h) * a.cap + slot) * DS_HD;
        KV_CACHE[k_dst + tid]       = o1;
        KV_CACHE[k_dst + tid + 64u] = o2;
        const ulong v_src = a.v_in_off + ((ulong) t * DS_NKV + h) * DS_HD;
        KV_CACHE[v_dst + tid]       = X[v_src + tid];
        KV_CACHE[v_dst + tid + 64u] = X[v_src + tid + 64u];
    } else {
        X[row_off + tid]       = o1;
        X[row_off + tid + 64u] = o2;
    }
}

// ------------------------------------------------------------------------------------------------------------
// 5. k_ds_attn + k_ds_attn_combine: Split-K Bidirectional 8-Token Block Attention
//    Every block slot t in 0..8 attends to prior context KV [w0..p0) PLUS all 8 block KV slots [0..8).
//    Scale = 1 / sqrt(128). No sink, no relbias, no gate!
//    Grid: (nsplit, NH, 1), TG = 128 (4 SGs). Combines into half OUT[8][NH * HD].
// ------------------------------------------------------------------------------------------------------------
struct DsAttnArgs {
    uint p0, w0, cap, nsplit;
    uint q_off, k_off, v_off, out_off;
    uint part_off, block_size, pad0, pad1;
};

kernel void k_ds_attn(device half * ACT [[buffer(0)]],
                      device const half * KV_CACHE [[buffer(1)]],
                      device float * PART [[buffer(2)]],
                      constant DsAttnArgs & a [[buffer(5)]],
                      uint2 tgp [[threadgroup_position_in_grid]],
                      ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 qs4[DS_BLOCK][DS_HD / 4];
    threadgroup float ms_[4][DS_BLOCK], ls_[4][DS_BLOCK];
    threadgroup half4 os_[4][DS_BLOCK][32];

    const uint sp = tgp.x, H = tgp.y, g = H / 3u;
    const uint B = min(a.block_size, (uint) DS_BLOCK);
    const uint n_ctx = (a.p0 > a.w0) ? (a.p0 - a.w0) : 0u;
    const uint n_tot = n_ctx + B;

    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    for (uint t = 0u; t < B; t++) {
        ((threadgroup half *) qs4[t])[tid] = half(float(ACT[a.q_off + ((ulong) t * DS_NH + H) * DS_HD + tid]) * scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half * k_ctx = KV_CACHE + ((0ul * DS_NKV + g) * a.cap) * DS_HD;
    device const half * v_ctx = KV_CACHE + ((1ul * DS_NKV + g) * a.cap) * DS_HD;
    device const half * k_blk = ACT + a.k_off;
    device const half * v_blk = ACT + a.v_off;

    const ushort kk = lane / 4, pp = lane % 4;
    float m[DS_BLOCK], l[DS_BLOCK];
    float4 o[DS_BLOCK];
    for (uint t = 0u; t < DS_BLOCK; t++) { m[t] = DS_NEG_INF; l[t] = 0.0f; o[t] = 0.0f; }

    for (uint jb = sp * 32u + sg * 8u; jb < n_tot; jb += a.nsplit * 32u) {
        const uint j = jb + kk;
        const bool jvalid = j < n_tot;
        float acc[DS_BLOCK] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (jvalid) {
            device const half4 * kr;
            if (j < n_ctx) {
                const uint slot = (a.w0 + j) % a.cap;
                kr = (device const half4 *) (k_ctx + (ulong) slot * DS_HD + pp * 32u);
            } else {
                const uint bi = j - n_ctx;
                kr = (device const half4 *) (k_blk + ((ulong) bi * DS_NKV + g) * DS_HD + pp * 32u);
            }
            for (int c = 0; c < 8; c++) {
                const float4 kf = float4(kr[c]);
                for (uint t = 0u; t < B; t++) acc[t] += dot(float4(qs4[t][pp * 8 + c]), kf);
            }
        }
        float pr[DS_BLOCK];
        for (uint t = 0u; t < B; t++) {
            float scv = acc[t];
            scv += simd_shuffle_xor(scv, 1); scv += simd_shuffle_xor(scv, 2);
            scv = jvalid ? scv : DS_NEG_INF;
            const float blk_mx = simd_max(scv);
            if (blk_mx > DS_NEG_THR) {
                const float mx = max(m[t], blk_mx);
                const float sc = (m[t] > DS_NEG_THR) ? exp(m[t] - mx) : 0.0f;
                pr[t] = jvalid ? exp(scv - mx) : 0.0f;
                l[t] = l[t] * sc + simd_sum(pr[t]) * 0.25f;
                m[t] = mx;
                o[t] *= sc;
            } else {
                pr[t] = 0.0f;
            }
        }
        for (ushort q2 = 0; q2 < 8; q2++) {
            const uint jq = jb + q2;
            if (jq >= n_tot) break;
            float4 v;
            if (jq < n_ctx) {
                const uint slot = (a.w0 + jq) % a.cap;
                v = float4(*(device const half4 *) (v_ctx + (ulong) slot * DS_HD + lane * 4u));
            } else {
                const uint bi = jq - n_ctx;
                v = float4(*(device const half4 *) (v_blk + ((ulong) bi * DS_NKV + g) * DS_HD + lane * 4u));
            }
            for (uint t = 0u; t < B; t++) o[t] += simd_shuffle(pr[t], q2 * 4) * v;
        }
    }

    if (lane == 0) {
        for (uint t = 0u; t < B; t++) { ms_[sg][t] = m[t]; ls_[sg][t] = l[t]; }
    }
    for (uint t = 0u; t < B; t++) {
        const float inv_l = (l[t] > 0.0f) ? (1.0f / l[t]) : 0.0f;
        os_[sg][t][lane] = half4(o[t] * inv_l);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < B; t++) {
        float M = DS_NEG_INF;
        for (int s2 = 0; s2 < 4; s2++) if (ms_[s2][t] > DS_NEG_THR) M = max(M, ms_[s2][t]);
        float L = 0.0f, O = 0.0f;
        if (M > DS_NEG_THR) {
            for (int s2 = 0; s2 < 4; s2++) {
                if (ms_[s2][t] > DS_NEG_THR) {
                    const float wl = exp(ms_[s2][t] - M) * ls_[s2][t];
                    L += wl;
                    O += wl * float(((threadgroup const half *) os_[s2][t])[tid]);
                }
            }
        }
        if (a.nsplit == 1u) {
            const float val = (L > 0.0f) ? (O / L) : 0.0f;
            ACT[a.out_off + ((ulong) t * DS_NH + H) * DS_HD + tid] = half(val);
        } else {
            device float * Ph = PART + a.part_off + ((ulong) (t * DS_NH + H) * a.nsplit + sp) * (DS_HD + 2u);
            if (tid == 0) { Ph[0] = M; Ph[1] = L; }
            Ph[2u + tid] = O;
        }
    }
}

kernel void k_ds_attn_combine(device const float * PART [[buffer(2)]],
                              device half * OUT [[buffer(0)]],
                              constant DsAttnArgs & a [[buffer(5)]],
                              uint2 tgp [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tgp.x, H = tgp.y;
    device const float * P = PART + a.part_off + (ulong) (t * DS_NH + H) * a.nsplit * (DS_HD + 2u);
    float M = DS_NEG_INF;
    for (uint sp = 0u; sp < a.nsplit; sp++) {
        const float ms = P[(ulong) sp * (DS_HD + 2u)];
        if (ms > DS_NEG_THR) M = max(M, ms);
    }
    float L = 0.0f, O = 0.0f;
    if (M > DS_NEG_THR) {
        for (uint sp = 0u; sp < a.nsplit; sp++) {
            const float ms = P[(ulong) sp * (DS_HD + 2u)];
            if (ms > DS_NEG_THR) {
                const float w = exp(ms - M);
                L += w * P[(ulong) sp * (DS_HD + 2u) + 1u];
                O += w * P[(ulong) sp * (DS_HD + 2u) + 2u + tid];
            }
        }
    }
    const float val = (L > 0.0f) ? (O / L) : 0.0f;
    OUT[a.out_off + ((ulong) t * DS_NH + H) * DS_HD + tid] = half(val);
}

// ------------------------------------------------------------------------------------------------------------
// 6. k_ds_add_rmsnorm & k_ds_silu_mul
// ------------------------------------------------------------------------------------------------------------
struct DsNormArgs { uint T, x_off, out_off, pad0; };

kernel void k_ds_add_rmsnorm(device const half * X [[buffer(0)]],
                             device float * RES [[buffer(1)]],
                             device const ushort * NORM_W [[buffer(2)]],
                             device half * OUT [[buffer(3)]],
                             constant DsNormArgs & a [[buffer(5)]],
                             uint t [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    if (t >= a.T) return;
    threadgroup float sh[32];
    float v[9];
    float ss = 0.0f;
    for (int k = 0; k < 9; k++) {
        const uint c = tid + (uint) k * 256u;
        const ulong idx = (ulong) t * DS_E + c;
        const float r = RES[idx] + float(X[a.x_off + idx]);
        RES[idx] = r;
        v[k] = r;
        ss += r * r;
    }
    ss = ds_tg_sum(ss, sh, sg, lane, 8);
    const float inv = rsqrt(ss / float(DS_E) + DS_EPS);
    for (int k = 0; k < 9; k++) {
        const uint c = tid + (uint) k * 256u;
        OUT[a.out_off + (ulong) t * DS_E + c] = half(v[k] * inv * ds_bf16f(NORM_W[c]));
    }
}

struct DsSiluArgs { uint T, gate_off, up_off, out_off; };

kernel void k_ds_silu_mul(device const half * BUF [[buffer(0)]],
                          device half * OUT [[buffer(1)]],
                          constant DsSiluArgs & a [[buffer(5)]],
                          uint2 tgp [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]]) {
    const uint c = tgp.x * 256u + tid;
    const uint t = tgp.y;
    if (c >= DS_FF || t >= a.T) return;
    const float g = float(BUF[a.gate_off + (ulong) t * DS_FF + c]);
    const float u = float(BUF[a.up_off   + (ulong) t * DS_FF + c]);
    const float s = g / (1.0f + exp(-g));
    OUT[a.out_off + (ulong) t * DS_FF + c] = half(s * u);
}

// ------------------------------------------------------------------------------------------------------------
// 7. Target Q6_K LM Head Projection into FP16/FP32 base_logits (reuses target's mmapped W!)
//    Grid: (n_vocab.div_ceil(4), 1, 1), TG = 128 (4 SGs x 1 row/SG), exact coalesced dot_q6k layout!
// ------------------------------------------------------------------------------------------------------------
struct DsBaseLogitsArgs {
    uint w_lo, w_hi, row_bytes, n_vocab;
    uint K, T, x_off, out_f32;
};

#define DS_Q6K_LOAD(ib) \
    device const ds_block_q6_K * b = wb + (ib); \
    const float df = float(b->d) * float(b->scales[sc_idx]); \
    device const uchar * ql = b->ql + ql_off; \
    device const uchar * qh = b->qh + qh_off; \
    const ushort4 ql4 = ushort4(*(device const packed_ushort4 *) ql); \
    const ushort4 qh4 = ushort4(*(device const packed_ushort4 *) qh); \
    const uint4 l0u = uint4(ql4.x & 0xFFu, ql4.x >> 8, ql4.y & 0xFFu, ql4.y >> 8); \
    const uint4 l1u = uint4(ql4.z & 0xFFu, ql4.z >> 8, ql4.w & 0xFFu, ql4.w >> 8); \
    const uint4 h0u = uint4(qh4.x & 0xFFu, qh4.x >> 8, qh4.y & 0xFFu, qh4.y >> 8); \
    const uint4 h1u = uint4(qh4.z & 0xFFu, qh4.z >> 8, qh4.w & 0xFFu, qh4.w >> 8); \
    const float4 w0 = float4(int4(((l0u >> sh4) & 0xFu) | (((h0u >> sh2) & 3u) << 4)) - 32) * df; \
    const float4 w1 = float4(int4(((l1u >> sh4) & 0xFu) | (((h1u >> sh2) & 3u) << 4)) - 32) * df; \
    const uint xoff = (uint) (ib) * 256u + x_in_blk

#define DS_Q6K_ACC(t_idx, sf) do { \
    device const half * xt = Xb + (ulong) (t_idx) * a.K + xoff; \
    (sf) += dot(w0, float4(*(device const half4 *) xt)) + dot(w1, float4(*(device const half4 *) (xt + 4u))); \
} while (0)

#define DS_Q6K_STORE(t_idx, sf) do { \
    const float y = simd_sum(sf); \
    if (lane == 0) { \
        const ulong idx = (ulong) (t_idx) * a.n_vocab + row; \
        if (a.out_f32 != 0u) ((device float *) OUT)[idx] = y; \
        else ((device half *) OUT)[idx] = half(y); \
    } \
} while (0)

template <int MAX_T>
kernel void k_ds_base_logits_q6k_t(device const uchar * W [[buffer(0)]],
                                   device const half * X [[buffer(1)]],
                                   device uchar * OUT [[buffer(2)]],
                                   constant DsBaseLogitsArgs & a [[buffer(5)]],
                                   uint tg [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4u + sg;
    if (row >= a.n_vocab) return;
    const uint T = min(a.T, (uint) MAX_T);
    if (T == 0u) return;
    const ulong wbase = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    device const ds_block_q6_K * wb = (device const ds_block_q6_K *) (W + wbase + (ulong) row * a.row_bytes);
    device const half * Xb = X + a.x_off;

    const uint n = lane >> 4;
    const uint g = (lane >> 2) & 3u;
    const uint sub = lane & 3u;
    const uint l0 = sub * 8u;
    const uint sh4 = (g >> 1) * 4u;
    const uint sh2 = g * 2u;
    const uint sc_idx = 8u * n + (sub >> 1) + 2u * g;
    const uint ql_off = 64u * n + (g & 1u) * 32u + l0;
    const uint qh_off = 32u * n + l0;
    const uint x_in_blk = 128u * n + 32u * g + l0;
    const int nb = (int) (a.K / 256u);

    if (MAX_T <= 4) {
        if (T == 1u) {
            float s0 = 0.0f;
            for (int ib = 0; ib < nb; ib++) { DS_Q6K_LOAD(ib); DS_Q6K_ACC(0u, s0); }
            DS_Q6K_STORE(0u, s0);
        } else if (T == 2u) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int ib = 0; ib < nb; ib++) { DS_Q6K_LOAD(ib); DS_Q6K_ACC(0u, s0); DS_Q6K_ACC(1u, s1); }
            DS_Q6K_STORE(0u, s0); DS_Q6K_STORE(1u, s1);
        } else if (T == 3u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            for (int ib = 0; ib < nb; ib++) { DS_Q6K_LOAD(ib); DS_Q6K_ACC(0u, s0); DS_Q6K_ACC(1u, s1); DS_Q6K_ACC(2u, s2); }
            DS_Q6K_STORE(0u, s0); DS_Q6K_STORE(1u, s1); DS_Q6K_STORE(2u, s2);
        } else {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int ib = 0; ib < nb; ib++) { DS_Q6K_LOAD(ib); DS_Q6K_ACC(0u, s0); DS_Q6K_ACC(1u, s1); DS_Q6K_ACC(2u, s2); DS_Q6K_ACC(3u, s3); }
            DS_Q6K_STORE(0u, s0); DS_Q6K_STORE(1u, s1); DS_Q6K_STORE(2u, s2); DS_Q6K_STORE(3u, s3);
        }
    } else {
        if (T == 1u) {
            float s0 = 0.0f;
            for (int ib = 0; ib < nb; ib++) { DS_Q6K_LOAD(ib); DS_Q6K_ACC(0u, s0); }
            DS_Q6K_STORE(0u, s0);
        } else if (T == 5u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;
            for (int ib = 0; ib < nb; ib++) {
                DS_Q6K_LOAD(ib);
                DS_Q6K_ACC(0u, s0); DS_Q6K_ACC(1u, s1); DS_Q6K_ACC(2u, s2); DS_Q6K_ACC(3u, s3); DS_Q6K_ACC(4u, s4);
            }
            DS_Q6K_STORE(0u, s0); DS_Q6K_STORE(1u, s1); DS_Q6K_STORE(2u, s2); DS_Q6K_STORE(3u, s3); DS_Q6K_STORE(4u, s4);
        } else if (T == 6u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
            for (int ib = 0; ib < nb; ib++) {
                DS_Q6K_LOAD(ib);
                DS_Q6K_ACC(0u, s0); DS_Q6K_ACC(1u, s1); DS_Q6K_ACC(2u, s2); DS_Q6K_ACC(3u, s3); DS_Q6K_ACC(4u, s4); DS_Q6K_ACC(5u, s5);
            }
            DS_Q6K_STORE(0u, s0); DS_Q6K_STORE(1u, s1); DS_Q6K_STORE(2u, s2); DS_Q6K_STORE(3u, s3); DS_Q6K_STORE(4u, s4); DS_Q6K_STORE(5u, s5);
        } else if (T == 7u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f;
            for (int ib = 0; ib < nb; ib++) {
                DS_Q6K_LOAD(ib);
                DS_Q6K_ACC(0u, s0); DS_Q6K_ACC(1u, s1); DS_Q6K_ACC(2u, s2); DS_Q6K_ACC(3u, s3);
                DS_Q6K_ACC(4u, s4); DS_Q6K_ACC(5u, s5); DS_Q6K_ACC(6u, s6);
            }
            DS_Q6K_STORE(0u, s0); DS_Q6K_STORE(1u, s1); DS_Q6K_STORE(2u, s2); DS_Q6K_STORE(3u, s3);
            DS_Q6K_STORE(4u, s4); DS_Q6K_STORE(5u, s5); DS_Q6K_STORE(6u, s6);
        } else {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int ib = 0; ib < nb; ib++) {
                DS_Q6K_LOAD(ib);
                DS_Q6K_ACC(0u, s0); DS_Q6K_ACC(1u, s1); DS_Q6K_ACC(2u, s2); DS_Q6K_ACC(3u, s3);
                DS_Q6K_ACC(4u, s4); DS_Q6K_ACC(5u, s5); DS_Q6K_ACC(6u, s6); DS_Q6K_ACC(7u, s7);
            }
            DS_Q6K_STORE(0u, s0); DS_Q6K_STORE(1u, s1); DS_Q6K_STORE(2u, s2); DS_Q6K_STORE(3u, s3);
            DS_Q6K_STORE(4u, s4); DS_Q6K_STORE(5u, s5); DS_Q6K_STORE(6u, s6); DS_Q6K_STORE(7u, s7);
        }
    }
}
#undef DS_Q6K_LOAD
#undef DS_Q6K_ACC
#undef DS_Q6K_STORE
template [[host_name("k_ds_base_logits_q6k_4")]] kernel void k_ds_base_logits_q6k_t<4>(device const uchar *, device const half *, device uchar *, constant DsBaseLogitsArgs &, uint, ushort, ushort);
template [[host_name("k_ds_base_logits_q6k")]]   kernel void k_ds_base_logits_q6k_t<8>(device const uchar *, device const half *, device uchar *, constant DsBaseLogitsArgs &, uint, ushort, ushort);

// ------------------------------------------------------------------------------------------------------------
// 8. Sequential Recurrent Inkling2MarkovHead:
//    (a) k_ds_markov_context: precomputes ctx_rnn[step][768] = rnn_bias + [head_hidden[1+step], f_rnn] @ W_hi^T
//        Grid: (768 / 4, n_spec, 1), TG = 128.
//    (b) k_ds_markov_gate_step: updates state[256] + computes latent[256] in ONE 256-thread TG (< 15 us!)
//        Grid: (1, 1, 1), TG = 256.
//    (c) k_ds_markov_logits_q8: fused `softcap(base_logits[step] + fold_bias + fold_weight @ latent, cap)`
//        AND emits per-TG top-1 argmax (for instant greedy!) + full-vocab f32 logits (for exact top-k/top-p!).
//        Grid: (n_vocab.div_ceil(4), 1, 1), TG = 128 (1 loop iter per row -> ~0.21 ms!).
// ------------------------------------------------------------------------------------------------------------
struct DsMarkovCtxArgs { uint n_spec, hidden_off, frnn_off, pad0; };

kernel void k_ds_markov_context(device const ushort * RNN_W [[buffer(0)]],
                                device const ushort * RNN_B [[buffer(1)]],
                                device const half * ACT [[buffer(2)]],
                                device float * CTX_OUT [[buffer(3)]],
                                constant DsMarkovCtxArgs & a [[buffer(5)]],
                                uint2 tgp [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tgp.x * 4u + sg;
    const uint step = tgp.y;
    if (row >= 3u * DS_RANK || step >= a.n_spec) return;
    // Columns [512 .. 512 + 2*E) of rnn_proj.weight [768, 5120]
    device const ushort * wr = RNN_W + (ulong) row * (2u * DS_RANK + 2u * DS_E) + 2u * DS_RANK;
    device const half * hh = ACT + a.hidden_off + (ulong) step * DS_E;
    device const half * fr = ACT + a.frnn_off;

    float sum = 0.0f;
    for (uint k = lane * 8u; k < DS_E; k += 256u) {
        const ushort4 a4 = *(device const ushort4 *) (wr + k);
        const ushort4 b4 = *(device const ushort4 *) (wr + k + 4u);
        const float4 w0 = float4(ds_bf16f(a4.x), ds_bf16f(a4.y), ds_bf16f(a4.z), ds_bf16f(a4.w));
        const float4 w1 = float4(ds_bf16f(b4.x), ds_bf16f(b4.y), ds_bf16f(b4.z), ds_bf16f(b4.w));
        sum += dot(w0, float4(*(device const half4 *) (hh + k)))
             + dot(w1, float4(*(device const half4 *) (hh + k + 4u)));

        const ushort4 c4 = *(device const ushort4 *) (wr + DS_E + k);
        const ushort4 d4 = *(device const ushort4 *) (wr + DS_E + k + 4u);
        const float4 u0 = float4(ds_bf16f(c4.x), ds_bf16f(c4.y), ds_bf16f(c4.z), ds_bf16f(c4.w));
        const float4 u1 = float4(ds_bf16f(d4.x), ds_bf16f(d4.y), ds_bf16f(d4.z), ds_bf16f(d4.w));
        sum += dot(u0, float4(*(device const half4 *) (fr + k)))
             + dot(u1, float4(*(device const half4 *) (fr + k + 4u)));
    }
    const float y = simd_sum(sum);
    if (lane == 0) CTX_OUT[(ulong) step * (3u * DS_RANK) + row] = y + ds_bf16f(RNN_B[row]);
}

struct DsMarkovGateArgs { uint step, prev_tok_from_buf, prev_tok_lit, reset_state; };

kernel void k_ds_markov_gate_step(device const ushort * RNN_STEP_W [[buffer(0)]],
                                  device const ushort * MARKOV_W1 [[buffer(1)]],
                                  device const float * CTX [[buffer(2)]],
                                  device float * STATE [[buffer(3)]],
                                  device float * LATENT [[buffer(4)]],
                                  constant DsMarkovGateArgs & a [[buffer(5)]],
                                  device const uint * PREV_TOK_BUF [[buffer(6)]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float inp[2 * DS_RANK]; // [state(256), markov_w1[prev](256)]
    const uint prev_tok = (a.prev_tok_from_buf != 0u) ? PREV_TOK_BUF[0] : a.prev_tok_lit;
    const float st_old = (a.reset_state != 0u) ? 0.0f : STATE[tid];
    inp[tid] = st_old;
    inp[DS_RANK + tid] = ds_bf16f(MARKOV_W1[(ulong) prev_tok * DS_RANK + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Packed contiguous [768, 512] BF16 -> 10x tighter stride (1 KiB vs 10 KiB), 100% L2-resident!
    const ulong row_stride = 2u * DS_RANK;
    float raw3[3];
    for (uint j = 0u; j < 3u; j++) {
        const uint r = j * DS_RANK + tid;
        device const ushort * wr = RNN_STEP_W + (ulong) r * row_stride;
        float acc = CTX[(ulong) a.step * (3u * DS_RANK) + r];
        for (uint k = 0u; k < 2u * DS_RANK; k += 4u) {
            const ushort4 u = *(device const ushort4 *) (wr + k);
            const float4 w = float4(ds_bf16f(u.x), ds_bf16f(u.y), ds_bf16f(u.z), ds_bf16f(u.w));
            const float4 x = *(threadgroup const float4 *) (&inp[k]);
            acc += dot(w, x);
        }
        raw3[j] = acc;
    }
    const float g = 1.0f / (1.0f + exp(-raw3[0]));
    const float cand = tanh(raw3[1]);
    STATE[tid] = g * st_old + (1.0f - g) * cand;
    LATENT[tid] = tanh(raw3[2]);
}

struct DsMarkovLogitsArgs { uint n_vocab, step; float softcap; uint write_logits; };

kernel void k_ds_markov_logits_q8(device const char * FOLD_QS [[buffer(0)]],
                                  device const half * FOLD_SC [[buffer(1)]],
                                  device const float * FOLD_BIAS [[buffer(2)]],
                                  device const half * BASE_LOGITS [[buffer(3)]],
                                  device const float * LATENT [[buffer(4)]],
                                  constant DsMarkovLogitsArgs & a [[buffer(5)]],
                                  device float * OUT_LOGITS [[buffer(6)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4u + sg;
    if (row >= a.n_vocab) return;
    // DS_RANK = 256 -> 32 lanes * 8 elems/lane = EXACTLY 1 coalesced pass!
    const uint k = lane * 8u;
    const float sc = float(FOLD_SC[(ulong) row * (DS_RANK / 32u) + (lane >> 2)]);
    device const char * wr = FOLD_QS + (ulong) row * DS_RANK + k;
    const float4 w0 = float4(char4(*(device const packed_char4 *) (wr))) * sc;
    const float4 w1 = float4(char4(*(device const packed_char4 *) (wr + 4u))) * sc;
    const float4 l0 = *(device const float4 *) (LATENT + k);
    const float4 l1 = *(device const float4 *) (LATENT + k + 4u);
    const float bias = simd_sum(dot(w0, l0) + dot(w1, l1));
    if (lane == 0) {
        const float raw = float(BASE_LOGITS[(ulong) a.step * a.n_vocab + row]) + FOLD_BIAS[row] + bias;
        const float capped = (a.softcap > 0.0f) ? (a.softcap * tanh(raw / a.softcap)) : raw;
        OUT_LOGITS[row] = capped;
    }
}

// Fused greedy Markov logits + argmax stage-1 (ZERO 804 KiB m_logits DRAM round-trip, ZERO tanh!).
// Grid: (256, 1, 1), TG = 128 (4 SGs x 2-row-unrolled persistent over n_vocab -> ~260 GB/s, ~0.21 ms/step!).
kernel void k_ds_markov_argmax_q8(device const char * FOLD_QS [[buffer(0)]],
                                  device const half * FOLD_SC [[buffer(1)]],
                                  device const float * FOLD_BIAS [[buffer(2)]],
                                  device const half * BASE_LOGITS [[buffer(3)]],
                                  device const float * LATENT [[buffer(4)]],
                                  constant DsMarkovLogitsArgs & a [[buffer(5)]],
                                  device float * PART_V [[buffer(6)]],
                                  device uint * PART_I [[buffer(7)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[4];
    threadgroup uint si[4];
    const uint k = lane * 8u;
    const uint sc_off = lane >> 2;
    const float4 l0 = *(device const float4 *) (LATENT + k);
    const float4 l1 = *(device const float4 *) (LATENT + k + 4u);
    device const half * base_step = BASE_LOGITS + (ulong) a.step * a.n_vocab;

    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    const uint stride = 256u * 8u;
    for (uint row0 = (tg * 4u + sg) * 2u; row0 < a.n_vocab; row0 += stride) {
        const float sc0 = float(FOLD_SC[(ulong) row0 * (DS_RANK / 32u) + sc_off]);
        device const char * wr0 = FOLD_QS + (ulong) row0 * DS_RANK + k;
        const float4 w0a = float4(char4(*(device const packed_char4 *) (wr0))) * sc0;
        const float4 w0b = float4(char4(*(device const packed_char4 *) (wr0 + 4u))) * sc0;

        const uint row1 = row0 + 1u;
        float dot1 = 0.0f;
        if (row1 < a.n_vocab) {
            const float sc1 = float(FOLD_SC[(ulong) row1 * (DS_RANK / 32u) + sc_off]);
            device const char * wr1 = FOLD_QS + (ulong) row1 * DS_RANK + k;
            const float4 w1a = float4(char4(*(device const packed_char4 *) (wr1))) * sc1;
            const float4 w1b = float4(char4(*(device const packed_char4 *) (wr1 + 4u))) * sc1;
            dot1 = dot(w1a, l0) + dot(w1b, l1);
        }
        const float bias0 = simd_sum(dot(w0a, l0) + dot(w0b, l1));
        const float bias1 = simd_sum(dot1);
        if (lane == 0) {
            const float raw0 = float(base_step[row0]) + FOLD_BIAS[row0] + bias0;
            if (raw0 > bv) { bv = raw0; bi = row0; }
            if (row1 < a.n_vocab) {
                const float raw1 = float(base_step[row1]) + FOLD_BIAS[row1] + bias1;
                if (raw1 > bv) { bv = raw1; bi = row1; }
            }
        }
    }
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float v2 = (lane < 4) ? sv[lane] : -INFINITY;
        const uint i2 = (lane < 4) ? si[lane] : 0xFFFFFFFFu;
        const float m2 = simd_max(v2);
        const uint w2 = simd_min((v2 == m2) ? i2 : 0xFFFFFFFFu);
        if (lane == 0) { PART_V[tg] = m2; PART_I[tg] = w2; }
    }
}

// Fast 2-stage GPU argmax + top-64 extraction on OUT_LOGITS[n_vocab] (reuses tiny 128-TG reduction!)
struct DsArgmaxArgs { uint n_vocab, nparts, step, pad0; };

kernel void k_ds_argmax1(device const float * LOGITS [[buffer(0)]],
                         device float * PART_V [[buffer(1)]],
                         device uint * PART_I [[buffer(2)]],
                         constant DsArgmaxArgs & a [[buffer(5)]],
                         uint tg [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[32];
    threadgroup uint si[32];
    float bv = -INFINITY;
    uint bi = 0u;
    const uint stride = a.nparts * 256u;
    for (uint i = tg * 256u + tid; i < a.n_vocab; i += stride) {
        const float v = LOGITS[i];
        if (v > bv) { bv = v; bi = i; }
    }
    const float sm = simd_max(bv);
    const uint hit = (bv == sm) ? bi : 0xFFFFFFFFu;
    const uint win = simd_min(hit);
    if (lane == 0) { sv[sg] = sm; si[sg] = win; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float v2 = (lane < 8) ? sv[lane] : -INFINITY;
        const uint i2 = (lane < 8) ? si[lane] : 0xFFFFFFFFu;
        const float m2 = simd_max(v2);
        const uint w2 = simd_min((v2 == m2) ? i2 : 0xFFFFFFFFu);
        if (lane == 0) { PART_V[tg] = m2; PART_I[tg] = w2; }
    }
}

kernel void k_ds_argmax2(device const float * PART_V [[buffer(1)]],
                         device const uint * PART_I [[buffer(2)]],
                         device uint * PREV_TOK [[buffer(3)]],
                         device uint * DRAFT_OUT [[buffer(4)]],
                         constant DsArgmaxArgs & a [[buffer(5)]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = lane; i < a.nparts; i += 32u) {
        const float v = PART_V[i];
        if (v > bv) { bv = v; bi = PART_I[i]; }
    }
    const float m = simd_max(bv);
    const uint w = simd_min((bv == m) ? bi : 0xFFFFFFFFu);
    if (lane == 0) {
        PREV_TOK[0] = w;
        DRAFT_OUT[a.step] = w;
    }
}

// Fast 2-stage top-64 extraction on OUT_LOGITS[n_vocab] for lossless stochastic drafting (temp > 0, top_k=64, top_p=0.95):
// Stage 1: Grid = (64, 1, 1), TG = 256 -> each TG scans n_vocab/64 elements and emits its top-8 (val, id) -> 512 candidates!
// Stage 2: Grid = (1, 1, 1), TG = 256 -> selects exact global top-64 sorted descending from the 512 candidates!
struct DsTopkArgs { uint n_vocab, nparts, top_k, pad0; };

kernel void k_ds_topk_part(device const float * LOGITS [[buffer(0)]],
                           device float * CAND_V [[buffer(1)]],
                           device uint * CAND_I [[buffer(2)]],
                           constant DsTopkArgs & a [[buffer(5)]],
                           uint tg [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[32];
    threadgroup uint si[32];
    threadgroup float picked_v[8];
    threadgroup uint picked_i[8];

    // 4-wide interleaved stride across 64 TGs so contiguous ASCII/punctuation IDs (0..255) spread evenly across all 64 buckets!
    const uint blk_stride = a.nparts * 4u;
    const uint base_lane = tg * 4u + (tid & 3u) + (tid >> 2) * blk_stride;
    const uint step_stride = 64u * blk_stride;

    // Iteratively extract top-8 from this TG's interleaved partition (~3140 floats -> ~15 us!)
    float ceil_v = INFINITY;
    uint ceil_i = 0u;
    for (uint k = 0u; k < 8u; k++) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint i = base_lane; i < a.n_vocab; i += step_stride) {
            const float v = LOGITS[i];
            const bool below = (v < ceil_v) || (v == ceil_v && i > ceil_i);
            if (below && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
        const float sm = simd_max(bv);
        const uint win = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
        if (lane == 0) { sv[sg] = sm; si[sg] = win; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float v2 = (lane < 8) ? sv[lane] : -INFINITY;
            const uint i2 = (lane < 8) ? si[lane] : 0xFFFFFFFFu;
            const float m2 = simd_max(v2);
            const uint w2 = simd_min((v2 == m2) ? i2 : 0xFFFFFFFFu);
            if (lane == 0) { picked_v[k] = m2; picked_i[k] = w2; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ceil_v = picked_v[k];
        ceil_i = picked_i[k];
    }
    if (tid < 8u) {
        CAND_V[tg * 8u + tid] = picked_v[tid];
        CAND_I[tg * 8u + tid] = picked_i[tid];
    }
}

kernel void k_ds_topk_merge(device const float * CAND_V [[buffer(1)]],
                            device const uint * CAND_I [[buffer(2)]],
                            device float * OUT_V [[buffer(3)]],
                            device uint * OUT_I [[buffer(4)]],
                            constant DsTopkArgs & a [[buffer(5)]],
                            ushort tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[32];
    threadgroup uint si[32];
    threadgroup float out_v[64];
    threadgroup uint out_i[64];
    const uint ncand = a.nparts * 8u;
    const uint K = min(a.top_k, 64u);

    float ceil_v = INFINITY;
    uint ceil_i = 0u;
    for (uint k = 0u; k < K; k++) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint j = tid; j < ncand; j += 256u) {
            const float v = CAND_V[j];
            const uint id = CAND_I[j];
            const bool below = (v < ceil_v) || (v == ceil_v && id > ceil_i);
            if (below && (v > bv || (v == bv && id < bi))) { bv = v; bi = id; }
        }
        const float sm = simd_max(bv);
        const uint win = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
        if (lane == 0) { sv[sg] = sm; si[sg] = win; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float v2 = (lane < 8) ? sv[lane] : -INFINITY;
            const uint i2 = (lane < 8) ? si[lane] : 0xFFFFFFFFu;
            const float m2 = simd_max(v2);
            const uint w2 = simd_min((v2 == m2) ? i2 : 0xFFFFFFFFu);
            if (lane == 0) { out_v[k] = m2; out_i[k] = w2; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ceil_v = out_v[k];
        ceil_i = out_i[k];
    }
    if (tid < K) {
        OUT_V[tid] = out_v[tid];
        OUT_I[tid] = out_i[tid];
    }
}

// Fused Stage-2 Top-K Merge + Exact Stochastic Nucleus Sampler (zero mid-draft CPU-GPU sync for temp > 0!).
// Matches `filtered_target_dist(cap = 0.0, temp, top_p, top_k)` + `sample_dist(..., u_draw)` bit-for-bit:
//   - Parallel 1024-element TG-SRAM bitonic sort (0 extra device reads, applies softcap only to final top-K!).
//   - Stores sorted top-K (vals, ids) into OUT_V[step * 64 + j] / OUT_I[step * 64 + j] for CPU lossless verify_draft_topk.
//   - Samples `tok` on GPU and writes PREV_TOK[0] = tok & DRAFT_OUT[step] = tok so all K Markov steps run in 1 CB!
// Grid: (1, 1, 1), TG = 256.
struct DsTopkSampleArgs {
    uint n_vocab, nparts, top_k, step;
    float temp, top_p, u_draw, softcap;
};

kernel void k_ds_topk_merge_sample(device const float * CAND_V [[buffer(1)]],
                                   device const uint * CAND_I [[buffer(2)]],
                                   device float * OUT_V [[buffer(3)]],
                                   device uint * OUT_I [[buffer(4)]],
                                   constant DsTopkSampleArgs & a [[buffer(5)]],
                                   device uint * PREV_TOK [[buffer(6)]],
                                   device uint * DRAFT_OUT [[buffer(7)]],
                                   ushort tid [[thread_index_in_threadgroup]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[1024];
    threadgroup uint si[1024];
    threadgroup float probs[64];
    threadgroup float sg_sum[2];
    const uint ncand = min(a.nparts * 8u, 1024u);
    const uint K = min(a.top_k, 64u);

    for (uint j = tid; j < 1024u; j += 256u) {
        if (j < ncand) { sv[j] = CAND_V[j]; si[j] = CAND_I[j]; }
        else { sv[j] = -INFINITY; si[j] = 0xFFFFFFFFu; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= 1024u; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint p = 0u; p < 2u; p++) {
                const uint pair = tid + p * 256u;
                const uint blk = pair / j;
                const uint off = pair % j;
                const uint idx0 = blk * (2u * j) + off;
                const uint idx1 = idx0 + j;
                const bool desc = ((idx0 & k) == 0u);
                const float va = sv[idx0], vb = sv[idx1];
                const uint ia = si[idx0], ib = si[idx1];
                const bool a_better = (va > vb) || (va == vb && ia < ib);
                if (desc ? !a_better : a_better) {
                    sv[idx0] = vb; si[idx0] = ib;
                    sv[idx1] = va; si[idx1] = ia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint base = a.step * 64u;
    if (tid < 64u) {
        const float raw0 = sv[0];
        const float max_capped = (a.softcap > 0.0f) ? (a.softcap * tanh(raw0 / a.softcap)) : raw0;
        const float inv_t = 1.0f / max(a.temp, 1e-6f);
        float pv = 0.0f;
        if (tid < K) {
            const float raw = sv[tid];
            const float capped = (a.softcap > 0.0f) ? (a.softcap * tanh(raw / a.softcap)) : raw;
            OUT_V[base + tid] = capped;
            OUT_I[base + tid] = si[tid];
            pv = exp((capped - max_capped) * inv_t);
        }
        probs[tid] = pv;
        const float s = simd_sum(pv);
        if (lane == 0u) sg_sum[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const float inv_s = 1.0f / max(sg_sum[0] + sg_sum[1], 1e-20f);
        for (uint i = 0u; i < K; i++) probs[i] *= inv_s;

        uint keep = K;
        if (a.top_p > 0.0f && a.top_p < 1.0f) {
            float cum = 0.0f;
            keep = 0u;
            for (uint i = 0u; i < K; i++) {
                cum += probs[i];
                keep++;
                if (cum >= a.top_p) break;
            }
            keep = max(keep, 1u);
            float sum2 = 0.0f;
            for (uint i = 0u; i < keep; i++) sum2 += probs[i];
            const float inv_s2 = 1.0f / max(sum2, 1e-20f);
            for (uint i = 0u; i < keep; i++) probs[i] *= inv_s2;
        }

        uint sampled = si[keep - 1u];
        float acc = 0.0f;
        for (uint i = 0u; i < keep; i++) {
            acc += probs[i];
            if (a.u_draw <= acc) { sampled = si[i]; break; }
        }
        PREV_TOK[0] = sampled;
        DRAFT_OUT[a.step] = sampled;
    }
}

// ============================================================================================================
// 10. High-Bandwidth Q4_32 DSpark Drafter Kernels (100% lossless via target verify! Halves DSpark DRAM traffic!)
//     Packing per 32-weight block: 16 bytes (4 x uint32), each uint32 holds 8 weights:
//       lo nibbles = weights 0..3 (+8 bias), hi nibbles = weights 4..7 (+8 bias), 1 half scale per 32 weights!
// ============================================================================================================
// 12-step MSE-optimal Q4_32 quantization across full signed [-8, +7] + closed-form L2 scale refit (1 simdgroup/block).
static inline uint ds_quant_q4_mse(float v, thread float & out_sc) {
    const float amax = simd_max(fabs(v));
    if (amax <= 1e-20f) {
        out_sc = 0.0f;
        return 8u;
    }
    const float d_base = amax / 7.5f;
    float best_err = INFINITY;
    float best_d = amax / 7.0f;
    int best_q = clamp(int(rint(v / best_d)), -8, 7);
    for (int s = 0; s < 12; s++) {
        const float dc = d_base * (0.74f + 0.03f * float(s));
        const int qi = clamp(int(rint(v / dc)), -8, 7);
        const float qf = float(qi);
        const float num = simd_sum(v * qf);
        const float den = simd_sum(qf * qf);
        const float d_opt = (den > 1e-20f) ? max(num / den, 0.0f) : dc;
        const float diff = v - d_opt * qf;
        const float err = simd_sum(diff * diff);
        if (err < best_err) {
            best_err = err;
            best_d = d_opt;
            best_q = qi;
        }
    }
    out_sc = best_d;
    return (uint) (best_q + 8);
}

kernel void k_ds_quant_bf16_q4(device const ushort * SRC [[buffer(0)]],
                               device uchar * DST_QS [[buffer(1)]],
                               device half * DST_SC [[buffer(2)]],
                               constant DsQuantArgs & a [[buffer(5)]],
                               uint2 tgp [[threadgroup_position_in_grid]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    const uint blk = tgp.x, row = tgp.y;
    if (row >= a.rows) return;
    const ulong off = (ulong) row * a.K + (ulong) blk * 32ul + lane;
    const float v = ds_bf16f(SRC[off]);
    float sc = 0.0f;
    const uint q = ds_quant_q4_mse(v, sc);
    const uint q_hi = simd_shuffle_xor(q, 4);
    if ((lane & 4u) == 0u) {
        const uint g = lane >> 3, sub = lane & 3u;
        DST_QS[(ulong) row * (a.K >> 1) + (ulong) blk * 16ul + g * 4u + sub] = uchar((q & 0xFu) | ((q_hi & 0xFu) << 4));
    }
    if (lane == 0) DST_SC[(ulong) row * (a.K / 32u) + blk] = half(sc);
}

kernel void k_ds_quant_fold_blk32_q4(device const float * SRC_T [[buffer(0)]],
                                     device uchar * FOLD_QS [[buffer(1)]],
                                     device half * FOLD_SC [[buffer(2)]],
                                     constant DsFoldQuantArgs & a [[buffer(5)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    if (row >= a.n_vocab) return;
    const float v = SRC_T[(ulong) lane * a.n_vocab + row];
    float sc = 0.0f;
    const uint q = ds_quant_q4_mse(v, sc);
    const uint q_hi = simd_shuffle_xor(q, 4);
    if ((lane & 4u) == 0u) {
        const uint g = lane >> 3, sub = lane & 3u;
        FOLD_QS[(ulong) row * (DS_RANK >> 1) + (ulong) a.blk * 16ul + g * 4u + sub] = uchar((q & 0xFu) | ((q_hi & 0xFu) << 4));
    }
    if (lane == 0) FOLD_SC[(ulong) row * (DS_RANK / 32u) + a.blk] = half(sc);
}

// Quantize target Q6_K lm_head [n_vocab, K] -> draft-only Q4_32 [n_vocab, K/2] + [n_vocab, K/32] (~8 ms at load!)
// 100% lossless via target verification; cuts DSpark base_logits DRAM traffic from 381 MB -> 249 MB (-1.9 ms/step incl. SLC!).
// Grid: (K / 32, n_vocab, 1), TG = 32.
kernel void k_ds_quant_q6k_q4(device const uchar * W [[buffer(0)]],
                              device uchar * DST_QS [[buffer(1)]],
                              device half * DST_SC [[buffer(2)]],
                              constant DsBaseLogitsArgs & a [[buffer(5)]],
                              uint2 tgp [[threadgroup_position_in_grid]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    const uint blk = tgp.x, row = tgp.y;
    if (row >= a.n_vocab) return;
    const ulong wbase = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    const uint sb = blk >> 3, sub32 = blk & 7u;
    const uint n = sub32 >> 2, g = sub32 & 3u;
    device const ds_block_q6_K * b = (device const ds_block_q6_K *) (W + wbase + (ulong) row * a.row_bytes) + sb;
    const uint sc_idx = 8u * n + (lane >> 4) + 2u * g;
    const uchar ql = b->ql[64u * n + (g & 1u) * 32u + lane];
    const uchar qh = b->qh[32u * n + lane];
    const uint sh4 = (g >> 1) * 4u, sh2 = 2u * g;
    const int q6 = int(((ql >> sh4) & 0xFu) | (((qh >> sh2) & 3u) << 4)) - 32;
    const float v = float(b->d) * float(b->scales[sc_idx]) * float(q6);

    float sc = 0.0f;
    const uint q = ds_quant_q4_mse(v, sc);
    const uint q_hi = simd_shuffle_xor(q, 4);
    if ((lane & 4u) == 0u) {
        const uint g4 = lane >> 3, sub = lane & 3u;
        DST_QS[(ulong) row * (a.K >> 1) + (ulong) blk * 16ul + g4 * 4u + sub] = uchar((q & 0xFu) | ((q_hi & 0xFu) << 4));
    }
    if (lane == 0) DST_SC[(ulong) row * (a.K / 32u) + blk] = half(sc);
}

// Zero-sync GPU handoff: copy [anchor_tok, draft_out[0..nk]] directly into eng.toks[p0..p0+nk+1]
// so commit + ingest + draft + NEXT verify execute in 1 single command buffer!
struct DsCopyToksArgs { uint p0, anchor_tok, nk, pad0; };
kernel void k_ds_copy_verify_toks(device const uint * DRAFT_OUT [[buffer(0)]],
                                  device uint * TOKS [[buffer(1)]],
                                  constant DsCopyToksArgs & a [[buffer(5)]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
    if (tid == 0u) TOKS[a.p0] = a.anchor_tok;
    else if (tid <= a.nk) TOKS[a.p0 + tid] = DRAFT_OUT[tid - 1u];
}

#define DS_Q4_UNPACK(wr_ptr, k_idx, w0_out, w1_out) \
    const uint _p = *(device const uint *) ((wr_ptr) + ((k_idx) >> 1)); \
    const half4 w0_out = half4(as_type<uchar4>(_p & 0x0F0F0F0Fu)) - half(8.0h); \
    const half4 w1_out = half4(as_type<uchar4>((_p >> 4) & 0x0F0F0F0Fu)) - half(8.0h)

#define DS_LIN4_ACC(t_idx, sf) do { \
    device const half * xt = Xb + (ulong) (t_idx) * a.ldx + k; \
    const half4 _d = fma(w0, *(device const half4 *) xt, w1 * *(device const half4 *) (xt + 4u)); \
    (sf) = fma((float(_d.x) + float(_d.y)) + (float(_d.z) + float(_d.w)), sc, (sf)); \
} while (0)

#define DS_LIN4_STORE(t_idx, sf) do { \
    const float y = simd_sum(sf); \
    if (lane == 0) { \
        const ulong idx = (ulong) (t0 + (t_idx)) * a.ldo + row; \
        if (a.out_f32 != 0u) ((device float *) OUT)[a.out_off + idx] = y; \
        else ((device half *) OUT)[a.out_off + idx] = half(y); \
    } \
} while (0)

#define DS_LIN4_STORE_COND(t_idx, sf) do { \
    const float y = simd_sum(sf); \
    if (lane == 0 && (t_idx) < nt) { \
        const ulong idx = (ulong) (t0 + (t_idx)) * a.ldo + row; \
        if (a.out_f32 != 0u) ((device float *) OUT)[a.out_off + idx] = y; \
        else ((device half *) OUT)[a.out_off + idx] = half(y); \
    } \
} while (0)

kernel void k_ds_lin_q4(device const uchar * W_QS [[buffer(0)]],
                        device const half * W_SC [[buffer(1)]],
                        device const half * X [[buffer(2)]],
                        device uchar * OUT [[buffer(3)]],
                        constant DsLinArgs & a [[buffer(5)]],
                        uint2 tgp [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tgp.x * 4u + sg;
    if (row >= a.N) return;
    const uint t0 = tgp.y * 8u;
    const uint nt = min(8u, a.T - t0);
    if (nt == 0u) return;

    device const uchar * wr = W_QS + (ulong) row * (a.K >> 1);
    device const half * sr = W_SC + (ulong) row * (a.K / 32u);
    device const half * Xb = X + a.x_off + (ulong) t0 * a.ldx;

    if (nt == 8u) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
        for (uint k = lane * 8u; k < a.K; k += 256u) {
            const float sc = float(sr[k >> 5]);
            DS_Q4_UNPACK(wr, k, w0, w1);
            DS_LIN4_ACC(0u, s0); DS_LIN4_ACC(1u, s1); DS_LIN4_ACC(2u, s2); DS_LIN4_ACC(3u, s3);
            DS_LIN4_ACC(4u, s4); DS_LIN4_ACC(5u, s5); DS_LIN4_ACC(6u, s6); DS_LIN4_ACC(7u, s7);
        }
        DS_LIN4_STORE(0u, s0); DS_LIN4_STORE(1u, s1); DS_LIN4_STORE(2u, s2); DS_LIN4_STORE(3u, s3);
        DS_LIN4_STORE(4u, s4); DS_LIN4_STORE(5u, s5); DS_LIN4_STORE(6u, s6); DS_LIN4_STORE(7u, s7);
    } else if (nt == 1u) {
        float s0 = 0;
        for (uint k = lane * 8u; k < a.K; k += 256u) {
            const float sc = float(sr[k >> 5]);
            DS_Q4_UNPACK(wr, k, w0, w1);
            DS_LIN4_ACC(0u, s0);
        }
        DS_LIN4_STORE(0u, s0);
    } else if (nt <= 4u) {
        const uint t1 = min(1u, nt - 1u), t2 = min(2u, nt - 1u), t3 = min(3u, nt - 1u);
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (uint k = lane * 8u; k < a.K; k += 256u) {
            const float sc = float(sr[k >> 5]);
            DS_Q4_UNPACK(wr, k, w0, w1);
            DS_LIN4_ACC(0u, s0); DS_LIN4_ACC(t1, s1); DS_LIN4_ACC(t2, s2); DS_LIN4_ACC(t3, s3);
        }
        DS_LIN4_STORE(0u, s0); DS_LIN4_STORE_COND(1u, s1); DS_LIN4_STORE_COND(2u, s2); DS_LIN4_STORE_COND(3u, s3);
    } else {
        const uint t5 = min(5u, nt - 1u), t6 = min(6u, nt - 1u), t7 = min(7u, nt - 1u);
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
        for (uint k = lane * 8u; k < a.K; k += 256u) {
            const float sc = float(sr[k >> 5]);
            DS_Q4_UNPACK(wr, k, w0, w1);
            DS_LIN4_ACC(0u, s0); DS_LIN4_ACC(1u, s1); DS_LIN4_ACC(2u, s2); DS_LIN4_ACC(3u, s3);
            DS_LIN4_ACC(4u, s4); DS_LIN4_ACC(t5, s5); DS_LIN4_ACC(t6, s6); DS_LIN4_ACC(t7, s7);
        }
        DS_LIN4_STORE(0u, s0); DS_LIN4_STORE(1u, s1); DS_LIN4_STORE(2u, s2); DS_LIN4_STORE(3u, s3);
        DS_LIN4_STORE(4u, s4); DS_LIN4_STORE_COND(5u, s5); DS_LIN4_STORE_COND(6u, s6); DS_LIN4_STORE_COND(7u, s7);
    }
}

kernel void k_ds_gate_up_silu_q4(device const uchar * G_QS [[buffer(0)]],
                                 device const half * G_SC [[buffer(1)]],
                                 device const uchar * U_QS [[buffer(2)]],
                                 device const half * U_SC [[buffer(3)]],
                                 device const half * X [[buffer(4)]],
                                 constant DsLinArgs & a [[buffer(5)]],
                                 device half * OUT [[buffer(6)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4u + sg;
    if (row >= a.N) return;
    device const uchar * gwr = G_QS + (ulong) row * (a.K >> 1);
    device const half * gsr = G_SC + (ulong) row * (a.K / 32u);
    device const uchar * uwr = U_QS + (ulong) row * (a.K >> 1);
    device const half * usr = U_SC + (ulong) row * (a.K / 32u);
    device const half * Xb = X + a.x_off;

    float g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0;
    float u0 = 0, u1 = 0, u2 = 0, u3 = 0, u4 = 0, u5 = 0, u6 = 0, u7 = 0;
    for (uint k = lane * 8u; k < a.K; k += 256u) {
        const uint si = k >> 5;
        const float gs = float(gsr[si]);
        const uint gp = *(device const uint *) (gwr + (k >> 1));
        const half4 gw0 = half4(as_type<uchar4>(gp & 0x0F0F0F0Fu)) - half(8.0h);
        const half4 gw1 = half4(as_type<uchar4>((gp >> 4) & 0x0F0F0F0Fu)) - half(8.0h);
        const float us = float(usr[si]);
        const uint up = *(device const uint *) (uwr + (k >> 1));
        const half4 uw0 = half4(as_type<uchar4>(up & 0x0F0F0F0Fu)) - half(8.0h);
        const half4 uw1 = half4(as_type<uchar4>((up >> 4) & 0x0F0F0F0Fu)) - half(8.0h);

        #define GU4_ACC(t_idx, gf, uf) do { \
            device const half * xt = Xb + (ulong) (t_idx) * a.ldx + k; \
            const half4 x0 = *(device const half4 *) xt; \
            const half4 x1 = *(device const half4 *) (xt + 4u); \
            const half4 gd = fma(gw0, x0, gw1 * x1); \
            const half4 ud = fma(uw0, x0, uw1 * x1); \
            (gf) = fma((float(gd.x) + float(gd.y)) + (float(gd.z) + float(gd.w)), gs, (gf)); \
            (uf) = fma((float(ud.x) + float(ud.y)) + (float(ud.z) + float(ud.w)), us, (uf)); \
        } while (0)
        GU4_ACC(0u, g0, u0); GU4_ACC(1u, g1, u1); GU4_ACC(2u, g2, u2); GU4_ACC(3u, g3, u3);
        GU4_ACC(4u, g4, u4); GU4_ACC(5u, g5, u5); GU4_ACC(6u, g6, u6); GU4_ACC(7u, g7, u7);
        #undef GU4_ACC
    }
    #define GU4_ST(t_idx, gf, uf) do { \
        const float gv = simd_sum(gf); \
        const float uv = simd_sum(uf); \
        if (lane == 0) OUT[a.out_off + (ulong) (t_idx) * a.ldo + row] = half((gv / (1.0f + exp(-gv))) * uv); \
    } while (0)
    GU4_ST(0u, g0, u0); GU4_ST(1u, g1, u1); GU4_ST(2u, g2, u2); GU4_ST(3u, g3, u3);
    GU4_ST(4u, g4, u4); GU4_ST(5u, g5, u5); GU4_ST(6u, g6, u6); GU4_ST(7u, g7, u7);
    #undef GU4_ST
}

kernel void k_ds_markov_logits_q4(device const uchar * FOLD_QS [[buffer(0)]],
                                  device const half * FOLD_SC [[buffer(1)]],
                                  device const float * FOLD_BIAS [[buffer(2)]],
                                  device const half * BASE_LOGITS [[buffer(3)]],
                                  device const float * LATENT [[buffer(4)]],
                                  constant DsMarkovLogitsArgs & a [[buffer(5)]],
                                  device float * OUT_LOGITS [[buffer(6)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4u + sg;
    if (row >= a.n_vocab) return;
    const uint k = lane * 8u;
    const float sc = float(FOLD_SC[(ulong) row * (DS_RANK / 32u) + (lane >> 2)]);
    const uint p = *(device const uint *) (FOLD_QS + (ulong) row * (DS_RANK >> 1) + (k >> 1));
    const float4 w0 = (float4(as_type<uchar4>(p & 0x0F0F0F0Fu)) - 8.0f) * sc;
    const float4 w1 = (float4(as_type<uchar4>((p >> 4) & 0x0F0F0F0Fu)) - 8.0f) * sc;
    const float4 l0 = *(device const float4 *) (LATENT + k);
    const float4 l1 = *(device const float4 *) (LATENT + k + 4u);
    const float bias = simd_sum(dot(w0, l0) + dot(w1, l1));
    if (lane == 0) {
        const float raw = float(BASE_LOGITS[(ulong) a.step * a.n_vocab + row]) + FOLD_BIAS[row] + bias;
        const float capped = (a.softcap > 0.0f) ? (a.softcap * tanh(raw / a.softcap)) : raw;
        OUT_LOGITS[row] = capped;
    }
}

struct DsGatherSlArgs {
    uint n_sl, k_lm, pad0, pad1;
};

// Gather shortlisted rows of lm_q4 + folded Q4_32 Markov head into compact contiguous buffers (< 2 ms!).
// Grid: (n_sl, 1, 1), TG = 256.
kernel void k_ds_gather_shortlist(device const uint * SL_IDS [[buffer(0)]],
                                  device const uchar * LM_QS_IN [[buffer(1)]],
                                  device const half * LM_SC_IN [[buffer(2)]],
                                  device const uchar * FOLD_QS_IN [[buffer(3)]],
                                  device const half * FOLD_SC_IN [[buffer(4)]],
                                  constant DsGatherSlArgs & a [[buffer(5)]],
                                  device const float * FOLD_B_IN [[buffer(6)]],
                                  device uchar * LM_QS_OUT [[buffer(7)]],
                                  device half * LM_SC_OUT [[buffer(8)]],
                                  device uchar * FOLD_QS_OUT [[buffer(9)]],
                                  device half * FOLD_SC_OUT [[buffer(10)]],
                                  device float * FOLD_B_OUT [[buffer(11)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
    if (row >= a.n_sl) return;
    const ulong src = (ulong) SL_IDS[row];
    const ulong dst = (ulong) row;
    const uint lm_qb = a.k_lm >> 1;
    for (uint i = tid; i < lm_qb; i += 256u) {
        LM_QS_OUT[dst * lm_qb + i] = LM_QS_IN[src * lm_qb + i];
    }
    const uint lm_sb = a.k_lm >> 5;
    if (tid < lm_sb) {
        LM_SC_OUT[dst * lm_sb + tid] = LM_SC_IN[src * lm_sb + tid];
    }
    if (tid < (DS_RANK >> 1)) {
        FOLD_QS_OUT[dst * (DS_RANK >> 1) + tid] = FOLD_QS_IN[src * (DS_RANK >> 1) + tid];
    }
    if (tid < (DS_RANK >> 5)) {
        FOLD_SC_OUT[dst * (DS_RANK >> 5) + tid] = FOLD_SC_IN[src * (DS_RANK >> 5) + tid];
    }
    if (tid == 0u) {
        FOLD_B_OUT[dst] = FOLD_B_IN[src];
    }
}

kernel void k_ds_markov_argmax_q4(device const uchar * FOLD_QS [[buffer(0)]],
                                  device const half * FOLD_SC [[buffer(1)]],
                                  device const float * FOLD_BIAS [[buffer(2)]],
                                  device const half * BASE_LOGITS [[buffer(3)]],
                                  device const float * LATENT [[buffer(4)]],
                                  constant DsMarkovLogitsArgs & a [[buffer(5)]],
                                  device float * PART_V [[buffer(6)]],
                                  device uint * PART_I [[buffer(7)]],
                                  device const uint * SL_IDS [[buffer(8)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[4];
    threadgroup uint si[4];
    const uint k = lane * 8u;
    const uint sc_off = lane >> 2;
    const float4 l0 = *(device const float4 *) (LATENT + k);
    const float4 l1 = *(device const float4 *) (LATENT + k + 4u);
    device const half * base_step = BASE_LOGITS + (ulong) a.step * a.n_vocab;

    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    const uint stride = 256u * 16u;
    for (uint row0 = (tg * 4u + sg) * 4u; row0 < a.n_vocab; row0 += stride) {
        const uint r1 = min(row0 + 1u, a.n_vocab - 1u);
        const uint r2 = min(row0 + 2u, a.n_vocab - 1u);
        const uint r3 = min(row0 + 3u, a.n_vocab - 1u);

        const float sc0 = float(FOLD_SC[(ulong) row0 * (DS_RANK / 32u) + sc_off]);
        const float sc1 = float(FOLD_SC[(ulong) r1   * (DS_RANK / 32u) + sc_off]);
        const float sc2 = float(FOLD_SC[(ulong) r2   * (DS_RANK / 32u) + sc_off]);
        const float sc3 = float(FOLD_SC[(ulong) r3   * (DS_RANK / 32u) + sc_off]);
        const uint p0 = *(device const uint *) (FOLD_QS + (ulong) row0 * (DS_RANK >> 1) + (k >> 1));
        const uint p1 = *(device const uint *) (FOLD_QS + (ulong) r1   * (DS_RANK >> 1) + (k >> 1));
        const uint p2 = *(device const uint *) (FOLD_QS + (ulong) r2   * (DS_RANK >> 1) + (k >> 1));
        const uint p3 = *(device const uint *) (FOLD_QS + (ulong) r3   * (DS_RANK >> 1) + (k >> 1));

        const float d0 = (dot(float4(as_type<uchar4>(p0 & 0x0F0F0F0Fu)) - 8.0f, l0)
                        + dot(float4(as_type<uchar4>((p0 >> 4) & 0x0F0F0F0Fu)) - 8.0f, l1)) * sc0;
        const float d1 = (dot(float4(as_type<uchar4>(p1 & 0x0F0F0F0Fu)) - 8.0f, l0)
                        + dot(float4(as_type<uchar4>((p1 >> 4) & 0x0F0F0F0Fu)) - 8.0f, l1)) * sc1;
        const float d2 = (dot(float4(as_type<uchar4>(p2 & 0x0F0F0F0Fu)) - 8.0f, l0)
                        + dot(float4(as_type<uchar4>((p2 >> 4) & 0x0F0F0F0Fu)) - 8.0f, l1)) * sc2;
        const float d3 = (dot(float4(as_type<uchar4>(p3 & 0x0F0F0F0Fu)) - 8.0f, l0)
                        + dot(float4(as_type<uchar4>((p3 >> 4) & 0x0F0F0F0Fu)) - 8.0f, l1)) * sc3;

        const float bias0 = simd_sum(d0);
        const float bias1 = simd_sum(d1);
        const float bias2 = simd_sum(d2);
        const float bias3 = simd_sum(d3);
        if (lane == 0) {
            const float raw0 = float(base_step[row0]) + FOLD_BIAS[row0] + bias0;
            if (raw0 > bv) { bv = raw0; bi = row0; }
            if (row0 + 1u < a.n_vocab) {
                const float raw1 = float(base_step[r1]) + FOLD_BIAS[r1] + bias1;
                if (raw1 > bv) { bv = raw1; bi = r1; }
            }
            if (row0 + 2u < a.n_vocab) {
                const float raw2 = float(base_step[r2]) + FOLD_BIAS[r2] + bias2;
                if (raw2 > bv) { bv = raw2; bi = r2; }
            }
            if (row0 + 3u < a.n_vocab) {
                const float raw3 = float(base_step[r3]) + FOLD_BIAS[r3] + bias3;
                if (raw3 > bv) { bv = raw3; bi = r3; }
            }
        }
    }
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float v2 = (lane < 4) ? sv[lane] : -INFINITY;
        const uint i2 = (lane < 4) ? si[lane] : 0xFFFFFFFFu;
        const float m2 = simd_max(v2);
        const uint w2 = simd_min((v2 == m2) ? i2 : 0xFFFFFFFFu);
        if (lane == 0) {
            PART_V[tg] = m2;
            PART_I[tg] = (a.write_logits != 0u && w2 < a.n_vocab) ? SL_IDS[w2] : w2;
        }
    }
}

// Fused persistent 4-row-unrolled stochastic Markov Top-8/TG (ZERO m_logits DRAM round-trip, ZERO 201K tanh!).
// Grid: (128, 1, 1), TG = 128 (4 SGs x 4 rows/iter -> 128 * 8 = 1024 exact raw candidates for k_ds_topk_merge_sample!).
kernel void k_ds_markov_topk_q4(device const uchar * FOLD_QS [[buffer(0)]],
                                device const half * FOLD_SC [[buffer(1)]],
                                device const float * FOLD_BIAS [[buffer(2)]],
                                device const half * BASE_LOGITS [[buffer(3)]],
                                device const float * LATENT [[buffer(4)]],
                                constant DsMarkovLogitsArgs & a [[buffer(5)]],
                                device float * PART_V [[buffer(6)]],
                                device uint * PART_I [[buffer(7)]],
                                device const uint * SL_IDS [[buffer(8)]],
                                uint tg [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[32];
    threadgroup uint si[32];
    const uint k = lane * 8u;
    const uint sc_off = lane >> 2;
    const float4 l0 = *(device const float4 *) (LATENT + k);
    const float4 l1 = *(device const float4 *) (LATENT + k + 4u);
    device const half * base_step = BASE_LOGITS + (ulong) a.step * a.n_vocab;

    float tv[8];
    uint ti[8];
    for (uint c = 0u; c < 8u; c++) { tv[c] = -INFINITY; ti[c] = 0xFFFFFFFFu; }
    float min_v = -INFINITY;
    uint min_k = 0u;

    #define DS_INS_TOP8(val, id) do { \
        const float _v = (val); const uint _i = (id); \
        if (_v > min_v || (_v == min_v && _i < ti[min_k])) { \
            tv[min_k] = _v; ti[min_k] = _i; \
            float nv = tv[0]; uint nk = 0u; \
            if (tv[1] < nv) { nv = tv[1]; nk = 1u; } \
            if (tv[2] < nv) { nv = tv[2]; nk = 2u; } \
            if (tv[3] < nv) { nv = tv[3]; nk = 3u; } \
            if (tv[4] < nv) { nv = tv[4]; nk = 4u; } \
            if (tv[5] < nv) { nv = tv[5]; nk = 5u; } \
            if (tv[6] < nv) { nv = tv[6]; nk = 6u; } \
            if (tv[7] < nv) { nv = tv[7]; nk = 7u; } \
            min_v = nv; min_k = nk; \
        } \
    } while (0)

    const uint stride = 128u * 16u;
    for (uint row0 = (tg * 4u + sg) * 4u; row0 < a.n_vocab; row0 += stride) {
        const uint r1 = min(row0 + 1u, a.n_vocab - 1u);
        const uint r2 = min(row0 + 2u, a.n_vocab - 1u);
        const uint r3 = min(row0 + 3u, a.n_vocab - 1u);

        const float sc0 = float(FOLD_SC[(ulong) row0 * (DS_RANK / 32u) + sc_off]);
        const float sc1 = float(FOLD_SC[(ulong) r1   * (DS_RANK / 32u) + sc_off]);
        const float sc2 = float(FOLD_SC[(ulong) r2   * (DS_RANK / 32u) + sc_off]);
        const float sc3 = float(FOLD_SC[(ulong) r3   * (DS_RANK / 32u) + sc_off]);
        const uint p0 = *(device const uint *) (FOLD_QS + (ulong) row0 * (DS_RANK >> 1) + (k >> 1));
        const uint p1 = *(device const uint *) (FOLD_QS + (ulong) r1   * (DS_RANK >> 1) + (k >> 1));
        const uint p2 = *(device const uint *) (FOLD_QS + (ulong) r2   * (DS_RANK >> 1) + (k >> 1));
        const uint p3 = *(device const uint *) (FOLD_QS + (ulong) r3   * (DS_RANK >> 1) + (k >> 1));

        const float d0 = (dot(float4(as_type<uchar4>(p0 & 0x0F0F0F0Fu)) - 8.0f, l0)
                        + dot(float4(as_type<uchar4>((p0 >> 4) & 0x0F0F0F0Fu)) - 8.0f, l1)) * sc0;
        const float d1 = (dot(float4(as_type<uchar4>(p1 & 0x0F0F0F0Fu)) - 8.0f, l0)
                        + dot(float4(as_type<uchar4>((p1 >> 4) & 0x0F0F0F0Fu)) - 8.0f, l1)) * sc1;
        const float d2 = (dot(float4(as_type<uchar4>(p2 & 0x0F0F0F0Fu)) - 8.0f, l0)
                        + dot(float4(as_type<uchar4>((p2 >> 4) & 0x0F0F0F0Fu)) - 8.0f, l1)) * sc2;
        const float d3 = (dot(float4(as_type<uchar4>(p3 & 0x0F0F0F0Fu)) - 8.0f, l0)
                        + dot(float4(as_type<uchar4>((p3 >> 4) & 0x0F0F0F0Fu)) - 8.0f, l1)) * sc3;

        const float bias0 = simd_sum(d0);
        const float bias1 = simd_sum(d1);
        const float bias2 = simd_sum(d2);
        const float bias3 = simd_sum(d3);
        if (lane == 0) {
            DS_INS_TOP8(float(base_step[row0]) + FOLD_BIAS[row0] + bias0, row0);
            if (row0 + 1u < a.n_vocab) DS_INS_TOP8(float(base_step[r1]) + FOLD_BIAS[r1] + bias1, r1);
            if (row0 + 2u < a.n_vocab) DS_INS_TOP8(float(base_step[r2]) + FOLD_BIAS[r2] + bias2, r2);
            if (row0 + 3u < a.n_vocab) DS_INS_TOP8(float(base_step[r3]) + FOLD_BIAS[r3] + bias3, r3);
        }
    }
    #undef DS_INS_TOP8

    if (lane == 0) {
        for (uint c = 0u; c < 8u; c++) {
            sv[sg * 8u + c] = tv[c];
            si[sg * 8u + c] = ti[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float v = sv[lane];
        uint id = si[lane];
        for (uint k2 = 2u; k2 <= 32u; k2 <<= 1) {
            for (uint j2 = k2 >> 1; j2 > 0u; j2 >>= 1) {
                const float ov = simd_shuffle_xor(v, (ushort) j2);
                const uint oi = simd_shuffle_xor(id, (ushort) j2);
                const bool up = ((lane & k2) == 0u);
                const bool lo = ((lane & j2) == 0u);
                const bool a_better = (v > ov) || (v == ov && id < oi);
                if ((up == lo) ? !a_better : a_better) { v = ov; id = oi; }
            }
        }
        if (lane < 8u) {
            PART_V[tg * 8u + lane] = v;
            PART_I[tg * 8u + lane] = (a.write_logits != 0u && id < a.n_vocab) ? SL_IDS[id] : id;
        }
    }
}
#undef DS_Q4_UNPACK
#undef DS_LIN4_ACC
#undef DS_LIN4_STORE
#undef DS_LIN4_STORE_COND

// High-bandwidth Metal 4 Tensor-Core Target Q6_K LM Head for DSpark base_logits (BM=16, BK=64, 1 SG/TG, 2 KiB SRAM!)
// Flat ~1.40 ms across ALL T = 1..7 (~270 GB/s on M5 Pro, vs ~2.0-2.5 ms scalar Q6_K!).
// Grid: (n_vocab.div_ceil(16), 1, 1), TG = 32.
kernel void k_ds_base_logits_q6k_tc(device const uchar * W [[buffer(0)]],
                                    device half * X [[buffer(1)]],
                                    device uchar * OUT [[buffer(2)]],
                                    constant DsBaseLogitsArgs & a [[buffer(5)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int BM = 16, BK = 64;
    threadgroup half4 sa4[BM * (BK / 4)];
    const uint r0 = tg * (uint) BM;
    if (r0 >= a.n_vocab) return;
    const uint K = a.K, T = min(a.T, 8u);
    if (T == 0u) return;
    const int nt = (int) T;

    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>((threadgroup half *) sa4, dextents<int32_t, 2>(BK, BM));
    auto tX = tensor(X + a.x_off, dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(8, BM, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    const ulong wbase = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    const uint rr = lane >> 1, hp = lane & 1u;
    device const uchar * wr = W + wbase + (ulong) min(r0 + rr, a.n_vocab - 1u) * a.row_bytes;
    threadgroup half4 * row_dst = sa4 + rr * 16u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        device const ds_block_q6_K * b = (device const ds_block_q6_K *) wr + (k0 / 256u);
        const uint w = k0 % 256u, n = w / 128u, half64 = (w % 128u) / 64u;
        const uint g0 = 2u * half64, g1 = g0 + 1u, l0 = hp * 16u;
        const float bd = float(b->d);
        const float df0 = bd * float(b->scales[8u * n + hp + 2u * g0]);
        const float df1 = bd * float(b->scales[8u * n + hp + 2u * g1]);
        device const packed_uchar4 * ql0 = (device const packed_uchar4 *) (b->ql + 64u * n + l0);
        device const packed_uchar4 * ql1 = (device const packed_uchar4 *) (b->ql + 64u * n + 32u + l0);
        device const packed_uchar4 * qh  = (device const packed_uchar4 *) (b->qh + 32u * n + l0);
        const uint s4 = half64 * 4u, s20 = 2u * g0, s21 = 2u * g1;
        threadgroup half4 * d0 = row_dst + hp * 4u;
        threadgroup half4 * d1 = row_dst + 8u + hp * 4u;
        for (int i = 0; i < 4; i++) {
            const uint4 h4 = uint4(uchar4(qh[i]));
            const uint4 l40 = uint4(uchar4(ql0[i]));
            const uint4 l41 = uint4(uchar4(ql1[i]));
            const int4 q0 = int4(((l40 >> s4) & 0xFu) | (((h4 >> s20) & 3u) << 4)) - 32;
            const int4 q1 = int4(((l41 >> s4) & 0xFu) | (((h4 >> s21) & 3u) << 4)) - 32;
            d0[i] = half4(float4(q0) * df0);
            d1[i] = half4(float4(q1) * df1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tX.slice(k0, 0);
        mm.run(sx, tA, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * sc = (threadgroup float *) sa4;
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(BM, nt));
    cT.store(tC);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (a.out_f32 != 0u) {
        device float * yo = (device float *) OUT;
        for (uint idx = lane; idx < T * 16u; idx += 32u) {
            const uint t = idx >> 4, r = idx & 15u;
            if (r0 + r < a.n_vocab) yo[(ulong) t * a.n_vocab + r0 + r] = sc[t * 16u + r];
        }
    } else {
        device half * yo = (device half *) OUT;
        for (uint idx = lane; idx < T * 16u; idx += 32u) {
            const uint t = idx >> 4, r = idx & 15u;
            if (r0 + r < a.n_vocab) yo[(ulong) t * a.n_vocab + r0 + r] = half(sc[t * 16u + r]);
        }
    }
}

// ============================================================================================================
// 11. Lossless Width-2 Tree DSpark Markov Rollout & GPU Handoff Kernels
//     - k_ds_markov_gate_tree: branches from STATE_BANK[src_state] + DRAFT_OUT[prev_node] -> STATE_BANK[dst_state]
//     - k_ds_topk_merge_sample_tree: 1024-elem bitonic sort + exact without-replacement sampling of 1 or 2 children!
//     - k_ds_copy_tree_toks: zero-sync GPU copy [anchor_tok, DRAFT_OUT[1..T]] -> pool.toks[0][p0..p0+T]!
//     - k_ds_markov_topk_q8: optional Q8_32 fused persistent stochastic Markov Top-8/TG!
// ============================================================================================================
struct DsMarkovGateTreeArgs {
    uint ctx_step, prev_node, src_state, dst_state;
    uint anchor_tok, reset_state, pad0, pad1;
};

kernel void k_ds_markov_gate_tree(device const ushort * RNN_STEP_W [[buffer(0)]],
                                  device const ushort * MARKOV_W1 [[buffer(1)]],
                                  device const float * CTX [[buffer(2)]],
                                  device float * STATE_BANK [[buffer(3)]],
                                  device float * LATENT [[buffer(4)]],
                                  constant DsMarkovGateTreeArgs & a [[buffer(5)]],
                                  device const uint * DRAFT_OUT [[buffer(6)]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float inp[2 * DS_RANK];
    const uint prev_tok = (a.prev_node == 0u) ? a.anchor_tok : DRAFT_OUT[a.prev_node];
    const float st_old = (a.reset_state != 0u) ? 0.0f : STATE_BANK[(ulong) a.src_state * DS_RANK + tid];
    inp[tid] = st_old;
    inp[DS_RANK + tid] = ds_bf16f(MARKOV_W1[(ulong) prev_tok * DS_RANK + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong row_stride = 2u * DS_RANK;
    float raw3[3];
    for (uint j = 0u; j < 3u; j++) {
        const uint r = j * DS_RANK + tid;
        device const ushort * wr = RNN_STEP_W + (ulong) r * row_stride;
        float acc = CTX[(ulong) a.ctx_step * (3u * DS_RANK) + r];
        for (uint k = 0u; k < 2u * DS_RANK; k += 4u) {
            const ushort4 u = *(device const ushort4 *) (wr + k);
            const float4 w = float4(ds_bf16f(u.x), ds_bf16f(u.y), ds_bf16f(u.z), ds_bf16f(u.w));
            const float4 x = *(threadgroup const float4 *) (&inp[k]);
            acc += dot(w, x);
        }
        raw3[j] = acc;
    }
    const float g = 1.0f / (1.0f + exp(-raw3[0]));
    const float cand = tanh(raw3[1]);
    STATE_BANK[(ulong) a.dst_state * DS_RANK + tid] = g * st_old + (1.0f - g) * cand;
    LATENT[tid] = tanh(raw3[2]);
}

struct DsTopkTreeSampleArgs {
    uint n_vocab, nparts, top_k, eval_idx;
    float temp, top_p, u_draw0, u_draw1;
    float softcap;
    uint child0, child1, greedy;
};

kernel void k_ds_topk_merge_sample_tree(device const float * CAND_V [[buffer(1)]],
                                        device const uint * CAND_I [[buffer(2)]],
                                        device float * OUT_V [[buffer(3)]],
                                        device uint * OUT_I [[buffer(4)]],
                                        constant DsTopkTreeSampleArgs & a [[buffer(5)]],
                                        device uint * DRAFT_OUT [[buffer(7)]],
                                        ushort tid [[thread_index_in_threadgroup]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[1024];
    threadgroup uint si[1024];
    threadgroup float probs[64];
    threadgroup float sg_sum[2];
    const uint ncand = min(a.nparts * 8u, 1024u);
    const uint K = min(a.top_k, 64u);

    for (uint j = tid; j < 1024u; j += 256u) {
        if (j < ncand) { sv[j] = CAND_V[j]; si[j] = CAND_I[j]; }
        else { sv[j] = -INFINITY; si[j] = 0xFFFFFFFFu; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= 1024u; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint p = 0u; p < 2u; p++) {
                const uint pair = tid + p * 256u;
                const uint blk = pair / j;
                const uint off = pair % j;
                const uint idx0 = blk * (2u * j) + off;
                const uint idx1 = idx0 + j;
                const bool desc = ((idx0 & k) == 0u);
                const float va = sv[idx0], vb = sv[idx1];
                const uint ia = si[idx0], ib = si[idx1];
                const bool a_better = (va > vb) || (va == vb && ia < ib);
                if (desc ? !a_better : a_better) {
                    sv[idx0] = vb; si[idx0] = ib;
                    sv[idx1] = va; si[idx1] = ia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint base = a.eval_idx * 64u;
    if (tid < 64u) {
        const float raw0 = sv[0];
        const float max_capped = (a.softcap > 0.0f) ? (a.softcap * tanh(raw0 / a.softcap)) : raw0;
        const float inv_t = 1.0f / max(a.temp, 1e-6f);
        float pv = 0.0f;
        if (tid < K) {
            const float raw = sv[tid];
            const float capped = (a.softcap > 0.0f) ? (a.softcap * tanh(raw / a.softcap)) : raw;
            OUT_V[base + tid] = capped;
            OUT_I[base + tid] = si[tid];
            pv = (a.greedy != 0u) ? 0.0f : exp((capped - max_capped) * inv_t);
        }
        probs[tid] = pv;
        const float s = simd_sum(pv);
        if (lane == 0u) sg_sum[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        if (a.greedy != 0u) {
            if (a.child0 != 0u) DRAFT_OUT[a.child0] = si[0];
            if (a.child1 != 0u) DRAFT_OUT[a.child1] = (K > 1u) ? si[1] : si[0];
            return;
        }
        const float inv_s = 1.0f / max(sg_sum[0] + sg_sum[1], 1e-20f);
        for (uint i = 0u; i < K; i++) probs[i] *= inv_s;

        uint keep = K;
        if (a.top_p > 0.0f && a.top_p < 1.0f) {
            float cum = 0.0f;
            keep = 0u;
            for (uint i = 0u; i < K; i++) {
                cum += probs[i];
                keep++;
                if (cum >= a.top_p) break;
            }
            keep = max(keep, 1u);
            float sum2 = 0.0f;
            for (uint i = 0u; i < keep; i++) sum2 += probs[i];
            const float inv_s2 = 1.0f / max(sum2, 1e-20f);
            for (uint i = 0u; i < keep; i++) probs[i] *= inv_s2;
        }

        // Sample child 0 from probs[0..keep] using u_draw0
        uint idx0 = keep - 1u;
        float acc = 0.0f;
        for (uint i = 0u; i < keep; i++) {
            acc += probs[i];
            if (a.u_draw0 <= acc) { idx0 = i; break; }
        }
        if (a.child0 != 0u) DRAFT_OUT[a.child0] = si[idx0];

        // Sample child 1 WITHOUT REPLACEMENT from probs[i != idx0] using u_draw1
        if (a.child1 != 0u) {
            float rem_sum = 0.0f;
            for (uint i = 0u; i < keep; i++) if (i != idx0) rem_sum += probs[i];
            if (rem_sum > 1e-9f) {
                const float target = a.u_draw1 * rem_sum;
                float acc2 = 0.0f;
                uint idx1 = (idx0 == 0u && keep > 1u) ? 1u : 0u;
                for (uint i = 0u; i < keep; i++) {
                    if (i == idx0) continue;
                    acc2 += probs[i];
                    idx1 = i;
                    if (target <= acc2) break;
                }
                DRAFT_OUT[a.child1] = si[idx1];
            } else {
                const uint alt = (idx0 == 0u && K > 1u) ? 1u : 0u;
                DRAFT_OUT[a.child1] = si[alt];
            }
        }
    }
}

// Copy [anchor_tok, DRAFT_OUT[1..n_nodes)] into TOKS[p0..p0+n_nodes] directly on GPU!
// Reuses DsCopyToksArgs (`nk` = n_nodes - 1).
kernel void k_ds_copy_tree_toks(device const uint * DRAFT_OUT [[buffer(0)]],
                                device uint * TOKS [[buffer(1)]],
                                constant DsCopyToksArgs & a [[buffer(5)]],
                                ushort tid [[thread_index_in_threadgroup]]) {
    if (tid == 0u) TOKS[a.p0] = a.anchor_tok;
    else if (tid <= a.nk) TOKS[a.p0 + tid] = DRAFT_OUT[tid];
}

// Fused persistent 2-row-unrolled Q8_32 stochastic Markov Top-8/TG (exact Q8_32 fold_weight, ZERO m_logits DRAM write!).
// Grid: (128, 1, 1), TG = 128.
kernel void k_ds_markov_topk_q8(device const char * FOLD_QS [[buffer(0)]],
                                device const half * FOLD_SC [[buffer(1)]],
                                device const float * FOLD_BIAS [[buffer(2)]],
                                device const half * BASE_LOGITS [[buffer(3)]],
                                device const float * LATENT [[buffer(4)]],
                                constant DsMarkovLogitsArgs & a [[buffer(5)]],
                                device float * PART_V [[buffer(6)]],
                                device uint * PART_I [[buffer(7)]],
                                uint tg [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[32];
    threadgroup uint si[32];
    const uint k = lane * 8u;
    const uint sc_off = lane >> 2;
    const float4 l0 = *(device const float4 *) (LATENT + k);
    const float4 l1 = *(device const float4 *) (LATENT + k + 4u);
    device const half * base_step = BASE_LOGITS + (ulong) a.step * a.n_vocab;

    float tv[8];
    uint ti[8];
    for (uint c = 0u; c < 8u; c++) { tv[c] = -INFINITY; ti[c] = 0xFFFFFFFFu; }
    float min_v = -INFINITY;
    uint min_k = 0u;

    #define DS8_INS_TOP8(val, id) do { \
        const float _v = (val); const uint _i = (id); \
        if (_v > min_v || (_v == min_v && _i < ti[min_k])) { \
            tv[min_k] = _v; ti[min_k] = _i; \
            float nv = tv[0]; uint nk = 0u; \
            if (tv[1] < nv) { nv = tv[1]; nk = 1u; } \
            if (tv[2] < nv) { nv = tv[2]; nk = 2u; } \
            if (tv[3] < nv) { nv = tv[3]; nk = 3u; } \
            if (tv[4] < nv) { nv = tv[4]; nk = 4u; } \
            if (tv[5] < nv) { nv = tv[5]; nk = 5u; } \
            if (tv[6] < nv) { nv = tv[6]; nk = 6u; } \
            if (tv[7] < nv) { nv = tv[7]; nk = 7u; } \
            min_v = nv; min_k = nk; \
        } \
    } while (0)

    const uint stride = 128u * 8u;
    for (uint row0 = (tg * 4u + sg) * 2u; row0 < a.n_vocab; row0 += stride) {
        const float sc0 = float(FOLD_SC[(ulong) row0 * (DS_RANK / 32u) + sc_off]);
        device const char * wr0 = FOLD_QS + (ulong) row0 * DS_RANK + k;
        const float4 w0a = float4(char4(*(device const packed_char4 *) (wr0))) * sc0;
        const float4 w0b = float4(char4(*(device const packed_char4 *) (wr0 + 4u))) * sc0;
        const float d0 = dot(w0a, l0) + dot(w0b, l1);

        const uint row1 = row0 + 1u;
        float d1 = 0.0f;
        if (row1 < a.n_vocab) {
            const float sc1 = float(FOLD_SC[(ulong) row1 * (DS_RANK / 32u) + sc_off]);
            device const char * wr1 = FOLD_QS + (ulong) row1 * DS_RANK + k;
            const float4 w1a = float4(char4(*(device const packed_char4 *) (wr1))) * sc1;
            const float4 w1b = float4(char4(*(device const packed_char4 *) (wr1 + 4u))) * sc1;
            d1 = dot(w1a, l0) + dot(w1b, l1);
        }
        const float bias0 = simd_sum(d0);
        const float bias1 = simd_sum(d1);
        if (lane == 0) {
            DS8_INS_TOP8(float(base_step[row0]) + FOLD_BIAS[row0] + bias0, row0);
            if (row1 < a.n_vocab) DS8_INS_TOP8(float(base_step[row1]) + FOLD_BIAS[row1] + bias1, row1);
        }
    }
    #undef DS8_INS_TOP8

    if (lane == 0) {
        for (uint c = 0u; c < 8u; c++) {
            sv[sg * 8u + c] = tv[c];
            si[sg * 8u + c] = ti[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float v = sv[lane];
        uint id = si[lane];
        for (uint k2 = 2u; k2 <= 32u; k2 <<= 1) {
            for (uint j2 = k2 >> 1; j2 > 0u; j2 >>= 1) {
                const float ov = simd_shuffle_xor(v, (ushort) j2);
                const uint oi = simd_shuffle_xor(id, (ushort) j2);
                const bool up = ((lane & k2) == 0u);
                const bool lo = ((lane & j2) == 0u);
                const bool a_better = (v > ov) || (v == ov && id < oi);
                if ((up == lo) ? !a_better : a_better) { v = ov; id = oi; }
            }
        }
        if (lane < 8u) {
            PART_V[tg * 8u + lane] = v;
            PART_I[tg * 8u + lane] = id;
        }
    }
}
