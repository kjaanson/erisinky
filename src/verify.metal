// ================================ Speculative Decoding Small-T (T <= 8) Verify Kernels ================================
// Included AFTER batch_opt.metal in Engine::load_with.
// Reuses: E, NH, NKV, HD, NREL, EXT, NEXP, TOPK, FF, QK_CLIP, REL_CLIP, KV_BLK, SWA_INNER_BLKS, SWA_OUTER_BLKS,
//   CS_NCH, SPARSE_NEG_INF, SPARSE_NEG_THR, block_q4_K, block_q6_K, block_q8_0, block_q5_0, scale_min_k4,
//   sigm, bf16f, GemmHArgs, Route3Args, ChunkWhtAttnArgs, TieredSwaChunkAttnArgs, SwaChunkPrepArgs,
//   KvPageSummary, KvPageWht2, comp_vec_idx, comp_word_off, kv_k_bits, kv_v_bits, kv_words_per_vec,
//   load_wht_v4, rademacher_sign, wht128_tg, swa_inner_vec_idx, cs_branch_base, kv_t.

#define VER_MAX_T 8

inline uint ver_tree_anc(uint lo, uint hi, uint gt) {
    return ((gt < 4u) ? (lo >> (gt * 8u)) : (hi >> ((gt - 4u) * 8u))) & 0xFFu;
}
inline uint ver_tree_dep(uint lo, uint hi, uint gt) {
    return ((gt < 4u) ? (lo >> (gt * 8u)) : (hi >> ((gt - 4u) * 8u))) & 0xFFu;
}
inline int ver_tree_par(uint lo, uint hi, uint node) {
    const uint b = ((node < 4u) ? (lo >> (node * 8u)) : (hi >> ((node - 4u) * 8u))) & 0xFFu;
    return (b == 0xFFu) ? -1 : (int) b;
}
inline ulong full_ver_vec_idx(uint slot_idx, uint kv, uint g, uint node) {
    return (((ulong) slot_idx * 2ul + (ulong) kv) * NKV + (ulong) g) * VER_MAX_T + (ulong) node;
}

// ============================================================================================================
// 1. Register-Direct Small-T (1 <= T <= 8) Segmented Linear Projections (Type & Exact-T Specialized!)
//    Zero local `float sumf[]` arrays (immune to Metal 4 array miscompilation & register spills!),
//    exact per-T scalar accumulators (zero wasted loads at T=1..3, 5..7), ~270+ GB/s on M5 Pro!
//    Takes standard GemmHArgs (tile_start counts nrows.div_ceil(4)); Grid: (total_tiles, 1, 1), TG = 128 (4 SGs).
// ============================================================================================================

#define MV_STORE(t_idx, sf) do { \
    const float y = simd_sum(sf); \
    if (lane == 0) { \
        if (S.hout != 0u) ((device half *) (A + S.out_off))[(ulong) (t_idx) * S.ldo + row] = half(y); \
        else A[S.out_off + (ulong) (t_idx) * S.ldo + row] = y; \
    } \
} while (0)

#define MV_Q4K_LOAD(ib) \
    device const block_q4_K * b = wb + (ib); \
    const uint q = *(device const uint *) (b->qs + 4 * lane); \
    float sc0, m0, sc1, m1; \
    scale_min_k4(2 * j, b->scales, sc0, m0); \
    scale_min_k4(2 * j + 1, b->scales, sc1, m1); \
    const float d = float(b->d), dm = float(b->dmin); \
    const float4 wl = fma(float4(q & 0xFu, (q >> 8) & 0xFu, (q >> 16) & 0xFu, (q >> 24) & 0xFu), d * sc0, -(dm * m0)); \
    const float4 wh = fma(float4((q >> 4) & 0xFu, (q >> 12) & 0xFu, (q >> 20) & 0xFu, (q >> 28) & 0xFu), d * sc1, -(dm * m1)); \
    const uint xoff = (uint) ((ib) * 256 + 64 * j + l0)

#define MV_Q4K_ACC(t_idx, sf) do { \
    device const half * xt = X + (ulong) (t_idx) * S.K + xoff; \
    (sf) += dot(wl, float4(*(device const half4 *) xt)) + dot(wh, float4(*(device const half4 *) (xt + 32))); \
} while (0)

template <int MAX_T>
kernel void k_mv_t_q4k(device const uchar * W [[buffer(0)]], device const uchar * PB [[buffer(1)]],
                       device float * A [[buffer(2)]], constant GemmHArgs & args [[buffer(5)]],
                       uint tg [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    uint si = 0u;
    while (si + 1u < args.nseg && tg >= args.seg[si + 1u].tile_start) si++;
    constant HSeg & S = args.seg[si];
    const uint row = (tg - S.tile_start) * 4u + sg;
    if (row >= S.nrows) return;
    const uint T = min(args.T, (uint) MAX_T);
    if (T == 0u) return;

    const ulong wbase = (ulong(S.w_hi) << 32) | ulong(S.w_lo);
    device const block_q4_K * wb = (device const block_q4_K *) ((S.wsrc ? PB : W) + wbase + (ulong) row * S.row_bytes);
    device const half * X = (device const half *) (A + S.xh_off);
    const int j = lane / 8, l0 = 4 * (lane % 8);
    const int nb = (int) (S.K / 256u);

    if (MAX_T <= 4) {
        if (T == 1u) {
            float s0 = 0.0f;
            for (int ib = 0; ib < nb; ib++) { MV_Q4K_LOAD(ib); MV_Q4K_ACC(0u, s0); }
            MV_STORE(0u, s0);
        } else if (T == 2u) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int ib = 0; ib < nb; ib++) { MV_Q4K_LOAD(ib); MV_Q4K_ACC(0u, s0); MV_Q4K_ACC(1u, s1); }
            MV_STORE(0u, s0); MV_STORE(1u, s1);
        } else if (T == 3u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            for (int ib = 0; ib < nb; ib++) { MV_Q4K_LOAD(ib); MV_Q4K_ACC(0u, s0); MV_Q4K_ACC(1u, s1); MV_Q4K_ACC(2u, s2); }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2);
        } else {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int ib = 0; ib < nb; ib++) { MV_Q4K_LOAD(ib); MV_Q4K_ACC(0u, s0); MV_Q4K_ACC(1u, s1); MV_Q4K_ACC(2u, s2); MV_Q4K_ACC(3u, s3); }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2); MV_STORE(3u, s3);
        }
    } else {
        if (T == 5u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;
            for (int ib = 0; ib < nb; ib++) {
                MV_Q4K_LOAD(ib);
                MV_Q4K_ACC(0u, s0); MV_Q4K_ACC(1u, s1); MV_Q4K_ACC(2u, s2); MV_Q4K_ACC(3u, s3); MV_Q4K_ACC(4u, s4);
            }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2); MV_STORE(3u, s3); MV_STORE(4u, s4);
        } else if (T == 6u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
            for (int ib = 0; ib < nb; ib++) {
                MV_Q4K_LOAD(ib);
                MV_Q4K_ACC(0u, s0); MV_Q4K_ACC(1u, s1); MV_Q4K_ACC(2u, s2); MV_Q4K_ACC(3u, s3); MV_Q4K_ACC(4u, s4); MV_Q4K_ACC(5u, s5);
            }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2); MV_STORE(3u, s3); MV_STORE(4u, s4); MV_STORE(5u, s5);
        } else if (T == 7u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f;
            for (int ib = 0; ib < nb; ib++) {
                MV_Q4K_LOAD(ib);
                MV_Q4K_ACC(0u, s0); MV_Q4K_ACC(1u, s1); MV_Q4K_ACC(2u, s2); MV_Q4K_ACC(3u, s3);
                MV_Q4K_ACC(4u, s4); MV_Q4K_ACC(5u, s5); MV_Q4K_ACC(6u, s6);
            }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2); MV_STORE(3u, s3);
            MV_STORE(4u, s4); MV_STORE(5u, s5); MV_STORE(6u, s6);
        } else {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int ib = 0; ib < nb; ib++) {
                MV_Q4K_LOAD(ib);
                MV_Q4K_ACC(0u, s0); MV_Q4K_ACC(1u, s1); MV_Q4K_ACC(2u, s2); MV_Q4K_ACC(3u, s3);
                MV_Q4K_ACC(4u, s4); MV_Q4K_ACC(5u, s5); MV_Q4K_ACC(6u, s6); MV_Q4K_ACC(7u, s7);
            }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2); MV_STORE(3u, s3);
            MV_STORE(4u, s4); MV_STORE(5u, s5); MV_STORE(6u, s6); MV_STORE(7u, s7);
        }
    }
}
#undef MV_Q4K_LOAD
#undef MV_Q4K_ACC
template [[host_name("k_mv_t_q4k_4")]] kernel void k_mv_t_q4k<4>(device const uchar *, device const uchar *, device float *, constant GemmHArgs &, uint, ushort, ushort);
template [[host_name("k_mv_t_q4k_8")]] kernel void k_mv_t_q4k<8>(device const uchar *, device const uchar *, device float *, constant GemmHArgs &, uint, ushort, ushort);

// Coalesced Q6_K small-T matvec: 32 lanes cooperate on 1 Q6_K superblock (8 contiguous weights/lane, 1 scale, zero spills!)
#define MV_Q6K_LOAD(ib) \
    device const block_q6_K * b = wb + (ib); \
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

#define MV_Q6K_ACC(t_idx, sf) do { \
    device const half * xt = X + (ulong) (t_idx) * S.K + xoff; \
    (sf) += dot(w0, float4(*(device const half4 *) xt)) + dot(w1, float4(*(device const half4 *) (xt + 4u))); \
} while (0)

template <int MAX_T>
kernel void k_mv_t_q6k(device const uchar * W [[buffer(0)]], device const uchar * PB [[buffer(1)]],
                       device float * A [[buffer(2)]], constant GemmHArgs & args [[buffer(5)]],
                       uint tg [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    uint si = 0u;
    while (si + 1u < args.nseg && tg >= args.seg[si + 1u].tile_start) si++;
    constant HSeg & S = args.seg[si];
    const uint row = (tg - S.tile_start) * 4u + sg;
    if (row >= S.nrows) return;
    const uint T = min(args.T, (uint) MAX_T);
    if (T == 0u) return;

    const ulong wbase = (ulong(S.w_hi) << 32) | ulong(S.w_lo);
    device const block_q6_K * wb = (device const block_q6_K *) ((S.wsrc ? PB : W) + wbase + (ulong) row * S.row_bytes);
    device const half * X = (device const half *) (A + S.xh_off);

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
    const int nb = (int) (S.K / 256u);

    if (MAX_T <= 4) {
        if (T == 1u) {
            float s0 = 0.0f;
            for (int ib = 0; ib < nb; ib++) { MV_Q6K_LOAD(ib); MV_Q6K_ACC(0u, s0); }
            MV_STORE(0u, s0);
        } else if (T == 2u) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int ib = 0; ib < nb; ib++) { MV_Q6K_LOAD(ib); MV_Q6K_ACC(0u, s0); MV_Q6K_ACC(1u, s1); }
            MV_STORE(0u, s0); MV_STORE(1u, s1);
        } else if (T == 3u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            for (int ib = 0; ib < nb; ib++) { MV_Q6K_LOAD(ib); MV_Q6K_ACC(0u, s0); MV_Q6K_ACC(1u, s1); MV_Q6K_ACC(2u, s2); }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2);
        } else {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int ib = 0; ib < nb; ib++) { MV_Q6K_LOAD(ib); MV_Q6K_ACC(0u, s0); MV_Q6K_ACC(1u, s1); MV_Q6K_ACC(2u, s2); MV_Q6K_ACC(3u, s3); }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2); MV_STORE(3u, s3);
        }
    } else {
        if (T == 5u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;
            for (int ib = 0; ib < nb; ib++) {
                MV_Q6K_LOAD(ib);
                MV_Q6K_ACC(0u, s0); MV_Q6K_ACC(1u, s1); MV_Q6K_ACC(2u, s2); MV_Q6K_ACC(3u, s3); MV_Q6K_ACC(4u, s4);
            }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2); MV_STORE(3u, s3); MV_STORE(4u, s4);
        } else if (T == 6u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
            for (int ib = 0; ib < nb; ib++) {
                MV_Q6K_LOAD(ib);
                MV_Q6K_ACC(0u, s0); MV_Q6K_ACC(1u, s1); MV_Q6K_ACC(2u, s2); MV_Q6K_ACC(3u, s3); MV_Q6K_ACC(4u, s4); MV_Q6K_ACC(5u, s5);
            }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2); MV_STORE(3u, s3); MV_STORE(4u, s4); MV_STORE(5u, s5);
        } else if (T == 7u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f;
            for (int ib = 0; ib < nb; ib++) {
                MV_Q6K_LOAD(ib);
                MV_Q6K_ACC(0u, s0); MV_Q6K_ACC(1u, s1); MV_Q6K_ACC(2u, s2); MV_Q6K_ACC(3u, s3);
                MV_Q6K_ACC(4u, s4); MV_Q6K_ACC(5u, s5); MV_Q6K_ACC(6u, s6);
            }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2); MV_STORE(3u, s3);
            MV_STORE(4u, s4); MV_STORE(5u, s5); MV_STORE(6u, s6);
        } else {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int ib = 0; ib < nb; ib++) {
                MV_Q6K_LOAD(ib);
                MV_Q6K_ACC(0u, s0); MV_Q6K_ACC(1u, s1); MV_Q6K_ACC(2u, s2); MV_Q6K_ACC(3u, s3);
                MV_Q6K_ACC(4u, s4); MV_Q6K_ACC(5u, s5); MV_Q6K_ACC(6u, s6); MV_Q6K_ACC(7u, s7);
            }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2); MV_STORE(3u, s3);
            MV_STORE(4u, s4); MV_STORE(5u, s5); MV_STORE(6u, s6); MV_STORE(7u, s7);
        }
    }
}
#undef MV_Q6K_LOAD
#undef MV_Q6K_ACC
template [[host_name("k_mv_t_q6k_4")]] kernel void k_mv_t_q6k<4>(device const uchar *, device const uchar *, device float *, constant GemmHArgs &, uint, ushort, ushort);
template [[host_name("k_mv_t_q6k_8")]] kernel void k_mv_t_q6k<8>(device const uchar *, device const uchar *, device float *, constant GemmHArgs &, uint, ushort, ushort);

#define MV_BF16_LOAD(k) \
    const ushort4 a4 = *(device const ushort4 *) (wp + (k)); \
    const ushort4 b4 = *(device const ushort4 *) (wp + (k) + 4u); \
    const float4 wa = float4(bf16f(a4.x), bf16f(a4.y), bf16f(a4.z), bf16f(a4.w)); \
    const float4 wb = float4(bf16f(b4.x), bf16f(b4.y), bf16f(b4.z), bf16f(b4.w))

#define MV_BF16_ACC(t_idx, sf) do { \
    device const half * xt = X + (ulong) (t_idx) * S.K + k; \
    (sf) += dot(wa, float4(*(device const half4 *) xt)) + dot(wb, float4(*(device const half4 *) (xt + 4u))); \
} while (0)

template <int MAX_T>
kernel void k_mv_t_bf16(device const uchar * W [[buffer(0)]], device const uchar * PB [[buffer(1)]],
                        device float * A [[buffer(2)]], constant GemmHArgs & args [[buffer(5)]],
                        uint tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    uint si = 0u;
    while (si + 1u < args.nseg && tg >= args.seg[si + 1u].tile_start) si++;
    constant HSeg & S = args.seg[si];
    const uint row = (tg - S.tile_start) * 4u + sg;
    if (row >= S.nrows) return;
    const uint T = min(args.T, (uint) MAX_T);
    if (T == 0u) return;

    const ulong wbase = (ulong(S.w_hi) << 32) | ulong(S.w_lo);
    device const ushort * wp = (device const ushort *) ((S.wsrc ? PB : W) + wbase + (ulong) row * S.row_bytes);
    device const half * X = (device const half *) (A + S.xh_off);

    if (MAX_T <= 4) {
        if (T == 1u) {
            float s0 = 0.0f;
            for (uint k = lane * 8u; k < S.K; k += 256u) { MV_BF16_LOAD(k); MV_BF16_ACC(0u, s0); }
            MV_STORE(0u, s0);
        } else if (T == 2u) {
            float s0 = 0.0f, s1 = 0.0f;
            for (uint k = lane * 8u; k < S.K; k += 256u) { MV_BF16_LOAD(k); MV_BF16_ACC(0u, s0); MV_BF16_ACC(1u, s1); }
            MV_STORE(0u, s0); MV_STORE(1u, s1);
        } else if (T == 3u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            for (uint k = lane * 8u; k < S.K; k += 256u) { MV_BF16_LOAD(k); MV_BF16_ACC(0u, s0); MV_BF16_ACC(1u, s1); MV_BF16_ACC(2u, s2); }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2);
        } else {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint k = lane * 8u; k < S.K; k += 256u) { MV_BF16_LOAD(k); MV_BF16_ACC(0u, s0); MV_BF16_ACC(1u, s1); MV_BF16_ACC(2u, s2); MV_BF16_ACC(3u, s3); }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2); MV_STORE(3u, s3);
        }
    } else {
        if (T == 5u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;
            for (uint k = lane * 8u; k < S.K; k += 256u) {
                MV_BF16_LOAD(k);
                MV_BF16_ACC(0u, s0); MV_BF16_ACC(1u, s1); MV_BF16_ACC(2u, s2); MV_BF16_ACC(3u, s3); MV_BF16_ACC(4u, s4);
            }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2); MV_STORE(3u, s3); MV_STORE(4u, s4);
        } else if (T == 6u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
            for (uint k = lane * 8u; k < S.K; k += 256u) {
                MV_BF16_LOAD(k);
                MV_BF16_ACC(0u, s0); MV_BF16_ACC(1u, s1); MV_BF16_ACC(2u, s2); MV_BF16_ACC(3u, s3); MV_BF16_ACC(4u, s4); MV_BF16_ACC(5u, s5);
            }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2); MV_STORE(3u, s3); MV_STORE(4u, s4); MV_STORE(5u, s5);
        } else if (T == 7u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f;
            for (uint k = lane * 8u; k < S.K; k += 256u) {
                MV_BF16_LOAD(k);
                MV_BF16_ACC(0u, s0); MV_BF16_ACC(1u, s1); MV_BF16_ACC(2u, s2); MV_BF16_ACC(3u, s3);
                MV_BF16_ACC(4u, s4); MV_BF16_ACC(5u, s5); MV_BF16_ACC(6u, s6);
            }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2); MV_STORE(3u, s3);
            MV_STORE(4u, s4); MV_STORE(5u, s5); MV_STORE(6u, s6);
        } else {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (uint k = lane * 8u; k < S.K; k += 256u) {
                MV_BF16_LOAD(k);
                MV_BF16_ACC(0u, s0); MV_BF16_ACC(1u, s1); MV_BF16_ACC(2u, s2); MV_BF16_ACC(3u, s3);
                MV_BF16_ACC(4u, s4); MV_BF16_ACC(5u, s5); MV_BF16_ACC(6u, s6); MV_BF16_ACC(7u, s7);
            }
            MV_STORE(0u, s0); MV_STORE(1u, s1); MV_STORE(2u, s2); MV_STORE(3u, s3);
            MV_STORE(4u, s4); MV_STORE(5u, s5); MV_STORE(6u, s6); MV_STORE(7u, s7);
        }
    }
}
#undef MV_BF16_LOAD
#undef MV_BF16_ACC
#undef MV_STORE
template [[host_name("k_mv_t_bf16_4")]] kernel void k_mv_t_bf16<4>(device const uchar *, device const uchar *, device float *, constant GemmHArgs &, uint, ushort, ushort);
template [[host_name("k_mv_t_bf16_8")]] kernel void k_mv_t_bf16<8>(device const uchar *, device const uchar *, device float *, constant GemmHArgs &, uint, ushort, ushort);

kernel void k_mv_t(device const uchar * W [[buffer(0)]], device const uchar * PB [[buffer(1)]],
                   device float * A [[buffer(2)]], constant GemmHArgs & args [[buffer(5)]],
                   uint tg [[threadgroup_position_in_grid]],
                   ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]]) {
    uint si = 0u;
    while (si + 1u < args.nseg && tg >= args.seg[si + 1u].tile_start) si++;
    constant HSeg & S = args.seg[si];
    const uint row = (tg - S.tile_start) * 4u + sg;
    if (row >= S.nrows) return;
    const uint T = min(args.T, (uint) VER_MAX_T);
    if (T == 0u) return;

    const ulong wbase = (ulong(S.w_hi) << 32) | ulong(S.w_lo);
    device const uchar * rowp = (S.wsrc ? PB : W) + wbase + (ulong) row * S.row_bytes;
    device const half * X = (device const half *) (A + S.xh_off);

    float sumf[VER_MAX_T];
    for (int t = 0; t < VER_MAX_T; t++) sumf[t] = 0.0f;

    if (S.wtype == 12u) {
        // Q4_K: superblock-per-simdgroup (matches k_moe_dir_gu_dyn8 ~280 GB/s on M5 Pro)
        const int j = lane / 8, l0 = 4 * (lane % 8);
        const int nb = (int) (S.K / 256u);
        device const block_q4_K * wb = (device const block_q4_K *) rowp;
        for (int ib = 0; ib < nb; ib++) {
            device const block_q4_K * b = wb + ib;
            const uint q = *(device const uint *) (b->qs + 4 * lane);
            float sc0, m0, sc1, m1;
            scale_min_k4(2 * j, b->scales, sc0, m0);
            scale_min_k4(2 * j + 1, b->scales, sc1, m1);
            const float d = float(b->d), dm = float(b->dmin);
            const float4 wl = fma(float4(q & 0xFu, (q >> 8) & 0xFu, (q >> 16) & 0xFu, (q >> 24) & 0xFu), d * sc0, -(dm * m0));
            const float4 wh = fma(float4((q >> 4) & 0xFu, (q >> 12) & 0xFu, (q >> 20) & 0xFu, (q >> 28) & 0xFu), d * sc1, -(dm * m1));
            const uint xoff = (uint) (ib * 256 + 64 * j + l0);
            for (uint t = 0u; t < T; t++) {
                device const half * xt = X + (ulong) t * S.K + xoff;
                sumf[t] += dot(wl, float4(*(device const half4 *) xt)) + dot(wh, float4(*(device const half4 *) (xt + 32)));
            }
        }
    } else if (S.wtype == 14u) {
        // Q6_K: 32 lanes cooperate per 256-weight superblock (8 contiguous weights per lane sharing 1 scale)
        const uint n = lane >> 4;          // 0..1 (128-weight half)
        const uint g = (lane >> 2) & 3u;   // 0..3 (32-weight quarter)
        const uint sub = lane & 3u;        // 0..3 (8-weight slice)
        const uint l0 = sub * 8u;
        const uint s4 = (g >> 1) * 4u;
        const uint s2 = g * 2u;
        const uint sc_idx = 8u * n + (sub >> 1) + 2u * g;
        const uint ql_off = 64u * n + (g & 1u) * 32u + l0;
        const uint qh_off = 32u * n + l0;
        const uint x_in_blk = 128u * n + 32u * g + l0;
        const int nb = (int) (S.K / 256u);
        device const block_q6_K * wb = (device const block_q6_K *) rowp;
        for (int ib = 0; ib < nb; ib++) {
            device const block_q6_K * b = wb + ib;
            const float df = float(b->d) * float(b->scales[sc_idx]);
            device const uchar * ql = b->ql + ql_off;
            device const uchar * qh = b->qh + qh_off;
            float4 w0, w1;
            w0[0] = float(int(((ql[0] >> s4) & 0xFu) | (((qh[0] >> s2) & 3u) << 4)) - 32) * df;
            w0[1] = float(int(((ql[1] >> s4) & 0xFu) | (((qh[1] >> s2) & 3u) << 4)) - 32) * df;
            w0[2] = float(int(((ql[2] >> s4) & 0xFu) | (((qh[2] >> s2) & 3u) << 4)) - 32) * df;
            w0[3] = float(int(((ql[3] >> s4) & 0xFu) | (((qh[3] >> s2) & 3u) << 4)) - 32) * df;
            w1[0] = float(int(((ql[4] >> s4) & 0xFu) | (((qh[4] >> s2) & 3u) << 4)) - 32) * df;
            w1[1] = float(int(((ql[5] >> s4) & 0xFu) | (((qh[5] >> s2) & 3u) << 4)) - 32) * df;
            w1[2] = float(int(((ql[6] >> s4) & 0xFu) | (((qh[6] >> s2) & 3u) << 4)) - 32) * df;
            w1[3] = float(int(((ql[7] >> s4) & 0xFu) | (((qh[7] >> s2) & 3u) << 4)) - 32) * df;
            const uint xoff = (uint) ib * 256u + x_in_blk;
            for (uint t = 0u; t < T; t++) {
                device const half * xt = X + (ulong) t * S.K + xoff;
                sumf[t] += dot(w0, float4(*(device const half4 *) xt)) + dot(w1, float4(*(device const half4 *) (xt + 4)));
            }
        }
    } else if (S.wtype == 30u) {
        // BF16: 8 weights per lane per stride of 256 (works for any K % 8 == 0: 64, 256, 2304, 3072, 4608, 9216)
        device const ushort * wp = (device const ushort *) rowp;
        for (uint k = lane * 8u; k < S.K; k += 256u) {
            const ushort4 a = *(device const ushort4 *) (wp + k);
            const ushort4 b = *(device const ushort4 *) (wp + k + 4u);
            const float4 wa = float4(bf16f(a.x), bf16f(a.y), bf16f(a.z), bf16f(a.w));
            const float4 wb = float4(bf16f(b.x), bf16f(b.y), bf16f(b.z), bf16f(b.w));
            for (uint t = 0u; t < T; t++) {
                device const half * xt = X + (ulong) t * S.K + k;
                sumf[t] += dot(wa, float4(*(device const half4 *) xt)) + dot(wb, float4(*(device const half4 *) (xt + 4)));
            }
        }
    } else if (S.wtype == 8u) {
        // Q8_0: 32 weights per block
        const int nb = (int) (S.K / 32u);
        for (int ib = lane; ib < nb; ib += 32) {
            device const block_q8_0 * bq = (device const block_q8_0 *) rowp + ib;
            const float d = float(bq->d);
            device const packed_char4 * q = (device const packed_char4 *) bq->qs;
            char4 qv[8];
            for (int i = 0; i < 8; i++) qv[i] = char4(q[i]);
            for (uint t = 0u; t < T; t++) {
                device const half4 * xp = (device const half4 *) (X + (ulong) t * S.K + (ulong) ib * 32ul);
                float s = 0.0f;
                for (int i = 0; i < 8; i++) s += dot(float4(xp[i]), float4(qv[i]));
                sumf[t] += s * d;
            }
        }
    } else {
        // Q5_0: 32 weights per block
        const int nb = (int) (S.K / 32u);
        for (int ib = lane; ib < nb; ib += 32) {
            device const block_q5_0 * bq = (device const block_q5_0 *) rowp + ib;
            const float d = float(bq->d);
            const ushort4 qa = ushort4(((device const packed_ushort4 *) bq->qs)[0]);
            const ushort4 qb = ushort4(((device const packed_ushort4 *) bq->qs)[1]);
            const uint4 vv = uint4(uint(qa.x) | (uint(qa.y) << 16), uint(qa.z) | (uint(qa.w) << 16),
                                   uint(qb.x) | (uint(qb.y) << 16), uint(qb.z) | (uint(qb.w) << 16));
            const uint hb_lo = ((device const ushort *) bq->qh)[0];
            const uint hb_hi = ((device const ushort *) bq->qh)[1];
            char4 qv[8];
            for (int i = 0; i < 4; i++) {
                const uint n0 = vv[i] & 0x0F0F0F0Fu;
                const uint h0 = (((hb_lo >> (4 * i)) & 0xFu) * 0x00204081u) & 0x01010101u;
                qv[i] = as_type<char4>(n0 | ((0x01010101u - h0) * 0xF0u));
                const uint n1 = (vv[i] >> 4) & 0x0F0F0F0Fu;
                const uint h1 = (((hb_hi >> (4 * i)) & 0xFu) * 0x00204081u) & 0x01010101u;
                qv[4 + i] = as_type<char4>(n1 | ((0x01010101u - h1) * 0xF0u));
            }
            for (uint t = 0u; t < T; t++) {
                device const half4 * xp = (device const half4 *) (X + (ulong) t * S.K + (ulong) ib * 32ul);
                float s = 0.0f;
                for (int i = 0; i < 8; i++) s += dot(float4(xp[i]), float4(qv[i]));
                sumf[t] += s * d;
            }
        }
    }

    for (uint t = 0u; t < T; t++) {
        const float y = simd_sum(sumf[t]);
        if (lane == 0) {
            if (S.hout != 0u) ((device half *) (A + S.out_off))[(ulong) t * S.ldo + row] = half(y);
            else A[S.out_off + (ulong) t * S.ldo + row] = y;
        }
    }
}

// ============================================================================================================
// 2. k_moe_route_v: Batch-invariant 2-class small-T (T <= 8) MoE router:
//      class 0: 1 <= cnt <= 4 -> k_moe_dir_gu_dyn4 (FF/4) / k_moe_dir_dn_dyn4 (E/4) [low reg pressure -> 2x occupancy!]
//      class 1: cnt >= 5      -> k_moe_dir_gu_dyn8 (FF/4) / k_moe_dir_dn_dyn8 (E/4)
//    Using the unified `k_moe_dir_*_dyn` arithmetic across ALL cnt=1..8 guarantees 100% bit-exact batch invariance
//    (zero rejected-draft-tail leakage via cnt 1->2 kernel switching) AND eliminates 1 indirect dispatch per layer!
//    Reuses Route3Args layout verbatim (`tiles_off[0..1]`). Deterministic slot order for T <= 8! Grid: (1,1,1), TG=1024.
// ============================================================================================================
kernel void k_moe_route_v(device float * A [[buffer(2)]], constant Route3Args & a [[buffer(5)]],
                          ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint cnt[NEXP];
    threadgroup uint off[NEXP], toff[2][NEXP];
    threadgroup uchar sel_e[64];
    if (tid < NEXP) {
        atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = min(a.T * TOPK, 64u);
    if (tid < n) {
        const uint e = (uint) A[a.sel_off + (tid / TOPK) * 16u + (tid % TOPK)];
        sel_e[tid] = (uchar) e;
        atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint s = 0u, ts[2] = {0u, 0u};
        for (int e = 0; e < NEXP; e++) {
            const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            off[e] = s; s += c;
            toff[0][e] = ts[0]; toff[1][e] = ts[1];
            if (c >= 1u && c <= 4u) ts[0] += 1u;
            else if (c >= 5u) ts[1] += 1u;
        }
        device uint * ind = (device uint *) (A + a.ind_off);
        // ind[0..1]: GU (dyn4, dyn8), ind[2..3]: DOWN (dyn4, dyn8)
        ind[0 * 4 + 0] = ts[0]; ind[0 * 4 + 1] = FF / 4u; ind[0 * 4 + 2] = 1u; ind[0 * 4 + 3] = ts[0];
        ind[1 * 4 + 0] = ts[1]; ind[1 * 4 + 1] = FF / 4u; ind[1 * 4 + 2] = 1u; ind[1 * 4 + 3] = ts[1];
        ind[2 * 4 + 0] = ts[0]; ind[2 * 4 + 1] = E / 4u;  ind[2 * 4 + 2] = 1u; ind[2 * 4 + 3] = ts[0];
        ind[3 * 4 + 0] = ts[1]; ind[3 * 4 + 1] = E / 4u;  ind[3 * 4 + 2] = 1u; ind[3 * 4 + 3] = ts[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint * perm = (device uint *) (A + a.perm_off);
    device uint * inv = (device uint *) (A + a.inv_off);
    if (tid < NEXP) {
        const uint c = atomic_load_explicit(&cnt[tid], memory_order_relaxed);
        if (c > 0u) {
            uint slot = off[tid];
            for (uint i = 0u; i < n; i++) {
                if ((uint) sel_e[i] == tid) {
                    const uint t = i / TOPK, k = i % TOPK;
                    perm[slot] = t;
                    inv[i] = slot;
                    A[a.aw_off + slot] = A[a.sel_off + t * 16u + TOPK + k];
                    slot++;
                }
            }
            const uint cls = (c <= 4u) ? 0u : 1u;
            device uint * tt = (device uint *) (A + a.tiles_off[cls]) + toff[cls][tid] * 4u;
            tt[0] = tid; tt[1] = off[tid]; tt[2] = c; tt[3] = 0u;
        }
    }
}

// ============================================================================================================
// 3. Deferred Zero-Corruption Conv-State, Dense-SWA, and 4-Visit DSpark Tap Capture Kernels
// ============================================================================================================

struct CsStashArgs { uint x_off, ldx, slot, ch_base, nch, T, pad0, pad1; };

// Save raw pre-conv x[0..T][0..nch) into CS_RING[slot][ch_base..ch_base+nch][0..8] (f32 for Dense)
// Grid: (nch.div_ceil(256), T, 1), TG = 256.
kernel void k_cs_stash_f32(device const float * A [[buffer(2)]], device float * RING [[buffer(8)]],
                           constant CsStashArgs & a [[buffer(5)]],
                           uint2 tgp [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    const uint c = tgp.x * 256u + tid;
    const uint t = tgp.y;
    if (c >= a.nch || t >= a.T) return;
    const ulong dst = ((ulong) a.slot * CS_NCH + (ulong) (a.ch_base + c)) * VER_MAX_T + t;
    RING[dst] = A[a.x_off + (ulong) t * a.ldx + c];
}

// Save raw pre-conv x[0..T][0..nch) into CS_RING_HCS[slot][ch_base..ch_base+nch][0..8] (half for Sparse)
// Grid: (nch.div_ceil(256), T, 1), TG = 256.
kernel void k_cs_stash_hcs(device const float * A [[buffer(2)]], device half * RING [[buffer(8)]],
                           constant CsStashArgs & a [[buffer(5)]],
                           uint2 tgp [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    const uint c = tgp.x * 256u + tid;
    const uint t = tgp.y;
    if (c >= a.nch || t >= a.T) return;
    const ulong dst = ((ulong) a.slot * CS_NCH + (ulong) (a.ch_base + c)) * VER_MAX_T + t;
    RING[dst] = half(A[a.x_off + (ulong) t * a.ldx + c]);
}

struct CsCommitArgs { uint n_acc, p0, seq_cs, max_batch, path_lo, path_hi, pad0, pad1; };

// Commit accepted path[0..n_acc) tokens from CS_RING into Dense FP32 eng.cs across ALL 48 slots x CS_NCH.
// Grid: (CS_NCH.div_ceil(256), 48, 1), TG = 256.
kernel void k_cs_commit_f32(device float * CS [[buffer(4)]], device const float * RING [[buffer(8)]],
                            constant CsCommitArgs & a [[buffer(5)]],
                            uint2 tgp [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]]) {
    const uint ch = tgp.x * 256u + tid;
    const uint slot = tgp.y;
    if (ch >= CS_NCH || a.n_acc == 0u) return;
    const uint n = min(a.n_acc, (uint) VER_MAX_T);
    device float * h = CS + ((ulong) slot * CS_NCH + ch) * 3ul;
    device const float * r = RING + ((ulong) slot * CS_NCH + ch) * VER_MAX_T;
    float seq[3 + VER_MAX_T];
    seq[0] = h[0]; seq[1] = h[1]; seq[2] = h[2];
    for (uint i = 0u; i < n; i++) seq[3u + i] = r[ver_tree_dep(a.path_lo, a.path_hi, i)];
    h[0] = seq[n + 0u];
    h[1] = seq[n + 1u];
    h[2] = seq[n + 2u];
}

// Commit accepted path[0..n_acc) tokens from CS_RING_HCS into Sparse FP16 slot-major ring cs_pool_hcs across ALL 48 slots.
// Grid: (CS_NCH.div_ceil(256), 48, 1), TG = 256.
kernel void k_cs_commit_hcs(device half * POOL [[buffer(4)]], device const half * RING [[buffer(8)]],
                            constant CsCommitArgs & a [[buffer(5)]],
                            uint2 tgp [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]]) {
    const uint ch = tgp.x * 256u + tid;
    const uint slot = tgp.y;
    if (ch >= CS_NCH || a.n_acc == 0u) return;
    const uint n = min(a.n_acc, (uint) VER_MAX_T);
    uint branch, lc, dim;
    if (ch < NKV * HD) { branch = 0u; lc = ch; dim = NKV * HD; }
    else if (ch < 2u * NKV * HD) { branch = 1u; lc = ch - NKV * HD; dim = NKV * HD; }
    else if (ch < 2u * NKV * HD + E) { branch = 2u; lc = ch - 2u * NKV * HD; dim = E; }
    else { branch = 3u; lc = ch - (2u * NKV * HD + E); dim = E; }

    device half * hb = POOL + cs_branch_base(slot, branch, a.max_batch) + (ulong) a.seq_cs * (3ul * dim);
    const uint t0 = a.p0 % 3u;
    const uint t1 = (t0 == 2u) ? 0u : (t0 + 1u);
    const uint t2 = (t1 == 2u) ? 0u : (t1 + 1u);
    device const half * r = RING + ((ulong) slot * CS_NCH + ch) * VER_MAX_T;
    half seq[3 + VER_MAX_T];
    seq[0] = hb[(ulong) t0 * dim + lc];
    seq[1] = hb[(ulong) t1 * dim + lc];
    seq[2] = hb[(ulong) t2 * dim + lc];
    for (uint i = 0u; i < n; i++) seq[3u + i] = r[ver_tree_dep(a.path_lo, a.path_hi, i)];

    const uint nt0 = (a.p0 + n) % 3u;
    const uint nt1 = (nt0 == 2u) ? 0u : (nt0 + 1u);
    const uint nt2 = (nt1 == 2u) ? 0u : (nt1 + 1u);
    hb[(ulong) nt0 * dim + lc] = seq[n + 0u];
    hb[(ulong) nt1 * dim + lc] = seq[n + 1u];
    hb[(ulong) nt2 * dim + lc] = seq[n + 2u];
}

// Stash Dense SWA [0..T) prepared (K, V) from arena linear scratch (b.sk/b.sv) into SWA_VER[swa_idx][2][NKV][8][HD].
// Grid: (T, NKV, 1), TG = 128.
struct SwaStashDenseArgs { uint sk_off, sv_off, scap, p0; int kpos0; uint swa_idx, T, pad0; };
kernel void k_swa_stash_dense(device const float * A [[buffer(2)]], device half * SWA_VER [[buffer(8)]],
                              constant SwaStashDenseArgs & a [[buffer(5)]],
                              uint2 tgp [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tgp.x, g = tgp.y;
    if (t >= a.T) return;
    const uint sidx = (uint) ((int) (a.p0 + t) - a.kpos0);
    device const half * sk = (device const half *) (A + a.sk_off) + ((ulong) g * a.scap + sidx) * HD;
    device const half * sv = (device const half *) (A + a.sv_off) + ((ulong) g * a.scap + sidx) * HD;
    const ulong base = ((ulong) a.swa_idx * 2ul * NKV) * VER_MAX_T * HD;
    SWA_VER[base + ((0ul * NKV + g) * VER_MAX_T + t) * HD + tid] = sk[tid];
    SWA_VER[base + ((1ul * NKV + g) * VER_MAX_T + t) * HD + tid] = sv[tid];
}

// Commit accepted [0..n_acc) from SWA_VER into Dense eng.kv_swa ring across ALL 40 SWA slots.
// Grid: (n_acc, NKV, 40), TG = 128.
struct SwaCommitDenseArgs { uint p0, n_acc, swa_cap, pad0; };
kernel void k_swa_commit_dense(device half * KV_SWA [[buffer(3)]], device const half * SWA_VER [[buffer(8)]],
                               constant SwaCommitDenseArgs & a [[buffer(5)]],
                               uint3 tgp [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tgp.x, g = tgp.y, swa_idx = tgp.z;
    if (t >= a.n_acc) return;
    const uint ring_pos = (a.p0 + t) % a.swa_cap;
    const ulong src_base = ((ulong) swa_idx * 2ul * NKV) * VER_MAX_T * HD;
    const ulong dst_k = (((ulong) swa_idx * 2ul + 0ul) * NKV + g) * a.swa_cap * HD + (ulong) ring_pos * HD;
    const ulong dst_v = (((ulong) swa_idx * 2ul + 1ul) * NKV + g) * a.swa_cap * HD + (ulong) ring_pos * HD;
    KV_SWA[dst_k + tid] = SWA_VER[src_base + ((0ul * NKV + g) * VER_MAX_T + t) * HD + tid];
    KV_SWA[dst_v + tid] = SWA_VER[src_base + ((1ul * NKV + g) * VER_MAX_T + t) * HD + tid];
}

// Capture target hidden-state tap [0..T][E] (f32 -> fp16) into TAPS[tap_idx][0..tap_stride][E] for DSpark (visits 5, 23, 41, 48).
// Grid: (E.div_ceil(256), T, 1), TG = 256.
struct TapCaptureArgs { uint src_off, tap_idx, T, tap_stride; };
kernel void k_tap_capture_f16(device const float * A [[buffer(2)]], device half * TAPS [[buffer(9)]],
                              constant TapCaptureArgs & a [[buffer(5)]],
                              uint2 tgp [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]]) {
    const uint c = tgp.x * 256u + tid;
    const uint t = tgp.y;
    if (c >= E || t >= a.T) return;
    TAPS[((ulong) a.tap_idx * a.tap_stride + t) * E + c] = half(A[a.src_off + (ulong) t * E + c]);
}

// ============================================================================================================
// 4. k_attn_verify_dense + k_attn_combine_verify: Split-K query-tiled Dense FP16 causal attention (T <= 8)
//    Grid: (nsplit, NH, 1) (1 query head per TG = 24*nsplit TGs!), TG = 128 (4 SGs).
//    Holds half4 qs4[8][32] (2 KiB) + float rs[8][16] (512 B) + os_[4][8][32] (16 KiB) in TG SRAM -> 0 spills!
// ============================================================================================================
struct DenseVerifyAttnArgs {
    uint T, p0, cap, k_base;
    uint v_base, window, qp_off, rp_off;
    uint sink_off, gate_off, part_off, out_off;
    uint relbias_w, nsplit, kps; int kpos0;
};

template <int MAX_T>
kernel void k_attn_verify_dense_t(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                                  device const half * KV [[buffer(3)]],
                                  constant DenseVerifyAttnArgs & a [[buffer(5)]],
                                  device const half * SWA_VER [[buffer(9)]],
                                  uint3 tgp [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 qs4[MAX_T][HD / 4];
    threadgroup float rs[MAX_T][NREL];
    threadgroup float t_sink[MAX_T];
    threadgroup float ms_[4][MAX_T], ls_[4][MAX_T];
    threadgroup half4 os_[4][MAX_T][32];

    const uint sp = tgp.x, H = tgp.y, t0 = tgp.z * (uint) MAX_T, g = H / 3u;
    if (t0 >= a.T) return;
    const uint T = min(a.T - t0, (uint) MAX_T);

    // Keys visible to ANY query in [p0 .. p0 + a.T - 1]: [first_pos .. p0 + a.T - 1]
    const uint max_pos = a.p0 + a.T - 1u;
    const uint first_pos = (a.window > 0u && a.p0 + 1u > a.window) ? (a.p0 + 1u - a.window) : 0u;
    const uint nkeys = max_pos + 1u - first_pos;
    const uint j0 = sp * a.kps;
    const uint j1 = min(nkeys, j0 + a.kps);

    if (j0 >= nkeys) {
        device float * P = A + a.part_off;
        for (uint t = 0u; t < T; t++) {
            device float * Ph = P + ((ulong) ((t0 + t) * NH + H) * a.nsplit + sp) * (HD + 2u);
            if (tid == 0) { Ph[0] = SPARSE_NEG_INF; Ph[1] = 0.0f; }
            Ph[2u + tid] = 0.0f;
        }
        return;
    }

    device const half * qp = (device const half *) (A + a.qp_off);
    for (uint t = 0u; t < T; t++) {
        const uint gt = t0 + t;
        ((threadgroup half *) qs4[t])[tid] = qp[(ulong) gt * (NH * HD) + H * HD + tid];
        if (tid < NREL) rs[t][tid] = A[a.rp_off + (ulong) gt * (NH * NREL) + H * NREL + tid];
        if (tid == 0) t_sink[t] = A[a.sink_off + (ulong) gt * NH + H];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float * relb = (device const float *) (PB + a.relbias_w);
    device const half * kbase = KV + a.k_base + (ulong) g * a.cap * HD;
    device const half * vbase = KV + a.v_base + (ulong) g * a.cap * HD;
    const uint swa_idx = (uint) a.kpos0;
    device const half * swa_k_ver = SWA_VER + (((ulong) swa_idx * 2ul + 0ul) * NKV + g) * VER_MAX_T * HD;
    device const half * swa_v_ver = SWA_VER + (((ulong) swa_idx * 2ul + 1ul) * NKV + g) * VER_MAX_T * HD;

    const ushort kk = lane / 4, pp = lane % 4;
    float m[MAX_T], l[MAX_T];
    float4 o[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) {
        m[t] = SPARSE_NEG_INF;
        l[t] = 0.0f;
        o[t] = 0.0f;
    }

    for (uint jb = j0 + sg * 8u; jb < j1; jb += 32u) {
        const uint j = jb + kk;
        const bool jvalid = j < j1;
        const uint p = first_pos + min(j, j1 - 1u);
        float acc[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) acc[t] = 0.0f;

        if (jvalid) {
            device const half4 * kr;
            if (a.window > 0u) {
                kr = (p < a.p0)
                    ? (device const half4 *) (kbase + (ulong) (p % a.cap) * HD + pp * 32u)
                    : (device const half4 *) (swa_k_ver + (ulong) (p - a.p0) * HD + pp * 32u);
            } else {
                kr = (device const half4 *) (kbase + (ulong) p * HD + pp * 32u);
            }
            for (int c = 0; c < 8; c++) {
                const float4 kf = float4(kr[c]);
                #pragma unroll
                for (uint t = 0u; t < (uint) MAX_T; t++) {
                    if (t < T) acc[t] += dot(float4(qs4[t][pp * 8 + c]), kf);
                }
            }
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) {
                if (t < T) {
                    const uint qp_pos = a.p0 + t0 + t;
                    if (p <= qp_pos) {
                        const uint d = qp_pos - p;
                        if (d < EXT) {
                            const float4 bb = *(device const float4 *) (relb + d * NREL + pp * 4u);
                            acc[t] += dot(*(threadgroup const float4 *) (&rs[t][pp * 4]), bb);
                        }
                    }
                }
            }
        }

        float pr[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) {
            pr[t] = 0.0f;
            if (t < T) {
                float scv = acc[t];
                scv += simd_shuffle_xor(scv, 1); scv += simd_shuffle_xor(scv, 2);
                const uint qp_pos = a.p0 + t0 + t;
                const bool vt = jvalid && (p <= qp_pos) && (a.window == 0u || (qp_pos - p) < a.window);
                scv = vt ? (scv - t_sink[t]) : SPARSE_NEG_INF;
                const float blk_mx = simd_max(scv);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = max(m[t], blk_mx);
                    const float sc = (m[t] > SPARSE_NEG_THR) ? exp(m[t] - mx) : 0.0f;
                    pr[t] = vt ? exp(scv - mx) : 0.0f;
                    l[t] = l[t] * sc + simd_sum(pr[t]) * 0.25f;
                    m[t] = mx;
                    o[t] *= sc;
                }
            }
        }

        for (ushort q2 = 0; q2 < 8; q2++) {
            const uint jq = jb + q2;
            if (jq >= j1) break;
            const uint pq = first_pos + jq;
            float4 v;
            if (a.window > 0u) {
                v = (pq < a.p0)
                    ? float4(*(device const half4 *) (vbase + (ulong) (pq % a.cap) * HD + lane * 4u))
                    : float4(*(device const half4 *) (swa_v_ver + (ulong) (pq - a.p0) * HD + lane * 4u));
            } else {
                v = float4(*(device const half4 *) (vbase + (ulong) pq * HD + lane * 4u));
            }
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) {
                if (t < T) o[t] += simd_shuffle(pr[t], q2 * 4) * v;
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) { ms_[sg][t] = m[t]; ls_[sg][t] = l[t]; }
    }
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) {
        if (t < T) {
            const float inv_l = (l[t] > 0.0f) ? (1.0f / l[t]) : 0.0f;
            os_[sg][t][lane] = half4(o[t] * inv_l);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (a.nsplit == 1u) {
        device const half * gate = (device const half *) (A + a.gate_off);
        device half * out = (device half *) (A + a.out_off);
        for (uint t = 0u; t < T; t++) {
            // Exact same 2-stage reduction arithmetic as nsplit > 1 + k_attn_combine_verify -> 0.000000 diff across nsplit!
            float M0 = SPARSE_NEG_INF;
            for (int s2 = 0; s2 < 4; s2++) if (ms_[s2][t] > SPARSE_NEG_THR) M0 = max(M0, ms_[s2][t]);
            float L0 = 0.0f, O0 = 0.0f;
            if (M0 > SPARSE_NEG_THR) {
                for (int s2 = 0; s2 < 4; s2++) {
                    if (ms_[s2][t] > SPARSE_NEG_THR) {
                        const float wl = exp(ms_[s2][t] - M0) * ls_[s2][t];
                        L0 += wl;
                        O0 += wl * float(((threadgroup const half *) os_[s2][t])[tid]);
                    }
                }
            }
            const float M = (M0 > SPARSE_NEG_THR) ? max(0.0f, M0) : 0.0f;
            float L = exp(-M), O = 0.0f;
            if (M0 > SPARSE_NEG_THR) {
                const float w = exp(M0 - M);
                L += w * L0;
                O += w * O0;
            }
            const ulong oi = (ulong) (t0 + t) * (NH * HD) + H * HD + tid;
            out[oi] = half((O / L) * sigm(float(gate[oi])));
        }
    } else {
        device float * P = A + a.part_off;
        for (uint t = 0u; t < T; t++) {
            float M = SPARSE_NEG_INF;
            for (int s2 = 0; s2 < 4; s2++) if (ms_[s2][t] > SPARSE_NEG_THR) M = max(M, ms_[s2][t]);
            float L = 0.0f, O = 0.0f;
            if (M > SPARSE_NEG_THR) {
                for (int s2 = 0; s2 < 4; s2++) {
                    if (ms_[s2][t] > SPARSE_NEG_THR) {
                        const float wl = exp(ms_[s2][t] - M) * ls_[s2][t];
                        L += wl;
                        O += wl * float(((threadgroup const half *) os_[s2][t])[tid]);
                    }
                }
            }
            device float * Ph = P + ((ulong) ((t0 + t) * NH + H) * a.nsplit + sp) * (HD + 2u);
            if (tid == 0) { Ph[0] = M; Ph[1] = L; }
            Ph[2u + tid] = O;
        }
    }
}
template [[host_name("k_attn_verify_dense_4")]] kernel void k_attn_verify_dense_t<4>(device const uchar *, device float *, device const half *, constant DenseVerifyAttnArgs &, device const half *, uint3, ushort, ushort, ushort);
template [[host_name("k_attn_verify_dense_8")]] kernel void k_attn_verify_dense_t<8>(device const uchar *, device float *, device const half *, constant DenseVerifyAttnArgs &, device const half *, uint3, ushort, ushort, ushort);

// Combine split-K partials + sink (relative logit 0.0) + sigmoid(gate) -> half agh[T][NH][HD].
// Grid: (T, NH, 1), TG = 128.
kernel void k_attn_combine_verify(device float * A [[buffer(2)]], constant DenseVerifyAttnArgs & a [[buffer(5)]],
                                  uint2 tgp [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tgp.x, H = tgp.y;
    device const float * P = A + a.part_off + (ulong) (t * NH + H) * a.nsplit * (HD + 2u);
    float M = 0.0f; // sink at relative logit 0.0
    for (uint sp = 0u; sp < a.nsplit; sp++) {
        const float ms = P[(ulong) sp * (HD + 2u)];
        if (ms > SPARSE_NEG_THR) M = max(M, ms);
    }
    float L = exp(-M), O = 0.0f;
    for (uint sp = 0u; sp < a.nsplit; sp++) {
        const float ms = P[(ulong) sp * (HD + 2u)];
        if (ms > SPARSE_NEG_THR) {
            const float w = exp(ms - M);
            L += w * P[(ulong) sp * (HD + 2u) + 1u];
            O += w * P[(ulong) sp * (HD + 2u) + 2u + tid];
        }
    }
    const ulong oi = (ulong) t * (NH * HD) + H * HD + tid;
    device const half * gate = (device const half *) (A + a.gate_off);
    device half * out = (device half *) (A + a.out_off);
    out[oi] = half((O / L) * sigm(float(gate[oi])));
}

// ============================================================================================================
// 5. Query-Tiled Sparse 256K Attention Kernels (T <= 8): k_attn_wht_verify & k_attn_swa_tiered_verify
//    Grid: (NH, 1, 1) (24 TGs = 1 query head per TG -> saturates M5 Pro GPU cores, 0 spills, L2-shared KV!).
// ============================================================================================================

template <int MAX_T>
inline void dot_wht_k32_1h(device const uint * KV_COMP, device const half * KV_SCALES,
                           uint bits, ulong kw_off, ulong kv_idx, ushort pp,
                           threadgroup const half4 qs4[MAX_T][HD / 4], uint T,
                           thread float acc[MAX_T]) {
    const float sc = float(KV_SCALES[kv_idx]);
    float lacc[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) lacc[t] = 0.0f;
    const uint c0 = pp * 8u;
    if (bits == 4u) {
        const uint4 w4 = *(device const uint4 *) (KV_COMP + kw_off + (ulong) pp * 4ul);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint u = w4[i];
            const float4 k0 = float4(int4(int(u & 0xFu) - 8, int((u >> 4) & 0xFu) - 8, int((u >> 8) & 0xFu) - 8, int((u >> 12) & 0xFu) - 8));
            const float4 k1 = float4(int4(int((u >> 16) & 0xFu) - 8, int((u >> 20) & 0xFu) - 8, int((u >> 24) & 0xFu) - 8, int((u >> 28) & 0xFu) - 8));
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) lacc[t] += dot(float4(qs4[t][c0 + i * 2 + 0]), k0) + dot(float4(qs4[t][c0 + i * 2 + 1]), k1);
        }
    } else if (bits == 3u) {
        uint b0 = KV_COMP[kw_off + (ulong) pp];
        uint b1 = KV_COMP[kw_off + 4ul + (ulong) pp];
        uint b2 = KV_COMP[kw_off + 8ul + (ulong) pp];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint ci0 = ((b0 >> 0) & 1u) | (((b1 >> 0) & 1u) << 1) | (((b2 >> 0) & 1u) << 2);
            const uint ci1 = ((b0 >> 1) & 1u) | (((b1 >> 1) & 1u) << 1) | (((b2 >> 1) & 1u) << 2);
            const uint ci2 = ((b0 >> 2) & 1u) | (((b1 >> 2) & 1u) << 1) | (((b2 >> 2) & 1u) << 2);
            const uint ci3 = ((b0 >> 3) & 1u) | (((b1 >> 3) & 1u) << 1) | (((b2 >> 3) & 1u) << 2);
            b0 >>= 4; b1 >>= 4; b2 >>= 4;
            const float4 kf = float4(LM3_VAL[ci0], LM3_VAL[ci1], LM3_VAL[ci2], LM3_VAL[ci3]);
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) lacc[t] += dot(float4(qs4[t][c0 + i]), kf);
        }
    } else {
        const uint2 w2 = *(device const uint2 *) (KV_COMP + kw_off + (ulong) pp * 2ul);
        #pragma unroll
        for (int w = 0; w < 2; w++) {
            const uint u = w2[w];
            const float4 k0 = float4(LM2_VAL[u & 3u], LM2_VAL[(u >> 2) & 3u], LM2_VAL[(u >> 4) & 3u], LM2_VAL[(u >> 6) & 3u]);
            const float4 k1 = float4(LM2_VAL[(u >> 8) & 3u], LM2_VAL[(u >> 10) & 3u], LM2_VAL[(u >> 12) & 3u], LM2_VAL[(u >> 14) & 3u]);
            const float4 k2 = float4(LM2_VAL[(u >> 16) & 3u], LM2_VAL[(u >> 18) & 3u], LM2_VAL[(u >> 20) & 3u], LM2_VAL[(u >> 22) & 3u]);
            const float4 k3 = float4(LM2_VAL[(u >> 24) & 3u], LM2_VAL[(u >> 26) & 3u], LM2_VAL[(u >> 28) & 3u], LM2_VAL[(u >> 30) & 3u]);
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) {
                if (t < T) lacc[t] += dot(float4(qs4[t][c0 + w * 4 + 0]), k0) + dot(float4(qs4[t][c0 + w * 4 + 1]), k1)
                                    + dot(float4(qs4[t][c0 + w * 4 + 2]), k2) + dot(float4(qs4[t][c0 + w * 4 + 3]), k3);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) acc[t] += lacc[t] * sc;
}

// Split-K Query-Tiled WHT Sparse Attention: Grid = (nsplit, NH, T.div_ceil(4)), TG = 128.
// Uses a.pad0 = part_off, a.pad1 = nsplit; writes rotated partials (M, L, O[0..127]) for k_attn_wht_combine_verify.
template <int MAX_T>
kernel void k_attn_wht_verify_t(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                                device const uint * KV_COMP [[buffer(3)]], constant ChunkWhtAttnArgs & a [[buffer(5)]],
                                device const half * KV_SCALES [[buffer(6)]], device const uint * META [[buffer(7)]],
                                device const uchar * SUM_RAW [[buffer(8)]], device const uint * AUX [[buffer(9)]],
                                uint3 tgp [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 qs4[MAX_T][HD / 4];
    threadgroup float rs[MAX_T][NREL];
    threadgroup float t_sink[MAX_T];
    threadgroup float ms_[4][MAX_T], ls_[4][MAX_T];
    threadgroup half4 os_[4][MAX_T][32];

    const uint sp = tgp.x, H = tgp.y, t0 = tgp.z * (uint) MAX_T, g = H / 3u;
    if (t0 >= a.T) return;
    const uint nsplit = max(a.pad1, 1u);
    const uint T = min(a.T - t0, (uint) MAX_T);
    const uint max_pos = a.p0 + t0 + T - 1u;
    const uint local_p0 = a.local_p0_page * a.page_toks;
    const uint nfar = a.local_p0_page;
    const uint n_local = (max_pos >= local_p0) ? (max_pos + 1u - local_p0) : 0u;

    device const half * qp = (device const half *) (A + a.qp_off);
    for (uint t = 0u; t < T; t++) {
        const uint gt = t0 + t;
        ((threadgroup half *) qs4[t])[tid] = qp[(ulong) gt * (NH * HD) + H * HD + tid];
        if (tid < NREL) rs[t][tid] = A[a.rp_off + (ulong) gt * (NH * NREL) + H * NREL + tid];
        if (tid == 0) t_sink[t] = A[a.sink_off + (ulong) gt * NH + H];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float * relb = (device const float *) (PB + a.relbias_w);
    device const uint * local_pt = META + a.local_pt_off;
    device const uint * far_pt   = META + a.far_pt_off;
    device const uint * sum_pt   = META + a.sum_pt_off;
    const ulong slot_sum_base = (ulong) a.slot_idx * (ulong) a.sum_pool_cap;
    device const KvPageSummary * SUM  = (device const KvPageSummary *) SUM_RAW;
    device const KvPageWht2    * SUM2 = (device const KvPageWht2 *) SUM_RAW;

    const uint kb = kv_k_bits(a.kv_bits);
    const uint vb = kv_v_bits(a.kv_bits);
    const ulong kw = kv_words_per_vec(kb);
    const ulong vw = kv_words_per_vec(vb);

    const uint bg = g;
    const uint hbit = a.slot_idx * NKV + g;
    const bool is_ret = (a.use_topk != 0u && nfar > 0u)
        ? (((AUX[a.head_mask_off + (hbit >> 5)] >> (hbit & 31u)) & 1u) != 0u)
        : false;
    const uint topk_cnt = is_ret ? AUX[a.topk_cnt_off + bg] : 0u;
    device const uint * topk_idx = AUX + a.topk_off + (ulong) bg * a.topk_stride;
    device const uint * ret_mask = AUX + a.ret_mask_off + (ulong) bg * a.mask_words;

    const ushort kk = lane / 4, pp = lane % 4;
    float m[MAX_T], l[MAX_T];
    float4 o[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) {
        m[t] = SPARSE_NEG_INF; l[t] = 0.0f; o[t] = 0.0f;
    }

    // ---- Pass 1: Causal local window + verify tokens (split across nsplit TGs) ----
    for (uint jb = sp * 32u + sg * 8u; jb < n_local; jb += nsplit * 32u) {
        const uint j = jb + kk;
        const bool jvalid = j < n_local;
        const uint p = local_p0 + min(j, max(n_local, 1u) - 1u);
        const uint lblk = (p - local_p0) / a.page_toks;
        const uint boff = p % a.page_toks;
        const uint pid = local_pt[lblk];
        float acc[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) acc[t] = 0.0f;
        if (jvalid) {
            const ulong kv_k = comp_vec_idx(pid, a.pool_cap, a.slot_idx, g, 0u, boff, a.page_toks);
            const ulong kw_k = comp_word_off(pid, a.pool_cap, a.slot_idx, g, 0u, boff, a.page_toks, a.kv_bits);
            dot_wht_k32_1h<MAX_T>(KV_COMP, KV_SCALES, kb, kw_k, kv_k, pp, qs4, T, acc);
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) {
                if (t < T) {
                    const uint qp_pos = a.p0 + t0 + t;
                    if (p <= qp_pos) {
                        const uint d = qp_pos - p;
                        if (d < EXT) {
                            const float4 bb = *(device const float4 *) (relb + d * NREL + pp * 4u);
                            acc[t] += dot(*(threadgroup const float4 *) (&rs[t][pp * 4]), bb);
                        }
                    }
                }
            }
        }
        float pr[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) {
            pr[t] = 0.0f;
            if (t < T) {
                float scv = acc[t];
                scv += simd_shuffle_xor(scv, 1); scv += simd_shuffle_xor(scv, 2);
                const bool vt = jvalid && (p <= a.p0 + t0 + t);
                scv = vt ? (scv - t_sink[t]) : SPARSE_NEG_INF;
                const float blk_mx = simd_max(scv);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = max(m[t], blk_mx);
                    const float sc = (m[t] > SPARSE_NEG_THR) ? exp(m[t] - mx) : 0.0f;
                    pr[t] = vt ? exp(scv - mx) : 0.0f;
                    l[t] = l[t] * sc + simd_sum(pr[t]) * 0.25f;
                    m[t] = mx;
                    o[t] *= sc;
                }
            }
        }
        for (ushort q2 = 0; q2 < 8; q2++) {
            const uint jq = jb + q2;
            if (jq >= n_local) break;
            const uint pq = local_p0 + jq;
            const uint qpid = local_pt[(pq - local_p0) / a.page_toks];
            const uint qbo = pq % a.page_toks;
            const ulong kv_v = comp_vec_idx(qpid, a.pool_cap, a.slot_idx, g, 1u, qbo, a.page_toks);
            const ulong kw_v = comp_word_off(qpid, a.pool_cap, a.slot_idx, g, 1u, qbo, a.page_toks, a.kv_bits);
            const float4 v = load_wht_v4(KV_COMP, KV_SCALES, vb, kw_v, kv_v, lane);
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) o[t] += simd_shuffle(pr[t], q2 * 4) * v;
        }
    }

    // ---- Pass 2: Union Top-K Retrieved Far Pages (strided across nsplit TGs!) ----
    if (is_ret && topk_cnt > 0u) {
        for (uint ri = sp; ri < topk_cnt; ri += nsplit) {
            const uint lp = topk_idx[ri];
            const uint pid = far_pt[lp];
            if (pid == 0xFFFFFFFFu) continue;
            const ulong k_page_vbase = comp_vec_idx(pid, a.pool_cap, a.slot_idx, g, 0u, 0u, a.page_toks);
            const ulong v_page_vbase = comp_vec_idx(pid, a.pool_cap, a.slot_idx, g, 1u, 0u, a.page_toks);
            const ulong k_page_wbase = comp_word_off(pid, a.pool_cap, a.slot_idx, g, 0u, 0u, a.page_toks, a.kv_bits);
            const ulong v_page_wbase = comp_word_off(pid, a.pool_cap, a.slot_idx, g, 1u, 0u, a.page_toks, a.kv_bits);
            for (uint jb = sg * 8u; jb < a.page_toks; jb += 32u) {
                const uint boff = jb + kk;
                const bool valid = boff < a.page_toks;
                float acc[MAX_T];
                #pragma unroll
                for (uint t = 0u; t < (uint) MAX_T; t++) acc[t] = 0.0f;
                if (valid) {
                    dot_wht_k32_1h<MAX_T>(KV_COMP, KV_SCALES, kb, k_page_wbase + (ulong) boff * kw, k_page_vbase + (ulong) boff, pp, qs4, T, acc);
                }
                float pr[MAX_T];
                #pragma unroll
                for (uint t = 0u; t < (uint) MAX_T; t++) {
                    pr[t] = 0.0f;
                    if (t < T) {
                        float scv = acc[t];
                        scv += simd_shuffle_xor(scv, 1); scv += simd_shuffle_xor(scv, 2);
                        scv = valid ? (scv - t_sink[t]) : SPARSE_NEG_INF;
                        const float blk_mx = simd_max(scv);
                        if (blk_mx > SPARSE_NEG_THR) {
                            const float mx = max(m[t], blk_mx);
                            const float sc = (m[t] > SPARSE_NEG_THR) ? exp(m[t] - mx) : 0.0f;
                            pr[t] = valid ? exp(scv - mx) : 0.0f;
                            l[t] = l[t] * sc + simd_sum(pr[t]) * 0.25f;
                            m[t] = mx;
                            o[t] *= sc;
                        }
                    }
                }
                for (ushort q2 = 0; q2 < 8; q2++) {
                    const uint bo = jb + q2;
                    if (bo >= a.page_toks) break;
                    const float4 v = load_wht_v4(KV_COMP, KV_SCALES, vb, v_page_wbase + (ulong) bo * vw, v_page_vbase + (ulong) bo, lane);
                    #pragma unroll
                    for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) o[t] += simd_shuffle(pr[t], q2 * 4) * v;
                }
            }
        }
    }

    // ---- Pass 3: Non-Retrieved Far Page Centroids (strided across nsplit TGs!) ----
    if (a.use_centroids != 0u && nfar > 0u) for (uint lb = sp * 32u + sg * 8u; lb < nfar; lb += nsplit * 32u) {
        const uint lp = lb + kk;
        bool valid = (lp < nfar);
        if (valid && is_ret) {
            const bool in_ret = ((ret_mask[lp >> 5] >> (lp & 31u)) & 1u) != 0u;
            if (in_ret && far_pt[lp] != 0xFFFFFFFFu) valid = false;
        }
        float acc[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) acc[t] = 0.0f;
        float log_cnt = 0.0f, sc_vm = 0.0f;
        uint spid_l = 0u;
        if (valid) {
            spid_l = a.use_sum_pt ? sum_pt[lp] : (a.sum_base + lp);
            if (a.sum_format != 0u) {
                device const KvPageWht2 * sm2 = SUM2 + (slot_sum_base + (ulong) spid_l) * NKV + g;
                const float sc_km = float(sm2->sc_kmean);
                const uint4 w4 = *(device const uint4 *) (sm2->k_mean4 + pp * 4u);
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    const uint u = w4[i];
                    const float4 k0 = float4(int4(int(u & 0xFu) - 8, int((u >> 4) & 0xFu) - 8, int((u >> 8) & 0xFu) - 8, int((u >> 12) & 0xFu) - 8)) * sc_km;
                    const float4 k1 = float4(int4(int((u >> 16) & 0xFu) - 8, int((u >> 20) & 0xFu) - 8, int((u >> 24) & 0xFu) - 8, int((u >> 28) & 0xFu) - 8)) * sc_km;
                    #pragma unroll
                    for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) acc[t] += dot(float4(qs4[t][pp * 8 + i * 2 + 0]), k0) + dot(float4(qs4[t][pp * 8 + i * 2 + 1]), k1);
                }
                log_cnt = log(float(max(sm2->count, 1u)));
                sc_vm = float(sm2->sc_vmean);
            } else {
                device const KvPageSummary * sm = SUM + (slot_sum_base + (ulong) spid_l) * NKV + g;
                const float sc_km = float(sm->sc_kmean);
                device const packed_char4 * km = (device const packed_char4 *) (sm->k_mean + pp * 32u);
                for (int c = 0; c < 8; c++) {
                    const float4 kf = float4(char4(km[c])) * sc_km;
                    #pragma unroll
                    for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) acc[t] += dot(float4(qs4[t][pp * 8 + c]), kf);
                }
                log_cnt = log(float(max(sm->count, 1u)));
                sc_vm = float(sm->sc_vmean);
            }
        }
        float pr[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) {
            pr[t] = 0.0f;
            if (t < T) {
                float scv = acc[t];
                scv += simd_shuffle_xor(scv, 1); scv += simd_shuffle_xor(scv, 2);
                scv = valid ? (scv + log_cnt - t_sink[t]) : SPARSE_NEG_INF;
                const float blk_mx = simd_max(scv);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = max(m[t], blk_mx);
                    const float sc = (m[t] > SPARSE_NEG_THR) ? exp(m[t] - mx) : 0.0f;
                    const float p_unscaled = valid ? exp(scv - mx) : 0.0f;
                    pr[t] = p_unscaled * sc_vm;
                    l[t] = l[t] * sc + simd_sum(p_unscaled) * 0.25f;
                    m[t] = mx;
                    o[t] *= sc;
                }
            }
        }
        const uint vflag = valid ? 1u : 0u;
        for (ushort q2 = 0; q2 < 8; q2++) {
            if (simd_shuffle(vflag, q2 * 4) == 0u) continue;
            const uint qspid = simd_shuffle(spid_l, q2 * 4);
            float4 v;
            if (a.sum_format != 0u) {
                device const KvPageWht2 * sm2 = SUM2 + (slot_sum_base + (ulong) qspid) * NKV + g;
                const ushort u = ((device const ushort *) sm2->v_mean4)[lane];
                v = float4(int4(int(u & 0xFu) - 8, int((u >> 4) & 0xFu) - 8, int((u >> 8) & 0xFu) - 8, int((u >> 12) & 0xFu) - 8));
            } else {
                device const KvPageSummary * sm = SUM + (slot_sum_base + (ulong) qspid) * NKV + g;
                v = float4(char4(((device const packed_char4 *) sm->v_mean)[lane]));
            }
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) o[t] += simd_shuffle(pr[t], q2 * 4) * v;
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) { ms_[sg][t] = m[t]; ls_[sg][t] = l[t]; }
    }
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) {
        if (t < T) {
            const float inv_l = (l[t] > 0.0f) ? (1.0f / l[t]) : 0.0f;
            os_[sg][t][lane] = half4(o[t] * inv_l);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float * P = A + a.pad0;
    for (uint t = 0u; t < T; t++) {
        float M = SPARSE_NEG_INF;
        for (int s2 = 0; s2 < 4; s2++) if (ms_[s2][t] > SPARSE_NEG_THR) M = max(M, ms_[s2][t]);
        float L = 0.0f, O = 0.0f;
        if (M > SPARSE_NEG_THR) {
            for (int s2 = 0; s2 < 4; s2++) {
                if (ms_[s2][t] > SPARSE_NEG_THR) {
                    const float wl = exp(ms_[s2][t] - M) * ls_[s2][t];
                    L += wl;
                    O += wl * float(((threadgroup const half *) os_[s2][t])[tid]);
                }
            }
        }
        device float * Ph = P + ((ulong) ((t0 + t) * NH + H) * nsplit + sp) * (HD + 2u);
        if (tid == 0) { Ph[0] = M; Ph[1] = L; }
        Ph[2u + tid] = O;
    }
}
template [[host_name("k_attn_wht_verify_4")]] kernel void k_attn_wht_verify_t<4>(device const uchar *, device float *, device const uint *, constant ChunkWhtAttnArgs &, device const half *, device const uint *, device const uchar *, device const uint *, uint3, ushort, ushort, ushort);
template [[host_name("k_attn_wht_verify_8")]] kernel void k_attn_wht_verify_t<8>(device const uchar *, device float *, device const uint *, constant ChunkWhtAttnArgs &, device const half *, device const uint *, device const uchar *, device const uint *, uint3, ushort, ushort, ushort);

// Combine Split-K WHT partials + sink + inverse WHT128 + Rademacher sign + sigmoid(gate) -> half agh[T][NH][HD].
// Grid: (T, NH, 1), TG = 128.
kernel void k_attn_wht_combine_verify(device float * A [[buffer(2)]], constant ChunkWhtAttnArgs & a [[buffer(5)]],
                                      uint2 tgp [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float wht_sh[128];
    const uint t = tgp.x, H = tgp.y, g = H / 3u;
    const uint nsplit = max(a.pad1, 1u);
    device const float * P = A + a.pad0 + (ulong) (t * NH + H) * nsplit * (HD + 2u);
    float M = 0.0f; // sink at relative logit 0.0
    for (uint sp = 0u; sp < nsplit; sp++) {
        const float ms = P[(ulong) sp * (HD + 2u)];
        if (ms > SPARSE_NEG_THR) M = max(M, ms);
    }
    float L = exp(-M), O = 0.0f;
    for (uint sp = 0u; sp < nsplit; sp++) {
        const float ms = P[(ulong) sp * (HD + 2u)];
        if (ms > SPARSE_NEG_THR) {
            const float w = exp(ms - M);
            L += w * P[(ulong) sp * (HD + 2u) + 1u];
            O += w * P[(ulong) sp * (HD + 2u) + 2u + tid];
        }
    }
    const float sign = rademacher_sign(a.layer_slot, g, tid);
    const float o_unrot = sign * wht128_tg(O / L, tid, sg, lane, wht_sh);
    const ulong oi = (ulong) t * (NH * HD) + H * HD + tid;
    device const half * gate = (device const half *) (A + a.gate_off);
    device half * out = (device half *) (A + a.out_off);
    out[oi] = half(o_unrot * sigm(float(gate[oi])));
}

// Sparse Tiered-SWA prep writing into per-slot SWA_VER_ALL[slot_idx][2][NKV][8][HD] (buffer(11)) so all 40 slots stay preserved until commit!
// Supports BOTH linear chains AND arbitrary trees via parent_lo/parent_hi! Grid: (T, NKV, 1), TG = 128.
struct SwaVerifyPrepArgs {
    uint T, p0, layer_slot, max_batch;
    uint seq_cs_off, q_off, k_off, v_off;
    uint r_off, qp_off, rp_off, kconv_t_w;
    uint vconv_t_w, qclip_w, relclip_w, pad0;
    uint parent_lo, parent_hi, pad1, pad2;
};

kernel void k_swa_prep_verify_sparse(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                                     device const half * CS [[buffer(4)]], constant SwaVerifyPrepArgs & a [[buffer(5)]],
                                     device const uint * META [[buffer(7)]],
                                     device half * RING [[buffer(8)]],
                                     device half * SWA_VER [[buffer(11)]],
                                     uint2 tgp [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4][8];
    const uint idx = tgp.x, g = tgp.y;
    if (idx >= a.T) return;

    const uint seq_cs = META[a.seq_cs_off];
    device const float * qclip = (device const float *) (PB + a.qclip_w);
    float q[3];
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3u + (uint) h;
        const half qh = ((device const half *) (A + a.q_off))[(ulong) idx * (NH * HD) + H * HD + tid];
        q[h] = float(qh) * qclip[H * HD + tid];
    }

    const uint c = g * HD + tid;
    const uint dim = NKV * HD;
    const float scl = 0.4472135954999579f;
    const uint tap0 = a.p0 % 3u, tap1 = (tap0 == 2u) ? 0u : (tap0 + 1u), tap2 = (tap1 == 2u) ? 0u : (tap1 + 1u);
    const uint taps[3] = { tap0, tap1, tap2 };
    const int p1 = ver_tree_par(a.parent_lo, a.parent_hi, idx);
    const int p2 = (p1 >= 0) ? ver_tree_par(a.parent_lo, a.parent_hi, (uint) p1) : (p1 - 1);
    const int p3 = (p2 >= 0) ? ver_tree_par(a.parent_lo, a.parent_hi, (uint) p2) : (p2 - 1);
    const int hist_t[3] = { p3, p2, p1 };
    float kx = 0.0f, vx = 0.0f;
    for (int which = 0; which < 2; which++) {
        const uint xo = which == 0 ? a.k_off : a.v_off;
        device const half * hb = CS + cs_branch_base(a.layer_slot, (uint) which, a.max_batch) + (ulong) seq_cs * (3ul * dim);
        device const float * w = (device const float *) (PB + (which == 0 ? a.kconv_t_w : a.vconv_t_w));
        float x[4];
        for (int j = 0; j < 3; j++) {
            const int lt = hist_t[j];
            x[j] = (lt >= 0)
                ? float(half(A[xo + (ulong) lt * dim + c]))
                : float(hb[(ulong) taps[3 + lt] * dim + c]);
        }
        x[3] = A[xo + (ulong) idx * dim + c];
        // Fused deferred CS stash (eliminates 80 k_cs_stash_hcs dispatches/step!)
        RING[((ulong) a.layer_slot * CS_NCH + (ulong) ((uint) which * dim + c)) * VER_MAX_T + idx] = half(x[3]);
        const float acc = w[0 * dim + c] * x[0] + w[1 * dim + c] * x[1] + w[2 * dim + c] * x[2] + w[3 * dim + c] * x[3];
        if (which == 0) kx = (x[3] + acc) * scl; else vx = (x[3] + acc) * scl;
    }

    float r = 0.0f;
    if (tid < 48) {
        const uint h = tid / 16u, i = tid % 16u, H = g * 3u + h;
        r = A[a.r_off + (ulong) idx * (NH * NREL) + H * NREL + i] * ((device const float *) (PB + a.relclip_w))[H * NREL + i];
    }
    float rn = r * r;
    rn += simd_shuffle_xor(rn, 1); rn += simd_shuffle_xor(rn, 2); rn += simd_shuffle_xor(rn, 4); rn += simd_shuffle_xor(rn, 8);
    {
        const float s0 = simd_sum(q[0] * q[0]), s1 = simd_sum(q[1] * q[1]), s2 = simd_sum(q[2] * q[2]);
        const float s3 = simd_sum(kx * kx), s4 = simd_sum(vx * vx);
        const float s5 = simd_max(fabs(kx)), s6 = simd_max(fabs(vx));
        if (lane == 0) {
            red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; red[sg][3] = s3; red[sg][4] = s4;
            red[sg][5] = s5; red[sg][6] = s6;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot[5];
    for (int i = 0; i < 5; i++) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];

    device half * qp_out = (device half *) (A + a.qp_off);
    for (int h = 0; h < 3; h++) {
        const float f = clamp(QK_CLIP / (sqrt(tot[h]) + 1e-6f), 0.0f, 1.0f) * 0.08838834764831845f;
        qp_out[(ulong) idx * (NH * HD) + (g * 3u + (uint) h) * HD + tid] = half(q[h] * f);
    }
    if (tid < 48) {
        A[a.rp_off + (ulong) idx * (NH * NREL) + (g * 3u + tid / 16u) * NREL + tid % 16u] =
            r * clamp(REL_CLIP / (sqrt(rn) + 1e-6f), 0.0f, 1.0f);
    }
    const float kf = clamp(QK_CLIP / (sqrt(tot[3]) + 1e-6f), 0.0f, 1.0f);
    const float vf = rsqrt(tot[4] / float(HD) + 1e-6f);
    const uint slot_idx = a.pad0 & 0xFFFFu;
    const uint inner_fp16 = a.pad0 >> 16;
    float ko = kx * kf, vo = vx * vf;
    if (inner_fp16 == 0u) {
        const float amk = max(max(red[0][5], red[1][5]), max(red[2][5], red[3][5])) * kf;
        const float amv = max(max(red[0][6], red[1][6]), max(red[2][6], red[3][6])) * vf;
        const float sck = max(amk / 127.0f, 1e-7f);
        const float scv = max(amv / 127.0f, 1e-7f);
        ko = float(clamp((int) rint(ko / sck), -127, 127)) * sck;
        vo = float(clamp((int) rint(vo / scv), -127, 127)) * scv;
    }
    const ulong slot_off = (ulong) slot_idx * (2ul * NKV * VER_MAX_T * HD);
    SWA_VER[slot_off + (((0ul * NKV + (ulong) g) * VER_MAX_T + (ulong) idx) * HD) + tid] = half(ko);
    SWA_VER[slot_off + (((1ul * NKV + (ulong) g) * VER_MAX_T + (ulong) idx) * HD) + tid] = half(vo);
}

// Query-Tiled Sparse Tiered-SWA Attention (T <= 8): Grid (NH, T.div_ceil(4), 1), TG = 128.
// Uses MAX_T = 4 tiled across grid.y -> 48 TGs for T=5..8, 6.3 KiB TG SRAM, ZERO register spills!
template <int MAX_T>
kernel void k_attn_swa_tiered_verify_t(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                                       device const uchar * SWA_INNER [[buffer(3)]],
                                       constant TieredSwaChunkAttnArgs & a [[buffer(5)]],
                                       device const half * SWA_INNER_SC [[buffer(6)]],
                                       device const uint * META [[buffer(7)]],
                                       device const uint * SWA_OUTER_COMP [[buffer(8)]],
                                       device const half * SWA_OUTER_SC [[buffer(9)]],
                                       device const half * SWA_VER [[buffer(11)]],
                                       uint2 tgp [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 qs4[MAX_T][HD / 4];
    threadgroup float rs[MAX_T][NREL];
    threadgroup float t_sink[MAX_T];
    threadgroup float ms_[4][MAX_T], ls_[4][MAX_T];
    threadgroup half4 os_[4][MAX_T][32];
    threadgroup half o_in[MAX_T][HD];
    threadgroup float m_in_tot[MAX_T], l_in_tot[MAX_T];
    threadgroup float wht_sh[128];

    const uint H = tgp.x, t0 = tgp.y * (uint) MAX_T, g = H / 3u;
    if (t0 >= a.T) return;
    const uint T = min(a.T - t0, (uint) MAX_T);
    const uint first_pos = (a.p0 + 1u > (uint) EXT) ? (a.p0 + 1u - (uint) EXT) : 0u;

    const uint in_a = max(first_pos, a.old_inner_p0);
    const uint n_old_in = (a.p0 > in_a) ? (a.p0 - in_a) : 0u;
    const uint n_exact = n_old_in + t0 + T;
    const uint out_end = min(a.p0, a.old_inner_p0);
    const uint n_outer = (first_pos < out_end) ? (out_end - first_pos) : 0u;

    device const uint * inner_pt = META + a.inner_pt_off;
    device const uint * outer_pt = META + a.outer_pt_off;
    const ulong ver_slot_off = (ulong) a.slot_idx * (2ul * NKV * VER_MAX_T * HD);
    device const half * VER_SLOT = SWA_VER + ver_slot_off;

    device const half * qp = (device const half *) (A + a.qp_off);
    for (uint t = 0u; t < T; t++) {
        const uint gt = t0 + t;
        ((threadgroup half *) qs4[t])[tid] = qp[(ulong) gt * (NH * HD) + H * HD + tid];
        if (tid < NREL) rs[t][tid] = A[a.rp_off + (ulong) gt * (NH * NREL) + H * NREL + tid];
        if (tid == 0) t_sink[t] = A[a.sink_off + (ulong) gt * NH + H];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float * relb = (device const float *) (PB + a.relbias_w);
    const ushort kk = lane / 4, pp = lane % 4;
    float m[MAX_T], l[MAX_T];
    float4 o[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) {
        m[t] = SPARSE_NEG_INF; l[t] = 0.0f; o[t] = 0.0f;
    }

    // ---- Pass 1: Prior SWA_INNER [in_a .. p0) + Verify SWA_VER [p0 .. p0 + t0 + T - 1] ----
    for (uint jb = sg * 8u; jb < n_exact; jb += 32u) {
        const uint j = jb + kk;
        const bool jvalid = j < n_exact;
        const uint jc = min(j, max(n_exact, 1u) - 1u);
        const bool is_cur = jc >= n_old_in;
        const uint p = is_cur ? (a.p0 + (jc - n_old_in)) : (in_a + jc);
        uint pid = 0u, boff = 0u;
        float acc[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) acc[t] = 0.0f;
        if (jvalid) {
            if (is_cur) {
                const uint c_idx = jc - n_old_in;
                device const half4 * kr = (device const half4 *) (VER_SLOT + (((0ul * NKV + (ulong) g) * VER_MAX_T + (ulong) c_idx) * HD) + pp * 32u);
                for (int c = 0; c < 8; c++) {
                    const float4 kf = float4(kr[c]);
                    #pragma unroll
                    for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) acc[t] += dot(float4(qs4[t][pp * 8 + c]), kf);
                }
            } else {
                pid = inner_pt[(p / KV_BLK) % SWA_INNER_BLKS];
                boff = p % KV_BLK;
                const ulong ivk = swa_inner_vec_idx(pid, a.inner_cap, a.slot_idx, g, 0u, boff);
                if (a.inner_fp16 != 0u) {
                    device const half4 * kr = (device const half4 *) (((device const half *) SWA_INNER) + ivk * HD + pp * 32u);
                    for (int c = 0; c < 8; c++) {
                        const float4 kf = float4(kr[c]);
                        #pragma unroll
                        for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) acc[t] += dot(float4(qs4[t][pp * 8 + c]), kf);
                    }
                } else {
                    device const packed_char4 * kr = (device const packed_char4 *) (((device const char *) SWA_INNER) + ivk * HD + pp * 32u);
                    const float ks = float(SWA_INNER_SC[ivk]);
                    for (int c = 0; c < 8; c++) {
                        const float4 kf = float4(char4(kr[c])) * ks;
                        #pragma unroll
                        for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) acc[t] += dot(float4(qs4[t][pp * 8 + c]), kf);
                    }
                }
            }
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) {
                if (t < T) {
                    const uint qp_pos = a.p0 + t0 + t;
                    if (p <= qp_pos) {
                        const uint d = qp_pos - p;
                        if (d < EXT) {
                            const float4 bb = *(device const float4 *) (relb + d * NREL + pp * 4u);
                            acc[t] += dot(*(threadgroup const float4 *) (&rs[t][pp * 4]), bb);
                        }
                    }
                }
            }
        }
        float pr[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) {
            pr[t] = 0.0f;
            if (t < T) {
                float scv = acc[t];
                scv += simd_shuffle_xor(scv, 1); scv += simd_shuffle_xor(scv, 2);
                const uint qp_pos = a.p0 + t0 + t;
                const bool vt = jvalid && (p <= qp_pos) && ((qp_pos - p) < (uint) EXT);
                scv = vt ? (scv - t_sink[t]) : SPARSE_NEG_INF;
                const float blk_mx = simd_max(scv);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = max(m[t], blk_mx);
                    const float sc = (m[t] > SPARSE_NEG_THR) ? exp(m[t] - mx) : 0.0f;
                    pr[t] = vt ? exp(scv - mx) : 0.0f;
                    l[t] = l[t] * sc + simd_sum(pr[t]) * 0.25f;
                    m[t] = mx;
                    o[t] *= sc;
                }
            }
        }
        if (a.inner_fp16 == 0u && jvalid && !is_cur) {
            const ulong ivv = swa_inner_vec_idx(pid, a.inner_cap, a.slot_idx, g, 1u, boff);
            const float vsc = float(SWA_INNER_SC[ivv]);
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) pr[t] *= vsc;
        }
        for (ushort q2 = 0; q2 < 8; q2++) {
            const uint jq = jb + q2;
            if (jq >= n_exact) break;
            float4 v;
            if (jq >= n_old_in) {
                const uint c_idx = jq - n_old_in;
                v = float4(*(device const half4 *) (VER_SLOT + (((1ul * NKV + (ulong) g) * VER_MAX_T + (ulong) c_idx) * HD) + lane * 4u));
            } else {
                const uint pq = in_a + jq;
                const uint qpid = inner_pt[(pq / KV_BLK) % SWA_INNER_BLKS];
                const ulong ivv = swa_inner_vec_idx(qpid, a.inner_cap, a.slot_idx, g, 1u, pq % KV_BLK);
                if (a.inner_fp16 != 0u) {
                    v = float4(*(device const half4 *) (((device const half *) SWA_INNER) + ivv * HD + lane * 4u));
                } else {
                    v = float4(char4(*(device const packed_char4 *) (((device const char *) SWA_INNER) + ivv * HD + lane * 4u)));
                }
            }
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) o[t] += simd_shuffle(pr[t], q2 * 4) * v;
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) { ms_[sg][t] = m[t]; ls_[sg][t] = l[t]; }
    }
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) {
        if (t < T) {
            const float inv_l = (l[t] > 0.0f) ? (1.0f / l[t]) : 0.0f;
            os_[sg][t][lane] = half4(o[t] * inv_l);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < T; t++) {
        float Mi = SPARSE_NEG_INF;
        for (int s2 = 0; s2 < 4; s2++) if (ms_[s2][t] > SPARSE_NEG_THR) Mi = max(Mi, ms_[s2][t]);
        float Li = 0.0f, Oi = 0.0f;
        if (Mi > SPARSE_NEG_THR) {
            for (int s2 = 0; s2 < 4; s2++) {
                if (ms_[s2][t] > SPARSE_NEG_THR) {
                    const float wl = exp(ms_[s2][t] - Mi) * ls_[s2][t];
                    Li += wl;
                    Oi += wl * float(((threadgroup const half *) os_[s2][t])[tid]);
                }
            }
        }
        o_in[t][tid] = half((Li > 0.0f) ? (Oi / Li) : 0.0f);
        if (tid == 0) { m_in_tot[t] = Mi; l_in_tot[t] = Li; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half * out = (device half *) (A + a.out_off);
    device const half * gate = (device const half *) (A + a.gate_off);

    if (n_outer == 0u) {
        for (uint t = 0u; t < T; t++) {
            const float Mi = m_in_tot[t];
            const float M = (Mi > SPARSE_NEG_THR) ? max(0.0f, Mi) : 0.0f;
            const float wi = (Mi > SPARSE_NEG_THR) ? (exp(Mi - M) * l_in_tot[t]) : 0.0f;
            const float L = exp(-M) + wi;
            const float O = wi * float(o_in[t][tid]);
            const ulong oi = (ulong) (t0 + t) * (NH * HD) + H * HD + tid;
            out[oi] = half((O / L) * sigm(float(gate[oi])));
        }
        return;
    }

    // ---- Pass 2: Prior WHT-K2V2 SWA_OUTER [first_pos .. out_end) (read ONCE per 4-query tile!) ----
    const float sign = rademacher_sign(100u + a.slot_idx, g, tid);
    for (uint t = 0u; t < T; t++) {
        const float qr = wht128_tg(sign * float(((threadgroup const half *) qs4[t])[tid]), tid, sg, lane, wht_sh);
        ((threadgroup half *) qs4[t])[tid] = half(qr);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) { m[t] = SPARSE_NEG_INF; l[t] = 0.0f; o[t] = 0.0f; }
    for (uint jb = sg * 8u; jb < n_outer; jb += 32u) {
        const uint j = jb + kk;
        const bool jvalid = j < n_outer;
        const uint p = first_pos + min(j, n_outer - 1u);
        const uint pid = outer_pt[(p / KV_BLK) % SWA_OUTER_BLKS];
        const uint boff = p % KV_BLK;
        float acc[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) acc[t] = 0.0f;
        if (jvalid) {
            const ulong ovk = comp_vec_idx(pid, a.outer_cap, a.slot_idx, g, 0u, boff, KV_BLK);
            dot_wht_k32_1h<MAX_T>(SWA_OUTER_COMP, SWA_OUTER_SC, 2u, ovk * 8ul, ovk, pp, qs4, T, acc);
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) {
                if (t < T) {
                    const uint d = (a.p0 + t0 + t) - p;
                    if (d < EXT) {
                        const float4 bb = *(device const float4 *) (relb + d * NREL + pp * 4u);
                        acc[t] += dot(*(threadgroup const float4 *) (&rs[t][pp * 4]), bb);
                    }
                }
            }
        }
        float pr[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) {
            pr[t] = 0.0f;
            if (t < T) {
                float scv = acc[t];
                scv += simd_shuffle_xor(scv, 1); scv += simd_shuffle_xor(scv, 2);
                const bool vt = jvalid && (((a.p0 + t0 + t) - p) < (uint) EXT);
                scv = vt ? (scv - t_sink[t]) : SPARSE_NEG_INF;
                const float blk_mx = simd_max(scv);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = max(m[t], blk_mx);
                    const float sc = (m[t] > SPARSE_NEG_THR) ? exp(m[t] - mx) : 0.0f;
                    pr[t] = vt ? exp(scv - mx) : 0.0f;
                    l[t] = l[t] * sc + simd_sum(pr[t]) * 0.25f;
                    m[t] = mx;
                    o[t] *= sc;
                }
            }
        }
        for (ushort q2 = 0; q2 < 8; q2++) {
            const uint jq = jb + q2;
            if (jq >= n_outer) break;
            const uint pq = first_pos + jq;
            const uint qpid = outer_pt[(pq / KV_BLK) % SWA_OUTER_BLKS];
            const ulong ovv = comp_vec_idx(qpid, a.outer_cap, a.slot_idx, g, 1u, pq % KV_BLK, KV_BLK);
            const float4 v = load_wht_v4(SWA_OUTER_COMP, SWA_OUTER_SC, 2u, ovv * 8ul, ovv, lane);
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) o[t] += simd_shuffle(pr[t], q2 * 4) * v;
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) { ms_[sg][t] = m[t]; ls_[sg][t] = l[t]; }
    }
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) {
        if (t < T) {
            const float inv_l = (l[t] > 0.0f) ? (1.0f / l[t]) : 0.0f;
            os_[sg][t][lane] = half4(o[t] * inv_l);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < T; t++) {
        float Mo = SPARSE_NEG_INF;
        for (int s2 = 0; s2 < 4; s2++) if (ms_[s2][t] > SPARSE_NEG_THR) Mo = max(Mo, ms_[s2][t]);
        float Lo = 0.0f, Oo_rot = 0.0f;
        if (Mo > SPARSE_NEG_THR) {
            for (int s2 = 0; s2 < 4; s2++) {
                if (ms_[s2][t] > SPARSE_NEG_THR) {
                    const float wl = exp(ms_[s2][t] - Mo) * ls_[s2][t];
                    Lo += wl;
                    Oo_rot += wl * float(((threadgroup const half *) os_[s2][t])[tid]);
                }
            }
        }
        const float Oo_unrot = sign * wht128_tg(Oo_rot, tid, sg, lane, wht_sh);
        const float Mi = m_in_tot[t];
        float M = 0.0f;
        if (Mi > SPARSE_NEG_THR) M = max(M, Mi);
        if (Mo > SPARSE_NEG_THR) M = max(M, Mo);
        const float wi = (Mi > SPARSE_NEG_THR) ? (exp(Mi - M) * l_in_tot[t]) : 0.0f;
        const float wo = (Mo > SPARSE_NEG_THR) ? exp(Mo - M) : 0.0f;
        const float L = exp(-M) + wi + wo * Lo;
        const float O = wi * float(o_in[t][tid]) + wo * Oo_unrot;
        const ulong oi = (ulong) (t0 + t) * (NH * HD) + H * HD + tid;
        out[oi] = half((O / L) * sigm(float(gate[oi])));
    }
}
template [[host_name("k_attn_swa_tiered_verify_4")]] kernel void k_attn_swa_tiered_verify_t<4>(device const uchar *, device float *, device const uchar *, constant TieredSwaChunkAttnArgs &, device const half *, device const uint *, device const uint *, device const half *, device const half *, uint2, ushort, ushort, ushort);
template [[host_name("k_attn_swa_tiered_verify_8")]] kernel void k_attn_swa_tiered_verify_t<8>(device const uchar *, device float *, device const uchar *, constant TieredSwaChunkAttnArgs &, device const half *, device const uint *, device const uint *, device const half *, device const half *, uint2, ushort, ushort, ushort);

// Post-accept commit of path[0..n_acc) from SWA_VER[40][2][NKV][8][HD] into Sparse SWA_INNER across ALL 40 SWA slots.
// Grid: (n_acc, NKV, 40), TG = 128. Reuses SwaCommitChunkArgs (`t` = n_acc, `pad0/pad1` = path_lo/path_hi).
kernel void k_swa_commit_verify_sparse(device uchar * SWA_INNER [[buffer(3)]],
                                       constant SwaCommitChunkArgs & a [[buffer(5)]],
                                       device half * SWA_INNER_SC [[buffer(6)]],
                                       device const uint * META [[buffer(7)]],
                                       device const half * SWA_VER [[buffer(11)]],
                                       uint3 tgp [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[32];
    const uint idx = tgp.x, g = tgp.y, slot_idx = tgp.z;
    if (idx >= a.T) return;
    const uint src_node = ver_tree_dep(a.pad0, a.pad1, idx);
    const uint pos = a.p0 + idx;
    const uint pid = META[a.inner_pt_off + (pos / KV_BLK) % SWA_INNER_BLKS];
    const uint boff = pos % KV_BLK;
    const ulong slot_off = (ulong) slot_idx * (2ul * NKV * VER_MAX_T * HD);
    const half hk = SWA_VER[slot_off + (((0ul * NKV + (ulong) g) * VER_MAX_T + (ulong) src_node) * HD) + tid];
    const half hv = SWA_VER[slot_off + (((1ul * NKV + (ulong) g) * VER_MAX_T + (ulong) src_node) * HD) + tid];
    const ulong ivk = swa_inner_vec_idx(pid, a.inner_cap, slot_idx, g, 0u, boff);
    const ulong ivv = swa_inner_vec_idx(pid, a.inner_cap, slot_idx, g, 1u, boff);
    if (a.inner_fp16 != 0u) {
        ((device half *) SWA_INNER)[ivk * HD + tid] = hk;
        ((device half *) SWA_INNER)[ivv * HD + tid] = hv;
    } else {
        const float fk = float(hk), fv = float(hv);
        const float mk = tg_max(fabs(fk), sh, sg, lane, 4);
        const float sk = max(mk / 127.0f, 1e-7f);
        const float mv = tg_max(fabs(fv), sh, sg, lane, 4);
        const float sv = max(mv / 127.0f, 1e-7f);
        ((device char *) SWA_INNER)[ivk * HD + tid] = (char) clamp(int(rint(fk / sk)), -127, 127);
        ((device char *) SWA_INNER)[ivv * HD + tid] = (char) clamp(int(rint(fv / sv)), -127, 127);
        if (tid == 0) {
            SWA_INNER_SC[ivk] = half(sk);
            SWA_INNER_SC[ivv] = half(sv);
        }
    }
}

// ============================================================================================================
// 6. Phase-A High-Bandwidth Small-T Verify Overhaul (287 GB/s Direct Q4_K + 3-Class MoE + Zero-Copy SWA + Fusions)
//    - k_mv_t_q4k_fast_{1,2}: 2-row/SG, 4-superblocks/SG bitwise Q4_K layout (~287 GB/s T=1, ~217 GB/s T=2!).
//    - k_topk_route_v3: fuses k_topk_b + deterministic 3-class MoE routing into ONE 256-thread TG!
//        cls 0 (cnt==1): k_moe_dir_gu1 (287 GB/s) & k_moe_dir_dn1 (285 GB/s)
//        cls 1 (cnt==2): k_moe_dir_gu2 (217 GB/s) & k_moe_dir_dn2 (279 GB/s)
//        cls 2 (cnt>=3): k_moe_sg4     (200 GB/s) & k_moe_sg4     (216 GB/s)
//    - k_kvprep_verify_dense: eliminates k_kvcopy (336 MB!) + k_swa_stash_dense + 2x k_cs_stash_f32!
//    - k_postconv_stash_verify_{f32,hcs} & k_moe_comb_post_verify_{f32,hcs}: fuses combine + postconv + cs_stash!
// ============================================================================================================

// Ultra-fast 2-row/SG Q4_K small-T (NT = 1 or 2) segmented projection (~287 GB/s T=1, ~217 GB/s T=2!).
// Uses exact dot_q4k / kb_dir_q4k bitwise 16-bit layout (zero branches in scale decode!).
// Takes GemmHArgs where tile_start counts nrows.div_ceil(8). Grid: (total_tiles, 1, 1), TG = 128 (4 SGs x 2 rows).
template <int NT>
kernel void k_mv_t_q4k_fast(device const uchar * W [[buffer(0)]], device const uchar * PB [[buffer(1)]],
                            device float * A [[buffer(2)]], constant GemmHArgs & args [[buffer(5)]],
                            uint tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    uint si = 0u;
    while (si + 1u < args.nseg && tg >= args.seg[si + 1u].tile_start) si++;
    constant HSeg & S = args.seg[si];
    const uint row0 = ((tg - S.tile_start) * 4u + sg) * 2u;
    if (row0 >= S.nrows) return;

    const ulong wbase = (ulong(S.w_hi) << 32) | ulong(S.w_lo);
    device const uchar * base = (S.wsrc ? PB : W) + wbase;
    device const uchar * wp[2] = {
        base + (ulong) row0 * S.row_bytes,
        base + (ulong) min(row0 + 1u, S.nrows - 1u) * S.row_bytes,
    };
    device const half * X = (device const half *) (A + S.xh_off);
    const short ix = lane / 8, it = lane % 8, iq = it / 4, ir = it % 4;
    const int nb = (int) (S.K / 256u);
    float sumf[2][NT];
    for (int r = 0; r < 2; r++) for (int t = 0; t < NT; t++) sumf[r][t] = 0.0f;

    for (int ib = ix; ib < nb; ib += 4) {
        float yl[NT][16], yh[NT][16];
        float4 sumy[NT];
        const uint xoff = (uint) (ib * 256 + 64 * iq + 8 * ir);
        for (int t = 0; t < NT; t++) {
            device const half * y4 = X + (ulong) t * S.K + xoff;
            float4 sy = 0.0f;
            for (short i = 0; i < 8; ++i) {
                yl[t][i + 0] = float(y4[i + 0]);   sy[0] += yl[t][i + 0];
                yl[t][i + 8] = float(y4[i + 32]);  sy[1] += yl[t][i + 8];
                yh[t][i + 0] = float(y4[i + 128]); sy[2] += yh[t][i + 0];
                yh[t][i + 8] = float(y4[i + 160]); sy[3] += yh[t][i + 8];
            }
            sumy[t] = sy;
        }
        for (short r = 0; r < 2; ++r) {
            device const block_q4_K * b = (device const block_q4_K *) wp[r] + ib;
            device const ushort * sc = (device const ushort *) b->scales + iq;
            device const ushort * q1 = (device const ushort *) b->qs + 16 * iq + 4 * ir;
            device const ushort * q2 = q1 + 32;
            ushort sc16[4]; thread const uchar * sc8 = (thread const uchar *) sc16;
            sc16[0] = sc[0] & 0x3f3f; sc16[1] = sc[2] & 0x3f3f;
            sc16[2] = ((sc[4] >> 0) & 0x0f0f) | ((sc[0] & 0xc0c0) >> 2);
            sc16[3] = ((sc[4] >> 4) & 0x0f0f) | ((sc[2] & 0xc0c0) >> 2);
            const float bd = float(b->d), bdm = float(b->dmin);
            for (int t = 0; t < NT; t++) {
                float4 acc1 = 0.0f, acc2 = 0.0f;
                for (short i = 0; i < 4; ++i) {
                    const ushort u1 = q1[i], u2 = q2[i];
                    acc1[0] += yl[t][2 * i + 0] * (u1 & 0x000F);
                    acc1[1] += yl[t][2 * i + 1] * (u1 & 0x0F00);
                    acc1[2] += yl[t][2 * i + 8] * (u1 & 0x00F0);
                    acc1[3] += yl[t][2 * i + 9] * (u1 & 0xF000);
                    acc2[0] += yh[t][2 * i + 0] * (u2 & 0x000F);
                    acc2[1] += yh[t][2 * i + 1] * (u2 & 0x0F00);
                    acc2[2] += yh[t][2 * i + 8] * (u2 & 0x00F0);
                    acc2[3] += yh[t][2 * i + 9] * (u2 & 0xF000);
                }
                sumf[r][t] += bd * ((acc1[0] + (1.f / 256.f) * acc1[1]) * sc8[0] +
                                    (acc1[2] + (1.f / 256.f) * acc1[3]) * sc8[1] * (1.f / 16.f) +
                                    (acc2[0] + (1.f / 256.f) * acc2[1]) * sc8[4] +
                                    (acc2[2] + (1.f / 256.f) * acc2[3]) * sc8[5] * (1.f / 16.f)) -
                              bdm * (sumy[t][0] * sc8[2] + sumy[t][1] * sc8[3] + sumy[t][2] * sc8[6] + sumy[t][3] * sc8[7]);
            }
        }
    }
    for (int r = 0; r < 2; r++) {
        const uint row = row0 + (uint) r;
        for (int t = 0; t < NT; t++) {
            const float y = simd_sum(sumf[r][t]);
            if (lane == 0 && row < S.nrows) {
                if (S.hout != 0u) ((device half *) (A + S.out_off))[(ulong) t * S.ldo + row] = half(y);
                else A[S.out_off + (ulong) t * S.ldo + row] = y;
            }
        }
    }
}
template [[host_name("k_mv_t_q4k_fast_1")]] kernel void k_mv_t_q4k_fast<1>(device const uchar *, device const uchar *, device float *, constant GemmHArgs &, uint, ushort, ushort);
template [[host_name("k_mv_t_q4k_fast_2")]] kernel void k_mv_t_q4k_fast<2>(device const uchar *, device const uchar *, device float *, constant GemmHArgs &, uint, ushort, ushort);

// Zero-spill bitwise 4-superblock-MLP small-T dense matvec (Q4_K / Q6_K / Q8_0 / BF16) for QKV & WO!
// - Q4_K uses the exact `dot_q4k` 4-superblocks-in-flight bitwise layout (`ix = lane / 8`) -> ~250-280 GB/s!
// - Streams X[t] from L1 per block (ZERO `yl[T][16]` register arrays -> ZERO spills even at T=8!).
// - 4 rows/TG -> 576 TGs on `wo` (115 SGs/core vs 7.2 in tc16!), 100% bit-exact FP32 across ALL T=1..8!
#define BW_Q4K_LOAD \
    device const block_q4_K * b = (device const block_q4_K *) rowp + ib; \
    device const ushort * sc = (device const ushort *) b->scales + iq; \
    device const ushort * q1 = (device const ushort *) b->qs + 16 * iq + 4 * ir; \
    device const ushort * q2 = q1 + 32; \
    ushort sc16[4]; thread const uchar * sc8 = (thread const uchar *) sc16; \
    sc16[0] = sc[0] & 0x3f3f; sc16[1] = sc[2] & 0x3f3f; \
    sc16[2] = ((sc[4] >> 0) & 0x0f0f) | ((sc[0] & 0xc0c0) >> 2); \
    sc16[3] = ((sc[4] >> 4) & 0x0f0f) | ((sc[2] & 0xc0c0) >> 2); \
    const float bd = float(b->d), bdm = float(b->dmin); \
    const ushort u10 = q1[0], u11 = q1[1], u12 = q1[2], u13 = q1[3]; \
    const ushort u20 = q2[0], u21 = q2[1], u22 = q2[2], u23 = q2[3]; \
    const uint xoff = (uint) (ib * 256 + 64 * iq + 8 * ir)

#define BW_Q4K_ACC(t_idx, sf) do { \
    device const half4 * xp = (device const half4 *) (X + (ulong) (t_idx) * S.K + xoff); \
    const float4 y0 = float4(xp[0]), y1 = float4(xp[1]); \
    const float4 y2 = float4(xp[8]), y3 = float4(xp[9]); \
    const float4 y4 = float4(xp[32]), y5 = float4(xp[33]); \
    const float4 y6 = float4(xp[40]), y7 = float4(xp[41]); \
    const float sy0 = y0.x + y0.y + y0.z + y0.w + y1.x + y1.y + y1.z + y1.w; \
    const float sy1 = y2.x + y2.y + y2.z + y2.w + y3.x + y3.y + y3.z + y3.w; \
    const float sy2 = y4.x + y4.y + y4.z + y4.w + y5.x + y5.y + y5.z + y5.w; \
    const float sy3 = y6.x + y6.y + y6.z + y6.w + y7.x + y7.y + y7.z + y7.w; \
    const float a0 = y0.x * (u10 & 0x000Fu) + y0.z * (u11 & 0x000Fu) + y1.x * (u12 & 0x000Fu) + y1.z * (u13 & 0x000Fu); \
    const float a1 = y0.y * (u10 & 0x0F00u) + y0.w * (u11 & 0x0F00u) + y1.y * (u12 & 0x0F00u) + y1.w * (u13 & 0x0F00u); \
    const float a2 = y2.x * (u10 & 0x00F0u) + y2.z * (u11 & 0x00F0u) + y3.x * (u12 & 0x00F0u) + y3.z * (u13 & 0x00F0u); \
    const float a3 = y2.y * (u10 & 0xF000u) + y2.w * (u11 & 0xF000u) + y3.y * (u12 & 0xF000u) + y3.w * (u13 & 0xF000u); \
    const float b0 = y4.x * (u20 & 0x000Fu) + y4.z * (u21 & 0x000Fu) + y5.x * (u22 & 0x000Fu) + y5.z * (u23 & 0x000Fu); \
    const float b1 = y4.y * (u20 & 0x0F00u) + y4.w * (u21 & 0x0F00u) + y5.y * (u22 & 0x0F00u) + y5.w * (u23 & 0x0F00u); \
    const float b2 = y6.x * (u20 & 0x00F0u) + y6.z * (u21 & 0x00F0u) + y7.x * (u22 & 0x00F0u) + y7.z * (u23 & 0x00F0u); \
    const float b3 = y6.y * (u20 & 0xF000u) + y6.w * (u21 & 0xF000u) + y7.y * (u22 & 0xF000u) + y7.w * (u23 & 0xF000u); \
    (sf) += bd * ((a0 + (1.f / 256.f) * a1) * sc8[0] + (a2 + (1.f / 256.f) * a3) * sc8[1] * (1.f / 16.f) + \
                  (b0 + (1.f / 256.f) * b1) * sc8[4] + (b2 + (1.f / 256.f) * b3) * sc8[5] * (1.f / 16.f)) - \
            bdm * (sy0 * sc8[2] + sy1 * sc8[3] + sy2 * sc8[6] + sy3 * sc8[7]); \
} while (0)

#define BW_STORE(t_idx, sf) do { \
    const float y = simd_sum(sf); \
    if (lane == 0 && (t_idx) < T) { \
        if (S.hout != 0u) ((device half *) (A + S.out_off))[(ulong) (t_idx) * S.ldo + row] = half(y); \
        else A[S.out_off + (ulong) (t_idx) * S.ldo + row] = y; \
    } \
} while (0)

template <int MAX_T>
kernel void k_mv_t_bw(device const uchar * W [[buffer(0)]], device const uchar * PB [[buffer(1)]],
                      device float * A [[buffer(2)]], constant GemmHArgs & args [[buffer(5)]],
                      uint tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    uint si = 0u;
    while (si + 1u < args.nseg && tg >= args.seg[si + 1u].tile_start) si++;
    constant HSeg & S = args.seg[si];
    const uint row = (tg - S.tile_start) * 4u + sg;
    if (row >= S.nrows) return;
    const uint T = min(args.T, (uint) MAX_T);
    if (T == 0u) return;

    const ulong wbase = (ulong(S.w_hi) << 32) | ulong(S.w_lo);
    device const uchar * rowp = (S.wsrc ? PB : W) + wbase + (ulong) row * S.row_bytes;
    device const half * X = (device const half *) (A + S.xh_off);

    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    float s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    const uint t1 = min(1u, T - 1u), t2 = min(2u, T - 1u), t3 = min(3u, T - 1u);
    const uint t4 = min(4u, T - 1u), t5 = min(5u, T - 1u), t6 = min(6u, T - 1u), t7 = min(7u, T - 1u);

    if (S.wtype == 12u) {
        const short ix = lane / 8, it = lane % 8, iq = it / 4, ir = it % 4;
        const int nb = (int) (S.K / 256u);
        if (MAX_T <= 4) {
            if (T == 1u) {
                for (int ib = ix; ib < nb; ib += 4) { BW_Q4K_LOAD; BW_Q4K_ACC(0u, s0); }
            } else if (T == 2u) {
                for (int ib = ix; ib < nb; ib += 4) { BW_Q4K_LOAD; BW_Q4K_ACC(0u, s0); BW_Q4K_ACC(1u, s1); }
            } else {
                for (int ib = ix; ib < nb; ib += 4) { BW_Q4K_LOAD; BW_Q4K_ACC(0u, s0); BW_Q4K_ACC(1u, s1); BW_Q4K_ACC(2u, s2); BW_Q4K_ACC(t3, s3); }
            }
        } else {
            for (int ib = ix; ib < nb; ib += 4) {
                BW_Q4K_LOAD;
                BW_Q4K_ACC(0u, s0); BW_Q4K_ACC(1u, s1); BW_Q4K_ACC(2u, s2); BW_Q4K_ACC(3u, s3);
                BW_Q4K_ACC(t4, s4); BW_Q4K_ACC(t5, s5); BW_Q4K_ACC(t6, s6); BW_Q4K_ACC(t7, s7);
            }
        }
    } else if (S.wtype == 14u) {
        device const block_q6_K * wb = (device const block_q6_K *) rowp;
        const uint n = lane >> 4, g = (lane >> 2) & 3u, sub = lane & 3u, l0 = sub * 8u;
        const uint sh4 = (g >> 1) * 4u, sh2 = g * 2u;
        const uint sc_idx = 8u * n + (sub >> 1) + 2u * g;
        const uint ql_off = 64u * n + (g & 1u) * 32u + l0;
        const uint qh_off = 32u * n + l0;
        const uint x_in_blk = 128u * n + 32u * g + l0;
        const int nb = (int) (S.K / 256u);
        for (int ib = 0; ib < nb; ib++) {
            device const block_q6_K * b = wb + ib;
            const float df = float(b->d) * float(b->scales[sc_idx]);
            const ushort4 ql4 = ushort4(*(device const packed_ushort4 *) (b->ql + ql_off));
            const ushort4 qh4 = ushort4(*(device const packed_ushort4 *) (b->qh + qh_off));
            const uint4 l0u = uint4(ql4.x & 0xFFu, ql4.x >> 8, ql4.y & 0xFFu, ql4.y >> 8);
            const uint4 l1u = uint4(ql4.z & 0xFFu, ql4.z >> 8, ql4.w & 0xFFu, ql4.w >> 8);
            const uint4 h0u = uint4(qh4.x & 0xFFu, qh4.x >> 8, qh4.y & 0xFFu, qh4.y >> 8);
            const uint4 h1u = uint4(qh4.z & 0xFFu, qh4.z >> 8, qh4.w & 0xFFu, qh4.w >> 8);
            const float4 w0 = float4(int4(((l0u >> sh4) & 0xFu) | (((h0u >> sh2) & 3u) << 4)) - 32) * df;
            const float4 w1 = float4(int4(((l1u >> sh4) & 0xFu) | (((h1u >> sh2) & 3u) << 4)) - 32) * df;
            const uint xoff = (uint) ib * 256u + x_in_blk;
            #define BW6_ACC(ti, sf) do { device const half * xt = X + (ulong) (ti) * S.K + xoff; (sf) += dot(w0, float4(*(device const half4 *) xt)) + dot(w1, float4(*(device const half4 *) (xt + 4u))); } while (0)
            if (MAX_T <= 4) {
                BW6_ACC(0u, s0); if (T > 1u) BW6_ACC(t1, s1); if (T > 2u) BW6_ACC(t2, s2); if (T > 3u) BW6_ACC(t3, s3);
            } else {
                BW6_ACC(0u, s0); BW6_ACC(1u, s1); BW6_ACC(2u, s2); BW6_ACC(3u, s3);
                BW6_ACC(t4, s4); BW6_ACC(t5, s5); BW6_ACC(t6, s6); BW6_ACC(t7, s7);
            }
            #undef BW6_ACC
        }
    } else if (S.wtype == 8u) {
        const int nb = (int) (S.K / 32u);
        for (int ib = lane; ib < nb; ib += 32) {
            device const block_q8_0 * bq = (device const block_q8_0 *) rowp + ib;
            const float d = float(bq->d);
            device const packed_char4 * q = (device const packed_char4 *) bq->qs;
            const char4 q0 = char4(q[0]), q1 = char4(q[1]), q2 = char4(q[2]), q3 = char4(q[3]);
            const char4 q4 = char4(q[4]), q5 = char4(q[5]), q6 = char4(q[6]), q7 = char4(q[7]);
            #define BW8_ACC(ti, sf) do { device const half4 * xp = (device const half4 *) (X + (ulong) (ti) * S.K + (ulong) ib * 32ul); (sf) += (dot(float4(xp[0]), float4(q0)) + dot(float4(xp[1]), float4(q1)) + dot(float4(xp[2]), float4(q2)) + dot(float4(xp[3]), float4(q3)) + dot(float4(xp[4]), float4(q4)) + dot(float4(xp[5]), float4(q5)) + dot(float4(xp[6]), float4(q6)) + dot(float4(xp[7]), float4(q7))) * d; } while (0)
            if (MAX_T <= 4) {
                BW8_ACC(0u, s0); if (T > 1u) BW8_ACC(t1, s1); if (T > 2u) BW8_ACC(t2, s2); if (T > 3u) BW8_ACC(t3, s3);
            } else {
                BW8_ACC(0u, s0); BW8_ACC(1u, s1); BW8_ACC(2u, s2); BW8_ACC(3u, s3);
                BW8_ACC(t4, s4); BW8_ACC(t5, s5); BW8_ACC(t6, s6); BW8_ACC(t7, s7);
            }
            #undef BW8_ACC
        }
    } else if (S.wtype == 30u) {
        device const ushort * wp = (device const ushort *) rowp;
        for (uint k = lane * 8u; k < S.K; k += 256u) {
            const ushort4 a4 = *(device const ushort4 *) (wp + k);
            const ushort4 b4 = *(device const ushort4 *) (wp + k + 4u);
            const float4 wa = float4(bf16f(a4.x), bf16f(a4.y), bf16f(a4.z), bf16f(a4.w));
            const float4 wb = float4(bf16f(b4.x), bf16f(b4.y), bf16f(b4.z), bf16f(b4.w));
            #define BWB_ACC(ti, sf) do { device const half * xt = X + (ulong) (ti) * S.K + k; (sf) += dot(wa, float4(*(device const half4 *) xt)) + dot(wb, float4(*(device const half4 *) (xt + 4u))); } while (0)
            if (MAX_T <= 4) {
                BWB_ACC(0u, s0); if (T > 1u) BWB_ACC(t1, s1); if (T > 2u) BWB_ACC(t2, s2); if (T > 3u) BWB_ACC(t3, s3);
            } else {
                BWB_ACC(0u, s0); BWB_ACC(1u, s1); BWB_ACC(2u, s2); BWB_ACC(3u, s3);
                BWB_ACC(t4, s4); BWB_ACC(t5, s5); BWB_ACC(t6, s6); BWB_ACC(t7, s7);
            }
            #undef BWB_ACC
        }
    }
    if (MAX_T <= 4) {
        BW_STORE(0u, s0); if (T > 1u) BW_STORE(1u, s1); if (T > 2u) BW_STORE(2u, s2); if (T > 3u) BW_STORE(3u, s3);
    } else {
        BW_STORE(0u, s0); BW_STORE(1u, s1); BW_STORE(2u, s2); BW_STORE(3u, s3);
        BW_STORE(4u, s4); BW_STORE(5u, s5); BW_STORE(6u, s6); BW_STORE(7u, s7);
    }
}
#undef BW_Q4K_LOAD
#undef BW_Q4K_ACC
#undef BW_STORE
template [[host_name("k_mv_t_bw_4")]] kernel void k_mv_t_bw<4>(device const uchar *, device const uchar *, device float *, constant GemmHArgs &, uint, ushort, ushort);
template [[host_name("k_mv_t_bw_8")]] kernel void k_mv_t_bw<8>(device const uchar *, device const uchar *, device float *, constant GemmHArgs &, uint, ushort, ushort);

// High-occupancy 1-SG / BM=16 / MT=8 / BK=32 Metal 4 Tensor-Core GEMM for ALL small-T (1 <= T <= 8)!
// - ONLY 2 KiB TG SRAM (sa[2][16*32]) -> 16 TGs/core!
// - ZERO threadgroup_barrier stalls (simdgroup_barrier only!) + ONLY 4 float accum regs/thread!
// - 4x more TGs than k_gemm_sg4 (144 TGs for wo, ~640 TGs for qkv) -> saturates all 20 M5 Pro GPU cores!
// - 100% bit-exact identical across ALL T in 1..8!
// Grid: (1, total_tiles_16, 1), TG = 32 (1 SG).
kernel void k_gemm_tc16(device const uchar * W [[buffer(0)]], device const uchar * PB [[buffer(1)]],
                        device float * A [[buffer(2)]], constant GemmHArgs & args [[buffer(5)]],
                        uint2 tgq [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int BM = 16, BK = 32;
    threadgroup half sa[2][BM * BK];
    uint si = 0u;
    while (si + 1u < args.nseg && tgq.y >= args.seg[si + 1u].tile_start) si++;
    constant HSeg & S = args.seg[si];
    const uint r0 = (tgq.y - S.tile_start) * BM;
    const uint K = S.K, T = args.T;
    const int nt = min(8, (int) T);

    auto tA0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa[0], dextents<int32_t, 2>(BK, BM));
    auto tA1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa[1], dextents<int32_t, 2>(BK, BM));
    auto tX  = tensor((device half *) (A + S.xh_off), dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(8, BM, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA0), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    const uint widx = lane * 16u, rr = lane >> 1, hp = lane & 1u;
    device const uchar * wr = (S.wsrc ? PB : W) + (ulong(S.w_hi) << 32 | S.w_lo) + (ulong) min(r0 + rr, S.nrows - 1u) * S.row_bytes;
    WHead wh; half4 wv[4];
    wstage(wr, S.wtype, 0u, hp, wh, wv);
    for (int i = 0; i < 4; i++) ((threadgroup half4 *) (sa[0] + widx))[i] = wv[i];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) wstage(wr, S.wtype, k0 + BK, hp, wh, wv);
        auto sx = tX.slice(k0, 0);
        if (buf == 0u) mm.run(sx, tA0, cT); else mm.run(sx, tA1, cT);
        if (more) for (int i = 0; i < 4; i++) ((threadgroup half4 *) (sa[buf ^ 1u] + widx))[i] = wv[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1u;
    }

    if (S.hout) {
        device half * yo = (device half *) (A + S.out_off);
        for (short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto ix = cT.get_multidimensional_index(i);
                const uint r = r0 + ix[0], t = ix[1];
                if (r < S.nrows && t < T) yo[(ulong) t * S.ldo + r] = half(cT[i]);
            }
        }
        return;
    }
    auto tC = tensor(A + S.out_off + r0, dextents<int32_t, 2>(min(BM, (int) (S.nrows - r0)), nt), array<int, 2>({1, (int) S.ldo}));
    cT.store(tC);
}

// ---- BK=64 weight tile staging into threadgroup half4 sa_row_h4[16] (64 half weights per row).
// Eliminates 2x duplicate Q4_K/Q5_0/Q6_K/Q8_0 loads AND halves matmul2d + simdgroup_barrier counts!
// 2-lane-per-row variant (BM = 16, hp in 0..1):
inline void wstage64(device const uchar * wr, uint wtype, uint k0, uint hp, bool first,
                     thread WHead & h, threadgroup half4 * sa_row_h4) {
    if (wtype == 12u) {
        device const block_q4_K * b = (device const block_q4_K *) wr + (k0 / 256u);
        const uint pair = (k0 % 256u) / 64u;
        if (pair == 0u || first) {
            h.d = float(b->d); h.m = float(b->dmin);
            const uint3 sc3 = *(device const packed_uint3 *) b->scales;
            h.s0 = sc3.x; h.s1 = sc3.y; h.s2 = sc3.z;
        }
        uint sc0, mn0, sc1, mn1;
        if (pair < 2u) {
            const uint sh0 = pair * 16u;
            sc0 = (h.s0 >> sh0) & 63u;        mn0 = (h.s1 >> sh0) & 63u;
            sc1 = (h.s0 >> (sh0 + 8u)) & 63u; mn1 = (h.s1 >> (sh0 + 8u)) & 63u;
        } else {
            const uint sh0 = (pair - 2u) * 16u;
            const uint hi0 = (h.s2 >> sh0) & 0xFFu;
            const uint hi1 = (h.s2 >> (sh0 + 8u)) & 0xFFu;
            sc0 = (hi0 & 0xFu) | (((h.s0 >> (sh0 + 6u)) & 3u) << 4);
            mn0 = (hi0 >> 4)   | (((h.s1 >> (sh0 + 6u)) & 3u) << 4);
            sc1 = (hi1 & 0xFu) | (((h.s0 >> (sh0 + 14u)) & 3u) << 4);
            mn1 = (hi1 >> 4)   | (((h.s1 >> (sh0 + 14u)) & 3u) << 4);
        }
        const float df0 = h.d * float(sc0), mf0 = h.m * float(mn0);
        const float df1 = h.d * float(sc1), mf1 = h.m * float(mn1);
        const uint4 raw = *(device const uint4 *) (b->qs + pair * 32u + hp * 16u);
        const uint4 lo = raw & 0x0F0F0F0Fu;
        const uint4 hi = (raw >> 4) & 0x0F0F0F0Fu;
        threadgroup half4 * d0 = sa_row_h4 + hp * 4u;
        threadgroup half4 * d1 = sa_row_h4 + 8u + hp * 4u;
        d0[0] = half4(fma(float4(as_type<uchar4>(lo.x)), df0, -mf0));
        d0[1] = half4(fma(float4(as_type<uchar4>(lo.y)), df0, -mf0));
        d0[2] = half4(fma(float4(as_type<uchar4>(lo.z)), df0, -mf0));
        d0[3] = half4(fma(float4(as_type<uchar4>(lo.w)), df0, -mf0));
        d1[0] = half4(fma(float4(as_type<uchar4>(hi.x)), df1, -mf1));
        d1[1] = half4(fma(float4(as_type<uchar4>(hi.y)), df1, -mf1));
        d1[2] = half4(fma(float4(as_type<uchar4>(hi.z)), df1, -mf1));
        d1[3] = half4(fma(float4(as_type<uchar4>(hi.w)), df1, -mf1));
    } else if (wtype == 8u) {
        device const block_q8_0 * b = (device const block_q8_0 *) wr + (k0 / 32u) + hp;
        const half d = b->d;
        device const packed_char4 * q = (device const packed_char4 *) b->qs;
        threadgroup half4 * dst = sa_row_h4 + hp * 8u;
        for (int i = 0; i < 8; i++) dst[i] = half4(char4(q[i])) * d;
    } else if (wtype == 6u) {
        device const block_q5_0 * b = (device const block_q5_0 *) wr + (k0 / 32u) + hp;
        const half d = b->d;
        const ushort4 qa = ushort4(((device const packed_ushort4 *) b->qs)[0]);
        const ushort4 qb = ushort4(((device const packed_ushort4 *) b->qs)[1]);
        const uint4 v = uint4(uint(qa.x) | (uint(qa.y) << 16), uint(qa.z) | (uint(qa.w) << 16),
                              uint(qb.x) | (uint(qb.y) << 16), uint(qb.z) | (uint(qb.w) << 16));
        const uint hb_lo = ((device const ushort *) b->qh)[0];
        const uint hb_hi = ((device const ushort *) b->qh)[1];
        threadgroup half4 * dst = sa_row_h4 + hp * 8u;
        for (int i = 0; i < 4; i++) {
            const uint n0 = v[i] & 0x0F0F0F0Fu;
            const uint h0 = (((hb_lo >> (4 * i)) & 0xFu) * 0x00204081u) & 0x01010101u;
            dst[i] = half4(as_type<char4>(n0 | ((0x01010101u - h0) * 0xF0u))) * d;
            const uint n1 = (v[i] >> 4) & 0x0F0F0F0Fu;
            const uint h1 = (((hb_hi >> (4 * i)) & 0xFu) * 0x00204081u) & 0x01010101u;
            dst[4 + i] = half4(as_type<char4>(n1 | ((0x01010101u - h1) * 0xF0u))) * d;
        }
    } else if (wtype == 14u) {
        device const block_q6_K * b = (device const block_q6_K *) wr + (k0 / 256u);
        const uint w = k0 % 256u, n = w / 128u, half64 = (w % 128u) / 64u;
        const uint g0 = 2u * half64, g1 = g0 + 1u, l0 = hp * 16u;
        const float bd = float(b->d);
        const float df0 = bd * float(b->scales[8u * n + hp + 2u * g0]);
        const float df1 = bd * float(b->scales[8u * n + hp + 2u * g1]);
        device const packed_uchar4 * ql0 = (device const packed_uchar4 *) (b->ql + 64u * n + l0);
        device const packed_uchar4 * ql1 = (device const packed_uchar4 *) (b->ql + 64u * n + 32u + l0);
        device const packed_uchar4 * qh  = (device const packed_uchar4 *) (b->qh + 32u * n + l0);
        const uint s4 = half64 * 4u, s20 = 2u * g0, s21 = 2u * g1;
        threadgroup half4 * d0 = sa_row_h4 + hp * 4u;
        threadgroup half4 * d1 = sa_row_h4 + 8u + hp * 4u;
        for (int i = 0; i < 4; i++) {
            const uint4 h4 = uint4(uchar4(qh[i]));
            const uint4 l40 = uint4(uchar4(ql0[i]));
            const uint4 l41 = uint4(uchar4(ql1[i]));
            const int4 q0 = int4(((l40 >> s4) & 0xFu) | (((h4 >> s20) & 3u) << 4)) - 32;
            const int4 q1 = int4(((l41 >> s4) & 0xFu) | (((h4 >> s21) & 3u) << 4)) - 32;
            d0[i] = half4(float4(q0) * df0);
            d1[i] = half4(float4(q1) * df1);
        }
    } else {
        device const packed_ushort4 * p = (device const packed_ushort4 *) ((device const ushort *) wr + k0 + hp * 32u);
        threadgroup half4 * dst = sa_row_h4 + hp * 8u;
        for (int i = 0; i < 8; i++) dst[i] = half4(as_type<float4>(uint4(ushort4(p[i])) << 16));
    }
}

// 4-lane-per-row variant (BM = 8, q4 in 0..3): half the cache-line scatter & only 1 KiB TG SRAM/SG!
inline void wstage64_4lane(device const uchar * wr, uint wtype, uint k0, uint q4, bool first,
                           thread WHead & h, threadgroup half4 * sa_row_h4) {
    if (wtype == 12u) {
        device const block_q4_K * b = (device const block_q4_K *) wr + (k0 / 256u);
        const uint pair = (k0 % 256u) / 64u;
        if (pair == 0u || first) {
            h.d = float(b->d); h.m = float(b->dmin);
            const uint3 sc3 = *(device const packed_uint3 *) b->scales;
            h.s0 = sc3.x; h.s1 = sc3.y; h.s2 = sc3.z;
        }
        uint sc0, mn0, sc1, mn1;
        if (pair < 2u) {
            const uint sh0 = pair * 16u;
            sc0 = (h.s0 >> sh0) & 63u;        mn0 = (h.s1 >> sh0) & 63u;
            sc1 = (h.s0 >> (sh0 + 8u)) & 63u; mn1 = (h.s1 >> (sh0 + 8u)) & 63u;
        } else {
            const uint sh0 = (pair - 2u) * 16u;
            const uint hi0 = (h.s2 >> sh0) & 0xFFu;
            const uint hi1 = (h.s2 >> (sh0 + 8u)) & 0xFFu;
            sc0 = (hi0 & 0xFu) | (((h.s0 >> (sh0 + 6u)) & 3u) << 4);
            mn0 = (hi0 >> 4)   | (((h.s1 >> (sh0 + 6u)) & 3u) << 4);
            sc1 = (hi1 & 0xFu) | (((h.s0 >> (sh0 + 14u)) & 3u) << 4);
            mn1 = (hi1 >> 4)   | (((h.s1 >> (sh0 + 14u)) & 3u) << 4);
        }
        const float df0 = h.d * float(sc0), mf0 = h.m * float(mn0);
        const float df1 = h.d * float(sc1), mf1 = h.m * float(mn1);
        const uint2 raw = *(device const uint2 *) (b->qs + pair * 32u + q4 * 8u);
        const uint2 lo = raw & 0x0F0F0F0Fu;
        const uint2 hi = (raw >> 4) & 0x0F0F0F0Fu;
        threadgroup half4 * d0 = sa_row_h4 + q4 * 2u;
        threadgroup half4 * d1 = sa_row_h4 + 8u + q4 * 2u;
        d0[0] = half4(fma(float4(as_type<uchar4>(lo.x)), df0, -mf0));
        d0[1] = half4(fma(float4(as_type<uchar4>(lo.y)), df0, -mf0));
        d1[0] = half4(fma(float4(as_type<uchar4>(hi.x)), df1, -mf1));
        d1[1] = half4(fma(float4(as_type<uchar4>(hi.y)), df1, -mf1));
    } else {
        half wv[16];
        deq16(wr, wtype, k0 + q4 * 16u, wv);
        threadgroup half4 * dst = sa_row_h4 + q4 * 4u;
        for (int i = 0; i < 4; i++) dst[i] = ((thread half4 *) wv)[i];
    }
}

// Unpack one pair (0..3) of 64 Q4_K weights from pre-fetched superblock registers into threadgroup half4 sa_row_h4[16]!
inline void q4k_unpack_pair(float hd, float hm, uint3 sc3, uint4 raw, uint pair, uint hp, threadgroup half4 * sa_row_h4) {
    uint sc0, mn0, sc1, mn1;
    if (pair < 2u) {
        const uint sh0 = pair * 16u;
        sc0 = (sc3.x >> sh0) & 63u;        mn0 = (sc3.y >> sh0) & 63u;
        sc1 = (sc3.x >> (sh0 + 8u)) & 63u; mn1 = (sc3.y >> (sh0 + 8u)) & 63u;
    } else {
        const uint sh0 = (pair - 2u) * 16u;
        const uint hi0 = (sc3.z >> sh0) & 0xFFu;
        const uint hi1 = (sc3.z >> (sh0 + 8u)) & 0xFFu;
        sc0 = (hi0 & 0xFu) | (((sc3.x >> (sh0 + 6u)) & 3u) << 4);
        mn0 = (hi0 >> 4)   | (((sc3.y >> (sh0 + 6u)) & 3u) << 4);
        sc1 = (hi1 & 0xFu) | (((sc3.x >> (sh0 + 14u)) & 3u) << 4);
        mn1 = (hi1 >> 4)   | (((sc3.y >> (sh0 + 14u)) & 3u) << 4);
    }
    const float df0 = hd * float(sc0), mf0 = hm * float(mn0);
    const float df1 = hd * float(sc1), mf1 = hm * float(mn1);
    const uint4 lo = raw & 0x0F0F0F0Fu;
    const uint4 hi = (raw >> 4) & 0x0F0F0F0Fu;
    threadgroup half4 * d0 = sa_row_h4 + hp * 4u;
    threadgroup half4 * d1 = sa_row_h4 + 8u + hp * 4u;
    d0[0] = half4(fma(float4(as_type<uchar4>(lo.x)), df0, -mf0));
    d0[1] = half4(fma(float4(as_type<uchar4>(lo.y)), df0, -mf0));
    d0[2] = half4(fma(float4(as_type<uchar4>(lo.z)), df0, -mf0));
    d0[3] = half4(fma(float4(as_type<uchar4>(lo.w)), df0, -mf0));
    d1[0] = half4(fma(float4(as_type<uchar4>(hi.x)), df1, -mf1));
    d1[1] = half4(fma(float4(as_type<uchar4>(hi.y)), df1, -mf1));
    d1[2] = half4(fma(float4(as_type<uchar4>(hi.z)), df1, -mf1));
    d1[3] = half4(fma(float4(as_type<uchar4>(hi.w)), df1, -mf1));
}

// High-occupancy BK=64 Tensor-Core Small-T Segmented GEMM (NSG independent SGs/TG, Split-K via args.pad0!).
// Software-pipelines full 256-weight Q4_K superblocks into registers -> overlaps DRAM fetch with matmul2d at 2 KiB TG SRAM!
// Grid: (nsplit, total_tiles, 1) where tile_start counts nrows.div_ceil(16 * NSG), TG = 32 * NSG.
template <int NSG>
kernel void k_gemm_tc16_bk64_t(device const uchar * W [[buffer(0)]], device const uchar * PB [[buffer(1)]],
                               device float * A [[buffer(2)]], constant GemmHArgs & args [[buffer(5)]],
                               uint2 tgq [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int BM = 16, BK = 64;
    threadgroup half4 sa4[NSG][BM * (BK / 4)];
    uint si = 0u;
    while (si + 1u < args.nseg && tgq.y >= args.seg[si + 1u].tile_start) si++;
    constant HSeg & S = args.seg[si];
    const uint r0 = ((tgq.y - S.tile_start) * (uint) NSG + sg) * (uint) BM;
    if (r0 >= S.nrows) return;
    const uint K = S.K, T = args.T;
    const int nt = min(8, (int) T);
    const uint nsplit = max(args.pad0, 1u);
    const uint sp = tgq.x;
    const uint k_per = ((K / nsplit) / (uint) BK) * (uint) BK;
    const uint k_beg = sp * k_per;
    const uint k_end = (sp + 1u == nsplit) ? K : (k_beg + k_per);

    threadgroup half * sa = (threadgroup half *) sa4[sg];
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(BK, BM));
    auto tX = tensor((device half *) (A + S.xh_off), dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(8, BM, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    const uint rr = lane >> 1, hp = lane & 1u;
    device const uchar * wr = (S.wsrc ? PB : W) + (ulong(S.w_hi) << 32 | S.w_lo) + (ulong) min(r0 + rr, S.nrows - 1u) * S.row_bytes;
    threadgroup half4 * my_row = sa4[sg] + rr * 16u;
    if (S.wtype == 12u && (k_beg & 255u) == 0u && ((k_end - k_beg) & 255u) == 0u && k_beg < k_end) {
        device const block_q4_K * b = (device const block_q4_K *) wr + (k_beg / 256u);
        for (uint k_sb = k_beg; k_sb < k_end; k_sb += 256u, b++) {
            const float hd = float(b->d), hm = float(b->dmin);
            const uint3 sc3 = *(device const packed_uint3 *) b->scales;
            const uint4 q0 = *(device const uint4 *) (b->qs + 0u  + hp * 16u);
            const uint4 q1 = *(device const uint4 *) (b->qs + 32u + hp * 16u);
            const uint4 q2 = *(device const uint4 *) (b->qs + 64u + hp * 16u);
            const uint4 q3 = *(device const uint4 *) (b->qs + 96u + hp * 16u);

            q4k_unpack_pair(hd, hm, sc3, q0, 0u, hp, my_row);
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);
            { auto sx = tX.slice(k_sb + 0u, 0); mm.run(sx, tA, cT); }
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);

            q4k_unpack_pair(hd, hm, sc3, q1, 1u, hp, my_row);
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);
            { auto sx = tX.slice(k_sb + 64u, 0); mm.run(sx, tA, cT); }
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);

            q4k_unpack_pair(hd, hm, sc3, q2, 2u, hp, my_row);
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);
            { auto sx = tX.slice(k_sb + 128u, 0); mm.run(sx, tA, cT); }
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);

            q4k_unpack_pair(hd, hm, sc3, q3, 3u, hp, my_row);
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);
            { auto sx = tX.slice(k_sb + 192u, 0); mm.run(sx, tA, cT); }
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        WHead wh;
        for (uint k0 = k_beg; k0 < k_end; k0 += BK) {
            wstage64(wr, S.wtype, k0, hp, k0 == k_beg, wh, my_row);
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
            else simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sx = tX.slice(k0, 0);
            mm.run(sx, tA, cT);
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
            else simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const ulong out_base = (ulong) S.out_off + (ulong) sp * (ulong) T * (ulong) S.ldo;
    if (S.hout) {
        device half * yo = (device half *) (A + out_base);
        for (short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto ix = cT.get_multidimensional_index(i);
                const uint r = r0 + ix[0], t = ix[1];
                if (r < S.nrows && t < T) yo[(ulong) t * S.ldo + r] = half(cT[i]);
            }
        }
        return;
    }
    auto tC = tensor(A + out_base + r0, dextents<int32_t, 2>(min(BM, (int) (S.nrows - r0)), nt), array<int, 2>({1, (int) S.ldo}));
    cT.store(tC);
}

template [[host_name("k_gemm_tc16_bk64_1")]] kernel void k_gemm_tc16_bk64_t<1>(device const uchar *, device const uchar *, device float *, constant GemmHArgs &, uint2, ushort, ushort);
template [[host_name("k_gemm_tc16_bk64_2")]] kernel void k_gemm_tc16_bk64_t<2>(device const uchar *, device const uchar *, device float *, constant GemmHArgs &, uint2, ushort, ushort);
template [[host_name("k_gemm_tc16_bk64_4")]] kernel void k_gemm_tc16_bk64_t<4>(device const uchar *, device const uchar *, device float *, constant GemmHArgs &, uint2, ushort, ushort);

// Ultra-low-SRAM (1 KiB/SG) BM=8, BK=64, 4-lane/row Tensor-Core Small-T GEMM (NSG=4 -> 4 KiB/TG, 2x SG residency!).
// Grid: (nsplit, total_tiles, 1) where tile_start counts nrows.div_ceil(8 * 4 = 32), TG = 128.
kernel void k_gemm_tc8_bk64_4(device const uchar * W [[buffer(0)]], device const uchar * PB [[buffer(1)]],
                              device float * A [[buffer(2)]], constant GemmHArgs & args [[buffer(5)]],
                              uint2 tgq [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int BM = 8, BK = 64;
    threadgroup half4 sa4[4][BM * (BK / 4)];
    uint si = 0u;
    while (si + 1u < args.nseg && tgq.y >= args.seg[si + 1u].tile_start) si++;
    constant HSeg & S = args.seg[si];
    const uint r0 = ((tgq.y - S.tile_start) * 4u + sg) * (uint) BM;
    if (r0 >= S.nrows) return;
    const uint K = S.K, T = args.T;
    const int nt = min(8, (int) T);
    const uint nsplit = max(args.pad0, 1u);
    const uint sp = tgq.x;
    const uint k_per = ((K / nsplit) / (uint) BK) * (uint) BK;
    const uint k_beg = sp * k_per;
    const uint k_end = (sp + 1u == nsplit) ? K : (k_beg + k_per);

    threadgroup half * sa = (threadgroup half *) sa4[sg];
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(BK, BM));
    auto tX = tensor((device half *) (A + S.xh_off), dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, BM, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    const uint rr = lane >> 2, q4 = lane & 3u;
    device const uchar * wr = (S.wsrc ? PB : W) + (ulong(S.w_hi) << 32 | S.w_lo) + (ulong) min(r0 + rr, S.nrows - 1u) * S.row_bytes;
    threadgroup half4 * my_row = sa4[sg] + rr * 16u;
    WHead wh;
    for (uint k0 = k_beg; k0 < k_end; k0 += BK) {
        wstage64_4lane(wr, S.wtype, k0, q4, k0 == k_beg, wh, my_row);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tX.slice(k0, 0);
        mm.run(sx, tA, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong out_base = (ulong) S.out_off + (ulong) sp * (ulong) T * (ulong) S.ldo;
    if (S.hout) {
        device half * yo = (device half *) (A + out_base);
        for (short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto ix = cT.get_multidimensional_index(i);
                const uint r = r0 + ix[0], t = ix[1];
                if (r < S.nrows && t < T) yo[(ulong) t * S.ldo + r] = half(cT[i]);
            }
        }
        return;
    }
    auto tC = tensor(A + out_base + r0, dextents<int32_t, 2>(min(BM, (int) (S.nrows - r0)), nt), array<int, 2>({1, (int) S.ldo}));
    cT.store(tC);
}


// High-occupancy BK=64 Tensor-Core Small-T MoE (1 <= cnt <= 8, NSG independent SGs/TG, ZERO threadgroup_barrier!).
// Reuses dead sa4[sg] as threadgroup float sc[8][16] epilogue staging -> ZERO extra TG SRAM & ZERO layout assumptions!
// Grid: (tiles, (FF/8)/NSG for situ=1 or (E/16)/NSG for situ=0), TG = 32 * NSG.
template <int NSG>
kernel void k_moe_tc16_bk64_t(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]],
                              constant MoeGemmHArgs & a [[buffer(5)]],
                              uint2 tgq [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int BM = 16, BK = 64;
    threadgroup half4 sa4[NSG][BM * (BK / 4)];
    if (tgq.x >= ((device const uint *) (A + a.ntiles_off))[0]) return;
    const uint cb = tgq.y * (uint) NSG + sg;
    if (a.situ ? (cb * 8u >= FF) : (cb * 16u >= a.nrows)) return;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tgq.x * 4u;
    const uint e = tl[0], as0 = tl[1], cnt = min(tl[2], 8u);
    if (cnt == 0u) return;
    const int nt = (int) cnt;
    const uint K = a.K;

    threadgroup half * sa = (threadgroup half *) sa4[sg];
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(BK, BM));
    auto tX = tensor((device half *) (A + a.xh_off) + (ulong) as0 * K, dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(8, BM, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    const uint rr = lane >> 1, hp = lane & 1u;
    const uint wrow = a.situ ? ((rr < 8u) ? cb * 8u + rr : FF + cb * 8u + (rr - 8u)) : (cb * 16u + rr);
    device const uchar * wr = W + (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes + (ulong) wrow * a.row_bytes;
    threadgroup half4 * my_row = sa4[sg] + rr * 16u;
    if (a.wtype == 12u && (K & 255u) == 0u) {
        device const block_q4_K * b = (device const block_q4_K *) wr;
        for (uint k_sb = 0u; k_sb < K; k_sb += 256u, b++) {
            const float hd = float(b->d), hm = float(b->dmin);
            const uint3 sc3 = *(device const packed_uint3 *) b->scales;
            const uint4 q0 = *(device const uint4 *) (b->qs + 0u  + hp * 16u);
            const uint4 q1 = *(device const uint4 *) (b->qs + 32u + hp * 16u);
            const uint4 q2 = *(device const uint4 *) (b->qs + 64u + hp * 16u);
            const uint4 q3 = *(device const uint4 *) (b->qs + 96u + hp * 16u);

            q4k_unpack_pair(hd, hm, sc3, q0, 0u, hp, my_row);
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);
            { auto sx = tX.slice(k_sb + 0u, 0); mm.run(sx, tA, cT); }
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);

            q4k_unpack_pair(hd, hm, sc3, q1, 1u, hp, my_row);
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);
            { auto sx = tX.slice(k_sb + 64u, 0); mm.run(sx, tA, cT); }
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);

            q4k_unpack_pair(hd, hm, sc3, q2, 2u, hp, my_row);
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);
            { auto sx = tX.slice(k_sb + 128u, 0); mm.run(sx, tA, cT); }
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);

            q4k_unpack_pair(hd, hm, sc3, q3, 3u, hp, my_row);
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);
            { auto sx = tX.slice(k_sb + 192u, 0); mm.run(sx, tA, cT); }
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup); else simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        WHead wh;
        for (uint k0 = 0u; k0 < K; k0 += BK) {
            wstage64(wr, a.wtype, k0, hp, k0 == 0u, wh, my_row);
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
            else simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sx = tX.slice(k0, 0);
            mm.run(sx, tA, cT);
            if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
            else simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reuse dead sa4[sg] (2048 B, 8-byte aligned) as sc[8][16] float (512 B)!
    threadgroup float * sc = (threadgroup float *) sa4[sg];
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(BM, nt));
    cT.store(tC);
    if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    else simdgroup_barrier(mem_flags::mem_threadgroup);

    if (a.situ) {
        device half * act = (device half *) (A + a.out_off);
        for (uint idx = lane; idx < cnt * 8u; idx += 32u) {
            const uint t = idx >> 3, r = idx & 7u;
            const float gt = sc[t * 16u + r];
            const float up = sc[t * 16u + 8u + r];
            const float su = a.lbeta > 0.0f ? a.lbeta * tanh(up / a.lbeta) : up;
            const float o = (A[a.aw_off + as0 + t] * a.beta) * tanh(gt / a.beta) / (1.0f + exp(-gt)) * su;
            act[(ulong) (as0 + t) * FF + cb * 8u + r] = half(o);
        }
    } else {
        device half * yd = (device half *) (A + a.out_off);
        for (uint idx = lane; idx < cnt * 4u; idx += 32u) {
            const uint t = idx >> 2, q = idx & 3u;
            const float4 v = *(threadgroup const float4 *) (sc + t * 16u + q * 4u);
            *(device half4 *) (yd + (ulong) (as0 + t) * a.ldo + cb * 16u + q * 4u) = half4(v);
        }
    }
}
template [[host_name("k_moe_tc16_bk64_1")]] kernel void k_moe_tc16_bk64_t<1>(device const uchar *, device float *, constant MoeGemmHArgs &, uint2, ushort, ushort);
template [[host_name("k_moe_tc16_bk64_2")]] kernel void k_moe_tc16_bk64_t<2>(device const uchar *, device float *, constant MoeGemmHArgs &, uint2, ushort, ushort);
template [[host_name("k_moe_tc16_bk64_4")]] kernel void k_moe_tc16_bk64_t<4>(device const uchar *, device float *, constant MoeGemmHArgs &, uint2, ushort, ushort);

// Ultra-low-SRAM (1 KiB/SG) BM=8, BK=64, 4-lane/row Tensor-Core Small-T MoE (NSG=4 -> 4 KiB/TG, 2x SG residency!).
// Grid: (tiles, FF/16 for situ=1 or E/32 for situ=0), TG = 128.
kernel void k_moe_tc8_bk64_4(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]],
                             constant MoeGemmHArgs & a [[buffer(5)]],
                             uint2 tgq [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int BM = 8, BK = 64;
    threadgroup half4 sa4[4][BM * (BK / 4)];
    if (tgq.x >= ((device const uint *) (A + a.ntiles_off))[0]) return;
    const uint cb = tgq.y * 4u + sg;
    if (a.situ ? (cb * 4u >= FF) : (cb * 8u >= a.nrows)) return;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tgq.x * 4u;
    const uint e = tl[0], as0 = tl[1], cnt = min(tl[2], 8u);
    if (cnt == 0u) return;
    const int nt = (int) cnt;
    const uint K = a.K;

    threadgroup half * sa = (threadgroup half *) sa4[sg];
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(BK, BM));
    auto tX = tensor((device half *) (A + a.xh_off) + (ulong) as0 * K, dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, BM, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    const uint rr = lane >> 2, q4 = lane & 3u;
    const uint wrow = a.situ ? ((rr < 4u) ? cb * 4u + rr : FF + cb * 4u + (rr - 4u)) : (cb * 8u + rr);
    device const uchar * wr = W + (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes + (ulong) wrow * a.row_bytes;
    threadgroup half4 * my_row = sa4[sg] + rr * 16u;
    WHead wh;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        wstage64_4lane(wr, a.wtype, k0, q4, k0 == 0u, wh, my_row);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tX.slice(k0, 0);
        mm.run(sx, tA, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * sc = (threadgroup float *) sa4[sg];
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(BM, nt));
    cT.store(tC);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (a.situ) {
        device half * act = (device half *) (A + a.out_off);
        for (uint idx = lane; idx < cnt * 4u; idx += 32u) {
            const uint t = idx >> 2, r = idx & 3u;
            const float gt = sc[t * 8u + r];
            const float up = sc[t * 8u + 4u + r];
            const float su = a.lbeta > 0.0f ? a.lbeta * tanh(up / a.lbeta) : up;
            const float o = (A[a.aw_off + as0 + t] * a.beta) * tanh(gt / a.beta) / (1.0f + exp(-gt)) * su;
            act[(ulong) (as0 + t) * FF + cb * 4u + r] = half(o);
        }
    } else {
        device half * yd = (device half *) (A + a.out_off);
        for (uint idx = lane; idx < cnt * 2u; idx += 32u) {
            const uint t = idx >> 1, q = idx & 1u;
            const float4 v = *(threadgroup const float4 *) (sc + t * 8u + q * 4u);
            *(device half4 *) (yd + (ulong) (as0 + t) * a.ldo + cb * 8u + q * 4u) = half4(v);
        }
    }
}

// ============================================================================================================
// 7. Coalesced Row-by-Row BK=128 Tensor-Core GEMM & MoE (BM=16, BK=128, 4 KiB/SG!) + Double-Buffered BK=64!
//    All 32 lanes cooperate on 1-2 rows at a time -> 100% coalesced 128-byte cache-line loads, uniform block
//    headers (L1 broadcast), ONLY 9 K-iters on moe_down (K=1152) and 18 on qkv/moe_gu (K=2304)!
// ============================================================================================================
inline void wstage128_coal(device const uchar * base0, uint row_bytes, uint wtype, uint k0,
                           uint nrows_clamp, uint r0, uint situ_ff, uint cb8,
                           bool first, thread WHead wh[4],
                           ushort lane, threadgroup half4 * sa4) {
    if (wtype == 12u) {
        // 8 lanes/row -> 4 rows simultaneously x 4 iters, 64 contiguous bytes/row coalesced + cached WHead!
        const uint r_sub = lane >> 3, l8 = lane & 7u;
        const uint pair = l8 >> 2, col2 = l8 & 3u;
        const uint sb = k0 / 256u, half_idx = (k0 / 128u) & 1u;
        const uint sh = pair * 16u;
        for (uint ri = 0u; ri < 4u; ri++) {
            const uint rr = ri * 4u + r_sub;
            const uint wrow = (situ_ff != 0u) ? ((rr < 8u) ? (cb8 + rr) : (situ_ff + cb8 + (rr - 8u)))
                                              : min(r0 + rr, nrows_clamp);
            device const block_q4_K * b = (device const block_q4_K *) (base0 + (ulong) wrow * row_bytes) + sb;
            if (half_idx == 0u || first) {
                wh[ri].d = float(b->d); wh[ri].m = float(b->dmin);
                const uint3 sc3 = *(device const packed_uint3 *) b->scales;
                wh[ri].s0 = sc3.x; wh[ri].s1 = sc3.y; wh[ri].s2 = sc3.z;
            }
            const uint s0 = wh[ri].s0, s1 = wh[ri].s1, s2 = wh[ri].s2;
            uint sc0, mn0, sc1, mn1;
            if (half_idx == 0u) {
                sc0 = (s0 >> sh) & 63u;        mn0 = (s1 >> sh) & 63u;
                sc1 = (s0 >> (sh + 8u)) & 63u; mn1 = (s1 >> (sh + 8u)) & 63u;
            } else {
                const uint hi0 = (s2 >> sh) & 0xFFu;
                const uint hi1 = (s2 >> (sh + 8u)) & 0xFFu;
                sc0 = (hi0 & 0xFu) | (((s0 >> (sh + 6u)) & 3u) << 4);
                mn0 = (hi0 >> 4)   | (((s1 >> (sh + 6u)) & 3u) << 4);
                sc1 = (hi1 & 0xFu) | (((s0 >> (sh + 14u)) & 3u) << 4);
                mn1 = (hi1 >> 4)   | (((s1 >> (sh + 14u)) & 3u) << 4);
            }
            const float df0 = wh[ri].d * float(sc0), mf0 = wh[ri].m * float(mn0);
            const float df1 = wh[ri].d * float(sc1), mf1 = wh[ri].m * float(mn1);
            const uint2 raw = uint2(*(device const packed_uint2 *) (b->qs + half_idx * 64u + pair * 32u + col2 * 8u));
            const uint2 lo = raw & 0x0F0F0F0Fu;
            const uint2 hi = (raw >> 4) & 0x0F0F0F0Fu;
            threadgroup half4 * d0 = sa4 + rr * 32u + pair * 16u + col2 * 2u;
            threadgroup half4 * d1 = d0 + 8u;
            d0[0] = half4(fma(float4(as_type<uchar4>(lo.x)), df0, -mf0));
            d0[1] = half4(fma(float4(as_type<uchar4>(lo.y)), df0, -mf0));
            d1[0] = half4(fma(float4(as_type<uchar4>(hi.x)), df1, -mf1));
            d1[1] = half4(fma(float4(as_type<uchar4>(hi.y)), df1, -mf1));
        }
    } else if (wtype == 8u) {
        // 32 lanes cooperate on 1 row (4 consecutive Q8_0 blocks = 136 contiguous bytes)!
        const uint bi = lane >> 3, sub = lane & 7u;
        const uint b0 = k0 / 32u + bi;
        for (uint rr = 0u; rr < 16u; rr++) {
            const uint wrow = (situ_ff != 0u) ? ((rr < 8u) ? (cb8 + rr) : (situ_ff + cb8 + (rr - 8u)))
                                              : min(r0 + rr, nrows_clamp);
            device const block_q8_0 * b = (device const block_q8_0 *) (base0 + (ulong) wrow * row_bytes) + b0;
            const half d = b->d;
            const char4 q4 = char4(((device const packed_char4 *) b->qs)[sub]);
            sa4[rr * 32u + bi * 8u + sub] = half4(q4) * d;
        }
    } else if (wtype == 6u) {
        // 32 lanes cooperate on 1 row (4 consecutive Q5_0 blocks = 88 contiguous bytes)!
        const uint bi = lane >> 3, sub = lane & 7u;
        const bool hi = sub >= 4u;
        const uint ii = sub & 3u;
        const uint b0 = k0 / 32u + bi;
        for (uint rr = 0u; rr < 16u; rr++) {
            const uint wrow = (situ_ff != 0u) ? ((rr < 8u) ? (cb8 + rr) : (situ_ff + cb8 + (rr - 8u)))
                                              : min(r0 + rr, nrows_clamp);
            device const block_q5_0 * b = (device const block_q5_0 *) (base0 + (ulong) wrow * row_bytes) + b0;
            const half d = b->d;
            device const ushort * qs16 = (device const ushort *) b->qs;
            const uint v = uint(qs16[2u * ii]) | (uint(qs16[2u * ii + 1u]) << 16);
            const uint n = (v >> (hi ? 4u : 0u)) & 0x0F0F0F0Fu;
            const uint hb = ((device const ushort *) b->qh)[hi ? 1u : 0u];
            const uint h = (((hb >> (4u * ii)) & 0xFu) * 0x00204081u) & 0x01010101u;
            sa4[rr * 32u + bi * 8u + sub] = half4(as_type<char4>(n | ((0x01010101u - h) * 0xF0u))) * d;
        }
    } else if (wtype == 14u) {
        // 32 lanes cooperate on 1 row (half Q6_K superblock = 104 contiguous bytes)!
        const uint sb = k0 / 256u, n = (k0 / 128u) & 1u;
        const uint g = lane >> 3, sub = lane & 7u, l0 = sub * 4u;
        const uint s4 = (g >> 1) * 4u, s2 = 2u * g;
        const uint sc_i = 8u * n + (sub >> 2) + 2u * g;
        const uint ql_o = 64u * n + (g & 1u) * 32u + l0;
        const uint qh_o = 32u * n + l0;
        for (uint rr = 0u; rr < 16u; rr++) {
            const uint wrow = (situ_ff != 0u) ? ((rr < 8u) ? (cb8 + rr) : (situ_ff + cb8 + (rr - 8u)))
                                              : min(r0 + rr, nrows_clamp);
            device const block_q6_K * b = (device const block_q6_K *) (base0 + (ulong) wrow * row_bytes) + sb;
            const float df = float(b->d) * float(b->scales[sc_i]);
            const uint4 l4 = uint4(uchar4(*(device const packed_uchar4 *) (b->ql + ql_o)));
            const uint4 h4 = uint4(uchar4(*(device const packed_uchar4 *) (b->qh + qh_o)));
            const int4 q = int4(((l4 >> s4) & 0xFu) | (((h4 >> s2) & 3u) << 4)) - 32;
            sa4[rr * 32u + g * 8u + sub] = half4(float4(q) * df);
        }
    } else {
        for (uint rr = 0u; rr < 16u; rr++) {
            const uint wrow = (situ_ff != 0u) ? ((rr < 8u) ? (cb8 + rr) : (situ_ff + cb8 + (rr - 8u)))
                                              : min(r0 + rr, nrows_clamp);
            device const ushort * wp = (device const ushort *) (base0 + (ulong) wrow * row_bytes) + k0 + lane * 4u;
            const ushort4 u = *(device const ushort4 *) wp;
            sa4[rr * 32u + lane] = half4(as_type<float4>(uint4(u) << 16));
        }
    }
}

// Coalesced BK=128 Tensor-Core Small-T Segmented GEMM (Split-K via args.pad0!).
// Grid: (nsplit, total_tiles, 1) where tile_start counts nrows.div_ceil(16 * NSG), TG = 32 * NSG.
template <int NSG>
kernel void k_gemm_tc16_c128_t(device const uchar * W [[buffer(0)]], device const uchar * PB [[buffer(1)]],
                               device float * A [[buffer(2)]], constant GemmHArgs & args [[buffer(5)]],
                               uint2 tgq [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int BM = 16, BK = 128;
    threadgroup half4 sa4[NSG][BM * (BK / 4)];
    uint si = 0u;
    while (si + 1u < args.nseg && tgq.y >= args.seg[si + 1u].tile_start) si++;
    constant HSeg & S = args.seg[si];
    const uint r0 = ((tgq.y - S.tile_start) * (uint) NSG + sg) * (uint) BM;
    if (r0 >= S.nrows) return;
    const uint K = S.K, T = args.T;
    const int nt = min(8, (int) T);
    const uint nsplit = max(args.pad0, 1u);
    const uint sp = tgq.x;
    const uint k_per = ((K / nsplit) / (uint) BK) * (uint) BK;
    const uint k_beg = sp * k_per;
    const uint k_end = (sp + 1u == nsplit) ? K : (k_beg + k_per);

    threadgroup half * sa = (threadgroup half *) sa4[sg];
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(BK, BM));
    auto tX = tensor((device half *) (A + S.xh_off), dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(8, BM, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    device const uchar * base0 = (S.wsrc ? PB : W) + (ulong(S.w_hi) << 32 | S.w_lo);
    WHead wh[4];
    for (uint k0 = k_beg; k0 < k_end; k0 += BK) {
        wstage128_coal(base0, S.row_bytes, S.wtype, k0, S.nrows - 1u, r0, 0u, 0u, k0 == k_beg, wh, lane, sa4[sg]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tX.slice(k0, 0);
        mm.run(sx, tA, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong out_base = (ulong) S.out_off + (ulong) sp * (ulong) T * (ulong) S.ldo;
    if (S.hout) {
        device half * yo = (device half *) (A + out_base);
        for (short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto ix = cT.get_multidimensional_index(i);
                const uint r = r0 + ix[0], t = ix[1];
                if (r < S.nrows && t < T) yo[(ulong) t * S.ldo + r] = half(cT[i]);
            }
        }
        return;
    }
    auto tC = tensor(A + out_base + r0, dextents<int32_t, 2>(min(BM, (int) (S.nrows - r0)), nt), array<int, 2>({1, (int) S.ldo}));
    cT.store(tC);
}

template [[host_name("k_gemm_tc16_c128_1")]] kernel void k_gemm_tc16_c128_t<1>(device const uchar *, device const uchar *, device float *, constant GemmHArgs &, uint2, ushort, ushort);
template [[host_name("k_gemm_tc16_c128_2")]] kernel void k_gemm_tc16_c128_t<2>(device const uchar *, device const uchar *, device float *, constant GemmHArgs &, uint2, ushort, ushort);

// Coalesced BK=128 Tensor-Core Small-T MoE (1 <= cnt <= 8, 100% bit-exact invariant across ALL cnt!).
// Grid: (tiles, (FF/8)/NSG for situ=1 or (E/16)/NSG for situ=0), TG = 32 * NSG.
template <int NSG>
kernel void k_moe_tc16_c128_t(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]],
                              constant MoeGemmHArgs & a [[buffer(5)]],
                              uint2 tgq [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int BM = 16, BK = 128;
    threadgroup half4 sa4[NSG][BM * (BK / 4)];
    if (tgq.x >= ((device const uint *) (A + a.ntiles_off))[0]) return;
    const uint cb = tgq.y * (uint) NSG + sg;
    if (a.situ ? (cb * 8u >= FF) : (cb * 16u >= a.nrows)) return;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tgq.x * 4u;
    const uint e = tl[0], as0 = tl[1], cnt = min(tl[2], 8u);
    if (cnt == 0u) return;
    const int nt = (int) cnt;
    const uint K = a.K;

    threadgroup half * sa = (threadgroup half *) sa4[sg];
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(BK, BM));
    auto tX = tensor((device half *) (A + a.xh_off) + (ulong) as0 * K, dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(8, BM, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    device const uchar * base0 = W + (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    const uint situ_ff = a.situ ? (uint) FF : 0u;
    const uint r0 = cb * 16u, cb8 = cb * 8u;
    WHead wh[4];
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        wstage128_coal(base0, a.row_bytes, a.wtype, k0, a.nrows - 1u, r0, situ_ff, cb8, k0 == 0u, wh, lane, sa4[sg]);
        if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tX.slice(k0, 0);
        mm.run(sx, tA, cT);
        if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * sc = (threadgroup float *) sa4[sg];
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(BM, nt));
    cT.store(tC);
    if (NSG == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    else simdgroup_barrier(mem_flags::mem_threadgroup);

    if (a.situ) {
        device half * act = (device half *) (A + a.out_off);
        for (uint idx = lane; idx < cnt * 8u; idx += 32u) {
            const uint t = idx >> 3, r = idx & 7u;
            const float gt = sc[t * 16u + r];
            const float up = sc[t * 16u + 8u + r];
            const float su = a.lbeta > 0.0f ? a.lbeta * tanh(up / a.lbeta) : up;
            const float o = (A[a.aw_off + as0 + t] * a.beta) * tanh(gt / a.beta) / (1.0f + exp(-gt)) * su;
            act[(ulong) (as0 + t) * FF + cb * 8u + r] = half(o);
        }
    } else {
        device half * yd = (device half *) (A + a.out_off);
        for (uint idx = lane; idx < cnt * 4u; idx += 32u) {
            const uint t = idx >> 2, q = idx & 3u;
            const float4 v = *(threadgroup const float4 *) (sc + t * 16u + q * 4u);
            *(device half4 *) (yd + (ulong) (as0 + t) * a.ldo + cb * 16u + q * 4u) = half4(v);
        }
    }
}
template [[host_name("k_moe_tc16_c128_1")]] kernel void k_moe_tc16_c128_t<1>(device const uchar *, device float *, constant MoeGemmHArgs &, uint2, ushort, ushort);
template [[host_name("k_moe_tc16_c128_2")]] kernel void k_moe_tc16_c128_t<2>(device const uchar *, device float *, constant MoeGemmHArgs &, uint2, ushort, ushort);

// Double-buffered BK=64 Tensor-Core Small-T GEMM & MoE (4 KiB/SG, overlapped next-tile staging, 1 barrier/iter!)
kernel void k_gemm_tc16_bk64_db(device const uchar * W [[buffer(0)]], device const uchar * PB [[buffer(1)]],
                                device float * A [[buffer(2)]], constant GemmHArgs & args [[buffer(5)]],
                                uint2 tgq [[threadgroup_position_in_grid]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int BM = 16, BK = 64;
    threadgroup half4 sa4[2][BM * (BK / 4)];
    uint si = 0u;
    while (si + 1u < args.nseg && tgq.y >= args.seg[si + 1u].tile_start) si++;
    constant HSeg & S = args.seg[si];
    const uint r0 = (tgq.y - S.tile_start) * (uint) BM;
    if (r0 >= S.nrows) return;
    const uint K = S.K, T = args.T;
    const int nt = min(8, (int) T);
    const uint nsplit = max(args.pad0, 1u);
    const uint sp = tgq.x;
    const uint k_per = ((K / nsplit) / (uint) BK) * (uint) BK;
    const uint k_beg = sp * k_per;
    const uint k_end = (sp + 1u == nsplit) ? K : (k_beg + k_per);

    auto tA0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>((threadgroup half *) sa4[0], dextents<int32_t, 2>(BK, BM));
    auto tA1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>((threadgroup half *) sa4[1], dextents<int32_t, 2>(BK, BM));
    auto tX = tensor((device half *) (A + S.xh_off), dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(8, BM, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA0), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    const uint rr = lane >> 1, hp = lane & 1u;
    device const uchar * wr = (S.wsrc ? PB : W) + (ulong(S.w_hi) << 32 | S.w_lo) + (ulong) min(r0 + rr, S.nrows - 1u) * S.row_bytes;
    WHead wh;
    wstage64(wr, S.wtype, k_beg, hp, true, wh, sa4[0] + rr * 16u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint buf = 0u;
    for (uint k0 = k_beg; k0 < k_end; k0 += BK) {
        const bool more = (k0 + BK) < k_end;
        if (more) wstage64(wr, S.wtype, k0 + BK, hp, false, wh, sa4[buf ^ 1u] + rr * 16u);
        auto sx = tX.slice(k0, 0);
        if (buf == 0u) mm.run(sx, tA0, cT); else mm.run(sx, tA1, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1u;
    }

    const ulong out_base = (ulong) S.out_off + (ulong) sp * (ulong) T * (ulong) S.ldo;
    if (S.hout) {
        device half * yo = (device half *) (A + out_base);
        for (short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto ix = cT.get_multidimensional_index(i);
                const uint r = r0 + ix[0], t = ix[1];
                if (r < S.nrows && t < T) yo[(ulong) t * S.ldo + r] = half(cT[i]);
            }
        }
        return;
    }
    auto tC = tensor(A + out_base + r0, dextents<int32_t, 2>(min(BM, (int) (S.nrows - r0)), nt), array<int, 2>({1, (int) S.ldo}));
    cT.store(tC);
}


kernel void k_moe_tc16_bk64_db(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]],
                               constant MoeGemmHArgs & a [[buffer(5)]],
                               uint2 tgq [[threadgroup_position_in_grid]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int BM = 16, BK = 64;
    threadgroup half4 sa4[2][BM * (BK / 4)];
    if (tgq.x >= ((device const uint *) (A + a.ntiles_off))[0]) return;
    const uint cb = tgq.y;
    if (a.situ ? (cb * 8u >= FF) : (cb * 16u >= a.nrows)) return;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tgq.x * 4u;
    const uint e = tl[0], as0 = tl[1], cnt = min(tl[2], 8u);
    if (cnt == 0u) return;
    const int nt = (int) cnt;
    const uint K = a.K;

    auto tA0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>((threadgroup half *) sa4[0], dextents<int32_t, 2>(BK, BM));
    auto tA1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>((threadgroup half *) sa4[1], dextents<int32_t, 2>(BK, BM));
    auto tX = tensor((device half *) (A + a.xh_off) + (ulong) as0 * K, dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(8, BM, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA0), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    const uint rr = lane >> 1, hp = lane & 1u;
    const uint wrow = a.situ ? ((rr < 8u) ? cb * 8u + rr : FF + cb * 8u + (rr - 8u)) : (cb * 16u + rr);
    device const uchar * wr = W + (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes + (ulong) wrow * a.row_bytes;
    WHead wh;
    wstage64(wr, a.wtype, 0u, hp, true, wh, sa4[0] + rr * 16u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        const bool more = (k0 + BK) < K;
        if (more) wstage64(wr, a.wtype, k0 + BK, hp, false, wh, sa4[buf ^ 1u] + rr * 16u);
        auto sx = tX.slice(k0, 0);
        if (buf == 0u) mm.run(sx, tA0, cT); else mm.run(sx, tA1, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1u;
    }

    threadgroup float * sc = (threadgroup float *) sa4[0];
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(BM, nt));
    cT.store(tC);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (a.situ) {
        device half * act = (device half *) (A + a.out_off);
        for (uint idx = lane; idx < cnt * 8u; idx += 32u) {
            const uint t = idx >> 3, r = idx & 7u;
            const float gt = sc[t * 16u + r];
            const float up = sc[t * 16u + 8u + r];
            const float su = a.lbeta > 0.0f ? a.lbeta * tanh(up / a.lbeta) : up;
            const float o = (A[a.aw_off + as0 + t] * a.beta) * tanh(gt / a.beta) / (1.0f + exp(-gt)) * su;
            act[(ulong) (as0 + t) * FF + cb * 8u + r] = half(o);
        }
    } else {
        device half * yd = (device half *) (A + a.out_off);
        for (uint idx = lane; idx < cnt * 4u; idx += 32u) {
            const uint t = idx >> 2, q = idx & 3u;
            const float4 v = *(threadgroup const float4 *) (sc + t * 16u + q * 4u);
            *(device half4 *) (yd + (ulong) (as0 + t) * a.ldo + cb * 16u + q * 4u) = half4(v);
        }
    }
}

// Bit-exact zero-spill bitwise Q4_K MoE gate_up + SiTU * aw for class 2 (cnt in 3..8)!
// Loads each Q4_K superblock ONCE per row (gate, then up) and reuses across all cnt tokens from L1!
// Uses the EXACT same FP32 bitwise Q4_K dot product as k_moe_dir_gu1 & k_moe_dir_gu2 -> 100% bit-exact batch invariance!
// Grid: (tiles, FF / 4), TG = 128 (4 SGs, 1 gate + 1 up row per SG).
#define V3_GU_ROW_LOAD(row_ptr) \
    device const block_q4_K * b = (device const block_q4_K *) (row_ptr) + ib; \
    device const ushort * sc = (device const ushort *) b->scales + iq; \
    device const ushort * q1 = (device const ushort *) b->qs + 16 * iq + 4 * ir; \
    device const ushort * q2 = q1 + 32; \
    ushort sc16[4]; thread const uchar * sc8 = (thread const uchar *) sc16; \
    sc16[0] = sc[0] & 0x3f3f; sc16[1] = sc[2] & 0x3f3f; \
    sc16[2] = ((sc[4] >> 0) & 0x0f0f) | ((sc[0] & 0xc0c0) >> 2); \
    sc16[3] = ((sc[4] >> 4) & 0x0f0f) | ((sc[2] & 0xc0c0) >> 2); \
    const float bd = float(b->d), bdm = float(b->dmin); \
    const ushort u10 = q1[0], u11 = q1[1], u12 = q1[2], u13 = q1[3]; \
    const ushort u20 = q2[0], u21 = q2[1], u22 = q2[2], u23 = q2[3]

#define V3_GU_ROW_ACC(t_idx, sf) do { \
    device const half4 * xp = (device const half4 *) (X + (ulong) (as0 + (t_idx)) * a.K + xoff); \
    const float4 y0 = float4(xp[0]), y1 = float4(xp[1]); \
    const float4 y2 = float4(xp[8]), y3 = float4(xp[9]); \
    const float4 y4 = float4(xp[32]), y5 = float4(xp[33]); \
    const float4 y6 = float4(xp[40]), y7 = float4(xp[41]); \
    const float sy0 = y0.x + y0.y + y0.z + y0.w + y1.x + y1.y + y1.z + y1.w; \
    const float sy1 = y2.x + y2.y + y2.z + y2.w + y3.x + y3.y + y3.z + y3.w; \
    const float sy2 = y4.x + y4.y + y4.z + y4.w + y5.x + y5.y + y5.z + y5.w; \
    const float sy3 = y6.x + y6.y + y6.z + y6.w + y7.x + y7.y + y7.z + y7.w; \
    const float a0 = y0.x * (u10 & 0x000Fu) + y0.z * (u11 & 0x000Fu) + y1.x * (u12 & 0x000Fu) + y1.z * (u13 & 0x000Fu); \
    const float a1 = y0.y * (u10 & 0x0F00u) + y0.w * (u11 & 0x0F00u) + y1.y * (u12 & 0x0F00u) + y1.w * (u13 & 0x0F00u); \
    const float a2 = y2.x * (u10 & 0x00F0u) + y2.z * (u11 & 0x00F0u) + y3.x * (u12 & 0x00F0u) + y3.z * (u13 & 0x00F0u); \
    const float a3 = y2.y * (u10 & 0xF000u) + y2.w * (u11 & 0xF000u) + y3.y * (u12 & 0xF000u) + y3.w * (u13 & 0xF000u); \
    const float b0 = y4.x * (u20 & 0x000Fu) + y4.z * (u21 & 0x000Fu) + y5.x * (u22 & 0x000Fu) + y5.z * (u23 & 0x000Fu); \
    const float b1 = y4.y * (u20 & 0x0F00u) + y4.w * (u21 & 0x0F00u) + y5.y * (u22 & 0x0F00u) + y5.w * (u23 & 0x0F00u); \
    const float b2 = y6.x * (u20 & 0x00F0u) + y6.z * (u21 & 0x00F0u) + y7.x * (u22 & 0x00F0u) + y7.z * (u23 & 0x00F0u); \
    const float b3 = y6.y * (u20 & 0xF000u) + y6.w * (u21 & 0xF000u) + y7.y * (u22 & 0xF000u) + y7.w * (u23 & 0xF000u); \
    (sf) += bd * ((a0 + (1.f / 256.f) * a1) * sc8[0] + (a2 + (1.f / 256.f) * a3) * sc8[1] * (1.f / 16.f) + \
                  (b0 + (1.f / 256.f) * b1) * sc8[4] + (b2 + (1.f / 256.f) * b3) * sc8[5] * (1.f / 16.f)) - \
            bdm * (sy0 * sc8[2] + sy1 * sc8[3] + sy2 * sc8[6] + sy3 * sc8[7]); \
} while (0)

#define V3_GU_STORE(t_idx, gf, uf) do { \
    const float gt = simd_sum(gf); \
    const float up = simd_sum(uf); \
    if (lane == 0 && (t_idx) < cnt) { \
        const float su = a.lbeta > 0.0f ? a.lbeta * tanh(up / a.lbeta) : up; \
        const float o = (A[a.aw_off + as0 + (t_idx)] * a.beta) * tanh(gt / a.beta) / (1.0f + exp(-gt)) * su; \
        act[(ulong) (as0 + (t_idx)) * FF + row] = half(o); \
    } \
} while (0)

kernel void k_moe_dir_gu_v3(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]],
                            constant MoeGemmHArgs & a [[buffer(5)]],
                            uint2 tgq [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    if (tgq.x >= ((device const uint *) (A + a.ntiles_off))[0]) return;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tgq.x * 4u;
    const uint e = tl[0], as0 = tl[1], cnt = min(tl[2], 8u);
    const uint row = tgq.y * 4u + sg;
    if (row >= FF || cnt == 0u) return;

    const ulong ebase = (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    device const uchar * wg = W + ebase + (ulong) row * a.row_bytes;
    device const uchar * wu = W + ebase + (ulong) (FF + row) * a.row_bytes;
    device const half * X = (device const half *) (A + a.xh_off);
    device half * act = (device half *) (A + a.out_off);

    const short ix = lane / 8, it = lane % 8, iq = it / 4, ir = it % 4;
    const int nb = (int) (a.K / 256u);

    if (cnt <= 4u) {
        const uint t3 = min(3u, cnt - 1u);
        float g0 = 0, g1 = 0, g2 = 0, g3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        for (int ib = ix; ib < nb; ib += 4) {
            const uint xoff = (uint) (ib * 256 + 64 * iq + 8 * ir);
            { V3_GU_ROW_LOAD(wg); V3_GU_ROW_ACC(0u, g0); V3_GU_ROW_ACC(1u, g1); V3_GU_ROW_ACC(2u, g2); V3_GU_ROW_ACC(t3, g3); }
            { V3_GU_ROW_LOAD(wu); V3_GU_ROW_ACC(0u, u0); V3_GU_ROW_ACC(1u, u1); V3_GU_ROW_ACC(2u, u2); V3_GU_ROW_ACC(t3, u3); }
        }
        V3_GU_STORE(0u, g0, u0); V3_GU_STORE(1u, g1, u1); V3_GU_STORE(2u, g2, u2); V3_GU_STORE(3u, g3, u3);
    } else {
        const uint t5 = min(5u, cnt - 1u), t6 = min(6u, cnt - 1u), t7 = min(7u, cnt - 1u);
        float g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0;
        float u0 = 0, u1 = 0, u2 = 0, u3 = 0, u4 = 0, u5 = 0, u6 = 0, u7 = 0;
        for (int ib = ix; ib < nb; ib += 4) {
            const uint xoff = (uint) (ib * 256 + 64 * iq + 8 * ir);
            {
                V3_GU_ROW_LOAD(wg);
                V3_GU_ROW_ACC(0u, g0); V3_GU_ROW_ACC(1u, g1); V3_GU_ROW_ACC(2u, g2); V3_GU_ROW_ACC(3u, g3);
                V3_GU_ROW_ACC(4u, g4); V3_GU_ROW_ACC(t5, g5); V3_GU_ROW_ACC(t6, g6); V3_GU_ROW_ACC(t7, g7);
            }
            {
                V3_GU_ROW_LOAD(wu);
                V3_GU_ROW_ACC(0u, u0); V3_GU_ROW_ACC(1u, u1); V3_GU_ROW_ACC(2u, u2); V3_GU_ROW_ACC(3u, u3);
                V3_GU_ROW_ACC(4u, u4); V3_GU_ROW_ACC(t5, u5); V3_GU_ROW_ACC(t6, u6); V3_GU_ROW_ACC(t7, u7);
            }
        }
        V3_GU_STORE(0u, g0, u0); V3_GU_STORE(1u, g1, u1); V3_GU_STORE(2u, g2, u2); V3_GU_STORE(3u, g3, u3);
        V3_GU_STORE(4u, g4, u4); V3_GU_STORE(5u, g5, u5); V3_GU_STORE(6u, g6, u6); V3_GU_STORE(7u, g7, u7);
    }
}
#undef V3_GU_ROW_LOAD
#undef V3_GU_ROW_ACC
#undef V3_GU_STORE

// Low-reg-pressure zero-spill Q8_0/Q5_0 MoE down for class 2 (cnt in 3..8) using char4 qv0..qv7 (8 regs vs 32)!
// Grid: (tiles, E / 4), TG = 128 (4 SGs x 1 row).
#define V3_DN_LOAD_BLK(ib) \
    char4 qv0, qv1, qv2, qv3, qv4, qv5, qv6, qv7; \
    float d; \
    if (a.wtype == 8u) { \
        device const block_q8_0 * bq = (device const block_q8_0 *) rowp + (ib); \
        d = float(bq->d); \
        device const packed_char4 * q = (device const packed_char4 *) bq->qs; \
        qv0 = char4(q[0]); qv1 = char4(q[1]); qv2 = char4(q[2]); qv3 = char4(q[3]); \
        qv4 = char4(q[4]); qv5 = char4(q[5]); qv6 = char4(q[6]); qv7 = char4(q[7]); \
    } else { \
        device const block_q5_0 * bq = (device const block_q5_0 *) rowp + (ib); \
        d = float(bq->d); \
        const ushort4 qa = ushort4(((device const packed_ushort4 *) bq->qs)[0]); \
        const ushort4 qb = ushort4(((device const packed_ushort4 *) bq->qs)[1]); \
        const uint4 vv = uint4(uint(qa.x) | (uint(qa.y) << 16), uint(qa.z) | (uint(qa.w) << 16), \
                               uint(qb.x) | (uint(qb.y) << 16), uint(qb.z) | (uint(qb.w) << 16)); \
        const uint hb_lo = ((device const ushort *) bq->qh)[0]; \
        const uint hb_hi = ((device const ushort *) bq->qh)[1]; \
        uint h0, h1; \
        h0 = (((hb_lo >>  0) & 0xFu) * 0x00204081u) & 0x01010101u; qv0 = as_type<char4>((vv.x & 0x0F0F0F0Fu) | ((0x01010101u - h0) * 0xF0u)); \
        h1 = (((hb_hi >>  0) & 0xFu) * 0x00204081u) & 0x01010101u; qv4 = as_type<char4>(((vv.x >> 4) & 0x0F0F0F0Fu) | ((0x01010101u - h1) * 0xF0u)); \
        h0 = (((hb_lo >>  4) & 0xFu) * 0x00204081u) & 0x01010101u; qv1 = as_type<char4>((vv.y & 0x0F0F0F0Fu) | ((0x01010101u - h0) * 0xF0u)); \
        h1 = (((hb_hi >>  4) & 0xFu) * 0x00204081u) & 0x01010101u; qv5 = as_type<char4>(((vv.y >> 4) & 0x0F0F0F0Fu) | ((0x01010101u - h1) * 0xF0u)); \
        h0 = (((hb_lo >>  8) & 0xFu) * 0x00204081u) & 0x01010101u; qv2 = as_type<char4>((vv.z & 0x0F0F0F0Fu) | ((0x01010101u - h0) * 0xF0u)); \
        h1 = (((hb_hi >>  8) & 0xFu) * 0x00204081u) & 0x01010101u; qv6 = as_type<char4>(((vv.z >> 4) & 0x0F0F0F0Fu) | ((0x01010101u - h1) * 0xF0u)); \
        h0 = (((hb_lo >> 12) & 0xFu) * 0x00204081u) & 0x01010101u; qv3 = as_type<char4>((vv.w & 0x0F0F0F0Fu) | ((0x01010101u - h0) * 0xF0u)); \
        h1 = (((hb_hi >> 12) & 0xFu) * 0x00204081u) & 0x01010101u; qv7 = as_type<char4>(((vv.w >> 4) & 0x0F0F0F0Fu) | ((0x01010101u - h1) * 0xF0u)); \
    }

#define V3_DN_ACC(t_idx, sf) do { \
    device const half4 * xp = (device const half4 *) (X + (ulong) (as0 + (t_idx)) * a.K + (ulong) ib * 32ul); \
    float s = dot(float4(xp[0]), float4(qv0)) + dot(float4(xp[1]), float4(qv1)) \
            + dot(float4(xp[2]), float4(qv2)) + dot(float4(xp[3]), float4(qv3)) \
            + dot(float4(xp[4]), float4(qv4)) + dot(float4(xp[5]), float4(qv5)) \
            + dot(float4(xp[6]), float4(qv6)) + dot(float4(xp[7]), float4(qv7)); \
    (sf) += s * d; \
} while (0)

#define V3_DN_STORE(t_idx, sf) do { \
    const float y = simd_sum(sf); \
    if (lane == 0 && (t_idx) < cnt) yd[(ulong) (as0 + (t_idx)) * a.ldo + row] = half(y); \
} while (0)

kernel void k_moe_dir_dn_v3(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]],
                            constant MoeGemmHArgs & a [[buffer(5)]],
                            uint2 tgq [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    if (tgq.x >= ((device const uint *) (A + a.ntiles_off))[0]) return;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tgq.x * 4u;
    const uint e = tl[0], as0 = tl[1], cnt = min(tl[2], 8u);
    const uint row = tgq.y * 4u + sg;
    if (row >= a.nrows || cnt == 0u) return;

    const ulong ebase = (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    device const uchar * rowp = W + ebase + (ulong) row * a.row_bytes;
    device const half * X = (device const half *) (A + a.xh_off);
    device half * yd = (device half *) (A + a.out_off);
    const int nb = (int) (a.K / 32u);

    if (cnt <= 4u) {
        const uint t3 = min(3u, cnt - 1u);
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int ib = lane; ib < nb; ib += 32) {
            V3_DN_LOAD_BLK(ib);
            V3_DN_ACC(0u, s0); V3_DN_ACC(1u, s1); V3_DN_ACC(2u, s2); V3_DN_ACC(t3, s3);
        }
        V3_DN_STORE(0u, s0); V3_DN_STORE(1u, s1); V3_DN_STORE(2u, s2); V3_DN_STORE(3u, s3);
    } else {
        const uint t5 = min(5u, cnt - 1u), t6 = min(6u, cnt - 1u), t7 = min(7u, cnt - 1u);
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
        for (int ib = lane; ib < nb; ib += 32) {
            V3_DN_LOAD_BLK(ib);
            V3_DN_ACC(0u, s0); V3_DN_ACC(1u, s1); V3_DN_ACC(2u, s2); V3_DN_ACC(3u, s3);
            V3_DN_ACC(4u, s4); V3_DN_ACC(t5, s5); V3_DN_ACC(t6, s6); V3_DN_ACC(t7, s7);
        }
        V3_DN_STORE(0u, s0); V3_DN_STORE(1u, s1); V3_DN_STORE(2u, s2); V3_DN_STORE(3u, s3);
        V3_DN_STORE(4u, s4); V3_DN_STORE(5u, s5); V3_DN_STORE(6u, s6); V3_DN_STORE(7u, s7);
    }
}
#undef V3_DN_LOAD_BLK
#undef V3_DN_ACC
#undef V3_DN_STORE

// High-parallelism Small-T (1 <= T <= 8) Depth Mix (6 SGs = 192 threads/token -> 3 float4s/thread, 6x faster than 32-thread k_mix_b!).
// Grid: (T, 1, 1), TG = 192 (6 SGs).
kernel void k_mix_verify(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                         constant MixJob & J [[buffer(5)]],
                         uint tok [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    if (tok >= J.pad_t) return;
    threadgroup float shS[6][6];   // 6 norms across 6 SGs (zero 6x6 Gram!)
    threadgroup float shD[6][24];  // 6x4 query dot products across 6 SGs
    threadgroup float shQ[6][4];   // 4 output norms across 6 SGs

    const uint toff = tok * J.tstride;
    const uint nS = J.nS, nQ = J.nQ;
    const bool ident = (J.q_off < 0);
    device const float4 * Q = (device const float4 *) (PB + max(J.q_off, 0));

    // Exact 3 float4s per thread (192 * 3 * 4 = 2304 = E, zero remainder!)
    float4 sv0[6], sv1[6], sv2[6];
    for (uint i = 0u; i < nS; i++) {
        device const float4 * S = (device const float4 *) (A + J.s_off[i] + toff);
        sv0[i] = S[tid];
        sv1[i] = S[tid + 192u];
        sv2[i] = S[tid + 384u];
    }

    float4 o0[4], o1[4], o2[4];
    if (ident) {
        o0[0] = sv0[0]; o1[0] = sv1[0]; o2[0] = sv2[0];
    } else {
        float4 q0[4], q1[4], q2[4];
        for (uint q = 0u; q < nQ; q++) {
            device const float4 * Qq = Q + q * (E / 4u);
            q0[q] = Qq[tid]; q1[q] = Qq[tid + 192u]; q2[q] = Qq[tid + 384u];
        }
        for (uint i = 0u; i < nS; i++) {
            const float ss = simd_sum(dot(sv0[i], sv0[i]) + dot(sv1[i], sv1[i]) + dot(sv2[i], sv2[i]));
            if (lane == 0) shS[sg][i] = ss;
            for (uint q = 0u; q < nQ; q++) {
                const float d = simd_sum(dot(sv0[i], q0[q]) + dot(sv1[i], q1[q]) + dot(sv2[i], q2[q]));
                if (lane == 0) shD[sg][i * 4u + q] = d;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rr[6];
        for (uint i = 0u; i < nS; i++) {
            const float ss = shS[0][i] + shS[1][i] + shS[2][i] + shS[3][i] + shS[4][i] + shS[5][i];
            rr[i] = rsqrt(ss / float(E) + 1e-6f);
        }
        for (uint q = 0u; q < nQ; q++) {
            float sc[6], mx = -INFINITY;
            for (uint i = 0u; i < nS; i++) {
                const uint di = i * 4u + q;
                const float dq = shD[0][di] + shD[1][di] + shD[2][di] + shD[3][di] + shD[4][di] + shD[5][di];
                sc[i] = rr[i] * dq * (1.0f / 48.0f);
                mx = max(mx, sc[i]);
            }
            float den = 0.0f;
            for (uint i = 0u; i < nS; i++) { sc[i] = exp(sc[i] - mx); den += sc[i]; }
            float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f);
            const float inv_den = 1.0f / den;
            for (uint i = 0u; i < nS; i++) {
                const float w = sc[i] * inv_den * rr[i];
                a0 = fma(w, sv0[i], a0);
                a1 = fma(w, sv1[i], a1);
                a2 = fma(w, sv2[i], a2);
            }
            o0[q] = a0; o1[q] = a1; o2[q] = a2;
        }
    }

    const uint nOut = ident ? 1u : nQ;
    for (uint q = 0u; q < nOut; q++) {
        const float nn = simd_sum(dot(o0[q], o0[q]) + dot(o1[q], o1[q]) + dot(o2[q], o2[q]));
        if (lane == 0) shQ[sg][q] = nn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ks[3] = { (uint) tid, (uint) tid + 192u, (uint) tid + 384u };
    for (uint q = 0u; q < nOut; q++) {
        const float nn = shQ[0][q] + shQ[1][q] + shQ[2][q] + shQ[3][q] + shQ[4][q] + shQ[5][q];
        const float rn = rsqrt(nn / float(E) + 1e-6f);
        const float rw = rsqrt(nn / float(E) + J.eps);
        const float4 ovs[3] = { o0[q], o1[q], o2[q] };
        for (int p = 0; p < 3; p++) {
            const uint k = ks[p];
            float4 ov = ovs[p];
            for (int c2 = 0; c2 < 3; c2++) {
                if (J.ncopy[q][c2] >= 0) ((device float4 *) (A + J.ncopy[q][c2] + toff))[k] = ov * rn;
                if (J.hcopy[q][c2] >= 0) ((device half4 *) ((device half *) (A + J.hcopy[q][c2]) + (ulong) tok * J.hstride))[k] = half4(ov * rn);
            }
            if (J.norm_off[q] >= 0) ov *= rw * ((device const float4 *) (PB + J.norm_off[q]))[k];
            if (J.hout[q] >= 0) ((device half4 *) ((device half *) (A + J.hout[q]) + (ulong) tok * E))[k] = half4(ov);
            if (!((J.nof32 >> q) & 1u)) ((device float4 *) (A + J.out_off[q] + toff))[k] = ov;
        }
    }
}

// Fused top-k routing + deterministic 3-class MoE tile build for T <= 8!
//   cls 0 (cnt == 1): k_moe_dir_gu1 (gu_y = FF/4)  & k_moe_dir_dn1 (dn_y = E/8)
//   cls 1 (cnt == 2): k_moe_dir_gu2 (gu_y = FF/4)  & k_moe_dir_dn2 (dn_y = E/8)
//   cls 2 (cnt >= 3): k_moe_sg4     (gu_y = FF/32) & k_moe_sg4     (dn_y = E/64)
// Grid: (1, 1, 1), TG = 256.
struct TopkRouteV3Args {
    uint logits_off, bias_off, sel_off, T;
    uint perm_off, inv_off, aw_off, ind_off;
    uint tiles_off[3]; float wscale;
    uint gu_y[3], dn_y[3], mode, pad0;
};

kernel void k_topk_route_v3(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                            constant TopkRouteV3Args & a [[buffer(5)]],
                            ushort tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint cnt[NEXP];
    threadgroup uint off[NEXP], toff[3][NEXP];
    threadgroup uchar sel_e[64];
    threadgroup float sel_w[64];

    if (tid < NEXP) atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint T = min(a.T, (uint) VER_MAX_T);
    if (sg < T) {
        device const float * lg = A + a.logits_off + (ulong) sg * NEXP;
        device const float * bias = (device const float *) (PB + a.bias_off);
        float pr[4], sel[4];
        for (int i = 0; i < 4; i++) {
            const int e = lane * 4 + i;
            pr[i] = sigm(lg[e]);
            sel[i] = pr[i] + bias[e];
        }
        float wsum = 0.0f, myw = 0.0f;
        int myid = 0;
        for (int k = 0; k < TOPK; k++) {
            float bv = sel[0]; int bi = 0;
            for (int i = 1; i < 4; i++) if (sel[i] > bv) { bv = sel[i]; bi = i; }
            const float mv = simd_max(bv);
            const int win = simd_min((bv == mv) ? (int) (lane * 4 + bi) : (1 << 20));
            const float pw = simd_shuffle(pr[win % 4], (ushort) (win / 4));
            if ((int) (lane * 4 + bi) == win) sel[bi] = -INFINITY;
            if (lane == (ushort) k) { myid = win; myw = pw; }
            wsum += pw;
        }
        if (lane < TOPK) {
            const float w = myw / (wsum + 1e-20f) * a.wscale;
            A[a.sel_off + sg * 16u + lane] = (float) myid;
            A[a.sel_off + sg * 16u + TOPK + lane] = w;
            sel_e[sg * TOPK + lane] = (uchar) myid;
            sel_w[sg * TOPK + lane] = w;
            atomic_fetch_add_explicit(&cnt[myid], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint s = 0u, ts[3] = {0u, 0u, 0u};
        for (int e = 0; e < NEXP; e++) {
            const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            off[e] = s; s += c;
            toff[0][e] = ts[0]; toff[1][e] = ts[1]; toff[2][e] = ts[2];
            if (c > 0u) {
                const uint cls = (a.mode == 0u) ? 0u
                               : ((a.mode == 1u) ? ((c == 1u) ? 0u : 1u)
                                                 : ((c == 1u) ? 0u : ((c == 2u) ? 1u : 2u)));
                ts[cls] += 1u;
            }
        }
        device uint * ind = (device uint *) (A + a.ind_off);
        for (int c = 0; c < 3; c++) {
            ind[c * 4 + 0] = ts[c]; ind[c * 4 + 1] = a.gu_y[c]; ind[c * 4 + 2] = 1u; ind[c * 4 + 3] = ts[c];
            ind[(3 + c) * 4 + 0] = ts[c]; ind[(3 + c) * 4 + 1] = a.dn_y[c]; ind[(3 + c) * 4 + 2] = 1u; ind[(3 + c) * 4 + 3] = ts[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n = T * TOPK;
    device uint * perm = (device uint *) (A + a.perm_off);
    device uint * inv = (device uint *) (A + a.inv_off);
    if (tid < NEXP) {
        const uint c = atomic_load_explicit(&cnt[tid], memory_order_relaxed);
        if (c > 0u) {
            uint slot = off[tid];
            for (uint i = 0u; i < n; i++) {
                if ((uint) sel_e[i] == tid) {
                    perm[slot] = i / TOPK;
                    inv[i] = slot;
                    A[a.aw_off + slot] = sel_w[i];
                    slot++;
                }
            }
            const uint cls = (a.mode == 0u) ? 0u
                           : ((a.mode == 1u) ? ((c == 1u) ? 0u : 1u)
                                             : ((c == 1u) ? 0u : ((c == 2u) ? 1u : 2u)));
            device uint * tt = (device uint *) (A + a.tiles_off[cls]) + toff[cls][tid] * 4u;
            tt[0] = tid; tt[1] = off[tid]; tt[2] = c; tt[3] = 0u;
        }
    }
}

// Fused Dense Verify KV Prep + CS Stash (K & V) + Direct SWA_VER / KV_FULL Write!
// Eliminates k_kvcopy (336 MB!), k_swa_stash_dense, and 2x k_cs_stash_f32! Grid: (T, NKV, 1), TG = 128.
struct KvPrepVerifyDenseArgs {
    uint T, p0, cap, k_base;
    uint v_base, cs_off, q_off, k_off;
    uint v_off, r_off; int kdyn_off, vdyn_off;
    uint qp_off, rp_off, kconv_w, vconv_w;
    uint qclip_w, relclip_w; float log_alpha, log_floor;
    uint is_full, slot, swa_idx, pad0;
};

kernel void k_kvprep_verify_dense(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                                  device half * KV_FULL [[buffer(3)]], device const float * CS [[buffer(4)]],
                                  constant KvPrepVerifyDenseArgs & a [[buffer(5)]],
                                  device float * CS_RING [[buffer(8)]], device half * SWA_VER [[buffer(9)]],
                                  uint2 tgp [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4][8];
    const uint t = tgp.x, g = tgp.y, pos = a.p0 + t;
    const float tau = a.is_full ? (1.0f + a.log_alpha * log(max(1.0f, float(pos + 1u) / a.log_floor))) : 1.0f;
    device const float * qclip = (device const float *) (PB + a.qclip_w);
    float q[3];
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3u + (uint) h;
        const uint qi = t * (NH * HD) + H * HD + tid;
        q[h] = float(((device const half *) (A + a.q_off))[qi]) * qclip[H * HD + tid];
    }
    const uint c = g * HD + tid;
    // Stash raw K and V pre-conv values directly into CS_RING!
    CS_RING[((ulong) a.slot * CS_NCH + (ulong) c) * VER_MAX_T + t] = A[a.k_off + t * (NKV * HD) + c];
    CS_RING[((ulong) a.slot * CS_NCH + (ulong) (NKV * HD + c)) * VER_MAX_T + t] = A[a.v_off + t * (NKV * HD) + c];

    float kv[2];
    const float scl = a.kdyn_off >= 0 ? (1.0f / 3.0f) : 0.4472135954999579f;
    for (int which = 0; which < 2; which++) {
        const uint xo = which == 0 ? a.k_off : a.v_off;
        device const float * hh = CS + a.cs_off + (which * NKV * HD + c) * 3u;
        device const float * w = (device const float *) (PB + (which == 0 ? a.kconv_w : a.vconv_w)) + c * 4u;
        float x[4];
        for (int j = 0; j < 4; j++) {
            const int tt = int(t) - 3 + j;
            x[j] = tt >= 0 ? A[xo + (uint) tt * (NKV * HD) + c] : hh[3 + tt];
        }
        float acc = w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3];
        const int dyn = which == 0 ? a.kdyn_off : a.vdyn_off;
        if (dyn >= 0) {
            device const float * tp = A + dyn + t * 32u + g * 4u;
            acc += tp[0] * x[3] + tp[1] * x[2] + tp[2] * x[1] + tp[3] * x[0];
        }
        kv[which] = (x[3] + acc) * scl;
    }
    float r = 0.0f;
    if (tid < 48) {
        const uint h = tid / 16u, i = tid % 16u, H = g * 3u + h;
        r = A[a.r_off + t * (NH * NREL) + H * NREL + i] * ((device const float *) (PB + a.relclip_w))[H * NREL + i];
    }
    float rn = r * r;
    rn += simd_shuffle_xor(rn, 1); rn += simd_shuffle_xor(rn, 2); rn += simd_shuffle_xor(rn, 4); rn += simd_shuffle_xor(rn, 8);
    {
        const float s0 = simd_sum(q[0] * q[0]), s1 = simd_sum(q[1] * q[1]), s2 = simd_sum(q[2] * q[2]);
        const float s3 = simd_sum(kv[0] * kv[0]), s4 = simd_sum(kv[1] * kv[1]);
        if (lane == 0) { red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; red[sg][3] = s3; red[sg][4] = s4; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot[5];
    for (int i = 0; i < 5; i++) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];
    for (int h = 0; h < 3; h++) {
        const float f = clamp(QK_CLIP / (sqrt(tot[h]) + 1e-6f), 0.0f, 1.0f) * tau * 0.08838834764831845f;
        ((device half *) (A + a.qp_off))[t * (NH * HD) + (g * 3u + (uint) h) * HD + tid] = half(q[h] * f);
    }
    if (tid < 48) A[a.rp_off + t * (NH * NREL) + (g * 3u + tid / 16u) * NREL + tid % 16u] = r * clamp(REL_CLIP / (sqrt(rn) + 1e-6f), 0.0f, 1.0f) * tau;
    const float kf = clamp(QK_CLIP / (sqrt(tot[3]) + 1e-6f), 0.0f, 1.0f);
    const float vf = rsqrt(tot[4] / float(HD) + 1e-6f);
    const half hk = half(kv[0] * kf), hv = half(kv[1] * vf);
    if (a.is_full != 0u) {
        KV_FULL[a.k_base + ((ulong) g * a.cap + pos) * HD + tid] = hk;
        KV_FULL[a.v_base + ((ulong) g * a.cap + pos) * HD + tid] = hv;
    } else {
        const ulong base = ((ulong) a.swa_idx * 2ul * NKV) * VER_MAX_T * HD;
        SWA_VER[base + ((0ul * NKV + g) * VER_MAX_T + t) * HD + tid] = hk;
        SWA_VER[base + ((1ul * NKV + g) * VER_MAX_T + t) * HD + tid] = hv;
    }
}

// Fused Dense Post-Conv + CS Stash (replaces k_postconv_b + k_cs_stash_f32!). Grid: (E/64, 1, 1), TG = 64.
struct PostConvStashF32Args {
    uint y_off, res_off, out_off, cs_off;
    uint convw_off, has_res, slot, ch_base;
    uint T, pad0, pad1, pad2;
};

kernel void k_postconv_stash_verify_f32(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                                        device const float * CS [[buffer(4)]], constant PostConvStashF32Args & a [[buffer(5)]],
                                        device float * RING [[buffer(8)]],
                                        uint tg [[threadgroup_position_in_grid]],
                                        ushort tid [[thread_index_in_threadgroup]]) {
    const uint c = tg * 64u + tid;
    if (c >= E) return;
    device const float * h = CS + a.cs_off + c * 3u;
    device const float * w = (device const float *) (PB + a.convw_off) + c * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float x0 = h[0], x1 = h[1], x2 = h[2];
    device float * rdst = RING + ((ulong) a.slot * CS_NCH + (ulong) (a.ch_base + c)) * VER_MAX_T;
    const uint nsplit = max(a.pad0, 1u);
    for (uint t = 0u; t < a.T; t++) {
        float y = A[a.y_off + t * E + c];
        for (uint sp = 1u; sp < nsplit; sp++) y += A[a.y_off + (sp * a.T + t) * E + c];
        rdst[t] = y;
        const float o = (y + w0 * x0 + w1 * x1 + w2 * x2 + w3 * y) * 0.4472135954999579f;
        A[a.out_off + t * E + c] = (a.has_res ? A[a.res_off + t * E + c] : 0.0f) + o;
        x0 = x1; x1 = x2; x2 = y;
    }
}

// Fused Dense MoE Combine + Post-Conv + CS Stash (replaces k_moe_comb_h + k_postconv_b + k_cs_stash_f32!).
// Grid: (E/64, 1, 1), TG = 64.
struct MoeCombPostVerifyF32Args {
    uint yd_off, inv_off, res_off, out_off;
    uint cs_off, convw_off, slot, ch_base;
    uint T, pad0, pad1, pad2;
};

kernel void k_moe_comb_post_verify_f32(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                                       device const float * CS [[buffer(4)]], constant MoeCombPostVerifyF32Args & a [[buffer(5)]],
                                       device float * RING [[buffer(8)]],
                                       uint tg [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]]) {
    const uint c = tg * 64u + tid;
    if (c >= E) return;
    device const uint * inv = (device const uint *) (A + a.inv_off);
    device const half * yd = (device const half *) (A + a.yd_off);
    device const float * h = CS + a.cs_off + c * 3u;
    device const float * w = (device const float *) (PB + a.convw_off) + c * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float x0 = h[0], x1 = h[1], x2 = h[2];
    device float * rdst = RING + ((ulong) a.slot * CS_NCH + (ulong) (a.ch_base + c)) * VER_MAX_T;
    for (uint t = 0u; t < a.T; t++) {
        float y = 0.0f;
        device const uint * invt = inv + t * TOPK;
        for (int k = 0; k < TOPK; k++) {
            const uint sl = invt[k];
            if (sl != 0xFFFFFFFFu) y += float(yd[(ulong) sl * E + c]);
        }
        rdst[t] = y;
        const float o = (y + w0 * x0 + w1 * x1 + w2 * x2 + w3 * y) * 0.4472135954999579f;
        A[a.out_off + t * E + c] = A[a.res_off + t * E + c] + o;
        x0 = x1; x1 = x2; x2 = y;
    }
}

// Fused Sparse FP16-CS Post-Conv + CS Stash (tree-ready via pad0=parent_lo, pad1=parent_hi!).
// Preserves exact FP16 conv-state history rounding (`half ys[8]`)! Grid: (E/64, 1, 1), TG = 64.
struct PostConvStashHcsArgs {
    uint y_off, res_off, out_off, layer_slot;
    uint branch, max_batch, convw_t_off, has_res;
    uint seq_cs, p0, T, ch_base;
    uint nsplit, pad0, pad1, pad2;
};

kernel void k_postconv_stash_verify_hcs(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                                        device const half * CS [[buffer(4)]], constant PostConvStashHcsArgs & a [[buffer(5)]],
                                        device half * RING [[buffer(8)]],
                                        uint tg [[threadgroup_position_in_grid]],
                                        ushort tid [[thread_index_in_threadgroup]]) {
    const uint c = tg * 64u + tid;
    if (c >= E) return;
    const uint tap0 = a.p0 % 3u, tap1 = (tap0 == 2u) ? 0u : (tap0 + 1u), tap2 = (tap1 == 2u) ? 0u : (tap1 + 1u);
    device const half * hb = CS + cs_branch_base(a.layer_slot, a.branch, a.max_batch) + (ulong) a.seq_cs * (3ul * E);
    device const float * w = (device const float *) (PB + a.convw_t_off);
    const float w0 = w[0 * E + c], w1 = w[1 * E + c], w2 = w[2 * E + c], w3 = w[3 * E + c];
    const float hh[3] = { float(hb[(ulong) tap0 * E + c]), float(hb[(ulong) tap1 * E + c]), float(hb[(ulong) tap2 * E + c]) };
    half ys[VER_MAX_T];
    device half * rdst = RING + ((ulong) a.layer_slot * CS_NCH + (ulong) (a.ch_base + c)) * VER_MAX_T;
    const uint nsplit = max(a.nsplit, 1u);
    for (uint t = 0u; t < a.T; t++) {
        float y = A[a.y_off + t * E + c];
        for (uint sp = 1u; sp < nsplit; sp++) y += A[a.y_off + (sp * a.T + t) * E + c];
        const half yh = half(y);
        ys[t] = yh;
        rdst[t] = yh;
        const int p1 = ver_tree_par(a.pad0, a.pad1, t);
        const int p2 = (p1 >= 0) ? ver_tree_par(a.pad0, a.pad1, (uint) p1) : (p1 - 1);
        const int p3 = (p2 >= 0) ? ver_tree_par(a.pad0, a.pad1, (uint) p2) : (p2 - 1);
        const float x2 = (p1 >= 0) ? float(ys[p1]) : hh[3 + p1];
        const float x1 = (p2 >= 0) ? float(ys[p2]) : hh[3 + p2];
        const float x0 = (p3 >= 0) ? float(ys[p3]) : hh[3 + p3];
        const float o = (y + w0 * x0 + w1 * x1 + w2 * x2 + w3 * y) * 0.4472135954999579f;
        A[a.out_off + t * E + c] = (a.has_res ? A[a.res_off + t * E + c] : 0.0f) + o;
    }
}

// Fused Sparse FP16-CS MoE Combine + Post-Conv + CS Stash (tree-ready via parent_lo, parent_hi!).
// Grid: (E/64, 1, 1), TG = 64.
struct MoeCombPostVerifyHcsArgs {
    uint yd_off, inv_off, res_off, out_off;
    uint layer_slot, branch, max_batch, convw_t_off;
    uint seq_cs, p0, T, ch_base;
    uint parent_lo, parent_hi, pad0, pad1;
};

kernel void k_moe_comb_post_verify_hcs(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                                       device const half * CS [[buffer(4)]], constant MoeCombPostVerifyHcsArgs & a [[buffer(5)]],
                                       device half * RING [[buffer(8)]],
                                       uint tg [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]]) {
    const uint c = tg * 64u + tid;
    if (c >= E) return;
    device const uint * inv = (device const uint *) (A + a.inv_off);
    device const half * yd = (device const half *) (A + a.yd_off);
    const uint tap0 = a.p0 % 3u, tap1 = (tap0 == 2u) ? 0u : (tap0 + 1u), tap2 = (tap1 == 2u) ? 0u : (tap1 + 1u);
    device const half * hb = CS + cs_branch_base(a.layer_slot, a.branch, a.max_batch) + (ulong) a.seq_cs * (3ul * E);
    device const float * w = (device const float *) (PB + a.convw_t_off);
    const float w0 = w[0 * E + c], w1 = w[1 * E + c], w2 = w[2 * E + c], w3 = w[3 * E + c];
    const float hh[3] = { float(hb[(ulong) tap0 * E + c]), float(hb[(ulong) tap1 * E + c]), float(hb[(ulong) tap2 * E + c]) };
    half ys[VER_MAX_T];
    device half * rdst = RING + ((ulong) a.layer_slot * CS_NCH + (ulong) (a.ch_base + c)) * VER_MAX_T;
    for (uint t = 0u; t < a.T; t++) {
        float y = 0.0f;
        device const uint * invt = inv + t * TOPK;
        for (int k = 0; k < TOPK; k++) {
            const uint sl = invt[k];
            if (sl != 0xFFFFFFFFu) y += float(yd[(ulong) sl * E + c]);
        }
        const half yh = half(y);
        ys[t] = yh;
        rdst[t] = yh;
        const int p1 = ver_tree_par(a.parent_lo, a.parent_hi, t);
        const int p2 = (p1 >= 0) ? ver_tree_par(a.parent_lo, a.parent_hi, (uint) p1) : (p1 - 1);
        const int p3 = (p2 >= 0) ? ver_tree_par(a.parent_lo, a.parent_hi, (uint) p2) : (p2 - 1);
        const float x2 = (p1 >= 0) ? float(ys[p1]) : hh[3 + p1];
        const float x1 = (p2 >= 0) ? float(ys[p2]) : hh[3 + p2];
        const float x0 = (p3 >= 0) ? float(ys[p3]) : hh[3 + p3];
        const float o = (y + w0 * x0 + w1 * x1 + w2 * x2 + w3 * y) * 0.4472135954999579f;
        A[a.out_off + t * E + c] = A[a.res_off + t * E + c] + o;
    }
}

// ============================================================================================================
// 8. Coalesced 8-Token Loop-Controller Gain/Forget + Apply (replaces 64-token-padded k_ctrl_gf4!)
//    Loads gain_w + forget_w ONCE across all T <= 8 tokens (128B coalesced, 72 * njobs TGs -> full GPU!).
//    100% bit-exact T=1..8 invariant! Grid: (E/32, njobs, 1), TG = 256.
// ============================================================================================================
kernel void k_ctrl_gf_verify(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                             constant CtrlGfArgs & a [[buffer(5)]],
                             uint2 tgp [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sgh[8][64];
    const uint r0 = tgp.x * 32u;
    if (r0 >= E || tgp.y >= a.njobs) return;
    constant CtrlGfJob & J = a.job[tgp.y];
    const uint T = min(a.T, 8u);
    device const half * gh = (device const half *) (A + J.gh_off);
    for (uint idx = tid; idx < T * 64u; idx += 256u) {
        sgh[idx >> 6][idx & 63u] = float(gh[idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint g8 = lane >> 3;        // 0..3 (4 rows/SG)
    const uint l8 = lane & 7u;        // 0..7 (8 bf16 weights/lane -> 128 B contiguous/row!)
    const uint r = r0 + sg * 4u + g8;
    const uint k0 = l8 * 8u;
    device const ushort * gwr = (device const ushort *) (PB + J.gain_w) + (ulong) r * 64u + k0;
    device const ushort * fwr = (device const ushort *) (PB + J.forget_w) + (ulong) r * 64u + k0;
    const ushort4 ga4 = *(device const ushort4 *) gwr;
    const ushort4 gb4 = *(device const ushort4 *) (gwr + 4u);
    const ushort4 fa4 = *(device const ushort4 *) fwr;
    const ushort4 fb4 = *(device const ushort4 *) (fwr + 4u);
    const float4 gw0 = float4(bf16f(ga4.x), bf16f(ga4.y), bf16f(ga4.z), bf16f(ga4.w));
    const float4 gw1 = float4(bf16f(gb4.x), bf16f(gb4.y), bf16f(gb4.z), bf16f(gb4.w));
    const float4 fw0 = float4(bf16f(fa4.x), bf16f(fa4.y), bf16f(fa4.z), bf16f(fa4.w));
    const float4 fw1 = float4(bf16f(fb4.x), bf16f(fb4.y), bf16f(fb4.z), bf16f(fb4.w));

    for (uint t = 0u; t < T; t++) {
        const float4 x0 = *(threadgroup const float4 *) (sgh[t] + k0);
        const float4 x1 = *(threadgroup const float4 *) (sgh[t] + k0 + 4u);
        float gn = dot(gw0, x0) + dot(gw1, x1);
        float fg = dot(fw0, x0) + dot(fw1, x1);
        gn += simd_shuffle_xor(gn, 1); gn += simd_shuffle_xor(gn, 2); gn += simd_shuffle_xor(gn, 4);
        fg += simd_shuffle_xor(fg, 1); fg += simd_shuffle_xor(fg, 2); fg += simd_shuffle_xor(fg, 4);
        if (l8 == 0u) {
            const ulong off = (ulong) t * E + r;
            const float u = A[J.u_off + off];
            const float m = A[J.m_off + off];
            A[J.raw_off + off] = u - tanh(fg) * u + tanh(gn) * m;
        }
    }
}

// ============================================================================================================
// 9. Parallel 2-Stage Verify Top-64 Extraction (replaces slow T-TG 4-pass histogram k_topk_merge: 0.95 -> 0.14 ms!)
//    Stage 1 (per slice): Grid = (32, T, 1), TG = 256 -> emits top-8 per TG into cand[t * 2048 + slice*256 + tg*8].
//    Stage 2 (once):      Grid = (T, 1, 1),  TG = 256 -> merges 1024 candidates into sorted top-64 at topk_off!
// ============================================================================================================
struct VerTopkPartArgs { uint slice_off, vstart, vcount, cand_off, slice_idx, n_slices, top_k, pad0; };

kernel void k_ver_topk_part(device float * A [[buffer(2)]], constant VerTopkPartArgs & a [[buffer(5)]],
                            uint2 tgp [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[32];
    threadgroup uint si[32];
    threadgroup float picked_v[8];
    threadgroup uint picked_i[8];

    const uint tg = tgp.x, tok = tgp.y;
    device const float * lg = A + a.slice_off + (ulong) tok * a.vcount;
    // 4-wide interleaved stride across 32 TGs so hot low-ID tokens spread evenly across buckets
    const uint blk_stride = 32u * 4u;
    const uint base_lane = tg * 4u + (tid & 3u) + (tid >> 2) * blk_stride;
    const uint step_stride = 64u * blk_stride;

    float ceil_v = INFINITY;
    uint ceil_i = 0u;
    for (uint k = 0u; k < 8u; k++) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint i = base_lane; i < a.vcount; i += step_stride) {
            const float v = lg[i];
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
        const ulong cbase = (ulong) a.cand_off + (ulong) tok * 2048ul + (ulong) (a.slice_idx * 32u + tg) * 8ul + tid;
        A[cbase] = picked_v[tid];
        ((device uint *) A)[cbase + 1024ul] = (picked_i[tid] == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (a.vstart + picked_i[tid]);
    }
}

kernel void k_ver_topk_final(device float * A [[buffer(2)]], constant VerTopkPartArgs & a [[buffer(5)]],
                             uint tok [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[32];
    threadgroup uint si[32];
    threadgroup float out_v[64];
    threadgroup uint out_i[64];

    const uint ncand = min(a.n_slices * 256u, 1024u);
    const uint K = min(a.top_k, 64u);
    device const float * cv = A + a.cand_off + (ulong) tok * 2048ul;
    device const uint * ci = ((device const uint *) cv) + 1024u;

    float ceil_v = INFINITY;
    uint ceil_i = 0u;
    for (uint k = 0u; k < K; k++) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint j = tid; j < ncand; j += 256u) {
            const float v = cv[j];
            const uint id = ci[j];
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
        device float * dst = A + a.slice_off + (ulong) tok * 128ul; // reuse slice_off as topk_off!
        dst[tid] = out_v[tid];
        ((device uint *) dst)[64u + tid] = out_i[tid];
    }
}

// ============================================================================================================
// 10. Coalesced 4-Lane/Row BK=64 Tensor-Core Small-T Q4_K GEMM & MoE (BM=16, BK=64, 2 KiB TG SRAM, 1 SG/TG!)
//     4 adjacent lanes read 32 contiguous bytes/row (8 rows x 2 iters -> half L1/TLB scatter, low reg pressure!)
// ============================================================================================================
inline void q4k_unpack_pair_4l(float hd, float hm, uint3 sc3, uint2 raw, uint pair, uint q4, threadgroup half4 * sa_row_h4) {
    uint sc0, mn0, sc1, mn1;
    if (pair < 2u) {
        const uint sh0 = pair * 16u;
        sc0 = (sc3.x >> sh0) & 63u;        mn0 = (sc3.y >> sh0) & 63u;
        sc1 = (sc3.x >> (sh0 + 8u)) & 63u; mn1 = (sc3.y >> (sh0 + 8u)) & 63u;
    } else {
        const uint sh0 = (pair - 2u) * 16u;
        const uint hi0 = (sc3.z >> sh0) & 0xFFu;
        const uint hi1 = (sc3.z >> (sh0 + 8u)) & 0xFFu;
        sc0 = (hi0 & 0xFu) | (((sc3.x >> (sh0 + 6u)) & 3u) << 4);
        mn0 = (hi0 >> 4)   | (((sc3.y >> (sh0 + 6u)) & 3u) << 4);
        sc1 = (hi1 & 0xFu) | (((sc3.x >> (sh0 + 14u)) & 3u) << 4);
        mn1 = (hi1 >> 4)   | (((sc3.y >> (sh0 + 14u)) & 3u) << 4);
    }
    const float df0 = hd * float(sc0), mf0 = hm * float(mn0);
    const float df1 = hd * float(sc1), mf1 = hm * float(mn1);
    const uint2 lo = raw & 0x0F0F0F0Fu;
    const uint2 hi = (raw >> 4) & 0x0F0F0F0Fu;
    threadgroup half4 * d0 = sa_row_h4 + q4 * 2u;
    threadgroup half4 * d1 = sa_row_h4 + 8u + q4 * 2u;
    d0[0] = half4(fma(float4(as_type<uchar4>(lo.x)), df0, -mf0));
    d0[1] = half4(fma(float4(as_type<uchar4>(lo.y)), df0, -mf0));
    d1[0] = half4(fma(float4(as_type<uchar4>(hi.x)), df1, -mf1));
    d1[1] = half4(fma(float4(as_type<uchar4>(hi.y)), df1, -mf1));
}

kernel void k_moe_tc16_bk64_4l(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]],
                               constant MoeGemmHArgs & a [[buffer(5)]],
                               uint2 tgq [[threadgroup_position_in_grid]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int BM = 16, BK = 64;
    threadgroup half4 sa4[BM * (BK / 4)];
    if (tgq.x >= ((device const uint *) (A + a.ntiles_off))[0]) return;
    const uint cb = tgq.y;
    if (a.situ ? (cb * 8u >= FF) : (cb * 16u >= a.nrows)) return;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tgq.x * 4u;
    const uint e = tl[0], as0 = tl[1], cnt = min(tl[2], 8u);
    if (cnt == 0u) return;
    const int nt = (int) cnt;
    const uint K = a.K;

    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>((threadgroup half *) sa4, dextents<int32_t, 2>(BK, BM));
    auto tX = tensor((device half *) (A + a.xh_off) + (ulong) as0 * K, dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(8, BM, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    const uint r_sub = lane >> 2, q4 = lane & 3u;
    const ulong ebase = (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    const uint wrow0 = a.situ ? (cb * 8u + r_sub) : (cb * 16u + r_sub);
    const uint wrow1 = a.situ ? (FF + cb * 8u + r_sub) : (cb * 16u + 8u + r_sub);
    device const block_q4_K * b0 = (device const block_q4_K *) (W + ebase + (ulong) wrow0 * a.row_bytes);
    device const block_q4_K * b1 = (device const block_q4_K *) (W + ebase + (ulong) wrow1 * a.row_bytes);
    threadgroup half4 * row0_dst = sa4 + r_sub * 16u;
    threadgroup half4 * row1_dst = sa4 + (r_sub + 8u) * 16u;

    for (uint k_sb = 0u; k_sb < K; k_sb += 256u, b0++, b1++) {
        const float hd0 = float(b0->d), hm0 = float(b0->dmin);
        const uint3 sc0 = *(device const packed_uint3 *) b0->scales;
        const float hd1 = float(b1->d), hm1 = float(b1->dmin);
        const uint3 sc1 = *(device const packed_uint3 *) b1->scales;
        #pragma unroll
        for (uint p = 0u; p < 4u; p++) {
            const uint2 raw0 = *(device const uint2 *) (b0->qs + p * 32u + q4 * 8u);
            const uint2 raw1 = *(device const uint2 *) (b1->qs + p * 32u + q4 * 8u);
            q4k_unpack_pair_4l(hd0, hm0, sc0, raw0, p, q4, row0_dst);
            q4k_unpack_pair_4l(hd1, hm1, sc1, raw1, p, q4, row1_dst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            { auto sx = tX.slice(k_sb + p * 64u, 0); mm.run(sx, tA, cT); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float * sc = (threadgroup float *) sa4;
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(BM, nt));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (a.situ) {
        device half * act = (device half *) (A + a.out_off);
        for (uint idx = lane; idx < cnt * 8u; idx += 32u) {
            const uint t = idx >> 3, r = idx & 7u;
            const float gt = sc[t * 16u + r];
            const float up = sc[t * 16u + 8u + r];
            const float su = a.lbeta > 0.0f ? a.lbeta * tanh(up / a.lbeta) : up;
            const float o = (A[a.aw_off + as0 + t] * a.beta) * tanh(gt / a.beta) / (1.0f + exp(-gt)) * su;
            act[(ulong) (as0 + t) * FF + cb * 8u + r] = half(o);
        }
    } else {
        device half * yd = (device half *) (A + a.out_off);
        for (uint idx = lane; idx < cnt * 4u; idx += 32u) {
            const uint t = idx >> 2, q = idx & 3u;
            const float4 v = *(threadgroup const float4 *) (sc + t * 16u + q * 4u);
            *(device half4 *) (yd + (ulong) (as0 + t) * a.ldo + cb * 16u + q * 4u) = half4(v);
        }
    }
}

inline void q6k_unpack_pair_4l(device const block_q6_K * b, uint pair, uint q4, threadgroup half4 * sa_row_h4) {
    const uint n = pair >> 1;
    const uint half64 = pair & 1u;
    const uint g0 = 2u * half64;
    const uint g1 = g0 + 1u;
    const uint sh4 = half64 * 4u;
    const uint sh2_0 = g0 * 2u;
    const uint sh2_1 = g1 * 2u;
    const uint l0 = q4 * 8u;
    const float bd = float(b->d);
    const float df0 = bd * float(b->scales[8u * n + 2u * g0 + (q4 >> 1)]);
    const float df1 = bd * float(b->scales[8u * n + 2u * g1 + (q4 >> 1)]);
    const ushort4 ql0 = ushort4(*(device const packed_ushort4 *) (b->ql + 64u * n + l0));
    const ushort4 ql1 = ushort4(*(device const packed_ushort4 *) (b->ql + 64u * n + 32u + l0));
    const ushort4 qh  = ushort4(*(device const packed_ushort4 *) (b->qh + 32u * n + l0));
    const uint4 h0u = uint4(qh.x & 0xFFu, qh.x >> 8, qh.y & 0xFFu, qh.y >> 8);
    const uint4 h1u = uint4(qh.z & 0xFFu, qh.z >> 8, qh.w & 0xFFu, qh.w >> 8);
    const uint4 l0a = uint4(ql0.x & 0xFFu, ql0.x >> 8, ql0.y & 0xFFu, ql0.y >> 8);
    const uint4 l0b = uint4(ql0.z & 0xFFu, ql0.z >> 8, ql0.w & 0xFFu, ql0.w >> 8);
    const uint4 l1a = uint4(ql1.x & 0xFFu, ql1.x >> 8, ql1.y & 0xFFu, ql1.y >> 8);
    const uint4 l1b = uint4(ql1.z & 0xFFu, ql1.z >> 8, ql1.w & 0xFFu, ql1.w >> 8);
    threadgroup half4 * d0 = sa_row_h4 + q4 * 2u;
    threadgroup half4 * d1 = sa_row_h4 + 8u + q4 * 2u;
    d0[0] = half4(float4(int4(((l0a >> sh4) & 0xFu) | (((h0u >> sh2_0) & 3u) << 4)) - 32) * df0);
    d0[1] = half4(float4(int4(((l0b >> sh4) & 0xFu) | (((h1u >> sh2_0) & 3u) << 4)) - 32) * df0);
    d1[0] = half4(float4(int4(((l1a >> sh4) & 0xFu) | (((h0u >> sh2_1) & 3u) << 4)) - 32) * df1);
    d1[1] = half4(float4(int4(((l1b >> sh4) & 0xFu) | (((h1u >> sh2_1) & 3u) << 4)) - 32) * df1);
}

kernel void k_gemm_tc16_bk64_4l(device const uchar * W [[buffer(0)]], device const uchar * PB [[buffer(1)]],
                                device float * A [[buffer(2)]], constant GemmHArgs & args [[buffer(5)]],
                                uint2 tgq [[threadgroup_position_in_grid]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int BM = 16, BK = 64;
    threadgroup half4 sa4[BM * (BK / 4)];
    uint si = 0u;
    while (si + 1u < args.nseg && tgq.y >= args.seg[si + 1u].tile_start) si++;
    constant HSeg & S = args.seg[si];
    const uint r0 = (tgq.y - S.tile_start) * (uint) BM;
    if (r0 >= S.nrows) return;
    const uint K = S.K, T = args.T;
    const int nt = min(8, (int) T);
    const uint nsplit = max(args.pad0, 1u);
    const uint sp = tgq.x;
    const uint k_per = ((K / nsplit) / (uint) BK) * (uint) BK;
    const uint k_beg = sp * k_per;
    const uint k_end = (sp + 1u == nsplit) ? K : (k_beg + k_per);

    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>((threadgroup half *) sa4, dextents<int32_t, 2>(BK, BM));
    auto tX = tensor((device half *) (A + S.xh_off), dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(8, BM, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    device const uchar * base = (S.wsrc ? PB : W) + (ulong(S.w_hi) << 32 | S.w_lo);
    if (S.wtype == 12u && (k_beg & 255u) == 0u && ((k_end - k_beg) & 255u) == 0u && k_beg < k_end) {
        const uint r_sub = lane >> 2, q4 = lane & 3u;
        device const block_q4_K * b0 = (device const block_q4_K *) (base + (ulong) min(r0 + r_sub, S.nrows - 1u) * S.row_bytes) + (k_beg / 256u);
        device const block_q4_K * b1 = (device const block_q4_K *) (base + (ulong) min(r0 + r_sub + 8u, S.nrows - 1u) * S.row_bytes) + (k_beg / 256u);
        threadgroup half4 * row0_dst = sa4 + r_sub * 16u;
        threadgroup half4 * row1_dst = sa4 + (r_sub + 8u) * 16u;
        for (uint k_sb = k_beg; k_sb < k_end; k_sb += 256u, b0++, b1++) {
            const float hd0 = float(b0->d), hm0 = float(b0->dmin);
            const uint3 sc0 = *(device const packed_uint3 *) b0->scales;
            const float hd1 = float(b1->d), hm1 = float(b1->dmin);
            const uint3 sc1 = *(device const packed_uint3 *) b1->scales;
            #pragma unroll
            for (uint p = 0u; p < 4u; p++) {
                const uint2 raw0 = *(device const uint2 *) (b0->qs + p * 32u + q4 * 8u);
                const uint2 raw1 = *(device const uint2 *) (b1->qs + p * 32u + q4 * 8u);
                q4k_unpack_pair_4l(hd0, hm0, sc0, raw0, p, q4, row0_dst);
                q4k_unpack_pair_4l(hd1, hm1, sc1, raw1, p, q4, row1_dst);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                { auto sx = tX.slice(k_sb + p * 64u, 0); mm.run(sx, tA, cT); }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else if (S.wtype == 14u && (k_beg & 255u) == 0u && ((k_end - k_beg) & 255u) == 0u && k_beg < k_end) {
        const uint r_sub = lane >> 2, q4 = lane & 3u;
        device const block_q6_K * b0 = (device const block_q6_K *) (base + (ulong) min(r0 + r_sub, S.nrows - 1u) * S.row_bytes) + (k_beg / 256u);
        device const block_q6_K * b1 = (device const block_q6_K *) (base + (ulong) min(r0 + r_sub + 8u, S.nrows - 1u) * S.row_bytes) + (k_beg / 256u);
        threadgroup half4 * row0_dst = sa4 + r_sub * 16u;
        threadgroup half4 * row1_dst = sa4 + (r_sub + 8u) * 16u;
        for (uint k_sb = k_beg; k_sb < k_end; k_sb += 256u, b0++, b1++) {
            #pragma unroll
            for (uint p = 0u; p < 4u; p++) {
                q6k_unpack_pair_4l(b0, p, q4, row0_dst);
                q6k_unpack_pair_4l(b1, p, q4, row1_dst);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                { auto sx = tX.slice(k_sb + p * 64u, 0); mm.run(sx, tA, cT); }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        const uint rr = lane >> 1, hp = lane & 1u;
        device const uchar * wr = base + (ulong) min(r0 + rr, S.nrows - 1u) * S.row_bytes;
        WHead wh;
        for (uint k0 = k_beg; k0 < k_end; k0 += BK) {
            wstage64(wr, S.wtype, k0, hp, k0 == k_beg, wh, sa4 + rr * 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sx = tX.slice(k0, 0);
            mm.run(sx, tA, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const ulong out_base = (ulong) S.out_off + (ulong) sp * (ulong) T * (ulong) S.ldo;
    if (S.hout) {
        device half * yo = (device half *) (A + out_base);
        for (short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto ix = cT.get_multidimensional_index(i);
                const uint r = r0 + ix[0], t = ix[1];
                if (r < S.nrows && t < T) yo[(ulong) t * S.ldo + r] = half(cT[i]);
            }
        }
        return;
    }
    auto tC = tensor(A + out_base + r0, dextents<int32_t, 2>(min(BM, (int) (S.nrows - r0)), nt), array<int, 2>({1, (int) S.ldo}));
    cT.store(tC);
}

// ============================================================================================================
// 11. 100%-Lane-Utilized Unified Register-Direct MoE (4 lanes/row x 8 rows/SG, ZERO gather, ZERO spills!)
//     - k_moe_u_gu: Q4_K K=2304 (9 super-blocks x 4 lanes = 100% coalesced 128B qs reads, 4 gate + 4 up/SG,
//       direct perm lookup into b.fh -> eliminates k_tohalf gather + barrier, 1 indirect dispatch/layer!)
//     - k_moe_u_dn: Q8_0/Q5_0 K=1152 (36 blocks / 4 lanes = 9 exact iters, ZERO idle lanes, 8 rows/SG!)
//     - Exact same FP32 dot product across ALL cnt = 1..8 -> 0.000000 bit-exact causal invariance!
// ============================================================================================================
#define UGU_ACC(ti, acc_v) do { \
    device const half4 * xp = (device const half4 *) (X + (ulong) tok_id[(ti)] * (ulong) E + xoff); \
    const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]); \
    const float4 x4 = float4(xp[4]), x5 = float4(xp[5]), x6 = float4(xp[6]), x7 = float4(xp[7]); \
    const float slo = dot(x0, float4(l0)) + dot(x1, float4(l1)) + dot(x2, float4(l2)) + dot(x3, float4(l3)) \
                    + dot(x4, float4(l4)) + dot(x5, float4(l5)) + dot(x6, float4(l6)) + dot(x7, float4(l7)); \
    const float4 s4lo = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7); \
    const float sxlo = (s4lo.x + s4lo.y) + (s4lo.z + s4lo.w); \
    const float4 y0 = float4(xp[8]),  y1 = float4(xp[9]),  y2 = float4(xp[10]), y3 = float4(xp[11]); \
    const float4 y4 = float4(xp[12]), y5 = float4(xp[13]), y6 = float4(xp[14]), y7 = float4(xp[15]); \
    const float shi = dot(y0, float4(h0)) + dot(y1, float4(h1)) + dot(y2, float4(h2)) + dot(y3, float4(h3)) \
                    + dot(y4, float4(h4)) + dot(y5, float4(h5)) + dot(y6, float4(h6)) + dot(y7, float4(h7)); \
    const float4 s4hi = (y0 + y1) + (y2 + y3) + (y4 + y5) + (y6 + y7); \
    const float sxhi = (s4hi.x + s4hi.y) + (s4hi.z + s4hi.w); \
    (acc_v) = precise::fma(1.0f, fma(slo, df0, -sxlo * mf0) + fma(shi, df1, -sxhi * mf1), (acc_v)); \
} while (0)

#define UGU_STORE(ti, acc_v) do { \
    float gv = (acc_v); \
    gv += simd_shuffle_xor(gv, 1); \
    gv += simd_shuffle_xor(gv, 2); \
    const float uv = simd_shuffle_xor(gv, 16); \
    if (sub == 0u && rr < 4u) { \
        const float su = a.lbeta > 0.0f ? a.lbeta * tanh(uv / a.lbeta) : uv; \
        const float o = (A[a.aw_off + as0 + (ti)] * a.beta) * tanh(gv / a.beta) / (1.0f + exp(-gv)) * su; \
        act[(ulong) (as0 + (ti)) * FF + row0 + rr] = half(o); \
    } \
} while (0)

kernel void k_moe_u_gu(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]],
                       constant MoeGemmHArgs & a [[buffer(5)]],
                       uint2 tgq [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    if (tgq.x >= ((device const uint *) (A + a.ntiles_off))[0]) return;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tgq.x * 4u;
    const uint e = tl[0], as0 = tl[1], cnt = min(tl[2], 8u);
    const uint row0 = (tgq.y * 4u + sg) * 4u;
    if (row0 >= FF || cnt == 0u) return;

    const uint rr = lane >> 2, sub = lane & 3u;
    const uint wrow = (rr < 4u) ? (row0 + rr) : (FF + row0 + (rr - 4u));
    const ulong ebase = (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    device const block_q4_K * b = (device const block_q4_K *) (W + ebase + (ulong) wrow * a.row_bytes);
    device const half * X = (device const half *) (A + a.xh_off);
    device const uint * perm = (device const uint *) (A + a.ldo); // a.ldo carries perm_off!
    device half * act = (device half *) (A + a.out_off);

    uint tok_id[8];
    for (uint t = 0u; t < cnt; t++) tok_id[t] = perm[as0 + t];

    const uint nb = a.K / 256u;
    const uint qs_off = sub * 32u;

    #define UGU_LOAD_SB \
        const float hd = float(b->d), hm = float(b->dmin); \
        const uint3 sc3 = *(device const packed_uint3 *) b->scales; \
        uint sc0, mn0, sc1, mn1; \
        if (sub < 2u) { \
            const uint sh0 = sub * 16u; \
            sc0 = (sc3.x >> sh0) & 63u;        mn0 = (sc3.y >> sh0) & 63u; \
            sc1 = (sc3.x >> (sh0 + 8u)) & 63u; mn1 = (sc3.y >> (sh0 + 8u)) & 63u; \
        } else { \
            const uint sh0 = (sub - 2u) * 16u; \
            const uint hi0 = (sc3.z >> sh0) & 0xFFu; \
            const uint hi1 = (sc3.z >> (sh0 + 8u)) & 0xFFu; \
            sc0 = (hi0 & 0xFu) | (((sc3.x >> (sh0 + 6u)) & 3u) << 4); \
            mn0 = (hi0 >> 4)   | (((sc3.y >> (sh0 + 6u)) & 3u) << 4); \
            sc1 = (hi1 & 0xFu) | (((sc3.x >> (sh0 + 14u)) & 3u) << 4); \
            mn1 = (hi1 >> 4)   | (((sc3.y >> (sh0 + 14u)) & 3u) << 4); \
        } \
        const float df0 = hd * float(sc0), mf0 = hm * float(mn0); \
        const float df1 = hd * float(sc1), mf1 = hm * float(mn1); \
        const uint4 qa = *(device const uint4 *) (b->qs + qs_off); \
        const uint4 qb = *(device const uint4 *) (b->qs + qs_off + 16u); \
        const uchar4 l0 = as_type<uchar4>(qa.x & 0x0F0F0F0Fu), l1 = as_type<uchar4>(qa.y & 0x0F0F0F0Fu); \
        const uchar4 l2 = as_type<uchar4>(qa.z & 0x0F0F0F0Fu), l3 = as_type<uchar4>(qa.w & 0x0F0F0F0Fu); \
        const uchar4 l4 = as_type<uchar4>(qb.x & 0x0F0F0F0Fu), l5 = as_type<uchar4>(qb.y & 0x0F0F0F0Fu); \
        const uchar4 l6 = as_type<uchar4>(qb.z & 0x0F0F0F0Fu), l7 = as_type<uchar4>(qb.w & 0x0F0F0F0Fu); \
        const uchar4 h0 = as_type<uchar4>((qa.x >> 4) & 0x0F0F0F0Fu), h1 = as_type<uchar4>((qa.y >> 4) & 0x0F0F0F0Fu); \
        const uchar4 h2 = as_type<uchar4>((qa.z >> 4) & 0x0F0F0F0Fu), h3 = as_type<uchar4>((qa.w >> 4) & 0x0F0F0F0Fu); \
        const uchar4 h4 = as_type<uchar4>((qb.x >> 4) & 0x0F0F0F0Fu), h5 = as_type<uchar4>((qb.y >> 4) & 0x0F0F0F0Fu); \
        const uchar4 h6 = as_type<uchar4>((qb.z >> 4) & 0x0F0F0F0Fu), h7 = as_type<uchar4>((qb.w >> 4) & 0x0F0F0F0Fu); \
        const uint xoff = ib * 256u + sub * 64u

    if (cnt == 1u) {
        float s0 = 0.0f;
        for (uint ib = 0u; ib < nb; ib++, b++) { UGU_LOAD_SB; UGU_ACC(0u, s0); }
        UGU_STORE(0u, s0);
    } else if (cnt == 2u) {
        float s0 = 0.0f, s1 = 0.0f;
        for (uint ib = 0u; ib < nb; ib++, b++) { UGU_LOAD_SB; UGU_ACC(0u, s0); UGU_ACC(1u, s1); }
        UGU_STORE(0u, s0); UGU_STORE(1u, s1);
    } else if (cnt == 3u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (uint ib = 0u; ib < nb; ib++, b++) { UGU_LOAD_SB; UGU_ACC(0u, s0); UGU_ACC(1u, s1); UGU_ACC(2u, s2); }
        UGU_STORE(0u, s0); UGU_STORE(1u, s1); UGU_STORE(2u, s2);
    } else if (cnt == 4u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint ib = 0u; ib < nb; ib++, b++) { UGU_LOAD_SB; UGU_ACC(0u, s0); UGU_ACC(1u, s1); UGU_ACC(2u, s2); UGU_ACC(3u, s3); }
        UGU_STORE(0u, s0); UGU_STORE(1u, s1); UGU_STORE(2u, s2); UGU_STORE(3u, s3);
    } else {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        const uint t5 = min(5u, cnt - 1u), t6 = min(6u, cnt - 1u), t7 = min(7u, cnt - 1u);
        for (uint ib = 0u; ib < nb; ib++, b++) {
            UGU_LOAD_SB;
            UGU_ACC(0u, s0); UGU_ACC(1u, s1); UGU_ACC(2u, s2); UGU_ACC(3u, s3);
            UGU_ACC(4u, s4); UGU_ACC(t5, s5); UGU_ACC(t6, s6); UGU_ACC(t7, s7);
        }
        UGU_STORE(0u, s0); UGU_STORE(1u, s1); UGU_STORE(2u, s2); UGU_STORE(3u, s3);
        UGU_STORE(4u, s4);
        if (cnt > 5u) UGU_STORE(5u, s5);
        if (cnt > 6u) UGU_STORE(6u, s6);
        if (cnt > 7u) UGU_STORE(7u, s7);
    }
    #undef UGU_LOAD_SB
}
#undef UGU_ACC
#undef UGU_STORE

#define UDN_LOAD_BLK(ib) \
    char4 qv0, qv1, qv2, qv3, qv4, qv5, qv6, qv7; \
    float d; \
    if (a.wtype == 8u) { \
        device const block_q8_0 * bq = (device const block_q8_0 *) rowp + (ib); \
        d = float(bq->d); \
        device const packed_char4 * q = (device const packed_char4 *) bq->qs; \
        qv0 = char4(q[0]); qv1 = char4(q[1]); qv2 = char4(q[2]); qv3 = char4(q[3]); \
        qv4 = char4(q[4]); qv5 = char4(q[5]); qv6 = char4(q[6]); qv7 = char4(q[7]); \
    } else { \
        device const block_q5_0 * bq = (device const block_q5_0 *) rowp + (ib); \
        d = float(bq->d); \
        const ushort4 qa = ushort4(((device const packed_ushort4 *) bq->qs)[0]); \
        const ushort4 qb = ushort4(((device const packed_ushort4 *) bq->qs)[1]); \
        const uint4 vv = uint4(uint(qa.x) | (uint(qa.y) << 16), uint(qa.z) | (uint(qa.w) << 16), \
                               uint(qb.x) | (uint(qb.y) << 16), uint(qb.z) | (uint(qb.w) << 16)); \
        const uint hb_lo = ((device const ushort *) bq->qh)[0]; \
        const uint hb_hi = ((device const ushort *) bq->qh)[1]; \
        uint h0, h1; \
        h0 = (((hb_lo >>  0) & 0xFu) * 0x00204081u) & 0x01010101u; qv0 = as_type<char4>((vv.x & 0x0F0F0F0Fu) | ((0x01010101u - h0) * 0xF0u)); \
        h1 = (((hb_hi >>  0) & 0xFu) * 0x00204081u) & 0x01010101u; qv4 = as_type<char4>(((vv.x >> 4) & 0x0F0F0F0Fu) | ((0x01010101u - h1) * 0xF0u)); \
        h0 = (((hb_lo >>  4) & 0xFu) * 0x00204081u) & 0x01010101u; qv1 = as_type<char4>((vv.y & 0x0F0F0F0Fu) | ((0x01010101u - h0) * 0xF0u)); \
        h1 = (((hb_hi >>  4) & 0xFu) * 0x00204081u) & 0x01010101u; qv5 = as_type<char4>(((vv.y >> 4) & 0x0F0F0F0Fu) | ((0x01010101u - h1) * 0xF0u)); \
        h0 = (((hb_lo >>  8) & 0xFu) * 0x00204081u) & 0x01010101u; qv2 = as_type<char4>((vv.z & 0x0F0F0F0Fu) | ((0x01010101u - h0) * 0xF0u)); \
        h1 = (((hb_hi >>  8) & 0xFu) * 0x00204081u) & 0x01010101u; qv6 = as_type<char4>(((vv.z >> 4) & 0x0F0F0F0Fu) | ((0x01010101u - h1) * 0xF0u)); \
        h0 = (((hb_lo >> 12) & 0xFu) * 0x00204081u) & 0x01010101u; qv3 = as_type<char4>((vv.w & 0x0F0F0F0Fu) | ((0x01010101u - h0) * 0xF0u)); \
        h1 = (((hb_hi >> 12) & 0xFu) * 0x00204081u) & 0x01010101u; qv7 = as_type<char4>(((vv.w >> 4) & 0x0F0F0F0Fu) | ((0x01010101u - h1) * 0xF0u)); \
    }

#define UDN_ACC(ti, sf) do { \
    device const half4 * xp = (device const half4 *) (X + (ulong) (as0 + (ti)) * a.K + (ulong) ib * 32ul); \
    const float s = ((dot(float4(xp[0]), float4(qv0)) + dot(float4(xp[1]), float4(qv1))) \
                  +  (dot(float4(xp[2]), float4(qv2)) + dot(float4(xp[3]), float4(qv3)))) \
                  + ((dot(float4(xp[4]), float4(qv4)) + dot(float4(xp[5]), float4(qv5))) \
                  +  (dot(float4(xp[6]), float4(qv6)) + dot(float4(xp[7]), float4(qv7)))); \
    (sf) = precise::fma(s, d, (sf)); \
} while (0)

#define UDN_STORE(ti, sf) do { \
    float y = (sf); \
    y += simd_shuffle_xor(y, 1); \
    y += simd_shuffle_xor(y, 2); \
    if (sub == 0u) yd[(ulong) (as0 + (ti)) * a.ldo + row] = half(y); \
} while (0)

kernel void k_moe_u_dn(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]],
                       constant MoeGemmHArgs & a [[buffer(5)]],
                       uint2 tgq [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    if (tgq.x >= ((device const uint *) (A + a.ntiles_off))[0]) return;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tgq.x * 4u;
    const uint e = tl[0], as0 = tl[1], cnt = min(tl[2], 8u);
    const uint rr = lane >> 2, sub = lane & 3u;
    const uint row = (tgq.y * 4u + sg) * 8u + rr;
    if (row >= a.nrows || cnt == 0u) return;

    const ulong ebase = (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    device const uchar * rowp = W + ebase + (ulong) row * a.row_bytes;
    device const half * X = (device const half *) (A + a.xh_off);
    device half * yd = (device half *) (A + a.out_off);
    const uint nb = a.K / 32u;

    if (cnt == 1u) {
        float s0 = 0.0f;
        #pragma clang loop unroll(disable)
        for (uint ib = sub; ib < nb; ib += 4u) { UDN_LOAD_BLK(ib); UDN_ACC(0u, s0); }
        UDN_STORE(0u, s0);
    } else if (cnt == 2u) {
        float s0 = 0.0f, s1 = 0.0f;
        #pragma clang loop unroll(disable)
        for (uint ib = sub; ib < nb; ib += 4u) { UDN_LOAD_BLK(ib); UDN_ACC(0u, s0); UDN_ACC(1u, s1); }
        UDN_STORE(0u, s0); UDN_STORE(1u, s1);
    } else if (cnt == 3u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        #pragma clang loop unroll(disable)
        for (uint ib = sub; ib < nb; ib += 4u) { UDN_LOAD_BLK(ib); UDN_ACC(0u, s0); UDN_ACC(1u, s1); UDN_ACC(2u, s2); }
        UDN_STORE(0u, s0); UDN_STORE(1u, s1); UDN_STORE(2u, s2);
    } else if (cnt == 4u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma clang loop unroll(disable)
        for (uint ib = sub; ib < nb; ib += 4u) { UDN_LOAD_BLK(ib); UDN_ACC(0u, s0); UDN_ACC(1u, s1); UDN_ACC(2u, s2); UDN_ACC(3u, s3); }
        UDN_STORE(0u, s0); UDN_STORE(1u, s1); UDN_STORE(2u, s2); UDN_STORE(3u, s3);
    } else {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        const uint t5 = min(5u, cnt - 1u), t6 = min(6u, cnt - 1u), t7 = min(7u, cnt - 1u);
        #pragma clang loop unroll(disable)
        for (uint ib = sub; ib < nb; ib += 4u) {
            UDN_LOAD_BLK(ib);
            UDN_ACC(0u, s0); UDN_ACC(1u, s1); UDN_ACC(2u, s2); UDN_ACC(3u, s3);
            UDN_ACC(4u, s4); UDN_ACC(t5, s5); UDN_ACC(t6, s6); UDN_ACC(t7, s7);
        }
        UDN_STORE(0u, s0); UDN_STORE(1u, s1); UDN_STORE(2u, s2); UDN_STORE(3u, s3);
        UDN_STORE(4u, s4);
        if (cnt > 5u) UDN_STORE(5u, s5);
        if (cnt > 6u) UDN_STORE(6u, s6);
        if (cnt > 7u) UDN_STORE(7u, s7);
    }
}
#undef UDN_LOAD_BLK
#undef UDN_ACC
#undef UDN_STORE

// ============================================================================================================
// 12. 100%-Lane-Utilized Register-Direct Dense GEMM (4 lanes/row x 8 rows/SG = 32 rows/TG, Split-K capable!)
//     Zero TG SRAM, zero barriers, full 128B coalesced Q4_K / Q6_K loads across ALL T = 1..8!
//     Grid: (nsplit, total_tiles, 1), TG = 128.
// ============================================================================================================
#define G4L_Q4_ACC(ti, acc_v) do { \
    device const half4 * xp = (device const half4 *) (X + (ulong) (ti) * K + xoff); \
    float slo, sxlo, shi, sxhi; \
    { \
        const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]); \
        slo = dot(x0, float4(l0)) + dot(x1, float4(l1)) + dot(x2, float4(l2)) + dot(x3, float4(l3)); \
        float4 s4 = (x0 + x1) + (x2 + x3); \
        const float4 x4 = float4(xp[4]), x5 = float4(xp[5]), x6 = float4(xp[6]), x7 = float4(xp[7]); \
        slo += dot(x4, float4(l4)) + dot(x5, float4(l5)) + dot(x6, float4(l6)) + dot(x7, float4(l7)); \
        s4 += (x4 + x5) + (x6 + x7); \
        sxlo = (s4.x + s4.y) + (s4.z + s4.w); \
    } \
    { \
        const float4 y0 = float4(xp[8]),  y1 = float4(xp[9]),  y2 = float4(xp[10]), y3 = float4(xp[11]); \
        shi = dot(y0, float4(h0)) + dot(y1, float4(h1)) + dot(y2, float4(h2)) + dot(y3, float4(h3)); \
        float4 s4 = (y0 + y1) + (y2 + y3); \
        const float4 y4 = float4(xp[12]), y5 = float4(xp[13]), y6 = float4(xp[14]), y7 = float4(xp[15]); \
        shi += dot(y4, float4(h4)) + dot(y5, float4(h5)) + dot(y6, float4(h6)) + dot(y7, float4(h7)); \
        s4 += (y4 + y5) + (y6 + y7); \
        sxhi = (s4.x + s4.y) + (s4.z + s4.w); \
    } \
    (acc_v) = precise::fma(1.0f, fma(slo, df0, -sxlo * mf0) + fma(shi, df1, -sxhi * mf1), (acc_v)); \
} while (0)

#define G4L_STORE(ti, sf) do { \
    float y = (sf); \
    y += simd_shuffle_xor(y, 1); \
    y += simd_shuffle_xor(y, 2); \
    if (sub == 0u) { \
        if (S.hout != 0u) ((device half *) (A + out_base))[(ulong) (ti) * S.ldo + row] = half(y); \
        else A[out_base + (ulong) (ti) * S.ldo + row] = y; \
    } \
} while (0)

kernel void k_gemm_u_4l(device const uchar * W [[buffer(0)]], device const uchar * PB [[buffer(1)]],
                        device float * A [[buffer(2)]], constant GemmHArgs & args [[buffer(5)]],
                        uint2 tgq [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    uint si = 0u;
    while (si + 1u < args.nseg && tgq.y >= args.seg[si + 1u].tile_start) si++;
    constant HSeg & S = args.seg[si];
    const uint rr = lane >> 2, sub = lane & 3u;
    const uint row = (tgq.y - S.tile_start) * 32u + sg * 8u + rr;
    if (row >= S.nrows) return;
    const uint T = min(args.T, 8u);
    if (T == 0u) return;

    const uint K = S.K;
    const uint nsplit = max(args.pad0, 1u);
    const uint sp = tgq.x;
    const uint nb_tot = K / 256u;
    const uint sb_per = nb_tot / nsplit;
    const uint sb_beg = sp * sb_per;
    const uint sb_end = (sp + 1u == nsplit) ? nb_tot : (sb_beg + sb_per);

    device const uchar * rowp = (S.wsrc ? PB : W) + (ulong(S.w_hi) << 32 | S.w_lo) + (ulong) row * S.row_bytes;
    device const half * X = (device const half *) (A + S.xh_off);
    const ulong out_base = (ulong) S.out_off + (ulong) sp * (ulong) T * (ulong) S.ldo;

    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;

    if (S.wtype == 12u) {
        device const block_q4_K * b = (device const block_q4_K *) rowp + sb_beg;
        const uint qs_off = sub * 32u;
        #define G4L_LOAD_SB \
            const float hd = float(b->d), hm = float(b->dmin); \
            const uint3 sc3 = *(device const packed_uint3 *) b->scales; \
            uint sc0, mn0, sc1, mn1; \
            if (sub < 2u) { \
                const uint sh0 = sub * 16u; \
                sc0 = (sc3.x >> sh0) & 63u;        mn0 = (sc3.y >> sh0) & 63u; \
                sc1 = (sc3.x >> (sh0 + 8u)) & 63u; mn1 = (sc3.y >> (sh0 + 8u)) & 63u; \
            } else { \
                const uint sh0 = (sub - 2u) * 16u; \
                const uint hi0 = (sc3.z >> sh0) & 0xFFu; \
                const uint hi1 = (sc3.z >> (sh0 + 8u)) & 0xFFu; \
                sc0 = (hi0 & 0xFu) | (((sc3.x >> (sh0 + 6u)) & 3u) << 4); \
                mn0 = (hi0 >> 4)   | (((sc3.y >> (sh0 + 6u)) & 3u) << 4); \
                sc1 = (hi1 & 0xFu) | (((sc3.x >> (sh0 + 14u)) & 3u) << 4); \
                mn1 = (hi1 >> 4)   | (((sc3.y >> (sh0 + 14u)) & 3u) << 4); \
            } \
            const float df0 = hd * float(sc0), mf0 = hm * float(mn0); \
            const float df1 = hd * float(sc1), mf1 = hm * float(mn1); \
            const uint4 qa = *(device const uint4 *) (b->qs + qs_off); \
            const uint4 qb = *(device const uint4 *) (b->qs + qs_off + 16u); \
            const uchar4 l0 = as_type<uchar4>(qa.x & 0x0F0F0F0Fu), l1 = as_type<uchar4>(qa.y & 0x0F0F0F0Fu); \
            const uchar4 l2 = as_type<uchar4>(qa.z & 0x0F0F0F0Fu), l3 = as_type<uchar4>(qa.w & 0x0F0F0F0Fu); \
            const uchar4 l4 = as_type<uchar4>(qb.x & 0x0F0F0F0Fu), l5 = as_type<uchar4>(qb.y & 0x0F0F0F0Fu); \
            const uchar4 l6 = as_type<uchar4>(qb.z & 0x0F0F0F0Fu), l7 = as_type<uchar4>(qb.w & 0x0F0F0F0Fu); \
            const uchar4 h0 = as_type<uchar4>((qa.x >> 4) & 0x0F0F0F0Fu), h1 = as_type<uchar4>((qa.y >> 4) & 0x0F0F0F0Fu); \
            const uchar4 h2 = as_type<uchar4>((qa.z >> 4) & 0x0F0F0F0Fu), h3 = as_type<uchar4>((qa.w >> 4) & 0x0F0F0F0Fu); \
            const uchar4 h4 = as_type<uchar4>((qb.x >> 4) & 0x0F0F0F0Fu), h5 = as_type<uchar4>((qb.y >> 4) & 0x0F0F0F0Fu); \
            const uchar4 h6 = as_type<uchar4>((qb.z >> 4) & 0x0F0F0F0Fu), h7 = as_type<uchar4>((qb.w >> 4) & 0x0F0F0F0Fu); \
            const uint xoff = ib * 256u + sub * 64u

        if (T == 1u) {
            for (uint ib = sb_beg; ib < sb_end; ib++, b++) { G4L_LOAD_SB; G4L_Q4_ACC(0u, s0); }
        } else if (T == 2u) {
            for (uint ib = sb_beg; ib < sb_end; ib++, b++) { G4L_LOAD_SB; G4L_Q4_ACC(0u, s0); G4L_Q4_ACC(1u, s1); }
        } else if (T == 3u) {
            for (uint ib = sb_beg; ib < sb_end; ib++, b++) { G4L_LOAD_SB; G4L_Q4_ACC(0u, s0); G4L_Q4_ACC(1u, s1); G4L_Q4_ACC(2u, s2); }
        } else if (T == 4u) {
            for (uint ib = sb_beg; ib < sb_end; ib++, b++) { G4L_LOAD_SB; G4L_Q4_ACC(0u, s0); G4L_Q4_ACC(1u, s1); G4L_Q4_ACC(2u, s2); G4L_Q4_ACC(3u, s3); }
        } else {
            const uint t5 = min(5u, T - 1u), t6 = min(6u, T - 1u), t7 = min(7u, T - 1u);
            for (uint ib = sb_beg; ib < sb_end; ib++, b++) {
                G4L_LOAD_SB;
                G4L_Q4_ACC(0u, s0); G4L_Q4_ACC(1u, s1); G4L_Q4_ACC(2u, s2); G4L_Q4_ACC(3u, s3);
                G4L_Q4_ACC(4u, s4); G4L_Q4_ACC(t5, s5); G4L_Q4_ACC(t6, s6); G4L_Q4_ACC(t7, s7);
            }
        }
        #undef G4L_LOAD_SB
    } else if (S.wtype == 14u) {
        device const block_q6_K * b = (device const block_q6_K *) rowp + sb_beg;
        const uint n = sub >> 1;
        const uint g0 = (sub & 1u) * 2u;
        const uint sh4 = (g0 >> 1) * 4u;
        const uint sh2_0 = g0 * 2u, sh2_1 = (g0 + 1u) * 2u;
        for (uint ib = sb_beg; ib < sb_end; ib++, b++) {
            const float bd = float(b->d);
            device const uchar * q1 = b->ql + 64u * n;
            device const uchar * q2 = q1 + 32u;
            device const uchar * qh = b->qh + 32u * n;
            for (uint half16 = 0u; half16 < 2u; half16++) {
                const float df0 = bd * float(b->scales[8u * n + 2u * g0 + half16]);
                const float df1 = bd * float(b->scales[8u * n + 2u * (g0 + 1u) + half16]);
                const uint lo = half16 * 16u;
                char4 wa[4], wb[4];
                for (uint c = 0u; c < 4u; c++) {
                    const uint i0 = lo + c * 4u;
                    const uchar4 l1 = uchar4(*(device const packed_uchar4 *) (q1 + i0));
                    const uchar4 l2 = uchar4(*(device const packed_uchar4 *) (q2 + i0));
                    const uchar4 hh = uchar4(*(device const packed_uchar4 *) (qh + i0));
                    wa[c] = char4(int4(((uint4(l1) >> sh4) & 0xFu) | (((uint4(hh) >> sh2_0) & 3u) << 4)) - 32);
                    wb[c] = char4(int4(((uint4(l2) >> sh4) & 0xFu) | (((uint4(hh) >> sh2_1) & 3u) << 4)) - 32);
                }
                const uint xoff0 = ib * 256u + 128u * n + 32u * g0 + lo;
                const uint xoff1 = xoff0 + 32u;
                #define G6_ACC(ti, sf) do { \
                    device const half4 * xp0 = (device const half4 *) (X + (ulong) (ti) * K + xoff0); \
                    device const half4 * xp1 = (device const half4 *) (X + (ulong) (ti) * K + xoff1); \
                    const float d0 = dot(float4(xp0[0]), float4(wa[0])) + dot(float4(xp0[1]), float4(wa[1])) \
                                   + dot(float4(xp0[2]), float4(wa[2])) + dot(float4(xp0[3]), float4(wa[3])); \
                    const float d1 = dot(float4(xp1[0]), float4(wb[0])) + dot(float4(xp1[1]), float4(wb[1])) \
                                   + dot(float4(xp1[2]), float4(wb[2])) + dot(float4(xp1[3]), float4(wb[3])); \
                    (sf) += d0 * df0 + d1 * df1; \
                } while (0)
                G6_ACC(0u, s0);
                if (T > 1u) G6_ACC(1u, s1);
                if (T > 2u) G6_ACC(2u, s2);
                if (T > 3u) G6_ACC(3u, s3);
                if (T > 4u) G6_ACC(4u, s4);
                if (T > 5u) G6_ACC(5u, s5);
                if (T > 6u) G6_ACC(6u, s6);
                if (T > 7u) G6_ACC(7u, s7);
                #undef G6_ACC
            }
        }
    } else if (S.wtype == 8u) {
        const uint nb_q8 = K / 32u;
        const uint b_per = nb_q8 / nsplit;
        const uint b_beg = sp * b_per;
        const uint b_end = (sp + 1u == nsplit) ? nb_q8 : (b_beg + b_per);
        for (uint ib = b_beg + sub; ib < b_end; ib += 4u) {
            device const block_q8_0 * bq = (device const block_q8_0 *) rowp + ib;
            const float d = float(bq->d);
            device const packed_char4 * q = (device const packed_char4 *) bq->qs;
            const char4 qv0 = char4(q[0]), qv1 = char4(q[1]), qv2 = char4(q[2]), qv3 = char4(q[3]);
            const char4 qv4 = char4(q[4]), qv5 = char4(q[5]), qv6 = char4(q[6]), qv7 = char4(q[7]);
            #define GQ8_ACC(ti, sf) do { \
                device const half4 * xp = (device const half4 *) (X + (ulong) (ti) * K + (ulong) ib * 32ul); \
                const float s = ((dot(float4(xp[0]), float4(qv0)) + dot(float4(xp[1]), float4(qv1))) \
                              +  (dot(float4(xp[2]), float4(qv2)) + dot(float4(xp[3]), float4(qv3)))) \
                              + ((dot(float4(xp[4]), float4(qv4)) + dot(float4(xp[5]), float4(qv5))) \
                              +  (dot(float4(xp[6]), float4(qv6)) + dot(float4(xp[7]), float4(qv7)))); \
                (sf) = precise::fma(s, d, (sf)); \
            } while (0)
            GQ8_ACC(0u, s0);
            if (T > 1u) GQ8_ACC(1u, s1);
            if (T > 2u) GQ8_ACC(2u, s2);
            if (T > 3u) GQ8_ACC(3u, s3);
            if (T > 4u) GQ8_ACC(4u, s4);
            if (T > 5u) GQ8_ACC(5u, s5);
            if (T > 6u) GQ8_ACC(6u, s6);
            if (T > 7u) GQ8_ACC(7u, s7);
            #undef GQ8_ACC
        }
    } else if (S.wtype == 30u) {
        device const ushort * wp = (device const ushort *) rowp;
        const uint k_beg = sb_beg * 256u, k_end = sb_end * 256u;
        for (uint k = k_beg + sub * 8u; k < k_end; k += 32u) {
            const ushort4 a4 = *(device const ushort4 *) (wp + k);
            const ushort4 b4 = *(device const ushort4 *) (wp + k + 4u);
            const float4 wa = float4(bf16f(a4.x), bf16f(a4.y), bf16f(a4.z), bf16f(a4.w));
            const float4 wb = float4(bf16f(b4.x), bf16f(b4.y), bf16f(b4.z), bf16f(b4.w));
            #define GBF_ACC(ti, sf) do { device const half * xt = X + (ulong) (ti) * K + k; (sf) += dot(wa, float4(*(device const half4 *) xt)) + dot(wb, float4(*(device const half4 *) (xt + 4u))); } while (0)
            GBF_ACC(0u, s0);
            if (T > 1u) GBF_ACC(1u, s1);
            if (T > 2u) GBF_ACC(2u, s2);
            if (T > 3u) GBF_ACC(3u, s3);
            if (T > 4u) GBF_ACC(4u, s4);
            if (T > 5u) GBF_ACC(5u, s5);
            if (T > 6u) GBF_ACC(6u, s6);
            if (T > 7u) GBF_ACC(7u, s7);
            #undef GBF_ACC
        }
    }

    G4L_STORE(0u, s0);
    if (T > 1u) G4L_STORE(1u, s1);
    if (T > 2u) G4L_STORE(2u, s2);
    if (T > 3u) G4L_STORE(3u, s3);
    if (T > 4u) G4L_STORE(4u, s4);
    if (T > 5u) G4L_STORE(5u, s5);
    if (T > 6u) G4L_STORE(6u, s6);
    if (T > 7u) G4L_STORE(7u, s7);
}
#undef G4L_Q4_ACC
#undef G4L_STORE

// ============================================================================================================
// 13. Fused Router (128x2304 BF16) + Top-8 Selection + Bucketed Tile Route (1 dispatch, 0 barriers!)
//     Grid: (32, 1, 1), TG = 128 (4 SGs x 1 router row/SG = all 128 experts; last_tg runs topk_route!).
// ============================================================================================================
struct RouterTopkRouteArgs {
    uint w_off, xh_off, logits_off, bias_off;
    uint sel_off, T, perm_off, inv_off;
    uint aw_off, ind_off, tiles_off, gu_y;
    uint dn_y, ctr, pad0, pad1;
    float wscale; uint mode, pad3, pad4;
};

// mode 0: fused (the last threadgroup routes). It reads the router logits that the other threadgroups stored with plain
//         device writes, which MSL only makes visible for coherent(device) memory: fine on M5 (Apple10), stale on
//         Apple7-9 (as with k_mv post=1), giving non-deterministic expert choices.
// mode 1: router logits only (all 32 threadgroups). mode 2: routing only (threadgroup 0, logits from the mode-1 dispatch).
kernel void k_router_topk_route_verify(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                                       constant RouterTopkRouteArgs & a [[buffer(5)]],
                                       device atomic_uint * CTR [[buffer(8)]],
                                       uint tg [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint T = min(a.T, (uint) VER_MAX_T);
    if (a.mode == 2u && tg != 0u) return;
    if (a.mode != 2u) {
    const uint row = tg * 4u + sg;
    device const ushort * wp = (device const ushort *) (PB + a.w_off) + (ulong) row * E;
    device const half * X = (device const half *) (A + a.xh_off);

    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    const uint t1 = min(1u, T - 1u), t2 = min(2u, T - 1u), t3 = min(3u, T - 1u);
    const uint t4 = min(4u, T - 1u), t5 = min(5u, T - 1u), t6 = min(6u, T - 1u), t7 = min(7u, T - 1u);
    if (T <= 4u) {
        for (uint k = lane * 8u; k < E; k += 256u) {
            const ushort4 a4 = *(device const ushort4 *) (wp + k);
            const ushort4 b4 = *(device const ushort4 *) (wp + k + 4u);
            const float4 wa = float4(bf16f(a4.x), bf16f(a4.y), bf16f(a4.z), bf16f(a4.w));
            const float4 wb = float4(bf16f(b4.x), bf16f(b4.y), bf16f(b4.z), bf16f(b4.w));
            #define RT_ACC(ti, sf) do { device const half * xt = X + (ulong) (ti) * E + k; (sf) += dot(wa, float4(*(device const half4 *) xt)) + dot(wb, float4(*(device const half4 *) (xt + 4u))); } while (0)
            RT_ACC(0u, s0); if (T > 1u) RT_ACC(t1, s1); if (T > 2u) RT_ACC(t2, s2); if (T > 3u) RT_ACC(t3, s3);
            #undef RT_ACC
        }
    } else {
        for (uint k = lane * 8u; k < E; k += 256u) {
            const ushort4 a4 = *(device const ushort4 *) (wp + k);
            const ushort4 b4 = *(device const ushort4 *) (wp + k + 4u);
            const float4 wa = float4(bf16f(a4.x), bf16f(a4.y), bf16f(a4.z), bf16f(a4.w));
            const float4 wb = float4(bf16f(b4.x), bf16f(b4.y), bf16f(b4.z), bf16f(b4.w));
            #define RT_ACC(ti, sf) do { device const half * xt = X + (ulong) (ti) * E + k; (sf) += dot(wa, float4(*(device const half4 *) xt)) + dot(wb, float4(*(device const half4 *) (xt + 4u))); } while (0)
            RT_ACC(0u, s0); RT_ACC(1u, s1); RT_ACC(2u, s2); RT_ACC(3u, s3);
            RT_ACC(t4, s4); RT_ACC(t5, s5); RT_ACC(t6, s6); RT_ACC(t7, s7);
            #undef RT_ACC
        }
    }
    #define RT_ST(ti, sf) do { const float y = simd_sum(sf); if (lane == 0 && (ti) < T) A[a.logits_off + (ulong) (ti) * NEXP + row] = y; } while (0)
    RT_ST(0u, s0); RT_ST(1u, s1); RT_ST(2u, s2); RT_ST(3u, s3);
    if (T > 4u) { RT_ST(4u, s4); RT_ST(5u, s5); RT_ST(6u, s6); RT_ST(7u, s7); }
    #undef RT_ST
    }   // mode != 2
    if (a.mode == 1u) return;

    threadgroup uint flag;
    if (a.mode == 0u && !last_tg(CTR + a.ctr, 32u, tid, &flag)) return;

    threadgroup atomic_uint cnt[NEXP];
    threadgroup uint off[NEXP], toff[NEXP];
    threadgroup uchar sel_e[64];
    threadgroup float sel_w[64];
    threadgroup float exp_score[NEXP];
    threadgroup uchar exp_keep[NEXP];
    threadgroup float tok_wsum_ref[VER_MAX_T];

    atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Optional MoE verify pruning / batch-shared budget packed in a.pad0 (0 == 100% lossless exact Top-8!)
    // Optional decoupled k1/k2 renormalization packed in a.pad1 (Chen & Yao 2026, arXiv:2609.04575):
    //   pad1[7:0]  = renorm_k2 (0 or 8 -> Top-8 ref mass; 9..16 -> Top-k2 ref mass)
    //   pad1[15:8] = renorm_damp_pct (0 -> legacy local renorm; 1..100 -> geometric blend toward ref mass)
    const uint moe_topk = a.pad0 & 0xFFu;
    const uint moe_budget = (a.pad0 >> 8) & 0xFFu;
    const uint moe_pin_k = (a.pad0 >> 16) & 0xFFu;
    const uint moe_mass_pct = (a.pad0 >> 24) & 0xFFu;
    const uint k_cap = (moe_topk > 0u) ? min(moe_topk, (uint) TOPK) : (uint) TOPK;
    const uint renorm_k2 = a.pad1 & 0xFFu;
    const uint renorm_damp_pct = (a.pad1 >> 8) & 0xFFu;
    const float renorm_alpha = min(float(renorm_damp_pct) * 0.01f, 1.0f);
    const int k_ref_end = (renorm_damp_pct > 0u && renorm_k2 > (uint) TOPK) ? (int) min(renorm_k2, 16u) : TOPK;

    device const float * bias = (device const float *) (PB + a.bias_off);
    for (uint tok = sg; tok < T; tok += 4u) {
        device const float * lg = A + a.logits_off + (ulong) tok * NEXP;
        float pr[4], sel[4];
        for (int i = 0; i < 4; i++) {
            const int e = lane * 4 + i;
            pr[i] = sigm(lg[e]);
            sel[i] = pr[i] + bias[e];
        }
        float wsum = 0.0f, myw = 0.0f;
        int myid = 0;
        for (int k = 0; k < TOPK; k++) {
            float bv = sel[0]; int bi = 0;
            for (int i = 1; i < 4; i++) if (sel[i] > bv) { bv = sel[i]; bi = i; }
            const float mv = simd_max(bv);
            const int win = simd_min((bv == mv) ? (int) (lane * 4 + bi) : (1 << 20));
            const float pw = simd_shuffle(pr[win % 4], (ushort) (win / 4));
            if ((int) (lane * 4 + bi) == win) sel[bi] = -INFINITY;
            if (lane == (ushort) k) { myid = win; myw = pw; }
            wsum += pw;
        }
        float wsum_ref = wsum;
        for (int k = TOPK; k < k_ref_end; k++) {
            float bv = sel[0]; int bi = 0;
            for (int i = 1; i < 4; i++) if (sel[i] > bv) { bv = sel[i]; bi = i; }
            const float mv = simd_max(bv);
            const int win = simd_min((bv == mv) ? (int) (lane * 4 + bi) : (1 << 20));
            const float pw = simd_shuffle(pr[win % 4], (ushort) (win / 4));
            if ((int) (lane * 4 + bi) == win) sel[bi] = -INFINITY;
            wsum_ref += pw;
        }
        if (lane == 0u) tok_wsum_ref[tok] = wsum_ref / (wsum + 1e-20f);
        if (a.pad0 == 0u) {
            if (lane < TOPK) {
                const float w = myw / (wsum + 1e-20f) * a.wscale;
                A[a.sel_off + tok * 16u + lane] = (float) myid;
                A[a.sel_off + tok * 16u + TOPK + lane] = w;
                sel_e[tok * TOPK + lane] = (uchar) myid;
                sel_w[tok * TOPK + lane] = w;
                atomic_fetch_add_explicit(&cnt[myid], 1u, memory_order_relaxed);
            }
        } else {
            bool kept = (lane < k_cap);
            if (moe_mass_pct > 0u) {
                const uint min_k = (moe_pin_k > 0u) ? min(moe_pin_k, k_cap) : min(4u, k_cap);
                const float cum = simd_prefix_inclusive_sum(lane < k_cap ? myw : 0.0f);
                const float thr = (float(moe_mass_pct) * 0.01f) * wsum;
                kept = (lane < k_cap) && (lane < min_k || (cum - myw) < thr);
            }
            const float wsum_eff = simd_sum(kept ? myw : 0.0f);
            const float wsum_denom = (renorm_damp_pct > 0u && wsum_eff > 1e-20f)
                ? (pow(wsum_eff, 1.0f - renorm_alpha) * pow(max(wsum_ref, wsum_eff), renorm_alpha))
                : wsum_eff;
            if (lane < TOPK) {
                const float w = kept ? (myw / (wsum_denom + 1e-20f) * a.wscale) : 0.0f;
                A[a.sel_off + tok * 16u + lane] = kept ? (float) myid : -1.0f;
                A[a.sel_off + tok * 16u + TOPK + lane] = w;
                sel_e[tok * TOPK + lane] = kept ? (uchar) myid : 0xFFu;
                sel_w[tok * TOPK + lane] = (moe_budget > 0u && kept) ? (myw / (wsum + 1e-20f)) : w;
                if (kept && moe_budget == 0u) {
                    atomic_fetch_add_explicit(&cnt[myid], 1u, memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n = T * TOPK;
    if (moe_budget > 0u) {
        const uint pin_k = (moe_pin_k > 0u) ? min(moe_pin_k, (uint) TOPK) : 3u;
        const uint root_pin = (a.pad1 >> 16) & 0xFFu;
        float sc = 0.0f;
        uint best_rank = 99u;
        uint first_r0_tok = 99u;
        uint best_root_rank = 99u;
        uint best_t1_rank = 99u;
        for (uint i = 0u; i < n; i++) {
            if ((uint) sel_e[i] == tid) {
                const uint ti = i / TOPK;
                const uint rk = i % TOPK;
                const float tw = (root_pin > 0u)
                    ? ((ti == 0u) ? 1.0f : ((ti == 1u) ? 0.55f : ((ti == 2u) ? 0.30f : ((ti == 3u) ? 0.16f : 0.10f))))
                    : 1.0f;
                sc += sel_w[i] * tw;
                best_rank = min(best_rank, rk);
                if (rk == 0u) first_r0_tok = min(first_r0_tok, ti);
                if (ti == 0u) best_root_rank = min(best_root_rank, rk);
                if (ti == 1u) best_t1_rank = min(best_t1_rank, rk);
            }
        }
        float tier = 0.0f;
        if (sc > 0.0f) {
            if (root_pin > 0u) {
                // Safe-PREFIX:
                // 1) Guarantee rank-0 top expert for EVERY token (zero zero-expert starvation, even at rp=8 or trees!)
                // 2) Protect Token 0 (guaranteed prefix) top-root_pin experts
                // 3) Protect Token 1 top-pin_k experts
                // 4) Fill remaining budget by survival-probability-weighted MoE mass
                if (best_rank == 0u) {
                    tier = 80000.0f - float(first_r0_tok) * 100.0f;
                } else if (best_root_rank < root_pin) {
                    tier = 50000.0f - float(best_root_rank) * 100.0f;
                } else if (best_t1_rank < pin_k) {
                    tier = 5000.0f - float(best_t1_rank) * 100.0f;
                }
            } else {
                if (best_rank == 0u) tier = 10000.0f;
                else if (best_rank == 1u && pin_k >= 2u) tier = 2000.0f;
                else if (best_rank == 2u && pin_k >= 3u) tier = 500.0f;
                else if (best_rank < pin_k) tier = 100.0f;
            }
        }
        exp_score[tid] = (sc > 0.0f) ? (tier + sc) : -1.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float my_sc = exp_score[tid];
        uint r = 0u;
        if (my_sc > 0.0f) {
            for (uint j = 0u; j < NEXP; j++) {
                const float os = exp_score[j];
                if (os > my_sc || (os == my_sc && j < tid)) r++;
            }
        }
        exp_keep[tid] = (my_sc > 0.0f && r < moe_budget) ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tok = sg; tok < T; tok += 4u) {
            uint e_id = 0xFFu;
            float w_v = 0.0f;
            if (lane < TOPK) {
                e_id = (uint) sel_e[tok * TOPK + lane];
                if (e_id < NEXP && exp_keep[e_id] != 0u) w_v = sel_w[tok * TOPK + lane];
                else e_id = 0xFFu;
            }
            const float wsum_kept = simd_sum(w_v);
            const float wref_norm = tok_wsum_ref[tok];
            const float denom = (renorm_damp_pct > 0u && wsum_kept > 1e-20f)
                ? (pow(wsum_kept, 1.0f - renorm_alpha) * pow(max(wref_norm, wsum_kept), renorm_alpha))
                : wsum_kept;
            if (lane < TOPK) {
                if (e_id < NEXP && wsum_kept > 1e-20f) {
                    const float wn = w_v * (a.wscale / (denom + 1e-20f));
                    sel_e[tok * TOPK + lane] = (uchar) e_id;
                    sel_w[tok * TOPK + lane] = wn;
                    atomic_fetch_add_explicit(&cnt[e_id], 1u, memory_order_relaxed);
                } else {
                    sel_e[tok * TOPK + lane] = 0xFFu;
                    sel_w[tok * TOPK + lane] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        uint s = 0u, ts = 0u;
        for (int e = 0; e < NEXP; e++) {
            const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            off[e] = s; s += c;
            toff[e] = ts;
            if (c > 0u) ts += 1u;
        }
        device uint * ind = (device uint *) (A + a.ind_off);
        ind[0] = ts; ind[1] = a.gu_y; ind[2] = 1u; ind[3] = ts;
        ind[12] = ts; ind[13] = a.dn_y; ind[14] = 1u; ind[15] = ts;
    }
    device uint * inv = (device uint *) (A + a.inv_off);
    for (uint i = tid; i < n; i += 128u) inv[i] = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    const uint c = atomic_load_explicit(&cnt[tid], memory_order_relaxed);
    if (c > 0u) {
        device uint * perm = (device uint *) (A + a.perm_off);
        uint slot = off[tid];
        for (uint i = 0u; i < n; i++) {
            if ((uint) sel_e[i] == tid) {
                perm[slot] = i / TOPK;
                inv[i] = slot;
                A[a.aw_off + slot] = sel_w[i];
                slot++;
            }
        }
        device uint * tt = (device uint *) (A + a.tiles_off) + toff[tid] * 4u;
        tt[0] = tid; tt[1] = off[tid]; tt[2] = c; tt[3] = 0u;
    }
}

// ============================================================================================================
// 14. 2-SG (64-thread) Software-Pipelined 2x-MLP Unified Register-Direct MoE (0.000000 bit-exact invariant!)
//     - k_moe_u_gu_p: Grid = (tiles, FF/8), TG = 64. Overlaps super-block (ib+1) DRAM load with (ib) FP32 dots!
//     - k_moe_u_dn_p: Grid = (tiles, E/16), TG = 64. Overlaps block (ib+4) DRAM load with (ib) unpack + dots!
// ============================================================================================================
#define UGUP_PRELOAD(ptr, hd_o, hm_o, sc3_o, qa_o, qb_o) \
    hd_o = float((ptr)->d); hm_o = float((ptr)->dmin); \
    sc3_o = *(device const packed_uint3 *) (ptr)->scales; \
    qa_o = *(device const uint4 *) ((ptr)->qs + qs_off); \
    qb_o = *(device const uint4 *) ((ptr)->qs + qs_off + 16u)

#define UGUP_UNPACK(hd_i, hm_i, sc3_i, qa_i, qb_i) \
    uint sc0, mn0, sc1, mn1; \
    if (sub < 2u) { \
        const uint sh0 = sub * 16u; \
        sc0 = (sc3_i.x >> sh0) & 63u;        mn0 = (sc3_i.y >> sh0) & 63u; \
        sc1 = (sc3_i.x >> (sh0 + 8u)) & 63u; mn1 = (sc3_i.y >> (sh0 + 8u)) & 63u; \
    } else { \
        const uint sh0 = (sub - 2u) * 16u; \
        const uint hi0 = (sc3_i.z >> sh0) & 0xFFu; \
        const uint hi1 = (sc3_i.z >> (sh0 + 8u)) & 0xFFu; \
        sc0 = (hi0 & 0xFu) | (((sc3_i.x >> (sh0 + 6u)) & 3u) << 4); \
        mn0 = (hi0 >> 4)   | (((sc3_i.y >> (sh0 + 6u)) & 3u) << 4); \
        sc1 = (hi1 & 0xFu) | (((sc3_i.x >> (sh0 + 14u)) & 3u) << 4); \
        mn1 = (hi1 >> 4)   | (((sc3_i.y >> (sh0 + 14u)) & 3u) << 4); \
    } \
    const float df0 = hd_i * float(sc0), mf0 = hm_i * float(mn0); \
    const float df1 = hd_i * float(sc1), mf1 = hm_i * float(mn1); \
    const uchar4 l0 = as_type<uchar4>(qa_i.x & 0x0F0F0F0Fu), l1 = as_type<uchar4>(qa_i.y & 0x0F0F0F0Fu); \
    const uchar4 l2 = as_type<uchar4>(qa_i.z & 0x0F0F0F0Fu), l3 = as_type<uchar4>(qa_i.w & 0x0F0F0F0Fu); \
    const uchar4 l4 = as_type<uchar4>(qb_i.x & 0x0F0F0F0Fu), l5 = as_type<uchar4>(qb_i.y & 0x0F0F0F0Fu); \
    const uchar4 l6 = as_type<uchar4>(qb_i.z & 0x0F0F0F0Fu), l7 = as_type<uchar4>(qb_i.w & 0x0F0F0F0Fu); \
    const uchar4 h0 = as_type<uchar4>((qa_i.x >> 4) & 0x0F0F0F0Fu), h1 = as_type<uchar4>((qa_i.y >> 4) & 0x0F0F0F0Fu); \
    const uchar4 h2 = as_type<uchar4>((qa_i.z >> 4) & 0x0F0F0F0Fu), h3 = as_type<uchar4>((qa_i.w >> 4) & 0x0F0F0F0Fu); \
    const uchar4 h4 = as_type<uchar4>((qb_i.x >> 4) & 0x0F0F0F0Fu), h5 = as_type<uchar4>((qb_i.y >> 4) & 0x0F0F0F0Fu); \
    const uchar4 h6 = as_type<uchar4>((qb_i.z >> 4) & 0x0F0F0F0Fu), h7 = as_type<uchar4>((qb_i.w >> 4) & 0x0F0F0F0Fu); \
    const uint xoff = ib * 256u + sub * 64u

#define UGUP_ACC(ti, acc_v) do { \
    device const half4 * xp = (device const half4 *) (X + (ulong) tok_id[(ti)] * (ulong) E + xoff); \
    const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]); \
    const float4 x4 = float4(xp[4]), x5 = float4(xp[5]), x6 = float4(xp[6]), x7 = float4(xp[7]); \
    const float slo = ((dot(x0, float4(l0)) + dot(x1, float4(l1))) + (dot(x2, float4(l2)) + dot(x3, float4(l3)))) \
                    + ((dot(x4, float4(l4)) + dot(x5, float4(l5))) + (dot(x6, float4(l6)) + dot(x7, float4(l7)))); \
    const float4 s4lo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7)); \
    const float sxlo = (s4lo.x + s4lo.y) + (s4lo.z + s4lo.w); \
    const float4 y0 = float4(xp[8]),  y1 = float4(xp[9]),  y2 = float4(xp[10]), y3 = float4(xp[11]); \
    const float4 y4 = float4(xp[12]), y5 = float4(xp[13]), y6 = float4(xp[14]), y7 = float4(xp[15]); \
    const float shi = ((dot(y0, float4(h0)) + dot(y1, float4(h1))) + (dot(y2, float4(h2)) + dot(y3, float4(h3)))) \
                    + ((dot(y4, float4(h4)) + dot(y5, float4(h5))) + (dot(y6, float4(h6)) + dot(y7, float4(h7)))); \
    const float4 s4hi = ((y0 + y1) + (y2 + y3)) + ((y4 + y5) + (y6 + y7)); \
    const float sxhi = (s4hi.x + s4hi.y) + (s4hi.z + s4hi.w); \
    (acc_v) = precise::fma(1.0f, fma(slo, df0, -sxlo * mf0) + fma(shi, df1, -sxhi * mf1), (acc_v)); \
} while (0)

#define UGUP_STORE(ti, acc_v) do { \
    float gv = (acc_v); \
    gv += simd_shuffle_xor(gv, 1); \
    gv += simd_shuffle_xor(gv, 2); \
    const float uv = simd_shuffle_xor(gv, 16); \
    if (sub == 0u && rr < 4u) { \
        const float su = a.lbeta > 0.0f ? a.lbeta * tanh(uv / a.lbeta) : uv; \
        const float o = (A[a.aw_off + as0 + (ti)] * a.beta) * tanh(gv / a.beta) / (1.0f + exp(-gv)) * su; \
        act[(ulong) (as0 + (ti)) * FF + row0 + rr] = half(o); \
    } \
} while (0)

kernel void k_moe_u_gu_p(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]],
                         constant MoeGemmHArgs & a [[buffer(5)]],
                         uint2 tgq [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    if (tgq.x >= ((device const uint *) (A + a.ntiles_off))[0]) return;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tgq.x * 4u;
    const uint e = tl[0], as0 = tl[1], cnt = min(tl[2], 8u);
    const uint row0 = (tgq.y * 2u + sg) * 4u;
    if (row0 >= FF || cnt == 0u) return;

    const uint rr = lane >> 2, sub = lane & 3u;
    const uint wrow = (rr < 4u) ? (row0 + rr) : (FF + row0 + (rr - 4u));
    const ulong ebase = (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    device const block_q4_K * b = (device const block_q4_K *) (W + ebase + (ulong) wrow * a.row_bytes);
    device const half * X = (device const half *) (A + a.xh_off);
    device const uint * perm = (device const uint *) (A + a.ldo);
    device half * act = (device half *) (A + a.out_off);

    uint tok_id[8];
    for (uint t = 0u; t < cnt; t++) tok_id[t] = perm[as0 + t];

    const uint nb = a.K / 256u;
    const uint qs_off = sub * 32u;

    if (cnt <= 4u) {
        float hd_c, hm_c, hd_n, hm_n;
        uint3 sc3_c, sc3_n;
        uint4 qa_c, qb_c, qa_n, qb_n;
        UGUP_PRELOAD(b, hd_c, hm_c, sc3_c, qa_c, qb_c);
        if (cnt == 1u) {
            float s0 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = 0u; ib < nb; ib++) {
                if (ib + 1u < nb) { UGUP_PRELOAD(b + ib + 1u, hd_n, hm_n, sc3_n, qa_n, qb_n); }
                UGUP_UNPACK(hd_c, hm_c, sc3_c, qa_c, qb_c);
                UGUP_ACC(0u, s0);
                hd_c = hd_n; hm_c = hm_n; sc3_c = sc3_n; qa_c = qa_n; qb_c = qb_n;
            }
            UGUP_STORE(0u, s0);
        } else if (cnt == 2u) {
            float s0 = 0.0f, s1 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = 0u; ib < nb; ib++) {
                if (ib + 1u < nb) { UGUP_PRELOAD(b + ib + 1u, hd_n, hm_n, sc3_n, qa_n, qb_n); }
                UGUP_UNPACK(hd_c, hm_c, sc3_c, qa_c, qb_c);
                UGUP_ACC(0u, s0); UGUP_ACC(1u, s1);
                hd_c = hd_n; hm_c = hm_n; sc3_c = sc3_n; qa_c = qa_n; qb_c = qb_n;
            }
            UGUP_STORE(0u, s0); UGUP_STORE(1u, s1);
        } else if (cnt == 3u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = 0u; ib < nb; ib++) {
                if (ib + 1u < nb) { UGUP_PRELOAD(b + ib + 1u, hd_n, hm_n, sc3_n, qa_n, qb_n); }
                UGUP_UNPACK(hd_c, hm_c, sc3_c, qa_c, qb_c);
                UGUP_ACC(0u, s0); UGUP_ACC(1u, s1); UGUP_ACC(2u, s2);
                hd_c = hd_n; hm_c = hm_n; sc3_c = sc3_n; qa_c = qa_n; qb_c = qb_n;
            }
            UGUP_STORE(0u, s0); UGUP_STORE(1u, s1); UGUP_STORE(2u, s2);
        } else {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = 0u; ib < nb; ib++) {
                if (ib + 1u < nb) { UGUP_PRELOAD(b + ib + 1u, hd_n, hm_n, sc3_n, qa_n, qb_n); }
                UGUP_UNPACK(hd_c, hm_c, sc3_c, qa_c, qb_c);
                UGUP_ACC(0u, s0); UGUP_ACC(1u, s1); UGUP_ACC(2u, s2); UGUP_ACC(3u, s3);
                hd_c = hd_n; hm_c = hm_n; sc3_c = sc3_n; qa_c = qa_n; qb_c = qb_n;
            }
            UGUP_STORE(0u, s0); UGUP_STORE(1u, s1); UGUP_STORE(2u, s2); UGUP_STORE(3u, s3);
        }
    } else {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        const uint t5 = min(5u, cnt - 1u), t6 = min(6u, cnt - 1u), t7 = min(7u, cnt - 1u);
        #pragma clang loop unroll(disable)
        for (uint ib = 0u; ib < nb; ib++, b++) {
            float hd_c, hm_c; uint3 sc3_c; uint4 qa_c, qb_c;
            UGUP_PRELOAD(b, hd_c, hm_c, sc3_c, qa_c, qb_c);
            UGUP_UNPACK(hd_c, hm_c, sc3_c, qa_c, qb_c);
            UGUP_ACC(0u, s0); UGUP_ACC(1u, s1); UGUP_ACC(2u, s2); UGUP_ACC(3u, s3);
            UGUP_ACC(4u, s4); UGUP_ACC(t5, s5); UGUP_ACC(t6, s6); UGUP_ACC(t7, s7);
        }
        UGUP_STORE(0u, s0); UGUP_STORE(1u, s1); UGUP_STORE(2u, s2); UGUP_STORE(3u, s3);
        UGUP_STORE(4u, s4);
        if (cnt > 5u) UGUP_STORE(5u, s5);
        if (cnt > 6u) UGUP_STORE(6u, s6);
        if (cnt > 7u) UGUP_STORE(7u, s7);
    }
}
#undef UGUP_PRELOAD
#undef UGUP_UNPACK
#undef UGUP_ACC
#undef UGUP_STORE

struct block_q4_0_ver {
    half d;
    uchar qs[16];
};

struct RepackDnQ4Args {
    uint src_lo, src_hi, dst_lo, dst_hi;
    uint n_blocks, src_type, flags, imat_off;
    uint gain_off, v_off, ae_rank, ae_eta_bits;
};

static inline float dn_rademacher(uint blk_in_row, uint idx) {
    uint h = (blk_in_row * 0x9e3779b9u) ^ (idx * 0x85ebca6bu);
    h ^= h >> 16;
    h *= 0x7feb352du;
    return ((h >> 31) != 0u) ? -1.0f : 1.0f;
}

// GPU on-load repack of Q8_0 / Q5_0 moe_down weights into compact 18B/32-weight Q4_0 blocks (~150-220 ms for all 24 layers!).
// flags: bit0 = 12-step MSE clipping over [-8,+7] + closed-form L2 refit,
//        bit1 = QuaRot block-32 Rademacher + normalized WHT32 before quant,
//        bit2 = imatrix diagonal weights H[FF] in buffer(2) (offset imat_off),
//        bit3 = per-row channel gain G[E] in buffer(3) (offset gain_off) folded into ob->d,
//        bit4 = AlphaEdit null-space projection W_dn <- (I - eta * V_safe V_safe^T) W_dn via V_SAFE(buf6) & Z(buf7).
kernel void k_repack_dn_to_q4(device const uchar * SRC [[buffer(0)]], device uchar * DST [[buffer(1)]],
                              device const float * IMAT [[buffer(2)]], device const float * ROW_GAIN [[buffer(3)]],
                              constant RepackDnQ4Args & a [[buffer(5)]],
                              device const float * V_SAFE [[buffer(6)]], device const float * AE_Z [[buffer(7)]],
                              uint bid [[thread_position_in_grid]]) {
    if (bid >= a.n_blocks) return;
    const ulong sbase = (ulong(a.src_hi) << 32) | ulong(a.src_lo);
    const ulong dbase = (ulong(a.dst_hi) << 32) | ulong(a.dst_lo);
    const uint nb_row = (uint) (FF / 32);
    const uint blk_in_row = bid % nb_row;
    const uint row_in_exp = (bid / nb_row) % (uint) E;
    const uint exp_id = bid / (nb_row * (uint) E);
    float w[32];
    if (a.src_type == 8u) {
        device const block_q8_0 * bq = (device const block_q8_0 *) (SRC + sbase) + bid;
        const float d = float(bq->d);
        for (int i = 0; i < 32; i++) w[i] = float(bq->qs[i]) * d;
    } else {
        device const block_q5_0 * bq = (device const block_q5_0 *) (SRC + sbase) + bid;
        const float d = float(bq->d);
        const uint qh = uint(((device const ushort *) bq->qh)[0]) | (uint(((device const ushort *) bq->qh)[1]) << 16);
        for (int j = 0; j < 16; j++) {
            const uchar b = bq->qs[j];
            const int q0 = int(b & 0xFu) | (int((qh >> j) & 1u) << 4);
            const int q1 = int(b >> 4)   | (int((qh >> (j + 16)) & 1u) << 4);
            w[j] = float(q0 - 16) * d;
            w[j + 16] = float(q1 - 16) * d;
        }
    }

    const bool use_mse = (a.flags & 1u) != 0u;
    const bool use_wht = (a.flags & 2u) != 0u;
    const bool use_imat = ((a.flags & 4u) != 0u) && !use_wht;
    const bool use_gain = (a.flags & 8u) != 0u;
    const bool use_ae = ((a.flags & 16u) != 0u) && (a.ae_rank > 0u);

    if (use_ae) {
        const float eta = as_type<float>(a.ae_eta_bits);
        const uint kbase = blk_in_row * 32u;
        for (uint r = 0u; r < a.ae_rank; r++) {
            const float vr = eta * V_SAFE[a.v_off + r * (uint) E + row_in_exp];
            const ulong zbase = ((ulong) exp_id * a.ae_rank + r) * (ulong) FF + kbase;
            for (int i = 0; i < 32; i++) {
                w[i] -= vr * AE_Z[zbase + (uint) i];
            }
        }
    }

    if (use_wht) {
        for (int i = 0; i < 32; i++) w[i] *= dn_rademacher(blk_in_row, (uint) i);
        for (int step = 1; step < 32; step <<= 1) {
            for (int i = 0; i < 32; i += (step << 1)) {
                for (int j = 0; j < step; j++) {
                    const float a0 = w[i + j], b0 = w[i + j + step];
                    w[i + j] = a0 + b0;
                    w[i + j + step] = a0 - b0;
                }
            }
        }
        for (int i = 0; i < 32; i++) w[i] *= 0.1767766953f;
    }

    float max_abs = 0.0f;
    for (int i = 0; i < 32; i++) max_abs = max(max_abs, fabs(w[i]));
    float d_out = max_abs / 7.0f;
    char q_best[32];

    if (!use_mse || max_abs <= 1e-20f) {
        const float inv_d = (d_out > 0.0f) ? (1.0f / d_out) : 0.0f;
        for (int i = 0; i < 32; i++) q_best[i] = (char) clamp((int) rint(w[i] * inv_d), -8, 7);
    } else {
        float h[32];
        if (use_imat) {
            const uint hbase = a.imat_off + blk_in_row * 32u;
            for (int i = 0; i < 32; i++) h[i] = max(IMAT[hbase + (uint) i], 1e-6f);
        } else {
            for (int i = 0; i < 32; i++) h[i] = 1.0f;
        }
        float best_err = INFINITY;
        float best_d = d_out;
        const float d_base = max_abs / 7.5f;
        for (int s = 0; s < 12; s++) {
            const float dc = d_base * (0.74f + 0.03f * float(s));
            const float inv = 1.0f / dc;
            float num = 0.0f, den = 0.0f;
            char qt[32];
            for (int i = 0; i < 32; i++) {
                const int qi = clamp((int) rint(w[i] * inv), -8, 7);
                qt[i] = (char) qi;
                const float hi = h[i];
                const float qf = float(qi);
                num = precise::fma(hi * w[i], qf, num);
                den = precise::fma(hi * qf, qf, den);
            }
            const float d_opt = (den > 1e-20f) ? max(num / den, 0.0f) : dc;
            float err = 0.0f;
            for (int i = 0; i < 32; i++) {
                const float diff = w[i] - d_opt * float(qt[i]);
                err = precise::fma(h[i] * diff, diff, err);
            }
            if (err < best_err) {
                best_err = err;
                best_d = d_opt;
                for (int i = 0; i < 32; i++) q_best[i] = qt[i];
            }
        }
        d_out = best_d;
    }

    if (use_gain) d_out *= ROW_GAIN[a.gain_off + row_in_exp];
    device block_q4_0_ver * ob = (device block_q4_0_ver *) (DST + dbase) + bid;
    ob->d = half(d_out);
    for (int j = 0; j < 16; j++) {
        const int q0 = int(q_best[j]) + 8;
        const int q1 = int(q_best[j + 16]) + 8;
        ob->qs[j] = (uchar) (q0 | (q1 << 4));
    }
}

struct Wht32ActArgs {
    uint xh_off, nrows, K, pad0;
};

// Online QuaRot block-32 Rademacher + normalized WHT32 on MoE intermediate activations acth[nrows, FF].
// Grid: (FF / 32, nrows, 1), TG = 32 (1 simdgroup per 32-element block, L1/L2 resident, ~2-3 us/layer!).
kernel void k_wht32_act(device float * A [[buffer(2)]],
                        constant Wht32ActArgs & a [[buffer(5)]],
                        uint2 tgp [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint blk = tgp.x, row = tgp.y;
    const uint nrows_eff = (a.pad0 != 0u) ? min(a.nrows, ((device const uint *) (A + a.pad0))[0]) : a.nrows;
    if (row >= nrows_eff) return;
    device half * X = (device half *) (A + a.xh_off);
    const ulong idx = (ulong) row * a.K + (ulong) blk * 32ul + lane;
    float v = float(X[idx]) * dn_rademacher(blk, lane);
    for (ushort stride = 1u; stride < 32u; stride <<= 1) {
        const float other = simd_shuffle_xor(v, stride);
        v = ((lane & stride) == 0u) ? (v + other) : (other - v);
    }
    X[idx] = half(v * 0.1767766953f);
}

#define UDNP_PRELOAD_Q4(ib_i, d_o, qa_o, qb_o) do { \
    device const block_q4_0_ver * bq = (device const block_q4_0_ver *) rowp + (ib_i); \
    d_o = float(bq->d); \
    qa_o = ushort4(((device const packed_ushort4 *) bq->qs)[0]); \
    qb_o = ushort4(((device const packed_ushort4 *) bq->qs)[1]); \
} while (0)

#define UDNP_UNPACK_Q4(qa_i, qb_i) \
    const uint4 vv = uint4(uint(qa_i.x) | (uint(qa_i.y) << 16), uint(qa_i.z) | (uint(qa_i.w) << 16), \
                           uint(qb_i.x) | (uint(qb_i.y) << 16), uint(qb_i.z) | (uint(qb_i.w) << 16)); \
    const char4 qv0 = char4(as_type<uchar4>(vv.x & 0x0F0F0F0Fu)) - char4(8); \
    const char4 qv1 = char4(as_type<uchar4>(vv.y & 0x0F0F0F0Fu)) - char4(8); \
    const char4 qv2 = char4(as_type<uchar4>(vv.z & 0x0F0F0F0Fu)) - char4(8); \
    const char4 qv3 = char4(as_type<uchar4>(vv.w & 0x0F0F0F0Fu)) - char4(8); \
    const char4 qv4 = char4(as_type<uchar4>((vv.x >> 4) & 0x0F0F0F0Fu)) - char4(8); \
    const char4 qv5 = char4(as_type<uchar4>((vv.y >> 4) & 0x0F0F0F0Fu)) - char4(8); \
    const char4 qv6 = char4(as_type<uchar4>((vv.z >> 4) & 0x0F0F0F0Fu)) - char4(8); \
    const char4 qv7 = char4(as_type<uchar4>((vv.w >> 4) & 0x0F0F0F0Fu)) - char4(8)

#define UDNP_PRELOAD_Q8(ib_i, d_o, u0_o, u1_o, u2_o, u3_o) do { \
    device const block_q8_0 * bq = (device const block_q8_0 *) rowp + (ib_i); \
    d_o = float(bq->d); \
    device const packed_ushort4 * q = (device const packed_ushort4 *) bq->qs; \
    u0_o = ushort4(q[0]); u1_o = ushort4(q[1]); u2_o = ushort4(q[2]); u3_o = ushort4(q[3]); \
} while (0)

#define UDNP_UNPACK_Q8(u0_i, u1_i, u2_i, u3_i) \
    const char4 qv0 = as_type<char4>(uint(u0_i.x) | (uint(u0_i.y) << 16)); \
    const char4 qv1 = as_type<char4>(uint(u0_i.z) | (uint(u0_i.w) << 16)); \
    const char4 qv2 = as_type<char4>(uint(u1_i.x) | (uint(u1_i.y) << 16)); \
    const char4 qv3 = as_type<char4>(uint(u1_i.z) | (uint(u1_i.w) << 16)); \
    const char4 qv4 = as_type<char4>(uint(u2_i.x) | (uint(u2_i.y) << 16)); \
    const char4 qv5 = as_type<char4>(uint(u2_i.z) | (uint(u2_i.w) << 16)); \
    const char4 qv6 = as_type<char4>(uint(u3_i.x) | (uint(u3_i.y) << 16)); \
    const char4 qv7 = as_type<char4>(uint(u3_i.z) | (uint(u3_i.w) << 16))

#define UDNP_PRELOAD_Q5(ib_i, d_o, qa_o, qb_o, hl_o, hh_o) do { \
    device const block_q5_0 * bq = (device const block_q5_0 *) rowp + (ib_i); \
    d_o = float(bq->d); \
    qa_o = ushort4(((device const packed_ushort4 *) bq->qs)[0]); \
    qb_o = ushort4(((device const packed_ushort4 *) bq->qs)[1]); \
    hl_o = ((device const ushort *) bq->qh)[0]; \
    hh_o = ((device const ushort *) bq->qh)[1]; \
} while (0)

#define UDNP_UNPACK_Q5(qa_i, qb_i, hl_i, hh_i) \
    const uint4 vv = uint4(uint(qa_i.x) | (uint(qa_i.y) << 16), uint(qa_i.z) | (uint(qa_i.w) << 16), \
                           uint(qb_i.x) | (uint(qb_i.y) << 16), uint(qb_i.z) | (uint(qb_i.w) << 16)); \
    uint h0, h1; \
    h0 = (((hl_i >>  0) & 0xFu) * 0x00204081u) & 0x01010101u; const char4 qv0 = as_type<char4>((vv.x & 0x0F0F0F0Fu) | ((0x01010101u - h0) * 0xF0u)); \
    h1 = (((hh_i >>  0) & 0xFu) * 0x00204081u) & 0x01010101u; const char4 qv4 = as_type<char4>(((vv.x >> 4) & 0x0F0F0F0Fu) | ((0x01010101u - h1) * 0xF0u)); \
    h0 = (((hl_i >>  4) & 0xFu) * 0x00204081u) & 0x01010101u; const char4 qv1 = as_type<char4>((vv.y & 0x0F0F0F0Fu) | ((0x01010101u - h0) * 0xF0u)); \
    h1 = (((hh_i >>  4) & 0xFu) * 0x00204081u) & 0x01010101u; const char4 qv5 = as_type<char4>(((vv.y >> 4) & 0x0F0F0F0Fu) | ((0x01010101u - h1) * 0xF0u)); \
    h0 = (((hl_i >>  8) & 0xFu) * 0x00204081u) & 0x01010101u; const char4 qv2 = as_type<char4>((vv.z & 0x0F0F0F0Fu) | ((0x01010101u - h0) * 0xF0u)); \
    h1 = (((hh_i >>  8) & 0xFu) * 0x00204081u) & 0x01010101u; const char4 qv6 = as_type<char4>(((vv.z >> 4) & 0x0F0F0F0Fu) | ((0x01010101u - h1) * 0xF0u)); \
    h0 = (((hl_i >> 12) & 0xFu) * 0x00204081u) & 0x01010101u; const char4 qv3 = as_type<char4>((vv.w & 0x0F0F0F0Fu) | ((0x01010101u - h0) * 0xF0u)); \
    h1 = (((hh_i >> 12) & 0xFu) * 0x00204081u) & 0x01010101u; const char4 qv7 = as_type<char4>(((vv.w >> 4) & 0x0F0F0F0Fu) | ((0x01010101u - h1) * 0xF0u))

#define UDNP_ACC(ti, d_val, sf) do { \
    device const half4 * xp = (device const half4 *) (X + (ulong) (as0 + (ti)) * a.K + (ulong) ib * 32ul); \
    const float s = ((dot(float4(xp[0]), float4(qv0)) + dot(float4(xp[1]), float4(qv1))) \
                  +  (dot(float4(xp[2]), float4(qv2)) + dot(float4(xp[3]), float4(qv3)))) \
                  + ((dot(float4(xp[4]), float4(qv4)) + dot(float4(xp[5]), float4(qv5))) \
                  +  (dot(float4(xp[6]), float4(qv6)) + dot(float4(xp[7]), float4(qv7)))); \
    (sf) = precise::fma(s, (d_val), (sf)); \
} while (0)

#define UDNP_STORE(ti, sf) do { \
    float y = (sf); \
    y += simd_shuffle_xor(y, 1); \
    y += simd_shuffle_xor(y, 2); \
    if (sub == 0u) yd[(ulong) (as0 + (ti)) * a.ldo + row] = half(y); \
} while (0)

kernel void k_moe_u_dn_p(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]],
                         constant MoeGemmHArgs & a [[buffer(5)]],
                         uint2 tgq [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    if (tgq.x >= ((device const uint *) (A + a.ntiles_off))[0]) return;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tgq.x * 4u;
    const uint e = tl[0], as0 = tl[1], cnt = min(tl[2], 8u);
    const uint rr = lane >> 2, sub = lane & 3u;
    const uint row = (tgq.y * 2u + sg) * 8u + rr;
    if (row >= a.nrows || cnt == 0u) return;

    const ulong ebase = (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    device const uchar * rowp = W + ebase + (ulong) row * a.row_bytes;
    device const half * X = (device const half *) (A + a.xh_off);
    device half * yd = (device half *) (A + a.out_off);
    const uint nb = a.K / 32u;

    if (a.wtype == 2u) {
        float d_c, d_n;
        ushort4 qa_c, qb_c, qa_n, qb_n;
        UDNP_PRELOAD_Q4(sub, d_c, qa_c, qb_c);
        if (cnt == 1u) {
            float s0 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = sub; ib < nb; ib += 4u) {
                if (ib + 4u < nb) { UDNP_PRELOAD_Q4(ib + 4u, d_n, qa_n, qb_n); }
                UDNP_UNPACK_Q4(qa_c, qb_c);
                UDNP_ACC(0u, d_c, s0);
                d_c = d_n; qa_c = qa_n; qb_c = qb_n;
            }
            UDNP_STORE(0u, s0);
        } else if (cnt == 2u) {
            float s0 = 0.0f, s1 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = sub; ib < nb; ib += 4u) {
                if (ib + 4u < nb) { UDNP_PRELOAD_Q4(ib + 4u, d_n, qa_n, qb_n); }
                UDNP_UNPACK_Q4(qa_c, qb_c);
                UDNP_ACC(0u, d_c, s0); UDNP_ACC(1u, d_c, s1);
                d_c = d_n; qa_c = qa_n; qb_c = qb_n;
            }
            UDNP_STORE(0u, s0); UDNP_STORE(1u, s1);
        } else if (cnt == 3u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = sub; ib < nb; ib += 4u) {
                if (ib + 4u < nb) { UDNP_PRELOAD_Q4(ib + 4u, d_n, qa_n, qb_n); }
                UDNP_UNPACK_Q4(qa_c, qb_c);
                UDNP_ACC(0u, d_c, s0); UDNP_ACC(1u, d_c, s1); UDNP_ACC(2u, d_c, s2);
                d_c = d_n; qa_c = qa_n; qb_c = qb_n;
            }
            UDNP_STORE(0u, s0); UDNP_STORE(1u, s1); UDNP_STORE(2u, s2);
        } else if (cnt == 4u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = sub; ib < nb; ib += 4u) {
                if (ib + 4u < nb) { UDNP_PRELOAD_Q4(ib + 4u, d_n, qa_n, qb_n); }
                UDNP_UNPACK_Q4(qa_c, qb_c);
                UDNP_ACC(0u, d_c, s0); UDNP_ACC(1u, d_c, s1); UDNP_ACC(2u, d_c, s2); UDNP_ACC(3u, d_c, s3);
                d_c = d_n; qa_c = qa_n; qb_c = qb_n;
            }
            UDNP_STORE(0u, s0); UDNP_STORE(1u, s1); UDNP_STORE(2u, s2); UDNP_STORE(3u, s3);
        } else {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            const uint t5 = min(5u, cnt - 1u), t6 = min(6u, cnt - 1u), t7 = min(7u, cnt - 1u);
            #pragma clang loop unroll(disable)
            for (uint ib = sub; ib < nb; ib += 4u) {
                if (ib + 4u < nb) { UDNP_PRELOAD_Q4(ib + 4u, d_n, qa_n, qb_n); }
                UDNP_UNPACK_Q4(qa_c, qb_c);
                UDNP_ACC(0u, d_c, s0); UDNP_ACC(1u, d_c, s1); UDNP_ACC(2u, d_c, s2); UDNP_ACC(3u, d_c, s3);
                UDNP_ACC(4u, d_c, s4); UDNP_ACC(t5, d_c, s5); UDNP_ACC(t6, d_c, s6); UDNP_ACC(t7, d_c, s7);
                d_c = d_n; qa_c = qa_n; qb_c = qb_n;
            }
            UDNP_STORE(0u, s0); UDNP_STORE(1u, s1); UDNP_STORE(2u, s2); UDNP_STORE(3u, s3);
            UDNP_STORE(4u, s4);
            if (cnt > 5u) UDNP_STORE(5u, s5);
            if (cnt > 6u) UDNP_STORE(6u, s6);
            if (cnt > 7u) UDNP_STORE(7u, s7);
        }
    } else if (a.wtype == 8u) {
        float d_c, d_n;
        ushort4 u0_c, u1_c, u2_c, u3_c, u0_n, u1_n, u2_n, u3_n;
        UDNP_PRELOAD_Q8(sub, d_c, u0_c, u1_c, u2_c, u3_c);
        if (cnt == 1u) {
            float s0 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = sub; ib < nb; ib += 4u) {
                if (ib + 4u < nb) { UDNP_PRELOAD_Q8(ib + 4u, d_n, u0_n, u1_n, u2_n, u3_n); }
                UDNP_UNPACK_Q8(u0_c, u1_c, u2_c, u3_c);
                UDNP_ACC(0u, d_c, s0);
                d_c = d_n; u0_c = u0_n; u1_c = u1_n; u2_c = u2_n; u3_c = u3_n;
            }
            UDNP_STORE(0u, s0);
        } else if (cnt == 2u) {
            float s0 = 0.0f, s1 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = sub; ib < nb; ib += 4u) {
                if (ib + 4u < nb) { UDNP_PRELOAD_Q8(ib + 4u, d_n, u0_n, u1_n, u2_n, u3_n); }
                UDNP_UNPACK_Q8(u0_c, u1_c, u2_c, u3_c);
                UDNP_ACC(0u, d_c, s0); UDNP_ACC(1u, d_c, s1);
                d_c = d_n; u0_c = u0_n; u1_c = u1_n; u2_c = u2_n; u3_c = u3_n;
            }
            UDNP_STORE(0u, s0); UDNP_STORE(1u, s1);
        } else if (cnt == 3u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = sub; ib < nb; ib += 4u) {
                if (ib + 4u < nb) { UDNP_PRELOAD_Q8(ib + 4u, d_n, u0_n, u1_n, u2_n, u3_n); }
                UDNP_UNPACK_Q8(u0_c, u1_c, u2_c, u3_c);
                UDNP_ACC(0u, d_c, s0); UDNP_ACC(1u, d_c, s1); UDNP_ACC(2u, d_c, s2);
                d_c = d_n; u0_c = u0_n; u1_c = u1_n; u2_c = u2_n; u3_c = u3_n;
            }
            UDNP_STORE(0u, s0); UDNP_STORE(1u, s1); UDNP_STORE(2u, s2);
        } else if (cnt == 4u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = sub; ib < nb; ib += 4u) {
                if (ib + 4u < nb) { UDNP_PRELOAD_Q8(ib + 4u, d_n, u0_n, u1_n, u2_n, u3_n); }
                UDNP_UNPACK_Q8(u0_c, u1_c, u2_c, u3_c);
                UDNP_ACC(0u, d_c, s0); UDNP_ACC(1u, d_c, s1); UDNP_ACC(2u, d_c, s2); UDNP_ACC(3u, d_c, s3);
                d_c = d_n; u0_c = u0_n; u1_c = u1_n; u2_c = u2_n; u3_c = u3_n;
            }
            UDNP_STORE(0u, s0); UDNP_STORE(1u, s1); UDNP_STORE(2u, s2); UDNP_STORE(3u, s3);
        } else {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            const uint t5 = min(5u, cnt - 1u), t6 = min(6u, cnt - 1u), t7 = min(7u, cnt - 1u);
            #pragma clang loop unroll(disable)
            for (uint ib = sub; ib < nb; ib += 4u) {
                if (ib + 4u < nb) { UDNP_PRELOAD_Q8(ib + 4u, d_n, u0_n, u1_n, u2_n, u3_n); }
                UDNP_UNPACK_Q8(u0_c, u1_c, u2_c, u3_c);
                UDNP_ACC(0u, d_c, s0); UDNP_ACC(1u, d_c, s1); UDNP_ACC(2u, d_c, s2); UDNP_ACC(3u, d_c, s3);
                UDNP_ACC(4u, d_c, s4); UDNP_ACC(t5, d_c, s5); UDNP_ACC(t6, d_c, s6); UDNP_ACC(t7, d_c, s7);
                d_c = d_n; u0_c = u0_n; u1_c = u1_n; u2_c = u2_n; u3_c = u3_n;
            }
            UDNP_STORE(0u, s0); UDNP_STORE(1u, s1); UDNP_STORE(2u, s2); UDNP_STORE(3u, s3);
            UDNP_STORE(4u, s4);
            if (cnt > 5u) UDNP_STORE(5u, s5);
            if (cnt > 6u) UDNP_STORE(6u, s6);
            if (cnt > 7u) UDNP_STORE(7u, s7);
        }
    } else {
        float d_c, d_n;
        ushort4 qa_c, qb_c, qa_n, qb_n;
        uint hl_c, hh_c, hl_n, hh_n;
        UDNP_PRELOAD_Q5(sub, d_c, qa_c, qb_c, hl_c, hh_c);
        if (cnt == 1u) {
            float s0 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = sub; ib < nb; ib += 4u) {
                if (ib + 4u < nb) { UDNP_PRELOAD_Q5(ib + 4u, d_n, qa_n, qb_n, hl_n, hh_n); }
                UDNP_UNPACK_Q5(qa_c, qb_c, hl_c, hh_c);
                UDNP_ACC(0u, d_c, s0);
                d_c = d_n; qa_c = qa_n; qb_c = qb_n; hl_c = hl_n; hh_c = hh_n;
            }
            UDNP_STORE(0u, s0);
        } else if (cnt == 2u) {
            float s0 = 0.0f, s1 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = sub; ib < nb; ib += 4u) {
                if (ib + 4u < nb) { UDNP_PRELOAD_Q5(ib + 4u, d_n, qa_n, qb_n, hl_n, hh_n); }
                UDNP_UNPACK_Q5(qa_c, qb_c, hl_c, hh_c);
                UDNP_ACC(0u, d_c, s0); UDNP_ACC(1u, d_c, s1);
                d_c = d_n; qa_c = qa_n; qb_c = qb_n; hl_c = hl_n; hh_c = hh_n;
            }
            UDNP_STORE(0u, s0); UDNP_STORE(1u, s1);
        } else if (cnt == 3u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = sub; ib < nb; ib += 4u) {
                if (ib + 4u < nb) { UDNP_PRELOAD_Q5(ib + 4u, d_n, qa_n, qb_n, hl_n, hh_n); }
                UDNP_UNPACK_Q5(qa_c, qb_c, hl_c, hh_c);
                UDNP_ACC(0u, d_c, s0); UDNP_ACC(1u, d_c, s1); UDNP_ACC(2u, d_c, s2);
                d_c = d_n; qa_c = qa_n; qb_c = qb_n; hl_c = hl_n; hh_c = hh_n;
            }
            UDNP_STORE(0u, s0); UDNP_STORE(1u, s1); UDNP_STORE(2u, s2);
        } else if (cnt == 4u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint ib = sub; ib < nb; ib += 4u) {
                if (ib + 4u < nb) { UDNP_PRELOAD_Q5(ib + 4u, d_n, qa_n, qb_n, hl_n, hh_n); }
                UDNP_UNPACK_Q5(qa_c, qb_c, hl_c, hh_c);
                UDNP_ACC(0u, d_c, s0); UDNP_ACC(1u, d_c, s1); UDNP_ACC(2u, d_c, s2); UDNP_ACC(3u, d_c, s3);
                d_c = d_n; qa_c = qa_n; qb_c = qb_n; hl_c = hl_n; hh_c = hh_n;
            }
            UDNP_STORE(0u, s0); UDNP_STORE(1u, s1); UDNP_STORE(2u, s2); UDNP_STORE(3u, s3);
        } else {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            const uint t5 = min(5u, cnt - 1u), t6 = min(6u, cnt - 1u), t7 = min(7u, cnt - 1u);
            #pragma clang loop unroll(disable)
            for (uint ib = sub; ib < nb; ib += 4u) {
                if (ib + 4u < nb) { UDNP_PRELOAD_Q5(ib + 4u, d_n, qa_n, qb_n, hl_n, hh_n); }
                UDNP_UNPACK_Q5(qa_c, qb_c, hl_c, hh_c);
                UDNP_ACC(0u, d_c, s0); UDNP_ACC(1u, d_c, s1); UDNP_ACC(2u, d_c, s2); UDNP_ACC(3u, d_c, s3);
                UDNP_ACC(4u, d_c, s4); UDNP_ACC(t5, d_c, s5); UDNP_ACC(t6, d_c, s6); UDNP_ACC(t7, d_c, s7);
                d_c = d_n; qa_c = qa_n; qb_c = qb_n; hl_c = hl_n; hh_c = hh_n;
            }
            UDNP_STORE(0u, s0); UDNP_STORE(1u, s1); UDNP_STORE(2u, s2); UDNP_STORE(3u, s3);
            UDNP_STORE(4u, s4);
            if (cnt > 5u) UDNP_STORE(5u, s5);
            if (cnt > 6u) UDNP_STORE(6u, s6);
            if (cnt > 7u) UDNP_STORE(7u, s7);
        }
    }
}
#undef UDNP_PRELOAD_Q8
#undef UDNP_UNPACK_Q8
#undef UDNP_PRELOAD_Q5
#undef UDNP_UNPACK_Q5
#undef UDNP_ACC
#undef UDNP_STORE

// ============================================================================================================
// 15. Stage-2/3 Sparse 128K Verify Overhaul (Split-Page Scorer + Zero-Barrier Split-K + Tree + Fused LM Top-K!)
// ============================================================================================================

inline float4 rademacher_sign4(uint layer_slot, uint g, ushort lane) {
    const uint d0 = (uint) lane * 4u;
    return float4(rademacher_sign(layer_slot, g, d0 + 0u),
                  rademacher_sign(layer_slot, g, d0 + 1u),
                  rademacher_sign(layer_slot, g, d0 + 2u),
                  rademacher_sign(layer_slot, g, d0 + 3u));
}
inline float4 wht128_sg(float4 v, ushort lane) {
    const float a0 = v.x + v.y, a1 = v.x - v.y;
    const float a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (ushort bit = 1u; bit <= 16u; bit <<= 1) {
        const float4 o = simd_shuffle_xor(v, bit);
        v = ((lane & bit) == 0u) ? (v + o) : (o - v);
    }
    return v * 0.08838834764831845f;
}

// ---- 15A. Split-Page WHT-2bit Sketch Scorer (Stage 1: Grid = (NS_P, NKV, 1) -> 64 TGs saturating 20 M5 Pro cores!) ----
kernel void k_score_chunk_pages_wht2_s1(device const float * A [[buffer(2)]], constant ChunkWhtScoreArgs & a [[buffer(5)]],
                                        device const uint * META [[buffer(7)]],
                                        device const KvPageWht2 * SUM2 [[buffer(8)]],
                                        device uint * AUX [[buffer(9)]],
                                        uint2 tgp [[threadgroup_position_in_grid]],
                                        uint2 ntgs [[threadgroups_per_grid]],
                                        ushort tid [[thread_index_in_threadgroup]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 qs4[8][3][HD / 4];
    threadgroup float sinks[8][3];

    const uint chunk = tgp.x, g = tgp.y, ns_p = max(ntgs.x, 1u);
    const uint bg = g;
    const uint nt = min(a.T, 8u);
    const uint nfar = min(a.nfar, a.max_pages);
    const uint K_ret = min(a.top_k, 128u);
    const uint hbit = a.slot_idx * NKV + g;
    const bool is_ret = ((AUX[a.head_mask_off + (hbit >> 5)] >> (hbit & 31u)) & 1u) != 0u;
    if (!is_ret || nfar <= K_ret || K_ret == 0u || nt == 0u) return;

    device const half * qp_base = (device const half *) (A + a.qp_off);
    const uint total_q4 = nt * 3u * (HD / 4u);
    for (uint idx = tid; idx < total_q4; idx += 256u) {
        const uint d4 = idx & 31u;
        const uint tmp = idx >> 5;
        const uint h = tmp % 3u;
        const uint qt = tmp / 3u;
        qs4[qt][h][d4] = ((device const half4 *) (qp_base + (ulong) qt * (NH * HD) + (g * 3u + h) * HD))[d4];
    }
    const uint total_sinks = nt * 3u;
    for (uint idx = tid; idx < total_sinks; idx += 256u) {
        sinks[idx / 3u][idx % 3u] = A[a.sink_off + (ulong) (idx / 3u) * NH + g * 3u + (idx % 3u)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float * sc_buf = (device float *) (AUX + a.scores_off) + (ulong) bg * a.max_pages;
    device const uint * sum_pt = META + a.sum_pt_off;
    const uint sum_base = a.use_sum_pt ? 0u : a.sum_base;
    const ulong slot_sum_base = (ulong) a.slot_idx * (ulong) a.sum_pool_cap;

    const uint per = (nfar + ns_p - 1u) / ns_p;
    const uint p_beg = chunk * per;
    const uint p_end = min(nfar, p_beg + per);

    const ushort sb = lane >> 2;
    const ushort pp = lane & 3u;
    for (uint p = p_beg + sg; p < p_end; p += 8u) {
        const bool is_pinned = (a.pin_mask_off != 0xFFFFFFFFu)
            && (((META[a.pin_mask_off + (p >> 5)] >> (p & 31u)) & 1u) != 0u);
        if (is_pinned) {
            if (lane == 0) sc_buf[p] = 1e20f;
            continue;
        }
        const uint spid = a.use_sum_pt ? sum_pt[p] : (sum_base + p);
        device const KvPageWht2 * sm = SUM2 + (slot_sum_base + (ulong) spid) * NKV + g;
        const float sc = float(sm->sc_sk[sb]);
        const uint2 w2 = *(device const uint2 *) (sm->k_sk[sb] + pp * 2u);
        float best_s = SPARSE_NEG_INF;
        if (sc > 0.0f) {
            half4 kv[8];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint u = w2[i];
                kv[i * 4 + 0] = half4(half(LM2_VAL[u & 3u]), half(LM2_VAL[(u >> 2) & 3u]), half(LM2_VAL[(u >> 4) & 3u]), half(LM2_VAL[(u >> 6) & 3u]));
                kv[i * 4 + 1] = half4(half(LM2_VAL[(u >> 8) & 3u]), half(LM2_VAL[(u >> 10) & 3u]), half(LM2_VAL[(u >> 12) & 3u]), half(LM2_VAL[(u >> 14) & 3u]));
                kv[i * 4 + 2] = half4(half(LM2_VAL[(u >> 16) & 3u]), half(LM2_VAL[(u >> 18) & 3u]), half(LM2_VAL[(u >> 20) & 3u]), half(LM2_VAL[(u >> 22) & 3u]));
                kv[i * 4 + 3] = half4(half(LM2_VAL[(u >> 24) & 3u]), half(LM2_VAL[(u >> 26) & 3u]), half(LM2_VAL[(u >> 28) & 3u]), half(LM2_VAL[(u >> 30) & 3u]));
            }
            for (uint qt = 0u; qt < nt; qt++) {
                half4 a0 = half4(0.0h), a1 = half4(0.0h), a2 = half4(0.0h);
                #pragma unroll
                for (int c = 0; c < 8; c++) {
                    a0 = fma(qs4[qt][0][pp * 8 + c], kv[c], a0);
                    a1 = fma(qs4[qt][1][pp * 8 + c], kv[c], a1);
                    a2 = fma(qs4[qt][2][pp * 8 + c], kv[c], a2);
                }
                float acc0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w));
                float acc1 = (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
                float acc2 = (float(a2.x) + float(a2.y)) + (float(a2.z) + float(a2.w));
                acc0 += simd_shuffle_xor(acc0, 1); acc0 += simd_shuffle_xor(acc0, 2);
                acc1 += simd_shuffle_xor(acc1, 1); acc1 += simd_shuffle_xor(acc1, 2);
                acc2 += simd_shuffle_xor(acc2, 1); acc2 += simd_shuffle_xor(acc2, 2);
                best_s = max(best_s, acc0 * sc - sinks[qt][0]);
                best_s = max(best_s, acc1 * sc - sinks[qt][1]);
                best_s = max(best_s, acc2 * sc - sinks[qt][2]);
            }
        }
        const float page_s = simd_max(best_s);
        if (lane == 0) sc_buf[p] = page_s;
    }
}

// Stage 2: Exact Top-K_ret radix histogram + bitonic sort on L2-resident sc_buf[0..nfar]. Grid: (NKV, 1, 1), TG = 256.
kernel void k_score_chunk_pages_wht2_s2(constant ChunkWhtScoreArgs & a [[buffer(5)]],
                                        device uint * AUX [[buffer(9)]],
                                        uint g [[threadgroup_position_in_grid]],
                                        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup float cv[256];
    threadgroup uint ci[256];
    threadgroup uint cut_bin, cut_rem, ncand;

    const uint bg = g;
    const uint nfar = min(a.nfar, a.max_pages);
    const uint K_ret = min(a.top_k, 128u);
    device uint * rmask = AUX + a.ret_mask_off + (ulong) bg * a.mask_words;
    for (uint i = tid; i < a.mask_words; i += 256u) rmask[i] = 0u;

    const uint hbit = a.slot_idx * NKV + g;
    const bool is_ret = ((AUX[a.head_mask_off + (hbit >> 5)] >> (hbit & 31u)) & 1u) != 0u;
    if (!is_ret || nfar == 0u || K_ret == 0u || a.T == 0u) {
        if (tid == 0) AUX[a.topk_cnt_off + bg] = 0u;
        return;
    }
    threadgroup_barrier(mem_flags::mem_device);

    device uint * topk_out = AUX + a.topk_off + (ulong) bg * a.topk_stride;
    if (nfar <= K_ret) {
        for (uint p = tid; p < nfar; p += 256u) {
            topk_out[p] = p;
            atomic_fetch_or_explicit((device atomic_uint *) (rmask + (p >> 5)), 1u << (p & 31u), memory_order_relaxed);
        }
        if (tid == 0) AUX[a.topk_cnt_off + bg] = nfar;
        return;
    }

    device const float * sc_buf = (device const float *) (AUX + a.scores_off) + (ulong) bg * a.max_pages;
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < nfar; p += 256u) {
        atomic_fetch_add_explicit(&hist[float_to_ord(sc_buf[p]) >> 24], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint acc = 0u, cb = 0u;
        for (int bi = 255; bi >= 0; bi--) {
            const uint c = atomic_load_explicit(&hist[bi], memory_order_relaxed);
            if (acc + c >= K_ret) { cb = (uint) bi; break; }
            acc += c;
        }
        cut_bin = cb; cut_rem = K_ret - acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint cb1 = cut_bin;

    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < nfar; p += 256u) {
        const uint u = float_to_ord(sc_buf[p]);
        if ((u >> 24) == cb1) atomic_fetch_add_explicit(&hist[(u >> 16) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint acc = 0u, cb2 = 0u;
        for (int bi = 255; bi >= 0; bi--) {
            const uint c = atomic_load_explicit(&hist[bi], memory_order_relaxed);
            if (acc + c >= cut_rem) { cb2 = (uint) bi; break; }
            acc += c;
        }
        cut_bin = (cb1 << 8) | cb2; ncand = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint thresh16 = cut_bin;
    threadgroup atomic_uint * nc = (threadgroup atomic_uint *) &ncand;

    for (uint p = tid; p < nfar; p += 256u) {
        const float v = sc_buf[p];
        if ((float_to_ord(v) >> 16) > thresh16) {
            const uint pos_c = atomic_fetch_add_explicit(nc, 1u, memory_order_relaxed);
            if (pos_c < 256u) { cv[pos_c] = v; ci[pos_c] = p; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < nfar; p += 256u) {
        const float v = sc_buf[p];
        if ((float_to_ord(v) >> 16) == thresh16) {
            const uint pos_c = atomic_fetch_add_explicit(nc, 1u, memory_order_relaxed);
            if (pos_c < 256u) { cv[pos_c] = v; ci[pos_c] = p; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = min(ncand, 256u);
    if (tid >= n) { cv[tid] = SPARSE_NEG_INF; ci[tid] = 0x7fffffffu; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= 256u; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            const uint ixj = tid ^ j;
            if (ixj > tid) {
                const bool asc = ((tid & k) == 0u);
                const float va = cv[tid], vb = cv[ixj];
                const uint ia = ci[tid], ib = ci[ixj];
                const bool a_better = (va > vb) || (va == vb && ia < ib);
                if (asc ? !a_better : a_better) { cv[tid] = vb; ci[tid] = ib; cv[ixj] = va; ci[ixj] = ia; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint picked = min(K_ret, n);
    if (tid < picked) {
        const uint p = ci[tid];
        topk_out[tid] = p;
        atomic_fetch_or_explicit((device atomic_uint *) (rmask + (p >> 5)), 1u << (p & 31u), memory_order_relaxed);
    }
    if (tid == 0) AUX[a.topk_cnt_off + bg] = picked;
}

// ---- 15B. Fused Full-KV Prep + Tree-Safe WHT-KV4 Staging + Deferred CS Stash ----
// Writes verify nodes [0..T) into FULL_VER_COMP/FULL_VER_SC (zero sibling collision, zero KV_COMP mutation!).
// Grid: (T, NKV, 1), TG = 128.
struct WhtKvPrepVerifyArgs {
    uint B, pool_cap, slot_idx, page_toks, kv_bits;
    uint layer_slot, max_batch, is_prefill, p0;
    uint seq_pos_off, seq_cs_off, write_pid_off;
    uint q_off, k_off, v_off, r_off;
    int kdyn_off, vdyn_off;
    uint kconv_t_w, vconv_t_w, qclip_w, relclip_w;
    float log_alpha, log_floor;
    uint qp_off, rp_off, sink_off, eff_sink_off;
    uint use_dc_mean, parent_lo, parent_hi, depth_lo;
    uint depth_hi, pad0, pad1, pad2;
};

kernel void k_kvprep_wht_verify(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                                device const half * CS [[buffer(4)]],
                                constant WhtKvPrepVerifyArgs & a [[buffer(5)]],
                                device const uint * META [[buffer(7)]], device half * RING [[buffer(8)]],
                                device const half * K_DC_MEAN [[buffer(10)]],
                                device uint * FULL_VER_COMP [[buffer(11)]],
                                device half * FULL_VER_SC [[buffer(12)]],
                                uint2 tgp [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[128];
    threadgroup float red[4][8];
    threadgroup float red4[4];
    const uint idx = tgp.x, g = tgp.y;
    if (idx >= a.B) return;

    const uint dep = ver_tree_dep(a.depth_lo, a.depth_hi, idx);
    const uint pos = a.p0 + dep;
    const uint seq_cs = META[a.seq_cs_off];
    const float tau = 1.0f + a.log_alpha * log(max(1.0f, float(pos + 1u) / a.log_floor));
    device const float * qclip = (device const float *) (PB + a.qclip_w);

    float q[3];
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3u + (uint) h;
        const half qh = ((device const half *) (A + a.q_off))[(ulong) idx * (NH * HD) + H * HD + tid];
        q[h] = float(qh) * qclip[H * HD + tid];
    }

    const uint c = g * HD + tid;
    const uint dim = NKV * HD;
    const float scl = a.kdyn_off >= 0 ? (1.0f / 3.0f) : 0.4472135954999579f;
    float kx = 0.0f, vx = 0.0f;
    const uint tap0 = a.p0 % 3u, tap1 = (tap0 == 2u) ? 0u : (tap0 + 1u), tap2 = (tap1 == 2u) ? 0u : (tap1 + 1u);
    const uint taps[3] = { tap0, tap1, tap2 };
    const int p1 = ver_tree_par(a.parent_lo, a.parent_hi, idx);
    const int p2 = (p1 >= 0) ? ver_tree_par(a.parent_lo, a.parent_hi, (uint) p1) : (p1 - 1);
    const int p3 = (p2 >= 0) ? ver_tree_par(a.parent_lo, a.parent_hi, (uint) p2) : (p2 - 1);
    const int hist_t[3] = { p3, p2, p1 };
    for (int which = 0; which < 2; which++) {
        const uint xo = which == 0 ? a.k_off : a.v_off;
        device const half * hb = CS + cs_branch_base(a.layer_slot, (uint) which, a.max_batch) + (ulong) seq_cs * (3ul * dim);
        device const float * w = (device const float *) (PB + (which == 0 ? a.kconv_t_w : a.vconv_t_w));
        float x[4];
        for (int j = 0; j < 3; j++) {
            const int lt = hist_t[j];
            x[j] = (lt >= 0)
                ? float(half(A[xo + (ulong) lt * dim + c]))
                : float(hb[(ulong) taps[3 + lt] * dim + c]);
        }
        x[3] = A[xo + (ulong) idx * dim + c];
        // Fused deferred CS stash
        RING[((ulong) a.layer_slot * CS_NCH + (ulong) ((uint) which * dim + c)) * VER_MAX_T + idx] = half(x[3]);
        float acc = w[0 * dim + c] * x[0] + w[1 * dim + c] * x[1] + w[2 * dim + c] * x[2] + w[3 * dim + c] * x[3];
        const int dyn = which == 0 ? a.kdyn_off : a.vdyn_off;
        if (dyn >= 0) {
            device const float * tp = A + dyn + (ulong) idx * 32ul + g * 4u;
            acc += tp[0] * x[3] + tp[1] * x[2] + tp[2] * x[1] + tp[3] * x[0];
        }
        if (which == 0) kx = (x[3] + acc) * scl; else vx = (x[3] + acc) * scl;
    }

    float r = 0.0f;
    if (tid < 48) {
        const uint h = tid / 16u, i = tid % 16u, H = g * 3u + h;
        r = A[a.r_off + (ulong) idx * (NH * NREL) + H * NREL + i] * ((device const float *) (PB + a.relclip_w))[H * NREL + i];
    }
    float rn = r * r;
    rn += simd_shuffle_xor(rn, 1); rn += simd_shuffle_xor(rn, 2); rn += simd_shuffle_xor(rn, 4); rn += simd_shuffle_xor(rn, 8);
    {
        const float s0 = simd_sum(q[0] * q[0]), s1 = simd_sum(q[1] * q[1]), s2 = simd_sum(q[2] * q[2]);
        const float s3 = simd_sum(kx * kx), s4 = simd_sum(vx * vx);
        if (lane == 0) { red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; red[sg][3] = s3; red[sg][4] = s4; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot[5];
    for (int i = 0; i < 5; i++) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];

    const float mu = (a.use_dc_mean != 0u) ? float(K_DC_MEAN[((ulong) a.slot_idx * NKV + g) * HD + tid]) : 0.0f;
    const float sign = rademacher_sign(a.layer_slot, g, tid);
    device half * qp_out = (device half *) (A + a.qp_off);
    for (int h = 0; h < 3; h++) {
        const float f = clamp(QK_CLIP / (sqrt(tot[h]) + 1e-6f), 0.0f, 1.0f) * tau * 0.08838834764831845f;
        const float qf = q[h] * f;
        if (a.use_dc_mean != 0u) {
            const float ps = simd_sum(qf * mu);
            if (lane == 0) red4[sg] = ps;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                const float dc_bias = red4[0] + red4[1] + red4[2] + red4[3];
                const ulong si = (ulong) idx * NH + g * 3u + (uint) h;
                A[a.eff_sink_off + si] = A[a.sink_off + si] - dc_bias;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (a.eff_sink_off != a.sink_off && tid == 0) {
            const ulong si = (ulong) idx * NH + g * 3u + (uint) h;
            A[a.eff_sink_off + si] = A[a.sink_off + si];
        }
        const float qr = wht128_tg(sign * qf, tid, sg, lane, sh);
        qp_out[(ulong) idx * (NH * HD) + (g * 3u + (uint) h) * HD + tid] = half(qr);
    }
    if (tid < 48) {
        const uint h = tid / 16u, i = tid % 16u, H = g * 3u + h;
        A[a.rp_off + (ulong) idx * (NH * NREL) + H * NREL + i] = r * clamp(REL_CLIP / (sqrt(rn) + 1e-6f), 0.0f, 1.0f) * tau;
    }

    const float kf = clamp(QK_CLIP / (sqrt(tot[3]) + 1e-6f), 0.0f, 1.0f);
    const float vf = rsqrt(tot[4] / float(HD) + 1e-6f);
    const float k_rot = wht128_tg(sign * (kx * kf - mu), tid, sg, lane, sh);
    const float v_rot = wht128_tg(sign * (vx * vf), tid, sg, lane, sh);

    const ulong fv_k = full_ver_vec_idx(a.slot_idx, 0u, g, idx);
    const ulong fv_v = full_ver_vec_idx(a.slot_idx, 1u, g, idx);
    pack_wht_vec(k_rot, kv_k_bits(a.kv_bits), fv_k * 16ul, fv_k, tid, sg, lane, red4, FULL_VER_COMP, FULL_VER_SC);
    pack_wht_vec(v_rot, kv_v_bits(a.kv_bits), fv_v * 16ul, fv_v, tid, sg, lane, red4, FULL_VER_COMP, FULL_VER_SC);
}

// Post-accept commit of path[0..n_acc) from FULL_VER_COMP/FULL_VER_SC into Sparse KV_COMP/KV_SCALES across ALL 8 Full slots.
// Grid: (n_acc, NKV, N_FULL), TG = 32 (~10 us!).
struct FullCommitVerifyArgs {
    uint n_acc, p0, pool_cap, page_toks;
    uint kv_bits, write_pid_off, path_lo, path_hi;
};

kernel void k_full_commit_verify_sparse(device uint * KV_COMP [[buffer(3)]],
                                        constant FullCommitVerifyArgs & a [[buffer(5)]],
                                        device half * KV_SCALES [[buffer(6)]],
                                        device const uint * META [[buffer(7)]],
                                        device const uint * FULL_VER_COMP [[buffer(11)]],
                                        device const half * FULL_VER_SC [[buffer(12)]],
                                        uint3 tgp [[threadgroup_position_in_grid]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint idx = tgp.x, g = tgp.y, slot_idx = tgp.z;
    if (idx >= a.n_acc) return;
    const uint src_node = ver_tree_dep(a.path_lo, a.path_hi, idx);
    const uint pos = a.p0 + idx;
    const uint pid = META[a.write_pid_off + (pos / a.page_toks - a.p0 / a.page_toks)];
    const uint boff = pos % a.page_toks;

    const ulong kv_k = comp_vec_idx(pid, a.pool_cap, slot_idx, g, 0u, boff, a.page_toks);
    const ulong kv_v = comp_vec_idx(pid, a.pool_cap, slot_idx, g, 1u, boff, a.page_toks);
    const ulong kw_k = comp_word_off(pid, a.pool_cap, slot_idx, g, 0u, boff, a.page_toks, a.kv_bits);
    const ulong kw_v = comp_word_off(pid, a.pool_cap, slot_idx, g, 1u, boff, a.page_toks, a.kv_bits);
    const ulong fv_k = full_ver_vec_idx(slot_idx, 0u, g, src_node);
    const ulong fv_v = full_ver_vec_idx(slot_idx, 1u, g, src_node);
    const uint kw = (uint) kv_words_per_vec(kv_k_bits(a.kv_bits));
    const uint vw = (uint) kv_words_per_vec(kv_v_bits(a.kv_bits));
    if (lane < kw) KV_COMP[kw_k + lane] = FULL_VER_COMP[fv_k * 16ul + lane];
    if (lane < vw) KV_COMP[kw_v + lane] = FULL_VER_COMP[fv_v * 16ul + lane];
    if (lane == 0u) {
        KV_SCALES[kv_k] = FULL_VER_SC[fv_k];
        KV_SCALES[kv_v] = FULL_VER_SC[fv_v];
    }
}

// ---- 15C. Zero-Barrier Register-Direct Split-K Sparse Attention (SWA + Full WHT-KV4, Single-Tile T=1..8, Tree-Ready!) ----
struct SwaVerifyGqaArgs {
    uint T, p0, old_inner_p0, inner_cap;
    uint outer_cap, slot_idx, inner_fp16, inner_pt_off;
    uint outer_pt_off, qp_off, rp_off, sink_off;
    uint gate_off, out_off, relbias_w, part_off;
    uint nsplit, pad0, anc_mask_lo, anc_mask_hi;
    uint depth_lo, depth_hi, pad1, pad2;
};

struct WhtVerifyGqaArgs {
    uint T, p0, pool_cap, slot_idx, layer_slot;
    uint page_toks, kv_bits, sum_pool_cap, use_sum_pt;
    uint qp_off, rp_off, sink_off, gate_off, out_off, relbias_w;
    uint local_p0_page, local_pt_off, sum_pt_off, sum_base, use_centroids;
    uint sum_format, use_topk, score_sub, far_pt_off;
    uint topk_off, topk_cnt_off, ret_mask_off, head_mask_off;
    uint topk_stride, mask_words, part_off, nsplit;
    uint anc_mask_lo, anc_mask_hi, depth_lo, depth_hi;
};

// 1-SG zero-barrier Tiered-SWA combine + inverse wht128_sg + sink + gate! Grid: (T, NH, 1), TG = 32.
kernel void k_attn_swa_combine_verify(device float * A [[buffer(2)]], constant SwaVerifyGqaArgs & a [[buffer(5)]],
                                      uint2 tgp [[threadgroup_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tgp.x, H = tgp.y, g = H / 3u;
    const uint nsplit = max(a.nsplit, 1u);
    const ulong stride_p = HD + 4u;
    const ulong half_p = (ulong) a.T * NH * nsplit * stride_p;
    device const float * Pi = A + a.part_off + (ulong) (t * NH + H) * nsplit * stride_p;
    device const float * Po = Pi + half_p;

    float Mi = SPARSE_NEG_INF, Mo = SPARSE_NEG_INF;
    for (uint sp = 0u; sp < nsplit; sp++) {
        const float mi = Pi[(ulong) sp * stride_p];
        const float mo = Po[(ulong) sp * stride_p];
        if (mi > SPARSE_NEG_THR) Mi = max(Mi, mi);
        if (mo > SPARSE_NEG_THR) Mo = max(Mo, mo);
    }
    float Li = 0.0f, Lo = 0.0f;
    float4 Oi = float4(0.0f), Oo_rot = float4(0.0f);
    if (Mi > SPARSE_NEG_THR) {
        for (uint sp = 0u; sp < nsplit; sp++) {
            const float ms = Pi[(ulong) sp * stride_p];
            if (ms > SPARSE_NEG_THR) {
                const float w = exp(ms - Mi);
                Li += w * Pi[(ulong) sp * stride_p + 1u];
                Oi = fma(w, *(device const float4 *) (Pi + (ulong) sp * stride_p + 4u + (uint) lane * 4u), Oi);
            }
        }
    }
    if (Mo > SPARSE_NEG_THR) {
        for (uint sp = 0u; sp < nsplit; sp++) {
            const float ms = Po[(ulong) sp * stride_p];
            if (ms > SPARSE_NEG_THR) {
                const float w = exp(ms - Mo);
                Lo += w * Po[(ulong) sp * stride_p + 1u];
                Oo_rot = fma(w, *(device const float4 *) (Po + (ulong) sp * stride_p + 4u + (uint) lane * 4u), Oo_rot);
            }
        }
    }
    const float4 Oo_unrot = (Mo > SPARSE_NEG_THR)
        ? (rademacher_sign4(100u + a.slot_idx, g, lane) * wht128_sg(Oo_rot, lane))
        : float4(0.0f);
    float M = 0.0f;
    if (Mi > SPARSE_NEG_THR) M = max(M, Mi);
    if (Mo > SPARSE_NEG_THR) M = max(M, Mo);
    const float wi = (Mi > SPARSE_NEG_THR) ? exp(Mi - M) : 0.0f;
    const float wo = (Mo > SPARSE_NEG_THR) ? exp(Mo - M) : 0.0f;
    const float L = exp(-M) + wi * Li + wo * Lo;
    const float4 O = (wi * Oi + wo * Oo_unrot) / L;

    const ulong oi = (ulong) t * (NH * HD) + H * HD + (uint) lane * 4u;
    const float4 gv = float4(*(device const half4 *) (((device const half *) (A + a.gate_off)) + oi));
    const float4 sgv = 1.0f / (1.0f + exp(-gv));
    *(device half4 *) (((device half *) (A + a.out_off)) + oi) = half4(O * sgv);
}

// 1-SG zero-barrier WHT Full-Attention combine + inverse wht128_sg + sink + gate! Grid: (T, NH, 1), TG = 32.
kernel void k_attn_wht_combine_verify_sg(device float * A [[buffer(2)]], constant WhtVerifyGqaArgs & a [[buffer(5)]],
                                         uint2 tgp [[threadgroup_position_in_grid]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tgp.x, H = tgp.y, g = H / 3u;
    const uint nsplit = max(a.nsplit, 1u);
    const ulong stride_p = HD + 4u;
    device const float * P = A + a.part_off + (ulong) (t * NH + H) * nsplit * stride_p;

    float M = 0.0f;
    for (uint sp = 0u; sp < nsplit; sp++) {
        const float ms = P[(ulong) sp * stride_p];
        if (ms > SPARSE_NEG_THR) M = max(M, ms);
    }
    float L = exp(-M);
    float4 O = float4(0.0f);
    for (uint sp = 0u; sp < nsplit; sp++) {
        const float ms = P[(ulong) sp * stride_p];
        if (ms > SPARSE_NEG_THR) {
            const float w = exp(ms - M);
            L += w * P[(ulong) sp * stride_p + 1u];
            O = fma(w, *(device const float4 *) (P + (ulong) sp * stride_p + 4u + (uint) lane * 4u), O);
        }
    }
    const float4 o_unrot = rademacher_sign4(a.layer_slot, g, lane) * wht128_sg(O / L, lane);
    const ulong oi = (ulong) t * (NH * HD) + H * HD + (uint) lane * 4u;
    const float4 gv = float4(*(device const half4 *) (((device const half *) (A + a.gate_off)) + oi));
    const float4 sgv = 1.0f / (1.0f + exp(-gv));
    *(device half4 *) (((device half *) (A + a.out_off)) + oi) = half4(o_unrot * sgv);
}

template <int MAX_T>
inline void dot_wht_k32_1h_h4(device const uint * KV_COMP, device const half * KV_SCALES,
                              uint bits, ulong kw_off, ulong kv_idx, ushort pp,
                              threadgroup const half4 qs4[MAX_T][HD / 4], uint T,
                              thread float acc[MAX_T]) {
    const float sc = float(KV_SCALES[kv_idx]);
    half4 ha[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) ha[t] = half4(0.0h);
    const uint c0 = (uint) pp * 8u;
    if (bits == 4u) {
        const uint4 w4 = *(device const uint4 *) (KV_COMP + kw_off + (ulong) pp * 4ul);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint u = w4[i];
            const half4 k0 = half4(short4(int(u & 0xFu) - 8, int((u >> 4) & 0xFu) - 8, int((u >> 8) & 0xFu) - 8, int((u >> 12) & 0xFu) - 8));
            const half4 k1 = half4(short4(int((u >> 16) & 0xFu) - 8, int((u >> 20) & 0xFu) - 8, int((u >> 24) & 0xFu) - 8, int((u >> 28) & 0xFu) - 8));
            const uint c = c0 + (uint) i * 2u;
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) {
                if (t < T) ha[t] = fma(qs4[t][c], k0, fma(qs4[t][c + 1u], k1, ha[t]));
            }
        }
    } else if (bits == 3u) {
        uint b0 = KV_COMP[kw_off + (ulong) pp];
        uint b1 = KV_COMP[kw_off + 4ul + (ulong) pp];
        uint b2 = KV_COMP[kw_off + 8ul + (ulong) pp];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint ci0 = ((b0 >> 0) & 1u) | (((b1 >> 0) & 1u) << 1) | (((b2 >> 0) & 1u) << 2);
            const uint ci1 = ((b0 >> 1) & 1u) | (((b1 >> 1) & 1u) << 1) | (((b2 >> 1) & 1u) << 2);
            const uint ci2 = ((b0 >> 2) & 1u) | (((b1 >> 2) & 1u) << 1) | (((b2 >> 2) & 1u) << 2);
            const uint ci3 = ((b0 >> 3) & 1u) | (((b1 >> 3) & 1u) << 1) | (((b2 >> 3) & 1u) << 2);
            b0 >>= 4; b1 >>= 4; b2 >>= 4;
            const half4 kf = half4(half(LM3_VAL[ci0]), half(LM3_VAL[ci1]), half(LM3_VAL[ci2]), half(LM3_VAL[ci3]));
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) ha[t] = fma(qs4[t][c0 + i], kf, ha[t]);
        }
    } else {
        const uint2 w2 = *(device const uint2 *) (KV_COMP + kw_off + (ulong) pp * 2ul);
        #pragma unroll
        for (int w = 0; w < 2; w++) {
            const uint u = w2[w];
            const half4 k0 = half4(half(LM2_VAL[u & 3u]), half(LM2_VAL[(u >> 2) & 3u]), half(LM2_VAL[(u >> 4) & 3u]), half(LM2_VAL[(u >> 6) & 3u]));
            const half4 k1 = half4(half(LM2_VAL[(u >> 8) & 3u]), half(LM2_VAL[(u >> 10) & 3u]), half(LM2_VAL[(u >> 12) & 3u]), half(LM2_VAL[(u >> 14) & 3u]));
            const half4 k2 = half4(half(LM2_VAL[(u >> 16) & 3u]), half(LM2_VAL[(u >> 18) & 3u]), half(LM2_VAL[(u >> 20) & 3u]), half(LM2_VAL[(u >> 22) & 3u]));
            const half4 k3 = half4(half(LM2_VAL[(u >> 24) & 3u]), half(LM2_VAL[(u >> 26) & 3u]), half(LM2_VAL[(u >> 28) & 3u]), half(LM2_VAL[(u >> 30) & 3u]));
            const uint c = c0 + (uint) w * 4u;
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) {
                if (t < T) ha[t] = fma(qs4[t][c], k0, fma(qs4[t][c + 1u], k1, fma(qs4[t][c + 2u], k2, fma(qs4[t][c + 3u], k3, ha[t]))));
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) {
        if (t < T) acc[t] += ((float(ha[t].x) + float(ha[t].y)) + (float(ha[t].z) + float(ha[t].w))) * sc;
    }
}

// Zero-Barrier Register-Direct Split-K Tiered-SWA Verify: Grid = (nsplit, NH, 1), TG = 128 (4 SGs).
// Single-tile for ALL T = 1..8 (MAX_T = 4 for T <= 4, MAX_T = 8 for T = 5..8 -> eliminates T=4->5 2x KV cliff!).
template <int MAX_T>
kernel void k_attn_swa_tiered_verify_sk_t(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                                          device const uchar * SWA_INNER [[buffer(3)]],
                                          constant SwaVerifyGqaArgs & a [[buffer(5)]],
                                          device const half * SWA_INNER_SC [[buffer(6)]],
                                          device const uint * META [[buffer(7)]],
                                          device const uint * SWA_OUTER_COMP [[buffer(8)]],
                                          device const half * SWA_OUTER_SC [[buffer(9)]],
                                          device const half * SWA_VER [[buffer(11)]],
                                          uint3 tgp [[threadgroup_position_in_grid]],
                                          ushort tid [[thread_index_in_threadgroup]],
                                          ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 qs4[MAX_T][HD / 4];
    threadgroup float rs[MAX_T][NREL];
    threadgroup float t_sink[MAX_T];
    threadgroup float ms_[4][MAX_T], ls_[4][MAX_T];
    threadgroup half4 os_[4][MAX_T][32];

    const uint sp = tgp.x, H = tgp.y, t0 = tgp.z * (uint) MAX_T, g = H / 3u;
    if (t0 >= a.T) return;
    const uint T = min(a.T - t0, (uint) MAX_T);
    const uint nsplit = max(a.nsplit, 1u);

    const uint first_pos = (a.p0 + 1u > (uint) EXT) ? (a.p0 + 1u - (uint) EXT) : 0u;
    const uint in_a = max(first_pos, a.old_inner_p0);
    const uint n_old_in = (a.p0 > in_a) ? (a.p0 - in_a) : 0u;
    const uint n_exact = n_old_in + a.T;
    const uint out_end = min(a.p0, a.old_inner_p0);
    const uint n_outer = (first_pos < out_end) ? (out_end - first_pos) : 0u;

    device const half * qp = (device const half *) (A + a.qp_off);
    uint gt_anc[MAX_T], gt_dep[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) {
        const uint gt = min(t0 + t, a.T - 1u);
        gt_anc[t] = ver_tree_anc(a.anc_mask_lo, a.anc_mask_hi, gt);
        gt_dep[t] = ver_tree_dep(a.depth_lo, a.depth_hi, gt);
        if (t < T) {
            ((threadgroup half *) qs4[t])[tid] = qp[(ulong) gt * (NH * HD) + H * HD + tid];
            if (tid < NREL) rs[t][tid] = A[a.rp_off + (ulong) gt * (NH * NREL) + H * NREL + tid];
            if (tid == 0u) t_sink[t] = A[a.sink_off + (ulong) gt * NH + H];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint * inner_pt = META + a.inner_pt_off;
    device const uint * outer_pt = META + a.outer_pt_off;
    device const float * relb = (device const float *) (PB + a.relbias_w);
    const ulong ver_slot_off = (ulong) a.slot_idx * (2ul * NKV * VER_MAX_T * HD);
    device const half * VER_SLOT = SWA_VER + ver_slot_off;

    const ushort kk = lane >> 2, pp = lane & 3u;

    float m[MAX_T], l[MAX_T];
    float4 o[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) { m[t] = SPARSE_NEG_INF; l[t] = 0.0f; o[t] = 0.0f; }

    // ---- Pass 1: Inner + Verify (ZERO TG barriers inside loop!) ----
    for (uint jb = sp * 32u + (uint) sg * 8u; jb < n_exact; jb += nsplit * 32u) {
        const uint j = jb + kk;
        const bool jvalid = j < n_exact;
        const uint jc = min(j, max(n_exact, 1u) - 1u);
        const bool is_cur = jc >= n_old_in;
        const uint c_idx = is_cur ? (jc - n_old_in) : 0u;
        const uint p = is_cur ? 0u : (in_a + jc);
        uint pid = 0u, boff = 0u;
        float acc[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) acc[t] = 0.0f;
        if (jvalid) {
            if (is_cur) {
                device const half4 * kr = (device const half4 *) (VER_SLOT + (((0ul * NKV + (ulong) g) * VER_MAX_T + (ulong) c_idx) * HD) + (uint) pp * 32u);
                half4 hh[MAX_T];
                #pragma unroll
                for (uint t = 0u; t < (uint) MAX_T; t++) hh[t] = half4(0.0h);
                #pragma unroll
                for (int c = 0; c < 8; c++) {
                    const half4 kh = kr[c];
                    #pragma unroll
                    for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) hh[t] = fma(qs4[t][pp * 8u + c], kh, hh[t]);
                }
                const uint c_dep = ver_tree_dep(a.depth_lo, a.depth_hi, c_idx);
                #pragma unroll
                for (uint t = 0u; t < (uint) MAX_T; t++) {
                    if (t < T) {
                        acc[t] = (float(hh[t].x) + float(hh[t].y)) + (float(hh[t].z) + float(hh[t].w));
                        if (((gt_anc[t] >> c_idx) & 1u) != 0u) {
                            const uint d = gt_dep[t] - c_dep;
                            if (d < (uint) EXT) acc[t] += dot(*(threadgroup const float4 *) (&rs[t][pp * 4u]), *(device const float4 *) (relb + d * NREL + pp * 4u));
                        }
                    }
                }
            } else {
                pid = inner_pt[(p / KV_BLK) % SWA_INNER_BLKS];
                boff = p % KV_BLK;
                const ulong ivk = swa_inner_vec_idx(pid, a.inner_cap, a.slot_idx, g, 0u, boff);
                half4 hh[MAX_T];
                #pragma unroll
                for (uint t = 0u; t < (uint) MAX_T; t++) hh[t] = half4(0.0h);
                float ks = 1.0f;
                if (a.inner_fp16 != 0u) {
                    device const half4 * kr = (device const half4 *) (((device const half *) SWA_INNER) + ivk * HD + (uint) pp * 32u);
                    #pragma unroll
                    for (int c = 0; c < 8; c++) {
                        const half4 kh = kr[c];
                        #pragma unroll
                        for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) hh[t] = fma(qs4[t][pp * 8u + c], kh, hh[t]);
                    }
                } else {
                    device const packed_char4 * kr = (device const packed_char4 *) (((device const char *) SWA_INNER) + ivk * HD + (uint) pp * 32u);
                    ks = float(SWA_INNER_SC[ivk]);
                    #pragma unroll
                    for (int c = 0; c < 8; c++) {
                        const half4 kh = half4(char4(kr[c]));
                        #pragma unroll
                        for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) hh[t] = fma(qs4[t][pp * 8u + c], kh, hh[t]);
                    }
                }
                #pragma unroll
                for (uint t = 0u; t < (uint) MAX_T; t++) {
                    if (t < T) {
                        acc[t] = ((float(hh[t].x) + float(hh[t].y)) + (float(hh[t].z) + float(hh[t].w))) * ks;
                        const uint d = (a.p0 + gt_dep[t]) - p;
                        if (d < (uint) EXT) acc[t] += dot(*(threadgroup const float4 *) (&rs[t][pp * 4u]), *(device const float4 *) (relb + d * NREL + pp * 4u));
                    }
                }
            }
        }
        float pr[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) {
            pr[t] = 0.0f;
            if (t < T) {
                float scv = acc[t];
                scv += simd_shuffle_xor(scv, 1); scv += simd_shuffle_xor(scv, 2);
                const bool vt = jvalid && (is_cur ? (((gt_anc[t] >> c_idx) & 1u) != 0u) : (((a.p0 + gt_dep[t]) - p) < (uint) EXT));
                scv = vt ? (scv - t_sink[t]) : SPARSE_NEG_INF;
                const float blk_mx = simd_max(scv);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = max(m[t], blk_mx);
                    const float sc = (m[t] > SPARSE_NEG_THR) ? exp(m[t] - mx) : 0.0f;
                    pr[t] = vt ? exp(scv - mx) : 0.0f;
                    l[t] = l[t] * sc + simd_sum(pr[t]) * 0.25f;
                    m[t] = mx;
                    o[t] *= sc;
                }
            }
        }
        if (a.inner_fp16 == 0u && jvalid && !is_cur) {
            const ulong ivv = swa_inner_vec_idx(pid, a.inner_cap, a.slot_idx, g, 1u, boff);
            const float vsc = float(SWA_INNER_SC[ivv]);
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) pr[t] *= vsc;
        }
        for (ushort q2 = 0; q2 < 8; q2++) {
            const uint jq = jb + q2;
            if (jq >= n_exact) break;
            float4 v;
            if (jq >= n_old_in) {
                const uint qi = jq - n_old_in;
                v = float4(*(device const half4 *) (VER_SLOT + (((1ul * NKV + (ulong) g) * VER_MAX_T + (ulong) qi) * HD) + (uint) lane * 4u));
            } else {
                const uint pq = in_a + jq;
                const uint qpid = inner_pt[(pq / KV_BLK) % SWA_INNER_BLKS];
                const ulong ivv = swa_inner_vec_idx(qpid, a.inner_cap, a.slot_idx, g, 1u, pq % KV_BLK);
                if (a.inner_fp16 != 0u) v = float4(*(device const half4 *) (((device const half *) SWA_INNER) + ivv * HD + (uint) lane * 4u));
                else v = float4(char4(*(device const packed_char4 *) (((device const char *) SWA_INNER) + ivv * HD + (uint) lane * 4u)));
            }
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) o[t] = fma(simd_shuffle(pr[t], q2 * 4), v, o[t]);
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) { ms_[sg][t] = m[t]; ls_[sg][t] = l[t]; }
    }
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) {
        if (t < T) {
            const float inv_l = (l[t] > 0.0f) ? (1.0f / l[t]) : 0.0f;
            os_[sg][t][lane] = half4(o[t] * inv_l);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong stride_p = HD + 4u;
    const ulong half_p = (ulong) a.T * NH * nsplit * stride_p;
    for (uint t = 0u; t < T; t++) {
        float M = SPARSE_NEG_INF;
        for (int s2 = 0; s2 < 4; s2++) if (ms_[s2][t] > SPARSE_NEG_THR) M = max(M, ms_[s2][t]);
        float L = 0.0f, O = 0.0f;
        if (M > SPARSE_NEG_THR) {
            for (int s2 = 0; s2 < 4; s2++) {
                if (ms_[s2][t] > SPARSE_NEG_THR) {
                    const float wl = exp(ms_[s2][t] - M) * ls_[s2][t];
                    L += wl;
                    O += wl * float(((threadgroup const half *) os_[s2][t])[tid]);
                }
            }
        }
        device float * Ph = A + a.part_off + ((ulong) ((t0 + t) * NH + H) * nsplit + sp) * stride_p;
        if (tid == 0u) { Ph[0] = M; Ph[1] = L; }
        Ph[4u + tid] = O;
    }

    if (n_outer == 0u) {
        for (uint t = 0u; t < T; t++) {
            device float * Ph = A + a.part_off + half_p + ((ulong) ((t0 + t) * NH + H) * nsplit + sp) * stride_p;
            if (tid == 0u) { Ph[0] = SPARSE_NEG_INF; Ph[1] = 0.0f; }
            Ph[4u + tid] = 0.0f;
        }
        return;
    }

    // ---- Pass 2: Outer WHT-K2V2 (1-SG wht128_sg Q rotate + ZERO TG barriers inside loop!) ----
    if (sg == 0u) {
        const float4 sign4 = rademacher_sign4(100u + a.slot_idx, g, lane);
        for (uint t = 0u; t < T; t++) qs4[t][lane] = half4(wht128_sg(sign4 * float4(qs4[t][lane]), lane));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) { m[t] = SPARSE_NEG_INF; l[t] = 0.0f; o[t] = 0.0f; }

    for (uint jb = sp * 32u + (uint) sg * 8u; jb < n_outer; jb += nsplit * 32u) {
        const uint j = jb + kk;
        const bool jvalid = j < n_outer;
        const uint p = first_pos + min(j, n_outer - 1u);
        float acc[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) acc[t] = 0.0f;
        if (jvalid) {
            const uint pid = outer_pt[(p / KV_BLK) % SWA_OUTER_BLKS];
            const ulong ovk = comp_vec_idx(pid, a.outer_cap, a.slot_idx, g, 0u, p % KV_BLK, KV_BLK);
            dot_wht_k32_1h_h4<MAX_T>(SWA_OUTER_COMP, SWA_OUTER_SC, 2u, ovk * 8ul, ovk, pp, qs4, T, acc);
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) {
                if (t < T) {
                    const uint d = (a.p0 + gt_dep[t]) - p;
                    if (d < (uint) EXT) acc[t] += dot(*(threadgroup const float4 *) (&rs[t][pp * 4u]), *(device const float4 *) (relb + d * NREL + pp * 4u));
                }
            }
        }
        float pr[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) {
            pr[t] = 0.0f;
            if (t < T) {
                float scv = acc[t];
                scv += simd_shuffle_xor(scv, 1); scv += simd_shuffle_xor(scv, 2);
                const bool vt = jvalid && (((a.p0 + gt_dep[t]) - p) < (uint) EXT);
                scv = vt ? (scv - t_sink[t]) : SPARSE_NEG_INF;
                const float blk_mx = simd_max(scv);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = max(m[t], blk_mx);
                    const float sc = (m[t] > SPARSE_NEG_THR) ? exp(m[t] - mx) : 0.0f;
                    pr[t] = vt ? exp(scv - mx) : 0.0f;
                    l[t] = l[t] * sc + simd_sum(pr[t]) * 0.25f;
                    m[t] = mx;
                    o[t] *= sc;
                }
            }
        }
        for (ushort q2 = 0; q2 < 8; q2++) {
            const uint jq = jb + q2;
            if (jq >= n_outer) break;
            const uint pq = first_pos + jq;
            const uint qpid = outer_pt[(pq / KV_BLK) % SWA_OUTER_BLKS];
            const ulong ovv = comp_vec_idx(qpid, a.outer_cap, a.slot_idx, g, 1u, pq % KV_BLK, KV_BLK);
            const float4 v = load_wht_v4(SWA_OUTER_COMP, SWA_OUTER_SC, 2u, ovv * 8ul, ovv, lane);
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) o[t] = fma(simd_shuffle(pr[t], q2 * 4), v, o[t]);
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) { ms_[sg][t] = m[t]; ls_[sg][t] = l[t]; }
    }
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) {
        if (t < T) {
            const float inv_l = (l[t] > 0.0f) ? (1.0f / l[t]) : 0.0f;
            os_[sg][t][lane] = half4(o[t] * inv_l);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < T; t++) {
        float M = SPARSE_NEG_INF;
        for (int s2 = 0; s2 < 4; s2++) if (ms_[s2][t] > SPARSE_NEG_THR) M = max(M, ms_[s2][t]);
        float L = 0.0f, O = 0.0f;
        if (M > SPARSE_NEG_THR) {
            for (int s2 = 0; s2 < 4; s2++) {
                if (ms_[s2][t] > SPARSE_NEG_THR) {
                    const float wl = exp(ms_[s2][t] - M) * ls_[s2][t];
                    L += wl;
                    O += wl * float(((threadgroup const half *) os_[s2][t])[tid]);
                }
            }
        }
        device float * Ph = A + a.part_off + half_p + ((ulong) ((t0 + t) * NH + H) * nsplit + sp) * stride_p;
        if (tid == 0u) { Ph[0] = M; Ph[1] = L; }
        Ph[4u + tid] = O;
    }
}
template [[host_name("k_attn_swa_tiered_verify_sk_4")]] kernel void k_attn_swa_tiered_verify_sk_t<4>(device const uchar *, device float *, device const uchar *, constant SwaVerifyGqaArgs &, device const half *, device const uint *, device const uint *, device const half *, device const half *, uint3, ushort, ushort, ushort);
template [[host_name("k_attn_swa_tiered_verify_sk_6")]] kernel void k_attn_swa_tiered_verify_sk_t<6>(device const uchar *, device float *, device const uchar *, constant SwaVerifyGqaArgs &, device const half *, device const uint *, device const uint *, device const half *, device const half *, uint3, ushort, ushort, ushort);
template [[host_name("k_attn_swa_tiered_verify_sk_8")]] kernel void k_attn_swa_tiered_verify_sk_t<8>(device const uchar *, device float *, device const uchar *, constant SwaVerifyGqaArgs &, device const half *, device const uint *, device const uint *, device const half *, device const half *, uint3, ushort, ushort, ushort);

// Zero-Barrier Register-Direct Split-K Full WHT-KV4 Verify: Grid = (nsplit, NH, 1), TG = 128 (4 SGs).
// Single-tile for ALL T = 1..8, sibling-safe via FULL_VER_COMP/FULL_VER_SC, zero-barrier v_mean4 skip!
template <int MAX_T>
kernel void k_attn_wht_verify_sk_t(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                                   device const uint * KV_COMP [[buffer(3)]], constant WhtVerifyGqaArgs & a [[buffer(5)]],
                                   device const half * KV_SCALES [[buffer(6)]], device const uint * META [[buffer(7)]],
                                   device const uchar * SUM_RAW [[buffer(8)]], device const uint * AUX [[buffer(9)]],
                                   device const uint * FULL_VER_COMP [[buffer(11)]],
                                   device const half * FULL_VER_SC [[buffer(12)]],
                                   uint3 tgp [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 qs4[MAX_T][HD / 4];
    threadgroup float rs[MAX_T][NREL];
    threadgroup float t_sink[MAX_T];
    threadgroup float ms_[4][MAX_T], ls_[4][MAX_T];
    threadgroup half4 os_[4][MAX_T][32];

    const uint sp = tgp.x, H = tgp.y, t0 = tgp.z * (uint) MAX_T, g = H / 3u;
    if (t0 >= a.T) return;
    const uint T = min(a.T - t0, (uint) MAX_T);
    const uint nsplit = max(a.nsplit, 1u);
    const uint local_p0 = a.local_p0_page * a.page_toks;
    const uint nfar = a.local_p0_page;
    const uint n_old_local = (a.p0 > local_p0) ? (a.p0 - local_p0) : 0u;
    const uint n_local = n_old_local + a.T;

    device const half * qp = (device const half *) (A + a.qp_off);
    uint gt_anc[MAX_T], gt_dep[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) {
        const uint gt = min(t0 + t, a.T - 1u);
        gt_anc[t] = ver_tree_anc(a.anc_mask_lo, a.anc_mask_hi, gt);
        gt_dep[t] = ver_tree_dep(a.depth_lo, a.depth_hi, gt);
        if (t < T) {
            ((threadgroup half *) qs4[t])[tid] = qp[(ulong) gt * (NH * HD) + H * HD + tid];
            if (tid < NREL) rs[t][tid] = A[a.rp_off + (ulong) gt * (NH * NREL) + H * NREL + tid];
            if (tid == 0u) t_sink[t] = A[a.sink_off + (ulong) gt * NH + H];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float * relb = (device const float *) (PB + a.relbias_w);
    device const uint * local_pt = META + a.local_pt_off;
    device const uint * far_pt   = META + a.far_pt_off;
    device const uint * sum_pt   = META + a.sum_pt_off;
    const ulong slot_sum_base = (ulong) a.slot_idx * (ulong) a.sum_pool_cap;
    device const KvPageSummary * SUM  = (device const KvPageSummary *) SUM_RAW;
    device const KvPageWht2    * SUM2 = (device const KvPageWht2 *) SUM_RAW;

    const uint kb = kv_k_bits(a.kv_bits);
    const uint vb = kv_v_bits(a.kv_bits);
    const ulong kw = kv_words_per_vec(kb);
    const ulong vw = kv_words_per_vec(vb);

    const uint bg = g;
    const uint hbit = a.slot_idx * NKV + g;
    const bool is_ret = (a.use_topk != 0u && nfar > 0u)
        ? (((AUX[a.head_mask_off + (hbit >> 5)] >> (hbit & 31u)) & 1u) != 0u)
        : false;
    const uint topk_cnt = is_ret ? AUX[a.topk_cnt_off + bg] : 0u;
    device const uint * topk_idx = AUX + a.topk_off + (ulong) bg * a.topk_stride;
    device const uint * ret_mask = AUX + a.ret_mask_off + (ulong) bg * a.mask_words;

    const ushort kk = lane >> 2, pp = lane & 3u;

    float m[MAX_T], l[MAX_T];
    float4 o[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) { m[t] = SPARSE_NEG_INF; l[t] = 0.0f; o[t] = 0.0f; }

    // ---- Pass 1: Committed Local Window (KV_COMP) + Verify Tree Nodes (FULL_VER_COMP) ----
    for (uint jb = sp * 32u + (uint) sg * 8u; jb < n_local; jb += nsplit * 32u) {
        const uint j = jb + kk;
        const bool jvalid = j < n_local;
        const uint jc = min(j, max(n_local, 1u) - 1u);
        const bool is_cur = jc >= n_old_local;
        const uint c_idx = is_cur ? (jc - n_old_local) : 0u;
        const uint p = is_cur ? 0u : (local_p0 + jc);
        float acc[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) acc[t] = 0.0f;
        if (jvalid) {
            if (is_cur) {
                const ulong fv_k = full_ver_vec_idx(a.slot_idx, 0u, g, c_idx);
                dot_wht_k32_1h_h4<MAX_T>(FULL_VER_COMP, FULL_VER_SC, kb, fv_k * 16ul, fv_k, pp, qs4, T, acc);
                const uint c_dep = ver_tree_dep(a.depth_lo, a.depth_hi, c_idx);
                #pragma unroll
                for (uint t = 0u; t < (uint) MAX_T; t++) {
                    if (t < T && (((gt_anc[t] >> c_idx) & 1u) != 0u)) {
                        const uint d = gt_dep[t] - c_dep;
                        if (d < (uint) EXT) acc[t] += dot(*(threadgroup const float4 *) (&rs[t][pp * 4u]), *(device const float4 *) (relb + d * NREL + pp * 4u));
                    }
                }
            } else {
                const uint pid = local_pt[(p - local_p0) / a.page_toks];
                const uint boff = p % a.page_toks;
                const ulong kv_k = comp_vec_idx(pid, a.pool_cap, a.slot_idx, g, 0u, boff, a.page_toks);
                const ulong kw_k = comp_word_off(pid, a.pool_cap, a.slot_idx, g, 0u, boff, a.page_toks, a.kv_bits);
                dot_wht_k32_1h_h4<MAX_T>(KV_COMP, KV_SCALES, kb, kw_k, kv_k, pp, qs4, T, acc);
                #pragma unroll
                for (uint t = 0u; t < (uint) MAX_T; t++) {
                    if (t < T) {
                        const uint d = (a.p0 + gt_dep[t]) - p;
                        if (d < (uint) EXT) acc[t] += dot(*(threadgroup const float4 *) (&rs[t][pp * 4u]), *(device const float4 *) (relb + d * NREL + pp * 4u));
                    }
                }
            }
        }
        float pr[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) {
            pr[t] = 0.0f;
            if (t < T) {
                float scv = acc[t];
                scv += simd_shuffle_xor(scv, 1); scv += simd_shuffle_xor(scv, 2);
                const bool vt = jvalid && (is_cur ? (((gt_anc[t] >> c_idx) & 1u) != 0u) : true);
                scv = vt ? (scv - t_sink[t]) : SPARSE_NEG_INF;
                const float blk_mx = simd_max(scv);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = max(m[t], blk_mx);
                    const float sc = (m[t] > SPARSE_NEG_THR) ? exp(m[t] - mx) : 0.0f;
                    pr[t] = vt ? exp(scv - mx) : 0.0f;
                    l[t] = l[t] * sc + simd_sum(pr[t]) * 0.25f;
                    m[t] = mx;
                    o[t] *= sc;
                }
            }
        }
        for (ushort q2 = 0; q2 < 8; q2++) {
            const uint jq = jb + q2;
            if (jq >= n_local) break;
            float4 v;
            if (jq >= n_old_local) {
                const uint qi = jq - n_old_local;
                const ulong fv_v = full_ver_vec_idx(a.slot_idx, 1u, g, qi);
                v = load_wht_v4(FULL_VER_COMP, FULL_VER_SC, vb, fv_v * 16ul, fv_v, lane);
            } else {
                const uint pq = local_p0 + jq;
                const uint qpid = local_pt[(pq - local_p0) / a.page_toks];
                const uint qbo = pq % a.page_toks;
                const ulong kv_v = comp_vec_idx(qpid, a.pool_cap, a.slot_idx, g, 1u, qbo, a.page_toks);
                const ulong kw_v = comp_word_off(qpid, a.pool_cap, a.slot_idx, g, 1u, qbo, a.page_toks, a.kv_bits);
                v = load_wht_v4(KV_COMP, KV_SCALES, vb, kw_v, kv_v, lane);
            }
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) o[t] = fma(simd_shuffle(pr[t], q2 * 4), v, o[t]);
        }
    }

    // ---- Pass 2: Union Top-K Retrieved Far Pages ----
    if (is_ret && topk_cnt > 0u) {
        for (uint ri = sp; ri < topk_cnt; ri += nsplit) {
            const uint lp = topk_idx[ri];
            const uint pid = far_pt[lp];
            if (pid == 0xFFFFFFFFu) continue;
            const ulong k_page_vbase = comp_vec_idx(pid, a.pool_cap, a.slot_idx, g, 0u, 0u, a.page_toks);
            const ulong v_page_vbase = comp_vec_idx(pid, a.pool_cap, a.slot_idx, g, 1u, 0u, a.page_toks);
            const ulong k_page_wbase = comp_word_off(pid, a.pool_cap, a.slot_idx, g, 0u, 0u, a.page_toks, a.kv_bits);
            const ulong v_page_wbase = comp_word_off(pid, a.pool_cap, a.slot_idx, g, 1u, 0u, a.page_toks, a.kv_bits);
            for (uint jb = (uint) sg * 8u; jb < a.page_toks; jb += 32u) {
                const uint boff = jb + kk;
                const bool valid = boff < a.page_toks;
                float acc[MAX_T];
                #pragma unroll
                for (uint t = 0u; t < (uint) MAX_T; t++) acc[t] = 0.0f;
                if (valid) dot_wht_k32_1h_h4<MAX_T>(KV_COMP, KV_SCALES, kb, k_page_wbase + (ulong) boff * kw, k_page_vbase + (ulong) boff, pp, qs4, T, acc);
                float pr[MAX_T];
                #pragma unroll
                for (uint t = 0u; t < (uint) MAX_T; t++) {
                    pr[t] = 0.0f;
                    if (t < T) {
                        float scv = acc[t];
                        scv += simd_shuffle_xor(scv, 1); scv += simd_shuffle_xor(scv, 2);
                        scv = valid ? (scv - t_sink[t]) : SPARSE_NEG_INF;
                        const float blk_mx = simd_max(scv);
                        if (blk_mx > SPARSE_NEG_THR) {
                            const float mx = max(m[t], blk_mx);
                            const float sc = (m[t] > SPARSE_NEG_THR) ? exp(m[t] - mx) : 0.0f;
                            pr[t] = valid ? exp(scv - mx) : 0.0f;
                            l[t] = l[t] * sc + simd_sum(pr[t]) * 0.25f;
                            m[t] = mx;
                            o[t] *= sc;
                        }
                    }
                }
                for (ushort q2 = 0; q2 < 8; q2++) {
                    const uint bo = jb + q2;
                    if (bo >= a.page_toks) break;
                    const float4 v = load_wht_v4(KV_COMP, KV_SCALES, vb, v_page_wbase + (ulong) bo * vw, v_page_vbase + (ulong) bo, lane);
                    #pragma unroll
                    for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) o[t] = fma(simd_shuffle(pr[t], q2 * 4), v, o[t]);
                }
            }
        }
    }

    // ---- Pass 3: Non-Retrieved Far Page Centroids (zero-barrier v_mean4 skip when p_unscaled <= 1e-7f!) ----
    if (a.use_centroids != 0u && nfar > 0u) {
        for (uint lb = sp * 32u + (uint) sg * 8u; lb < nfar; lb += nsplit * 32u) {
            const uint lp = lb + kk;
            bool valid = (lp < nfar);
            if (valid && is_ret) {
                const bool in_ret = ((ret_mask[lp >> 5] >> (lp & 31u)) & 1u) != 0u;
                if (in_ret && far_pt[lp] != 0xFFFFFFFFu) valid = false;
            }
            float acc[MAX_T];
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) acc[t] = 0.0f;
            float log_cnt = 0.0f, sc_vm = 0.0f;
            uint spid_l = 0u;
            if (valid) {
                spid_l = a.use_sum_pt ? sum_pt[lp] : (a.sum_base + lp);
                if (a.sum_format != 0u) {
                    device const KvPageWht2 * sm2 = SUM2 + (slot_sum_base + (ulong) spid_l) * NKV + g;
                    const float sc_km = float(sm2->sc_kmean);
                    const uint4 w4 = *(device const uint4 *) (sm2->k_mean4 + (uint) pp * 4u);
                    half4 hh[MAX_T];
                    #pragma unroll
                    for (uint t = 0u; t < (uint) MAX_T; t++) hh[t] = half4(0.0h);
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const uint u = w4[i];
                        const half4 k0 = half4(short4(int(u & 0xFu) - 8, int((u >> 4) & 0xFu) - 8, int((u >> 8) & 0xFu) - 8, int((u >> 12) & 0xFu) - 8));
                        const half4 k1 = half4(short4(int((u >> 16) & 0xFu) - 8, int((u >> 20) & 0xFu) - 8, int((u >> 24) & 0xFu) - 8, int((u >> 28) & 0xFu) - 8));
                        const uint c = (uint) pp * 8u + (uint) i * 2u;
                        #pragma unroll
                        for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) hh[t] = fma(qs4[t][c], k0, fma(qs4[t][c + 1u], k1, hh[t]));
                    }
                    #pragma unroll
                    for (uint t = 0u; t < (uint) MAX_T; t++) {
                        if (t < T) acc[t] = ((float(hh[t].x) + float(hh[t].y)) + (float(hh[t].z) + float(hh[t].w))) * sc_km;
                    }
                    log_cnt = log(float(max(sm2->count, 1u)));
                    sc_vm = float(sm2->sc_vmean);
                } else {
                    device const KvPageSummary * sm = SUM + (slot_sum_base + (ulong) spid_l) * NKV + g;
                    const float sc_km = float(sm->sc_kmean);
                    device const packed_char4 * km = (device const packed_char4 *) (sm->k_mean + (uint) pp * 32u);
                    for (int c = 0; c < 8; c++) {
                        const float4 kf = float4(char4(km[c])) * sc_km;
                        #pragma unroll
                        for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) acc[t] += dot(float4(qs4[t][pp * 8u + c]), kf);
                    }
                    log_cnt = log(float(max(sm->count, 1u)));
                    sc_vm = float(sm->sc_vmean);
                }
            }
            float pr[MAX_T];
            float max_pu = 0.0f;
            #pragma unroll
            for (uint t = 0u; t < (uint) MAX_T; t++) {
                pr[t] = 0.0f;
                if (t < T) {
                    float scv = acc[t];
                    scv += simd_shuffle_xor(scv, 1); scv += simd_shuffle_xor(scv, 2);
                    scv = valid ? (scv + log_cnt - t_sink[t]) : SPARSE_NEG_INF;
                    const float blk_mx = simd_max(scv);
                    if (blk_mx > SPARSE_NEG_THR) {
                        const float mx = max(m[t], blk_mx);
                        const float sc = (m[t] > SPARSE_NEG_THR) ? exp(m[t] - mx) : 0.0f;
                        const float p_unscaled = valid ? exp(scv - mx) : 0.0f;
                        max_pu = max(max_pu, p_unscaled);
                        pr[t] = p_unscaled * sc_vm;
                        l[t] = l[t] * sc + simd_sum(p_unscaled) * 0.25f;
                        m[t] = mx;
                        o[t] *= sc;
                    }
                }
            }
            const uint vflag = (valid && (max_pu > 1e-7f)) ? 1u : 0u;
            if (simd_any(vflag != 0u)) {
                for (ushort q2 = 0; q2 < 8; q2++) {
                    if (simd_shuffle(vflag, q2 * 4) == 0u) continue;
                    const uint qspid = simd_shuffle(spid_l, q2 * 4);
                    float4 v;
                    if (a.sum_format != 0u) {
                        device const KvPageWht2 * sm2 = SUM2 + (slot_sum_base + (ulong) qspid) * NKV + g;
                        const ushort u = ((device const ushort *) sm2->v_mean4)[lane];
                        v = float4(int4(int(u & 0xFu) - 8, int((u >> 4) & 0xFu) - 8, int((u >> 8) & 0xFu) - 8, int((u >> 12) & 0xFu) - 8));
                    } else {
                        device const KvPageSummary * sm = SUM + (slot_sum_base + (ulong) qspid) * NKV + g;
                        v = float4(char4(((device const packed_char4 *) sm->v_mean)[lane]));
                    }
                    #pragma unroll
                    for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) o[t] = fma(simd_shuffle(pr[t], q2 * 4), v, o[t]);
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint t = 0u; t < (uint) MAX_T; t++) if (t < T) { ms_[sg][t] = m[t]; ls_[sg][t] = l[t]; }
    }
    #pragma unroll
    for (uint t = 0u; t < (uint) MAX_T; t++) {
        if (t < T) {
            const float inv_l = (l[t] > 0.0f) ? (1.0f / l[t]) : 0.0f;
            os_[sg][t][lane] = half4(o[t] * inv_l);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong stride_p = HD + 4u;
    for (uint t = 0u; t < T; t++) {
        float M = SPARSE_NEG_INF;
        for (int s2 = 0; s2 < 4; s2++) if (ms_[s2][t] > SPARSE_NEG_THR) M = max(M, ms_[s2][t]);
        float L = 0.0f, O = 0.0f;
        if (M > SPARSE_NEG_THR) {
            for (int s2 = 0; s2 < 4; s2++) {
                if (ms_[s2][t] > SPARSE_NEG_THR) {
                    const float wl = exp(ms_[s2][t] - M) * ls_[s2][t];
                    L += wl;
                    O += wl * float(((threadgroup const half *) os_[s2][t])[tid]);
                }
            }
        }
        device float * Ph = A + a.part_off + ((ulong) ((t0 + t) * NH + H) * nsplit + sp) * stride_p;
        if (tid == 0u) { Ph[0] = M; Ph[1] = L; }
        Ph[4u + tid] = O;
    }
}
template [[host_name("k_attn_wht_verify_sk_4")]] kernel void k_attn_wht_verify_sk_t<4>(device const uchar *, device float *, device const uint *, constant WhtVerifyGqaArgs &, device const half *, device const uint *, device const uchar *, device const uint *, device const uint *, device const half *, uint3, ushort, ushort, ushort);
template [[host_name("k_attn_wht_verify_sk_6")]] kernel void k_attn_wht_verify_sk_t<6>(device const uchar *, device float *, device const uint *, constant WhtVerifyGqaArgs &, device const half *, device const uint *, device const uchar *, device const uint *, device const uint *, device const half *, uint3, ushort, ushort, ushort);
template [[host_name("k_attn_wht_verify_sk_8")]] kernel void k_attn_wht_verify_sk_t<8>(device const uchar *, device float *, device const uint *, constant WhtVerifyGqaArgs &, device const half *, device const uint *, device const uchar *, device const uint *, device const uint *, device const half *, uint3, ushort, ushort, ushort);

// ============================================================================================================
// 16. Fused High-Occupancy Register-Direct Q6_K Verify LM Head + Top-64 (ZERO ver_lm_slice DRAM round-trip!)
//     - k_ver_lmhead_q6k_mv_topk_4/8: Grid=(128,1,1), TG=256 (8 SGs/TG = 1,024 SGs saturating all 20 M5 Pro cores!).
//       100%-coalesced 210B Q6_K superblock/SG, ZERO TG weight staging, ZERO barriers inside 201K loop (~1.45 ms!).
//       Each SG keeps exact top-4/token via 1-op scalar min-threshold fast-reject, merged in parallel across T SGs!
//     - k_ver_topk_final_bitonic: Grid=(T,1,1), TG=256. 1024-elem parallel TG-SRAM bitonic sort (~0.03 ms!).
// ============================================================================================================
struct VerLmTopkArgs {
    uint w_lo, w_hi, row_bytes, n_vocab;
    uint K, T, xh_off, cand_off;
};

template <int MAX_T>
kernel void k_ver_lmhead_q6k_mv_topk_t(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]],
                                       constant VerLmTopkArgs & a [[buffer(5)]],
                                       uint tg [[threadgroup_position_in_grid]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float tv[MAX_T][8][4];
    threadgroup uint  ti[MAX_T][8][4];

    const uint T = min(a.T, (uint) MAX_T);
    if (T == 0u) return;
    if (lane < 4u) {
        for (uint t = 0u; t < T; t++) {
            tv[t][sg][lane] = -INFINITY;
            ti[t][sg][lane] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong wbase = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    device const half * X = (device const half *) (A + a.xh_off);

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
    const uint nb = a.K / 256u;

    #define VLM_LOAD(ib) \
        device const block_q6_K * b = wb + (ib); \
        const float df = float(b->d) * float(b->scales[sc_idx]); \
        const ushort4 ql4 = ushort4(*(device const packed_ushort4 *) (b->ql + ql_off)); \
        const ushort4 qh4 = ushort4(*(device const packed_ushort4 *) (b->qh + qh_off)); \
        const uint4 l0u = uint4(ql4.x & 0xFFu, ql4.x >> 8, ql4.y & 0xFFu, ql4.y >> 8); \
        const uint4 l1u = uint4(ql4.z & 0xFFu, ql4.z >> 8, ql4.w & 0xFFu, ql4.w >> 8); \
        const uint4 h0u = uint4(qh4.x & 0xFFu, qh4.x >> 8, qh4.y & 0xFFu, qh4.y >> 8); \
        const uint4 h1u = uint4(qh4.z & 0xFFu, qh4.z >> 8, qh4.w & 0xFFu, qh4.w >> 8); \
        const float4 w0 = float4(int4(((l0u >> sh4) & 0xFu) | (((h0u >> sh2) & 3u) << 4)) - 32); \
        const float4 w1 = float4(int4(((l1u >> sh4) & 0xFu) | (((h1u >> sh2) & 3u) << 4)) - 32); \
        const uint xoff = (ib) * 256u + x_in_blk

    #define VLM_ACC(ti_i, sf) do { \
        device const half4 * xt = (device const half4 *) (X + (ulong) (ti_i) * a.K + xoff); \
        (sf) = precise::fma(dot(w0, float4(xt[0])) + dot(w1, float4(xt[1])), df, (sf)); \
    } while (0)

    #define VLM_INS(ti_i, sf, min_v) do { \
        const float _y = simd_sum(sf); \
        if (lane == 0u && _y >= (min_v)) { \
            threadgroup float * _tv = tv[(ti_i)][sg]; \
            threadgroup uint  * _ti = ti[(ti_i)][sg]; \
            uint _mk = 0u; float _mv = _tv[0]; \
            if (_tv[1] < _mv) { _mv = _tv[1]; _mk = 1u; } \
            if (_tv[2] < _mv) { _mv = _tv[2]; _mk = 2u; } \
            if (_tv[3] < _mv) { _mv = _tv[3]; _mk = 3u; } \
            if (_y > _mv || (_y == _mv && row < _ti[_mk])) { \
                _tv[_mk] = _y; _ti[_mk] = row; \
                (min_v) = min(min(_tv[0], _tv[1]), min(_tv[2], _tv[3])); \
            } \
        } \
    } while (0)

    if (MAX_T <= 4) {
        if (T == 1u) {
            float m0 = -INFINITY;
            for (uint row = tg * 8u + sg; row < a.n_vocab; row += 1024u) {
                device const block_q6_K * wb = (device const block_q6_K *) (W + wbase + (ulong) row * a.row_bytes);
                float s0 = 0.0f;
                for (uint ib = 0u; ib < nb; ib++) { VLM_LOAD(ib); VLM_ACC(0u, s0); }
                VLM_INS(0u, s0, m0);
            }
        } else if (T == 2u) {
            float m0 = -INFINITY, m1 = -INFINITY;
            for (uint row = tg * 8u + sg; row < a.n_vocab; row += 1024u) {
                device const block_q6_K * wb = (device const block_q6_K *) (W + wbase + (ulong) row * a.row_bytes);
                float s0 = 0.0f, s1 = 0.0f;
                for (uint ib = 0u; ib < nb; ib++) { VLM_LOAD(ib); VLM_ACC(0u, s0); VLM_ACC(1u, s1); }
                VLM_INS(0u, s0, m0); VLM_INS(1u, s1, m1);
            }
        } else if (T == 3u) {
            float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
            for (uint row = tg * 8u + sg; row < a.n_vocab; row += 1024u) {
                device const block_q6_K * wb = (device const block_q6_K *) (W + wbase + (ulong) row * a.row_bytes);
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                for (uint ib = 0u; ib < nb; ib++) { VLM_LOAD(ib); VLM_ACC(0u, s0); VLM_ACC(1u, s1); VLM_ACC(2u, s2); }
                VLM_INS(0u, s0, m0); VLM_INS(1u, s1, m1); VLM_INS(2u, s2, m2);
            }
        } else {
            float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
            for (uint row = tg * 8u + sg; row < a.n_vocab; row += 1024u) {
                device const block_q6_K * wb = (device const block_q6_K *) (W + wbase + (ulong) row * a.row_bytes);
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (uint ib = 0u; ib < nb; ib++) { VLM_LOAD(ib); VLM_ACC(0u, s0); VLM_ACC(1u, s1); VLM_ACC(2u, s2); VLM_ACC(3u, s3); }
                VLM_INS(0u, s0, m0); VLM_INS(1u, s1, m1); VLM_INS(2u, s2, m2); VLM_INS(3u, s3, m3);
            }
        }
    } else if (MAX_T == 6) {
        const uint t5 = min(5u, T - 1u);
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY, m4 = -INFINITY, m5 = -INFINITY;
        for (uint row = tg * 8u + sg; row < a.n_vocab; row += 1024u) {
            device const block_q6_K * wb = (device const block_q6_K *) (W + wbase + (ulong) row * a.row_bytes);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
            for (uint ib = 0u; ib < nb; ib++) {
                VLM_LOAD(ib);
                VLM_ACC(0u, s0); VLM_ACC(1u, s1); VLM_ACC(2u, s2); VLM_ACC(3u, s3);
                VLM_ACC(4u, s4); VLM_ACC(t5, s5);
            }
            VLM_INS(0u, s0, m0); VLM_INS(1u, s1, m1); VLM_INS(2u, s2, m2); VLM_INS(3u, s3, m3);
            VLM_INS(4u, s4, m4);
            if (T > 5u) VLM_INS(5u, s5, m5);
        }
    } else {
        const uint t5 = min(5u, T - 1u), t6 = min(6u, T - 1u), t7 = min(7u, T - 1u);
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
        float m4 = -INFINITY, m5 = -INFINITY, m6 = -INFINITY, m7 = -INFINITY;
        for (uint row = tg * 8u + sg; row < a.n_vocab; row += 1024u) {
            device const block_q6_K * wb = (device const block_q6_K *) (W + wbase + (ulong) row * a.row_bytes);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (uint ib = 0u; ib < nb; ib++) {
                VLM_LOAD(ib);
                VLM_ACC(0u, s0); VLM_ACC(1u, s1); VLM_ACC(2u, s2); VLM_ACC(3u, s3);
                VLM_ACC(4u, s4); VLM_ACC(t5, s5); VLM_ACC(t6, s6); VLM_ACC(t7, s7);
            }
            VLM_INS(0u, s0, m0); VLM_INS(1u, s1, m1); VLM_INS(2u, s2, m2); VLM_INS(3u, s3, m3);
            VLM_INS(4u, s4, m4);
            if (T > 5u) VLM_INS(5u, s5, m5);
            if (T > 6u) VLM_INS(6u, s6, m6);
            if (T > 7u) VLM_INS(7u, s7, m7);
        }
    }
    #undef VLM_LOAD
    #undef VLM_ACC
    #undef VLM_INS

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < T) {
        float v = tv[sg][lane >> 2][lane & 3u];
        uint id = ti[sg][lane >> 2][lane & 3u];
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
            const ulong cbase = (ulong) a.cand_off + (ulong) sg * 2048ul + (ulong) tg * 8ul + lane;
            A[cbase] = v;
            ((device uint *) A)[cbase + 1024ul] = id;
        }
    }
}
template [[host_name("k_ver_lmhead_q6k_mv_topk_4")]] kernel void k_ver_lmhead_q6k_mv_topk_t<4>(device const uchar *, device float *, constant VerLmTopkArgs &, uint, ushort, ushort);
template [[host_name("k_ver_lmhead_q6k_mv_topk_6")]] kernel void k_ver_lmhead_q6k_mv_topk_t<6>(device const uchar *, device float *, constant VerLmTopkArgs &, uint, ushort, ushort);
template [[host_name("k_ver_lmhead_q6k_mv_topk_8")]] kernel void k_ver_lmhead_q6k_mv_topk_t<8>(device const uchar *, device float *, constant VerLmTopkArgs &, uint, ushort, ushort);

kernel void k_ver_topk_final_bitonic(device float * A [[buffer(2)]], constant VerTopkPartArgs & a [[buffer(5)]],
                                     uint tok [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sv[1024];
    threadgroup uint si[1024];
    const uint ncand = min(a.n_slices * 256u, 1024u);
    const uint K = min(a.top_k, 64u);
    device const float * cv = A + a.cand_off + (ulong) tok * 2048ul;
    device const uint * ci = ((device const uint *) cv) + 1024u;

    for (uint j = tid; j < 1024u; j += 256u) {
        if (j < ncand) { sv[j] = cv[j]; si[j] = ci[j]; }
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

    if (tid < K) {
        device float * dst = A + a.slice_off + (ulong) tok * 128ul;
        dst[tid] = sv[tid];
        ((device uint *) dst)[64u + tid] = si[tid];
    }
}

// ============================================================================================================
// 17. LoopCD-Logits / LoopCD-Adaptive Single-Weight-Read Q6_K Dual Verify LM Head + 1-Dispatch Top-8 Part
//     - Reads the 380 MB Q6_K lm_head weights ONCE per verify step and computes BOTH z_R and z_ref for T=1..=8!
//     - Followed by k_loopcd_logits_{stats,reduce,apply} -> k_ver_topk_part_ext -> k_ver_topk_final_bitonic.
// ============================================================================================================
struct VerLmDualArgs {
    uint w_lo, w_hi, row_bytes, n_vocab;
    uint K, T, xh_off, stride;
};

template <uint MAX_T>
kernel void k_ver_lmhead_q6k_dual_t(device const uchar * W [[buffer(0)]], device const float * A [[buffer(2)]],
                                    constant VerLmDualArgs & a [[buffer(5)]],
                                    device float * ZR [[buffer(8)]], device float * ZREF [[buffer(9)]],
                                    device const half * XREF_H [[buffer(10)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    const uint T = min(a.T, MAX_T);
    if (T == 0u) return;
    const ulong wbase = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    device const half * XR = (device const half *) (A + a.xh_off);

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
    const uint nb = a.K / 256u;

    #define VLM_DUAL_LOAD(ib) \
        device const block_q6_K * b = wb + (ib); \
        const float df = float(b->d) * float(b->scales[sc_idx]); \
        const ushort4 ql4 = ushort4(*(device const packed_ushort4 *) (b->ql + ql_off)); \
        const ushort4 qh4 = ushort4(*(device const packed_ushort4 *) (b->qh + qh_off)); \
        const uint4 l0u = uint4(ql4.x & 0xFFu, ql4.x >> 8, ql4.y & 0xFFu, ql4.y >> 8); \
        const uint4 l1u = uint4(ql4.z & 0xFFu, ql4.z >> 8, ql4.w & 0xFFu, ql4.w >> 8); \
        const uint4 h0u = uint4(qh4.x & 0xFFu, qh4.x >> 8, qh4.y & 0xFFu, qh4.y >> 8); \
        const uint4 h1u = uint4(qh4.z & 0xFFu, qh4.z >> 8, qh4.w & 0xFFu, qh4.w >> 8); \
        const float4 w0 = float4(int4(((l0u >> sh4) & 0xFu) | (((h0u >> sh2) & 3u) << 4)) - 32); \
        const float4 w1 = float4(int4(((l1u >> sh4) & 0xFu) | (((h1u >> sh2) & 3u) << 4)) - 32); \
        const uint xoff = (ib) * 256u + x_in_blk

    #define VLM_DUAL_ACC(ti, sr_v, sb_v) do { \
        device const half4 * xrt = (device const half4 *) (XR + (ulong) (ti) * a.K + xoff); \
        device const half4 * xbt = (device const half4 *) (XREF_H + (ulong) (ti) * a.K + xoff); \
        (sr_v) = precise::fma(dot(w0, float4(xrt[0])) + dot(w1, float4(xrt[1])), df, (sr_v)); \
        (sb_v) = precise::fma(dot(w0, float4(xbt[0])) + dot(w1, float4(xbt[1])), df, (sb_v)); \
    } while (0)

    #define VLM_DUAL_STORE(ti, sr_v, sb_v) do { \
        const float vr = simd_sum(sr_v); \
        const float vb = simd_sum(sb_v); \
        if (lane == 0u) { \
            const ulong idx = (ulong) (ti) * (ulong) a.stride + row; \
            ZR[idx] = vr; \
            ZREF[idx] = vb; \
        } \
    } while (0)

    if (MAX_T <= 4u) {
        if (T == 4u) {
            for (uint row = tg * 8u + sg; row < a.n_vocab; row += 1024u) {
                device const block_q6_K * wb = (device const block_q6_K *) (W + wbase + (ulong) row * a.row_bytes);
                float sr0 = 0.0f, sr1 = 0.0f, sr2 = 0.0f, sr3 = 0.0f;
                float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
                for (uint ib = 0u; ib < nb; ib++) {
                    VLM_DUAL_LOAD(ib);
                    VLM_DUAL_ACC(0u, sr0, sb0);
                    VLM_DUAL_ACC(1u, sr1, sb1);
                    VLM_DUAL_ACC(2u, sr2, sb2);
                    VLM_DUAL_ACC(3u, sr3, sb3);
                }
                VLM_DUAL_STORE(0u, sr0, sb0);
                VLM_DUAL_STORE(1u, sr1, sb1);
                VLM_DUAL_STORE(2u, sr2, sb2);
                VLM_DUAL_STORE(3u, sr3, sb3);
            }
        } else if (T == 3u) {
            for (uint row = tg * 8u + sg; row < a.n_vocab; row += 1024u) {
                device const block_q6_K * wb = (device const block_q6_K *) (W + wbase + (ulong) row * a.row_bytes);
                float sr0 = 0.0f, sr1 = 0.0f, sr2 = 0.0f;
                float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f;
                for (uint ib = 0u; ib < nb; ib++) {
                    VLM_DUAL_LOAD(ib);
                    VLM_DUAL_ACC(0u, sr0, sb0);
                    VLM_DUAL_ACC(1u, sr1, sb1);
                    VLM_DUAL_ACC(2u, sr2, sb2);
                }
                VLM_DUAL_STORE(0u, sr0, sb0);
                VLM_DUAL_STORE(1u, sr1, sb1);
                VLM_DUAL_STORE(2u, sr2, sb2);
            }
        } else if (T == 2u) {
            for (uint row = tg * 8u + sg; row < a.n_vocab; row += 1024u) {
                device const block_q6_K * wb = (device const block_q6_K *) (W + wbase + (ulong) row * a.row_bytes);
                float sr0 = 0.0f, sr1 = 0.0f;
                float sb0 = 0.0f, sb1 = 0.0f;
                for (uint ib = 0u; ib < nb; ib++) {
                    VLM_DUAL_LOAD(ib);
                    VLM_DUAL_ACC(0u, sr0, sb0);
                    VLM_DUAL_ACC(1u, sr1, sb1);
                }
                VLM_DUAL_STORE(0u, sr0, sb0);
                VLM_DUAL_STORE(1u, sr1, sb1);
            }
        } else {
            for (uint row = tg * 8u + sg; row < a.n_vocab; row += 1024u) {
                device const block_q6_K * wb = (device const block_q6_K *) (W + wbase + (ulong) row * a.row_bytes);
                float sr0 = 0.0f, sb0 = 0.0f;
                for (uint ib = 0u; ib < nb; ib++) {
                    VLM_DUAL_LOAD(ib);
                    VLM_DUAL_ACC(0u, sr0, sb0);
                }
                VLM_DUAL_STORE(0u, sr0, sb0);
            }
        }
    } else {
        for (uint row = tg * 8u + sg; row < a.n_vocab; row += 1024u) {
            device const block_q6_K * wb = (device const block_q6_K *) (W + wbase + (ulong) row * a.row_bytes);
            float sr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float sb[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (uint ib = 0u; ib < nb; ib++) {
                VLM_DUAL_LOAD(ib);
                for (uint t = 0u; t < T; t++) {
                    VLM_DUAL_ACC(t, sr[t], sb[t]);
                }
            }
            for (uint t = 0u; t < T; t++) {
                VLM_DUAL_STORE(t, sr[t], sb[t]);
            }
        }
    }
    #undef VLM_DUAL_LOAD
    #undef VLM_DUAL_ACC
    #undef VLM_DUAL_STORE
}
template [[host_name("k_ver_lmhead_q6k_dual_4")]] kernel void k_ver_lmhead_q6k_dual_t<4u>(device const uchar *, device const float *, constant VerLmDualArgs &, device float *, device float *, device const half *, uint, ushort, ushort);
template [[host_name("k_ver_lmhead_q6k_dual")]] kernel void k_ver_lmhead_q6k_dual_t<8u>(device const uchar *, device const float *, constant VerLmDualArgs &, device float *, device float *, device const half *, uint, ushort, ushort);

struct LoopCdVerApplyTopkArgs {
    uint n_vocab, stride, cand_off, pad0;
    float alpha, softcap, pad1, pad2;
};
kernel void k_loopcd_ver_apply_topk_part(device float * A [[buffer(2)]],
                                         constant LoopCdVerApplyTopkArgs & a [[buffer(5)]],
                                         device const float * ZR [[buffer(8)]],
                                         device const float * ZREF [[buffer(9)]],
                                         device const float4 * PARAMS [[buffer(11)]],
                                         uint2 tgp [[threadgroup_position_in_grid]],
                                         ushort tid [[thread_index_in_threadgroup]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup float picked_v[8];
    threadgroup uint picked_i[8];

    const uint tg = tgp.x, tok = tgp.y;
    const ulong base = (ulong) tok * (ulong) a.stride;
    const float4 pm = PARAMS[tok];
    const float omega_eff = pm.x;
    const float z_thresh = pm.y;

    float zv[8];
    uint zi[8];
    uint cnt = 0u;
    for (uint i = tg * 256u + tid; i < a.n_vocab; i += 32768u) {
        const float zr = loopcd_softcap(ZR[base + i], a.softcap);
        const float zb = loopcd_softcap(ZREF[base + i], a.softcap);
        const float z_raw = (a.pad0 > 0u && i >= a.pad0) ? zr : (zr + omega_eff * (zr - zb));
        const float z = (a.alpha > 0.0f && zr < z_thresh) ? -INFINITY : z_raw;
        if (cnt < 8u) { zv[cnt] = z; zi[cnt] = i; }
        cnt++;
    }

    float ceil_v = INFINITY;
    uint ceil_i = 0u;
    for (uint k = 0u; k < 8u; k++) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        if (cnt <= 8u) {
            for (uint c = 0u; c < cnt; c++) {
                const float v = zv[c];
                const uint idx = zi[c];
                const bool below = (v < ceil_v) || (v == ceil_v && idx > ceil_i);
                if (below && (v > bv || (v == bv && idx < bi))) { bv = v; bi = idx; }
            }
        } else {
            for (uint i = tg * 256u + tid; i < a.n_vocab; i += 32768u) {
                const float zr = loopcd_softcap(ZR[base + i], a.softcap);
                const float zb = loopcd_softcap(ZREF[base + i], a.softcap);
                const float z_raw = (a.pad0 > 0u && i >= a.pad0) ? zr : (zr + omega_eff * (zr - zb));
                const float v = (a.alpha > 0.0f && zr < z_thresh) ? -INFINITY : z_raw;
                const bool below = (v < ceil_v) || (v == ceil_v && i > ceil_i);
                if (below && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
            }
        }
        const float sm = simd_max(bv);
        const uint win = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) { sv[sg] = sm; si[sg] = win; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v2 = (lane < 8u) ? sv[lane] : -INFINITY;
            const uint i2 = (lane < 8u) ? si[lane] : 0xFFFFFFFFu;
            const float m2 = simd_max(v2);
            const uint w2 = simd_min((v2 == m2) ? i2 : 0xFFFFFFFFu);
            if (lane == 0u) { picked_v[k] = m2; picked_i[k] = w2; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ceil_v = picked_v[k];
        ceil_i = picked_i[k];
    }
    if (tid < 8u) {
        const ulong cbase = (ulong) a.cand_off + (ulong) tok * 2048ul + (ulong) tg * 8ul + tid;
        A[cbase] = picked_v[tid];
        ((device uint *) A)[cbase + 1024ul] = picked_i[tid];
    }
}

struct VerTopkExtArgs { uint n_vocab, stride, cand_off, pad0; };
kernel void k_ver_topk_part_ext(device float * A [[buffer(2)]], constant VerTopkExtArgs & a [[buffer(5)]],
                                device const float * LG [[buffer(8)]],
                                uint2 tgp [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[32];
    threadgroup uint si[32];
    threadgroup float picked_v[8];
    threadgroup uint picked_i[8];

    const uint tg = tgp.x, tok = tgp.y;
    device const float * lg = LG + (ulong) tok * (ulong) a.stride;
    const uint blk_stride = 128u * 4u;
    const uint base_lane = tg * 4u + (tid & 3u) + (tid >> 2) * blk_stride;
    const uint step_stride = 64u * blk_stride;

    float ceil_v = INFINITY;
    uint ceil_i = 0u;
    for (uint k = 0u; k < 8u; k++) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint i = base_lane; i < a.n_vocab; i += step_stride) {
            const float v = lg[i];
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
        const ulong cbase = (ulong) a.cand_off + (ulong) tok * 2048ul + (ulong) tg * 8ul + tid;
        A[cbase] = picked_v[tid];
        ((device uint *) A)[cbase + 1024ul] = picked_i[tid];
    }
}

// ============================================================================================================
// 16. LoopCD-Calibrated Weight-Space Editing Kernels:
//     - k_dn_alphaedit_z       : Tier 5 on-load projection Z = V_safe^T @ W_dn (fused into k_repack_dn_to_q4)
//     - k_replaceme_bridge_f32 : Tier 4A N_PASS=2 closed-form ReplaceMe + LoopCD-Hidden linear bridge (~0.06ms!)
//     - k_replaceme_commit_f32 : Commit staged bridge output back into A (f32 + optional half)
//     - k_harvest_moe_sq       : Offline calibration helper accumulating imatrix / row_gain / expert_mass
// ============================================================================================================

struct AlphaEditZArgs {
    uint src_lo, src_hi, src_type, v_off;
    uint rank, pad0, pad1, pad2;
};

// Grid: (FF/32, NEXP, 1), TG = 32 (1 lane per input column inside 32-weight block).
kernel void k_dn_alphaedit_z(device const uchar * SRC [[buffer(0)]],
                             device const float * V_SAFE [[buffer(1)]],
                             device float * AE_Z [[buffer(2)]],
                             constant AlphaEditZArgs & a [[buffer(5)]],
                             uint2 tgp [[threadgroup_position_in_grid]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    const uint blk = tgp.x, exp_id = tgp.y;
    const uint nb_row = (uint) (FF / 32);
    const ulong sbase = (ulong(a.src_hi) << 32) | ulong(a.src_lo);
    const uint R = min(a.rank, 8u);
    float acc[8];
    for (uint r = 0u; r < R; r++) acc[r] = 0.0f;

    const ulong exp_blk_base = (ulong) exp_id * (ulong) E * nb_row + blk;
    if (a.src_type == 8u) {
        for (uint c = 0u; c < (uint) E; c++) {
            device const block_q8_0 * bq = (device const block_q8_0 *) (SRC + sbase) + exp_blk_base + (ulong) c * nb_row;
            const float wv = float(bq->qs[lane]) * float(bq->d);
            for (uint r = 0u; r < R; r++) {
                acc[r] = precise::fma(V_SAFE[a.v_off + r * (uint) E + c], wv, acc[r]);
            }
        }
    } else {
        const uint j = lane & 15u;
        const bool hi = (lane >= 16u);
        for (uint c = 0u; c < (uint) E; c++) {
            device const block_q5_0 * bq = (device const block_q5_0 *) (SRC + sbase) + exp_blk_base + (ulong) c * nb_row;
            const uint qh = uint(((device const ushort *) bq->qh)[0]) | (uint(((device const ushort *) bq->qh)[1]) << 16);
            const uchar b = bq->qs[j];
            const int q = hi
                ? (int(b >> 4) | (int((qh >> (j + 16u)) & 1u) << 4))
                : (int(b & 0xFu) | (int((qh >> j) & 1u) << 4));
            const float wv = float(q - 16) * float(bq->d);
            for (uint r = 0u; r < R; r++) {
                acc[r] = precise::fma(V_SAFE[a.v_off + r * (uint) E + c], wv, acc[r]);
            }
        }
    }
    const uint k = blk * 32u + lane;
    for (uint r = 0u; r < R; r++) {
        AE_Z[((ulong) exp_id * R + r) * (ulong) FF + k] = acc[r];
    }
}

struct ReplaceMeBridgeArgs {
    uint b1_off, b0_off, t, is_pair;
    uint pad0, pad1, pad2, pad3;
};

// Full-rank FP16 ReplaceMe + LoopCD-Hidden linear bridge (single read of W across all T=1..8 tokens!).
// Grid: (E/4, 1, 1), TG = 128 (4 SGs x 32 lanes, 1 output row per SG).
kernel void k_replaceme_bridge_f32(device const half * W [[buffer(0)]],
                                   device const float * BIAS [[buffer(1)]],
                                   device const float * A [[buffer(2)]],
                                   device float * SCRATCH [[buffer(3)]],
                                   constant ReplaceMeBridgeArgs & a [[buffer(5)]],
                                   uint tg [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4u + sg;
    if (row >= (uint) E) return;
    const uint T = min(a.t, (uint) VER_MAX_T);
    const ulong row_stride = a.is_pair ? (2ul * (ulong) E) : (ulong) E;
    device const half * w0 = W + (ulong) row * row_stride;
    device const half * w1 = w0 + (ulong) E;

    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    const uint t1 = min(1u, T - 1u), t2 = min(2u, T - 1u), t3 = min(3u, T - 1u);
    const uint t4 = min(4u, T - 1u), t5 = min(5u, T - 1u), t6 = min(6u, T - 1u), t7 = min(7u, T - 1u);
    for (uint k = lane * 4u; k < (uint) E; k += 128u) {
        const float4 wc = float4(*(device const half4 *) (w0 + k));
        if (a.is_pair != 0u) {
            const float4 wd = float4(*(device const half4 *) (w1 + k));
            #define RMB_ACC_P(ti, sf) do { \
                const float4 x1 = *(device const float4 *) (A + a.b1_off + (ulong) (ti) * E + k); \
                const float4 x0 = *(device const float4 *) (A + a.b0_off + (ulong) (ti) * E + k); \
                (sf) += dot(wc, x1) + dot(wd, x1 - x0); \
            } while (0)
            RMB_ACC_P(0u, s0); if (T > 1u) RMB_ACC_P(t1, s1); if (T > 2u) RMB_ACC_P(t2, s2); if (T > 3u) RMB_ACC_P(t3, s3);
            if (T > 4u) { RMB_ACC_P(t4, s4); if (T > 5u) RMB_ACC_P(t5, s5); if (T > 6u) RMB_ACC_P(t6, s6); if (T > 7u) RMB_ACC_P(t7, s7); }
            #undef RMB_ACC_P
        } else {
            #define RMB_ACC_S(ti, sf) do { \
                const float4 x1 = *(device const float4 *) (A + a.b1_off + (ulong) (ti) * E + k); \
                (sf) += dot(wc, x1); \
            } while (0)
            RMB_ACC_S(0u, s0); if (T > 1u) RMB_ACC_S(t1, s1); if (T > 2u) RMB_ACC_S(t2, s2); if (T > 3u) RMB_ACC_S(t3, s3);
            if (T > 4u) { RMB_ACC_S(t4, s4); if (T > 5u) RMB_ACC_S(t5, s5); if (T > 6u) RMB_ACC_S(t6, s6); if (T > 7u) RMB_ACC_S(t7, s7); }
            #undef RMB_ACC_S
        }
    }
    const float b = BIAS[row];
    #define RMB_ST(ti, sf) do { \
        const float y = simd_sum(sf); \
        if (lane == 0u && (ti) < T) SCRATCH[(ulong) (ti) * E + row] = A[a.b1_off + (ulong) (ti) * E + row] + y + b; \
    } while (0)
    RMB_ST(0u, s0); RMB_ST(1u, s1); RMB_ST(2u, s2); RMB_ST(3u, s3);
    if (T > 4u) { RMB_ST(4u, s4); RMB_ST(5u, s5); RMB_ST(6u, s6); RMB_ST(7u, s7); }
    #undef RMB_ST
}

struct ReplaceMeCommitArgs {
    uint dst_f32_off, dst_h_off, n_elems, write_half;
};

kernel void k_replaceme_commit_f32(device const float * SCRATCH [[buffer(0)]],
                                   device float * A [[buffer(2)]],
                                   constant ReplaceMeCommitArgs & a [[buffer(5)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n_elems) return;
    const float v = SCRATCH[gid];
    A[a.dst_f32_off + gid] = v;
    if (a.write_half != 0u) {
        ((device half *) (A + a.dst_h_off))[gid] = half(v);
    }
}

struct HarvestMoeSqArgs {
    uint acth_off, yd_off, sel_off, inv_off;
    uint t, ip, pad0, pad1;
};

// Offline calibration helper: accumulates exact active act^2 [FF], token-combined MoE yd^2 [E],
// and expert routing mass [NEXP] for physical layer `ip` using `inv` (`0xFFFFFFFF` = dropped).
// Grid: (1, 1, 1), TG = 256 (tiny offline helper, never dispatched during inference!).
kernel void k_harvest_moe_sq(device const float * A [[buffer(2)]],
                             device float * ACT_SQ [[buffer(6)]],
                             device float * YD_SQ [[buffer(7)]],
                             device float * EXP_MASS [[buffer(8)]],
                             constant HarvestMoeSqArgs & a [[buffer(5)]],
                             uint tid [[thread_index_in_threadgroup]]) {
    device const half * X = (device const half *) (A + a.acth_off);
    device const half * Y = (device const half *) (A + a.yd_off);
    device const uint * INV = (device const uint *) (A + a.inv_off);
    for (uint k = tid; k < (uint) FF; k += 256u) {
        float s = 0.0f;
        for (uint idx = 0u; idx < a.t * (uint) TOPK; idx++) {
            const uint sl = INV[idx];
            if (sl != 0xFFFFFFFFu) {
                const float v = float(X[(ulong) sl * FF + k]);
                s = precise::fma(v, v, s);
            }
        }
        ACT_SQ[(ulong) a.ip * FF + k] += s;
    }
    for (uint c = tid; c < (uint) E; c += 256u) {
        float s = 0.0f;
        for (uint tok = 0u; tok < a.t; tok++) {
            float y_tok = 0.0f;
            for (uint j = 0u; j < (uint) TOPK; j++) {
                const uint sl = INV[tok * (uint) TOPK + j];
                if (sl != 0xFFFFFFFFu) y_tok += float(Y[(ulong) sl * E + c]);
            }
            s = precise::fma(y_tok, y_tok, s);
        }
        YD_SQ[(ulong) a.ip * E + c] += s;
    }
    if (tid < (uint) NEXP) {
        float m = 0.0f;
        for (uint tok = 0u; tok < a.t; tok++) {
            for (uint s = 0u; s < (uint) TOPK; s++) {
                const int eid = (int) A[a.sel_off + tok * 16u + s];
                if (eid == (int) tid) m += A[a.sel_off + tok * 16u + (uint) TOPK + s];
            }
        }
        EXP_MASS[(ulong) a.ip * NEXP + tid] += m;
    }
}

struct SteerFoutArgs {
    uint fout_off;
    uint fouth_off;
    uint e;
    uint t;
    uint tok_base;
    uint end_msg_id; // if non-zero, auto-disables steering on-GPU at/after <|end_message|> in speculative batch!
    uint text_id;    // if non-zero, auto-disables steering on-GPU at/after <|content_text|> in speculative batch!
    uint pad0;
    float scales[8]; // exact per-slot steering scale (`0.0f` = untouched, guarantees 100% T=1 == T=4..8 parity!)
};

// Mechanistic Thinking-Only Effort/Density-Circuit Steering (`~0.008 ms`, ZERO dispatch when inactive or all scales == 0):
// Steers `L17` residual (when `fouth_off == 0`) or `ver_fout_h` (when `fouth_off != 0`) strictly for verify slots
// inside `<|content_thinking|>`, checking `TOKS [[buffer(6)]]` on-GPU so `<|end_message|>` / `<|content_text|>`
// and all subsequent prose/code tokens stay 100.000% untouched even inside fused zero-sync speculative batches!
kernel void k_steer_fout_masked(device float * A [[buffer(2)]],
                                device const uint * TOKS [[buffer(6)]],
                                device const float * DIR [[buffer(8)]],
                                constant SteerFoutArgs & a [[buffer(5)]],
                                uint gid [[thread_position_in_grid]]) {
    const uint total = a.t * a.e;
    if (gid >= total) return;
    const uint ti = gid / a.e;
    const float sc = a.scales[ti];
    if (sc == 0.0f) return;
    if (a.end_msg_id != 0u || a.text_id != 0u) {
        for (uint j = 0u; j <= ti; j++) {
            const uint tk = TOKS[a.tok_base + j];
            if ((a.end_msg_id != 0u && tk == a.end_msg_id) || (a.text_id != 0u && tk == a.text_id)) return;
        }
    }
    const uint c = gid - ti * a.e;
    const float v = A[a.fout_off + gid] + sc * DIR[c];
    if (a.fouth_off == 0u) {
        A[a.fout_off + gid] = v;
    } else {
        ((device half *) (A + a.fouth_off))[gid] = half(v);
    }
}
