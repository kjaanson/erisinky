//! Inkling 2 Mini decode engine: weight binding, GPU memory layout and the per-token dispatch schedule.

use crate::gguf::*;
use crate::metal::*;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLDevice};
use std::cell::{Cell, RefCell};
use std::os::unix::fs::FileExt;

pub const E: usize = 2304;
pub const NH: usize = 24;
pub const NKV: usize = 8;
pub const HD: usize = 128;
pub const NREL: usize = 16;
pub const EXT: usize = 1024;
pub const NEXP: usize = 128;
pub const TOPK: usize = 8;
pub const FF: usize = 1152;
pub const NCH: usize = 2 * NKV * HD + 2 * E; // conv-state channels per slot
pub const N_PHYS: usize = 24;
pub const LOOP_START: usize = 6;
pub const LOOP_END: usize = 18;
pub const N_PASS: usize = 3;
pub const N_SLOT: usize = N_PHYS + (N_PASS - 1) * (LOOP_END - LOOP_START);
pub const BLOCK: usize = 6;
pub const KPS_CHUNK: usize = 32;
/// keys in front of the prefill K/V scratch that the 64-key attention chunks may read (always masked)
const KGUARD: usize = 64;
/// process-wide default for `Engine::load`: keep only part of the (exact, fp16) K/V cache in memory while generating and
/// stream the older part from a temporary file on every token (`--kv-disk`)
pub static KV_DISK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// one position of one slot in the K/V file: K then V, 8 groups of 128 fp16 each
const REC: usize = 2 * NKV * HD * 2;

/// The disk tier of the K/V cache (`--kv-disk`). While generating, the two cache buffers are rings holding only the newest
/// positions ("hot"); every older position a layer still attends to is in `file` and is read into `stg` for each token.
struct Tier {
    file: std::fs::File,
    on: Cell<bool>,
    /// per kind [sliding-window, full]: oldest position the hot ring holds / positions below this are in the file
    lo: [Cell<usize>; 2], cold: [Cell<usize>; 2],
    /// positions below this were written to the file earlier in this session (cached K/V never change, so a later tiering
    /// after a prefill only writes what is new)
    filed: [Cell<usize>; 2],
    /// position at which the sizes are reviewed again (needs an idle GPU)
    next: Cell<usize>,
    /// smallest context that is tiered
    min_n: usize,
    /// staging for the file reads, in two halves: the GPU works on one while the next reads land in the other
    stg: RefCell<Buf>, half: Cell<usize>, pending: RefCell<[Option<CmdBuf>; 2]>,
    /// this step's file reads in execution order, and the round (staging half fill) that is loaded
    plan: RefCell<Vec<Chunk>>, execs: RefCell<Vec<ExecPlan>>, loaded: Cell<usize>,
    pub read_bytes: Cell<u64>, pub read_time: Cell<std::time::Duration>, unaligned: Cell<bool>,
}
#[derive(Clone, Copy)]
struct Chunk { exec: usize, kind: usize, i: usize, c0: usize, c1: usize, round: usize, off: usize, sp0: usize, ns: usize, kps: usize }
/// how one layer execution's keys are divided: file chunks cover the splits before `b`, the hot ring the `ns` splits from `sp0`
#[derive(Clone, Copy)]
struct ExecPlan { b: usize, kps: usize, nsplit: usize, sp0: usize, ns: usize }

/// the encoder a decode step is being written to; with the disk tier a step spans several command buffers
pub struct Cx { e: Enc, cb: Option<CmdBuf> }

/// process-wide default for `Engine::load`: the opt-in 8-bit K/V cache (`--kv8`)
pub static KV8: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// initial capacity (positions) of the K/V buffers; they grow with the context
const KV_CAP0: usize = 64;
/// Detected `cooperative_tensor` accumulator layout for the fp16 prefill register epilogues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccumLayout {
    /// Apple10 / M5 neural accelerators: 4-element quads, `r+32` at `+16`.
    Quad,
    /// Apple7–9 / M1–M4 `simdgroup_matrix` lowering: 2-element pairs, `r+32` at `+8`.
    Pair,
    /// Unrecognized layout: falls back to `hgemm = false`.
    Unsupported,
}

fn classify_sg_layout(o: &[i32]) -> AccumLayout {
    if o.len() < 32 * 64 { return AccumLayout::Unsupported; }
    let quad_ok = (0..32).all(|t| {
        if o[t * 64 + 63] != 32 { return false; }
        let rt = |i: usize| (o[t * 64 + i] >> 16, o[t * 64 + i] & 0xffff);
        for q in 0..8 {
            let v0 = o[t * 64 + 4 * q];
            let (r0, t0) = rt(4 * q);
            if v0 < 0 || r0 % 4 != 0 || r0 >= 64 || t0 >= 16 { return false; }
            for e in 1..4 { if rt(4 * q + e) != (r0 + e as i32, t0) { return false; } }
            if q < 4 && (r0 >= 32 || rt(4 * q + 16) != (r0 + 32, t0)) { return false; }
        }
        true
    });
    if quad_ok { return AccumLayout::Quad; }
    let pair_ok = (0..32).all(|t| {
        if o[t * 64 + 63] != 32 { return false; }
        let rt = |i: usize| (o[t * 64 + i] >> 16, o[t * 64 + i] & 0xffff);
        for h in 0..2 {
            for p in 0..8 {
                let idx = h * 16 + 2 * p;
                let v0 = o[t * 64 + idx];
                let (r0, t0) = rt(idx);
                if v0 < 0 || r0 % 2 != 0 || r0 >= 64 || t0 >= 16 { return false; }
                if rt(idx + 1) != (r0 + 1, t0) { return false; }
                if p < 4 && (r0 >= 32 || rt(idx + 8) != (r0 + 32, t0) || rt(idx + 9) != (r0 + 33, t0)) {
                    return false;
                }
            }
        }
        true
    });
    if pair_ok { AccumLayout::Pair } else { AccumLayout::Unsupported }
}

fn classify_att_layout(o: &[i32]) -> AccumLayout {
    if o.len() < 256 * 64 { return AccumLayout::Unsupported; }
    let quad_ok = (0..256).all(|t| {
        if o[t * 64 + 63] != 16 { return false; }
        for q in 0..4 {
            let v0 = o[t * 64 + 4 * q];
            let (d0, r0) = (v0 >> 16, v0 & 0xffff);
            if v0 < 0 || d0 % 4 != 0 || d0 >= HD as i32 || r0 >= 32 { return false; }
            for e in 1..4 { if o[t * 64 + 4 * q + e] != ((d0 + e as i32) << 16 | r0) { return false; } }
        }
        true
    });
    if quad_ok { return AccumLayout::Quad; }
    let pair_ok = (0..256).all(|t| {
        if o[t * 64 + 63] != 16 { return false; }
        for h in 0..2 {
            let row_ref = o[t * 64 + h * 8] & 0xffff;
            if row_ref >= 32 { return false; }
            for p in 0..4 {
                let idx = h * 8 + 2 * p;
                let v0 = o[t * 64 + idx];
                let (d0, r0) = (v0 >> 16, v0 & 0xffff);
                if v0 < 0 || d0 % 2 != 0 || d0 >= HD as i32 || r0 != row_ref { return false; }
                if o[t * 64 + idx + 1] != ((d0 + 1) << 16 | row_ref) { return false; }
            }
        }
        true
    });
    if pair_ok { AccumLayout::Pair } else { AccumLayout::Unsupported }
}

/// MoE tile classes of the fp16 prefill path: (kernel, max tokens per tile, threads per threadgroup)
pub const NTC: usize = 2;
const MOE_CLS: [(&str, usize, usize); NTC] = [("k_moe_sg8", 128, 256), ("k_moe_sg4", 64, 128)];
const MOE_CLS_P: [(&str, usize, usize); NTC] = [("k_moe_sg8_p", 128, 256), ("k_moe_sg4_p", 64, 128)];
pub const MAX_SPLIT: usize = 256;

/// kernel classes, for skip-mask profiling
pub const CLS_NAMES: &[&str] = &["embed", "mix_attn", "qkv", "attn", "combine", "wo", "mix_ffn", "router", "moe_gu", "moe_down",
                                 "ctrl_down", "ctrl_apply", "out_mix", "lm_head", "argmax",
                                 "kvprep", "wo_post", "gather", "moe_comb", "ffn_post", "ctrl_norm", "topk_route"];
pub(crate) const C_KVPREP: u32 = 15; pub(crate) const C_WOPOST: u32 = 16; pub(crate) const C_GATHER: u32 = 17; pub(crate) const C_COMB2: u32 = 18; pub(crate) const C_FFNPOST: u32 = 19;
pub(crate) const C_CTRLN: u32 = 20; pub(crate) const C_TOPK: u32 = 21;
pub(crate) const C_EMBED: u32 = 0; pub(crate) const C_MIXA: u32 = 1; pub(crate) const C_QKV: u32 = 2; pub(crate) const C_ATTN: u32 = 3; pub(crate) const C_COMB: u32 = 4; pub(crate) const C_WO: u32 = 5;
pub(crate) const C_MIXF: u32 = 6; pub(crate) const C_ROUTER: u32 = 7; pub(crate) const C_GU: u32 = 8; pub(crate) const C_DOWN: u32 = 9; pub(crate) const C_CTRLD: u32 = 10; pub(crate) const C_CTRLA: u32 = 11;
pub(crate) const C_OMIX: u32 = 12; pub(crate) const C_LMHEAD: u32 = 13; pub(crate) const C_ARGMAX: u32 = 14;

pub const KERNELS: &[&str] = &[
    "k_embed", "k_mix", "k_mv", "k_ctrl_down", "k_ctrl_apply", "k_attn", "k_attn_combine",
    "k_moe_gu", "k_moe_down", "k_argmax1", "k_argmax2",
    "k_topk", "k_norm",
    "k_gemm", "k_moe_gemm", "k_gemm2", "k_moe_gemm2", "k_gemm3", "k_moe_gemm3", "k_gemm4", "k_moe_gemm4", "k_gemm5", "k_moe_gemm5", "k_gemm_t", "k_moe_gemm_t", "k_topk_b", "k_moe_route", "k_moe_comb_b", "k_postconv_b", "k_state_upd", "k_kvprep_b", "k_attn_b", "k_attn_bs", "k_attn_bt", "k_ctrl_apply_b", "k_tohalf", "k_gemm_sg8", "k_gemm_sg4", "k_gemm_sg8_p", "k_gemm_sg4_p", "k_moe_sg8", "k_moe_sg4", "k_moe_sg8_p", "k_moe_sg4_p", "k_ctrl_gf", "k_ctrl_gf4", "k_ctrl_gf_p", "k_ctrl_gf4_p", "k_moe_route3", "k_moe_comb_h", "k_attn_h", "k_attn_h_p", "k_kvcopy", "k_mix_b_1_1", "k_mix_b_2_1", "k_mix_b_3_1", "k_mix_b_4_1", "k_mix_b_5_1", "k_mix_b_6_1", "k_mix_b_1_3", "k_mix_b_2_3", "k_mix_b_3_3", "k_mix_b_4_3", "k_mix_b_5_3", "k_mix_b_6_3", "k_mix_b_1_4", "k_mix_b_2_4", "k_mix_b_3_4", "k_mix_b_4_4", "k_mix_b_5_4", "k_mix_b_6_4", "k_mix_b_id",
    "k_touch",
    "k_moe_route4", "k_moe_dir_gu1", "k_moe_dir_gu2", "k_moe_dir_dn1", "k_moe_dir_dn2",
    "k_wo_post_sg8", "k_wo_post_sg4", "k_moe_comb_post_b",
    "k_attn_paged_b", "k_attn_combine_b", "k_kvprep_dec_b", "k_attn_prefix_h", "k_attn_suffix_paged_b",
    "k_lmhead_argmax_sg8", "k_lmhead_argmax_sg4", "k_argmax_batch",
    "k_lmhead_slice_sg8", "k_lmhead_slice_sg4", "k_topk_merge", "k_sample_topk",
    "k_copy_prefix_kv", "k_copy_kv_to_paged", "k_broadcast_cs", "k_zero_cs_slots",
    "k_packed_postconv_b", "k_packed_state_upd", "k_packed_kvprep_b", "k_packed_attn_h", "k_out_mix_gather",
    "k_plora_merge_pb", "k_plora_lin_a", "k_plora_lin_b", "k_postconv_dec",
    "k_plora_moe_a_dec", "k_moe_gu_lora", "k_moe_down_lora",
    "k_plora_moe_a13_pf", "k_moe_sg8_lora", "k_moe_sg4_lora", "k_plora_moe_a2_pf", "k_plora_moe_b2_pf",
    "k_moe_route6", "k_moe_dir_gu_dyn4", "k_moe_dir_gu_dyn8", "k_moe_dir_dn_dyn4", "k_moe_dir_dn_dyn8",
    "k_moe_sg2", "k_moe_sg1",
    "k_wo_post_sg8_hcs", "k_wo_post_sg4_hcs", "k_moe_comb_post_hcs", "k_zero_cs_hcs", "k_broadcast_cs_hcs",
    "k_wo_mv_hcs", "k_moe_down_hcs",
    "k_attn_paged_b_hcs", "k_postconv_hcs_chunk", "k_state_upd_hcs",
    "k_kvprep_wht_write", "k_fp16_to_wht_compress", "k_page_summarize_kv",
    "k_score_pages_quest", "k_attn_sparse_wht_b", "k_attn_wht_chunk",
    "k_compute_k_dc_mean", "k_page_summarize_wht2", "k_score_pages_wht2", "k_score_chunk_pages_wht2",
    "k_swa_compress_outer", "k_swa_load_from_engine", "k_attn_swa_tiered_b",
    "k_swa_prep_chunk", "k_attn_swa_tiered_chunk", "k_swa_commit_chunk",
    "k_attn_master_diff_b", "k_kv_diff_extract", "k_kvcomm_apply_offset",
    "k_mv_t", "k_mv_t_q4k_4", "k_mv_t_q4k_8", "k_mv_t_q6k_4", "k_mv_t_q6k_8", "k_mv_t_bf16_4", "k_mv_t_bf16_8",
    "k_moe_route_v",
    "k_cs_stash_f32", "k_cs_stash_hcs", "k_cs_commit_f32", "k_cs_commit_hcs",
    "k_swa_stash_dense", "k_swa_commit_dense", "k_tap_capture_f16",
    "k_attn_verify_dense_4", "k_attn_verify_dense_8", "k_attn_combine_verify",
    "k_attn_wht_verify_4", "k_attn_wht_verify_8", "k_attn_wht_combine_verify",
    "k_swa_prep_verify_sparse", "k_attn_swa_tiered_verify_4", "k_attn_swa_tiered_verify_8", "k_swa_commit_verify_sparse",
    "k_mix_verify", "k_kvprep_verify_dense",
    "k_postconv_stash_verify_f32", "k_moe_comb_post_verify_f32",
    "k_postconv_stash_verify_hcs", "k_moe_comb_post_verify_hcs",
    "k_ctrl_gf_verify", "k_ver_topk_part", "k_ver_topk_final",
    "k_gemm_tc16_bk64_4l", "k_gemm_u_4l", "k_moe_u_gu_p", "k_moe_u_dn_p", "k_router_topk_route_verify",
    "k_score_chunk_pages_wht2_s1", "k_score_chunk_pages_wht2_s2",
    "k_attn_swa_tiered_verify_sk_4", "k_attn_swa_tiered_verify_sk_6", "k_attn_swa_tiered_verify_sk_8", "k_attn_swa_combine_verify",
    "k_attn_wht_verify_sk_4", "k_attn_wht_verify_sk_6", "k_attn_wht_verify_sk_8", "k_attn_wht_combine_verify_sg",
    "k_kvprep_wht_verify", "k_full_commit_verify_sparse",
    "k_ver_lmhead_q6k_mv_topk_4", "k_ver_lmhead_q6k_mv_topk_6", "k_ver_lmhead_q6k_mv_topk_8", "k_ver_topk_final_bitonic",
    "k_repack_dn_to_q4", "k_wht32_act",
    "k_dn_alphaedit_z", "k_replaceme_bridge_f32", "k_replaceme_commit_f32", "k_harvest_moe_sq",
    "k_steer_fout_masked",
    "k_loopcd_hidden", "k_coda_cs_copy_f32", "k_coda_cs_copy_hcs", "k_buf_copy_f32",
    "k_lmhead_q6k_dual_f32", "k_loopcd_logits_stats", "k_loopcd_logits_reduce", "k_loopcd_logits_apply",
    "k_ver_lmhead_q6k_dual_4", "k_ver_lmhead_q6k_dual", "k_ver_topk_part_ext", "k_loopcd_ver_apply_topk_part",
];

// ----------------------------------------------------------------------------- kernel arg structs (mirror kernels.metal)
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct EmbedArgs { pub emb_lo: u32, pub emb_hi: u32, pub row_bytes: u32, pub norm_off: u32, pub out0: u32, pub out1: u32, pub tok_index: u32, pub eps: f32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct MixJob { pub n_s: u32, pub n_q: u32, pub s_off: [u32; 6], pub q_off: i32, pub out_off: [u32; 4], pub norm_off: [i32; 4], pub eps: f32, pub tstride: u32, pub ncopy: [[i32; 3]; 4], pub ntok: u32,
                 pub hcopy: [[i32; 3]; 4], pub hout: [i32; 4], pub hstride: u32, pub nof32: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct Seg {
    pub w_lo: u32, pub w_hi: u32, pub row_bytes: u32, pub wtype: u32,
    pub nrows: u32, pub k: u32, pub tg_start: u32, pub in_off: u32,
    pub in2_off: i32, pub norm_off: i32, pub ss_off: i32, pub ss_n: i32,
    pub out_off: u32, pub epi: u32, pub res_off: i32, pub cs_off: u32,
    pub convw_off: u32, pub pad: [u32; 3],
}
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct MvArgs { pub nseg: u32, pub eps: f32, pub post: u32, pub ctr: u32, pub bias_off: u32, pub sel_off: u32, pub wscale: f32, pub pad: u32, pub seg: [Seg; 12] }

#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CtrlJob { pub u_off: u32, pub m_off: u32, pub d_off: u32, pub out_off: u32, pub gain_off: u32, pub forget_off: u32, pub res_out: u32, pub ss_off: u32, pub norm_w: i32, pub ctr: u32 }
/// k_norm: RMSNorm from per-threadgroup partial sums of squares (mirror kernels.metal)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct NormJob { in_off: u32, out_off: u32, w_off: u32, ss_off: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct NormArgs { n: u32, nparts: u32, eps: f32, tstride: u32, job: [NormJob; 4] }

#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CtrlArgs { pub n_c: u32, pub tstride: u32, pub pad: [u32; 2], pub job: [CtrlJob; 4] }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct AttnArgs {
    pos: u32, nkeys: u32, first_pos: u32, ring: u32, cap: u32, k_base: u32, v_base: u32, cs_off: u32,
    q_off: u32, k_off: u32, v_off: u32, r_off: u32, sink_off: u32, kdyn_off: i32, vdyn_off: i32, part_off: u32,
    kconv_w: u32, vconv_w: u32, qclip_w: u32, relclip_w: u32, relbias_w: u32, tau: f32, kps: u32, nsplit: u32,
    ctr: u32, gate_off: u32, out_off: u32, pad: u32,
    sp0: u32, noown: u32, gstr: u32, istr: u32, idx0: u32, lastbias: f32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DevCopyArgs { src: u32, dst: u32, n: u32, pad: u32 }
/// dev (key eviction experiments): the far keys of the full-attention slots replaced by a selection (`rows` per group,
/// the last one a summary of the evicted keys with score bias `lastbias`); keys from position `r0` on are untouched
pub struct Prune { pub(crate) bag: Buf, pub(crate) rows: usize, pub(crate) r0: usize, pub(crate) lastbias: f32, pub(crate) use_sum: bool }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct CombineArgs { part_off: u32, nsplit: u32, gate_off: u32, out_off: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct MoeArgs {
    pub logits_off: u32, pub bias_off: u32, pub sel_off: u32, pub x_off: u32,
    pub norm_off: i32, pub ss_off: i32, pub ss_n: i32, pub eps: f32,
    pub gu_lo: u32, pub gu_hi: u32, pub gu_expert_bytes: u32, pub gu_row_bytes: u32,
    pub act_off: u32, pub wscale: f32, pub beta: f32, pub lbeta: f32,
    pub dn_lo: u32, pub dn_hi: u32, pub dn_expert_bytes: u32, pub dn_row_bytes: u32,
    pub dn_type: u32, pub out_off: u32, pub res_off: i32, pub cs_off: u32,
    pub convw_off: u32, pub gu_type: u32, pub gu_scale: u32, pub dn_scale: u32,
}

// ---- prefill arg structs (mirror prefill.metal)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct GSeg { w_lo: u32, w_hi: u32, row_bytes: u32, wtype: u32, nrows: u32, k: u32, tile_start: u32, in_off: u32, out_off: u32, ldo: u32, wsrc: u32, in2: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct ToHalfArgs { pub src_off: u32, pub dst_off: u32, pub k: u32, pub rows: u32, pub perm_off: u32, pub gather: u32, pub src_stride: u32, pub dst_stride: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct HSeg { pub w_lo: u32, pub w_hi: u32, pub row_bytes: u32, pub wtype: u32, pub nrows: u32, pub k: u32, pub tile_start: u32, pub xh_off: u32, pub out_off: u32, pub ldo: u32, pub wsrc: u32, pub hout: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct GemmHArgs { pub nseg: u32, pub t: u32, pub pad: [u32; 2], pub seg: [HSeg; 10] }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct MoeGemmHArgs {
    pub w_lo: u32, pub w_hi: u32, pub expert_bytes: u32, pub row_bytes: u32, pub wtype: u32, pub nrows: u32, pub k: u32, pub xh_off: u32,
    pub tiles_off: u32, pub ntiles_off: u32, pub out_off: u32, pub ldo: u32, pub situ: u32, pub aw_off: u32, pub beta: f32, pub lbeta: f32,
    /// NVFP4 experts: per-expert f32 output scales (PB offset), 0 otherwise
    pub scale_off: u32, pub pad: u32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CtrlBJob { pub u_off: u32, pub m_off: u32, pub g_off: u32, pub f_off: u32, pub out_off: u32, pub norm_w: u32, pub h_off: i32, pub nof32: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CtrlGfJob { pub gain_w: u32, pub forget_w: u32, pub gh_off: u32, pub u_off: u32, pub m_off: u32, pub raw_off: u32, pub pad: [u32; 2] }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CtrlGfArgs { pub t: u32, pub njobs: u32, pub pad: [u32; 2], pub job: [CtrlGfJob; 4] }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CtrlBArgs { pub n: u32, pub pad: [u32; 3], pub job: [CtrlBJob; 4] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct GemmArgs { nseg: u32, t: u32, pad: [u32; 2], seg: [GSeg; 10] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct MoeGemmArgs {
    w_lo: u32, w_hi: u32, expert_bytes: u32, row_bytes: u32, wtype: u32, nrows: u32, k: u32, x_off: u32,
    gather: u32, perm_off: u32, tiles_off: u32, ntiles_off: u32, out_off: u32, ldo: u32, situ: u32, scale_off: u32,
    beta: f32, lbeta: f32, pad2: [f32; 2],
}
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct TopkBArgs { pub logits_off: u32, pub bias_off: u32, pub sel_off: u32, pub t: u32, pub wscale: f32, pub pad: [u32; 3] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct RouteArgs { sel_off: u32, t: u32, perm_off: u32, inv_off: u32, tiles_off: u32, ntiles_off: u32, tile: u32, pad: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct Route3Args { sel_off: u32, t: u32, perm_off: u32, inv_off: u32, aw_off: u32, ind_off: u32, gu_y: u32, dn_y: u32, tiles_off: [u32; NTC], pad: [u32; 2] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct MoeCombArgs { yd_off: u32, inv_off: u32, sel_off: u32, out_off: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct ConvBArgs { y_off: u32, ldy: u32, res_off: u32, out_off: u32, cs_off: u32, convw_off: u32, has_res: u32, pad: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct StateArgs { x_off: u32, ldx: u32, cs_off: u32, nch: u32, t: u32, pad: [u32; 3] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KvPrepArgs {
    t: u32, p0: u32, ring: u32, cap: u32, k_base: u32, v_base: u32, cs_off: u32, q_off: u32,
    k_off: u32, v_off: u32, r_off: u32, kdyn_off: i32, vdyn_off: i32, qp_off: u32, rp_off: u32, qhalf: u32,
    kconv_w: u32, vconv_w: u32, qclip_w: u32, relclip_w: u32, log_alpha: f32, log_floor: f32, is_full: u32, kpos0: i32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct AttnBArgs { t: u32, p0: u32, ring: u32, cap: u32, k_base: u32, v_base: u32, window: u32, qp_off: u32,
                   rp_off: u32, sink_off: u32, gate_off: u32, out_off: u32, relbias_w: u32, ghalf: u32, kpos0: i32, pad: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KvCopyArgs { n: u32, pos0: u32, ring_k: u32, ring_v: u32, cap: u32, sk_off: u32, sv_off: u32, scap: u32, kpos0: i32, to_ring: u32, pad: [u32; 2] }

#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CsCommitArgs { pub n_acc: u32, pub p0: u32, pub seq_cs: u32, pub max_batch: u32, pub path_lo: u32, pub path_hi: u32, pub pad0: u32, pub pad1: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct SwaCommitDenseArgs { p0: u32, n_acc: u32, swa_cap: u32, pad0: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct TapCaptureArgs { pub src_off: u32, pub tap_idx: u32, pub t: u32, pub stride: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DenseVerifyAttnArgs {
    t: u32, p0: u32, cap: u32, k_base: u32,
    v_base: u32, window: u32, qp_off: u32, rp_off: u32,
    sink_off: u32, gate_off: u32, part_off: u32, out_off: u32,
    relbias_w: u32, nsplit: u32, kps: u32, kpos0: i32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct TopkMergeArgs { pub slice_off: u32, pub vstart: u32, pub vcount: u32, pub topk_off: u32, pub top_k: u32, pub first_slice: u32, pub pad0: u32, pub pad1: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct VerTopkPartArgs { pub slice_off: u32, pub vstart: u32, pub vcount: u32, pub cand_off: u32, pub slice_idx: u32, pub n_slices: u32, pub top_k: u32, pub pad0: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct VerLmTopkArgs { pub w_lo: u32, pub w_hi: u32, pub row_bytes: u32, pub n_vocab: u32, pub k: u32, pub t: u32, pub xh_off: u32, pub cand_off: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KvPrepVerifyDenseArgs {
    t: u32, p0: u32, cap: u32, k_base: u32,
    v_base: u32, cs_off: u32, q_off: u32, k_off: u32,
    v_off: u32, r_off: u32, kdyn_off: i32, vdyn_off: i32,
    qp_off: u32, rp_off: u32, kconv_w: u32, vconv_w: u32,
    qclip_w: u32, relclip_w: u32, log_alpha: f32, log_floor: f32,
    is_full: u32, slot: u32, swa_idx: u32, pad0: u32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PostConvStashF32Args {
    y_off: u32, res_off: u32, out_off: u32, cs_off: u32,
    convw_off: u32, has_res: u32, slot: u32, ch_base: u32,
    t: u32, pad0: u32, pad1: u32, pad2: u32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct MoeCombPostVerifyF32Args {
    yd_off: u32, inv_off: u32, res_off: u32, out_off: u32,
    cs_off: u32, convw_off: u32, slot: u32, ch_base: u32,
    t: u32, pad0: u32, pad1: u32, pad2: u32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct PostConvStashHcsArgs {
    pub y_off: u32, pub res_off: u32, pub out_off: u32, pub layer_slot: u32,
    pub branch: u32, pub max_batch: u32, pub convw_t_off: u32, pub has_res: u32,
    pub seq_cs: u32, pub p0: u32, pub t: u32, pub ch_base: u32,
    pub nsplit: u32, pub pad0: u32, pub pad1: u32, pub pad2: u32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct MoeCombPostVerifyHcsArgs {
    pub yd_off: u32, pub inv_off: u32, pub res_off: u32, pub out_off: u32,
    pub layer_slot: u32, pub branch: u32, pub max_batch: u32, pub convw_t_off: u32,
    pub seq_cs: u32, pub p0: u32, pub t: u32, pub ch_base: u32,
    pub parent_lo: u32, pub parent_hi: u32, pub pad0: u32, pub pad1: u32,
}

/// Dedicated zero-corruption staging buffers for speculative verification on Dense `Engine` (`~11.7 MiB` total).
pub struct DenseVerifyBuf {
    pub cs_ring: Buf,  // [N_SLOT][NCH][8] f32 = 10.22 MiB
    pub swa_ver: Buf,  // [40][2][NKV][8][HD] half = 1.31 MiB
    pub taps: Buf,     // [4][8][E] half = 147 KiB (DSpark target visits 5, 23, 41, 48)
}

#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct LoopCdHiddenArgs { pub dst_off: u32, pub ref_off: u32, pub n: u32, pub omega: f32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CodaCsF32Args { pub base_off: u32, pub n: u32, pub restore: u32, pub pad0: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CodaCsHcsArgs { pub seq_cs_off: u32, pub max_batch: u32, pub restore: u32, pub pad0: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct BufCopyArgs { pub a_off: u32, pub ext_off: u32, pub n: u32, pub to_a: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct LmHeadDualF32Args {
    pub w_lo: u32, pub w_hi: u32, pub row_bytes: u32, pub n_vocab: u32,
    pub k: u32, pub xr_off: u32, pub zr_off: u32, pub pad0: u32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct LoopCdLogitsArgs {
    pub n_vocab: u32, pub stride: u32, pub adaptive: u32, pub pad0: u32,
    pub omega: f32, pub alpha: f32, pub softcap: f32, pub pad1: f32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct VerLmDualArgs {
    pub w_lo: u32, pub w_hi: u32, pub row_bytes: u32, pub n_vocab: u32,
    pub k: u32, pub t: u32, pub xh_off: u32, pub stride: u32,
}
#[allow(dead_code)]
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct VerTopkExtArgs { pub n_vocab: u32, pub stride: u32, pub cand_off: u32, pub pad0: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct LoopCdVerApplyTopkArgs {
    pub n_vocab: u32, pub stride: u32, pub cand_off: u32, pub pad0: u32,
    pub alpha: f32, pub softcap: f32, pub pad1: f32, pub pad2: f32,
}

/// Lazily-allocated scratch buffers for `LoopCD-Logits` / `LoopCD-Adaptive` (~13.1 MiB total; 0 bytes when Off or Hidden).
pub struct LoopCdBuf {
    pub coda_cs_f32: Buf, // [6][NCH][3] f32 = 468 KiB (Dense B=1 read-only coda CS backup)
    pub coda_cs_hcs: Buf, // [6][NCH][3] half = 234 KiB (Sparse B=1 read-only coda CS backup)
    pub fout_ref: Buf,    // [8][E] f32 = 72 KiB (ref output_norm state: f32 for B=1, half for Verify T<=8)
    pub ver_zr: Buf,      // [8][vocab_stride] f32 = 6.14 MiB (Verify z_R scratch)
    pub ver_zref: Buf,    // [8][vocab_stride] f32 = 6.14 MiB (B=1 & Verify z_ref scratch)
    pub stats: Buf,       // [8][128] float4 = 16 KiB
    pub params: Buf,      // [8] float4 = 128 B
    pub vocab_stride: usize,
}

/// batch (prefill) arena: per-token activation arrays [T][dim], f32 offsets into the same arena buffer
#[derive(Clone, Copy, Default)]
pub struct BArena {
    vec0: u32, q: u32, gate: u32, k: u32, v: u32, rel: u32, sink: u32, kdyn: u32, vdyn: u32, qp: u32, rp: u32, attn_g: u32,
    inp: [u32; 3], msg: [u32; 4], cin: [u32; 3], fin: u32, finc: u32, ctrlg: [u32; 4],
    cat_u: [u32; 4], cat_m: [u32; 4], gain_o: [u32; 4], forget_o: [u32; 4],
    xh: [u32; 3], agh: u32, xgh: u32, acth: u32, cath: [u32; 4], gh: [u32; 4],
    tl: [u32; NTC], tl2: u32, ind: u32, aw: u32, fh: u32, sk: u32, sv: u32,
    wo_y: u32, ffn_y: u32, rlog: u32, sel: u32, perm: u32, inv: u32, tiles: u32, ntiles: u32, act: u32, yd: u32, plora_tmp: u32,
    ver_part: u32, ver_lm_slice: u32, ver_topk: u32, ver_topk_cand: u32, ver_fout: u32, ver_fout_h: u32,
    end: u32,
    /// tokens this layout was sized for (0: no batch arena allocated)
    cap: usize,
}
impl BArena {
    /// offsets for a batch of up to `t` tokens. `lean`: the fp16 path, which never touches the f32 intermediates of the
    /// fallback kernels and keeps q / gate / the per-assignment outputs as half.
    fn new(start: u32, t: usize, lean: bool, kvb: usize) -> BArena {
        let mut o = start;
        let mut take = |n: usize| { let r = o; o += ((n + 63) / 64 * 64) as u32; r };
        let fb = |n: usize| if lean { 0 } else { n };      // only the fallback paths use it
        let hf = |n: usize| if lean { n / 2 } else { n };  // half in the fp16 path
        let mut b = BArena { cap: t, ..Default::default() };
        b.vec0 = take(B_NVEC * t * E);
        b.q = take(hf(t * NH * HD)); b.gate = take(hf(t * NH * HD)); b.k = take(t * NKV * HD); b.v = take(t * NKV * HD);
        b.rel = take(t * NH * NREL); b.sink = take(t * NH); b.kdyn = take(t * 32); b.vdyn = take(t * 32);
        b.qp = take(hf(t * NH * HD)); b.rp = take(t * NH * NREL); b.attn_g = take(fb(t * NH * HD));
        for i in 0..3 { b.inp[i] = take(t * E); }
        for i in 0..4 { b.msg[i] = take(t * E); }
        for i in 0..3 { b.cin[i] = take(fb(t * E)); }
        b.fin = take(t * E); b.finc = take(fb(t * E));
        for i in 0..4 { b.cat_u[i] = take(fb(t * E)); b.cat_m[i] = take(fb(t * E)); b.gain_o[i] = take(t * E); b.forget_o[i] = take(fb(t * E)); }
        for i in 0..3 { b.xh[i] = take(t * E / 2); }
        b.agh = take(t * NH * HD / 2);
        b.xgh = take(t * TOPK * E / 2);
        b.acth = take(t * TOPK * FF / 2);
        for i in 0..4 { b.cath[i] = take(t * 2 * E / 2); b.gh[i] = take(t * 64 / 2); }
        for i in 0..4 { b.ctrlg[i] = take(t * 64); }
        b.wo_y = take(t * E); b.ffn_y = take(t * E);
        b.rlog = take(t * NEXP); b.sel = take(t * 16);
        b.tl = [take((t * TOPK / 128 + NEXP + 1) * 4), take((NEXP + 1) * 4)];
        b.tl2 = take((NEXP + 1) * 4);
        b.ind = take(64); b.aw = take(t * TOPK); b.fh = take(t * E / 2);
        // sliding-window K/V scratch of the batch: [guard | window history | batch keys | guard] per group, half
        b.sk = take(NKV * (EXT + t + 2 * KGUARD) * HD * kvb / 4); b.sv = take(NKV * (EXT + t + 2 * KGUARD) * HD * kvb / 4);
        b.perm = take(t * TOPK); b.inv = take(t * TOPK); b.tiles = take(fb((t * TOPK / 32 + NEXP + 1) * 4)); b.ntiles = take(64);
        b.act = take(fb(t * TOPK * FF)); b.yd = take(hf(t * TOPK * E));
        b.plora_tmp = take(t * 256);
        b.ver_part = take(8 * NH * 32 * (HD + 2));
        b.ver_lm_slice = take(8 * 65536);
        b.ver_topk = take(8 * 128);
        b.ver_topk_cand = take(8 * 2048);
        b.ver_fout = take(8 * E);
        b.ver_fout_h = take(8 * E / 2);
        b.end = o;
        b
    }
    fn vec(&self, i: usize) -> u32 { self.vec0 + (i * self.cap * E) as u32 }
}
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct ArgmaxArgs { pub logits_off: u32, pub n: u32, pub part_off: u32, pub nparts: u32, pub out_index: u32, pub pad: [u32; 3] }

// ----------------------------------------------------------------------------- weights
#[derive(Clone, Copy, Default, Debug)]
pub struct QW { pub off: u64, pub row_bytes: u32, pub ty: u32, pub rows: u32, pub k: u32, pub expert_bytes: u64 }

fn qw(g: &Gguf, name: &str) -> QW {
    let t = g.tensor(name);
    let rb = t.row_bytes();
    QW { off: t.file_off, row_bytes: rb as u32, ty: t.ty, rows: t.ne[1] as u32, k: t.ne[0] as u32, expert_bytes: rb * t.ne[1] }
}

pub struct Layer {
    pub swa: bool,
    pub wq: QW, pub wgate: QW, pub wk: QW, pub wv: QW, pub wo: QW, pub wrel: QW, pub wsink: QW,
    pub kconvp: Option<QW>, pub vconvp: Option<QW>,
    pub attn_norm: i32, pub q_inp_norm: i32, pub k_inp_norm: i32, pub v_inp_norm: i32,
    pub attn_res_query: i32, pub n_attn_q: u32,
    pub ffn_res_query: u32, pub ffn_norm: u32,
    pub q_clip: u32, pub rel_clip: u32, pub rel_bias: u32, pub k_conv: u32, pub v_conv: u32,
    pub attn_post_conv: u32, pub ffn_post_conv: u32,
    /// transposed SoA conv weights [4][dim] in PB for coalesced float4 batched decode
    pub k_conv_t: u32, pub v_conv_t: u32, pub attn_post_conv_t: u32, pub ffn_post_conv_t: u32,
    pub router: u32, pub exp_bias: u32,
    pub gu: QW, pub dn: QW,
    /// NVFP4 experts: per-expert f32 output scales (offsets into the param buffer), 0 otherwise
    pub gu_scale: u32, pub dn_scale: u32,
}

pub struct LoopW { pub msg_query: u32, pub down: [u32; 4], pub gain: [u32; 4], pub forget: [u32; 4] }

struct Pb { data: Vec<u8> }
impl Pb {
    fn align(&mut self) { while self.data.len() % 256 != 0 { self.data.push(0); } }
    fn f32(&mut self, g: &Gguf, name: &str) -> u32 {
        self.align();
        let off = self.data.len() as u32;
        let t = g.tensor(name);
        assert_eq!(t.ty, T_F32, "{name}");
        self.data.extend_from_slice(g.bytes(t));
        off
    }
    /// Transpose [dim][4] f32 conv weights into [4][dim] SoA for coalesced float4 loads.
    fn f32_conv_t(&mut self, g: &Gguf, name: &str) -> u32 {
        self.align();
        let off = self.data.len() as u32;
        let t = g.tensor(name);
        assert_eq!(t.ty, T_F32, "{name}");
        let raw = g.bytes(t);
        let n_f32 = raw.len() / 4;
        assert!(n_f32 % 4 == 0);
        let dim = n_f32 / 4;
        let mut out = vec![0u8; raw.len()];
        for c in 0..dim {
            for k in 0..4 {
                let s = (c * 4 + k) * 4;
                let d = (k * dim + c) * 4;
                out[d..d + 4].copy_from_slice(&raw[s..s + 4]);
            }
        }
        self.data.extend_from_slice(&out);
        off
    }
    /// F32 -> BF16 (round to nearest even). Lossless for this model's bf16-origin matrices.
    fn bf16(&mut self, g: &Gguf, name: &str) -> u32 {
        self.align();
        let off = self.data.len() as u32;
        let t = g.tensor(name);
        assert_eq!(t.ty, T_F32, "{name}");
        for c in g.bytes(t).chunks_exact(4) {
            let u = u32::from_le_bytes(c.try_into().unwrap());
            let r = u.wrapping_add(0x7FFF + ((u >> 16) & 1)) >> 16;
            self.data.extend_from_slice(&(r as u16).to_le_bytes());
        }
        off
    }
}

// ----------------------------------------------------------------------------- activation arena (f32 offsets)
#[derive(Clone, Copy)]
pub struct Arena {
    pub q: u32, pub gate: u32, pub k: u32, pub v: u32, pub rel: u32, pub sink: u32, pub kdyn: u32, pub vdyn: u32,
    pub attn_g: u32, pub inp: [u32; 3], pub msg: [u32; 4], pub cin: [u32; 3], pub ctrlg: [u32; 4], pub ssp: [u32; 4],
    pub cat: [u32; 4], pub fin: u32, pub finc: u32, pub fout: u32, pub rlog: u32, pub sel: u32, pub sel_log: u32, pub act: u32, pub part: u32, pub logits: u32, pub amax: u32, pub plora_tmp: u32, pub plora_wo: u32, pub total: u32,
}
const N_VEC: usize = 16;
/// hidden-state vectors of the batch arena: at most 4 block states + the current one + 3 pinned + the one being written
pub(crate) const B_NVEC: usize = 10;

impl Arena {
    fn new(max_split: usize, vocab_pad: usize) -> Arena {
        let mut o = (N_VEC * E) as u32;
        let mut take = |n: usize| { let r = o; o += ((n + 63) / 64 * 64) as u32; r };
        let q = take(NH * HD); let gate = take(NH * HD); let k = take(NKV * HD); let v = take(NKV * HD);
        let rel = take(NH * NREL); let sink = take(NH); let kdyn = take(32); let vdyn = take(32);
        let attn_g = take(NH * HD);
        let inp = [take(E), take(E), take(E)];
        let msg = [take(E), take(E), take(E), take(E)];
        let cin = [take(E), take(E), take(E)];
        let ctrlg = [take(64), take(64), take(64), take(64)];
        let ssp = [take(128), take(128), take(128), take(128)];
        let cat = [take(2 * E), take(2 * E), take(2 * E), take(2 * E)];
        let fin = take(E); let finc = take(E); let fout = take(E);
        let rlog = take(NEXP); let sel = take(2 * TOPK); let sel_log = take(64 * 16); let act = take(TOPK * FF);
        let part = take(NH * max_split * (HD + 2));
        let logits = take(vocab_pad);
        let amax = take(2 * 256);
        let plora_tmp = take(512);
        let plora_wo = take(E);
        Arena { q, gate, k, v, rel, sink, kdyn, vdyn, attn_g, inp, msg, cin, ctrlg, ssp, cat, fin, finc, fout, rlog, sel, sel_log, act, part, logits, amax, plora_tmp, plora_wo, total: o }
    }
    pub fn vec(i: usize) -> u32 { (i * E) as u32 }
}

// round-robin vector allocator that never hands out a live vector
pub(crate) struct VecAlloc { pub next: usize, pub n: usize }
impl VecAlloc {
    pub(crate) fn alloc(&mut self, live: &[usize]) -> usize {
        for _ in 0..self.n {
            let c = self.next;
            self.next = (self.next + 1) % self.n;
            if c != 0 && !live.contains(&c) { return c; }
        }
        panic!("vector pool exhausted");
    }
}

/// Optional verify-time MoE routing optimization (default all zeros = 100% lossless exact Top-8!).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VerifyMoeOpt {
    /// Static per-token Top-K cap (`0` = full 8, `1..=8` = cap per token).
    pub topk: u8,
    /// Batch-shared unique expert budget across all `T` verify tokens (`0` = unlimited).
    pub budget: u8,
    /// Priority pin count per token for `budget` / minimum experts per token for `mass_pct` (`0` = default 3/4).
    pub pin_k: u8,
    /// Dynamic cumulative weight mass threshold in percent (`0` = disabled, e.g. `85` keeps top-k until 85% of Top-8 mass).
    pub mass_pct: u8,
    /// Decoupled MoE renormalization reference top-K (`0` or `8` = Top-8 ref mass; `9..=16` = Top-k2 ref mass; Chen & Yao 2026).
    pub renorm_k2: u8,
    /// Geometric blend toward reference mass in percent (`0` = legacy local renorm; `1..=100` = decoupled renorm).
    pub renorm_damp_pct: u8,
    /// Prefix-priority SpecMoE root-token pin count (`0` = uniform token voting; `1..=8` = pin tok 0 top-k first + decay draft votes by `0.55^tok`).
    pub root_pin: u8,
}

impl VerifyMoeOpt {
    pub const fn exact() -> Self {
        Self { topk: 0, budget: 0, pin_k: 0, mass_pct: 0, renorm_k2: 0, renorm_damp_pct: 0, root_pin: 0 }
    }
    #[inline]
    pub const fn pack(self) -> u32 {
        (self.topk as u32)
            | ((self.budget as u32) << 8)
            | ((self.pin_k as u32) << 16)
            | ((self.mass_pct as u32) << 24)
    }
    #[inline]
    pub const fn pack_renorm(self) -> u32 {
        (self.renorm_k2 as u32) | ((self.renorm_damp_pct as u32) << 8) | ((self.root_pin as u32) << 16)
    }
}

/// Reinterpret an `&[f32]` slice as raw little-endian bytes for Metal buffer upload.
#[inline]
pub(crate) fn bytemuck_f32_slice(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

/// GPU-repacked `moe_down` Q4_0 state (reuses its 4.27 GiB allocation across re-repacks to stay OOM-safe).
pub struct DnQ4State {
    pub buf: Buf,
    pub offs: Vec<u64>,
    pub active: bool,
    pub mse: bool,
    pub wht32: bool,
    /// Per-physical-layer bitmask (`bit ip = 1` -> use Q4_0; `0` -> keep native GGUF Q8_0/Q5_0, e.g. `0x000F_FFFF` preserves L20..23!).
    pub layer_mask: u32,
}

/// Configuration for opt-in Mechanistic Thinking-Only `L17` Effort/Density-Circuit compression during speculative decode.
#[derive(Clone, Copy, Debug, Default)]
pub struct ThinkSteerCfg {
    pub scale: f32,
    pub think_id: u32,
    pub end_msg_id: u32,
    pub text_id: u32,
}

pub struct Engine {
    pub g: Gguf,
    pub gpu: Gpu,
    pub(crate) w: Buf, pub pb: Buf, pub cs: Buf, pub toks: Buf, pub(crate) ctr: Buf,
    /// external input embeddings (f32 rows of E, e.g. from the vision encoder), referenced from `toks` as -(row+1);
    /// rows in use: `ext_n`
    ext: RefCell<Buf>, ext_n: std::cell::Cell<usize>,
    /// activations: the small decode arena, followed by the batch (prefill) arena while a prefill needs one
    act: std::cell::RefCell<Buf>,
    /// K/V cache (fp16). Sliding-window layers keep exactly their window (a ring of EXT keys per slot), full-attention
    /// layers every key. Both buffers are sized to the context and grow with it.
    pub kv_swa: std::cell::RefCell<Buf>, pub kv_full: std::cell::RefCell<Buf>, pub swa_cap: std::cell::Cell<usize>, pub full_cap: std::cell::Cell<usize>,
    /// per slot: (is sliding-window, index among the slots of its kind)
    pub slot_kind: Vec<(bool, usize)>,
    tier: Option<Tier>,
    /// dev: capture of the full-attention layers' prepared queries and sinks during a prefill (per slot: n x 24 x 128 fp16, n x 24 f32)
    pub(crate) qcap: RefCell<Option<(Buf, usize)>>,
    pub prune: RefCell<Option<Prune>>,
    pub persona: RefCell<Option<crate::persona::PersonaHook>>,
    pub verify_buf: RefCell<Option<DenseVerifyBuf>>,
    /// Optional GPU-repacked Q4_0 moe_down weights (`DnQ4State`) — `None` by default (100% lossless).
    pub dn_q4: RefCell<Option<DnQ4State>>,
    /// Optional verify-time MoE routing optimization for Dense verify (default `VerifyMoeOpt::exact()`, 100% lossless).
    pub verify_moe: std::cell::Cell<VerifyMoeOpt>,
    /// Opt-in LoopCD (Loop-wise Contrastive Decoding) config (default `LoopCdCfg::off()` = 0.000000 bit-exact invariance).
    pub loopcd: std::cell::Cell<crate::loopcd::LoopCdCfg>,
    /// Lazily-allocated GPU buffers for `LoopCD-Logits` / `LoopCD-Adaptive` (`None` when `Off` or `Hidden`).
    pub(crate) loopcd_buf: RefCell<Option<LoopCdBuf>>,
    /// Opt-in Tier 4A `ReplaceMe` + `LoopCD-Hidden` GPU linear bridge for `N_PASS = 2` (`None` by default).
    pub ws_bridge: RefCell<Option<crate::ws_edit::WsBridgeGpu>>,
    /// Offline-only activation/MoE harvest buffers during `calibrate-loopcd` (`None` during normal inference).
    pub ws_harvest: RefCell<Option<crate::ws_edit::WsHarvestGpu>>,
    /// Opt-in Mechanistic Thinking-Only Effort-Circuit steering buffer `[E]` F32 (`None` = zero-flag lossless).
    pub think_steer: RefCell<Option<Buf>>,
    /// Opt-in Mid-Network `L17` (Loop Exit -> Coda Entry!) Effort-Circuit residual steering buffer `[E]` F32.
    pub think_steer_l17: RefCell<Option<Buf>>,
    /// If true, inject `think_steer_l17` at EVERY recurrent pass exit (feeding Pass 1, Pass 2, AND Coda); else Pass-2 -> Coda only.
    pub think_steer_l17_all_pass: std::cell::Cell<bool>,
    /// Exact per-slot steering scales for the current verify step (`[0.0; 8]` = zero dispatch!).
    pub think_steer_scales: std::cell::Cell<[f32; 8]>,
    /// Runtime Thinking-Only compression config used by `dspark::generate_spec_*` (`scale == 0.0` = disabled!).
    pub think_steer_cfg: std::cell::Cell<ThinkSteerCfg>,
    /// Lazy immutable backup of `pb` bytes for clean weight-space patch/restore (`None` until first patch).
    pb_orig: RefCell<Option<Vec<u8>>>,
    pub layers: Vec<Layer>,
    pub(crate) loops: Vec<LoopW>,
    pub(crate) tok_embd: QW, pub(crate) tok_norm: u32, pub(crate) output: QW, pub(crate) output_norm: u32, pub(crate) output_res_query: u32,
    pub ar: Arena,
    pub kv8: bool, pub(crate) kvb: usize, ba: std::cell::Cell<BArena>, pub chunk: usize, pub tensor: bool, pub hgemm: bool, pub accum_layout: AccumLayout, sep_comb: bool, pub(crate) sep_topk: bool, sep_norm: bool, gemm_v: u32, moe_v: u32,
    /// last-layer tail mode of the prefill (dev tools switch it off to profile full layers)
    pub tail: std::cell::Cell<bool>,
    pub skip: std::cell::Cell<u32>,
    pub n_pass_override: std::cell::Cell<usize>,
    /// Opt-in per-slot (0..48) full-visit skip bitmask during verify decode (`0` = default lossless).
    pub skip_visit_mask: std::cell::Cell<u64>,
    /// Opt-in per-slot (0..48) MoE-FFN-only skip bitmask during verify decode (keeps 100% of attention & KV!; `0` = default).
    pub skip_moe_mask: std::cell::Cell<u64>,
    /// Opt-in per-stage (`[Prelude, Pass0, Pass1, Pass2, Coda]`) MoE pruning override (`None` = use flat `verify_moe`).
    pub per_stage_moe: std::cell::Cell<Option<[VerifyMoeOpt; 5]>>,
    /// Opt-in MoE pruning override applied ONLY to LoopCD's amateur reference Coda pass (`None` = normal Coda MoE).
    pub amateur_coda_moe: std::cell::Cell<Option<VerifyMoeOpt>>,
    /// Opt-in: when `n_pass_override == 2`, read/write `slot_of(2, ip)` on pass 1 (matches 3-pass Pass-2 `.ikv` KV!).
    pub use_pass2_slot_for_2p: std::cell::Cell<bool>,
    /// Opt-in Warm-Start 2-Pass (`WS2P-P0`): skip Pass 0, warm-start `(b0_p0, b1_p0)` from `prelude` (zero-weight or P0-Bridge),
    /// then run FULL Pass 1 (`slot_of(1)`) + Pass 2 (`slot_of(2)`) + Coda (36 visits, 100% `.ikv` & DSpark tap compatible!).
    pub skip_pass0: std::cell::Cell<bool>,
    /// set while speculative verification is encoded: routes T <= 8 batches to the small-T verify kernels
    small_t: std::cell::Cell<bool>,
    pub stop: std::cell::Cell<usize>, done: std::cell::Cell<usize>, pub last_out: std::cell::Cell<usize>, pub last_mid: std::cell::Cell<usize>,
    /// dev (bisect): arena offset of the output of the last layer execution encoded (decode or batched path)
    pub probe: std::cell::Cell<u32>,
    pub max_ctx: usize,
    pub n_vocab: usize,
    pub(crate) eps: f32, pub(crate) log_alpha: f32, pub(crate) log_floor: f32, pub(crate) situ_beta: f32, pub(crate) situ_lbeta: f32, pub(crate) wscale: f32, pub softcap: f32,
}

pub(crate) fn slot_of(pass: usize, ip: usize) -> usize {
    if pass == 0 || !(LOOP_START..LOOP_END).contains(&ip) { ip } else { N_PHYS + (pass - 1) * (LOOP_END - LOOP_START) + (ip - LOOP_START) }
}

/// Map KV/visit slot (`0..48`) to architectural stage:
/// `0 = Prelude (0..6)`, `1 = Pass 0 (6..18)`, `2 = Pass 1 (24..36)`, `3 = Pass 2 (36..48)`, `4 = Coda (18..24)`.
#[inline]
pub fn stage_of_slot(slot: usize) -> usize {
    if slot < LOOP_START { 0 }
    else if slot < LOOP_END { 1 }
    else if slot < N_PHYS { 4 }
    else if slot < N_PHYS + (LOOP_END - LOOP_START) { 2 }
    else { 3 }
}

impl Engine {
    pub fn load(path: &str, max_ctx: usize) -> Engine { Engine::load_with(path, max_ctx, KV8.load(std::sync::atomic::Ordering::Relaxed)) }
    /// `kv8`: keep the K/V cache as 8-bit integers with a per-vector scale (half the memory, not exact) instead of fp16
    pub fn load_with(path: &str, max_ctx: usize, kv8: bool) -> Engine {
        let t0 = std::time::Instant::now();
        let g = Gguf::open(path).expect("open gguf");
        let arch = match &g.kv["general.architecture"] { Value::S(s) => s.clone(), _ => String::new() };
        assert_eq!(arch, "inkling2_loop", "unsupported architecture {arch}");
        let a = |k: &str| format!("inkling2_loop.{k}");
        assert_eq!(g.u(&a("embedding_length")) as usize, E);
        assert_eq!(g.u(&a("block_count")) as usize, N_PHYS);
        assert_eq!(g.u(&a("expert_count")) as usize, NEXP);
        assert_eq!(g.u(&a("expert_used_count")) as usize, TOPK);
        assert_eq!(g.u(&a("loop.start")) as usize, LOOP_START);
        assert_eq!(g.u(&a("loop.end")) as usize, LOOP_END);
        assert_eq!(g.u(&a("loop.count")) as usize, N_PASS);
        assert_eq!(g.u(&a("attn_res.block_size")) as usize, BLOCK);
        assert_eq!(g.u(&a("attention.sliding_window")) as usize, EXT);
        assert_eq!(g.u(&a("attention.relative_extent")) as usize, EXT);
        let swa_pat = match &g.kv[&a("attention.sliding_window_pattern")] { Value::AB(v) => v.clone(), _ => panic!("swa pattern") };

        let mut pb = Pb { data: Vec::new() };
        let mut layers = Vec::new();
        for i in 0..N_PHYS {
            let n = |s: &str| format!("blk.{i}.{s}");
            let swa = swa_pat[i];
            let opt_f32 = |pb: &mut Pb, s: &str| -> i32 { if g.opt(&n(s)).is_some() { pb.f32(&g, &n(s)) as i32 } else { -1 } };
            let attn_norm = opt_f32(&mut pb, "attn_norm.weight");
            let q_inp_norm = opt_f32(&mut pb, "attn_q_inp_norm.weight");
            let k_inp_norm = opt_f32(&mut pb, "attn_k_inp_norm.weight");
            let v_inp_norm = opt_f32(&mut pb, "attn_v_inp_norm.weight");
            let attn_res_query = opt_f32(&mut pb, "attn_res_query.weight");
            let n_attn_q = g.opt(&n("attn_res_query.weight")).map(|t| if t.ne.len() > 1 { t.ne[1] as u32 } else { 1 }).unwrap_or(0);
            let layer = Layer {
                swa,
                wq: qw(&g, &n("attn_q.weight")), wgate: qw(&g, &n("attn_gate.weight")), wk: qw(&g, &n("attn_k.weight")),
                wv: qw(&g, &n("attn_v.weight")), wo: qw(&g, &n("attn_output.weight")), wrel: qw(&g, &n("attn_rel.weight")),
                wsink: qw(&g, &n("attn_sink_proj.weight")),
                kconvp: g.opt(&n("attn_k_conv_proj.weight")).map(|_| qw(&g, &n("attn_k_conv_proj.weight"))),
                vconvp: g.opt(&n("attn_v_conv_proj.weight")).map(|_| qw(&g, &n("attn_v_conv_proj.weight"))),
                attn_norm, q_inp_norm, k_inp_norm, v_inp_norm, attn_res_query, n_attn_q,
                ffn_res_query: pb.f32(&g, &n("ffn_res_query.weight")),
                ffn_norm: pb.f32(&g, &n("ffn_norm.weight")),
                q_clip: pb.f32(&g, &n("attn_q_clip.weight")),
                rel_clip: pb.f32(&g, &n("attn_rel_clip.weight")),
                rel_bias: pb.f32(&g, &n("attn_rel_bias.weight")),
                k_conv: pb.f32(&g, &n("attn_k_conv.weight")),
                v_conv: pb.f32(&g, &n("attn_v_conv.weight")),
                attn_post_conv: pb.f32(&g, &n("attn_post_conv.weight")),
                ffn_post_conv: pb.f32(&g, &n("ffn_post_conv.weight")),
                k_conv_t: pb.f32_conv_t(&g, &n("attn_k_conv.weight")),
                v_conv_t: pb.f32_conv_t(&g, &n("attn_v_conv.weight")),
                attn_post_conv_t: pb.f32_conv_t(&g, &n("attn_post_conv.weight")),
                ffn_post_conv_t: pb.f32_conv_t(&g, &n("ffn_post_conv.weight")),
                router: pb.bf16(&g, &n("ffn_gate_inp.weight")),
                exp_bias: pb.f32(&g, &n("exp_probs_b.bias")),
                gu: qw(&g, &n("ffn_gate_up_exps.weight")),
                dn: qw(&g, &n("ffn_down_exps.weight")),
                gu_scale: if g.opt(&n("ffn_gate_up_exps.scale")).is_some() { pb.f32(&g, &n("ffn_gate_up_exps.scale")) } else { 0 },
                dn_scale: if g.opt(&n("ffn_down_exps.scale")).is_some() { pb.f32(&g, &n("ffn_down_exps.scale")) } else { 0 },
            };
            assert!(layer.swa == (layer.attn_norm >= 0));
            assert!(layer.gu.ty == T_Q4_K || layer.gu.ty == T_NVFP4, "gate_up type {}", type_name(layer.gu.ty));
            assert!(layer.dn.ty == T_Q8_0 || layer.dn.ty == T_Q5_0 || layer.dn.ty == T_NVFP4, "down type {}", type_name(layer.dn.ty));
            // NVFP4 experts (the model's native format) carry a per-expert output scale
            assert!(layer.gu.ty != T_NVFP4 || g.opt(&n("ffn_gate_up_exps.scale")).is_some(), "NVFP4 gate_up without scale");
            assert!(layer.dn.ty != T_NVFP4 || g.opt(&n("ffn_down_exps.scale")).is_some(), "NVFP4 down without scale");
            for w in [&layer.wq, &layer.wgate, &layer.wk, &layer.wo, &layer.wrel, &layer.wsink] { assert_eq!(w.ty, T_Q4_K); }
            assert!(layer.wv.ty == T_Q4_K || layer.wv.ty == T_Q6_K);
            layers.push(layer);
        }
        let mut loops = Vec::new();
        for i in LOOP_START..LOOP_END {
            let n = |s: &str| format!("blk.{i}.{s}");
            let names = ["q", "k", "v", "ffn"];
            let mut lw = LoopW { msg_query: pb.f32(&g, &n("loop_msg_query.weight")), down: [0; 4], gain: [0; 4], forget: [0; 4] };
            for c in 0..4 {
                lw.down[c] = pb.bf16(&g, &n(&format!("loop_{}_ctrl_down.weight", names[c])));
                lw.gain[c] = pb.bf16(&g, &n(&format!("loop_{}_ctrl_gain.weight", names[c])));
                lw.forget[c] = pb.bf16(&g, &n(&format!("loop_{}_ctrl_forget.weight", names[c])));
            }
            loops.push(lw);
        }
        let tok_norm = pb.f32(&g, "token_embd_norm.weight");
        let output_norm = pb.f32(&g, "output_norm.weight");
        let output_res_query = pb.f32(&g, "output_res_query.weight");
        let tok_embd = qw(&g, "token_embd.weight");
        let output = qw(&g, "output.weight");
        assert_eq!(tok_embd.ty, T_Q4_K);
        assert_eq!(output.ty, T_Q6_K);
        let n_vocab = g.u(&a("vocab_size_unpadded")) as usize;
        let n_vocab_pad = output.rows as usize;

        let src = format!("{}{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}", if kv8 { "#define KV8 1\n" } else { "" }, include_str!("kernels.metal"), include_str!("prefill.metal"), include_str!("batch.metal"), include_str!("batch_opt.metal"), include_str!("verify.metal"), include_str!("kv_share.metal"), include_str!("bench_kernels.metal"), include_str!("multistream.metal"), include_str!("persona.metal"))
            + include_str!("vision.metal");
        let kvb = if kv8 { 1 } else { 2 };
        let gpu = Gpu::new(&src, KERNELS);
        let w = gpu.buffer_nocopy(g.map, g.map_len);
        pb.data.extend(std::iter::repeat(0u8).take(128 * NREL * 4));   // k_attn_h reads up to 95 rows past a relative-bias table
        let pbuf = gpu.buffer_with(&pb.data);

        let max_split = MAX_SPLIT;
        let ar = Arena::new(max_split, n_vocab_pad);
        // the tensor-op (MetalPerformancePrimitives) prefill paths are written for the M5 neural accelerators (GPU family Apple10):
        // on older GPUs the ops run without them (no faster than simdgroup matrices) and the register epilogues' accumulator
        // layout does not hold, so they default to the simdgroup-matrix kernels there. INK_TENSOR=1 / INK_NO_TENSOR=1 override.
        // NVFP4 experts: the simdgroup-matrix MoE GEMM (k_moe_gemm3) and the tensor one (k_moe_sg) apply their per-expert scales
        let has_nvfp4 = layers.iter().any(|l| l.gu.ty == T_NVFP4 || l.dn.ty == T_NVFP4);
        // With upstream PR #3 the register-epilogue (hgemm) kernels also handle the Apple7-9 "pair" accumulator layout, so the
        // layout is probed on every GPU (below); if it is neither quad (M5) nor pair, the simdgroup-matrix kernels are used.
        let try_tensor = std::env::var("INK_NO_TENSOR").is_err();
        let apple10 = gpu.dev.supportsFamily(objc2_metal::MTLGPUFamily::Apple10);
        let chunk: usize = std::env::var("INK_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(4096).min(max_ctx);
        assert!(chunk % 32 == 0 && chunk <= 4096);
        assert!(max_ctx % 64 == 0, "context size must be a multiple of 64");
        // the batch arena is allocated when a prefill needs it and released when generation starts
        let act = gpu.buffer(ar.total as usize * 4);
        // K/V cache layout: per slot [K: NKV x cap x HD][V: NKV x cap x HD] halfs, sliding-window and full slots in separate
        // buffers that both grow with the context (Metal commits a buffer when it is created, so capacity is real memory)
        let mut slot_kind = Vec::new();
        let (mut n_swa, mut n_full) = (0usize, 0usize);
        for s in 0..N_SLOT {
            let phys = if s < N_PHYS { s } else { LOOP_START + (s - N_PHYS) % (LOOP_END - LOOP_START) };
            if layers[phys].swa { slot_kind.push((true, n_swa)); n_swa += 1; } else { slot_kind.push((false, n_full)); n_full += 1; }
        }
        // Legacy single-stream dense KV uses 32-bit offsets (enforced in reserve()); 64-bit Kv256kPool supports 256K-1M+!
        let cap0 = KV_CAP0.min(max_ctx);
        let kv_swa = gpu.buffer(n_swa * 2 * NKV * cap0 * HD * kvb);
        let kv_full = gpu.buffer(n_full * 2 * NKV * cap0 * HD * kvb);
        let cs = gpu.buffer(N_SLOT * NCH * 3 * 4);
        let toks = gpu.buffer((max_ctx + 8) * 4);
        let ext = RefCell::new(gpu.buffer(E * 4));
        let ctr = gpu.buffer(4096 * 4);
        eprintln!("[inkling] loaded {} ({:.1} GiB mapped, {:.1} MiB params) in {:.2?}",
            path.rsplit('/').next().unwrap_or(path), g.file_len as f64 / (1u64 << 30) as f64, pb.data.len() as f64 / (1 << 20) as f64, t0.elapsed());
        let tier = if KV_DISK.load(std::sync::atomic::Ordering::Relaxed) {
            assert!(!kv8, "--kv-disk keeps the exact fp16 cache; it cannot be combined with --kv8");
            let path = std::env::temp_dir().join(format!("inkling-kv-{}.bin", std::process::id()));
            let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path).expect("create the K/V file");
            // uncached I/O: the point of the file is that its contents are NOT in memory
            unsafe { libc::fcntl(std::os::fd::AsRawFd::as_raw_fd(&file), libc::F_NOCACHE, 1); }
            let _ = std::fs::remove_file(&path);       // it lives as long as the process
            Some(Tier { file, on: Cell::new(false), lo: Default::default(), cold: Default::default(), filed: Default::default(), next: Cell::new(0),
                        min_n: std::env::var("INK_TIER_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(512),
                        stg: RefCell::new(gpu.buffer(16384)), half: Cell::new(0), pending: RefCell::new([None, None]),
                        plan: RefCell::new(Vec::new()), execs: RefCell::new(Vec::new()), loaded: Cell::new(usize::MAX),
                        read_bytes: Cell::new(0), read_time: Cell::new(Default::default()), unaligned: Cell::new(false) })
        } else { None };
        let eng = Engine {
            eps: g.f(&a("attention.layer_norm_rms_epsilon")) as f32,
            log_alpha: g.f(&a("attention.log_scale_alpha")) as f32,
            log_floor: g.f(&a("attention.log_scale_floor")) as f32,
            situ_beta: g.f(&a("activation.situ_beta")) as f32,
            situ_lbeta: g.f(&a("activation.situ_linear_beta")) as f32,
            wscale: g.f(&a("expert_weights_scale")) as f32,
            softcap: g.f(&a("final_logit_softcapping")) as f32,
            g, gpu, w, pb: pbuf, act: std::cell::RefCell::new(act), kv_swa: std::cell::RefCell::new(kv_swa), kv_full: std::cell::RefCell::new(kv_full),
            swa_cap: std::cell::Cell::new(cap0), full_cap: std::cell::Cell::new(cap0), slot_kind, tier, qcap: RefCell::new(None), prune: RefCell::new(None), persona: RefCell::new(None), verify_buf: RefCell::new(None), dn_q4: RefCell::new(None), verify_moe: std::cell::Cell::new(VerifyMoeOpt::exact()), loopcd: std::cell::Cell::new(crate::loopcd::LoopCdCfg::off()), loopcd_buf: RefCell::new(None), ws_bridge: RefCell::new(None), ws_harvest: RefCell::new(None), think_steer: RefCell::new(None), think_steer_l17: RefCell::new(None), think_steer_l17_all_pass: std::cell::Cell::new(false), think_steer_scales: std::cell::Cell::new([0.0; 8]), think_steer_cfg: std::cell::Cell::new(ThinkSteerCfg::default()), pb_orig: RefCell::new(None), cs, toks, ext, ext_n: std::cell::Cell::new(0), ctr, layers, loops, tok_embd, tok_norm, output, output_norm, output_res_query,
            ar, kv8, kvb, ba: Default::default(), chunk, tensor: try_tensor,
            hgemm: try_tensor && std::env::var("INK_NO_HGEMM").is_err(),
            accum_layout: AccumLayout::Unsupported,
            sep_comb: std::env::var("INK_FUSE_COMB").is_err(), // the fused variants (last threadgroup reads the other threadgroups' plain device stores) rely on cross-threadgroup
            // coherence that MSL only guarantees for coherent(device) memory: on M1 they read stale data. Opt-in only.
            sep_topk: std::env::var("INK_FUSE_TOPK").is_err(), sep_norm: std::env::var("INK_FUSE_NORM").is_err(), // non-tensor GEMM variant: 1 = original 64x32, 2 = 64x32 blocked tiles, 3 = 64x64 blocked tiles (default)
            gemm_v: std::env::var("INK_GEMM").ok().and_then(|v| v.parse().ok()).unwrap_or(3),
            moe_v: std::env::var("INK_MOE_GEMM").ok().and_then(|v| v.parse().ok()).unwrap_or(3),
            tail: std::cell::Cell::new(std::env::var("INK_NO_TAIL").is_err()),
            skip: Default::default(), n_pass_override: std::cell::Cell::new(N_PASS),
            skip_visit_mask: std::cell::Cell::new(0), skip_moe_mask: std::cell::Cell::new(0),
            per_stage_moe: std::cell::Cell::new(None), amateur_coda_moe: std::cell::Cell::new(None), use_pass2_slot_for_2p: std::cell::Cell::new(false),
            skip_pass0: std::cell::Cell::new(false), small_t: std::cell::Cell::new(false),
            stop: std::cell::Cell::new(usize::MAX), done: std::cell::Cell::new(0),
            last_out: Default::default(), last_mid: Default::default(), probe: Default::default(),
            max_ctx, n_vocab,
        };
        assert!(!has_nvfp4 || eng.moe_v >= 3, "NVFP4 experts need INK_MOE_GEMM >= 3");
        let mut eng = eng;
        if eng.hgemm {
            eng.ensure_batch(64);
            eng.accum_layout = eng.detect_layout();
            eng.release_batch();
            if eng.accum_layout == AccumLayout::Unsupported {
                eprintln!("[inkling] unexpected tensor accumulator layout on this GPU/OS: using the slower prefill path");
                eng.hgemm = false;
            }
        }
        // without the register epilogues, pre-M5 GPUs use the simdgroup-matrix kernels (the plain tensor-op ones are slower
        // there); INK_TENSOR=1 forces the latter
        if !eng.hgemm && !apple10 && std::env::var("INK_TENSOR").is_err() { eng.tensor = false; }
        if !eng.tensor { eprintln!("[inkling] simdgroup-matrix prefill"); }
        else if eng.accum_layout == AccumLayout::Pair { eprintln!("[inkling] tensor-op prefill, pair accumulator layout (pre-M5 GPU)"); }
        if std::env::var("INK_NO_WARM").is_err() { eng.warm(); }
        eng
    }

    /// GPU-repack all 24 physical layers' `moe_down` (`Q8_0`/`Q5_0`, 6.64 GiB) into compact `Q4_0` (4.27 GiB) in ~150-220 ms.
    /// Defaults to MSE-optimal clipping across full [-8, +7] (zero runtime overhead vs naive RTN).
    pub fn init_moe_down_q4(&self) {
        if let Some(ref mut v) = *self.dn_q4.borrow_mut() {
            v.active = true;
            return;
        }
        self.init_moe_down_q4_opts(true, false, None, None);
    }

    /// Extended GPU repack supporting:
    /// - `mse`: 12-step MSE clipping over [-8,+7] + closed-form L2 refit (`0.00 ms` runtime cost)
    /// - `wht32`: QuaRot block-32 Rademacher + normalized WHT32 rotation (`~0.1-0.2 ms/step` online `k_wht32_act`)
    /// - `imatrix`: optional `[N_PHYS * FF]` diagonal activation importance weights (used when `!wht32`)
    /// - `row_gain`: optional `[N_PHYS * E]` per-row output channel gains folded directly into `ob->d` (`0` FLOPs)
    /// Reuses existing 4.27 GiB GPU buffer if already allocated (OOM-safe across ablations).
    pub fn init_moe_down_q4_opts(
        &self,
        mse: bool,
        wht32: bool,
        imatrix: Option<&[f32]>,
        row_gain: Option<&[f32]>,
    ) {
        self.init_moe_down_q4_full(mse, wht32, imatrix, row_gain, None);
    }

    /// Full GPU repack supporting MSE clipping, QuaRot WHT32, LoopCD `imatrix`, per-row `row_gain`,
    /// and Tier 5 AlphaEdit null-space projection (`W_dn <- (I - eta * V_safe V_safe^T) W_dn`) fused at `0.00 ms` runtime!
    pub fn init_moe_down_q4_full(
        &self,
        mse: bool,
        wht32: bool,
        imatrix: Option<&[f32]>,
        row_gain: Option<&[f32]>,
        alphaedit: Option<&crate::ws_edit::AlphaEditDnProj>,
    ) {
        #[repr(C)] #[derive(Clone, Copy)]
        struct RepackDnQ4Args {
            src_lo: u32, src_hi: u32, dst_lo: u32, dst_hi: u32,
            n_blocks: u32, src_type: u32, flags: u32, imat_off: u32,
            gain_off: u32, v_off: u32, ae_rank: u32, ae_eta_bits: u32,
        }
        #[repr(C)] #[derive(Clone, Copy)]
        struct AlphaEditZArgs {
            src_lo: u32, src_hi: u32, src_type: u32, v_off: u32,
            rank: u32, pad0: u32, pad1: u32, pad2: u32,
        }
        let t0 = std::time::Instant::now();
        let blocks_per_layer = NEXP * E * (FF / 32);
        let layer_bytes = (blocks_per_layer * 18) as u64;
        let total_bytes = (N_PHYS as u64 * layer_bytes) as usize;

        let mut base_flags = 0u32;
        if mse { base_flags |= 1u32; }
        if wht32 { base_flags |= 2u32; }
        // Unrotated activation `imatrix` is only valid in the unrotated channel basis (`!wht32`);
        // in the QuaRot `wht32` basis, Walsh-Hadamard already equalizes energy across all 32 bins.
        let imat_buf = if !wht32 {
            if let Some(im) = imatrix {
                assert_eq!(im.len(), N_PHYS * FF, "imatrix must have N_PHYS * FF elements");
                base_flags |= 4u32;
                Some(self.gpu.buffer_with(bytemuck_f32_slice(im)))
            } else {
                None
            }
        } else {
            None
        };
        let gain_buf = if let Some(rg) = row_gain {
            assert_eq!(rg.len(), N_PHYS * E, "row_gain must have N_PHYS * E elements");
            base_flags |= 8u32;
            Some(self.gpu.buffer_with(bytemuck_f32_slice(rg)))
        } else {
            None
        };
        let (v_safe_buf, ae_z_buf) = if let Some(ae) = alphaedit {
            let vb = self.gpu.buffer_with(bytemuck_f32_slice(&ae.v_safe));
            let zb = self.gpu.buffer(NEXP * (ae.rank as usize).max(1) * FF * 4);
            (Some(vb), Some(zb))
        } else {
            (None, None)
        };

        let mut slot = self.dn_q4.borrow_mut();
        let (dst_buf, offs) = if let Some(ref mut st) = *slot {
            (&st.buf, st.offs.clone())
        } else {
            let dst = self.gpu.buffer(total_bytes);
            let mut offs = Vec::with_capacity(N_PHYS);
            for ip in 0..N_PHYS {
                offs.push((ip as u64) * layer_bytes);
            }
            *slot = Some(DnQ4State { buf: dst, offs: offs.clone(), active: true, mse, wht32, layer_mask: (1u32 << N_PHYS) - 1 });
            (&slot.as_ref().unwrap().buf, offs)
        };

        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        for (ip, l) in self.layers.iter().enumerate() {
            let mut lflags = base_flags;
            let mut v_off = 0u32;
            let mut ae_rank = 0u32;
            let mut ae_eta_bits = 0u32;
            if let Some(ae) = alphaedit {
                if (ip as u32) >= ae.layer_start && (ip as u32) < ae.layer_end && ae.rank > 0 && ae.eta.abs() > 1e-6 {
                    let li = (ip as u32) - ae.layer_start;
                    v_off = li * ae.rank * (E as u32);
                    ae_rank = ae.rank;
                    ae_eta_bits = ae.eta.to_bits();
                    lflags |= 16u32;
                    let za = AlphaEditZArgs {
                        src_lo: l.dn.off as u32,
                        src_hi: (l.dn.off >> 32) as u32,
                        src_type: l.dn.ty,
                        v_off,
                        rank: ae.rank,
                        pad0: 0, pad1: 0, pad2: 0,
                    };
                    e.pso(&self.gpu.pso("k_dn_alphaedit_z"));
                    e.buf(&self.w, 0, 0);
                    e.buf(v_safe_buf.as_ref().unwrap(), 0, 1);
                    e.buf(ae_z_buf.as_ref().unwrap(), 0, 2);
                    e.bytes(&za, 5);
                    e.dispatch((FF / 32, NEXP, 1), 32);
                    e.barrier();
                }
            }
            let doff = offs[ip];
            let a = RepackDnQ4Args {
                src_lo: l.dn.off as u32,
                src_hi: (l.dn.off >> 32) as u32,
                dst_lo: doff as u32,
                dst_hi: (doff >> 32) as u32,
                n_blocks: blocks_per_layer as u32,
                src_type: l.dn.ty,
                flags: lflags,
                imat_off: (ip * FF) as u32,
                gain_off: (ip * E) as u32,
                v_off,
                ae_rank,
                ae_eta_bits,
            };
            e.pso(&self.gpu.pso("k_repack_dn_to_q4"));
            e.buf(&self.w, 0, 0);
            e.buf(dst_buf, 0, 1);
            e.buf(imat_buf.as_ref().unwrap_or(&self.ctr), 0, 2);
            e.buf(gain_buf.as_ref().unwrap_or(&self.ctr), 0, 3);
            e.buf(v_safe_buf.as_ref().unwrap_or(&self.ctr), 0, 6);
            e.buf(ae_z_buf.as_ref().unwrap_or(&self.ctr), 0, 7);
            e.bytes(&a, 5);
            e.dispatch((blocks_per_layer.div_ceil(256), 1, 1), 256);
            if (lflags & 16u32) != 0u32 {
                e.barrier(); // reuse ae_z_buf cleanly on next layer!
            }
        }
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(ref mut st) = *slot {
            st.active = true;
            st.mse = mse;
            st.wht32 = wht32;
        }
        eprintln!(
            "[inkling] GPU-repacked moe_down (24 layers) -> Q4_0 [mse={mse} wht32={wht32} imat={} gain={} ae={}] ({:.2} GiB) in {:.0} ms",
            imatrix.is_some(),
            row_gain.is_some(),
            alphaedit.is_some(),
            total_bytes as f64 / 1073741824.0,
            t0.elapsed().as_secs_f64() * 1e3,
        );
    }

    // ---- Weight-Space Editing Helpers (mutable unified-memory `pb` + `ReplaceMeBridge` + `WsHarvest`) ----

    fn ensure_pb_orig(&self) {
        let mut orig = self.pb_orig.borrow_mut();
        if orig.is_none() {
            let len = self.pb.length();
            let src = unsafe { std::slice::from_raw_parts(self.pb.contents().as_ptr() as *const u8, len) };
            *orig = Some(src.to_vec());
        }
    }

    pub fn read_pb_f32(&self, byte_off: u32, len: usize) -> Vec<f32> {
        let ptr = self.pb.contents().as_ptr() as *const u8;
        unsafe { std::slice::from_raw_parts(ptr.add(byte_off as usize) as *const f32, len).to_vec() }
    }

    pub fn patch_pb_f32(&self, byte_off: u32, vals: &[f32]) {
        self.ensure_pb_orig();
        let ptr = self.pb.contents().as_ptr() as *mut u8;
        unsafe {
            let dst = std::slice::from_raw_parts_mut(ptr.add(byte_off as usize) as *mut f32, vals.len());
            dst.copy_from_slice(vals);
        }
    }

    pub fn read_pb_bf16(&self, byte_off: u32, len: usize) -> Vec<f32> {
        let ptr = self.pb.contents().as_ptr() as *const u8;
        let sl = unsafe { std::slice::from_raw_parts(ptr.add(byte_off as usize) as *const u16, len) };
        sl.iter().map(|&u| crate::ws_edit::bf16_to_f32(u)).collect()
    }

    pub fn patch_pb_bf16(&self, byte_off: u32, vals: &[f32]) {
        self.ensure_pb_orig();
        let ptr = self.pb.contents().as_ptr() as *mut u8;
        unsafe {
            let dst = std::slice::from_raw_parts_mut(ptr.add(byte_off as usize) as *mut u16, vals.len());
            for (d, &v) in dst.iter_mut().zip(vals.iter()) {
                *d = crate::ws_edit::f32_to_bf16(v);
            }
        }
    }

    pub fn restore_pb(&self) {
        if let Some(ref orig) = *self.pb_orig.borrow() {
            let dst = self.pb.contents().as_ptr() as *mut u8;
            unsafe {
                std::ptr::copy_nonoverlapping(orig.as_ptr(), dst, orig.len());
            }
        }
    }

    pub fn snapshot_pb(&self) -> Vec<u8> {
        let len = self.pb.length();
        let src = unsafe { std::slice::from_raw_parts(self.pb.contents().as_ptr() as *const u8, len) };
        src.to_vec()
    }

    pub fn load_pb_bytes(&self, bytes: &[u8]) {
        assert_eq!(bytes.len(), self.pb.length());
        let dst = self.pb.contents().as_ptr() as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
    }

    pub fn set_ws_bridge(&self, bridge: Option<&crate::ws_edit::ReplaceMeBridge>) {
        if let Some(br) = bridge {
            let u16_bytes = |s: &[u16]| unsafe {
                std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2)
            };
            let b0_w = self.gpu.buffer_with(u16_bytes(&br.b0_w_f16));
            let b0_b = self.gpu.buffer_with(bytemuck_f32_slice(&br.b0_bias));
            let b1_w = self.gpu.buffer_with(u16_bytes(&br.b1_w_f16));
            let b1_b = self.gpu.buffer_with(bytemuck_f32_slice(&br.b1_bias));
            let out_wb = if !br.out_w_f16.is_empty() && br.out_bias.len() == E {
                Some((
                    self.gpu.buffer_with(u16_bytes(&br.out_w_f16)),
                    self.gpu.buffer_with(bytemuck_f32_slice(&br.out_bias)),
                ))
            } else {
                None
            };
            let is_p0_bridge = br.b0_w_f16.len() == E * E;
            let scratch = self.gpu.buffer(8 * E * 4);
            *self.ws_bridge.borrow_mut() = Some(crate::ws_edit::WsBridgeGpu {
                b0_w, b0_b, b1_w, b1_b, out_wb, scratch, is_p0_bridge, active: true,
            });
        } else {
            *self.ws_bridge.borrow_mut() = None;
        }
    }

    pub fn set_ws_bridge_active(&self, on: bool) {
        if let Some(ref mut br) = *self.ws_bridge.borrow_mut() {
            br.active = on;
        }
    }

    pub fn ws_bridge_active(&self) -> bool {
        self.ws_bridge.borrow().as_ref().is_some_and(|b| b.active && !b.is_p0_bridge)
    }

    pub fn ws_p0_bridge_active(&self) -> bool {
        self.ws_bridge.borrow().as_ref().is_some_and(|b| b.active && b.is_p0_bridge)
    }

    /// Apply a loaded `.ipatch` bundle cleanly (`pb_patches`, `bridge`, and optional `dnQ4` repack with
    /// `imatrix` + `row_gain` + `alphaedit_dn`).
    pub fn apply_ws_patch(&self, patch: &crate::ws_edit::WsPatch, use_dn_q4: bool, use_wht32: bool) {
        self.restore_pb();
        for p in &patch.pb_patches {
            if p.is_bf16 {
                self.patch_pb_bf16(p.pb_off, &p.vals);
            } else {
                self.patch_pb_f32(p.pb_off, &p.vals);
            }
        }
        self.set_ws_bridge(patch.bridge.as_ref());
        if use_dn_q4 || patch.imatrix.is_some() || patch.row_gain.is_some() || patch.alphaedit_dn.is_some() {
            if use_dn_q4 {
                self.init_moe_down_q4_full(
                    true,
                    use_wht32,
                    patch.imatrix.as_deref(),
                    patch.row_gain.as_deref(),
                    patch.alphaedit_dn.as_ref(),
                );
            }
        }
    }

    pub fn enable_ws_harvest(&self, capture_layers: bool) {
        let mk = |n_f32: usize| {
            let b = self.gpu.buffer(n_f32 * 4);
            unsafe { std::ptr::write_bytes(b.contents().as_ptr() as *mut u8, 0, n_f32 * 4); }
            b
        };
        *self.ws_harvest.borrow_mut() = Some(crate::ws_edit::WsHarvestGpu {
            prelude: mk(8 * E),
            b0: [mk(8 * E), mk(8 * E), mk(8 * E)],
            b1: [mk(8 * E), mk(8 * E), mk(8 * E)],
            fout: mk(8 * E),
            layer_h: mk(if capture_layers { N_PHYS * 8 * E } else { 8 * E }),
            act_sq: mk(N_PHYS * FF),
            yd_sq: mk(N_PHYS * E),
            exp_mass: mk(N_PHYS * NEXP),
            capture_layers,
        });
    }

    pub fn clear_ws_harvest_stats(&self) {
        if let Some(ref h) = *self.ws_harvest.borrow() {
            for b in [&h.act_sq, &h.yd_sq, &h.exp_mass] {
                unsafe { std::ptr::write_bytes(b.contents().as_ptr() as *mut u8, 0, b.length()); }
            }
        }
    }

    pub fn disable_ws_harvest(&self) {
        *self.ws_harvest.borrow_mut() = None;
    }

    /// Warm-start Pass-0 bridge (`WS2P-P0`): maps `prelude` (`[t, E]`) -> `(b0_p0, b1_p0)` in `~0.08 ms` per 8 tokens!
    /// Loops over `t` in chunks of 8 so both speculative verify (`t <= 8`) and chunked prefill (`t <= 512`) work seamlessly.
    pub(crate) fn encode_p0_bridge(
        &self, e: &Enc, t: usize, pre_off: u32, dst_b0_off: u32, dst_b1_off: u32,
    ) {
        let br_ref = self.ws_bridge.borrow();
        let Some(ref br) = *br_ref else { return; };
        if !br.active || !br.is_p0_bridge { return; }
        #[repr(C)] #[derive(Clone, Copy)]
        struct ReplaceMeBridgeArgs { b1_off: u32, b0_off: u32, t: u32, is_pair: u32, pad0: u32, pad1: u32, pad2: u32, pad3: u32 }
        #[repr(C)] #[derive(Clone, Copy)]
        struct ReplaceMeCommitArgs { dst_f32_off: u32, dst_h_off: u32, n_elems: u32, write_half: u32 }
        let mut done = 0usize;
        while done < t {
            let ch = (t - done).min(8);
            let tok_off = (done * E) as u32;
            let n_elems = (ch * E) as u32;
            for &(dst_off, w_buf, b_buf) in &[
                (dst_b0_off + tok_off, &br.b0_w, &br.b0_b),
                (dst_b1_off + tok_off, &br.b1_w, &br.b1_b),
            ] {
                let pre_ch = pre_off + tok_off;
                let ba = ReplaceMeBridgeArgs { b1_off: pre_ch, b0_off: pre_ch, t: ch as u32, is_pair: 0, pad0: 0, pad1: 0, pad2: 0, pad3: 0 };
                e.pso(&self.gpu.pso("k_replaceme_bridge_f32"));
                e.buf(w_buf, 0, 0);
                e.buf(b_buf, 0, 1);
                e.buf(&br.scratch, 0, 3);
                e.bytes(&ba, 5);
                e.dispatch((E / 4, 1, 1), 128);
                e.barrier();
                let ca = ReplaceMeCommitArgs { dst_f32_off: dst_off, dst_h_off: 0, n_elems, write_half: 0 };
                e.pso(&self.gpu.pso("k_replaceme_commit_f32"));
                e.buf(&br.scratch, 0, 0);
                e.bytes(&ca, 5);
                e.dispatch(((n_elems as usize).div_ceil(256), 1, 1), 256);
                e.barrier();
            }
            done += ch;
        }
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
    }

    pub(crate) fn encode_replaceme_bridge_pair(
        &self, e: &Enc, t: usize, b0_off: u32, b0_ref_off: u32, b1_off: u32, b1_ref_off: u32,
    ) {
        let br_ref = self.ws_bridge.borrow();
        let Some(ref br) = *br_ref else { return; };
        if !br.active { return; }
        #[repr(C)] #[derive(Clone, Copy)]
        struct ReplaceMeBridgeArgs { b1_off: u32, b0_off: u32, t: u32, is_pair: u32, pad0: u32, pad1: u32, pad2: u32, pad3: u32 }
        #[repr(C)] #[derive(Clone, Copy)]
        struct ReplaceMeCommitArgs { dst_f32_off: u32, dst_h_off: u32, n_elems: u32, write_half: u32 }
        let n_elems = (t * E) as u32;
        for &(cur_off, ref_off, w_buf, b_buf) in &[
            (b0_off, b0_ref_off, &br.b0_w, &br.b0_b),
            (b1_off, b1_ref_off, &br.b1_w, &br.b1_b),
        ] {
            let ba = ReplaceMeBridgeArgs { b1_off: cur_off, b0_off: ref_off, t: t as u32, is_pair: 1, pad0: 0, pad1: 0, pad2: 0, pad3: 0 };
            e.pso(&self.gpu.pso("k_replaceme_bridge_f32"));
            e.buf(w_buf, 0, 0);
            e.buf(b_buf, 0, 1);
            e.buf(&br.scratch, 0, 3);
            e.bytes(&ba, 5);
            e.dispatch((E / 4, 1, 1), 128);
            e.barrier();
            let ca = ReplaceMeCommitArgs { dst_f32_off: cur_off, dst_h_off: 0, n_elems, write_half: 0 };
            e.pso(&self.gpu.pso("k_replaceme_commit_f32"));
            e.buf(&br.scratch, 0, 0);
            e.bytes(&ca, 5);
            e.dispatch(((n_elems as usize).div_ceil(256), 1, 1), 256);
            e.barrier();
        }
        // Restore buffer(0)=self.w, buffer(1)=self.pb!
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
    }

    pub(crate) fn encode_replaceme_out_bridge(
        &self, e: &Enc, t: usize, fout_f32_off: u32, fout_h_off: u32, write_half: bool,
    ) {
        let br_ref = self.ws_bridge.borrow();
        let Some(ref br) = *br_ref else { return; };
        if !br.active { return; }
        let Some((ref out_w, ref out_b)) = br.out_wb else { return; };
        #[repr(C)] #[derive(Clone, Copy)]
        struct ReplaceMeBridgeArgs { b1_off: u32, b0_off: u32, t: u32, is_pair: u32, pad0: u32, pad1: u32, pad2: u32, pad3: u32 }
        #[repr(C)] #[derive(Clone, Copy)]
        struct ReplaceMeCommitArgs { dst_f32_off: u32, dst_h_off: u32, n_elems: u32, write_half: u32 }
        let n_elems = (t * E) as u32;
        let ba = ReplaceMeBridgeArgs { b1_off: fout_f32_off, b0_off: fout_f32_off, t: t as u32, is_pair: 0, pad0: 0, pad1: 0, pad2: 0, pad3: 0 };
        e.pso(&self.gpu.pso("k_replaceme_bridge_f32"));
        e.buf(out_w, 0, 0);
        e.buf(out_b, 0, 1);
        e.buf(&br.scratch, 0, 3);
        e.bytes(&ba, 5);
        e.dispatch((E / 4, 1, 1), 128);
        e.barrier();
        let ca = ReplaceMeCommitArgs { dst_f32_off: fout_f32_off, dst_h_off: fout_h_off, n_elems, write_half: write_half as u32 };
        e.pso(&self.gpu.pso("k_replaceme_commit_f32"));
        e.buf(&br.scratch, 0, 0);
        e.bytes(&ca, 5);
        e.dispatch(((n_elems as usize).div_ceil(256), 1, 1), 256);
        e.barrier();
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
    }

    /// Install or clear an opt-in Mechanistic Thinking-Only Effort-Circuit steering vector (`len == E` F32).
    pub fn set_think_steer_dir(&self, dir: Option<&[f32]>) {
        self.think_steer_scales.set([0.0; 8]);
        let Some(v) = dir else {
            *self.think_steer.borrow_mut() = None;
            return;
        };
        assert_eq!(v.len(), E, "think_steer_dir must have length E={E}");
        let buf = self.gpu.buffer(E * 4);
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr(), buf.contents().as_ptr() as *mut f32, E);
        }
        *self.think_steer.borrow_mut() = Some(buf);
    }

    /// Dispatch `k_steer_fout_masked` (`~0.008 ms`) ONLY when a direction is loaded and at least one verify slot has scale != 0.
    pub(crate) fn encode_think_steer_fout(&self, e: &Enc, t: usize, fout_f32_off: u32, fout_h_off: u32, tok_base: u32) {
        let scales = self.think_steer_scales.get();
        if !scales[..t.min(8)].iter().any(|&s| s.abs() > 1e-6) {
            return;
        }
        let borrow = self.think_steer.borrow();
        let Some(ref dir_buf) = *borrow else { return; };
        let cfg = self.think_steer_cfg.get();
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SteerFoutArgs {
            fout_off: u32,
            fouth_off: u32,
            e: u32,
            t: u32,
            tok_base: u32,
            end_msg_id: u32,
            text_id: u32,
            pad0: u32,
            scales: [f32; 8],
        }
        let sa = SteerFoutArgs {
            fout_off: fout_f32_off, fouth_off: fout_h_off, e: E as u32, t: t as u32,
            tok_base, end_msg_id: cfg.end_msg_id, text_id: cfg.text_id, pad0: 0, scales,
        };
        let n = (t * E) as u32;
        e.pso(&self.gpu.pso("k_steer_fout_masked"));
        e.buf(dir_buf, 0, 8);
        e.bytes(&sa, 5);
        e.dispatch(((n as usize).div_ceil(256), 1, 1), 256);
        e.barrier();
    }

    /// Install or clear an opt-in Mid-Network `L17` (Loop Exit -> Coda Entry!) Effort/Density-Circuit residual steering vector (`len == E` F32).
    pub fn set_think_steer_l17_dir(&self, dir: Option<&[f32]>, all_passes: bool) {
        self.think_steer_l17_all_pass.set(all_passes);
        let Some(v) = dir else {
            *self.think_steer_l17.borrow_mut() = None;
            return;
        };
        assert_eq!(v.len(), E, "think_steer_l17_dir must have length E={E}");
        let buf = self.gpu.buffer(E * 4);
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr(), buf.contents().as_ptr() as *mut f32, E);
        }
        *self.think_steer_l17.borrow_mut() = Some(buf);
    }

    /// Dispatch in-place F32 `k_steer_fout_masked` (`fouth_off = 0`, `~0.008 ms`) on `L17` loop-exit residual `cur_off`!
    pub(crate) fn encode_think_steer_l17(&self, e: &Enc, t: usize, cur_off: u32, is_final_pass: bool, tok_base: u32) {
        if !is_final_pass && !self.think_steer_l17_all_pass.get() {
            return;
        }
        let scales = self.think_steer_scales.get();
        if !scales[..t.min(8)].iter().any(|&s| s.abs() > 1e-6) {
            return;
        }
        let borrow = self.think_steer_l17.borrow();
        let Some(ref dir_buf) = *borrow else { return; };
        let cfg = self.think_steer_cfg.get();
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SteerFoutArgs {
            fout_off: u32,
            fouth_off: u32,
            e: u32,
            t: u32,
            tok_base: u32,
            end_msg_id: u32,
            text_id: u32,
            pad0: u32,
            scales: [f32; 8],
        }
        let sa = SteerFoutArgs {
            fout_off: cur_off, fouth_off: 0, e: E as u32, t: t as u32,
            tok_base, end_msg_id: cfg.end_msg_id, text_id: cfg.text_id, pad0: 0, scales,
        };
        let n = (t * E) as u32;
        e.pso(&self.gpu.pso("k_steer_fout_masked"));
        e.buf(dir_buf, 0, 8);
        e.bytes(&sa, 5);
        e.dispatch(((n as usize).div_ceil(256), 1, 1), 256);
        e.barrier();
    }

    pub fn set_moe_down_q4(&self, on: bool) {
        if let Some(ref mut v) = *self.dn_q4.borrow_mut() {
            v.active = on;
        }
    }
    pub fn set_moe_down_q4_mask(&self, mask: u32) {
        if let Some(ref mut v) = *self.dn_q4.borrow_mut() {
            v.layer_mask = mask;
        }
    }
    pub fn moe_down_q4_mask(&self) -> u32 {
        self.dn_q4.borrow().as_ref().map_or((1u32 << N_PHYS) - 1, |v| v.layer_mask)
    }

    pub fn moe_down_q4_active(&self) -> bool {
        self.dn_q4.borrow().as_ref().is_some_and(|v| v.active)
    }

    pub fn moe_down_q4_wht32(&self) -> bool {
        self.dn_q4.borrow().as_ref().is_some_and(|v| v.active && v.wht32)
    }

    /// Configure opt-in LoopCD (Loop-wise Contrastive Decoding). Default is `LoopCdCfg::off()`.
    /// Lazily allocates `LoopCdBuf` (~13.1 MiB) only when `Logits` or `Adaptive` mode is enabled.
    pub fn set_loopcd(&self, cfg: crate::loopcd::LoopCdCfg) {
        let cfg = cfg.sanitized();
        self.loopcd.set(cfg);
        if cfg.is_logits() {
            self.ensure_loopcd_buf();
        }
    }

    #[inline]
    pub fn loopcd_cfg(&self) -> crate::loopcd::LoopCdCfg {
        self.loopcd.get()
    }

    /// Effective softcap to pass to downstream samplers / speculative verifiers on decode steps.
    /// Returns `0.0` when `LoopCD-Logits`/`Adaptive` is active (since softcap is already applied
    /// inside `k_loopcd_logits_*` prior to contrasting), preventing double-softcapping.
    #[inline]
    pub fn effective_decode_softcap(&self) -> f32 {
        let cfg = self.loopcd.get();
        let n_pass = self.n_pass_override.get().clamp(1, N_PASS);
        if cfg.is_logits() && cfg.active_ref_pass(n_pass).is_some() {
            0.0
        } else {
            self.softcap
        }
    }

    /// Lazily allocate GPU scratch buffers for `LoopCD-Logits` / `LoopCD-Adaptive` (~13.1 MiB total).
    pub fn ensure_loopcd_buf(&self) {
        if self.loopcd_buf.borrow().is_some() {
            return;
        }
        let n_coda = N_PHYS - LOOP_END; // 6
        let vocab_stride = (self.output.rows as usize).max(self.n_vocab).div_ceil(64) * 64;
        *self.loopcd_buf.borrow_mut() = Some(LoopCdBuf {
            coda_cs_f32: self.gpu.buffer(n_coda * NCH * 3 * 4),
            coda_cs_hcs: self.gpu.buffer(n_coda * NCH * 3 * 2),
            fout_ref: self.gpu.buffer(8 * E * 4),
            ver_zr: self.gpu.buffer(8 * vocab_stride * 4),
            ver_zref: self.gpu.buffer(8 * vocab_stride * 4),
            stats: self.gpu.buffer(8 * 128 * 16),
            params: self.gpu.buffer(8 * 16),
            vocab_stride,
        });
    }

    /// Extrapolate looped-core block outputs `(b0, b1)` in-place for `LoopCD-Hidden`:
    /// `b_final <- b_final + omega * (b_final - b_ref)` across `n` floats (`t * E`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_loopcd_hidden_pair(
        &self, e: &Enc, b0_dst: u32, b0_ref: u32, b1_dst: u32, b1_ref: u32, n: usize, omega: f32,
    ) {
        let g = (n.div_ceil(256), 1, 1);
        let a0 = LoopCdHiddenArgs { dst_off: b0_dst, ref_off: b0_ref, n: n as u32, omega };
        self.go(e, C_OMIX, "k_loopcd_hidden", &a0, g, 256);
        let a1 = LoopCdHiddenArgs { dst_off: b1_dst, ref_off: b1_ref, n: n as u32, omega };
        self.go(e, C_OMIX, "k_loopcd_hidden", &a1, g, 256);
    }

    /// Single-weight-read B=1 Q6_K dual LM head (`fout_R` + `lc.fout_ref`) followed by exact
    /// full-vocab softcap + softmax top-2 margin + APC plausibility mask + contrastive update into `act_buf[zr_off..]`.
    pub(crate) fn encode_loopcd_b1_lmhead_and_apply(
        &self, e: &Enc, act_buf: &Buf, xr_off: u32, zr_off: u32, cfg: crate::loopcd::LoopCdCfg,
    ) {
        let lc_ref = self.loopcd_buf.borrow();
        let lc = lc_ref.as_ref().expect("ensure_loopcd_buf before LoopCD-Logits");
        e.buf(&lc.fout_ref, 0, 8);
        e.buf(&lc.ver_zref, 0, 9);
        let la = LmHeadDualF32Args {
            w_lo: self.output.off as u32,
            w_hi: (self.output.off >> 32) as u32,
            row_bytes: self.output.row_bytes,
            n_vocab: self.n_vocab as u32,
            k: self.output.k,
            xr_off,
            zr_off,
            pad0: 0,
        };
        self.go(e, C_LMHEAD, "k_lmhead_q6k_dual_f32", &la, (self.n_vocab.div_ceil(8), 1, 1), 128);

        e.buf(act_buf, (zr_off as usize) * 4, 8);
        e.buf(&lc.ver_zref, 0, 9);
        e.buf(&lc.stats, 0, 10);
        e.buf(&lc.params, 0, 11);
        let ca = LoopCdLogitsArgs {
            n_vocab: self.n_vocab as u32,
            stride: lc.vocab_stride as u32,
            adaptive: cfg.is_adaptive() as u32,
            pad0: if self.n_vocab > 199_998 { 199_998 } else { 0 },
            omega: cfg.omega,
            alpha: cfg.alpha,
            softcap: self.softcap,
            pad1: 0.0,
        };
        self.go(e, C_ARGMAX, "k_loopcd_logits_stats", &ca, (128, 1, 1), 256);
        self.go(e, C_ARGMAX, "k_loopcd_logits_reduce", &ca, (1, 1, 1), 128);
        self.go(e, C_ARGMAX, "k_loopcd_logits_apply", &ca, (self.n_vocab.div_ceil(256), 1, 1), 256);
    }

    /// Single-weight-read `T = 1..=8` Q6_K dual Verify LM head (`ver_fout_h` + `lc.fout_ref`) followed by
    /// exact full-vocab LoopCD contrast + 1-dispatch top-8 part + bitonic top-64 into `act_buf[topk_off..]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_loopcd_ver_lmhead_and_topk(
        &self, e: &Enc, t: usize, xh_off: u32, cand_off: u32, topk_off: u32, cfg: crate::loopcd::LoopCdCfg,
    ) {
        let lc_ref = self.loopcd_buf.borrow();
        let lc = lc_ref.as_ref().expect("ensure_loopcd_buf before LoopCD-Logits verify");
        e.buf(&lc.ver_zr, 0, 8);
        e.buf(&lc.ver_zref, 0, 9);
        e.buf(&lc.fout_ref, 0, 10);
        let la = VerLmDualArgs {
            w_lo: self.output.off as u32,
            w_hi: (self.output.off >> 32) as u32,
            row_bytes: self.output.row_bytes,
            n_vocab: self.n_vocab as u32,
            k: self.output.k,
            t: t as u32,
            xh_off,
            stride: lc.vocab_stride as u32,
        };
        let dk = if t <= 4 { "k_ver_lmhead_q6k_dual_4" } else { "k_ver_lmhead_q6k_dual" };
        self.go(e, C_LMHEAD, dk, &la, (128, 1, 1), 256);

        e.buf(&lc.stats, 0, 10);
        e.buf(&lc.params, 0, 11);
        let ca = LoopCdLogitsArgs {
            n_vocab: self.n_vocab as u32,
            stride: lc.vocab_stride as u32,
            adaptive: cfg.is_adaptive() as u32,
            pad0: if self.n_vocab > 199_998 { 199_998 } else { 0 },
            omega: cfg.omega,
            alpha: cfg.alpha,
            softcap: self.softcap,
            pad1: 0.0,
        };
        self.go(e, C_ARGMAX, "k_loopcd_logits_stats", &ca, (128, t, 1), 256);
        self.go(e, C_ARGMAX, "k_loopcd_logits_reduce", &ca, (t, 1, 1), 128);

        let fa = LoopCdVerApplyTopkArgs {
            n_vocab: self.n_vocab as u32,
            stride: lc.vocab_stride as u32,
            cand_off,
            pad0: ca.pad0,
            alpha: cfg.alpha,
            softcap: self.softcap,
            pad1: 0.0,
            pad2: 0.0,
        };
        self.go(e, C_ARGMAX, "k_loopcd_ver_apply_topk_part", &fa, (128, t, 1), 256);
        let tf = VerTopkPartArgs {
            slice_off: topk_off,
            vstart: 0,
            vcount: 0,
            cand_off,
            slice_idx: 0,
            n_slices: 4,
            top_k: crate::spec::SPEC_TOP_K as u32,
            pad0: 0,
        };
        self.go(e, C_ARGMAX, "k_ver_topk_final_bitonic", &tf, (t, 1, 1), 256);
    }

    /// (k_base, v_base, cap) of a slot's K/V inside its buffer (offsets in cache elements: fp16, or bytes with --kv8)
    pub fn kv_slot(&self, slot: usize) -> (u32, u32, u32) {
        let (swa, i) = self.slot_kind[slot];
        let cap = if swa { self.swa_cap.get() } else { self.full_cap.get() };
        ((i * 2 * NKV * cap * HD) as u32, ((i * 2 + 1) * NKV * cap * HD) as u32, cap as u32)
    }
    /// bind the K/V buffer a layer's kernels address through buffer 3
    fn bind_kv(&self, e: &Enc, swa: bool) { if swa { e.buf(&self.kv_swa.borrow(), 0, 3); } else { e.buf(&self.kv_full.borrow(), 0, 3); } }
    /// positions the K/V cache can hold right now
    pub fn kv_capacity(&self) -> usize { if self.swa_cap.get() >= EXT { self.full_cap.get() } else { self.swa_cap.get().min(self.full_cap.get()) } }
    /// first position a generation loop must call `gen_reserve` for (with an idle GPU) before it may run that step
    pub fn gen_capacity(&self) -> usize {
        match &self.tier { Some(t) if t.on.get() => t.next.get(), Some(t) => self.kv_capacity().min(t.min_n), None => self.kv_capacity() }
    }
    /// bytes of K/V cache held in memory (with the disk tier: the hot rings and the read staging)
    pub fn kv_bytes(&self) -> usize {
        self.kv_swa.borrow().length() + self.kv_full.borrow().length() + self.tier.as_ref().map_or(0, |t| if t.on.get() { t.stg.borrow().length() } else { 0 })
    }
    /// Make room for `n` positions in the K/V cache (no-op if they fit). Nothing may be in flight on the GPU.
    /// Sliding-window layers keep one window (their ring is linear until the context reaches it, so it can grow like the
    /// full-attention rows); `headroom` adds slack for the tokens about to be generated so growth stays rare.
    pub fn reserve(&self, n: usize, headroom: bool) {
        assert!(n <= self.max_ctx, "context full ({} tokens)", self.max_ctx);
        let grow = |buf: &std::cell::RefCell<Buf>, capc: &std::cell::Cell<usize>, need: usize, limit: usize, nslots: usize| {
            let old = capc.get();
            if need <= old { return; }
            // slack for the tokens about to be generated: INK_HEADROOM=a,b -> need/a (at least b positions)
            let (hd, hm) = std::env::var("INK_HEADROOM").ok().and_then(|v| v.split_once(',').map(|(a, b)| (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap()))).unwrap_or((16, 0));
            let want = if headroom { need + (need / hd).max(hm) } else { need };
            let cap = (want.div_ceil(64) * 64).min(limit);
            let eb = self.kvb;
            let nb = self.gpu.buffer(nslots * 2 * NKV * cap * HD * eb);
            // every (slot, K|V, group) row block moves to its place in the larger layout
            unsafe {
                let (src, dst) = (buf.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8);
                for blk in 0..nslots * 2 * NKV { std::ptr::copy_nonoverlapping(src.add(blk * old * HD * eb), dst.add(blk * cap * HD * eb), old * HD * eb); }
            }
            *buf.borrow_mut() = nb;
            capc.set(cap);
        };
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let n_full = N_SLOT - n_swa;
        assert!(n_full * 2 * NKV * n * HD < u32::MAX as usize, "single-stream dense KV cache ({n} tok) exceeds 32-bit offsets; use 64-bit Kv256kPool for 256K+");
        grow(&self.kv_swa, &self.swa_cap, n.min(EXT), EXT, n_swa);
        grow(&self.kv_full, &self.full_cap, n, self.max_ctx, n_full);
    }
    /// Allocate (or enlarge) the batch arena for a prefill of `t` tokens. Nothing may be in flight on the GPU.
    pub fn ensure_batch(&self, t: usize) {
        let t = t.div_ceil(64) * 64;
        if t <= self.ba.get().cap { return; }
        let nb = BArena::new(self.ar.total, t, self.hgemm, self.kvb);
        self.realloc_act(nb.end as usize * 4);
        self.ba.set(nb);
    }
    /// Allocate everything a prefill of `t` tokens ending at context length `n` needs and let the GPU map it now.
    /// The first use of a new buffer costs ~20 ms per GiB; a caller that knows its prompt before it starts the clock
    /// (one-shot runs: while the model loads) pays that here instead of inside the prefill.
    pub fn prepare(&self, n: usize, t: usize) {
        self.reserve(n + 1, true);
        self.ensure_batch(t.min(self.chunk));
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        // one trivial dispatch per buffer (a window-history copy of key 0 into the scratch guard area) makes the driver wire them
        let b = self.ba.get();
        let a = KvCopyArgs { n: 1, pos0: 0, ring_k: 0, ring_v: 0, cap: 64, sk_off: b.sk, sv_off: b.sv, scap: (EXT + b.cap + 2 * KGUARD) as u32,
                             kpos0: 0, to_ring: 0, pad: [0; 2] };
        e.pso(&self.gpu.pso("k_kvcopy")); e.bytes(&a, 5);
        self.bind_kv(&e, true); e.dispatch((1, 1, 1), 32);
        e.barrier();
        self.bind_kv(&e, false); e.dispatch((1, 1, 1), 32);
        e.end(); cb.commit(); cb.waitUntilCompleted();
    }
    /// Release the engine's own K/V buffers back to minimum size (e.g. after copying prefix KV into BatchEngine). GPU idle.
    pub fn shrink_kv(&self) {
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let cap0 = KV_CAP0.min(self.max_ctx);
        *self.kv_swa.borrow_mut() = self.gpu.buffer(n_swa * 2 * NKV * cap0 * HD * self.kvb);
        *self.kv_full.borrow_mut() = self.gpu.buffer((N_SLOT - n_swa) * 2 * NKV * cap0 * HD * self.kvb);
        self.swa_cap.set(cap0);
        self.full_cap.set(cap0);
    }
    /// Give the batch arena back (the decode arena and the last logits stay). Nothing may be in flight on the GPU.
    pub fn release_batch(&self) {
        if self.ba.get().cap == 0 { return; }
        self.realloc_act(self.ar.total as usize * 4);
        self.ba.set(BArena::default());
    }
    fn realloc_act(&self, bytes: usize) {
        let nb = self.gpu.buffer(bytes);
        unsafe { std::ptr::copy_nonoverlapping(self.act.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8, self.ar.total as usize * 4); }
        *self.act.borrow_mut() = nb;
    }
    /// bytes of GPU working memory besides the weights: (K/V cache, activations incl. the batch arena if allocated)
    pub fn mem(&self) -> (usize, usize) { (self.kv_bytes(), self.act.borrow().length()) }

    // ======================================================================== disk tier of the K/V cache (--kv-disk)
    pub fn tier_on(&self) -> bool { self.tier.as_ref().is_some_and(|t| t.on.get()) }
    fn kind_bufs(&self, kind: usize) -> (&RefCell<Buf>, &Cell<usize>, usize) {
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        if kind == 0 { (&self.kv_swa, &self.swa_cap, n_swa) } else { (&self.kv_full, &self.full_cap, N_SLOT - n_swa) }
    }
    /// what the cache would hold in memory for `n` positions without the tier, bytes
    pub fn kv_exact_bytes(&self, n: usize) -> usize {
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        (n_swa * n.min(EXT) + (N_SLOT - n_swa) * n) * REC
    }
    /// bytes of the cache that are on disk only (read back for every token)
    pub fn kv_disk_bytes(&self, n: usize) -> usize {
        let Some(t) = &self.tier else { return 0 };
        if !t.on.get() { return 0; }
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let cold = |kind: usize, w0: usize| t.lo[kind].get().saturating_sub(w0);
        (n_swa * cold(0, n.saturating_sub(EXT)) + (N_SLOT - n_swa) * cold(1, 0)) * REC
    }
    /// (bytes read from the K/V file, time spent reading) since the engine was loaded
    pub fn tier_io(&self) -> (u64, std::time::Duration) { self.tier.as_ref().map_or((0, Default::default()), |t| (t.read_bytes.get(), t.read_time.get())) }
    /// hot ring sizes (positions) and staging bytes for a context of `n` positions: together at most half of what the
    /// cache would take in memory
    fn tier_targets(&self, n: usize) -> (usize, usize, usize) {
        // dev: INK_TIER_HOT=positions forces small hot rings so short tests exercise the file
        if let Some(h) = std::env::var("INK_TIER_HOT").ok().and_then(|v| v.parse::<usize>().ok()) { return (h, h, 2 << 20); }
        let c = self.kv_exact_bytes(n);
        // staging: two halves, each at least one split of the longest attention (see `step`)
        let s = (((c / 16) >> 20).clamp(2, 32) << 20).max(2 * Self::split_kps(n) * REC);
        let hot = (c / 2).saturating_sub(s);
        ((n.min(EXT) * hot / c / 64 * 64).max(64), (n * hot / c / 64 * 64).max(64), s)
    }
    fn tier_foff(&self, kind: usize, i: usize, p: usize) -> u64 {
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        ((if kind == 0 { i * EXT + p % EXT } else { n_swa * EXT + i * self.max_ctx + p }) * REC) as u64
    }
    fn split_target() -> usize { std::env::var("INK_SPLITS").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize) }
    /// keys per split of a decode attention over `nk` keys (the same division with and without the disk tier, so both sum
    /// the same keys in the same order)
    fn split_kps(nk: usize) -> usize { KPS_CHUNK * nk.div_ceil(KPS_CHUNK * Self::split_target()).max(nk.div_ceil(KPS_CHUNK * MAX_SPLIT)) }
    /// file pieces (offset, positions) that hold positions [a, b) of a slot, in position order (a sliding-window slot's
    /// file is a ring of one window)
    fn tier_pieces(&self, kind: usize, i: usize, a: usize, b: usize) -> Vec<(u64, usize)> {
        let mut v = Vec::new();
        let mut p = a;
        while p < b { let e = if kind == 0 { b.min((p / EXT + 1) * EXT) } else { b }; v.push((self.tier_foff(kind, i, p), e - p)); p = e; }
        v
    }
    /// copy one position (16 rows of 128 fp16) between two cache buffers / between a cache buffer and a file record
    unsafe fn rows_copy(src: *const u8, i: usize, cap_s: usize, idx_s: usize, dst: *mut u8, cap_d: usize, idx_d: usize) {
        for r in 0..2 * NKV { std::ptr::copy_nonoverlapping(src.add(((i * 2 * NKV + r) * cap_s + idx_s) * HD * 2), dst.add(((i * 2 * NKV + r) * cap_d + idx_d) * HD * 2), HD * 2); }
    }
    unsafe fn rows_to_rec(src: *const u8, i: usize, cap: usize, idx: usize, rec: *mut u8) {
        for r in 0..2 * NKV { std::ptr::copy_nonoverlapping(src.add(((i * 2 * NKV + r) * cap + idx) * HD * 2), rec.add(r * HD * 2), HD * 2); }
    }
    unsafe fn rec_to_rows(rec: *const u8, dst: *mut u8, i: usize, cap: usize, idx: usize) {
        for r in 0..2 * NKV { std::ptr::copy_nonoverlapping(rec.add(r * HD * 2), dst.add(((i * 2 * NKV + r) * cap + idx) * HD * 2), HD * 2); }
    }
    /// write positions [a, b) of every slot of a kind to the file; `idx(p)` is where position p sits in the kind's buffer now
    fn tier_write(&self, kind: usize, a: usize, b: usize, idx: impl Fn(usize) -> usize) {
        if a >= b { return; }
        let t = self.tier.as_ref().unwrap();
        let (buf, capc, nsl) = self.kind_bufs(kind);
        let (src, cap) = (buf.borrow().contents().as_ptr() as *const u8, capc.get());
        let mut recs = vec![0u8; (b - a).min(2048) * REC];
        for i in 0..nsl {
            let mut p = a;
            while p < b {
                let e = b.min(p + 2048);
                for q in p..e { unsafe { Self::rows_to_rec(src, i, cap, idx(q), recs.as_mut_ptr().add((q - p) * REC)); } }
                let mut o = 0;
                for (off, n) in self.tier_pieces(kind, i, p, e) { t.file.write_all_at(&recs[o..o + n * REC], off).expect("write the K/V file"); o += n * REC; }
                p = e;
            }
        }
    }
    /// read file pieces (offset, bytes, destination) into memory, several at a time (uncached reads; large pieces are split)
    fn tier_read(&self, jobs: &[(u64, usize, *mut u8)]) {
        let t = self.tier.as_ref().unwrap();
        let t0 = std::time::Instant::now();
        let piece: usize = std::env::var("INK_TIER_PIECE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4) << 20;
        let nthreads: usize = std::env::var("INK_TIER_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let mut parts: Vec<(u64, usize, usize)> = Vec::new();        // (file offset, bytes, destination address)
        for &(off, bytes, dst) in jobs {
            let mut o = 0;
            while o < bytes { let n = (bytes - o).min(piece); parts.push((off + o as u64, n, dst as usize + o)); o += n; }
        }
        let total: usize = parts.iter().map(|p| p.1).sum();
        let file = &t.file;
        let read = |&(off, n, dst): &(u64, usize, usize)| {
            let sl = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, n) };
            file.read_exact_at(sl, off).expect("read the K/V file");
        };
        if parts.len() <= 1 { parts.iter().for_each(read); }
        else {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let (parts, next, read) = (&parts, &next, &read);
            std::thread::scope(|sc| {
                for _ in 0..parts.len().min(nthreads) {
                    sc.spawn(move || loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if k >= parts.len() { break; }
                        read(&parts[k]);
                    });
                }
            });
        }
        t.read_bytes.set(t.read_bytes.get() + total as u64);
        t.read_time.set(t.read_time.get() + t0.elapsed());
    }
    fn tier_wait(&self) {
        let t = self.tier.as_ref().unwrap();
        for p in t.pending.borrow_mut().iter_mut() { if let Some(cb) = p.take() { cb.waitUntilCompleted(); } }
    }
    /// Start keeping only the newest positions in memory: `n` positions are cached, in the normal layout. GPU idle.
    fn tier_enter(&self, n: usize) {
        let t = self.tier.as_ref().unwrap();
        if t.on.get() || n < t.min_n { return; }
        let (hs, hf, s) = self.tier_targets(n);
        for (kind, h) in [(0usize, hs), (1usize, hf)] {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            let old_cap = capc.get();
            let h = h.min(n);
            let (first, lo) = (if kind == 0 { n.saturating_sub(EXT) } else { 0 }, n - h.min(n));
            let idx_old = |p: usize| if kind == 0 { p % old_cap } else { p };
            // the file runs one split ahead of the hot ring's start, so a split boundary always lies where both have the keys
            let cold = (lo + Self::split_kps(n + 1 - first) + 64).min(n);
            self.tier_write(kind, first.max(t.filed[kind].get()), cold, idx_old);
            t.filed[kind].set(cold.max(t.filed[kind].get()));
            let nb = self.gpu.buffer(nsl * 2 * NKV * h * HD * 2);
            unsafe {
                let (src, dst) = (buf.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8);
                for i in 0..nsl { for p in lo.max(first)..n { Self::rows_copy(src, i, old_cap, idx_old(p), dst, h, p % h); } }
            }
            *buf.borrow_mut() = nb;
            capc.set(h);
            t.lo[kind].set(lo); t.cold[kind].set(cold);
        }
        *t.stg.borrow_mut() = self.gpu.buffer(s);
        t.half.set(0); t.loaded.set(usize::MAX);
        t.on.set(true);
        t.next.set(n + 64);
    }
    /// Bring the whole cache back into memory in the normal layout (a prefill attends through it directly). GPU idle.
    pub fn tier_leave(&self, n: usize) {
        let Some(t) = &self.tier else { return };
        if !t.on.get() { return; }
        self.tier_wait();
        for kind in 0..2 {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            let (h, lo) = (capc.get(), t.lo[kind].get());
            let first = if kind == 0 { n.saturating_sub(EXT) } else { 0 };
            let cap = if kind == 0 { (n.min(EXT).div_ceil(64) * 64).clamp(KV_CAP0, EXT) } else { (n.div_ceil(64) * 64).clamp(KV_CAP0, self.max_ctx) };
            let idx_new = |p: usize| if kind == 0 { p % cap } else { p };
            let nb = self.gpu.buffer(nsl * 2 * NKV * cap * HD * 2);
            let (src, dst) = (buf.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8);
            let mut recs = vec![0u8; 2048 * REC];
            let rp = recs.as_mut_ptr();
            let cold_end = lo.max(first).min(n);
            for i in 0..nsl {
                let mut p = first;
                while p < cold_end {
                    let e = cold_end.min(p + 2048);
                    let mut o = 0;
                    let mut jobs: Vec<(u64, usize, *mut u8)> = Vec::new();
                    for (off, k) in self.tier_pieces(kind, i, p, e) { jobs.push((off, k * REC, unsafe { rp.add(o) })); o += k * REC; }
                    self.tier_read(&jobs);
                    for q in p..e { unsafe { Self::rec_to_rows(rp.add((q - p) * REC), dst, i, cap, idx_new(q)); } }
                    p = e;
                }
                for q in cold_end..n { unsafe { Self::rows_copy(src, i, h, q % h, dst, cap, idx_new(q)); } }
            }
            drop(recs);
            *buf.borrow_mut() = nb;
            capc.set(cap);
        }
        *t.stg.borrow_mut() = self.gpu.buffer(16384);
        t.on.set(false);
    }
    /// forget the cache (a new session)
    fn tier_reset(&self) {
        let Some(t) = &self.tier else { return };
        t.filed[0].set(0); t.filed[1].set(0);
        if !t.on.get() { return; }
        self.tier_wait();
        for kind in 0..2 {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            *buf.borrow_mut() = self.gpu.buffer(nsl * 2 * NKV * KV_CAP0 * HD * 2);
            capc.set(KV_CAP0);
        }
        *t.stg.borrow_mut() = self.gpu.buffer(16384);
        t.on.set(false);
    }
    /// Make room for the step at `pos` (positions 0..pos are cached). Nothing may be in flight on the GPU.
    pub fn gen_reserve(&self, pos: usize) {
        let Some(t) = &self.tier else { self.reserve(pos + 1, true); return };
        if !t.on.get() { self.tier_enter(pos); }
        if !t.on.get() { self.reserve(pos + 1, true); return; }
        // the hot rings follow the context so memory stays at half of the cache
        self.tier_wait();
        let (hs, hf, s) = self.tier_targets(pos + 1);
        for (kind, h) in [(0usize, hs), (1usize, hf)] {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            let cap = capc.get();
            if h < cap + 64 { continue; }
            let nb = self.gpu.buffer(nsl * 2 * NKV * h * HD * 2);
            unsafe {
                let (src, dst) = (buf.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8);
                for i in 0..nsl { for p in t.lo[kind].get()..pos { Self::rows_copy(src, i, cap, p % cap, dst, h, p % h); } }
            }
            *buf.borrow_mut() = nb;
            capc.set(h);
        }
        if s > t.stg.borrow().length() { *t.stg.borrow_mut() = self.gpu.buffer(s); t.half.set(0); }
        t.next.set(pos + 64);
    }
    /// One decode step, committed: returns the command buffer whose completion means the step is done.
    pub fn step(&self, pos: usize, logits: bool, argmax: bool) -> CmdBuf {
        let cb = self.gpu.cmd();
        if !self.tier_on() { self.encode_step(&cb, pos, logits, argmax); cb.commit(); return cb; }
        let t = self.tier.as_ref().unwrap();
        // Rows this step overwrites go to the file first - in fact one split earlier than that (and in batches of 16), so the
        // keys around the hot ring's start are in both places. Rows older than 32 steps are final (2 steps are in flight).
        for kind in 0..2 {
            let (_, capc, _) = self.kind_bufs(kind);
            let cap = capc.get();
            let need = (pos + 1).saturating_sub(cap);
            let lo = t.lo[kind].get().max(need);
            let done = pos.saturating_sub(32);
            let want = (lo + Self::split_kps(if kind == 0 { (pos + 1).min(EXT) } else { pos + 1 })).min(done).max(need);
            if t.cold[kind].get() < want {
                let upto = (want + 15).min(done).max(want);
                self.tier_write(kind, t.cold[kind].get().max(t.filed[kind].get()), upto, |p| p % cap);
                t.cold[kind].set(upto);
                t.filed[kind].set(upto.max(t.filed[kind].get()));
            }
            t.lo[kind].set(lo);
        }
        // Plan this step's file reads: per layer execution the splits older than its hot ring, packed into staging halves.
        // The layer's keys are divided into splits exactly as without the tier (same kps from the window start); the file
        // supplies whole splits up to a boundary b that the hot ring also reaches, so every split sums the same keys in the
        // same order as the in-memory path and the results are bit-identical.
        let half_recs = t.stg.borrow().length() / 2 / REC;
        let (mut plan, mut execs) = (Vec::new(), Vec::new());
        let (mut round, mut room) = (0usize, half_recs);
        let mut order: Vec<usize> = (0..LOOP_START).collect();
        for pass in 0..N_PASS { for ip in LOOP_START..LOOP_END { order.push(slot_of(pass, ip)); } }
        order.extend(LOOP_END..N_PHYS);
        for (exec, &slot) in order.iter().enumerate() {
            let (swa, i) = self.slot_kind[slot];
            let kind = if swa { 0 } else { 1 };
            let w0 = if swa { (pos + 1).saturating_sub(EXT) } else { 0 };
            let lo = t.lo[kind].get().max(w0);
            let nk = pos + 1 - w0;
            let kps = Self::split_kps(nk);
            let b = w0 + (lo - w0).div_ceil(kps) * kps;
            if b <= pos && b <= t.cold[kind].get().max(w0) && kps <= half_recs {
                let (mut c, mut sp) = (w0, 0usize);
                while c < b {
                    if room < kps { round += 1; room = half_recs; }
                    let ns = (room / kps).min((b - c) / kps);
                    plan.push(Chunk { exec, kind, i, c0: c, c1: c + ns * kps, round, off: (half_recs - room) * REC, sp0: sp, ns, kps });
                    c += ns * kps; sp += ns; room -= ns * kps;
                }
                let nsplit = nk.div_ceil(kps);
                execs.push(ExecPlan { b, kps, nsplit, sp0: sp, ns: nsplit - sp });
            } else {
                // (tiny hot rings in tests) no common boundary: divide the file part and the hot part separately - the same
                // keys, summed in a different grouping
                if lo > w0 && !t.unaligned.replace(true) { eprintln!("[inkling] --kv-disk: hot ring shorter than a split, sums are grouped differently from the in-memory path"); }
                let spl = |nk: usize| { let kps = KPS_CHUNK * nk.div_ceil(KPS_CHUNK * Self::split_target()); (kps, nk.div_ceil(kps)) };
                let (mut c, mut sp) = (w0, 0usize);
                while c < lo {
                    if room < (lo - c).min(64) { round += 1; room = half_recs; }
                    let n = room.min(lo - c);
                    let (kps, ns) = spl(n);
                    plan.push(Chunk { exec, kind, i, c0: c, c1: c + n, round, off: (half_recs - room) * REC, sp0: sp, ns, kps });
                    c += n; sp += ns; room -= n;
                }
                let (kps, ns) = spl(pos + 1 - lo);
                assert!(sp + ns <= MAX_SPLIT, "too many K/V file chunks for one layer");
                execs.push(ExecPlan { b: lo, kps, nsplit: sp + ns, sp0: sp, ns });
            }
        }
        *t.execs.borrow_mut() = execs;
        *t.plan.borrow_mut() = plan;
        t.loaded.set(usize::MAX);
        let mut cx = Cx { e: Enc::new(&cb), cb: Some(cb) };
        self.encode_step_cx(&mut cx, pos, logits, argmax, None);
        let Cx { e, cb } = cx;
        e.end();
        let cb = cb.unwrap();
        cb.commit();
        // the next step starts in the other staging half
        let h = t.half.get();
        t.pending.borrow_mut()[h] = Some(cb.clone());
        t.half.set(h ^ 1);
        cb
    }
    /// make the staging round of chunk `k` of the plan available: switch halves if it is a new one and read it from the file
    fn tier_load(&self, cx: &mut Cx, k: usize) {
        let t = self.tier.as_ref().unwrap();
        let plan = t.plan.borrow();
        let round = plan[k].round;
        if t.loaded.get() == round { return; }
        if round > 0 {
            // hand the commands written so far to the GPU; they keep reading the half we are leaving
            let ncb = self.gpu.cmd();
            let oe = std::mem::replace(&mut cx.e, Enc::new(&ncb));
            oe.end();
            let ocb = cx.cb.replace(ncb).unwrap();
            ocb.commit();
            let h = t.half.get();
            t.pending.borrow_mut()[h] = Some(ocb);
            t.half.set(h ^ 1);
            self.bind(&cx.e);
        }
        // whatever last used this half must be finished before it is overwritten
        let h = t.half.get();
        let prev = t.pending.borrow_mut()[h].take();
        if let Some(cb) = prev { cb.waitUntilCompleted(); }
        let stg = t.stg.borrow();
        let base = unsafe { (stg.contents().as_ptr() as *mut u8).add(h * (stg.length() / 2)) };
        let mut jobs = Vec::new();
        for c in plan.iter().filter(|c| c.round == round) {
            let mut o = c.off;
            for (off, n) in self.tier_pieces(c.kind, c.i, c.c0, c.c1) { jobs.push((off, n * REC, unsafe { base.add(o) })); o += n * REC; }
        }
        self.tier_read(&jobs);
        t.loaded.set(round);
    }

    // ======================================================================== dev: key eviction experiments
    pub fn qcap_alloc(&self, n: usize) {
        let nf = self.slot_kind.iter().filter(|k| !k.0).count();
        *self.qcap.borrow_mut() = Some((self.gpu.buffer(nf * n * (NH * HD / 2 + NH) * 4), n));
    }
    /// conv state and sliding-window rings, to rerun the same decode steps
    pub fn snapshot(&self) -> (Vec<u8>, Vec<u8>) {
        let g = |b: &Buf| unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const u8, b.length()).to_vec() };
        (g(&self.cs), g(&self.kv_swa.borrow()))
    }
    pub fn restore(&self, s: &(Vec<u8>, Vec<u8>)) {
        unsafe {
            std::ptr::copy_nonoverlapping(s.0.as_ptr(), self.cs.contents().as_ptr() as *mut u8, s.0.len());
            std::ptr::copy_nonoverlapping(s.1.as_ptr(), self.kv_swa.borrow().contents().as_ptr() as *mut u8, s.1.len());
        }
    }
    /// Score every far key (older than one window at context `n`) of the full-attention slots by the attention it received
    /// from a sample of the prompt's own queries, keep the best `keep` share per (slot, group) and optionally one summary
    /// key (mean of the evicted keys and values, score bias ln(count)). Returns (far keys, kept per group).
    pub fn prune_build(&self, n: usize, keep: f64, use_sum: bool, nq: usize, mode: &str) -> (usize, usize) {
        assert!(!self.kv8 && !self.tier_on() && n > EXT);
        let qc = self.qcap.borrow();
        let (qbuf, ncap) = qc.as_ref().expect("qcap_alloc + prefill first");
        let r0 = n - EXT;
        let f = ((r0 as f64 * keep).round() as usize).min(r0);
        let rows = f + 1;
        let nf = self.slot_kind.iter().filter(|k| !k.0).count();
        let bag = self.gpu.buffer(nf * 2 * NKV * rows * HD * 2);
        let lut: Vec<f32> = (0..65536u32).map(|h| { let sg = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 }; let e = ((h >> 10) & 31) as i32; let m = (h & 1023) as f32;
            if e == 0 { sg * m * 2f32.powi(-24) } else if e == 31 { 0.0 } else { sg * (1.0 + m / 1024.0) * 2f32.powi(e - 15) } }).collect();
        let f2h = |v: f32| -> u16 { let bits = v.to_bits(); let sign = ((bits >> 16) & 0x8000) as u16; let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            if v == 0.0 || exp <= 0 { sign } else { let mant = (bits >> 13) & 0x3ff; let rem = bits & 0x1fff;
                let mut h = ((exp as u32) << 10 | mant) + if rem > 0x1000 || (rem == 0x1000 && mant & 1 == 1) { 1 } else { 0 }; if h >= 0x7c00 { h = 0x7bff; } sign | h as u16 } };
        let cap = self.full_cap.get();
        let (kvp, qp, bp) = (self.kv_full.borrow().contents().as_ptr() as usize, qbuf.contents().as_ptr() as usize, bag.contents().as_ptr() as usize);
        let per = ncap * (NH * HD / 2 + NH) * 4;
        // sampled query positions: spread over the context, denser at the end
        let mut qpos: Vec<usize> = (0..nq).map(|i| (n - 1) - i * (n - 1) / nq.max(1)).collect();
        qpos.dedup();
        let tasks: Vec<(usize, usize)> = (0..nf).flat_map(|fi| (0..NKV).map(move |g| (fi, g))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let (lut, qpos, tasks, f2h) = (&lut, &qpos, &tasks, &f2h);
        std::thread::scope(|sc| {
            for _ in 0..8 { sc.spawn(|| loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= tasks.len() { break; }
                let (fi, g) = tasks[k];
                let row = |kv: usize, j: usize| unsafe { std::slice::from_raw_parts((kvp as *const u16).add(((fi * 2 + kv) * NKV + g) * cap * HD + j * HD), HD) };
                let keys: Vec<f32> = (0..n).flat_map(|j| row(0, j).iter().map(|&h| lut[h as usize])).collect();
                let mut imp = vec![0f32; n];
                let mut sc_ = vec![0f32; n];
                for &t in qpos.iter() { for hh in 0..3 {
                    let h = g * 3 + hh;
                    let q: Vec<f32> = unsafe { std::slice::from_raw_parts((qp + fi * per) as *const u16, ncap * NH * HD) }[(t * NH + h) * HD..(t * NH + h + 1) * HD].iter().map(|&x| lut[x as usize]).collect();
                    let sink = unsafe { *((qp + fi * per + ncap * NH * HD * 2) as *const f32).add(t * NH + h) };
                    let mut m = sink;
                    for j in 0..=t {
                        let kr = &keys[j * HD..(j + 1) * HD];
                        let mut a = [0f32; 8];
                        for c in (0..HD).step_by(8) { for u in 0..8 { a[u] += q[c + u] * kr[c + u]; } }
                        let s = a.iter().sum::<f32>();
                        sc_[j] = s; if s > m { m = s; }
                    }
                    let mut z = (sink - m).exp();
                    for j in 0..=t { sc_[j] = (sc_[j] - m).exp(); z += sc_[j]; }
                    match mode {
                        "max" => for j in 0..=t { let p = sc_[j] / z; if p > imp[j] { imp[j] = p; } },
                        // only what a key received while it was inside one window of the query / only from further away
                        "near" => for j in t.saturating_sub(EXT - 1)..=t { imp[j] += sc_[j] / z; },
                        "far" => for j in 0..=t.saturating_sub(EXT) { imp[j] += sc_[j] / z; },
                        _ => for j in 0..=t { imp[j] += sc_[j] / z; },
                    }
                } }
                if mode == "rand" { for (j, x) in imp.iter_mut().enumerate() { *x = ((j as u64 * 0x9E3779B97F4A7C15 + (k as u64) * 0xD1B54A32D192ED03) >> 40) as f32; } }
                let mut order: Vec<usize> = (0..r0).collect();
                order.sort_by(|&a, &b| imp[b].partial_cmp(&imp[a]).unwrap());
                let mut kept: Vec<usize> = order[..f].to_vec();
                kept.sort();
                let out = |kv: usize, r: usize| unsafe { std::slice::from_raw_parts_mut((bp as *mut u16).add(((fi * 2 + kv) * NKV + g) * rows * HD + r * HD), HD) };
                for kv in 0..2 {
                    for (r, &j) in kept.iter().enumerate() { out(kv, r).copy_from_slice(row(kv, j)); }
                    let mut mean = vec![0f64; HD];
                    for &j in &order[f..] { for (mm, &h) in mean.iter_mut().zip(row(kv, j)) { *mm += lut[h as usize] as f64; } }
                    let cnt = (r0 - f).max(1) as f64;
                    for (o, mm) in out(kv, f).iter_mut().zip(&mean) { *o = f2h((*mm / cnt) as f32); }
                }
            }); }
        });
        drop(qc);
        *self.prune.borrow_mut() = Some(Prune { bag, rows, r0, lastbias: ((r0 - f).max(1) as f32).ln(), use_sum: use_sum && r0 > f });
        (r0, f)
    }
    /// dev: how peaked is full attention? After a prefill of `n` tokens (tail mode off) the arena still holds the last layer's
    /// prepared queries. For the last `nq` query tokens and every head: how many of its keys score within `margin` logits of
    /// the best one (keys further down contribute less than e^-margin of it). Relative bias is ignored (it only exists within
    /// 1024 tokens). Returns per margin the mean fraction of keys that are within it, and the worst head's fraction.
    pub fn kv_screen(&self, n: usize, nq: usize, margins: &[f32]) -> Vec<(f32, f64, f64)> {
        assert!(!self.kv8, "this dev tool reads the fp16 cache");
        let b = self.ba.get();
        let slot = N_PHYS - 1;
        assert!(!self.slot_kind[slot].0, "last layer is expected to be a full-attention layer");
        let (kb, _, cap) = self.kv_slot(slot);
        let h2f = |h: u16| -> f32 { let sg = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 }; let e = ((h >> 10) & 31) as i32; let m = (h & 1023) as f32;
            if e == 0 { sg * m * 2f32.powi(-24) } else { sg * (1.0 + m / 1024.0) * 2f32.powi(e - 15) } };
        let kv = self.kv_full.borrow();
        let kp = kv.contents().as_ptr() as *const u16;
        let act = self.act.borrow();
        let qp = unsafe { (act.contents().as_ptr() as *const u16).add(b.qp as usize * 2) };
        let sink = unsafe { (act.contents().as_ptr() as *const f32).add(b.sink as usize) };
        let mut within = vec![(0.0f64, 0.0f64); margins.len()];
        let mut cnt = 0usize;
        for g in 0..NKV {
            // keys of this group as f32
            let keys: Vec<f32> = (0..n * HD).map(|i| h2f(unsafe { *kp.add(kb as usize + g * cap as usize * HD + i) })).collect();
            for t in n - nq..n { for hh in 0..3 {
                let h = g * 3 + hh;
                let q: Vec<f32> = (0..HD).map(|d| h2f(unsafe { *qp.add((t * NH + h) * HD + d) })).collect();
                let sc: Vec<f32> = (0..=t).map(|j| { let k = &keys[j * HD..(j + 1) * HD]; q.iter().zip(k).map(|(a, c)| a * c).sum::<f32>() }).collect();
                let m = sc.iter().cloned().fold(unsafe { *sink.add(t * NH + h) }, f32::max);
                for (i, &mg) in margins.iter().enumerate() {
                    let f = sc.iter().filter(|&&x| x > m - mg).count() as f64 / sc.len() as f64;
                    within[i].0 += f; within[i].1 = within[i].1.max(f);
                }
                cnt += 1;
            } }
        }
        margins.iter().zip(within).map(|(&m, (s, w))| (m, s / cnt as f64, w)).collect()
    }
    /// dev: what would storing the cache at `bits` per value cost in accuracy? Rounds the keys and values of positions
    /// [from, to) in place to a per-vector linear grid (the storage stays fp16; nothing gets smaller). kbits / vbits = 0: untouched.
    pub fn kv_quant_sim(&self, from: usize, to: usize, kbits: u32, vbits: u32) {
        assert!(!self.kv8, "this dev tool reads the fp16 cache");
        let h2f = |h: u16| -> f32 { let sg = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 }; let e = ((h >> 10) & 31) as i32; let m = (h & 1023) as f32;
            if e == 0 { sg * m * 2f32.powi(-24) } else { sg * (1.0 + m / 1024.0) * 2f32.powi(e - 15) } };
        let f2h = |v: f32| -> u16 { let bits = v.to_bits(); let sign = ((bits >> 16) & 0x8000) as u16; let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            if v == 0.0 || exp <= 0 { sign } else {
                let mant = (bits >> 13) & 0x3ff; let rem = bits & 0x1fff;
                let mut h = ((exp as u32) << 10 | mant) + if rem > 0x1000 || (rem == 0x1000 && mant & 1 == 1) { 1 } else { 0 };
                if h >= 0x7c00 { h = 0x7bff; }
                sign | h as u16 } };
        for slot in 0..N_SLOT {
            let (is_swa, _) = self.slot_kind[slot];
            let (kb, vb, cap) = self.kv_slot(slot);
            let buf = if is_swa { self.kv_swa.borrow() } else { self.kv_full.borrow() };
            let base = buf.contents().as_ptr() as *mut u16;
            for (b, bits) in [(kb, kbits), (vb, vbits)] {
                if bits == 0 { continue; }
                let lv = ((1u32 << (bits - 1)) - 1) as f32;
                for g in 0..NKV { for pos in from.max(if is_swa { to.saturating_sub(EXT) } else { 0 })..to {
                    let idx = if is_swa { pos % cap as usize } else { pos };
                    let row = unsafe { std::slice::from_raw_parts_mut(base.add(b as usize + (g * cap as usize + idx) * HD), HD) };
                    let v: Vec<f32> = row.iter().map(|&h| h2f(h)).collect();
                    if bits >= 100 {
                        // floating formats: 100 + m = round every value to m mantissa bits; 200 + m = the same with a 3-bit exponent
                        // (binades [0.25, 32), fixed step 2^-(m+2) below)
                        let (m, lim) = ((bits % 100) as i32, bits >= 200);
                        for (r, &x) in row.iter_mut().zip(&v) {
                            if x == 0.0 { continue; }
                            let mut e = x.abs().log2().floor() as i32;
                            if lim { e = e.clamp(-2, 4); }
                            let q = 2f32.powi(e - m);
                            let mut y = (x / q).round() * q;
                            if lim { y = y.clamp(-(2f32.powi(5) - q), 2f32.powi(5) - q); }
                            *r = f2h(y);
                        }
                        continue;
                    }
                    let mx = v.iter().fold(0f32, |a, x| a.max(x.abs()));
                    if mx == 0.0 { continue; }
                    for (r, x) in row.iter_mut().zip(&v) { *r = f2h((x / mx * lv).round() * mx / lv); }
                } }
            }
        }
    }
    /// dev: raw bytes of the K/V cache holding real keys after `n` positions: (sliding-window rings, full-attention rows)
    pub fn kv_dump(&self, n: usize) -> (Vec<u8>, Vec<u8>) {
        assert!(!self.kv8, "this dev tool reads the fp16 cache");
        let (mut swa, mut full) = (Vec::new(), Vec::new());
        for slot in 0..N_SLOT {
            let (is_swa, _) = self.slot_kind[slot];
            let (kb, vb, cap) = self.kv_slot(slot);
            let buf = if is_swa { self.kv_swa.borrow() } else { self.kv_full.borrow() };
            let base = buf.contents().as_ptr() as *const u8;
            let rows = if is_swa { n.min(EXT) } else { n };
            for b in [kb, vb] { for g in 0..NKV {
                let sl = unsafe { std::slice::from_raw_parts(base.add((b as usize + g * cap as usize * HD) * 2), rows * HD * 2) };
                if is_swa { swa.extend_from_slice(sl); } else { full.extend_from_slice(sl); }
            } }
        }
        (swa, full)
    }

    pub fn reset(&self) {
        self.tier_reset();
        unsafe { std::ptr::write_bytes(self.cs.contents().as_ptr() as *mut u8, 0, self.cs.length()); }
    }

    /// Copy loop-pass KV cache (Full positions `0..n_toks` + full SWA ring) and conv state `cs`
    /// from `src_pass` into `dst_pass` for `ip in LOOP_START..LOOP_END`. GPU must be idle.
    pub fn copy_loop_pass_state(&self, src_pass: usize, dst_pass: usize, n_toks: usize) {
        assert!(src_pass < N_PASS && dst_pass < N_PASS && src_pass != dst_pass);
        assert!(!self.tier_on(), "copy_loop_pass_state requires in-memory KV");
        let kvb = self.kvb;
        let full_buf = self.kv_full.borrow();
        let swa_buf = self.kv_swa.borrow();
        let full_ptr = full_buf.contents().as_ptr() as *mut u8;
        let swa_ptr = swa_buf.contents().as_ptr() as *mut u8;
        let cs_ptr = self.cs.contents().as_ptr() as *mut u8;
        let cs_slot_bytes = NCH * 3 * 4;
        for ip in LOOP_START..LOOP_END {
            let s_src = slot_of(src_pass, ip);
            let s_dst = slot_of(dst_pass, ip);
            let (is_swa, _) = self.slot_kind[s_src];
            let (kb_s, _, cap_s) = self.kv_slot(s_src);
            let (kb_d, _, cap_d) = self.kv_slot(s_dst);
            assert_eq!(cap_s, cap_d);
            let cap = cap_s as usize;
            if is_swa {
                let bytes = 2 * NKV * cap * HD * kvb;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        swa_ptr.add(kb_s as usize * kvb),
                        swa_ptr.add(kb_d as usize * kvb),
                        bytes,
                    );
                }
            } else {
                let copy_pos = n_toks.min(cap);
                let row_bytes = copy_pos * HD * kvb;
                for kv in 0..2 {
                    for g in 0..NKV {
                        let off_s = (kb_s as usize + (kv * NKV + g) * cap * HD) * kvb;
                        let off_d = (kb_d as usize + (kv * NKV + g) * cap * HD) * kvb;
                        unsafe {
                            std::ptr::copy_nonoverlapping(full_ptr.add(off_s), full_ptr.add(off_d), row_bytes);
                        }
                    }
                }
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    cs_ptr.add(s_src * cs_slot_bytes),
                    cs_ptr.add(s_dst * cs_slot_bytes),
                    cs_slot_bytes,
                );
            }
        }
    }

    pub fn set_tokens(&self, start: usize, toks: &[u32]) {
        let p = self.toks.contents().as_ptr() as *mut i32;
        for (i, &t) in toks.iter().enumerate() { unsafe { *p.add(start + i) = t as i32; } }
    }
    /// Input embeddings instead of tokens for positions start.. (rows of E floats, e.g. an image from the vision
    /// encoder). They are used as is (no token_embd_norm). Rows accumulate until `clear_embeddings`; call both only
    /// while the GPU is idle (the buffer may be replaced when it grows).
    pub fn set_embeddings(&self, start: usize, rows: &[f32]) {
        assert!(rows.len() % E == 0);
        let (n, r0) = (rows.len() / E, self.ext_n.get());
        let need = (r0 + n) * E * 4;
        if self.ext.borrow().length() < need {
            let nb = self.gpu.buffer(need.next_power_of_two().max(need));
            unsafe { std::ptr::copy_nonoverlapping(self.ext.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8, r0 * E * 4); }
            *self.ext.borrow_mut() = nb;
        }
        unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr(), (self.ext.borrow().contents().as_ptr() as *mut f32).add(r0 * E), rows.len()); }
        let p = self.toks.contents().as_ptr() as *mut i32;
        for i in 0..n { unsafe { *p.add(start + i) = -((r0 + i + 1) as i32); } }
        self.ext_n.set(r0 + n);
    }
    /// forget all input embeddings (positions that still refer to them must not be run again); frees a large buffer
    pub fn clear_embeddings(&self) {
        self.ext_n.set(0);
        if self.ext.borrow().length() > (16 << 20) { *self.ext.borrow_mut() = self.gpu.buffer(E * 4); }
    }
    pub fn arena(&self, off: u32, n: usize) -> Vec<f32> {
        unsafe { std::slice::from_raw_parts((self.act.borrow().contents().as_ptr() as *const f32).add(off as usize), n).to_vec() }
    }
    /// expert ids chosen by each of the 48 layer executions of the last decode step
    pub fn routes(&self) -> Vec<[u8; TOPK]> {
        let v = self.arena(self.ar.sel_log, 48 * 16);
        (0..48).map(|l| { let mut r = [0u8; TOPK]; for k in 0..TOPK { r[k] = v[l * 16 + k] as u8; } r }).collect()
    }
    /// dev: MoE tiles of the last prefilled layer: per width class (128, 64, 32) the per-tile token counts
    pub fn moe_tiles(&self) -> [Vec<u32>; NTC] {
        let a = self.act.borrow().contents().as_ptr() as *const u32;
        let cls = |c: usize| unsafe {
            let n = *a.add(self.ba.get().ind as usize + c * 4) as usize;
            (0..n).map(|i| *a.add(self.ba.get().tl[c] as usize + i * 4 + 2)).collect::<Vec<u32>>()
        };
        [cls(0), cls(1)]
    }
    /// Detect how `mpp::tensor_ops::matmul2d` lays out register accumulators on this GPU/OS
    /// (see the comments above `k_attn_h` and `k_gemm_sg` in `prefill.metal`).
    fn detect_layout(&self) -> AccumLayout {
        let sg_lay = {
            let out_off = self.ba.get().yd;
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            e.pso(&self.gpu.pso("k_layout_sg")); e.bytes(&out_off, 5);
            e.dispatch((1, 1, 1), 32);
            e.end(); cb.commit(); cb.waitUntilCompleted();
            let o = unsafe { std::slice::from_raw_parts((self.act.borrow().contents().as_ptr() as *const i32).add(out_off as usize), 32 * 64) };
            classify_sg_layout(o)
        };
        if sg_lay == AccumLayout::Unsupported { return AccumLayout::Unsupported; }
        let att_lay = {
            let out_off = self.ba.get().yd;
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            e.pso(&self.gpu.pso("k_layout_att")); e.bytes(&out_off, 5);
            e.dispatch((1, 1, 1), 256);
            e.end(); cb.commit(); cb.waitUntilCompleted();
            let o = unsafe { std::slice::from_raw_parts((self.act.borrow().contents().as_ptr() as *const i32).add(out_off as usize), 256 * 64) };
            classify_att_layout(o)
        };
        if sg_lay == att_lay { sg_lay } else { AccumLayout::Unsupported }
    }
    #[inline] fn is_pair(&self) -> bool { self.accum_layout == AccumLayout::Pair }
    /// the M5 tensor path (quad accumulator layout): what the batch engine, Kv256kPool, the offloader and multi-stream
    /// kernels are written for (their register epilogues are not ported to the pre-M5 pair layout)
    pub fn quad_tensor(&self) -> bool { self.hgemm && self.accum_layout == AccumLayout::Quad }
    #[inline] fn moe_cls(&self) -> &'static [(&'static str, usize, usize); NTC] {
        if self.is_pair() { &MOE_CLS_P } else { &MOE_CLS }
    }
    pub fn token_at(&self, i: usize) -> u32 { unsafe { *(self.toks.contents().as_ptr() as *const i32).add(i) as u32 } }
    pub fn logits(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts((self.act.borrow().contents().as_ptr() as *const f32).add(self.ar.logits as usize), self.n_vocab) }
    }

    /// micro-benchmark a Q4_K matvec variant over the gate_up expert weights of every layer (no cache reuse)
    pub fn kbench(&self, name: &str, nr: usize, nsg: usize) -> f64 {
        #[repr(C)] #[derive(Clone, Copy)]
        struct BenchArgs { w_lo: u32, w_hi: u32, row_bytes: u32, nrows: u32, k: u32, x_off: u32, out_off: u32, pad: u32 }
        let rows = 8 * E; // 8 experts' worth of gate_up rows
        let mut best = f64::MAX;
        for rep in 0..4 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            e.pso(&self.gpu.pso(name));
            let mut bytes = 0usize;
            for l in 0..N_PHYS {
                for chunk in 0..4 {
                    let gu = &self.layers[l].gu;
                    let off = gu.off + ((rep * 4 + chunk) % 16) as u64 * 8 * gu.expert_bytes;
                    let a = BenchArgs { w_lo: off as u32, w_hi: (off >> 32) as u32, row_bytes: gu.row_bytes, nrows: rows as u32, k: E as u32,
                                        x_off: Arena::vec(1), out_off: self.ar.logits, pad: 0 };
                    e.bytes(&a, 5);
                    e.dispatch((rows / (nr * nsg), 1, 1), 32 * nsg);
                    e.barrier();
                    bytes += rows * gu.row_bytes as usize;
                }
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            let t = cb.GPUEndTime() - cb.GPUStartTime();
            if rep > 0 { best = best.min(bytes as f64 / t / 1e9); }
        }
        best
    }

    /// micro-benchmark a MoE-down variant over all layers' down experts (random-ish expert picks)
    pub fn kbench_down(&self, name: &str, rows_per_tg: usize, tg_threads: usize, only_type: u32) -> f64 {
        let ar = self.ar;
        // synthetic act + selection
        let a = self.act.borrow().contents().as_ptr() as *mut f32;
        unsafe {
            for i in 0..TOPK * FF { *a.add(ar.act as usize + i) = ((i * 7919) % 1000) as f32 / 1000.0 - 0.5; }
            for k in 0..TOPK { *a.add(ar.sel as usize + TOPK + k) = 0.125; }
        }
        let mut best = f64::MAX;
        for rep in 0..4 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            let mut bytes = 0usize;
            let mut sels = Vec::new();
            for l in 0..N_PHYS {
                if only_type != 0 && self.layers[l].dn.ty != only_type { continue; }
                for it in 0..4 {
                    let dn = &self.layers[l].dn;
                    let ma = MoeArgs { sel_off: ar.logits + 100000 + ((l * 4 + it) as u32 % 32) * 16, act_off: ar.act, out_off: Arena::vec(2), res_off: Arena::vec(3) as i32,
                                       dn_lo: dn.off as u32, dn_hi: (dn.off >> 32) as u32, dn_expert_bytes: dn.expert_bytes as u32,
                                       dn_row_bytes: dn.row_bytes, dn_type: dn.ty, ..Default::default() };
                    sels.push(ma.sel_off);
                    e.pso(&self.gpu.pso(name));
                    e.bytes(&ma, 5);
                    e.dispatch((E / rows_per_tg, 1, 1), tg_threads);
                    e.barrier();
                    bytes += TOPK * E * dn.row_bytes as usize;
                }
            }
            unsafe {
                for (j, &so) in sels.iter().enumerate() {
                    for k in 0..TOPK { *a.add(so as usize + k) = (((j * 37 + k * 13 + rep * 5) % 128) as f32).max(0.0); *a.add(so as usize + TOPK + k) = 0.125; }
                }
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            let t = cb.GPUEndTime() - cb.GPUStartTime();
            if rep > 0 { best = best.min(bytes as f64 / t / 1e9); }
        }
        best
    }

    /// touch every page of the mapped model from the GPU once (wires the GPU page mappings: avoids first-use
    /// page-fault stalls when a rarely used expert is hit for the first time mid-generation)
    pub fn warm(&self) {
        #[repr(C)] #[derive(Clone, Copy)]
        struct TouchArgs { lo: u32, hi: u32, n16: u32, pad: u32 }
        let t0 = std::time::Instant::now();
        let chunk = 1usize << 30;
        let mut off = 0usize;
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb); self.bind(&e);
        e.pso(&self.gpu.pso("k_touch"));
        while off < self.g.file_len {
            let n = chunk.min(self.g.file_len - off) / 16;
            let ta = TouchArgs { lo: off as u32, hi: (off >> 32) as u32, n16: n as u32, pad: 0 };
            e.bytes(&ta, 5); e.dispatch((4096, 1, 1), 256);
            off += chunk;
        }
        e.end(); cb.commit(); cb.waitUntilCompleted();
        eprintln!("[inkling] warmed {:.1} GiB of weights in {:.0?}", self.g.file_len as f64 / (1u64 << 30) as f64, t0.elapsed());
    }

    /// raw GPU read bandwidth over the mapped weights
    pub fn bw_weights(&self) {
        #[repr(C)] #[derive(Clone, Copy)]
        struct TouchArgs { lo: u32, hi: u32, n16: u32, pad: u32 }
        for (gb, tgs) in [(1usize, 1024usize), (2, 2048), (4, 4096), (8, 8192)] {
            let mut best = 0.0f64;
            for rep in 0..3 {
                let off = (1u64 << 30) + rep as u64 * (1u64 << 28);
                let cb = self.gpu.cmd();
                let e = Enc::new(&cb); self.bind(&e);
                let ta = TouchArgs { lo: off as u32, hi: (off >> 32) as u32, n16: ((gb << 30) / 16) as u32, pad: 0 };
                e.pso(&self.gpu.pso("k_touch")); e.bytes(&ta, 5); e.dispatch((tgs, 1, 1), 256);
                e.end(); cb.commit(); cb.waitUntilCompleted();
                best = best.max((gb << 30) as f64 / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e9);
            }
            println!("weights read {gb} GB: {best:.1} GB/s");
        }
    }

    /// benchmark the production MoE kernels over every layer with random expert picks (GB/s of expert weights)
    pub fn kbench_moe(&self, which: &str, grid: (usize, usize), tgs: usize) -> f64 {
        let ar = self.ar;
        let a = self.act.borrow().contents().as_ptr() as *mut f32;
        let mut best = 0.0f64;
        for rep in 0..5 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            let mut bytes = 0usize;
            for l in 0..N_PHYS {
                for it in 0..2 {
                    let sel = ar.logits + 100000 + ((l * 2 + it) as u32) * 16;
                    unsafe { for k in 0..TOPK {
                        *a.add(sel as usize + k) = (((l * 2 + it) * 53 + k * 17 + rep * 29) % 128) as f32;
                        *a.add(sel as usize + TOPK + k) = 0.125; } }
                    let ld = &self.layers[l];
                    let ma = MoeArgs { sel_off: sel, x_off: Arena::vec(1), act_off: ar.act, out_off: Arena::vec(2), res_off: Arena::vec(3) as i32,
                        gu_lo: ld.gu.off as u32, gu_hi: (ld.gu.off >> 32) as u32, gu_expert_bytes: ld.gu.expert_bytes as u32, gu_row_bytes: ld.gu.row_bytes,
                        dn_lo: ld.dn.off as u32, dn_hi: (ld.dn.off >> 32) as u32, dn_expert_bytes: ld.dn.expert_bytes as u32, dn_row_bytes: ld.dn.row_bytes,
                        dn_type: ld.dn.ty, beta: 4.0, lbeta: 25.0, cs_off: 0, convw_off: ld.ffn_post_conv,
                        gu_type: ld.gu.ty, gu_scale: ld.gu_scale, dn_scale: ld.dn_scale, ..Default::default() };
                    e.pso(&self.gpu.pso(which));
                    e.bytes(&ma, 5);
                    e.dispatch((grid.0, grid.1, 1), tgs);
                    e.barrier();
                    bytes += TOPK * if which.contains("gu") { ld.gu.expert_bytes as usize } else { ld.dn.expert_bytes as usize };
                }
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            wait_ok(&cb);
            if rep > 0 { best = best.max(bytes as f64 / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e9);
                         if std::env::var("INK_KB_US").is_ok() { eprintln!("  {which}: {:.1} us per layer call", (cb.GPUEndTime() - cb.GPUStartTime()) * 1e6 / (2 * N_PHYS) as f64); } }
        }
        best
    }

    /// dense GEMM tiling benchmark: QKV-sized Q4_K matrices of all layers, T tokens of random activations
    pub fn kbench_gemm(&self, name: &str, bm: usize, bn: usize, t: usize) -> f64 {
        self.ensure_batch(self.chunk);
        let b = self.ba.get();
        let a = self.act.borrow().contents().as_ptr() as *mut f32;
        let half_x = name.ends_with("_3") || name.starts_with("kgb") || name.starts_with("kgs");
        let nsg: usize = if name.starts_with("kgb") || name.starts_with("kgs") { name.rsplit('_').next().unwrap().parse().unwrap() } else { 4 };
        let swap = name.starts_with("kgs");
        unsafe {
            for i in 0..t * E {
                let v = ((i * 7919) % 1000) as f32 / 500.0 - 1.0;
                if half_x {
                    // f32 -> f16 bits (simple round-to-nearest for normal range)
                    let bits = v.to_bits(); let sign = (bits >> 16) & 0x8000; let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
                    let h: u16 = if v == 0.0 || exp <= 0 { sign as u16 } else { (sign | ((exp as u32) << 10) | ((bits >> 13) & 0x3ff)) as u16 };
                    *(a.add(b.inp[0] as usize) as *mut u16).add(i) = h;
                } else { *a.add(b.inp[0] as usize + i) = v; }
            }
        }
        let mut best = 0.0f64;
        for _ in 0..3 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            let tt = t as u32;
            let mut flops = 0.0;
            for l in &self.layers {
                let w = &l.wq;
                let sg = GSeg { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, row_bytes: w.row_bytes, wtype: w.ty, nrows: w.rows, k: w.k,
                                in_off: b.inp[0], out_off: b.gain_o[0], ldo: w.rows, ..Default::default() };
                e.pso(&self.gpu.pso(name)); e.bytes(&sg, 5); e.bytes(&tt, 9);
                {
                if swap { e.dispatch((t.div_ceil(bn), (w.rows as usize).div_ceil(bm), 1), 32 * nsg); }
                else { e.dispatch(((w.rows as usize).div_ceil(bm), t.div_ceil(bn), 1), 32 * nsg); }
                e.barrier();
                flops += 2.0 * t as f64 * w.rows as f64 * w.k as f64;
                }
            }
            e.end(); cb.commit(); cb.waitUntilCompleted();
            best = best.max(flops / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e12);
        }
        best
    }

    /// dev: after a prefill of `t` tokens, re-run only the MoE GEMM kernels of every layer on the buffers of the last layer
    /// (real routing, gathered inputs already in place): (gate/up TFLOPs, down TFLOPs)
    pub fn kbench_moe_pf(&self, t: usize) -> (f64, f64) {
        let b = self.ba.get();
        let mut res = [0.0f64; 2];
        for which in 0..2 {
            for _ in 0..3 {
                let cb = self.gpu.cmd();
                let e = Enc::new(&cb);
                self.bind(&e);
                for l in &self.layers {
                    for (c, (name, _, tg)) in self.moe_cls().iter().enumerate() {
                        let g = if which == 0 { MoeGemmHArgs {
                            w_lo: l.gu.off as u32, w_hi: (l.gu.off >> 32) as u32, expert_bytes: l.gu.expert_bytes as u32, row_bytes: l.gu.row_bytes,
                            wtype: l.gu.ty, nrows: (2 * FF) as u32, k: E as u32, xh_off: b.xgh, tiles_off: b.tl[c], ntiles_off: b.ind + (c * 4) as u32,
                            out_off: b.acth, ldo: FF as u32, situ: 1, aw_off: b.aw, beta: self.situ_beta, lbeta: self.situ_lbeta, scale_off: 0, pad: 0,
                        } } else { MoeGemmHArgs {
                            w_lo: l.dn.off as u32, w_hi: (l.dn.off >> 32) as u32, expert_bytes: l.dn.expert_bytes as u32, row_bytes: l.dn.row_bytes,
                            wtype: l.dn.ty, nrows: E as u32, k: FF as u32, xh_off: b.acth, tiles_off: b.tl[c], ntiles_off: b.ind + (c * 4) as u32,
                            out_off: b.yd, ldo: E as u32, situ: 0, aw_off: 0, beta: 0.0, lbeta: 0.0, scale_off: 0, pad: 0,
                        } };
                        e.pso(&self.gpu.pso(name)); e.bytes(&g, 5);
                        e.dispatch_indirect(&self.act.borrow(), (b.ind as usize + which * 4 * NTC + c * 4) * 4, *tg);
                    }
                    e.barrier();
                }
                e.end(); cb.commit(); cb.waitUntilCompleted();
                let flops = self.layers.len() as f64 * (t * TOPK) as f64 * 2.0 * (E * FF) as f64 * if which == 0 { 2.0 } else { 1.0 };
                res[which] = res[which].max(flops / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e12);
            }
        }
        (res[0], res[1])
    }

    /// per-simdgroup tile benchmark: `nact` of `nsg` simdgroups per tile do the matmul. Returns TFLOPs over the ACTIVE tokens.
    /// tensor-unit ceiling probe (fp16 x fp16 from device memory, no weight staging): TFLOPs
    /// dev: k_sgpeak (simdgroup-matrix ceilings): TFLOPs of the 64x64x32 tile k-steps, median of 7
    pub fn kbench_sgpeak(&self, mode: u32, ntg: usize, iters: u32) -> f64 {
        #[repr(C)] #[derive(Clone, Copy)] struct PeakArgs { iters: u32, mode: u32, pad: [u32; 2] }
        let a = PeakArgs { iters, mode, pad: [0; 2] };
        let mut ts: Vec<f64> = (0..7).map(|_| {
            let cb = self.gpu.cmd(); let e = Enc::new(&cb); self.bind(&e);
            e.pso(&self.gpu.pso("k_sgpeak")); e.bytes(&a, 5); e.dispatch((ntg, 1, 1), 128); e.end();
            cb.commit(); cb.waitUntilCompleted(); cb.GPUEndTime() - cb.GPUStartTime()
        }).collect();
        ts.sort_by(|x, y| x.partial_cmp(y).unwrap());
        // per k-step of a 64x64 tile: 64*64*32 MACs
        (ntg as f64 * iters as f64 * 64.0 * 64.0 * 32.0 * 2.0) / ts[3] / 1e12
    }
    pub fn kbench_peak(&self, name: &str, nsg: usize, t: usize) -> f64 {
        self.ensure_batch(self.chunk);
        let b = self.ba.get();
        let h = self.act.borrow().contents().as_ptr() as *mut u16;
        unsafe { for i in 0..t * E { *h.add(b.inp[0] as usize * 2 + i) = 0x3800 + ((i * 7919) % 512) as u16; } }
        let rows = 3072usize;
        let mut best = 0.0f64;
        for _ in 0..3 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            let tt = t as u32;
            for _ in 0..8 {
                let sg = GSeg { k: E as u32, in_off: b.inp[0], out_off: b.gain_o[0], ldo: rows as u32, nrows: rows as u32, ..Default::default() };
                e.pso(&self.gpu.pso(name)); e.bytes(&sg, 5); e.bytes(&tt, 9);
                e.dispatch((t / (16 * nsg), rows / 64, 1), 32 * nsg);
                e.barrier();
            }
            e.end(); cb.commit(); cb.waitUntilCompleted();
            best = best.max(8.0 * 2.0 * (t * rows * E) as f64 / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e12);
        }
        best
    }
    /// precision-mode probe: TFLOPs of a tile-op variant and its error against the exact-accumulation variant (layer 0 wq, realistic x)
    pub fn kbench_mode(&self, name: &str, t: usize) -> (f64, f64, f64) {
        self.ensure_batch(self.chunk);
        let b = self.ba.get();
        let a = self.act.borrow().contents().as_ptr() as *mut f32;
        let h = self.act.borrow().contents().as_ptr() as *mut u16;
        // x ~ unit-variance pseudo-normal values, as fp16
        let f16 = |v: f32| -> u16 { let bits = v.to_bits(); let sign = (bits >> 16) & 0x8000; let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            if v == 0.0 || exp <= 0 { sign as u16 } else { (sign | ((exp as u32) << 10) | ((bits >> 13) & 0x3ff)) as u16 } };
        let mut st = 0x9E3779B97F4A7C15u64;
        let mut rnd = || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; (st >> 40) as f32 / (1u64 << 24) as f32 };
        unsafe { for i in 0..t * E { let v = rnd() + rnd() + rnd() + rnd() - 2.0; *h.add(b.inp[0] as usize * 2 + i) = f16(v * 1.7); } }
        let w = &self.layers[0].wq;
        let run = |nm: &str, out: u32| -> f64 {
            let mut best = 0.0f64;
            for _ in 0..3 {
                let cb = self.gpu.cmd();
                let e = Enc::new(&cb);
                self.bind(&e);
                let tt = t as u32;
                for _ in 0..8 {
                    let sg = GSeg { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, row_bytes: w.row_bytes, wtype: w.ty, nrows: w.rows, k: w.k,
                                    in_off: b.inp[0], out_off: out, ldo: w.rows, ..Default::default() };
                    e.pso(&self.gpu.pso(nm)); e.bytes(&sg, 5); e.bytes(&tt, 9);
                    e.dispatch((t / 128, w.rows as usize / 64, 1), 256);
                    e.barrier();
                }
                e.end(); cb.commit(); cb.waitUntilCompleted();
                best = best.max(8.0 * 2.0 * t as f64 * w.rows as f64 * w.k as f64 / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e12);
            }
            best
        };
        run("kgmode_0_0", b.q);
        let tf = run(name, b.gate);
        let n = t * w.rows as usize;
        let (mut se, mut sr, mut mx) = (0.0f64, 0.0f64, 0.0f64);
        unsafe { for i in 0..n { let (x, y) = (*a.add(b.gate as usize + i) as f64, *a.add(b.q as usize + i) as f64); se += (x - y) * (x - y); sr += y * y; mx = mx.max((x - y).abs()); } }
        (tf, (se / sr).sqrt(), mx / (sr / n as f64).sqrt())
    }
    pub fn kbench_sgn(&self, name: &str, nsg: usize, nact: usize, t: usize) -> f64 {
        self.ensure_batch(self.chunk);
        let b = self.ba.get();
        let a = self.act.borrow().contents().as_ptr() as *mut u16;
        unsafe { for i in 0..t * E { *a.add(b.inp[0] as usize * 2 + i) = 0x3800 + ((i * 7919) % 512) as u16; } }
        let mut best = 0.0f64;
        for _ in 0..3 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            let tt = (t | nact << 16) as u32;
            let mut flops = 0.0;
            for l in &self.layers {
                let w = &l.wq;
                let sg = GSeg { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, row_bytes: w.row_bytes, wtype: w.ty, nrows: w.rows, k: w.k,
                                in_off: b.inp[0], out_off: b.gain_o[0], ldo: w.rows, ..Default::default() };
                e.pso(&self.gpu.pso(name)); e.bytes(&sg, 5); e.bytes(&tt, 9);
                e.dispatch((t / (16 * nsg), w.rows as usize / 64, 1), 32 * nsg);
                e.barrier();
                flops += 2.0 * (t * nact / nsg) as f64 * w.rows as f64 * w.k as f64;
            }
            e.end(); cb.commit(); cb.waitUntilCompleted();
            best = best.max(flops / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e12);
        }
        best
    }

    /// dev: probe GPU memory limits and small/medium-batch MoE kernel efficiency (GB/s & TFLOPs)
    pub fn kbench_batch_probe(&self) {
        use objc2_metal::MTLDevice;
        println!("GPU: {} | maxWorkingSet: {:.2} GiB | maxBufferLength: {:.2} GiB",
                 self.gpu.dev.name(),
                 self.gpu.dev.recommendedMaxWorkingSetSize() as f64 / (1u64 << 30) as f64,
                 self.gpu.dev.maxBufferLength() as f64 / (1u64 << 30) as f64);
        self.ensure_batch(512);
        let b = self.ba.get();
        let h = self.act.borrow().contents().as_ptr() as *mut u16;
        unsafe { for i in 0..512 * E { *h.add(b.xh[0] as usize * 2 + i) = 0x3800 + ((i * 7919) % 512) as u16; } }
        #[repr(C)] #[derive(Clone, Copy)]
        struct BatchProbeArgs { w_lo: u32, w_hi: u32, expert_bytes: u32, row_bytes: u32, wtype: u32, nrows: u32, k: u32, xh_off: u32, out_off: u32, cnt: u32, nexp: u32, pad: u32 }
        let run_gu = |name: &str, cnt: usize, bm: usize, tg: usize| -> (f64, f64) {
            let mut best = f64::MAX;
            let nexp = 64usize;
            for rep in 0..3 {
                let cb = self.gpu.cmd(); let e = Enc::new(&cb); self.bind(&e);
                e.pso(&self.gpu.pso(name));
                for l in 0..6 {
                    let w = &self.layers[l].gu;
                    let a = BatchProbeArgs { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, expert_bytes: w.expert_bytes as u32, row_bytes: w.row_bytes,
                                             wtype: w.ty, nrows: w.rows, k: w.k, xh_off: b.xh[0], out_off: b.vec(0), cnt: cnt as u32, nexp: nexp as u32, pad: 0 };
                    e.bytes(&a, 5);
                    e.dispatch((nexp, w.rows as usize / bm, 1), tg);
                    e.barrier();
                }
                e.end(); cb.commit(); cb.waitUntilCompleted();
                if rep > 0 { best = best.min(cb.GPUEndTime() - cb.GPUStartTime()); }
            }
            let bytes = 6.0 * nexp as f64 * self.layers[0].gu.expert_bytes as f64;
            let flops = 6.0 * nexp as f64 * cnt as f64 * 2.0 * (2 * FF) as f64 * E as f64;
            (bytes / best / 1e9, flops / best / 1e12)
        };
        println!("\n--- MoE gate_up (Q4_K, K=2304, N=2304) ---");
        for (name, cnt, bm, tg) in [
            ("kb_dir_q4k_1", 1, 8, 128), ("kb_tc_1_32_8", 1, 32, 32), ("kb_tc_1_32_16", 1, 32, 32), ("kb_tc_4_64_16", 1, 64, 128),
            ("kb_dir_q4k_2", 2, 8, 128), ("kb_tc_1_32_8", 2, 32, 32), ("kb_tc_4_64_16", 2, 64, 128),
            ("kb_dir_q4k_4", 4, 8, 128), ("kb_tc_1_32_8", 4, 32, 32), ("kb_tc_1_32_16", 4, 32, 32), ("kb_tc_4_64_8", 4, 64, 128), ("kb_tc_4_64_16", 4, 64, 128),
            ("kb_dir_q4k_8", 8, 8, 128), ("kb_tc_1_32_8", 8, 32, 32), ("kb_tc_1_32_16", 8, 32, 32), ("kb_tc_1_64_16", 8, 64, 32), ("kb_tc_4_64_8", 8, 64, 128), ("kb_tc_4_64_16", 8, 64, 128),
            ("kb_tc_1_32_16", 16, 32, 32), ("kb_tc_1_64_16", 16, 64, 32), ("kb_tc_2_32_8", 16, 32, 64), ("kb_tc_2_64_16", 16, 64, 64), ("kb_tc_4_64_16", 16, 64, 128),
            ("kb_tc_2_64_16", 32, 64, 64), ("kb_tc_4_64_16", 32, 64, 128),
            ("kb_tc_4_64_16", 64, 64, 128), ("kb_tc_8_64_16", 128, 64, 256),
        ] {
            let (gb, tf) = run_gu(name, cnt, bm, tg);
            println!("  cnt={cnt:3} {name:>14}: {:6.1} GB/s  {:5.2} TFLOPs", gb, tf);
        }
        let run_dn = |name: &str, cnt: usize, bm: usize, tg: usize| -> (f64, f64) {
            let mut best = f64::MAX;
            let nexp = 64usize;
            for rep in 0..3 {
                let cb = self.gpu.cmd(); let e = Enc::new(&cb); self.bind(&e);
                e.pso(&self.gpu.pso(name));
                for l in 0..6 {
                    let w = &self.layers[l].dn;
                    let a = BatchProbeArgs { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, expert_bytes: w.expert_bytes as u32, row_bytes: w.row_bytes,
                                             wtype: w.ty, nrows: w.rows, k: w.k, xh_off: b.xh[0], out_off: b.vec(0), cnt: cnt as u32, nexp: nexp as u32, pad: 0 };
                    e.bytes(&a, 5);
                    e.dispatch((nexp, w.rows as usize / bm, 1), tg);
                    e.barrier();
                }
                e.end(); cb.commit(); cb.waitUntilCompleted();
                if rep > 0 { best = best.min(cb.GPUEndTime() - cb.GPUStartTime()); }
            }
            let bytes: f64 = (0..6).map(|l| nexp as f64 * self.layers[l].dn.expert_bytes as f64).sum();
            let flops = 6.0 * nexp as f64 * cnt as f64 * 2.0 * E as f64 * FF as f64;
            (bytes / best / 1e9, flops / best / 1e12)
        };
        println!("\n--- MoE down (Q8_0/Q5_0, K=1152, N=2304) ---");
        for (name, cnt, bm, tg) in [
            ("kb_dir_dn_1", 1, 8, 128), ("kb_tc_1_32_8", 1, 32, 32), ("kb_tc_4_64_16", 1, 64, 128),
            ("kb_dir_dn_2", 2, 8, 128), ("kb_tc_1_32_8", 2, 32, 32), ("kb_tc_4_64_16", 2, 64, 128),
            ("kb_dir_dn_4", 4, 8, 128), ("kb_tc_1_32_8", 4, 32, 32), ("kb_tc_4_64_16", 4, 64, 128),
            ("kb_dir_dn_8", 8, 8, 128), ("kb_tc_1_32_8", 8, 32, 32), ("kb_tc_1_32_16", 8, 32, 32), ("kb_tc_4_64_8", 8, 64, 128), ("kb_tc_4_64_16", 8, 64, 128),
            ("kb_tc_1_32_16", 16, 32, 32), ("kb_tc_1_64_16", 16, 64, 32), ("kb_tc_2_64_16", 16, 64, 64), ("kb_tc_4_64_16", 16, 64, 128),
            ("kb_tc_2_64_16", 32, 64, 64), ("kb_tc_4_64_16", 32, 64, 128),
            ("kb_tc_4_64_16", 64, 64, 128), ("kb_tc_8_64_16", 128, 64, 256),
        ] {
            let (gb, tf) = run_dn(name, cnt, bm, tg);
            println!("  cnt={cnt:3} {name:>14}: {:6.1} GB/s  {:5.2} TFLOPs", gb, tf);
        }
        println!("\n--- MoE gate_up zero-spill direct (Q4_K) vs TC ---");
        for &cnt in &[1usize, 2, 4, 6, 8, 12, 16] {
            let (g4, t4) = run_gu("kb_dir2_q4k_4", cnt, 4, 128);
            let (g8, t8) = run_gu("kb_dir2_q4k_8", cnt, 8, 256);
            let (gt, tt) = run_gu("kb_tc_4_64_16", cnt, 64, 128);
            println!("  cnt={cnt:2}  dir4: {g4:5.1} GB/s ({t4:4.2} TF) | dir8: {g8:5.1} GB/s ({t8:4.2} TF) | tc4_64_16: {gt:5.1} GB/s ({tt:4.2} TF)");
        }
        println!("\n--- MoE down zero-spill direct (Q8_0/Q5_0) vs TC ---");
        for &cnt in &[1usize, 2, 4, 6, 8, 12, 16] {
            let (g4, t4) = run_dn("kb_dir2_dn_4", cnt, 4, 128);
            let (g8, t8) = run_dn("kb_dir2_dn_8", cnt, 8, 256);
            let (gt, tt) = run_dn("kb_tc_4_64_16", cnt, 64, 128);
            println!("  cnt={cnt:2}  dir4: {g4:5.1} GB/s ({t4:4.2} TF) | dir8: {g8:5.1} GB/s ({t8:4.2} TF) | tc4_64_16: {gt:5.1} GB/s ({tt:4.2} TF)");
        }
        println!("\n--- lm_head (Q6_K, 201024 x 2304, vectorized deq16) ---");
        let w = &self.output;
        let logits_buf = self.gpu.buffer(512 * w.rows as usize * 2 + 512 * E * 2 + 4096);
        for &bt in &[16usize, 64, 128, 256, 512] {
            let mut best = f64::MAX;
            for rep in 0..4 {
                let cb = self.gpu.cmd(); let e = Enc::new(&cb); self.bind(&e);
                e.buf(&logits_buf, 0, 2);
                let xbytes = (bt * E * 2).div_ceil(256) * 256;
                let mut sg = Self::hseg(w, 0, (xbytes / 4) as u32);
                sg.hout = 1;
                let mut ga = GemmHArgs { nseg: 1, t: bt as u32, ..Default::default() };
                ga.seg[0] = sg;
                let tiles = w.rows.div_ceil(64) as usize;
                if bt > 64 { e.pso(&self.gpu.pso("k_gemm_sg8")); e.bytes(&ga, 5); e.dispatch((bt.div_ceil(128), tiles, 1), 256); }
                else { e.pso(&self.gpu.pso("k_gemm_sg4")); e.bytes(&ga, 5); e.dispatch((1, tiles, 1), 128); }
                e.end(); cb.commit(); cb.waitUntilCompleted();
                if rep > 0 { best = best.min(cb.GPUEndTime() - cb.GPUStartTime()); }
            }
            let gb = (w.rows as f64 * w.row_bytes as f64) / best / 1e9;
            let tf = (2.0 * bt as f64 * w.rows as f64 * w.k as f64) / best / 1e12;
            println!("  B={bt:3}: {:6.2} ms  {:6.1} GB/s  {:5.2} TFLOPs", best * 1e3, gb, tf);
        }
    }

    pub fn attach_persona(&self, hook: crate::persona::PersonaHook) {
        *self.persona.borrow_mut() = Some(hook);
    }
    pub fn set_persona_blend(&self, mix: f32, strength: f32, parts: crate::persona::PersonaParts) {
        if let Some(p) = self.persona.borrow_mut().as_mut() {
            p.set_blend(self, mix, strength, parts);
        }
    }
    pub fn persona_blend_key(&self) -> (u32, u32, u8) {
        self.persona.borrow().as_ref().map_or((0, 0, 0), |p| p.blend_key())
    }
    pub(crate) fn act_buf(&self) -> std::cell::Ref<'_, Buf> {
        self.act.borrow()
    }

    fn bind(&self, e: &Enc) {
        e.buf(&self.w, 0, 0);
        if let Some(p) = self.persona.borrow().as_ref() {
            e.buf(&p.pb_live, 0, 1);
            e.buf(&p.ad0.ad_buf, 0, 10);
            e.buf(&p.ad1.ad_buf, 0, 11);
        } else {
            e.buf(&self.pb, 0, 1);
        }
        e.buf(&self.act.borrow(), 0, 2); e.buf(&self.kv_swa.borrow(), 0, 3); e.buf(&self.cs, 0, 4); e.buf(&self.toks, 0, 6);
        e.buf(&self.ctr, 0, 7); e.buf(&self.ext.borrow(), 0, 12);
    }

    pub(crate) fn seg(w: &QW, in_off: u32, out_off: u32) -> Seg {
        debug_assert!(w.ty == T_Q4_K || w.ty == T_Q6_K);
        Seg { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, row_bytes: w.row_bytes, wtype: w.ty, nrows: w.rows, k: w.k,
              in_off, in2_off: -1, norm_off: -1, ss_off: -1, ss_n: 0, out_off, ..Default::default() }
    }
    pub(crate) fn seg_pb(off: u32, rows: u32, k: u32, in_off: u32, out_off: u32) -> Seg {
        Seg { w_lo: off, w_hi: 0, row_bytes: k * 2, wtype: T_BF16, nrows: rows, k, in_off, in2_off: -1, norm_off: -1, ss_off: -1, ss_n: 0, out_off, ..Default::default() }
    }
    #[inline]
    fn go<T>(&self, e: &Enc, cls: u32, pso: &str, args: &T, grid: (usize, usize, usize), tg: usize) {
        if self.skip.get() & (1 << cls) != 0 { return; }
        e.pso(&self.gpu.pso(pso));
        e.bytes(args, 5);
        e.dispatch(grid, tg);
        e.barrier();
    }
    fn mv(&self, e: &Enc, cls: u32, segs: &[Seg]) { self.mv_post(e, cls, segs, MvArgs::default()); }
    fn mv_post(&self, e: &Enc, cls: u32, segs: &[Seg], post: MvArgs) {
        let mut a = MvArgs { nseg: segs.len() as u32, eps: self.eps, ..post };
        let mut tg = 0u32;
        for (i, s) in segs.iter().enumerate() {
            a.seg[i] = *s;
            a.seg[i].tg_start = tg;
            tg += s.nrows.div_ceil(8);
        }
        self.go(e, cls, "k_mv", &a, (tg as usize, 1, 1), 128);
    }
    /// decode: one token, the decode arena's layout
    fn mix(&self, e: &Enc, cls: u32, jobs: &[MixJob]) { self.mix_impl(e, cls, jobs, 1, false); }
    /// prefill: `t` tokens in the batch arena's layout. A batch of one token is still a batch (upstream PR #2): it runs
    /// through `k_mix_b_*` too, so a 1-token prefill gives the same bits as that token inside a larger batch.
    fn mix_t(&self, e: &Enc, cls: u32, jobs: &[MixJob], t: usize) { self.mix_impl(e, cls, jobs, t, true); }
    fn mix_impl(&self, e: &Enc, cls: u32, jobs: &[MixJob], t: usize, batch: bool) {
        if self.skip.get() & (1 << cls) != 0 { return; }
        // `k_mix` (decode) only writes fp32 outputs; fp16 prefill jobs (`hout` / `hcopy` / `nof32`)
        // must always run through `k_mix_b_*`, even for single-token chunks (`t == 1`).
        let need_fp16 = jobs.iter().any(|j| {
            j.nof32 != 0
                || j.hout.iter().any(|&h| h >= 0)
                || j.hcopy.iter().flatten().any(|&h| h >= 0)
        });
        if (batch && std::env::var("INK_OLD_MIXB").is_err()) || need_fp16 {
            // independent jobs run concurrently (no barrier between them)
            if t <= 8 && self.small_t.get() {
                e.pso(&self.gpu.pso("k_mix_verify"));
                for j in jobs {
                    let j = MixJob { ntok: t as u32, ..*j };
                    e.bytes(&j, 5);
                    e.dispatch((t, 1, 1), 192);
                }
            } else {
                for j in jobs {
                    let j = MixJob { ntok: t as u32, ..*j };
                    let name = if j.q_off < 0 { "k_mix_b_id".to_string() } else { format!("k_mix_b_{}_{}", j.n_s, j.n_q) };
                    e.pso(&self.gpu.pso(&name));
                    e.bytes(&j, 5);
                    if t <= 64 { e.dispatch((t, 1, 1), 32); } else { e.dispatch((t.div_ceil(4), 1, 1), 128); }
                }
            }
            e.barrier();
            return;
        }
        e.pso(&self.gpu.pso("k_mix"));
        e.bytes_slice(jobs, 5);
        e.dispatch((jobs.len(), t, 1), 768);
        e.barrier();
    }
    fn mix_job(&self, states: &[usize], q_off: i32, n_q: u32, outs: &[u32], norms: &[i32]) -> MixJob {
        let offs: Vec<u32> = states.iter().map(|&s| Arena::vec(s)).collect();
        self.mix_job_off(&offs, q_off, n_q, outs, norms, 0)
    }
    pub(crate) fn mix_job_off(&self, states: &[u32], q_off: i32, n_q: u32, outs: &[u32], norms: &[i32], tstride: u32) -> MixJob {
        let mut j = MixJob { n_s: states.len() as u32, n_q, q_off, eps: self.eps, tstride, ..Default::default() };
        assert!(states.len() <= 6);
        for (i, &s) in states.iter().enumerate() { j.s_off[i] = s; }
        for i in 0..4 { j.norm_off[i] = -1; j.ncopy[i] = [-1; 3]; j.hcopy[i] = [-1; 3]; j.hout[i] = -1; }
        j.hstride = (2 * E) as u32;
        for (i, &o) in outs.iter().enumerate() { j.out_off[i] = o; }
        for (i, &n) in norms.iter().enumerate() { j.norm_off[i] = n; }
        j
    }
    /// loop controllers, then RMSNorm of each controlled vector (norm weight w, written to out)
    /// decode loop controllers: g = D.cat[j] (bf16 matvec on the mix kernel's normalized copies), then gain/forget apply
    /// with the RMSNorm fused into the last threadgroup of each controller
    fn ctrl_dec(&self, e: &Enc, jobs: &[CtrlJob]) {
        let ar = self.ar;
        let segs: Vec<Seg> = jobs.iter().map(|j| {
            let c = ar.ctrlg.iter().position(|&o| o == j.out_off).unwrap();
            Self::seg_pb(j.d_off, 64, (2 * E) as u32, ar.cat[c], j.out_off)
        }).collect();
        self.mv(e, C_CTRLD, &segs);
        let mut a = CtrlArgs { n_c: jobs.len() as u32, ..Default::default() };
        for (i, j) in jobs.iter().enumerate() { a.job[i] = *j; if self.sep_norm { a.job[i].norm_w = -1; } }
        self.go(e, C_CTRLA, "k_ctrl_apply", &a, (E / 32, jobs.len(), 1), 256);
        if self.sep_norm {
            // RMSNorm of the controlled outputs from k_ctrl_apply's per-threadgroup partial sums (in place)
            let mut na = NormArgs { n: 0, nparts: (E / 32) as u32, eps: 1e-6, tstride: 0, ..Default::default() };
            for j in jobs.iter().filter(|j| j.norm_w >= 0) {
                na.job[na.n as usize] = NormJob { in_off: j.res_out, out_off: j.res_out, w_off: j.norm_w as u32, ss_off: j.ss_off };
                na.n += 1;
            }
            if na.n > 0 { self.go(e, C_CTRLN, "k_norm", &na, (na.n as usize, 1, 1), 256); }
        }
    }

    /// Encode one full decode step for token at `pos` (input token read from toks[pos]).
    /// If `logits` is set, also computes lm_head and writes argmax to toks[pos+1].
    pub fn encode_step(&self, cb: &CmdBuf, pos: usize, logits: bool, argmax: bool) {
        self.encode_step_with_taps(cb, pos, logits, argmax, None);
    }
    /// Same as `encode_step`, optionally capturing the 4 DSpark target taps `(5, 23, 41, 48)` into
    /// `taps_buf[(tap_idx * stride + row_idx) * E ..]` (`~0.02 ms` overhead, enables zero-regression `K = 0` adaptive fallback!).
    pub fn encode_step_with_taps(
        &self,
        cb: &CmdBuf,
        pos: usize,
        logits: bool,
        argmax: bool,
        tap_slot: Option<(&Buf, usize, usize)>,
    ) {
        assert!(!self.tier_on(), "with the disk tier a step spans several command buffers: use step()");
        assert!(pos < self.kv_capacity(), "K/V capacity: call reserve() first");
        let mut cx = Cx { e: Enc::new(cb), cb: None };
        self.encode_step_cx(&mut cx, pos, logits, argmax, tap_slot);
        cx.e.end();
    }
    fn encode_step_cx(
        &self,
        cx: &mut Cx,
        pos: usize,
        logits: bool,
        argmax: bool,
        tap_slot: Option<(&Buf, usize, usize)>,
    ) {
        let e = &cx.e;
        self.bind(e);
        let ar = self.ar;
        let cap_tap = |e: &Enc, src_off: u32, tap_idx: u32| {
            if let Some((tb, row_idx, stride)) = tap_slot {
                e.buf(tb, row_idx * E * 2, 9);
                let tc = TapCaptureArgs { src_off, tap_idx, t: 1, stride: stride as u32 };
                self.go(e, C_EMBED, "k_tap_capture_f16", &tc, (E.div_ceil(256), 1, 1), 256);
            }
        };
        // embedding -> vec 0 (x0)
        let ea = EmbedArgs { emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32, row_bytes: self.tok_embd.row_bytes,
                             norm_off: self.tok_norm, out0: Arena::vec(0), out1: Arena::vec(0), tok_index: pos as u32, eps: self.eps };
        self.go(e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);

        self.done.set(0);
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        for ip in 0..LOOP_START {
            if ip == 5 { cap_tap(&cx.e, Arena::vec(cur), 0); } // visit 5
            cur = self.layer(cx, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let skip_p0 = self.skip_pass0.get();
        let mut bank = (0usize, 0usize);
        let n_pass = if skip_p0 { N_PASS } else { self.n_pass_override.get().clamp(1, N_PASS) };
        let use_bridge = !skip_p0 && n_pass == 2 && self.ws_bridge_active();
        let loopcd = self.loopcd.get();
        let loopcd_ref_pass = if logits {
            if skip_p0 {
                if loopcd.is_enabled() { Some(1) } else { None }
            } else {
                loopcd.active_ref_pass(n_pass)
            }
        } else {
            None
        };
        let need_p0_ref = loopcd_ref_pass.or(if use_bridge { Some(0) } else { None });
        let mut ref_bank: Option<(usize, usize)> = None;
        let start_pass = if skip_p0 {
            if self.ws_p0_bridge_active() {
                let mut live = prelude_blocks.clone();
                live.push(prelude);
                let p0_b0 = va.alloc(&live);
                live.push(p0_b0);
                let p0_b1 = va.alloc(&live);
                self.encode_p0_bridge(&cx.e, 1, Arena::vec(prelude), Arena::vec(p0_b0), Arena::vec(p0_b1));
                self.bind_kv(&cx.e, true);
                bank = (p0_b0, p0_b1);
            } else {
                bank = (prelude, prelude);
            }
            1usize
        } else {
            0usize
        };
        for pass in start_pass..n_pass {
            if pass > 0 { cur = prelude; blocks = prelude_blocks.clone(); }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = {
                let mut p = vec![prelude];
                if pass > 0 { p.push(bank.0); p.push(bank.1); }
                if let Some((rb0, rb1)) = ref_bank {
                    if !p.contains(&rb0) { p.push(rb0); }
                    if !p.contains(&rb1) { p.push(rb1); }
                }
                p
            };
            for ip in LOOP_START..LOOP_END {
                if pass == 1 && ip == 11 { cap_tap(&cx.e, Arena::vec(cur), 1); } // visit 23
                if !use_bridge && pass == n_pass - 1 && ip == 17 { cap_tap(&cx.e, Arena::vec(cur), 2); } // visit 41
                cur = self.layer(cx, pos, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned);
            }
            bank = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
            if need_p0_ref == Some(pass) {
                ref_bank = Some(bank);
            }
        }
        let mut loopcd_logits_ready = false;
        if let Some((rb0, rb1)) = ref_bank {
            let final_b0 = *blocks.get(prelude_blocks.len() + 1).unwrap_or(&0);
            let final_b1 = cur;
            if use_bridge {
                self.encode_replaceme_bridge_pair(&cx.e, 1, Arena::vec(final_b0), Arena::vec(rb0), Arena::vec(final_b1), Arena::vec(rb1));
                cap_tap(&cx.e, Arena::vec(final_b1), 2);
            } else if loopcd.is_hidden() {
                self.encode_loopcd_hidden_pair(
                    &cx.e, Arena::vec(final_b0), Arena::vec(rb0), Arena::vec(final_b1), Arena::vec(rb1), E, loopcd.omega,
                );
            } else if loopcd.is_logits() {
                if loopcd.use_coda {
                    assert!(
                        !self.tier_on(),
                        "LoopCD-Logits with coda is incompatible with --kv-disk (use --loop-cd hidden or --loop-cd-no-coda)"
                    );
                }
                self.ensure_loopcd_buf();
                let mut ref_blocks = prelude_blocks.clone();
                ref_blocks.push(prelude);
                ref_blocks.push(rb0);
                let mut ref_cur = rb1;
                if loopcd.use_coda {
                    let coda_cs_args = CodaCsF32Args {
                        base_off: (LOOP_END * NCH * 3) as u32,
                        n: ((N_PHYS - LOOP_END) * NCH * 3) as u32,
                        restore: 0,
                        pad0: 0,
                    };
                    {
                        let lc_ref = self.loopcd_buf.borrow();
                        let lc = lc_ref.as_ref().unwrap();
                        cx.e.buf(&lc.coda_cs_f32, 0, 8);
                        self.go(&cx.e, C_OMIX, "k_coda_cs_copy_f32", &coda_cs_args, ((coda_cs_args.n as usize).div_ceil(256), 1, 1), 256);
                    }
                    let saved_done = self.done.get();
                    let ref_pin = [prelude, final_b0, final_b1];
                    for ip in LOOP_END..N_PHYS {
                        ref_cur = self.layer(cx, pos, ip, ip, ref_cur, &mut ref_blocks, None, &mut va, &ref_pin);
                    }
                    self.done.set(saved_done);
                    {
                        let lc_ref = self.loopcd_buf.borrow();
                        let lc = lc_ref.as_ref().unwrap();
                        let mut restore_args = coda_cs_args;
                        restore_args.restore = 1;
                        cx.e.buf(&lc.coda_cs_f32, 0, 8);
                        self.go(&cx.e, C_OMIX, "k_coda_cs_copy_f32", &restore_args, ((restore_args.n as usize).div_ceil(256), 1, 1), 256);
                    }
                }
                let mut ref_st = ref_blocks;
                ref_st.push(ref_cur);
                let jref = self.mix_job(&ref_st, self.output_res_query as i32, 1, &[ar.fout], &[self.output_norm as i32]);
                self.mix(&cx.e, C_OMIX, &[jref]);
                {
                    let lc_ref = self.loopcd_buf.borrow();
                    let lc = lc_ref.as_ref().unwrap();
                    cx.e.buf(&lc.fout_ref, 0, 8);
                    let bc = BufCopyArgs { a_off: ar.fout, ext_off: 0, n: E as u32, to_a: 0 };
                    self.go(&cx.e, C_OMIX, "k_buf_copy_f32", &bc, (E.div_ceil(256), 1, 1), 256);
                }
                loopcd_logits_ready = true;
            }
        }
        for ip in LOOP_END..N_PHYS { cur = self.layer(cx, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]); }

        let e = &cx.e;
        if logits {
            let mut st = blocks.clone(); st.push(cur);
            let j = self.mix_job(&st, self.output_res_query as i32, 1, &[ar.fout], &[self.output_norm as i32]);
            self.mix(e, C_OMIX, &[j]);
            if use_bridge {
                self.encode_replaceme_out_bridge(e, 1, ar.fout, 0, false);
            }
            cap_tap(e, ar.fout, 3); // visit 48
            if loopcd_logits_ready {
                let act_ref = self.act.borrow();
                self.encode_loopcd_b1_lmhead_and_apply(e, &act_ref, ar.fout, ar.logits, loopcd);
            } else {
                self.mv(e, C_LMHEAD, &[Self::seg(&self.output, ar.fout, ar.logits)]);
            }
        }
        if logits && argmax {
            let nparts = 128u32;
            let am = ArgmaxArgs { logits_off: ar.logits, n: self.n_vocab as u32, part_off: ar.amax, nparts, out_index: pos as u32 + 1, pad: [0; 3] };
            self.go(e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
            self.go(e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
        } else if logits && !argmax && tap_slot.is_some() {
            // Fast GPU top-64 extraction for K=0 stochastic decode (0.06 ms vs 0.80 ms CPU full-vocab scan!)
            let b = self.ba.get();
            let tp = VerTopkPartArgs {
                slice_off: ar.logits, vstart: 0, vcount: self.n_vocab as u32,
                cand_off: b.ver_topk_cand, slice_idx: 0, n_slices: 1,
                top_k: crate::spec::SPEC_TOP_K as u32, pad0: 0,
            };
            self.go(e, C_ARGMAX, "k_ver_topk_part", &tp, (32, 1, 1), 256);
            let tf = VerTopkPartArgs {
                slice_off: b.ver_topk, vstart: 0, vcount: 0,
                cand_off: b.ver_topk_cand, slice_idx: 0, n_slices: 1,
                top_k: crate::spec::SPEC_TOP_K as u32, pad0: 0,
            };
            self.go(e, C_ARGMAX, "k_ver_topk_final", &tf, (1, 1, 1), 256);
        }
    }

    /// Read back GPU-extracted top-64 logits for slot 0 after `encode_step_with_taps(..., logits=true, argmax=false, Some(..))`.
    pub fn read_ver_topk0(&self) -> crate::spec::TopKLogits {
        let b = self.ba.get();
        let act_ptr = self.act.borrow().contents().as_ptr() as *const f32;
        let mut tk = crate::spec::TopKLogits { k: crate::spec::SPEC_TOP_K, ..Default::default() };
        unsafe {
            let row = act_ptr.add(b.ver_topk as usize);
            for j in 0..crate::spec::SPEC_TOP_K {
                tk.vals[j] = *row.add(j);
                tk.ids[j] = (*row.add(64 + j)).to_bits();
            }
        }
        tk
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(&self, cx: &mut Cx, pos: usize, slot: usize, ip: usize, cur: usize, blocks: &mut Vec<usize>,
             msg: Option<(usize, usize)>, va: &mut VecAlloc, pinned: &[usize]) -> usize {
        if self.done.get() >= self.stop.get() { return cur; }
        self.done.set(self.done.get() + 1);
        let e = &cx.e;
        let l = &self.layers[ip];
        let ar = self.ar;
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = (slot * NCH * 3) as u32;

        // ---- attention inputs: depth mix (+ loop control) -> normalized q/k/v inputs
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st = blocks.clone(); st.push(cur);
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            // raw mixed inputs u_j -> inp[j]; RMSNorm'd copies -> cat[j][0:E]; messages m_j -> msg[j], normalized -> cat[j][E:2E]
            let mut ja = self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &[]);
            if l.swa { ja.ncopy[0] = [ar.cat[0] as i32, ar.cat[1] as i32, ar.cat[2] as i32]; }
            else { for j in 0..3 { ja.ncopy[j][0] = ar.cat[j] as i32; } }
            let mut jm = self.mix_job(&[b0, b1], lw.msg_query as i32, 4, &ar.msg, &[]);
            for j in 0..4 { jm.ncopy[j][0] = (ar.cat[j] + E as u32) as i32; }
            self.mix(e, C_MIXA, &[ja, jm]);
            let mut cj = Vec::new();
            for j in 0..3 {
                let u = if l.swa { ar.inp[0] } else { ar.inp[j] };
                cj.push(CtrlJob { u_off: u, m_off: ar.msg[j], d_off: lw.down[j], out_off: ar.ctrlg[j], gain_off: lw.gain[j],
                                  forget_off: lw.forget[j], res_out: ar.cin[j], ss_off: ar.ssp[j], norm_w: norms[j], ctr: 8 + j as u32 });
            }
            self.ctrl_dec(e, &cj);
            xin = ar.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            self.mix(e, C_MIXA, &[self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &nn)]);
            xin = if l.swa { [ar.inp[0]; 3] } else { [ar.inp[0], ar.inp[1], ar.inp[2]] };
        }
        // ---- fused projections (one dispatch)
        let mut segs = vec![Self::seg(&l.wq, xin[0], ar.q), Self::seg(&l.wgate, xin[0], ar.gate), Self::seg(&l.wrel, xin[0], ar.rel),
                            Self::seg(&l.wsink, xin[0], ar.sink), Self::seg(&l.wk, xin[1], ar.k), Self::seg(&l.wv, xin[2], ar.v)];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) { segs.push(Self::seg(kp, xin[1], ar.kdyn)); segs.push(Self::seg(vp, xin[2], ar.vdyn)); }
        self.mv(e, C_QKV, &segs);
        if let Some(p) = self.persona.borrow().as_ref() {
            if p.has_attn_lora() {
                let (l0, l1) = (&p.ad0.layers[ip], &p.ad1.layers[ip]);
                use crate::persona::LinSpec;
                let specs = [
                    LinSpec { p0: l0.wq, p1: l1.wq, x_off: xin[0], y_off: ar.q, in_half: false, out_half: false },
                    LinSpec { p0: l0.wgate, p1: l1.wgate, x_off: xin[0], y_off: ar.gate, in_half: false, out_half: false },
                    LinSpec { p0: l0.wrel, p1: l1.wrel, x_off: xin[0], y_off: ar.rel, in_half: false, out_half: false },
                    LinSpec { p0: l0.wsink, p1: l1.wsink, x_off: xin[0], y_off: ar.sink, in_half: false, out_half: false },
                    LinSpec { p0: l0.wk, p1: l1.wk, x_off: xin[1], y_off: ar.k, in_half: false, out_half: false },
                    LinSpec { p0: l0.wv, p1: l1.wv, x_off: xin[2], y_off: ar.v, in_half: false, out_half: false },
                ];
                p.encode_lin(self, e, 1, ar.plora_tmp, &specs);
            }
        }
        // ---- attention (split-K) with the split combine + output gate fused into the last split per kv group
        let (kb, vb, kcap) = self.kv_slot(slot);
        let tau = if l.swa { 1.0 } else { 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln() };
        let base = AttnArgs {
            pos: pos as u32, cap: kcap, k_base: kb, v_base: vb, cs_off: cs_slot,
            q_off: ar.q, k_off: ar.k, v_off: ar.v, r_off: ar.rel, sink_off: ar.sink,
            kdyn_off: if l.swa { -1 } else { ar.kdyn as i32 }, vdyn_off: if l.swa { -1 } else { ar.vdyn as i32 }, part_off: ar.part,
            kconv_w: l.k_conv, vconv_w: l.v_conv, qclip_w: l.q_clip, relclip_w: l.rel_clip, relbias_w: l.rel_bias, tau,
            ctr: 0, gate_off: ar.gate, out_off: ar.attn_g, gstr: kcap * HD as u32, istr: HD as u32, ..Default::default()
        };
        let nsplit;
        if self.tier_on() {
            // disk tier: the keys older than the hot ring come from the file (staged in chunks, each its own dispatch writing
            // its share of the split partials); the hot ring is one more dispatch and also stores this token's K/V
            let t = self.tier.as_ref().unwrap();
            let exec = self.done.get() - 1;
            let x = t.execs.borrow()[exec];
            let chunks: Vec<(usize, Chunk)> = t.plan.borrow().iter().cloned().enumerate().filter(|(_, c)| c.exec == exec).collect();
            for (k, c) in chunks {
                self.tier_load(cx, k);
                let e = &cx.e;
                let off = ((t.half.get() * (t.stg.borrow().length() / 2) + c.off) / 2) as u32;       // in fp16 elements
                let a = AttnArgs { nkeys: (c.c1 - c.c0) as u32, first_pos: c.c0 as u32, ring: 0, idx0: c.c0 as u32, k_base: off, v_base: off + (NKV * HD) as u32,
                                   gstr: HD as u32, istr: (2 * NKV * HD) as u32, kps: c.kps as u32, nsplit: x.nsplit as u32, sp0: c.sp0 as u32, noown: 1, pad: 1, ..base };
                e.buf(&t.stg.borrow(), 0, 3);
                self.go(e, C_ATTN, "k_attn", &a, (c.ns, NKV, 1), 128);
            }
            let e = &cx.e;
            let a = AttnArgs { nkeys: (pos + 1 - x.b) as u32, first_pos: x.b as u32, ring: 1, kps: x.kps as u32, nsplit: x.nsplit as u32, sp0: x.sp0 as u32, pad: 1, ..base };
            self.bind_kv(e, l.swa);
            self.go(e, C_ATTN, "k_attn", &a, (x.ns, NKV, 1), 128);
            let total = x.nsplit;
            nsplit = total;
        } else if let (false, Some(pr)) = (l.swa, self.prune.borrow().as_ref()) {
            // dev: far keys from the selection, recent keys from the cache
            let fi = self.slot_kind[slot].1;
            let spl = |nk: usize| { let kps = KPS_CHUNK * nk.div_ceil(KPS_CHUNK * Self::split_target()); (kps, nk.div_ceil(kps)) };
            let nb = if pr.use_sum { pr.rows } else { pr.rows - 1 };
            let ((k1, n1), (k2, n2)) = (if nb > 0 { spl(nb) } else { (32, 0) }, spl(pos + 1 - pr.r0));
            if nb > 0 {
                let kb2 = (fi * 2 * NKV * pr.rows * HD) as u32;
                let a = AttnArgs { nkeys: nb as u32, first_pos: 0, ring: 0, cap: pr.rows as u32, k_base: kb2, v_base: kb2 + (NKV * pr.rows * HD) as u32,
                                   gstr: (pr.rows * HD) as u32, kps: k1 as u32, nsplit: (n1 + n2) as u32, sp0: 0, noown: 1, pad: 1,
                                   lastbias: if pr.use_sum { pr.lastbias } else { 0.0 }, ..base };
                e.buf(&pr.bag, 0, 3);
                self.go(e, C_ATTN, "k_attn", &a, (n1, NKV, 1), 128);
            }
            let a = AttnArgs { nkeys: (pos + 1 - pr.r0) as u32, first_pos: pr.r0 as u32, ring: 0, kps: k2 as u32, nsplit: (n1 + n2) as u32, sp0: n1 as u32, pad: 1, ..base };
            self.bind_kv(e, false);
            self.go(e, C_ATTN, "k_attn", &a, (n2, NKV, 1), 128);
            nsplit = n1 + n2;
        } else {
            // ---- attention (split-K) with the split combine + output gate fused into the last split per kv group
            self.bind_kv(e, l.swa);
            let nkeys = if l.swa { (pos + 1).min(EXT) } else { pos + 1 };
            let kps = Self::split_kps(nkeys);
            nsplit = nkeys.div_ceil(kps);
            let aa = AttnArgs { nkeys: nkeys as u32, first_pos: (pos + 1 - nkeys) as u32, ring: l.swa as u32, kps: kps as u32, nsplit: nsplit as u32,
                                pad: self.sep_comb as u32, ..base };
            self.go(e, C_ATTN, "k_attn", &aa, (nsplit, NKV, 1), 128);
        }
        let e = &cx.e;
        if self.sep_comb || self.tier_on() || self.prune.borrow().is_some() {
            let ca = CombineArgs { part_off: ar.part, nsplit: nsplit as u32, gate_off: ar.gate, out_off: ar.attn_g };
            self.go(e, C_COMB, "k_attn_combine", &ca, (NH, 1, 1), 128);
        }
        // ---- output projection + post-conv (+ residual unless this layer starts a new block)
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone(); live.push(cur); live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        let wo_lora = self.persona.borrow().as_ref().is_some_and(|p| p.has_attn_lora());
        if wo_lora {
            let so = Self::seg(&l.wo, ar.attn_g, ar.plora_wo);
            self.mv(e, C_WO, &[so]);
            if let Some(p) = self.persona.borrow().as_ref() {
                let (l0, l1) = (&p.ad0.layers[ip], &p.ad1.layers[ip]);
                let sp = [crate::persona::LinSpec { p0: l0.wo, p1: l1.wo, x_off: ar.attn_g, y_off: ar.plora_wo, in_half: false, out_half: false }];
                p.encode_lin(self, e, 1, ar.plora_tmp, &sp);
            }
            let pc = crate::persona::PostConvDecArgs {
                y_off: ar.plora_wo, out_off: Arena::vec(mid),
                cs_off: cs_slot + (2 * NKV * HD * 3) as u32, convw_off: l.attn_post_conv,
                res_off: if block_start { -1 } else { Arena::vec(cur) as i32 },
                pad0: 0, pad1: 0, pad2: 0,
            };
            self.go(e, C_WO, "k_postconv_dec", &pc, (E / 256, 1, 1), 256);
        } else {
            let mut so = Self::seg(&l.wo, ar.attn_g, Arena::vec(mid));
            so.epi = 1; so.res_off = if block_start { -1 } else { Arena::vec(cur) as i32 };
            so.cs_off = cs_slot + (2 * NKV * HD * 3) as u32; so.convw_off = l.attn_post_conv;
            self.mv(e, C_WO, &[so]);
        }
        if block_start { blocks.push(cur); }
        // ---- FFN input: depth mix (+ control) -> normalized
        let mut st = blocks.clone(); st.push(mid);
        let x_off = if let Some(lw) = ctl {
            let mut jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[]);
            jf.ncopy[0][0] = ar.cat[3] as i32;
            self.mix(e, C_MIXF, &[jf]);
            self.ctrl_dec(e, &[CtrlJob { u_off: ar.fin, m_off: ar.msg[3], d_off: lw.down[3], out_off: ar.ctrlg[3], gain_off: lw.gain[3],
                                         forget_off: lw.forget[3], res_out: ar.finc, ss_off: ar.ssp[3], norm_w: l.ffn_norm as i32, ctr: 11 }]);
            ar.finc
        } else {
            self.mix(e, C_MIXF, &[self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[l.ffn_norm as i32])]);
            ar.fin
        };
        // ---- router with fused top-k (last threadgroup)
        let sel = ar.sel_log + ((self.done.get() - 1) * 16) as u32;
        let rpost = MvArgs { post: (!self.sep_topk) as u32, ctr: 12, bias_off: l.exp_bias, sel_off: sel, wscale: self.wscale, ..Default::default() };
        self.mv_post(e, C_ROUTER, &[Self::seg_pb(l.router, NEXP as u32, E as u32, x_off, ar.rlog)], rpost);
        let mut live: Vec<usize> = blocks.clone(); live.push(mid); live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        let topk_args = MoeArgs { logits_off: ar.rlog, bias_off: l.exp_bias, sel_off: sel, wscale: self.wscale, ..Default::default() };
        if self.sep_topk { self.go(e, C_ROUTER, "k_topk", &topk_args, (1, 1, 1), 32); }
        let ma = MoeArgs {
            logits_off: ar.rlog, bias_off: l.exp_bias, sel_off: sel, x_off,
            norm_off: -1, ss_off: -1, ss_n: 0, eps: self.eps,
            gu_lo: l.gu.off as u32, gu_hi: (l.gu.off >> 32) as u32, gu_expert_bytes: l.gu.expert_bytes as u32, gu_row_bytes: l.gu.row_bytes,
            act_off: ar.act, wscale: self.wscale, beta: self.situ_beta, lbeta: self.situ_lbeta,
            dn_lo: l.dn.off as u32, dn_hi: (l.dn.off >> 32) as u32, dn_expert_bytes: l.dn.expert_bytes as u32, dn_row_bytes: l.dn.row_bytes,
            dn_type: l.dn.ty, out_off: Arena::vec(out), res_off: Arena::vec(mid) as i32, cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
            convw_off: l.ffn_post_conv, gu_type: l.gu.ty, gu_scale: l.gu_scale, dn_scale: l.dn_scale,
        };
        // ---- experts
        let moe_lora = self.persona.borrow().as_ref().is_some_and(|p| p.has_moe_lora());
        if moe_lora {
            let p_ref = self.persona.borrow();
            let p = p_ref.as_ref().unwrap();
            p.encode_moe_a_dec(self, e, ip, false, sel, x_off, ar.plora_tmp);
            let la_gu = p.moe_b_args(ip, false, ar.plora_tmp);
            e.pso(&self.gpu.pso("k_moe_gu_lora"));
            e.bytes(&ma, 5);
            e.bytes(&la_gu, 8);
            e.dispatch((FF / 4, TOPK, 1), 128);
            e.barrier();

            p.encode_moe_a_dec(self, e, ip, true, sel, ar.act, ar.plora_tmp);
            let la_dn = p.moe_b_args(ip, true, ar.plora_tmp);
            e.pso(&self.gpu.pso("k_moe_down_lora"));
            e.bytes(&ma, 5);
            e.bytes(&la_dn, 8);
            e.dispatch((E / 4, 1, 1), 64);
            e.barrier();
        } else {
            self.go(e, C_GU, "k_moe_gu", &ma, (FF / 4, TOPK, 1), 128);
            self.go(e, C_DOWN, "k_moe_down", &ma, (E / 4, 1, 1), 64);
        }
        self.last_out.set(out); self.last_mid.set(mid); self.probe.set(Arena::vec(out));
        out
    }

    /// GEMMs for other models sharing the engine's kernels (the vision encoder): Y[t][rows] = X[t][k] . W[rows][k]^T over
    /// whatever buffers are bound at 0 (weights) and 2 (activations); segs: (weight byte offset, ggml type, rows, k,
    /// input offset, output offset), offsets into the activations in floats, row stride of the output = rows
    pub fn gemm_ext(&self, e: &Enc, segs: &[(u64, u32, u32, u32, u32, u32)], t: usize) {
        let gs: Vec<GSeg> = segs.iter().map(|&(off, ty, rows, k, i, o)| {
            let (bs, be) = type_block(ty);
            GSeg { w_lo: off as u32, w_hi: (off >> 32) as u32, row_bytes: k / be as u32 * bs as u32, wtype: ty, nrows: rows, k, in_off: i, out_off: o, ldo: rows, ..Default::default() }
        }).collect();
        self.gemm(e, 31, &gs, t);
    }

    // ======================================================================== batched prefill
    fn gemm(&self, e: &Enc, cls: u32, segs: &[GSeg], t: usize) {
        let mut a = GemmArgs { nseg: segs.len() as u32, t: t as u32, ..Default::default() };
        let mut tiles = 0u32;
        for (i, sg) in segs.iter().enumerate() { a.seg[i] = *sg; a.seg[i].tile_start = tiles; tiles += sg.nrows.div_ceil(64); }
        let (name, tn, nth) = if self.tensor { ("k_gemm_t", 32, 128) } else {
            match self.gemm_v { 1 => ("k_gemm", 32, 128), 2 => ("k_gemm2", 32, 128), 3 => ("k_gemm3", 64, 128), 4 => ("k_gemm4", 128, 256), _ => ("k_gemm5", 64, 128) } };
        self.go(e, cls, name, &a, (tiles as usize, t.div_ceil(tn), 1), nth);
    }
    /// batched loop controllers as GEMMs: g = D.[u^;m^] (split-input GEMM over the mix kernel's normalized copies),
    /// gain/forget pre-activations = G.g, F.g (K=64 GEMM), then a fused apply + RMSNorm per token
    /// jobs: (controller index c, loop weights, u_off, m_off, out_off, norm weight)
    /// fp16 path: the mix kernels already wrote [u^ | m^] as half into cath; `hout[i]` receives job i's output as half
    /// (`nof32[i]`: only as half)
    fn ctrl_b(&self, e: &Enc, lw: &LoopW, jobs: &[(usize, u32, u32, u32, u32)], t: usize, hout: &[(u32, bool)]) {
        let b = self.ba.get();
        let pb = |off: u32, rows: u32, k: u32, in_off: u32, in2: u32, out: u32| GSeg {
            w_lo: off, w_hi: 0, row_bytes: k * 2, wtype: T_BF16, nrows: rows, k, in_off, out_off: out, ldo: rows, wsrc: 1, in2, ..Default::default() };
        if self.hgemm {
            let down: Vec<HSeg> = jobs.iter().map(|&(c, _, _, _, _)| {
                let mut s = Self::hseg_pb(lw.down[c], 64, (2 * E) as u32, b.cath[c], b.gh[c]);
                s.hout = 1;
                s
            }).collect();
            self.gemm_h(e, C_CTRLD, &down, t);
            // gain/forget GEMM with the apply fused into its epilogue: raw (un-normalized) outputs land in gain_o
            let mut ga = CtrlGfArgs { t: t as u32, njobs: jobs.len() as u32, ..Default::default() };
            for (i, &(c, u, m, _, _)) in jobs.iter().enumerate() {
                ga.job[i] = CtrlGfJob { gain_w: lw.gain[c], forget_w: lw.forget[c], gh_off: b.gh[c], u_off: u, m_off: m, raw_off: b.gain_o[c], pad: [0; 2] };
            }
            if t <= 8 && self.small_t.get() { self.go(e, C_CTRLA, "k_ctrl_gf_verify", &ga, (E / 32, jobs.len(), 1), 256); }   // no tensor ops: any layout
            else if t > 64 { self.go(e, C_CTRLA, if self.is_pair() { "k_ctrl_gf_p" } else { "k_ctrl_gf" }, &ga, (t.div_ceil(128), jobs.len() * (E / 32), 1), 256); }
            else { self.go(e, C_CTRLA, if self.is_pair() { "k_ctrl_gf4_p" } else { "k_ctrl_gf4" }, &ga, (1, jobs.len() * (E / 32), 1), 128); }
        } else {
            let down: Vec<GSeg> = jobs.iter().map(|&(c, _, _, _, _)| pb(lw.down[c], 64, (2 * E) as u32, b.cat_u[c], b.cat_m[c], b.ctrlg[c])).collect();
            self.gemm(e, C_CTRLD, &down, t);
            let mut gf = Vec::new();
            for &(c, _, _, _, _) in jobs {
                gf.push(pb(lw.gain[c], E as u32, 64, b.ctrlg[c], 0, b.gain_o[c]));
                gf.push(pb(lw.forget[c], E as u32, 64, b.ctrlg[c], 0, b.forget_o[c]));
            }
            self.gemm(e, C_CTRLA, &gf, t);
        }
        let mut a = CtrlBArgs { n: jobs.len() as u32, ..Default::default() };
        for (i, &(c, u, m, out, nw)) in jobs.iter().enumerate() {
            let (h, nof) = hout.get(i).map(|&(h, n)| (h as i32, n as u32)).unwrap_or((-1, 0));
            a.job[i] = if self.hgemm { CtrlBJob { u_off: b.gain_o[c], m_off: u32::MAX, g_off: 0, f_off: 0, out_off: out, norm_w: nw, h_off: h, nof32: nof } }
                       else { CtrlBJob { u_off: u, m_off: m, g_off: b.gain_o[c], f_off: b.forget_o[c], out_off: out, norm_w: nw, h_off: h, nof32: nof } };
        }
        self.go(e, C_CTRLN, "k_ctrl_apply_b", &a, (t, jobs.len(), 1), 256);
    }

    /// f32 [rows][k] (row stride src_stride, optional row gather) -> half [rows][dst_stride] at dst
    #[allow(clippy::too_many_arguments)]
    fn tohalf(&self, e: &Enc, cls: u32, src: u32, src_stride: usize, dst: u32, dst_stride: usize, k: usize, rows: usize, perm: Option<u32>) {
        self.tohalf_x(e, cls, src, src_stride, dst, dst_stride, k, rows, perm, false)
    }
    /// `half_src`: the source is already half (row stride in halves): a plain (gathered) copy
    #[allow(clippy::too_many_arguments)]
    fn tohalf_x(&self, e: &Enc, cls: u32, src: u32, src_stride: usize, dst: u32, dst_stride: usize, k: usize, rows: usize, perm: Option<u32>, half_src: bool) {
        let a = ToHalfArgs { src_off: src, dst_off: dst, k: k as u32, rows: rows as u32, perm_off: perm.unwrap_or(0), gather: perm.is_some() as u32 | (half_src as u32) << 1,
                             src_stride: src_stride as u32, dst_stride: dst_stride as u32 };
        if self.skip.get() & (1 << cls) != 0 { return; }
        e.pso(&self.gpu.pso("k_tohalf")); e.bytes(&a, 5); e.dispatch((k.div_ceil(1024), rows, 1), 256);
    }
    /// fp16-activation tensor GEMM over segments (weight, wsrc, half input, output, ldo); barrier after
    fn gemm_h(&self, e: &Enc, cls: u32, segs: &[HSeg], t: usize) {
        self.gemm_h_sk(e, cls, segs, t, 1);
    }
    fn gemm_h_sk(&self, e: &Enc, cls: u32, segs: &[HSeg], t: usize, nsplit: u32) {
        if t <= 8 && self.small_t.get() && !segs.is_empty() {
            if self.skip.get() & (1 << cls) != 0 { return; }
            let total_rows: u32 = segs.iter().map(|s| s.nrows).sum();
            let all_bf16 = segs.iter().all(|s| s.wtype == T_BF16);
            // 1. Small-N BF16 (router N=128, ctrl_down N=64*3): use 4-row/TG matvec to saturate all GPU cores!
            if all_bf16 && total_rows <= 256 {
                let mut a = GemmHArgs { nseg: segs.len() as u32, t: t as u32, ..Default::default() };
                let mut tiles = 0u32;
                for (i, sg) in segs.iter().enumerate() {
                    a.seg[i] = *sg;
                    a.seg[i].tile_start = tiles;
                    tiles += sg.nrows.div_ceil(4);
                }
                e.pso(&self.gpu.pso(if t <= 4 { "k_mv_t_bf16_4" } else { "k_mv_t_bf16_8" }));
                e.bytes(&a, 5);
                e.dispatch((tiles as usize, 1, 1), 128);
                e.barrier();
                return;
            }
            // 2. Single-segment Q6_K (lm_head, nsplit==1): unified FP32 dot across ALL T=1..8 -> 0.000000 bit-exact invariance!
            if nsplit == 1 && segs.len() == 1 && segs[0].wtype == T_Q6_K {
                let mut a = GemmHArgs { nseg: 1, t: t as u32, ..Default::default() };
                a.seg[0] = segs[0];
                a.seg[0].tile_start = 0;
                e.pso(&self.gpu.pso(if t <= 4 { "k_mv_t_q6k_4" } else { "k_mv_t_q6k_8" }));
                e.bytes(&a, 5);
                e.dispatch((segs[0].nrows.div_ceil(4) as usize, 1, 1), 128);
                e.barrier();
                return;
            }
            // 3. Large-N QKV / WO (ALL T in 1..8): double-buffered 4-lane coalesced BK=64 Tensor-Core GEMM (0.000000 invariant!)
            let sp = nsplit.clamp(1, 4);
            let mut a = GemmHArgs { nseg: segs.len() as u32, t: t as u32, pad: [sp, 0], ..Default::default() };
            let mut tiles = 0u32;
            for (i, sg) in segs.iter().enumerate() {
                a.seg[i] = *sg;
                a.seg[i].tile_start = tiles;
                tiles += sg.nrows.div_ceil(16);
            }
            e.pso(&self.gpu.pso("k_gemm_tc16_bk64_4l"));
            e.bytes(&a, 5);
            e.dispatch((sp as usize, tiles as usize, 1), 32);
            e.barrier();
            return;
        }
        let mut a = GemmHArgs { nseg: segs.len() as u32, t: t as u32, ..Default::default() };
        let mut tiles = 0u32;
        for (i, sg) in segs.iter().enumerate() { a.seg[i] = *sg; a.seg[i].tile_start = tiles; tiles += sg.nrows.div_ceil(64); }
        if t > 64 { self.go(e, cls, if self.is_pair() { "k_gemm_sg8_p" } else { "k_gemm_sg8" }, &a, (t.div_ceil(128), tiles as usize, 1), 256); }
        else { self.go(e, cls, if self.is_pair() { "k_gemm_sg4_p" } else { "k_gemm_sg4" }, &a, (1, tiles as usize, 1), 128); }
    }
    pub(crate) fn hseg(w: &QW, xh: u32, out: u32) -> HSeg {
        HSeg { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, row_bytes: w.row_bytes, wtype: w.ty, nrows: w.rows, k: w.k, xh_off: xh, out_off: out, ldo: w.rows, ..Default::default() }
    }
    pub(crate) fn hseg_pb(off: u32, rows: u32, k: u32, xh: u32, out: u32) -> HSeg {
        HSeg { w_lo: off, w_hi: 0, row_bytes: k * 2, wtype: T_BF16, nrows: rows, k, xh_off: xh, out_off: out, ldo: rows, wsrc: 1, ..Default::default() }
    }

    fn gseg(w: &QW, in_off: u32, out_off: u32) -> GSeg {
        GSeg { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, row_bytes: w.row_bytes, wtype: w.ty, nrows: w.rows, k: w.k,
               in_off, out_off, ldo: w.rows, ..Default::default() }
    }

    /// Encode prefill of `t` tokens (toks[p0..p0+t]) as one batch. Optionally computes logits/argmax for the last token.
    pub fn encode_prefill(&self, cb: &CmdBuf, p0: usize, t: usize, logits: bool, argmax: bool) {
        self.encode_prefill_with_taps(cb, p0, t, logits, argmax, None);
    }

    /// Encode prefill of `t` tokens, optionally capturing the 4 DSpark target visits `(5, 23, 41, 48)` into
    /// `taps_buf` (`[4][tap_stride][E]` fp16, where `tap_stride >= t`).
    pub fn encode_prefill_with_taps(
        &self,
        cb: &CmdBuf,
        p0: usize,
        t: usize,
        logits: bool,
        argmax: bool,
        taps_buf: Option<(&Buf, usize)>,
    ) {
        assert!(t >= 1 && t <= self.chunk && p0 + t <= self.kv_capacity(), "K/V capacity: call reserve() first");
        assert!(t <= self.ba.get().cap, "batch arena: call ensure_batch() first");
        let e = Enc::new(cb);
        self.bind(&e);
        if let Some((tb, _)) = taps_buf {
            e.buf(tb, 0, 9);
        }
        let b = self.ba.get();
        let ea = EmbedArgs { emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32, row_bytes: self.tok_embd.row_bytes,
                             norm_off: self.tok_norm, out0: b.vec(0), out1: b.vec(0), tok_index: p0 as u32, eps: self.eps };
        self.go(&e, C_EMBED, "k_embed", &ea, (t, 1, 1), 256);
        let cap_tap = |e: &Enc, src_off: u32, tap_idx: u32| {
            if let Some((tb, tap_stride)) = taps_buf {
                e.buf(tb, 0, 9);
                let tc = TapCaptureArgs { src_off, tap_idx, t: t as u32, stride: tap_stride as u32 };
                self.go(e, C_EMBED, "k_tap_capture_f16", &tc, (E.div_ceil(256), t, 1), 256);
            }
        };
        let mut trim = [0usize; N_PHYS];
        if taps_buf.is_none() && self.hgemm && self.tail.get() && t > 16 { trim[N_PHYS - 1] = t - 8; }
        let mut va = VecAlloc { next: 1, n: B_NVEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        self.done.set(0);
        for ip in 0..LOOP_START {
            if ip == 5 { cap_tap(&e, b.vec(cur), 0); } // visit 5
            cur = self.layer_b(&e, p0, t, ip, ip, cur, &mut blocks, None, &mut va, &[], trim[ip]);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let skip_p0 = self.skip_pass0.get();
        let mut bank = (0usize, 0usize);
        let n_pass = if skip_p0 { N_PASS } else { self.n_pass_override.get().clamp(1, N_PASS) };
        let start_pass = if skip_p0 {
            if self.ws_p0_bridge_active() {
                let mut live = prelude_blocks.clone();
                live.push(prelude);
                let p0_b0 = va.alloc(&live);
                live.push(p0_b0);
                let p0_b1 = va.alloc(&live);
                self.encode_p0_bridge(&e, t, b.vec(prelude), b.vec(p0_b0), b.vec(p0_b1));
                bank = (p0_b0, p0_b1);
            } else {
                bank = (prelude, prelude);
            }
            1usize
        } else {
            0usize
        };
        for pass in start_pass..n_pass {
            if pass > 0 { cur = prelude; blocks = prelude_blocks.clone(); }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = { let mut p = vec![prelude]; if pass > 0 { p.push(bank.0); p.push(bank.1); } p };
            for ip in LOOP_START..LOOP_END {
                if pass == 1 && ip == 11 { cap_tap(&e, b.vec(cur), 1); } // visit 23
                if pass == 2 && ip == 17 { cap_tap(&e, b.vec(cur), 2); } // visit 41
                cur = self.layer_b(&e, p0, t, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned, 0);
            }
            bank = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
        }
        for ip in LOOP_END..N_PHYS { cur = self.layer_b(&e, p0, t, ip, ip, cur, &mut blocks, None, &mut va, &[], trim[ip]); }
        if taps_buf.is_some() {
            // Compute final AttnRes + output_norm for ALL t tokens into b.inp[0] and capture visit 48!
            let mut st_all: Vec<u32> = blocks.iter().map(|&v| b.vec(v)).collect();
            st_all.push(b.vec(cur));
            let ja = self.mix_job_off(&st_all, self.output_res_query as i32, 1, &[b.inp[0]], &[self.output_norm as i32], E as u32);
            self.mix_t(&e, C_OMIX, &[ja], t);
            cap_tap(&e, b.inp[0], 3); // visit 48
        }
        if logits {
            let ar = self.ar;
            let last = ((t - 1) * E) as u32;
            let fout_off = if taps_buf.is_some() {
                b.inp[0] + last
            } else {
                let mut st: Vec<u32> = blocks.iter().map(|&v| b.vec(v) + last).collect();
                st.push(b.vec(cur) + last);
                let j = self.mix_job_off(&st, self.output_res_query as i32, 1, &[ar.fout], &[self.output_norm as i32], 0);
                self.mix(&e, C_OMIX, &[j]);
                ar.fout
            };
            self.mv(&e, C_LMHEAD, &[Self::seg(&self.output, fout_off, ar.logits)]);
            if argmax {
                let nparts = 128u32;
                let am = ArgmaxArgs { logits_off: ar.logits, n: self.n_vocab as u32, part_off: ar.amax, nparts, out_index: (p0 + t) as u32, pad: [0; 3] };
                self.go(&e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
                self.go(&e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
            }
        }
        e.end();
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_b(&self, e: &Enc, p0: usize, t: usize, slot: usize, ip: usize, cur: usize, blocks: &mut Vec<usize>,
               msg: Option<(usize, usize)>, va: &mut VecAlloc, pinned: &[usize], ts: usize) -> usize {
        if self.done.get() >= self.stop.get() { return cur; }
        self.done.set(self.done.get() + 1);
        let l = &self.layers[ip];
        let b = self.ba.get();
        let vo = |i: usize| b.vec(i);
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = (slot * NCH * 3) as u32;
        let tt = t as u32;
        let es = E as u32;
        let hatt = self.hgemm;      // fp16 path: k_attn_h, half q / gate, router on the fp16 FFN input
        let (qgh, rth) = (hatt, hatt);
        // the query side (queries, attention, output projection, FFN) covers rows [ts, t); the key side always all rows
        assert!(ts == 0 || (ctl.is_none() && hatt));
        let n = t - ts;
        let nn_ = n as u32;
        let sh = |off: u32, dim: usize| off + (ts * dim) as u32;
        // ---- attention inputs
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st: Vec<u32> = blocks.iter().map(|&v| vo(v)).collect(); st.push(vo(cur));
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            let mut ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &[], es);
            let mut jm = self.mix_job_off(&[vo(b0), vo(b1)], lw.msg_query as i32, 4, &b.msg, &[], es);
            if self.hgemm {
                // normalized copies straight into the controllers' fp16 inputs [u^ | m^]
                if l.swa { ja.hcopy[0] = [b.cath[0] as i32, b.cath[1] as i32, b.cath[2] as i32]; }
                else { for j in 0..3 { ja.hcopy[j][0] = b.cath[j] as i32; } }
                for j in 0..4 { jm.hcopy[j][0] = (b.cath[j] + (E / 2) as u32) as i32; }
            } else {
                if l.swa { ja.ncopy[0] = [b.cat_u[0] as i32, b.cat_u[1] as i32, b.cat_u[2] as i32]; }
                else { for j in 0..3 { ja.ncopy[j][0] = b.cat_u[j] as i32; } }
                for j in 0..4 { jm.ncopy[j][0] = b.cat_m[j] as i32; }
            }
            self.mix_t(e, C_MIXA, &[ja, jm], t);
            let jobs: Vec<(usize, u32, u32, u32, u32)> = (0..3).map(|j| (j, if l.swa { b.inp[0] } else { b.inp[j] }, b.msg[j], b.cin[j], norms[j] as u32)).collect();
            let ho: Vec<(u32, bool)> = if self.hgemm { (0..3).map(|j| (b.xh[j], true)).collect() } else { vec![] };
            self.ctrl_b(e, lw, &jobs, t, &ho);
            xin = b.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            let mut ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &nn, es);
            if self.hgemm { for q in 0..nq as usize { ja.hout[q] = b.xh[q] as i32; } ja.nof32 = 0xF; }
            self.mix_t(e, C_MIXA, &[ja], t);
            xin = if l.swa { [b.inp[0]; 3] } else { [b.inp[0], b.inp[1], b.inp[2]] };
        }
        // ---- projections (one batched GEMM over all segments)
        let mut segs = vec![Self::gseg(&l.wq, xin[0], b.q), Self::gseg(&l.wgate, xin[0], b.gate), Self::gseg(&l.wrel, xin[0], b.rel),
                            Self::gseg(&l.wsink, xin[0], b.sink), Self::gseg(&l.wk, xin[1], b.k), Self::gseg(&l.wv, xin[2], b.v)];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) { segs.push(Self::gseg(kp, xin[1], b.kdyn)); segs.push(Self::gseg(vp, xin[2], b.vdyn)); }
        if self.hgemm {
            // the fp16 inputs b.xh[..] were written by the mix / controller kernels: one shared input in an uncontrolled
            // sliding-window layer, separate q / k / v inputs otherwise
            let xi: [usize; 3] = if ctl.is_some() || !l.swa { [0, 1, 2] } else { [0, 0, 0] };
            let mut hq = vec![Self::hseg(&l.wq, b.xh[xi[0]], b.q), Self::hseg(&l.wgate, b.xh[xi[0]], b.gate), Self::hseg(&l.wrel, b.xh[xi[0]], b.rel),
                              Self::hseg(&l.wsink, b.xh[xi[0]], b.sink)];
            // q and the output gate are only read once more (K/V prep, attention epilogue): write them as half
            if hatt && qgh { hq[0].hout = 1; hq[1].hout = 1; }
            let mut hs = vec![Self::hseg(&l.wk, b.xh[xi[1]], b.k), Self::hseg(&l.wv, b.xh[xi[2]], b.v)];
            if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) { hs.push(Self::hseg(kp, b.xh[xi[1]], b.kdyn)); hs.push(Self::hseg(vp, b.xh[xi[2]], b.vdyn)); }
            if ts == 0 { hq.extend_from_slice(&hs); self.gemm_h(e, C_QKV, &hq, t); }
            else {
                // query-side projections for the tail rows only (the two GEMMs are independent)
                for sg in hq.iter_mut() { sg.xh_off = sh(sg.xh_off, E / 2); sg.out_off = sh(sg.out_off, sg.nrows as usize / (1 + sg.hout as usize)); }
                self.gemm_h(e, C_QKV, &hs, t);
                self.gemm_h(e, C_QKV, &hq, n);
            }
            if let Some(p) = self.persona.borrow().as_ref() {
                if p.has_attn_lora() {
                    let (l0, l1) = (&p.ad0.layers[ip], &p.ad1.layers[ip]);
                    use crate::persona::LinSpec;
                    let qh = hatt && qgh;
                    if ts == 0 {
                        let specs = [
                            LinSpec { p0: l0.wq, p1: l1.wq, x_off: b.xh[xi[0]], y_off: b.q, in_half: true, out_half: qh },
                            LinSpec { p0: l0.wgate, p1: l1.wgate, x_off: b.xh[xi[0]], y_off: b.gate, in_half: true, out_half: qh },
                            LinSpec { p0: l0.wrel, p1: l1.wrel, x_off: b.xh[xi[0]], y_off: b.rel, in_half: true, out_half: false },
                            LinSpec { p0: l0.wsink, p1: l1.wsink, x_off: b.xh[xi[0]], y_off: b.sink, in_half: true, out_half: false },
                            LinSpec { p0: l0.wk, p1: l1.wk, x_off: b.xh[xi[1]], y_off: b.k, in_half: true, out_half: false },
                            LinSpec { p0: l0.wv, p1: l1.wv, x_off: b.xh[xi[2]], y_off: b.v, in_half: true, out_half: false },
                        ];
                        p.encode_lin(self, e, t, b.plora_tmp, &specs);
                    } else {
                        let kv_specs = [
                            LinSpec { p0: l0.wk, p1: l1.wk, x_off: b.xh[xi[1]], y_off: b.k, in_half: true, out_half: false },
                            LinSpec { p0: l0.wv, p1: l1.wv, x_off: b.xh[xi[2]], y_off: b.v, in_half: true, out_half: false },
                        ];
                        p.encode_lin(self, e, t, b.plora_tmp, &kv_specs);
                        let q_specs = [
                            LinSpec { p0: l0.wq, p1: l1.wq, x_off: sh(b.xh[xi[0]], E / 2), y_off: sh(b.q, if qh { NH * HD / 2 } else { NH * HD }), in_half: true, out_half: qh },
                            LinSpec { p0: l0.wgate, p1: l1.wgate, x_off: sh(b.xh[xi[0]], E / 2), y_off: sh(b.gate, if qh { NH * HD / 2 } else { NH * HD }), in_half: true, out_half: qh },
                            LinSpec { p0: l0.wrel, p1: l1.wrel, x_off: sh(b.xh[xi[0]], E / 2), y_off: sh(b.rel, NH * NREL), in_half: true, out_half: false },
                            LinSpec { p0: l0.wsink, p1: l1.wsink, x_off: sh(b.xh[xi[0]], E / 2), y_off: sh(b.sink, NH), in_half: true, out_half: false },
                        ];
                        p.encode_lin(self, e, n, b.plora_tmp, &q_specs);
                    }
                }
            }
        } else {
            self.gemm(e, C_QKV, &segs, t);
        }
        // ---- K/V conv + cache write, Q/R prep
        // Sliding-window layers: the batch attends through a linear scratch [window history | batch keys] in the arena, and the
        // ring (exactly one window) only receives the last window of keys. Full layers address their cache directly.
        let (kb, vb, kcap) = self.kv_slot(slot);
        let scap = (EXT + b.cap + 2 * KGUARD) as u32;
        let (pk, pv, cap, kpos0) = if l.swa { (b.sk * (4 / self.kvb) as u32, b.sv * (4 / self.kvb) as u32, scap, p0 as i32 - (EXT + KGUARD) as i32) } else { (kb, vb, kcap, 0) };
        let kcopy = |n: usize, pos0: usize, to_ring: u32| {
            let a = KvCopyArgs { n: n as u32, pos0: pos0 as u32, ring_k: kb, ring_v: vb, cap: kcap, sk_off: b.sk, sv_off: b.sv, scap, kpos0, to_ring, pad: [0; 2] };
            e.buf(&self.kv_swa.borrow(), 0, 3);
            self.go(e, C_KVPREP, "k_kvcopy", &a, (n, NKV, 1), 32);
            e.buf(&self.act.borrow(), 0, 3);
        };
        if l.swa { if p0 > 0 { kcopy(p0.min(EXT), p0 - p0.min(EXT), 0); } e.buf(&self.act.borrow(), 0, 3); } else { self.bind_kv(e, false); }
        let ka = KvPrepArgs {
            t: tt, p0: p0 as u32, ring: 0, cap, k_base: pk, v_base: pv, cs_off: cs_slot, q_off: b.q,
            k_off: b.k, v_off: b.v, r_off: b.rel, kdyn_off: if l.swa { -1 } else { b.kdyn as i32 }, vdyn_off: if l.swa { -1 } else { b.vdyn as i32 },
            qp_off: b.qp, rp_off: b.rp, qhalf: hatt as u32 | ((hatt && qgh) as u32) << 1, kconv_w: l.k_conv, vconv_w: l.v_conv, qclip_w: l.q_clip, relclip_w: l.rel_clip,
            log_alpha: self.log_alpha, log_floor: self.log_floor, is_full: (!l.swa) as u32, kpos0,
        };
        self.go(e, C_KVPREP, "k_kvprep_b", &ka, (t, NKV, 1), 128);
        if let (false, Some((qc, ncap))) = (l.swa, self.qcap.borrow().as_ref()) {
            assert!(hatt && ts == 0 && p0 + t <= *ncap, "query capture needs the fp16 attention path, no tail trimming and room");
            let (fi, per) = (self.slot_kind[slot].1, ncap * (NH * HD / 2 + NH));
            e.buf(qc, 0, 3);
            let a = DevCopyArgs { src: b.qp, dst: (fi * per + p0 * (NH * HD / 2)) as u32, n: (t * NH * HD / 2) as u32, pad: 0 };
            self.go(e, C_KVPREP, "k_devcopy", &a, ((t * NH * HD / 2).div_ceil(1024), 1, 1), 1024);
            let a = DevCopyArgs { src: b.sink, dst: (fi * per + ncap * (NH * HD / 2) + p0 * NH) as u32, n: (t * NH) as u32, pad: 0 };
            self.go(e, C_KVPREP, "k_devcopy", &a, ((t * NH).div_ceil(1024), 1, 1), 1024);
            self.bind_kv(e, false);
        }
        if l.swa { kcopy(t.min(EXT), p0 + t - t.min(EXT), 1); }
        let su = StateArgs { x_off: b.k, ldx: (NKV * HD) as u32, cs_off: cs_slot, nch: (NKV * HD) as u32, t: tt, pad: [0; 3] };
        self.go(e, C_KVPREP, "k_state_upd", &su, (NKV * HD / 256, 1, 1), 256);
        let su = StateArgs { x_off: b.v, ldx: (NKV * HD) as u32, cs_off: cs_slot + (NKV * HD * 3) as u32, nch: (NKV * HD) as u32, t: tt, pad: [0; 3] };
        self.go(e, C_KVPREP, "k_state_upd", &su, (NKV * HD / 256, 1, 1), 256);
        // ---- attention (causal, query-tiled)
        let aa = AttnBArgs { t: tt, p0: p0 as u32, ring: 0, cap, k_base: pk, v_base: pv,
                             window: if l.swa { EXT as u32 } else { 0 }, qp_off: b.qp, rp_off: b.rp, sink_off: b.sink, gate_off: b.gate,
                             out_off: b.attn_g, relbias_w: l.rel_bias, ghalf: 0, kpos0, pad: 0 };
        if hatt {
            let ah = AttnBArgs { t: nn_, p0: (p0 + ts) as u32, qp_off: sh(b.qp, NH * HD / 2), rp_off: sh(b.rp, NH * NREL), sink_off: sh(b.sink, NH),
                                 gate_off: sh(b.gate, if qgh { NH * HD / 2 } else { NH * HD }), out_off: sh(b.agh, NH * HD / 2), ghalf: qgh as u32, ..aa };
            self.go(e, C_ATTN, if self.is_pair() { "k_attn_h_p" } else { "k_attn_h" }, &ah, (n.div_ceil(32), NH, 1), 256);
        }
        else if self.tensor { self.go(e, C_ATTN, "k_attn_bt", &aa, (t.div_ceil(32), NH, 1), 256); }
        else if std::env::var("INK_OLD_ATTN").is_ok() { self.go(e, C_ATTN, "k_attn_b", &aa, (t.div_ceil(8), NKV, 1), 128); }
        else { self.go(e, C_ATTN, "k_attn_bs", &aa, (t.div_ceil(16), NKV, 1), 192); }
        // ---- output projection + post-conv (+ residual)
        if self.hgemm {
            if !hatt { self.tohalf(e, C_WO, b.attn_g, NH * HD, b.agh, NH * HD, NH * HD, t, None); e.barrier(); }
            self.gemm_h(e, C_WO, &[Self::hseg(&l.wo, sh(b.agh, NH * HD / 2), sh(b.wo_y, E))], n);
            if let Some(p) = self.persona.borrow().as_ref() {
                if p.has_attn_lora() {
                    let (l0, l1) = (&p.ad0.layers[ip], &p.ad1.layers[ip]);
                    let sp = [crate::persona::LinSpec { p0: l0.wo, p1: l1.wo, x_off: sh(b.agh, NH * HD / 2), y_off: sh(b.wo_y, E), in_half: true, out_half: false }];
                    p.encode_lin(self, e, n, b.plora_tmp, &sp);
                }
            }
        } else {
            self.gemm(e, C_WO, &[Self::gseg(&l.wo, b.attn_g, b.wo_y)], t);
        }
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone(); live.push(cur); live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        // (tail mode: the first 3 tail rows see the conv state instead of their real predecessors; they are never used)
        let cv = ConvBArgs { y_off: sh(b.wo_y, E), ldy: es, res_off: sh(vo(cur), E), out_off: sh(vo(mid), E), cs_off: cs_slot + (2 * NKV * HD * 3) as u32,
                             convw_off: l.attn_post_conv, has_res: (!block_start) as u32, pad: 0 };
        self.go(e, C_WOPOST, "k_postconv_b", &cv, (E / 256, n, 1), 256);
        let su = StateArgs { x_off: b.wo_y, ldx: es, cs_off: cs_slot + (2 * NKV * HD * 3) as u32, nch: es, t: tt, pad: [0; 3] };
        self.go(e, C_WOPOST, "k_state_upd", &su, (E / 256, 1, 1), 256);
        if block_start { blocks.push(cur); }
        // ---- FFN input
        let mut st: Vec<u32> = blocks.iter().map(|&v| sh(vo(v), E)).collect(); st.push(sh(vo(mid), E));
        let x = if let Some(lw) = ctl {
            let mut jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[b.fin], &[], es);
            if self.hgemm { jf.hcopy[0][0] = b.cath[3] as i32; } else { jf.ncopy[0][0] = b.cat_u[3] as i32; }
            self.mix_t(e, C_MIXF, &[jf], t);
            let ho: Vec<(u32, bool)> = if self.hgemm { vec![(b.fh, rth)] } else { vec![] };
            self.ctrl_b(e, lw, &[(3, b.fin, b.msg[3], b.finc, l.ffn_norm)], t, &ho);
            b.finc
        } else {
            let mut jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[sh(b.fin, E)], &[l.ffn_norm as i32], es);
            if self.hgemm { jf.hout[0] = sh(b.fh, E / 2) as i32; jf.nof32 = rth as u32; }
            self.mix_t(e, C_MIXF, &[jf], n);
            b.fin
        };
        // ---- router + top-k + expert grouping
        let rs = GSeg { w_lo: l.router, w_hi: 0, row_bytes: es * 2, wtype: T_BF16, nrows: NEXP as u32, k: es, in_off: sh(x, E), out_off: b.rlog,
                        ldo: NEXP as u32, wsrc: 1, ..Default::default() };
        if rth { self.gemm_h(e, C_ROUTER, &[Self::hseg_pb(l.router, NEXP as u32, es, sh(b.fh, E / 2), b.rlog)], n); }
        else { self.gemm(e, C_ROUTER, &[rs], n); }
        let ta = TopkBArgs { logits_off: b.rlog, bias_off: l.exp_bias, sel_off: b.sel, t: nn_, wscale: self.wscale, pad: [0; 3] };
        self.go(e, C_TOPK, "k_topk_b", &ta, (n, 1, 1), 32);
        let tile = match (self.tensor, self.moe_v) { (true, _) | (_, 1) | (_, 2) => 32usize, (_, 4) => 128, _ => 64 };
        if self.hgemm {
            let ra = Route3Args { sel_off: b.sel, t: nn_, perm_off: b.perm, inv_off: b.inv, aw_off: b.aw, ind_off: b.ind, gu_y: (FF / 32) as u32,
                                  dn_y: (E / 64) as u32, tiles_off: b.tl, pad: [0; 2] };
            self.go(e, C_TOPK, "k_moe_route3", &ra, (1, 1, 1), 1024);
        } else {
            let ra = RouteArgs { sel_off: b.sel, t: tt, perm_off: b.perm, inv_off: b.inv, tiles_off: b.tiles, ntiles_off: b.ntiles, tile: tile as u32, pad: 0 };
            self.go(e, C_ROUTER, "k_moe_route", &ra, (1, 1, 1), 1024);
        }
        let max_tiles = (t * TOPK).div_ceil(tile) + NEXP;
        let gu = MoeGemmArgs {
            w_lo: l.gu.off as u32, w_hi: (l.gu.off >> 32) as u32, expert_bytes: l.gu.expert_bytes as u32, row_bytes: l.gu.row_bytes,
            wtype: l.gu.ty, nrows: (2 * FF) as u32, k: es, x_off: x, gather: 1, perm_off: b.perm, tiles_off: b.tiles, ntiles_off: b.ntiles,
            out_off: b.act, ldo: FF as u32, situ: 1, scale_off: l.gu_scale, beta: self.situ_beta, lbeta: self.situ_lbeta, pad2: [0.0; 2],
        };
        let (mg, mth) = if self.tensor { ("k_moe_gemm_t", 128) } else {
            match self.moe_v { 1 => ("k_moe_gemm", 128), 2 => ("k_moe_gemm2", 128), 3 => ("k_moe_gemm3", 128), 4 => ("k_moe_gemm4", 256), _ => ("k_moe_gemm5", 128) } };
        if self.hgemm {
            // gather the FFN input rows of every (token, expert) assignment into contiguous half rows
            // gather the FFN input rows of every (token, expert) assignment into contiguous half rows
            self.tohalf_x(e, C_GATHER, sh(b.fh, E / 2), E, b.xgh, E, E, n * TOPK, Some(b.perm), true);
            e.barrier();
            let moe_lora = self.persona.borrow().as_ref().is_some_and(|p| p.has_moe_lora());
            // tiles in four widths, sized on the GPU by the routing kernel (indirect dispatch); classes run concurrently
            if self.skip.get() & (1 << C_GU) == 0 {
                if moe_lora {
                    let p_ref = self.persona.borrow();
                    let p = p_ref.as_ref().unwrap();
                    p.encode_moe_a13_pf(self, e, ip, n, sh(b.fh, E / 2), b.sel, b.inv, b.plora_tmp);
                    let lora_names = ["k_moe_sg8_lora", "k_moe_sg4_lora"];
                    for (c, (_, _, tg)) in MOE_CLS.iter().enumerate() {
                        let g = MoeGemmHArgs {
                            w_lo: l.gu.off as u32, w_hi: (l.gu.off >> 32) as u32, expert_bytes: l.gu.expert_bytes as u32, row_bytes: l.gu.row_bytes,
                            wtype: l.gu.ty, nrows: (2 * FF) as u32, k: es, xh_off: b.xgh, tiles_off: b.tl[c], ntiles_off: b.ind + (c * 4) as u32,
                            out_off: b.acth, ldo: FF as u32, situ: 1, aw_off: b.aw, beta: self.situ_beta, lbeta: self.situ_lbeta, scale_off: l.gu_scale, pad: 0,
                        };
                        p.encode_moe_gu_pf_lora(self, e, ip, &g, lora_names[c], (b.ind as usize + c * 4) * 4, *tg, b.plora_tmp);
                    }
                    e.barrier();
                } else {
                    for (c, (name, _, tg)) in self.moe_cls().iter().enumerate() {
                        let g = MoeGemmHArgs {
                            w_lo: l.gu.off as u32, w_hi: (l.gu.off >> 32) as u32, expert_bytes: l.gu.expert_bytes as u32, row_bytes: l.gu.row_bytes,
                            wtype: l.gu.ty, nrows: (2 * FF) as u32, k: es, xh_off: b.xgh, tiles_off: b.tl[c], ntiles_off: b.ind + (c * 4) as u32,
                            out_off: b.acth, ldo: FF as u32, situ: 1, aw_off: b.aw, beta: self.situ_beta, lbeta: self.situ_lbeta, scale_off: l.gu_scale, pad: 0,
                        };
                        e.pso(&self.gpu.pso(name)); e.bytes(&g, 5);
                        e.dispatch_indirect(&self.act.borrow(), (b.ind as usize + c * 4) * 4, *tg);
                    }
                    e.barrier();
                }
            }
            if self.skip.get() & (1 << C_DOWN) == 0 {
                for (c, (name, _, tg)) in self.moe_cls().iter().enumerate() {
                    let d = MoeGemmHArgs {
                        w_lo: l.dn.off as u32, w_hi: (l.dn.off >> 32) as u32, expert_bytes: l.dn.expert_bytes as u32, row_bytes: l.dn.row_bytes,
                        wtype: l.dn.ty, nrows: es, k: FF as u32, xh_off: b.acth, tiles_off: b.tl[c], ntiles_off: b.ind + (c * 4) as u32,
                        out_off: b.yd, ldo: es, situ: 0, aw_off: 0, beta: 0.0, lbeta: 0.0, scale_off: l.dn_scale, pad: 0,
                    };
                    e.pso(&self.gpu.pso(name)); e.bytes(&d, 5);
                    e.dispatch_indirect(&self.act.borrow(), (b.ind as usize + 4 * NTC + c * 4) * 4, *tg);
                }
                e.barrier();
            }
        } else {
        self.go(e, C_GU, mg, &gu, (FF / 32, max_tiles, 1), mth);
        let dn = MoeGemmArgs {
            w_lo: l.dn.off as u32, w_hi: (l.dn.off >> 32) as u32, expert_bytes: l.dn.expert_bytes as u32, row_bytes: l.dn.row_bytes,
            wtype: l.dn.ty, nrows: es, k: FF as u32, x_off: b.act, gather: 0, perm_off: b.perm, tiles_off: b.tiles, ntiles_off: b.ntiles,
            out_off: b.yd, ldo: es, situ: 0, scale_off: l.dn_scale, beta: 0.0, lbeta: 0.0, pad2: [0.0; 2],
        };
        self.go(e, C_DOWN, mg, &dn, (E / 64, max_tiles, 1), mth);
        }
        let ca = MoeCombArgs { yd_off: b.yd, inv_off: b.inv, sel_off: b.sel, out_off: sh(b.ffn_y, E) };
        if self.hgemm {
            self.go(e, C_COMB2, "k_moe_comb_h", &ca, (n, E.div_ceil(1024), 1), 256);
            if let Some(p) = self.persona.borrow().as_ref() {
                if p.has_moe_lora() {
                    p.encode_moe_w2_pf(self, e, ip, n, b.acth, b.sel, b.inv, b.plora_tmp, sh(b.ffn_y, E));
                }
            }
        }
        else { self.go(e, C_DOWN, "k_moe_comb_b", &ca, (E / 256, t, 1), 256); }
        let mut live: Vec<usize> = blocks.clone(); live.push(mid); live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        let cv = ConvBArgs { y_off: sh(b.ffn_y, E), ldy: es, res_off: sh(vo(mid), E), out_off: sh(vo(out), E), cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
                             convw_off: l.ffn_post_conv, has_res: 1, pad: 0 };
        self.go(e, C_FFNPOST, "k_postconv_b", &cv, (E / 256, n, 1), 256);
        let su = StateArgs { x_off: b.ffn_y, ldx: es, cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32, nch: es, t: tt, pad: [0; 3] };
        self.go(e, C_FFNPOST, "k_state_upd", &su, (E / 256, 1, 1), 256);
        self.probe.set(sh(vo(out), E));
        out
    }

    // ======================================================================== Speculative Verification (Dense FP16, T <= 8)

    /// Lazily allocate zero-corruption staging buffers (~11.7 MiB) for Dense speculative verification.
    pub fn ensure_verify_buf(&self) {
        let mut vb = self.verify_buf.borrow_mut();
        if vb.is_none() {
            let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
            *vb = Some(DenseVerifyBuf {
                cs_ring: self.gpu.buffer(N_SLOT * NCH * 8 * 4),
                swa_ver: self.gpu.buffer(n_swa * 2 * NKV * 8 * HD * 2),
                taps: self.gpu.buffer(4 * 8 * E * 2),
            });
        }
    }

    pub fn verify_taps_buf(&self) -> Buf {
        self.ensure_verify_buf();
        self.verify_buf.borrow().as_ref().unwrap().taps.clone()
    }

    pub fn toks_buf(&self) -> &Buf {
        &self.toks
    }

    /// Encode a zero-corruption speculative verification pass for `t` tokens (`1 <= t <= 8`) already present in
    /// `self.toks[p0..p0+t]` onto an existing encoder `e` (enables 1-CB fused commit+ingest+draft+verify!).
    /// Caller must ensure `reserve(p0 + t + 1, true)`, `ensure_batch(64)`, and `ensure_verify_buf()` beforehand.
    pub fn encode_verify_tokens_dense(&self, e: &Enc, p0: usize, t: usize, capture_taps: bool) {
        // the verify MoE kernels (k_moe_u_gu_p / k_moe_u_dn_p) do not apply NVFP4's per-expert scales
        assert!(!self.has_nvfp4_experts(), "speculative verification does not support NVFP4 experts yet: use the Q4_K_M model");
        // the small-T (T <= 8) kernels are batch-invariant among themselves, not with the large-batch prefill kernels: only
        // verification uses them, so a short prefill still matches the same tokens inside a longer one (server prompt cache)
        let prev = self.small_t.replace(true);
        self.encode_verify_tokens_dense_inner(e, p0, t, capture_taps);
        self.small_t.set(prev);
    }
    /// true if any expert tensor is NVFP4 (the hybrid model)
    pub fn has_nvfp4_experts(&self) -> bool { self.layers.iter().any(|l| l.gu.ty == T_NVFP4 || l.dn.ty == T_NVFP4) }
    fn encode_verify_tokens_dense_inner(&self, e: &Enc, p0: usize, t: usize, capture_taps: bool) {
        assert!((1..=8).contains(&t), "encode_verify_tokens_dense requires 1 <= T <= 8, got {t}");
        assert!(!self.kv8 && !self.tier_on() && self.hgemm, "encode_verify_tokens_dense requires FP16 in-memory hgemm engine");
        let vb_ref = self.verify_buf.borrow();
        let vb = vb_ref.as_ref().expect("ensure_verify_buf before encode_verify_tokens_dense");
        let b = self.ba.get();

        self.bind(e);
        if capture_taps {
            e.buf(&vb.taps, 0, 9);
        }

        let ea = EmbedArgs {
            emb_lo: self.tok_embd.off as u32,
            emb_hi: (self.tok_embd.off >> 32) as u32,
            row_bytes: self.tok_embd.row_bytes,
            norm_off: self.tok_norm,
            out0: b.vec(0),
            out1: b.vec(0),
            tok_index: p0 as u32,
            eps: self.eps,
        };
        self.go(e, C_EMBED, "k_embed", &ea, (t, 1, 1), 256);

        let cap_tap = |e: &Enc, src_off: u32, tap_idx: u32| {
            if capture_taps {
                e.buf(&vb.taps, 0, 9);
                let tc = TapCaptureArgs { src_off, tap_idx, t: t as u32, stride: 8 };
                self.go(e, C_EMBED, "k_tap_capture_f16", &tc, (E.div_ceil(256), t, 1), 256);
            }
        };

        let mut va = VecAlloc { next: 1, n: B_NVEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        self.done.set(0);

        for ip in 0..LOOP_START {
            if ip == 5 { cap_tap(e, b.vec(cur), 0); } // visit 5
            cur = self.layer_verify_dense(e, p0, t, ip, ip, cur, &mut blocks, None, &mut va, &[], vb);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        if let Some(ref h) = *self.ws_harvest.borrow() {
            let n_f32 = (t * E) as u32;
            e.buf(&h.prelude, 0, 8);
            let bc = BufCopyArgs { a_off: b.vec(prelude), ext_off: 0, n: n_f32, to_a: 0 };
            self.go(e, C_OMIX, "k_buf_copy_f32", &bc, ((n_f32 as usize).div_ceil(256), 1, 1), 256);
        }
        let skip_p0 = self.skip_pass0.get();
        let mut bank = (0usize, 0usize);
        let n_pass = if skip_p0 { N_PASS } else { self.n_pass_override.get().clamp(1, N_PASS) };
        let use_bridge = !skip_p0 && n_pass == 2 && self.ws_bridge_active();
        let loopcd = self.loopcd.get();
        let loopcd_ref_pass = if skip_p0 {
            if loopcd.is_enabled() { Some(1) } else { None }
        } else {
            loopcd.active_ref_pass(n_pass)
        };
        let need_p0_ref = loopcd_ref_pass.or(if use_bridge { Some(0) } else { None });
        let mut ref_bank: Option<(usize, usize)> = None;
        let start_pass = if skip_p0 {
            if self.ws_p0_bridge_active() {
                let mut live = prelude_blocks.clone();
                live.push(prelude);
                let p0_b0 = va.alloc(&live);
                live.push(p0_b0);
                let p0_b1 = va.alloc(&live);
                self.encode_p0_bridge(e, t, b.vec(prelude), b.vec(p0_b0), b.vec(p0_b1));
                bank = (p0_b0, p0_b1);
            } else {
                bank = (prelude, prelude);
            }
            1usize
        } else {
            0usize
        };
        for pass in start_pass..n_pass {
            if pass > 0 { cur = prelude; blocks = prelude_blocks.clone(); }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = {
                let mut p = vec![prelude];
                if pass > 0 { p.push(bank.0); p.push(bank.1); }
                if let Some((rb0, rb1)) = ref_bank {
                    if !p.contains(&rb0) { p.push(rb0); }
                    if !p.contains(&rb1) { p.push(rb1); }
                }
                p
            };
            for ip in LOOP_START..LOOP_END {
                if pass == 1 && ip == 11 { cap_tap(e, b.vec(cur), 1); } // visit 23
                if !use_bridge && pass == n_pass - 1 && ip == 17 { cap_tap(e, b.vec(cur), 2); } // visit 41
                let slot_pass = if n_pass == 2 && pass == 1 && self.use_pass2_slot_for_2p.get() { 2 } else { pass };
                cur = self.layer_verify_dense(e, p0, t, slot_of(slot_pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned, vb);
            }
            if self.think_steer_cfg.get().scale.abs() > 1e-6 {
                e.buf(&self.toks, 0, 6);
            }
            self.encode_think_steer_l17(e, t, b.vec(cur), pass == n_pass - 1, p0 as u32);
            bank = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
            if let Some(ref h) = *self.ws_harvest.borrow() {
                if pass < 3 {
                    let n_f32 = (t * E) as u32;
                    e.buf(&h.b0[pass], 0, 8);
                    let bc0 = BufCopyArgs { a_off: b.vec(bank.0), ext_off: 0, n: n_f32, to_a: 0 };
                    self.go(e, C_OMIX, "k_buf_copy_f32", &bc0, ((n_f32 as usize).div_ceil(256), 1, 1), 256);
                    e.buf(&h.b1[pass], 0, 8);
                    let bc1 = BufCopyArgs { a_off: b.vec(bank.1), ext_off: 0, n: n_f32, to_a: 0 };
                    self.go(e, C_OMIX, "k_buf_copy_f32", &bc1, ((n_f32 as usize).div_ceil(256), 1, 1), 256);
                }
            }
            if need_p0_ref == Some(pass) {
                ref_bank = Some(bank);
            }
        }
        let mut loopcd_logits_ready = false;
        if let Some((rb0, rb1)) = ref_bank {
            let final_b0 = *blocks.get(prelude_blocks.len() + 1).unwrap_or(&0);
            let final_b1 = cur;
            if use_bridge {
                self.encode_replaceme_bridge_pair(e, t, b.vec(final_b0), b.vec(rb0), b.vec(final_b1), b.vec(rb1));
                cap_tap(e, b.vec(final_b1), 2);
            } else if loopcd.is_hidden() {
                self.encode_loopcd_hidden_pair(
                    e, b.vec(final_b0), b.vec(rb0), b.vec(final_b1), b.vec(rb1), t * E, loopcd.omega,
                );
            } else if loopcd.is_logits() {
                self.ensure_loopcd_buf();
                let mut ref_blocks = prelude_blocks.clone();
                ref_blocks.push(prelude);
                ref_blocks.push(rb0);
                let mut ref_cur = rb1;
                if loopcd.use_coda {
                    let ref_pin = [prelude, final_b0, final_b1];
                    for ip in LOOP_END..N_PHYS {
                        ref_cur = self.layer_verify_dense(e, p0, t, ip, ip, ref_cur, &mut ref_blocks, None, &mut va, &ref_pin, vb);
                    }
                }
                let mut ref_st: Vec<u32> = ref_blocks.iter().map(|&v| b.vec(v)).collect();
                ref_st.push(b.vec(ref_cur));
                let mut jref = self.mix_job_off(&ref_st, self.output_res_query as i32, 1, &[b.ver_fout], &[self.output_norm as i32], E as u32);
                jref.hout[0] = b.ver_fout_h as i32;
                jref.nof32 = 1;
                self.mix_t(e, C_OMIX, &[jref], t);
                {
                    let lc_ref = self.loopcd_buf.borrow();
                    let lc = lc_ref.as_ref().unwrap();
                    e.buf(&lc.fout_ref, 0, 8);
                    let n_u32 = t * E / 2;
                    let bc = BufCopyArgs { a_off: b.ver_fout_h, ext_off: 0, n: n_u32 as u32, to_a: 0 };
                    self.go(e, C_OMIX, "k_buf_copy_f32", &bc, (n_u32.div_ceil(256), 1, 1), 256);
                }
                loopcd_logits_ready = true;
            }
        }
        for ip in LOOP_END..N_PHYS {
            cur = self.layer_verify_dense(e, p0, t, ip, ip, cur, &mut blocks, None, &mut va, &[], vb);
        }

        // Final AttnRes output mix -> both f32 (ver_fout, for DSpark tap 48!) and half (ver_fout_h, for k_mv_t lm_head!)
        let mut st: Vec<u32> = blocks.iter().map(|&v| b.vec(v)).collect();
        st.push(b.vec(cur));
        let mut jo = self.mix_job_off(&st, self.output_res_query as i32, 1, &[b.ver_fout], &[self.output_norm as i32], E as u32);
        jo.hout[0] = b.ver_fout_h as i32;
        jo.nof32 = 0;
        self.mix_t(e, C_OMIX, &[jo], t);
        if use_bridge {
            self.encode_replaceme_out_bridge(e, t, b.ver_fout, b.ver_fout_h, true);
        }
        if let Some(ref h) = *self.ws_harvest.borrow() {
            let n_f32 = (t * E) as u32;
            e.buf(&h.fout, 0, 8);
            let bc = BufCopyArgs { a_off: b.ver_fout, ext_off: 0, n: n_f32, to_a: 0 };
            self.go(e, C_OMIX, "k_buf_copy_f32", &bc, ((n_f32 as usize).div_ceil(256), 1, 1), 256);
        }
        cap_tap(e, b.ver_fout, 3); // visit 48 (final normalized output)
        if self.think_steer_cfg.get().scale.abs() > 1e-6 {
            e.buf(&self.toks, 0, 6);
        }
        self.encode_think_steer_fout(e, t, b.ver_fout, b.ver_fout_h, p0 as u32);

        // Fused persistent Q6_K LM head + top-8/TG -> 1024-elem bitonic top-64 (zero ver_lm_slice DRAM round-trip!)
        if loopcd_logits_ready && self.output.ty == T_Q6_K {
            self.encode_loopcd_ver_lmhead_and_topk(e, t, b.ver_fout_h, b.ver_topk_cand, b.ver_topk, loopcd);
        } else if self.output.ty == T_Q6_K {
            let la = VerLmTopkArgs {
                w_lo: self.output.off as u32,
                w_hi: (self.output.off >> 32) as u32,
                row_bytes: self.output.row_bytes,
                n_vocab: self.n_vocab as u32,
                k: self.output.k,
                t: t as u32,
                xh_off: b.ver_fout_h,
                cand_off: b.ver_topk_cand,
            };
            let lm_k = if t <= 4 { "k_ver_lmhead_q6k_mv_topk_4" } else if t <= 6 { "k_ver_lmhead_q6k_mv_topk_6" } else { "k_ver_lmhead_q6k_mv_topk_8" };
            self.go(e, C_LMHEAD, lm_k, &la, (128, 1, 1), 256);
            let tf = VerTopkPartArgs {
                slice_off: b.ver_topk,
                vstart: 0,
                vcount: 0,
                cand_off: b.ver_topk_cand,
                slice_idx: 0,
                n_slices: 4,
                top_k: crate::spec::SPEC_TOP_K as u32,
                pad0: 0,
            };
            self.go(e, C_ARGMAX, "k_ver_topk_final_bitonic", &tf, (t, 1, 1), 256);
        } else {
        const SLICE: usize = 65536;
        let n_slices = self.n_vocab.div_ceil(SLICE);
        let use_fast_topk = n_slices <= 4;
        let mut vstart = 0usize;
        let mut slice_idx = 0usize;
        while vstart < self.n_vocab {
            let vcount = (self.n_vocab - vstart).min(SLICE);
            let w_off = self.output.off + (vstart as u64) * (self.output.row_bytes as u64);
            let seg = HSeg {
                w_lo: w_off as u32,
                w_hi: (w_off >> 32) as u32,
                row_bytes: self.output.row_bytes,
                wtype: self.output.ty,
                nrows: vcount as u32,
                k: self.output.k,
                tile_start: 0,
                xh_off: b.ver_fout_h,
                out_off: b.ver_lm_slice,
                ldo: vcount as u32,
                wsrc: 0,
                hout: 0,
            };
            self.gemm_h(e, C_LMHEAD, &[seg], t);
            if use_fast_topk {
                let tp = VerTopkPartArgs {
                    slice_off: b.ver_lm_slice,
                    vstart: vstart as u32,
                    vcount: vcount as u32,
                    cand_off: b.ver_topk_cand,
                    slice_idx: slice_idx as u32,
                    n_slices: n_slices as u32,
                    top_k: crate::spec::SPEC_TOP_K as u32,
                    pad0: 0,
                };
                self.go(e, C_ARGMAX, "k_ver_topk_part", &tp, (32, t, 1), 256);
            } else {
                let tm = TopkMergeArgs {
                    slice_off: b.ver_lm_slice,
                    vstart: vstart as u32,
                    vcount: vcount as u32,
                    topk_off: b.ver_topk,
                    top_k: crate::spec::SPEC_TOP_K as u32,
                    first_slice: (vstart == 0) as u32,
                    pad0: 0,
                    pad1: 0,
                };
                self.go(e, C_ARGMAX, "k_topk_merge", &tm, (t, 1, 1), 256);
            }
            vstart += vcount;
            slice_idx += 1;
        }
        if use_fast_topk {
            let tf = VerTopkPartArgs {
                slice_off: b.ver_topk,
                vstart: 0,
                vcount: 0,
                cand_off: b.ver_topk_cand,
                slice_idx: 0,
                n_slices: n_slices as u32,
                top_k: crate::spec::SPEC_TOP_K as u32,
                pad0: 0,
            };
            self.go(e, C_ARGMAX, "k_ver_topk_final_bitonic", &tf, (t, 1, 1), 256);
        }
        }
    }

    /// Read back tiny `[T][128]` top-64 buffer (`<= 4 KiB`) after `encode_verify_tokens_dense` completes.
    pub fn read_verify_topk(&self, t: usize) -> Vec<crate::spec::TopKLogits> {
        let b = self.ba.get();
        let act_ptr = self.act.borrow().contents().as_ptr() as *const f32;
        let mut out = Vec::with_capacity(t);
        for i in 0..t {
            let mut tk = crate::spec::TopKLogits::default();
            tk.k = crate::spec::SPEC_TOP_K;
            unsafe {
                let row = act_ptr.add(b.ver_topk as usize + i * 128);
                for j in 0..crate::spec::SPEC_TOP_K {
                    tk.vals[j] = *row.add(j);
                    tk.ids[j] = (*row.add(64 + j)).to_bits();
                }
            }
            out.push(tk);
        }
        out
    }

    /// Run a zero-corruption speculative verification pass for `toks` (`1 <= T <= 8`) starting at `p0` on Dense FP16.
    /// Does NOT mutate `eng.cs` or `eng.kv_swa` ring — call `commit_verify_dense(p0, n_acc)` after rejection sampling!
    /// Returns `(top64_logits_per_token, gpu_ms)`. When `capture_taps` is true, also saves the exact 4 DSpark
    /// hidden-state visits `(5, 23, 41, 48)` in `verify_buf.taps` (`[4][8][E]` fp16).
    pub fn verify_tokens_dense(
        &self,
        p0: usize,
        toks: &[u32],
        capture_taps: bool,
    ) -> (Vec<crate::spec::TopKLogits>, f64) {
        let t = toks.len();
        self.reserve(p0 + t + 1, true);
        self.ensure_batch(64);
        self.ensure_verify_buf();
        self.set_tokens(p0, toks);

        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.encode_verify_tokens_dense(&e, p0, t, capture_taps);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        let gpu_ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
        (self.read_verify_topk(t), gpu_ms)
    }

    /// Encode `commit_verify_dense` dispatches onto an existing command encoder (for zero-sync fusion with DSpark!).
    pub fn encode_commit_verify_dense(&self, e: &Enc, p0: usize, n_acc: usize) {
        if n_acc == 0 { return; }
        let vb_ref = self.verify_buf.borrow();
        let vb = vb_ref.as_ref().expect("encode_commit_verify_dense called before verify_tokens_dense");
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        e.buf(&self.cs, 0, 4);
        e.buf(&vb.cs_ring, 0, 8);
        let ca = CsCommitArgs { n_acc: n_acc as u32, p0: p0 as u32, seq_cs: 0, max_batch: 1, path_lo: 0x0302_0100, path_hi: 0x0706_0504, pad0: 0, pad1: 0 };
        self.go(e, C_KVPREP, "k_cs_commit_f32", &ca, (NCH.div_ceil(256), N_SLOT, 1), 256);

        e.buf(&self.kv_swa.borrow(), 0, 3);
        e.buf(&vb.swa_ver, 0, 8);
        let sa = SwaCommitDenseArgs { p0: p0 as u32, n_acc: n_acc as u32, swa_cap: self.swa_cap.get() as u32, pad0: 0 };
        self.go(e, C_KVPREP, "k_swa_commit_dense", &sa, (n_acc, NKV, n_swa), 128);
    }

    /// Commit `n_acc` (`1 <= n_acc <= T`) accepted tokens after `verify_tokens_dense(p0, toks)`:
    /// atomically updates ALL 48 conv-state slots (`eng.cs`) and ALL 40 Dense SWA rings (`eng.kv_swa`).
    pub fn commit_verify_dense(&self, p0: usize, n_acc: usize) {
        if n_acc == 0 { return; }
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.encode_commit_verify_dense(&e, p0, n_acc);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_verify_dense(
        &self, e: &Enc, p0: usize, t: usize, slot: usize, ip: usize, cur: usize,
        blocks: &mut Vec<usize>, msg: Option<(usize, usize)>, va: &mut VecAlloc,
        pinned: &[usize], vb: &DenseVerifyBuf,
    ) -> usize {
        let l = &self.layers[ip];
        if (self.skip_visit_mask.get() & (1u64 << slot)) != 0 {
            if ip % BLOCK == 0 { blocks.push(cur); }
            return cur;
        }
        let b = self.ba.get();
        let vo = |i: usize| b.vec(i);
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = (slot * NCH * 3) as u32;
        let tt = t as u32;
        let es = E as u32;

        // 1. Attention input mix (+ optional loop controller)
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st: Vec<u32> = blocks.iter().map(|&v| vo(v)).collect();
        st.push(vo(cur));
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            let mut ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &[], es);
            let mut jm = self.mix_job_off(&[vo(b0), vo(b1)], lw.msg_query as i32, 4, &b.msg, &[], es);
            if l.swa { ja.hcopy[0] = [b.cath[0] as i32, b.cath[1] as i32, b.cath[2] as i32]; }
            else { for j in 0..3 { ja.hcopy[j][0] = b.cath[j] as i32; } }
            for j in 0..4 { jm.hcopy[j][0] = (b.cath[j] + (E / 2) as u32) as i32; }
            self.mix_t(e, C_MIXA, &[ja, jm], t);
            let jobs: Vec<(usize, u32, u32, u32, u32)> = (0..3).map(|j| (j, if l.swa { b.inp[0] } else { b.inp[j] }, b.msg[j], b.cin[j], norms[j] as u32)).collect();
            let ho: Vec<(u32, bool)> = (0..3).map(|j| (b.xh[j], true)).collect();
            self.ctrl_b(e, lw, &jobs, t, &ho);
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            let mut ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &nn, es);
            for q in 0..nq as usize { ja.hout[q] = b.xh[q] as i32; }
            ja.nof32 = 0xF;
            self.mix_t(e, C_MIXA, &[ja], t);
        }

        // 2. QKV projections via k_mv_t (through self.gemm_h)
        let xi: [usize; 3] = if ctl.is_some() || !l.swa { [0, 1, 2] } else { [0, 0, 0] };
        let mut hs = vec![
            Self::hseg(&l.wq, b.xh[xi[0]], b.q),
            Self::hseg(&l.wgate, b.xh[xi[0]], b.gate),
            Self::hseg(&l.wrel, b.xh[xi[0]], b.rel),
            Self::hseg(&l.wsink, b.xh[xi[0]], b.sink),
            Self::hseg(&l.wk, b.xh[xi[1]], b.k),
            Self::hseg(&l.wv, b.xh[xi[2]], b.v),
        ];
        hs[0].hout = 1;
        hs[1].hout = 1;
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) {
            hs.push(Self::hseg(kp, b.xh[xi[1]], b.kdyn));
            hs.push(Self::hseg(vp, b.xh[xi[2]], b.vdyn));
        }
        self.gemm_h(e, C_QKV, &hs, t);

        // 3. Fused K/V conv + CS stash + direct SWA_VER / KV_FULL write (zero k_kvcopy, zero k_swa_stash_dense!)
        let (kb, vb_kv, kcap) = self.kv_slot(slot);
        let (is_swa, swa_idx) = self.slot_kind[slot];
        self.bind_kv(e, is_swa);
        e.buf(&vb.cs_ring, 0, 8);
        e.buf(&vb.swa_ver, 0, 9);
        let kva = KvPrepVerifyDenseArgs {
            t: tt, p0: p0 as u32, cap: kcap, k_base: kb,
            v_base: vb_kv, cs_off: cs_slot, q_off: b.q, k_off: b.k,
            v_off: b.v, r_off: b.rel,
            kdyn_off: if is_swa { -1 } else { b.kdyn as i32 },
            vdyn_off: if is_swa { -1 } else { b.vdyn as i32 },
            qp_off: b.qp, rp_off: b.rp, kconv_w: l.k_conv, vconv_w: l.v_conv,
            qclip_w: l.q_clip, relclip_w: l.rel_clip,
            log_alpha: self.log_alpha, log_floor: self.log_floor,
            is_full: (!is_swa) as u32, slot: slot as u32, swa_idx: swa_idx as u32, pad0: 0,
        };
        self.go(e, C_KVPREP, "k_kvprep_verify_dense", &kva, (t, NKV, 1), 128);

        // 4. Query-tiled Split-K causal attention reading SWA history directly from kv_swa + verify keys from SWA_VER!
        //    Fixed kps=256 (SWA, max 5 splits) / kps=128 (Full, up to 32 splits) guarantees bit-exact T=1..8 invariance!
        let first_pos = if is_swa { (p0 + 1).saturating_sub(EXT) } else { 0 };
        let nkeys = (p0 + t) - first_pos;
        let (max_sp, base_kps) = if is_swa { (6usize, 256usize) } else { (32usize, 128usize) };
        let nsplit = nkeys.div_ceil(base_kps).clamp(1, max_sp);
        let kps = if nsplit < max_sp { base_kps } else { nkeys.div_ceil(nsplit).div_ceil(32) * 32 };
        let da = DenseVerifyAttnArgs {
            t: tt, p0: p0 as u32, cap: kcap, k_base: kb, v_base: vb_kv,
            window: if is_swa { EXT as u32 } else { 0 },
            qp_off: b.qp, rp_off: b.rp, sink_off: b.sink, gate_off: b.gate,
            part_off: b.ver_part, out_off: b.agh, relbias_w: l.rel_bias,
            nsplit: nsplit as u32, kps: kps as u32, kpos0: swa_idx as i32,
        };
        self.go(e, C_ATTN, "k_attn_verify_dense_4", &da, (nsplit, NH, t.div_ceil(4)), 128);
        if nsplit > 1 {
            self.go(e, C_COMB, "k_attn_combine_verify", &da, (t, NH, 1), 128);
        }

        // 5. Output projection (Split-K=4) + fused post-conv & CS stash (1 dispatch, 1 barrier!)
        let wo_sk = 4u32;
        self.gemm_h_sk(e, C_WO, &[Self::hseg(&l.wo, b.agh, b.wo_y)], t, wo_sk);
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone(); live.push(cur); live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        e.buf(&vb.cs_ring, 0, 8);
        let wop = PostConvStashF32Args {
            y_off: b.wo_y, res_off: vo(cur), out_off: vo(mid),
            cs_off: cs_slot + (2 * NKV * HD * 3) as u32, convw_off: l.attn_post_conv,
            has_res: (!block_start) as u32, slot: slot as u32, ch_base: (2 * NKV * HD) as u32,
            t: tt, pad0: wo_sk, pad1: 0, pad2: 0,
        };
        self.go(e, C_WOPOST, "k_postconv_stash_verify_f32", &wop, (E / 64, 1, 1), 64);
        if block_start { blocks.push(cur); }

        if (self.skip_moe_mask.get() & (1u64 << slot)) != 0 {
            return mid;
        }

        // 6. FFN input mix + fused router/top-k/route + 2-SG software-pipelined register-direct MoE + fused postconv/stash!
        let mut st: Vec<u32> = blocks.iter().map(|&v| vo(v)).collect();
        st.push(vo(mid));
        if let Some(lw) = ctl {
            let mut jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[b.fin], &[], es);
            jf.hcopy[0][0] = b.cath[3] as i32;
            self.mix_t(e, C_MIXF, &[jf], t);
            self.ctrl_b(e, lw, &[(3, b.fin, b.msg[3], b.finc, l.ffn_norm)], t, &[(b.fh, true)]);
        } else {
            let mut jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[b.fin], &[l.ffn_norm as i32], es);
            jf.hout[0] = b.fh as i32;
            jf.nof32 = 1;
            self.mix_t(e, C_MIXF, &[jf], t);
        }
        #[repr(C)] #[derive(Clone, Copy)]
        struct RouterTopkRouteArgs {
            w_off: u32, xh_off: u32, logits_off: u32, bias_off: u32,
            sel_off: u32, t: u32, perm_off: u32, inv_off: u32,
            aw_off: u32, ind_off: u32, tiles_off: u32, gu_y: u32,
            dn_y: u32, ctr: u32, pad0: u32, pad1: u32,
            wscale: f32, mode: u32, pad3: u32, pad4: u32,
        }
        let moe_eff = self.per_stage_moe.get().map_or(self.verify_moe.get(), |arr| arr[stage_of_slot(slot)]);
        let ra = RouterTopkRouteArgs {
            w_off: l.router, xh_off: b.fh, logits_off: b.rlog, bias_off: l.exp_bias,
            sel_off: b.sel, t: tt, perm_off: b.perm, inv_off: b.inv,
            aw_off: b.aw, ind_off: b.ind, tiles_off: b.tl[0],
            gu_y: (FF / 8) as u32, dn_y: (E / 16) as u32,
            ctr: 12, pad0: moe_eff.pack(), pad1: moe_eff.pack_renorm(),
            wscale: self.wscale, mode: 0, pad3: 0, pad4: 0,
        };
        e.buf(&self.ctr, 0, 8);
        if self.sep_topk {
            // as with k_mv / k_topk: the fused last-threadgroup routing reads stale router logits on M1 (non-deterministic
            // expert choice, T=1 vs T=4 logits differing by ~10), so the logits and the routing are separate dispatches
            self.go(e, C_TOPK, "k_router_topk_route_verify", &RouterTopkRouteArgs { mode: 1, ..ra }, (32, 1, 1), 128);
            self.go(e, C_TOPK, "k_router_topk_route_verify", &RouterTopkRouteArgs { mode: 2, ..ra }, (1, 1, 1), 128);
        } else {
            self.go(e, C_TOPK, "k_router_topk_route_verify", &ra, (32, 1, 1), 128);
        }

        if self.skip.get() & (1 << C_GU) == 0 {
            let g = MoeGemmHArgs {
                w_lo: l.gu.off as u32, w_hi: (l.gu.off >> 32) as u32, expert_bytes: l.gu.expert_bytes as u32, row_bytes: l.gu.row_bytes,
                wtype: l.gu.ty, nrows: (2 * FF) as u32, k: es,
                xh_off: b.fh, tiles_off: b.tl[0], ntiles_off: b.ind,
                out_off: b.acth, ldo: b.perm,
                situ: 1, aw_off: b.aw, beta: self.situ_beta, lbeta: self.situ_lbeta, scale_off: 0, pad: 0,
            };
            e.pso(&self.gpu.pso("k_moe_u_gu_p"));
            e.bytes(&g, 5);
            e.dispatch_indirect(&self.act.borrow(), b.ind as usize * 4, 64);
            e.barrier();
        }
        if self.skip.get() & (1 << C_DOWN) == 0 {
            let dn_q4_ref = self.dn_q4.borrow();
            let use_q4_dn = dn_q4_ref.as_ref().is_some_and(|v| v.active && ((v.layer_mask & (1u32 << ip)) != 0));
            let use_wht32 = dn_q4_ref.as_ref().is_some_and(|v| v.active && v.wht32 && ((v.layer_mask & (1u32 << ip)) != 0));
            if use_wht32 {
                #[repr(C)] #[derive(Clone, Copy)]
                struct Wht32ActArgs { xh_off: u32, nrows: u32, k: u32, pad0: u32 }
                let wa = Wht32ActArgs { xh_off: b.acth, nrows: (t * TOPK) as u32, k: FF as u32, pad0: 0 };
                e.pso(&self.gpu.pso("k_wht32_act"));
                e.bytes(&wa, 5);
                e.dispatch((FF / 32, t * TOPK, 1), 32);
                e.barrier();
            }
            let (w_off, exp_b, row_b, w_ty) = if use_q4_dn {
                let st = dn_q4_ref.as_ref().unwrap();
                e.buf(&st.buf, 0, 0);
                let rb = ((FF / 32) * 18) as u32;
                (st.offs[ip], (E as u32) * rb, rb, crate::gguf::T_Q4_0)
            } else {
                (l.dn.off, l.dn.expert_bytes as u32, l.dn.row_bytes, l.dn.ty)
            };
            let d = MoeGemmHArgs {
                w_lo: w_off as u32, w_hi: (w_off >> 32) as u32, expert_bytes: exp_b, row_bytes: row_b,
                wtype: w_ty, nrows: es, k: FF as u32, xh_off: b.acth, tiles_off: b.tl[0], ntiles_off: b.ind,
                out_off: b.yd, ldo: es, situ: 0, aw_off: 0, beta: 0.0, lbeta: 0.0, scale_off: 0, pad: 0,
            };
            e.pso(&self.gpu.pso("k_moe_u_dn_p"));
            e.bytes(&d, 5);
            e.dispatch_indirect(&self.act.borrow(), (b.ind as usize + 12) * 4, 64);
            e.barrier();
            if use_q4_dn {
                e.buf(&self.w, 0, 0);
            }
        }

        let mut live: Vec<usize> = blocks.clone(); live.push(mid); live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        e.buf(&vb.cs_ring, 0, 8);
        let fp = MoeCombPostVerifyF32Args {
            yd_off: b.yd, inv_off: b.inv, res_off: vo(mid), out_off: vo(out),
            cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32, convw_off: l.ffn_post_conv,
            slot: slot as u32, ch_base: (2 * NKV * HD + E) as u32,
            t: tt, pad0: 0, pad1: 0, pad2: 0,
        };
        self.go(e, C_FFNPOST, "k_moe_comb_post_verify_f32", &fp, (E / 64, 1, 1), 64);
        if let Some(ref h) = *self.ws_harvest.borrow() {
            #[repr(C)] #[derive(Clone, Copy)]
            struct HarvestMoeSqArgs { acth_off: u32, yd_off: u32, sel_off: u32, inv_off: u32, t: u32, ip: u32, pad0: u32, pad1: u32 }
            let ha = HarvestMoeSqArgs { acth_off: b.acth, yd_off: b.yd, sel_off: b.sel, inv_off: b.inv, t: tt, ip: ip as u32, pad0: 0, pad1: 0 };
            e.pso(&self.gpu.pso("k_harvest_moe_sq"));
            e.buf(&h.act_sq, 0, 6);
            e.buf(&h.yd_sq, 0, 7);
            e.buf(&h.exp_mass, 0, 8);
            e.bytes(&ha, 5);
            e.dispatch((1, 1, 1), 256);
            e.barrier();
            if h.capture_layers {
                let n_f32 = (t * E) as u32;
                e.buf(&h.layer_h, 0, 8);
                let bc = BufCopyArgs { a_off: vo(out), ext_off: (ip * 8 * E) as u32, n: n_f32, to_a: 0 };
                self.go(e, C_OMIX, "k_buf_copy_f32", &bc, ((n_f32 as usize).div_ceil(256), 1, 1), 256);
            }
        }
        out
    }
}

// ======================================================================== context state save / restore
/// A copy of the context after its first `n` tokens: everything a later [`Engine::restore_state`] needs to continue
/// from position `n` exactly as if those tokens had just been processed - the K/V rows of every slot (the sliding-window
/// rings hold at most one window), the short-conv states and the logits of position `n - 1` (with the greedy next token).
/// Uses: prompt caching across requests, several conversations on one engine, regenerating an answer.
pub struct CtxState { pub n: usize, swa: Vec<u8>, full: Vec<u8>, cs: Vec<u8>, logits: Vec<f32>, next: u32, kvb: usize }

impl CtxState {
    /// host memory held by this state
    pub fn bytes(&self) -> usize { self.swa.len() + self.full.len() + self.cs.len() + self.logits.len() * 4 }

    /// Serialize (e.g. to keep states on disk across runs). The data is only valid for the same model file, cache type
    /// and engine version; callers key their files accordingly.
    pub fn write_to(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        w.write_all(b"INKSTAT1")?;
        for v in [self.n as u64, self.next as u64, self.kvb as u64, self.swa.len() as u64, self.full.len() as u64, self.cs.len() as u64, self.logits.len() as u64] {
            w.write_all(&v.to_le_bytes())?;
        }
        w.write_all(&self.swa)?;
        w.write_all(&self.full)?;
        w.write_all(&self.cs)?;
        w.write_all(unsafe { std::slice::from_raw_parts(self.logits.as_ptr() as *const u8, self.logits.len() * 4) })
    }

    pub fn read_from(r: &mut impl std::io::Read) -> std::io::Result<CtxState> {
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != b"INKSTAT1" { return Err(bad("not an inkling context state")); }
        let mut h = [0u64; 7];
        for v in h.iter_mut() { let mut b = [0u8; 8]; r.read_exact(&mut b)?; *v = u64::from_le_bytes(b); }
        let blob = |r: &mut dyn std::io::Read, n: u64| -> std::io::Result<Vec<u8>> { let mut v = vec![0u8; n as usize]; r.read_exact(&mut v)?; Ok(v) };
        let (swa, full, cs) = (blob(r, h[3])?, blob(r, h[4])?, blob(r, h[5])?);
        let lb = blob(r, h[6] * 4)?;
        let logits = lb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(CtxState { n: h[0] as usize, next: h[1] as u32, kvb: h[2] as usize, swa, full, cs, logits })
    }
}

impl Engine {
    /// rows [0, rows) of every (slot, K|V, group) block of a cache buffer with `cap` rows per block
    fn kv_rows(&self, buf: &Buf, cap: usize, nblk: usize, rows: usize, out: &mut Vec<u8>) {
        let rb = HD * self.kvb;
        out.reserve(nblk * rows * rb);
        let src = buf.contents().as_ptr() as *const u8;
        for blk in 0..nblk { out.extend_from_slice(unsafe { std::slice::from_raw_parts(src.add(blk * cap * rb), rows * rb) }); }
    }
    fn kv_rows_back(&self, buf: &Buf, cap: usize, nblk: usize, rows: usize, data: &[u8]) {
        let rb = HD * self.kvb;
        assert_eq!(data.len(), nblk * rows * rb);
        let dst = buf.contents().as_ptr() as *mut u8;
        for blk in 0..nblk { unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().add(blk * rows * rb), dst.add(blk * cap * rb), rows * rb); } }
    }

    /// Copy the state after the first `n` tokens (`n` >= 1, already processed; the logits must be those of position
    /// `n - 1`, i.e. the last prefill or step ran with logits). Nothing may be in flight on the GPU. Not with --kv-disk.
    pub fn save_state(&self, n: usize) -> CtxState {
        assert!(self.tier.is_none(), "context states need the in-memory K/V cache (no --kv-disk)");
        assert!(n >= 1 && n <= self.full_cap.get() && n.min(EXT) <= self.swa_cap.get(), "save_state({n}) beyond the K/V capacity");
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let (mut swa, mut full) = (Vec::new(), Vec::new());
        self.kv_rows(&self.kv_swa.borrow(), self.swa_cap.get(), n_swa * 2 * NKV, n.min(EXT), &mut swa);
        self.kv_rows(&self.kv_full.borrow(), self.full_cap.get(), (N_SLOT - n_swa) * 2 * NKV, n, &mut full);
        let cs = unsafe { std::slice::from_raw_parts(self.cs.contents().as_ptr() as *const u8, self.cs.length()) }.to_vec();
        CtxState { n, swa, full, cs, logits: self.logits().to_vec(), next: self.token_at(n), kvb: self.kvb }
    }

    /// Continue from a saved state: positions >= `s.n` of the cache are stale and get overwritten as tokens are
    /// processed; the logits and the greedy next token (`token_at(s.n)`) are those of the saved position.
    /// Nothing may be in flight on the GPU.
    pub fn restore_state(&self, s: &CtxState) {
        assert!(self.tier.is_none() && s.kvb == self.kvb, "state from an engine with a different K/V cache type");
        self.reserve(s.n + 1, true);
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        self.kv_rows_back(&self.kv_swa.borrow(), self.swa_cap.get(), n_swa * 2 * NKV, s.n.min(EXT), &s.swa);
        self.kv_rows_back(&self.kv_full.borrow(), self.full_cap.get(), (N_SLOT - n_swa) * 2 * NKV, s.n, &s.full);
        unsafe {
            std::ptr::copy_nonoverlapping(s.cs.as_ptr(), self.cs.contents().as_ptr() as *mut u8, s.cs.len());
            let lg = (self.act.borrow().contents().as_ptr() as *mut f32).add(self.ar.logits as usize);
            std::ptr::copy_nonoverlapping(s.logits.as_ptr(), lg, s.logits.len());
        }
        self.set_tokens(s.n, &[s.next]);
    }
}

#[cfg(test)]
mod accum_layout_tests {
    use super::*;

    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x007f_ffff;
        if exp == 255 {
            return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let e = exp - 127 + 15;
        if e <= 0 { return sign; }
        if e >= 31 { return sign | 0x7c00; }
        let round_bit = (mant >> 12) & 1;
        let sticky = mant & 0x0fff;
        let mut m = (mant >> 13) as u16;
        if round_bit != 0 && (sticky != 0 || (m & 1) != 0) {
            m += 1;
            if m == 0x0400 { return sign | (((e + 1) as u16) << 10); }
        }
        sign | ((e as u16) << 10) | m
    }

    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h >> 15) as u32) << 31;
        let exp = ((h >> 10) & 0x1f) as u32;
        let mant = (h & 0x03ff) as u32;
        if exp == 0 {
            if mant == 0 { f32::from_bits(sign) } else {
                let v = (mant as f32) * 2.0f32.powi(-24);
                if sign != 0 { -v } else { v }
            }
        } else if exp == 31 {
            f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
        } else {
            f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
        }
    }

    fn make_bf16(v: f32) -> u16 { (v.to_bits() >> 16) as u16 }
    fn bf16_to_f32(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }

    fn synth_sg_quad() -> Vec<i32> {
        let mut o = vec![-1i32; 32 * 64];
        for t in 0..32usize {
            o[t * 64 + 63] = 32;
            let tok0 = (t % 16) as i32;
            let grp = (t / 16) as i32;
            for q in 0..4usize {
                let r0 = grp * 16 + (q as i32) * 4;
                for e in 0..4usize {
                    o[t * 64 + 4 * q + e] = ((r0 + e as i32) << 16) | tok0;
                    o[t * 64 + 4 * (q + 4) + e] = ((r0 + 32 + e as i32) << 16) | tok0;
                }
            }
        }
        o
    }

    fn synth_sg_pair() -> Vec<i32> {
        let mut o = vec![-1i32; 32 * 64];
        for t in 0..32usize {
            o[t * 64 + 63] = 32;
            let rbase = (((t & 8) >> 1) | ((t & 1) << 1)) as i32;
            let tbase = (((t & 16) >> 2) | ((t & 6) >> 1)) as i32;
            for h in 0..2usize {
                let tok = tbase + (h as i32) * 8;
                for p in 0..8usize {
                    let r = rbase + (p as i32) * 8;
                    let idx = h * 16 + 2 * p;
                    o[t * 64 + idx] = (r << 16) | tok;
                    o[t * 64 + idx + 1] = ((r + 1) << 16) | tok;
                }
            }
        }
        o
    }

    fn synth_att_quad() -> Vec<i32> {
        let mut o = vec![-1i32; 256 * 64];
        for t in 0..256usize {
            o[t * 64 + 63] = 16;
            let row = (t % 32) as i32;
            let sg = (t / 32) as i32;
            for q in 0..4usize {
                let d0 = sg * 16 + (q as i32) * 4;
                for e in 0..4usize {
                    o[t * 64 + 4 * q + e] = ((d0 + e as i32) << 16) | row;
                }
            }
        }
        o
    }

    fn synth_att_pair() -> Vec<i32> {
        let mut o = vec![-1i32; 256 * 64];
        for t in 0..256usize {
            o[t * 64 + 63] = 16;
            let sg = t / 32;
            let lane = t % 32;
            let dbase = ((sg % 4) * 8 + ((lane & 8) >> 1) + ((lane & 1) << 1)) as i32;
            let rbase = ((sg / 4) * 8 + ((lane & 16) >> 2) + ((lane & 6) >> 1)) as i32;
            for h in 0..2usize {
                let row = rbase + (h as i32) * 16;
                for p in 0..4usize {
                    let d = dbase + (p as i32) * 32;
                    let idx = h * 8 + 2 * p;
                    o[t * 64 + idx] = (d << 16) | row;
                    o[t * 64 + idx + 1] = ((d + 1) << 16) | row;
                }
            }
        }
        o
    }

    #[test]
    fn classify_sg_and_att_layouts() {
        assert_eq!(classify_sg_layout(&synth_sg_quad()), AccumLayout::Quad);
        assert_eq!(classify_sg_layout(&synth_sg_pair()), AccumLayout::Pair);
        assert_eq!(classify_att_layout(&synth_att_quad()), AccumLayout::Quad);
        assert_eq!(classify_att_layout(&synth_att_pair()), AccumLayout::Pair);

        assert_eq!(classify_sg_layout(&[0; 10]), AccumLayout::Unsupported);
        assert_eq!(classify_att_layout(&[0; 10]), AccumLayout::Unsupported);

        let mut bad = synth_sg_pair();
        bad[63] = 16;
        assert_eq!(classify_sg_layout(&bad), AccumLayout::Unsupported);

        let mut bad = synth_sg_pair();
        bad[8] = (34 << 16) | 0;
        assert_eq!(classify_sg_layout(&bad), AccumLayout::Unsupported);

        let mut bad = synth_att_pair();
        bad[2] = (32 << 16) | 1;
        assert_eq!(classify_att_layout(&bad), AccumLayout::Unsupported);

        let mut bad = synth_att_quad();
        bad[0] = (1 << 16) | 0;
        assert_eq!(classify_att_layout(&bad), AccumLayout::Unsupported);
    }

    fn gpu_src(kv8: bool) -> String {
        format!(
            "{}{}\n{}\n{}",
            if kv8 { "#define KV8 1\n" } else { "" },
            include_str!("kernels.metal"),
            include_str!("prefill.metal"),
            include_str!("bench_kernels.metal"),
        )
    }

    fn probe_gpu_layout(gpu: &Gpu) -> AccumLayout {
        let buf_a = gpu.buffer(256 * 64 * 4);
        let buf_kv = gpu.buffer(128 * 128 * 2);
        let zero = 0u32;

        let sg = {
            let cb = gpu.cmd();
            let e = Enc::new(&cb);
            e.pso(&gpu.pso("k_layout_sg")); e.buf(&buf_a, 0, 2); e.bytes(&zero, 5);
            e.dispatch((1, 1, 1), 32);
            e.end(); cb.commit(); cb.waitUntilCompleted();
            let o = unsafe { std::slice::from_raw_parts(buf_a.contents().as_ptr() as *const i32, 32 * 64) };
            classify_sg_layout(o)
        };
        let att = {
            let cb = gpu.cmd();
            let e = Enc::new(&cb);
            e.pso(&gpu.pso("k_layout_att")); e.buf(&buf_a, 0, 2); e.buf(&buf_kv, 0, 3); e.bytes(&zero, 5);
            e.dispatch((1, 1, 1), 256);
            e.end(); cb.commit(); cb.waitUntilCompleted();
            let o = unsafe { std::slice::from_raw_parts(buf_a.contents().as_ptr() as *const i32, 256 * 64) };
            classify_att_layout(o)
        };
        assert_eq!(sg, att, "k_layout_sg ({sg:?}) and k_layout_att ({att:?}) must agree");
        sg
    }

    #[test]
    fn gpu_detected_layout_kernels_match_reference() {
        let gpu = Gpu::new(&gpu_src(false), &[]);
        let lay = probe_gpu_layout(&gpu);
        assert_ne!(lay, AccumLayout::Unsupported, "Metal 4 Apple Silicon GPU should match Quad or Pair");

        let gpu_kv8 = Gpu::new(&gpu_src(true), &[]);
        assert_eq!(probe_gpu_layout(&gpu_kv8), lay, "KV8 layout must match fp16 layout");

        let pair = lay == AccumLayout::Pair;
        let dummy_pb = gpu.buffer(4096);

        // 1. k_gemm_sg4 / k_gemm_sg8 (hout=1) vs k_gemm_t on unaligned token counts
        for &t in &[1usize, 19, 131] {
            let (rows, k) = (128usize, 256usize);
            let row_bytes = k * 2;
            let buf_w = gpu.buffer(rows * row_bytes);
            unsafe {
                let wp = buf_w.contents().as_ptr() as *mut u16;
                for i in 0..rows * k { *wp.add(i) = make_bf16((((i * 7) % 17) as i32 - 8) as f32 * 0.05); }
            }
            let xf_off = 0u32;
            let xh_off = (t * k) as u32;
            let ref_off = xh_off + (t * k).div_ceil(2) as u32;
            let got_off = ref_off + (t * rows) as u32;
            let buf_a = gpu.buffer((got_off as usize + (t * rows).div_ceil(2)) * 4);
            unsafe {
                let af = buf_a.contents().as_ptr() as *mut f32;
                let ah = af.add(xh_off as usize) as *mut u16;
                for i in 0..t * k {
                    let v = (((i * 5) % 13) as i32 - 6) as f32 * 0.1;
                    *af.add(xf_off as usize + i) = v;
                    *ah.add(i) = f32_to_f16(v);
                }
            }
            let mut ga = GemmArgs { nseg: 1, t: t as u32, ..Default::default() };
            ga.seg[0] = GSeg { w_lo: 0, w_hi: 0, row_bytes: row_bytes as u32, wtype: 30, nrows: rows as u32, k: k as u32,
                               tile_start: 0, in_off: xf_off, out_off: ref_off, ldo: rows as u32, wsrc: 0, in2: 0 };
            let mut ha = GemmHArgs { nseg: 1, t: t as u32, ..Default::default() };
            ha.seg[0] = HSeg { w_lo: 0, w_hi: 0, row_bytes: row_bytes as u32, wtype: 30, nrows: rows as u32, k: k as u32,
                               tile_start: 0, xh_off, out_off: got_off, ldo: rows as u32, wsrc: 0, hout: 1 };
            let sg_name = match (t > 64, pair) {
                (true, true) => "k_gemm_sg8_p", (true, false) => "k_gemm_sg8",
                (false, true) => "k_gemm_sg4_p", (false, false) => "k_gemm_sg4",
            };
            let cb = gpu.cmd();
            let e = Enc::new(&cb);
            e.buf(&buf_w, 0, 0); e.buf(&dummy_pb, 0, 1); e.buf(&buf_a, 0, 2);
            e.pso(&gpu.pso("k_gemm_t")); e.bytes(&ga, 5);
            e.dispatch((rows / 64, t.div_ceil(32), 1), 128);
            e.barrier();
            e.pso(&gpu.pso(sg_name)); e.bytes(&ha, 5);
            if t > 64 { e.dispatch((t.div_ceil(128), rows / 64, 1), 256); }
            else { e.dispatch((1, rows / 64, 1), 128); }
            e.end(); cb.commit(); cb.waitUntilCompleted();

            unsafe {
                let af = buf_a.contents().as_ptr() as *const f32;
                let got = af.add(got_off as usize) as *const u16;
                let mut max_diff = 0.0f32;
                for i in 0..t * rows {
                    max_diff = max_diff.max((f16_to_f32(f32_to_f16(*af.add(ref_off as usize + i))) - f16_to_f32(*got.add(i))).abs());
                }
                assert!(max_diff <= 1e-3, "k_gemm_sg ({sg_name}, T={t}) max_diff={max_diff}");
            }
        }

        // 2. k_moe_sg4 / k_moe_sg8 (situ=1 and situ=0) vs k_moe_gemm_t
        for &cnt in &[17usize, 73] {
            // Q8_0 experts (34-byte blocks: f16 scale + 32 int8): the MoE GEMMs' deq16<EXP> covers the expert formats only, not BF16
            let k = 256usize;
            let row_bytes = k / 32 * 34;
            let exp_bytes = 2 * FF * row_bytes;
            let buf_w = gpu.buffer(exp_bytes);
            unsafe {
                let wp = buf_w.contents().as_ptr() as *mut u8;
                let d = f32_to_f16(0.02).to_le_bytes();
                for r in 0..2 * FF {
                    for b in 0..k / 32 {
                        let blk = wp.add(r * row_bytes + b * 34);
                        *blk = d[0]; *blk.add(1) = d[1];
                        for j in 0..32 { let i = r * k + b * 32 + j; *blk.add(2 + j) = ((((i * 11) % 19) as i32 - 9) as i8) as u8; }
                    }
                }
            }
            let xf_off = 0u32;
            let xh_off = (cnt * k) as u32;
            let perm_off = xh_off + (cnt * k).div_ceil(2) as u32;
            let aw_off = perm_off + cnt as u32;
            let t32_off = aw_off + cnt as u32;
            let nt32_off = t32_off + 16;
            let th_off = nt32_off + 4;
            let nth_off = th_off + 4;
            let oref_off = nth_off + 4;
            let ogot_off = oref_off + (cnt * 2 * FF) as u32;
            let buf_a = gpu.buffer((ogot_off as usize + (cnt * 2 * FF).div_ceil(2)) * 4);
            let ntiles32 = cnt.div_ceil(32);
            unsafe {
                let af = buf_a.contents().as_ptr() as *mut f32;
                let ah = af.add(xh_off as usize) as *mut u16;
                for i in 0..cnt * k {
                    let v = (((i * 3) % 15) as i32 - 7) as f32 * 0.08;
                    *af.add(xf_off as usize + i) = v;
                    *ah.add(i) = f32_to_f16(v);
                }
                let perm = af.add(perm_off as usize) as *mut u32;
                for i in 0..cnt {
                    *perm.add(i) = i as u32;
                    *af.add(aw_off as usize + i) = 0.25 + (i % 4) as f32 * 0.1;
                }
                let t32 = af.add(t32_off as usize) as *mut u32;
                for j in 0..ntiles32 {
                    *t32.add(j * 4) = 0; *t32.add(j * 4 + 1) = (j * 32) as u32;
                    *t32.add(j * 4 + 2) = 32.min(cnt - j * 32) as u32; *t32.add(j * 4 + 3) = 0;
                }
                *(af.add(nt32_off as usize) as *mut u32) = ntiles32 as u32;
                let th = af.add(th_off as usize) as *mut u32;
                *th.add(0) = 0; *th.add(1) = 0; *th.add(2) = cnt as u32; *th.add(3) = 0;
                *(af.add(nth_off as usize) as *mut u32) = 1;
            }
            let moe_name = match (cnt > 64, pair) {
                (true, true) => "k_moe_sg8_p", (true, false) => "k_moe_sg8",
                (false, true) => "k_moe_sg4_p", (false, false) => "k_moe_sg4",
            };
            let tg = if cnt > 64 { 256 } else { 128 };
            for &situ in &[1u32, 0u32] {
                let ldo = if situ == 1 { FF as u32 } else { (2 * FF) as u32 };
                let y_tiles = if situ == 1 { FF / 32 } else { (2 * FF) / 64 };
                let ma = MoeGemmArgs {
                    w_lo: 0, w_hi: 0, expert_bytes: exp_bytes as u32, row_bytes: row_bytes as u32,
                    wtype: T_Q8_0, nrows: (2 * FF) as u32, k: k as u32, x_off: xf_off,
                    gather: 1, perm_off, tiles_off: t32_off, ntiles_off: nt32_off,
                    out_off: oref_off, ldo, situ, scale_off: 0, beta: 2.0, lbeta: 4.0, pad2: [0.0; 2],
                };
                let mha = MoeGemmHArgs {
                    w_lo: 0, w_hi: 0, expert_bytes: exp_bytes as u32, row_bytes: row_bytes as u32,
                    wtype: T_Q8_0, nrows: (2 * FF) as u32, k: k as u32, xh_off,
                    tiles_off: th_off, ntiles_off: nth_off, out_off: ogot_off, ldo,
                    situ, aw_off, beta: 2.0, lbeta: 4.0, scale_off: 0, pad: 0,
                };
                let cb = gpu.cmd();
                let e = Enc::new(&cb);
                e.buf(&buf_w, 0, 0); e.buf(&buf_a, 0, 2);
                e.pso(&gpu.pso("k_moe_gemm_t")); e.bytes(&ma, 5);
                e.dispatch((y_tiles, ntiles32, 1), 128);
                e.barrier();
                e.pso(&gpu.pso(moe_name)); e.bytes(&mha, 5);
                e.dispatch((1, y_tiles, 1), tg);
                e.end(); cb.commit(); cb.waitUntilCompleted();

                unsafe {
                    let af = buf_a.contents().as_ptr() as *const f32;
                    let got = af.add(ogot_off as usize) as *const u16;
                    let mut max_diff = 0.0f32;
                    for tok in 0..cnt {
                        let scale = if situ == 1 { *af.add(aw_off as usize + tok) } else { 1.0 };
                        for col in 0..ldo as usize {
                            let idx = tok * ldo as usize + col;
                            let exp_h = f16_to_f32(f32_to_f16(*af.add(oref_off as usize + idx) * scale));
                            max_diff = max_diff.max((exp_h - f16_to_f32(*got.add(idx))).abs());
                        }
                    }
                    assert!(max_diff <= 1e-3, "k_moe_sg ({moe_name}, cnt={cnt}, situ={situ}) max_diff={max_diff}");
                }
            }
        }

        // 3. k_ctrl_gf vs exact CPU reference on unaligned T=37
        {
            let t = 37usize;
            let buf_pb = gpu.buffer(2 * E * 64 * 2);
            let (mut gain_w, mut forget_w) = (vec![0.0f32; E * 64], vec![0.0f32; E * 64]);
            unsafe {
                let p = buf_pb.contents().as_ptr() as *mut u16;
                for i in 0..E * 64 {
                    let vg = make_bf16((((i * 7) % 13) as i32 - 6) as f32 * 0.04);
                    let vf = make_bf16((((i * 11) % 15) as i32 - 7) as f32 * 0.04);
                    *p.add(i) = vg; *p.add(E * 64 + i) = vf;
                    gain_w[i] = bf16_to_f32(vg); forget_w[i] = bf16_to_f32(vf);
                }
            }
            let gh_off = 0u32;
            let u_off = (t * 64 / 2) as u32;
            let m_off = u_off + (t * E) as u32;
            let raw_off = m_off + (t * E) as u32;
            let buf_a = gpu.buffer((raw_off as usize + t * E) * 4);
            let mut g_in = vec![0.0f32; t * 64];
            unsafe {
                let af = buf_a.contents().as_ptr() as *mut f32;
                let gh = af.add(gh_off as usize) as *mut u16;
                for i in 0..t * 64 {
                    let h = f32_to_f16((((i * 5) % 11) as i32 - 5) as f32 * 0.1);
                    *gh.add(i) = h; g_in[i] = f16_to_f32(h);
                }
                for i in 0..t * E {
                    *af.add(u_off as usize + i) = (((i * 3) % 17) as i32 - 8) as f32 * 0.1;
                    *af.add(m_off as usize + i) = (((i * 7) % 19) as i32 - 9) as f32 * 0.1;
                }
            }
            let mut ca = CtrlGfArgs { t: t as u32, njobs: 1, ..Default::default() };
            ca.job[0] = CtrlGfJob { gain_w: 0, forget_w: (E * 64 * 2) as u32, gh_off, u_off, m_off, raw_off, pad: [0; 2] };
            let cname = if pair { "k_ctrl_gf_p" } else { "k_ctrl_gf" };
            let cb = gpu.cmd();
            let e = Enc::new(&cb);
            e.buf(&buf_pb, 0, 1); e.buf(&buf_a, 0, 2);
            e.pso(&gpu.pso(cname)); e.bytes(&ca, 5);
            e.dispatch((t.div_ceil(128), E / 32, 1), 256);
            e.end(); cb.commit(); cb.waitUntilCompleted();

            unsafe {
                let af = buf_a.contents().as_ptr() as *const f32;
                let mut max_diff = 0.0f32;
                for tok in 0..t {
                    for r in 0..E {
                        let (mut gn, mut fg) = (0.0f32, 0.0f32);
                        for kk in 0..64 {
                            let gx = g_in[tok * 64 + kk];
                            gn += gx * gain_w[r * 64 + kk];
                            fg += gx * forget_w[r * 64 + kk];
                        }
                        let u = *af.add(u_off as usize + tok * E + r);
                        let m = *af.add(m_off as usize + tok * E + r);
                        let expv = u - fg.tanh() * u + gn.tanh() * m;
                        max_diff = max_diff.max((expv - *af.add(raw_off as usize + tok * E + r)).abs());
                    }
                }
                assert!(max_diff <= 1e-4, "k_ctrl_gf ({cname}) max_diff={max_diff}");
            }
        }

        // 4. k_attn_h vs k_attn_bt on unaligned T=37
        {
            let (t, cap) = (37usize, 64usize);
            let qf_off = 0u32;
            let qh_off = (t * NH * HD) as u32;
            let rp_off = qh_off + (t * NH * HD / 2) as u32;
            let sk_off = rp_off + (t * NH * NREL) as u32;
            let gf_off = sk_off + (t * NH) as u32;
            let gh_off = gf_off + (t * NH * HD) as u32;
            let obt_off = gh_off + (t * NH * HD / 2) as u32;
            let oh_off = obt_off + (t * NH * HD) as u32;
            let buf_a = gpu.buffer((oh_off as usize + t * NH * HD / 2) * 4);
            let buf_kv = gpu.buffer(2 * NKV * cap * HD * 2);
            let buf_rel = gpu.buffer((1024 + 128) * NREL * 4);
            unsafe {
                let af = buf_a.contents().as_ptr() as *mut f32;
                let qh = af.add(qh_off as usize) as *mut u16;
                let gh = af.add(gh_off as usize) as *mut u16;
                for i in 0..t * NH * HD {
                    let qv = (((i * 7) % 17) as i32 - 8) as f32 * 0.05;
                    *af.add(qf_off as usize + i) = qv; *qh.add(i) = f32_to_f16(qv);
                    let gv = (((i * 11) % 13) as i32 - 6) as f32 * 0.2;
                    *af.add(gf_off as usize + i) = gv; *gh.add(i) = f32_to_f16(gv);
                }
                for i in 0..t * NH * NREL { *af.add(rp_off as usize + i) = (((i * 3) % 11) as i32 - 5) as f32 * 0.05; }
                for i in 0..t * NH { *af.add(sk_off as usize + i) = 0.1; }
                let kv = buf_kv.contents().as_ptr() as *mut u16;
                for i in 0..2 * NKV * cap * HD { *kv.add(i) = f32_to_f16((((i * 5) % 19) as i32 - 9) as f32 * 0.05); }
                let rel = buf_rel.contents().as_ptr() as *mut f32;
                for i in 0..1024 * NREL { *rel.add(i) = (((i * 3) % 13) as i32 - 6) as f32 * 0.02; }
                for i in 1024 * NREL..(1024 + 128) * NREL { *rel.add(i) = 0.0; }
            }
            let ab = AttnBArgs {
                t: t as u32, p0: 0, ring: 0, cap: cap as u32, k_base: 0, v_base: (NKV * cap * HD) as u32,
                window: 0, qp_off: qf_off, rp_off, sink_off: sk_off, gate_off: gf_off, out_off: obt_off,
                relbias_w: 0, ghalf: 0, kpos0: 0, pad: 0,
            };
            let ah = AttnBArgs { qp_off: qh_off, gate_off: gh_off, out_off: oh_off, ghalf: 1, ..ab };
            let aname = if pair { "k_attn_h_p" } else { "k_attn_h" };
            let cb = gpu.cmd();
            let e = Enc::new(&cb);
            e.buf(&buf_rel, 0, 1); e.buf(&buf_a, 0, 2); e.buf(&buf_kv, 0, 3);
            e.pso(&gpu.pso("k_attn_bt")); e.bytes(&ab, 5);
            e.dispatch((t.div_ceil(32), NH, 1), 256);
            e.barrier();
            e.pso(&gpu.pso(aname)); e.bytes(&ah, 5);
            e.dispatch((t.div_ceil(32), NH, 1), 256);
            e.end(); cb.commit(); cb.waitUntilCompleted();

            unsafe {
                let af = buf_a.contents().as_ptr() as *const f32;
                let got = af.add(oh_off as usize) as *const u16;
                let mut max_diff = 0.0f32;
                for i in 0..t * NH * HD {
                    max_diff = max_diff.max((*af.add(obt_off as usize + i) - f16_to_f32(*got.add(i))).abs());
                }
                assert!(max_diff <= 2e-3, "k_attn_h ({aname}) max_diff={max_diff}");
            }
        }
    }
}
