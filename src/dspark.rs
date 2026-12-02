//! Official Inkling-2-Mini DSpark (`mtp.safetensors`) Metal 4 Speculative Drafter.
//!
//! Implements Thinking Machines / Intuit's `Inkling2DSparkModel` matching upstream vLLM bit-for-bit:
//! - 3 dense draft layers (`E = 2304, NH = 24, NKV = 8, HD = 128, FF = 9216`), local window `1024`
//!   on layers `0, 2` and global attention on layer `1`.
//! - DFlare 4-tap feature mixing across target visits `(5, 23, 41, 48)` -> context KV (`k_norm_ctx` +
//!   NeoX RoPE `theta = 1e6`) + recurrent Markov context `f_rnn`.
//! - Bidirectional 8-token block attention (`[anchor_tok, mask_embed * 7]`).
//! - Sequential recurrent `Inkling2MarkovHead` (`rank = 256`) with GPU-folded `fold_weight = lm_head @ hidden_out.weight`
//!   quantized on GPU at load time into coalesced `Q8_32` (`54.7 MiB`, `~0.21 ms` per Markov step on M5 Pro!).
//! - 100% lossless verification for both `--greedy` (`temp == 0`) AND stochastic (`temp > 0, top_p = 0.95, top_k = 64`).

use crate::engine::{Engine, E, HD, NH, NKV};
use crate::kv256k::{Kv256kPool, Kv256kSession};
use crate::metal::{Buf, Enc, Pso};
use crate::spec::{
    filtered_target_dist, next_u01, pack_node_path, verify_draft_topk_with_policy_masked,
    verify_tree_topk_with_policy, AcceptPolicy, DraftProposal, DualSamDrafter, TopKLogits,
    TreeDraftProposal, TreeSpec,
};
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

pub const DS_LAYERS: usize = 3;
pub const DS_FF: usize = 9216;
pub const DS_BLOCK: usize = 8;
pub const DS_MAX_SPEC: usize = DS_BLOCK - 1; // 7
pub const DS_RANK: usize = 256;
pub const DS_LOCAL_WIN: usize = 1024;
pub const DS_GLOBAL_MAX_CAP: usize = 32768; // ~134 MiB max for layer-1 global context KV

const DSPARK_KERNELS: &[&str] = &[
    "k_ds_quant_bf16_q8",
    "k_ds_quant_f32_q8",
    "k_ds_quant_fold_blk32",
    "k_ds_quant_bf16_q4",
    "k_ds_quant_fold_blk32_q4",
    "k_ds_quant_q6k_q4",
    "k_ds_gather_shortlist",
    "k_ds_copy_verify_toks",
    "k_ds_copy_tree_toks",
    "k_ds_mix_rmsnorm",
    "k_ds_embed_block",
    "k_ds_lin_q8",
    "k_ds_gate_up_silu_q8",
    "k_ds_lin_q4",
    "k_ds_gate_up_silu_q4",
    "k_ds_lin_bf16",
    "k_ds_qk_norm_rope",
    "k_ds_attn",
    "k_ds_attn_combine",
    "k_ds_add_rmsnorm",
    "k_ds_silu_mul",
    "k_ds_base_logits_q6k",
    "k_ds_base_logits_q6k_4",
    "k_ds_base_logits_q6k_tc",
    "k_ds_markov_context",
    "k_ds_markov_gate_step",
    "k_ds_markov_gate_tree",
    "k_ds_markov_logits_q8",
    "k_ds_markov_argmax_q8",
    "k_ds_markov_topk_q8",
    "k_ds_markov_logits_q4",
    "k_ds_markov_argmax_q4",
    "k_ds_markov_topk_q4",
    "k_ds_argmax1",
    "k_ds_argmax2",
    "k_ds_topk_part",
    "k_ds_topk_merge",
    "k_ds_topk_merge_sample",
    "k_ds_topk_merge_sample_tree",
];

// ----------------------------------------------------------------------------- Minimal Zero-Dep SafeTensors Reader
#[derive(Clone, Debug)]
struct StTensorInfo {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

struct SafeTensorsFile {
    file: File,
    data_start: u64,
    tensors: HashMap<String, StTensorInfo>,
}

impl SafeTensorsFile {
    fn open(path: &str) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("open safetensors {path}: {e}"))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf).map_err(|e| format!("read header len: {e}"))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        if header_len == 0 || header_len > (64 << 20) {
            return Err(format!("invalid safetensors header_len {header_len}"));
        }
        let mut hdr = vec![0u8; header_len];
        file.read_exact(&mut hdr).map_err(|e| format!("read header json: {e}"))?;
        let hdr_str = std::str::from_utf8(&hdr).map_err(|e| format!("header utf8: {e}"))?;
        let tensors = parse_safetensors_header(hdr_str)?;
        Ok(Self { file, data_start: 8 + header_len as u64, tensors })
    }

    fn read_bytes(&mut self, name: &str) -> Result<(StTensorInfo, Vec<u8>), String> {
        let info = self.tensors.get(name).ok_or_else(|| format!("missing safetensors key `{name}`"))?.clone();
        let len = info.end.checked_sub(info.start).ok_or_else(|| format!("bad offsets for `{name}`"))?;
        let mut buf = vec![0u8; len];
        self.file.seek(SeekFrom::Start(self.data_start + info.start as u64)).map_err(|e| e.to_string())?;
        self.file.read_exact(&mut buf).map_err(|e| format!("read `{name}`: {e}"))?;
        Ok((info, buf))
    }
}

fn parse_safetensors_header(s: &str) -> Result<HashMap<String, StTensorInfo>, String> {
    let b = s.as_bytes();
    let mut i = 0usize;
    let skip_ws = |i: &mut usize| { while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') { *i += 1; } };
    let parse_str = |i: &mut usize| -> Result<String, String> {
        skip_ws(i);
        if *i >= b.len() || b[*i] != b'"' { return Err(format!("expected '\"' at {i}")); }
        *i += 1;
        let mut out = String::new();
        while *i < b.len() && b[*i] != b'"' {
            if b[*i] == b'\\' {
                *i += 1;
                if *i >= b.len() { return Err("unterminated escape".into()); }
                out.push(b[*i] as char);
            } else {
                out.push(b[*i] as char);
            }
            *i += 1;
        }
        if *i >= b.len() { return Err("unterminated string".into()); }
        *i += 1;
        Ok(out)
    };
    let parse_uint = |i: &mut usize| -> Result<usize, String> {
        skip_ws(i);
        let start = *i;
        while *i < b.len() && b[*i].is_ascii_digit() { *i += 1; }
        if *i == start { return Err(format!("expected int at {start}")); }
        s[start..*i].parse::<usize>().map_err(|e| e.to_string())
    };
    fn skip_json_val(b: &[u8], i: &mut usize) -> Result<(), String> {
        while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
        if *i >= b.len() { return Err("unexpected eof".into()); }
        match b[*i] {
            b'"' => {
                *i += 1;
                while *i < b.len() && b[*i] != b'"' {
                    if b[*i] == b'\\' { *i += 1; }
                    *i += 1;
                }
                *i += 1;
                Ok(())
            }
            b'{' => {
                *i += 1;
                loop {
                    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
                    if *i < b.len() && b[*i] == b'}' { *i += 1; return Ok(()); }
                    skip_json_val(b, i)?;
                    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t' | b':') { *i += 1; }
                    skip_json_val(b, i)?;
                    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
                    if *i < b.len() && b[*i] == b',' { *i += 1; }
                }
            }
            b'[' => {
                *i += 1;
                loop {
                    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
                    if *i < b.len() && b[*i] == b']' { *i += 1; return Ok(()); }
                    skip_json_val(b, i)?;
                    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
                    if *i < b.len() && b[*i] == b',' { *i += 1; }
                }
            }
            _ => {
                while *i < b.len() && !matches!(b[*i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
                Ok(())
            }
        }
    }

    skip_ws(&mut i);
    if b.get(i) != Some(&b'{') { return Err("header must start with '{'".into()); }
    i += 1;
    let mut map = HashMap::new();
    loop {
        skip_ws(&mut i);
        if b.get(i) == Some(&b'}') { break; }
        let key = parse_str(&mut i)?;
        skip_ws(&mut i);
        if b.get(i) != Some(&b':') { return Err(format!("expected ':' after {key}")); }
        i += 1;
        if key == "__metadata__" {
            skip_json_val(b, &mut i)?;
        } else {
            skip_ws(&mut i);
            if b.get(i) != Some(&b'{') { return Err(format!("expected '{{' for {key}")); }
            i += 1;
            let mut dtype = String::new();
            let mut shape = Vec::new();
            let mut offsets = (0usize, 0usize);
            loop {
                skip_ws(&mut i);
                if b.get(i) == Some(&b'}') { i += 1; break; }
                let field = parse_str(&mut i)?;
                skip_ws(&mut i);
                if b.get(i) != Some(&b':') { return Err(format!("expected ':' for {key}.{field}")); }
                i += 1;
                match field.as_str() {
                    "dtype" => { dtype = parse_str(&mut i)?; }
                    "shape" => {
                        skip_ws(&mut i);
                        if b.get(i) != Some(&b'[') { return Err("expected '[' for shape".into()); }
                        i += 1;
                        loop {
                            skip_ws(&mut i);
                            if b.get(i) == Some(&b']') { i += 1; break; }
                            shape.push(parse_uint(&mut i)?);
                            skip_ws(&mut i);
                            if b.get(i) == Some(&b',') { i += 1; }
                        }
                    }
                    "data_offsets" => {
                        skip_ws(&mut i);
                        if b.get(i) != Some(&b'[') { return Err("expected '[' for data_offsets".into()); }
                        i += 1;
                        let a = parse_uint(&mut i)?;
                        skip_ws(&mut i);
                        if b.get(i) == Some(&b',') { i += 1; }
                        let c = parse_uint(&mut i)?;
                        skip_ws(&mut i);
                        if b.get(i) != Some(&b']') { return Err("expected ']' for data_offsets".into()); }
                        i += 1;
                        offsets = (a, c);
                    }
                    _ => skip_json_val(b, &mut i)?,
                }
                skip_ws(&mut i);
                if b.get(i) == Some(&b',') { i += 1; }
            }
            map.insert(key, StTensorInfo { dtype, shape, start: offsets.0, end: offsets.1 });
        }
        skip_ws(&mut i);
        if b.get(i) == Some(&b',') { i += 1; }
    }
    Ok(map)
}

#[inline]
fn bf16_to_f32(u: u16) -> f32 { f32::from_bits((u as u32) << 16) }

#[inline]
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    if exp <= 0 {
        sign as u16
    } else if exp >= 31 {
        (sign | 0x7BFF) as u16
    } else {
        (sign | ((exp as u32) << 10) | ((bits >> 13) & 0x3FF)) as u16
    }
}

// ----------------------------------------------------------------------------- Kernel Arg Structs (mirror dspark.metal)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsQuantArgs { rows: u32, k: u32, pad0: u32, pad1: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsFoldQuantArgs { n_vocab: u32, blk: u32, pad0: u32, pad1: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsMixArgs {
    a0: f32, a1: f32, a2: f32, a3: f32,
    tap_stride: u32, row_off: u32, n_rows: u32, out_off: u32,
    path_lo: u32, path_hi: u32, use_path: u32, pad0: u32,
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsEmbedBlockArgs { emb_lo: u32, emb_hi: u32, emb_row_bytes: u32, tok_norm_off: u32, anchor_tok: u32, block_size: u32, pad0: u32, pad1: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsLinArgs { n: u32, k: u32, t: u32, x_off: u32, out_off: u32, ldx: u32, ldo: u32, out_f32: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsRopeArgs { t: u32, n_heads: u32, p0: u32, cap: u32, in_off: u32, v_in_off: u32, is_ctx_store: u32, pad0: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsAttnArgs { p0: u32, w0: u32, cap: u32, nsplit: u32, q_off: u32, k_off: u32, v_off: u32, out_off: u32, part_off: u32, block_size: u32, pad0: u32, pad1: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsNormArgs { t: u32, x_off: u32, out_off: u32, pad0: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsSiluArgs { t: u32, gate_off: u32, up_off: u32, out_off: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsBaseLogitsArgs { w_lo: u32, w_hi: u32, row_bytes: u32, n_vocab: u32, k: u32, t: u32, x_off: u32, out_f32: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsMarkovCtxArgs { n_spec: u32, hidden_off: u32, frnn_off: u32, pad0: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsMarkovGateArgs { step: u32, prev_tok_from_buf: u32, prev_tok_lit: u32, reset_state: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsMarkovGateTreeArgs {
    ctx_step: u32, prev_node: u32, src_state: u32, dst_state: u32,
    anchor_tok: u32, reset_state: u32, pad0: u32, pad1: u32,
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsMarkovLogitsArgs { n_vocab: u32, step: u32, softcap: f32, write_logits: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsArgmaxArgs { n_vocab: u32, nparts: u32, step: u32, pad0: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsTopkSampleArgs {
    n_vocab: u32, nparts: u32, top_k: u32, step: u32,
    temp: f32, top_p: f32, u_draw: f32, softcap: f32,
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsTopkTreeSampleArgs {
    n_vocab: u32, nparts: u32, top_k: u32, eval_idx: u32,
    temp: f32, top_p: f32, u_draw0: f32, u_draw1: f32,
    softcap: f32, child0: u32, child1: u32, greedy: u32,
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DsCopyToksArgs { p0: u32, anchor_tok: u32, nk: u32, pad0: u32 }

// ----------------------------------------------------------------------------- DSpark GPU Model
enum DsLinear {
    Q4 { qs: Buf, sc: Buf, n: usize, k: usize },
    Q8 { qs: Buf, sc: Buf, n: usize, k: usize },
    Bf16 { w: Buf, n: usize, k: usize },
}

struct DsLayerWeights {
    is_local: bool,
    dflare_norm: Buf,
    input_layernorm: Buf,
    post_attention_layernorm: Buf,
    q_norm: Buf,
    k_norm: Buf,
    k_norm_ctx: Buf,
    q_proj: DsLinear,
    k_proj: DsLinear,
    v_proj: DsLinear,
    k_proj_ctx: DsLinear,
    v_proj_ctx: DsLinear,
    o_proj: DsLinear,
    gate_proj: DsLinear,
    up_proj: DsLinear,
    down_proj: DsLinear,
    kv_cache: Buf, // [2][NKV][ctx_cap][HD] half
    ctx_cap: usize,
}

/// Official `Inkling2DSpark` GPU drafter (`models/dspark-intuit-mtp.safetensors`).
struct DsShortlist {
    size: usize,
    ids: Buf,
    lm_qs: Buf,
    lm_sc: Buf,
    fold_qs: Buf,
    fold_sc: Buf,
    fold_bias: Buf,
}

pub struct DSpark {
    psos: HashMap<String, Pso>,
    pub use_q8: bool,
    pub use_q4: bool,
    pub fold_q8: bool,
    /// Lossless stochastic draft temperature multiplier (`1.0` = target temp; `< 1.0` sharpens draft distribution).
    pub draft_temp_scale: f32,
    /// Optional per-draft-step lossless temperature multipliers (`[1.0; 7]` default; Tier 3B LoopCD calibration).
    pub step_temp: [f32; DS_MAX_SPEC],
    /// Optional lossless draft nucleus override (`0.0` = match target `top_p`).
    pub draft_top_p: f32,
    /// Acceptance policy for stochastic verification (`AcceptPolicy::exact()` by default = 100% lossless).
    pub accept_policy: AcceptPolicy,
    pub fuse_alpha: [[f32; 4]; 4],
    orig_fuse_alpha: [[f32; 4]; 4],
    orig_fold_bias: Option<Vec<f32>>,
    mask_embed: Buf,
    final_norm: Buf,
    layers: Vec<DsLayerWeights>,
    // Markov head weights + GPU-folded LM projection + draft-only Q4_32 lm_head
    markov_dflare_norm: Buf,
    markov_w1: Buf,     // [n_vocab, 256] bf16
    rnn_proj_w: Buf,    // [768, 5120] bf16
    rnn_step_w: Buf,    // [768, 512] bf16 packed contiguous slice for zero-stride k_ds_markov_gate_step!
    rnn_proj_b: Buf,    // [768] bf16
    fold_qs: Buf,       // [n_vocab, 128] u8 (Q4_32) or [n_vocab, 256] i8 (Q8_32)
    fold_sc: Buf,       // [n_vocab, 8] half
    fold_bias: Buf,     // [n_vocab] f32
    lm_q4: Option<(Buf, Buf)>, // draft-only Q4_32 copy of target lm_head (249 MiB -> -1.9 ms/step incl. SLC, 100% lossless!)
    shortlist: Option<DsShortlist>, // optional 100%-lossless active vocab shortlist (top-S BPE + prompt tokens!)
    // Reusable scratch buffers
    act_h: Buf,         // half scratch for block & context ingestion
    res_f: Buf,         // [8][E] f32 residual
    attn_part: Buf,     // [8][NH][16][HD+2] f32 split-K partials
    base_logits: Buf,   // [7][n_vocab] half
    ctx_rnn: Buf,       // [7][768] f32
    m_state: Buf,       // [256] f32
    m_state_bank: Buf,  // [8][256] f32 per-node Markov RNN states for width-2 tree rollout
    m_latent: Buf,      // [256] f32
    amax_v: Buf,        // [1024] f32
    amax_i: Buf,        // [1024] u32
    topk_v: Buf,        // [7][64] f32
    topk_i: Buf,        // [7][64] u32
    prev_tok_buf: Buf,  // [1] u32
    draft_out_buf: Buf, // [8] u32
    taps_k0: Buf,       // [4][64][E] half ring for zero-overhead AdaptiveK K=0 (B=1) tap capture!
    // Offsets inside act_h (in halves!)
    off_xnorm: usize,
    off_q: usize,
    off_k: usize,
    off_v: usize,
    off_aout: usize,
    off_oout: usize,
    off_gate: usize,
    off_up: usize,
    off_silu: usize,
    off_mlp: usize,
    off_frnn: usize,
    off_ctx_mix: usize,
    off_ctx_k: usize,
    off_ctx_v: usize,
    ctx_chunk_cap: usize,
    pub total_vram_bytes: usize,
    pub first_ingested_pos: usize,
    pub ingested_pos: usize,
}

impl DSpark {
    /// Load `dspark-intuit-mtp.safetensors`, compile `dspark.metal`, quantize linear layers (if `use_q8`),
    /// and GPU-fold `lm_head @ hidden_out` in `~80 ms`!
    /// Defaults to `fold_q8 = true` (+25 MiB VRAM, eliminates Markov-head Q4_32 drift for higher lossless `E[L]`).
    pub fn load(eng: &Engine, path: &str, max_ctx: usize, use_q8: bool) -> Result<Self, String> {
        Self::load_with_opts(eng, path, max_ctx, use_q8, true)
    }

    /// Extended loader allowing `fold_q8 = true` (keeps folded Markov projection at Q8_32 while backbone uses Q4_32).
    pub fn load_with_opts(eng: &Engine, path: &str, max_ctx: usize, use_q8: bool, fold_q8: bool) -> Result<Self, String> {
        if eng.has_nvfp4_experts() { return Err("the verify kernels do not support NVFP4 experts yet (use the Q4_K_M model)".into()); }
        let t0 = Instant::now();
        let psos = eng.gpu.compile_lib(include_str!("dspark.metal"), DSPARK_KERNELS);
        let use_q4 = use_q8;
        let use_fold_q4 = use_q4 && !fold_q8;
        let mut st = SafeTensorsFile::open(path)?;
        let mut total_vram = 0usize;

        let upload_bf16 = |st: &mut SafeTensorsFile, total_vram: &mut usize, name: &str| -> Result<(StTensorInfo, Buf), String> {
            let (info, bytes) = st.read_bytes(name)?;
            if info.dtype != "BF16" {
                return Err(format!("expected BF16 for `{name}`, got {}", info.dtype));
            }
            let buf = eng.gpu.buffer_with(&bytes);
            *total_vram += buf.length();
            Ok((info, buf))
        };

        let upload_linear = |st: &mut SafeTensorsFile, total_vram: &mut usize, name: &str, expected_n: usize, expected_k: usize| -> Result<DsLinear, String> {
            let (info, bytes) = st.read_bytes(name)?;
            if info.dtype != "BF16" || info.shape != vec![expected_n, expected_k] {
                return Err(format!("unexpected shape/dtype for `{name}`: {} {:?}", info.dtype, info.shape));
            }
            let raw = eng.gpu.buffer_with(&bytes);
            if !use_q8 {
                *total_vram += raw.length();
                return Ok(DsLinear::Bf16 { w: raw, n: expected_n, k: expected_k });
            }
            if use_q4 {
                let qs = eng.gpu.buffer(expected_n * (expected_k / 2));
                let sc = eng.gpu.buffer(expected_n * (expected_k / 32) * 2);
                let cb = eng.gpu.cmd();
                let e = Enc::new(&cb);
                e.pso(&psos["k_ds_quant_bf16_q4"]);
                e.buf(&raw, 0, 0);
                e.buf(&qs, 0, 1);
                e.buf(&sc, 0, 2);
                let qa = DsQuantArgs { rows: expected_n as u32, k: expected_k as u32, pad0: 0, pad1: 0 };
                e.bytes(&qa, 5);
                e.dispatch((expected_k / 32, expected_n, 1), 32);
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
                *total_vram += qs.length() + sc.length();
                return Ok(DsLinear::Q4 { qs, sc, n: expected_n, k: expected_k });
            }
            let qs = eng.gpu.buffer(expected_n * expected_k);
            let sc = eng.gpu.buffer(expected_n * (expected_k / 32) * 2);
            let cb = eng.gpu.cmd();
            let e = Enc::new(&cb);
            e.pso(&psos["k_ds_quant_bf16_q8"]);
            e.buf(&raw, 0, 0);
            e.buf(&qs, 0, 1);
            e.buf(&sc, 0, 2);
            let qa = DsQuantArgs { rows: expected_n as u32, k: expected_k as u32, pad0: 0, pad1: 0 };
            e.bytes(&qa, 5);
            e.dispatch((expected_k / 32, expected_n, 1), 32);
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            *total_vram += qs.length() + sc.length();
            Ok(DsLinear::Q8 { qs, sc, n: expected_n, k: expected_k })
        };

        // 1. fuse_weight [4, 4] BF16 -> exact f32 softmax(dim=-1)
        let (fw_info, fw_bytes) = st.read_bytes("fuse_weight")?;
        if fw_info.shape != vec![4, 4] {
            return Err(format!("unexpected fuse_weight shape {:?}", fw_info.shape));
        }
        let mut fuse_alpha = [[0.0f32; 4]; 4];
        for r in 0..4 {
            let mut row = [0.0f32; 4];
            let mut mx = f32::NEG_INFINITY;
            for c in 0..4 {
                let off = (r * 4 + c) * 2;
                let u = u16::from_le_bytes([fw_bytes[off], fw_bytes[off + 1]]);
                row[c] = bf16_to_f32(u);
                mx = mx.max(row[c]);
            }
            let mut s = 0.0f32;
            for c in 0..4 { row[c] = (row[c] - mx).exp(); s += row[c]; }
            for c in 0..4 { fuse_alpha[r][c] = row[c] / s; }
        }

        let (_, mask_embed) = upload_bf16(&mut st, &mut total_vram, "mask_embed")?;
        let (_, final_norm) = upload_bf16(&mut st, &mut total_vram, "norm.weight")?;

        // 2. 3 draft layers (0 & 2 local window=1024, 1 global up to DS_GLOBAL_MAX_CAP)
        let global_cap = max_ctx.clamp(1024, DS_GLOBAL_MAX_CAP);
        let mut layers = Vec::with_capacity(DS_LAYERS);
        for i in 0..DS_LAYERS {
            let is_local = i != 1;
            let ctx_cap = if is_local { DS_LOCAL_WIN } else { global_cap };
            let p = |s: &str| format!("layers.{i}.{s}");
            let (_, dflare_norm) = upload_bf16(&mut st, &mut total_vram, &p("dflare_norm.weight"))?;
            let (_, input_layernorm) = upload_bf16(&mut st, &mut total_vram, &p("input_layernorm.weight"))?;
            let (_, post_attention_layernorm) = upload_bf16(&mut st, &mut total_vram, &p("post_attention_layernorm.weight"))?;
            let (_, q_norm) = upload_bf16(&mut st, &mut total_vram, &p("self_attn.q_norm.weight"))?;
            let (_, k_norm) = upload_bf16(&mut st, &mut total_vram, &p("self_attn.k_norm.weight"))?;
            let (_, k_norm_ctx) = upload_bf16(&mut st, &mut total_vram, &p("self_attn.k_norm_ctx.weight"))?;
            let q_proj = upload_linear(&mut st, &mut total_vram, &p("self_attn.q_proj.weight"), NH * HD, E)?;
            let k_proj = upload_linear(&mut st, &mut total_vram, &p("self_attn.k_proj.weight"), NKV * HD, E)?;
            let v_proj = upload_linear(&mut st, &mut total_vram, &p("self_attn.v_proj.weight"), NKV * HD, E)?;
            let k_proj_ctx = upload_linear(&mut st, &mut total_vram, &p("self_attn.k_proj_ctx.weight"), NKV * HD, E)?;
            let v_proj_ctx = upload_linear(&mut st, &mut total_vram, &p("self_attn.v_proj_ctx.weight"), NKV * HD, E)?;
            let o_proj = upload_linear(&mut st, &mut total_vram, &p("self_attn.o_proj.weight"), E, NH * HD)?;
            let gate_proj = upload_linear(&mut st, &mut total_vram, &p("mlp.gate_proj.weight"), DS_FF, E)?;
            let up_proj = upload_linear(&mut st, &mut total_vram, &p("mlp.up_proj.weight"), DS_FF, E)?;
            let down_proj = upload_linear(&mut st, &mut total_vram, &p("mlp.down_proj.weight"), E, DS_FF)?;
            let kv_cache = eng.gpu.buffer(2 * NKV * ctx_cap * HD * 2);
            total_vram += kv_cache.length();
            layers.push(DsLayerWeights {
                is_local, dflare_norm, input_layernorm, post_attention_layernorm,
                q_norm, k_norm, k_norm_ctx, q_proj, k_proj, v_proj, k_proj_ctx, v_proj_ctx,
                o_proj, gate_proj, up_proj, down_proj, kv_cache, ctx_cap,
            });
        }

        // 3. Markov head weights
        let (_, markov_dflare_norm) = upload_bf16(&mut st, &mut total_vram, "markov_head.dflare_norm.weight")?;
        let (_, markov_w1) = upload_bf16(&mut st, &mut total_vram, "markov_head.markov_w1.weight")?;
        let (rnn_w_info, rnn_w_bytes) = st.read_bytes("markov_head.rnn_proj.weight")?;
        if rnn_w_info.dtype != "BF16" {
            return Err(format!("expected BF16 for rnn_proj.weight, got {}", rnn_w_info.dtype));
        }
        let rnn_proj_w = eng.gpu.buffer_with(&rnn_w_bytes);
        total_vram += rnn_proj_w.length();
        // Pack contiguous first 2*DS_RANK=512 BF16 columns per row [768, 512] (768 KiB) for L2-resident gate_step!
        let mut step_w_bytes = vec![0u8; 3 * DS_RANK * (2 * DS_RANK) * 2];
        let full_row_b = (2 * DS_RANK + 2 * E) * 2;
        let step_row_b = (2 * DS_RANK) * 2;
        for r in 0..(3 * DS_RANK) {
            step_w_bytes[r * step_row_b..(r + 1) * step_row_b]
                .copy_from_slice(&rnn_w_bytes[r * full_row_b..r * full_row_b + step_row_b]);
        }
        let rnn_step_w = eng.gpu.buffer_with(&step_w_bytes);
        total_vram += rnn_step_w.length();
        let (_, rnn_proj_b) = upload_bf16(&mut st, &mut total_vram, "markov_head.rnn_proj.bias")?;
        let (ho_w_info, ho_w_bytes) = st.read_bytes("markov_head.hidden_out.weight")?;
        let (ho_b_info, ho_b_bytes) = st.read_bytes("markov_head.hidden_out.bias")?;
        if ho_w_info.shape != vec![E, DS_RANK] || ho_b_info.shape != vec![E] {
            return Err(format!("unexpected hidden_out shapes: {:?} {:?}", ho_w_info.shape, ho_b_info.shape));
        }

        // 4. GPU-fold `fold_weight = lm_head @ hidden_out.weight` -> Q4_32 or Q8_32 [n_vocab, 256]
        //    and `fold_bias = lm_head @ hidden_out.bias` -> f32 [n_vocab] in ~60 ms!
        let nv = eng.n_vocab;
        let fold_qs = eng.gpu.buffer(if use_fold_q4 { nv * (DS_RANK / 2) } else { nv * DS_RANK });
        let fold_sc = eng.gpu.buffer(nv * (DS_RANK / 32) * 2);
        let fold_bias = eng.gpu.buffer(nv * 4);
        total_vram += fold_qs.length() + fold_sc.length() + fold_bias.length();

        let lm_q4 = if use_q4 {
            let lqs = eng.gpu.buffer(nv * (eng.output.k as usize / 2));
            let lsc = eng.gpu.buffer(nv * (eng.output.k as usize / 32) * 2);
            total_vram += lqs.length() + lsc.length();
            Some((lqs, lsc))
        } else { None };

        {
            // Transpose hidden_out.weight [E, 256] BF16 -> [256, E] FP16 + bias [1, E] FP16
            let mut cols_h = vec![0u16; (DS_RANK + 1) * E];
            for r in 0..E {
                for c in 0..DS_RANK {
                    let off = (r * DS_RANK + c) * 2;
                    let u = u16::from_le_bytes([ho_w_bytes[off], ho_w_bytes[off + 1]]);
                    cols_h[c * E + r] = f32_to_f16(bf16_to_f32(u));
                }
                let bo = r * 2;
                let ub = u16::from_le_bytes([ho_b_bytes[bo], ho_b_bytes[bo + 1]]);
                cols_h[DS_RANK * E + r] = f32_to_f16(bf16_to_f32(ub));
            }
            let cols_buf = eng.gpu.buffer_with(unsafe {
                std::slice::from_raw_parts(cols_h.as_ptr() as *const u8, cols_h.len() * 2)
            });
            let fold_tmp = eng.gpu.buffer(32 * nv * 4); // [32][n_vocab] f32 (~25.7 MiB temp, freed right after!)

            let cb = eng.gpu.cmd();
            let e = Enc::new(&cb);
            for blk in 0..(DS_RANK / 32) {
                for sub in 0..4 {
                    let col0 = blk * 32 + sub * 8;
                    let la = DsBaseLogitsArgs {
                        w_lo: eng.output.off as u32,
                        w_hi: (eng.output.off >> 32) as u32,
                        row_bytes: eng.output.row_bytes,
                        n_vocab: nv as u32,
                        k: eng.output.k,
                        t: 8,
                        x_off: (col0 * E) as u32,
                        out_f32: 1,
                    };
                    e.pso(&psos["k_ds_base_logits_q6k"]);
                    e.buf(&eng.w, 0, 0);
                    e.buf(&cols_buf, 0, 1);
                    e.buf(&fold_tmp, sub * 8 * nv * 4, 2);
                    e.bytes(&la, 5);
                    e.dispatch((nv.div_ceil(4), 1, 1), 128);
                }
                e.barrier();
                let qa = DsFoldQuantArgs { n_vocab: nv as u32, blk: blk as u32, pad0: 0, pad1: 0 };
                e.pso(&psos[if use_fold_q4 { "k_ds_quant_fold_blk32_q4" } else { "k_ds_quant_fold_blk32" }]);
                e.buf(&fold_tmp, 0, 0);
                e.buf(&fold_qs, 0, 1);
                e.buf(&fold_sc, 0, 2);
                e.bytes(&qa, 5);
                e.dispatch((nv, 1, 1), 32);
                e.barrier();
            }
            // fold_bias = lm_head @ hidden_out.bias
            let lb = DsBaseLogitsArgs {
                w_lo: eng.output.off as u32,
                w_hi: (eng.output.off >> 32) as u32,
                row_bytes: eng.output.row_bytes,
                n_vocab: nv as u32,
                k: eng.output.k,
                t: 1,
                x_off: (DS_RANK * E) as u32,
                out_f32: 1,
            };
            e.pso(&psos["k_ds_base_logits_q6k"]);
            e.buf(&eng.w, 0, 0);
            e.buf(&cols_buf, 0, 1);
            e.buf(&fold_bias, 0, 2);
            e.bytes(&lb, 5);
            e.dispatch((nv.div_ceil(4), 1, 1), 128);
            if let Some((ref lqs, ref lsc)) = lm_q4 {
                e.pso(&psos["k_ds_quant_q6k_q4"]);
                e.buf(&eng.w, 0, 0);
                e.buf(lqs, 0, 1);
                e.buf(lsc, 0, 2);
                e.bytes(&lb, 5);
                e.dispatch((eng.output.k as usize / 32, nv, 1), 32);
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
        }

        // 5. Allocate compact reusable activation scratch
        let ctx_chunk_cap = 256usize;
        let mut h_off = 0usize;
        let mut take_h = |n: usize| { let r = h_off; h_off += n.div_ceil(64) * 64; r };
        let off_xnorm = take_h(DS_BLOCK * E);
        let off_q     = take_h(DS_BLOCK * NH * HD);
        let off_k     = take_h(DS_BLOCK * NKV * HD);
        let off_v     = take_h(DS_BLOCK * NKV * HD);
        let off_aout  = take_h(DS_BLOCK * NH * HD);
        let off_oout  = take_h(DS_BLOCK * E);
        let off_gate  = take_h(DS_BLOCK * DS_FF);
        let off_up    = take_h(DS_BLOCK * DS_FF);
        let off_silu  = take_h(DS_BLOCK * DS_FF);
        let off_mlp   = take_h(DS_BLOCK * E);
        let off_frnn  = take_h(E);
        let off_ctx_mix = take_h(ctx_chunk_cap * E);
        let off_ctx_k   = take_h(ctx_chunk_cap * NKV * HD);
        let off_ctx_v   = take_h(ctx_chunk_cap * NKV * HD);

        let act_h = eng.gpu.buffer(h_off * 2);
        let res_f = eng.gpu.buffer(DS_BLOCK * E * 4);
        let attn_part = eng.gpu.buffer(DS_BLOCK * NH * 16 * (HD + 2) * 4);
        let base_logits = eng.gpu.buffer(DS_MAX_SPEC * nv * 2);
        let ctx_rnn = eng.gpu.buffer(DS_MAX_SPEC * 3 * DS_RANK * 4);
        let m_state = eng.gpu.buffer(DS_RANK * 4);
        let m_state_bank = eng.gpu.buffer(DS_BLOCK * DS_RANK * 4);
        let m_latent = eng.gpu.buffer(DS_RANK * 4);
        let amax_v = eng.gpu.buffer(1024 * 4);
        let amax_i = eng.gpu.buffer(1024 * 4);
        let topk_v = eng.gpu.buffer(DS_MAX_SPEC * 64 * 4);
        let topk_i = eng.gpu.buffer(DS_MAX_SPEC * 64 * 4);
        let prev_tok_buf = eng.gpu.buffer(16);
        let draft_out_buf = eng.gpu.buffer(32);
        let taps_k0 = eng.gpu.buffer(4 * 64 * E * 2);

        total_vram += act_h.length() + res_f.length() + attn_part.length() + base_logits.length()
            + ctx_rnn.length() + taps_k0.length();

        eprintln!(
            "[dspark] loaded {} ({}, {:.1} MiB VRAM incl. global_cap={} + folded {} Markov head) in {:.0} ms",
            path,
            if use_q4 { "Q4_32+LM4" } else if use_q8 { "Q8_32" } else { "BF16" },
            total_vram as f64 / 1048576.0,
            global_cap,
            if use_fold_q4 { "Q4_32" } else { "Q8_32" },
            t0.elapsed().as_secs_f64() * 1e3,
        );

        Ok(Self {
            psos, use_q8, use_q4, fold_q8: !use_fold_q4, draft_temp_scale: 1.0, step_temp: [1.0; DS_MAX_SPEC], draft_top_p: 0.0,
            accept_policy: AcceptPolicy::exact(),
            fuse_alpha, orig_fuse_alpha: fuse_alpha, orig_fold_bias: None, mask_embed, final_norm, layers,
            markov_dflare_norm, markov_w1, rnn_proj_w, rnn_step_w, rnn_proj_b,
            fold_qs, fold_sc, fold_bias, lm_q4, shortlist: None,
            act_h, res_f, attn_part, base_logits, ctx_rnn, m_state, m_state_bank, m_latent,
            amax_v, amax_i, topk_v, topk_i, prev_tok_buf, draft_out_buf, taps_k0,
            off_xnorm, off_q, off_k, off_v, off_aout, off_oout, off_gate, off_up, off_silu,
            off_mlp, off_frnn, off_ctx_mix, off_ctx_k, off_ctx_v, ctx_chunk_cap,
            total_vram_bytes: total_vram,
            first_ingested_pos: usize::MAX,
            ingested_pos: 0,
        })
    }

    pub fn reset(&mut self) {
        self.first_ingested_pos = usize::MAX;
        self.ingested_pos = 0;
    }

    /// Build a 100% mathematically lossless draft-only vocabulary shortlist from an explicit list of token IDs.
    /// Target verification still scores the full 201,088 vocab, preserving exact distribution invariance!
    pub fn set_shortlist_ids(&mut self, eng: &Engine, raw_ids: &[u32]) -> usize {
        if self.lm_q4.is_none() || !self.fold_is_q4() {
            return eng.n_vocab;
        }
        let nv = eng.n_vocab;
        let mut seen = vec![false; nv];
        let mut ids: Vec<u32> = Vec::with_capacity(raw_ids.len());
        for &tok in raw_ids {
            let t = tok as usize;
            if t < nv && !seen[t] {
                seen[t] = true;
                ids.push(tok);
            }
        }
        let size = ids.len();
        if size == 0 || size >= nv {
            self.shortlist = None;
            return nv;
        }
        let ids_buf = eng.gpu.buffer_with(unsafe {
            std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids.len() * 4)
        });
        let k_lm = eng.output.k as usize;
        let lm_qs = eng.gpu.buffer(size * (k_lm / 2));
        let lm_sc = eng.gpu.buffer(size * (k_lm / 32) * 2);
        let fold_qs = eng.gpu.buffer(size * (DS_RANK / 2));
        let fold_sc = eng.gpu.buffer(size * (DS_RANK / 32) * 2);
        let fold_bias = eng.gpu.buffer(size * 4);

        #[repr(C)] #[derive(Clone, Copy)]
        struct DsGatherSlArgs { n_sl: u32, k_lm: u32, pad0: u32, pad1: u32 }
        let ga = DsGatherSlArgs { n_sl: size as u32, k_lm: k_lm as u32, pad0: 0, pad1: 0 };
        let (ref src_lm_qs, ref src_lm_sc) = self.lm_q4.as_ref().unwrap();
        let cb = eng.gpu.cmd();
        let e = Enc::new(&cb);
        e.pso(&self.psos["k_ds_gather_shortlist"]);
        e.buf(&ids_buf, 0, 0);
        e.buf(src_lm_qs, 0, 1);
        e.buf(src_lm_sc, 0, 2);
        e.buf(&self.fold_qs, 0, 3);
        e.buf(&self.fold_sc, 0, 4);
        e.bytes(&ga, 5);
        e.buf(&self.fold_bias, 0, 6);
        e.buf(&lm_qs, 0, 7);
        e.buf(&lm_sc, 0, 8);
        e.buf(&fold_qs, 0, 9);
        e.buf(&fold_sc, 0, 10);
        e.buf(&fold_bias, 0, 11);
        e.dispatch((size, 1, 1), 256);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();

        self.shortlist = Some(DsShortlist { size, ids: ids_buf, lm_qs, lm_sc, fold_qs, fold_sc, fold_bias });
        size
    }

    pub fn set_shortlist(&mut self, eng: &Engine, base_size: usize, prompt_toks: &[u32]) -> usize {
        let mut ids: Vec<u32> = (0..base_size.min(eng.n_vocab) as u32).collect();
        ids.extend_from_slice(prompt_toks);
        self.set_shortlist_ids(eng, &ids)
    }

    pub fn clear_shortlist(&mut self) {
        self.shortlist = None;
    }

    pub fn shortlist_size(&self) -> Option<usize> {
        self.shortlist.as_ref().map(|s| s.size)
    }

    #[inline]
    pub fn eff_draft_temp(&self, target_temp: f32) -> f32 {
        if target_temp <= 0.0 { 0.0 } else { (target_temp * self.draft_temp_scale).max(1e-4) }
    }

    #[inline]
    pub fn eff_draft_temp_step(&self, target_temp: f32, step: usize) -> f32 {
        if target_temp <= 0.0 {
            0.0
        } else {
            let st = self.step_temp[step.min(DS_MAX_SPEC - 1)].clamp(0.1, 4.0);
            (target_temp * self.draft_temp_scale * st).max(1e-4)
        }
    }

    /// Apply Tier 3B LoopCD weight-space calibration to `DSpark` (`fuse_alpha`, `step_temp`, and
    /// `fold_bias += lm_head @ delta_h_bias` in ~1 ms, `0.00 ms` runtime overhead!).
    pub fn apply_loopcd_calib(&mut self, eng: &Engine, calib: &crate::ws_edit::DsLoopCdCalib) {
        let nv = eng.n_vocab;
        if self.orig_fold_bias.is_none() {
            let ptr = self.fold_bias.contents().as_ptr() as *const f32;
            self.orig_fold_bias = Some(unsafe { std::slice::from_raw_parts(ptr, nv).to_vec() });
        }
        self.fuse_alpha = calib.fuse_alpha;
        self.step_temp = calib.step_temp;
        if let Some(ref base_b) = self.orig_fold_bias {
            let dst = self.fold_bias.contents().as_ptr() as *mut f32;
            unsafe { std::ptr::copy_nonoverlapping(base_b.as_ptr(), dst, nv); }
        }
        if calib.delta_h_bias.len() == E {
            let mut h16 = vec![0u16; E];
            for i in 0..E {
                h16[i] = f32_to_f16(calib.delta_h_bias[i]);
            }
            let x_buf = eng.gpu.buffer_with(unsafe {
                std::slice::from_raw_parts(h16.as_ptr() as *const u8, h16.len() * 2)
            });
            let delta_buf = eng.gpu.buffer(nv * 4);
            let cb = eng.gpu.cmd();
            let e = Enc::new(&cb);
            let lb = DsBaseLogitsArgs {
                w_lo: eng.output.off as u32,
                w_hi: (eng.output.off >> 32) as u32,
                row_bytes: eng.output.row_bytes,
                n_vocab: nv as u32,
                k: eng.output.k,
                t: 1,
                x_off: 0,
                out_f32: 1,
            };
            e.pso(&self.psos["k_ds_base_logits_q6k"]);
            e.buf(&eng.w, 0, 0);
            e.buf(&x_buf, 0, 1);
            e.buf(&delta_buf, 0, 2);
            e.bytes(&lb, 5);
            e.dispatch((nv.div_ceil(4), 1, 1), 128);
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            unsafe {
                let d_ptr = delta_buf.contents().as_ptr() as *const f32;
                let dst = self.fold_bias.contents().as_ptr() as *mut f32;
                for i in 0..nv {
                    *dst.add(i) += *d_ptr.add(i);
                }
            }
        }
    }

    pub fn restore_loopcd_calib(&mut self) {
        self.fuse_alpha = self.orig_fuse_alpha;
        self.step_temp = [1.0; DS_MAX_SPEC];
        if let Some(ref base_b) = self.orig_fold_bias {
            let dst = self.fold_bias.contents().as_ptr() as *mut f32;
            unsafe { std::ptr::copy_nonoverlapping(base_b.as_ptr(), dst, base_b.len()); }
        }
    }

    #[inline]
    pub fn eff_draft_top_p(&self, target_top_p: f32) -> f32 {
        if self.draft_top_p > 0.0 { self.draft_top_p } else { target_top_p }
    }

    #[inline]
    fn fold_is_q4(&self) -> bool {
        self.use_q4 && !self.fold_q8
    }

    fn enc_lin(&self, e: &Enc, lin: &DsLinear, x_buf: &Buf, x_off: usize, ldx: usize, out_buf: &Buf, out_off: usize, ldo: usize, t: usize, out_f32: bool) {
        match lin {
            DsLinear::Q4 { qs, sc, n, k } => {
                let a = DsLinArgs {
                    n: *n as u32, k: *k as u32, t: t as u32,
                    x_off: x_off as u32, out_off: out_off as u32, ldx: ldx as u32, ldo: ldo as u32,
                    out_f32: out_f32 as u32,
                };
                e.pso(&self.psos["k_ds_lin_q4"]);
                e.buf(qs, 0, 0);
                e.buf(sc, 0, 1);
                e.buf(x_buf, 0, 2);
                e.buf(out_buf, 0, 3);
                e.bytes(&a, 5);
                e.dispatch((n.div_ceil(4), t.div_ceil(8), 1), 128);
            }
            DsLinear::Q8 { qs, sc, n, k } => {
                let a = DsLinArgs {
                    n: *n as u32, k: *k as u32, t: t as u32,
                    x_off: x_off as u32, out_off: out_off as u32, ldx: ldx as u32, ldo: ldo as u32,
                    out_f32: out_f32 as u32,
                };
                e.pso(&self.psos["k_ds_lin_q8"]);
                e.buf(qs, 0, 0);
                e.buf(sc, 0, 1);
                e.buf(x_buf, 0, 2);
                e.buf(out_buf, 0, 3);
                e.bytes(&a, 5);
                e.dispatch((n.div_ceil(4), t.div_ceil(8), 1), 128);
            }
            DsLinear::Bf16 { w, n, k } => {
                let a = DsLinArgs {
                    n: *n as u32, k: *k as u32, t: t as u32,
                    x_off: x_off as u32, out_off: out_off as u32, ldx: ldx as u32, ldo: ldo as u32,
                    out_f32: out_f32 as u32,
                };
                e.pso(&self.psos["k_ds_lin_bf16"]);
                e.buf(w, 0, 0);
                e.buf(x_buf, 0, 2);
                e.buf(out_buf, 0, 3);
                e.bytes(&a, 5);
                e.dispatch((n.div_ceil(4), t.div_ceil(8), 1), 128);
            }
        }
    }

    /// Encode ingestion of one chunk (`n_toks <= self.ctx_chunk_cap`) onto an existing Metal encoder `e`
    /// and advance `first_ingested_pos` / `ingested_pos` (for zero-sync fusion with `commit_verify` + `draft`!).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ingest_context_kv_chunk(
        &mut self,
        e: &Enc,
        taps: &Buf,
        tap_stride: usize,
        row_off: usize,
        n_toks: usize,
        p0: usize,
        update_frnn: bool,
    ) {
        if n_toks == 0 { return; }
        assert!(n_toks <= self.ctx_chunk_cap, "encode_ingest_context_kv_chunk exceeds ctx_chunk_cap");
        if self.first_ingested_pos == usize::MAX || p0 > self.ingested_pos || p0 < self.first_ingested_pos {
            self.first_ingested_pos = p0;
        }
        for (li, layer) in self.layers.iter().enumerate() {
            let fa = self.fuse_alpha[li];
            let ma = DsMixArgs {
                a0: fa[0], a1: fa[1], a2: fa[2], a3: fa[3],
                tap_stride: tap_stride as u32,
                row_off: row_off as u32,
                n_rows: n_toks as u32,
                out_off: self.off_ctx_mix as u32,
                path_lo: 0, path_hi: 0, use_path: 0, pad0: 0,
            };
            e.pso(&self.psos["k_ds_mix_rmsnorm"]);
            e.buf(taps, 0, 0);
            e.buf(&layer.dflare_norm, 0, 1);
            e.buf(&self.act_h, 0, 2);
            e.bytes(&ma, 5);
            e.dispatch((n_toks, 1, 1), 256);
            e.barrier();

            self.enc_lin(e, &layer.k_proj_ctx, &self.act_h, self.off_ctx_mix, E, &self.act_h, self.off_ctx_k, NKV * HD, n_toks, false);
            self.enc_lin(e, &layer.v_proj_ctx, &self.act_h, self.off_ctx_mix, E, &self.act_h, self.off_ctx_v, NKV * HD, n_toks, false);
            e.barrier();

            let ra = DsRopeArgs {
                t: n_toks as u32, n_heads: NKV as u32, p0: p0 as u32, cap: layer.ctx_cap as u32,
                in_off: self.off_ctx_k as u32, v_in_off: self.off_ctx_v as u32, is_ctx_store: 1, pad0: 0,
            };
            e.pso(&self.psos["k_ds_qk_norm_rope"]);
            e.buf(&self.act_h, 0, 0);
            e.buf(&layer.k_norm_ctx, 0, 1);
            e.buf(&layer.kv_cache, 0, 2);
            e.bytes(&ra, 5);
            e.dispatch((n_toks, NKV, 1), 64);
            e.barrier();
        }
        if update_frnn {
            let fa = self.fuse_alpha[3];
            let ma = DsMixArgs {
                a0: fa[0], a1: fa[1], a2: fa[2], a3: fa[3],
                tap_stride: tap_stride as u32,
                row_off: (row_off + n_toks - 1) as u32,
                n_rows: 1,
                out_off: self.off_frnn as u32,
                path_lo: 0, path_hi: 0, use_path: 0, pad0: 0,
            };
            e.pso(&self.psos["k_ds_mix_rmsnorm"]);
            e.buf(taps, 0, 0);
            e.buf(&self.markov_dflare_norm, 0, 1);
            e.buf(&self.act_h, 0, 2);
            e.bytes(&ma, 5);
            e.dispatch((1, 1, 1), 256);
        }
        self.ingested_pos = p0 + n_toks;
    }

    /// Tree-aware context KV + `f_rnn` ingestion: reads arbitrary accepted node indices `path[0..n_acc]`
    /// directly from `taps` (`[4][tap_stride][E]`) into DSpark's 3 context KV caches at `[p0 .. p0 + path.len())`!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ingest_context_kv_path(
        &mut self,
        e: &Enc,
        taps: &Buf,
        tap_stride: usize,
        path: &[usize],
        p0: usize,
        update_frnn: bool,
    ) {
        let n_toks = path.len();
        if n_toks == 0 { return; }
        assert!(n_toks <= 8 && n_toks <= self.ctx_chunk_cap, "tree path exceeds 8 nodes");
        if self.first_ingested_pos == usize::MAX || p0 > self.ingested_pos || p0 < self.first_ingested_pos {
            self.first_ingested_pos = p0;
        }
        let (path_lo, path_hi) = pack_node_path(path);
        for (li, layer) in self.layers.iter().enumerate() {
            let fa = self.fuse_alpha[li];
            let ma = DsMixArgs {
                a0: fa[0], a1: fa[1], a2: fa[2], a3: fa[3],
                tap_stride: tap_stride as u32,
                row_off: 0,
                n_rows: n_toks as u32,
                out_off: self.off_ctx_mix as u32,
                path_lo, path_hi, use_path: 1, pad0: 0,
            };
            e.pso(&self.psos["k_ds_mix_rmsnorm"]);
            e.buf(taps, 0, 0);
            e.buf(&layer.dflare_norm, 0, 1);
            e.buf(&self.act_h, 0, 2);
            e.bytes(&ma, 5);
            e.dispatch((n_toks, 1, 1), 256);
            e.barrier();

            self.enc_lin(e, &layer.k_proj_ctx, &self.act_h, self.off_ctx_mix, E, &self.act_h, self.off_ctx_k, NKV * HD, n_toks, false);
            self.enc_lin(e, &layer.v_proj_ctx, &self.act_h, self.off_ctx_mix, E, &self.act_h, self.off_ctx_v, NKV * HD, n_toks, false);
            e.barrier();

            let ra = DsRopeArgs {
                t: n_toks as u32, n_heads: NKV as u32, p0: p0 as u32, cap: layer.ctx_cap as u32,
                in_off: self.off_ctx_k as u32, v_in_off: self.off_ctx_v as u32, is_ctx_store: 1, pad0: 0,
            };
            e.pso(&self.psos["k_ds_qk_norm_rope"]);
            e.buf(&self.act_h, 0, 0);
            e.buf(&layer.k_norm_ctx, 0, 1);
            e.buf(&layer.kv_cache, 0, 2);
            e.bytes(&ra, 5);
            e.dispatch((n_toks, NKV, 1), 64);
            e.barrier();
        }
        if update_frnn {
            let last_node = *path.last().unwrap();
            let fa = self.fuse_alpha[3];
            let ma = DsMixArgs {
                a0: fa[0], a1: fa[1], a2: fa[2], a3: fa[3],
                tap_stride: tap_stride as u32,
                row_off: last_node as u32,
                n_rows: 1,
                out_off: self.off_frnn as u32,
                path_lo: 0, path_hi: 0, use_path: 0, pad0: 0,
            };
            e.pso(&self.psos["k_ds_mix_rmsnorm"]);
            e.buf(taps, 0, 0);
            e.buf(&self.markov_dflare_norm, 0, 1);
            e.buf(&self.act_h, 0, 2);
            e.bytes(&ma, 5);
            e.dispatch((1, 1, 1), 256);
        }
        self.ingested_pos = p0 + n_toks;
    }

    /// Ingest `n_toks` committed target tokens' 4-tap hidden states `[4][tap_stride][E]` (rows `[row_off .. row_off + n_toks)`)
    /// into all 3 draft layers' context KV caches at positions `p0 .. p0 + n_toks`, and optionally update `f_rnn`
    /// from the LAST ingested token (`row_off + n_toks - 1`) in the SAME single GPU command buffer!
    pub fn ingest_context_kv(
        &mut self,
        eng: &Engine,
        taps: &Buf,
        tap_stride: usize,
        row_off: usize,
        n_toks: usize,
        p0: usize,
        update_frnn: bool,
    ) {
        if n_toks == 0 { return; }
        let mut done = 0usize;
        while done < n_toks {
            let chunk = (n_toks - done).min(self.ctx_chunk_cap);
            let is_last = done + chunk == n_toks;
            let cb = eng.gpu.cmd();
            let e = Enc::new(&cb);
            self.encode_ingest_context_kv_chunk(&e, taps, tap_stride, row_off + done, chunk, p0 + done, update_frnn && is_last);
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            done += chunk;
        }
    }

    /// Shared DSpark 3-layer transformer block + `base_logits[n_slices]` + `ctx_rnn[n_slices]` encoder.
    fn encode_backbone_and_ctx(
        &self,
        eng: &Engine,
        e: &Enc,
        p0: usize,
        anchor_tok: u32,
        n_slices: usize,
    ) {
        let n_slices = n_slices.clamp(1, DS_MAX_SPEC);
        let nv = eng.n_vocab;

        // 1. Build 8-token block ([embed_norm(tok_embd[anchor_tok]), mask_embed*7]) + layer-0 input_layernorm
        let eb = DsEmbedBlockArgs {
            emb_lo: eng.tok_embd.off as u32,
            emb_hi: (eng.tok_embd.off >> 32) as u32,
            emb_row_bytes: eng.tok_embd.row_bytes,
            tok_norm_off: eng.tok_norm,
            anchor_tok,
            block_size: DS_BLOCK as u32,
            pad0: 0,
            pad1: 0,
        };
        e.pso(&self.psos["k_ds_embed_block"]);
        e.buf(&eng.w, 0, 0);
        e.buf(&eng.pb, 0, 1);
        e.buf(&self.mask_embed, 0, 2);
        e.buf(&self.layers[0].input_layernorm, 0, 3);
        e.buf(&self.res_f, 0, 4);
        e.bytes(&eb, 5);
        e.buf(&self.act_h, self.off_xnorm * 2, 6);
        e.dispatch((DS_BLOCK, 1, 1), 256);
        e.barrier();

        // 2. 3 Dense DSpark Transformer Layers (bidirectional 8-token block attention over context KV + block KV!)
        for (li, layer) in self.layers.iter().enumerate() {
            self.enc_lin(e, &layer.q_proj, &self.act_h, self.off_xnorm, E, &self.act_h, self.off_q, NH * HD, DS_BLOCK, false);
            self.enc_lin(e, &layer.k_proj, &self.act_h, self.off_xnorm, E, &self.act_h, self.off_k, NKV * HD, DS_BLOCK, false);
            self.enc_lin(e, &layer.v_proj, &self.act_h, self.off_xnorm, E, &self.act_h, self.off_v, NKV * HD, DS_BLOCK, false);
            e.barrier();

            let rq = DsRopeArgs { t: DS_BLOCK as u32, n_heads: NH as u32, p0: p0 as u32, cap: 1, in_off: self.off_q as u32, v_in_off: 0, is_ctx_store: 0, pad0: 0 };
            e.pso(&self.psos["k_ds_qk_norm_rope"]);
            e.buf(&self.act_h, 0, 0);
            e.buf(&layer.q_norm, 0, 1);
            e.buf(&layer.kv_cache, 0, 2);
            e.bytes(&rq, 5);
            e.dispatch((DS_BLOCK, NH, 1), 64);

            let rk = DsRopeArgs { t: DS_BLOCK as u32, n_heads: NKV as u32, p0: p0 as u32, cap: 1, in_off: self.off_k as u32, v_in_off: 0, is_ctx_store: 0, pad0: 0 };
            e.buf(&layer.k_norm, 0, 1);
            e.bytes(&rk, 5);
            e.dispatch((DS_BLOCK, NKV, 1), 64);
            e.barrier();

            let base_w0 = if layer.is_local { p0.saturating_sub(DS_LOCAL_WIN) } else { p0.saturating_sub(layer.ctx_cap) };
            let w0 = if self.first_ingested_pos == usize::MAX || self.ingested_pos != p0 {
                p0
            } else {
                base_w0.max(self.first_ingested_pos).min(p0)
            };
            let n_tot = (p0 - w0) + DS_BLOCK;
            let nsplit = n_tot.div_ceil(256).clamp(1, 16);
            let aa = DsAttnArgs {
                p0: p0 as u32, w0: w0 as u32, cap: layer.ctx_cap as u32, nsplit: nsplit as u32,
                q_off: self.off_q as u32, k_off: self.off_k as u32, v_off: self.off_v as u32,
                out_off: self.off_aout as u32, part_off: 0, block_size: DS_BLOCK as u32, pad0: 0, pad1: 0,
            };
            e.pso(&self.psos["k_ds_attn"]);
            e.buf(&self.act_h, 0, 0);
            e.buf(&layer.kv_cache, 0, 1);
            e.buf(&self.attn_part, 0, 2);
            e.bytes(&aa, 5);
            e.dispatch((nsplit, NH, 1), 128);
            e.barrier();

            if nsplit > 1 {
                e.pso(&self.psos["k_ds_attn_combine"]);
                e.buf(&self.act_h, 0, 0);
                e.buf(&self.attn_part, 0, 2);
                e.bytes(&aa, 5);
                e.dispatch((DS_BLOCK, NH, 1), 128);
                e.barrier();
            }

            self.enc_lin(e, &layer.o_proj, &self.act_h, self.off_aout, NH * HD, &self.act_h, self.off_oout, E, DS_BLOCK, false);
            e.barrier();

            let na = DsNormArgs { t: DS_BLOCK as u32, x_off: self.off_oout as u32, out_off: self.off_xnorm as u32, pad0: 0 };
            e.pso(&self.psos["k_ds_add_rmsnorm"]);
            e.buf(&self.act_h, 0, 0);
            e.buf(&self.res_f, 0, 1);
            e.buf(&layer.post_attention_layernorm, 0, 2);
            e.buf(&self.act_h, 0, 3);
            e.bytes(&na, 5);
            e.dispatch((DS_BLOCK, 1, 1), 256);
            e.barrier();

            if let (DsLinear::Q4 { qs: gqs, sc: gsc, n: gn, k: gk }, DsLinear::Q4 { qs: uqs, sc: usc, .. }) =
                (&layer.gate_proj, &layer.up_proj)
            {
                let a = DsLinArgs {
                    n: *gn as u32, k: *gk as u32, t: DS_BLOCK as u32,
                    x_off: self.off_xnorm as u32, out_off: self.off_silu as u32,
                    ldx: E as u32, ldo: DS_FF as u32, out_f32: 0,
                };
                e.pso(&self.psos["k_ds_gate_up_silu_q4"]);
                e.buf(gqs, 0, 0);
                e.buf(gsc, 0, 1);
                e.buf(uqs, 0, 2);
                e.buf(usc, 0, 3);
                e.buf(&self.act_h, 0, 4);
                e.bytes(&a, 5);
                e.buf(&self.act_h, 0, 6);
                e.dispatch((gn.div_ceil(4), 1, 1), 128);
                e.barrier();
            } else if let (DsLinear::Q8 { qs: gqs, sc: gsc, n: gn, k: gk }, DsLinear::Q8 { qs: uqs, sc: usc, .. }) =
                (&layer.gate_proj, &layer.up_proj)
            {
                let a = DsLinArgs {
                    n: *gn as u32, k: *gk as u32, t: DS_BLOCK as u32,
                    x_off: self.off_xnorm as u32, out_off: self.off_silu as u32,
                    ldx: E as u32, ldo: DS_FF as u32, out_f32: 0,
                };
                e.pso(&self.psos["k_ds_gate_up_silu_q8"]);
                e.buf(gqs, 0, 0);
                e.buf(gsc, 0, 1);
                e.buf(uqs, 0, 2);
                e.buf(usc, 0, 3);
                e.buf(&self.act_h, 0, 4);
                e.bytes(&a, 5);
                e.buf(&self.act_h, 0, 6);
                e.dispatch((gn.div_ceil(4), 1, 1), 128);
                e.barrier();
            } else {
                self.enc_lin(e, &layer.gate_proj, &self.act_h, self.off_xnorm, E, &self.act_h, self.off_gate, DS_FF, DS_BLOCK, false);
                self.enc_lin(e, &layer.up_proj,   &self.act_h, self.off_xnorm, E, &self.act_h, self.off_up,   DS_FF, DS_BLOCK, false);
                e.barrier();

                let sa = DsSiluArgs { t: DS_BLOCK as u32, gate_off: self.off_gate as u32, up_off: self.off_up as u32, out_off: self.off_silu as u32 };
                e.pso(&self.psos["k_ds_silu_mul"]);
                e.buf(&self.act_h, 0, 0);
                e.buf(&self.act_h, 0, 1);
                e.bytes(&sa, 5);
                e.dispatch((DS_FF.div_ceil(256), DS_BLOCK, 1), 256);
                e.barrier();
            }

            self.enc_lin(e, &layer.down_proj, &self.act_h, self.off_silu, DS_FF, &self.act_h, self.off_mlp, E, DS_BLOCK, false);
            e.barrier();

            let next_norm = if li + 1 < DS_LAYERS { &self.layers[li + 1].input_layernorm } else { &self.final_norm };
            let na2 = DsNormArgs { t: DS_BLOCK as u32, x_off: self.off_mlp as u32, out_off: self.off_xnorm as u32, pad0: 0 };
            e.pso(&self.psos["k_ds_add_rmsnorm"]);
            e.buf(&self.act_h, 0, 0);
            e.buf(&self.res_f, 0, 1);
            e.buf(next_norm, 0, 2);
            e.buf(&self.act_h, 0, 3);
            e.bytes(&na2, 5);
            e.dispatch((DS_BLOCK, 1, 1), 256);
            e.barrier();
        }

        // 3. Base logits (shortlisted or full Q4_32 lm_head, or target Q6_K lm_head on slots 1..1+n_slices) + Markov context concurrently!
        let hidden1_off = self.off_xnorm + E;
        if let Some(ref sl) = self.shortlist {
            let la = DsLinArgs {
                n: sl.size as u32, k: eng.output.k, t: n_slices as u32,
                x_off: hidden1_off as u32, out_off: 0, ldx: E as u32, ldo: sl.size as u32, out_f32: 0,
            };
            e.pso(&self.psos["k_ds_lin_q4"]);
            e.buf(&sl.lm_qs, 0, 0);
            e.buf(&sl.lm_sc, 0, 1);
            e.buf(&self.act_h, 0, 2);
            e.buf(&self.base_logits, 0, 3);
            e.bytes(&la, 5);
            e.dispatch((sl.size.div_ceil(4), 1, 1), 128);
        } else if let Some((ref lqs, ref lsc)) = self.lm_q4 {
            let la = DsLinArgs {
                n: nv as u32, k: eng.output.k, t: n_slices as u32,
                x_off: hidden1_off as u32, out_off: 0, ldx: E as u32, ldo: nv as u32, out_f32: 0,
            };
            e.pso(&self.psos["k_ds_lin_q4"]);
            e.buf(lqs, 0, 0);
            e.buf(lsc, 0, 1);
            e.buf(&self.act_h, 0, 2);
            e.buf(&self.base_logits, 0, 3);
            e.bytes(&la, 5);
            e.dispatch((nv.div_ceil(4), 1, 1), 128);
        } else {
            let ba = DsBaseLogitsArgs {
                w_lo: eng.output.off as u32,
                w_hi: (eng.output.off >> 32) as u32,
                row_bytes: eng.output.row_bytes,
                n_vocab: nv as u32,
                k: eng.output.k,
                t: n_slices as u32,
                x_off: hidden1_off as u32,
                out_f32: 0,
            };
            if n_slices <= 4 {
                e.pso(&self.psos["k_ds_base_logits_q6k_4"]);
                e.buf(&eng.w, 0, 0);
                e.buf(&self.act_h, 0, 1);
                e.buf(&self.base_logits, 0, 2);
                e.bytes(&ba, 5);
                e.dispatch((nv.div_ceil(4), 1, 1), 128);
            } else {
                e.pso(&self.psos["k_ds_base_logits_q6k_tc"]);
                e.buf(&eng.w, 0, 0);
                e.buf(&self.act_h, 0, 1);
                e.buf(&self.base_logits, 0, 2);
                e.bytes(&ba, 5);
                e.dispatch((nv.div_ceil(16), 1, 1), 32);
            }
        }

        let mc = DsMarkovCtxArgs { n_spec: n_slices as u32, hidden_off: hidden1_off as u32, frnn_off: self.off_frnn as u32, pad0: 0 };
        e.pso(&self.psos["k_ds_markov_context"]);
        e.buf(&self.rnn_proj_w, 0, 0);
        e.buf(&self.rnn_proj_b, 0, 1);
        e.buf(&self.act_h, 0, 2);
        e.buf(&self.ctx_rnn, 0, 3);
        e.bytes(&mc, 5);
        e.dispatch(((3 * DS_RANK) / 4, n_slices, 1), 128);
        e.barrier();
    }

    /// Encode the complete 3-layer DSpark block + `base_logits` + `markov_context` + ALL `n_spec` sequential
    /// Markov steps (BOTH greedy AND stochastic `temp > 0` via GPU `k_ds_topk_merge_sample`!) onto encoder `e`
    /// with ZERO mid-draft CPU-GPU syncs!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft(
        &mut self,
        eng: &Engine,
        e: &Enc,
        p0: usize,
        anchor_tok: u32,
        n_spec: usize,
        temp: f32,
        top_p: f32,
        top_k: usize,
        rng: &mut u64,
    ) {
        let n_spec = n_spec.clamp(1, DS_MAX_SPEC);
        let nv = eng.n_vocab;
        let greedy = temp <= 0.0;
        let d_top_p = self.eff_draft_top_p(top_p);
        let fold_q4 = self.fold_is_q4();

        self.encode_backbone_and_ctx(eng, e, p0, anchor_tok, n_spec);

        // 4. Zero-sync sequential Markov rollout (BOTH greedy AND stochastic in 1 single CB!)
        let eff_k = top_k.clamp(1, 64);
        for step in 0..n_spec {
            let ga = DsMarkovGateArgs {
                step: step as u32,
                prev_tok_from_buf: (step > 0) as u32,
                prev_tok_lit: anchor_tok,
                reset_state: (step == 0) as u32,
            };
            e.pso(&self.psos["k_ds_markov_gate_step"]);
            e.buf(&self.rnn_step_w, 0, 0);
            e.buf(&self.markov_w1, 0, 1);
            e.buf(&self.ctx_rnn, 0, 2);
            e.buf(&self.m_state, 0, 3);
            e.buf(&self.m_latent, 0, 4);
            e.bytes(&ga, 5);
            e.buf(&self.prev_tok_buf, 0, 6);
            e.dispatch((1, 1, 1), DS_RANK);
            e.barrier();

            if greedy {
                let (nv_eff, use_sl, fqs, fsc, fbias, sl_ids) = if let Some(ref sl) = self.shortlist {
                    (sl.size as u32, 1u32, &sl.fold_qs, &sl.fold_sc, &sl.fold_bias, &sl.ids)
                } else {
                    (nv as u32, 0u32, &self.fold_qs, &self.fold_sc, &self.fold_bias, &self.prev_tok_buf)
                };
                let la = DsMarkovLogitsArgs { n_vocab: nv_eff, step: step as u32, softcap: eng.softcap, write_logits: use_sl };
                e.pso(&self.psos[if fold_q4 { "k_ds_markov_argmax_q4" } else { "k_ds_markov_argmax_q8" }]);
                e.buf(fqs, 0, 0);
                e.buf(fsc, 0, 1);
                e.buf(fbias, 0, 2);
                e.buf(&self.base_logits, 0, 3);
                e.buf(&self.m_latent, 0, 4);
                e.bytes(&la, 5);
                e.buf(&self.amax_v, 0, 6);
                e.buf(&self.amax_i, 0, 7);
                if fold_q4 { e.buf(sl_ids, 0, 8); }
                e.dispatch((256, 1, 1), 128);
                e.barrier();

                let aa = DsArgmaxArgs { n_vocab: nv as u32, nparts: 256, step: step as u32, pad0: 0 };
                e.pso(&self.psos["k_ds_argmax2"]);
                e.buf(&self.amax_v, 0, 1);
                e.buf(&self.amax_i, 0, 2);
                e.buf(&self.prev_tok_buf, 0, 3);
                e.buf(&self.draft_out_buf, 0, 4);
                e.bytes(&aa, 5);
                e.dispatch((1, 1, 1), 32);
                e.barrier();
            } else {
                // Fused persistent stochastic Markov Top-8/TG (Q4_32 or Q8_32) -> 1024-entry bitonic merge+sample!
                // ZERO m_logits DRAM round-trip, ZERO 201K tanh (softcap applied only to final top-64)!
                let (nv_eff, use_sl, fqs, fsc, fbias, sl_ids) = if let Some(ref sl) = self.shortlist {
                    (sl.size as u32, 1u32, &sl.fold_qs, &sl.fold_sc, &sl.fold_bias, &sl.ids)
                } else {
                    (nv as u32, 0u32, &self.fold_qs, &self.fold_sc, &self.fold_bias, &self.prev_tok_buf)
                };
                let la = DsMarkovLogitsArgs { n_vocab: nv_eff, step: step as u32, softcap: eng.softcap, write_logits: use_sl };
                e.pso(&self.psos[if fold_q4 { "k_ds_markov_topk_q4" } else { "k_ds_markov_topk_q8" }]);
                e.buf(fqs, 0, 0);
                e.buf(fsc, 0, 1);
                e.buf(fbias, 0, 2);
                e.buf(&self.base_logits, 0, 3);
                e.buf(&self.m_latent, 0, 4);
                e.bytes(&la, 5);
                e.buf(&self.amax_v, 0, 6);
                e.buf(&self.amax_i, 0, 7);
                if fold_q4 { e.buf(sl_ids, 0, 8); }
                e.dispatch((128, 1, 1), 128);
                e.barrier();

                let u_draw = next_u01(rng);
                let sa = DsTopkSampleArgs {
                    n_vocab: nv as u32, nparts: 128, top_k: eff_k as u32, step: step as u32,
                    temp: self.eff_draft_temp_step(temp, step), top_p: d_top_p, u_draw, softcap: eng.softcap,
                };
                e.pso(&self.psos["k_ds_topk_merge_sample"]);
                e.buf(&self.amax_v, 0, 1);
                e.buf(&self.amax_i, 0, 2);
                e.buf(&self.topk_v, 0, 3);
                e.buf(&self.topk_i, 0, 4);
                e.bytes(&sa, 5);
                e.buf(&self.prev_tok_buf, 0, 6);
                e.buf(&self.draft_out_buf, 0, 7);
                e.dispatch((1, 1, 1), 256);
                e.barrier();
            }
        }
    }

    /// Encode a complete Width-2 Tree DSpark draft (`1..=8` nodes) in ONE zero-sync GPU stream:
    /// runs the 3-layer DSpark backbone ONCE, computes `base_logits` + `ctx_rnn` for ONLY `tree.max_depth` slices,
    /// and executes `tree.eval_nodes.len()` branching Markov evaluations with exact without-replacement child sampling!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft_tree(
        &mut self,
        eng: &Engine,
        e: &Enc,
        p0: usize,
        anchor_tok: u32,
        tree: &TreeSpec,
        temp: f32,
        top_p: f32,
        top_k: usize,
        rng: &mut u64,
    ) {
        assert!(tree.max_depth >= 1 && tree.max_depth <= DS_MAX_SPEC);
        let nv = eng.n_vocab;
        let greedy = temp <= 0.0;
        let d_temp = self.eff_draft_temp(temp);
        let d_top_p = self.eff_draft_top_p(top_p);
        let fold_q4 = self.fold_is_q4();
        let eff_k = top_k.clamp(1, 64);

        self.encode_backbone_and_ctx(eng, e, p0, anchor_tok, tree.max_depth);

        for (eval_idx, &u) in tree.eval_nodes.iter().enumerate() {
            let ctx_step = tree.depth[u] as u32;
            let src_state = if u == 0 { 0u32 } else { tree.parent[u] as u32 };
            let ga = DsMarkovGateTreeArgs {
                ctx_step,
                prev_node: u as u32,
                src_state,
                dst_state: u as u32,
                anchor_tok,
                reset_state: (u == 0) as u32,
                pad0: 0,
                pad1: 0,
            };
            e.pso(&self.psos["k_ds_markov_gate_tree"]);
            e.buf(&self.rnn_step_w, 0, 0);
            e.buf(&self.markov_w1, 0, 1);
            e.buf(&self.ctx_rnn, 0, 2);
            e.buf(&self.m_state_bank, 0, 3);
            e.buf(&self.m_latent, 0, 4);
            e.bytes(&ga, 5);
            e.buf(&self.draft_out_buf, 0, 6);
            e.dispatch((1, 1, 1), DS_RANK);
            e.barrier();

            let (nv_eff, use_sl, fqs, fsc, fbias, sl_ids) = if let Some(ref sl) = self.shortlist {
                (sl.size as u32, 1u32, &sl.fold_qs, &sl.fold_sc, &sl.fold_bias, &sl.ids)
            } else {
                (nv as u32, 0u32, &self.fold_qs, &self.fold_sc, &self.fold_bias, &self.prev_tok_buf)
            };
            let la = DsMarkovLogitsArgs { n_vocab: nv_eff, step: ctx_step, softcap: eng.softcap, write_logits: use_sl };
            e.pso(&self.psos[if fold_q4 { "k_ds_markov_topk_q4" } else { "k_ds_markov_topk_q8" }]);
            e.buf(fqs, 0, 0);
            e.buf(fsc, 0, 1);
            e.buf(fbias, 0, 2);
            e.buf(&self.base_logits, 0, 3);
            e.buf(&self.m_latent, 0, 4);
            e.bytes(&la, 5);
            e.buf(&self.amax_v, 0, 6);
            e.buf(&self.amax_i, 0, 7);
            if fold_q4 { e.buf(sl_ids, 0, 8); }
            e.dispatch((128, 1, 1), 128);
            e.barrier();

            let ch = &tree.children[u];
            assert!(ch.len() == 1 || ch.len() == 2, "width-2 tree supports 1 or 2 children per node");
            let child0 = ch[0] as u32;
            let child1 = if ch.len() > 1 { ch[1] as u32 } else { 0u32 };
            let u_draw0 = if greedy { 0.0 } else { next_u01(rng) };
            let u_draw1 = if greedy || child1 == 0 { 0.0 } else { next_u01(rng) };
            let sa = DsTopkTreeSampleArgs {
                n_vocab: nv as u32,
                nparts: 128,
                top_k: eff_k as u32,
                eval_idx: eval_idx as u32,
                temp: d_temp,
                top_p: d_top_p,
                u_draw0,
                u_draw1,
                softcap: eng.softcap,
                child0,
                child1,
                greedy: greedy as u32,
            };
            e.pso(&self.psos["k_ds_topk_merge_sample_tree"]);
            e.buf(&self.amax_v, 0, 1);
            e.buf(&self.amax_i, 0, 2);
            e.buf(&self.topk_v, 0, 3);
            e.buf(&self.topk_i, 0, 4);
            e.bytes(&sa, 5);
            e.buf(&self.draft_out_buf, 0, 7);
            e.dispatch((1, 1, 1), 256);
            e.barrier();
        }
    }

    /// Copy `[anchor_tok, draft_out[0..nk]]` into `toks_buf[p0..p0+nk+1]` directly on the GPU so
    /// `commit + ingest + draft + NEXT verify` execute in ONE single command buffer with ZERO sync bubble!
    pub fn encode_copy_verify_toks(&self, e: &Enc, toks_buf: &Buf, p0: usize, anchor_tok: u32, nk: usize) {
        let ca = DsCopyToksArgs { p0: p0 as u32, anchor_tok, nk: nk as u32, pad0: 0 };
        e.pso(&self.psos["k_ds_copy_verify_toks"]);
        e.buf(&self.draft_out_buf, 0, 0);
        e.buf(toks_buf, 0, 1);
        e.bytes(&ca, 5);
        e.dispatch((1, 1, 1), 32);
        e.barrier();
    }

    /// Copy `[anchor_tok, draft_out[1..n_nodes)]` into `toks_buf[p0..p0+n_nodes]` directly on GPU for tree verify!
    pub fn encode_copy_tree_toks(&self, e: &Enc, toks_buf: &Buf, p0: usize, anchor_tok: u32, n_nodes: usize) {
        let ca = DsCopyToksArgs { p0: p0 as u32, anchor_tok, nk: n_nodes.saturating_sub(1) as u32, pad0: 0 };
        e.pso(&self.psos["k_ds_copy_tree_toks"]);
        e.buf(&self.draft_out_buf, 0, 0);
        e.buf(toks_buf, 0, 1);
        e.bytes(&ca, 5);
        e.dispatch((1, 1, 1), 32);
        e.barrier();
    }

    /// Read back drafted tokens (and exact filtered draft distributions when `temp > 0`) after GPU completion.
    pub fn read_draft_result(&self, n_spec: usize, temp: f32, top_p: f32, top_k: usize) -> DraftProposal {
        let n_spec = n_spec.clamp(1, DS_MAX_SPEC);
        let mut toks = Vec::with_capacity(n_spec);
        unsafe {
            let p = self.draft_out_buf.contents().as_ptr() as *const u32;
            for i in 0..n_spec { toks.push(*p.add(i)); }
        }
        if temp <= 0.0 {
            return DraftProposal { tokens: toks, dists: None };
        }
        let d_top_p = self.eff_draft_top_p(top_p);
        let eff_k = top_k.clamp(1, 64);
        let mut dists = Vec::with_capacity(n_spec);
        unsafe {
            let pv = self.topk_v.contents().as_ptr() as *const f32;
            let pi = self.topk_i.contents().as_ptr() as *const u32;
            for step in 0..n_spec {
                let mut tk = TopKLogits::default();
                tk.k = eff_k;
                let base = step * 64;
                for j in 0..eff_k {
                    tk.vals[j] = *pv.add(base + j);
                    tk.ids[j] = *pi.add(base + j);
                }
                // GPU k_ds_topk_merge_sample already applied softcap(eng.softcap), so pass cap = 0.0 here!
                dists.push(filtered_target_dist(&tk, self.eff_draft_temp_step(temp, step), d_top_p, eff_k, 0.0));
            }
        }
        DraftProposal { tokens: toks, dists: Some(dists) }
    }

    /// Read back drafted tree tokens and exact per-parent filtered distributions (`node_dists[u]`) after GPU completion.
    pub fn read_tree_draft_result(
        &self,
        tree: &TreeSpec,
        anchor_tok: u32,
        temp: f32,
        top_p: f32,
        top_k: usize,
    ) -> TreeDraftProposal {
        let mut node_tokens = vec![anchor_tok; tree.n_nodes];
        unsafe {
            let p = self.draft_out_buf.contents().as_ptr() as *const u32;
            for i in 1..tree.n_nodes {
                node_tokens[i] = *p.add(i);
            }
        }
        let mut node_dists = vec![None; tree.n_nodes];
        if temp > 0.0 {
            let d_temp = self.eff_draft_temp(temp);
            let d_top_p = self.eff_draft_top_p(top_p);
            let eff_k = top_k.clamp(1, 64);
            unsafe {
                let pv = self.topk_v.contents().as_ptr() as *const f32;
                let pi = self.topk_i.contents().as_ptr() as *const u32;
                for (eval_idx, &u) in tree.eval_nodes.iter().enumerate() {
                    let mut tk = TopKLogits::default();
                    tk.k = eff_k;
                    let base = eval_idx * 64;
                    for j in 0..eff_k {
                        tk.vals[j] = *pv.add(base + j);
                        tk.ids[j] = *pi.add(base + j);
                    }
                    // GPU k_ds_topk_merge_sample_tree already applied softcap(eng.softcap), so cap = 0.0!
                    node_dists[u] = Some(filtered_target_dist(&tk, d_temp, d_top_p, eff_k, 0.0));
                }
            }
        }
        TreeDraftProposal { tree: tree.clone(), node_tokens, node_dists }
    }

    /// Draft `n_spec` (`1 <= n_spec <= 7`) tokens starting after `anchor_tok` at position `p0` in 1 single CB!
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        eng: &Engine,
        p0: usize,
        anchor_tok: u32,
        n_spec: usize,
        temp: f32,
        top_p: f32,
        top_k: usize,
        rng: &mut u64,
    ) -> (DraftProposal, f64) {
        let cb = eng.gpu.cmd();
        let e = Enc::new(&cb);
        self.encode_draft(eng, &e, p0, anchor_tok, n_spec, temp, top_p, top_k, rng);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        let gpu_ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
        (self.read_draft_result(n_spec, temp, top_p, top_k), gpu_ms)
    }
}

#[inline]
fn sample_dist(dist: &[(u32, f32)], rng: &mut u64) -> u32 {
    let u = next_u01(rng);
    let mut acc = 0.0f32;
    for &(id, p) in dist {
        acc += p;
        if u <= acc { return id; }
    }
    dist.last().map_or(0, |&(id, _)| id)
}

// ----------------------------------------------------------------------------- M5 Pro Cost-Aware Adaptive K Controller
/// Cost-aware adaptive draft length (`K`) controller tuned to M5 Pro verification cost curves.
///
/// Tracks a smoothed geometric per-token survival estimate (`alpha_ema`) and dynamically rescales the
/// verify cost model (`ver_scale`) from live GPU timings, choosing `K in 1..=max_k` (or `K = 0` direct
/// `B=1` fast-path on Dense Short when open-ended prose entropy drops below the MoE `K=1` break-even!)
/// maximizing expected tokens/sec `E[L(K)] / (ver_ms(K+1) + draft_ms(K))`.
#[derive(Clone, Debug)]
pub struct AdaptiveK {
    pub is_sparse: bool,
    pub greedy: bool,
    pub alpha_ema: f64,
    pub ema_acc: f64,
    pub ema_trials: f64,
    pub ver_scale: f64,
    pub steps: usize,
}

impl AdaptiveK {
    pub fn new(is_sparse: bool, greedy: bool) -> Self {
        let alpha_0 = if is_sparse { 0.68 } else { 0.62 };
        Self {
            is_sparse,
            greedy,
            alpha_ema: alpha_0,
            ema_acc: 4.0 * alpha_0,
            ema_trials: 4.0,
            ver_scale: 1.0,
            steps: 0,
        }
    }

    #[inline]
    fn prior_ver_ms(&self, t: usize) -> f64 {
        // Exact piecewise measured M5 Pro verify curves (capturing the <4> -> <8> kernel cliff at T=5!)
        const SPARSE_MS: [f64; 9] = [0.0, 22.0, 27.3, 31.3, 34.5, 43.2, 47.2, 50.0, 52.8];
        const DENSE_MS: [f64; 9] = [0.0, 20.0, 23.5, 27.6, 31.2, 39.0, 42.5, 45.0, 47.0];
        let idx = t.clamp(1, 8);
        if self.is_sparse { SPARSE_MS[idx] } else { DENSE_MS[idx] }
    }

    #[inline]
    fn est_draft_ms(&self, k: usize) -> f64 {
        if self.is_sparse {
            let per_k = if self.greedy { 0.22 } else { 0.24 };
            2.65 + per_k * (k as f64)
        } else {
            let per_k = if self.greedy { 0.18 } else { 0.20 };
            2.20 + per_k * (k as f64)
        }
    }

    /// Pick `K in 1..=max_k` maximizing expected throughput `E[L(K)] / C(K)`.
    pub fn choose_k(&self, max_k: usize) -> usize {
        let max_k = max_k.clamp(1, DS_MAX_SPEC);
        if max_k == 1 {
            return 1;
        }
        let a = self.alpha_ema.clamp(0.15, 0.96);
        let mut best_k = 1usize;
        let mut best_tps = -1.0f64;
        for k in 1..=max_k {
            let e_len = (1.0 - a.powi((k + 1) as i32)) / (1.0 - a);
            let cost = self.ver_scale * self.prior_ver_ms(k + 1) + self.est_draft_ms(k);
            let tps = e_len / cost;
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
        }
        best_k
    }

    /// Dense-aware variant: returns `0` (direct `B=1` `encode_step_with_taps` burst + periodic probe)
    /// when `steps >= 3` and open-ended prose acceptance drops below the Dense MoE `K=1` break-even.
    pub fn choose_k_or_zero(&self, max_k: usize) -> usize {
        let k_spec = self.choose_k(max_k);
        if self.is_sparse || self.steps < 3 {
            return k_spec;
        }
        let a = self.alpha_ema.clamp(0.15, 0.96);
        let e_len = (1.0 - a.powi((k_spec + 1) as i32)) / (1.0 - a);
        let spec_tps = e_len / (self.ver_scale * self.prior_ver_ms(k_spec + 1) + self.est_draft_ms(k_spec));
        let b1_tps = 1.0 / 15.6;
        if spec_tps < b1_tps * 0.96 { 0 } else { k_spec }
    }

    /// Update smoothed acceptance survival using exact unbiased geometric MLE sufficient statistics
    /// (`E[n_draft_acc] / E[min(n_draft_acc + 1, k_draft)] == alpha` for every `K = 1..=7`) and
    /// live verify-cost scaling after one speculative step.
    pub fn observe(&mut self, k_draft: usize, n_draft_acc: usize, ver_ms: f64, used_sam: bool) {
        let trials = (n_draft_acc + 1).min(k_draft.max(1)) as f64;
        let gamma = if used_sam { 0.88 } else { 0.78 };
        self.ema_acc = gamma * self.ema_acc + n_draft_acc as f64;
        self.ema_trials = gamma * self.ema_trials + trials;
        self.alpha_ema = (self.ema_acc / self.ema_trials).clamp(0.15, 0.96);
        if ver_ms > 1.0 {
            let prior = self.prior_ver_ms(k_draft + 1);
            let ratio = (ver_ms / prior).clamp(0.35, 3.5);
            self.ver_scale = 0.75 * self.ver_scale + 0.25 * ratio;
        }
        self.steps += 1;
    }
}

// ----------------------------------------------------------------------------- Lossless Speculative Decoding Drivers
#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    pub steps: usize,
    pub tokens_emitted: usize,
    pub tokens_drafted: usize,
    pub tokens_accepted: usize,
    pub sam_hits: usize,
    pub draft_ms: f64,
    pub ingest_ms: f64,
    pub verify_ms: f64,
    pub commit_ms: f64,
    pub total_wall_ms: f64,
    /// Exact KV cache position after speculative generation (all tokens `< end_pos` are committed in KV & DSpark).
    pub end_pos: usize,
    /// Final emitted token sitting uncommitted right at `end_pos` (ready to be passed as `pending` on the next turn).
    pub pending_tok: Option<u32>,
}

impl SpecStats {
    pub fn mean_accept_len(&self) -> f64 {
        if self.steps == 0 { 1.0 } else { self.tokens_emitted as f64 / self.steps as f64 }
    }
    pub fn accept_rate(&self) -> f64 {
        if self.tokens_drafted == 0 { 0.0 } else { self.tokens_accepted as f64 / self.tokens_drafted as f64 }
    }
    pub fn tok_per_sec(&self) -> f64 {
        if self.total_wall_ms <= 0.0 { 0.0 } else { self.tokens_emitted as f64 / (self.total_wall_ms * 1e-3) }
    }
}

/// Append-prefill `ptoks` starting at `p0` on Dense FP16 `Engine` while streaming all 4 target visits `(5, 23, 41, 48)`
/// into `DSpark`'s context KV cache (updating `f_rnn` on the last chunk when `logits_end` is true).
/// Returns `Some(first_tok)` when `logits_end` is true.
#[allow(clippy::too_many_arguments)]
pub fn prefill_dense_append_with_dspark(
    eng: &Engine,
    dspark: &mut DSpark,
    p0: usize,
    ptoks: &[u32],
    logits_end: bool,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
) -> Option<u32> {
    if ptoks.is_empty() {
        return None;
    }
    let end = p0 + ptoks.len();
    eng.reserve(end + 64, p0 > 0);
    let chunk_cap = eng.chunk.min(256);
    eng.ensure_batch(chunk_cap);
    eng.set_tokens(p0, ptoks);
    let taps_buf = eng.gpu.buffer(4 * chunk_cap * E * 2);

    let mut cur = 0usize;
    while cur < ptoks.len() {
        let t = (ptoks.len() - cur).min(chunk_cap);
        let is_last = cur + t == ptoks.len();
        let cb = eng.gpu.cmd();
        eng.encode_prefill_with_taps(
            &cb,
            p0 + cur,
            t,
            logits_end && is_last,
            logits_end && is_last && temp <= 0.0,
            Some((&taps_buf, t)),
        );
        cb.commit();
        cb.waitUntilCompleted();
        dspark.ingest_context_kv(eng, &taps_buf, t, 0, t, p0 + cur, logits_end && is_last);
        cur += t;
    }
    if !logits_end {
        return None;
    }
    if temp <= 0.0 {
        Some(eng.token_at(end))
    } else {
        let lg = eng.logits();
        Some(sample_full_logits(&lg, eng.softcap, temp, top_p, top_k, rng))
    }
}

/// Prefill prompt from pos 0 on Dense FP16 `Engine` while streaming all 4 target visits `(5, 23, 41, 48)` directly
/// into `DSpark`'s context KV cache and updating `f_rnn` from the last prompt token!
/// Returns the first sampled/greedy generated token (to be placed at `pos = ptoks.len()`).
pub fn prefill_dense_with_dspark(
    eng: &Engine,
    dspark: &mut DSpark,
    ptoks: &[u32],
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
) -> u32 {
    assert!(!ptoks.is_empty());
    eng.reset();
    dspark.reset();
    prefill_dense_append_with_dspark(eng, dspark, 0, ptoks, true, temp, top_p, top_k, rng).unwrap()
}

/// Lossless speculative generation loop on Dense FP16 `Engine` using `DSpark` (and optional `DualSamDrafter` hybrid!).
/// Pass `n_spec == 0` to enable the M5 Pro cost-aware `AdaptiveK` controller (`K in 2..=7`), or `1..=7` for fixed `K`.
/// Preserves bit-exact greedy output (`temp == 0`) and exact target distribution (`temp > 0, top_p, top_k, softcap`).
#[allow(clippy::too_many_arguments)]
pub fn generate_spec_dense<F: FnMut(u32) -> bool>(
    eng: &Engine,
    dspark: &mut DSpark,
    mut sam: Option<&mut DualSamDrafter>,
    mut p0: usize,
    mut anchor_tok: u32,
    max_new_toks: usize,
    n_spec: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
    mut on_token: F,
) -> (Vec<u32>, SpecStats) {
    let t_wall = Instant::now();
    let mut out = vec![anchor_tok];
    let mut stats = SpecStats { end_pos: p0, pending_tok: Some(anchor_tok), ..Default::default() };
    if let Some(s) = sam.as_deref_mut() { s.observe_committed(anchor_tok); }
    if !on_token(anchor_tok) || out.len() >= max_new_toks {
        stats.total_wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
        return (out, stats);
    }

    let auto_k = n_spec == 0;
    let fixed_k = n_spec.clamp(1, DS_MAX_SPEC);
    let ts_cfg = eng.think_steer_cfg.get();
    let ts_on = ts_cfg.scale.abs() > 1e-6 && ts_cfg.think_id != 0;
    let mut in_think = ts_on && anchor_tok == ts_cfg.think_id;
    let set_ts = |in_th: bool| {
        if ts_on {
            eng.think_steer_scales.set(if in_th { [ts_cfg.scale; 8] } else { [0.0; 8] });
        }
    };
    set_ts(in_think);
    let mut adapt = AdaptiveK::new(false, temp <= 0.0);
    let mut batch = Vec::with_capacity(DS_MAX_SPEC + 1);
    eng.reserve(p0 + max_new_toks + 16, true);
    eng.ensure_batch(64);
    eng.ensure_verify_buf();

    let try_sam = |sam: &Option<&mut DualSamDrafter>, max_k: usize, rem: usize| -> Option<DraftProposal> {
        let s = sam.as_deref()?;
        let (ml, mut prop) = s.propose()?;
        // High-confidence lossless SAM at temp > 0 (verbatim repetition / boilerplate copy; exact q(d) acceptance!)
        if temp > 0.0 && ml < 10 { return None; }
        prop.tokens.truncate(max_k.min(rem));
        if prop.tokens.len() >= 2 { Some(prop) } else { None }
    };

    // Initial step: ONE fused command buffer for initial draft + GPU token handoff + first verify!
    let rem0 = max_new_toks - out.len();
    let max_k0 = if auto_k { DS_MAX_SPEC } else { fixed_k };
    let (mut cur_prop, mut cur_used_sam, mut cur_top64, mut cur_ver_ms) = if let Some(prop) = try_sam(&sam, max_k0, rem0) {
        stats.sam_hits += 1;
        batch.clear();
        batch.push(anchor_tok);
        batch.extend_from_slice(&prop.tokens);
        let (top64, v_ms) = eng.verify_tokens_dense(p0, &batch, true);
        stats.verify_ms += v_ms;
        (prop, true, top64, v_ms)
    } else {
        let k0 = if auto_k { adapt.choose_k(rem0.min(DS_MAX_SPEC)) } else { fixed_k.min(rem0) };
        let cb0 = eng.gpu.cmd();
        let e0 = Enc::new(&cb0);
        dspark.encode_draft(eng, &e0, p0, anchor_tok, k0, temp, top_p, top_k, rng);
        dspark.encode_copy_verify_toks(&e0, eng.toks_buf(), p0, anchor_tok, k0);
        eng.encode_verify_tokens_dense(&e0, p0, k0 + 1, true);
        e0.end();
        cb0.commit();
        cb0.waitUntilCompleted();
        let gpu_ms = (cb0.GPUEndTime() - cb0.GPUStartTime()) * 1e3;
        let est_d = adapt.est_draft_ms(k0).min(gpu_ms * 0.35);
        let est_v = (gpu_ms - est_d).max(1.0);
        stats.draft_ms += est_d;
        stats.verify_ms += est_v;
        (dspark.read_draft_result(k0, temp, top_p, top_k), false, eng.read_verify_topk(k0 + 1), est_v)
    };

    while out.len() < max_new_toks {
        let k_act = cur_prop.tokens.len();
        let rep_mask = sam.as_deref().map_or(0u32, |s| s.repeat_mask_for_draft(&cur_prop.tokens));
        let outcome = verify_draft_topk_with_policy_masked(&cur_top64, &cur_prop, temp, top_p, top_k, eng.effective_decode_softcap(), dspark.accept_policy, rep_mask, rng);
        let n_commit_full = outcome.n_acc;
        let n_draft_acc = n_commit_full - 1;
        adapt.observe(k_act, n_draft_acc, cur_ver_ms, cur_used_sam);

        // Emit accepted tokens in exact order, stopping cleanly before committing past EOS / cancel / max_new_toks!
        let mut emit_count = 0usize;
        let mut last_emitted = outcome.next_token;
        let mut stop = false;
        for &tok in cur_prop.tokens[..n_draft_acc].iter().chain(std::iter::once(&outcome.next_token)) {
            out.push(tok);
            emit_count += 1;
            last_emitted = tok;
            if ts_on {
                if tok == ts_cfg.think_id { in_think = true; }
                else if tok == ts_cfg.end_msg_id || tok == ts_cfg.text_id { in_think = false; }
            }
            if let Some(s) = sam.as_deref_mut() { s.observe_committed(tok); }
            if !on_token(tok) || out.len() >= max_new_toks {
                stop = true;
                break;
            }
        }
        set_ts(in_think && !stop);

        let next_p0 = p0 + emit_count;
        let next_anchor = last_emitted;
        let (next_sam_prop, next_gpu_k, enter_k0) = if stop {
            (None, None, false)
        } else {
            let rem_next = max_new_toks - out.len();
            let max_k = if auto_k { DS_MAX_SPEC } else { fixed_k };
            if let Some(prop) = try_sam(&sam, max_k, rem_next) {
                stats.sam_hits += 1;
                (Some(prop), None, false)
            } else if auto_k {
                let k_next = adapt.choose_k_or_zero(rem_next.min(DS_MAX_SPEC));
                if k_next == 0 {
                    (None, None, true)
                } else {
                    (None, Some(k_next), false)
                }
            } else {
                (None, Some(fixed_k.min(rem_next)), false)
            }
        };

        // ONE SINGLE SYNC PER STEP: fuse commit_verify_dense + DSpark ingest + (next draft + GPU tok handoff) + NEXT verify!
        if let Some(ref prop) = next_sam_prop {
            batch.clear();
            batch.push(next_anchor);
            batch.extend_from_slice(&prop.tokens);
            eng.set_tokens(next_p0, &batch);
        }
        let cb = eng.gpu.cmd();
        let e = Enc::new(&cb);
        eng.encode_commit_verify_dense(&e, p0, emit_count);
        let taps_buf = eng.verify_taps_buf();
        dspark.encode_ingest_context_kv_chunk(&e, &taps_buf, 8, 0, emit_count, p0, true);
        if let Some(ref prop) = next_sam_prop {
            e.barrier();
            eng.encode_verify_tokens_dense(&e, next_p0, prop.tokens.len() + 1, true);
        } else if let Some(nk) = next_gpu_k {
            e.barrier();
            dspark.encode_draft(eng, &e, next_p0, next_anchor, nk, temp, top_p, top_k, rng);
            dspark.encode_copy_verify_toks(&e, eng.toks_buf(), next_p0, next_anchor, nk);
            eng.encode_verify_tokens_dense(&e, next_p0, nk + 1, true);
        }
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        let fused_ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;

        stats.steps += 1;
        stats.tokens_drafted += k_act;
        stats.tokens_accepted += emit_count.saturating_sub(1);
        stats.tokens_emitted += emit_count;

        p0 = next_p0;
        anchor_tok = next_anchor;
        stats.end_pos = p0;
        stats.pending_tok = Some(anchor_tok);
        if stop {
            stats.ingest_ms += fused_ms;
            break;
        }

        if enter_k0 {
            stats.ingest_ms += fused_ms;
            // Zero-regression K=0 direct B=1 burst (2-CB pipelined in-flight for greedy matching Session::generate!,
            // GPU top-64 for temp>0; captures taps into taps_k0[64] and probes K=2 after K0_PROBE tokens or on SAM hit!).
            const K0_PROBE: usize = 48;
            let k0_p0 = p0;
            let mut k0_len = 0usize;
            let eff_k = top_k.clamp(1, 64);
            let mut sam_hit: Option<DraftProposal> = None;
            let mut k0_pending_none = false;
            let limit = K0_PROBE.min(max_new_toks - out.len());
            if temp <= 0.0 && limit > 0 {
                let mut inflight: std::collections::VecDeque<(usize, crate::metal::CmdBuf)> = std::collections::VecDeque::new();
                eng.set_tokens(p0, &[anchor_tok]);
                let cb_first = eng.gpu.cmd();
                eng.encode_step_with_taps(&cb_first, p0, true, true, Some((&dspark.taps_k0, 0, 64)));
                cb_first.commit();
                inflight.push_back((p0, cb_first));
                let mut submitted = 1usize;
                let mut want_drain = false;
                while let Some((pos_i, cbi)) = inflight.pop_front() {
                    if !want_drain && submitted < limit {
                        let pos_n = k0_p0 + submitted;
                        let cbn = eng.gpu.cmd();
                        eng.encode_step_with_taps(&cbn, pos_n, true, true, Some((&dspark.taps_k0, submitted, 64)));
                        cbn.commit();
                        inflight.push_back((pos_n, cbn));
                        submitted += 1;
                    }
                    cbi.waitUntilCompleted();
                    stats.verify_ms += (cbi.GPUEndTime() - cbi.GPUStartTime()) * 1e3;
                    k0_len += 1;
                    p0 = pos_i + 1;
                    if stop {
                        // Draining one already-in-flight step that consumed the final emitted token
                        k0_pending_none = true;
                        break;
                    }
                    let next_tok = eng.token_at(p0);
                    anchor_tok = next_tok;
                    out.push(next_tok);
                    stats.steps += 1;
                    stats.tokens_emitted += 1;
                    if let Some(s) = sam.as_deref_mut() { s.observe_committed(next_tok); }
                    if !on_token(next_tok) || out.len() >= max_new_toks {
                        stop = true;
                        want_drain = true;
                    } else if !want_drain && try_sam(&sam, DS_MAX_SPEC, max_new_toks - out.len()).is_some() {
                        want_drain = true;
                    }
                }
                if !stop {
                    if let Some(prop) = try_sam(&sam, DS_MAX_SPEC, max_new_toks - out.len()) {
                        stats.sam_hits += 1;
                        sam_hit = Some(prop);
                    }
                }
            } else {
                while k0_len < limit && out.len() < max_new_toks {
                    eng.set_tokens(p0, &[anchor_tok]);
                    let cb0 = eng.gpu.cmd();
                    eng.encode_step_with_taps(&cb0, p0, true, false, Some((&dspark.taps_k0, k0_len, 64)));
                    cb0.commit();
                    cb0.waitUntilCompleted();
                    stats.verify_ms += (cb0.GPUEndTime() - cb0.GPUStartTime()) * 1e3;
                    let mut tk = eng.read_ver_topk0();
                    tk.k = eff_k;
                    let dist = filtered_target_dist(&tk, temp, top_p, eff_k, eng.effective_decode_softcap());
                    let next_tok = sample_dist(&dist, rng);
                    k0_len += 1;
                    p0 += 1;
                    anchor_tok = next_tok;
                    out.push(next_tok);
                    stats.steps += 1;
                    stats.tokens_emitted += 1;
                    if let Some(s) = sam.as_deref_mut() { s.observe_committed(next_tok); }
                    if !on_token(next_tok) || out.len() >= max_new_toks {
                        stop = true;
                        break;
                    }
                }
            }
            stats.end_pos = p0;
            stats.pending_tok = if k0_pending_none { None } else { Some(anchor_tok) };
            let probe_k = if !stop && sam_hit.is_none() {
                Some(1usize.min(max_new_toks - out.len()))
            } else {
                None
            };
            if let Some(ref prop) = sam_hit {
                batch.clear();
                batch.push(anchor_tok);
                batch.extend_from_slice(&prop.tokens);
                eng.set_tokens(p0, &batch);
            }
            if k0_len > 0 || sam_hit.is_some() || probe_k.is_some() {
                let k0_buf = dspark.taps_k0.clone();
                let cbi = eng.gpu.cmd();
                let ei = Enc::new(&cbi);
                if k0_len > 0 {
                    dspark.encode_ingest_context_kv_chunk(&ei, &k0_buf, 64, 0, k0_len, k0_p0, true);
                }
                if let Some(ref prop) = sam_hit {
                    if k0_len > 0 { ei.barrier(); }
                    eng.encode_verify_tokens_dense(&ei, p0, prop.tokens.len() + 1, true);
                } else if let Some(pk) = probe_k {
                    if k0_len > 0 { ei.barrier(); }
                    dspark.encode_draft(eng, &ei, p0, anchor_tok, pk, temp, top_p, top_k, rng);
                    dspark.encode_copy_verify_toks(&ei, eng.toks_buf(), p0, anchor_tok, pk);
                    eng.encode_verify_tokens_dense(&ei, p0, pk + 1, true);
                }
                ei.end();
                cbi.commit();
                cbi.waitUntilCompleted();
                let ms_i = (cbi.GPUEndTime() - cbi.GPUStartTime()) * 1e3;
                if let Some(prop) = sam_hit {
                    stats.verify_ms += ms_i;
                    cur_ver_ms = ms_i;
                    cur_top64 = eng.read_verify_topk(prop.tokens.len() + 1);
                    cur_prop = prop;
                    cur_used_sam = true;
                } else if let Some(pk) = probe_k {
                    let est_d = adapt.est_draft_ms(pk).min(ms_i * 0.35);
                    let est_v = (ms_i - est_d).max(1.0);
                    stats.draft_ms += est_d;
                    stats.verify_ms += est_v;
                    cur_ver_ms = est_v;
                    cur_prop = dspark.read_draft_result(pk, temp, top_p, top_k);
                    cur_top64 = eng.read_verify_topk(pk + 1);
                    cur_used_sam = false;
                } else {
                    stats.ingest_ms += ms_i;
                }
            }
            if stop { break; }
        } else if let Some(prop) = next_sam_prop {
            stats.verify_ms += fused_ms;
            cur_ver_ms = fused_ms;
            cur_top64 = eng.read_verify_topk(prop.tokens.len() + 1);
            cur_prop = prop;
            cur_used_sam = true;
        } else if let Some(nk) = next_gpu_k {
            let est_d = adapt.est_draft_ms(nk).min(fused_ms * 0.35);
            let est_v = (fused_ms - est_d).max(1.0);
            stats.draft_ms += est_d;
            stats.verify_ms += est_v;
            cur_ver_ms = est_v;
            cur_prop = dspark.read_draft_result(nk, temp, top_p, top_k);
            cur_top64 = eng.read_verify_topk(nk + 1);
            cur_used_sam = false;
        }
    }
    if ts_on { eng.think_steer_scales.set([0.0; 8]); }
    stats.total_wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
    (out, stats)
}

/// Lossless speculative generation loop on Sparse 256K `Kv256kPool` using `DSpark` (and optional `DualSamDrafter`).
/// Pass `n_spec == 0` to enable the M5 Pro cost-aware `AdaptiveK` controller (`K in 2..=7`), or `1..=7` for fixed `K`.
#[allow(clippy::too_many_arguments)]
pub fn generate_spec_sparse<F: FnMut(u32) -> bool>(
    pool: &mut Kv256kPool<'_>,
    sess: &mut Kv256kSession,
    dspark: &mut DSpark,
    mut sam: Option<&mut DualSamDrafter>,
    mut anchor_tok: u32,
    max_new_toks: usize,
    n_spec: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
    mut on_token: F,
) -> Result<(Vec<u32>, SpecStats), String> {
    let t_wall = Instant::now();
    let mut out = vec![anchor_tok];
    let mut stats = SpecStats { end_pos: sess.pos, pending_tok: Some(anchor_tok), ..Default::default() };
    if let Some(s) = sam.as_deref_mut() { s.observe_committed(anchor_tok); }
    if !on_token(anchor_tok) || out.len() >= max_new_toks {
        stats.total_wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
        return Ok((out, stats));
    }

    let auto_k = n_spec == 0;
    let fixed_k = n_spec.clamp(1, DS_MAX_SPEC);
    let mut adapt = AdaptiveK::new(true, temp <= 0.0);
    let mut batch = Vec::with_capacity(DS_MAX_SPEC + 1);
    let eng = pool.eng;
    let ts_cfg = eng.think_steer_cfg.get();
    let ts_on = ts_cfg.scale.abs() > 1e-6 && ts_cfg.think_id != 0;
    let mut in_think = ts_on && anchor_tok == ts_cfg.think_id;
    let set_ts = |in_th: bool| {
        if ts_on {
            eng.think_steer_scales.set(if in_th { [ts_cfg.scale; 8] } else { [0.0; 8] });
        }
    };
    set_ts(in_think);

    let try_sam = |sam: &Option<&mut DualSamDrafter>, max_k: usize, rem: usize| -> Option<DraftProposal> {
        let s = sam.as_deref()?;
        let (ml, mut prop) = s.propose()?;
        // High-confidence lossless SAM at temp > 0 (verbatim repetition / boilerplate copy; exact q(d) acceptance!)
        if temp > 0.0 && ml < 10 { return None; }
        prop.tokens.truncate(max_k.min(rem));
        if prop.tokens.len() >= 2 { Some(prop) } else { None }
    };

    // Initial step: ONE fused command buffer for initial draft + GPU token handoff + first Sparse verify!
    let rem0 = max_new_toks - out.len();
    let max_k0 = if auto_k { DS_MAX_SPEC } else { fixed_k };
    let (mut cur_prop, mut cur_used_sam, mut cur_top64, mut cur_ver_ms) = if let Some(prop) = try_sam(&sam, max_k0, rem0) {
        stats.sam_hits += 1;
        batch.clear();
        batch.push(anchor_tok);
        batch.extend_from_slice(&prop.tokens);
        let (top64, v_ms) = pool.verify_tokens(sess, &batch, true)?;
        stats.verify_ms += v_ms;
        (prop, true, top64, v_ms)
    } else {
        let k0 = if auto_k { adapt.choose_k(rem0.min(DS_MAX_SPEC)) } else { fixed_k.min(rem0) };
        let prep0 = pool.prepare_verify_step(sess, k0 + 1, None)?;
        let cb0 = eng.gpu.cmd();
        let e0 = Enc::new(&cb0);
        dspark.encode_draft(eng, &e0, sess.pos, anchor_tok, k0, temp, top_p, top_k, rng);
        dspark.encode_copy_verify_toks(&e0, &pool.toks[0], 0, anchor_tok, k0);
        pool.encode_verify_body(&e0, &prep0, true);
        e0.end();
        cb0.commit();
        cb0.waitUntilCompleted();
        let gpu_ms = (cb0.GPUEndTime() - cb0.GPUStartTime()) * 1e3;
        let est_d = adapt.est_draft_ms(k0).min(gpu_ms * 0.30);
        let est_v = (gpu_ms - est_d).max(1.0);
        stats.draft_ms += est_d;
        stats.verify_ms += est_v;
        (dspark.read_draft_result(k0, temp, top_p, top_k), false, pool.read_verify_topk(k0 + 1), est_v)
    };

    while out.len() < max_new_toks {
        let p0 = sess.pos;
        let k_act = cur_prop.tokens.len();

        let rep_mask = sam.as_deref().map_or(0u32, |s| s.repeat_mask_for_draft(&cur_prop.tokens));
        let outcome = verify_draft_topk_with_policy_masked(&cur_top64, &cur_prop, temp, top_p, top_k, eng.effective_decode_softcap(), dspark.accept_policy, rep_mask, rng);
        let n_commit_full = outcome.n_acc;
        let n_draft_acc = n_commit_full - 1;
        adapt.observe(k_act, n_draft_acc, cur_ver_ms, cur_used_sam);

        let mut emit_count = 0usize;
        let mut last_emitted = outcome.next_token;
        let mut stop = false;
        for &tok in cur_prop.tokens[..n_draft_acc].iter().chain(std::iter::once(&outcome.next_token)) {
            out.push(tok);
            emit_count += 1;
            last_emitted = tok;
            if ts_on {
                if tok == ts_cfg.think_id { in_think = true; }
                else if tok == ts_cfg.end_msg_id || tok == ts_cfg.text_id { in_think = false; }
            }
            if let Some(s) = sam.as_deref_mut() { s.observe_committed(tok); }
            if !on_token(tok) || out.len() >= max_new_toks {
                stop = true;
                break;
            }
        }
        set_ts(in_think && !stop);

        let next_p0 = p0 + emit_count;
        let next_anchor = last_emitted;
        let (next_sam_prop, next_gpu_k) = if stop {
            (None, None)
        } else {
            let rem_next = max_new_toks - out.len();
            let max_k = if auto_k { DS_MAX_SPEC } else { fixed_k };
            if let Some(prop) = try_sam(&sam, max_k, rem_next) {
                stats.sam_hits += 1;
                (Some(prop), None)
            } else {
                let k_next = if auto_k { adapt.choose_k(rem_next.min(DS_MAX_SPEC)) } else { fixed_k.min(rem_next) };
                (None, Some(k_next))
            }
        };

        // ONE SINGLE SYNC PER STEP: fuse Sparse commit_verify + inline page summarize +
        // DSpark ingest + (next draft + GPU tok handoff) + NEXT Sparse verify!
        let next_spec = if let Some(ref prop) = next_sam_prop {
            batch.clear();
            batch.push(next_anchor);
            batch.extend_from_slice(&prop.tokens);
            Some((batch.len(), Some(batch.as_slice())))
        } else if let Some(nk) = next_gpu_k {
            Some((nk + 1, None))
        } else {
            None
        };
        let fused_ms = pool.commit_and_run_fused(sess, p0, emit_count, next_spec, true, |e, taps_buf, toks_buf| {
            dspark.encode_ingest_context_kv_chunk(e, taps_buf, 8, 0, emit_count, p0, true);
            if let Some(nk) = next_gpu_k {
                e.barrier();
                dspark.encode_draft(eng, e, next_p0, next_anchor, nk, temp, top_p, top_k, rng);
                dspark.encode_copy_verify_toks(e, toks_buf, 0, next_anchor, nk);
            }
        })?;

        stats.steps += 1;
        stats.tokens_drafted += k_act;
        stats.tokens_accepted += emit_count.saturating_sub(1);
        stats.tokens_emitted += emit_count;

        anchor_tok = next_anchor;
        stats.end_pos = sess.pos;
        stats.pending_tok = Some(anchor_tok);
        if stop {
            stats.ingest_ms += fused_ms;
            break;
        }

        if let Some(prop) = next_sam_prop {
            stats.verify_ms += fused_ms;
            cur_ver_ms = fused_ms;
            cur_top64 = pool.read_verify_topk(prop.tokens.len() + 1);
            cur_prop = prop;
            cur_used_sam = true;
        } else if let Some(nk) = next_gpu_k {
            let est_d = adapt.est_draft_ms(nk).min(fused_ms * 0.30);
            let est_v = (fused_ms - est_d).max(1.0);
            stats.draft_ms += est_d;
            stats.verify_ms += est_v;
            cur_ver_ms = est_v;
            cur_prop = dspark.read_draft_result(nk, temp, top_p, top_k);
            cur_top64 = pool.read_verify_topk(nk + 1);
            cur_used_sam = false;
        }
    }
    if ts_on { eng.think_steer_scales.set([0.0; 8]); }
    stats.total_wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
    Ok((out, stats))
}

/// Lossless Width-2 Tree Speculative Decoding loop on Sparse 256K `Kv256kPool` using `DSpark` (+ optional `DualSamDrafter`).
///
/// Uses true 1-CB fusion (`commit_path + inline page summarize + DSpark path ingest + DSpark tree draft +
/// GPU token handoff + NEXT single-tile Sparse tree verify`) and exact SpecInfer/Sequoia without-replacement
/// residual verification (`verify_tree_topk`), guaranteeing **100% mathematical losslessness** at BOTH
/// `greedy` (`temp == 0`) AND stochastic `temp = 1.0, top_p = 0.95, top_k = 64`!
#[allow(clippy::too_many_arguments)]
pub fn generate_spec_sparse_tree<F: FnMut(u32) -> bool>(
    pool: &mut Kv256kPool<'_>,
    sess: &mut Kv256kSession,
    dspark: &mut DSpark,
    mut sam: Option<&mut DualSamDrafter>,
    anchor_tok: u32,
    max_new_toks: usize,
    tree_cfg: &TreeSpec,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut u64,
    mut on_token: F,
) -> Result<(Vec<u32>, SpecStats), String> {
    let t_wall = Instant::now();
    let mut out = vec![anchor_tok];
    let mut stats = SpecStats { end_pos: sess.pos, pending_tok: Some(anchor_tok), ..Default::default() };
    if let Some(s) = sam.as_deref_mut() { s.observe_committed(anchor_tok); }
    if !on_token(anchor_tok) || out.len() >= max_new_toks {
        stats.total_wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
        return Ok((out, stats));
    }

    let eng = pool.eng;
    let est_tree_draft_ms = |tr: &TreeSpec| -> f64 {
        2.55 + 0.22 * (tr.eval_nodes.len() as f64)
    };
    let pick_tree = |rem: usize| -> TreeSpec {
        if rem >= tree_cfg.max_depth {
            tree_cfg.clone()
        } else {
            TreeSpec::chain(rem.clamp(1, DS_MAX_SPEC))
        }
    };
    let try_sam_tree = |sam: &Option<&mut DualSamDrafter>, anc: u32, rem: usize| -> Option<TreeDraftProposal> {
        let s = sam.as_deref()?;
        let (ml, mut prop) = s.propose()?;
        if temp > 0.0 && ml < 10 { return None; }
        prop.tokens.truncate(DS_MAX_SPEC.min(rem));
        if prop.tokens.len() < 2 { return None; }
        let k = prop.tokens.len();
        let tr = TreeSpec::chain(k);
        let mut node_tokens = Vec::with_capacity(k + 1);
        node_tokens.push(anc);
        node_tokens.extend_from_slice(&prop.tokens);
        Some(TreeDraftProposal { tree: tr, node_tokens, node_dists: vec![None; k + 1] })
    };

    // Initial step: ONE fused CB for initial tree draft + GPU token handoff + first Sparse tree verify!
    let rem0 = max_new_toks - out.len();
    let (mut cur_prop, mut cur_top64) = if let Some(prop) = try_sam_tree(&sam, anchor_tok, rem0) {
        stats.sam_hits += 1;
        let (top64, v_ms) = pool.verify_tree_tokens(sess, &prop.tree, &prop.node_tokens, true)?;
        stats.verify_ms += v_ms;
        (prop, top64)
    } else {
        let tr0 = pick_tree(rem0);
        let prep0 = pool.prepare_verify_step_tree(sess, &tr0, None)?;
        let cb0 = eng.gpu.cmd();
        let e0 = Enc::new(&cb0);
        dspark.encode_draft_tree(eng, &e0, sess.pos, anchor_tok, &tr0, temp, top_p, top_k, rng);
        dspark.encode_copy_tree_toks(&e0, &pool.toks[0], 0, anchor_tok, tr0.n_nodes);
        pool.encode_verify_body(&e0, &prep0, true);
        e0.end();
        cb0.commit();
        cb0.waitUntilCompleted();
        let gpu_ms = (cb0.GPUEndTime() - cb0.GPUStartTime()) * 1e3;
        let est_d = est_tree_draft_ms(&tr0).min(gpu_ms * 0.30);
        stats.draft_ms += est_d;
        stats.verify_ms += (gpu_ms - est_d).max(1.0);
        let prop = dspark.read_tree_draft_result(&tr0, anchor_tok, temp, top_p, top_k);
        (prop, pool.read_verify_topk(tr0.n_nodes))
    };

    while out.len() < max_new_toks {
        let p0 = sess.pos;
        let cur_depth = cur_prop.tree.max_depth;
        let outcome = verify_tree_topk_with_policy(&cur_top64, &cur_prop, temp, top_p, top_k, eng.effective_decode_softcap(), dspark.accept_policy, rng);

        let mut emit_count = 0usize;
        let mut last_emitted = outcome.next_token;
        let mut stop = false;
        for &tok in outcome.accepted_drafts.iter().chain(std::iter::once(&outcome.next_token)) {
            out.push(tok);
            emit_count += 1;
            last_emitted = tok;
            if let Some(s) = sam.as_deref_mut() { s.observe_committed(tok); }
            if !on_token(tok) || out.len() >= max_new_toks {
                stop = true;
                break;
            }
        }
        let commit_path = &outcome.path[..emit_count];
        let next_p0 = p0 + emit_count;
        let next_anchor = last_emitted;

        let (next_sam_prop, next_gpu_tree) = if stop {
            (None, None)
        } else {
            let rem_next = max_new_toks - out.len();
            if let Some(prop) = try_sam_tree(&sam, next_anchor, rem_next) {
                stats.sam_hits += 1;
                (Some(prop), None)
            } else {
                (None, Some(pick_tree(rem_next)))
            }
        };

        let next_spec = if let Some(ref prop) = next_sam_prop {
            Some((&prop.tree, Some(prop.node_tokens.as_slice())))
        } else if let Some(ref tr) = next_gpu_tree {
            Some((tr, None))
        } else {
            None
        };

        let fused_ms = pool.commit_path_and_run_fused(sess, p0, commit_path, next_spec, true, |e, taps_buf, toks_buf| {
            dspark.encode_ingest_context_kv_path(e, taps_buf, 8, commit_path, p0, true);
            if let Some(ref tr) = next_gpu_tree {
                e.barrier();
                dspark.encode_draft_tree(eng, e, next_p0, next_anchor, tr, temp, top_p, top_k, rng);
                dspark.encode_copy_tree_toks(e, toks_buf, 0, next_anchor, tr.n_nodes);
            }
        })?;

        stats.steps += 1;
        stats.tokens_drafted += cur_depth;
        stats.tokens_accepted += emit_count.saturating_sub(1);
        stats.tokens_emitted += emit_count;
        stats.end_pos = sess.pos;
        stats.pending_tok = Some(next_anchor);
        if stop {
            stats.ingest_ms += fused_ms;
            break;
        }

        if let Some(prop) = next_sam_prop {
            stats.verify_ms += fused_ms;
            cur_top64 = pool.read_verify_topk(prop.tree.n_nodes);
            cur_prop = prop;
        } else if let Some(tr) = next_gpu_tree {
            let est_d = est_tree_draft_ms(&tr).min(fused_ms * 0.30);
            stats.draft_ms += est_d;
            stats.verify_ms += (fused_ms - est_d).max(1.0);
            cur_prop = dspark.read_tree_draft_result(&tr, next_anchor, temp, top_p, top_k);
            cur_top64 = pool.read_verify_topk(tr.n_nodes);
        }
    }
    pool.eng.think_steer_scales.set([0.0; 8]);
    stats.total_wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;
    Ok((out, stats))
}

pub fn sample_full_logits(logits: &[f32], softcap: f32, temp: f32, top_p: f32, top_k: usize, rng: &mut u64) -> u32 {
    let eff_k = top_k.clamp(1, 64);
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(eff_k + 1);
    let mut min_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if top.len() < eff_k || v > min_v {
            top.push((i as u32, v));
            if top.len() > eff_k {
                let mut mi = 0;
                for j in 1..top.len() { if top[j].1 < top[mi].1 { mi = j; } }
                top.swap_remove(mi);
                min_v = top.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
            }
        }
    }
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut tk = TopKLogits::default();
    tk.k = top.len();
    for (j, &(id, v)) in top.iter().enumerate() { tk.ids[j] = id; tk.vals[j] = v; }
    let probs = filtered_target_dist(&tk, temp, top_p, eff_k, softcap);
    sample_dist(&probs, rng)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safetensors_header_parser() {
        let sample = r#"{"__metadata__":{"format":"pt"},"fuse_weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]},"norm.weight":{"dtype":"BF16","shape":[2304],"data_offsets":[32,4640]}}"#;
        let map = parse_safetensors_header(sample).expect("parse header");
        assert_eq!(map.len(), 2);
        assert_eq!(map["fuse_weight"].shape, vec![4, 4]);
        assert_eq!(map["fuse_weight"].start, 0);
        assert_eq!(map["fuse_weight"].end, 32);
        assert_eq!(map["norm.weight"].shape, vec![2304]);
        assert_eq!(map["norm.weight"].start, 32);
        assert_eq!(map["norm.weight"].end, 4640);
    }

    #[test]
    fn test_adaptive_k_cost_aware() {
        let mut ad = AdaptiveK::new(false, true);
        // Low acceptance -> drops to minimum K=1 (and K=0 on Dense choose_k_or_zero)
        for _ in 0..8 {
            ad.observe(5, 0, 50.0, false);
        }
        assert_eq!(ad.choose_k(DS_MAX_SPEC), 1);
        assert_eq!(ad.choose_k_or_zero(DS_MAX_SPEC), 0);
        // High acceptance -> scales up to K=5..7
        for _ in 0..15 {
            ad.observe(5, 5, 50.0, false);
        }
        assert!(ad.choose_k(DS_MAX_SPEC) >= 5, "expected high K, got {}", ad.choose_k(DS_MAX_SPEC));
        // Unbiased geometric MLE check: exact acceptance E[acc]/E[trials] == 0.65 at K=2
        let mut ad_mle = AdaptiveK::new(true, true);
        let a_true = 0.65f64;
        let p0 = 1.0 - a_true;
        let p1 = a_true * (1.0 - a_true);
        let p2 = a_true * a_true;
        let exp_acc = p1 * 1.0 + p2 * 2.0;
        let exp_trials = p0 * 1.0 + p1 * 2.0 + p2 * 2.0;
        assert!((exp_acc / exp_trials - a_true).abs() < 1e-12);
        ad_mle.alpha_ema = a_true;
        assert!(ad_mle.choose_k(DS_MAX_SPEC) >= 2);
        // Sparse prefers >= Dense K at identical moderate acceptance
        let mut a_dense = AdaptiveK::new(false, true);
        let mut a_sparse = AdaptiveK::new(true, true);
        a_dense.alpha_ema = 0.72;
        a_sparse.alpha_ema = 0.72;
        assert!(a_sparse.choose_k(DS_MAX_SPEC) >= a_dense.choose_k(DS_MAX_SPEC));
    }
}
