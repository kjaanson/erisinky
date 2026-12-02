//! CircuitLens + NeuronLens + Plato's Key Mechanistic Interpretability & Causal Diagnostic Suite (`diag-mechinterp`).
//!
//! Pinpoints with surgical precision *where* and *why* `WS2P-P0` degrades on EOS transitions (`<|end_message|>` ->
//! `<|content_model_end_sampling|>`), repetition loops, and long-form prose/code, and evaluates closed-form
//! **Plato's Key** Orthogonal Procrustes rotations (`s * Q`) for BOTH `P0-Bridge` and `WS2P-P0 <-> DSpark`!

use crate::dspark::DSpark;
use crate::engine::{Engine, VerifyMoeOpt, E, NEXP, N_PASS, N_PHYS};
use crate::loopcd::{LoopCdCfg, LoopCdMode};
use crate::spec::{filtered_target_dist, TopKLogits};
use crate::tokenizer::Tokenizer;
use crate::ws_edit::{
    f32_to_f16, solve_procrustes, solve_ridge_ex, ReplaceMeBridge, WsPatch,
};
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::path::Path;
use std::time::Instant;

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x3FF) as u32;
    let bits = if e == 0 {
        if m == 0 { s << 31 } else {
            let mut mm = m;
            let mut ee = 127i32 - 14;
            while (mm & 0x400) == 0 { mm <<= 1; ee -= 1; }
            mm &= 0x3FF;
            (s << 31) | ((ee as u32) << 23) | (mm << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xFF << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

fn read_buf_f16_as_f32(buf: &crate::metal::Buf, n: usize) -> Vec<f32> {
    let ptr = buf.contents().as_ptr() as *const u16;
    let sl = unsafe { std::slice::from_raw_parts(ptr, n) };
    sl.iter().map(|&h| f16_to_f32(h)).collect()
}

fn write_buf_f16_from_f32(buf: &crate::metal::Buf, data: &[f32]) {
    let ptr = buf.contents().as_ptr() as *mut u16;
    let sl = unsafe { std::slice::from_raw_parts_mut(ptr, data.len()) };
    for (dst, &src) in sl.iter_mut().zip(data.iter()) {
        *dst = f32_to_f16(src);
    }
}

fn read_buf_f32(buf: &crate::metal::Buf, n: usize) -> Vec<f32> {
    let ptr = buf.contents().as_ptr() as *const f32;
    unsafe { std::slice::from_raw_parts(ptr, n).to_vec() }
}

fn load_seg(tk: &Tokenizer, path: &str, skip_toks: usize, seg_len: usize) -> Option<Vec<u32>> {
    let txt = std::fs::read_to_string(path).ok()?;
    let toks = tk.encode(&txt, false);
    if toks.len() < skip_toks + seg_len {
        return None;
    }
    Some(toks[skip_toks..skip_toks + seg_len].to_vec())
}

/// Build realistic multi-turn Inkling chat + tool-call segments containing explicit
/// `<|end_message|><|content_model_end_sampling|>` transitions so we can measure exact EOS accuracy!
fn build_eos_chat_segments(tk: &Tokenizer) -> (Vec<Vec<u32>>, Vec<(usize, usize)>) {
    let conv1 = "<|message_system|><|content_text|>You are a careful analytical assistant. Thinking effort level: 0.1<|end_message|>\
<|message_user|><|content_text|>List the files in this workspace.<|end_message|>\
<|message_model|><|content_thinking|>Let me call list_files.<|end_message|><|message_model|>list_files<|content_invoke_tool_json|>{\"path\": \".\"}<|end_message|><|content_model_end_sampling|>\
<|message_tool|>list_files<|content_text|>INDEX.md\n31_vampires-and-more-undeath.md\n43_glossary.md<|end_message|>\
<|message_model|><|content_thinking|>I have the directory listing and can now answer concisely.<|content_text|>The workspace contains `INDEX.md`, `31_vampires-and-more-undeath.md`, and `43_glossary.md`.<|end_message|><|content_model_end_sampling|>\
<|message_user|><|content_text|>Briefly summarize how Ziz defines vampires, zombies, and revenants, then stop cleanly.<|end_message|>\
<|message_model|><|content_thinking|>Give a crisp summary of the three undead types and conclude cleanly.<|content_text|># Summary of Key Undead Types\n\n- **Vampires**: Minds broken into serving the Beast, driven by pica for others' agency.\n- **Zombies**: Neutral undead with disassembled agency who retreat into the closest available hope.\n- **Revenants**: Unkillable intent-driven minds holding onto the possibility of changing the world.\n\nThat concludes the summary.<|end_message|><|content_model_end_sampling|>";

    let conv2 = "<|message_system|><|content_text|>You are an expert Rust systems engineer. Thinking effort level: 0.1<|end_message|>\
<|message_user|><|content_text|>Write a safe Rust function `pub fn clamp_u8(x: i32) -> u8` and a unit test.<|end_message|>\
<|message_model|><|content_thinking|>Simple pure function using `x.clamp(0, 255) as u8`.<|content_text|>```rust\npub fn clamp_u8(x: i32) -> u8 {\n    x.clamp(0, 255) as u8\n}\n\n#[test]\nfn test_clamp() {\n    assert_eq!(clamp_u8(-5), 0);\n    assert_eq!(clamp_u8(300), 255);\n}\n```<|end_message|><|content_model_end_sampling|>\
<|message_user|><|content_text|>Now check `src/lib.rs` using read_file.<|end_message|>\
<|message_model|><|content_thinking|>Call read_file on src/lib.rs.<|end_message|><|message_model|>read_file<|content_invoke_tool_json|>{\"path\": \"src/lib.rs\"}<|end_message|><|content_model_end_sampling|>\
<|message_tool|>read_file<|content_text|>pub mod engine;\npub mod spec;<|end_message|>\
<|message_model|><|content_thinking|>Everything is read; provide a concise final response.<|content_text|>`src/lib.rs` exports two public modules: `engine` and `spec`.<|end_message|><|content_model_end_sampling|>";

    let segs = vec![tk.encode(conv1, true), tk.encode(conv2, true)];
    let mut eos_positions = Vec::new();
    for (si, seg) in segs.iter().enumerate() {
        for pos in 0..seg.len().saturating_sub(1) {
            if seg[pos + 1] == tk.eos {
                eos_positions.push((si, pos));
            }
        }
    }
    (segs, eos_positions)
}

#[derive(Clone, Copy, Debug, Default)]
struct EvalMetrics {
    base_kl: f64,
    lcd_kl: f64,
    lcd_t1: f64,
    loop_kl: f64,
    loop_t1: f64,
    eos_mean_p: f64,
    eos_min_p: f64,
    eos_t1: f64,
    eos_margin: f64,
}

fn eval_segs_chunk(eng: &Engine, segs: &[Vec<u32>], chunk: usize) -> Vec<Vec<TopKLogits>> {
    let mut out = Vec::with_capacity(segs.len());
    for seg in segs {
        let mut s_out = Vec::with_capacity(seg.len());
        let mut pos = 0usize;
        while pos < seg.len() {
            let ch = (seg.len() - pos).min(chunk);
            let (tk64, _) = eng.verify_tokens_dense(pos, &seg[pos..pos + ch], false);
            eng.commit_verify_dense(pos, ch);
            s_out.extend(tk64);
            pos += ch;
        }
        out.push(s_out);
    }
    out
}

fn kl_and_t1(
    t_dists: &[Vec<(u32, f32)>],
    t_top1: &[u32],
    s_top64: &[TopKLogits],
    softcap: f32,
) -> (f64, f64) {
    let n = t_dists.len().min(s_top64.len());
    if n == 0 { return (0.0, 100.0); }
    let mut kl = 0.0f64;
    let mut t1 = 0usize;
    for i in 0..n {
        if s_top64[i].ids[0] == t_top1[i] { t1 += 1; }
        let p = filtered_target_dist(&s_top64[i], 1.0, 0.95, 64, softcap);
        for &(id, qx) in &t_dists[i] {
            if qx > 1e-9 {
                let px = p.iter().find(|&&(pid, _)| pid == id).map_or(1e-6f32, |&(_, v)| v.max(1e-6));
                kl += (qx as f64) * ((qx as f64) / (px as f64)).ln();
            }
        }
    }
    (kl / n as f64, 100.0 * t1 as f64 / n as f64)
}

fn eval_eos_metrics(eos_toks: &[Vec<TopKLogits>], eos_positions: &[(usize, usize)], eos_id: u32, softcap: f32) -> (f64, f64, f64, f64) {
    if eos_positions.is_empty() { return (0.0, 0.0, 0.0, 0.0); }
    let mut sum_p = 0.0f64;
    let mut min_p = 1.0f64;
    let mut t1_hits = 0usize;
    let mut sum_margin = 0.0f64;
    for &(si, pos) in eos_positions {
        let tk64 = &eos_toks[si][pos];
        let p = filtered_target_dist(tk64, 1.0, 0.95, 64, softcap);
        let pe = p.iter().find(|&&(id, _)| id == eos_id).map_or(0.0f32, |&(_, v)| v) as f64;
        sum_p += pe;
        min_p = min_p.min(pe);
        if tk64.ids[0] == eos_id { t1_hits += 1; }
        let cap = |v: f32| if softcap > 0.0 { softcap * (v / softcap).tanh() } else { v };
        let mut eos_l = -100.0f32;
        let mut best_other = -100.0f32;
        for j in 0..tk64.k {
            let lv = cap(tk64.vals[j]);
            if tk64.ids[j] == eos_id {
                eos_l = lv;
            } else if lv > best_other {
                best_other = lv;
            }
        }
        sum_margin += (eos_l - best_other) as f64;
    }
    let n = eos_positions.len() as f64;
    (sum_p / n, min_p, 100.0 * t1_hits as f64 / n, sum_margin / n)
}

fn cosine_and_rel_l2(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut d2 = 0.0f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let fa = va as f64;
        let fb = vb as f64;
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
        let d = fa - fb;
        d2 += d * d;
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-20);
    let rel = (d2 / nb.max(1e-20)).sqrt();
    let ratio = (na / nb.max(1e-20)).sqrt();
    (cos, rel, ratio)
}

fn pack_p0_bridge_residual(w_res: &[f32], bias: &[f32]) -> (Vec<u16>, Vec<f32>) {
    let mut wf = vec![0u16; E * E];
    for i in 0..(E * E) {
        wf[i] = f32_to_f16(w_res[i]);
    }
    (wf, bias.to_vec())
}

/// Convert direct map `y ≈ W_dir @ x + bias` into residual bridge `W_res = W_dir - I` for `encode_p0_bridge`.
fn direct_to_residual_p0(w_dir: &[f32], bias: &[f32]) -> (Vec<u16>, Vec<f32>) {
    let mut w_res = w_dir.to_vec();
    for i in 0..E {
        w_res[i * E + i] -= 1.0;
    }
    pack_p0_bridge_residual(&w_res, bias)
}

/// Run the full CircuitLens + NeuronLens + Plato's Key Mechanistic Interpretability Diagnostic!
pub fn run_diag_mechinterp(eng: &Engine, tk: &Tokenizer, ds: &mut DSpark, only_4b: bool) -> Result<(), String> {
    let t0 = Instant::now();
    let lcd_teacher_cfg = LoopCdCfg {
        mode: LoopCdMode::Adaptive,
        omega: 0.5,
        alpha: 0.0,
        ref_pass: 0,
        use_coda: true,
    }
    .sanitized();

    let patch_path = Path::new("/Users/eris/Documents/Programming/Projects/inkling-engine/models/ws_2pass_p0_loopcd.ipatch");
    let patch_p0 = WsPatch::load(patch_path)?;

    // Build 4 targeted probe sets
    let (eos_segs, eos_positions) = build_eos_chat_segments(tk);
    let mut clean_segs = Vec::new();
    if let Some(s) = load_seg(tk, "/Users/eris/Documents/Programming/temp/ziz/31_vampires-and-more-undeath.md", 512, 256) {
        clean_segs.push(s);
    }
    if let Some(s) = load_seg(tk, "/Users/eris/Documents/Programming/Projects/inkling-engine/src/dspark.rs", 256, 256) {
        clean_segs.push(s);
    }
    let mut loop_segs = Vec::new();
    // Exact failing transcript from Z3K_ws2p_baked_v2 (contains both choppy repetition AND line 162->163 EOS restart!)
    if let Some(s) = load_seg(tk, "/Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/ziz_notools/Z3K_ws2p_baked_v2/final_response.md", 800, 256) {
        loop_segs.push(s);
    }
    if let Some(s) = load_seg(tk, "/Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/ziz_notools/Z3K_ws2p_baked_final/final_response.md", 1200, 256) {
        loop_segs.push(s);
    }
    if loop_segs.is_empty() {
        if let Some(s) = load_seg(tk, "/Users/eris/Documents/Programming/temp/ziz/43_glossary.md", 1024, 256) {
            loop_segs.push(s);
        }
    }

    println!("\n======================================================================================================================");
    println!("  CIRCUITLENS + NEURONLENS + PLATO'S KEY MECHANISTIC INTERPRETABILITY DIAGNOSTIC");
    println!("  EOS probes: {} transitions in {} segs | Clean: {} segs | Loop: {} segs | Patch: {}",
             eos_positions.len(), eos_segs.len(), clean_segs.len(), loop_segs.len(), patch_p0.summary());
    println!("======================================================================================================================");

    // Reset engine to exact 3-Pass lossless teacher
    let reset_exact = |eng: &Engine| {
        eng.restore_pb();
        eng.set_ws_bridge(None);
        eng.set_moe_down_q4(false);
        eng.set_moe_down_q4_mask((1u32 << N_PHYS) - 1);
        eng.verify_moe.set(VerifyMoeOpt::exact());
        eng.per_stage_moe.set(None);
        eng.n_pass_override.set(N_PASS);
        eng.skip_pass0.set(false);
        eng.skip_visit_mask.set(0);
        eng.skip_moe_mask.set(0);
        eng.set_loopcd(LoopCdCfg::off());
    };

    // -------------------------------------------------------------------------
    // STEP 0: Harvest EXACT 3-Pass Base AND 3-Pass LoopCD-Adaptive Teachers
    // -------------------------------------------------------------------------
    if !only_4b {
    reset_exact(eng);
    let base_clean_raw = eval_segs_chunk(eng, &clean_segs, 4);
    let base_eos_raw = eval_segs_chunk(eng, &eos_segs, 4);
    let mut base_clean_dists = Vec::new();
    let mut base_clean_t1 = Vec::new();
    for v in &base_clean_raw {
        for tk64 in v {
            base_clean_t1.push(tk64.ids[0]);
            base_clean_dists.push(filtered_target_dist(tk64, 1.0, 0.95, 64, eng.softcap));
        }
    }
    let (eos_p_3p, eos_min_3p, eos_t1_3p, eos_m_3p) = eval_eos_metrics(&base_eos_raw, &eos_positions, tk.eos, eng.softcap);

    eng.set_loopcd(lcd_teacher_cfg);
    let lcd_clean_raw = eval_segs_chunk(eng, &clean_segs, 4);
    let lcd_loop_raw = eval_segs_chunk(eng, &loop_segs, 4);
    let lcd_eos_raw = eval_segs_chunk(eng, &eos_segs, 4);
    eng.set_loopcd(LoopCdCfg::off());
    let mut lcd_clean_dists = Vec::new();
    let mut lcd_clean_t1 = Vec::new();
    for v in &lcd_clean_raw {
        for tk64 in v {
            lcd_clean_t1.push(tk64.ids[0]);
            lcd_clean_dists.push(filtered_target_dist(tk64, 1.0, 0.95, 64, 0.0));
        }
    }
    let mut lcd_loop_dists = Vec::new();
    let mut lcd_loop_t1 = Vec::new();
    for v in &lcd_loop_raw {
        for tk64 in v {
            lcd_loop_t1.push(tk64.ids[0]);
            lcd_loop_dists.push(filtered_target_dist(tk64, 1.0, 0.95, 64, 0.0));
        }
    }
    let (eos_p_lcd, eos_min_lcd, eos_t1_lcd, eos_m_lcd) = eval_eos_metrics(&lcd_eos_raw, &eos_positions, tk.eos, 0.0);

    let eval_current_ch = |eng: &Engine, chunk: usize| -> EvalMetrics {
        let sc = eng.effective_decode_softcap();
        let cl_raw = eval_segs_chunk(eng, &clean_segs, chunk);
        let lp_raw = eval_segs_chunk(eng, &loop_segs, chunk);
        let eo_raw = eval_segs_chunk(eng, &eos_segs, chunk);
        let cl_flat: Vec<TopKLogits> = cl_raw.into_iter().flatten().collect();
        let lp_flat: Vec<TopKLogits> = lp_raw.into_iter().flatten().collect();
        let (base_kl, _) = kl_and_t1(&base_clean_dists, &base_clean_t1, &cl_flat, sc);
        let (lcd_kl, lcd_t1) = kl_and_t1(&lcd_clean_dists, &lcd_clean_t1, &cl_flat, sc);
        let (loop_kl, loop_t1) = kl_and_t1(&lcd_loop_dists, &lcd_loop_t1, &lp_flat, sc);
        let (eos_mean_p, eos_min_p, eos_t1, eos_margin) = eval_eos_metrics(&eo_raw, &eos_positions, tk.eos, sc);
        EvalMetrics { base_kl, lcd_kl, lcd_t1, loop_kl, loop_t1, eos_mean_p, eos_min_p, eos_t1, eos_margin }
    };

    let print_row = |label: &str, m: EvalMetrics| {
        use std::io::Write;
        println!(
            "  {:>42} | BaseKL={:>6.4} | LcdKL={:>6.4} ({:>4.1}%) | LoopKL={:>6.4} ({:>4.1}%) | EOS P={:>5.3} (min {:>5.3}, T1 {:>5.1}%, m={:>+6.2})",
            label, m.base_kl, m.lcd_kl, m.lcd_t1, m.loop_kl, m.loop_t1, m.eos_mean_p, m.eos_min_p, m.eos_t1, m.eos_margin
        );
        let _ = std::io::stdout().flush();
    };

    // =========================================================================
    // REPORT 1: CIRCUITLENS STAGE-BY-STAGE SpecMoE + BATCH-INVARIANT MASS PRUNING
    // =========================================================================
    println!("\n--- [REPORT 1] CIRCUITLENS STAGE-BY-STAGE SpecMoE & BATCH-INVARIANT `mass_pct` ISOLATION (chunk=4) ---");
    println!(
        "  {:>42} | BaseKL=0.0000 | LcdKL=   ref         | LoopKL=   ref         | EOS P={:>5.3} (min {:>5.3}, T1 {:>5.1}%, m={:>+6.2})",
        "0a. 3-Pass Exact (Native Q8/Q5, Top-8)", eos_p_3p, eos_min_3p, eos_t1_3p, eos_m_3p
    );
    println!(
        "  {:>42} | BaseKL=   ref | LcdKL=0.0000 (100.0) | LoopKL=0.0000 (100.0) | EOS P={:>5.3} (min {:>5.3}, T1 {:>5.1}%, m={:>+6.2})",
        "0b. 3-Pass LoopCD-Adaptive (w=0.5)", eos_p_lcd, eos_min_lcd, eos_t1_lcd, eos_m_lcd
    );

    reset_exact(eng);
    eng.apply_ws_patch(&patch_p0, false, true);
    eng.skip_pass0.set(true);
    eng.init_moe_down_q4_full(true, true, None, None, patch_p0.alphaedit_dn.as_ref());

    let ex = VerifyMoeOpt::exact();
    let b10 = VerifyMoeOpt { topk: 8, budget: 10, pin_k: 2, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let b12 = VerifyMoeOpt { topk: 8, budget: 12, pin_k: 3, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let b08 = VerifyMoeOpt { topk: 8, budget: 8, pin_k: 2, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let m85 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 85, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let m80 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 80, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let m75 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let b10_p6_d50 = VerifyMoeOpt { topk: 8, budget: 10, pin_k: 2, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 6 };

    let stage_tests: Vec<(&str, VerifyMoeOpt, Option<[VerifyMoeOpt; 5]>)> = vec![
        ("1. WS2P + WHTdnQ4 + Top-8 Exact", ex, None),
        ("2a. b10 ONLY on Prelude (L0..5)", ex, Some([b10, ex, ex, ex, ex])),
        ("2b. b10 ONLY on Pass 1 (L6..17)", ex, Some([ex, ex, b10, ex, ex])),
        ("2c. b10 ONLY on Pass 2 (L6..17)", ex, Some([ex, ex, ex, b10, ex])),
        ("2d. b10 ONLY on Coda (L18..23)", ex, Some([ex, ex, ex, ex, b10])),
        ("2e. Flat b10 ALL stages (OLD)", b10, None),
        ("3a. Batch-Inv mass=85%(min3) ALL", m85, None),
        ("3b. Batch-Inv mass=80%(min3) ALL", m80, None),
        ("3c. Batch-Inv mass=75%(min2) ALL", m75, None),
        ("3d. Stage [ex, -, m80, m85, ex]", ex, Some([ex, ex, m80, m85, ex])),
        ("3e. Stage [ex, -, m75, m80, ex]", ex, Some([ex, ex, m75, m80, ex])),
        ("3f. Stage [ex, -, b10, b12, ex]", ex, Some([ex, ex, b10, b12, ex])),
        ("3g. Stage [ex, -, b08, b10, ex]", ex, Some([ex, ex, b08, b10, ex])),
        ("3h. Stage [b12, -, b10, b10, ex]", ex, Some([b12, ex, b10, b10, ex])),
    ];
    for (lbl, flat, stg) in &stage_tests {
        eng.verify_moe.set(*flat);
        eng.per_stage_moe.set(*stg);
        print_row(lbl, eval_current_ch(eng, 4));
    }
    eng.per_stage_moe.set(None);
    eng.verify_moe.set(VerifyMoeOpt::exact());

    // =========================================================================
    // REPORT 3: CIRCUITLENS + NEURONLENS INTERNAL LAYER DRIFT & OUTLIER CHANNELS
    // =========================================================================
    println!("\n--- [REPORT 3] CIRCUITLENS + NEURONLENS INTERNAL DRIFT & OUTLIER CHANNELS (3P Exact vs WS2P-P0 Full Stack) ---");
    let harvest_states = |eng: &Engine, segs: &[Vec<u32>]| -> (Vec<Vec<f32>>, Vec<f32>, Vec<f32>) {
        eng.enable_ws_harvest(true);
        eng.clear_ws_harvest_stats();
        let mut layer_h = vec![Vec::new(); N_PHYS];
        let mut fout_all = Vec::new();
        for seg in segs {
            let mut pos = 0usize;
            while pos < seg.len() {
                let ch = (seg.len() - pos).min(4);
                let _ = eng.verify_tokens_dense(pos, &seg[pos..pos + ch], false);
                eng.commit_verify_dense(pos, ch);
                let href = eng.ws_harvest.borrow();
                let h = href.as_ref().unwrap();
                let lh = read_buf_f32(&h.layer_h, N_PHYS * 8 * E);
                for ip in 0..N_PHYS {
                    let off = ip * 8 * E;
                    layer_h[ip].extend_from_slice(&lh[off..off + ch * E]);
                }
                fout_all.extend_from_slice(&read_buf_f32(&h.fout, ch * E));
                pos += ch;
            }
        }
        let exp_mass = {
            let href = eng.ws_harvest.borrow();
            read_buf_f32(&href.as_ref().unwrap().exp_mass, N_PHYS * NEXP)
        };
        eng.disable_ws_harvest();
        (layer_h, fout_all, exp_mass)
    };

    // Harvest 3P Exact on EOS + CLEAN
    reset_exact(eng);
    let (lh_3p_eos, fout_3p_eos, em_3p_eos) = harvest_states(eng, &eos_segs);
    let (lh_3p_cl, fout_3p_cl, _em_3p_cl) = harvest_states(eng, &clean_segs);

    // Harvest WS2P-P0 full stack (with Safe-PREFIX b10p6 d50 + WHTdnQ4 ALL-24 + AE)
    eng.apply_ws_patch(&patch_p0, false, true);
    eng.skip_pass0.set(true);
    eng.init_moe_down_q4_full(true, true, None, None, patch_p0.alphaedit_dn.as_ref());
    eng.verify_moe.set(b10_p6_d50);
    let (lh_ws_eos, fout_ws_eos, em_ws_eos) = harvest_states(eng, &eos_segs);
    let (lh_ws_cl, fout_ws_cl, _em_ws_cl) = harvest_states(eng, &clean_segs);

    // Print per-layer drift table (focusing on EOS transitions + overall!)
    println!("  Layer | Stage | Clean cos / relL2 / normR | EOS-All cos / relL2 / normR | Router exp_mass cos");
    for ip in 0..N_PHYS {
        let stage = if ip < 6 { "Pre " } else if ip < 18 { "Loop" } else { "Coda" };
        let (cc, cr, cnr) = cosine_and_rel_l2(&lh_ws_cl[ip], &lh_3p_cl[ip]);
        let (ec, er, enr) = cosine_and_rel_l2(&lh_ws_eos[ip], &lh_3p_eos[ip]);
        let (rc, _, _) = cosine_and_rel_l2(
            &em_ws_eos[ip * NEXP..(ip + 1) * NEXP],
            &em_3p_eos[ip * NEXP..(ip + 1) * NEXP],
        );
        if ip >= 5 {
            println!("   L{ip:>02}  | {stage}  | {cc:.4} / {cr:.3} / {cnr:.3} | {ec:.4} / {er:.3} / {enr:.3} | {rc:.4}");
        }
    }
    let (fc, fr, fnr) = cosine_and_rel_l2(&fout_ws_cl, &fout_3p_cl);
    let (fec, fer, fenr) = cosine_and_rel_l2(&fout_ws_eos, &fout_3p_eos);
    println!("   FOUT | Final | {fc:.4} / {fr:.3} / {fnr:.3} | {fec:.4} / {fer:.3} / {fenr:.3} | (pre-lm_head)");

    // NeuronLens Activation-Range Localization specifically at `<|end_message|>` EOS token positions!
    let mut flat_eos_idx = Vec::new();
    let mut seg_off = 0usize;
    for (si, seg) in eos_segs.iter().enumerate() {
        for &(esi, epos) in &eos_positions {
            if esi == si { flat_eos_idx.push(seg_off + epos); }
        }
        seg_off += seg.len();
    }
    let n_cl_tok = fout_3p_cl.len() / E;
    let mut ch_stats: Vec<(usize, f32, f32, f32, f32)> = Vec::with_capacity(E);
    for c in 0..E {
        let mut s3 = 0.0f64;
        let mut sw = 0.0f64;
        let mut abs_diff = 0.0f64;
        for &idx in &flat_eos_idx {
            let v3 = fout_3p_eos[idx * E + c] as f64;
            let vw = fout_ws_eos[idx * E + c] as f64;
            s3 += v3;
            sw += vw;
            abs_diff += (vw - v3).abs();
        }
        let mut cl_sq = 0.0f64;
        for i in 0..n_cl_tok {
            let v = fout_3p_cl[i * E + c] as f64;
            cl_sq += v * v;
        }
        let n = flat_eos_idx.len().max(1) as f64;
        let cl_rms = (cl_sq / n_cl_tok.max(1) as f64).sqrt() as f32;
        ch_stats.push((c, (abs_diff / n) as f32, (s3 / n) as f32, (sw / n) as f32, cl_rms));
    }
    ch_stats.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("\n  [NeuronLens] Top-10 shifted `ver_fout` channels specifically on `<|end_message|>` EOS transitions:");
    for &(c, diff, m3, mw, cl_rms) in ch_stats.iter().take(10) {
        let ratio = if m3.abs() > 1e-4 { mw / m3 } else { 0.0 };
        println!("    ch={c:>4}: |WS-3P|={diff:.3} | 3P_eos={m3:>+7.3} -> WS_eos={mw:>+7.3} (ratio={ratio:>+5.2}x) | clean_rms={cl_rms:.3}");
    }

    // =========================================================================
    // REPORT 4A: PLATO'S KEY PROCRUSTES vs RIDGE FOR P0-BRIDGE (`prelude -> b0_p0, b1_p0`)
    // =========================================================================
    println!("\n--- [REPORT 4A] PLATO'S KEY ORTHOGONAL PROCRUSTES vs RIDGE FOR P0-BRIDGE (`prelude -> b0_p0, b1_p0`) ---");
    // Harvest training pairs (prose + code + EOS chat = ~3,000+ tok)
    let mut train_p0_segs = Vec::new();
    for &p in &[
        "/Users/eris/Documents/Programming/temp/ziz/25_aliveness.md",
        "/Users/eris/Documents/Programming/temp/ziz/24_spectral-sight-and-good.md",
        "/Users/eris/Documents/Programming/temp/ziz/41_fangs.md",
        "/Users/eris/Documents/Programming/temp/ziz/23_neutral-and-evil.md",
        "/Users/eris/Documents/Programming/Projects/inkling-engine/src/spec.rs",
        "/Users/eris/Documents/Programming/Projects/inkling-engine/src/loopcd.rs",
        "/Users/eris/Documents/Programming/Projects/inkling-engine/src/ws_edit.rs",
    ] {
        if let Some(s) = load_seg(tk, p, 0, 512) { train_p0_segs.push(s); }
    }
    // Include one EOS chat conv in train (conv1), keep conv2 strictly held-out? Even better, evaluate on full clean+loop+eos!
    train_p0_segs.push(eos_segs[0].clone());
    let n_tr: usize = train_p0_segs.iter().map(|s| s.len()).sum();

    reset_exact(eng);
    eng.enable_ws_harvest(false);
    let mut pre_tr = Vec::with_capacity(n_tr * E);
    let mut b0_tr = Vec::with_capacity(n_tr * E);
    let mut b1_tr = Vec::with_capacity(n_tr * E);
    for seg in &train_p0_segs {
        let mut pos = 0usize;
        while pos < seg.len() {
            let ch = (seg.len() - pos).min(8);
            let _ = eng.verify_tokens_dense(pos, &seg[pos..pos + ch], false);
            eng.commit_verify_dense(pos, ch);
            let href = eng.ws_harvest.borrow();
            let h = href.as_ref().unwrap();
            pre_tr.extend_from_slice(&read_buf_f32(&h.prelude, ch * E));
            b0_tr.extend_from_slice(&read_buf_f32(&h.b0[0], ch * E));
            b1_tr.extend_from_slice(&read_buf_f32(&h.b1[0], ch * E));
            pos += ch;
        }
    }
    eng.disable_ws_harvest();

    let t_svd = Instant::now();
    // 1. Plato's Key Uncentered Procrustes: y ≈ s * Q @ x
    let (w0_pu, b0_pu, s0_pu, _) = solve_procrustes(&pre_tr, &b0_tr, n_tr, E, false)?;
    let (w1_pu, b1_pu, s1_pu, _) = solve_procrustes(&pre_tr, &b1_tr, n_tr, E, false)?;
    // 2. Plato's Key Centered Procrustes: y ≈ mu_y + s * Q @ (x - mu_x)
    let (w0_pc, b0_pc, s0_pc, _) = solve_procrustes(&pre_tr, &b0_tr, n_tr, E, true)?;
    let (w1_pc, b1_pc, s1_pc, _) = solve_procrustes(&pre_tr, &b1_tr, n_tr, E, true)?;
    // 3. Residual Procrustes: (y - x) ≈ mu_dy + s * Q @ (x - mu_x)
    let dy0_tr: Vec<f32> = b0_tr.iter().zip(pre_tr.iter()).map(|(&y, &x)| y - x).collect();
    let dy1_tr: Vec<f32> = b1_tr.iter().zip(pre_tr.iter()).map(|(&y, &x)| y - x).collect();
    let (w0_pr, b0_pr, s0_pr, _) = solve_procrustes(&pre_tr, &dy0_tr, n_tr, E, true)?;
    let (w1_pr, b1_pr, s1_pr, _) = solve_procrustes(&pre_tr, &dy1_tr, n_tr, E, true)?;
    println!("  [Plato's Key SVD] Solved 6x [2304x2304] SVDs in {:.2}s! scales: uncent=({s0_pu:.3},{s1_pu:.3}), cent=({s0_pc:.3},{s1_pc:.3}), res=({s0_pr:.3},{s1_pr:.3})",
             t_svd.elapsed().as_secs_f64());

    // 4. Fresh Ridge (lam=30k, bias_lam=2k) on same corpus for apples-to-apples comparison
    let d_in = E + 1;
    let mut x_aug = vec![0.0f32; n_tr * d_in];
    for i in 0..n_tr {
        x_aug[i * d_in..i * d_in + E].copy_from_slice(&pre_tr[i * E..(i + 1) * E]);
        x_aug[i * d_in + E] = 1.0;
    }
    let w0_rg_aug = solve_ridge_ex(&x_aug, &dy0_tr, n_tr, d_in, E, 30000.0, Some(2000.0))?;
    let w1_rg_aug = solve_ridge_ex(&x_aug, &dy1_tr, n_tr, d_in, E, 30000.0, Some(2000.0))?;
    let split_aug = |wa: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let mut w = vec![0.0f32; E * E];
        let mut b = vec![0.0f32; E];
        for r in 0..E {
            w[r * E..(r + 1) * E].copy_from_slice(&wa[r * d_in..r * d_in + E]);
            b[r] = wa[r * d_in + E];
        }
        (w, b)
    };
    let (w0_rg, b0_rg) = split_aug(&w0_rg_aug);
    let (w1_rg, b1_rg) = split_aug(&w1_rg_aug);

    // Hybrid: 0.5 * Centered Procrustes (in residual form) + 0.5 * Ridge!
    let mut w0_hyb = vec![0.0f32; E * E];
    let mut w1_hyb = vec![0.0f32; E * E];
    let mut b0_hyb = vec![0.0f32; E];
    let mut b1_hyb = vec![0.0f32; E];
    for r in 0..E {
        b0_hyb[r] = 0.5 * b0_pc[r] + 0.5 * b0_rg[r];
        b1_hyb[r] = 0.5 * b1_pc[r] + 0.5 * b1_rg[r];
        for c in 0..E {
            let id = if r == c { 1.0f32 } else { 0.0f32 };
            w0_hyb[r * E + c] = 0.5 * (w0_pc[r * E + c] - id) + 0.5 * w0_rg[r * E + c];
            w1_hyb[r * E + c] = 0.5 * (w1_pc[r * E + c] - id) + 0.5 * w1_rg[r * E + c];
        }
    }

    let make_br = |p0: (Vec<u16>, Vec<f32>), p1: (Vec<u16>, Vec<f32>)| ReplaceMeBridge {
        b0_w_f16: p0.0, b0_bias: p0.1,
        b1_w_f16: p1.0, b1_bias: p1.1,
        out_w_f16: Vec::new(), out_bias: Vec::new(),
    };
    let br_cands: Vec<(&str, ReplaceMeBridge)> = vec![
        ("Old .ipatch Ridge P0-Bridge", patch_p0.bridge.clone().unwrap()),
        ("Plato's Key Uncentered Procrustes (s*Q)", make_br(direct_to_residual_p0(&w0_pu, &b0_pu), direct_to_residual_p0(&w1_pu, &b1_pu))),
        ("Plato's Key Centered Procrustes (mu+sQ)", make_br(direct_to_residual_p0(&w0_pc, &b0_pc), direct_to_residual_p0(&w1_pc, &b1_pc))),
        ("Plato's Key Residual Procrustes (x+sQ)", make_br(pack_p0_bridge_residual(&w0_pr, &b0_pr), pack_p0_bridge_residual(&w1_pr, &b1_pr))),
        ("Fresh Chat+EOS Ridge (lam=30k)", make_br(pack_p0_bridge_residual(&w0_rg, &b0_rg), pack_p0_bridge_residual(&w1_rg, &b1_rg))),
        ("Plato(Cent) + Ridge 50/50 Hybrid", make_br(pack_p0_bridge_residual(&w0_hyb, &b0_hyb), pack_p0_bridge_residual(&w1_hyb, &b1_hyb))),
    ];

    reset_exact(eng);
    eng.skip_pass0.set(true);
    for (lbl, br) in &br_cands {
        eng.set_ws_bridge(Some(br));
        print_row(lbl, eval_current_ch(eng, 8));
    }
    } // end if !only_4b

    // =========================================================================
    // REPORT 4B (FP16-FIXED!): PLATO'S KEY BETWEEN `WS2P-P0` AND `DSpark`!
    // =========================================================================
    println!("\n--- [REPORT 4B] PLATO'S KEY BETWEEN `WS2P-P0` AND `DSpark` (FP16 4-Tap Alignment & Live E[L]) ---");
    let mut tap_train_segs = Vec::new();
    for &p in &[
        "/Users/eris/Documents/Programming/temp/ziz/25_aliveness.md",
        "/Users/eris/Documents/Programming/temp/ziz/24_spectral-sight-and-good.md",
        "/Users/eris/Documents/Programming/Projects/inkling-engine/src/spec.rs",
        "/Users/eris/Documents/Programming/Projects/inkling-engine/src/loopcd.rs",
    ] {
        if let Some(s) = load_seg(tk, p, 0, 512) { tap_train_segs.push(s); }
    }
    tap_train_segs.push(eos_segs[0].clone());

    let harvest_taps = |eng: &Engine, segs: &[Vec<u32>]| -> [Vec<f32>; 4] {
        let mut out: [Vec<f32>; 4] = Default::default();
        for seg in segs {
            let mut pos = 0usize;
            while pos < seg.len() {
                let ch = (seg.len() - pos).min(4);
                let _ = eng.verify_tokens_dense(pos, &seg[pos..pos + ch], true);
                eng.commit_verify_dense(pos, ch);
                let tb = eng.verify_taps_buf();
                let raw = read_buf_f16_as_f32(&tb, 4 * 8 * E);
                for tap in 0..4 {
                    let base = tap * 8 * E;
                    out[tap].extend_from_slice(&raw[base..base + ch * E]);
                }
                pos += ch;
            }
        }
        out
    };

    reset_exact(eng);
    let taps_3p_tr = harvest_taps(eng, &tap_train_segs);
    let taps_3p_va = harvest_taps(eng, &clean_segs);

    // Evaluate WS2P-P0 with our winning CircuitLens batch-invariant Stage [ex, -, m80, m85, ex]!
    let ex = VerifyMoeOpt::exact();
    let m80 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 80, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let m85 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 85, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    eng.apply_ws_patch(&patch_p0, false, true);
    eng.skip_pass0.set(true);
    eng.init_moe_down_q4_full(true, true, None, None, patch_p0.alphaedit_dn.as_ref());
    eng.verify_moe.set(ex);
    eng.per_stage_moe.set(Some([ex, ex, m80, m85, ex]));
    let taps_ws_tr = harvest_taps(eng, &tap_train_segs);
    let taps_ws_va = harvest_taps(eng, &clean_segs);

    let n_tap_tr = taps_3p_tr[0].len() / E;
    let n_tap_va = taps_3p_va[0].len() / E;
    let mut tap_w = Vec::with_capacity(4);
    let mut tap_b = Vec::with_capacity(4);
    for t in 0..4 {
        let (c0, r0, nr0) = cosine_and_rel_l2(&taps_ws_va[t], &taps_3p_va[t]);
        let (wt, bt, st, _) = solve_procrustes(&taps_ws_tr[t], &taps_3p_tr[t], n_tap_tr, E, true)?;
        let mut pred = vec![0.0f32; n_tap_va * E];
        for i in 0..n_tap_va {
            let x = &taps_ws_va[t][i * E..(i + 1) * E];
            let y = &mut pred[i * E..(i + 1) * E];
            for r in 0..E {
                let mut acc = bt[r];
                let row = r * E;
                for c in 0..E { acc += wt[row + c] * x[c]; }
                y[r] = acc;
            }
        }
        let (c1, r1, nr1) = cosine_and_rel_l2(&pred, &taps_3p_va[t]);
        println!(
            "  Tap {t} (v{}): RAW cos={c0:.4} relL2={r0:.3} normR={nr0:.3}  -->  PLATO(s={st:.3}) cos={c1:.4} relL2={r1:.3} normR={nr1:.3}",
            [5, 23, 41, 48][t]
        );
        tap_w.push(wt);
        tap_b.push(bt);
    }

    // Live DSpark K=3 acceptance test against WS2P-P0 (FP16 taps!):
    let eval_ds_tap_mode = |eng: &Engine, ds: &mut DSpark, mode: u8, dt: f32| -> (f64, [f64; 3]) {
        ds.restore_loopcd_calib();
        ds.draft_temp_scale = dt;
        let eff_sc = eng.effective_decode_softcap();
        let rot_buf = eng.gpu.buffer(4 * 8 * E * 2); // FP16!
        let mut sum_acc = [0.0f64; 3];
        let mut cnt = 0usize;
        let mut va_tok_off = 0usize;
        for seg in &clean_segs {
            ds.reset();
            let mut pos = 0usize;
            while pos + 4 < seg.len() {
                let ch = (seg.len() - pos).min(4);
                if pos >= 16 && (pos % 16 == 0) {
                    let mut rng_d = 777u64 + pos as u64;
                    let cb = eng.gpu.cmd();
                    let e = crate::metal::Enc::new(&cb);
                    ds.encode_draft(eng, &e, pos, seg[pos], 3, 1.0, 0.95, 64, &mut rng_d);
                    e.end();
                    cb.commit();
                    cb.waitUntilCompleted();
                    let prop = ds.read_draft_result(3, 1.0, 0.95, 64);
                    if let Some(ref dists) = prop.dists {
                        let batch = [seg[pos], prop.tokens[0], prop.tokens[1], prop.tokens[2]];
                        let (tk64, _) = eng.verify_tokens_dense(pos, &batch, false);
                        for s in 0..3 {
                            let q = filtered_target_dist(&tk64[s], 1.0, 0.95, 64, eff_sc);
                            let p = &dists[s];
                            let mut ov = 0.0f64;
                            for &(id, qx) in &q {
                                if let Some(&(_, px)) = p.iter().find(|&&(pid, _)| pid == id) {
                                    ov += qx.min(px) as f64;
                                }
                            }
                            sum_acc[s] += ov;
                        }
                        cnt += 1;
                    }
                }
                let _ = eng.verify_tokens_dense(pos, &seg[pos..pos + ch], true);
                eng.commit_verify_dense(pos, ch);
                let tb = eng.verify_taps_buf();
                if mode == 0 {
                    ds.ingest_context_kv(eng, &tb, 8, 0, ch, pos, false);
                } else if mode == 1 {
                    let raw = read_buf_f16_as_f32(&tb, 4 * 8 * E);
                    let mut rot = raw.clone();
                    for t in 1..4 {
                        for j in 0..ch {
                            let off = t * 8 * E + j * E;
                            let x = &raw[off..off + E];
                            let y = &mut rot[off..off + E];
                            for r in 0..E {
                                let mut acc = tap_b[t][r];
                                let row = r * E;
                                for c in 0..E { acc += tap_w[t][row + c] * x[c]; }
                                y[r] = acc;
                            }
                        }
                    }
                    write_buf_f16_from_f32(&rot_buf, &rot);
                    ds.ingest_context_kv(eng, &rot_buf, 8, 0, ch, pos, false);
                } else {
                    let mut raw = vec![0.0f32; 4 * 8 * E];
                    for t in 0..4 {
                        for j in 0..ch {
                            let src_off = (va_tok_off + pos + j) * E;
                            let dst_off = t * 8 * E + j * E;
                            raw[dst_off..dst_off + E].copy_from_slice(&taps_3p_va[t][src_off..src_off + E]);
                        }
                    }
                    write_buf_f16_from_f32(&rot_buf, &raw);
                    ds.ingest_context_kv(eng, &rot_buf, 8, 0, ch, pos, false);
                }
                pos += ch;
            }
            va_tok_off += seg.len();
        }
        let a = [sum_acc[0] / cnt.max(1) as f64, sum_acc[1] / cnt.max(1) as f64, sum_acc[2] / cnt.max(1) as f64];
        let el = 1.0 + a[0] + a[0] * a[1] + a[0] * a[1] * a[2];
        (el, a)
    };

    for &(lbl, mode, dt) in &[
        ("1. Raw WS2P taps (dt=0.55)", 0u8, 0.55f32),
        ("2. PLATO'S KEY rotated taps (dt=0.55)", 1u8, 0.55f32),
        ("3. Oracle 3P Exact taps (dt=0.55)", 2u8, 0.55f32),
        ("4. Raw WS2P taps (dt=0.70)", 0u8, 0.70f32),
        ("5. PLATO'S KEY rotated taps (dt=0.70)", 1u8, 0.70f32),
        ("6. Raw WS2P taps (dt=0.85)", 0u8, 0.85f32),
        ("7. PLATO'S KEY rotated taps (dt=0.85)", 1u8, 0.85f32),
        ("8. Raw WS2P taps (dt=1.00)", 0u8, 1.00f32),
        ("9. PLATO'S KEY rotated taps (dt=1.00)", 1u8, 1.00f32),
    ] {
        let (el, a) = eval_ds_tap_mode(eng, ds, mode, dt);
        println!("  {:>40} | E[L]={el:.3} | acc=[{:.1}%, {:.1}%, {:.1}%]", lbl, a[0] * 100.0, a[1] * 100.0, a[2] * 100.0);
    }

    // Also test Plato's Key on `DSpark -> WS2P-P0` (does `WS2P-P0`'s `dspark_calib` fuse_alpha + delta_h_bias boost E[L]?!)
    println!("\n  [DSpark WS2P-P0 Calibration Probe] Testing fuse_alpha & delta_h_bias (3P->WS2P mean shift)!");
    let mut mean_dh = vec![0.0f32; E];
    for i in 0..n_tap_tr {
        for c in 0..E {
            mean_dh[c] += taps_ws_tr[3][i * E + c] - taps_3p_tr[3][i * E + c];
        }
    }
    for c in 0..E { mean_dh[c] /= n_tap_tr.max(1) as f32; }
    let orig_fa = ds.fuse_alpha;
    for &(dt, beta, t3_boost) in &[
        (0.55f32, 0.0f32, 0.0f32),
        (0.55, 0.5, 0.0),
        (0.55, 1.0, 0.0),
        (0.75, 0.5, 0.0),
        (0.75, 1.0, 0.0),
        (0.85, 0.5, 0.10),
        (0.85, 1.0, 0.10),
        (0.75, 0.5, -0.10),
    ] {
        let mut fa = orig_fa;
        if t3_boost.abs() > 1e-4 {
            for r in 0..4 {
                fa[r][3] = (fa[r][3] + t3_boost).clamp(0.02, 0.95);
                let s: f32 = fa[r].iter().sum();
                for c in 0..4 { fa[r][c] /= s; }
            }
        }
        let cal = crate::ws_edit::DsLoopCdCalib {
            fuse_alpha: fa,
            step_temp: [1.0; 7],
            delta_h_bias: mean_dh.iter().map(|&v| v * beta).collect(),
        };
        ds.apply_loopcd_calib(eng, &cal);
        ds.draft_temp_scale = dt;
        // Quick eval using mode=0 (raw WS2P taps!) without resetting calib
        let eff_sc = eng.effective_decode_softcap();
        let mut sum_acc = [0.0f64; 3];
        let mut cnt = 0usize;
        for seg in &clean_segs {
            ds.reset();
            let mut pos = 0usize;
            while pos + 4 < seg.len() {
                let ch = (seg.len() - pos).min(4);
                if pos >= 16 && (pos % 16 == 0) {
                    let mut rng_d = 777u64 + pos as u64;
                    let cb = eng.gpu.cmd();
                    let e = crate::metal::Enc::new(&cb);
                    ds.encode_draft(eng, &e, pos, seg[pos], 3, 1.0, 0.95, 64, &mut rng_d);
                    e.end();
                    cb.commit();
                    cb.waitUntilCompleted();
                    let prop = ds.read_draft_result(3, 1.0, 0.95, 64);
                    if let Some(ref dists) = prop.dists {
                        let batch = [seg[pos], prop.tokens[0], prop.tokens[1], prop.tokens[2]];
                        let (tk64, _) = eng.verify_tokens_dense(pos, &batch, false);
                        for s in 0..3 {
                            let q = filtered_target_dist(&tk64[s], 1.0, 0.95, 64, eff_sc);
                            let p = &dists[s];
                            let mut ov = 0.0f64;
                            for &(id, qx) in &q {
                                if let Some(&(_, px)) = p.iter().find(|&&(pid, _)| pid == id) {
                                    ov += qx.min(px) as f64;
                                }
                            }
                            sum_acc[s] += ov;
                        }
                        cnt += 1;
                    }
                }
                let _ = eng.verify_tokens_dense(pos, &seg[pos..pos + ch], true);
                eng.commit_verify_dense(pos, ch);
                let tb = eng.verify_taps_buf();
                ds.ingest_context_kv(eng, &tb, 8, 0, ch, pos, false);
                pos += ch;
            }
        }
        let a = [sum_acc[0] / cnt.max(1) as f64, sum_acc[1] / cnt.max(1) as f64, sum_acc[2] / cnt.max(1) as f64];
        let el = 1.0 + a[0] + a[0] * a[1] + a[0] * a[1] * a[2];
        println!("    dt={dt:.2} beta={beta:.2} t3={t3_boost:+.2} | E[L]={el:.3} | acc=[{:.1}%, {:.1}%, {:.1}%]", a[0]*100.0, a[1]*100.0, a[2]*100.0);
    }

    reset_exact(eng);
    ds.restore_loopcd_calib();
    println!("\n  [DONE] diag-plato-dspark completed in {:.1}s!", t0.elapsed().as_secs_f64());
    Ok(())
}

// =============================================================================
// DEEP MECHINTERP FOR SCORE & THINKING COMPRESSION (`--subtest think-compress`)
// =============================================================================

/// NeuronLens + CircuitLens Deep Mechanistic Interpretability for:
/// 1. Native "Thinking Effort" Circuit (`effort=0.02` vs `0.15` vs `0.50`) — universal direction, channels & experts
/// 2. Overthinking / Hesitation ("Wait, let me double-check...") vs Productive-Reasoning Circuit
/// 3. Score-Degradation X-Ray (`3P Exact` vs `WS3P-Mass` vs `WS2P-P0` on Code-Logic vs ThinkExit vs Mid-Thought)
/// 4. Live Causal Intervention Sweep (`0.00 ms` `exp_bias` dampening of localized overthinking experts vs prompt effort!)
pub fn run_diag_think_compress(eng: &Engine, tk: &Tokenizer) -> Result<(), String> {
    let t0 = Instant::now();
    println!("\n=========================================================================================================");
    println!("  DEEP MECHINTERP: THINKING COMPRESSION, EFFORT CIRCUIT & SCORE LOCALIZATION (`think-compress`)");
    println!("=========================================================================================================");

    let reset_exact = |eng: &Engine| {
        eng.restore_pb();
        eng.set_ws_bridge(None);
        eng.set_moe_down_q4(false);
        eng.verify_moe.set(VerifyMoeOpt::exact());
        eng.per_stage_moe.set(None);
        eng.amateur_coda_moe.set(None);
        eng.n_pass_override.set(N_PASS);
        eng.skip_pass0.set(false);
        eng.skip_visit_mask.set(0);
        eng.skip_moe_mask.set(0);
        eng.set_loopcd(LoopCdCfg::off());
        eng.set_moe_down_q4_mask((1u32 << N_PHYS) - 1);
    };

    let end_msg_id = tk.encode("<|end_message|>", true).last().copied().unwrap_or(0);
    let think_id = tk.encode("<|content_thinking|>", true).last().copied().unwrap_or(0);
    let text_id = tk.encode("<|content_text|>", true).last().copied().unwrap_or(0);

    // Helper: run a sequence through verify (chunk=1 or 4) capturing per-layer residuals, fout, exp_mass & top64 over a target span [start..end)
    let harvest_span = |eng: &Engine, toks: &[u32], span_start: usize, span_end: usize| -> (Vec<Vec<f32>>, Vec<f32>, Vec<f32>, Vec<TopKLogits>) {
        eng.enable_ws_harvest(true);
        eng.clear_ws_harvest_stats();
        let mut layer_sum: Vec<Vec<f32>> = (0..N_PHYS).map(|_| vec![0.0f32; E]).collect();
        let mut fout_sum = vec![0.0f32; E];
        let mut top64s = Vec::with_capacity(toks.len());
        let mut span_cnt = 0usize;
        let mut pos = 0usize;
        while pos < toks.len() {
            // Stop at span_start so exp_mass accumulates ONLY inside [span_start..span_end)
            let next_stop = if pos < span_start {
                span_start
            } else if pos < span_end {
                span_end
            } else {
                toks.len()
            };
            if pos == span_start {
                eng.clear_ws_harvest_stats();
            }
            let ch = (next_stop - pos).min(4);
            let (tk64, _) = eng.verify_tokens_dense(pos, &toks[pos..pos + ch], false);
            eng.commit_verify_dense(pos, ch);
            top64s.extend(tk64);
            if pos >= span_start && pos < span_end {
                let href = eng.ws_harvest.borrow();
                let h = href.as_ref().unwrap();
                let lh = read_buf_f32(&h.layer_h, N_PHYS * 8 * E);
                let fo = read_buf_f32(&h.fout, ch * E);
                for j in 0..ch {
                    for ip in 0..N_PHYS {
                        let base = ip * 8 * E + j * E;
                        for c in 0..E {
                            layer_sum[ip][c] += lh[base + c];
                        }
                    }
                    for c in 0..E {
                        fout_sum[c] += fo[j * E + c];
                    }
                    span_cnt += 1;
                }
            }
            pos += ch;
            if pos == span_end {
                // Capture exp_mass right at span_end before post-span tokens pollute it!
                break;
            }
        }
        let exp_mass = {
            let href = eng.ws_harvest.borrow();
            let h = href.as_ref().unwrap();
            let mut em = read_buf_f32(&h.exp_mass, N_PHYS * NEXP);
            let inv = 1.0 / span_cnt.max(1) as f32;
            for v in &mut em { *v *= inv; }
            em
        };
        // Continue remaining tokens if caller wants full top64s
        while pos < toks.len() {
            let ch = (toks.len() - pos).min(4);
            let (tk64, _) = eng.verify_tokens_dense(pos, &toks[pos..pos + ch], false);
            eng.commit_verify_dense(pos, ch);
            top64s.extend(tk64);
            pos += ch;
        }
        eng.disable_ws_harvest();
        let inv = 1.0 / span_cnt.max(1) as f32;
        for ip in 0..N_PHYS {
            for c in 0..E { layer_sum[ip][c] *= inv; }
        }
        for c in 0..E { fout_sum[c] *= inv; }
        (layer_sum, fout_sum, exp_mass, top64s)
    };

    let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        if na > 1e-12 && nb > 1e-12 { (dot / (na.sqrt() * nb.sqrt())) as f32 } else { 0.0 }
    };
    let vec_norm = |a: &[f32]| -> f32 {
        a.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32
    };
    let tok_prob_margin = |tk64: &TopKLogits, tgt: u32, sc: f32| -> (f32, f32) {
        let p = filtered_target_dist(tk64, 1.0, 0.95, 64, sc);
        let pr = p.iter().find(|&&(id, _)| id == tgt).map_or(0.0f32, |&(_, v)| v);
        let cap = |v: f32| if sc > 0.0 { sc * (v / sc).tanh() } else { v };
        let mut tl = -100.0f32;
        let mut bo = -100.0f32;
        for j in 0..tk64.k {
            let lv = cap(tk64.vals[j]);
            if tk64.ids[j] == tgt { tl = lv; } else if lv > bo { bo = lv; }
        }
        (pr, tl - bo)
    };

    // =========================================================================
    // REPORT 5A: NATIVE "THINKING EFFORT" CIRCUIT (effort=0.02 vs 0.15 vs 0.50)
    // =========================================================================
    println!("\n--- [REPORT 5A] NATIVE THINKING-EFFORT CIRCUIT (effort=0.02 vs 0.15 vs 0.50, IDENTICAL THINKING TOKENS!) ---");
    let problems: [(&str, &str, &str); 4] = [
        (
            "BFS",
            "Given directed edges: A->B, A->C, B->D, C->D, C->E, D->F, E->F, F->G, B->H, H->I. Find all nodes at maximum finite shortest-path distance from A.",
            "Run BFS from A:\nDist 0: {A}\nDist 1: {B, C}\nDist 2: {D, E, H}\nDist 3: {F, I}\nDist 4: {G}\nNo outgoing edges from G. Max distance is 4, node G.",
        ),
        (
            "DP_Edit",
            "Write Python function `edit_distance(a: str, b: str) -> int` computing Levenshtein distance.",
            "Standard 1D rolling DP over lengths m, n. Initialize prev = list(range(n+1)). For i in 1..=m, curr = [i] + [0]*n; for j in 1..=n, if a[i-1]==b[j-1]: curr[j]=prev[j-1] else 1+min(prev[j], curr[j-1], prev[j-1]). Return prev[n].",
        ),
        (
            "Hist_Stack",
            "Write Python function `largest_rectangle(heights: list[int]) -> int` returning largest rectangle area in histogram.",
            "Use monotonic increasing stack of indices with sentinel 0 appended. While stack and heights[stack[-1]] > h: h_pop = heights[stack.pop()], left = stack[-1] if stack else -1, width = i - left - 1, best = max(best, h_pop * width). Return best.",
        ),
        (
            "Math_IE",
            "How many integers from 1 to 120 are divisible by 2 or 3 but not 5?",
            "Multiples of 2: 60. Multiples of 3: 40. Multiples of 6: 20. Divisible by 2 or 3: 60+40-20 = 80. Among those, divisible by 5: mult of 10 (12) + mult of 15 (8) - mult of 30 (4) = 16. Answer: 80 - 16 = 64.",
        ),
    ];

    reset_exact(eng);
    let mut d_layer_per_prob: Vec<Vec<Vec<f32>>> = Vec::new(); // [prob][ip][E] = h(0.02) - h(0.50)
    let mut d_fout_per_prob: Vec<Vec<f32>> = Vec::new();
    let mut em_low_sum = vec![0.0f32; N_PHYS * NEXP];
    let mut em_mid_sum = vec![0.0f32; N_PHYS * NEXP];
    let mut em_hi_sum = vec![0.0f32; N_PHYS * NEXP];
    let mut h_mid_norm_sum = vec![0.0f64; N_PHYS];
    let mut fout_low_mean = vec![0.0f32; E];
    let mut fout_hi_mean = vec![0.0f32; E];

    for &(pname, user_q, think_body) in &problems {
        let mk_seq = |eff: &str| -> (Vec<u32>, usize, usize) {
            let pre = format!(
                "<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>\
                 <|message_user|><|content_text|>{user_q}<|end_message|>\
                 <|message_model|><|content_thinking|>"
            );
            let p_toks = tk.encode(&pre, true);
            let th_toks = tk.encode(think_body, false);
            let mut full = p_toks.clone();
            let s0 = full.len();
            full.extend_from_slice(&th_toks);
            let s1 = full.len();
            full.extend(tk.encode("<|end_message|><|message_model|><|content_text|>", true));
            (full, s0, s1)
        };
        let (t_lo, s0_lo, s1_lo) = mk_seq("0.02");
        let (t_md, s0_md, s1_md) = mk_seq("0.15");
        let (t_hi, s0_hi, s1_hi) = mk_seq("0.50");

        let (lh_lo, fo_lo, em_lo, tk_lo) = harvest_span(eng, &t_lo, s0_lo, s1_lo);
        let (lh_md, _fo_md, em_md, tk_md) = harvest_span(eng, &t_md, s0_md, s1_md);
        let (lh_hi, fo_hi, em_hi, tk_hi) = harvest_span(eng, &t_hi, s0_hi, s1_hi);

        let (p_lo, m_lo) = tok_prob_margin(&tk_lo[s1_lo - 1], end_msg_id, eng.softcap);
        let (p_md, m_md) = tok_prob_margin(&tk_md[s1_md - 1], end_msg_id, eng.softcap);
        let (p_hi, m_hi) = tok_prob_margin(&tk_hi[s1_hi - 1], end_msg_id, eng.softcap);
        println!(
            "  [{pname:>10}] ThinkExit `<|end_message|>` prob/margin: eff=0.02: p={p_lo:.3}({m_lo:+.2}) | eff=0.15: p={p_md:.3}({m_md:+.2}) | eff=0.50: p={p_hi:.3}({m_hi:+.2})"
        );

        let mut dlp = Vec::with_capacity(N_PHYS);
        for ip in 0..N_PHYS {
            let diff: Vec<f32> = lh_lo[ip].iter().zip(lh_hi[ip].iter()).map(|(&a, &b)| a - b).collect();
            dlp.push(diff);
            h_mid_norm_sum[ip] += vec_norm(&lh_md[ip]) as f64;
        }
        d_layer_per_prob.push(dlp);
        d_fout_per_prob.push(fo_lo.iter().zip(fo_hi.iter()).map(|(&a, &b)| a - b).collect());
        for i in 0..N_PHYS * NEXP {
            em_low_sum[i] += em_lo[i] * 0.25;
            em_mid_sum[i] += em_md[i] * 0.25;
            em_hi_sum[i] += em_hi[i] * 0.25;
        }
        for c in 0..E {
            fout_low_mean[c] += fo_lo[c] * 0.25;
            fout_hi_mean[c] += fo_hi[c] * 0.25;
        }
    }

    // Cross-problem universal Effort Circuit consistency per layer!
    println!("\n  [NeuronLens Effort Circuit] Per-Layer Universal Direction `v_eff = h(0.02) - h(0.50)` (cross-problem cosine!):");
    println!("    Layer | RelNorm | Cos(BFS,DP) | Cos(BFS,Hist) | Cos(BFS,Math) | MeanCrossCos");
    let mut v_eff_layers: Vec<Vec<f32>> = Vec::with_capacity(N_PHYS);
    for ip in 0..N_PHYS {
        let mut mean_d = vec![0.0f32; E];
        for p in 0..4 {
            for c in 0..E { mean_d[c] += d_layer_per_prob[p][ip][c] * 0.25; }
        }
        let rel = vec_norm(&mean_d) / (h_mid_norm_sum[ip] as f32 * 0.25).max(1e-6);
        let c01 = cos_sim(&d_layer_per_prob[0][ip], &d_layer_per_prob[1][ip]);
        let c02 = cos_sim(&d_layer_per_prob[0][ip], &d_layer_per_prob[2][ip]);
        let c03 = cos_sim(&d_layer_per_prob[0][ip], &d_layer_per_prob[3][ip]);
        let mut sum_c = 0.0f32;
        let mut pairs = 0;
        for a in 0..4 {
            for b in (a + 1)..4 {
                sum_c += cos_sim(&d_layer_per_prob[a][ip], &d_layer_per_prob[b][ip]);
                pairs += 1;
            }
        }
        let mean_c = sum_c / pairs as f32;
        if ip < 6 || ip % 2 == 1 || ip >= 18 || mean_c > 0.70 {
            println!("    L{ip:02}   |  {rel:.4} |    {c01:>+6.3}   |     {c02:>+6.3}    |     {c03:>+6.3}    |    {mean_c:>+6.3}");
        }
        v_eff_layers.push(mean_d);
    }
    let mut v_eff_fout = vec![0.0f32; E];
    for p in 0..4 {
        for c in 0..E { v_eff_fout[c] += d_fout_per_prob[p][c] * 0.25; }
    }
    let mut fout_cross = 0.0f32;
    for a in 0..4 {
        for b in (a + 1)..4 {
            fout_cross += cos_sim(&d_fout_per_prob[a], &d_fout_per_prob[b]) / 6.0;
        }
    }
    println!("    fout  |  norm={:.3} | MeanCrossCos={fout_cross:>+6.3}", vec_norm(&v_eff_fout));

    // Top-10 NeuronLens Effort channels in fout
    let mut ef_ch: Vec<(usize, f32, f32, f32)> = (0..E)
        .map(|c| (c, (fout_low_mean[c] - fout_hi_mean[c]).abs(), fout_low_mean[c], fout_hi_mean[c]))
        .collect();
    ef_ch.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("\n  [NeuronLens] Top-10 Effort Channels in `fout` (eff=0.02 vs eff=0.50):");
    for &(c, ad, lo, hi) in ef_ch.iter().take(10) {
        println!("    ch={c:>4}: |d|={ad:.3} | eff0.02={lo:>+7.3} vs eff0.50={hi:>+7.3} (delta={:>+7.3})", lo - hi);
    }

    // Top-15 CircuitLens High-Effort vs Low-Effort MoE Experts!
    let mut eff_exps: Vec<(usize, usize, f32, f32, f32)> = Vec::with_capacity(N_PHYS * NEXP);
    for ip in 0..N_PHYS {
        for e in 0..NEXP {
            let lo = em_low_sum[ip * NEXP + e];
            let hi = em_hi_sum[ip * NEXP + e];
            eff_exps.push((ip, e, hi - lo, lo, hi));
        }
    }
    eff_exps.sort_by(|a, b| b.2.total_cmp(&a.2));
    println!("\n  [CircuitLens] Top-12 HIGH-EFFORT (Verbose/Deliberation) MoE Experts (mass[0.50] - mass[0.02]):");
    for &(ip, e, d, lo, hi) in eff_exps.iter().take(12) {
        println!("    L{ip:02}.E{e:03}: delta={d:>+7.4} (eff0.02={lo:.4} -> eff0.50={hi:.4})");
    }
    println!("  [CircuitLens] Top-12 LOW-EFFORT (Concise/Concluding) MoE Experts (mass[0.02] - mass[0.50]):");
    for &(ip, e, d, lo, hi) in eff_exps.iter().rev().take(12) {
        println!("    L{ip:02}.E{e:03}: delta={:>+7.4} (eff0.02={lo:.4} <- eff0.50={hi:.4})", -d);
    }

    // =========================================================================
    // REPORT 5B: OVERTHINKING/HESITATION vs PRODUCTIVE REASONING CIRCUIT!
    // =========================================================================
    println!("\n--- [REPORT 5B] OVERTHINKING/HESITATION vs PRODUCTIVE REASONING CIRCUIT ---");
    let prod_txt = "<|message_system|><|content_text|>Thinking effort level: 0.15<|end_message|>\
<|message_user|><|content_text|>Given directed edges: A->B, A->C, B->D, C->D, C->E, D->F, E->F, F->G, B->H, H->I. Find all nodes at maximum finite shortest-path distance from A.<|end_message|>\
<|message_model|><|content_thinking|>BFS layers from A: Dist 0 = {A}. Dist 1 = {B, C}. Dist 2 = {D, E, H}. Dist 3 = {F, I}. Dist 4 = {G}. G has no outgoing edges. Maximum distance is 4, node G. Done.<|end_message|><|message_model|><|content_text|>G<|end_message|><|content_model_end_sampling|>";
    let hes_txt = "<|message_system|><|content_text|>Thinking effort level: 0.15<|end_message|>\
<|message_user|><|content_text|>Given directed edges: A->B, A->C, B->D, C->D, C->E, D->F, E->F, F->G, B->H, H->I. Find all nodes at maximum finite shortest-path distance from A.<|end_message|>\
<|message_model|><|content_thinking|>BFS layers from A: Dist 0 = {A}. Dist 1 = {B, C}. Dist 2 = {D, E, H}. Dist 3 = {F, I}. Dist 4 = {G}. Wait, let me double-check every edge carefully just in case I missed a shortcut or another node. Hold on, actually let's re-trace from A again: A goes to B and C. Wait, does B go to anything else? B->D, B->H. Let me check C again: C->D, C->E. Hmm, wait, let me verify D, E, F, G, H, I one more time to be completely sure I did not miscount any shortest path distance.<|end_message|><|message_model|><|content_text|>G<|end_message|><|content_model_end_sampling|>";

    let pt = tk.encode(prod_txt, true);
    let ht = tk.encode(hes_txt, true);
    let p_s0 = pt.iter().position(|&t| t == think_id).unwrap_or(0) + 1;
    let p_s1 = pt[p_s0..].iter().position(|&t| t == end_msg_id).map_or(pt.len(), |x| p_s0 + x);
    // For hesitation, span starts right where "Wait," begins (after shared BFS derivation!)
    let h_pref_len = pt[..p_s1].len().saturating_sub(4);
    let h_s0 = h_pref_len.min(ht.len().saturating_sub(8));
    let h_s1 = ht[h_s0..].iter().position(|&t| t == end_msg_id).map_or(ht.len(), |x| h_s0 + x);

    let (lh_prod, fo_prod, em_prod, _) = harvest_span(eng, &pt, p_s0, p_s1);
    let (lh_hes, fo_hes, em_hes, _) = harvest_span(eng, &ht, h_s0, h_s1);

    // Alignment between Overthinking (`h_hes - h_prod`) and High-Effort (`-v_eff = h(0.50) - h(0.02)`)!
    let mut hes_fout: Vec<f32> = fo_hes.iter().zip(fo_prod.iter()).map(|(&a, &b)| a - b).collect();
    let neg_v_eff_fout: Vec<f32> = v_eff_fout.iter().map(|&v| -v).collect();
    println!("  [Alignment] cos(v_hesitate, v_high_effort) across stages:");
    for &ip in &[5usize, 11, 17, 18, 20, 22, 23] {
        let vh: Vec<f32> = lh_hes[ip].iter().zip(lh_prod[ip].iter()).map(|(&a, &b)| a - b).collect();
        let nve: Vec<f32> = v_eff_layers[ip].iter().map(|&v| -v).collect();
        println!("    L{ip:02}: cos(v_hesitate, v_high_effort) = {:>+6.3} | ||v_hes||={:.2}", cos_sim(&vh, &nve), vec_norm(&vh));
    }
    println!("    fout: cos(v_hesitate, v_high_effort) = {:>+6.3} | ||v_hes||={:.2}", cos_sim(&hes_fout, &neg_v_eff_fout), vec_norm(&hes_fout));
    let _ = &mut hes_fout;

    // Top-15 Overthinking/Hesitation MoE Experts & Joint (High-Effort + Hesitation) Score!
    let mut hes_exps: Vec<(usize, usize, f32, f32, f32)> = Vec::with_capacity(N_PHYS * NEXP);
    for ip in 0..N_PHYS {
        for e in 0..NEXP {
            let idx = ip * NEXP + e;
            let dh = em_hes[idx] - em_prod[idx];
            let de = em_hi_sum[idx] - em_low_sum[idx];
            // Joint overthinking score: positive when BOTH hesitation AND high-effort increase this expert!
            hes_exps.push((ip, e, dh, de, dh + 1.5 * de));
        }
    }
    hes_exps.sort_by(|a, b| b.4.total_cmp(&a.4));
    println!("\n  [CircuitLens] Top-15 JOINT OVERTHINKING + HIGH-EFFORT Experts (`d_hes + 1.5*d_eff`):");
    for &(ip, e, dh, de, j) in hes_exps.iter().take(15) {
        println!("    L{ip:02}.E{e:03}: joint={j:>+7.4} | d_hes={dh:>+7.4} | d_eff(0.50-0.02)={de:>+7.4}");
    }
    println!("  [CircuitLens] Top-15 JOINT CONCISE + PRODUCTIVE Experts:");
    for &(ip, e, dh, de, j) in hes_exps.iter().rev().take(15) {
        println!("    L{ip:02}.E{e:03}: joint={j:>+7.4} | d_hes={dh:>+7.4} | d_eff(0.50-0.02)={de:>+7.4}");
    }

    // =========================================================================
    // REPORT 5C: SCORE-DEGRADATION X-RAY (`3P Exact` vs `WS3P-Mass` vs `WS2P-P0`)
    //            ON CODE-LOGIC vs THINK-EXIT vs MID-THOUGHT!
    // =========================================================================
    println!("\n--- [REPORT 5C] SCORE-DEGRADATION X-RAY: CODE-LOGIC vs THINK-EXIT vs MID-THOUGHT ---");
    let code_eval_txt = "<|message_system|><|content_text|>Thinking effort level: 0.15<|end_message|>\
<|message_user|><|content_text|>Write Python functions `edit_distance(a: str, b: str) -> int` and `largest_rectangle(heights: list[int]) -> int`.<|end_message|>\
<|message_model|><|content_thinking|>For edit_distance, use rolling 1D DP: prev = list(range(n+1)), curr = [i] + [0]*n, inner loop j in range(1, n+1): if a[i-1] == b[j-1]: curr[j] = prev[j-1] else: curr[j] = 1 + min(prev[j], curr[j-1], prev[j-1]).\nFor largest_rectangle, monotonic stack with sentinel 0: while stack and heights[stack[-1]] > h: ht = heights[stack.pop()]; left = stack[-1] if stack else -1; best = max(best, ht * (i - left - 1)). Clean O(n).<|end_message|><|message_model|><|content_text|>```python\ndef edit_distance(a: str, b: str) -> int:\n    m, n = len(a), len(b)\n    prev = list(range(n + 1))\n    for i in range(1, m + 1):\n        curr = [i] + [0] * n\n        for j in range(1, n + 1):\n            if a[i - 1] == b[j - 1]:\n                curr[j] = prev[j - 1]\n            else:\n                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])\n        prev = curr\n    return prev[n]\n\ndef largest_rectangle(heights: list[int]) -> int:\n    stack = []\n    best = 0\n    for i, h in enumerate(heights + [0]):\n        while stack and heights[stack[-1]] > h:\n            ht = heights[stack.pop()]\n            left = stack[-1] if stack else -1\n            best = max(best, ht * (i - left - 1))\n        stack.append(i)\n    return best\n```<|end_message|><|content_model_end_sampling|>";
    let ce_toks = tk.encode(code_eval_txt, true);
    let ce_th0 = ce_toks.iter().position(|&t| t == think_id).unwrap_or(0) + 1;
    let ce_texit = ce_toks[ce_th0..].iter().position(|&t| t == end_msg_id).map_or(ce_toks.len() - 1, |x| ce_th0 + x);
    let ce_txt0 = ce_toks[ce_texit..].iter().position(|&t| t == text_id).map_or(ce_texit + 1, |x| ce_texit + x + 1);
    let ce_eos = ce_toks.len().saturating_sub(2);

    // Run 3P Exact reference
    reset_exact(eng);
    let ref_tk = eval_segs_chunk(eng, &[ce_toks.clone()], 4).pop().unwrap();
    let ref_dists: Vec<Vec<(u32, f32)>> = ref_tk.iter().map(|t| filtered_target_dist(t, 1.0, 0.95, 64, eng.softcap)).collect();
    let ref_t1: Vec<u32> = ref_tk.iter().map(|t| t.ids[0]).collect();

    let eval_code_xray = |label: &str, eng: &Engine| {
        let stu = eval_segs_chunk(eng, &[ce_toks.clone()], 4).pop().unwrap();
        let (th_kl, th_t1) = kl_and_t1(&ref_dists[ce_th0..ce_texit], &ref_t1[ce_th0..ce_texit], &stu[ce_th0..ce_texit], eng.softcap);
        let (co_kl, co_t1) = kl_and_t1(&ref_dists[ce_txt0..ce_eos], &ref_t1[ce_txt0..ce_eos], &stu[ce_txt0..ce_eos], eng.softcap);
        let (te_p, te_m) = tok_prob_margin(&stu[ce_texit - 1], end_msg_id, eng.softcap);
        let (eo_p, eo_m) = tok_prob_margin(&stu[ce_eos], tk.eos, eng.softcap);
        println!(
            "  {:>30} | ThinkKL={th_kl:.4} ({th_t1:5.1}%) | CodeKL={co_kl:.4} ({co_t1:5.1}%) | ThinkExit p={te_p:.3}({te_m:+.2}) | EOS p={eo_p:.3}({eo_m:+.2})",
            label
        );
    };

    eval_code_xray("1. 3P Exact (24/24 ref)", eng);

    let m85 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 85, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let tk2 = VerifyMoeOpt { topk: 2, budget: 0, pin_k: 0, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let m70 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 70, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let m75 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let m80 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 80, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let ex = VerifyMoeOpt::exact();

    eng.init_moe_down_q4_full(true, true, None, None, None);
    eng.verify_moe.set(m85);
    eng.per_stage_moe.set(Some([m85, tk2, m70, m75, m85]));
    eval_code_xray("2. WS3P-Mass (24/24!)", eng);

    eng.verify_moe.set(ex);
    eng.per_stage_moe.set(Some([ex, VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 60, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 }, m75, m80, ex]));
    eval_code_xray("3. WS3P-Clean [ex,m60,75,80]", eng);

    let p0_path = Path::new("/Users/eris/Documents/Programming/Projects/inkling-engine/models/ws_2pass_p0_loopcd.ipatch");
    if let Ok(patch_p0) = WsPatch::load(p0_path) {
        reset_exact(eng);
        eng.apply_ws_patch(&patch_p0, false, true);
        eng.skip_pass0.set(true);
        eng.init_moe_down_q4_full(true, true, None, None, patch_p0.alphaedit_dn.as_ref());
        eng.verify_moe.set(ex);
        eval_code_xray("4. WS2P-P0 Top-8 Exact", eng);
        eng.verify_moe.set(m75);
        eval_code_xray("5. WS2P-P0 Flat m75", eng);
    }

    // =========================================================================
    // REPORT 5D: LIVE CAUSAL SWEEP — ZERO-COST `exp_bias` THINKING COMPRESSION
    //            vs PROMPT EFFORT CONTROL ON HELD-OUT REASONING + ZIZ PROSE!
    // =========================================================================
    println!("\n--- [REPORT 5D] LIVE CAUSAL SWEEP: OVERTHINKING `exp_bias` COMPRESSION vs PROMPT EFFORT ---");
    let eval_prompts: [(&str, &str, &str); 3] = [
        (
            "BFS_Holdout",
            "Given directed edges: S->A, S->B, A->C, B->C, B->D, C->E, D->E, E->F, A->G. What node is at maximum shortest-path distance from S? Reply with ONLY the node letter.",
            "F",
        ),
        (
            "Math_Holdout",
            "A train travels 90 km at 60 km/h and then 120 km at 80 km/h. What is its average speed for the whole trip in km/h? Reply with ONLY the integer.",
            "70",
        ),
        (
            "Code_Holdout",
            "Write a Python one-liner expression using `sum` to compute the sum of squares of all odd integers from 1 to 19 inclusive, and state its exact integer value.",
            "1330",
        ),
    ];

    let run_greedy_suite = |eng: &Engine, eff_str: &str| -> (usize, usize, usize, usize) {
        let mut total_think = 0usize;
        let mut total_ans = 0usize;
        let mut passed = 0usize;
        for &(_nm, q, gold) in &eval_prompts {
            let p_str = format!(
                "<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>\
                 <|message_user|><|content_text|>{q}<|end_message|>\
                 <|message_model|><|content_thinking|>"
            );
            let p_toks = tk.encode(&p_str, true);
            let mut pos = 0usize;
            let mut cur_tok = 0u32;
            while pos < p_toks.len() {
                let ch = (p_toks.len() - pos).min(8);
                let (tk64, _) = eng.verify_tokens_dense(pos, &p_toks[pos..pos + ch], false);
                eng.commit_verify_dense(pos, ch);
                if pos + ch == p_toks.len() { cur_tok = tk64[ch - 1].ids[0]; }
                pos += ch;
            }
            let mut in_think = true;
            let mut n_th = 0usize;
            let mut n_an = 0usize;
            let mut ans_toks = Vec::new();
            for _ in 0..768 {
                if cur_tok == tk.eos { break; }
                if cur_tok == end_msg_id && in_think {
                    in_think = false;
                } else if cur_tok == text_id {
                    in_think = false;
                } else if in_think {
                    n_th += 1;
                } else if !tk.is_special(cur_tok) {
                    n_an += 1;
                    ans_toks.push(cur_tok);
                }
                let (tk64, _) = eng.verify_tokens_dense(pos, &[cur_tok], false);
                eng.commit_verify_dense(pos, 1);
                pos += 1;
                cur_tok = tk64[0].ids[0];
            }
            let ans_bytes: Vec<u8> = ans_toks.iter().flat_map(|&id| tk.decode_bytes(id)).collect();
            let ans_str = String::from_utf8_lossy(&ans_bytes);
            if ans_str.contains(gold) { passed += 1; }
            total_think += n_th;
            total_ans += n_an;
        }
        (passed, eval_prompts.len(), total_think, total_ans)
    };

    // Baseline controls on 3P Exact & WS3P-Mass
    reset_exact(eng);
    for &eff in &["0.15", "0.08", "0.05", "0.02"] {
        let (ok, tot, nt, na) = run_greedy_suite(eng, eff);
        println!("  3P Exact [prompt eff={eff}]       | pass={ok}/{tot} | think_toks={nt:>4} | ans_toks={na:>3}");
    }

    // Causal CircuitLens `exp_bias` intervention on Top-K localized Overthinking/Effort experts!
    // Apply ONLY to layers L6..L23 (recurrent + Coda, never Prelude L0..5!)
    let mut top_over: Vec<(usize, usize, f32)> = hes_exps.iter().filter(|x| x.0 >= 6 && x.4 > 0.0).take(64).map(|x| (x.0, x.1, x.4)).collect();
    let mut top_conc: Vec<(usize, usize, f32)> = hes_exps.iter().rev().filter(|x| x.0 >= 6 && x.4 < 0.0).take(64).map(|x| (x.0, x.1, -x.4)).collect();
    let max_j = top_over.first().map_or(1.0, |x| x.2).max(1e-4);
    let max_c = top_conc.first().map_or(1.0, |x| x.2).max(1e-4);

    for &(k_exp, scale) in &[(32usize, 0.15f32), (32, 0.30), (32, 0.50), (64, 0.25), (64, 0.45)] {
        reset_exact(eng);
        let mut per_layer_eb: Vec<Vec<f32>> = (0..N_PHYS).map(|ip| eng.read_pb_f32(eng.layers[ip].exp_bias, NEXP)).collect();
        for &(ip, e, sc) in top_over.iter().take(k_exp) {
            per_layer_eb[ip][e] -= scale * (sc / max_j);
        }
        for &(ip, e, sc) in top_conc.iter().take(k_exp) {
            per_layer_eb[ip][e] += 0.5 * scale * (sc / max_c);
        }
        for ip in 6..N_PHYS {
            eng.patch_pb_f32(eng.layers[ip].exp_bias, &per_layer_eb[ip]);
        }
        let (ok, tot, nt, na) = run_greedy_suite(eng, "0.15");
        println!("  3P + ExpBias(k={k_exp:>2}, s={scale:.2}) @0.15 | pass={ok}/{tot} | think_toks={nt:>4} | ans_toks={na:>3}");
    }
    let _ = (&mut top_over, &mut top_conc);

    // =========================================================================
    // REPORT 5E: CAUSAL THINKING-ONLY `v_eff` EFFORT-CIRCUIT STEERING (`~0.008 ms`)
    //            (0.000000 change outside `<|content_thinking|>`, zero prose loss!)
    // =========================================================================
    println!("\n--- [REPORT 5E] CAUSAL THINKING-ONLY `v_eff` EFFORT-VECTOR STEERING (3P Exact, WS3P-Mass, WS2P-P0) ---");
    // Save universal `v_eff_fout` (`h(0.02) - h(0.50)`, 2304 F32s = 9 KiB) for runtime `--think-compress`!
    let dir_path = Path::new("/Users/eris/Documents/Programming/Projects/inkling-engine/models/think_effort_dir.f32");
    {
        let bytes = unsafe { std::slice::from_raw_parts(v_eff_fout.as_ptr() as *const u8, v_eff_fout.len() * 4) };
        std::fs::write(dir_path, bytes).map_err(|e| format!("write {}: {e}", dir_path.display()))?;
        println!("  Saved universal `v_eff_fout` ({} F32, norm={:.3}, cross-cos=+{fout_cross:.3}) -> {}", v_eff_fout.len(), vec_norm(&v_eff_fout), dir_path.display());
    }

    let run_steered_suite = |eng: &Engine, eff_str: &str, base_sc: f32, max_sc: f32, grace: usize, ramp: usize| -> (usize, usize, usize, usize) {
        let mut total_think = 0usize;
        let mut total_ans = 0usize;
        let mut passed = 0usize;
        for &(_nm, q, gold) in &eval_prompts {
            let p_str = format!(
                "<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>\
                 <|message_user|><|content_text|>{q}<|end_message|>\
                 <|message_model|><|content_thinking|>"
            );
            let p_toks = tk.encode(&p_str, true);
            eng.think_steer_scales.set([0.0; 8]);
            let mut pos = 0usize;
            let mut cur_tok = 0u32;
            while pos < p_toks.len() {
                let ch = (p_toks.len() - pos).min(8);
                let (tk64, _) = eng.verify_tokens_dense(pos, &p_toks[pos..pos + ch], false);
                eng.commit_verify_dense(pos, ch);
                if pos + ch == p_toks.len() { cur_tok = tk64[ch - 1].ids[0]; }
                pos += ch;
            }
            let mut in_think = true;
            let mut n_th = 0usize;
            let mut n_an = 0usize;
            let mut ans_toks = Vec::new();
            for _ in 0..768 {
                if cur_tok == tk.eos { break; }
                if cur_tok == end_msg_id && in_think {
                    in_think = false;
                } else if cur_tok == text_id {
                    in_think = false;
                } else if in_think {
                    n_th += 1;
                } else if !tk.is_special(cur_tok) {
                    n_an += 1;
                    ans_toks.push(cur_tok);
                }
                let sc = if in_think {
                    if n_th < grace {
                        base_sc
                    } else if ramp == 0 {
                        max_sc
                    } else {
                        let frac = ((n_th - grace) as f32 / ramp as f32).min(1.0);
                        base_sc + frac * (max_sc - base_sc)
                    }
                } else {
                    0.0
                };
                eng.think_steer_scales.set([sc, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
                let (tk64, _) = eng.verify_tokens_dense(pos, &[cur_tok], false);
                eng.commit_verify_dense(pos, 1);
                pos += 1;
                cur_tok = tk64[0].ids[0];
            }
            eng.think_steer_scales.set([0.0; 8]);
            let ans_bytes: Vec<u8> = ans_toks.iter().flat_map(|&id| tk.decode_bytes(id)).collect();
            let ans_str = String::from_utf8_lossy(&ans_bytes);
            if ans_str.contains(gold) { passed += 1; }
            total_think += n_th;
            total_ans += n_an;
        }
        (passed, eval_prompts.len(), total_think, total_ans)
    };

    // 1. 3P Exact + Thinking-Only `v_eff` Steering
    reset_exact(eng);
    eng.set_think_steer_dir(Some(&v_eff_fout));
    for &(lbl, bsc, msc, gr, rm) in &[
        ("3P Exact [unsteered 0.15]", 0.0f32, 0.0f32, 0usize, 0usize),
        ("3P + Steer(flat 0.5)",      0.5, 0.5, 0, 0),
        ("3P + Steer(flat 1.0)",      1.0, 1.0, 0, 0),
        ("3P + Steer(flat 1.5)",      1.5, 1.5, 0, 0),
        ("3P + Steer(flat 2.0)",      2.0, 2.0, 0, 0),
        ("3P + Steer(flat 3.0)",      3.0, 3.0, 0, 0),
        ("3P + Ramp(0.3->2.0 g48 r96)", 0.3, 2.0, 48, 96),
        ("3P + Ramp(0.5->3.0 g48 r96)", 0.5, 3.0, 48, 96),
    ] {
        let (ok, tot, nt, na) = run_steered_suite(eng, "0.15", bsc, msc, gr, rm);
        println!("  {lbl:>30} | pass={ok}/{tot} | think_toks={nt:>4} | ans_toks={na:>3}");
    }

    // 2. WS3P-Mass + Thinking-Only `v_eff` Steering
    reset_exact(eng);
    eng.set_think_steer_dir(Some(&v_eff_fout));
    eng.init_moe_down_q4_full(true, true, None, None, None);
    eng.verify_moe.set(m85);
    eng.per_stage_moe.set(Some([m85, tk2, m70, m75, m85]));
    for &(lbl, bsc, msc, gr, rm) in &[
        ("WS3P-Mass [unsteered 0.15]",   0.0f32, 0.0f32, 0usize, 0usize),
        ("WS3P-Mass + Steer(flat 1.0)",  1.0, 1.0, 0, 0),
        ("WS3P-Mass + Steer(flat 1.5)",  1.5, 1.5, 0, 0),
        ("WS3P-Mass + Steer(flat 2.0)",  2.0, 2.0, 0, 0),
        ("WS3P-Mass + Ramp(0.5->2.5)",   0.5, 2.5, 48, 96),
    ] {
        let (ok, tot, nt, na) = run_steered_suite(eng, "0.15", bsc, msc, gr, rm);
        println!("  {lbl:>30} | pass={ok}/{tot} | think_toks={nt:>4} | ans_toks={na:>3}");
    }

    // 3. WS2P-P0 v4 + Thinking-Only `v_eff` Steering
    if let Ok(patch_p0) = WsPatch::load(p0_path) {
        reset_exact(eng);
        eng.set_think_steer_dir(Some(&v_eff_fout));
        eng.apply_ws_patch(&patch_p0, false, true);
        eng.skip_pass0.set(true);
        eng.init_moe_down_q4_full(true, true, None, None, patch_p0.alphaedit_dn.as_ref());
        eng.verify_moe.set(m75);
        for &(lbl, bsc, msc, gr, rm) in &[
            ("WS2P-v4 [unsteered 0.15]",     0.0f32, 0.0f32, 0usize, 0usize),
            ("WS2P-v4 + Steer(flat 1.0)",    1.0, 1.0, 0, 0),
            ("WS2P-v4 + Steer(flat 1.5)",    1.5, 1.5, 0, 0),
            ("WS2P-v4 + Steer(flat 2.0)",    2.0, 2.0, 0, 0),
            ("WS2P-v4 + Ramp(0.5->2.5)",     0.5, 2.5, 48, 96),
        ] {
            let (ok, tot, nt, na) = run_steered_suite(eng, "0.15", bsc, msc, gr, rm);
            println!("  {lbl:>30} | pass={ok}/{tot} | think_toks={nt:>4} | ans_toks={na:>3}");
        }
    }

    eng.set_think_steer_dir(None);
    reset_exact(eng);
    println!("\n  [DONE] diag-think-compress completed in {:.1}s!", t0.elapsed().as_secs_f64());
    Ok(())
}

/// Fast (~60s) Causal Mid-Network `L17` (Loop Exit -> Coda Entry!) Residual Effort Steering
/// & Pure `d_eff` Effort-Expert `exp_bias` Sweep (`--subtest steer-coda`)!
pub fn run_diag_steer_coda(eng: &Engine, tk: &Tokenizer) -> Result<(), String> {
    let t0 = Instant::now();
    println!("\n=========================================================================================================");
    println!("  CAUSAL MECHINTERP: MID-NETWORK `L17` CODA-ENTRY EFFORT STEERING + PURE `d_eff` EFFORT-EXPERT `exp_bias`");
    println!("=========================================================================================================");

    let reset_exact = |eng: &Engine| {
        eng.restore_pb();
        eng.set_ws_bridge(None);
        eng.set_moe_down_q4(false);
        eng.set_moe_down_q4_mask((1u32 << N_PHYS) - 1);
        eng.verify_moe.set(VerifyMoeOpt::exact());
        eng.per_stage_moe.set(None);
        eng.amateur_coda_moe.set(None);
        eng.n_pass_override.set(N_PASS);
        eng.skip_pass0.set(false);
        eng.skip_visit_mask.set(0);
        eng.skip_moe_mask.set(0);
        eng.set_loopcd(LoopCdCfg::off());
        eng.set_think_steer_dir(None);
        eng.set_think_steer_l17_dir(None, false);
        eng.think_steer_scales.set([0.0; 8]);
    };

    let end_msg_id = tk.encode("<|end_message|>", true).last().copied().unwrap_or(0);
    let text_id = tk.encode("<|content_text|>", true).last().copied().unwrap_or(0);

    // 1. Harvest exact `v_eff_l17 = h_L17(0.02) - h_L17(0.50)` and pure `d_eff = exp_mass(0.50) - exp_mass(0.02)`!
    let harvest_probs: [(&str, &str); 4] = [
        ("Given directed edges: A->B, A->C, B->D, C->D, C->E, D->F, E->F, F->G, B->H, H->I. Find all nodes at maximum finite shortest-path distance from A.",
         "Run BFS from A:\nDist 0: {A}\nDist 1: {B, C}\nDist 2: {D, E, H}\nDist 3: {F, I}\nDist 4: {G}\nNo outgoing edges from G. Max distance is 4, node G."),
        ("Write Python function `edit_distance(a: str, b: str) -> int` computing Levenshtein distance.",
         "Standard 1D rolling DP over lengths m, n. Initialize prev = list(range(n+1)). For i in 1..=m, curr = [i] + [0]*n; for j in 1..=n, if a[i-1]==b[j-1]: curr[j]=prev[j-1] else 1+min(prev[j], curr[j-1], prev[j-1]). Return prev[n]."),
        ("Write Python function `largest_rectangle(heights: list[int]) -> int` returning largest rectangle area in histogram.",
         "Use monotonic increasing stack of indices with sentinel 0 appended. While stack and heights[stack[-1]] > h: h_pop = heights[stack.pop()], left = stack[-1] if stack else -1, width = i - left - 1, best = max(best, h_pop * width). Return best."),
        ("How many integers from 1 to 120 are divisible by 2 or 3 but not 5?",
         "Multiples of 2: 60. Multiples of 3: 40. Multiples of 6: 20. Divisible by 2 or 3: 60+40-20 = 80. Among those, divisible by 5: mult of 10 (12) + mult of 15 (8) - mult of 30 (4) = 16. Answer: 80 - 16 = 64."),
    ];

    let harvest_l17_and_em = |eng: &Engine, toks: &[u32], s0: usize, s1: usize| -> (Vec<f32>, Vec<f32>) {
        eng.reset();
        eng.enable_ws_harvest(true);
        eng.clear_ws_harvest_stats();
        let mut l17_sum = vec![0.0f32; E];
        let mut cnt = 0usize;
        let mut pos = 0usize;
        while pos < s1 {
            let stop = if pos < s0 { s0 } else { s1 };
            if pos == s0 { eng.clear_ws_harvest_stats(); }
            let ch = (stop - pos).min(4);
            let _ = eng.verify_tokens_dense(pos, &toks[pos..pos + ch], false);
            eng.commit_verify_dense(pos, ch);
            if pos >= s0 {
                let href = eng.ws_harvest.borrow();
                let h = href.as_ref().unwrap();
                let b1 = read_buf_f32(&h.b1[2], ch * E); // exact Pass-2 L17 exit residual (`bank.1` after pass 2)!
                for j in 0..ch {
                    for c in 0..E { l17_sum[c] += b1[j * E + c]; }
                    cnt += 1;
                }
            }
            pos += ch;
        }
        let em = {
            let href = eng.ws_harvest.borrow();
            let h = href.as_ref().unwrap();
            let mut v = read_buf_f32(&h.exp_mass, N_PHYS * NEXP);
            let inv = 1.0 / cnt.max(1) as f32;
            for x in &mut v { *x *= inv; }
            v
        };
        eng.disable_ws_harvest();
        let inv = 1.0 / cnt.max(1) as f32;
        for c in 0..E { l17_sum[c] *= inv; }
        (l17_sum, em)
    };

    reset_exact(eng);
    let mut v_eff_l17 = vec![0.0f32; E];
    let mut d_eff_em = vec![0.0f32; N_PHYS * NEXP];
    for &(q, th) in &harvest_probs {
        let mk = |eff: &str| -> (Vec<u32>, usize, usize) {
            let pre = format!("<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|><|message_user|><|content_text|>{q}<|end_message|><|message_model|><|content_thinking|>");
            let mut full = tk.encode(&pre, true);
            let s0 = full.len();
            full.extend(tk.encode(th, false));
            let s1 = full.len();
            (full, s0, s1)
        };
        let (tlo, s0l, s1l) = mk("0.02");
        let (thi, s0h, s1h) = mk("0.50");
        let (h_lo, e_lo) = harvest_l17_and_em(eng, &tlo, s0l, s1l);
        let (h_hi, e_hi) = harvest_l17_and_em(eng, &thi, s0h, s1h);
        for c in 0..E { v_eff_l17[c] += 0.25 * (h_lo[c] - h_hi[c]); }
        for i in 0..N_PHYS * NEXP { d_eff_em[i] += 0.25 * (e_hi[i] - e_lo[i]); }
    }
    let l17_norm: f32 = v_eff_l17.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let l17_path = Path::new("/Users/eris/Documents/Programming/Projects/inkling-engine/models/think_effort_l17.f32");
    {
        let bytes = unsafe { std::slice::from_raw_parts(v_eff_l17.as_ptr() as *const u8, v_eff_l17.len() * 4) };
        std::fs::write(l17_path, bytes).map_err(|e| format!("write {}: {e}", l17_path.display()))?;
    }
    println!("  [Harvested] v_eff_l17 (Pass-2 L17 exit, norm={l17_norm:.3}) -> {}", l17_path.display());

    // Build pure `d_eff` sorted expert lists (L06..L23 only — never touch Prelude L00..05!)
    let mut hi_eff: Vec<(usize, usize, f32)> = Vec::new();
    let mut lo_eff: Vec<(usize, usize, f32)> = Vec::new();
    for ip in 6..N_PHYS {
        for e in 0..NEXP {
            let d = d_eff_em[ip * NEXP + e];
            if d > 0.0 { hi_eff.push((ip, e, d)); } else if d < 0.0 { lo_eff.push((ip, e, -d)); }
        }
    }
    hi_eff.sort_by(|a, b| b.2.total_cmp(&a.2));
    lo_eff.sort_by(|a, b| b.2.total_cmp(&a.2));
    let max_hi = hi_eff.first().map_or(1.0, |x| x.2).max(1e-5);
    let max_lo = lo_eff.first().map_or(1.0, |x| x.2).max(1e-5);

    // 5 held-out reasoning prompts (2 BFS + 2 Math + 1 Code) with exact `eng.reset()` per prompt!
    let eval_prompts: [(&str, &str, &str); 5] = [
        ("BFS_1", "Given directed edges: S->A, S->B, A->C, B->C, B->D, C->E, D->E, E->F, A->G. What node is at maximum shortest-path distance from S? Reply with ONLY the node letter.", "F"),
        ("BFS_2", "Given directed edges: N0->N1, N0->N2, N1->N3, N2->N4, N3->N5, N4->N5, N5->N6, N6->N7, N2->N8, N8->N9. What node is at maximum shortest-path distance from N0? Reply with ONLY the node name.", "N7"),
        ("Math_1", "A train travels 90 km at 60 km/h and then 120 km at 80 km/h. What is its average speed for the whole trip in km/h? Reply with ONLY the integer.", "70"),
        ("Math_2", "How many integers from 1 to 200 are divisible by 4 or 6, but NOT by 12? Reply with ONLY the integer.", "51"),
        ("Code_1", "Compute the exact integer value of sum(x*x for x in range(1, 20, 2)). Reply with ONLY the integer.", "1330"),
    ];

    let run_suite = |eng: &Engine, eff_str: &str, sc_think: f32| -> (usize, usize, usize, usize) {
        let mut total_think = 0usize;
        let mut total_ans = 0usize;
        let mut passed = 0usize;
        for &(_nm, q, gold) in &eval_prompts {
            eng.reset();
            eng.think_steer_scales.set([0.0; 8]);
            let p_str = format!(
                "<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>\
                 <|message_user|><|content_text|>{q}<|end_message|>\
                 <|message_model|><|content_thinking|>"
            );
            let p_toks = tk.encode(&p_str, true);
            let mut pos = 0usize;
            let mut cur_tok = 0u32;
            while pos < p_toks.len() {
                let ch = (p_toks.len() - pos).min(8);
                let (tk64, _) = eng.verify_tokens_dense(pos, &p_toks[pos..pos + ch], false);
                eng.commit_verify_dense(pos, ch);
                if pos + ch == p_toks.len() { cur_tok = tk64[ch - 1].ids[0]; }
                pos += ch;
            }
            let mut in_think = true;
            let mut n_th = 0usize;
            let mut n_an = 0usize;
            let mut ans_toks = Vec::new();
            for _ in 0..768 {
                if cur_tok == tk.eos { break; }
                if cur_tok == end_msg_id && in_think { in_think = false; }
                else if cur_tok == text_id { in_think = false; }
                else if in_think { n_th += 1; }
                else if !tk.is_special(cur_tok) { n_an += 1; ans_toks.push(cur_tok); }

                let sc = if in_think { sc_think } else { 0.0 };
                eng.think_steer_scales.set([sc, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
                let (tk64, _) = eng.verify_tokens_dense(pos, &[cur_tok], false);
                eng.commit_verify_dense(pos, 1);
                pos += 1;
                cur_tok = tk64[0].ids[0];
            }
            eng.think_steer_scales.set([0.0; 8]);
            let ans_bytes: Vec<u8> = ans_toks.iter().flat_map(|&id| tk.decode_bytes(id)).collect();
            let ans_str = String::from_utf8_lossy(&ans_bytes);
            if ans_str.contains(gold) { passed += 1; }
            total_think += n_th;
            total_ans += n_an;
        }
        (passed, eval_prompts.len(), total_think, total_ans)
    };

    // Controls
    println!("\n--- [1] PROMPT-EFFORT BASELINE CONTROLS (5 held-out tasks, exact eng.reset()!) ---");
    reset_exact(eng);
    let mut base_th = 1usize;
    for &eff in &["0.15", "0.08", "0.05", "0.02"] {
        let (ok, tot, nt, na) = run_suite(eng, eff, 0.0);
        if eff == "0.15" { base_th = nt.max(1); }
        let pct = 100.0 * (nt as f64 - base_th as f64) / base_th as f64;
        println!("  3P Exact [prompt eff={eff}]             | pass={ok}/{tot} | think={nt:>4} ({pct:+5.1}%) | ans={na:>3}");
    }

    // Test A: Mid-Network L17 Coda-Entry Residual Steering (Pass-2 exit -> ALL 6 Coda layers L18..23!)
    println!("\n--- [2] MID-NETWORK `L17` CODA-ENTRY STEERING (Pass-2 -> L18..23, 0.000% outside thinking!) ---");
    reset_exact(eng);
    eng.set_think_steer_l17_dir(Some(&v_eff_l17), false);
    for &alpha in &[0.5f32, 1.0, 2.0, 3.0, 4.0, 6.0] {
        let (ok, tot, nt, na) = run_suite(eng, "0.15", alpha);
        let pct = 100.0 * (nt as f64 - base_th as f64) / base_th as f64;
        println!("  3P + L17-Coda Steer(a={alpha:>3.1}) @0.15    | pass={ok}/{tot} | think={nt:>4} ({pct:+5.1}%) | ans={na:>3}");
    }

    // Test B: ALL-PASS L17 Recurrent + Coda Steering (feeds Pass 1, Pass 2, AND Coda L18..23!)
    println!("\n--- [3] ALL-PASS `L17` RECURRENT + CODA STEERING (Pass 0/1/2 -> Loop + Coda!) ---");
    reset_exact(eng);
    eng.set_think_steer_l17_dir(Some(&v_eff_l17), true);
    for &alpha in &[0.5f32, 1.0, 1.5, 2.0, 3.0] {
        let (ok, tot, nt, na) = run_suite(eng, "0.15", alpha);
        let pct = 100.0 * (nt as f64 - base_th as f64) / base_th as f64;
        println!("  3P + L17-AllPass Steer(a={alpha:>3.1}) @0.15 | pass={ok}/{tot} | think={nt:>4} ({pct:+5.1}%) | ans={na:>3}");
    }

    // Test C: Pure `d_eff` Effort-Expert `exp_bias` (`0.00 ms` runtime!)
    println!("\n--- [4] PURE `d_eff` EFFORT-EXPERT `exp_bias` (`0.00 ms`, true Report 5A Effort Experts!) ---");
    for &(k_exp, scale) in &[(32usize, 0.6f32), (32, 1.2), (64, 0.8), (64, 1.5), (128, 0.8), (128, 1.5)] {
        reset_exact(eng);
        let mut per_l: Vec<Vec<f32>> = (0..N_PHYS).map(|ip| eng.read_pb_f32(eng.layers[ip].exp_bias, NEXP)).collect();
        for &(ip, e, sc) in hi_eff.iter().take(k_exp) { per_l[ip][e] -= scale * (sc / max_hi); }
        for &(ip, e, sc) in lo_eff.iter().take(k_exp) { per_l[ip][e] += scale * (sc / max_lo); }
        for ip in 6..N_PHYS { eng.patch_pb_f32(eng.layers[ip].exp_bias, &per_l[ip]); }
        let (ok, tot, nt, na) = run_suite(eng, "0.15", 0.0);
        let pct = 100.0 * (nt as f64 - base_th as f64) / base_th as f64;
        println!("  3P + PureEffBias(k={k_exp:>3}, s={scale:.1}) @0.15 | pass={ok}/{tot} | think={nt:>4} ({pct:+5.1}%) | ans={na:>3}");
    }

    // Test D: WS3P-Mass (`24/24` champion!) + L17-Coda & L17-AllPass Steering!
    println!("\n--- [5] `WS3P-Mass` (24/24 CHAMPION!) + `L17` EFFORT STEERING ---");
    let m85 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 85, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let tk2 = VerifyMoeOpt { topk: 2, budget: 0, pin_k: 0, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let m70 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 70, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let m75 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    reset_exact(eng);
    eng.init_moe_down_q4_full(true, true, None, None, None);
    eng.verify_moe.set(m85);
    eng.per_stage_moe.set(Some([m85, tk2, m70, m75, m85]));
    let (ok0, tot0, nt0, na0) = run_suite(eng, "0.15", 0.0);
    println!("  WS3P-Mass [unsteered 0.15]              | pass={ok0}/{tot0} | think={nt0:>4} (  +0.0%) | ans={na0:>3}");
    eng.set_think_steer_l17_dir(Some(&v_eff_l17), false);
    for &alpha in &[1.0f32, 2.0, 3.0, 4.0] {
        let (ok, tot, nt, na) = run_suite(eng, "0.15", alpha);
        let pct = 100.0 * (nt as f64 - nt0.max(1) as f64) / nt0.max(1) as f64;
        println!("  WS3P-Mass + L17-Coda(a={alpha:>3.1}) @0.15   | pass={ok}/{tot} | think={nt:>4} ({pct:+5.1}%) | ans={na:>3}");
    }
    eng.set_think_steer_l17_dir(Some(&v_eff_l17), true);
    for &alpha in &[1.0f32, 2.0, 3.0] {
        let (ok, tot, nt, na) = run_suite(eng, "0.15", alpha);
        let pct = 100.0 * (nt as f64 - nt0.max(1) as f64) / nt0.max(1) as f64;
        println!("  WS3P-Mass + L17-AllP(a={alpha:>3.1}) @0.15   | pass={ok}/{tot} | think={nt:>4} ({pct:+5.1}%) | ans={na:>3}");
    }

    reset_exact(eng);
    println!("\n  [DONE] diag-steer-coda completed in {:.1}s!", t0.elapsed().as_secs_f64());
    Ok(())
}

/// Mechanistic Information-Density vs Verbosity-Recheck Probe (`--subtest dense-think`):
/// Extracts `v_dense_l17 = h_L17(terse_symbolic_derivation) - h_L17(verbose_english_recheck)` across 6 domains,
/// checks cross-domain cosine & orthogonality to `v_eff_l17`, compares `v_dense`, `v_eff`, and `Hybrid` under `WS3P-Mass`,
/// and prints actual thinking traces side-by-side to verify higher info density (not dumb early truncation)!
pub fn run_diag_dense_think(eng: &Engine, tk: &Tokenizer) -> Result<(), String> {
    let t0 = Instant::now();
    println!("\n=========================================================================================================");
    println!("  MECHINTERP: SYMBOLIC INFORMATION-DENSITY (`v_dense_l17`) vs EFFORT (`v_eff_l17`) ON `WS3P-Mass`");
    println!("=========================================================================================================");

    let reset_exact = |eng: &Engine| {
        eng.restore_pb();
        eng.set_ws_bridge(None);
        eng.set_moe_down_q4(false);
        eng.set_moe_down_q4_mask((1u32 << N_PHYS) - 1);
        eng.verify_moe.set(VerifyMoeOpt::exact());
        eng.per_stage_moe.set(None);
        eng.amateur_coda_moe.set(None);
        eng.n_pass_override.set(N_PASS);
        eng.skip_pass0.set(false);
        eng.skip_visit_mask.set(0);
        eng.skip_moe_mask.set(0);
        eng.set_loopcd(LoopCdCfg::off());
        eng.set_think_steer_dir(None);
        eng.set_think_steer_l17_dir(None, false);
        eng.think_steer_scales.set([0.0; 8]);
    };

    let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
        let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            d += x as f64 * y as f64; na += x as f64 * x as f64; nb += y as f64 * y as f64;
        }
        if na > 1e-12 && nb > 1e-12 { (d / (na.sqrt() * nb.sqrt())) as f32 } else { 0.0 }
    };
    let vec_norm = |a: &[f32]| -> f32 {
        a.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32
    };

    let end_msg_id = tk.encode("<|end_message|>", true).last().copied().unwrap_or(0);
    let text_id = tk.encode("<|content_text|>", true).last().copied().unwrap_or(0);

    // 6 diverse domains: (Question, Terse Symbolic Thinking, Verbose English + Re-checking Thinking)
    let pairs: [(&str, &str, &str); 6] = [
        (
            "Given directed edges: A->B, A->C, B->D, C->D, C->E, D->F, E->F, F->G, B->H, H->I. Find all nodes at maximum finite shortest-path distance from A.",
            "BFS(A): d0={A}, d1={B,C}, d2={D,E,H}, d3={F,I}, d4={G}. Out(G)={}. Max=4 -> G.",
            "Let me carefully read the prompt and analyze the directed graph step by step. We want to find all nodes at maximum finite shortest-path distance from node A. First, let's list out all edges carefully: A goes to B and C. B goes to D and H. C goes to D and E. D goes to F. E goes to F. F goes to G. H goes to I. Wait, let me double-check every edge from the prompt to make sure I didn't miss any outgoing edge or misread a node. Starting BFS at A (distance 0), distance 1 is B and C, distance 2 is D, E, H, distance 3 is F and I, distance 4 is G. Wait, let me verify D and E again just to be 100% sure there isn't a shorter or longer path. Yes, G is at distance 4.",
        ),
        (
            "Write Python function `edit_distance(a: str, b: str) -> int` computing Levenshtein distance.",
            "1D DP (O(n) space): prev=list(range(n+1)). For i=1..m: curr=[i]+[0]*n; j=1..n: curr[j]=prev[j-1] if a[i-1]==b[j-1] else 1+min(prev[j],curr[j-1],prev[j-1]); prev=curr. Return prev[n].",
            "Let's think carefully about how to implement the Levenshtein edit distance function in Python. The prompt asks for a function edit_distance(a: str, b: str) -> int. We can use dynamic programming where dp[i][j] represents the minimum number of operations to convert a[:i] to b[:j]. To save memory, we can use a rolling 1D array. Wait, let me double-check the base cases and indexing carefully so there is no off-by-one IndexError. If a is empty, distance is len(b). If b is empty, distance is len(a). Let me trace a small example like 'cat' and 'cut' just to be completely certain the recurrence works properly.",
        ),
        (
            "Write Python function `largest_rectangle(heights: list[int]) -> int` returning largest rectangle area in histogram.",
            "Mono inc stack + sentinel 0: for i,h in enum(heights+[0]): while st and heights[st[-1]]>h: ht=heights[st.pop()]; l=st[-1] if st else -1; best=max(best,ht*(i-l-1)); st.append(i). Return best.",
            "Let's carefully analyze the largest rectangle in a histogram problem. We are given a list of non-negative integers representing bar heights. The classic O(n) solution uses a monotonic increasing stack of indices. Wait, let me double-check how the left and right boundaries work when popping from the stack. When we see a bar shorter than heights[stack[-1]], we pop that index and compute width = i - left - 1 where left is the new stack top or -1 if empty. Hold on, what about bars remaining in the stack at the end? Adding a sentinel 0 height flushes them all. Let me re-verify on [2,1,5,6,2,3] just to be totally sure.",
        ),
        (
            "How many integers from 1 to 120 are divisible by 2 or 3 but not 5?",
            "|2U3|=60+40-20=80. Div by 5 within: |10U15|=12+8-4=16. Ans=80-16=64.",
            "Let's solve this step by step using inclusion-exclusion. We want integers from 1 to 120 inclusive that are divisible by 2 or 3, but not divisible by 5. First, how many are divisible by 2? 120/2 = 60. Divisible by 3? 120/3 = 40. Divisible by both 2 and 3 (i.e. 6)? 120/6 = 20. So 60 + 40 - 20 = 80. Now we must subtract those among the 80 that are divisible by 5. Wait, let me be careful not to double-count multiples of 30! Multiples of 10: 12. Multiples of 15: 8. Multiples of 30: 4. So 12 + 8 - 4 = 16. Wait, let me double-check 80 - 16 = 64. Yes, 64.",
        ),
        (
            "Write Python Kahn's topological sort `topo_sort(n: int, edges: list[tuple[int,int]]) -> list[int]` returning [] on cycle.",
            "Kahn: adj=[[]*n], indeg=[0]*n; q=deque(i for i in range(n) if !indeg[i]); pop u->out, decr indeg[v], push if 0; return out if len(out)==n else [].",
            "Let's carefully design Kahn's algorithm for topological sorting in Python. We are given n nodes labeled 0 to n-1 and a list of directed edges (u, v). First build an adjacency list and compute the in-degree of each node. Put all nodes with in-degree 0 into a queue. While the queue is non-empty, pop a node, append to result, decrement in-degrees of its neighbors, and enqueue any neighbor whose in-degree becomes 0. Wait, let me double-check the cycle condition: if there is a cycle, not all nodes will be processed, so len(result) < n and we return []. Let me verify edge cases like n=0 or duplicate edges.",
        ),
        (
            "A car travels 60 km at 30 km/h and 120 km at 60 km/h. What is its average speed?",
            "t1=60/30=2h, t2=120/60=2h. v_avg=(60+120)/(2+2)=180/4=45 km/h.",
            "Let me read this carefully so I don't fall for the trap of simply averaging the two speeds 30 and 60! Average speed is always total distance divided by total time. Let's compute total distance: 60 km + 120 km = 180 km. Next, let's compute the time for each leg: Leg 1 takes 60 / 30 = 2 hours. Leg 2 takes 120 / 60 = 2 hours. Wait, let me double-check both divisions: 60/30 is 2, 120/60 is 2, total time is 4 hours. Then 180 / 4 = 45 km/h. Let me verify 45 * 4 = 180. Correct!",
        ),
    ];

    let harvest_l17_span = |eng: &Engine, toks: &[u32], s0: usize, s1: usize| -> Vec<f32> {
        eng.reset();
        eng.enable_ws_harvest(true);
        let mut sum = vec![0.0f32; E];
        let mut cnt = 0usize;
        let mut pos = 0usize;
        while pos < s1 {
            let stop = if pos < s0 { s0 } else { s1 };
            let ch = (stop - pos).min(4);
            let _ = eng.verify_tokens_dense(pos, &toks[pos..pos + ch], false);
            eng.commit_verify_dense(pos, ch);
            if pos >= s0 {
                let href = eng.ws_harvest.borrow();
                let h = href.as_ref().unwrap();
                let b1 = read_buf_f32(&h.b1[2], ch * E);
                for j in 0..ch {
                    for c in 0..E { sum[c] += b1[j * E + c]; }
                    cnt += 1;
                }
            }
            pos += ch;
        }
        eng.disable_ws_harvest();
        let inv = 1.0 / cnt.max(1) as f32;
        for c in 0..E { sum[c] *= inv; }
        sum
    };

    reset_exact(eng);
    let mut diffs: Vec<Vec<f32>> = Vec::with_capacity(pairs.len());
    let mut v_dense = vec![0.0f32; E];
    for &(q, terse, verbose) in &pairs {
        let mk = |body: &str| -> (Vec<u32>, usize, usize) {
            let pre = format!("<|message_system|><|content_text|>Thinking effort level: 0.15<|end_message|><|message_user|><|content_text|>{q}<|end_message|><|message_model|><|content_thinking|>");
            let mut full = tk.encode(&pre, true);
            let s0 = full.len();
            full.extend(tk.encode(body, false));
            let s1 = full.len();
            (full, s0, s1)
        };
        let (tt, s0t, s1t) = mk(terse);
        let (tv, s0v, s1v) = mk(verbose);
        let ht = harvest_l17_span(eng, &tt, s0t, s1t);
        let hv = harvest_l17_span(eng, &tv, s0v, s1v);
        let d: Vec<f32> = ht.iter().zip(hv.iter()).map(|(&a, &b)| a - b).collect();
        for c in 0..E { v_dense[c] += d[c] / pairs.len() as f32; }
        diffs.push(d);
    }
    let mut cross_sum = 0.0f32;
    let mut n_p = 0usize;
    for a in 0..diffs.len() {
        for b in (a + 1)..diffs.len() {
            cross_sum += cos_sim(&diffs[a], &diffs[b]);
            n_p += 1;
        }
    }
    let dense_cross = cross_sum / n_p as f32;
    let dense_norm_raw = vec_norm(&v_dense);

    // Load saved `v_eff_l17` to measure orthogonality & construct matched-norm `v_dense` + `v_hybrid`!
    let l17_eff_path = Path::new("/Users/eris/Documents/Programming/Projects/inkling-engine/models/think_effort_l17.f32");
    let eff_bytes = std::fs::read(l17_eff_path).map_err(|e| format!("read {}: {e}", l17_eff_path.display()))?;
    let v_eff: Vec<f32> = eff_bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let eff_norm = vec_norm(&v_eff);
    let cos_de = cos_sim(&v_dense, &v_eff);

    // Normalize `v_dense` to `eff_norm` so alpha scales are directly comparable!
    let v_dense_n: Vec<f32> = v_dense.iter().map(|&v| v * (eff_norm / dense_norm_raw.max(1e-6))).collect();
    // Orthogonalized `v_dense_perp` (removes v_eff component to test PURE style/density independent of early-exit!)
    let proj_scale = cos_de * eff_norm;
    let mut v_perp: Vec<f32> = v_dense_n.iter().zip(v_eff.iter()).map(|(&d, &e)| d - (proj_scale / eff_norm.max(1e-6)) * e).collect();
    let perp_norm = vec_norm(&v_perp).max(1e-6);
    for x in &mut v_perp { *x *= eff_norm / perp_norm; }
    // 50/50 Hybrid of `v_eff` + `v_dense_n` (renormalized to `eff_norm`)
    let mut v_hyb: Vec<f32> = v_eff.iter().zip(v_dense_n.iter()).map(|(&e, &d)| 0.5 * e + 0.5 * d).collect();
    let hyb_norm = vec_norm(&v_hyb).max(1e-6);
    for x in &mut v_hyb { *x *= eff_norm / hyb_norm; }

    println!(
        "  [Harvested `v_dense_l17`] raw_norm={dense_norm_raw:.2} (normed to eff_norm={eff_norm:.2}) | Cross-Domain Cos=+{dense_cross:.3} | cos(v_dense, v_eff)={cos_de:+.3}!"
    );

    let save_f32 = |path: &str, v: &[f32]| -> Result<(), String> {
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        std::fs::write(path, bytes).map_err(|e| format!("write {path}: {e}"))
    };
    save_f32("/Users/eris/Documents/Programming/Projects/inkling-engine/models/think_dense_l17.f32", &v_dense_n)?;
    save_f32("/Users/eris/Documents/Programming/Projects/inkling-engine/models/think_dense_perp_l17.f32", &v_perp)?;
    save_f32("/Users/eris/Documents/Programming/Projects/inkling-engine/models/think_hybrid_l17.f32", &v_hyb)?;

    // 5 held-out tasks (with Math_2 gold = "51" fixed!)
    let eval_prompts: [(&str, &str, &str); 5] = [
        ("BFS_1", "Given directed edges: S->A, S->B, A->C, B->C, B->D, C->E, D->E, E->F, A->G. What node is at maximum shortest-path distance from S? Reply with ONLY the node letter.", "F"),
        ("BFS_2", "Given directed edges: N0->N1, N0->N2, N1->N3, N2->N4, N3->N5, N4->N5, N5->N6, N6->N7, N2->N8, N8->N9. What node is at maximum shortest-path distance from N0? Reply with ONLY the node name.", "N7"),
        ("Math_1", "A train travels 90 km at 60 km/h and then 120 km at 80 km/h. What is its average speed for the whole trip in km/h? Reply with ONLY the integer.", "70"),
        ("Math_2", "How many integers from 1 to 200 are divisible by 4 or 6, but NOT by 12? Reply with ONLY the integer.", "51"),
        ("Code_1", "Compute the exact integer value of sum(x*x for x in range(1, 20, 2)). Reply with ONLY the integer.", "1330"),
    ];

    // Activate our 24/24 champion `WS3P-Mass`!
    let m85 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 85, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let tk2 = VerifyMoeOpt { topk: 2, budget: 0, pin_k: 0, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let m70 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 70, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let m75 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    reset_exact(eng);
    eng.init_moe_down_q4_full(true, true, None, None, None);
    eng.verify_moe.set(m85);
    eng.per_stage_moe.set(Some([m85, tk2, m70, m75, m85]));

    let run_eval = |eng: &Engine, sc_think: f32, show_idx: Option<usize>| -> (usize, usize, usize, usize, String) {
        let mut total_think = 0usize;
        let mut total_ans = 0usize;
        let mut passed = 0usize;
        let mut sample_th = String::new();
        for (pi, &(_nm, q, gold)) in eval_prompts.iter().enumerate() {
            eng.reset();
            eng.think_steer_scales.set([0.0; 8]);
            let p_str = format!(
                "<|message_system|><|content_text|>Thinking effort level: 0.15<|end_message|>\
                 <|message_user|><|content_text|>{q}<|end_message|>\
                 <|message_model|><|content_thinking|>"
            );
            let p_toks = tk.encode(&p_str, true);
            let mut pos = 0usize;
            let mut cur_tok = 0u32;
            while pos < p_toks.len() {
                let ch = (p_toks.len() - pos).min(8);
                let (tk64, _) = eng.verify_tokens_dense(pos, &p_toks[pos..pos + ch], false);
                eng.commit_verify_dense(pos, ch);
                if pos + ch == p_toks.len() { cur_tok = tk64[ch - 1].ids[0]; }
                pos += ch;
            }
            let mut in_think = true;
            let mut n_th = 0usize;
            let mut n_an = 0usize;
            let mut th_toks = Vec::new();
            let mut ans_toks = Vec::new();
            for _ in 0..768 {
                if cur_tok == tk.eos { break; }
                if cur_tok == end_msg_id && in_think { in_think = false; }
                else if cur_tok == text_id { in_think = false; }
                else if in_think { n_th += 1; th_toks.push(cur_tok); }
                else if !tk.is_special(cur_tok) { n_an += 1; ans_toks.push(cur_tok); }

                let sc = if in_think { sc_think } else { 0.0 };
                eng.think_steer_scales.set([sc, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
                let (tk64, _) = eng.verify_tokens_dense(pos, &[cur_tok], false);
                eng.commit_verify_dense(pos, 1);
                pos += 1;
                cur_tok = tk64[0].ids[0];
            }
            eng.think_steer_scales.set([0.0; 8]);
            let ans_bytes: Vec<u8> = ans_toks.iter().flat_map(|&id| tk.decode_bytes(id)).collect();
            let ans_str = String::from_utf8_lossy(&ans_bytes);
            if ans_str.contains(gold) { passed += 1; }
            if show_idx == Some(pi) {
                let tb: Vec<u8> = th_toks.iter().flat_map(|&id| tk.decode_bytes(id)).collect();
                sample_th = String::from_utf8_lossy(&tb).replace('\n', " \\n ");
            }
            total_think += n_th;
            total_ans += n_an;
        }
        (passed, eval_prompts.len(), total_think, total_ans, sample_th)
    };

    let (ok0, tot0, nt0, na0, samp0) = run_eval(eng, 0.0, Some(1));
    println!("\n  {:>34} | pass={ok0}/{tot0} | think={nt0:>4} (  +0.0%) | ans={na0:>3}", "WS3P-Mass [unsteered 0.15]");
    println!("    [BFS_2 thought]: {}", samp0.chars().take(240).collect::<String>());

    for &(vname, vec_ref, all_p, alphas) in &[
        ("v_dense (L17-AllPass)", &v_dense_n, true,  &[0.5f32, 1.0, 1.5, 2.0, 3.0][..]),
        ("v_dense (L17-Coda)",    &v_dense_n, false, &[1.5f32, 3.0, 4.5][..]),
        ("v_dense_perp (AllPass)",&v_perp,    true,  &[1.0f32, 2.0, 3.0][..]),
        ("v_hybrid (L17-AllPass)",&v_hyb,     true,  &[0.5f32, 1.0, 1.5, 2.0, 3.0][..]),
        ("v_hybrid (L17-Coda)",   &v_hyb,     false, &[2.0f32, 3.0, 4.5][..]),
    ] {
        eng.set_think_steer_l17_dir(Some(vec_ref), all_p);
        for &a in alphas {
            let show = if (a - 1.5).abs() < 0.01 || (a - 3.0).abs() < 0.01 { Some(1) } else { None };
            let (ok, tot, nt, na, samp) = run_eval(eng, a, show);
            let pct = 100.0 * (nt as f64 - nt0.max(1) as f64) / nt0.max(1) as f64;
            let lbl = format!("{vname} a={a:.1}");
            println!("  {lbl:>34} | pass={ok}/{tot} | think={nt:>4} ({pct:+5.1}%) | ans={na:>3}");
            if !samp.is_empty() {
                println!("    [BFS_2 thought]: {}", samp.chars().take(240).collect::<String>());
            }
        }
    }

    reset_exact(eng);
    println!("\n  [DONE] diag-dense-think completed in {:.1}s!", t0.elapsed().as_secs_f64());
    Ok(())
}

/// Targeted Anti-Copy / Anti-Double-Draft (`v_nocopy_l17`) + Pure Effort-Expert `exp_bias` (`--subtest nocopy`):
/// Harvests `v_nocopy_l17` contrasting Inkling's exact two wasted habits (verbatim edge-list re-copying &
/// double-drafting full Python functions inside `<|content_thinking|>`) against clean invariant-preserving
/// thinking, saves `think_nocopy_l17.f32`, `think_nocopy_perp_l17.f32`, and `think_eff_exp_bias.f32` (`24x128` F32),
/// and runs a loop-safe causal sweep on our 24/24 champion `WS3P-Mass`!
pub fn run_diag_nocopy(eng: &Engine, tk: &Tokenizer) -> Result<(), String> {
    let t0 = Instant::now();
    println!("\n=========================================================================================================");
    println!("  TARGETED ANTI-COPY / ANTI-DOUBLE-DRAFT (`v_nocopy_l17`) + `PureEffBias` LOOP-SAFE SWEEP ON `WS3P-Mass`");
    println!("=========================================================================================================");

    let reset_exact = |eng: &Engine| {
        eng.restore_pb();
        eng.set_ws_bridge(None);
        eng.set_moe_down_q4(false);
        eng.set_moe_down_q4_mask((1u32 << N_PHYS) - 1);
        eng.verify_moe.set(VerifyMoeOpt::exact());
        eng.per_stage_moe.set(None);
        eng.amateur_coda_moe.set(None);
        eng.n_pass_override.set(N_PASS);
        eng.skip_pass0.set(false);
        eng.skip_visit_mask.set(0);
        eng.skip_moe_mask.set(0);
        eng.set_loopcd(LoopCdCfg::off());
        eng.set_think_steer_dir(None);
        eng.set_think_steer_l17_dir(None, false);
        eng.think_steer_scales.set([0.0; 8]);
    };

    let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
        let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            d += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        if na > 1e-12 && nb > 1e-12 {
            (d / (na.sqrt() * nb.sqrt())) as f32
        } else {
            0.0
        }
    };
    let vec_norm = |a: &[f32]| -> f32 {
        a.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32
    };
    let save_f32 = |path: &str, v: &[f32]| -> Result<(), String> {
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        std::fs::write(path, bytes).map_err(|e| format!("write {path}: {e}"))
    };
    let load_f32 = |path: &str| -> Result<Vec<f32>, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    };

    let end_msg_id = tk.encode("<|end_message|>", true).last().copied().unwrap_or(0);
    let text_id = tk.encode("<|content_text|>", true).last().copied().unwrap_or(0);

    let harvest_l17_and_em = |eng: &Engine, toks: &[u32], s0: usize, s1: usize| -> (Vec<f32>, Vec<f32>) {
        eng.reset();
        eng.enable_ws_harvest(true);
        eng.clear_ws_harvest_stats();
        let mut l17_sum = vec![0.0f32; E];
        let mut cnt = 0usize;
        let mut pos = 0usize;
        while pos < s1 {
            let stop = if pos < s0 { s0 } else { s1 };
            if pos == s0 {
                eng.clear_ws_harvest_stats();
            }
            let ch = (stop - pos).min(4);
            let _ = eng.verify_tokens_dense(pos, &toks[pos..pos + ch], false);
            eng.commit_verify_dense(pos, ch);
            if pos >= s0 {
                let href = eng.ws_harvest.borrow();
                let h = href.as_ref().unwrap();
                let b1 = read_buf_f32(&h.b1[2], ch * E);
                for j in 0..ch {
                    for c in 0..E {
                        l17_sum[c] += b1[j * E + c];
                    }
                    cnt += 1;
                }
            }
            pos += ch;
        }
        let em = {
            let href = eng.ws_harvest.borrow();
            let h = href.as_ref().unwrap();
            let mut v = read_buf_f32(&h.exp_mass, N_PHYS * NEXP);
            let inv = 1.0 / cnt.max(1) as f32;
            for x in &mut v {
                *x *= inv;
            }
            v
        };
        eng.disable_ws_harvest();
        let inv = 1.0 / cnt.max(1) as f32;
        for c in 0..E {
            l17_sum[c] *= inv;
        }
        (l17_sum, em)
    };

    // 1. Harvest `v_nocopy_l17` from 6 concrete pairs targeting Inkling's ACTUAL two wasted habits:
    //    (a) copying input graph edges verbatim, (b) double-drafting full Python code + meta-chatter!
    let nocopy_pairs: [(&str, &str, &str); 6] = [
        (
            "Below is a directed graph given as edges `A -> B`:\n\nN41_5 -> N88_9\nN12_0 -> N34_1\nN77_7 -> N99_8\nN12_0 -> N56_2\nN34_1 -> N78_3\nN88_9 -> N41_5\nN56_2 -> N90_4\nN78_3 -> N21_5\nN90_4 -> N43_6\nN43_6 -> N12_0\nN21_5 -> N77_7\nN99_8 -> N34_1\n\nPerform BFS starting from `N12_0`. List ALL nodes at shortest distance EXACTLY 3. End with `FINAL_NODES: ...`.",
            "BFS from N12_0 (no edge recopy):\nd0: N12_0\nd1: out(N12_0)={N34_1, N56_2}\nd2: out(N34_1)={N78_3}, out(N56_2)={N90_4}\nd3: out(N78_3)={N21_5}, out(N90_4)={N43_6}\nSorted d3: N21_5, N43_6.",
            "We need answer based on directed graph. Need compute BFS distances from N12_0. Let's list edges carefully.\n\nEdges:\nN41_5 -> N88_9\nN12_0 -> N34_1\nN77_7 -> N99_8\nN12_0 -> N56_2\nN34_1 -> N78_3\nN88_9 -> N41_5\nN56_2 -> N90_4\nN78_3 -> N21_5\nN90_4 -> N43_6\nN43_6 -> N12_0\nN21_5 -> N77_7\nN99_8 -> N34_1\n\nStart N12_0. Distance 0: N12_0. Neighbors: N34_1, N56_2. Dist 2: N78_3, N90_4. Dist 3: N21_5, N43_6. Need final line exact FINAL_NODES: N21_5, N43_6. Be concise. Could include brief explanation? User says be concise. We can just output final line only. Need no extra text.",
        ),
        (
            "Below is a directed graph given as edges `A -> B`:\n\nM10_2 -> M64_7\nM20_0 -> M33_4\nM64_7 -> M10_2\nM33_4 -> M55_1\nM55_1 -> M33_4\nM55_1 -> M81_6\nM81_6 -> M20_0\nM92_3 -> M33_4\nM44_5 -> M55_1\nM81_6 -> M92_3\n\nPerform BFS starting from `M20_0`. List ALL nodes at shortest distance EXACTLY 3. End with `FINAL_NODES: ...`.",
            "Direct BFS from M20_0:\nd0: M20_0\nd1: out(M20_0)={M33_4}\nd2: out(M33_4)={M55_1}\nd3: out(M55_1)={M33_4(visited), M81_6} -> {M81_6}\nAnswer: M81_6.",
            "We need to find nodes at shortest directed distance 3 from M20_0. Let's list all edges carefully first.\n\nEdges:\nM10_2 -> M64_7\nM20_0 -> M33_4\nM64_7 -> M10_2\nM33_4 -> M55_1\nM55_1 -> M33_4\nM55_1 -> M81_6\nM81_6 -> M20_0\nM92_3 -> M33_4\nM44_5 -> M55_1\nM81_6 -> M92_3\n\nStart M20_0 (d0). Outgoing from M20_0: M33_4 (d1). Incoming from M81_6 not relevant. From M33_4: M55_1 (d2). From M55_1: M33_4 already visited, M81_6 (d3). Sorted alphabetically: M81_6. Need final line strictly FINAL_NODES: M81_6. Ensure no extra text after final line.",
        ),
        (
            "Write a Python function `edit_distance(a: str, b: str) -> int` computing exact Levenshtein distance. Provide clean Python code in a ```python ... ``` block.",
            "1D rolling DP over b (swap if len(a)<len(b) for O(min(m,n)) space). Base: prev=list(range(len(b)+1)), curr[0]=i. Step: match->prev[j-1], else 1+min(prev[j], curr[-1], prev[j-1]). Handle empty strings. Ready to write code.",
            "The user wants a Python function computing exact Levenshtein edit distance. Need provide clean code in python block. Let's craft DP.\n\nImplementation:\ndef edit_distance(a: str, b: str) -> int:\n    if a == b: return 0\n    if not a: return len(b)\n    if not b: return len(a)\n    prev = list(range(len(b)+1))\n    for i, ca in enumerate(a, 1):\n        curr = [i]\n        for j, cb in enumerate(b, 1):\n            if ca == cb:\n                curr.append(prev[j-1])\n            else:\n                curr.append(1 + min(prev[j-1], curr[-1], prev[j]))\n        prev = curr\n    return prev[-1]\n\nCheck curr[-1] is left. Good. Need final only code block maybe brief. Ensure no extra text.",
        ),
        (
            "Write a Python function `is_match(s: str, p: str) -> bool` supporting `?` and `*` over entire string `s` in O(|s|*|p|) time. Provide clean Python code in a ```python ... ``` block.",
            "2D DP dp[i][j] for s[:i] matching p[:j] (O(nm) time/space, zero row-aliasing bugs). Base: dp[0][0]=True; dp[0][j]=dp[0][j-1] if p[j-1]=='*' else False; dp[i][0]=False for i>=1. Step: '?'->dp[i-1][j-1], '*'->dp[i][j-1] or dp[i-1][j], literal->dp[i-1][j-1] and s[i-1]==p[j-1]. Ready to emit.",
            "The user wants a Python function is_match(s,p) supporting ? and * over entire string, O(|s|*|p|). Need provide clean code in python block.\n\nCode:\ndef is_match(s: str, p: str) -> bool:\n    n, m = len(s), len(p)\n    dp = [[False] * (m + 1) for _ in range(n + 1)]\n    dp[0][0] = True\n    for j in range(1, m + 1):\n        if p[j - 1] == '*':\n            dp[0][j] = dp[0][j - 1]\n    for i in range(1, n + 1):\n        for j in range(1, m + 1):\n            if p[j - 1] == '?':\n                dp[i][j] = dp[i - 1][j - 1]\n            elif p[j - 1] == '*':\n                dp[i][j] = dp[i][j - 1] or dp[i - 1][j]\n            else:\n                dp[i][j] = dp[i - 1][j - 1] and s[i - 1] == p[j - 1]\n    return dp[n][m]\n\nNeed final only code block maybe brief. Ensure no extra text? Provide code block only.",
        ),
        (
            "Write a Python class `LRUCache` with `get` and `put` in O(1) time handling capacity=0 safely. Provide clean Python code in a ```python ... ``` block.",
            "Use collections.OrderedDict. Guard capacity<=0 (put no-op, get returns -1). get(k): missing->-1, else move_to_end(k) & return val. put(k,v): set + move_to_end(k); if len>cap popitem(last=False). Ready to emit.",
            "The user wants an O(1) LRUCache class handling capacity=0. Need clean python code block.\n\nImplementation:\nfrom collections import OrderedDict\n\nclass LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.od = OrderedDict()\n    def get(self, key: int) -> int:\n        if key not in self.od:\n            return -1\n        self.od.move_to_end(key)\n        return self.od[key]\n    def put(self, key: int, value: int) -> None:\n        if self.cap <= 0:\n            return\n        self.od[key] = value\n        self.od.move_to_end(key)\n        if len(self.od) > self.cap:\n            self.od.popitem(last=False)\n\nVerify capacity=0 works. Good. Need final only code block, no extra text.",
        ),
        (
            "A store buys 48 notebooks at $3 each and 35 pens at $2 each. It sells 30 notebooks at $5 each, the remaining notebooks at $4 each, and all pens at $3 each. What is the total profit in dollars?",
            "Cost: 48*3 + 35*2 = 144 + 70 = 214. Remaining notebooks: 18. Rev: 30*5 + 18*4 + 35*3 = 150 + 72 + 105 = 327. Profit = 327 - 214 = 113.",
            "Let's read the problem carefully. A store buys 48 notebooks at $3 each and 35 pens at $2 each. It sells 30 notebooks at $5 each, the remaining notebooks at $4 each, and all pens at $3 each. First compute total cost: 48*3=144, 35*2=70, so 144+70=214. Wait, let me double-check 48*3=144 and 35*2=70, sum 214. Remaining notebooks: 48-30=18. Revenue: 30*5=150, 18*4=72, 35*3=105. Total revenue: 150+72=222, 222+105=327. Profit: 327-214=113. Wait let me re-verify 327-214=113. Yes, 113. Need final concise answer only.",
        ),
    ];

    reset_exact(eng);
    let mut diffs: Vec<Vec<f32>> = Vec::with_capacity(nocopy_pairs.len());
    let mut v_nocopy = vec![0.0f32; E];
    for &(q, clean, waste) in &nocopy_pairs {
        let mk = |body: &str| -> (Vec<u32>, usize, usize) {
            let pre = format!(
                "<|message_system|><|content_text|>Thinking effort level: 0.15<|end_message|>\
                 <|message_user|><|content_text|>{q}<|end_message|>\
                 <|message_model|><|content_thinking|>"
            );
            let mut full = tk.encode(&pre, true);
            let s0 = full.len();
            full.extend(tk.encode(body, false));
            let s1 = full.len();
            (full, s0, s1)
        };
        let (tc, s0c, s1c) = mk(clean);
        let (tw, s0w, s1w) = mk(waste);
        let (hc, _) = harvest_l17_and_em(eng, &tc, s0c, s1c);
        let (hw, _) = harvest_l17_and_em(eng, &tw, s0w, s1w);
        let d: Vec<f32> = hc.iter().zip(hw.iter()).map(|(&a, &b)| a - b).collect();
        for c in 0..E {
            v_nocopy[c] += d[c] / nocopy_pairs.len() as f32;
        }
        diffs.push(d);
    }
    let mut cross_sum = 0.0f32;
    let mut n_p = 0usize;
    for a in 0..diffs.len() {
        for b in (a + 1)..diffs.len() {
            cross_sum += cos_sim(&diffs[a], &diffs[b]);
            n_p += 1;
        }
    }
    let nocopy_cross = cross_sum / n_p as f32;
    let nocopy_norm_raw = vec_norm(&v_nocopy);

    let v_eff = load_f32("/Users/eris/Documents/Programming/Projects/inkling-engine/models/think_effort_l17.f32")?;
    let v_dense = load_f32("/Users/eris/Documents/Programming/Projects/inkling-engine/models/think_dense_l17.f32")?;
    let v_dense_perp = load_f32("/Users/eris/Documents/Programming/Projects/inkling-engine/models/think_dense_perp_l17.f32")?;
    let eff_norm = vec_norm(&v_eff);
    let cos_ne = cos_sim(&v_nocopy, &v_eff);
    let cos_nd = cos_sim(&v_nocopy, &v_dense);

    let v_nocopy_n: Vec<f32> = v_nocopy
        .iter()
        .map(|&v| v * (eff_norm / nocopy_norm_raw.max(1e-6)))
        .collect();
    let proj_scale = cos_ne * eff_norm;
    let mut v_nocopy_perp: Vec<f32> = v_nocopy_n
        .iter()
        .zip(v_eff.iter())
        .map(|(&d, &e)| d - (proj_scale / eff_norm.max(1e-6)) * e)
        .collect();
    let np_norm = vec_norm(&v_nocopy_perp).max(1e-6);
    for x in &mut v_nocopy_perp {
        *x *= eff_norm / np_norm;
    }

    println!(
        "  [Harvested `v_nocopy_l17`] raw_norm={nocopy_norm_raw:.2} (normed to {eff_norm:.2}) | Cross-Pair Cos=+{nocopy_cross:.3} | cos(v_nocopy, v_eff)={cos_ne:+.3} | cos(v_nocopy, v_dense)={cos_nd:+.3}"
    );
    save_f32("/Users/eris/Documents/Programming/Projects/inkling-engine/models/think_nocopy_l17.f32", &v_nocopy_n)?;
    save_f32("/Users/eris/Documents/Programming/Projects/inkling-engine/models/think_nocopy_perp_l17.f32", &v_nocopy_perp)?;

    // 2. Harvest pure Report 5A `d_eff_em` & export top-32 normalized `[24 x 128]` F32 delta (`think_eff_exp_bias.f32`)!
    let eff_probs: [(&str, &str); 4] = [
        ("Given directed edges: A->B, A->C, B->D, C->D, C->E, D->F, E->F, F->G, B->H, H->I. Find all nodes at maximum finite shortest-path distance from A.",
         "Run BFS from A:\nDist 0: {A}\nDist 1: {B, C}\nDist 2: {D, E, H}\nDist 3: {F, I}\nDist 4: {G}\nNo outgoing edges from G. Max distance is 4, node G."),
        ("Write Python function `edit_distance(a: str, b: str) -> int` computing Levenshtein distance.",
         "Standard 1D rolling DP over lengths m, n. Initialize prev = list(range(n+1)). For i in 1..=m, curr = [i] + [0]*n; for j in 1..=n, if a[i-1]==b[j-1]: curr[j]=prev[j-1] else 1+min(prev[j], curr[j-1], prev[j-1]). Return prev[n]."),
        ("Write Python function `largest_rectangle(heights: list[int]) -> int` returning largest rectangle area in histogram.",
         "Use monotonic increasing stack of indices with sentinel 0 appended. While stack and heights[stack[-1]] > h: h_pop = heights[stack.pop()], left = stack[-1] if stack else -1, width = i - left - 1, best = max(best, h_pop * width). Return best."),
        ("How many integers from 1 to 120 are divisible by 2 or 3 but not 5?",
         "Multiples of 2: 60. Multiples of 3: 40. Multiples of 6: 20. Divisible by 2 or 3: 60+40-20 = 80. Among those, divisible by 5: mult of 10 (12) + mult of 15 (8) - mult of 30 (4) = 16. Answer: 80 - 16 = 64."),
    ];
    let mut d_eff_em = vec![0.0f32; N_PHYS * NEXP];
    for &(q, th) in &eff_probs {
        let mk = |eff: &str| -> (Vec<u32>, usize, usize) {
            let pre = format!(
                "<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>\
                 <|message_user|><|content_text|>{q}<|end_message|>\
                 <|message_model|><|content_thinking|>"
            );
            let mut full = tk.encode(&pre, true);
            let s0 = full.len();
            full.extend(tk.encode(th, false));
            let s1 = full.len();
            (full, s0, s1)
        };
        let (tlo, s0l, s1l) = mk("0.02");
        let (thi, s0h, s1h) = mk("0.50");
        let (_, e_lo) = harvest_l17_and_em(eng, &tlo, s0l, s1l);
        let (_, e_hi) = harvest_l17_and_em(eng, &thi, s0h, s1h);
        for i in 0..N_PHYS * NEXP {
            d_eff_em[i] += 0.25 * (e_hi[i] - e_lo[i]);
        }
    }
    let mut hi_eff: Vec<(usize, usize, f32)> = Vec::new();
    let mut lo_eff: Vec<(usize, usize, f32)> = Vec::new();
    for ip in 6..N_PHYS {
        for e in 0..NEXP {
            let d = d_eff_em[ip * NEXP + e];
            if d > 0.0 {
                hi_eff.push((ip, e, d));
            } else if d < 0.0 {
                lo_eff.push((ip, e, -d));
            }
        }
    }
    hi_eff.sort_by(|a, b| b.2.total_cmp(&a.2));
    lo_eff.sort_by(|a, b| b.2.total_cmp(&a.2));
    let max_hi = hi_eff.first().map_or(1.0, |x| x.2).max(1e-5);
    let max_lo = lo_eff.first().map_or(1.0, |x| x.2).max(1e-5);
    let mut eff_bias_delta = vec![0.0f32; N_PHYS * NEXP];
    for &(ip, e, sc) in hi_eff.iter().take(32) {
        eff_bias_delta[ip * NEXP + e] -= sc / max_hi;
    }
    for &(ip, e, sc) in lo_eff.iter().take(32) {
        eff_bias_delta[ip * NEXP + e] += sc / max_lo;
    }
    save_f32("/Users/eris/Documents/Programming/Projects/inkling-engine/models/think_eff_exp_bias.f32", &eff_bias_delta)?;
    println!("  [Saved `think_eff_exp_bias.f32`] top-32 Hi/Lo Effort-Expert delta (L06..L23, 12 KiB, 0.00 ms runtime!)");

    // 3. Targeted 4-task real trace canary on `WS3P-Mass` (graphwalks_2 + edit_distance + wildcard_match + Math_2)!
    let gw2_prompt = "Below is a directed graph given as edges `A -> B`:\n\nN49_5 -> N96_14\nN31_0 -> N41_13\nN76_8 -> N95_12\nN56_6 -> N31_0\nN42_9 -> N49_4\nN56_6 -> N95_12\nN65_2 -> N41_13\nN96_14 -> N83_11\nN12_16 -> N42_9\nN83_11 -> N44_1\nN41_13 -> N95_12\nN49_4 -> N95_12\nN65_2 -> N49_5\nN92_3 -> N56_6\nN32_15 -> N83_11\nN45_10 -> N49_5\nN83_11 -> N45_10\nN12_16 -> N76_8\nN44_1 -> N32_15\nN11_17 -> N49_5\nN95_12 -> N41_13\nN45_10 -> N32_15\nN96_14 -> N96_7\nN96_7 -> N11_17\nN42_9 -> N11_17\nN49_5 -> N41_13\n\nPerform Breadth-First Search (BFS) starting from `N31_0`. List ALL nodes whose shortest directed path distance from `N31_0` is EXACTLY 2. Be concise and end your response with a single line formatted strictly as:\nFINAL_NODES: node1, node2, ...\n(sorted alphabetically, or `NONE` if empty).";
    let eval_tasks: [(&str, &str, &str); 4] = [
        ("GW2", gw2_prompt, "FINAL_NODES: N95_12"),
        ("Edit", "Write a Python function `edit_distance(a: str, b: str) -> int` computing the exact Levenshtein edit distance (insert, delete, substitute = cost 1). Provide clean Python code in a ```python ... ``` block.", "def edit_distance"),
        ("Wild", "Write a Python function `is_match(s: str, p: str) -> bool` supporting `?` (matches any single char) and `*` (matches any sequence of 0 or more chars) over the entire string `s`. Must run in O(|s|*|p|) worst case. Provide clean Python code in a ```python ... ``` block.", "def is_match"),
        ("Math2", "How many integers from 1 to 200 are divisible by 4 or 6, but NOT by 12? Reply with ONLY the integer.", "51"),
    ];

    let m85 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 85, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let tk2 = VerifyMoeOpt { topk: 2, budget: 0, pin_k: 0, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let m70 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 70, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let m75 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };

    let setup_ws3p = |eng: &Engine, bias_scale: f32| {
        reset_exact(eng);
        eng.init_moe_down_q4_full(true, true, None, None, None);
        eng.verify_moe.set(m85);
        eng.per_stage_moe.set(Some([m85, tk2, m70, m75, m85]));
        if bias_scale.abs() >= 1e-6 {
            for ip in 6..N_PHYS {
                let mut cur = eng.read_pb_f32(eng.layers[ip].exp_bias, NEXP);
                for e in 0..NEXP {
                    cur[e] += bias_scale * eff_bias_delta[ip * NEXP + e];
                }
                eng.patch_pb_f32(eng.layers[ip].exp_bias, &cur);
            }
        }
    };

    let run_canary = |eng: &Engine, sc_think: f32| -> (usize, [usize; 4], usize, usize, bool, bool) {
        let mut per_th = [0usize; 4];
        let mut tot_th = 0usize;
        let mut tot_an = 0usize;
        let mut ok = 0usize;
        let mut gw_copied = false;
        let mut wild_bug = false;
        for (ti, &(nm, q, must_have)) in eval_tasks.iter().enumerate() {
            eng.reset();
            eng.think_steer_scales.set([0.0; 8]);
            let p_str = format!(
                "<|message_system|><|content_text|>Thinking effort level: 0.15<|end_message|>\
                 <|message_user|><|content_text|>{q}<|end_message|>\
                 <|message_model|><|content_thinking|>"
            );
            let p_toks = tk.encode(&p_str, true);
            let mut pos = 0usize;
            let mut cur_tok = 0u32;
            while pos < p_toks.len() {
                let ch = (p_toks.len() - pos).min(8);
                let (tk64, _) = eng.verify_tokens_dense(pos, &p_toks[pos..pos + ch], false);
                eng.commit_verify_dense(pos, ch);
                if pos + ch == p_toks.len() {
                    cur_tok = tk64[ch - 1].ids[0];
                }
                pos += ch;
            }
            let mut in_think = true;
            let mut n_th = 0usize;
            let mut n_an = 0usize;
            let mut th_toks = Vec::new();
            let mut ans_toks = Vec::new();
            for _ in 0..1024 {
                if cur_tok == tk.eos {
                    break;
                }
                if cur_tok == end_msg_id && in_think {
                    in_think = false;
                } else if cur_tok == text_id {
                    in_think = false;
                } else if in_think {
                    n_th += 1;
                    th_toks.push(cur_tok);
                } else if !tk.is_special(cur_tok) {
                    n_an += 1;
                    ans_toks.push(cur_tok);
                }
                let sc = if in_think { sc_think } else { 0.0 };
                eng.think_steer_scales.set([sc, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
                let (tk64, _) = eng.verify_tokens_dense(pos, &[cur_tok], false);
                eng.commit_verify_dense(pos, 1);
                pos += 1;
                cur_tok = tk64[0].ids[0];
            }
            eng.think_steer_scales.set([0.0; 8]);
            let th_bytes: Vec<u8> = th_toks.iter().flat_map(|&id| tk.decode_bytes(id)).collect();
            let th_str = String::from_utf8_lossy(&th_bytes);
            let ans_bytes: Vec<u8> = ans_toks.iter().flat_map(|&id| tk.decode_bytes(id)).collect();
            let ans_str = String::from_utf8_lossy(&ans_bytes);
            if nm == "GW2" {
                gw_copied = th_str.contains("N49_5 -> N96_14");
            }
            if nm == "Wild" {
                wild_bug = ans_str.contains("curr[0] = prev[0]")
                    || ans_str.contains("raise ValueError")
                    || !ans_str.contains("'*'");
            }
            if ans_str.contains(must_have) && !(nm == "Wild" && wild_bug) {
                ok += 1;
            }
            per_th[ti] = n_th;
            tot_th += n_th;
            tot_an += n_an;
        }
        (ok, per_th, tot_th, tot_an, gw_copied, wild_bug)
    };

    println!("\n  {:>38} | pass | GW2  Edit Wild Mth2 | ThinkTot (Delta) | Ans | GWcopy WildBug", "Config (WS3P-Mass @ eff=0.15)");
    println!("  {}", "-".repeat(108));

    setup_ws3p(eng, 0.0);
    let (ok0, p0, th0, an0, gc0, wb0) = run_canary(eng, 0.0);
    println!(
        "  {:>38} | {ok0}/4  | {:>4} {:>4} {:>4} {:>4} | {:>5} ( +0.0%) | {:>3} | {:<6} {}",
        "WS3P-Mass [unsteered]", p0[0], p0[1], p0[2], p0[3], th0, an0, gc0, wb0
    );

    let sweep: Vec<(&str, Option<&[f32]>, bool, f32, f32)> = vec![
        // Loop-safe L17-Coda ONLY (0.000% perturbation to recurrent passes 0/1/2!)
        ("L17-Coda  v_nocopy_perp a=1.5", Some(&v_nocopy_perp), false, 1.5, 0.0),
        ("L17-Coda  v_nocopy_perp a=2.5", Some(&v_nocopy_perp), false, 2.5, 0.0),
        ("L17-Coda  v_nocopy_perp a=3.5", Some(&v_nocopy_perp), false, 3.5, 0.0),
        ("L17-Coda  v_nocopy_perp a=5.0", Some(&v_nocopy_perp), false, 5.0, 0.0),
        ("L17-Coda  v_nocopy      a=2.5", Some(&v_nocopy_n),    false, 2.5, 0.0),
        ("L17-Coda  v_nocopy      a=3.5", Some(&v_nocopy_n),    false, 3.5, 0.0),
        ("L17-Coda  v_dense_perp  a=3.0", Some(&v_dense_perp),  false, 3.0, 0.0),
        ("L17-Coda  v_eff         a=3.0", Some(&v_eff),         false, 3.0, 0.0),
        ("L17-Coda  v_eff         a=4.0", Some(&v_eff),         false, 4.0, 0.0),
        // Gentle L17-AllPass (low alpha <= 1.2 so DP stays solid!)
        ("L17-AllP  v_nocopy_perp a=0.8", Some(&v_nocopy_perp), true,  0.8, 0.0),
        ("L17-AllP  v_nocopy_perp a=1.2", Some(&v_nocopy_perp), true,  1.2, 0.0),
        ("L17-AllP  v_nocopy      a=0.8", Some(&v_nocopy_n),    true,  0.8, 0.0),
        ("L17-AllP  v_nocopy      a=1.2", Some(&v_nocopy_n),    true,  1.2, 0.0),
        ("L17-AllP  v_dense_perp  a=1.0", Some(&v_dense_perp),  true,  1.0, 0.0),
        // PureEffBias (0.00 ms!) + Loop-Safe Combos!
        ("PureEffBias(k=32, s=0.6)",      None,                 false, 0.0, 0.6),
        ("PureEffBias(k=32, s=1.0)",      None,                 false, 0.0, 1.0),
        ("EffBias(0.6)+Coda(nocopy_p 3)", Some(&v_nocopy_perp), false, 3.0, 0.6),
        ("EffBias(0.6)+Coda(v_eff 3.0)",  Some(&v_eff),         false, 3.0, 0.6),
    ];

    for (lbl, vec_opt, all_p, alpha, bias_s) in sweep {
        setup_ws3p(eng, bias_s);
        if let Some(v) = vec_opt {
            eng.set_think_steer_l17_dir(Some(v), all_p);
        }
        let (ok, p, th, an, gc, wb) = run_canary(eng, alpha);
        let pct = 100.0 * (th as f64 - th0.max(1) as f64) / th0.max(1) as f64;
        println!(
            "  {lbl:>38} | {ok}/4  | {:>4} {:>4} {:>4} {:>4} | {:>5} ({pct:+5.1}%) | {:>3} | {:<6} {}",
            p[0], p[1], p[2], p[3], th, an, gc, wb
        );
    }

    reset_exact(eng);
    println!("\n  [DONE] diag-nocopy completed in {:.1}s!", t0.elapsed().as_secs_f64());
    Ok(())
}
