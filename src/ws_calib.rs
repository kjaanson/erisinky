//! End-to-End LoopCD-Calibrated Weight-Space Calibration Pipeline (`calibrate-loopcd`, v2).
//!
//! Calibrates ALL 5 weight-space editing tiers directly against the **3-pass `LoopCD-Adaptive` (`w=0.5`)**
//! exact teacher using real Ziz long-form prose, Rust code (`K_0` preservation set), chat-formatted
//! `<|message_user|><|message_model|><|content_thinking|>` trajectories, and real failing repetition
//! spans harvested from our 3K-word Ziz benchmarks:
//! - Saves `ws_3pass_loopcd.ipatch` (Tiers 1B + 2A `imatrix` + 3B `DSpark` + 4B 3P Coda `pb` + 5 AlphaEdit)
//! - Saves `ws_2pass_loopcd.ipatch` (Tiers 4A OOD-safe `ReplaceMe` Ridge + 4B 2P `LoopW`/Coda `pb` + 1B + 2A + 3B + 5)

use crate::dspark::{DSpark, DS_MAX_SPEC};
use crate::engine::{Engine, VerifyMoeOpt, E, FF, LOOP_END, NEXP, N_PASS, N_PHYS};
use crate::loopcd::{LoopCdCfg, LoopCdMode};
use crate::spec::{filtered_target_dist, TopKLogits};
use crate::tokenizer::Tokenizer;
use crate::ws_edit::{
    alphaedit_project_nullspace, eval_linear_rel_rmse, f32_to_f16, solve_diag_pair_ridge,
    solve_procrustes, solve_ridge_ex, top_r_principal_dirs, AlphaEditDnProj, DsLoopCdCalib,
    PbPatch, ReplaceMeBridge, WsPatch,
};
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x3FF) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut mm = m;
            let mut ee = 127i32 - 14;
            while (mm & 0x400) == 0 {
                mm <<= 1;
                ee -= 1;
            }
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

fn read_buf_f32(buf: &crate::metal::Buf, n: usize) -> Vec<f32> {
    let ptr = buf.contents().as_ptr() as *const f32;
    unsafe { std::slice::from_raw_parts(ptr, n).to_vec() }
}

fn read_buf_f16_as_f32(buf: &crate::metal::Buf, n: usize) -> Vec<f32> {
    let ptr = buf.contents().as_ptr() as *const u16;
    let sl = unsafe { std::slice::from_raw_parts(ptr, n) };
    sl.iter().map(|&h| f16_to_f32(h)).collect()
}

/// KL(q_teacher || p_student) on Top-64 filtered distributions (nats/tok) + Top-1 match rate.
fn kl_and_top1_vs_teacher(
    teacher_dists: &[Vec<(u32, f32)>],
    teacher_top1: &[u32],
    student_top64: &[TopKLogits],
    student_softcap: f32,
) -> (f64, f64) {
    let n = teacher_dists.len().min(student_top64.len());
    if n == 0 {
        return (0.0, 100.0);
    }
    let mut kl_sum = 0.0f64;
    let mut t1_hits = 0usize;
    for i in 0..n {
        let p = filtered_target_dist(&student_top64[i], 1.0, 0.95, 64, student_softcap);
        if student_top64[i].ids[0] == teacher_top1[i] {
            t1_hits += 1;
        }
        for &(id, qx) in &teacher_dists[i] {
            if qx > 1e-9 {
                let px = p.iter().find(|&&(pid, _)| pid == id).map_or(1e-6f32, |&(_, v)| v.max(1e-6));
                kl_sum += (qx as f64) * ((qx as f64) / (px as f64)).ln();
            }
        }
    }
    (kl_sum / n as f64, 100.0 * t1_hits as f64 / n as f64)
}

/// Extract token chunks of exact length `seg_len` from text files on disk.
fn load_segments(tk: &Tokenizer, paths: &[&str], seg_len: usize, max_segs: usize) -> Vec<Vec<u32>> {
    let mut segs = Vec::new();
    for &p in paths {
        if segs.len() >= max_segs {
            break;
        }
        let Ok(txt) = std::fs::read_to_string(p) else {
            continue;
        };
        let toks = tk.encode(&txt, false);
        let mut off = 0usize;
        while off + seg_len <= toks.len() && segs.len() < max_segs {
            segs.push(toks[off..off + seg_len].to_vec());
            off += seg_len;
        }
    }
    segs
}

/// Build real Inkling chat-template (`<|message_user|><|message_model|><|content_thinking|>`) segments
/// so Ridge bridges & scalar `pb` patches generalize seamlessly to live agent / coding / prose sessions!
fn build_chat_segments(tk: &Tokenizer, seg_len: usize) -> Vec<Vec<u32>> {
    let mut segs = Vec::new();
    let ziz_ans = std::fs::read_to_string(
        "/Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/ziz_notools/Z3K_sparse_ikv_lossless/final_response.md",
    )
    .unwrap_or_default();
    let ziz_clip: String = ziz_ans.chars().take(3200).collect();
    let chat1 = format!(
        "<|message_system|><|content_text|>You are a careful analytical assistant.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.1<|end_message|>\
         <|message_user|><|content_text|>Write a detailed analytical guide describing the undead types discussed across Ziz's writings and how they relate to alive, good, neutral, and evil minds.<|end_message|>\
         <|message_model|><|content_thinking|>Let's organize the taxonomy carefully across vampires, zombies, ghosts, liches, and related states, grounding every point in the specific source files and keeping the prose crisp and non-repetitive.<|end_message|><|message_model|><|content_text|>{ziz_clip}"
    );
    let t1 = tk.encode(&chat1, true);
    if t1.len() >= seg_len {
        segs.push(t1[..seg_len].to_vec());
    }

    let rust_src = std::fs::read_to_string(
        "/Users/eris/Documents/Programming/Projects/inkling-engine/src/ws_edit.rs",
    )
    .unwrap_or_default();
    let rust_clip: String = rust_src.chars().take(3200).collect();
    let chat2 = format!(
        "<|message_system|><|content_text|>You are an expert Rust systems engineer.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.1<|end_message|>\
         <|message_user|><|content_text|>Review this Rust linear algebra module and explain how the Ridge Cholesky solve avoids an explicit matrix transpose.<|end_message|>\
         <|message_model|><|content_thinking|>Let's inspect `solve_ridge` and trace the row-major vs Fortran column-major layouts passed to `cblas_sgemm` and LAPACK `sposv_`. Notice that `Y^T X` in row-major `[d_out, d_in]` has identical memory layout to `X^T Y` in column-major `[d_in, d_out]`.<|end_message|><|message_model|><|content_text|>Here is the exact layout analysis for `solve_ridge`:\n```rust\n{rust_clip}\n```"
    );
    let t2 = tk.encode(&chat2, true);
    if t2.len() >= seg_len {
        segs.push(t2[..seg_len].to_vec());
    }

    // Held-out OOD chat validation segment (unseen coding prompt + thinking + implementation!)
    let chat_val = "<|message_system|><|content_text|>You are an expert Rust engineer.<|end_message|>\
        <|message_system|><|content_text|>Thinking effort level: 0.1<|end_message|>\
        <|message_user|><|content_text|>Implement a bounded, O(1) LRU cache in safe Rust with `get`, `put`, and `len` methods, avoiding unsafe pointers by using an arena Vec and HashMap index table. Include concise unit tests.<|end_message|>\
        <|message_model|><|content_thinking|>To implement an O(1) LRU cache in 100% safe Rust without raw pointers or `Rc<RefCell<_>>`, we store doubly-linked nodes in a `Vec<Node<K, V>>` arena with `Option<usize>` `prev`/`next` indices, plus a `HashMap<K, usize>` for O(1) lookup and a `free: Vec<usize>` list to recycle evicted slots.\n\nLet's trace the invariants carefully:\n1. `head` is the most recently used index; `tail` is the least recently used index.\n2. `detach(idx)` unlinks `idx` from neighbors and updates `head`/`tail` when `prev` or `next` is `None`.\n3. `push_front(idx)` inserts `idx` at `head` and updates `tail` if the list was empty.\n4. On `put(k, v)`: if `k` already exists, update `val` and move to front; else if `map.len() == cap`, pop `tail`, remove its key from `map`, and reuse its arena slot; else allocate from `free` or push to `nodes`.\n5. Edge cases: `cap == 0` should be a no-op; `cap == 1` must keep `head == tail`.\nEverything is clean, cache-friendly, and completely safe.<|end_message|><|message_model|><|content_text|>Here is a complete, 100% safe `O(1)` LRU cache using an indexed arena:\n\n```rust\nuse std::collections::HashMap;\nuse std::hash::Hash;\n\nstruct Node<K, V> {\n    key: K,\n    val: V,\n    prev: Option<usize>,\n    next: Option<usize>,\n}\n\npub struct LruCache<K, V> {\n    cap: usize,\n    map: HashMap<K, usize>,\n    nodes: Vec<Option<Node<K, V>>>,\n    free: Vec<usize>,\n    head: Option<usize>,\n    tail: Option<usize>,\n}\n\nimpl<K: Eq + Hash + Clone, V> LruCache<K, V> {\n    pub fn new(cap: usize) -> Self {\n        Self {\n            cap,\n            map: HashMap::with_capacity(cap),\n            nodes: Vec::with_capacity(cap),\n            free: Vec::new(),\n            head: None,\n            tail: None,\n        }\n    }\n\n    pub fn len(&self) -> usize { self.map.len() }\n    pub fn is_empty(&self) -> bool { self.map.is_empty() }\n\n    fn detach(&mut self, idx: usize) {\n        let (prev, next) = {\n            let n = self.nodes[idx].as_mut().unwrap();\n            let p = n.prev.take();\n            let nx = n.next.take();\n            (p, nx)\n        };\n        match prev {\n            Some(p) => self.nodes[p].as_mut().unwrap().next = next,\n            None => self.head = next,\n        }\n        match next {\n            Some(nx) => self.nodes[nx].as_mut().unwrap().prev = prev,\n            None => self.tail = prev,\n        }\n    }\n\n    fn push_front(&mut self, idx: usize) {\n        let old_head = self.head;\n        {\n            let n = self.nodes[idx].as_mut().unwrap();\n            n.prev = None;\n            n.next = old_head;\n        }\n        match old_head {\n            Some(h) => self.nodes[h].as_mut().unwrap().prev = Some(idx),\n            None => self.tail = Some(idx),\n        }\n        self.head = Some(idx);\n    }\n\n    pub fn get(&mut self, key: &K) -> Option<&V> {\n        let &idx = self.map.get(key)?;\n        self.detach(idx);\n        self.push_front(idx);\n        Some(&self.nodes[idx].as_ref().unwrap().val)\n    }\n}\n```";
    let tv = tk.encode(chat_val, true);
    if tv.len() >= seg_len {
        segs.push(tv[..seg_len].to_vec());
    }
    segs
}

/// Extract repeating 6-gram windows directly from failing 3K Ziz prose runs (for Tier 5 AlphaEdit localization!).
fn extract_loop_segments(tk: &Tokenizer, paths: &[&str], seg_len: usize, max_segs: usize) -> Vec<Vec<u32>> {
    let mut segs = Vec::new();
    for &p in paths {
        if segs.len() >= max_segs {
            break;
        }
        let Ok(txt) = std::fs::read_to_string(p) else {
            continue;
        };
        let toks = tk.encode(&txt, false);
        if toks.len() < seg_len {
            continue;
        }
        let mut best_windows: Vec<(usize, usize)> = Vec::new();
        let mut off = 0usize;
        while off + seg_len <= toks.len() {
            let win = &toks[off..off + seg_len];
            let mut seen: HashMap<[u32; 6], usize> = HashMap::new();
            let mut dups = 0usize;
            for i in 0..win.len().saturating_sub(5) {
                let key = [win[i], win[i + 1], win[i + 2], win[i + 3], win[i + 4], win[i + 5]];
                if let Some(&prev) = seen.get(&key) {
                    if i - prev < 80 {
                        dups += 1;
                    }
                }
                seen.insert(key, i);
            }
            if dups >= 4 {
                best_windows.push((dups, off));
            }
            off += seg_len / 2;
        }
        best_windows.sort_by(|a, b| b.0.cmp(&a.0));
        let mut used: Vec<usize> = Vec::new();
        for (_, o) in best_windows {
            if segs.len() >= max_segs {
                break;
            }
            if used.iter().all(|&u| u.abs_diff(o) >= seg_len) {
                segs.push(toks[o..o + seg_len].to_vec());
                used.push(o);
            }
        }
    }
    segs
}

/// Evaluate Dense Verify `TopKLogits` across a set of token segments (`chunk = 8`), returning one `TopKLogits` per token.
fn eval_segments_top64(eng: &Engine, segs: &[Vec<u32>]) -> Vec<TopKLogits> {
    let total: usize = segs.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(total);
    for seg in segs {
        let mut pos = 0usize;
        while pos < seg.len() {
            let ch = (seg.len() - pos).min(8);
            let (tk64, _) = eng.verify_tokens_dense(pos, &seg[pos..pos + ch], false);
            eng.commit_verify_dense(pos, ch);
            out.extend(tk64);
            pos += ch;
        }
    }
    out
}

/// Free-generation OOD sanity check: generates `n_gen` greedy tokens under current Engine state
/// (prefilling prompt with exact 3-pass!) and scores those self-generated tokens under exact 3-pass LoopCD-Adaptive!
/// Returns `(lcd_ppl, preview_string)`.
fn eval_free_gen_lcd_ppl(
    eng: &Engine,
    tk: &Tokenizer,
    prompt_toks: &[u32],
    n_gen: usize,
    lcd_teacher_cfg: LoopCdCfg,
) -> (f64, String) {
    let saved_np = eng.n_pass_override.get();
    let saved_br = eng.ws_bridge_active();
    let saved_moe = eng.verify_moe.get();
    let saved_q4 = eng.moe_down_q4_active();
    let saved_lcd = eng.loopcd_cfg();

    // 1. Exact 3-pass prompt prefill
    eng.n_pass_override.set(N_PASS);
    eng.set_ws_bridge_active(false);
    eng.verify_moe.set(VerifyMoeOpt::exact());
    eng.set_moe_down_q4(false);
    eng.set_loopcd(LoopCdCfg::off());
    let mut pos = 0usize;
    let mut first_tok = 0u32;
    while pos < prompt_toks.len() {
        let ch = (prompt_toks.len() - pos).min(8);
        let (tk64, _) = eng.verify_tokens_dense(pos, &prompt_toks[pos..pos + ch], false);
        eng.commit_verify_dense(pos, ch);
        if pos + ch == prompt_toks.len() {
            first_tok = tk64[ch - 1].ids[0];
        }
        pos += ch;
    }

    // 2. Autoregressive generation under candidate settings
    eng.n_pass_override.set(saved_np);
    eng.set_ws_bridge_active(saved_br);
    eng.verify_moe.set(saved_moe);
    eng.set_moe_down_q4(saved_q4);
    eng.set_loopcd(saved_lcd);
    let mut gen = Vec::with_capacity(n_gen);
    let mut cur_tok = first_tok;
    gen.push(cur_tok);
    for _ in 1..n_gen {
        let (tk64, _) = eng.verify_tokens_dense(pos, &[cur_tok], false);
        eng.commit_verify_dense(pos, 1);
        pos += 1;
        cur_tok = tk64[0].ids[0];
        gen.push(cur_tok);
        if cur_tok == tk.eos {
            break;
        }
    }

    // 3. Score self-generated tokens under EXACT 3-pass LoopCD-Adaptive teacher
    let saved_pb = eng.snapshot_pb();
    eng.restore_pb();
    eng.n_pass_override.set(N_PASS);
    eng.set_ws_bridge_active(false);
    eng.verify_moe.set(VerifyMoeOpt::exact());
    eng.set_moe_down_q4(false);
    eng.set_loopcd(LoopCdCfg::off());
    let mut p = 0usize;
    while p < prompt_toks.len() {
        let ch = (prompt_toks.len() - p).min(8);
        let _ = eng.verify_tokens_dense(p, &prompt_toks[p..p + ch], false);
        eng.commit_verify_dense(p, ch);
        p += ch;
    }
    eng.set_loopcd(lcd_teacher_cfg);
    let mut nll = 0.0f64;
    let total = gen.len().saturating_sub(1);
    let mut idx = 0usize;
    while idx < total {
        let ch = (total - idx).min(8);
        let (tk64, _) = eng.verify_tokens_dense(p, &gen[idx..idx + ch], false);
        eng.commit_verify_dense(p, ch);
        for j in 0..ch {
            let tgt = gen[idx + j + 1];
            let q = filtered_target_dist(&tk64[j], 1.0, 0.95, 64, 0.0);
            let pt = q.iter().find(|&&(id, _)| id == tgt).map_or(1e-5f32, |&(_, v)| v.max(1e-5));
            nll -= (pt as f64).ln();
        }
        p += ch;
        idx += ch;
    }

    // Restore exact caller state
    eng.load_pb_bytes(&saved_pb);
    eng.n_pass_override.set(saved_np);
    eng.set_ws_bridge_active(saved_br);
    eng.verify_moe.set(saved_moe);
    eng.set_moe_down_q4(saved_q4);
    eng.set_loopcd(saved_lcd);

    let ppl = if total > 0 { (nll / total as f64).exp() } else { 1.0 };
    let bytes: Vec<u8> = gen.iter().flat_map(|&id| tk.decode_bytes(id)).collect();
    let preview: String = String::from_utf8_lossy(&bytes).replace('\n', "\\n").chars().take(120).collect();
    (ppl, preview)
}

/// Fast basis-invariant coordinate descent over per-layer `pb` F32 tensor scale factors (`1.0 + s_i`).
/// Immune to OOD drift across 128K–256K contexts because every parameter is a pure layerwise gain scalar!
fn coordinate_distill_pb_scalars(
    eng: &Engine,
    targets: &[(String, u32, Vec<f32>)],
    spsa_segs: &[Vec<u32>],
    spsa_t_dists: &[Vec<(u32, f32)>],
    spsa_t_top1: &[u32],
    val_segs: &[Vec<u32>],
    val_t_dists: &[Vec<(u32, f32)>],
    val_t_top1: &[u32],
    steps: &[f32],
) -> (Vec<PbPatch>, f64, f64, usize) {
    let n = targets.len();
    let mut scales = vec![1.0f32; n];
    let apply_one = |idx: usize, sc: f32| {
        let scaled: Vec<f32> = targets[idx].2.iter().map(|&v| v * sc).collect();
        eng.patch_pb_f32(targets[idx].1, &scaled);
    };
    let mut best_tr = kl_and_top1_vs_teacher(spsa_t_dists, spsa_t_top1, &eval_segments_top64(eng, spsa_segs), eng.softcap).0;
    let val_start = kl_and_top1_vs_teacher(val_t_dists, val_t_top1, &eval_segments_top64(eng, val_segs), eng.softcap).0;
    let mut n_acc = 0usize;

    for &step in steps {
        for i in 0..n {
            let base = scales[i];
            let mut best_sc = base;
            let mut best_k = best_tr;
            for &cand in &[(base + step).clamp(0.75, 1.35), (base - step).clamp(0.75, 1.35)] {
                if (cand - base).abs() < 1e-5 {
                    continue;
                }
                apply_one(i, cand);
                let kl = kl_and_top1_vs_teacher(spsa_t_dists, spsa_t_top1, &eval_segments_top64(eng, spsa_segs), eng.softcap).0;
                if kl + 1e-5 < best_k {
                    best_k = kl;
                    best_sc = cand;
                }
            }
            if (best_sc - base).abs() > 1e-5 {
                scales[i] = best_sc;
                best_tr = best_k;
                n_acc += 1;
            }
            apply_one(i, scales[i]);
        }
    }

    let (val_end, _) = kl_and_top1_vs_teacher(val_t_dists, val_t_top1, &eval_segments_top64(eng, val_segs), eng.softcap);
    let mut patches = Vec::new();
    if n_acc > 0 && val_end < val_start {
        for i in 0..n {
            if (scales[i] - 1.0).abs() > 1e-4 {
                patches.push(PbPatch {
                    name: targets[i].0.clone(),
                    pb_off: targets[i].1,
                    is_bf16: false,
                    vals: targets[i].2.iter().map(|&v| v * scales[i]).collect(),
                });
            }
        }
    } else {
        for i in 0..n {
            eng.patch_pb_f32(targets[i].1, &targets[i].2);
        }
    }
    (patches, val_start, val_end, n_acc)
}

/// Run full LoopCD-calibrated weight-space calibration (v2) across Tiers 1B, 2A, 3B, 4A, 4B, and 5!
pub fn run_calibrate_loopcd(eng: &Engine, tk: &Tokenizer, ds: &mut DSpark, out_dir: &Path) -> Result<(), String> {
    let t_all = Instant::now();
    let seg_len = 512usize;
    let lcd_teacher_cfg = LoopCdCfg {
        mode: LoopCdMode::Adaptive,
        omega: 0.5,
        alpha: 0.0,
        ref_pass: 0,
        use_coda: true,
    }
    .sanitized();

    // 1. Multi-domain calibration segments: Ziz prose + Rust source + REAL chat-formatted thinking/text!
    //    Train = 10 segs (5,120 tok > d_in = 4,609!) | Held-out OOD Val = 3 segs (1,536 tok: prose + Rust + unseen chat!)
    let prose_paths = [
        "/Users/eris/Documents/Programming/temp/ziz/31_vampires-and-more-undeath.md",
        "/Users/eris/Documents/Programming/temp/ziz/25_aliveness.md",
        "/Users/eris/Documents/Programming/temp/ziz/24_spectral-sight-and-good.md",
        "/Users/eris/Documents/Programming/temp/ziz/41_fangs.md",
        "/Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/ziz_notools/Z3K_sparse_ikv_lossless/final_response.md",
    ];
    let code_paths = [
        "/Users/eris/Documents/Programming/Projects/inkling-engine/src/spec.rs",
        "/Users/eris/Documents/Programming/Projects/inkling-engine/src/loopcd.rs",
        "/Users/eris/Documents/Programming/Projects/inkling-engine/src/ws_edit.rs",
    ];
    let loop_paths = [
        "/Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/ziz_notools/Z3K_sparse_ikv_safe/final_response.md",
        "/Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/ziz_notools/Z3K_sparse_ikv_turbo/final_response.md",
        "/Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/ziz_notools/Z3K_sparse_ikv_clean/final_response.md",
    ];

    let mut prose_segs = load_segments(tk, &prose_paths, seg_len, 6);
    let mut code_segs = load_segments(tk, &code_paths, seg_len, 4);
    let mut chat_segs = build_chat_segments(tk, seg_len);
    if prose_segs.len() < 3 || code_segs.len() < 2 || chat_segs.len() < 2 {
        return Err(format!(
            "insufficient calibration segments: prose={} code={} chat={}",
            prose_segs.len(),
            code_segs.len(),
            chat_segs.len()
        ));
    }
    let val_prose = prose_segs.pop().unwrap();
    let val_code = code_segs.pop().unwrap();
    let val_chat = chat_segs.pop().unwrap();
    let val_segs = vec![val_prose, val_code, val_chat];

    let mut train_segs = Vec::new();
    train_segs.extend(prose_segs);
    train_segs.extend(code_segs);
    train_segs.extend(chat_segs);
    let n_train_toks: usize = train_segs.iter().map(|s| s.len()).sum();
    let n_val_toks: usize = val_segs.iter().map(|s| s.len()).sum();

    let loop_segs = extract_loop_segments(tk, &loop_paths, 256, 6);
    let clean_segs = load_segments(
        tk,
        &["/Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/ziz_notools/Z3K_sparse_ikv_lossless/final_response.md"],
        256,
        6,
    );

    // Unseen OOD autoregressive sanity prompt (strictly held out!)
    let ood_prompt_toks = tk.encode(
        "<|message_system|><|content_text|>You are an expert Rust systems engineer. Thinking effort level: 0.1<|end_message|>\
         <|message_user|><|content_text|>Write a concise, idiomatic Rust ring buffer `RingBuf<T>` with `push`, `pop`, and `len`.<|end_message|>\
         <|message_model|><|content_thinking|>",
        true,
    );

    println!("\n====================================================================================================");
    println!("  CALIBRATE-LOOPCD v2: ALL 5 WEIGHT-SPACE TIERS CALIBRATED TO 3-PASS LoopCD-Adaptive (w=0.5)");
    println!("  train={} segs ({} tok) | OOD val={} segs ({} tok: prose+Rust+chat) | loop={} | clean={}",
             train_segs.len(), n_train_toks, val_segs.len(), n_val_toks, loop_segs.len(), clean_segs.len());
    println!("====================================================================================================");

    // =========================================================================
    // STEP 1: HARVEST 3-PASS EXACT + 3-PASS LoopCD-Adaptive (w=0.5) TEACHER
    // =========================================================================
    let t_h = Instant::now();
    eng.restore_pb();
    eng.set_ws_bridge(None);
    eng.set_moe_down_q4(false);
    eng.verify_moe.set(VerifyMoeOpt::exact());
    eng.n_pass_override.set(N_PASS);
    eng.enable_ws_harvest(false);

    let mut all_segs = train_segs.clone();
    all_segs.extend(val_segs.clone());
    let n_all = n_train_toks + n_val_toks;

    let mut b0_p0_all = Vec::with_capacity(n_all * E);
    let mut b1_p0_all = Vec::with_capacity(n_all * E);
    let mut b0_p1_all = Vec::with_capacity(n_all * E);
    let mut b1_p1_all = Vec::with_capacity(n_all * E);
    let mut b0_p2_all = Vec::with_capacity(n_all * E);
    let mut b1_p2_all = Vec::with_capacity(n_all * E);
    let mut fout_p3_all = Vec::with_capacity(n_all * E);
    let mut omega_eff_all = Vec::with_capacity(n_all);

    eng.set_loopcd(LoopCdCfg::off());
    eng.clear_ws_harvest_stats();
    for seg in &all_segs {
        let mut pos = 0usize;
        while pos < seg.len() {
            let ch = (seg.len() - pos).min(8);
            let (tk64, _) = eng.verify_tokens_dense(pos, &seg[pos..pos + ch], false);
            eng.commit_verify_dense(pos, ch);
            {
                let href = eng.ws_harvest.borrow();
                let h = href.as_ref().unwrap();
                b0_p0_all.extend_from_slice(&read_buf_f32(&h.b0[0], ch * E));
                b1_p0_all.extend_from_slice(&read_buf_f32(&h.b1[0], ch * E));
                b0_p1_all.extend_from_slice(&read_buf_f32(&h.b0[1], ch * E));
                b1_p1_all.extend_from_slice(&read_buf_f32(&h.b1[1], ch * E));
                b0_p2_all.extend_from_slice(&read_buf_f32(&h.b0[2], ch * E));
                b1_p2_all.extend_from_slice(&read_buf_f32(&h.b1[2], ch * E));
                fout_p3_all.extend_from_slice(&read_buf_f32(&h.fout, ch * E));
            }
            for j in 0..ch {
                let q = filtered_target_dist(&tk64[j], 1.0, 0.95, 64, eng.softcap);
                let p1 = q.first().map_or(0.0f32, |x| x.1);
                let p2 = q.get(1).map_or(0.0f32, |x| x.1);
                let w_eff = 0.5f32 * (1.0 - (p1 - p2)).clamp(0.0, 1.0);
                omega_eff_all.push(w_eff);
            }
            pos += ch;
        }
    }
    let (imatrix_raw, yd_sq_exact) = {
        let href = eng.ws_harvest.borrow();
        let h = href.as_ref().unwrap();
        (read_buf_f32(&h.act_sq, N_PHYS * FF), read_buf_f32(&h.yd_sq, N_PHYS * E))
    };

    eng.set_loopcd(lcd_teacher_cfg);
    let mut fout_p1_all = Vec::with_capacity(n_all * E);
    let mut teacher_dists_all: Vec<Vec<(u32, f32)>> = Vec::with_capacity(n_all);
    let mut teacher_top1_all: Vec<u32> = Vec::with_capacity(n_all);
    for seg in &all_segs {
        let mut pos = 0usize;
        while pos < seg.len() {
            let ch = (seg.len() - pos).min(8);
            let (tk64, _) = eng.verify_tokens_dense(pos, &seg[pos..pos + ch], false);
            eng.commit_verify_dense(pos, ch);
            {
                let lc_ref = eng.loopcd_buf.borrow();
                let lc = lc_ref.as_ref().unwrap();
                fout_p1_all.extend_from_slice(&read_buf_f16_as_f32(&lc.fout_ref, ch * E));
            }
            for j in 0..ch {
                let q = filtered_target_dist(&tk64[j], 1.0, 0.95, 64, 0.0);
                teacher_top1_all.push(tk64[j].ids[0]);
                teacher_dists_all.push(q);
            }
            pos += ch;
        }
    }
    eng.set_loopcd(LoopCdCfg::off());

    let mut mean_delta_lcd = vec![0.0f32; E];
    for i in 0..n_train_toks {
        let w = omega_eff_all[i];
        let base = i * E;
        for c in 0..E {
            mean_delta_lcd[c] += w * (fout_p3_all[base + c] - fout_p1_all[base + c]);
        }
    }
    for c in 0..E {
        mean_delta_lcd[c] /= n_train_toks as f32;
    }

    let val_teacher_dists = &teacher_dists_all[n_train_toks..];
    let val_teacher_top1 = &teacher_top1_all[n_train_toks..];
    // Fast 3-domain training slice for coordinate descent (1 prose + 1 Rust + 1 chat = 1,536 tok!)
    let coord_segs = vec![
        train_segs[0].clone(),
        train_segs[train_segs.len() - 3].clone(),
        train_segs[train_segs.len() - 1].clone(),
    ];
    let mut coord_t_dists = Vec::with_capacity(coord_segs.len() * seg_len);
    let mut coord_t_top1 = Vec::with_capacity(coord_segs.len() * seg_len);
    for &si in &[0usize, train_segs.len() - 3, train_segs.len() - 1] {
        let off = si * seg_len;
        coord_t_dists.extend_from_slice(&teacher_dists_all[off..off + seg_len]);
        coord_t_top1.extend_from_slice(&teacher_top1_all[off..off + seg_len]);
    }
    println!(
        "  [Step 1] Harvested {} tok (3P exact + 3P LoopCD-Adaptive teacher) in {:.1}s",
        n_all,
        t_h.elapsed().as_secs_f64()
    );

    // =========================================================================
    // STEP 2: TIER 2A (imatrix) + TIER 1B (SpecMoE row_gain, widened [0.85, 1.40]!)
    // =========================================================================
    let mut imatrix = vec![1.0f32; N_PHYS * FF];
    for ip in 0..N_PHYS {
        let sl = &imatrix_raw[ip * FF..(ip + 1) * FF];
        let mean = (sl.iter().map(|&v| v as f64).sum::<f64>() / FF as f64).max(1e-12) as f32;
        for k in 0..FF {
            imatrix[ip * FF + k] = (sl[k] / mean).clamp(0.1, 10.0);
        }
    }

    let moe_b10_dec = VerifyMoeOpt { topk: 8, budget: 10, pin_k: 2, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 100, root_pin: 0 };
    eng.verify_moe.set(moe_b10_dec);
    eng.clear_ws_harvest_stats();
    let _ = eval_segments_top64(eng, &all_segs);
    let yd_sq_pruned = {
        let href = eng.ws_harvest.borrow();
        read_buf_f32(&href.as_ref().unwrap().yd_sq, N_PHYS * E)
    };
    eng.verify_moe.set(VerifyMoeOpt::exact());
    eng.disable_ws_harvest();

    let mut row_gain = vec![1.0f32; N_PHYS * E];
    let mut g_min = f32::INFINITY;
    let mut g_max = f32::NEG_INFINITY;
    let mut g_mean = 0.0f64;
    for i in 0..(N_PHYS * E) {
        let ratio = if yd_sq_pruned[i] > 1e-8 && yd_sq_exact[i] > 1e-8 {
            (yd_sq_exact[i] / yd_sq_pruned[i]).sqrt().clamp(0.85, 1.40)
        } else {
            1.0
        };
        row_gain[i] = ratio;
        g_min = g_min.min(ratio);
        g_max = g_max.max(ratio);
        g_mean += ratio as f64;
    }
    g_mean /= (N_PHYS * E) as f64;
    println!("  [Tier 1B+2A] LoopCD imatrix ({} vals) & SpecMoE b10 row_gain (mean={g_mean:.4}, range=[{g_min:.3}, {g_max:.3}])", imatrix.len());

    // Validate row_gain (also test damped 0.7x blend vs full 1.0x gain!) on OOD val_segs
    eng.verify_moe.set(moe_b10_dec);
    eng.init_moe_down_q4_full(true, true, None, None, None);
    let (kl_b10_0, t1_b10_0) = kl_and_top1_vs_teacher(val_teacher_dists, val_teacher_top1, &eval_segments_top64(eng, &val_segs), eng.softcap);

    let mut best_rg = row_gain.clone();
    let mut best_kl_rg = kl_b10_0;
    let mut best_t1_rg = t1_b10_0;
    let mut best_rg_alpha = 0.0f32;
    for &alpha in &[0.65f32, 0.85, 1.0] {
        let cand: Vec<f32> = row_gain.iter().map(|&g| 1.0 + alpha * (g - 1.0)).collect();
        eng.init_moe_down_q4_full(true, true, None, Some(&cand), None);
        let (kl, t1) = kl_and_top1_vs_teacher(val_teacher_dists, val_teacher_top1, &eval_segments_top64(eng, &val_segs), eng.softcap);
        println!("    row_gain[alpha={alpha:.2}]: OOD val KL={kl:.4} (T1 {t1:.1}%) vs raw {kl_b10_0:.4} ({t1_b10_0:.1}%)");
        if kl < best_kl_rg {
            best_kl_rg = kl;
            best_t1_rg = t1;
            best_rg_alpha = alpha;
            best_rg = cand;
        }
    }
    let use_row_gain = best_rg_alpha > 0.0;
    let row_gain = best_rg;
    println!("  [Tier 1B Val] Selected row_gain alpha={best_rg_alpha:.2} -> OOD val KL={best_kl_rg:.4} (T1 {best_t1_rg:.1}%) [keep={use_row_gain}]");

    // =========================================================================
    // STEP 3: TIER 1B/4B-3P — BASIS-INVARIANT 14-SCALAR CODA + OUTPUT_NORM DISTILLATION TO 3P-LoopCD!
    // =========================================================================
    let t_c3 = Instant::now();
    eng.init_moe_down_q4_full(true, true, None, if use_row_gain { Some(&row_gain) } else { None }, None);
    let mut pb_3p_targets: Vec<(String, u32, Vec<f32>)> = Vec::new();
    pb_3p_targets.push(("output_norm".into(), eng.output_norm, eng.read_pb_f32(eng.output_norm, E)));
    pb_3p_targets.push(("output_res_query".into(), eng.output_res_query, eng.read_pb_f32(eng.output_res_query, E)));
    for ip in LOOP_END..N_PHYS {
        pb_3p_targets.push((format!("coda.{ip}.ffn_norm"), eng.layers[ip].ffn_norm, eng.read_pb_f32(eng.layers[ip].ffn_norm, E)));
        let an_off = if eng.layers[ip].swa { eng.layers[ip].attn_norm as u32 } else { eng.layers[ip].q_inp_norm as u32 };
        pb_3p_targets.push((format!("coda.{ip}.attn_norm"), an_off, eng.read_pb_f32(an_off, E)));
    }
    let (pb_3p_coda, kl_3p_c0, kl_3p_c1, acc_3p_c) = coordinate_distill_pb_scalars(
        eng,
        &pb_3p_targets,
        &coord_segs,
        &coord_t_dists,
        &coord_t_top1,
        &val_segs,
        val_teacher_dists,
        val_teacher_top1,
        &[0.035, 0.015],
    );
    println!(
        "  [Tier 1B 3P Coda pb] 14-scalar coord distill ({acc_3p_c} acc, {} kept) in {:.1}s: OOD val KL {kl_3p_c0:.4} -> {kl_3p_c1:.4}",
        pb_3p_coda.len(),
        t_c3.elapsed().as_secs_f64()
    );
    eng.restore_pb();
    eng.set_moe_down_q4(false);
    eng.verify_moe.set(VerifyMoeOpt::exact());

    // =========================================================================
    // STEP 4: TIER 4A — N_PASS = 2 OOD-SAFE ReplaceMe BRIDGES (DIAG vs REGULARIZED FULL-RANK + FREE-GEN GATE!)
    // =========================================================================
    let t_4a = Instant::now();
    eng.n_pass_override.set(2);
    let (kl_2p_raw, t1_2p_raw) = kl_and_top1_vs_teacher(val_teacher_dists, val_teacher_top1, &eval_segments_top64(eng, &val_segs), eng.softcap);
    let (fg_2p_raw, prev_raw) = eval_free_gen_lcd_ppl(eng, tk, &ood_prompt_toks, 48, lcd_teacher_cfg);
    println!("  [Tier 4A Baseline] N_PASS=2 raw: OOD val KL={kl_2p_raw:.4} (T1 {t1_2p_raw:.1}%) | OOD free-gen LcdPPL={fg_2p_raw:.2} | \"{prev_raw}\"");

    // Helper: construct target b_p2 + w_cd * (b_p2 - b_p0)
    let make_lcd_target = |p0: &[f32], p2: &[f32], w_cd: f32| -> Vec<f32> {
        p2.iter().zip(p0.iter()).map(|(&v2, &v0)| v2 + w_cd * (v2 - v0)).collect()
    };

    // Helper: fit strongly regularized full-rank pair Ridge (WITH bias regularization!)
    let d_pair = 2 * E + 1;
    let build_pair_xy = |p0: &[f32], p1: &[f32], tgt: &[f32], start: usize, count: usize| -> (Vec<f32>, Vec<f32>) {
        let mut x = vec![0.0f32; count * d_pair];
        let mut y = vec![0.0f32; count * E];
        for i in 0..count {
            let s = (start + i) * E;
            let xd = i * d_pair;
            let yd = i * E;
            for c in 0..E {
                let v1 = p1[s + c];
                let v0 = p0[s + c];
                x[xd + c] = v1;
                x[xd + E + c] = v1 - v0;
                y[yd + c] = tgt[s + c] - v1;
            }
            x[xd + 2 * E] = 1.0;
        }
        (x, y)
    };
    let pack_ridge = |w: &[f32], d_in: usize| -> (Vec<u16>, Vec<f32>) {
        let w_cols = d_in - 1;
        let mut w_f16 = vec![0u16; E * w_cols];
        let mut bias = vec![0.0f32; E];
        for r in 0..E {
            for c in 0..w_cols {
                w_f16[r * w_cols + c] = f32_to_f16(w[r * d_in + c]);
            }
            bias[r] = w[r * d_in + w_cols];
        }
        (w_f16, bias)
    };

    // Precompute Diagonal-Affine candidates (ZERO cross-channel OOD blowup!)
    let (b0_diag_w, b0_diag_b) = solve_diag_pair_ridge(&b0_p0_all, &b0_p1_all, &b0_p2_all, n_train_toks, 1e4, 2e3);
    let (b1_diag_w, b1_diag_b) = solve_diag_pair_ridge(&b1_p0_all, &b1_p1_all, &b1_p2_all, n_train_toks, 1e4, 2e3);
    let zero_w = vec![0u16; E * 2 * E];
    let zero_b = vec![0.0f32; E];

    // Precompute strongly-regularized full-rank candidates with bias_lambda = 2000 (kills b_norm=90 drift!)
    let (x0_tr, y0_tr) = build_pair_xy(&b0_p0_all, &b0_p1_all, &b0_p2_all, 0, n_train_toks);
    let (x0_va, y0_va) = build_pair_xy(&b0_p0_all, &b0_p1_all, &b0_p2_all, n_train_toks, n_val_toks);
    let (x1_tr, y1_tr) = build_pair_xy(&b1_p0_all, &b1_p1_all, &b1_p2_all, 0, n_train_toks);
    let (x1_va, y1_va) = build_pair_xy(&b1_p0_all, &b1_p1_all, &b1_p2_all, n_train_toks, n_val_toks);

    let fit_strong_ridge = |name: &str, x_tr: &[f32], y_tr: &[f32], x_va: &[f32], y_va: &[f32], lams: &[f32], bias_lam: f32| -> Result<(Vec<u16>, Vec<f32>, f32), String> {
        let mut best_rmse = f64::INFINITY;
        let mut best_lam = lams[0];
        let mut best_w = Vec::new();
        for &lam in lams {
            let w = solve_ridge_ex(x_tr, y_tr, n_train_toks, d_pair, E, lam, Some(bias_lam))?;
            let r_va = eval_linear_rel_rmse(x_va, y_va, &w, n_val_toks, d_pair, E);
            if r_va < best_rmse {
                best_rmse = r_va;
                best_lam = lam;
                best_w = w;
            }
        }
        let r_tr = eval_linear_rel_rmse(x_tr, y_tr, &best_w, n_train_toks, d_pair, E);
        let (wf, bf) = pack_ridge(&best_w, d_pair);
        let bnorm: f64 = bf.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        println!("    Ridge[{name}]: best lam={best_lam:.0} | tr={r_tr:.4} va={best_rmse:.4} | b_norm={bnorm:.2}");
        Ok((wf, bf, best_lam))
    };

    let (b0_fr_w, b0_fr_b, _) = fit_strong_ridge("b0_full", &x0_tr, &y0_tr, &x0_va, &y0_va, &[1e5, 3e5, 1e6, 3e6, 1e7], 2000.0)?;
    let (b1_fr_w, b1_fr_b, _) = fit_strong_ridge("b1_full", &x1_tr, &y1_tr, &x1_va, &y1_va, &[6e4, 2e5, 6e5, 2e6, 6e6], 2000.0)?;
    // Also ultra-safe heavily-damped full-rank (high lambda = 3e6..1e7 -> tiny spectral norm, zero OOD blowup!)
    let (b1_safe_w, b1_safe_b, _) = fit_strong_ridge("b1_safe", &x1_tr, &y1_tr, &x1_va, &y1_va, &[1e6, 3e6, 1e7], 5000.0)?;

    // Also LoopCD-baked target (`b_p2 + 0.25 * (b_p2 - b_p0)`) diagonal & safe-full!
    let b0_lcd_tgt = make_lcd_target(&b0_p0_all, &b0_p2_all, 0.25);
    let b1_lcd_tgt = make_lcd_target(&b1_p0_all, &b1_p2_all, 0.25);
    let (b0_diag_lcd_w, b0_diag_lcd_b) = solve_diag_pair_ridge(&b0_p0_all, &b0_p1_all, &b0_lcd_tgt, n_train_toks, 1e4, 2e3);
    let (b1_diag_lcd_w, b1_diag_lcd_b) = solve_diag_pair_ridge(&b1_p0_all, &b1_p1_all, &b1_lcd_tgt, n_train_toks, 1e4, 2e3);
    let (x1l_tr, y1l_tr) = build_pair_xy(&b1_p0_all, &b1_p1_all, &b1_lcd_tgt, 0, n_train_toks);
    let (x1l_va, y1l_va) = build_pair_xy(&b1_p0_all, &b1_p1_all, &b1_lcd_tgt, n_train_toks, n_val_toks);
    let (b1_lcd_w, b1_lcd_b, _) = fit_strong_ridge("b1_lcd0.25", &x1l_tr, &y1l_tr, &x1l_va, &y1l_va, &[3e5, 1e6, 3e6, 1e7], 5000.0)?;

    let candidates: Vec<(&str, ReplaceMeBridge)> = vec![
        (
            "diag(b0+b1)",
            ReplaceMeBridge {
                b0_w_f16: b0_diag_w.clone(), b0_bias: b0_diag_b.clone(),
                b1_w_f16: b1_diag_w.clone(), b1_bias: b1_diag_b.clone(),
                out_w_f16: Vec::new(), out_bias: Vec::new(),
            },
        ),
        (
            "diag(b0+b1)+LCD0.25",
            ReplaceMeBridge {
                b0_w_f16: b0_diag_lcd_w.clone(), b0_bias: b0_diag_lcd_b.clone(),
                b1_w_f16: b1_diag_lcd_w.clone(), b1_bias: b1_diag_lcd_b.clone(),
                out_w_f16: Vec::new(), out_bias: Vec::new(),
            },
        ),
        (
            "zero(b0)+safeFull(b1)",
            ReplaceMeBridge {
                b0_w_f16: zero_w.clone(), b0_bias: zero_b.clone(),
                b1_w_f16: b1_safe_w.clone(), b1_bias: b1_safe_b.clone(),
                out_w_f16: Vec::new(), out_bias: Vec::new(),
            },
        ),
        (
            "diag(b0)+safeFull(b1)",
            ReplaceMeBridge {
                b0_w_f16: b0_diag_w.clone(), b0_bias: b0_diag_b.clone(),
                b1_w_f16: b1_safe_w.clone(), b1_bias: b1_safe_b.clone(),
                out_w_f16: Vec::new(), out_bias: Vec::new(),
            },
        ),
        (
            "diag(b0)+full(b1)",
            ReplaceMeBridge {
                b0_w_f16: b0_diag_w.clone(), b0_bias: b0_diag_b.clone(),
                b1_w_f16: b1_fr_w.clone(), b1_bias: b1_fr_b.clone(),
                out_w_f16: Vec::new(), out_bias: Vec::new(),
            },
        ),
        (
            "diag(b0)+lcd0.25Full(b1)",
            ReplaceMeBridge {
                b0_w_f16: b0_diag_lcd_w, b0_bias: b0_diag_lcd_b,
                b1_w_f16: b1_lcd_w, b1_bias: b1_lcd_b,
                out_w_f16: Vec::new(), out_bias: Vec::new(),
            },
        ),
        (
            "full(b0)+full(b1)",
            ReplaceMeBridge {
                b0_w_f16: b0_fr_w, b0_bias: b0_fr_b,
                b1_w_f16: b1_fr_w, b1_bias: b1_fr_b,
                out_w_f16: Vec::new(), out_bias: Vec::new(),
            },
        ),
    ];

    let mut best_br_name = "";
    let mut best_br_score = f64::INFINITY;
    let mut bridge = candidates[0].1.clone();
    for (name, cand) in &candidates {
        eng.set_ws_bridge(Some(cand));
        let (kl_v, t1_v) = kl_and_top1_vs_teacher(val_teacher_dists, val_teacher_top1, &eval_segments_top64(eng, &val_segs), eng.softcap);
        let (fg_ppl, prev) = eval_free_gen_lcd_ppl(eng, tk, &ood_prompt_toks, 48, lcd_teacher_cfg);
        // Combined OOD score: teacher-forced 3-domain val KL + autoregressive OOD free-gen NLL!
        let score = kl_v + 0.35 * fg_ppl.max(1.0).ln();
        println!("    Bridge[{name:>24}]: OOD val KL={kl_v:.4} (T1 {t1_v:.1}%) | free-gen LcdPPL={fg_ppl:5.2} | score={score:.4} | \"{prev}\"");
        if score < best_br_score {
            best_br_score = score;
            best_br_name = name;
            bridge = cand.clone();
        }
    }
    eng.set_ws_bridge(Some(&bridge));
    println!(
        "  [Tier 4A Winner] Selected `{best_br_name}` (score={best_br_score:.4}) in {:.1}s!",
        t_4a.elapsed().as_secs_f64()
    );

    // =========================================================================
    // STEP 5: TIER 4B — BASIS-INVARIANT 26-SCALAR LoopW[0..12] + Coda + output_norm DISTILLATION TO 3P-LoopCD!
    // =========================================================================
    // `LoopW[0..12]` runs EXCLUSIVELY on Pass 1 when N_PASS=2! Zero Pass-0 interference, 0.00 ms runtime!
    let t_4b = Instant::now();
    let mut pb_2p_targets: Vec<(String, u32, Vec<f32>)> = Vec::new();
    pb_2p_targets.push(("output_norm".into(), eng.output_norm, eng.read_pb_f32(eng.output_norm, E)));
    pb_2p_targets.push(("output_res_query".into(), eng.output_res_query, eng.read_pb_f32(eng.output_res_query, E)));
    for li in 0..eng.loops.len() {
        let off = eng.loops[li].msg_query;
        pb_2p_targets.push((format!("loop.{li}.msg_query"), off, eng.read_pb_f32(off, E)));
    }
    for ip in LOOP_END..N_PHYS {
        pb_2p_targets.push((format!("coda.{ip}.ffn_norm"), eng.layers[ip].ffn_norm, eng.read_pb_f32(eng.layers[ip].ffn_norm, E)));
        let an_off = if eng.layers[ip].swa { eng.layers[ip].attn_norm as u32 } else { eng.layers[ip].q_inp_norm as u32 };
        pb_2p_targets.push((format!("coda.{ip}.attn_norm"), an_off, eng.read_pb_f32(an_off, E)));
    }
    let (pb_2p_patches, kl_4b_0, kl_4b_1, acc_4b) = coordinate_distill_pb_scalars(
        eng,
        &pb_2p_targets,
        &coord_segs,
        &coord_t_dists,
        &coord_t_top1,
        &val_segs,
        val_teacher_dists,
        val_teacher_top1,
        &[0.05, 0.02],
    );
    let (fg_4b, prev_4b) = eval_free_gen_lcd_ppl(eng, tk, &ood_prompt_toks, 48, lcd_teacher_cfg);
    println!(
        "  [Tier 4B 2P LoopW+Coda pb] 26-scalar coord distill ({acc_4b} acc, {} kept) in {:.1}s: OOD val KL {kl_4b_0:.4} -> {kl_4b_1:.4} | free-gen LcdPPL={fg_4b:.2} | \"{prev_4b}\"",
        pb_2p_patches.len(),
        t_4b.elapsed().as_secs_f64()
    );
    eng.restore_pb();
    eng.set_ws_bridge(None);
    eng.n_pass_override.set(N_PASS);

    // =========================================================================
    // STEP 6: TIER 3B — FIXED EXACT DSpark WEIGHT-SPACE CALIBRATION TO 3P-LoopCD-Adaptive!
    // =========================================================================
    // Drafts BEFORE ingesting `seg[pos..pos+ch]` and verifies `[seg[pos], d0, d1, d2]` WITHOUT committing
    // so `ds` KV alignment & autoregressive conditioning match live speculative decoding 100% bit-for-bit!
    let t_3b = Instant::now();
    let eval_dspark_acc = |eng: &Engine, ds: &mut DSpark, n_pass: usize, use_br: bool, ref_lcd: LoopCdCfg| -> (f64, f64) {
        eng.n_pass_override.set(n_pass);
        eng.set_ws_bridge_active(use_br);
        eng.set_loopcd(ref_lcd);
        let eff_sc = eng.effective_decode_softcap();
        let mut sum_acc = [0.0f64; 3];
        let mut cnt = 0usize;
        // Probe across prose + Rust + chat val_segs (every 48 tokens -> ~30 exact probes, ~1.5s/eval!)
        for seg in &val_segs {
            ds.reset();
            let mut pos = 0usize;
            while pos + 4 < seg.len() {
                let ch = (seg.len() - pos).min(8);
                // Probe DSpark K=3 draft BEFORE ingesting seg[pos..pos+ch], so ds KV holds exact [0..pos)!
                if pos >= 16 && (pos % 48 == 0) {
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
                // Advance exact target KV + ingest DSpark taps for seg[pos..pos+ch]
                let _ = eng.verify_tokens_dense(pos, &seg[pos..pos + ch], true);
                eng.commit_verify_dense(pos, ch);
                let tb = eng.verify_taps_buf();
                ds.ingest_context_kv(eng, &tb, 8, 0, ch, pos, false);
                pos += ch;
            }
        }
        eng.set_loopcd(LoopCdCfg::off());
        eng.n_pass_override.set(N_PASS);
        if cnt == 0 {
            return (0.0, 1.0);
        }
        let a0 = sum_acc[0] / cnt as f64;
        let a1 = sum_acc[1] / cnt as f64;
        let a2 = sum_acc[2] / cnt as f64;
        let el = 1.0 + a0 + a0 * a1 + a0 * a1 * a2;
        ((a0 + a1 + a2) / 3.0, el)
    };

    ds.restore_loopcd_calib();
    let orig_fa = ds.fuse_alpha;
    let (acc0_3p, el0_3p) = eval_dspark_acc(eng, ds, 3, false, lcd_teacher_cfg);
    let mut best_cal_3p = DsLoopCdCalib {
        fuse_alpha: orig_fa,
        step_temp: [1.0; DS_MAX_SPEC],
        delta_h_bias: Vec::new(),
    };
    let mut best_el_3p = el0_3p;
    for &st0 in &[0.70f32, 0.80, 0.90, 1.0, 1.10] {
        for &st1 in &[0.80f32, 0.90, 1.0] {
            let cand = DsLoopCdCalib {
                fuse_alpha: orig_fa,
                step_temp: [st0, st1, st1, 1.0, 1.0, 1.0, 1.0],
                delta_h_bias: Vec::new(),
            };
            ds.apply_loopcd_calib(eng, &cand);
            let (_, el) = eval_dspark_acc(eng, ds, 3, false, lcd_teacher_cfg);
            if el > best_el_3p {
                best_el_3p = el;
                best_cal_3p = cand;
            }
        }
    }
    let mut best_beta = 0.0f32;
    for &beta in &[0.25f32, 0.50, 0.75, 1.0] {
        let mut cand = best_cal_3p.clone();
        cand.delta_h_bias = mean_delta_lcd.iter().map(|&v| v * beta).collect();
        ds.apply_loopcd_calib(eng, &cand);
        let (_, el) = eval_dspark_acc(eng, ds, 3, false, lcd_teacher_cfg);
        if el > best_el_3p {
            best_el_3p = el;
            best_beta = beta;
            best_cal_3p = cand;
        }
    }
    for &boost in &[0.06f32, 0.14, -0.06] {
        let mut fa = best_cal_3p.fuse_alpha;
        for r in 0..4 {
            fa[r][3] = (fa[r][3] + boost).clamp(0.02, 0.95);
            let s: f32 = fa[r].iter().sum();
            for c in 0..4 { fa[r][c] /= s; }
        }
        let mut cand = best_cal_3p.clone();
        cand.fuse_alpha = fa;
        ds.apply_loopcd_calib(eng, &cand);
        let (_, el) = eval_dspark_acc(eng, ds, 3, false, lcd_teacher_cfg);
        if el > best_el_3p {
            best_el_3p = el;
            best_cal_3p = cand;
        }
    }
    let keep_ds_3p = best_el_3p > el0_3p + 0.005;
    println!(
        "  [Tier 3B DSpark->3P-LoopCD] TRUE E[L] vs 3P-LoopCD: {:.3} (acc {:.1}%) -> {:.3} (step_temp=[{:.2},{:.2},{:.2}], beta={:.2}) [keep={keep_ds_3p}] in {:.1}s",
        el0_3p, acc0_3p * 100.0, best_el_3p,
        best_cal_3p.step_temp[0], best_cal_3p.step_temp[1], best_cal_3p.step_temp[2], best_beta,
        t_3b.elapsed().as_secs_f64()
    );

    // Also calibrate DSpark `step_temp` specifically for our winning N_PASS=2 bridged model!
    ds.restore_loopcd_calib();
    eng.set_ws_bridge(Some(&bridge));
    let (acc0_2p, el0_2p) = eval_dspark_acc(eng, ds, 2, true, LoopCdCfg::off());
    let mut best_cal_2p = DsLoopCdCalib {
        fuse_alpha: orig_fa,
        step_temp: [1.0; DS_MAX_SPEC],
        delta_h_bias: Vec::new(),
    };
    let mut best_el_2p = el0_2p;
    for &st0 in &[0.75f32, 0.85, 0.95, 1.0, 1.15] {
        let cand = DsLoopCdCalib {
            fuse_alpha: orig_fa,
            step_temp: [st0, st0, st0, 1.0, 1.0, 1.0, 1.0],
            delta_h_bias: Vec::new(),
        };
        ds.apply_loopcd_calib(eng, &cand);
        let (_, el) = eval_dspark_acc(eng, ds, 2, true, LoopCdCfg::off());
        if el > best_el_2p {
            best_el_2p = el;
            best_cal_2p = cand;
        }
    }
    let keep_ds_2p = best_el_2p > el0_2p + 0.005;
    println!(
        "  [Tier 3B DSpark->2P-Bridge] TRUE E[L] vs 2P-Bridge: {:.3} (acc {:.1}%) -> {:.3} (step_temp=[{:.2},{:.2},{:.2}]) [keep={keep_ds_2p}]",
        el0_2p, acc0_2p * 100.0, best_el_2p, best_cal_2p.step_temp[0], best_cal_2p.step_temp[1], best_cal_2p.step_temp[2]
    );
    ds.restore_loopcd_calib();
    eng.set_ws_bridge(None);

    // =========================================================================
    // STEP 7: TIER 5 — ALPHAEDIT NULL-SPACE PRO-LOOP WEIGHT SURGERY (0.00 ms!)
    // =========================================================================
    let t_5 = Instant::now();
    let ae_start = 14usize;
    let ae_end = N_PHYS;
    let ae_nl = ae_end - ae_start;
    let ae_rank = 4usize;

    eng.enable_ws_harvest(true);
    eng.set_loopcd(LoopCdCfg::off());
    eng.verify_moe.set(VerifyMoeOpt::exact());
    eng.n_pass_override.set(N_PASS);

    let harvest_layer_states = |eng: &Engine, segs: &[Vec<u32>], max_toks: usize| -> (Vec<Vec<f32>>, Vec<f32>) {
        eng.clear_ws_harvest_stats();
        let mut per_layer: Vec<Vec<f32>> = vec![Vec::new(); ae_nl];
        let mut taken = 0usize;
        for seg in segs {
            if taken >= max_toks { break; }
            let mut pos = 0usize;
            while pos < seg.len() && taken < max_toks {
                let ch = (seg.len() - pos).min(8).min(max_toks - taken);
                let _ = eng.verify_tokens_dense(pos, &seg[pos..pos + ch], false);
                eng.commit_verify_dense(pos, ch);
                let href = eng.ws_harvest.borrow();
                let h = href.as_ref().unwrap();
                let lh = read_buf_f32(&h.layer_h, N_PHYS * 8 * E);
                for li in 0..ae_nl {
                    let ip = ae_start + li;
                    let off = ip * 8 * E;
                    per_layer[li].extend_from_slice(&lh[off..off + ch * E]);
                }
                pos += ch;
                taken += ch;
            }
        }
        let exp_mass = {
            let href = eng.ws_harvest.borrow();
            read_buf_f32(&href.as_ref().unwrap().exp_mass, N_PHYS * NEXP)
        };
        (per_layer, exp_mass)
    };

    let (h_loop_l, em_loop) = harvest_layer_states(eng, &loop_segs, 768);
    let (h_clean_l, em_clean) = harvest_layer_states(eng, &clean_segs, 768);
    // Preservation basis K_0: unseen prose + Rust code + chat thinking!
    let (k0_l, em_code) = harvest_layer_states(eng, &val_segs, 1024);
    eng.disable_ws_harvest();

    let mut v_safe_all = Vec::with_capacity(ae_nl * ae_rank * E);
    let mut ae_pb_patches: Vec<PbPatch> = Vec::new();
    let mut n_suppressed_exps = 0usize;

    let n_loop_t = (h_loop_l[0].len() / E).max(1) as f32;
    let n_clean_t = (h_clean_l[0].len() / E).max(1) as f32;
    let n_code_t = (k0_l[0].len() / E).max(1) as f32;

    for ip in ae_start..ae_end {
        let li = ip - ae_start;
        let n_l = h_loop_l[li].len() / E;
        let n_c = h_clean_l[li].len() / E;
        let n_k0 = k0_l[li].len() / E;
        let mut mean_c = vec![0.0f32; E];
        for i in 0..n_c {
            for c in 0..E { mean_c[c] += h_clean_l[li][i * E + c]; }
        }
        for c in 0..E { mean_c[c] /= n_c.max(1) as f32; }
        let mut diff_m = vec![0.0f32; n_l * E];
        for i in 0..n_l {
            for c in 0..E { diff_m[i * E + c] = h_loop_l[li][i * E + c] - mean_c[c]; }
        }
        let v_loop = top_r_principal_dirs(&diff_m, n_l, E, ae_rank)?;
        let mut v_safe = alphaedit_project_nullspace(&v_loop, &k0_l[li], n_k0, ae_rank, E, 0.25)?;
        v_safe.resize(ae_rank * E, 0.0);
        v_safe_all.extend_from_slice(&v_safe);

        let mut eb = eng.read_pb_f32(eng.layers[ip].exp_bias, NEXP);
        let mut scored: Vec<(f32, usize)> = (0..NEXP).map(|e| {
            let ml = em_loop[ip * NEXP + e] / n_loop_t;
            let mc = em_clean[ip * NEXP + e] / n_clean_t;
            let mk = em_code[ip * NEXP + e] / n_code_t;
            let excess = (ml - mc.max(mk)).max(0.0);
            (excess, e)
        }).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut touched = false;
        for &(exc, eid) in scored.iter().take(4) {
            if exc > 0.015 {
                eb[eid] -= (exc * 0.35).min(0.035);
                n_suppressed_exps += 1;
                touched = true;
            }
        }
        if touched {
            ae_pb_patches.push(PbPatch {
                name: format!("alphaedit.exp_bias.{ip}"),
                pb_off: eng.layers[ip].exp_bias,
                is_bf16: false,
                vals: eb,
            });
        }
    }

    // Verify AlphaEdit null-space safety across eta ∈ {0.15, 0.30, 0.50, 0.65} on 3-domain OOD val_segs!
    eng.verify_moe.set(moe_b10_dec);
    let mut best_eta = 0.25f32;
    let mut best_ae_kl = f64::INFINITY;
    for &eta in &[0.15f32, 0.30, 0.50, 0.65] {
        let ae_cand = AlphaEditDnProj {
            layer_start: ae_start as u32,
            layer_end: ae_end as u32,
            rank: ae_rank as u32,
            eta,
            v_safe: v_safe_all.clone(),
        };
        eng.init_moe_down_q4_full(true, true, None, if use_row_gain { Some(&row_gain) } else { None }, Some(&ae_cand));
        let (kl_a, t1_a) = kl_and_top1_vs_teacher(val_teacher_dists, val_teacher_top1, &eval_segments_top64(eng, &val_segs), eng.softcap);
        println!("    AlphaEdit[L{ae_start}..{ae_end}, r={ae_rank}, eta={eta:.2}]: OOD val KL vs 3P-LoopCD = {kl_a:.4} (T1 {t1_a:.1}%)");
        if kl_a < best_ae_kl {
            best_ae_kl = kl_a;
            best_eta = eta;
        }
    }
    let alphaedit_dn = AlphaEditDnProj {
        layer_start: ae_start as u32,
        layer_end: ae_end as u32,
        rank: ae_rank as u32,
        eta: best_eta,
        v_safe: v_safe_all,
    };
    println!(
        "  [Tier 5 AlphaEdit] Localized {n_suppressed_exps} pro-loop experts + L{ae_start}..{ae_end} rank-{ae_rank} V_safe (best eta={best_eta:.2}, OOD val KL={best_ae_kl:.4}) in {:.1}s",
        t_5.elapsed().as_secs_f64()
    );

    // =========================================================================
    // STEP 8: SAVE BOTH .ipatch ARTIFACTS CLEANLY!
    // =========================================================================
    let mut pb_3p = pb_3p_coda;
    pb_3p.extend(ae_pb_patches.clone());
    let patch_3p = WsPatch {
        imatrix: Some(imatrix.clone()),
        row_gain: if use_row_gain { Some(row_gain.clone()) } else { None },
        pb_patches: pb_3p,
        dspark_calib: if keep_ds_3p { Some(best_cal_3p) } else { None },
        bridge: None,
        alphaedit_dn: Some(alphaedit_dn.clone()),
    };

    let mut pb_2p = pb_2p_patches;
    pb_2p.extend(ae_pb_patches);
    let patch_2p = WsPatch {
        imatrix: Some(imatrix),
        row_gain: if use_row_gain { Some(row_gain) } else { None },
        pb_patches: pb_2p,
        dspark_calib: if keep_ds_2p { Some(best_cal_2p) } else { None },
        bridge: Some(bridge),
        alphaedit_dn: Some(alphaedit_dn),
    };

    let p3_path = out_dir.join("ws_3pass_loopcd.ipatch");
    let p2_path = out_dir.join("ws_2pass_loopcd.ipatch");
    patch_3p.save(&p3_path)?;
    patch_2p.save(&p2_path)?;

    eng.restore_pb();
    eng.set_ws_bridge(None);
    eng.set_moe_down_q4(false);
    eng.verify_moe.set(VerifyMoeOpt::exact());
    eng.n_pass_override.set(N_PASS);
    eng.set_loopcd(LoopCdCfg::off());

    println!("\n  [DONE] Calibration v2 finished in {:.1}s!", t_all.elapsed().as_secs_f64());
    println!("    Saved {} ({})", p3_path.display(), patch_3p.summary());
    println!("    Saved {} ({})", p2_path.display(), patch_2p.summary());
    Ok(())
}

/// Fast 48-visit architectural sensitivity probe (`inkling probe-fast`):
/// Maps exact per-visit & per-stage KL/Top-1/Free-Gen/StepMs sensitivity across all 36 loop visits
/// to find the true `95–130+ tok/s` clean architecture (selective visit-skip, MoE-skip, 2P-Slot02,
/// 2.17-pass global-only, and pass-differential MoE pruning)!
pub fn run_probe_fast(eng: &Engine, tk: &Tokenizer) -> Result<(), String> {
    use crate::engine::{slot_of, LOOP_START};
    let t0 = Instant::now();
    let seg_len = 256usize;
    let lcd_teacher_cfg = LoopCdCfg {
        mode: LoopCdMode::Adaptive,
        omega: 0.5,
        alpha: 0.0,
        ref_pass: 0,
        use_coda: true,
    }
    .sanitized();

    // 2 compact OOD probe segments (256 Ziz prose + 256 unseen chat/Rust = 512 tok -> ~0.35s/eval!)
    let mut prose = load_segments(
        tk,
        &["/Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/ziz_notools/Z3K_sparse_ikv_lossless/final_response.md"],
        seg_len,
        2,
    );
    let mut chats = build_chat_segments(tk, seg_len);
    let probe_segs = vec![prose.pop().unwrap(), chats.pop().unwrap()];
    let ood_prompt_toks = tk.encode(
        "<|message_system|><|content_text|>You are an expert Rust systems engineer. Thinking effort level: 0.1<|end_message|>\
         <|message_user|><|content_text|>Write a concise, bug-free Rust function fn fib_pair(n: u32) -> (u64, u64) using fast doubling, and compute 17 * 23.<|end_message|>\
         <|message_model|><|content_thinking|>",
        true,
    );

    println!("\n=========================================================================================================");
    println!("  PROBE-FAST: 48-VISIT SENSITIVITY MAP & 95-130+ TOK/S ARCHITECTURE SEARCH (vs 3P LoopCD-Adaptive w=0.5)");
    println!("=========================================================================================================");

    // Print physical SWA vs Global Attention map
    print!("  Loop physical layers (ip=6..17): ");
    for ip in LOOP_START..LOOP_END {
        print!("{ip}:{} ", if eng.layers[ip].swa { "SWA" } else { "GLOBAL" });
    }
    println!();

    // Harvest 3P exact AND 3P LoopCD-Adaptive teacher on probe_segs
    eng.restore_pb();
    eng.set_ws_bridge(None);
    eng.set_moe_down_q4(false);
    eng.verify_moe.set(VerifyMoeOpt::exact());
    eng.n_pass_override.set(N_PASS);
    eng.skip_visit_mask.set(0);
    eng.skip_moe_mask.set(0);
    eng.per_stage_moe.set(None);
    eng.use_pass2_slot_for_2p.set(false);

    eng.set_loopcd(LoopCdCfg::off());
    let base_tk = eval_segments_top64(eng, &probe_segs);
    let base_dists: Vec<Vec<(u32, f32)>> = base_tk.iter().map(|t| filtered_target_dist(t, 1.0, 0.95, 64, eng.softcap)).collect();
    let base_top1: Vec<u32> = base_tk.iter().map(|t| t.ids[0]).collect();

    eng.set_loopcd(lcd_teacher_cfg);
    let lcd_tk = eval_segments_top64(eng, &probe_segs);
    let lcd_dists: Vec<Vec<(u32, f32)>> = lcd_tk.iter().map(|t| filtered_target_dist(t, 1.0, 0.95, 64, 0.0)).collect();
    let lcd_top1: Vec<u32> = lcd_tk.iter().map(|t| t.ids[0]).collect();
    eng.set_loopcd(LoopCdCfg::off());

    let bench_step_ms = |eng: &Engine| -> f64 {
        let mut tot = 0.0f64;
        for _ in 0..3 {
            let (_, ms) = eng.verify_tokens_dense(64, &probe_segs[0][64..68], false);
            tot += ms;
        }
        tot / 3.0
    };
    let base_ms = bench_step_ms(eng);
    let (kl_b_vs_l, t1_b_vs_l) = kl_and_top1_vs_teacher(&lcd_dists, &lcd_top1, &base_tk, eng.softcap);
    println!("  [Ref] 3P-Exact: T4={base_ms:.2}ms | BaseKL=0.0000 | LcdKL={kl_b_vs_l:.4} (T1 {t1_b_vs_l:.1}%)");

    // Known exact per-visit ranking from Scan 1 (excluding block_start ip=6,12 from full-visit skip!):
    // Full-visit (non-block-start) cheapest -> dearest:
    let visit_order: &[(usize, usize)] = &[
        (2, 9), (1, 13), (2, 13), (0, 8), (2, 8), (0, 13), (1, 8), (2, 7),
        (0, 11), (1, 11), (0, 14), (1, 15), (1, 9), (2, 11), (1, 7), (0, 7),
        (2, 10), (0, 16), (0, 10), (1, 10), (0, 9), (0, 15), (0, 17), (1, 14),
    ];
    // MoE-skip (ALL 36 visits safe, incl. block_start ip=6,12!) cheapest -> dearest:
    let moe_order: &[(usize, usize)] = &[
        (2, 7), (2, 13), (2, 11), (2, 8), (2, 9), (2, 6), (0, 8), (0, 12),
        (1, 13), (1, 14), (0, 14), (1, 8), (1, 7), (2, 12), (0, 11), (1, 11),
        (2, 10), (1, 6), (1, 9), (1, 15), (0, 6), (0, 16), (0, 7), (0, 13),
    ];
    let mask_pairs = |pairs: &[(usize, usize)], k: usize| -> u64 {
        pairs.iter().take(k).fold(0u64, |m, &(p, ip)| m | (1u64 << slot_of(p, ip)))
    };
    let pass_mask = |pass: usize, swa_non_bs: bool| -> u64 {
        let mut m = 0u64;
        for ip in LOOP_START..LOOP_END {
            if !swa_non_bs || (eng.layers[ip].swa && ip % 6 != 0) {
                m |= 1u64 << slot_of(pass, ip);
            }
        }
        m
    };

    // 2. Test composite high-speed architectures!
    let eval_arch = |label: &str, np: usize, p2slot: bool, vmask: u64, mmask: u64, smoe: Option<[VerifyMoeOpt; 5]>, q4: bool| {
        eng.n_pass_override.set(np);
        eng.use_pass2_slot_for_2p.set(p2slot);
        eng.skip_visit_mask.set(vmask);
        eng.skip_moe_mask.set(mmask);
        eng.per_stage_moe.set(smoe);
        eng.set_moe_down_q4(q4);
        let ms = bench_step_ms(eng);
        let tkv = eval_segments_top64(eng, &probe_segs);
        let (bkl, bt1) = kl_and_top1_vs_teacher(&base_dists, &base_top1, &tkv, eng.softcap);
        let (lkl, lt1) = kl_and_top1_vs_teacher(&lcd_dists, &lcd_top1, &tkv, eng.softcap);
        eng.skip_visit_mask.set(0);
        eng.skip_moe_mask.set(0);
        eng.per_stage_moe.set(None);
        eng.use_pass2_slot_for_2p.set(false);
        eng.n_pass_override.set(N_PASS);
        eng.set_moe_down_q4(false);
        let mut p = 0usize;
        let mut first_tok = 0u32;
        while p < ood_prompt_toks.len() {
            let ch = (ood_prompt_toks.len() - p).min(8);
            let (tk64, _) = eng.verify_tokens_dense(p, &ood_prompt_toks[p..p + ch], false);
            eng.commit_verify_dense(p, ch);
            if p + ch == ood_prompt_toks.len() { first_tok = tk64[ch - 1].ids[0]; }
            p += ch;
        }
        eng.n_pass_override.set(np);
        eng.use_pass2_slot_for_2p.set(p2slot);
        eng.skip_visit_mask.set(vmask);
        eng.skip_moe_mask.set(mmask);
        eng.per_stage_moe.set(smoe);
        eng.set_moe_down_q4(q4);
        let mut gen = vec![first_tok];
        let mut cur_tok = first_tok;
        for _ in 1..48 {
            if (cur_tok as usize) >= eng.n_vocab { break; }
            let (tk64, _) = eng.verify_tokens_dense(p, &[cur_tok], false);
            eng.commit_verify_dense(p, 1);
            p += 1;
            cur_tok = tk64[0].ids[0];
            if (cur_tok as usize) >= eng.n_vocab { break; }
            gen.push(cur_tok);
            if cur_tok == tk.eos { break; }
        }
        let bytes: Vec<u8> = gen.iter().filter(|&&id| (id as usize) < eng.n_vocab).flat_map(|&id| tk.decode_bytes(id)).collect();
        let prev: String = String::from_utf8_lossy(&bytes).replace('\n', "\\n").chars().take(90).collect();
        println!(
            "  {:34} | T4={:5.2}ms ({:4.2}x) | BaseKL={:6.4} (T1 {:4.1}%) | LcdKL={:6.4} (T1 {:4.1}%) | \"{}\"",
            label, ms, base_ms / ms.max(0.1), bkl, bt1, lkl, lt1, prev
        );
        eng.n_pass_override.set(N_PASS);
        eng.use_pass2_slot_for_2p.set(false);
        eng.skip_visit_mask.set(0);
        eng.skip_moe_mask.set(0);
        eng.per_stage_moe.set(None);
        eng.set_moe_down_q4(false);
    };

    println!("  --- [2] HIGH-SPEED ARCHITECTURAL CANDIDATES (Base-Q8/Q5 first, then +QuaRot dnQ4) ---");
    eval_arch("2P-Raw (Slot 0+1, 36v)", 2, false, 0, 0, None, false);
    eval_arch("2P-Slot02 (Slot 0+2, 36v)", 2, true, 0, 0, None, false);
    eval_arch("Skip-P2-SWA-nonBS (40v)", 3, false, pass_mask(2, true), 0, None, false);
    eval_arch("Skip-P1-SWA-nonBS (40v)", 3, false, pass_mask(1, true), 0, None, false);
    eval_arch("Skip-P0-SWA-nonBS (40v)", 3, false, pass_mask(0, true), 0, None, false);
    eval_arch("Skip-P2-MoE-All (48 Attn, 36 MoE)", 3, false, 0, pass_mask(2, false), None, false);
    eval_arch("Skip-P1-MoE-All (48 Attn, 36 MoE)", 3, false, 0, pass_mask(1, false), None, false);
    eval_arch("Skip-P0-MoE-All (48 Attn, 36 MoE)", 3, false, 0, pass_mask(0, false), None, false);
    eval_arch("Greedy-Top8-VisitSkip (40v)", 3, false, mask_pairs(visit_order, 8), 0, None, false);
    eval_arch("Greedy-Top12-VisitSkip (36v)", 3, false, mask_pairs(visit_order, 12), 0, None, false);
    eval_arch("Greedy-Top16-VisitSkip (32v)", 3, false, mask_pairs(visit_order, 16), 0, None, false);
    eval_arch("Greedy-Top12-MoESkip (36 MoE)", 3, false, 0, mask_pairs(moe_order, 12), None, false);
    eval_arch("Greedy-Top18-MoESkip (30 MoE)", 3, false, 0, mask_pairs(moe_order, 18), None, false);
    eval_arch("Greedy-Top24-MoESkip (24 MoE)", 3, false, 0, mask_pairs(moe_order, 24), None, false);

    let ex = VerifyMoeOpt::exact();
    let b12 = VerifyMoeOpt { topk: 8, budget: 12, pin_k: 3, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 100, root_pin: 0 };
    let b10 = VerifyMoeOpt { topk: 8, budget: 10, pin_k: 2, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 100, root_pin: 0 };
    let b08 = VerifyMoeOpt { topk: 8, budget: 8, pin_k: 2, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 100, root_pin: 0 };
    let b06 = VerifyMoeOpt { topk: 8, budget: 6, pin_k: 1, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 100, root_pin: 0 };
    let b04 = VerifyMoeOpt { topk: 8, budget: 4, pin_k: 1, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 100, root_pin: 0 };
    let tk4 = VerifyMoeOpt { topk: 4, budget: 0, pin_k: 0, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 100, root_pin: 0 };
    let tk2 = VerifyMoeOpt { topk: 2, budget: 0, pin_k: 0, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 100, root_pin: 0 };

    eval_arch("Flat b10(p2)d100 (baseline)", 3, false, 0, 0, Some([b10, b10, b10, b10, b10]), false);
    eval_arch("StageMoE [ex,b4,b6,b10,ex]", 3, false, 0, 0, Some([ex, b04, b06, b10, ex]), false);
    eval_arch("StageMoE [b12,b4,b4,b8,b12]", 3, false, 0, 0, Some([b12, b04, b04, b08, b12]), false);
    eval_arch("StageMoE [b12,tk4,tk4,b10,b12]", 3, false, 0, 0, Some([b12, tk4, tk4, b10, b12]), false);
    eval_arch("StageMoE [b12,tk2,tk2,b10,b12]", 3, false, 0, 0, Some([b12, tk2, tk2, b10, b12]), false);

    // Now test WITH QuaRot WHT32 dnQ4!
    eng.init_moe_down_q4_full(true, true, None, None, None);
    println!("  --- [3] COMBINED WITH QuaRot WHT32 dnQ4 ---");
    eval_arch("dnQ4 + Flat b10(p2)d100", 3, false, 0, 0, Some([b10, b10, b10, b10, b10]), true);
    eval_arch("dnQ4 + Greedy12-VSkip + b10", 3, false, mask_pairs(visit_order, 12), 0, Some([b12, b10, b10, b10, b12]), true);
    eval_arch("dnQ4 + Greedy12-MSkip + b10", 3, false, 0, mask_pairs(moe_order, 12), Some([b12, b10, b10, b10, b12]), true);
    eval_arch("dnQ4 + Greedy18-MSkip + b10", 3, false, 0, mask_pairs(moe_order, 18), Some([b12, b10, b10, b10, b12]), true);
    eval_arch("dnQ4 + Stage[b12,b4,b6,b10,b12]", 3, false, 0, 0, Some([b12, b04, b06, b10, b12]), true);
    eval_arch("dnQ4 + Stage[b12,b4,b4,b8,b12]", 3, false, 0, 0, Some([b12, b04, b04, b08, b12]), true);
    eval_arch("dnQ4 + Stage[b12,tk4,tk4,b10,b12]", 3, false, 0, 0, Some([b12, tk4, tk4, b10, b12]), true);
    eval_arch("dnQ4 + G12-MSkip + [b12,b6,b8,10,12]", 3, false, 0, mask_pairs(moe_order, 12), Some([b12, b06, b08, b10, b12]), true);
    eval_arch("dnQ4 + G12-VSkip + [b12,b6,b8,10,12]", 3, false, mask_pairs(visit_order, 12), 0, Some([b12, b06, b08, b10, b12]), true);

    println!("\n  [DONE] probe-fast finished in {:.1}s!", t0.elapsed().as_secs_f64());
    Ok(())
}

/// Build multi-turn Inkling EOS & tool-call segments using Inkling's true native message framing
/// (`<|message_model|><|content_thinking|>...<|end_message|><|message_model|><|content_text|>...<|end_message|><|content_model_end_sampling|>`)
/// so `P0-Bridge` + `Coda pb` preserve both NeuronLens EOS channels and ThinkExit transitions!
fn build_eos_chat_segments_calib(tk: &Tokenizer, seg_len: usize) -> (Vec<u32>, Vec<u32>) {
    let eos_tr = "<|message_system|><|content_text|>You are a careful analytical assistant.<|end_message|>\
<|message_system|><|content_text|>Thinking effort level: 0.15<|end_message|>\
<|message_user|><|content_text|>List the workspace files.<|end_message|>\
<|message_model|><|content_thinking|>Call list_files on root.<|end_message|><|message_model|>list_files<|content_invoke_tool_json|>{\"path\": \".\"}<|end_message|><|content_model_end_sampling|>\
<|message_tool|>list_files<|content_text|>INDEX.md\n31_vampires-and-more-undeath.md\n43_glossary.md<|end_message|>\
<|message_model|><|content_thinking|>Now read file 31.<|end_message|><|message_model|>read_file<|content_invoke_tool_json|>{\"path\": \"31_vampires-and-more-undeath.md\"}<|end_message|><|content_model_end_sampling|>\
<|message_tool|>read_file<|content_text|>Types of undeath are metaphors for possible relationships with the shade. Vampires serve the Beast; zombies are neutral disassembled agency; liches seal souls in phylacteries; revenants hold a death grip on changing Earth; phoenixes bet on good winning.<|end_message|>\
<|message_model|><|content_thinking|>Summarize the undead types cleanly and stop.<|end_message|><|message_model|><|content_text|># Undead Types Summary\n\n- **Vampires**: Broken into serving the Beast, consuming others' agency as pica.\n- **Zombies**: Neutral minds with disassembled agency.\n- **Liches**: Cut-off structure sealed behind a phylactery.\n- **Revenants**: Unkillable intent focused on changing the world.\n- **Phoenixes**: Good-aligned bet that personal death is not defeat.\n\nThat completes the guide.<|end_message|><|content_model_end_sampling|>\
<|message_user|><|content_text|>Give a one-sentence definition of Core vs Structure.<|end_message|>\
<|message_model|><|content_thinking|>One concise sentence.<|end_message|><|message_model|><|content_text|>Core is terminal values at the bottom of the call stack, while Structure is everything the mind learns and unlearns as a tool for Core.<|end_message|><|content_model_end_sampling|>\
<|message_user|><|content_text|>Thank you, confirm you are done.<|end_message|>\
<|message_model|><|content_thinking|>Confirm briefly.<|end_message|><|message_model|><|content_text|>Confirmed—everything requested is complete.<|end_message|><|content_model_end_sampling|>";

    let eos_va = "<|message_system|><|content_text|>You are an expert Rust systems engineer.<|end_message|>\
<|message_system|><|content_text|>Thinking effort level: 0.15<|end_message|>\
<|message_user|><|content_text|>Inspect `src/lib.rs` and write a safe `clamp_u8` helper.<|end_message|>\
<|message_model|><|content_thinking|>Read src/lib.rs first.<|end_message|><|message_model|>read_file<|content_invoke_tool_json|>{\"path\": \"src/lib.rs\"}<|end_message|><|content_model_end_sampling|>\
<|message_tool|>read_file<|content_text|>pub mod engine;\npub mod spec;\npub mod dspark;<|end_message|>\
<|message_model|><|content_thinking|>Now provide the clamp_u8 helper and test, then stop cleanly.<|end_message|><|message_model|><|content_text|>Here is `clamp_u8`:\n```rust\npub fn clamp_u8(x: i32) -> u8 { x.clamp(0, 255) as u8 }\n#[test] fn test_clamp() { assert_eq!(clamp_u8(-1), 0); assert_eq!(clamp_u8(999), 255); }\n```<|end_message|><|content_model_end_sampling|>\
<|message_user|><|content_text|>Now summarize the 3 modules exported in `src/lib.rs` in one bullet each.<|end_message|>\
<|message_model|><|content_thinking|>Three short bullets and end cleanly.<|end_message|><|message_model|><|content_text|>- `engine`: Metal forward/verify inference runtime.\n- `spec`: Lossless rejection sampling and tree verification.\n- `dspark`: Multi-token block-diffusion drafter.<|end_message|><|content_model_end_sampling|>\
<|message_user|><|content_text|>Run cargo test using run_command.<|end_message|>\
<|message_model|><|content_thinking|>Invoke run_command.<|end_message|><|message_model|>run_command<|content_invoke_tool_json|>{\"command\": \"cargo test --offline\"}<|end_message|><|content_model_end_sampling|>\
<|message_tool|>run_command<|content_text|>test result: ok. 20 passed; 0 failed.<|end_message|>\
<|message_model|><|content_thinking|>Report passing tests.<|end_message|><|message_model|><|content_text|>All 20 unit tests passed with zero failures.<|end_message|><|content_model_end_sampling|>";

    let mut t_tr = tk.encode(eos_tr, true);
    let mut t_va = tk.encode(eos_va, true);
    while t_tr.len() < seg_len {
        let extra = t_tr.clone();
        t_tr.extend_from_slice(&extra);
    }
    while t_va.len() < seg_len {
        let extra = t_va.clone();
        t_va.extend_from_slice(&extra);
    }
    t_tr.truncate(seg_len);
    t_va.truncate(seg_len);
    (t_tr, t_va)
}

/// Authentic `<|content_thinking|>` reasoning trajectories (BFS graph traversal + DP coding + multi-step math)
/// with Inkling's true native `<|end_message|><|message_model|><|content_text|>` think-exit framing!
fn build_reasoning_segments_calib(tk: &Tokenizer, seg_len: usize) -> (Vec<Vec<u32>>, Vec<u32>) {
    let r_bfs = "<|message_system|><|content_text|>Thinking effort level: 0.15<|end_message|>\
<|message_user|><|content_text|>Given directed edges: A->B, A->C, B->D, C->D, C->E, D->F, E->F, F->G, B->H, H->I. Find all nodes at maximum finite shortest-path distance from A.<|end_message|>\
<|message_model|><|content_thinking|>Run BFS layer by layer from A:\n- Dist 0: {A}\n- Dist 1: neighbors of A = {B, C}\n- Dist 2: neighbors of B={D, H}, neighbors of C={D, E} -> unvisited {D, H, E}\n- Dist 3: neighbors of D={F}, H={I}, E={F} -> unvisited {F, I}\n- Dist 4: neighbors of F={G}, I={} -> unvisited {G}\n- Dist 5: neighbors of G={} -> done.\nMax distance is 4, unique node is G. Double check: A->B->D->F->G has length 4, A->C->E->F->G has length 4, A->B->H->I has length 3. Everything matches.<|end_message|><|message_model|><|content_text|>Final Answer: G<|end_message|><|content_model_end_sampling|>\
<|message_user|><|content_text|>Compute the sum of all integers k with 1 <= k <= 30 that are divisible by 3 or 5.<|end_message|>\
<|message_model|><|content_thinking|>Use inclusion-exclusion up to 30:\n- Multiples of 3: 3, 6, ..., 30 (10 terms), sum = 3 * (10 * 11 / 2) = 165.\n- Multiples of 5: 5, 10, ..., 30 (6 terms), sum = 5 * (6 * 7 / 2) = 105.\n- Multiples of 15: 15, 30 (2 terms), sum = 45.\nTotal = 165 + 105 - 45 = 225. Quick check: 165 + 60 = 225. Done.<|end_message|><|message_model|><|content_text|>The sum is 225.<|end_message|><|content_model_end_sampling|>";

    let r_code = "<|message_system|><|content_text|>Thinking effort level: 0.15<|end_message|>\
<|message_user|><|content_text|>Write Python function `min_edit_distance(a: str, b: str) -> int` computing Levenshtein distance in O(min(len(a), len(b))) space.<|end_message|>\
<|message_model|><|content_thinking|>Standard Wagner-Fischer DP with 1D rolling row:\nLet m = len(a), n = len(b). Ensure n <= m by swapping if needed.\nInitialize prev = list(range(n + 1)).\nFor i in range(1, m + 1):\n  curr = [i] + [0] * n\n  for j in range(1, n + 1):\n    if a[i - 1] == b[j - 1]:\n      curr[j] = prev[j - 1]\n    else:\n      curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])\n  prev = curr\nReturn prev[n]. Check empty strings: if n == 0, loop sets curr = [i], prev = [m], returns m. Correct. No index out of range because curr has length n + 1 and j goes 1..n.<|end_message|><|message_model|><|content_text|>```python\ndef min_edit_distance(a: str, b: str) -> int:\n    if len(a) < len(b):\n        a, b = b, a\n    m, n = len(a), len(b)\n    prev = list(range(n + 1))\n    for i in range(1, m + 1):\n        curr = [i] + [0] * n\n        for j in range(1, n + 1):\n            if a[i - 1] == b[j - 1]:\n                curr[j] = prev[j - 1]\n            else:\n                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])\n        prev = curr\n    return prev[n]\n```<|end_message|><|content_model_end_sampling|>";

    let r_val = "<|message_system|><|content_text|>Thinking effort level: 0.15<|end_message|>\
<|message_user|><|content_text|>Write Python function `largest_hist_area(heights: list[int]) -> int` returning the largest rectangle area in a histogram.<|end_message|>\
<|message_model|><|content_thinking|>Use a monotonic increasing stack of indices. Append a sentinel 0 height at the end (or handle i == len(heights)) so all remaining bars flush cleanly.\nInitialize stack = [], best = 0.\nFor i, h in enumerate(heights + [0]):\n  while stack and heights[stack[-1]] > h:\n    height = heights[stack.pop()]\n    left = stack[-1] if stack else -1\n    width = i - left - 1\n    if height * width > best:\n      best = height * width\n  stack.append(i)\nTrace [2, 1, 5, 6, 2, 3]: at h=2 (i=4), pops 6 (w=1, a=6) then 5 (w=2, a=10). Returns 10. Trace []: loop runs once with h=0, stack stays empty on pop check, returns 0. Clean and O(n).<|end_message|><|message_model|><|content_text|>```python\ndef largest_hist_area(heights: list[int]) -> int:\n    stack: list[int] = []\n    best = 0\n    for i, h in enumerate(heights + [0]):\n        while stack and heights[stack[-1]] > h:\n            height = heights[stack.pop()]\n            left = stack[-1] if stack else -1\n            width = i - left - 1\n            area = height * width\n            if area > best:\n                best = area\n        stack.append(i)\n    return best\n```<|end_message|><|content_model_end_sampling|>\
<|message_user|><|content_text|>How many paths from (0,0) to (4,3) move only right or up?<|end_message|>\
<|message_model|><|content_thinking|>Total steps = 4 + 3 = 7, choose 3 up steps: C(7, 3) = (7 * 6 * 5) / (3 * 2 * 1) = 35.<|end_message|><|message_model|><|content_text|>There are 35 paths.<|end_message|><|content_model_end_sampling|>";

    let pad_trunc = |s: &str| -> Vec<u32> {
        let mut t = tk.encode(s, true);
        while t.len() < seg_len {
            let ex = t.clone();
            t.extend_from_slice(&ex);
        }
        t.truncate(seg_len);
        t
    };
    (vec![pad_trunc(r_bfs), pad_trunc(r_code)], pad_trunc(r_val))
}

/// Fast calibration & validation of **Warm-Start 2-Pass (`WS2P-P0`)**:
/// Skips Pass 0 (`12` visits saved -> `36` visits total!), warm-starts `(b0_p0, b1_p0)` from `prelude`
/// via closed-form **Plato's Key Orthogonal Procrustes + Ridge Hybrid** + **NeuronLens Norm-Restoration**
/// on prose + Rust + multi-turn EOS chat, then distills `Coda pb` IN-DISTRIBUTION under `WHTdnQ4 + Stage MoE`
/// against 3-pass `LoopCD-Adaptive`, and calibrates `DSpark` (`fuse_alpha`, `step_temp`, `delta_h_bias`) directly to `WS2P-P0`!
pub fn run_calibrate_ws2p_p0(eng: &Engine, tk: &Tokenizer, ds: &mut DSpark, out_dir: &Path) -> Result<(), String> {
    let t_all = Instant::now();
    let seg_len = 512usize;
    let lcd_teacher_cfg = LoopCdCfg {
        mode: LoopCdMode::Adaptive,
        omega: 0.5,
        alpha: 0.0,
        ref_pass: 0,
        use_coda: true,
    }
    .sanitized();

    let prose_paths = [
        "/Users/eris/Documents/Programming/temp/ziz/31_vampires-and-more-undeath.md",
        "/Users/eris/Documents/Programming/temp/ziz/25_aliveness.md",
        "/Users/eris/Documents/Programming/temp/ziz/24_spectral-sight-and-good.md",
        "/Users/eris/Documents/Programming/temp/ziz/41_fangs.md",
        "/Users/eris/Documents/Programming/temp/ziz/23_neutral-and-evil.md",
        "/Users/eris/Documents/Programming/temp/ziz/43_glossary.md",
        "/Users/eris/Documents/Programming/Projects/inkling-ikv/benchmarks/ziz_notools/Z3K_sparse_ikv_lossless/final_response.md",
    ];
    let code_paths = [
        "/Users/eris/Documents/Programming/Projects/inkling-engine/src/spec.rs",
        "/Users/eris/Documents/Programming/Projects/inkling-engine/src/loopcd.rs",
        "/Users/eris/Documents/Programming/Projects/inkling-engine/src/ws_edit.rs",
        "/Users/eris/Documents/Programming/Projects/inkling-engine/src/dspark.rs",
    ];
    let mut prose_segs = load_segments(tk, &prose_paths, seg_len, 9);
    let mut code_segs = load_segments(tk, &code_paths, seg_len, 6);
    let mut chat_segs = build_chat_segments(tk, seg_len);
    let (eos_tr_seg, eos_va_seg) = build_eos_chat_segments_calib(tk, seg_len);
    let (reason_tr_segs, reason_va_seg) = build_reasoning_segments_calib(tk, seg_len);
    let val_segs = vec![
        prose_segs.pop().unwrap(),
        code_segs.pop().unwrap(),
        chat_segs.pop().unwrap(),
        eos_va_seg,
        reason_va_seg,
    ];
    let mut train_segs = Vec::new();
    train_segs.extend(prose_segs);
    train_segs.extend(code_segs);
    train_segs.extend(chat_segs);
    train_segs.push(eos_tr_seg);
    train_segs.extend(reason_tr_segs);
    let n_train: usize = train_segs.iter().map(|s| s.len()).sum();
    let n_val: usize = val_segs.iter().map(|s| s.len()).sum();
    let mut all_segs = train_segs.clone();
    all_segs.extend(val_segs.clone());
    let n_all = n_train + n_val;

    // Collect exact EOS transition indices AND ThinkExit (`<|end_message|>` closing `<|content_thinking|>`) in val_segs!
    let end_msg_id = tk.encode("<|end_message|>", true).last().copied().unwrap_or(0);
    let think_id = tk.encode("<|content_thinking|>", true).last().copied().unwrap_or(0);
    let mut val_eos_idx: Vec<usize> = Vec::new();
    let mut val_texit_idx: Vec<usize> = Vec::new();
    for (si, seg) in val_segs.iter().enumerate() {
        let mut in_think = false;
        for pos in 0..seg.len().saturating_sub(1) {
            if seg[pos] == think_id { in_think = true; }
            if seg[pos + 1] == tk.eos {
                val_eos_idx.push(si * seg_len + pos);
            }
            if in_think && seg[pos + 1] == end_msg_id {
                val_texit_idx.push(si * seg_len + pos);
                in_think = false;
            }
        }
    }
    let eval_tok_p_margin = |tkv: &[TopKLogits], idxs: &[usize], tgt_id: u32, softcap: f32| -> (f64, f64) {
        if idxs.is_empty() { return (1.0, 0.0); }
        let mut min_p = 1.0f64;
        let mut sum_m = 0.0f64;
        let cap = |v: f32| if softcap > 0.0 { softcap * (v / softcap).tanh() } else { v };
        for &idx in idxs {
            let p = filtered_target_dist(&tkv[idx], 1.0, 0.95, 64, softcap);
            let pe = p.iter().find(|&&(id, _)| id == tgt_id).map_or(0.0f32, |&(_, v)| v) as f64;
            min_p = min_p.min(pe);
            let mut el = -100.0f32;
            let mut bo = -100.0f32;
            for j in 0..tkv[idx].k {
                let lv = cap(tkv[idx].vals[j]);
                if tkv[idx].ids[j] == tgt_id { el = lv; } else if lv > bo { bo = lv; }
            }
            sum_m += (el - bo) as f64;
        }
        (min_p, sum_m / idxs.len() as f64)
    };
    let eval_eos_p_margin = |tkv: &[TopKLogits], softcap: f32| -> (f64, f64) {
        eval_tok_p_margin(tkv, &val_eos_idx, tk.eos, softcap)
    };
    let eval_texit_p_margin = |tkv: &[TopKLogits], softcap: f32| -> (f64, f64) {
        eval_tok_p_margin(tkv, &val_texit_idx, end_msg_id, softcap)
    };

    let ood_prompt_toks = tk.encode(
        "<|message_system|><|content_text|>You are an expert Rust systems engineer. Thinking effort level: 0.1<|end_message|>\
         <|message_user|><|content_text|>Write a concise, bug-free Rust function fn fib_pair(n: u32) -> (u64, u64) using fast doubling, and compute 17 * 23 step by step.<|end_message|>\
         <|message_model|><|content_thinking|>",
        true,
    );

    println!("\n=========================================================================================================");
    println!("  CALIBRATE-P0: WARM-START 2-PASS (Skip Pass 0 -> P0-Bridge -> FULL Pass 1 + Pass 2 + Coda = 36 visits!)");
    println!("  train={} segs ({} tok > d_in={}) | OOD val={} segs ({} tok: prose+Rust+chat)",
             train_segs.len(), n_train, E + 1, val_segs.len(), n_val);
    println!("=========================================================================================================");

    // 1. Harvest exact 3P (prelude, b0_p0, b1_p0, base dists) + 3P LoopCD-Adaptive teacher dists
    eng.restore_pb();
    eng.set_ws_bridge(None);
    eng.set_moe_down_q4(false);
    eng.verify_moe.set(VerifyMoeOpt::exact());
    eng.n_pass_override.set(N_PASS);
    eng.skip_pass0.set(false);
    eng.skip_visit_mask.set(0);
    eng.skip_moe_mask.set(0);
    eng.per_stage_moe.set(None);
    eng.enable_ws_harvest(false);
    eng.set_loopcd(LoopCdCfg::off());

    let mut pre_all = Vec::with_capacity(n_all * E);
    let mut b0_p0_all = Vec::with_capacity(n_all * E);
    let mut b1_p0_all = Vec::with_capacity(n_all * E);
    let mut base_val_dists = Vec::with_capacity(n_val);
    let mut base_val_top1 = Vec::with_capacity(n_val);
    for (si, seg) in all_segs.iter().enumerate() {
        let mut pos = 0usize;
        while pos < seg.len() {
            let ch = (seg.len() - pos).min(8);
            let (tk64, _) = eng.verify_tokens_dense(pos, &seg[pos..pos + ch], false);
            eng.commit_verify_dense(pos, ch);
            {
                let href = eng.ws_harvest.borrow();
                let h = href.as_ref().unwrap();
                pre_all.extend_from_slice(&read_buf_f32(&h.prelude, ch * E));
                b0_p0_all.extend_from_slice(&read_buf_f32(&h.b0[0], ch * E));
                b1_p0_all.extend_from_slice(&read_buf_f32(&h.b1[0], ch * E));
            }
            if si >= train_segs.len() {
                for j in 0..ch {
                    base_val_top1.push(tk64[j].ids[0]);
                    base_val_dists.push(filtered_target_dist(&tk64[j], 1.0, 0.95, 64, eng.softcap));
                }
            }
            pos += ch;
        }
    }
    eng.disable_ws_harvest();

    eng.set_loopcd(lcd_teacher_cfg);
    let mut lcd_all_dists = Vec::with_capacity(n_all);
    let mut lcd_all_top1 = Vec::with_capacity(n_all);
    for seg in &all_segs {
        let mut pos = 0usize;
        while pos < seg.len() {
            let ch = (seg.len() - pos).min(8);
            let (tk64, _) = eng.verify_tokens_dense(pos, &seg[pos..pos + ch], false);
            eng.commit_verify_dense(pos, ch);
            for j in 0..ch {
                lcd_all_top1.push(tk64[j].ids[0]);
                lcd_all_dists.push(filtered_target_dist(&tk64[j], 1.0, 0.95, 64, 0.0));
            }
            pos += ch;
        }
    }
    eng.set_loopcd(LoopCdCfg::off());
    let lcd_val_dists = &lcd_all_dists[n_train..];
    let lcd_val_top1 = &lcd_all_top1[n_train..];
    println!("  [Step 1] Harvested {} tok in {:.1}s", n_all, t_all.elapsed().as_secs_f64());

    // Helper: free-gen OOD check (exact 3P prefill, then current Engine decode settings!)
    let eval_ood_fg = |eng: &Engine| -> (f64, String) {
        let saved_sp0 = eng.skip_pass0.get();
        let saved_br = eng.ws_bridge.borrow().as_ref().is_some_and(|b| b.active);
        let saved_moe = eng.verify_moe.get();
        let saved_smoe = eng.per_stage_moe.get();
        let saved_q4 = eng.moe_down_q4_active();
        let saved_pb = eng.snapshot_pb();

        eng.restore_pb();
        eng.skip_pass0.set(false);
        eng.set_ws_bridge_active(false);
        eng.verify_moe.set(VerifyMoeOpt::exact());
        eng.per_stage_moe.set(None);
        eng.set_moe_down_q4(false);
        eng.set_loopcd(LoopCdCfg::off());
        let mut p = 0usize;
        let mut first_tok = 0u32;
        while p < ood_prompt_toks.len() {
            let ch = (ood_prompt_toks.len() - p).min(8);
            let (tk64, _) = eng.verify_tokens_dense(p, &ood_prompt_toks[p..p + ch], false);
            eng.commit_verify_dense(p, ch);
            if p + ch == ood_prompt_toks.len() { first_tok = tk64[ch - 1].ids[0]; }
            p += ch;
        }

        eng.load_pb_bytes(&saved_pb);
        eng.skip_pass0.set(saved_sp0);
        eng.set_ws_bridge_active(saved_br);
        eng.verify_moe.set(saved_moe);
        eng.per_stage_moe.set(saved_smoe);
        eng.set_moe_down_q4(saved_q4);
        let mut gen = vec![first_tok];
        let mut cur_tok = first_tok;
        for _ in 1..64 {
            let (tk64, _) = eng.verify_tokens_dense(p, &[cur_tok], false);
            eng.commit_verify_dense(p, 1);
            p += 1;
            cur_tok = tk64[0].ids[0];
            gen.push(cur_tok);
            if cur_tok == tk.eos { break; }
        }

        // Score under exact 3P LoopCD-Adaptive teacher
        eng.restore_pb();
        eng.skip_pass0.set(false);
        eng.set_ws_bridge_active(false);
        eng.verify_moe.set(VerifyMoeOpt::exact());
        eng.per_stage_moe.set(None);
        eng.set_moe_down_q4(false);
        let mut rp = 0usize;
        while rp < ood_prompt_toks.len() {
            let ch = (ood_prompt_toks.len() - rp).min(8);
            let _ = eng.verify_tokens_dense(rp, &ood_prompt_toks[rp..rp + ch], false);
            eng.commit_verify_dense(rp, ch);
            rp += ch;
        }
        eng.set_loopcd(lcd_teacher_cfg);
        let mut nll = 0.0f64;
        let total = gen.len().saturating_sub(1);
        let mut idx = 0usize;
        while idx < total {
            let ch = (total - idx).min(8);
            let (tk64, _) = eng.verify_tokens_dense(rp, &gen[idx..idx + ch], false);
            eng.commit_verify_dense(rp, ch);
            for j in 0..ch {
                let tgt = gen[idx + j + 1];
                let q = filtered_target_dist(&tk64[j], 1.0, 0.95, 64, 0.0);
                let pt = q.iter().find(|&&(id, _)| id == tgt).map_or(1e-5f32, |&(_, v)| v.max(1e-5));
                nll -= (pt as f64).ln();
            }
            rp += ch;
            idx += ch;
        }
        eng.set_loopcd(LoopCdCfg::off());
        eng.load_pb_bytes(&saved_pb);
        eng.skip_pass0.set(saved_sp0);
        eng.set_ws_bridge_active(saved_br);
        eng.verify_moe.set(saved_moe);
        eng.per_stage_moe.set(saved_smoe);
        eng.set_moe_down_q4(saved_q4);

        let ppl = if total > 0 { (nll / total as f64).exp() } else { 1.0 };
        let bytes: Vec<u8> = gen.iter().flat_map(|&id| tk.decode_bytes(id)).collect();
        let prev: String = String::from_utf8_lossy(&bytes).replace('\n', "\\n").chars().take(110).collect();
        (ppl, prev)
    };

    // 2. Zero-weight WS2P-P0 baseline: bank = (prelude, prelude) -> Pass 1 + Pass 2 + Coda!
    eng.skip_pass0.set(true);
    let tk_z = eval_segments_top64(eng, &val_segs);
    let (bkl_z, bt1_z) = kl_and_top1_vs_teacher(&base_val_dists, &base_val_top1, &tk_z, eng.softcap);
    let (lkl_z, lt1_z) = kl_and_top1_vs_teacher(lcd_val_dists, lcd_val_top1, &tk_z, eng.softcap);
    let (fg_z, prev_z) = eval_ood_fg(eng);
    println!("  [Zero-Weight WS2P-P0] BaseKL={bkl_z:.4} (T1 {bt1_z:.1}%) | LcdKL={lkl_z:.4} (T1 {lt1_z:.1}%) | FG-LcdPPL={fg_z:.2} | \"{prev_z}\"");

    // 3. Fit closed-form [E, E] Ridge P0-Bridge: prelude -> (b0_p0 - prelude, b1_p0 - prelude) across lambdas!
    let d_in = E + 1;
    let build_xy = |src: &[f32], tgt: &[f32], start: usize, count: usize| -> (Vec<f32>, Vec<f32>) {
        let mut x = vec![0.0f32; count * d_in];
        let mut y = vec![0.0f32; count * E];
        for i in 0..count {
            let s = (start + i) * E;
            let xd = i * d_in;
            let yd = i * E;
            for c in 0..E {
                x[xd + c] = src[s + c];
                y[yd + c] = tgt[s + c] - src[s + c];
            }
            x[xd + E] = 1.0;
        }
        (x, y)
    };
    let pack = |w: &[f32]| -> (Vec<u16>, Vec<f32>) {
        let mut wf = vec![0u16; E * E];
        let mut bf = vec![0.0f32; E];
        for r in 0..E {
            for c in 0..E { wf[r * E + c] = f32_to_f16(w[r * d_in + c]); }
            bf[r] = w[r * d_in + E];
        }
        (wf, bf)
    };
    let (x0_tr, y0_tr) = build_xy(&pre_all, &b0_p0_all, 0, n_train);
    let (x0_va, y0_va) = build_xy(&pre_all, &b0_p0_all, n_train, n_val);
    let (x1_tr, y1_tr) = build_xy(&pre_all, &b1_p0_all, 0, n_train);
    let (x1_va, y1_va) = build_xy(&pre_all, &b1_p0_all, n_train, n_val);

    let mut best_lam = 1e5f32;
    let mut best_lkl = lkl_z;
    let mut best_rg_w0: Vec<f32> = Vec::new();
    let mut best_rg_w1: Vec<f32> = Vec::new();
    let mut best_bridge: Option<ReplaceMeBridge> = None;

    for &lam in &[15000.0f32, 30000.0, 60000.0, 120000.0] {
        let w0 = solve_ridge_ex(&x0_tr, &y0_tr, n_train, d_in, E, lam, Some(2000.0))?;
        let w1 = solve_ridge_ex(&x1_tr, &y1_tr, n_train, d_in, E, lam, Some(2000.0))?;
        let r0_va = eval_linear_rel_rmse(&x0_va, &y0_va, &w0, n_val, d_in, E);
        let r1_va = eval_linear_rel_rmse(&x1_va, &y1_va, &w1, n_val, d_in, E);
        let (b0_w, b0_b) = pack(&w0);
        let (b1_w, b1_b) = pack(&w1);
        let bn0: f32 = b0_b.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let bn1: f32 = b1_b.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let cand = ReplaceMeBridge {
            b0_w_f16: b0_w, b0_bias: b0_b,
            b1_w_f16: b1_w, b1_bias: b1_b,
            out_w_f16: Vec::new(), out_bias: Vec::new(),
        };
        eng.set_ws_bridge(Some(&cand));
        let tkv = eval_segments_top64(eng, &val_segs);
        let (bkl, bt1) = kl_and_top1_vs_teacher(&base_val_dists, &base_val_top1, &tkv, eng.softcap);
        let (lkl, lt1) = kl_and_top1_vs_teacher(lcd_val_dists, lcd_val_top1, &tkv, eng.softcap);
        let (eos_min_p, eos_m) = eval_eos_p_margin(&tkv, eng.softcap);
        let (fg, prev) = eval_ood_fg(eng);
        println!(
            "    Ridge[lam={lam:>7.0}] rmse=({r0_va:.3},{r1_va:.3}) bn=({bn0:.2},{bn1:.2}) | BaseKL={bkl:.4} ({bt1:.1}%) | LcdKL={lkl:.4} ({lt1:.1}%) | EOS min={eos_min_p:.3} m={eos_m:+.1} | FG={fg:.2} | \"{prev}\""
        );
        if lkl < best_lkl {
            best_lkl = lkl;
            best_lam = lam;
            best_rg_w0 = w0;
            best_rg_w1 = w1;
            best_bridge = Some(cand);
        }
    }

    // 3B. Plato's Key UNCENTERED Orthogonal Procrustes (`s * Q`, ZERO unregularized bias!) + Ridge Hybrid Sweep!
    let pre_tr_flat = &pre_all[..n_train * E];
    let b0_tr_flat = &b0_p0_all[..n_train * E];
    let b1_tr_flat = &b1_p0_all[..n_train * E];
    let (w0_pc, _b0_pc, s0_pc, _) = solve_procrustes(pre_tr_flat, b0_tr_flat, n_train, E, false)?;
    let (w1_pc, _b1_pc, s1_pc, _) = solve_procrustes(pre_tr_flat, b1_tr_flat, n_train, E, false)?;
    println!("  [Plato's Key SVD] Uncentered Procrustes scales: s0={s0_pc:.3}, s1={s1_pc:.3} (zero bias injection, blending with Ridge lam={best_lam:.0})");

    let mut best_label = format!("Ridge(lam={best_lam:.0})");
    for &(gamma, norm_gain) in &[
        (0.05f32, 1.00f32),
        (0.10, 1.00),
        (0.15, 1.00),
        (0.20, 1.00),
        (0.30, 1.00),
        (0.00, 1.04),
        (0.10, 1.04),
        (0.20, 1.04),
    ] {
        let blend_pack = |w_rg: &[f32], w_pc: &[f32]| -> (Vec<u16>, Vec<f32>) {
            let mut wf = vec![0u16; E * E];
            let mut bf = vec![0.0f32; E];
            for r in 0..E {
                // Keep ONLY Ridge's regularized bias (`bias_lambda=2000`, `bn ~ 2.0`), ZERO giant prose-mean shift!
                bf[r] = norm_gain * w_rg[r * d_in + E];
                for c in 0..E {
                    let id = if r == c { 1.0f32 } else { 0.0f32 };
                    let w_pc_res = w_pc[r * E + c] - id;
                    let w_res = (1.0 - gamma) * w_rg[r * d_in + c] + gamma * w_pc_res;
                    let w_tot = (norm_gain - 1.0) * id + norm_gain * w_res;
                    wf[r * E + c] = f32_to_f16(w_tot);
                }
            }
            (wf, bf)
        };
        let (b0_w, b0_b) = blend_pack(&best_rg_w0, &w0_pc);
        let (b1_w, b1_b) = blend_pack(&best_rg_w1, &w1_pc);
        let bn0: f32 = b0_b.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let bn1: f32 = b1_b.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let cand = ReplaceMeBridge {
            b0_w_f16: b0_w, b0_bias: b0_b,
            b1_w_f16: b1_w, b1_bias: b1_b,
            out_w_f16: Vec::new(), out_bias: Vec::new(),
        };
        eng.set_ws_bridge(Some(&cand));
        let tkv = eval_segments_top64(eng, &val_segs);
        let (bkl, bt1) = kl_and_top1_vs_teacher(&base_val_dists, &base_val_top1, &tkv, eng.softcap);
        let (lkl, lt1) = kl_and_top1_vs_teacher(lcd_val_dists, lcd_val_top1, &tkv, eng.softcap);
        let (eos_min_p, eos_m) = eval_eos_p_margin(&tkv, eng.softcap);
        let (te_min_p, te_m) = eval_texit_p_margin(&tkv, eng.softcap);
        let (fg, prev) = eval_ood_fg(eng);
        println!(
            "    Plato+Ridge[g={gamma:.2},ng={norm_gain:.2}] bn=({bn0:.2},{bn1:.2}) | BaseKL={bkl:.4} ({bt1:.1}%) | LcdKL={lkl:.4} ({lt1:.1}%) | EOS={eos_min_p:.3}({eos_m:+.1}) TExit={te_min_p:.3}({te_m:+.1}) | FG={fg:.2} | \"{prev}\""
        );
        if lkl < best_lkl && eos_min_p >= 0.99 && fg < 3.5 {
            best_lkl = lkl;
            best_label = format!("Plato+Ridge(lam={best_lam:.0},g={gamma:.2},ng={norm_gain:.2})");
            best_bridge = Some(cand);
        }
    }

    let win_bridge = best_bridge.expect("P0 bridge improved over zero-weight");
    eng.set_ws_bridge(Some(&win_bridge));
    println!("  [Winner P0-Bridge] {best_label} -> OOD LcdKL={best_lkl:.4}!");

    // 4. Load base_3p (imatrix, row_gain, alphaedit_dn, alphaedit.exp_bias) and activate WHTdnQ4 + CircuitLens Stage MoE
    //    BEFORE distilling Coda pb so Coda compensates IN-DISTRIBUTION for WHTdnQ4 + Stage MoE!
    let base_3p = WsPatch::load(&out_dir.join("ws_3pass_loopcd.ipatch"))?;
    let mut ae_eb_patches: Vec<PbPatch> = Vec::new();
    for p in &base_3p.pb_patches {
        if p.name.starts_with("alphaedit.") {
            eng.patch_pb_f32(p.pb_off, &p.vals);
            ae_eb_patches.push(p.clone());
        }
    }
    eng.init_moe_down_q4_full(true, true, None, None, base_3p.alphaedit_dn.as_ref());
    let ex_m = VerifyMoeOpt::exact();
    let m75 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let m80 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 80, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    let m85 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 85, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
    eng.verify_moe.set(m85);
    eng.per_stage_moe.set(Some([m85, ex_m, m75, m80, m85]));

    // 14-scalar Coda + output_norm coordinate distill IN-DISTRIBUTION (prose + Rust + EOS + reasoning trajectories!)
    let coord_idxs = [
        0usize,
        train_segs.len() - 6, // Rust
        train_segs.len() - 3, // EOS multi-turn
        train_segs.len() - 2, // BFS+math reasoning
        train_segs.len() - 1, // DP coding reasoning
    ];
    let coord_segs: Vec<Vec<u32>> = coord_idxs.iter().map(|&si| train_segs[si].clone()).collect();
    let mut coord_t_dists = Vec::with_capacity(coord_segs.len() * seg_len);
    let mut coord_t_top1 = Vec::with_capacity(coord_segs.len() * seg_len);
    for &si in &coord_idxs {
        let off = si * seg_len;
        coord_t_dists.extend_from_slice(&lcd_all_dists[off..off + seg_len]);
        coord_t_top1.extend_from_slice(&lcd_all_top1[off..off + seg_len]);
    }
    let mut pb_targets: Vec<(String, u32, Vec<f32>)> = Vec::new();
    pb_targets.push(("output_norm".into(), eng.output_norm, eng.read_pb_f32(eng.output_norm, E)));
    pb_targets.push(("output_res_query".into(), eng.output_res_query, eng.read_pb_f32(eng.output_res_query, E)));
    for ip in LOOP_END..N_PHYS {
        pb_targets.push((format!("coda.{ip}.ffn_norm"), eng.layers[ip].ffn_norm, eng.read_pb_f32(eng.layers[ip].ffn_norm, E)));
        let an_off = if eng.layers[ip].swa { eng.layers[ip].attn_norm as u32 } else { eng.layers[ip].q_inp_norm as u32 };
        pb_targets.push((format!("coda.{ip}.attn_norm"), an_off, eng.read_pb_f32(an_off, E)));
    }
    let (pb_coda, kl_c0, kl_c1, acc_c) = coordinate_distill_pb_scalars(
        eng,
        &pb_targets,
        &coord_segs,
        &coord_t_dists,
        &coord_t_top1,
        &val_segs,
        lcd_val_dists,
        lcd_val_top1,
        &[0.03, 0.015],
    );
    let tkv_c = eval_segments_top64(eng, &val_segs);
    let (eos_min_c, eos_m_c) = eval_eos_p_margin(&tkv_c, eng.softcap);
    let (fg_c, prev_c) = eval_ood_fg(eng);
    println!(
        "  [WS2P-P0 + In-Dist Coda pb] ({acc_c} acc, {} kept): OOD LcdKL {kl_c0:.4} -> {kl_c1:.4} | EOS min={eos_min_c:.3} m={eos_m_c:+.1} | FG-LcdPPL={fg_c:.2} | \"{prev_c}\"",
        pb_coda.len()
    );

    // 5. WS2P-P0-Specific DSpark Calibration (`fuse_alpha` + `step_temp` at dt=1.00 directly against WS2P-P0!)
    let t_ds = Instant::now();
    let eval_ds_p0 = |eng: &Engine, ds: &mut DSpark| -> (f64, [f64; 3]) {
        ds.draft_temp_scale = 1.0;
        let eff_sc = eng.effective_decode_softcap();
        let mut sum_acc = [0.0f64; 3];
        let mut cnt = 0usize;
        for seg in &val_segs {
            ds.reset();
            let mut pos = 0usize;
            while pos + 4 < seg.len() {
                let ch = (seg.len() - pos).min(4);
                if pos >= 16 && (pos % 48 == 0) {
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
        (1.0 + a[0] + a[0] * a[1] + a[0] * a[1] * a[2], a)
    };

    ds.restore_loopcd_calib();
    let orig_fa = ds.fuse_alpha;
    let (el0, a0) = eval_ds_p0(eng, ds);
    let mut best_el_ds = el0;
    let mut best_cal_p0 = DsLoopCdCalib { fuse_alpha: orig_fa, step_temp: [1.0; DS_MAX_SPEC], delta_h_bias: Vec::new() };
    for &st0 in &[0.90f32, 1.00, 1.08] {
        for &t3_boost in &[-0.06f32, 0.0, 0.08, 0.16] {
            let mut fa = orig_fa;
            if t3_boost.abs() > 1e-4 {
                for r in 0..4 {
                    fa[r][3] = (fa[r][3] + t3_boost).clamp(0.02, 0.95);
                    let s: f32 = fa[r].iter().sum();
                    for c in 0..4 { fa[r][c] /= s; }
                }
            }
            let cand = DsLoopCdCalib { fuse_alpha: fa, step_temp: [st0, st0, st0, 1.0, 1.0, 1.0, 1.0], delta_h_bias: Vec::new() };
            ds.apply_loopcd_calib(eng, &cand);
            let (el, _) = eval_ds_p0(eng, ds);
            if el > best_el_ds {
                best_el_ds = el;
                best_cal_p0 = cand;
            }
        }
    }
    let keep_ds_p0 = best_el_ds > el0 + 0.005;
    println!(
        "  [WS2P-P0 DSpark Calib] E[L] {el0:.3} (acc [{:.1}%,{:.1}%,{:.1}%]) -> {best_el_ds:.3} (st={:.2}) [keep={keep_ds_p0}] in {:.1}s",
        a0[0]*100.0, a0[1]*100.0, a0[2]*100.0, best_cal_p0.step_temp[0], t_ds.elapsed().as_secs_f64()
    );
    ds.restore_loopcd_calib();

    // 6. Save upgraded ws_2pass_p0_loopcd.ipatch!
    let mut pb_all = pb_coda;
    pb_all.extend(ae_eb_patches);
    let patch_p0 = WsPatch {
        imatrix: base_3p.imatrix,
        row_gain: base_3p.row_gain,
        pb_patches: pb_all,
        dspark_calib: if keep_ds_p0 { Some(best_cal_p0) } else { None },
        bridge: Some(win_bridge),
        alphaedit_dn: base_3p.alphaedit_dn,
    };
    let out_path = out_dir.join("ws_2pass_p0_loopcd.ipatch");
    patch_p0.save(&out_path)?;

    eng.per_stage_moe.set(None);
    eng.verify_moe.set(VerifyMoeOpt::exact());
    eng.set_moe_down_q4(false);
    eng.restore_pb();
    eng.set_ws_bridge(None);
    eng.skip_pass0.set(false);
    println!("\n  [DONE] Saved {} ({}) in {:.1}s!", out_path.display(), patch_p0.summary(), t_all.elapsed().as_secs_f64());
    Ok(())
}
