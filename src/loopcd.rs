//! LoopCD (Loop-wise Contrastive Decoding) for Inkling 2 Mini.
//!
//! Implements the training-free inference-time contrastive decoding methods for Looped Transformers:
//! - **LoopCD-Hidden** (*"Decoding Looped Transformers Better for (Almost) Free"*, Liu et al., Apple,
//!   arXiv:2610.02185; also PolyStrata `--loopcd-hidden`):
//!   Extrapolates the recurrent loop block outputs `(b0, b1)` prior to the 6 coda layers (18..23):
//!   `h' = h_R + omega * (h_R - h_ref)` — zero extra coda, lm_head, or KV-cache overhead.
//! - **LoopCD-Logits (Fixed & Adaptive Margin)** (arXiv:2610.02185; oMLX v0.8.4; capy-flash `--loopcd adaptive`):
//!   Contrasts final post-softcap logits `z_R` against earlier-pass logits `z_ref` (by default evaluated
//!   read-only through Inkling's 6 coda layers + `lm_head` without mutating KV or Conv4 state):
//!   - Fixed: `omega_eff = omega`
//!   - Adaptive: `omega_eff = omega * (1 - (p_{R,(1)} - p_{R,(2)}))` where `p_R = softmax(z_R)`
//!   - Update: `z'(v) = z_R(v) + omega_eff * (z_R(v) - z_ref(v))` for `v in V_head`, else `-inf`.
//! - **Adaptive Plausibility Constraint (APC)** (*"LoopCD: Loop-wise Contrastive Decoding for Improving
//!   Reasoning in Looped Language Models"*, Yu et al., arXiv:2609.24196 Appendix B.1; Li et al. 2023):
//!   `V_head = { v : p_R(v) >= alpha * max_w p_R(w) }` (enabled when `alpha > 0.0`, e.g. `0.1`;
//!   default `0.0` = disabled, matching pure arXiv:2610.02185).

use std::fmt;

/// LoopCD decoding mode (default `Off` = 0.000000 bit-level invariance on all paths).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoopCdMode {
    #[default]
    Off,
    /// Extrapolate recurrent block hidden states `(b0, b1)` before coda layers 18..23 (zero overhead).
    Hidden,
    /// Contrast final logits `z_R` vs early-pass logits `z_ref` with fixed strength `omega`.
    Logits,
    /// Contrast final logits `z_R` vs early-pass logits `z_ref` with adaptive margin strength
    /// `omega_eff = omega * (1 - (p_{R,(1)} - p_{R,(2)}))`.
    Adaptive,
}

impl LoopCdMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "off" | "none" | "0" | "false" => Ok(Self::Off),
            "hidden" | "h" => Ok(Self::Hidden),
            "logits" | "logit" | "fixed" | "static" => Ok(Self::Logits),
            "adaptive" | "adapt" | "auto" | "1" | "true" => Ok(Self::Adaptive),
            other => Err(format!(
                "unknown --loop-cd mode `{other}` (expected: off | hidden | logits | adaptive)"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Hidden => "hidden",
            Self::Logits => "logits",
            Self::Adaptive => "adaptive",
        }
    }
}

impl fmt::Display for LoopCdMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Complete LoopCD runtime configuration (Copy + tiny, stored in `Engine::loopcd: Cell<LoopCdCfg>`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopCdCfg {
    pub mode: LoopCdMode,
    /// Guidance / contrast strength `omega` (or `omega_max` in `Adaptive` mode). Default: `0.5`.
    pub omega: f32,
    /// Adaptive Plausibility Constraint threshold `alpha` in `[0.0, 1.0)`.
    /// Default `0.0` (disabled = pure arXiv:2610.02185); set e.g. `0.1` for arXiv:2609.24196 APC.
    pub alpha: f32,
    /// 0-indexed reference (weak) recurrent loop pass (`0` = Pass 1 of 3 [default], `1` = Pass 2 of 3).
    pub ref_pass: usize,
    /// For `Logits`/`Adaptive`: run Inkling's 6 coda layers (18..23) read-only for `z_ref` (`true`, default)
    /// or project `[emb, prelude, b0_ref, b1_ref]` directly through `output_res_query + output_norm + lm_head` (`false`).
    pub use_coda: bool,
}

impl Default for LoopCdCfg {
    fn default() -> Self {
        Self::off()
    }
}

impl LoopCdCfg {
    pub const fn off() -> Self {
        Self {
            mode: LoopCdMode::Off,
            omega: 0.5,
            alpha: 0.0,
            ref_pass: 0,
            use_coda: true,
        }
    }

    pub const fn hidden(omega: f32) -> Self {
        Self {
            mode: LoopCdMode::Hidden,
            omega,
            alpha: 0.0,
            ref_pass: 0,
            use_coda: true,
        }
    }

    pub const fn logits(omega: f32, alpha: f32) -> Self {
        Self {
            mode: LoopCdMode::Logits,
            omega,
            alpha,
            ref_pass: 0,
            use_coda: true,
        }
    }

    pub const fn adaptive(omega: f32, alpha: f32) -> Self {
        Self {
            mode: LoopCdMode::Adaptive,
            omega,
            alpha,
            ref_pass: 0,
            use_coda: true,
        }
    }

    #[inline]
    pub const fn is_enabled(self) -> bool {
        !matches!(self.mode, LoopCdMode::Off)
    }

    #[inline]
    pub const fn is_hidden(self) -> bool {
        matches!(self.mode, LoopCdMode::Hidden)
    }

    #[inline]
    pub const fn is_logits(self) -> bool {
        matches!(self.mode, LoopCdMode::Logits | LoopCdMode::Adaptive)
    }

    #[inline]
    pub const fn is_adaptive(self) -> bool {
        matches!(self.mode, LoopCdMode::Adaptive)
    }

    /// Sanitize numeric bounds so GPU kernels never see NaN or invalid `alpha`/`ref_pass`.
    pub fn sanitized(mut self) -> Self {
        if !self.omega.is_finite() || self.omega < 0.0 {
            self.omega = 0.0;
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            self.alpha = 0.0;
        } else if self.alpha >= 1.0 {
            self.alpha = 1.0 - 1e-6;
        }
        self
    }

    /// Resolve effective 0-indexed reference pass for a model executing `n_pass` recurrent passes.
    /// Returns `None` when LoopCD is disabled or `n_pass < 2` (no earlier loop exists).
    #[inline]
    pub fn active_ref_pass(self, n_pass: usize) -> Option<usize> {
        if !self.is_enabled() || n_pass < 2 {
            return None;
        }
        Some(self.ref_pass.min(n_pass - 2))
    }

    /// Compact human-readable tag for CLI / TUI telemetry (empty when `Off`).
    pub fn tag(self) -> String {
        if !self.is_enabled() {
            return String::new();
        }
        let mut s = format!("loopcd={}(w={:.2}", self.mode, self.omega);
        if self.is_logits() && self.alpha > 0.0 {
            s.push_str(&format!(",a={:.2}", self.alpha));
        }
        if self.ref_pass != 0 {
            s.push_str(&format!(",p={}", self.ref_pass));
        }
        if self.is_logits() && !self.use_coda {
            s.push_str(",nocoda");
        }
        s.push(')');
        s
    }
}

/// Diagnostic statistics from one `LoopCD-Logits` / `LoopCD-Adaptive` step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopCdStepStats {
    pub omega_eff: f32,
    pub p_top1: f32,
    pub p_top2: f32,
    pub margin: f32,
    pub z_max: f32,
    pub z_thresh: f32,
    pub n_plausible: usize,
}

#[inline]
pub fn apply_softcap(x: f32, softcap: f32) -> f32 {
    if softcap > 0.0 {
        softcap * (x / softcap).tanh()
    } else {
        x
    }
}

/// CPU reference implementation of **LoopCD-Hidden** (`k_loopcd_hidden` in `kernels.metal`):
/// `h_final[i] = h_final[i] + omega * (h_final[i] - h_ref[i])`.
pub fn loopcd_hidden_cpu(h_final: &mut [f32], h_ref: &[f32], omega: f32) {
    assert_eq!(h_final.len(), h_ref.len(), "loopcd_hidden length mismatch");
    for (hr, &hb) in h_final.iter_mut().zip(h_ref.iter()) {
        *hr = *hr + omega * (*hr - hb);
    }
}

/// Compute exact full-vocabulary `(omega_eff, p_top1, p_top2, z_max)` for **LoopCD-Adaptive**
/// over raw (pre-softcap) final-loop logits `z_final_raw`:
/// `p_R = softmax(softcap(z_R))`, `margin = p_{R,(1)} - p_{R,(2)}`,
/// `omega_eff = omega_max * (1.0 - margin).clamp(0.0, 1.0)`.
pub fn loopcd_adaptive_omega(z_final_raw: &[f32], softcap: f32, omega_max: f32) -> (f32, f32, f32, f32) {
    if z_final_raw.is_empty() {
        return (0.0, 0.0, 0.0, f32::NEG_INFINITY);
    }
    let mut top1 = f32::NEG_INFINITY;
    let mut top2 = f32::NEG_INFINITY;
    for &raw in z_final_raw {
        if raw.is_nan() {
            continue;
        }
        let z = apply_softcap(raw, softcap);
        if z >= top1 {
            top2 = top1;
            top1 = z;
        } else if z > top2 {
            top2 = z;
        }
    }
    if !top1.is_finite() {
        return (0.0, 0.0, 0.0, top1);
    }
    let mut sum_exp = 0.0f64;
    for &raw in z_final_raw {
        if raw.is_nan() {
            continue;
        }
        let z = apply_softcap(raw, softcap);
        if z.is_finite() {
            sum_exp += ((z - top1) as f64).exp();
        }
    }
    let inv_z = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
    let p1 = inv_z as f32;
    let p2 = if top2.is_finite() {
        (((top2 - top1) as f64).exp() * inv_z) as f32
    } else {
        0.0
    };
    let margin = (p1 - p2).clamp(0.0, 1.0);
    let omega_eff = omega_max.max(0.0) * (1.0 - margin);
    (omega_eff, p1, p2, top1)
}

/// CPU reference implementation of **LoopCD-Logits** / **LoopCD-Adaptive** with optional
/// Adaptive Plausibility Constraint (`alpha > 0`), matching GPU kernels `k_loopcd_logits_{stats,reduce,apply}`:
///
/// 1. Applies `softcap` (if `> 0`) to both `z_final` and `z_ref`.
/// 2. Computes full-vocab `p_R = softmax(z_R)` -> `p_top1`, `p_top2`, `margin = p_top1 - p_top2`.
/// 3. Computes `omega_eff = omega * (1 - margin)` if `Adaptive`, else `omega`.
/// 4. Computes plausibility cutoff `z_thresh = z_max + ln(alpha)` if `alpha > 0`, else `-inf`.
/// 5. Overwrites `z_final[v]` in-place with post-softcap LoopCD logits (or `-inf` if outside `V_head`).
pub fn loopcd_logits_cpu(
    z_final: &mut [f32],
    z_ref: &[f32],
    cfg: LoopCdCfg,
    softcap: f32,
) -> LoopCdStepStats {
    assert_eq!(z_final.len(), z_ref.len(), "loopcd_logits length mismatch");
    let cfg = cfg.sanitized();
    let (adapt_omega, p1, p2, z_max) = loopcd_adaptive_omega(z_final, softcap, cfg.omega);
    let margin = (p1 - p2).clamp(0.0, 1.0);
    let omega_eff = if cfg.is_adaptive() {
        adapt_omega
    } else if cfg.is_logits() {
        cfg.omega
    } else {
        0.0
    };
    let z_thresh = if cfg.alpha > 0.0 && z_max.is_finite() {
        z_max + cfg.alpha.ln()
    } else {
        f32::NEG_INFINITY
    };

    let sp_start = if z_final.len() > 199_998 { 199_998 } else { usize::MAX };
    let mut n_plausible = 0usize;
    for (idx, (zr_slot, &zb_raw)) in z_final.iter_mut().zip(z_ref.iter()).enumerate() {
        let zr = apply_softcap(*zr_slot, softcap);
        let zb = apply_softcap(zb_raw, softcap);
        if cfg.alpha > 0.0 && zr < z_thresh {
            *zr_slot = f32::NEG_INFINITY;
        } else {
            n_plausible += 1;
            *zr_slot = if idx >= sp_start { zr } else { zr + omega_eff * (zr - zb) };
        }
    }

    LoopCdStepStats {
        omega_eff,
        p_top1: p1,
        p_top2: p2,
        margin,
        z_max,
        z_thresh,
        n_plausible,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn softmax(xs: &[f32]) -> Vec<f32> {
        let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ex: Vec<f32> = xs.iter().map(|&x| if x.is_finite() { (x - m).exp() } else { 0.0 }).collect();
        let s: f32 = ex.iter().sum();
        ex.into_iter().map(|v| v / s).collect()
    }

    #[test]
    fn test_loopcd_cfg_defaults_and_parsing() {
        let off = LoopCdCfg::default();
        assert_eq!(off.mode, LoopCdMode::Off);
        assert!(!off.is_enabled());
        assert!(!off.is_hidden());
        assert!(!off.is_logits());
        assert_eq!(off.active_ref_pass(3), None);
        assert_eq!(off.tag(), "");

        assert_eq!(LoopCdMode::parse("off").unwrap(), LoopCdMode::Off);
        assert_eq!(LoopCdMode::parse("none").unwrap(), LoopCdMode::Off);
        assert_eq!(LoopCdMode::parse("hidden").unwrap(), LoopCdMode::Hidden);
        assert_eq!(LoopCdMode::parse("logits").unwrap(), LoopCdMode::Logits);
        assert_eq!(LoopCdMode::parse("fixed").unwrap(), LoopCdMode::Logits);
        assert_eq!(LoopCdMode::parse("adaptive").unwrap(), LoopCdMode::Adaptive);
        assert!(LoopCdMode::parse("bogus").is_err());

        let mut cfg = LoopCdCfg::adaptive(0.5, 0.1);
        assert_eq!(cfg.active_ref_pass(3), Some(0));
        assert_eq!(cfg.active_ref_pass(2), Some(0));
        assert_eq!(cfg.active_ref_pass(1), None);
        cfg.ref_pass = 5;
        assert_eq!(cfg.active_ref_pass(3), Some(1));
        assert_eq!(cfg.tag(), "loopcd=adaptive(w=0.50,a=0.10,p=5)");

        let bad = LoopCdCfg {
            mode: LoopCdMode::Logits,
            omega: -2.0,
            alpha: 1.5,
            ref_pass: 0,
            use_coda: false,
        }
        .sanitized();
        assert_eq!(bad.omega, 0.0);
        assert!(bad.alpha < 1.0 && bad.alpha > 0.999);
        assert_eq!(bad.tag(), "loopcd=logits(w=0.00,a=1.00,nocoda)");
    }

    #[test]
    fn test_loopcd_hidden_exact_formula() {
        let mut h_r = vec![1.0, -2.0, 0.5, 4.0];
        let h_1 = vec![0.2, -1.0, 0.5, 2.0];
        loopcd_hidden_cpu(&mut h_r, &h_1, 0.5);
        // h' = h_R + 0.5 * (h_R - h_1)
        let expected = [1.4, -2.5, 0.5, 5.0];
        for (a, b) in h_r.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "got {a}, expected {b}");
        }
        // omega == 0 -> exact bit-level invariance
        let mut h0 = vec![3.14159, -0.125];
        let orig = h0.clone();
        loopcd_hidden_cpu(&mut h0, &[99.0, -42.0], 0.0);
        assert_eq!(h0, orig);
    }

    #[test]
    fn test_loopcd_logits_fixed_and_probability_ratio_equivalence() {
        // Verify z' = z_R + omega * (z_R - z_1) yields p'(v) proportional to p_R(v) * (p_R(v)/p_1(v))^omega
        let z_r_orig = vec![2.0f32, 1.8, 0.5, -1.0];
        let z_1 = vec![2.4f32, 0.6, 0.5, -0.2];
        let omega = 0.5f32;

        let p_r = softmax(&z_r_orig);
        let p_1 = softmax(&z_1);
        let mut p_expected: Vec<f32> = p_r
            .iter()
            .zip(p_1.iter())
            .map(|(&pr, &p1)| pr * (pr / p1).powf(omega))
            .collect();
        let sum_e: f32 = p_expected.iter().sum();
        for v in p_expected.iter_mut() {
            *v /= sum_e;
        }

        let mut z_cd = z_r_orig.clone();
        let st = loopcd_logits_cpu(&mut z_cd, &z_1, LoopCdCfg::logits(omega, 0.0), 0.0);
        assert!((st.omega_eff - omega).abs() < 1e-6);
        assert_eq!(st.n_plausible, 4);
        let p_cd = softmax(&z_cd);

        for i in 0..4 {
            assert!(
                (p_cd[i] - p_expected[i]).abs() < 1e-5,
                "idx {i}: got {}, expected {}",
                p_cd[i],
                p_expected[i]
            );
        }
        // Token 1 rose strongly from pass 1 (0.6) -> pass 3 (1.8), while token 0 dropped (2.4 -> 2.0):
        // LoopCD amplifies the refinement trajectory so token 1 overtakes token 0!
        assert!(z_cd[1] > z_cd[0], "expected refined token 1 ({}) > token 0 ({})", z_cd[1], z_cd[0]);
    }

    #[test]
    fn test_loopcd_adaptive_margin_scaling() {
        let omega_max = 0.5f32;

        // Case 1: Very confident final prediction (z_R[0] = 20, others = 0) -> margin ~ 1.0 -> omega_eff ~ 0
        let mut z_conf = vec![20.0f32, 0.0, -5.0, -5.0];
        let z_ref = vec![0.0f32, 20.0, -5.0, -5.0];
        let st_conf = loopcd_logits_cpu(&mut z_conf, &z_ref, LoopCdCfg::adaptive(omega_max, 0.0), 0.0);
        assert!(st_conf.margin > 0.9999, "expected confident margin ~1, got {}", st_conf.margin);
        assert!(st_conf.omega_eff < 1e-4, "expected near-zero omega_eff, got {}", st_conf.omega_eff);
        assert!((z_conf[0] - 20.0).abs() < 1e-2);

        // Case 2: Exact top-2 tie (z_R[0] == z_R[1] == 5.0) -> margin == 0.0 -> omega_eff == omega_max
        let mut z_tie = vec![5.0f32, 5.0, -10.0, -10.0];
        let z_ref_tie = vec![6.0f32, 3.0, -10.0, -10.0];
        let st_tie = loopcd_logits_cpu(&mut z_tie, &z_ref_tie, LoopCdCfg::adaptive(omega_max, 0.0), 0.0);
        assert!(st_tie.margin.abs() < 1e-6, "tie margin must be 0, got {}", st_tie.margin);
        assert!((st_tie.omega_eff - omega_max).abs() < 1e-6);
        // Token 0 fell (6 -> 5): 5 + 0.5*(5-6) = 4.5; Token 1 rose (3 -> 5): 5 + 0.5*(5-3) = 6.0
        assert!((z_tie[0] - 4.5).abs() < 1e-5);
        assert!((z_tie[1] - 6.0).abs() < 1e-5);

        // Case 3: Known exact margin: p = [0.6, 0.3, 0.1] -> margin = 0.3 -> omega_eff = 0.5 * 0.7 = 0.35
        let mut z_mid = vec![0.6f32.ln(), 0.3f32.ln(), 0.1f32.ln()];
        let z_ref_mid = vec![0.0f32, 0.0, 0.0];
        let st_mid = loopcd_logits_cpu(&mut z_mid, &z_ref_mid, LoopCdCfg::adaptive(omega_max, 0.0), 0.0);
        assert!((st_mid.p_top1 - 0.6).abs() < 1e-5);
        assert!((st_mid.p_top2 - 0.3).abs() < 1e-5);
        assert!((st_mid.margin - 0.3).abs() < 1e-5);
        assert!((st_mid.omega_eff - 0.35).abs() < 1e-5);
    }

    #[test]
    fn test_loopcd_plausibility_mask_apc_blocks_tail_amplification() {
        // Token 2 is implausible in final pass (p_R[2] = 0.01 < 0.1 * 0.60 = 0.06),
        // even though amateur z_ref[2] = -50.0 would otherwise create a massive +25.0 contrast boost!
        let p_target = [0.60f32, 0.39, 0.01];
        let z_r_orig: Vec<f32> = p_target.iter().map(|&p| p.ln()).collect();
        let z_ref = vec![0.0f32, -1.0, -50.0];

        // Without APC (alpha = 0.0), token 2 gets amplified to top-1!
        let mut z_no_apc = z_r_orig.clone();
        loopcd_logits_cpu(&mut z_no_apc, &z_ref, LoopCdCfg::logits(0.5, 0.0), 0.0);
        assert!(z_no_apc[2] > z_no_apc[0], "without APC, extreme negative z_ref amplifies tail token");

        // With APC (alpha = 0.1, matching arXiv:2609.24196 Appendix B.1), token 2 is masked to -inf!
        let mut z_apc = z_r_orig.clone();
        let st = loopcd_logits_cpu(&mut z_apc, &z_ref, LoopCdCfg::logits(0.5, 0.1), 0.0);
        assert_eq!(st.n_plausible, 2);
        assert!(z_apc[0].is_finite() && z_apc[1].is_finite());
        assert_eq!(z_apc[2], f32::NEG_INFINITY);
        // Token 1 rose more than token 0, both plausible
        let exp0 = z_r_orig[0] + 0.5 * (z_r_orig[0] - 0.0);
        let exp1 = z_r_orig[1] + 0.5 * (z_r_orig[1] - (-1.0));
        assert!((z_apc[0] - exp0).abs() < 1e-5);
        assert!((z_apc[1] - exp1).abs() < 1e-5);
    }

    #[test]
    fn test_loopcd_softcap_and_edge_cases() {
        // 1. Softcap bounds extreme outliers cleanly with zero NaN/Inf
        let mut z_ext = vec![1000.0f32, 999.0, -1000.0];
        let z_ref = vec![-1000.0f32, 0.0, 1000.0];
        let st = loopcd_logits_cpu(&mut z_ext, &z_ref, LoopCdCfg::adaptive(0.5, 0.0), 30.0);
        assert!(st.omega_eff.is_finite());
        for &v in &z_ext {
            assert!(v.is_finite(), "expected finite softcapped output, got {v}");
        }
        // Softcapped z_R[0] == z_R[1] == 30.0 -> tie -> margin == 0 -> omega_eff == 0.5
        assert!(st.margin < 1e-4);
        assert!((st.omega_eff - 0.5).abs() < 1e-4);

        // 2. Identical z_R == z_ref -> zero contrast drift
        let z_same = vec![4.0f32, 2.5, -1.0];
        let mut z_out = z_same.clone();
        loopcd_logits_cpu(&mut z_out, &z_same, LoopCdCfg::adaptive(0.8, 0.0), 30.0);
        for (a, &b) in z_out.iter().zip(z_same.iter()) {
            let cap_b = apply_softcap(b, 30.0);
            assert!((a - cap_b).abs() < 1e-6);
        }

        // 3. Single-element vocabulary -> p1 = 1, p2 = 0, margin = 1, omega_eff = 0
        let mut z_one = vec![3.5f32];
        let st_one = loopcd_logits_cpu(&mut z_one, &[1.0], LoopCdCfg::adaptive(0.5, 0.1), 0.0);
        assert!((st_one.p_top1 - 1.0).abs() < 1e-6);
        assert_eq!(st_one.p_top2, 0.0);
        assert!((st_one.margin - 1.0).abs() < 1e-6);
        assert_eq!(st_one.omega_eff, 0.0);
        assert_eq!(st_one.n_plausible, 1);
        assert!((z_one[0] - 3.5).abs() < 1e-6);
    }
}
