//! Lossless Speculative Decoding primitives for Inkling 2 Mini:
//!   1. Exact Top-64 Softcap + Nucleus Rejection Sampling (`verify_draft_topk`) — mathematically
//!      100% lossless at both `--greedy` (`temp == 0`) and Inkling's required `temp = 1.0, top_p = 0.95, top_k = 64`!
//!   2. Zero-training `.ikv`-Aware Dual Suffix Automaton (`DualSamDrafter`) — O(1) per-token lookup
//!      over static prompt / mounted `.ikv` token IDs + live generated tokens.

use std::collections::HashMap;

pub const SPEC_TOP_K: usize = 64;
pub const SPEC_MAX_T: usize = 8;

/// Sorted top-64 raw target logits for a single verified position (output of `k_topk_merge`).
#[derive(Clone, Debug)]
pub struct TopKLogits {
    pub vals: [f32; SPEC_TOP_K],
    pub ids: [u32; SPEC_TOP_K],
    pub k: usize,
}

impl Default for TopKLogits {
    fn default() -> Self {
        Self {
            vals: [f32::NEG_INFINITY; SPEC_TOP_K],
            ids: [0; SPEC_TOP_K],
            k: 0,
        }
    }
}

/// A proposed draft sequence of `K` (`1 <= K <= 7`) tokens.
/// When `probs` is `None`, the draft is deterministic (e.g. `.ikv`-SAM lookup: `p(d_i) = 1.0`).
/// When `probs` is `Some`, `probs[i]` holds the draft distribution over the top-K support
/// (exact filtered distribution under the same `temp, top_p, top_k, softcap`, e.g. from DSpark).
#[derive(Clone, Debug)]
pub struct DraftProposal {
    pub tokens: Vec<u32>,
    /// Optional per-position draft distribution `(token_id, prob)` for probabilistic rejection sampling.
    pub dists: Option<Vec<Vec<(u32, f32)>>>,
}

/// Result of lossless speculative verification on `T = K + 1` tokens `[anchor, d_0, ..., d_{K-1}]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyOutcome {
    /// Number of verified tokens committed (`1 <= n_acc <= T`):
    /// `anchor` plus `n_acc - 1` accepted draft tokens.
    pub n_acc: usize,
    /// Next token to become the anchor of the following step (correction token on reject, or bonus token if all accepted).
    pub next_token: u32,
}

// =============================================================================
// Lossless Width-2 Tree Speculative Decoding (SpecInfer / Sequoia Without-Replacement)
// =============================================================================

/// Static rooted tree topology of `T <= 8` nodes (`0` = anchor root, topological order `parent[i] < i`).
/// Every internal node has `1` or `2` children (generalizable to any width `<= 7`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeSpec {
    pub name: &'static str,
    pub n_nodes: usize,
    pub parent: [i8; SPEC_MAX_T],
    pub depth: [u8; SPEC_MAX_T],
    pub anc_mask: [u8; SPEC_MAX_T],
    pub children: Vec<Vec<usize>>,
    /// Ordered list of internal parent nodes that must be evaluated by DSpark's Markov head.
    pub eval_nodes: Vec<usize>,
    /// Maximum depth (`max_i depth[i]`), equal to the number of DSpark `base_logits` slices needed!
    pub max_depth: usize,
}

impl TreeSpec {
    /// Construct a validated `TreeSpec` from `parent` array (`parent[0] = -1`, `0 <= parent[i] < i` for `i >= 1`).
    pub fn from_parents(name: &'static str, parents: &[i8]) -> Self {
        let n_nodes = parents.len();
        assert!((1..=SPEC_MAX_T).contains(&n_nodes), "TreeSpec requires 1..=8 nodes, got {n_nodes}");
        assert_eq!(parents[0], -1, "root node 0 must have parent -1");
        let mut parent = [-1i8; SPEC_MAX_T];
        let mut depth = [0u8; SPEC_MAX_T];
        let mut anc_mask = [0u8; SPEC_MAX_T];
        let mut children = vec![Vec::new(); n_nodes];
        anc_mask[0] = 1u8;
        let mut max_depth = 0usize;
        for i in 1..n_nodes {
            let p = parents[i];
            assert!(p >= 0 && (p as usize) < i, "TreeSpec must be topologically ordered: parent[{i}]={p}");
            let pu = p as usize;
            parent[i] = p;
            depth[i] = depth[pu] + 1;
            anc_mask[i] = anc_mask[pu] | (1u8 << i);
            children[pu].push(i);
            max_depth = max_depth.max(depth[i] as usize);
        }
        let eval_nodes: Vec<usize> = (0..n_nodes).filter(|&u| !children[u].is_empty()).collect();
        Self { name, n_nodes, parent, depth, anc_mask, children, eval_nodes, max_depth }
    }

    /// Standard linear chain of `k` draft tokens (`T = k + 1` nodes: `0 -> 1 -> ... -> k`).
    pub fn chain(k: usize) -> Self {
        assert!(k <= SPEC_MAX_T - 1);
        let mut parents = vec![-1i8; k + 1];
        for i in 1..=k { parents[i] = (i - 1) as i8; }
        Self::from_parents("chain", &parents)
    }

    /// Compact `T = 4` width-2 tree (`0 -> {1, 2}, 1 -> 3`): stays in 1 single 4-query verify tile, only 2 Markov evals!
    pub fn width2_t4() -> Self {
        Self::from_parents("tree4", &[-1, 0, 0, 1])
    }

    /// `T = 5` width-2 tree (`0 -> {1, 2}, 1 -> 3, 2 -> 4`): 3 Markov evals, `max_depth = 2`.
    pub fn width2_t5() -> Self {
        Self::from_parents("tree5", &[-1, 0, 0, 1, 2])
    }

    /// `T = 6` width-2 tree (`0 -> {1, 2}, 1 -> {3, 4}, 2 -> 5`): ONLY 3 Markov evals, `max_depth = 2`!
    pub fn width2_t6() -> Self {
        Self::from_parents("tree6", &[-1, 0, 0, 1, 1, 2])
    }

    /// `T = 6` deep-spine width-2 tree (`0 -> {1, 2}, 1 -> 3, 3 -> 4, 4 -> 5`): 4 Markov evals, `max_depth = 4`, fits `<6>` kernels!
    pub fn width2_spine6() -> Self {
        Self::from_parents("spine6", &[-1, 0, 0, 1, 3, 4])
    }

    /// `T = 7` width-2 tree (`0 -> {1, 2}, 1 -> {3, 4}, 2 -> 5, 3 -> 6`): 4 Markov evals, `max_depth = 3`.
    pub fn width2_t7() -> Self {
        Self::from_parents("tree7", &[-1, 0, 0, 1, 1, 2, 3])
    }

    /// `T = 8` balanced width-2 tree (`0 -> {1, 2}, 1 -> {3, 4}, 2 -> {5, 6}, 3 -> 7`): ONLY 4 Markov evals, `max_depth = 3`!
    pub fn width2_t8() -> Self {
        Self::from_parents("tree8", &[-1, 0, 0, 1, 1, 2, 2, 3])
    }

    /// `T = 8` deep-spine width-2 tree (`0 -> {1, 2}, 1 -> {3, 4}, 2 -> 5, 3 -> 6, 6 -> 7`): 5 Markov evals, `max_depth = 4`!
    pub fn width2_spine8() -> Self {
        Self::from_parents("spine8", &[-1, 0, 0, 1, 1, 2, 3, 6])
    }

    /// Pack 8 x u8 ancestor masks into `(lo, hi)` u32 pair matching `ver_tree_anc` in `verify.metal`.
    #[inline]
    pub fn anc_mask_packed(&self) -> (u32, u32) {
        let lo = u32::from_le_bytes([self.anc_mask[0], self.anc_mask[1], self.anc_mask[2], self.anc_mask[3]]);
        let hi = u32::from_le_bytes([self.anc_mask[4], self.anc_mask[5], self.anc_mask[6], self.anc_mask[7]]);
        (lo, hi)
    }

    /// Pack 8 x u8 node depths into `(lo, hi)` u32 pair matching `ver_tree_dep` in `verify.metal`.
    #[inline]
    pub fn depth_packed(&self) -> (u32, u32) {
        let lo = u32::from_le_bytes([self.depth[0], self.depth[1], self.depth[2], self.depth[3]]);
        let hi = u32::from_le_bytes([self.depth[4], self.depth[5], self.depth[6], self.depth[7]]);
        (lo, hi)
    }

    /// Pack 8 x i8 parent indices (`0xFF` for `-1`, `0..7` for valid parent) into `(lo, hi)` u32 pair for Conv4 kernels.
    #[inline]
    pub fn parent_packed(&self) -> (u32, u32) {
        let lo = u32::from_le_bytes([self.parent[0] as u8, self.parent[1] as u8, self.parent[2] as u8, self.parent[3] as u8]);
        let hi = u32::from_le_bytes([self.parent[4] as u8, self.parent[5] as u8, self.parent[6] as u8, self.parent[7] as u8]);
        (lo, hi)
    }
}

/// Pack an accepted node-index path `path[0..n_acc]` (each in `0..8`) into `(lo, hi)` u32 pair for GPU commit/ingest.
#[inline]
pub fn pack_node_path(path: &[usize]) -> (u32, u32) {
    let mut b = [0u8; 8];
    for (i, &node) in path.iter().take(8).enumerate() {
        b[i] = node as u8;
    }
    (u32::from_le_bytes([b[0], b[1], b[2], b[3]]), u32::from_le_bytes([b[4], b[5], b[6], b[7]]))
}

/// A proposed draft tree rooted at `anchor_tok` (`node_tokens[0] = anchor_tok`, `node_tokens[1..T]` = drafted tokens).
/// For each internal node `u` (having `children[u].len() >= 1`), `node_dists[u]` holds `Some(p_base)` when `temp > 0`,
/// where the children `children[u]` were sampled **without replacement** from `p_base`!
#[derive(Clone, Debug)]
pub struct TreeDraftProposal {
    pub tree: TreeSpec,
    /// Length `tree.n_nodes`: `node_tokens[0]` is `anchor_tok`, `node_tokens[i]` (`i >= 1`) is the drafted token at node `i`.
    pub node_tokens: Vec<u32>,
    /// Length `tree.n_nodes`: `node_dists[u]` is `Some(p_base)` for every internal node `u` in stochastic mode.
    pub node_dists: Vec<Option<Vec<(u32, f32)>>>,
}

/// Result of lossless tree speculative verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeVerifyOutcome {
    /// Accepted node indices along the verified root-to-node path (`path[0] == 0`, length `1 <= n_acc <= max_depth + 1`).
    pub path: Vec<usize>,
    /// Accepted draft tokens (`node_tokens[path[1..]]`, length `path.len() - 1`).
    pub accepted_drafts: Vec<u32>,
    /// Next token (correction token on reject, or bonus token on leaf accept) to become the next step's anchor.
    pub next_token: u32,
}

impl TreeVerifyOutcome {
    #[inline]
    pub fn n_acc(&self) -> usize {
        self.path.len()
    }
}

/// Speculative acceptance policy for stochastic decoding (`temp > 0`).
///
/// - `AcceptPolicy::exact()` (default): 100% mathematically lossless Leviathan / Sequoia rejection sampling.
/// - `alpha_mul > 1.0`: bounded-KL multiplier (`accept_prob = min(1, alpha_mul * q_d / p_d)` whenever `q_d > 0`).
/// - `ears_lambda > 0.0`: uncertainty-scaled stochastic EARS (`alpha_eff = alpha_mul + ears_lambda * (1 - q_max)`).
///   Smoothly boosts acceptance when target is uncertain without ever hard-locking like deterministic `min_p`.
/// - `typical_eps > 0.0`: Medusa/EAGLE-2 typical acceptance (`q_d >= min(eps, delta * exp(-H(q)))`).
/// - `min_p_ratio > 0.0`: relative target-peak margin (`q_d >= min_p_ratio * q_max`).
/// - `sam_anti_loop`: when `true`, any drafted position continuing a `>= 3`-token verbatim repeat in `dynamic_sam`
///   forces exact acceptance (`alpha_eff = 1.0`, no `typical`/`min_p` bypass), making absorbing loop lock-in impossible!
///
/// All relaxed modes ALWAYS reject tokens outside the target's filtered `(top_k, top_p)` support (`q_d <= 0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcceptPolicy {
    pub alpha_mul: f32,
    pub typical_eps: f32,
    pub typical_delta: f32,
    pub min_p_ratio: f32,
    pub ears_lambda: f32,
    pub sam_anti_loop: bool,
}

impl Default for AcceptPolicy {
    fn default() -> Self {
        Self::exact()
    }
}

impl AcceptPolicy {
    pub const fn exact() -> Self {
        Self { alpha_mul: 1.0, typical_eps: 0.0, typical_delta: 0.0, min_p_ratio: 0.0, ears_lambda: 0.0, sam_anti_loop: false }
    }

    pub const fn bounded_kl(alpha_mul: f32) -> Self {
        Self { alpha_mul, typical_eps: 0.0, typical_delta: 0.0, min_p_ratio: 0.0, ears_lambda: 0.0, sam_anti_loop: true }
    }

    pub const fn ears(lambda: f32) -> Self {
        Self { alpha_mul: 1.0, typical_eps: 0.0, typical_delta: 0.0, min_p_ratio: 0.0, ears_lambda: lambda, sam_anti_loop: true }
    }

    pub const fn ears_with_alpha(alpha_mul: f32, lambda: f32) -> Self {
        Self { alpha_mul, typical_eps: 0.0, typical_delta: 0.0, min_p_ratio: 0.0, ears_lambda: lambda, sam_anti_loop: true }
    }

    pub const fn typical(eps: f32, delta: f32) -> Self {
        Self { alpha_mul: 1.0, typical_eps: eps, typical_delta: delta, min_p_ratio: 0.0, ears_lambda: 0.0, sam_anti_loop: true }
    }

    pub const fn min_p(ratio: f32) -> Self {
        Self { alpha_mul: 1.0, typical_eps: 0.0, typical_delta: 0.0, min_p_ratio: ratio, ears_lambda: 0.0, sam_anti_loop: true }
    }

    pub const fn with_sam_anti_loop(mut self, on: bool) -> Self {
        self.sam_anti_loop = on;
        self
    }

    #[inline]
    pub fn is_exact(&self) -> bool {
        self.alpha_mul <= 1.0 && self.ears_lambda <= 0.0 && self.typical_eps <= 0.0 && self.min_p_ratio <= 0.0
    }
}

#[inline]
fn should_accept_relaxed(
    q: &[(u32, f32)],
    q_d: f32,
    p_d: f32,
    policy: AcceptPolicy,
    rng_state: &mut u64,
) -> bool {
    if q_d <= 0.0 {
        // Still advance RNG identically when exact, or reject immediately for out-of-support tokens
        let _ = next_u01(rng_state);
        return false;
    }
    let q_max = if policy.ears_lambda > 0.0 || policy.min_p_ratio > 0.0 {
        q.iter().map(|&(_, qx)| qx).fold(0.0f32, f32::max)
    } else {
        0.0f32
    };
    let mul = policy.alpha_mul.max(1.0) + policy.ears_lambda.max(0.0) * (1.0 - q_max).clamp(0.0, 1.0);
    let accept_prob = if p_d <= 0.0 {
        1.0f32
    } else {
        (mul * q_d / p_d).min(1.0)
    };
    let u = next_u01(rng_state);
    if u <= accept_prob {
        return true;
    }
    if policy.typical_eps > 0.0 {
        let mut h = 0.0f32;
        for &(_, qx) in q {
            if qx > 1e-12 {
                h -= qx * qx.ln();
            }
        }
        let thr = policy.typical_eps.min(policy.typical_delta * (-h).exp());
        if q_d >= thr {
            return true;
        }
    }
    if policy.min_p_ratio > 0.0 && q_d >= policy.min_p_ratio * q_max {
        return true;
    }
    false
}

/// Exact lossless SpecInfer / Sequoia without-replacement multi-step residual tree verification.
///
/// - Guarantees **100% bit-exact greedy parity** when `temp <= 0.0`.
/// - Guarantees **100% mathematically exact target distribution invariance** at ANY `temp > 0.0, top_p, top_k, softcap`,
///   even when the drafter uses calibrated `draft_temp != temp` or `draft_top_p != top_p`!
pub fn verify_tree_topk(
    target_top64: &[TopKLogits],
    draft: &TreeDraftProposal,
    temp: f32,
    top_p: f32,
    top_k: usize,
    softcap_val: f32,
    rng_state: &mut u64,
) -> TreeVerifyOutcome {
    verify_tree_topk_with_policy(
        target_top64, draft, temp, top_p, top_k, softcap_val, AcceptPolicy::exact(), rng_state,
    )
}

/// Tree verification supporting both exact lossless (`AcceptPolicy::exact()`) and bounded-KL/typical acceptance.
#[allow(clippy::too_many_arguments)]
pub fn verify_tree_topk_with_policy(
    target_top64: &[TopKLogits],
    draft: &TreeDraftProposal,
    temp: f32,
    top_p: f32,
    top_k: usize,
    softcap_val: f32,
    policy: AcceptPolicy,
    rng_state: &mut u64,
) -> TreeVerifyOutcome {
    let t = draft.tree.n_nodes;
    assert_eq!(target_top64.len(), t, "expected T target logit rows for tree");
    assert_eq!(draft.node_tokens.len(), t, "expected T node tokens for tree");

    let mut path = Vec::with_capacity(draft.tree.max_depth + 1);
    let mut accepted_drafts = Vec::with_capacity(draft.tree.max_depth);
    let mut u = 0usize;
    path.push(0);

    // Greedy path: exact argmax walk down the tree
    if temp <= 0.0 {
        loop {
            let t_best = target_top64[u].ids[0];
            let mut matched = None;
            for &c in &draft.tree.children[u] {
                if draft.node_tokens[c] == t_best {
                    matched = Some(c);
                    break;
                }
            }
            if let Some(c) = matched {
                path.push(c);
                accepted_drafts.push(t_best);
                u = c;
            } else {
                return TreeVerifyOutcome { path, accepted_drafts, next_token: t_best };
            }
        }
    }

    // Stochastic exact lossless SpecInfer / Sequoia without-replacement residual verification
    loop {
        let q0 = filtered_target_dist(&target_top64[u], temp, top_p, top_k, softcap_val);
        let children = &draft.tree.children[u];
        if children.is_empty() {
            let u_bonus = next_u01(rng_state);
            return TreeVerifyOutcome {
                path,
                accepted_drafts,
                next_token: sample_categorical(&q0, u_bonus),
            };
        }

        let p_base = draft.node_dists.get(u).and_then(|o| o.as_ref());
        let mut q_cur = q0;
        let mut excluded: Vec<u32> = Vec::with_capacity(children.len());
        let mut accepted_child: Option<(usize, u32)> = None;

        for &c in children {
            let d_tok = draft.node_tokens[c];

            // Build conditional draft distribution p_j(· | excluded) for without-replacement child j
            let p_j_storage: Option<Vec<(u32, f32)>> = if let Some(pb) = p_base {
                if excluded.is_empty() {
                    Some(pb.clone())
                } else {
                    let mut rem_sum = 0.0f32;
                    let mut filt = Vec::with_capacity(pb.len());
                    for &(id, p) in pb {
                        if !excluded.contains(&id) {
                            filt.push((id, p));
                            rem_sum += p;
                        }
                    }
                    if rem_sum <= 1e-9 {
                        // Draft distribution exhausted all probability mass on earlier rejected siblings
                        break;
                    }
                    let inv = 1.0 / rem_sum;
                    for item in &mut filt { item.1 *= inv; }
                    Some(filt)
                }
            } else {
                // Deterministic sibling (e.g. SAM): if duplicate of already-excluded token, skip
                if excluded.contains(&d_tok) {
                    continue;
                }
                None
            };

            let q_d = q_cur.iter().find(|&&(id, _)| id == d_tok).map_or(0.0f32, |&(_, p)| p);
            let p_d = match p_j_storage.as_deref() {
                Some(pj) => pj.iter().find(|&&(id, _)| id == d_tok).map_or(0.0f32, |&(_, p)| p),
                None => 1.0f32,
            };

            // Deterministic drafters (e.g. SAM suffix-match repeats, `p_base.is_none()`) MUST always use exact
            // acceptance so relaxed policies (`min_p`/`typical`) never lock repeated phrases into a 100% loop!
            let accepted = if policy.is_exact() || p_base.is_none() {
                let accept_prob = if p_d <= 0.0 {
                    0.0f32
                } else {
                    (q_d / p_d).min(1.0)
                };
                next_u01(rng_state) <= accept_prob
            } else {
                should_accept_relaxed(&q_cur, q_d, p_d, policy, rng_state)
            };

            if accepted {
                accepted_child = Some((c, d_tok));
                break;
            }

            // Rejected child c -> compute exact residual q_next = norm(max(0, q_cur - p_j))
            let mut res: Vec<(u32, f32)> = Vec::with_capacity(q_cur.len());
            let mut r_sum = 0.0f32;
            for &(id, qx) in &q_cur {
                let px = match p_j_storage.as_deref() {
                    Some(pj) => pj.iter().find(|&&(tid, _)| tid == id).map_or(0.0f32, |&(_, p)| p),
                    None => if id == d_tok { 1.0 } else { 0.0 },
                };
                let diff = (qx - px).max(0.0);
                if diff > 0.0 {
                    res.push((id, diff));
                    r_sum += diff;
                }
            }
            excluded.push(d_tok);
            if r_sum > 1e-20 {
                let inv_r = 1.0 / r_sum;
                for r in &mut res { r.1 *= inv_r; }
                q_cur = res;
            } else {
                // Exact numerical tie (p_j == q_cur): stop sibling loop and draw directly from q_cur
                break;
            }
        }

        if let Some((c, tok)) = accepted_child {
            path.push(c);
            accepted_drafts.push(tok);
            u = c;
        } else {
            let u_corr = next_u01(rng_state);
            return TreeVerifyOutcome {
                path,
                accepted_drafts,
                next_token: sample_categorical(&q_cur, u_corr),
            };
        }
    }
}

#[inline]
fn softcap(x: f32, cap: f32) -> f32 {
    if cap > 0.0 { cap * (x / cap).tanh() } else { x }
}

/// Exact filtered target distribution matching `Sampler::sample` (`softcap`, `top_k`, `temp`, `top_p`).
pub fn filtered_target_dist(
    tk: &TopKLogits,
    temp: f32,
    top_p: f32,
    top_k: usize,
    cap: f32,
) -> Vec<(u32, f32)> {
    let k = tk.k.min(top_k).min(SPEC_TOP_K);
    if k == 0 {
        return Vec::new();
    }
    let inv_t = 1.0 / temp.max(1e-6);
    let max_sc = softcap(tk.vals[0], cap) * inv_t;
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(k);
    let mut sum = 0.0f32;
    for i in 0..k {
        let p = (softcap(tk.vals[i], cap) * inv_t - max_sc).exp();
        probs.push((tk.ids[i], p));
        sum += p;
    }
    let inv_s = 1.0 / sum.max(1e-20);
    for p in &mut probs {
        p.1 *= inv_s;
    }
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let sum2: f32 = probs.iter().map(|x| x.1).sum::<f32>().max(1e-20);
        for p in &mut probs {
            p.1 /= sum2;
        }
    }
    probs
}

/// Deterministic xorshift/splitmix64 PRNG step returning uniform `u in [0, 1)`.
#[inline]
pub fn next_u01(rng_state: &mut u64) -> f32 {
    *rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *rng_state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) / ((1u32 << 24) as f32)
}

#[inline]
fn sample_categorical(dist: &[(u32, f32)], u: f32) -> u32 {
    let mut acc = 0.0f32;
    for &(id, p) in dist {
        acc += p;
        if u <= acc {
            return id;
        }
    }
    dist.last().map_or(0, |&(id, _)| id)
}

/// Exact lossless Leviathan / Chen speculative rejection sampling over Top-64 target logits.
///
/// - `target_top64`: length `T = K + 1`, where `target_top64[i]` is the target distribution
///   predicting token `p0 + i + 1` (i.e. `target_top64[0]` verifies `draft.tokens[0]`, ...,
///   `target_top64[K]` provides the free bonus token when all `K` drafts are accepted).
/// - Guarantees **exact bit-for-bit greedy parity** when `temp <= 0.0`, and **exact mathematical
///   target distribution invariance** for any `temp > 0.0, top_p, top_k, softcap`!
pub fn verify_draft_topk(
    target_top64: &[TopKLogits],
    draft: &DraftProposal,
    temp: f32,
    top_p: f32,
    top_k: usize,
    softcap_val: f32,
    rng_state: &mut u64,
) -> VerifyOutcome {
    verify_draft_topk_with_policy(
        target_top64, draft, temp, top_p, top_k, softcap_val, AcceptPolicy::exact(), rng_state,
    )
}

/// Linear-chain verification supporting both exact lossless (`AcceptPolicy::exact()`) and relaxed acceptance.
#[allow(clippy::too_many_arguments)]
pub fn verify_draft_topk_with_policy(
    target_top64: &[TopKLogits],
    draft: &DraftProposal,
    temp: f32,
    top_p: f32,
    top_k: usize,
    softcap_val: f32,
    policy: AcceptPolicy,
    rng_state: &mut u64,
) -> VerifyOutcome {
    verify_draft_topk_with_policy_masked(
        target_top64, draft, temp, top_p, top_k, softcap_val, policy, 0, rng_state,
    )
}

/// Linear-chain verification with per-position `sam_repeat_mask`: when `policy.sam_anti_loop` is enabled
/// and bit `i` is set, position `i` forces 100% exact rejection sampling (`alpha=1.0`, no `min_p`/`typical` bypass).
#[allow(clippy::too_many_arguments)]
pub fn verify_draft_topk_with_policy_masked(
    target_top64: &[TopKLogits],
    draft: &DraftProposal,
    temp: f32,
    top_p: f32,
    top_k: usize,
    softcap_val: f32,
    policy: AcceptPolicy,
    sam_repeat_mask: u32,
    rng_state: &mut u64,
) -> VerifyOutcome {
    let k = draft.tokens.len();
    assert_eq!(target_top64.len(), k + 1, "expected K+1 target logit rows");

    // Greedy path: exact argmax comparison (100% bit-exact parity)
    if temp <= 0.0 {
        for i in 0..k {
            let t_best = target_top64[i].ids[0];
            if draft.tokens[i] != t_best {
                return VerifyOutcome {
                    n_acc: i + 1,
                    next_token: t_best,
                };
            }
        }
        return VerifyOutcome {
            n_acc: k + 1,
            next_token: target_top64[k].ids[0],
        };
    }

    // Probabilistic path (exact Leviathan et al. 2023 or bounded-KL/typical acceptance)
    for i in 0..k {
        let d_tok = draft.tokens[i];
        let q = filtered_target_dist(&target_top64[i], temp, top_p, top_k, softcap_val);
        let q_d = q.iter().find(|&&(id, _)| id == d_tok).map_or(0.0f32, |&(_, p)| p);

        let p_dist = draft.dists.as_ref().and_then(|ds| ds.get(i));
        let p_d = match p_dist {
            Some(pd) => pd.iter().find(|&&(id, _)| id == d_tok).map_or(0.0f32, |&(_, p)| p),
            None => 1.0f32, // deterministic drafter (e.g., SAM lookup): p(d_tok) = 1
        };

        // Deterministic drafters (e.g. SAM suffix-match repeats, `p_dist.is_none()`) AND any drafted token continuing
        // a >= 3-token verbatim repeat (`sam_anti_loop` gate) MUST always use exact acceptance so relaxed policies
        // (`ears`/`min_p`/`typical`) can never lock repeated phrases into a 100% absorbing loop!
        let force_exact = policy.is_exact()
            || p_dist.is_none()
            || (policy.sam_anti_loop && i < 32 && ((sam_repeat_mask >> i) & 1 != 0));
        let accepted = if force_exact {
            let accept_prob = if p_d <= 0.0 {
                if q_d > 0.0 { 1.0 } else { 0.0 }
            } else {
                (q_d / p_d).min(1.0)
            };
            next_u01(rng_state) <= accept_prob
        } else {
            should_accept_relaxed(&q, q_d, p_d, policy, rng_state)
        };

        if accepted {
            continue;
        }

        // Rejected at position i -> sample exact residual r(x) = norm(max(0, q(x) - p(x)))
        let mut res: Vec<(u32, f32)> = Vec::with_capacity(q.len());
        let mut r_sum = 0.0f32;
        for &(id, qx) in &q {
            let px = match p_dist {
                Some(pd) => pd.iter().find(|&&(tid, _)| tid == id).map_or(0.0f32, |&(_, p)| p),
                None => if id == d_tok { 1.0 } else { 0.0 },
            };
            let diff = (qx - px).max(0.0);
            if diff > 0.0 {
                res.push((id, diff));
                r_sum += diff;
            }
        }
        let u2 = next_u01(rng_state);
        let corr = if r_sum > 1e-20 {
            for r in &mut res {
                r.1 /= r_sum;
            }
            sample_categorical(&res, u2)
        } else {
            // Degenerate numerical tie: fall back to q directly
            sample_categorical(&q, u2)
        };
        return VerifyOutcome {
            n_acc: i + 1,
            next_token: corr,
        };
    }

    // All K drafts accepted -> sample free bonus token from target_top64[K]
    let q_bonus = filtered_target_dist(&target_top64[k], temp, top_p, top_k, softcap_val);
    let u_bonus = next_u01(rng_state);
    VerifyOutcome {
        n_acc: k + 1,
        next_token: sample_categorical(&q_bonus, u_bonus),
    }
}

// =============================================================================
// Zero-Training `.ikv`-Aware Dual Suffix Automaton (SAM-Decoding)
// =============================================================================

#[derive(Clone, Debug)]
struct SamState {
    len: usize,
    link: i32,
    /// End position (0-based token index in `tokens`) of the most recent occurrence reaching this state.
    end_pos: usize,
    next: HashMap<u32, usize>,
}

/// Linear-time `O(1)` amortized Suffix Automaton over a `u32` token stream.
#[derive(Clone, Debug)]
pub struct TokenSam {
    states: Vec<SamState>,
    tokens: Vec<u32>,
    last: usize,
    /// Online cursor state tracking the longest suffix of the live generation stream matching this SAM.
    cur_state: usize,
    cur_match_len: usize,
}

impl TokenSam {
    pub fn new() -> Self {
        Self {
            states: vec![SamState {
                len: 0,
                link: -1,
                end_pos: 0,
                next: HashMap::new(),
            }],
            tokens: Vec::new(),
            last: 0,
            cur_state: 0,
            cur_match_len: 0,
        }
    }

    pub fn clear(&mut self) {
        self.states.clear();
        self.states.push(SamState {
            len: 0,
            link: -1,
            end_pos: 0,
            next: HashMap::new(),
        });
        self.tokens.clear();
        self.last = 0;
        self.cur_state = 0;
        self.cur_match_len = 0;
    }

    pub fn len_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// Extend the SAM corpus by one token (also usable for streaming mounted `.ikv` cartridges!).
    pub fn push_corpus_token(&mut self, tok: u32) {
        let pos = self.tokens.len();
        self.tokens.push(tok);

        let cur = self.states.len();
        let new_len = self.states[self.last].len + 1;
        self.states.push(SamState {
            len: new_len,
            link: 0,
            end_pos: pos,
            next: HashMap::new(),
        });

        let mut p = self.last as i32;
        while p >= 0 && !self.states[p as usize].next.contains_key(&tok) {
            self.states[p as usize].next.insert(tok, cur);
            p = self.states[p as usize].link;
        }
        if p == -1 {
            self.states[cur].link = 0;
        } else {
            let q = self.states[p as usize].next[&tok];
            if self.states[p as usize].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
            } else {
                let clone = self.states.len();
                let mut cloned = self.states[q].clone();
                cloned.len = self.states[p as usize].len + 1;
                self.states.push(cloned);
                while p >= 0 && self.states[p as usize].next.get(&tok).copied() == Some(q) {
                    self.states[p as usize].next.insert(tok, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
            }
        }
        self.last = cur;
        // Propagate most recent end_pos up a few suffix links so lookups prefer latest occurrences
        let mut up = self.states[cur].link;
        let mut hops = 0usize;
        while up > 0 && hops < 16 {
            self.states[up as usize].end_pos = pos;
            up = self.states[up as usize].link;
            hops += 1;
        }
    }

    pub fn extend_corpus(&mut self, toks: &[u32]) {
        self.tokens.reserve(toks.len());
        self.states.reserve(toks.len() * 2);
        for &t in toks {
            self.push_corpus_token(t);
        }
    }

    /// Reset online matching cursor (e.g. at turn start).
    pub fn reset_cursor(&mut self) {
        self.cur_state = 0;
        self.cur_match_len = 0;
    }

    /// Advance the online matching cursor by one observed token (`O(1)` amortized).
    pub fn step_cursor(&mut self, tok: u32) {
        if self.tokens.is_empty() {
            return;
        }
        let mut st = self.cur_state;
        let mut ml = self.cur_match_len;
        while st != 0 && !self.states[st].next.contains_key(&tok) {
            let link = self.states[st].link;
            if link < 0 {
                st = 0;
                ml = 0;
                break;
            }
            st = link as usize;
            ml = self.states[st].len;
        }
        if let Some(&nxt) = self.states[st].next.get(&tok) {
            self.cur_state = nxt;
            self.cur_match_len = ml + 1;
        } else {
            self.cur_state = 0;
            self.cur_match_len = 0;
        }
    }

    /// Zero-allocation lookahead: returns a bitmask where bit `i` is set iff `draft_toks[i]` extends a
    /// `>= min_len`-token verbatim suffix match already present earlier in this automaton.
    pub fn repeat_mask_for_draft(&self, draft_toks: &[u32], min_len: usize) -> u32 {
        if self.tokens.is_empty() || draft_toks.is_empty() {
            return 0;
        }
        let mut st = self.cur_state;
        let mut ml = self.cur_match_len;
        let mut mask = 0u32;
        for (i, &tok) in draft_toks.iter().take(32).enumerate() {
            while st != 0 && !self.states[st].next.contains_key(&tok) {
                let link = self.states[st].link;
                if link < 0 {
                    st = 0;
                    ml = 0;
                    break;
                }
                st = link as usize;
                ml = self.states[st].len;
            }
            if let Some(&nxt) = self.states[st].next.get(&tok) {
                if ml >= min_len {
                    mask |= 1u32 << i;
                }
                st = nxt;
                ml += 1;
            } else {
                st = 0;
                ml = 0;
            }
        }
        mask
    }

    /// Query up to `max_k` continuation tokens after the current matched suffix.
    /// Returns `(match_len, continuation_tokens)` if `match_len >= min_match`.
    pub fn propose(&self, min_match: usize, max_k: usize) -> Option<(usize, Vec<u32>)> {
        if self.cur_match_len < min_match || max_k == 0 {
            return None;
        }
        let start = self.states[self.cur_state].end_pos + 1;
        if start >= self.tokens.len() {
            return None;
        }
        let end = (start + max_k).min(self.tokens.len());
        Some((self.cur_match_len, self.tokens[start..end].to_vec()))
    }
}

impl Default for TokenSam {
    fn default() -> Self {
        Self::new()
    }
}

/// Dual Suffix Automaton combining:
/// - `static_sam`: prompt tokens + all mounted `.ikv` cartridge token IDs (zero re-tokenization!),
/// - `dynamic_sam`: tokens generated so far in the current session (captures self-repetition, tool schemas, JSON).
#[derive(Clone, Debug)]
pub struct DualSamDrafter {
    pub static_sam: TokenSam,
    pub dynamic_sam: TokenSam,
    pub min_match: usize,
    pub max_k: usize,
}

impl DualSamDrafter {
    pub fn new(min_match: usize, max_k: usize) -> Self {
        Self {
            static_sam: TokenSam::new(),
            dynamic_sam: TokenSam::new(),
            min_match: min_match.max(1),
            max_k: max_k.clamp(1, SPEC_MAX_T - 1),
        }
    }

    pub fn clear(&mut self) {
        self.static_sam.clear();
        self.dynamic_sam.clear();
    }

    /// Feed static prompt or mounted `.ikv` cartridge tokens (separating files with a sentinel `u32::MAX`
    /// so matches never bridge across unrelated file boundaries!).
    pub fn add_static_tokens(&mut self, toks: &[u32]) {
        if self.static_sam.len_tokens() > 0 {
            self.static_sam.push_corpus_token(u32::MAX);
        }
        self.static_sam.extend_corpus(toks);
    }

    /// Prime cursors with the tail of the prompt before starting generation.
    pub fn prime_cursors(&mut self, tail_toks: &[u32]) {
        self.static_sam.reset_cursor();
        self.dynamic_sam.reset_cursor();
        for &t in tail_toks {
            self.static_sam.step_cursor(t);
            self.dynamic_sam.step_cursor(t);
        }
    }

    /// Commit one accepted token into both cursors + the dynamic automaton.
    pub fn observe_committed(&mut self, tok: u32) {
        self.static_sam.step_cursor(tok);
        self.dynamic_sam.step_cursor(tok);
        self.dynamic_sam.push_corpus_token(tok);
    }

    /// Anti-loop repeat bitmask over `draft_toks` using `dynamic_sam` (`min_len = 3` generated-token repeats).
    pub fn repeat_mask_for_draft(&self, draft_toks: &[u32]) -> u32 {
        self.dynamic_sam.repeat_mask_for_draft(draft_toks, 3)
    }

    /// Query the best draft proposal (prefers longest match, breaking ties in favor of dynamic SAM).
    /// Returns `(match_len, DraftProposal)` if `match_len >= min_match`.
    pub fn propose(&self) -> Option<(usize, DraftProposal)> {
        let s = self.static_sam.propose(self.min_match, self.max_k);
        let d = self.dynamic_sam.propose(self.min_match, self.max_k);
        let best = match (s, d) {
            (Some((sl, st)), Some((dl, dt))) => {
                if dl >= sl { Some((dl, dt)) } else { Some((sl, st)) }
            }
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        };
        best.and_then(|(ml, mut toks)| {
            // Truncate before any file-boundary sentinel
            if let Some(pos) = toks.iter().position(|&t| t == u32::MAX) {
                toks.truncate(pos);
            }
            if toks.is_empty() {
                None
            } else {
                Some((ml, DraftProposal { tokens: toks, dists: None }))
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dual_sam_matches_ikv_and_respects_file_boundaries() {
        let mut sam = DualSamDrafter::new(3, 5);
        // Simulate two mounted `.ikv` files
        sam.add_static_tokens(&[10, 20, 30, 40, 50, 60, 70, 80]);
        sam.add_static_tokens(&[100, 200, 300, 400, 500]);
        sam.prime_cursors(&[10, 20, 30]);
        let (ml, prop) = sam.propose().expect("expected 3-tok match");
        assert_eq!(ml, 3);
        assert_eq!(prop.tokens, vec![40, 50, 60, 70, 80]);

        // Ensure proposals never cross the sentinel between file 1 and file 2
        sam.prime_cursors(&[60, 70, 80]);
        assert!(sam.propose().is_none());
    }

    #[test]
    fn test_lossless_rejection_sampling_distribution_invariance() {
        // Target distribution q over 4 tokens: [0.50, 0.25, 0.15, 0.10]
        // Construct raw logits whose softmax (with cap=0, temp=1.0) equals q
        let q_true = [0.50f32, 0.25, 0.15, 0.10];
        let mut tk = TopKLogits::default();
        tk.k = 4;
        for i in 0..4 {
            tk.ids[i] = i as u32;
            tk.vals[i] = q_true[i].ln();
        }
        // Skewed draft distribution p = [0.20, 0.50, 0.20, 0.10]
        let p_draft = vec![(0u32, 0.20f32), (1, 0.50), (2, 0.20), (3, 0.10)];
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut counts = [0usize; 4];
        let trials = 120_000usize;
        for _ in 0..trials {
            let u = next_u01(&mut rng);
            let d_tok = sample_categorical(&p_draft, u);
            let prop = DraftProposal {
                tokens: vec![d_tok],
                dists: Some(vec![p_draft.clone()]),
            };
            let out = verify_draft_topk(&[tk.clone(), tk.clone()], &prop, 1.0, 1.0, 64, 0.0, &mut rng);
            let emitted = if out.n_acc == 2 { d_tok } else { out.next_token };
            counts[emitted as usize] += 1;
        }
        for i in 0..4 {
            let emp = counts[i] as f32 / trials as f32;
            assert!(
                (emp - q_true[i]).abs() < 0.006,
                "token {i}: empirical {emp:.4} drifted from exact target {:.4}",
                q_true[i]
            );
        }
    }

    #[test]
    fn test_lossless_tree_without_replacement_invariance() {
        // Verify exact mathematical target distribution invariance for SpecInfer / Sequoia
        // width-2 WITHOUT-REPLACEMENT tree speculative verification across 200,000 trials!
        // Also verify that width-2 without-replacement STRICTLY lifts acceptance rate over 1-child chain!
        let q_true = [0.42f32, 0.28, 0.18, 0.08, 0.04];
        let mut tk = TopKLogits::default();
        tk.k = 5;
        for i in 0..5 {
            tk.ids[i] = i as u32;
            tk.vals[i] = q_true[i].ln();
        }
        // Heavily skewed draft distribution p (even sharper/shifted than q — like calibrated draft_temp!)
        let p_draft = vec![(0u32, 0.18f32), (1, 0.48), (2, 0.22), (3, 0.09), (4, 0.03)];
        let tree = TreeSpec::from_parents("w2_test", &[-1, 0, 0]);
        assert_eq!(tree.anc_mask[0], 0b001);
        assert_eq!(tree.anc_mask[1], 0b011);
        assert_eq!(tree.anc_mask[2], 0b101);
        assert_eq!(tree.depth[..3], [0, 1, 1]);

        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let mut counts = [0usize; 5];
        let mut accepted = 0usize;
        let trials = 200_000usize;
        for _ in 0..trials {
            // Sample c1 ~ p_draft
            let u0 = next_u01(&mut rng);
            let c1 = sample_categorical(&p_draft, u0);
            // Sample c2 ~ p_draft(. | != c1) WITHOUT REPLACEMENT
            let rem_mass: f32 = p_draft.iter().filter(|&&(id, _)| id != c1).map(|&(_, p)| p).sum();
            let u1 = next_u01(&mut rng) * rem_mass;
            let mut acc = 0.0f32;
            let mut c2 = p_draft.last().unwrap().0;
            for &(id, p) in &p_draft {
                if id == c1 { continue; }
                acc += p;
                c2 = id;
                if u1 <= acc { break; }
            }
            assert_ne!(c1, c2);

            let prop = TreeDraftProposal {
                tree: tree.clone(),
                node_tokens: vec![99, c1, c2],
                node_dists: vec![Some(p_draft.clone()), None, None],
            };
            let out = verify_tree_topk(&[tk.clone(), tk.clone(), tk.clone()], &prop, 1.0, 1.0, 64, 0.0, &mut rng);
            let emitted = if out.n_acc() == 2 {
                accepted += 1;
                out.accepted_drafts[0]
            } else {
                out.next_token
            };
            counts[emitted as usize] += 1;
        }
        for i in 0..5 {
            let emp = counts[i] as f32 / trials as f32;
            assert!(
                (emp - q_true[i]).abs() < 0.005,
                "tree token {i}: empirical {emp:.4} drifted from exact target {:.4}",
                q_true[i]
            );
        }
        // Single-child overlap = sum_x min(p(x), q(x)) = 0.75.
        // Width-2 without-replacement analytically hits ~0.841 (strictly +9.1% over chain!).
        let acc_rate = accepted as f32 / trials as f32;
        assert!(acc_rate > 0.83, "expected width-2 acceptance > 0.83 (vs 0.75 chain), got {acc_rate:.4}");

        // Also sanity-check all preset topologies
        for tr in [
            TreeSpec::width2_t4(),
            TreeSpec::width2_t5(),
            TreeSpec::width2_t6(),
            TreeSpec::width2_t7(),
            TreeSpec::width2_t8(),
            TreeSpec::width2_spine8(),
        ] {
            assert!(tr.n_nodes <= SPEC_MAX_T);
            assert!(tr.eval_nodes.len() <= 5);
            for i in 0..tr.n_nodes {
                assert_ne!(tr.anc_mask[i] & 1, 0, "{}: node {i} missing root", tr.name);
                assert_ne!(tr.anc_mask[i] & (1 << i), 0, "{}: node {i} missing self", tr.name);
            }
        }
    }

    #[test]
    fn test_relaxed_accept_policy_bounds_and_zero_garbage() {
        // Target puts mass ONLY on tokens 0..4; token 99 has q(99) == 0.0 (out of support!)
        let mut tk = TopKLogits::default();
        tk.k = 4;
        let q_true = [0.40f32, 0.30, 0.20, 0.10];
        for i in 0..4 {
            tk.ids[i] = i as u32;
            tk.vals[i] = q_true[i].ln();
        }
        // Out-of-support draft token 99 MUST NEVER be accepted under ANY relaxed policy!
        let bad_prop = DraftProposal {
            tokens: vec![99],
            dists: Some(vec![vec![(99, 0.90), (0, 0.10)]]),
        };
        for pol in [
            AcceptPolicy::exact(),
            AcceptPolicy::bounded_kl(2.0),
            AcceptPolicy::typical(0.05, 0.25),
            AcceptPolicy::min_p(0.15),
        ] {
            let mut rng = 777u64;
            for _ in 0..500 {
                let out = verify_draft_topk_with_policy(&[tk.clone(), tk.clone()], &bad_prop, 1.0, 1.0, 64, 0.0, pol, &mut rng);
                assert_eq!(out.n_acc, 1, "out-of-support token must always be rejected for {pol:?}");
                assert!(out.next_token < 4, "correction must stay inside target support");
            }
        }
        // Valid target token 1 (q=0.30, p=0.60): exact accepts 50%, alpha=2.0 accepts 100%!
        let good_prop = DraftProposal {
            tokens: vec![1],
            dists: Some(vec![vec![(1, 0.60), (0, 0.40)]]),
        };
        let mut rng_ex = 123u64;
        let mut rng_rl = 123u64;
        let mut acc_ex = 0usize;
        let mut acc_rl = 0usize;
        for _ in 0..2000 {
            if verify_draft_topk_with_policy(&[tk.clone(), tk.clone()], &good_prop, 1.0, 1.0, 64, 0.0, AcceptPolicy::exact(), &mut rng_ex).n_acc == 2 {
                acc_ex += 1;
            }
            if verify_draft_topk_with_policy(&[tk.clone(), tk.clone()], &good_prop, 1.0, 1.0, 64, 0.0, AcceptPolicy::bounded_kl(2.0), &mut rng_rl).n_acc == 2 {
                acc_rl += 1;
            }
        }
        assert!(acc_ex > 900 && acc_ex < 1100, "exact should be ~50%, got {acc_ex}");
        assert_eq!(acc_rl, 2000, "alpha=2.0 with q/p=0.5 should accept 100%");

        // Deterministic SAM proposal (`dists: None`, token 1 has q=0.30) must stay at exact ~30% even under min_p=0.10!
        let sam_prop = DraftProposal { tokens: vec![1], dists: None };
        let mut rng_sam = 456u64;
        let mut acc_sam = 0usize;
        for _ in 0..2000 {
            if verify_draft_topk_with_policy(&[tk.clone(), tk.clone()], &sam_prop, 1.0, 1.0, 64, 0.0, AcceptPolicy::min_p(0.10), &mut rng_sam).n_acc == 2 {
                acc_sam += 1;
            }
        }
        assert!(acc_sam > 500 && acc_sam < 700, "deterministic SAM must use exact q=0.30 (~600/2000), got {acc_sam}");
    }

    #[test]
    fn test_ears_and_sam_anti_loop_gate() {
        let mut sam = DualSamDrafter::new(6, 5);
        // Generate text: [10, 20, 30, 40, 50, 10, 20, 30]
        for &tok in &[10u32, 20, 30, 40, 50, 10, 20, 30] {
            sam.observe_committed(tok);
        }
        // Drafting [40, 50, 999]: pos 0 (40) & pos 1 (50) extend the >=3-tok repeat [10,20,30]; pos 2 (999) is novel!
        let mask = sam.repeat_mask_for_draft(&[40, 50, 999]);
        assert_eq!(mask, 0b011, "expected bits 0 and 1 flagged as repeats, got {mask:#b}");
        assert_eq!(sam.repeat_mask_for_draft(&[777, 888, 999]), 0, "novel tokens must not be flagged");

        // Target q = [0.40, 0.30, 0.20, 0.10] (q_max = 0.40 -> 1 - q_max = 0.60).
        // Draft puts p(1) = 0.90, q(1) = 0.30 -> exact ratio = 1/3 (~33%).
        // Under EARS(lambda=2.0): mul = 1 + 2.0*0.6 = 2.2 -> accept_prob = 2.2/3 = 73.3%.
        // Under min_p(0.10): without SAM gate accepts 100%, WITH SAM gate (mask=1) drops back to exact 33%!
        let mut tk = TopKLogits::default();
        tk.k = 4;
        for (i, &q) in [0.40f32, 0.30, 0.20, 0.10].iter().enumerate() {
            tk.ids[i] = i as u32;
            tk.vals[i] = q.ln();
        }
        let prop = DraftProposal {
            tokens: vec![1],
            dists: Some(vec![vec![(1, 0.90), (0, 0.10)]]),
        };
        let mut rng_ears = 111u64;
        let mut rng_gated = 111u64;
        let mut rng_minp_gated = 111u64;
        let mut acc_ears = 0usize;
        let mut acc_gated = 0usize;
        let mut acc_minp_gated = 0usize;
        for _ in 0..3000 {
            if verify_draft_topk_with_policy_masked(&[tk.clone(), tk.clone()], &prop, 1.0, 1.0, 64, 0.0, AcceptPolicy::ears(2.0), 0, &mut rng_ears).n_acc == 2 {
                acc_ears += 1;
            }
            if verify_draft_topk_with_policy_masked(&[tk.clone(), tk.clone()], &prop, 1.0, 1.0, 64, 0.0, AcceptPolicy::ears(2.0), 1, &mut rng_gated).n_acc == 2 {
                acc_gated += 1;
            }
            if verify_draft_topk_with_policy_masked(&[tk.clone(), tk.clone()], &prop, 1.0, 1.0, 64, 0.0, AcceptPolicy::min_p(0.10), 1, &mut rng_minp_gated).n_acc == 2 {
                acc_minp_gated += 1;
            }
        }
        assert!(acc_ears > 2050 && acc_ears < 2350, "EARS(2.0) unmasked should be ~73.3% (~2200/3000), got {acc_ears}");
        assert!(acc_gated > 900 && acc_gated < 1100, "EARS(2.0) SAM-gated must drop to exact 33.3% (~1000/3000), got {acc_gated}");
        assert!(acc_minp_gated > 900 && acc_minp_gated < 1100, "min_p(0.10) SAM-gated must drop to exact 33.3% (~1000/3000), got {acc_minp_gated}");
    }
}
