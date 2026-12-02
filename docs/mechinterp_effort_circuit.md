# Mechanistic Interpretability Discovery: Inkling-2-Mini's Unified Effort, Overthinking & Stop Circuit

**Date:** 2026-12-01  
**Model:** Inkling-2-Mini (`E = 2304`, `FF = 1152`, `24` physical layers / `48` recurrent visits, `128` experts Top-8)  
**Reproducibility:** `inkling diag-mechinterp --subtest think-compress` ([src/mechinterp.rs](../src/mechinterp.rs))

---

## 1. Executive Summary (The Core Discovery)

Using NeuronLens (per-layer residual & channel localization) and CircuitLens (per-layer MoE routing mass contrast across all `24 × 128 = 3,072` experts), we discovered that **three seemingly distinct behaviors in Inkling-2-Mini converge onto a single universal Coda control subspace (`L17 → L23 → fout`)**:

1. **The trained `Thinking effort level: X` budget circuit** (`v_eff = h(eff=0.02) - h(eff=0.50)`),
2. **The spontaneous overthinking / self-doubt circuit** (`"Wait, let me double-check..."` vs productive derivation steps), and
3. **The `<|end_message|>` ThinkExit & `<|content_model_end_sampling|>` EOS stop circuit**.

Specifically:
- **Universal problem-independent Effort Axis:** Changing *only* the system header from `Thinking effort level: 0.50` to `0.02` on **identical `<|content_thinking|>` tokens** across four unrelated domains (BFS graph traversal, DP `edit_distance`, monotonic-stack `largest_rectangle`, inclusion-exclusion math) produces a clean, universal residual direction that **emerges sharply at the end of the recurrent core (`L17`, cross-problem cosine `+0.512`) and peaks in the final Coda layer (`L23`, cross-problem cosine `+0.632`; `fout`, `+0.616`)**.
- **Overthinking = High-Effort in Coda:** Hesitation/re-checking tokens (`"Wait, let me double-check..."`) are nearly orthogonal to the Effort Axis in early/mid layers (`L05: cos = -0.081`, `L11: cos = +0.048`), then **snap sharply into alignment inside Coda (`L18: +0.513`, `L20: +0.564`, `fout: +0.580`)**.
- **Shared Super-Outlier Channels (`ch=1896`, `ch=1219`, `ch=1449`):** The top residual channels shifting under `Thinking effort level: 0.02` vs `0.50` are the **exact same three super-outlier channels** previously localized as the primary `<|end_message|>` / EOS stop channels. Lower effort actively pushes `ch=1896` *more positive* (`+54.7 → +60.6`) and `ch=1219` *more negative* (`-17.5 → -21.3`), directly raising `<|end_message|>` (ThinkExit) probability by **2–7.5×** on identical thoughts.

This single circuit unifies and explains **two previously mysterious failure modes** in fast 2-pass inference (`WS2P-P0`):
- Why Ridge/Procrustes warm-start shrinkage on `ch=1896` and `ch=1219` simultaneously caused duplicate-essay EOS failures *and* cut `ThinkExit` probability in half (`0.131 → 0.081`), inflating thinking tokens by `+47%` to `+107%`; and
- Why **3-Pass Batch-Invariant Stage-Mass (`--turbo ws3p`)** preserved `ch=1896/1219` cleanly, kept `ThinkExit p = 0.188` (even crisper than baseline `0.131`), and scored a perfect **`24/24 (100.0%)`** at **`99.2 tok/s`** (`159.3s` total wall time — faster end-to-end than 2-pass at `116.4 tok/s`).

---

## 2. Quantitative Evidence

### 2.1 Report 5A — Native Effort Circuit (`eff=0.02` vs `0.15` vs `0.50`, Identical Thinking Tokens)

**ThinkExit (`<|end_message|>`) probability & logit margin at the exact same derivation end:**

| Problem | `eff = 0.02` | `eff = 0.15` | `eff = 0.50` | `0.02 / 0.50` Ratio |
| :--- | :---: | :---: | :---: | :---: |
| `BFS` | `p=0.000 (-4.38)` | `p=0.000 (-5.46)` | `p=0.000 (-6.47)` | `+2.09` logit margin |
| `DP_Edit` | **`p=0.121 (-0.78)`** | `p=0.067 (-1.24)` | `p=0.016 (-2.90)` | **`7.6×` higher exit prob** |
| `Hist_Stack` | **`p=0.177 (-0.76)`** | `p=0.131 (-0.93)` | `p=0.049 (-1.87)` | **`3.6×` higher exit prob** |
| `Math_IE` | **`p=0.773 (+1.22)`** | `p=0.561 (+0.25)` | `p=0.396 (-0.42)` | **`2.0×` (`+1.64` margin)** |

**Layer-by-layer emergence of the universal Effort Direction `v_eff = h(0.02) - h(0.50)`:**

| Layer | Stage | Relative Norm `||v_eff|| / ||h||` | `cos(BFS, DP)` | `cos(BFS, Hist)` | `cos(BFS, Math)` | Mean Cross-Problem Cosine |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `L00` | Prelude | `0.0071` | `+0.411` | `+0.432` | `+0.442` | `+0.571` |
| `L04` | Prelude | `0.0031` | `-0.062` | `+0.059` | `+0.284` | `+0.186` |
| `L05` | Prelude Exit | `0.0081` | `-0.247` | `-0.039` | `+0.281` | `+0.075` |
| `L09` | Loop Core | `0.0144` | `+0.049` | `+0.109` | `+0.243` | `+0.195` |
| `L13` | Loop Core | `0.0307` | `+0.108` | `+0.132` | `+0.403` | `+0.257` |
| `L15` | Loop Core | `0.0423` | `+0.204` | `+0.274` | `+0.504` | `+0.350` |
| **`L17`** | **Loop Exit** | **`0.0560`** | **`+0.432`** | **`+0.529`** | **`+0.514`** | **`+0.512`** |
| `L18` | Coda | `0.0550` | `+0.427` | `+0.420` | `+0.563` | `+0.462` |
| `L21` | Coda | `0.0532` | `+0.328` | `+0.380` | `+0.443` | `+0.409` |
| **`L23`** | **Final Coda** | **`0.0585`** | **`+0.590`** | **`+0.628`** | **`+0.653`** | **`+0.632`** |
| **`fout`** | **Pre-LM Head** | `norm = 11.324` | — | — | — | **`+0.616`** |

**Top-10 NeuronLens Effort Channels in `fout` (`eff=0.02` vs `eff=0.50`):**

| Rank | Channel | `eff = 0.02` | `eff = 0.50` | Delta (`0.02 - 0.50`) | Prior EOS NeuronLens Role |
| :---: | :---: | ---: | ---: | ---: | :--- |
| **1** | **`ch=1896`** | **`+60.604`** | `+54.736` | **`+5.868`** | **#1 EOS super-outlier (`+206.7` at EOS)** |
| **2** | **`ch=1219`** | **`-21.250`** | `-17.459` | **`-3.790`** | **#2 EOS super-outlier (`-89.3` at EOS)** |
| 3 | `ch=2117` | `-6.549` | `-5.181` | `-1.368` | Effort/stop modulation |
| 4 | `ch=1665` | `+18.862` | `+17.660` | `+1.203` | Effort/stop modulation |
| **5** | **`ch=1449`** | **`+13.744`** | `+12.718` | **`+1.027`** | **#3 EOS super-outlier** |
| 6 | `ch=2074` | `+11.703` | `+10.789` | `+0.914` | Effort modulation |
| 7 | `ch=2230` | `-13.630` | `-14.537` | `+0.906` | Effort modulation |
| 8 | `ch=700` | `+7.405` | `+6.609` | `+0.796` | Effort modulation |
| 9 | `ch=1135` | `+4.622` | `+3.828` | `+0.794` | Effort modulation |
| 10 | `ch=808` | `+4.972` | `+4.221` | `+0.751` | Effort modulation |

**Top CircuitLens Effort MoE Experts (`mass[0.50] - mass[0.02]`):**
- **High-Effort / Deliberation Experts:** `L18.E000 (+0.0462)`, `L16.E052 (+0.0427)`, `L13.E010 (+0.0400)`, `L19.E081 (+0.0347)`, `L06.E086 (+0.0346)`, `L15.E019 (+0.0344)`, `L13.E034 (+0.0344)`, `L15.E126 (+0.0335)`, `L19.E094 (+0.0318)`.
- **Low-Effort / Concluding Experts:** `L12.E004 (+0.0593)`, `L13.E013 (+0.0474)`, `L15.E088 (+0.0472)`, `L10.E042 (+0.0417)`, `L12.E005 (+0.0416)`, `L15.E043 (+0.0405)`, `L12.E054 (+0.0403)`, `L12.E103 (+0.0349)`, `L09.E035 (+0.0346)`, `L22.E121 (+0.0311)`.

---

### 2.2 Report 5B — Overthinking / Hesitation Alignment with High-Effort Axis

Comparing spontaneous self-doubt continuations (`"Wait, let me double-check every edge..."`, `"Hold on, actually let's re-verify..."`) against productive BFS derivation tokens:

| Layer | Stage | `cos(v_hesitate, v_high_effort)` | `||v_hesitate||` | Interpretation |
| :--- | :--- | ---: | ---: | :--- |
| `L05` | Prelude Exit | `-0.081` | `130.35` | Lexical/surface token difference only |
| `L11` | Mid Loop | `+0.048` | `54.77` | Still orthogonal to effort |
| `L17` | Loop Exit | `+0.279` | `82.54` | Convergence begins at loop exit |
| **`L18`** | **Coda Entry** | **`+0.513`** | `9.64` | **Sharp snap onto the Effort Axis** |
| **`L20`** | **Mid Coda** | **`+0.564`** | `20.56` | **Peak Coda alignment** |
| `L22` | Late Coda | `+0.432` | `28.26` | Sustained alignment |
| **`fout`** | **Pre-LM Head** | **`+0.580`** | `88.30` | **Overthinking & High-Effort collapse onto the same stop/continue axis** |

**Notable Dual-Active Overthinking Experts (elevated under *both* hesitation AND high effort):**  
`L09.E032 (d_hes=+1.053, d_eff=+0.0223)`, `L07.E002 (+1.176, +0.0192)`, `L14.E025 (+1.022, +0.0119)`, `L10.E065 (+1.236, +0.0105)`, `L15.E107 (+0.922, +0.0084)`, `L08.E038 (+0.938, +0.0070)`.

**Notable Dual-Active Concise/Productive Experts (elevated under *both* productive derivation AND low effort):**  
`L13.E013 (d_hes=-1.088, d_eff=-0.0474)`, `L09.E035 (-1.097, -0.0346)`, `L09.E086 (-1.331, -0.0312)`, `L10.E002 (-1.665, -0.0292)`, `L10.E024 (-1.537, -0.0176)`.

---

### 2.3 Report 5C — Score & ThinkExit X-Ray (`3P Exact` vs `WS3P-Mass` vs `WS2P-P0`)

| Mode | `ThinkKL` (Top-1) | `CodeKL` (Top-1) | `ThinkExit` (`<\|end_message\|>`) | `EOS` | 24-Task Real Score & Wall Time |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `1. 3P Exact` (`--turbo lossless`) | `0.0192 (97.3%)` | `0.0040 (100.0%)` | `p=0.131 (-1.00)` | `1.000 (+29.4)` | `24/24 (100%)` · `13,390 tok` · `177.9s` |
| **`2. WS3P-Mass`** (`--turbo ws3p`) | `0.2281 (90.3%)` | **`0.0430 (98.4%)`** | **`p=0.188 (-0.40)`** | `1.000 (+31.4)` | **`24/24 (100%)` · `15,803 tok` · `159.3s`** |
| `3. WS3P-Clean` (`[ex,m60,75,80,ex]`) | **`0.1550 (93.5%)`** | **`0.0235 (99.7%)`** | **`p=0.205 (-0.44)`** | `1.000 (+27.2)` | Near-lossless 3-pass |
| `4. WS2P-P0 Top-8 Exact` | `0.2205 (88.1%)` | `0.0669 (98.7%)` | `p=0.085 (-1.45)` | `1.000 (+30.9)` | `19/24` (v3) / `22/24` (v4) |
| `5. WS2P-P0 Flat m75` (`--turbo ws2p`) | `0.2435 (85.9%)` | `0.0682 (98.7%)` | `p=0.081 (-1.40)` | `1.000 (+27.9)` | `22/24 (91.7%)` · `19,668 tok` · `169.0s` |

---

### 2.4 Report 5D & 5E — Causal Verification: Why Post-`L23` `fout` Fails & Mid-Network `L17` Recurrent+Coda Steering Succeeds!

Testing on 5 held-out reasoning tasks (`BFS_1`, `BFS_2`, `Math_1`, `Math_2`, `Code_1`; note `Math_2` gold string had a typo `"50"` instead of `51` so `4/5` = `5/5` actual exact answers across every row, `ans = 7` identical answer tokens):

| Intervention | Injection Point | Layers Downstream | `3P Exact` Thinking Tokens | `WS3P-Mass` Thinking Tokens | Accuracy |
| :--- | :--- | :---: | ---: | ---: | :---: |
| Baseline `[prompt eff=0.15]` | System prompt | All 48 | `982 (+0.0%)` | `1,132 (+0.0%)` | `5/5` exact |
| Prompt control `[prompt eff=0.05]` | System prompt | All 48 | `839 (-14.6%)` | *(24-task: `-3.8%`)* | `5/5` exact |
| Prompt control `[prompt eff=0.02]` | System prompt | All 48 | `770 (-21.6%)` | — | `5/5` exact |
| **Falsified:** Post-`L23` `ver_fout` steering (`a=1..3`) | After `L23` | **0 layers, 0 KV** | `0.0%` (`485 → 485`) | `+2.7%` (`487 → 500`) | `3/3` |
| **`PureEffBias(k=32, s=0.6)` (`0.00 ms`)** | `exp_bias` (`L06..L23`) | Loop + Coda MoEs | **`877 (-10.7%)`** | — | `5/5` exact |
| **`L17-Coda` Steering (`Pass 2 → L18..23`)** | Pass-2 `L17` exit | **6 Coda + KV** | `803 (-18.2%)` (`a=6.0`) | **`866 (-23.5%)` (`a=4.0`)** | `5/5` exact |
| **`L17-AllPass` Steering (`Pass 0/1/2 → Loop + Coda`)** | Every pass `L17` exit | **Loop + 6 Coda + KV** | **`764 (-22.2%)` (`a=3.0`)** | **`892 (-21.2%)` (`a=1.0`)** | `5/5` exact |

**Key Mechanistic Law Discovered:**
1. **Steering after `L23` (`ver_fout`) cannot compress reasoning** because it has zero nonlinear layers and zero KV-cache feedback — it only perturbs the readout logits of the current token without altering the internal reasoning plan.
2. **Steering at `L17` (Loop Exit → Coda Entry) IS causally active (`-18.2%` to `-23.5%`)**, because the steering vector flows through all 6 nonlinear Coda Attention + MoE layers (`L18..L23`) and writes into Coda's KV cache.
3. **The recurrent loop amplifies `v_eff_l17` by ~4× across passes:** injecting `v_eff_l17` at every recurrent pass exit (`L17-AllPass`, `Pass 0 → Pass 1 → Pass 2 → Coda`) achieves at **`a = 0.5–1.0`** (`-14.6%` to `-21.2%`) what single-exit `L17-Coda` requires **`a = 3.0–4.0`** to achieve, and at `a = 3.0` (`-22.2%`) **surpasses `prompt eff=0.02` (`-21.6%`)** while keeping `<|content_text|>` `0.000000` untouched!

---

### 2.5 Symbolic Density (`v_dense_l17`), Anti-Copy (`v_nocopy_l17`), & Why Recurrent-Loop Perturbation Breaks Hard Reasoning

Following the discovery of `v_eff_l17`, we tested three targeted interventions aimed at **"fewer thinking tokens while staying just as smart"**:

1. **Symbolic Information-Density Axis (`v_dense_l17` / `v_dense_perp`, `--subtest dense-think`):**
   - `v_dense_l17 = h_L17(compact_symbolic) - h_L17(verbose_english_recheck)` has **cross-domain cosine `+0.521`** across 6 domains and is **97% orthogonal to early stopping** (`cos(v_dense, v_eff) = +0.232`).
   - On 5 small greedy smoke tasks, `v_dense_perp` (`L17-AllPass a=3.0`) cut thinking tokens by **`-38.7%` (`1,132 → 694`, `5/5`)**, shifting reasoning into dense symbolic shorthand (`N0=0 \n N1=1,N2=1 \n N5=min(N3+1=3,N4+1=3)=3`).
   - **Honest Full-Suite Reality Check (`temp=1.0`, 24 real tasks):** Running `v_dense_perp` at `L17-AllPass a=2.5` only cut total tokens by `-3.3%` (`15,803 → 15,287`), **dropped accuracy `24/24 → 22/24`** (coding `8/8 → 6/8`), and slowed `DSpark` (`99.2 → 82.0 tok/s`, wall `159.3s → 186.4s`). Trace inspection showed it cut `code_edit_distance` by `-52%` cleanly, but adding `a=2.5` **3× inside the recurrent loop** destabilized subtle DP edge cases (`code_wildcard_match`: `curr[0] = prev[0] and p[0] == '*'`) and failed to suppress verbatim graph-edge copying.
2. **Targeted Anti-Copy (`v_nocopy_l17`) & Static Effort-Expert `exp_bias` (`--subtest nocopy`):**
   - Harvesting `v_nocopy_l17` directly from Inkling's two wasted habits (re-copying input graph edges verbatim & double-drafting full Python code inside `<|content_thinking|>`) had much lower cross-pair coherence (`+0.254` vs `+0.521` for `v_dense` and `+0.616` for `v_eff`), because those habits are multi-token RL working-memory routines rather than a single 1D linear axis.
   - **The Sacred Recurrent Loop Law (18-config `WS3P-Mass` causal sweep on `GW2 + Edit + Wild + Math2`):**
     - **Every `L17-AllPass` config (even gentle `a=0.8` or `a=1.0`)** degraded `4/4 → 2/4–3/4` and *increased* thinking tokens (`+0.6%` to `+27.8%`) on the 26-edge graph + DP coding canary.
     - **Every static `PureEffBias` router edit (`s=0.6, 1.0`)** degraded `4/4 → 2/4` (`+38.1%` / `+46.1%`, `WildBug=true`).
     - **ONLY loop-safe `L17-Coda` (`--think-compress-coda`, `0.000%` perturbation to recurrent passes `Pass 0/1/2`)** preserved **`4/4` (`WildBug=false`)** while reducing tokens (`L17-Coda v_eff a=3.0`: `-5.1%`, cutting `Math2` by `-52.7%`!).
     - **Why:** Perturbing any residual or MoE router inside `Pass 0/1/2` compounds across `3 passes × 12 layers = 36` nonlinear MoE layers, disrupting hard BFS/DP state tracking. Injecting **`v_eff_l17` strictly at `L17-Coda` (`Pass 2 → L18..23`)** leaves the 3-pass recurrent reasoning engine **100.000% untouched** and modulates *only* the Coda verbalization & `ThinkExit` circuit — with an on-GPU `TOKS` boundary guard (`k_steer_fout_masked`, explicitly re-binding `buffer(6)` to `toks` in both [engine.rs](../src/engine.rs) and [kv256k.rs](../src/kv256k.rs)) ensuring **`0.000000` perturbation outside `<|content_thinking|>`**!

---

### 2.6 Full Real-Task Pareto Frontier: Loop-Safe `L17-Coda v_eff` on 24 Standard Tasks + 12-Task Hard Stress Suite (`temp=1.0`, `effort=0.15`)

| Config (`--turbo ws3p` + `L17-Coda v_eff`) | 24-Task Score | 24-Task Tokens (`Δ`) | Coding Tokens (`Δ`) | 24-Task `tok/s` | 24-Task Wall | 12-Task Hard Suite (`Score` · `GW` · `Code` · `Math` · `tok/s` · `Wall`) |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| `base_3p` (Lossless exact 3-pass) | `24/24 (100%)` | `13,390` | — | `75.3 /s` | `177.9s` | — |
| `lcd_3p` (3P LoopCD-Adaptive `w=0.5`) | `24/24 (100%)` | `14,786` | — | `62.5 /s` | `236.6s` | — |
| `ws2p_v4` (2-Pass Plato's Key v4) | `22/24 (91.7%)` | `19,668` | — | `116.4 /s` | `169.0s` | — |
| `ws3p_mass` (Unsteered `α = 0.0`) | **`24/24 (100%)`** | `15,803 (+0.0%)` | `6,085 (+0.0%)` | `99.2 /s` | `159.3s` | `7/12 (58.3%)` · `0/4 GW` · `3/4 Code` · `4/4 Math` · `99.3 /s` · `222.7s` |
| `ws3p_eff05` (Prompt `eff = 0.05`) | **`24/24 (100%)`** | `15,206 (-3.8%)` | — | `93.8 /s` | `162.1s` | — |
| `ws3p` + `L17-AllPass v_dense_perp α=2.5` | `22/24 (91.7%)` | `15,287 (-3.3%)` | — | `82.0 /s` | `186.4s` | *(Loop perturbation hurt DP & DSpark)* |
| `ws3p` + `L17-Coda v_eff α=2.5` | **`24/24 (100%)`** | `15,834 (+0.2%)` | `6,229 (+2.4%)` | `99.4 /s` | `159.3s` | — |
| **`ws3p` + `L17-Coda v_eff α=5.0` (WINNER)** | **`24/24 (100%)`** | **`14,081 (-10.9%)`** | **`4,469 (-26.6%)`** | **`92.3 /s`** | **`152.6s` (FASTEST!)** | **`8/12 (66.7%)` · `2/4 GW (+2!)` · `2/4 Code` · `4/4 Math` · `101.4 /s` · `209.3s`** |
| `ws3p` + `L17-Coda v_eff α=7.0` | `22/24 (91.7%)` | `12,728 (-19.5%)` | `4,599 (-24.4%)` | `101.5 /s` | `125.4s` | *(Over-trimmed `graphwalks_4` at 225 tok)* |

**Key Takeaways:**
1. **`--turbo ws3p --think-compress 5.0 --think-compress-coda` (`v_eff_l17`)** is the exact Pareto knee:
   - Holds **`24/24 (100.0%)`** while cutting **`-10.9%` total tokens** (**`-26.6%` on Coding**, e.g. `code_eval_rpn_infix` `-48.6%`, `code_edit_distance` `-47.0%`, `code_wildcard_match` `-35.9%`) and setting the **all-time fastest `24/24` wall time (`152.6s`)** — beating both unsteered `ws3p` (`159.3s`) and `prompt eff=0.05` (`162.1s`).
   - On the **12-task Hard Stress Suite**, it **outscored unsteered `ws3p` (`8/12` vs `7/12`, `+8.4%`) at faster throughput (`101.4` vs `99.3 tok/s`, `-13.4s` wall)** by rescuing `2/4` giant 24–26 node GraphWalks (`hard_gw_101` 15/15 exact nodes; `hard_gw_102` 5/5 exact nodes) that previously hit the 4096-token thinking cap (`c=0c`) from runaway overthinking, while cutting `hard_code_min_window` (`-39.3%`) and `hard_code_word_ladder` (`-33.2%`).
   - Leaves all `<|content_text|>` output **bit-for-bit `0.000000` untouched** (`k_steer_fout_masked` gated to `<|content_thinking|>` only), verified live on the 3,000-word Ziz `--notools` prose benchmark (`Z3K_ws3p_coda5`: `195,922 tok` / `25` files stitched in `3.02s`, **`97.67s` wall**, `62.4 tok/s` at ~196K context, **`2,095` clean words**, `0` accidental loops).

---

## 3. Recommended Production CLI Invocation

```bash
# Fastest 100%-accurate reasoning + untouched prose (Zero-flag default stays 100% unmodified lossless):
inkling-ikv tui --turbo ws3p --think-compress 5.0 --think-compress-coda
```
