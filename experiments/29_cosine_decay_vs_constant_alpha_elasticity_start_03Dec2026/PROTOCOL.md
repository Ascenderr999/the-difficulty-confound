# Protocol: Experiment 29, Cosine Learning-Rate Decay vs Constant Schedule Test of Step-Limited Dilution Elasticity (`29_cosine_decay_vs_constant_alpha_elasticity_start_03Dec2026`)

**Doc link:** <https://github.com/brando90/the-difficulty-confound/blob/main/experiments/29_cosine_decay_vs_constant_alpha_elasticity_start_03Dec2026/PROTOCOL.md>

**As of:** 12-03-2026 (written and fixed before any smoke, pilot, or gated run of Experiment 29).
**Owner:** Brando Miranda (implemented with `ub9sc`, ultimate brando9 scalable coworker).
**Prior experiments disclosed as seen:** Experiments 01–28 and `experiments/gpu/`, including committed crossing times and per-shard runtimes in `experiments/25_alpha_elasticity_diagnosis/expt_v1/results/` and `experiments/26_batch_size_critical_batch_elasticity_start_01Dec2026/expt_v1/results/` ( plus read-only timing logs in `../exp26_full/`, disclosed in Section 1.2).

---

## 1. Scientific Question and Hypotheses

### 1.1 Locked scientific question

In [Experiment 25](../25_alpha_elasticity_diagnosis/RESULTS_alpha_elasticity.md) (`25_alpha_elasticity_diagnosis`) and [Experiment 26](../26_batch_size_critical_batch_elasticity_start_01Dec2026/results.md) (`26_batch_size_critical_batch_elasticity_start_01Dec2026`), all five pre-registered batch-size and critical-batch gates (`G1`–`G5`) came out `SUPPORTED`: the all-target ($\alpha = 1$) token bill grew strongly with batch size ($e_B(\alpha=1) = 0.619\ [0.576, 0.673]$), target-share elasticity $e_\alpha$ rose as batch size shrank from $B = 128$ to $B = 16$ (`hmm`: $0.285 \to 0.595$, difference $0.310\ [0.189, 0.445]$; `masked`: $0.493 \to 0.726$, difference $0.233\ [0.0844, 0.290]$), and fitting $T^\star(128, \alpha) \approx T_0(128) + T_1 / \alpha$ at $B = 128$ cut zero-shot log-bill root-mean-squared error (RMSE) on held-out $B \in \{16, 64\}$ by $29.9\%\ [4.9\%, 43.9\%]$.

However, both Experiment 25 (`PROTOCOL.md` Section 9, Limit #2) and Experiment 26 used a `200`-step linear warmup followed by a **constant** learning rate so that every checkpoint along a single trajectory could serve as a stopping budget. In modern language-model pretraining ([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)), runs use a **horizon-matched cosine learning-rate decay** to $0.1\times$ peak learning rate at each target stopping budget $T_h$. Annealing late-stage learning rates lowers final-iterate stochastic gradient noise and could either (a) leave the critical-batch step-plus-token trade-off intact (shifting log data bills roughly uniformly across $\alpha$ while preserving $e_B > 0.25$, $\Delta_B e_\alpha \ge 0.10$, and $e_\alpha(\texttt{cosine}) \approx e_\alpha(\texttt{constant})$) or (b) preferentially compress the step floor $T_0$ or high-dilution tail and materially alter $e_\alpha$.

**Question:** Does Experiment 26's step-limited dilution mechanism survive a horizon-matched cosine learning-rate decay to $0.1\times$ peak learning rate — specifically, do all-target batch scaling ($e_B > 0.25$), small-batch steepening ($e_\alpha(B=16) - e_\alpha(B=128) \ge 0.10$), out-of-sample critical-batch step-law prediction ($B = 128 \to B = 16$), and schedule invariance ($e_\alpha(\texttt{cosine}) - e_\alpha(\texttt{constant})$ within $\pm 0.15$) hold across batch sizes $B \in \{16, 128\}$, target shares $\alpha \in \{0.05, 0.25, 1.00\}$, and causal transformer scales `S` (`3.16M` non-embedding parameters) and `M` (`25.22M` non-embedding parameters) on fresh seeds?

### 1.2 Disclosed prior observations from Experiments 25 and 26 (read before fixing this protocol)

Checked on 12-03-2026 (`no LLM, python on skampere1`) from `experiments/25_alpha_elasticity_diagnosis/expt_v1/results/` and `experiments/26_batch_size_critical_batch_elasticity_start_01Dec2026/expt_v1/results/`:
1. **Crossing horizons at $\alpha \in \{0.05, 0.25, 1.00\}$:** In Experiment 26 (`Subgrid A`), all-target ($\alpha = 1.00$) runs at $B = 16$ crossed $\varepsilon^\star = 0.10$ bits/token at $\log_2 T^\star \in [20.63, 22.53]$ (`0` censored below $2^{20}$), while in Experiment 25 (`B = 128`, tuned learning rates), `hmm` runs at $\alpha = 0.05$ crossed at $\log_2 T^\star \in [23.53, 24.30]$ (`S, K=8`), $[23.72, 25.34]$ (`M, K=8`), $[25.25, 25.94]$ (`S, K=32`), and $[25.62, 25.93]$ (`M, K=32`). Projecting Experiment 26's $B = 128$ two-term fits to $\alpha = 0.05$ puts `S|32` and `M|32` right near $2^{25.4}\text{–}2^{26.2}$, so a uniform maximum horizon $T_{\max} = 2^{26} = 67{,}108{,}864$ tokens keeps $\alpha \in \{0.25, 1.00\}$ and $K = 8$ uncensored while placing partial right-censoring on `K = 32, alpha = 0.05` (handled by Tobit maximum likelihood).
2. **Horizon-grid resolution check:** Evaluating Experiment 26's committed trajectories on the 4-point two-octave horizon ladder $\mathcal{H}_4 = \{2^{20}, 2^{22}, 2^{24}, 2^{26}\}$ reproduces the full 9-checkpoint `[2^{18}..2^{26}]` elasticities closely ($e_B = 0.635$ vs $0.619$; $e_\alpha(\texttt{hmm}, B=16) = 0.594$ vs $0.595$; $\Delta_B e_\alpha(\texttt{hmm}) = 0.345$ vs $0.310$). Using the **exact same** 4-point horizon set $\mathcal{H}_4$ for both `cosine` and `constant` removes any interpolation-spacing confound between schedules, while costing $2^{20}+2^{22}+2^{24}+2^{26} = 1.328125 \times 2^{26}$ tokens per `cosine` cell.
3. **Physical GPU-card-hour calibration:** In Experiment 26 on `skampere1` (`4 x NVIDIA A100-SXM4-80GB`, `4` concurrent jobs/GPU), `552` $2^{26}$-token shards took `81.17` job-slot training/eval hours (`96.33` job-slot hours including GPU replay verification) and `24.74` physical GPU-card-hours (`0.3048` physical card-seconds per job-slot training/eval second; per $2^{26}$ shard: `49.9s` `S|128`, `185.9s` `M|128`, `260.1s` `S|16`, `345.5s` `M|16`). Under this exact measured throughput, `6` independent `(seed, target)` blocks (`72` cells $\times$ `(1.0 constant + 1.328 cosine)` $= 167.6$ $2^{26}$-equivalents) require **`~9.80` physical GPU-card-hours** for Stage 3 gated shards plus **`~0.18` physical GPU-card-hours** for foreground smoke and calibration pilot = **`~9.98` physical GPU-card-hours total**, leaving **`~2.0` physical GPU-hours of safety margin** inside the **hard `12.0` GPU-hour cap (no raise)**.
4. **Bresenham batch-count note at $(B = 16, \alpha = 0.05)$:** Because $16 \times 0.05 = 0.80 < 1$, `20%` of $B = 16$ batches at $\alpha = 0.05$ contain `0` target documents and `16` disjoint-HMM distractor documents. Under standard next-token cross-entropy (`hmm` condition), loss is averaged over all $16 \times 128 = 2{,}048$ tokens in every batch and is strictly finite everywhere.

### 1.3 Hypotheses

| ID | Hypothesis | Testable prediction | Gate |
|---|---|---|---|
| **H1** | **All-target training remains step-limited under horizon-matched cosine decay.** Shrinking $B$ from $128 \to 16$ at $\alpha = 1.00$ under matched-horizon `cosine` substantially lowers the token bill $T^\star$. | $e_B(\texttt{cosine}, \alpha=1) = +\partial \ln T^\star / \partial \ln B > 0.25$ | **G1** |
| **H2** | **Target-share elasticity $e_\alpha$ still steepens at small batch size under cosine decay.** | $\Delta_B e_\alpha(\texttt{cosine}) = e_\alpha(\texttt{cosine}, B=16) - e_\alpha(\texttt{cosine}, B=128) \ge 0.10$ | **G2** |
| **H3** | **Large-batch ($B = 128$) dilution elasticity is invariant (within $\pm 0.15$) between matched-horizon cosine decay and constant LR, remaining well below $1$.** | $|e_\alpha(\texttt{cosine}, 128) - e_\alpha(\texttt{constant}, 128)| \le 0.10$ with 95% CI inside $(-0.15, +0.15)$ and $e_\alpha(\texttt{cosine}, 128)$ upper CI $< 0.80$ | **G3** |
| **H4** | **Small-batch ($B = 16$) dilution elasticity is invariant (within $\pm 0.15$) between matched-horizon cosine decay and constant LR.** | $|e_\alpha(\texttt{cosine}, 16) - e_\alpha(\texttt{constant}, 16)| \le 0.10$ with 95% CI inside $(-0.15, +0.15)$ | **G4** |
| **H5** | **The two-term critical-batch step law generalizes zero-shot from $B = 128$ to held-out $B = 16$ under cosine decay.** Fitting $(T_0(128), T_1)$ on $B = 128$ `cosine` cells predicts unseen $B = 16$ `cosine` cells better under $T_0(128)(16/128) + T_1/\alpha$ than under batch-invariant $T_0(128) + T_1/\alpha$. | Held-out $B = 16$ log-bill RMSE reduction $R_{\text{step vs tok}}(\texttt{cosine}) \ge 0.20$ | **G5** |

---

## 2. Experimental Design and Leak-Free Splits

### 2.1 Concepts, stratified `(seed, target)` blocks, and disjoint pools (imported read-only)

- Concept generators, forward-algorithm oracle/mixture evaluators, and transformer modules are imported **read-only** from `experiments/13_ginc_hmm_complexity_vs_alignment/expt_v1` (`hmm.py`, `model.py`, `run.py`, `gpu_arm.py`), `experiments/24_similarity_alignment_complexity/expt_v1` (`concepts24.py`, `analyze24.py`), and `experiments/25_alpha_elasticity_diagnosis/expt_v1` (`concepts25.py`, `run25.py`).
- **Six independent stratified `(seed, target)` gated blocks (`3` blocks at $n = 8$, `3` blocks at $n = 32$, covering all `6` frozen targets of Experiments 24/25 with `6` fresh disjoint seeds):**
  - **Complexity $n = 8$:**
    - Block `B1` (`replicate = 1`): `seed = 29101`, `target_id = hmm_n008_t1`
    - Block `B2` (`replicate = 2`): `seed = 29202`, `target_id = hmm_n008_t2`
    - Block `B3` (`replicate = 3`): `seed = 29303`, `target_id = hmm_n008_t3`
  - **Complexity $n = 32$:**
    - Block `B4` (`replicate = 1`): `seed = 29404`, `target_id = hmm_n032_t1`
    - Block `B5` (`replicate = 2`): `seed = 29505`, `target_id = hmm_n032_t2`
    - Block `B6` (`replicate = 3`): `seed = 29606`, `target_id = hmm_n032_t3`
  - Each target is paired with its exact `4` disjoint-vocabulary HMM distractors (`tokens 150..299`, zero emission overlap with target `tokens 0..149`, certified Hankel rank $n$) from Experiment 24/25's frozen `tasks.json`.
  - Within every block `B1..B6`, all `2 sizes (S, M) x 2 batch sizes (16, 128) x 3 shares (0.05, 0.25, 1.00) x 2 schedules (constant, cosine)` share the **exact same `(seed, target_id)` and exact same training document sequence**, making all schedule and batch-size contrasts 100% paired within block while keeping all 6 blocks mutually independent across both random seed and target draw.
- **Dedicated calibration pilot concept (`1` pilot concept + `4` disjoint distractors, never used in gated runs):** `hmm_n032_p1` (`role = 'pilot'`), paired with its deterministic `4` disjoint distractors. Zero concept overlap between pilot and gated runs.

### 2.2 Leak-free document splits (`train` / `validation` / `test`) and seed separation

1. **Training stream (`train`):** Generated online per run via `hmm.sample_docs(h, seed, cid, js, 128)` with exact Bresenham schedule $\lfloor (k+1)\alpha \rfloor - \lfloor k\alpha \rfloor = 1$.
   - **Smoke seed:** `29999` (used only in 2-job GPU smoke; never analyzed or reused).
   - **Pilot seed:** `29919` (used only in the disclosed calibration pilot; **never reused in any gated run**).
   - **Gated seeds:** `29101, 29202, 29303, 29404, 29505, 29606` (strictly disjoint from Smoke `29999`, Pilot `29919`, Experiment 26's `26999, 26919, 26101, 26202, 26303`, and Experiments 13, 24, and 25).
2. **Validation split (`validation`):** `256` 128-token documents per target/pilot concept (`32,768` tokens/concept) generated with `val_seed = 20261203`. Used **exclusively** for learning-rate selection in the disclosed pilot (`select_pilot_rule`). Never used to report final data bills or evaluate gates.
3. **Held-out test split (`test`):** `1,024` 128-token documents per target (`131,072` tokens/target) generated with `eval_seed = 20261020` (same held-out test items as Experiments 24, 25, and 26 for direct cross-experiment comparability). Used **exclusively** for final data bills $T^\star$, elasticities, zero-shot law evaluation, and all gate verdicts `G1–G5`.
4. **Preflight `--check-only` verification:** Verifies exact identity of all `6` gated targets and `24` disjoint distractors against Experiment 24/25's `tasks.json`, verifies exact Bresenham schedules across $B \in \{16, 128\}$ and $\alpha \in \{0.05, 0.25, 1.00\}$, and verifies **zero SHA-256 document overlap** across `train` (first $2^{15}$ documents per concept and seed across all `8` seeds), `validation`, and `test`, as well as `validation` $\cap$ `test` $= \emptyset$.

### 2.3 Predictive-law `fit` vs `held-out` batch-size split (for H5 / G5)

- **`fit` split:** Batch size **$B = 128$** (`cosine` schedule across $\alpha \in \{0.05, 0.25, 1.00\}$; `n = 36` cells = `9` cells per `(size, K)` stratum).
- **`held-out` split:** Unseen batch size **$B = 16$** (`cosine` schedule across $\alpha \in \{0.05, 0.25, 1.00\}$; `n = 36` held-out `test` cells). Zero parameters are refit on $B = 16$.

### 2.4 Model architectures, optimizer, learning-rate schedules, and horizon ladder

- **Architectures (`13_ginc_hmm_complexity_vs_alignment/expt_v1/model.py`, vocabulary `301`, sequence length `L = 128`):**
  - `S`: 4 layers, $d_{\text{model}} = 256$, 4 heads, $d_{\text{mlp}} = 1024$ (`3,159,552` non-embedding parameters; `3,269,376` total). Base learning rate `1.0e-3`.
  - `M`: 8 layers, $d_{\text{model}} = 512$, 8 heads, $d_{\text{mlp}} = 2048$ (`25,220,096` non-embedding parameters; `25,439,744` total). Base learning rate `6.0e-4`.
- **Optimizer:** AdamW ($\beta = (0.9, 0.95)$, weight decay `0.1` on $\ge 2$D tensors, gradient norm clip `1.0`), `bfloat16` CUDA autocast during training, deterministic `float64` evaluation at checkpoints.
- **Exact learning-rate schedules (`constant` vs `cosine`):**
  Let $\eta_{\text{peak}} = \text{base\_lr}(\text{size}) \times m_{\text{pilot}}(\text{size}, B, \text{schedule})$, and let $S_{\text{total}} = T_{\text{horizon}} / (128 B)$ be the run's total optimizer steps. At zero-indexed step $s \in \{0, 1, \dots, S_{\text{total}} - 1\}$:
  1. **`constant` schedule ($T_{\text{horizon}} = 2^{26}$):** Linear warmup over $S_w = \min(200, \max(16, \text{round}(0.10 \cdot S_{\text{total}}))) = 200$ steps, then constant $1.0 \cdot \eta_{\text{peak}}$:
     $$\eta_{\text{const}}(s) = \eta_{\text{peak}} \cdot \min\!\left(1.0,\; \frac{s + 1}{S_w}\right).$$
  2. **`cosine` schedule (Chinchilla horizon-matched cosine decay to $\eta_{\min} = 0.10\,\eta_{\text{peak}}$ at $T_{\text{horizon}}$):** Linear warmup over $S_w = \min(200, \max(16, \text{round}(0.10 \cdot S_{\text{total}})))$ steps, followed by exact cosine decay reaching $0.10\,\eta_{\text{peak}}$ on the final step $s = S_{\text{total}} - 1$:
     $$\eta_{\text{cos}}(s; S_{\text{total}}) = \begin{cases} \eta_{\text{peak}} \cdot \dfrac{s + 1}{S_w}, & s + 1 \le S_w, \\[8pt] \eta_{\text{peak}} \cdot \Big[0.10 + 0.45 \cdot \big(1.0 + \cos(\pi u(s))\big)\Big], & s + 1 > S_w, \end{cases}$$
     where $u(s) = \min\!\big(1.0,\; ((s + 1) - S_w) / \max(S_{\text{total}} - S_w, 1)\big)$.
- **Matched primary horizon ladder $\mathcal{H}_4$ (identical evaluation budgets across schedules and batch sizes):**
  $$\mathcal{H}_4 = [2^{20}, 2^{22}, 2^{24}, 2^{26}] = [1{,}048{,}576,\; 4{,}194{,}304,\; 16{,}777{,}216,\; 67{,}108{,}864] \text{ tokens}.$$
  - For each of the `72` `(size, block, B, alpha)` cells (`2 sizes x 6 blocks x 2 B x 3 alphas`, with `none` at $\alpha = 1.00$ and `hmm` at $\alpha \in \{0.05, 0.25\}$):
    - **`constant`:** `1` trajectory trained to $T_{\max} = 2^{26}$, recording all `9` octave checkpoints $[2^{18}, 2^{19}, \dots, 2^{26}]$. Primary analysis reads $\mathcal{H}_4$ so `constant` and `cosine` share identical support; secondary analysis also reports the full 9-octave `constant` curve.
    - **`cosine` (matched-horizon):** `4` independent trajectories trained to $T_{\text{horizon}} \in \{2^{20}, 2^{22}, 2^{24}, 2^{26}\}$, each annealing its own cosine schedule to $0.10\,\eta_{\text{peak}}$ at $T_{\text{horizon}}$. The $T_{\text{horizon}} \in \{2^{20}, 2^{22}, 2^{24}\}$ runs evaluate at $T_{\text{horizon}}$; the $T_{\text{horizon}} = 2^{26}$ run additionally records intermediate octave checkpoints $[2^{18}, \dots, 2^{26}]$, providing a zero-extra-step secondary comparison against **unmatched fixed-$2^{26}$ cosine (`cosine_fixed26`)**.
  - Zero metric-dependent early stopping: every non-diverged run executes its full pre-declared $T_{\text{horizon}}$. Non-finite code lengths trigger early stop (`diverged_at = T`) and right-censoring if $\varepsilon^\star$ was not crossed earlier.

### 2.5 Smoke run, disclosed calibration pilot, and gated shard registry

1. **GPU smoke check (`2` runs to $T_{\text{smoke}} = [2^{18}, 2^{19}]$, `seed = 29999`, never analyzed):**
   - Smoke `0`: `S`, `B = 128`, `constant`, `none`, $\alpha = 1.00$, `1.0x`, $T_{\text{horizon}} = 2^{19}$.
   - Smoke `1`: `M`, `B = 16`, `cosine`, `hmm`, $\alpha = 0.05$, `8.0x`, $T_{\text{horizon}} = 2^{19}$ (exercises `cosine` decay AND the `B = 16, alpha = 0.05` zero-target-doc batches).
   - Both trained on `skampere1` `GPU 4` and replay-verified in `float64` (`verify29.py --smoke`).
2. **Disclosed calibration pilot (`32` runs to $T_{\text{pilot}} = 2^{23} = 8{,}388{,}608$ tokens; `seed = 29919`; `hmm_n032_p1`; `hmm` at $\alpha = 0.25$):**
   - Sweeps `2 sizes (S, M) x 2 batch sizes (16, 128) x 2 schedules (constant, cosine matched to 2^23) x 4 multipliers [1.0, 4.0, 8.0, 16.0]`.
   - **Frozen pilot selection rule:** For each `(size, B, schedule)` (`8` settings), pick $m_{\text{pilot}}(\text{size}, B, \text{schedule})$ minimizing finite `validation` learning error $\varepsilon_{\text{learn, val}}(2^{23})$; ties within `0.005` bits/token go to the smaller multiplier. Written to `runs/pilot/pilot_selection.json` and `CKPT_exp29.md` before any gated shard runs.
3. **Gated shard registry (`360` atomic shards = `72` `constant` trajectories + `288` `cosine` horizon-matched trajectories):**
   - Ordered deterministically by `(size == 'S', -T_horizon, batch_docs, schedule, block_id, alpha)` so the longest `M, T = 2^26, B = 16` shards launch first and fast `T = 2^20` shards fill the tail with minimal multi-GPU straggler time.

---

## 3. Metrics and Measurement Contract

### 3.1 Primary and secondary metrics

- **Token-level learning error $\varepsilon_{\text{learn}}(T)$ (bits/token, range $[0, \infty)$, lower is better, reference $0$ = exact forward-algorithm limit):**
  $$\varepsilon_{\text{learn}}(T) = \bar{\ell}_{\text{model}}(T) - \bar{\ell}_{\text{ref}}$$
  averaged over all `128` positions on the `1,024` held-out `test` target documents (and separately on the `256` `validation` documents for $\varepsilon_{\text{learn, val}}$), where $\bar{\ell}_{\text{ref}}$ is the exact forward-algorithm oracle code length for `none` ($\alpha = 1.00$) and the exact 5-component Bayes mixture code length under prior $(\alpha, (1-\alpha)/4, \dots)$ for `hmm` ($\alpha < 1.00$).
- **Primary metric — Data bill $T^\star$ (tokens, range $[2^{20}, 2^{26}]$ on $\mathcal{H}_4$, lower is better):** First horizon $T \in \mathcal{H}_4 = [2^{20}, 2^{22}, 2^{24}, 2^{26}]$ where held-out `test` $\varepsilon_{\text{learn}}(T) \le \varepsilon^\star = 0.10$ bits/token, log-log interpolated between adjacent horizons (`analyze24.tstar`). Status `0` = crossed, `+1` = right-censored at $2^{26}$ (including diverged cells), `-1` = left-censored at $2^{20}$. (Under `cosine`, if an intermediate matched-horizon run $T_h < 2^{26}$ diverged, its $\varepsilon_{\text{learn}}(T_h) = +\infty$ and crossing is evaluated over remaining finite horizons.)
- **Secondary metrics:** Single-trajectory `constant` and `cosine_fixed26` data bills on the full 9-octave grid $[2^{18}..2^{26}]$; Chinchilla horizon-mismatch bias $e_\alpha(\texttt{cosine}) - e_\alpha(\texttt{cosine\_fixed26})$; matched-LR sensitivity (comparing `cosine` vs `constant` on any `(size, B)` where pilot selected the same vs different multipliers, plus paired $\ln T^\star_{\text{cos}} - \ln T^\star_{\text{const}}$ token-efficiency shift at $\alpha = 1.00, 0.25, 0.05$); complexity elasticity $e_K$; elasticity ratio $E = e_\alpha / e_K$; right/left censoring rates by cell; sensitivity at $\varepsilon^\star \in \{0.05, 0.20\}$.

### 3.2 Pre-run measurement contract (`ml-research-practice.md` Step 1)

| Metric | Code path | Oracle model | Intended trained cell | Degenerate uniform model ($p = 1/300$) | Schedule boundary check |
|---|---|---|---|---|---|
| $\varepsilon_{\text{learn}}(T)$ (bits/tok) | `run29.py` -> `gpu_arm.code_lengths` | $0.000$ | Falls from $\sim 0.4\text{–}2.5$ at $2^{20}$ to $< 0.10$ by $2^{26}$ (except partial censoring at `K=32, alpha=0.05`) | $\approx 5.35$ bits/tok | `cosine` final step LR $= 0.10\,\eta_{\text{peak}}$; `constant` final step LR $= 1.00\,\eta_{\text{peak}}$ |
| $\ln T^\star$ on $\mathcal{H}_4$ | `analyze29.py` -> `A24.tstar` | Left-censored at $\ln 2^{20} = 13.86$ (`status = -1`) | Crosses in $[14.0, 18.02]$ (`status = 0`, or `+1` near $2^{26}$ at `K=32, alpha=0.05`) | Right-censored at $\ln 2^{26} = 18.02$ (`status = +1`) | Identical $\mathcal{H}_4$ grid for `cosine` and `constant` |
| $\Delta_{\text{sched}} e_\alpha(B)$ | `analyze29.py` paired Tobit diff | $0.000$ | Near $0$ (`[-0.08, +0.10]`) if step-limited dilution survives cosine | $0.000$ | Zero when `cosine` curve is a constant log-token shift of `constant` |

---

## 4. Statistical Estimators, Resampling, and Decision Gates

### 4.1 Primary estimators and independent second-fitter check

1. **Batch-size elasticity at $\alpha = 1.00$ (`G1` for `cosine`; secondary for `constant`):** For schedule $s \in \{\texttt{cosine}, \texttt{constant}\}$, pooled (`S`, `M` intercepts) censored-normal (Tobit) maximum likelihood (`analyze24.tobit`) on the `24` $\alpha = 1.00$ (`none`) cells across $B \in \{16, 128\}$:
   $$\ln T^\star = \mu_{\text{size}} + e_B(s) \ln B + e_K \ln n + \sigma \epsilon.$$
2. **Per-(schedule, batch-size) target-share elasticity $e_\alpha(s, B)$ (`G2`, `G3`, `G4`):** For each $s \in \{\texttt{cosine}, \texttt{constant}\}$ and $B \in \{16, 128\}$, pooled (`S`, `M` intercepts) Tobit regression on the `36` cells of $(s, B)$ across $\alpha \in \{0.05, 0.25, 1.00\}$ ( requiring full-rank uncensored design $\ge 5$ uncensored cells):
   $$\ln T^\star = \mu_{\text{size}} - e_\alpha(s, B) \ln \alpha + e_K \ln n + \sigma \epsilon.$$
   From these four fits:
   - $\Delta_B e_\alpha(\texttt{cosine}) = e_\alpha(\texttt{cosine}, 16) - e_\alpha(\texttt{cosine}, 128)$ (`G2`)
   - $\Delta_{\text{sched}} e_\alpha(128) = e_\alpha(\texttt{cosine}, 128) - e_\alpha(\texttt{constant}, 128)$ (`G3`)
   - $\Delta_{\text{sched}} e_\alpha(16) = e_\alpha(\texttt{cosine}, 16) - e_\alpha(\texttt{constant}, 16)$ (`G4`)
3. **Out-of-sample critical-batch law backtest under cosine decay (`G5`):** On `fit` batch size $B = 128$ (`cosine` cells, `n = 36`), for each `(size, K)` (`4` strata, `9` cells/stratum), fit $\ln(T_0(128) + T_1 / \alpha)$ to per-share weighted mean $\ln T^\star$ via bounded nonlinear least squares (`ln T0, ln T1 in [0, 30]`). Zero-shot forecast every held-out `test` cell at $B = 16$ (`cosine`, `n = 36` cells) under:
   - $\ln \widehat{T}^\star_{\text{step}}(16, \alpha) = \ln\!\big(T_0(128) \cdot (16 / 128) + T_1 / \alpha\big)$
   - $\ln \widehat{T}^\star_{\text{tok}}(16, \alpha) = \ln\!\big(T_0(128) + T_1 / \alpha\big)$
   Compute censoring-aware log-residuals (`analyze24.cens_resid`), weighted root-mean-squared log-errors $\text{RMSE}_{\text{step}}$ and $\text{RMSE}_{\text{tok}}$, and relative reduction $R_{\text{step vs tok}}(\texttt{cosine}) = 1 - \text{RMSE}_{\text{step}} / \text{RMSE}_{\text{tok}}$. (Also computed in parallel for `constant`.)
4. **Independent second-fitter parity:** Every Tobit point fit is independently refit from zero start with `scipy.optimize.minimize(..., method='L-BFGS-B', ftol=1e-15, gtol=1e-10, maxiter=20000)` and every nonlinear $(T_0, T_1)$ stratum is independently refit with bounded Nelder-Mead (`[0, 30]^2`); maximum relative parameter difference must be $\le 10^{-4}$.

### 4.2 Uncertainty (`20,000` stratified cluster bootstrap draws + 3-replicate rule)

- **Resampling unit:** Stratified cluster bootstrap over the **`6` independent `(seed, target)` blocks** — resample the `3` blocks within $n = 8$ (`B1, B2, B3`) with replacement, and independently resample the `3` blocks within $n = 32$ (`B4, B5, B6`) with replacement (`729` ordered cluster resamples, `100` distinct weight vectors). Every cell `(size, B, alpha, schedule)` inside a block receives that block's multiplicity weight, preserving exact within-block pairing between `cosine` and `constant` and between $B = 16$ and $B = 128$, and re-fitting $(T_0(128), T_1)$ in `G5` inside every draw.
- **Draws and seed:** `20,000` draws, deterministic PCG64 seed `29120326`. Degenerate draws (if any) are counted and reported, never silently dropped.
- **Interval type:** 95% percentile bootstrap interval (`[2.5th, 97.5th]` percentiles; `p-val=n/a`).
- **Per-replicate consistency (`per_replicate`):** Point estimates are also computed separately on each of the `3` complete complexity-paired replicates (`r = 1`: `B1+B4`; `r = 2`: `B2+B5`; `r = 3`: `B3+B6`, `24` cells/schedule each).

### 4.3 Pre-registered decision gates (`SUPPORTED` / `NOT_ESTABLISHED` / `NOT_SUPPORTED`)

All verdicts are reported at equal prominence, and `SUPPORTED` and `NOT_SUPPORTED` are strictly mutually exclusive for every gate:

| Gate | Quantity (subtraction order in words) | `SUPPORTED` iff | `NOT_SUPPORTED` (falsified) iff | `NOT_ESTABLISHED` iff |
|---|---|---|---|---|
| **G1** | $e_B(\texttt{cosine}, \alpha=1)$: log-token slope on $+\ln B$ across $B \in \{16, 128\}$ under matched-horizon `cosine` | Estimate $> 0.25$, 95% CI lower $> 0$, all 3 replicates $> 0$ | Estimate $\le 0.10$, 95% CI upper $< 0.25$, all 3 replicates $< 0.25$ | Neither `SUPPORTED` nor `NOT_SUPPORTED` |
| **G2** | $\Delta_B e_\alpha(\texttt{cosine}) = e_\alpha(\texttt{cosine}, B=16) - e_\alpha(\texttt{cosine}, B=128)$ (`B=16` minus `B=128`) | Estimate $\ge 0.10$, 95% CI lower $> 0$, all 3 replicates $> 0$ | Estimate $< 0.05$, 95% CI upper $< 0.10$, all 3 replicates $< 0.10$ | Neither `SUPPORTED` nor `NOT_SUPPORTED` |
| **G3** | $\Delta_{\text{sched}} e_\alpha(128) = e_\alpha(\texttt{cosine}, B=128) - e_\alpha(\texttt{constant}, B=128)$ (`cosine` minus `constant` at `B=128`) | $|\text{Estimate}| \le 0.10$, 95% CI strictly inside $(-0.15, +0.15)$, and $e_\alpha(\texttt{cosine}, 128)$ 95% CI upper $< 0.80$ | $|\text{Estimate}| \ge 0.15$, 95% CI excludes $0$, and all 3 replicates share the estimate's sign | Neither `SUPPORTED` nor `NOT_SUPPORTED` |
| **G4** | $\Delta_{\text{sched}} e_\alpha(16) = e_\alpha(\texttt{cosine}, B=16) - e_\alpha(\texttt{constant}, B=16)$ (`cosine` minus `constant` at `B=16`) | $|\text{Estimate}| \le 0.10$ and 95% CI strictly inside $(-0.15, +0.15)$ | $|\text{Estimate}| \ge 0.15$, 95% CI excludes $0$, and all 3 replicates share the estimate's sign | Neither `SUPPORTED` nor `NOT_SUPPORTED` |
| **G5** | $R_{\text{step vs tok}}(\texttt{cosine}) = 1 - \text{RMSE}_{\text{step}} / \text{RMSE}_{\text{tok}}$ on held-out $B = 16$ from $B = 128$ `cosine` fit | Estimate $\ge 0.20$, 95% CI lower $> 0$, all 3 replicates $> 0$ | Estimate $\le 0$, 95% CI upper $< 0.10$, and all 3 replicates $< 0.10$ | Neither `SUPPORTED` nor `NOT_SUPPORTED` |

---

## 5. Predictions File

Before any smoke, pilot, or gated run executes, concrete point/range predictions, gate verdicts for `G1–G5`, and expected censoring rates are written to [`PREDICTIONS.md`](PREDICTIONS.md), and its SHA-256 hash is recorded in `state/PREDICTIONS_SHA256` alongside `state/PROTOCOL_SHA256`.

---

## 6. Replay Verification (`verify29.py`)

- **Per shard (on GPU immediately after training):** Verifies `DONE` SHA-256 hashes, source and prep hashes, exact learning-rate schedule trace (`lr_first`, `lr_peak`, `lr_final`), deterministic training-stream regeneration (`stream_sha256` and document counts), and `float64` checkpoint replay (`< 10^{-9}` bits/token max abs diff on both `test` and `validation` slices and per-position curves). Writes `VERIFIED` and retains only the final checkpoint of each shard on disk to bound scratch storage.
- **Merged (CPU):** Regenerates concepts and certified Hankel ranks, checks independent log-space forward oracle/mixture parity (`< 10^{-9}` bits), checks `VERIFIED` markers on all `360` gated shards, reruns `analyze29.py` verifying exact point/verdict reproducibility, and verifies independent second-fitter agreement (`<= 10^{-4}`).

---

## 7. Hardware, GPU Assignment, Autopilot Lessons from Exp 26, and Hard Budget Cap

- **Hardware & strict GPU assignment:** `skampere1` (`NVIDIA A100-SXM4-80GB`).
  - **Foreground smoke & pilot runs:** `GPU 4` ONLY (`CUDA_VISIBLE_DEVICES=4`).
  - **Gated run (`launch/autopilot29.sh`):** Planned for **`GPUs 4, 5, 6, 7`** (`CUDA_VISIBLE_DEVICES` passed as CLI argument `4,5,6,7`, hard-refusing `GPUs 0, 1` and verifying `< 2000 MiB` used before initial claim).
- **Fixes incorporated from Experiment 26 (`launch/autopilot29.sh`):**
  1. **Parent-shell reaping (no subshell `$(wait_slot)`):** `wait_slot` runs directly in the parent shell and assigns `SLOT_RESULT`, calling `reap` (`wait "$p" 2>/dev/null || true; unset "PID_GPU[$p]"`) in the parent shell so `PID_GPU` never accumulates historical PIDs or stalls on recycled OS PIDs.
  2. **Separate physical GPU-card-hours vs job-slot hours from start:** `autopilot29.sh`, `CKPT_exp29.md`, and `report29.py` track and report **both** (a) true cumulative **physical GPU-card-hours** (`state/ACCUM_CARD_SECONDS`: elapsed active wall-seconds $\times$ active GPU cards for that stage, charging `1` card during 1-GPU smoke/pilot, `0` while idle between invocations, and `N_GPUS` during multi-GPU Stage 3) and (b) summed **job-slot hours** (`logs/status.tsv` column 7).
  3. **Runtime knobs (`state/`):** `JOBS_PER_GPU=4`, `MAX_JOBS=16`, `MIN_FREE_MB=16000`, `MAX_UTIL=100` (matching actual settings from the start; `touch state/STOP` drains cleanly).
- **Hard budget cap (`12.0` physical GPU-card-hours, NO RAISE):**
  - Enforced via CLI argument (`12` -> `43,200` physical GPU-card-seconds, never raised). Expected total cost across smoke + `32`-run pilot (`~0.18` card-hours) + `360` gated shards (`~8.5–9.8` card-hours) is **`~8.7–10.0` physical GPU-card-hours** (`~2.2–2.5` wall-clock hours on GPUs `4, 5, 6, 7`).

---

## 8. Disclosures and Deviations

*(None at protocol freeze. Disclosed pilot results and any runtime notes are logged in `CKPT_exp29.md` and `runs/pilot/pilot_selection.json` without editing Sections 1–7 of this file.)*

**TLDR-end:** [the-difficulty-confound: Exp 29 protocol] Pre-registered test of whether step-limited dilution elasticity survives Chinchilla horizon-matched cosine LR decay (`0.1x` floor across $\mathcal{H}_4 = \{2^{20}, 2^{22}, 2^{24}, 2^{26}\}$) vs constant LR across $B \in \{16, 128\}$, $\alpha \in \{0.05, 0.25, 1.00\}$, `S` and `M` transformers, `6` fresh stratified `(seed, target)` blocks, `20,000` bootstrap draws, and a hard `12.0` GPU-card-hour cap on `skampere1` GPUs `4–7`.
