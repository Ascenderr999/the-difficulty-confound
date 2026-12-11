# Pre-Run Predictions: Experiment 29 (`29_cosine_decay_vs_constant_alpha_elasticity_start_03Dec2026`)

**Doc link:** <https://github.com/brando90/the-difficulty-confound/blob/main/experiments/29_cosine_decay_vs_constant_alpha_elasticity_start_03Dec2026/PREDICTIONS.md>

**As of:** 12-03-2026 (written immediately after `PROTOCOL.md` and **before** any smoke, pilot, or gated run of Experiment 29).
**Provenance:** Analytical projections computed (`no LLM, python on skampere1`) from Experiment 25's (`25_alpha_elasticity_diagnosis`) and Experiment 26's (`26_batch_size_critical_batch_elasticity_start_01Dec2026`) committed `tstar.csv` and `analysis.json` under the critical-batch step-plus-target-token model $T^\star(B, \alpha) = S_0 L B + T_1 / \alpha$.

---

## 1. Gate Verdict and Quantitative Predictions (`G1`–`G5`)

All quantities are evaluated on the held-out `test` split (`n = 1,024` 128-token documents per target, `eval_seed = 20261020`, zero overlap with `train` and `validation`) across the matched 4-horizon ladder $\mathcal{H}_4 = \{2^{20}, 2^{22}, 2^{24}, 2^{26}\}$, pooled over `S` (`3.16M` non-embedding params) and `M` (`25.22M` non-embedding params) across `6` fresh independent `(seed, target)` blocks (`29101..29606` on `hmm_n008_t1..t3` and `hmm_n032_t1..t3`), with 95% stratified cluster bootstrap intervals (`20,000` draws).

| Gate | Quantity (subtraction order in words) | Predicted point estimate | Predicted plausible range | Predicted verdict | Reasoning |
|---|---|---|---|---|---|
| **G1** | $e_B(\texttt{cosine}, \alpha=1.00)$: log-token slope on $+\ln B$ across $B \in \{16, 128\}$ under matched-horizon `cosine` | **+0.62** | `[+0.48, +0.76]` | **`SUPPORTED`** | Horizon-matched cosine decay lowers final-iterate SGD/AdamW noise at both $B=16$ and $B=128$ (~15%–30% fewer tokens at both batch sizes), preserving the large step-count floor $S_0 L B$ at $B = 128$. |
| **G2** | $\Delta_B e_\alpha(\texttt{cosine}) = e_\alpha(\texttt{cosine}, B=16) - e_\alpha(\texttt{cosine}, B=128)$ (`B=16` minus `B=128`) | **+0.26** | `[+0.14, +0.38]` | **`SUPPORTED`** | Over the wider share span $\alpha \in \{0.05, 0.25, 1.00\}$, $e_\alpha(\texttt{cosine})$ is expected around `~0.35–0.44` at $B=128$ (steeper than Exp 26's `0.285` because $\alpha = 0.05$ reaches deeper into the low-share hinge) and `~0.62–0.70` at $B=16$. |
| **G3** | $\Delta_{\text{sched}} e_\alpha(128) = e_\alpha(\texttt{cosine}, B=128) - e_\alpha(\texttt{constant}, B=128)$ (`cosine` minus `constant` at `B=128`) | **+0.02** | `[-0.07, +0.11]` | **`SUPPORTED`** | Annealing to `0.1x` at each matched horizon reduces log-bills roughly additively across $\alpha \in \{0.05, 0.25, 1.00\}$, keeping the slope difference near zero (`< 0.10` in magnitude). Risk note: if paired bootstrap CI half-width exceeds `~0.11`, `G3` could land `NOT_ESTABLISHED` even with a small point difference. |
| **G4** | $\Delta_{\text{sched}} e_\alpha(16) = e_\alpha(\texttt{cosine}, B=16) - e_\alpha(\texttt{constant}, B=16)$ (`cosine` minus `constant` at `B=16`) | **+0.01** | `[-0.08, +0.10]` | **`SUPPORTED`** | At $B=16$, $\alpha B \in \{0.8, 4, 16\}$ is already near/below $B_{\text{crit}}$; matched-horizon cosine lowers token bills across all three shares similarly without overturning small-batch elasticity. Same CI-width risk note toward `NOT_ESTABLISHED` if noise exceeds `~0.12`. |
| **G5** | $R_{\text{step vs tok}}(\texttt{cosine}) = 1 - \text{RMSE}_{\text{step}} / \text{RMSE}_{\text{tok}}$ on held-out $B = 16$ from $B = 128$ `cosine` fit | **+0.36** | `[+0.18, +0.55]` | **`SUPPORTED`** | Scaling $T_0(128)$ by $16/128 = 1/8$ removes the $\sim 3.5\times$ systematic overprediction of $B=16$ bills at $\alpha \in \{0.25, 1.00\}$ that a batch-invariant token floor commits. (Learned from Exp 26 where `G3` came in at `0.299`, lower than analytic `0.68`, due to target-to-target variance at $\alpha \ll 1$.) |

---

## 2. Explicit Pre-Run Censoring-Rate Predictions (`T_min = 2^20`, `T_max = 2^26`)

1. **Left-censoring at $T_{\min} = 2^{20}$ (`1,048,576` tokens):**
   - Predicted **`0%` (`0 / 144` cells)** across both `constant` and `cosine` (in Experiment 26, the fastest cell `S, K=8, B=16, alpha=1.0` had minimum $\log_2 T^\star = 20.63 > 20.0$).
2. **Right-censoring at $T_{\max} = 2^{26}$ (`67,108,864` tokens):**
   - **At $\alpha \in \{0.25, 1.00\}$ (`48` cells per schedule) and at $K = 8, \alpha = 0.05$ (`12` cells per schedule):** Predicted **`0%–3%`** (`0–2` of `60` cells per schedule).
   - **At $K = 32, \alpha = 0.05$ (`12` cells per schedule = `S` and `M` across $B \in \{16, 128\} \times 3$ blocks):** Projected $\log_2 T^\star$ sits right at `25.4–26.2`, straddling $2^{26}$. We predict **`4–9` of `12` cells (`33%–75%` of this stratum)** right-censored under `constant` LR, and **`1–6` of `12` cells (`8%–50%` of this stratum)** right-censored under matched-horizon `cosine` (because annealing to `0.1x` at $2^{26}$ lowers final `learn_bits` by `~0.01–0.03` bits/token, pulling borderline `0.10–0.12` runs below `0.10`).
   - **Overall right-censoring rate across all `72` cells per schedule (`144` total):**
     - `constant`: **`~8%` (plausible range `4%–15%`, i.e., `3–11` of `72` cells)**.
     - `cosine`: **`~5%` (plausible range `1%–11%`, i.e., `1–8` of `72` cells)**.
     - Combined `144` cells: **`~6.5%` (plausible range `3%–13%`)**, far below levels where Tobit identification degrades (`>= 85%` uncensored cells overall, `100%` uncensored at $\alpha \in \{0.25, 1.00\}$).

---

## 3. Secondary Sanity and Control Predictions

1. **Pilot learning-rate selections (`seed = 29919`, `hmm_n032_p1`, $\alpha = 0.25$, $T_{\text{pilot}} = 2^{23}$, multipliers `[1x, 4x, 8x, 16x]`):**
   - At $B = 16$, both schedules will select `1x–4x` on `S` and `4x–8x` on `M`.
   - At $B = 128$, `S` will select `8x–16x` and `M` will select `4x–8x`, with `cosine` selecting an equal or $1\text{–}2\times$ higher peak multiplier than `constant` because cosine decay anneals late-stage oscillation.
2. **Token-efficiency shift (`cosine` minus `constant` mean $\ln T^\star$):**
   - Paired mean $\ln T^\star(\texttt{cosine}) - \ln T^\star(\texttt{constant}) < 0$ (expected `-0.10` to `-0.35` nats, i.e., `10%–30%` fewer tokens under matched-horizon cosine decay), while the **slope** $e_\alpha$ changes by `< 0.10`.
3. **Chinchilla horizon-mismatch bias (`cosine` matched-horizon vs `cosine_fixed26` intermediate checkpoints):**
   - Reading intermediate checkpoints along the single $T = 2^{26}$ cosine trajectory (`cosine_fixed26`) leaves early crossings ($\alpha = 1.00$, $B = 16$) un-annealed while annealing late crossings ($\alpha = 0.05$), slightly **flattening** $e_\alpha(\texttt{cosine\_fixed26})$ relative to matched-horizon $e_\alpha(\texttt{cosine})$ (`e_alpha(cosine) - e_alpha(cosine_fixed26) > 0`, expected `+0.02` to `+0.10`).

**TLDR-end:** [the-difficulty-confound: Exp 29 predictions] Pre-registered calls recorded before any run: `G1` (`+0.62`), `G2` (`+0.26`), `G3` (`+0.02`), `G4` (`+0.01`), and `G5` (`+0.36`) all predicted `SUPPORTED`, with `0%` left-censoring at $2^{20}$ and `~6.5%` (`3%–13%`) overall right-censoring at $2^{26}$ concentrated in `K = 32, alpha = 0.05` (`constant ~8%` vs `cosine ~5%`).
