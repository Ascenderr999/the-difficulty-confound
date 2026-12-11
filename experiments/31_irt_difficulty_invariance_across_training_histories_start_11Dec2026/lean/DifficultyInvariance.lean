import Mathlib

/-!
# Two lemmas behind the IRT invariance experiment (matrix-likelihood statements)

1. Shared exposure: if all models share one exposure value per item type, the Bernoulli log-likelihood of the whole
   response matrix depends on item complexity `c_j` and exposure effect `γ` only through the effective difficulty
   `c_j - γ E_{type j} / a_j`.  (So complexity and exposure are not separately identified from one group's matrix.)
2. Rasch score order: for fixed ability nodes and weights, the expected score `σ(θ - b)` is strictly decreasing in `b`;
   with the ridge from the `N(0, τ²)` prior, the M-step score function is strictly decreasing, so items with a larger
   score equation value have a smaller difficulty (b runs opposite to score).
-/

open Finset BigOperators

namespace DifficultyInvariance

/-- Logit of the success probability: `a (θ - c) + γ x`. -/
noncomputable def logit (a θ c γ x : ℝ) : ℝ := a * (θ - c) + γ * x

/-- Effective difficulty once the exposure term is absorbed. -/
noncomputable def effDiff (a c γ x : ℝ) : ℝ := c - γ * x / a

theorem logit_eq_effDiff (a θ c γ x : ℝ) (ha : a ≠ 0) :
    logit a θ c γ x = a * (θ - effDiff a c γ x) := by
  unfold logit effDiff
  field_simp
  ring

/-- Bernoulli log-likelihood of response `y` at logit `η`. -/
noncomputable def bernLL (y η : ℝ) : ℝ := y * η - Real.log (1 + Real.exp η)

section Matrix

variable {I J : Type*} [Fintype I] [Fintype J]

/-- Log-likelihood of the response matrix `Y` when item `j` has discrimination `a j`, complexity `c j`, and every model `i`
has ability `θ i` and exposure `E (t j)` on the type `t j` of item `j` (exposure shared by all models). -/
noncomputable def matLL {T : Type*} (Y : I → J → ℝ) (θ : I → ℝ) (a c : J → ℝ) (γ : ℝ) (t : J → T) (E : T → ℝ) : ℝ :=
  ∑ i, ∑ j, bernLL (Y i j) (logit (a j) (θ i) (c j) γ (E (t j)))

/-- Shared exposure: two (complexity, exposure effect) pairs with the same effective difficulty give the same
matrix likelihood, for every response matrix and every ability vector. -/
theorem matLL_depends_only_on_effDiff {T : Type*} (Y : I → J → ℝ) (θ : I → ℝ) (a c c' : J → ℝ) (γ γ' : ℝ)
    (t : J → T) (E : T → ℝ) (ha : ∀ j, a j ≠ 0)
    (h : ∀ j, effDiff (a j) (c j) γ (E (t j)) = effDiff (a j) (c' j) γ' (E (t j))) :
    matLL Y θ a c γ t E = matLL Y θ a c' γ' t E := by
  unfold matLL
  refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
  rw [logit_eq_effDiff _ _ _ _ _ (ha j), logit_eq_effDiff _ _ _ _ _ (ha j), h j]

/-- Consequence: for any exposure effect `γ'` there is a complexity vector with the same likelihood. -/
theorem exposure_not_identified {T : Type*} (Y : I → J → ℝ) (θ : I → ℝ) (a c : J → ℝ) (γ γ' : ℝ)
    (t : J → T) (E : T → ℝ) (ha : ∀ j, a j ≠ 0) :
    ∃ c' : J → ℝ, matLL Y θ a c γ t E = matLL Y θ a c' γ' t E := by
  refine ⟨fun j => c j - γ * E (t j) / a j + γ' * E (t j) / a j, ?_⟩
  apply matLL_depends_only_on_effDiff Y θ a c _ γ γ' t E ha
  intro j
  unfold effDiff
  ring

end Matrix

section Rasch

/-- The Rasch success probability. -/
noncomputable def sig (x : ℝ) : ℝ := 1 / (1 + Real.exp (-x))

theorem sig_strictMono : StrictMono sig := by
  intro x y hxy
  unfold sig
  have h : Real.exp (-y) < Real.exp (-x) := Real.exp_lt_exp.mpr (by linarith)
  have hpos : 0 < 1 + Real.exp (-y) := by positivity
  exact one_div_lt_one_div_of_lt hpos (by linarith)

/-- For fixed ability, the expected score of an item is strictly decreasing in its difficulty. -/
theorem expectedScore_strictAnti (θ : ℝ) : StrictAnti (fun b : ℝ => sig (θ - b)) := by
  intro b₁ b₂ h
  exact sig_strictMono (by linarith)

variable {Q : Type*} [Fintype Q]

/-- The M-step score function of the Rasch fit: posterior-weighted expected score plus the ridge from the
`N(0, τ²)` prior on difficulty. -/
noncomputable def scoreFn (N θ : Q → ℝ) (τ2 : ℝ) (b : ℝ) : ℝ := ∑ q, N q * sig (θ q - b) - b / τ2

theorem scoreFn_strictAnti (N θ : Q → ℝ) (hN : ∀ q, 0 ≤ N q) (τ2 : ℝ) (hτ : 0 < τ2) :
    StrictAnti (scoreFn N θ τ2) := by
  intro b₁ b₂ h
  unfold scoreFn
  have hsum : ∑ q, N q * sig (θ q - b₂) ≤ ∑ q, N q * sig (θ q - b₁) := by
    apply Finset.sum_le_sum
    intro q _
    exact mul_le_mul_of_nonneg_left (le_of_lt (expectedScore_strictAnti (θ q) h)) (hN q)
  have hr : b₁ / τ2 < b₂ / τ2 := div_lt_div_of_pos_right h hτ
  linarith

/-- The score equation orders difficulty opposite to score: if two items satisfy
`scoreFn b = s` with `s_j < s_k`, then `b_k < b_j`. -/
theorem difficulty_order_opposite_to_score (N θ : Q → ℝ) (hN : ∀ q, 0 ≤ N q) (τ2 : ℝ) (hτ : 0 < τ2)
    {bj bk sj sk : ℝ} (hj : scoreFn N θ τ2 bj = sj) (hk : scoreFn N θ τ2 bk = sk) (hs : sj < sk) :
    bk < bj := by
  by_contra hcon
  have hle : bj ≤ bk := not_lt.mp hcon
  have := (scoreFn_strictAnti N θ hN τ2 hτ).antitone hle
  rw [hj, hk] at this
  linarith

end Rasch

end DifficultyInvariance

#print axioms DifficultyInvariance.logit_eq_effDiff
#print axioms DifficultyInvariance.matLL_depends_only_on_effDiff
#print axioms DifficultyInvariance.exposure_not_identified
#print axioms DifficultyInvariance.sig_strictMono
#print axioms DifficultyInvariance.expectedScore_strictAnti
#print axioms DifficultyInvariance.scoreFn_strictAnti
#print axioms DifficultyInvariance.difficulty_order_opposite_to_score
