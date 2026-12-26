import SurpyvalProofs.Definitions

/-!
# Rows with covariates

`WeibullPH`, proportional hazards on a Weibull, as in SurPyval: the cumulative hazard at the age `x` of
a unit with the covariates `z` is `(x / alpha) ^ beta * exp (gamma ⬝ᵥ z)`. At each `z` that is a Weibull
with the same shape and a scale of its own (`phScale`, `surv_phScale`). So a row adds to the
log-likelihood what `Definitions.lean` says, at that scale.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

/-- One row of a regression: what is known of `n` units and their window, and their covariates. -/
structure PHRow (p : ℕ) where
  /-- what is known, the window and the number of units -/
  row : Row
  /-- the covariates (`Z`) -/
  z : Fin p → ℝ

variable {p : ℕ}

/-- The scale of the Weibull that units with the covariates `z` have. -/
noncomputable def phScale (alpha beta : ℝ) (gamma z : Fin p → ℝ) : ℝ :=
  alpha * exp (-(gamma ⬝ᵥ z) / beta)

/-- The log-likelihood of a regression with the scale `alpha`, the shape `beta` and the coefficients
`gamma`. -/
noncomputable def phLogLik (rows : List (PHRow p)) (alpha beta : ℝ) (gamma : Fin p → ℝ) : ℝ :=
  (rows.map fun r => r.row.logLik (phScale alpha beta gamma r.z) beta).sum

/-- A *peak*: near it, in all the parameters at once, every other point is lower. -/
def IsPHPeak (rows : List (PHRow p)) (alpha beta : ℝ) (gamma : Fin p → ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ ∀ᶠ q : ℝ × ℝ × (Fin p → ℝ) in 𝓝 (alpha, beta, gamma),
    q ≠ (alpha, beta, gamma) → phLogLik rows q.1 q.2.1 q.2.2 < phLogLik rows alpha beta gamma

/-- A *top*: near it no point is higher. A level stretch consists of tops, and every peak is one. -/
def IsPHTop (rows : List (PHRow p)) (alpha beta : ℝ) (gamma : Fin p → ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ ∀ᶠ q : ℝ × ℝ × (Fin p → ℝ) in 𝓝 (alpha, beta, gamma),
    phLogLik rows q.1 q.2.1 q.2.2 ≤ phLogLik rows alpha beta gamma

/-- A *top*: near it no point is higher. A level stretch consists of tops, and every peak is one. -/
def IsPHTop (rows : List (PHRow p)) (alpha beta : ℝ) (gamma : Fin p → ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ ∀ᶠ q : ℝ × ℝ × (Fin p → ℝ) in 𝓝 (alpha, beta, gamma),
    phLogLik rows q.1 q.2.1 q.2.2 ≤ phLogLik rows alpha beta gamma

/-! ## Checks of the definitions -/

lemma phScale_pos {alpha beta : ℝ} {gamma z : Fin p → ℝ} (ha : 0 < alpha) :
    0 < phScale alpha beta gamma z := mul_pos ha (exp_pos _)

/-- The chance to live longer than `x` is that of `WeibullPH`. -/
lemma surv_phScale {alpha beta x : ℝ} {gamma z : Fin p → ℝ} (ha : 0 < alpha) (hb : 0 < beta)
    (hx : 0 ≤ x) :
    surv (phScale alpha beta gamma z) beta x =
      exp (-((x / alpha) ^ beta * exp (gamma ⬝ᵥ z))) := by
  have h : x / phScale alpha beta gamma z = x / alpha * exp ((gamma ⬝ᵥ z) / beta) := by
    rw [phScale, neg_div, exp_neg]; field_simp
  rw [surv, h, mul_rpow (by positivity) (exp_pos _).le, ← exp_mul, div_mul_cancel₀ _ hb.ne']

end Surpyval

#print axioms Surpyval.surv_phScale
