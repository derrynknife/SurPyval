import SurpyvalProofs.PhOneCurveRows

/-!
# One best rate at a held shape and held coefficients

What `docs/proofs/ph_one_curve.rst` says after its Theorem 5a (`one_rate_at_most`): so with any windows the peaks lie on a surface in the shape and the coefficients.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.PhOneCurveOneRate

variable {p : ℕ} {rows : List (PHRow p)}

/-- **After Theorem 5a** of ph_one_curve.rst: at a held shape and held coefficients there is one best rate at most, for any rows in any windows of which one says something. -/
theorem one_rate_at_most (h : ∀ r ∈ rows, r.row.Legal) (hs : ∃ r ∈ rows, r.row.Says) {b : ℝ} (hb : 0 < b) (γ : Fin p → ℝ) {u u' : ℝ}
    (h1 : ∀ v, linLik rows b (v, γ) ≤ linLik rows b (u, γ)) (h2 : ∀ v, linLik rows b (v, γ) ≤ linLik rows b (u', γ)) : u = u' := by
  set f : ℝ → ℝ := fun t => (rows.map fun r => r.row.logLik (scaleAt b (t * exp (γ ⬝ᵥ r.z))) b).sum with hf
  have e : ∀ v, linLik rows b (v, γ) = f (exp v) := fun v => by
    simp only [linLik, Row.inLogRate, hf, exp_add]
  have E := fun r : PHRow p => exp_pos (γ ⬝ᵥ r.z)
  by_cases hc : ∃ r ∈ rows, r.row.Curved
  · by_contra hne
    have hx := exp_pos u; have hy := exp_pos u'
    have ne : exp u ≠ exp u' := fun he => hne (exp_injective he)
    have mid : (f (exp u) + f (exp u')) / 2 < f ((exp u + exp u') / 2) := by
      obtain ⟨r0, hr0, hc0⟩ := hc
      have two : ∀ r : PHRow p, (exp u + exp u') / 2 * exp (γ ⬝ᵥ r.z) = (1 / 2 : ℝ) • (exp u * exp (γ ⬝ᵥ r.z)) + (1 / 2 : ℝ) • (exp u' * exp (γ ⬝ᵥ r.z)) := fun r => by simp only [smul_eq_mul]; ring
      have s : (f (exp u) + f (exp u')) / 2 = (rows.map fun r => (1 / 2) * r.row.logLik (scaleAt b (exp u * exp (γ ⬝ᵥ r.z))) b + (1 / 2) * r.row.logLik (scaleAt b (exp u' * exp (γ ⬝ᵥ r.z))) b).sum := by
        rw [List.sum_map_add, List.sum_map_mul_left, List.sum_map_mul_left]; ring
      rw [s]
      refine List.sum_lt_sum _ _ (fun r hr => ?_) ⟨r0, hr0, ?_⟩
      · rw [two r]
        exact (row_concave_rate (h r hr) hb).2 (mul_pos hx (E r)) (mul_pos hy (E r)) (by norm_num) (by norm_num) (by norm_num)
      · rw [two r0]
        exact (row_strict_rate (h r0 hr0) hc0 hb).2 (mul_pos hx (E r0)) (mul_pos hy (E r0)) (fun he => ne (mul_right_cancel₀ (E r0).ne' he)) (by norm_num) (by norm_num) (by norm_num)
    have a := h1 u'; have a' := h2 u
    have m := h1 (log ((exp u + exp u') / 2))
    rw [e, e, exp_log (by positivity)] at m
    rw [e, e] at a a'
    linarith
  · -- every row falls in the rate: there is no best
    push Not at hc
    exfalso
    obtain ⟨r0, hr0, hsay⟩ := hs
    have := h1 (u - 1)
    refine absurd this (not_le.2 ?_)
    have lt : ∀ r : PHRow p, exp (u - 1) * exp (γ ⬝ᵥ r.z) < exp u * exp (γ ⬝ᵥ r.z) := fun r => mul_lt_mul_of_pos_right (exp_lt_exp.2 (by linarith)) (E r)
    rw [e, e]
    refine List.sum_lt_sum _ _ (fun r hr => ?_) ⟨r0, hr0, ?_⟩
    · obtain ⟨c, c0, -, g⟩ := row_line (h r hr) (hc r hr) hb
      rw [g _ (mul_pos (exp_pos _) (E r)), g _ (mul_pos (exp_pos _) (E r))]
      exact neg_le_neg (mul_le_mul_of_nonneg_left (lt r).le c0)
    · obtain ⟨c, -, c0, g⟩ := row_line (h r0 hr0) (hc r0 hr0) hb
      rw [g _ (mul_pos (exp_pos _) (E r0)), g _ (mul_pos (exp_pos _) (E r0))]
      exact neg_lt_neg (mul_lt_mul_of_pos_left (lt r0) (c0 hsay))

end Surpyval.PhOneCurveOneRate

#print axioms Surpyval.PhOneCurveOneRate.one_rate_at_most
