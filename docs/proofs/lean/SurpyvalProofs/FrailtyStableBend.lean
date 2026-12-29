import SurpyvalProofs.FrailtyStable

/-!
# Shared frailty: the positive stable is not concave in general

The text after Theorem 7 of `docs/proofs/frailty.rst`, for one failure and for two.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyStable

namespace Surpyval.FrailtyStableBend

variable {α : ℝ} {μ : Measure ℝ}

/-- One failure: `ψ = log α - (1 - α) log H - H ^ α`. -/
theorem stable_one (h0 : 0 < α) (hμ : IsPositiveStable α μ) (x : ℝ) :
    psi μ 1 (exp x) = log α - (1 - α) * x - exp (α * x) := by
  have e : exp x ^ α = exp (α * x) := by rw [← exp_mul, mul_comm]
  rw [psi, mass_stable hμ 1 (exp_pos x), e]
  have p : (P α 1).eval (exp (α * x)) = α * exp (α * x) := by simp [P]
  rw [p, pow_one, log_mul (by positivity) (by positivity), log_mul (exp_pos _).ne' (by positivity), log_exp, log_inv,
    log_exp, log_mul h0.ne' (exp_pos _).ne', log_exp]
  ring

/-- With one failure what a group adds is concave in `log H`. -/
theorem stable_one_concave (h0 : 0 < α) (hμ : IsPositiveStable α μ) :
    ConcaveOn ℝ univ fun x => psi μ 1 (exp x) := by
  simp only [stable_one h0 hμ]
  have c : ConvexOn ℝ univ fun x : ℝ => exp (α * x) := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    have := convexOn_exp.2 (mem_univ (α * x)) (mem_univ (α * y)) ha hb hab
    simp only [smul_eq_mul] at this ⊢
    rwa [show α * (a * x + b * y) = a * (α * x) + b * (α * y) by ring]
  have l : ConcaveOn ℝ univ fun x : ℝ => log α - (1 - α) * x :=
    ⟨convex_univ, fun x _ y _ a b _ _ hab => le_of_eq (by simp only [smul_eq_mul]; linear_combination (log α) * hab)⟩
  exact l.sub c

/-- Two failures, with `c = α / (1 - α)` and `s = H ^ α`. -/
theorem stable_two (h0 : 0 < α) (h1 : α < 1) (hμ : IsPositiveStable α μ) (x : ℝ) :
    psi μ 2 (exp x) = log (α * (1 - α)) - (2 - α) * x - exp (α * x) + log (1 + α / (1 - α) * exp (α * x)) := by
  have e : exp x ^ α = exp (α * x) := by rw [← exp_mul, mul_comm]
  have h1' : 0 < 1 - α := by linarith
  rw [psi, mass_stable hμ 2 (exp_pos x), e]
  have p : (P α 2).eval (exp (α * x)) = α * (1 - α) * (exp (α * x) * (1 + α / (1 - α) * exp (α * x))) := by
    simp [P]; field_simp; ring
  rw [p, log_mul (by positivity) (by positivity), log_mul (exp_pos _).ne' (by positivity), log_exp, log_inv, log_pow,
    log_exp, log_mul (by positivity) (by positivity), log_mul (exp_pos _).ne' (by positivity), log_exp]
  push_cast; ring

/-- The second derivative for two failures, `α² s (c / (1 + c s)² - 1)`. -/
theorem stable_two_bend (h0 : 0 < α) (h1 : α < 1) (hμ : IsPositiveStable α μ) :
    ∃ g : ℝ → ℝ, (∀ x, HasDerivAt (fun x => psi μ 2 (exp x)) (g x) x) ∧ ∀ x, HasDerivAt g
      (α ^ 2 * exp (α * x) * (α / (1 - α) / (1 + α / (1 - α) * exp (α * x)) ^ 2 - 1)) x := by
  have h1' : 0 < 1 - α := by linarith
  obtain ⟨c, hc⟩ : ∃ c, c = α / (1 - α) := ⟨_, rfl⟩
  have c0 : 0 < c := by rw [hc]; positivity
  simp only [stable_two h0 h1 hμ, ← hc]
  have s (x : ℝ) : HasDerivAt (fun x => exp (α * x)) (α * exp (α * x)) x :=
    (((hasDerivAt_id' x).const_mul α).exp).congr_deriv (by ring)
  have q (x : ℝ) : HasDerivAt (fun x => 1 + c * exp (α * x)) (c * (α * exp (α * x))) x := ((s x).const_mul c).const_add 1
  have p (x : ℝ) : 1 + c * exp (α * x) ≠ 0 := by positivity
  refine ⟨fun x => -(2 - α) - α * exp (α * x) + c * (α * exp (α * x)) / (1 + c * exp (α * x)), fun x => ?_, fun x => ?_⟩
  · have l : HasDerivAt (fun x : ℝ => log (α * (1 - α)) - (2 - α) * x) (-(2 - α)) x :=
      (((hasDerivAt_id' x).const_mul (2 - α)).const_sub _).congr_deriv (by ring)
    exact (l.fun_sub (s x)).fun_add ((q x).log (p x))
  · have a := (((s x).const_mul α).const_sub (-(2 - α))).fun_add ((((s x).const_mul α).const_mul c).fun_div (q x) (p x))
    refine a.congr_deriv ?_
    have := p x
    field_simp; ring

/-- Two failures: at `α ≤ 1 / 2` what a group adds is concave in `log H`, and at an `α` above `1 / 2` it is not, as its
second derivative is above 0 for small `H`. -/
theorem stable_two_concave_iff (h0 : 0 < α) (h1 : α < 1) (hμ : IsPositiveStable α μ) :
    ConcaveOn ℝ univ (fun x => psi μ 2 (exp x)) ↔ α ≤ 1 / 2 := by
  obtain ⟨g, d1, d2⟩ := stable_two_bend h0 h1 hμ
  have h1' : 0 < 1 - α := by linarith
  obtain ⟨c, hc⟩ : ∃ c, c = α / (1 - α) := ⟨_, rfl⟩
  have c0 : 0 < c := by rw [hc]; positivity
  simp only [← hc] at d2
  have hd : deriv (fun x => psi μ 2 (exp x)) = g := funext fun x => (d1 x).deriv
  constructor
  · intro hcv
    by_contra hα
    have c1 : 1 < c := by rw [hc, lt_div_iff₀ h1']; linarith
    -- far to the left the second derivative is above 0
    have anti : AntitoneOn g univ := by
      rw [← hd]; exact hcv.antitoneOn_deriv (fun x _ => (d1 x).differentiableAt)
    have lim : Tendsto (fun x : ℝ => c / (1 + c * exp (α * x)) ^ 2) atBot (𝓝 c) := by
      have t : Tendsto (fun x : ℝ => exp (α * x)) atBot (𝓝 0) :=
        tendsto_exp_atBot.comp ((tendsto_const_mul_atBot_of_pos h0).mpr tendsto_id)
      have := ((t.const_mul c).const_add 1).pow 2
      have k := (tendsto_const_nhds (x := c)).div this (by norm_num)
      simp only [mul_zero, add_zero, one_pow, div_one] at k
      exact k
    obtain ⟨x, hx⟩ := (lim.eventually (lt_mem_nhds c1)).exists
    have pos : 0 < α ^ 2 * exp (α * x) * (c / (1 + c * exp (α * x)) ^ 2 - 1) := by
      have : 0 < c / (1 + c * exp (α * x)) ^ 2 - 1 := by linarith
      positivity
    have neg : α ^ 2 * exp (α * x) * (c / (1 + c * exp (α * x)) ^ 2 - 1) ≤ 0 := by
      have a : Antitone g := fun x y h => anti (mem_univ x) (mem_univ y) h
      rw [← (d2 x).deriv]; exact a.deriv_nonpos
    linarith
  · intro hα
    have c1 : c ≤ 1 := by rw [hc, div_le_one h1']; linarith
    have a : Antitone g := by
      refine antitone_of_deriv_nonpos (fun x => (d2 x).differentiableAt) fun x => ?_
      rw [(d2 x).deriv]
      refine mul_nonpos_of_nonneg_of_nonpos (by positivity) ?_
      have e0 : 0 < c * exp (α * x) := by positivity
      have : c / (1 + c * exp (α * x)) ^ 2 ≤ 1 := by
        rw [div_le_one (by positivity)]; nlinarith
      linarith
    refine AntitoneOn.concaveOn_of_deriv convex_univ (fun x _ => (d1 x).continuousAt.continuousWithinAt)
      (fun x _ => (d1 x).differentiableAt.differentiableWithinAt) ?_
    rw [hd]; exact fun x _ y _ h => a h

#print axioms stable_one_concave
#print axioms stable_two_bend
#print axioms stable_two_concave_iff

end Surpyval.FrailtyStableBend
