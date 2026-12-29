import SurpyvalProofs.FrailtyLevels
import SurpyvalProofs.FrailtyCox

/-!
# Shared frailty: the gamma with any baseline, and the Cox fit with any random effects

Theorem 9a of `docs/proofs/frailty.rst` for a gamma frailty without units inspected and any cumulative hazards,
and Theorem 13a with random effects of any kind.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyGamma Surpyval.FrailtyCeiling Surpyval.FrailtyLevels
  Surpyval.FrailtyCox

namespace Surpyval.FrailtyAnyBaseline

variable {Φ γ : Type*} [Fintype γ]

/-- `C(ν) = ∑ log (Γ(D + ν) / Γ(ν))`, `D g` the failures of the group `g`. -/
noncomputable def concavePart (D : γ → ℕ) (ν : ℝ) : ℝ := ∑ g, log (Gamma (D g + ν) / Gamma ν)

/-- The braces of `P(ν)`: `fail` is the sum of the failures' `log h`, and `H g` the cumulative hazard of the group. -/
noncomputable def convexPart (fail : Φ → ℝ) (D : γ → ℕ) (H : Φ → γ → ℝ) (φ : Φ) (ν : ℝ) : ℝ :=
  fail φ + ∑ g, (ν * log ν - (D g + ν) * log (ν + H φ g))

/-- **Theorem 9a** of `frailty.rst`, the gamma, *for any baseline*: the parameters `φ` are of any kind, and the failures'
hazards and the groups' cumulative hazards any functions of them, the second not below 0. The log-likelihood at the
variance `1 / ν` is the concave `C(ν)` plus the braces, which are convex in `ν` at each `φ`. -/
theorem gamma_any_baseline (fail : Φ → ℝ) (D : γ → ℕ) {H : Φ → γ → ℝ} (hH : ∀ φ g, 0 ≤ H φ g) :
    (∀ φ, ∀ ν, 0 < ν → fail φ + ∑ g, psi (gammaLaw (1 / ν)) (D g) (H φ g) = concavePart D ν + convexPart fail D H φ ν) ∧
      ConcaveOn ℝ (Ioi 0) (concavePart D) ∧ ∀ φ, ConvexOn ℝ (Ioi 0) (convexPart fail D H φ) := by
  refine ⟨fun φ ν hν => ?_, ?_, fun φ => ?_⟩
  · unfold concavePart convexPart
    have h (g) : psi (gammaLaw (1 / ν)) (D g) (H φ g) = log (Gamma (D g + ν) / Gamma ν) +
        (ν * log ν - (D g + ν) * log (ν + H φ g)) := by
      have h0 := hH φ g
      have g1 := Gamma_pos_of_pos hν
      have g2 : 0 < Gamma (D g + ν) := Gamma_pos_of_pos (by positivity)
      rw [psi, mass_gamma (by positivity) _ h0, one_div_one_div, mul_assoc, log_mul (by positivity) (by positivity),
        log_mul (by positivity) (by positivity), log_rpow hν, log_rpow (by positivity)]
      ring
    simp only [h, Finset.sum_add_distrib]; ring
  · have h (k : ℕ) : ConvexOn ℝ (Ioi 0) fun ν : ℝ => -log (ν + k) := by
      refine ⟨convex_Ioi 0, fun x hx y hy a b ha hb hab => ?_⟩
      have hx : 0 < x := hx
      have hy : 0 < y := hy
      have := strictConcaveOn_log_Ioi.concaveOn.2 (show x + k ∈ Ioi (0 : ℝ) from by simp; positivity)
        (show y + k ∈ Ioi (0 : ℝ) from by simp; positivity) ha hb hab
      simp only [smul_eq_mul] at this ⊢
      rw [show a * (x + k) + b * (y + k) = a * x + b * y + k by linear_combination (k : ℝ) * hab] at this
      linarith
    have h2 : ConvexOn ℝ (Ioi 0) fun ν : ℝ => 0 + ∑ g, (0 + ∑ k ∈ Finset.range (D g), -log (ν + k)) :=
      convexOn_sum_add _ (convex_Ioi 0) 0 fun g _ => convexOn_sum_add _ (convex_Ioi 0) 0 fun k _ => h k
    refine h2.neg.congr fun ν hν => ?_
    have hν : 0 < ν := hν
    unfold concavePart
    simp only [Pi.neg_apply, zero_add, Finset.sum_neg_distrib, neg_neg]
    refine Finset.sum_congr rfl fun g _ => ?_
    rw [gamma_ratio hν, log_prod]
    intro k _; positivity
  · exact convexOn_sum_add _ (convex_Ioi 0) _ fun g _ => gamma_brace_convex (Nat.cast_nonneg _) (hH φ g)

/-! ## Theorem 13a with random effects of any kind -/

variable {υ τ χ : Type*} [Fintype υ] [DecidableEq υ] [Fintype τ] [Fintype χ]

/-- **Theorem 13a** of `frailty.rst`, whole. Where a combination of the covariates separates, there is no best `(β, b)`:
with one random effect or several, of any covariance. `effect b i` is what the random effects `b` add to the
predictor of the unit `i`, and `pen b` the penalty on them, both any functions. Strata and late entry are in the
risk sets, and the ties are Breslow's or Efron's. -/
theorem cox_none_any_effects {γ : Type*} (d : Cox υ τ γ χ) {v : χ → ℝ} (hv : d.Separates v) {B : Type*}
    (effect : B → υ → ℝ) (pen : B → ℝ) :
    ¬ ∃ β b, ∀ β' b', d.partialLik (fun i => d.z i ⬝ᵥ β' + effect b' i) - pen b' ≤
      d.partialLik (fun i => d.z i ⬝ᵥ β + effect b i) - pen b := by
  -- the same data with an effect for each unit
  let d' : Cox υ τ υ χ := ⟨d.risk, d.failed, d.sub, d.some_failed, d.z, id, d.ties⟩
  have hv' : d'.Separates v := hv
  have e (β : χ → ℝ) (ω : υ → ℝ) : d'.PL β ω = d.partialLik fun i => d.z i ⬝ᵥ β + ω i := rfl
  rintro ⟨β, b, h⟩
  have h1 := h (β + v) b
  have h2 := cox_none_if_separated d' hv' β (effect b)
  rw [e, e] at h2
  linarith

#print axioms gamma_any_baseline
#print axioms cox_none_any_effects

end Surpyval.FrailtyAnyBaseline
