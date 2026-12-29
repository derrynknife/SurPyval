import SurpyvalProofs.FrailtyDefinitions

/-!
# Shared frailty: the slope of what a group adds

For every law of the frailty: the slope of `mass μ D H` in `H` is `-mass μ (D + 1) H`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions

namespace Surpyval.FrailtyDerivative

lemma mass_hasDerivAt {μ : Measure ℝ} (hμ : IsFrailty μ) (D : ℕ) {H : ℝ} (hH : 0 < H) :
    HasDerivAt (mass μ D) (-mass μ (D + 1) H) H := by
  have hprob := hμ.prob
  have h := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := μ) (x₀ := H)
    (F := fun x u => u ^ D * exp (-(u * x))) (F' := fun x u => -(u ^ (D + 1) * exp (-(u * x))))
    (s := Ioi (H / 2)) (bound := fun _ => ((D + 1).factorial : ℝ) / (H / 2) ^ (D + 1))
    (Ioi_mem_nhds (by linarith)) (Eventually.of_forall fun x => by fun_prop) (hμ.integrable D hH)
    (by fun_prop) ?_ (integrable_const _) (ae_of_all _ fun u x _ => ?_)
  · have := h.2
    rwa [integral_neg] at this
  · filter_upwards [hμ.pos] with u hu x hx
    have hx : H / 2 < x := hx
    rw [norm_neg, Real.norm_of_nonneg (by positivity)]
    refine le_trans ?_ (pow_mul_exp_le (D + 1) hu.le (half_pos hH))
    gcongr
  · have := ((hasDerivAt_id' x).const_mul (-u)).exp.const_mul (u ^ D)
    convert this using 1
    · ext y; ring_nf
    · ring_nf

lemma mass_one_at_zero {μ : Measure ℝ} (hμ : IsFrailty μ) : mass μ 0 0 = 1 := by
  have := hμ.prob
  simp [mass]

end Surpyval.FrailtyDerivative
