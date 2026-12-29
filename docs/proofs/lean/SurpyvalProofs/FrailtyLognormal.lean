import SurpyvalProofs.FrailtyExists

/-!
# Shared frailty: the lognormal

Lemma 1 and Theorem 2 of `docs/proofs/frailty.rst` for the lognormal frailty.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails Surpyval.FrailtyExists

namespace Surpyval.FrailtyLognormal

lemma integrable_exp_gauss (θ : ℝ) (s : ℝ) :
    Integrable (fun u => u ^ s) (lognormalLaw θ) := by
  rw [lognormalLaw, integrable_map_measure (Measurable.aestronglyMeasurable (by fun_prop)) (by fun_prop)]
  refine (integrable_exp_mul_gaussianReal s).congr (ae_of_all _ fun w => ?_)
  simp only [Function.comp]
  rw [← exp_mul]; ring_nf

lemma moment_lognormal {θ : ℝ} (hθ : 0 ≤ θ) (s : ℝ) :
    ∫ u, u ^ s ∂(lognormalLaw θ) = exp (θ * s ^ 2 / 2) := by
  rw [lognormalLaw, integral_map (by fun_prop) (Measurable.aestronglyMeasurable (by fun_prop))]
  have h : mgf id (gaussianReal 0 θ.toNNReal) s = exp (0 * s + θ.toNNReal * s ^ 2 / 2) := by
    rw [mgf_id_gaussianReal]
  rw [mgf, Real.coe_toNNReal _ hθ, zero_mul, zero_add] at h
  rw [← h]
  congr 1; ext w; rw [← exp_mul]; simp only [id]; ring_nf

/-- A lognormal frailty and its inverse have a bounded mean over the variances up to `Θ`. -/
lemma lognormal_moments (Θ : ℝ) :
    1 ≤ exp (|Θ| / 2) ∧ ∀ θ ∈ Icc 0 Θ, Moments (lognormalLaw θ) 1 (exp (|Θ| / 2)) := by
  refine ⟨one_le_exp (by positivity), fun θ hθ => ?_⟩
  have h : exp (θ * 1 ^ 2 / 2) ≤ exp (|Θ| / 2) := exp_le_exp.mpr (by linarith [hθ.2, le_abs_self Θ])
  refine ⟨integrable_exp_gauss _ _, ?_, integrable_exp_gauss _ _, ?_⟩
  · rw [moment_lognormal hθ.1]; exact h
  · rw [moment_lognormal hθ.1, neg_sq]; exact h

/-- **Lemma 1** of `frailty.rst` for the lognormal, over the variances up to `Θ`. -/
theorem lognormal_tails (Θ : ℝ) (N : ℕ) :
    ∃ C c, 0 < c ∧ ∀ θ ∈ Icc 0 Θ, Tails (lognormalLaw θ) N C c :=
  ⟨_, 1, one_pos, fun θ hθ => tails_of_moments (lognormalLaw_isFrailty θ) one_pos le_rfl
    (lognormal_moments Θ).1 ((lognormal_moments Θ).2 θ hθ) N⟩

/-- What a group adds with a lognormal frailty, over a normal variable of variance 1. -/
lemma mass_lognormal_std {θ : ℝ} (hθ : 0 ≤ θ) (D : ℕ) (H : ℝ) :
    mass (lognormalLaw θ) D H =
      ∫ x, exp (√θ * x) ^ D * exp (-(exp (√θ * x) * H)) ∂(gaussianReal 0 1) := by
  have h : gaussianReal 0 θ.toNNReal = (gaussianReal 0 1).map (√θ * ·) := by
    rw [gaussianReal_map_const_mul]
    congr 1
    · simp
    · ext; simp [sq_sqrt hθ, Real.coe_toNNReal _ hθ]
  rw [mass, lognormalLaw, h, Measure.map_map (by fun_prop) (by fun_prop),
    integral_map (by fun_prop) (by fun_prop)]
  rfl

lemma lognormal_continuousOn (D : ℕ) {H : ℝ} (hH : 0 < H) :
    ContinuousOn (fun θ => mass (lognormalLaw θ) D H) (Ici 0) := by
  have : Continuous fun θ : ℝ =>
      ∫ x, exp (√θ * x) ^ D * exp (-(exp (√θ * x) * H)) ∂(gaussianReal 0 1) := by
    refine continuous_of_dominated (bound := fun _ => (D.factorial : ℝ) / H ^ D) (fun θ => ?_)
      (fun θ => ae_of_all _ fun x => ?_) (integrable_const _) (ae_of_all _ fun x => ?_)
    · exact Continuous.aestronglyMeasurable (by fun_prop)
    · rw [Real.norm_of_nonneg (by positivity)]
      exact pow_mul_exp_le D (exp_pos _).le hH
    · fun_prop
  exact this.continuousOn.congr fun θ hθ => mass_lognormal_std hθ D H

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Data κ ι γ F)

/-- **Theorem 2** of `frailty.rst` for the lognormal: if no direction separates, there is a best
answer over all parameters and each compact set of variances: each range `[0, Θ]`, and each one
variance. -/
theorem lognormal_best_bounded (hs : d.Spans) (hn : ∀ v, ¬ d.Separates v) {K : Set ℝ}
    (hK : IsCompact K) (hK0 : K.Nonempty) (hKp : ∀ θ ∈ K, 0 ≤ θ) :
    ∃ φ ∈ d.range, ∃ θ ∈ K, ∀ φ' ∈ d.range, ∀ θ' ∈ K,
      d.logLik φ' (lognormalLaw θ') ≤ d.logLik φ (lognormalLaw θ) := by
  obtain ⟨Θ, hΘ⟩ := hK.bddAbove
  obtain ⟨C, c, hc, h⟩ := lognormal_tails Θ (Fintype.card F)
  exact frailty_exists_best d hs hn hK hK0 (fun θ _ => lognormalLaw_isFrailty θ) hc
    (fun θ hθ => h θ ⟨hKp θ hθ, hΘ hθ⟩) fun D H hH => (lognormal_continuousOn D hH).mono hKp

#print axioms lognormal_tails
#print axioms lognormal_best_bounded

end Surpyval.FrailtyLognormal
