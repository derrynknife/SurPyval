import SurpyvalProofs.FrailtyInvGauss

/-!
# Shared frailty: the inverse Gaussian, over a bounded range of the variance

Lemma 1 and Theorem 2 of `docs/proofs/frailty.rst` for the inverse Gaussian frailty.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails Surpyval.FrailtyExists
  Surpyval.FrailtyInvGauss

namespace Surpyval.FrailtyInvGaussBest

/-- The frailty and its inverse together have a mean of at most `2 + 8 θ`. -/
lemma sum_moment {θ : ℝ} (hθ : 0 < θ) :
    Integrable (fun u => u + u⁻¹) (invGaussLaw θ) ∧ ∫ u, (u + u⁻¹) ∂(invGaussLaw θ) ≤ 2 + 8 * θ := by
  have hν : 0 < 1 / θ := by positivity
  have h1 := (laplace_aux hθ le_rfl)
  have h2 := (laplace_aux (θ := 2 * θ) (by positivity) le_rfl)
  simp only [mul_zero, neg_zero, exp_zero, mul_one, zero_div] at h1 h2
  have b : ∀ u ∈ Ioi (0 : ℝ), invGaussDensity (1 / θ) u * (u + u⁻¹) ≤
      2 * invGaussDensity (1 / θ) u + 8 * θ * invGaussDensity (1 / (2 * θ)) u := by
    intro u hu
    have hu : 0 < u := hu
    have hr := rpow_pos_of_pos hu (-(3 / 2) : ℝ)
    set x := (u - 1) ^ 2 / u
    have hx : 0 ≤ x := by positivity
    have e : u + u⁻¹ = 2 + x := by simp only [x]; field_simp; ring
    rw [e, mul_add, mul_comm _ (2 : ℝ)]
    refine add_le_add le_rfl ?_
    rw [invGaussDensity, invGaussDensity, ite_eq_left hu, ite_eq_left hu]
    have e1 : 1 / θ * (u - 1) ^ 2 / (2 * u) = x / (4 * θ) + x / (4 * θ) := by
      simp only [x]; field_simp; ring
    have e2 : 1 / (2 * θ) * (u - 1) ^ 2 / (2 * u) = x / (4 * θ) := by
      simp only [x]; field_simp; ring
    have e3 : √(1 / θ / (2 * π)) ≤ 2 * √(1 / (2 * θ) / (2 * π)) := by
      rw [show (2 : ℝ) = √(2 ^ 2) by simp, ← sqrt_mul (by positivity)]
      refine sqrt_le_sqrt ?_
      rw [show √(2 ^ 2 : ℝ) = 2 by simp]
      have : 0 < 1 / θ / (2 * π) := by positivity
      rw [show (2 : ℝ) ^ 2 * (1 / (2 * θ) / (2 * π)) = 2 * (1 / θ / (2 * π)) by field_simp]
      linarith
    have e4 : x * exp (-(x / (4 * θ))) ≤ 4 * θ := by
      have h := add_one_le_exp (x / (4 * θ))
      rw [exp_neg, ← div_eq_mul_inv, div_le_iff₀ (exp_pos _)]
      have h4 : 0 < 4 * θ := by positivity
      have : 4 * θ * (x / (4 * θ)) = x := by field_simp
      nlinarith
    rw [e1, e2, neg_add, exp_add]
    calc _ = √(1 / θ / (2 * π)) * u ^ (-(3 / 2) : ℝ) * exp (-(x / (4 * θ))) * (x * exp (-(x / (4 * θ)))) := by ring
      _ ≤ 2 * √(1 / (2 * θ) / (2 * π)) * u ^ (-(3 / 2) : ℝ) * exp (-(x / (4 * θ))) * (4 * θ) := by gcongr
      _ = _ := by ring
  have hi : IntegrableOn (fun u => 2 * invGaussDensity (1 / θ) u +
      8 * θ * invGaussDensity (1 / (2 * θ)) u) (Ioi 0) := (h1.1.const_mul 2).add (h2.1.const_mul _)
  have hj : IntegrableOn (fun u => invGaussDensity (1 / θ) u * (u + u⁻¹)) (Ioi 0) := by
    refine Integrable.mono' hi ?_ ?_
    · exact ((measurable_density _).mul (by fun_prop)).aestronglyMeasurable
    · filter_upwards [ae_restrict_mem measurableSet_Ioi] with u hu
      have hu' : 0 < u := hu
      rw [Real.norm_of_nonneg (mul_nonneg (density_nonneg hν u) (by positivity))]
      exact b u hu
  refine ⟨(integrable_invGauss hθ _).mpr hj, ?_⟩
  rw [integral_invGauss hθ]
  refine (setIntegral_mono_on hj hi measurableSet_Ioi b).trans ?_
  rw [integral_add (h1.1.const_mul 2) (h2.1.const_mul _), integral_const_mul, integral_const_mul, h1.2, h2.2]
  linarith

/-- An inverse Gaussian frailty and its inverse have a bounded mean over the variances up to `Θ`. -/
lemma invGauss_moments (Θ : ℝ) :
    1 ≤ 2 + 8 * |Θ| ∧ ∀ θ ∈ Icc 0 Θ, Moments (invGaussLaw θ) 1 (2 + 8 * |Θ|) := by
  refine ⟨by linarith [abs_nonneg Θ], fun θ hθ => ?_⟩
  rcases hθ.1.eq_or_lt with rfl | h
  · rw [invGaussLaw_zero]
    have : (1 : ℝ) ≤ 2 + 8 * |Θ| := by linarith [abs_nonneg Θ]
    exact ⟨integrable_dirac (by simp), by simpa, integrable_dirac (by simp), by simpa⟩
  · obtain ⟨h1, h2⟩ := sum_moment h
    have hp := invGaussLaw_isFrailty h.le
    have hB : 2 + 8 * θ ≤ 2 + 8 * |Θ| := by linarith [hθ.2, le_abs_self Θ]
    have i1 : Integrable (fun u => u ^ (1 : ℝ)) (invGaussLaw θ) := by
      refine h1.mono' (by fun_prop) ?_
      filter_upwards [hp.pos] with u hu
      have := inv_pos.mpr hu
      rw [rpow_one, Real.norm_of_nonneg hu.le]; linarith
    have i2 : Integrable (fun u => u ^ (-1 : ℝ)) (invGaussLaw θ) := by
      refine h1.mono' (by fun_prop) ?_
      filter_upwards [hp.pos] with u hu
      have := inv_pos.mpr hu
      rw [rpow_neg_one, Real.norm_of_nonneg this.le]; linarith
    refine ⟨i1, (integral_mono_ae i1 h1 ?_).trans (h2.trans hB), i2,
      (integral_mono_ae i2 h1 ?_).trans (h2.trans hB)⟩
    · filter_upwards [hp.pos] with u hu
      have := inv_pos.mpr hu
      show u ^ (1 : ℝ) ≤ u + u⁻¹
      rw [rpow_one]; linarith
    · filter_upwards [hp.pos] with u hu
      show u ^ (-1 : ℝ) ≤ u + u⁻¹
      rw [rpow_neg_one]; linarith

/-- **Lemma 1** of `frailty.rst` for the inverse Gaussian, over the variances up to `Θ`. -/
theorem invGauss_tails (Θ : ℝ) (N : ℕ) :
    ∃ C c, 0 < c ∧ ∀ θ ∈ Icc 0 Θ, Tails (invGaussLaw θ) N C c :=
  ⟨_, 1, one_pos, fun θ hθ => tails_of_moments (invGaussLaw_isFrailty hθ.1) one_pos le_rfl
    (invGauss_moments Θ).1 ((invGauss_moments Θ).2 θ hθ) N⟩

lemma invGauss_continuousOn (D : ℕ) {H : ℝ} (hH : 0 < H) :
    ContinuousOn (fun θ => mass (invGaussLaw θ) D H) (Ici 0) := by
  have hr : Continuous fun θ : ℝ => √(1 + 2 * θ * H) := by fun_prop
  have hr0 : ∀ θ ∈ Ici (0 : ℝ), 0 < √(1 + 2 * θ * H) := fun θ hθ => by
    have : (0 : ℝ) ≤ θ := hθ
    exact sqrt_pos.mpr (by positivity)
  have c1 : ContinuousOn (fun θ : ℝ => exp (-(2 * H / (1 + √(1 + 2 * θ * H))))) (Ici 0) :=
    (ContinuousOn.div continuousOn_const (continuous_const.add hr).continuousOn fun θ hθ =>
      (add_pos one_pos (hr0 θ hθ)).ne').neg.rexp
  have c2 : ContinuousOn (fun θ : ℝ => (√(1 + 2 * θ * H) ^ D)⁻¹) (Ici 0) :=
    (hr.pow D).continuousOn.inv₀ fun θ hθ => (pow_pos (hr0 θ hθ) D).ne'
  have c3 : ContinuousOn (fun θ : ℝ => (Q D).eval (θ / (2 * √(1 + 2 * θ * H)))) (Ici 0) :=
    (Q D).continuous.comp_continuousOn (continuousOn_id.div (continuous_const.mul hr).continuousOn
      fun θ hθ => (mul_pos two_pos (hr0 θ hθ)).ne')
  exact ((c1.mul c2).mul c3).congr fun θ hθ => mass_invGauss hθ D hH

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Data κ ι γ F)

/-- **Theorem 2** of `frailty.rst` for the inverse Gaussian: if no direction separates, there is a
best answer over all parameters and each compact set of variances: each range `[0, Θ]`, and each one
variance. -/
theorem invGauss_best_bounded (hs : d.Spans) (hn : ∀ v, ¬ d.Separates v) {K : Set ℝ}
    (hK : IsCompact K) (hK0 : K.Nonempty) (hKp : ∀ θ ∈ K, 0 ≤ θ) :
    ∃ φ ∈ d.range, ∃ θ ∈ K, ∀ φ' ∈ d.range, ∀ θ' ∈ K,
      d.logLik φ' (invGaussLaw θ') ≤ d.logLik φ (invGaussLaw θ) := by
  obtain ⟨Θ, hΘ⟩ := hK.bddAbove
  obtain ⟨C, c, hc, h⟩ := invGauss_tails Θ (Fintype.card F)
  exact frailty_exists_best d hs hn hK hK0 (fun θ hθ => invGaussLaw_isFrailty (hKp θ hθ)) hc
    (fun θ hθ => h θ ⟨hKp θ hθ, hΘ hθ⟩) fun D H hH => (invGauss_continuousOn D hH).mono hKp

#print axioms invGauss_tails
#print axioms invGauss_best_bounded

end Surpyval.FrailtyInvGaussBest
