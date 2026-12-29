import SurpyvalProofs.FrailtyExists
import SurpyvalProofs.FrailtyDerivative

/-!
# Shared frailty: the inverse Gaussian law

The integrals of `docs/proofs/frailty.rst` for the inverse Gaussian: that its density has the integral
1, and what a group adds, in the closed form of the proof of Theorem 10:
`exp (-2 H / (1 + ρ)) ρ ^ (-D) Q_D (θ / (2 ρ))`, `ρ = √(1 + 2 θ H)`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails Surpyval.FrailtyExists
  Surpyval.FrailtyDerivative

namespace Surpyval.FrailtyInvGauss

/-- The integral of `exp (-t ^ 2)` from 0. -/
noncomputable def Err (x : ℝ) : ℝ := ∫ t in (0 : ℝ)..x, exp (-1 * t ^ 2)

lemma err_deriv (x : ℝ) : HasDerivAt Err (exp (-1 * x ^ 2)) x :=
  intervalIntegral.integral_hasDerivAt_right (Continuous.intervalIntegrable (by fun_prop) _ _)
    (Continuous.stronglyMeasurableAtFilter (by fun_prop) _ _) (by fun_prop)

lemma err_top : Tendsto Err atTop (𝓝 (√π / 2)) := by
  have h := intervalIntegral_tendsto_integral_Ioi (μ := volume) (f := fun t : ℝ => exp (-1 * t ^ 2)) 0
    (integrable_exp_neg_mul_sq one_pos).integrableOn tendsto_id
  rwa [integral_gaussian_Ioi, div_one] at h

lemma err_neg (x : ℝ) : Err (-x) = -Err x := by
  have := intervalIntegral.integral_comp_neg (a := 0) (b := x) (fun t : ℝ => exp (-1 * t ^ 2))
  simp only [neg_sq, neg_zero] at this
  rw [Err, Err, this, intervalIntegral.integral_symm]

lemma err_bot : Tendsto Err atBot (𝓝 (-(√π / 2))) := by
  have := (err_top.comp tendsto_neg_atBot_atTop).neg
  refine this.congr fun x => ?_
  simp [err_neg]

variable {p q : ℝ}

lemma args_deriv (p q : ℝ) {u : ℝ} (hu : 0 < u) :
    HasDerivAt (fun u => p * √u - q / √u) (p / (2 * √u) + q / (2 * (u * √u))) u ∧
    HasDerivAt (fun u => p * √u + q / √u) (p / (2 * √u) - q / (2 * (u * √u))) u := by
  have h := hasDerivAt_sqrt hu.ne'
  have hs : √u ≠ 0 := (sqrt_pos.mpr hu).ne'
  have h2 : √u ^ 2 = u := sq_sqrt hu.le
  have i := (h.inv hs).const_mul q
  constructor
  · refine ((h.const_mul p).sub i).congr_deriv ?_
    rw [h2]; field_simp; ring
  · refine ((h.const_mul p).add i).congr_deriv ?_
    rw [h2]; field_simp; ring

lemma args_top (hp : 0 < p) (q : ℝ) :
    Tendsto (fun u => p * √u - q / √u) atTop atTop ∧ Tendsto (fun u => p * √u + q / √u) atTop atTop := by
  have h1 : Tendsto (fun u => p * √u) atTop atTop := tendsto_sqrt_atTop.const_mul_atTop hp
  have h2 : Tendsto (fun u => q / √u) atTop (𝓝 0) := tendsto_sqrt_atTop.const_div_atTop q
  exact ⟨by simpa [sub_eq_add_neg] using h1.atTop_add h2.neg, h1.atTop_add h2⟩

lemma args_zero (p : ℝ) (hq : 0 < q) :
    Tendsto (fun u => p * √u - q / √u) (𝓝[>] 0) atBot ∧
      Tendsto (fun u => p * √u + q / √u) (𝓝[>] 0) atTop := by
  have h0 : Tendsto (fun u => √u) (𝓝[>] 0) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · simpa using (continuous_sqrt.tendsto 0).mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with u hu using sqrt_pos.mpr hu
  have h1 : Tendsto (fun u => p * √u) (𝓝[>] 0) (𝓝 0) := by
    simpa using (h0.mono_right nhdsWithin_le_nhds).const_mul p
  have h2 : Tendsto (fun u => q / √u) (𝓝[>] 0) atTop :=
    (tendsto_inv_nhdsGT_zero.comp h0).const_mul_atTop hq
  exact ⟨by simpa [sub_eq_add_neg] using h1.add_atBot (tendsto_neg_atTop_atBot.comp h2),
    h1.add_atTop h2⟩

/-- `exp (-(p² u + q² / u))` by the two arguments. -/
lemma exp_args (p q : ℝ) {u : ℝ} (hu : 0 < u) :
    exp (-(2 * p * q)) * exp (-1 * (p * √u - q / √u) ^ 2) = exp (-(p ^ 2 * u + q ^ 2 / u)) ∧
    exp (2 * p * q) * exp (-1 * (p * √u + q / √u) ^ 2) = exp (-(p ^ 2 * u + q ^ 2 / u)) := by
  have hs : √u ≠ 0 := (sqrt_pos.mpr hu).ne'
  have h2 : √u ^ 2 = u := sq_sqrt hu.le
  constructor <;> rw [← exp_add] <;> congr 1
  · have : (p * √u - q / √u) ^ 2 = p ^ 2 * √u ^ 2 + q ^ 2 / √u ^ 2 - 2 * p * q := by field_simp; ring
    rw [this, h2]; ring
  · have : (p * √u + q / √u) ^ 2 = p ^ 2 * √u ^ 2 + q ^ 2 / √u ^ 2 + 2 * p * q := by field_simp; ring
    rw [this, h2]; ring

/-- An integral over the half line by the limits of a primitive at both ends. -/
lemma integral_by_limits {f f' : ℝ → ℝ} {l m : ℝ} (hd : ∀ u, 0 < u → HasDerivAt f (f' u) u)
    (hp : ∀ u, 0 < u → 0 ≤ f' u) (h0 : Tendsto f (𝓝[>] 0) (𝓝 l)) (h1 : Tendsto f atTop (𝓝 m)) :
    IntegrableOn f' (Ioi 0) ∧ ∫ u in Ioi 0, f' u = m - l := by
  classical
  set g := Function.update f 0 l
  have hg : ∀ u, 0 < u → HasDerivAt g (f' u) u := fun u hu =>
    (hd u hu).congr_of_eventuallyEq (by
      filter_upwards [Ioi_mem_nhds hu] with x hx
      exact Function.update_of_ne (ne_of_gt hx) _ _)
  have hc : ContinuousWithinAt g (Ici 0) 0 := by
    rw [← continuousWithinAt_sdiff_self, show Ici (0 : ℝ) \ {0} = Ioi 0 by ext; simp [lt_iff_le_and_ne, eq_comm]]
    refine Tendsto.congr' ?_ (by simpa [g] using h0)
    filter_upwards [self_mem_nhdsWithin] with x hx
    exact (Function.update_of_ne (ne_of_gt hx) _ _).symm
  have ht : Tendsto g atTop (𝓝 m) := h1.congr' (by
    filter_upwards [eventually_gt_atTop 0] with x hx
    exact (Function.update_of_ne (ne_of_gt hx) _ _).symm)
  refine ⟨integrableOn_Ioi_deriv_of_nonneg hc (fun u hu => hg u hu) (fun u hu => hp u hu) ht, ?_⟩
  rw [integral_Ioi_of_hasDerivAt_of_nonneg hc (fun u hu => hg u hu) (fun u hu => hp u hu) ht]
  simp [g]

/-- The integral behind the inverse Gaussian law. -/
lemma integral_ig (hp : 0 < p) (hq : 0 < q) :
    IntegrableOn (fun u => q / (u * √u) * exp (-(p ^ 2 * u + q ^ 2 / u))) (Ioi 0) ∧
    ∫ u in Ioi 0, q / (u * √u) * exp (-(p ^ 2 * u + q ^ 2 / u)) = √π * exp (-(2 * p * q)) := by
  have h := integral_by_limits
    (f := fun u => exp (-(2 * p * q)) * Err (p * √u - q / √u) - exp (2 * p * q) * Err (p * √u + q / √u))
    (f' := fun u => q / (u * √u) * exp (-(p ^ 2 * u + q ^ 2 / u)))
    (l := exp (-(2 * p * q)) * -(√π / 2) - exp (2 * p * q) * (√π / 2))
    (m := exp (-(2 * p * q)) * (√π / 2) - exp (2 * p * q) * (√π / 2)) ?_ ?_ ?_ ?_
  · refine ⟨h.1, h.2.trans (by ring)⟩
  · intro u hu
    obtain ⟨d1, d2⟩ := args_deriv p q hu
    obtain ⟨e1, e2⟩ := exp_args p q hu
    have a1 := ((err_deriv _).comp u d1).const_mul (exp (-(2 * p * q)))
    have a2 := ((err_deriv _).comp u d2).const_mul (exp (2 * p * q))
    refine (a1.sub a2).congr_deriv ?_
    rw [show ∀ a b c a' b' c' : ℝ, a * (b * c) - a' * (b' * c') = a * b * c - a' * b' * c' by
      intros; ring, e1, e2]
    have hs : √u ≠ 0 := (sqrt_pos.mpr hu).ne'
    field_simp; ring
  · intro u hu; positivity
  · exact ((err_bot.comp (args_zero p hq).1).const_mul _).sub ((err_top.comp (args_zero p hq).2).const_mul _)
  · exact ((err_top.comp (args_top hp q).1).const_mul _).sub ((err_top.comp (args_top hp q).2).const_mul _)

lemma density_eq {ν u : ℝ} (hν : 0 < ν) (hu : 0 < u) :
    invGaussDensity ν u = exp ν / √π *
      (√(ν / 2) / (u * √u) * exp (-(√(ν / 2) ^ 2 * u + √(ν / 2) ^ 2 / u))) := by
  rw [invGaussDensity, ite_eq_left hu, sq_sqrt (by positivity),
    show ν / (2 * π) = ν / 2 / π by ring, sqrt_div (by positivity),
    show (-(3 / 2) : ℝ) = -(1 + 1 / 2) by norm_num, rpow_neg hu.le, rpow_add hu, rpow_one,
    ← sqrt_eq_rpow,
    show -(ν * (u - 1) ^ 2 / (2 * u)) = ν + -(ν / 2 * u + ν / 2 / u) by field_simp; ring, exp_add]
  have := sqrt_pos.mpr pi_pos
  field_simp

lemma density_nonneg {ν : ℝ} (hν : 0 < ν) (u : ℝ) : 0 ≤ invGaussDensity ν u := by
  unfold invGaussDensity; split_ifs with h
  · have := rpow_pos_of_pos h (-(3 / 2) : ℝ); positivity
  · exact le_rfl

lemma measurable_density (ν : ℝ) : Measurable (invGaussDensity ν) := by
  unfold invGaussDensity
  exact Measurable.ite measurableSet_Ioi (by fun_prop) measurable_const

/-- Integrals under the inverse Gaussian law. -/
lemma integral_invGauss {θ : ℝ} (hθ : 0 < θ) (f : ℝ → ℝ) :
    ∫ u, f u ∂(invGaussLaw θ) = ∫ u in Ioi 0, invGaussDensity (1 / θ) u * f u := by
  have hν : 0 < 1 / θ := by positivity
  rw [invGaussLaw, ite_eq_right hθ.ne',
    integral_withDensity_eq_integral_toReal_smul ((measurable_density _).ennreal_ofReal) (by simp),
    ← setIntegral_eq_integral_of_forall_compl_eq_zero (s := Ioi (0 : ℝ))]
  · refine setIntegral_congr_fun measurableSet_Ioi fun u _ => ?_
    simp only [smul_eq_mul]; rw [ENNReal.toReal_ofReal (density_nonneg hν u)]
  · intro u hu
    have : ¬ 0 < u := hu
    simp [invGaussDensity, this]

lemma integrable_invGauss {θ : ℝ} (hθ : 0 < θ) (f : ℝ → ℝ) :
    Integrable f (invGaussLaw θ) ↔ IntegrableOn (fun u => invGaussDensity (1 / θ) u * f u) (Ioi 0) := by
  have hν : 0 < 1 / θ := by positivity
  rw [invGaussLaw, ite_eq_right hθ.ne',
    integrable_withDensity_iff_integrable_smul' ((measurable_density _).ennreal_ofReal) (by simp),
    ← integrableOn_iff_integrable_of_support_subset (s := Ioi (0 : ℝ))]
  · refine integrableOn_congr_fun (fun u _ => ?_) measurableSet_Ioi
    simp only [smul_eq_mul]; rw [ENNReal.toReal_ofReal (density_nonneg hν u)]
  · intro u hu
    by_contra h
    have : ¬ 0 < u := h
    exact hu (by simp [invGaussDensity, this])

lemma laplace_aux {θ : ℝ} (hθ : 0 < θ) {H : ℝ} (hH : 0 ≤ H) :
    IntegrableOn (fun u => invGaussDensity (1 / θ) u * exp (-(u * H))) (Ioi 0) ∧
    ∫ u in Ioi 0, invGaussDensity (1 / θ) u * exp (-(u * H)) =
      exp (-(2 * H / (1 + √(1 + 2 * θ * H)))) := by
  set ν := 1 / θ with hν
  have hν0 : 0 < ν := by positivity
  set a := √(ν / 2 + H)
  set b := √(ν / 2)
  have ha : 0 < a := sqrt_pos.mpr (by positivity)
  have hb : 0 < b := sqrt_pos.mpr (by positivity)
  obtain ⟨h1, h2⟩ := integral_ig ha hb
  have e : ∀ u ∈ Ioi (0 : ℝ), invGaussDensity ν u * exp (-(u * H)) =
      exp ν / √π * (b / (u * √u) * exp (-(a ^ 2 * u + b ^ 2 / u))) := by
    intro u hu
    have hu : 0 < u := hu
    rw [density_eq hν0 hu, mul_assoc, mul_assoc, ← exp_add]
    congr 3
    rw [show a ^ 2 = ν / 2 + H from sq_sqrt (by positivity), show √(ν / 2) ^ 2 = ν / 2 from sq_sqrt (by positivity)]
    ring
  refine ⟨(integrableOn_congr_fun e measurableSet_Ioi).mpr (h1.const_mul _), ?_⟩
  rw [setIntegral_congr_fun measurableSet_Ioi e, integral_const_mul, h2]
  have hπ := sqrt_pos.mpr pi_pos
  rw [show exp ν / √π * (√π * exp (-(2 * a * b))) = exp ν * exp (-(2 * a * b)) by field_simp, ← exp_add]
  congr 1
  set ρ := √(1 + 2 * θ * H)
  have hρ : ρ ^ 2 = 1 + 2 * θ * H := sq_sqrt (by positivity)
  have hρ0 : 0 ≤ ρ := sqrt_nonneg _
  have hab : a * b = ν / 2 * ρ := by
    rw [← sqrt_mul (by positivity), show (ν / 2 + H) * (ν / 2) = (ν / 2) ^ 2 * (1 + 2 * θ * H) by
      rw [hν]; field_simp, sqrt_mul (by positivity), sqrt_sq (by positivity)]
  have hθH : 2 * H = (ρ - 1) * (1 + ρ) * ν := by
    have : (ρ - 1) * (1 + ρ) = 2 * θ * H := by nlinarith
    rw [this, hν]; field_simp
  rw [hθH, show 2 * a * b = 2 * (a * b) by ring, hab]
  field_simp; ring

/-- The inverse Gaussian law of the page is a law of a frailty. -/
theorem invGaussLaw_isFrailty {θ : ℝ} (hθ : 0 ≤ θ) : IsFrailty (invGaussLaw θ) := by
  rcases hθ.eq_or_lt with rfl | h
  · rw [invGaussLaw_zero]; exact isFrailty_dirac
  · have h1 := laplace_aux h le_rfl
    simp only [mul_zero, neg_zero, exp_zero, mul_one, zero_div] at h1
    have hν : 0 < 1 / θ := by positivity
    have hpos : ∀ᵐ u ∂(invGaussLaw θ), 0 < u := by
      rw [invGaussLaw, ite_eq_right h.ne', ae_withDensity_iff (measurable_density _).ennreal_ofReal]
      refine ae_of_all _ fun u hu => ?_
      by_contra hn
      exact hu (by simp [invGaussDensity, hn])
    refine ⟨⟨?_⟩, hpos⟩
    rw [invGaussLaw, ite_eq_right h.ne', withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
      ← ofReal_integral_eq_lintegral_ofReal ?_ (ae_of_all _ (density_nonneg hν)),
      ← setIntegral_eq_integral_of_forall_compl_eq_zero (s := Ioi (0 : ℝ)), h1.2, ENNReal.ofReal_one]
    · intro u hu
      have : ¬ 0 < u := hu
      simp [invGaussDensity, this]
    · rw [← integrableOn_iff_integrable_of_support_subset (s := Ioi (0 : ℝ))]
      · exact h1.1
      · intro u hu
        by_contra hn
        have : ¬ 0 < u := hn
        exact hu (by simp [invGaussDensity, this])

lemma mass_zero {θ : ℝ} (hθ : 0 ≤ θ) {H : ℝ} (hH : 0 ≤ H) :
    mass (invGaussLaw θ) 0 H = exp (-(2 * H / (1 + √(1 + 2 * θ * H)))) := by
  rcases hθ.eq_or_lt with rfl | h
  · rw [invGaussLaw_zero, mass_dirac]; norm_num
  · rw [mass, integral_invGauss h]
    simpa using (laplace_aux h hH).2

/-- The polynomials `Q_D` of the page. -/
noncomputable def Q : ℕ → Polynomial ℝ
  | 0 => 1
  | D + 1 => (1 + 2 * (D : Polynomial ℝ) * Polynomial.X) * Q D +
      2 * Polynomial.X ^ 2 * Polynomial.derivative (Q D)

/-- What a group adds with an inverse Gaussian frailty; it holds at `θ = 0` too. -/
theorem mass_invGauss {θ : ℝ} (hθ : 0 ≤ θ) (D : ℕ) {H : ℝ} (hH : 0 < H) :
    mass (invGaussLaw θ) D H = exp (-(2 * H / (1 + √(1 + 2 * θ * H)))) *
      (√(1 + 2 * θ * H) ^ D)⁻¹ * (Q D).eval (θ / (2 * √(1 + 2 * θ * H))) := by
  induction D generalizing H with
  | zero => rw [mass_zero hθ hH.le]; simp [Q]
  | succ D ih =>
    have h1 := mass_hasDerivAt (invGaussLaw_isFrailty hθ) D hH
    set ρ := fun x : ℝ => √(1 + 2 * θ * x) with hρdef
    have hr0 : 0 < ρ H := sqrt_pos.mpr (by positivity)
    have hr2 : ρ H ^ 2 = 1 + 2 * θ * H := sq_sqrt (by positivity)
    have hr : HasDerivAt ρ (θ / ρ H) H := by
      have := (((hasDerivAt_id' H).const_mul (2 * θ)).const_add 1).sqrt (by positivity)
      refine this.congr_deriv ?_
      show _ = θ / √(1 + 2 * θ * H)
      field_simp
    have h1r : 0 < 1 + ρ H := by linarith
    have he : HasDerivAt (fun x => -(2 * x / (1 + ρ x))) (-(1 / ρ H)) H := by
      have := (((hasDerivAt_id' H).const_mul 2).div (hr.const_add 1) h1r.ne').neg
      refine this.congr_deriv ?_
      field_simp
      nlinarith
    have hs : HasDerivAt (fun x => θ / (2 * ρ x)) (-(2 * (θ / (2 * ρ H)) ^ 2 / ρ H)) H := by
      have := (hr.const_mul 2).inv (by positivity) |>.const_mul θ
      refine this.congr_deriv ?_
      field_simp
    have hp : HasDerivAt (fun x => (ρ x ^ D)⁻¹) (-(D * (θ / ρ H) / ρ H) * (ρ H ^ D)⁻¹) H := by
      have := (hr.fun_pow D).fun_inv (by positivity)
      refine this.congr_deriv ?_
      cases D with
      | zero => simp
      | succ n => simp only [Nat.add_sub_cancel]; field_simp; ring
    have hq : HasDerivAt (fun x => (Q D).eval (θ / (2 * ρ x)))
        ((Polynomial.derivative (Q D)).eval (θ / (2 * ρ H)) *
          (-(2 * (θ / (2 * ρ H)) ^ 2 / ρ H))) H :=
      HasDerivAt.comp (h₂ := fun y => (Q D).eval y) (h := fun x => θ / (2 * ρ x)) H
        ((Q D).hasDerivAt (θ / (2 * ρ H))) hs
    have h2 := (he.exp.mul hp).mul hq
    have h3 : HasDerivAt (mass (invGaussLaw θ) D) _ H := h2.congr_of_eventuallyEq (by
      filter_upwards [Ioi_mem_nhds hH] with x hx
      exact ih hx)
    have h4 := h1.unique h3
    rw [neg_eq_iff_eq_neg] at h4
    rw [h4]
    simp only [Pi.mul_apply, Q, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_one, Polynomial.eval_pow,
      Polynomial.eval_X, Polynomial.eval_natCast, Polynomial.eval_ofNat]
    rw [show √(1 + 2 * θ * H) = ρ H from rfl]
    field_simp
    ring

#print axioms invGaussLaw_isFrailty
#print axioms mass_invGauss

end Surpyval.FrailtyInvGauss
