import SurpyvalProofs.FrailtyLevels
import SurpyvalProofs.FrailtyInvGaussBest

/-!
# Shared frailty: the inverse Gaussian over all variances

Theorem 5 of `docs/proofs/frailty.rst`. With `κ = 1 / θ` and `u = κ y` the variable `y` has a law for
every `κ ≥ 0`, at `κ = 0` too (`farLaw`). Moving the level by `log κ` turns the likelihood at `θ` into
the one with that law. So the general form of Theorem 2 gives a best answer over `κ` in `[0, 1]`, and it
is not at `κ = 0`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNone Surpyval.FrailtyTails Surpyval.FrailtyExists
  Surpyval.FrailtyInvGauss Surpyval.FrailtyInvGaussBest Surpyval.FrailtyLevels

namespace Surpyval.FrailtyInvGaussAll

lemma halfDensity_pos {y : ℝ} (hy : 0 < y) : 0 < halfDensity y := by
  unfold halfDensity
  have : 0 < √(2 * π) := by positivity
  have : 0 < y * √y := mul_pos hy (sqrt_pos.mpr hy)
  positivity

lemma measurable_halfDensity : Measurable halfDensity := by unfold halfDensity; fun_prop

/-- The density at a variance without end has the integral 1. -/
lemma halfDensity_integral : IntegrableOn halfDensity (Ioi 0) ∧ ∫ y in Ioi 0, halfDensity y = 1 := by
  have hπ : 0 < √π := sqrt_pos.mpr pi_pos
  have h2 : (0 : ℝ) < √2 := by positivity
  have h := integral_by_limits (f := fun y => -(2 / √π) * Err (1 / √2 * (√y)⁻¹)) (f' := halfDensity)
    (l := -(2 / √π) * (√π / 2)) (m := -(2 / √π) * 0) ?_ (fun y hy => (halfDensity_pos hy).le) ?_ ?_
  · refine ⟨h.1, h.2.trans ?_⟩
    field_simp; ring
  · intro y hy
    have hs : 0 < √y := sqrt_pos.mpr hy
    have hy2 : √y ^ 2 = y := sq_sqrt hy.le
    have d1 := ((hasDerivAt_sqrt hy.ne').fun_inv hs.ne').const_mul (1 / √2)
    refine (((err_deriv _).comp y d1).const_mul (-(2 / √π))).congr_deriv ?_
    rw [halfDensity, sqrt_mul (by norm_num), hy2]
    have e : -1 * (1 / √2 * (√y)⁻¹) ^ 2 = -(1 / (2 * y)) := by
      rw [mul_pow, div_pow, inv_pow, hy2, sq_sqrt (by norm_num)]; field_simp
    rw [e]
    field_simp
  · refine Tendsto.const_mul _ (err_top.comp (Tendsto.const_mul_atTop (by positivity) ?_))
    refine tendsto_inv_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩)
    · simpa using (continuous_sqrt.tendsto 0).mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with u hu using sqrt_pos.mpr hu
  · refine Tendsto.const_mul _ ?_
    have h0 : Tendsto (fun y : ℝ => 1 / √2 * (√y)⁻¹) atTop (𝓝 0) := by
      simpa using (tendsto_inv_atTop_zero.comp tendsto_sqrt_atTop).const_mul (1 / √2)
    have h1 : Err 0 = 0 := by simp [Err]
    have h2 := ((err_deriv 0).continuousAt.tendsto).comp h0
    rw [h1] at h2
    exact h2

/-- The density of `y = u / κ`. -/
noncomputable def farDensity (κ y : ℝ) : ℝ :=
  if 0 < y then exp κ * (halfDensity y * exp (-(κ ^ 2 * (y / 2)))) else 0

/-- The law of `y = u / κ`, `κ = 1 / θ`. -/
noncomputable def farLaw (κ : ℝ) : Measure ℝ :=
  volume.withDensity fun y => ENNReal.ofReal (farDensity κ y)

lemma farDensity_nonneg (κ y : ℝ) : 0 ≤ farDensity κ y := by
  unfold farDensity; split_ifs with h
  · have := halfDensity_pos h; positivity
  · exact le_rfl

lemma farDensity_le {κ y : ℝ} (hy : 0 < y) : farDensity κ y ≤ exp κ * halfDensity y := by
  rw [farDensity, ite_eq_left hy]
  have h1 := halfDensity_pos hy
  have h2 : exp (-(κ ^ 2 * (y / 2))) ≤ 1 := exp_le_one_iff.mpr (by
    have : 0 ≤ κ ^ 2 * (y / 2) := by positivity
    linarith)
  exact mul_le_mul_of_nonneg_left (mul_le_of_le_one_right h1.le h2) (exp_pos _).le

lemma measurable_farDensity (κ : ℝ) : Measurable (farDensity κ) := by
  unfold farDensity
  have := measurable_halfDensity
  exact Measurable.ite measurableSet_Ioi (by fun_prop) measurable_const

lemma integral_far (κ : ℝ) (f : ℝ → ℝ) :
    ∫ y, f y ∂(farLaw κ) = ∫ y in Ioi 0, farDensity κ y * f y := by
  rw [farLaw, integral_withDensity_eq_integral_toReal_smul (measurable_farDensity _).ennreal_ofReal (by simp),
    ← setIntegral_eq_integral_of_forall_compl_eq_zero (s := Ioi (0 : ℝ))]
  · refine setIntegral_congr_fun measurableSet_Ioi fun y _ => ?_
    simp only [smul_eq_mul]; rw [ENNReal.toReal_ofReal (farDensity_nonneg κ y)]
  · intro y hy
    have : ¬ 0 < y := hy
    simp [farDensity, this]

lemma integrable_far (κ : ℝ) (f : ℝ → ℝ) :
    Integrable f (farLaw κ) ↔ IntegrableOn (fun y => farDensity κ y * f y) (Ioi 0) := by
  rw [farLaw, integrable_withDensity_iff_integrable_smul' (measurable_farDensity _).ennreal_ofReal (by simp),
    ← integrableOn_iff_integrable_of_support_subset (s := Ioi (0 : ℝ))]
  · refine integrableOn_congr_fun (fun y _ => ?_) measurableSet_Ioi
    simp only [smul_eq_mul]; rw [ENNReal.toReal_ofReal (farDensity_nonneg κ y)]
  · intro y hy
    by_contra h
    have : ¬ 0 < y := h
    exact hy (by simp [farDensity, this])

lemma mass_far (κ : ℝ) (D : ℕ) (T : ℝ) : mass (farLaw κ) D T = exp κ * halfMass D T (κ ^ 2) := by
  rw [mass, integral_far, halfMass, ← integral_const_mul]
  refine setIntegral_congr_fun measurableSet_Ioi fun y hy => ?_
  have hy : 0 < y := hy
  simp only [farDensity, ite_eq_left hy]; ring

lemma farDensity_integrable (κ : ℝ) : IntegrableOn (farDensity κ) (Ioi 0) := by
  refine Integrable.mono' (halfDensity_integral.1.const_mul (exp κ))
    (measurable_farDensity κ).aestronglyMeasurable ?_
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with y hy
  rw [Real.norm_of_nonneg (farDensity_nonneg κ y)]; exact farDensity_le hy

theorem farLaw_isFrailty {κ : ℝ} (hκ : 0 ≤ κ) : IsFrailty (farLaw κ) := by
  have one : ∫ y in Ioi 0, farDensity κ y = 1 := by
    rcases hκ.eq_or_lt with rfl | h
    · rw [← halfDensity_integral.2]
      refine setIntegral_congr_fun measurableSet_Ioi fun y hy => ?_
      have hy : 0 < y := hy
      simp [farDensity, hy]
    · have h1 := mass_half h 0 0
      have h3 := FrailtyDerivative.mass_one_at_zero (invGaussLaw_isFrailty (θ := 1 / κ) (by positivity))
      rw [h3, pow_zero, one_mul, mul_zero, ← mass_far, mass, integral_far] at h1
      simpa using h1.symm
  refine ⟨⟨?_⟩, ?_⟩
  · rw [farLaw, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
      ← ofReal_integral_eq_lintegral_ofReal ?_ (ae_of_all _ (farDensity_nonneg κ)),
      ← setIntegral_eq_integral_of_forall_compl_eq_zero (s := Ioi (0 : ℝ)), one, ENNReal.ofReal_one]
    · intro y hy
      have : ¬ 0 < y := hy
      simp [farDensity, this]
    · rw [← integrableOn_iff_integrable_of_support_subset (s := Ioi (0 : ℝ))]
      · exact farDensity_integrable κ
      · intro y hy
        by_contra h
        have : ¬ 0 < y := h
        exact hy (by simp [farDensity, this])
  · rw [farLaw, ae_withDensity_iff (measurable_farDensity _).ennreal_ofReal]
    refine ae_of_all _ fun y hy => ?_
    by_contra h
    exact hy (by simp [farDensity, h])

/-- The quarter moments, both ways, are finite at a variance without end. -/
lemma quarter_moments : IntegrableOn (fun y => halfDensity y * (y ^ (1 / 4 : ℝ) + y ^ (-(1 / 4) : ℝ))) (Ioi 0) := by
  -- near 0 by the factor `exp (-1 / 2 y)`, far out by the power `-5 / 4`
  have hK : ∀ y, 0 < y → halfDensity y * (y ^ (1 / 4 : ℝ) + y ^ (-(1 / 4) : ℝ)) ≤
      if y ≤ 1 then 16 else 2 * y ^ (-(5 / 4) : ℝ) := by
    intro y hy
    have hs : 0 < √y := sqrt_pos.mpr hy
    have hpi : (√(2 * π))⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (one_le_sqrt.mpr (by nlinarith [pi_gt_three]))
    have hpi0 : 0 < (√(2 * π))⁻¹ := by positivity
    have e0 : (y * √y)⁻¹ = y ^ (-(3 / 2) : ℝ) := by
      rw [show (-(3 / 2) : ℝ) = -(1 + 1 / 2) by norm_num, rpow_neg hy.le, rpow_add hy, rpow_one, ← sqrt_eq_rpow]
    have p1 := rpow_pos_of_pos hy (1 / 4 : ℝ)
    have p2 := rpow_pos_of_pos hy (-(1 / 4) : ℝ)
    have p3 := rpow_pos_of_pos hy (-(3 / 2) : ℝ)
    split_ifs with h
    · have a1 : y ^ (1 / 4 : ℝ) ≤ y ^ (-(1 / 4) : ℝ) := rpow_le_rpow_of_exponent_ge hy h (by norm_num)
      have a2 : exp (-(1 / (2 * y))) ≤ 8 * y ^ 2 := by
        have hz : 0 < 1 / (2 * y) := by positivity
        have := quadratic_le_exp_of_nonneg hz.le
        rw [exp_neg, inv_le_comm₀ (exp_pos _) (by positivity)]
        refine le_trans ?_ this
        have : (8 * y ^ 2)⁻¹ = (1 / (2 * y)) ^ 2 / 2 := by field_simp; norm_num
        rw [this]; linarith
      have a3 : y ^ (-(3 / 2) : ℝ) * y ^ (-(1 / 4) : ℝ) * y ^ 2 ≤ 1 := by
        rw [← rpow_natCast, ← rpow_add hy, ← rpow_add hy]
        exact rpow_le_one hy.le h (by norm_num)
      rw [halfDensity, e0]
      calc _ ≤ 1 * y ^ (-(3 / 2) : ℝ) * (8 * y ^ 2) * (y ^ (-(1 / 4) : ℝ) + y ^ (-(1 / 4) : ℝ)) := by gcongr
        _ = 16 * (y ^ (-(3 / 2) : ℝ) * y ^ (-(1 / 4) : ℝ) * y ^ 2) := by ring
        _ ≤ 16 := by linarith
    · have h : 1 ≤ y := (not_le.mp h).le
      have a1 : y ^ (-(1 / 4) : ℝ) ≤ y ^ (1 / 4 : ℝ) := rpow_le_rpow_of_exponent_le h (by norm_num)
      have a2 : exp (-(1 / (2 * y))) ≤ 1 := exp_le_one_iff.mpr (by
        have : 0 ≤ 1 / (2 * y) := by positivity
        linarith)
      rw [halfDensity, e0]
      calc _ ≤ 1 * y ^ (-(3 / 2) : ℝ) * 1 * (y ^ (1 / 4 : ℝ) + y ^ (1 / 4 : ℝ)) := by gcongr
        _ = 2 * (y ^ (-(3 / 2) : ℝ) * y ^ (1 / 4 : ℝ)) := by ring
        _ = _ := by rw [← rpow_add hy]; norm_num
  have hi : IntegrableOn (fun y : ℝ => if y ≤ 1 then (16 : ℝ) else 2 * y ^ (-(5 / 4) : ℝ)) (Ioi 0) := by
    rw [← Ioc_union_Ioi_eq_Ioi zero_le_one]
    refine IntegrableOn.union ?_ ?_
    · refine (integrableOn_congr_fun (g := fun _ => (16 : ℝ)) (fun y hy => ?_) measurableSet_Ioc).mpr
        (integrableOn_const (by simp))
      simp only; rw [ite_eq_left hy.2]
    · refine (integrableOn_congr_fun (g := fun y : ℝ => 2 * y ^ (-(5 / 4) : ℝ)) (fun y hy => ?_) measurableSet_Ioi).mpr
        ((integrableOn_Ioi_rpow_of_lt (by norm_num) one_pos).const_mul 2)
      simp only; rw [ite_eq_right (not_le.mpr hy)]
  refine Integrable.mono' hi ?_ ?_
  · have := measurable_halfDensity
    exact Measurable.aestronglyMeasurable (by fun_prop)
  · filter_upwards [ae_restrict_mem measurableSet_Ioi] with y hy
    have hy : 0 < y := hy
    have := halfDensity_pos hy
    rw [Real.norm_of_nonneg (by positivity)]; exact hK y hy

/-- The quarter powers have bounded means for all `κ` in `[0, 1]`: the variances from 1 on, their end
included. -/
lemma far_moments : ∃ B, 1 ≤ B ∧ ∀ κ ∈ Icc (0 : ℝ) 1, Moments (farLaw κ) (1 / 4) B := by
  set B := max 1 (exp 1 * ∫ y in Ioi 0, halfDensity y * (y ^ (1 / 4 : ℝ) + y ^ (-(1 / 4) : ℝ)))
  refine ⟨B, le_max_left _ _, fun κ hκ => ?_⟩
  have key (f : ℝ → ℝ) (hf : Measurable f) (h : ∀ y, 0 < y → 0 ≤ f y ∧ f y ≤ y ^ (1 / 4 : ℝ) + y ^ (-(1 / 4) : ℝ)) :
      Integrable f (farLaw κ) ∧ ∫ y, f y ∂(farLaw κ) ≤ B := by
    have b : ∀ y ∈ Ioi (0 : ℝ), farDensity κ y * f y ≤
        exp 1 * (halfDensity y * (y ^ (1 / 4 : ℝ) + y ^ (-(1 / 4) : ℝ))) := by
      intro y hy
      have hy : 0 < y := hy
      have h1 := farDensity_le (κ := κ) hy
      have h2 := halfDensity_pos hy
      have h3 : exp κ ≤ exp 1 := exp_le_exp.mpr hκ.2
      have h4 := h y hy
      have h5 := farDensity_nonneg κ y
      calc _ ≤ (exp 1 * halfDensity y) * (y ^ (1 / 4 : ℝ) + y ^ (-(1 / 4) : ℝ)) :=
            mul_le_mul (h1.trans (by gcongr)) h4.2 h4.1 (by positivity)
        _ = _ := by ring
    have hi := quarter_moments.const_mul (exp 1)
    have hj : IntegrableOn (fun y => farDensity κ y * f y) (Ioi 0) := by
      refine Integrable.mono' hi ((measurable_farDensity κ).mul hf).aestronglyMeasurable ?_
      filter_upwards [ae_restrict_mem measurableSet_Ioi] with y hy
      rw [Real.norm_of_nonneg (mul_nonneg (farDensity_nonneg κ y) (h y hy).1)]; exact b y hy
    refine ⟨(integrable_far κ f).mpr hj, ?_⟩
    rw [integral_far]
    refine (setIntegral_mono_on hj hi measurableSet_Ioi b).trans ?_
    rw [integral_const_mul]; exact le_max_right _ _
  have p (s : ℝ) {y : ℝ} (hy : 0 < y) := rpow_pos_of_pos hy s
  obtain ⟨a1, a2⟩ := key (fun y => y ^ (1 / 4 : ℝ)) (by fun_prop) fun y hy =>
    ⟨(p _ hy).le, by linarith [p (-(1 / 4)) hy]⟩
  obtain ⟨a3, a4⟩ := key (fun y => y ^ (-(1 / 4) : ℝ)) (by fun_prop) fun y hy =>
    ⟨(p _ hy).le, by linarith [p (1 / 4) hy]⟩
  exact ⟨a1, a2, a3, a4⟩

/-- The bounds of Lemma 1 for all `κ` in `[0, 1]`. -/
lemma far_tails (N : ℕ) : ∃ C, ∀ κ ∈ Icc (0 : ℝ) 1, Tails (farLaw κ) N C (1 / 4) := by
  obtain ⟨B, hB, h⟩ := far_moments
  exact ⟨_, fun κ hκ => tails_of_moments (farLaw_isFrailty hκ.1) (by norm_num) (by norm_num) hB (h κ hκ) N⟩

lemma far_continuous (D : ℕ) {T : ℝ} (hT : 0 < T) : Continuous fun κ => mass (farLaw κ) D T := by
  simp only [mass_far]
  refine continuous_exp.mul ?_
  unfold halfMass
  refine continuous_of_dominated (bound := fun y => D.factorial / T ^ D * halfDensity y) (fun κ => ?_)
    (fun κ => ?_) (halfDensity_integral.1.const_mul _) (ae_of_all _ fun y => by fun_prop)
  · have := measurable_halfDensity
    exact Measurable.aestronglyMeasurable (by fun_prop)
  · filter_upwards [ae_restrict_mem measurableSet_Ioi] with y hy
    have hy : 0 < y := hy
    have h1 := halfDensity_pos hy
    have h2 : exp (-(κ ^ 2 * (y / 2))) ≤ 1 := exp_le_one_iff.mpr (by
      have : 0 ≤ κ ^ 2 * (y / 2) := by positivity
      linarith)
    have h3 := pow_mul_exp_le D hy.le hT
    rw [Real.norm_of_nonneg (by positivity)]
    calc _ ≤ y ^ D * exp (-(y * T)) * halfDensity y * 1 := by gcongr
      _ ≤ _ := by rw [mul_one]; gcongr

/-- Next to `κ = 0` what a group adds is higher than there. -/
lemma far_rises (D : ℕ) {T : ℝ} (hT : 0 < T) :
    ∀ᶠ κ in 𝓝[>] (0 : ℝ), psi (farLaw 0) D T < psi (farLaw κ) D T := by
  have h0 := farLaw_isFrailty le_rfl
  set m := mass (farLaw 0) D T
  set m' := mass (farLaw 0) (D + 1) T
  have hm : 0 < m := h0.mass_pos D hT
  have hm' : 0 < m' := h0.mass_pos (D + 1) hT
  have e : Tendsto (fun κ : ℝ => (1 + κ) * (κ / 2 * m')) (𝓝[>] 0) (𝓝 0) := by
    have : Continuous fun κ : ℝ => (1 + κ) * (κ / 2 * m') := by fun_prop
    simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
  filter_upwards [e.eventually (gt_mem_nhds hm), self_mem_nhdsWithin] with κ hκ1 hκ
  have hκ : 0 < κ := hκ
  refine log_lt_log hm ?_
  -- `exp κ ≥ 1 + κ` and `exp (-κ² y / 2) ≥ 1 - κ² y / 2`
  have low : m - κ ^ 2 / 2 * m' ≤ halfMass D T (κ ^ 2) := by
    have e1 : m - κ ^ 2 / 2 * m' = ∫ y, (y ^ D * exp (-(y * T)) - κ ^ 2 / 2 * (y ^ (D + 1) * exp (-(y * T))))
        ∂(farLaw 0) := by
      rw [integral_sub (h0.integrable D hT) ((h0.integrable (D + 1) hT).const_mul _), integral_const_mul]
      rfl
    have i1 := (h0.integrable D hT).sub ((h0.integrable (D + 1) hT).const_mul (κ ^ 2 / 2))
    have i2 := (integrable_far κ _).mp ((farLaw_isFrailty hκ.le).integrable D hT)
    rw [e1, integral_far, halfMass]
    refine setIntegral_mono_on ((integrable_far 0 _).mp i1) ?_ measurableSet_Ioi fun y hy => ?_
    · refine (integrableOn_congr_fun (fun y hy => ?_) measurableSet_Ioi).mp (i2.const_mul (exp κ)⁻¹)
      have hy : 0 < y := hy
      simp only [farDensity, ite_eq_left hy]; field_simp
    · have hy : 0 < y := hy
      have h1 := halfDensity_pos hy
      have h2 := add_one_le_exp (-(κ ^ 2 * (y / 2)))
      simp only [farDensity, ite_eq_left hy, exp_zero, one_mul]
      rw [show (0 : ℝ) ^ 2 * (y / 2) = 0 by ring, neg_zero, exp_zero, mul_one]
      calc _ = y ^ D * exp (-(y * T)) * halfDensity y * (-(κ ^ 2 * (y / 2)) + 1) := by ring
        _ ≤ _ := by gcongr
  rw [mass_far κ]
  have h1 : 1 + κ ≤ exp κ := by linarith [add_one_le_exp κ]
  have hh : 0 < halfMass D T (κ ^ 2) := by
    have := (farLaw_isFrailty hκ.le).mass_pos D hT
    rw [mass_far] at this
    exact (mul_pos_iff_of_pos_left (exp_pos _)).mp this
  have : (1 + κ) * (m - κ ^ 2 / 2 * m') ≤ exp κ * halfMass D T (κ ^ 2) :=
    (mul_le_mul_of_nonneg_left low (by positivity)).trans (mul_le_mul_of_nonneg_right h1 hh.le)
  refine lt_of_lt_of_le ?_ this
  nlinarith

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  {d : Data κ ι γ F} {e : κ → ℝ}

/-- With the levels moved by `log ν` the likelihood at `θ = 1 / ν` is the one with the law of `y`. -/
lemma logLik_far (he : IsLevel d e) (φ : κ → ℝ) {ν : ℝ} (hν : 0 < ν) :
    d.logLik φ (invGaussLaw (1 / ν)) = d.logLik (φ + log ν • e) (farLaw ν) := by
  unfold Data.logLik
  rw [he.failures, Finset.mul_sum, add_assoc, ← Finset.sum_add_distrib]
  congr 1
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [he.hazard, exp_log hν, psi, psi, mass_half hν, mass_far]
  have : 0 < mass (invGaussLaw (1 / ν)) (d.count g) (d.hazard φ g) := by
    have hF := invGaussLaw_isFrailty (θ := 1 / ν) (by positivity)
    rcases hazard_pos_or d φ g with h | ⟨-, h⟩
    · exact hF.mass_pos _ h
    · have hD : d.count g = 0 := by
        by_contra hD; exact absurd (h φ) (hazard_pos_of_count d φ hD).ne'
      rw [h φ, hD]; exact hF.mass_zero_pos le_rfl
  rw [mass_half hν, mul_assoc] at this
  have h2 := (mul_pos_iff_of_pos_left (pow_pos hν _)).mp this
  rw [mul_assoc, log_mul (by positivity) h2.ne', log_pow]; ring

/-- **Theorem 5** of `frailty.rst`. *(Inverse Gaussian.)* If no direction separates (and some unit
failed), there is a best answer over all parameters and all variances `θ ≥ 0`. -/
theorem invGauss_best [Nonempty F] (he : IsLevel d e) (hs : d.Spans) (hn : ∀ v, ¬ d.Separates v) :
    ∃ φ ∈ d.range, ∃ θ, 0 ≤ θ ∧ ∀ φ' ∈ d.range, ∀ θ', 0 ≤ θ' →
      d.logLik φ' (invGaussLaw θ') ≤ d.logLik φ (invGaussLaw θ) := by
  obtain ⟨φ₁, h₁, θ₁, t₁, b₁⟩ := invGauss_best_bounded d hs hn (isCompact_Icc (a := (0 : ℝ)) (b := 1))
    ⟨0, le_rfl, zero_le_one⟩ fun _ h => h.1
  obtain ⟨C, hC⟩ := far_tails (Fintype.card F)
  obtain ⟨φ₂, h₂, ν₂, t₂, b₂⟩ := frailty_exists_best (law := farLaw) d hs hn (isCompact_Icc (a := (0 : ℝ)) (b := 1))
    ⟨0, le_rfl, zero_le_one⟩ (fun κ h => farLaw_isFrailty h.1) (by norm_num) hC
    fun D H hH => (far_continuous D hH).continuousOn
  -- the second is not at the end
  have hν : 0 < ν₂ := by
    refine lt_of_le_of_ne t₂.1 fun h0 => ?_
    obtain ⟨f₀⟩ := ‹Nonempty F›
    have ev : ∀ᶠ κ in 𝓝[>] (0 : ℝ), ∀ g, 0 < d.hazard φ₂ g →
        psi (farLaw 0) (d.count g) (d.hazard φ₂ g) < psi (farLaw κ) (d.count g) (d.hazard φ₂ g) :=
      eventually_all.mpr fun g => by
        by_cases h : 0 < d.hazard φ₂ g
        · exact (far_rises _ h).mono fun _ h _ => h
        · exact Eventually.of_forall fun _ h' => absurd h' h
    have ev1 : ∀ᶠ κ in 𝓝[>] (0 : ℝ), κ < 1 := nhdsWithin_le_nhds (gt_mem_nhds one_pos)
    obtain ⟨κ, ⟨h1, h2⟩, h3⟩ := ((ev.and ev1).and self_mem_nhdsWithin).exists
    have h3 : 0 < κ := h3
    have := b₂ φ₂ h₂ κ ⟨h3.le, h2.le⟩
    rw [← h0] at this
    refine absurd this (not_le.mpr ?_)
    unfold Data.logLik
    refine add_lt_add_of_le_of_lt le_rfl (Finset.sum_lt_sum (fun g _ => ?_)
      ⟨_, Finset.mem_univ _, h1 _ (hazard_pos_of_atom d φ₂ (d.at f₀))⟩)
    rcases hazard_pos_or d φ₂ g with h | ⟨-, h⟩
    · exact (h1 g h).le
    · have hD : d.count g = 0 := by
        by_contra hD; exact absurd (h φ₂) (hazard_pos_of_count d φ₂ hD).ne'
      have p0 := (farLaw_isFrailty le_rfl).prob
      have p1 := (farLaw_isFrailty h3.le).prob
      rw [h φ₂, hD]; simp [psi, mass]
  -- the better of the two
  have e2 : d.logLik (φ₂ + -log ν₂ • e) (invGaussLaw (1 / ν₂)) = d.logLik φ₂ (farLaw ν₂) := by
    rw [logLik_far he _ hν]; congr 1; simp
  have all : ∀ φ' ∈ d.range, ∀ θ', 0 ≤ θ' → d.logLik φ' (invGaussLaw θ') ≤
      max (d.logLik φ₁ (invGaussLaw θ₁)) (d.logLik φ₂ (farLaw ν₂)) := by
    intro φ' hφ' θ' hθ'
    rcases le_total θ' 1 with h | h
    · exact (b₁ φ' hφ' θ' ⟨hθ', h⟩).trans (le_max_left _ _)
    · have hp : 0 < 1 / θ' := by positivity
      have h5 := logLik_far he φ' hp
      rw [one_div_one_div] at h5
      rw [h5]
      exact (b₂ _ (he.range hφ' _) _ ⟨hp.le, by rw [div_le_one (by linarith)]; exact h⟩).trans (le_max_right _ _)
  rcases le_total (d.logLik φ₂ (farLaw ν₂)) (d.logLik φ₁ (invGaussLaw θ₁)) with h | h
  · exact ⟨φ₁, h₁, θ₁, t₁.1, fun φ' hφ' θ' hθ' => (all φ' hφ' θ' hθ').trans (by rw [max_eq_left h])⟩
  · refine ⟨φ₂ + -log ν₂ • e, he.range h₂ _, 1 / ν₂, by positivity, fun φ' hφ' θ' hθ' => ?_⟩
    rw [e2]; exact (all φ' hφ' θ' hθ').trans (by rw [max_eq_right h])

#print axioms invGauss_best

end Surpyval.FrailtyInvGaussAll
