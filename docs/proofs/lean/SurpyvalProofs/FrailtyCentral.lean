import SurpyvalProofs.FrailtyGamma
import SurpyvalProofs.FrailtyInvGauss
import SurpyvalProofs.FrailtyNear

/-!
# The central moments of the laws of the frailty, and how far they stray

For Theorems 19 and 19a of `docs/proofs/frailty.rst`: the moments about 1 of the gamma and the inverse
Gaussian, those of the normal law, and the chance to be further than `r` from the mean.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open scoped NNReal
open Surpyval.FrailtyDefinitions Surpyval.FrailtyGamma Surpyval.FrailtyInvGauss Surpyval.FrailtyNear

namespace Surpyval.FrailtyCentral

/-- `μ` has the mean `a`, the variance `θ` and the third and fourth central moments `m₃` and `m₄`. -/
structure Around (μ : Measure ℝ) (a θ m₃ m₄ : ℝ) : Prop where
  prob : IsProbabilityMeasure μ
  int : ∀ k : ℕ, Integrable (fun u => (u - a) ^ k) μ
  one : ∫ u, (u - a) ^ 1 ∂μ = 0
  two : ∫ u, (u - a) ^ 2 ∂μ = θ
  three : ∫ u, (u - a) ^ 3 ∂μ = m₃
  four : ∫ u, (u - a) ^ 4 ∂μ = m₄

/-! ## From what a group adds as its hazard goes to 0 -/

/-- The moments of a frailty are the limits of `E[u ^ D exp (-u H)]` as `H` goes to 0. -/
lemma raw_of_limit {μ : Measure ℝ} (hμ : IsFrailty μ) (D : ℕ) {m : ℝ}
    (h : Tendsto (fun H => mass μ D H) (𝓝[>] 0) (𝓝 m)) :
    Integrable (fun u => u ^ D) μ ∧ ∫ u, u ^ D ∂μ = m := by
  have := hμ.prob
  have hs : Tendsto (fun n : ℕ => 1 / ((n : ℝ) + 1)) atTop (𝓝[>] 0) :=
    tendsto_nhdsWithin_iff.mpr ⟨tendsto_one_div_add_atTop_nhds_zero_nat,
      Eventually.of_forall fun n => by simp only [mem_Ioi]; positivity⟩
  have h1 := h.comp hs
  have m0 : 0 ≤ m := ge_of_tendsto' h1 fun n => integral_nonneg_of_ae (by
    filter_upwards [hμ.pos] with u hu using by positivity)
  have l1 : Tendsto (fun n : ℕ => ∫⁻ u, ENNReal.ofReal (u ^ D * exp (-(u * (1 / ((n : ℝ) + 1))))) ∂μ) atTop
      (𝓝 (∫⁻ u, ENNReal.ofReal (u ^ D) ∂μ)) := by
    refine lintegral_tendsto_of_tendsto_of_monotone (fun n => by fun_prop) ?_ ?_
    · filter_upwards [hμ.pos] with u hu
      intro n k hnk
      have : (n : ℝ) ≤ k := by exact_mod_cast hnk
      dsimp only
      gcongr
    · refine ae_of_all _ fun u => ?_
      refine (ENNReal.continuous_ofReal.tendsto _).comp ?_
      have hc : Continuous fun H : ℝ => u ^ D * exp (-(u * H)) := by fun_prop
      have := (hc.tendsto 0).comp tendsto_one_div_add_atTop_nhds_zero_nat
      rw [mul_zero, neg_zero, exp_zero, mul_one] at this
      exact this
  have l2 : ∀ n : ℕ, ∫⁻ u, ENNReal.ofReal (u ^ D * exp (-(u * (1 / ((n : ℝ) + 1))))) ∂μ =
      ENNReal.ofReal (mass μ D (1 / ((n : ℝ) + 1))) := fun n => by
    rw [mass, ofReal_integral_eq_lintegral_ofReal (hμ.integrable D (by positivity))]
    filter_upwards [hμ.pos] with u hu using by positivity
  simp only [l2] at l1
  have e := tendsto_nhds_unique l1 ((ENNReal.continuous_ofReal.tendsto m).comp h1)
  have nn : 0 ≤ᵐ[μ] fun u => u ^ D := by filter_upwards [hμ.pos] with u hu using by positivity
  have i : Integrable (fun u => u ^ D) μ := by
    refine ⟨by fun_prop, ?_⟩
    rw [hasFiniteIntegral_iff_ofReal nn, e]; exact ENNReal.ofReal_lt_top
  refine ⟨i, ?_⟩
  rw [← ofReal_integral_eq_lintegral_ofReal i nn, ENNReal.ofReal_eq_ofReal_iff (integral_nonneg_of_ae nn) m0] at e
  exact e

lemma around_int {μ : Measure ℝ} [IsProbabilityMeasure μ] (h : ∀ D : ℕ, Integrable (fun u : ℝ => u ^ D) μ) (k : ℕ) :
    Integrable (fun u => (u - 1) ^ k) μ := by
  have e : (fun u : ℝ => (u - 1) ^ k) = fun u => ∑ i ∈ Finset.range (k + 1), u ^ i * (-1 : ℝ) ^ (k - i) * (k.choose i) := by
    ext u; rw [sub_eq_add_neg, add_pow]
  rw [e]
  exact integrable_finsetSum _ fun i _ => ((h i).mul_const _).mul_const _

/-- A central moment by the raw ones. -/
lemma around_eq {μ : Measure ℝ} [IsProbabilityMeasure μ] (h : ∀ D : ℕ, Integrable (fun u : ℝ => u ^ D) μ) (k : ℕ) :
    ∫ u, (u - 1) ^ k ∂μ = ∑ i ∈ Finset.range (k + 1), (∫ u, u ^ i ∂μ) * (-1) ^ (k - i) * (k.choose i) := by
  have e : (fun u : ℝ => (u - 1) ^ k) = fun u => ∑ i ∈ Finset.range (k + 1), u ^ i * (-1 : ℝ) ^ (k - i) * (k.choose i) := by
    ext u; rw [sub_eq_add_neg, add_pow]
  rw [e, integral_finsetSum _ fun i _ => ((h i).mul_const _).mul_const _]
  exact Finset.sum_congr rfl fun i _ => by rw [integral_mul_const, integral_mul_const]

/-! ## The gamma -/

lemma gamma_raw {θ : ℝ} (hθ : 0 ≤ θ) (D : ℕ) : Integrable (fun u => u ^ D) (gammaLaw θ) ∧
    ∫ u, u ^ D ∂(gammaLaw θ) = ∏ k ∈ Finset.range D, (1 + k * θ) := by
  have e := mass_gamma_form hθ D (le_refl (0 : ℝ))
  have h1 : ∫ u, u ^ D ∂(gammaLaw θ) = ∏ k ∈ Finset.range D, (1 + k * θ) := by simpa [mass] using e
  refine ⟨?_, h1⟩
  by_contra hn
  rw [integral_undef hn] at h1
  have : 0 < ∏ k ∈ Finset.range D, (1 + (k : ℝ) * θ) := Finset.prod_pos fun k _ => by positivity
  linarith

/-- The central moments of the gamma: `2 θ²` and `3 θ² + 6 θ³`. -/
theorem gamma_around {θ : ℝ} (hθ : 0 ≤ θ) :
    Around (gammaLaw θ) 1 θ (2 * θ ^ 2) (3 * θ ^ 2 + 6 * θ ^ 3) := by
  have := (gammaLaw_isFrailty hθ).prob
  have i := fun D => (gamma_raw hθ D).1
  refine ⟨this, around_int i, ?_, ?_, ?_, ?_⟩ <;>
  · rw [around_eq i]
    simp only [(gamma_raw hθ _).2, Finset.sum_range_succ, Finset.prod_range_succ, Finset.range_zero, Finset.sum_empty,
      Finset.prod_empty]
    norm_num [Nat.choose]
    try ring

/-- The eighth central moment of the gamma. -/
theorem gamma_eighth {θ : ℝ} (hθ : 0 ≤ θ) : ∫ u, (u - 1) ^ 8 ∂(gammaLaw θ) =
    θ ^ 4 * (105 + 2380 * θ + 7308 * θ ^ 2 + 5040 * θ ^ 3) := by
  have := (gammaLaw_isFrailty hθ).prob
  rw [around_eq fun D => (gamma_raw hθ D).1]
  simp only [(gamma_raw hθ _).2, Finset.sum_range_succ, Finset.prod_range_succ, Finset.range_zero, Finset.sum_empty,
    Finset.prod_empty]
  norm_num [Nat.choose]
  ring

/-- `E[exp (-u H)]` for a gamma frailty, also for `H` below 0 but above `- 1 / θ`. -/
lemma gamma_transform {θ : ℝ} (hθ : 0 < θ) {H : ℝ} (hH : 0 < 1 / θ + H) :
    ∫ u, exp (-(u * H)) ∂(gammaLaw θ) = (1 / θ) ^ (1 / θ) * (1 / θ + H) ^ (-(1 / θ)) := by
  set ν := 1 / θ with hν
  have hν0 : 0 < ν := by positivity
  rw [gammaLaw, ite_eq_right hθ.ne', ← hν, gammaMeasure,
    integral_withDensity_eq_integral_toReal_smul (measurable_gammaPDF' _ _) (by simp [gammaPDF])]
  have e : ∀ u ∈ Ioi (0 : ℝ), (gammaPDF ν ν u).toReal • exp (-(u * H)) =
      ν ^ ν / Gamma ν * (u ^ (ν - 1) * exp (-((ν + H) * u))) := by
    intro u hu
    have hu : 0 < u := hu
    rw [gammaPDF, gammaPDFReal, ite_eq_left hu.le, ENNReal.toReal_ofReal (by positivity), smul_eq_mul,
      show -((ν + H) * u) = -(ν * u) + -(u * H) by ring, exp_add]
    ring
  have z : ∀ u ∉ Ioi (0 : ℝ), u ≠ 0 → (gammaPDF ν ν u).toReal • exp (-(u * H)) = 0 := by
    intro u hu h0
    rw [gammaPDF_of_neg (lt_of_le_of_ne (not_lt.mp hu) h0)]; simp
  rw [← setIntegral_eq_integral_of_ae_compl_eq_zero (s := Ioi (0 : ℝ)) (by
      have h0 : ∀ᵐ u : ℝ, u ≠ 0 := by simp [ae_iff]
      filter_upwards [h0] with u hu hn using z u hn hu),
    setIntegral_congr_fun measurableSet_Ioi e, integral_const_mul,
    integral_rpow_mul_exp_neg_mul_Ioi hν0 hH, rpow_neg hH.le, one_div, inv_rpow hH.le]
  have := (Gamma_pos_of_pos hν0).ne'
  field_simp

lemma gamma_transform_integrable {θ : ℝ} (hθ : 0 < θ) {H : ℝ} (hH : 0 < 1 / θ + H) :
    Integrable (fun u => exp (-(u * H))) (gammaLaw θ) := by
  by_contra hn
  have e := gamma_transform hθ hH
  rw [integral_undef hn] at e
  have : 0 < (1 / θ) ^ (1 / θ) * (1 / θ + H) ^ (-(1 / θ)) := by positivity
  linarith

lemma log_up {r : ℝ} (hr : 0 ≤ r) : r ^ 2 / (2 * (1 + r)) ≤ r - log (1 + r) := by
  have := nonneg_of_deriv (f := fun r => r - log (1 + r) - r ^ 2 / (2 * (1 + r)))
    (f' := fun r => r ^ 2 / (2 * (1 + r) ^ 2)) (T := r) (t := r) (by simp) (fun t ht => ?_)
    (fun t ht => by have := ht.1; positivity) ⟨hr, le_rfl⟩
  · linarith
  · have h1 : 0 < 1 + t := by linarith [ht.1]
    refine HasDerivAt.hasDerivWithinAt ?_
    refine (((hasDerivAt_id' t).fun_sub (((hasDerivAt_id' t).const_add 1).log h1.ne')).fun_sub
      ((hasDerivAt_pow 2 t).fun_div (((hasDerivAt_id' t).const_add 1).const_mul 2) (by positivity))).congr_deriv ?_
    push_cast; field_simp; ring

lemma log_down {r : ℝ} (hr : 0 ≤ r) (h1 : r < 1) : r ^ 2 / 2 ≤ -r - log (1 - r) := by
  have := nonneg_of_deriv (f := fun r => -r - log (1 - r) - r ^ 2 / 2)
    (f' := fun r => r ^ 2 / (1 - r)) (T := r) (t := r) (by simp) (fun t ht => ?_)
    (fun t ht => by have := ht.2; exact div_nonneg (sq_nonneg _) (by linarith)) ⟨hr, le_rfl⟩
  · linarith
  · have h1 : 0 < 1 - t := by linarith [ht.2]
    refine HasDerivAt.hasDerivWithinAt ?_
    refine (((hasDerivAt_id' t).fun_neg.fun_sub (((hasDerivAt_id' t).const_sub 1).log h1.ne')).fun_sub
      ((hasDerivAt_pow 2 t).div_const 2)).congr_deriv ?_
    push_cast; field_simp; ring

/-- A gamma frailty is further than `r` from 1 with a chance of at most `2 exp (-r² / (2 θ (1 + r)))`. -/
theorem gamma_strays {θ r : ℝ} (hθ : 0 < θ) (hr : 0 < r) (hr1 : r < 1) :
    (gammaLaw θ).real {u | r < |u - 1|} ≤ 2 * exp (-(r ^ 2 / (2 * θ * (1 + r)))) := by
  have := (gammaLaw_isFrailty hθ.le).prob
  set ν := 1 / θ with hν
  have ν0 : 0 < ν := by positivity
  have up : (gammaLaw θ).real {u | 1 + r ≤ u} ≤ exp (-(ν * (r ^ 2 / (2 * (1 + r))))) := by
    have p : 0 < ν + -(ν * r / (1 + r)) := by
      have : ν + -(ν * r / (1 + r)) = ν / (1 + r) := by field_simp; ring
      rw [this]; positivity
    have h := measure_ge_le_exp_mul_mgf (μ := gammaLaw θ) (X := fun u => u) (t := ν * r / (1 + r)) (1 + r)
      (by positivity) ((gamma_transform_integrable hθ p).congr (ae_of_all _ fun u => by simp only; ring_nf))
    refine h.trans ?_
    have e : mgf (fun u => u) (gammaLaw θ) (ν * r / (1 + r)) = (1 + r) ^ ν := by
      rw [mgf, ← integral_congr_ae (ae_of_all _ fun u => show exp (-(u * -(ν * r / (1 + r)))) = _ by ring_nf),
        gamma_transform hθ p, ← hν]
      have : ν + -(ν * r / (1 + r)) = ν / (1 + r) := by field_simp; ring
      rw [this, rpow_neg (by positivity), div_rpow ν0.le (by positivity)]
      have := rpow_pos_of_pos ν0 ν
      field_simp
    rw [e, rpow_def_of_pos (by positivity), ← exp_add]
    refine exp_le_exp.mpr ?_
    have e2 : -(ν * r / (1 + r)) * (1 + r) = -(ν * r) := by field_simp
    have := mul_le_mul_of_nonneg_left (log_up hr.le) ν0.le
    rw [e2]; linarith
  have dn : (gammaLaw θ).real {u | u ≤ 1 - r} ≤ exp (-(ν * (r ^ 2 / 2))) := by
    have r2 : 0 < 1 - r := by linarith
    have p : 0 < ν + ν * r / (1 - r) := by positivity
    have h := measure_le_le_exp_mul_mgf (μ := gammaLaw θ) (X := fun u => u) (t := -(ν * r / (1 - r))) (1 - r)
      (neg_nonpos.mpr (by positivity))
      ((gamma_transform_integrable hθ p).congr (ae_of_all _ fun u => by simp only; ring_nf))
    refine h.trans ?_
    have e : mgf (fun u => u) (gammaLaw θ) (-(ν * r / (1 - r))) = (1 - r) ^ ν := by
      rw [mgf, ← integral_congr_ae (ae_of_all _ fun u => show exp (-(u * (ν * r / (1 - r)))) = _ by ring_nf),
        gamma_transform hθ p, ← hν]
      have : ν + ν * r / (1 - r) = ν / (1 - r) := by field_simp; ring
      rw [this, rpow_neg (by positivity), div_rpow ν0.le r2.le]
      have := rpow_pos_of_pos ν0 ν
      have := rpow_pos_of_pos r2 ν
      field_simp
    rw [e, rpow_def_of_pos r2, ← exp_add]
    refine exp_le_exp.mpr ?_
    have e2 : -(-(ν * r / (1 - r))) * (1 - r) = ν * r := by field_simp
    have := mul_le_mul_of_nonneg_left (log_down hr.le hr1) ν0.le
    rw [e2]; linarith
  have sub : {u : ℝ | r < |u - 1|} ⊆ {u | 1 + r ≤ u} ∪ {u | u ≤ 1 - r} := by
    intro u hu
    rcases lt_abs.mp (show r < |u - 1| from hu) with h | h
    · left; simp only [mem_ofPred_eq]; linarith
    · right; simp only [mem_ofPred_eq]; linarith
  refine (measureReal_mono sub).trans ((measureReal_union_le _ _).trans ?_)
  have e1 : ν * (r ^ 2 / (2 * (1 + r))) = r ^ 2 / (2 * θ * (1 + r)) := by rw [hν]; field_simp
  have e2 : exp (-(ν * (r ^ 2 / 2))) ≤ exp (-(ν * (r ^ 2 / (2 * (1 + r))))) := by gcongr; linarith
  rw [e1] at up e2
  linarith

/-! ## The inverse Gaussian -/

lemma invGauss_raw {θ : ℝ} (hθ : 0 ≤ θ) (D : ℕ) : Integrable (fun u => u ^ D) (invGaussLaw θ) ∧
    ∫ u, u ^ D ∂(invGaussLaw θ) = (Q D).eval (θ / 2) := by
  refine raw_of_limit (invGaussLaw_isFrailty hθ) D ?_
  have hc : ContinuousAt (fun H : ℝ => exp (-(2 * H / (1 + √(1 + 2 * θ * H)))) * (√(1 + 2 * θ * H) ^ D)⁻¹ *
      (Q D).eval (θ / (2 * √(1 + 2 * θ * H)))) 0 := by
    have s : ContinuousAt (fun H : ℝ => √(1 + 2 * θ * H)) 0 := by fun_prop
    refine ContinuousAt.mul (ContinuousAt.mul ?_ ?_) ?_
    · exact (((continuousAt_const.mul continuousAt_id).div (continuousAt_const.add s) (by simp)).neg).rexp
    · exact (s.pow D).inv₀ (by simp)
    · exact (Q D).continuous.continuousAt.comp (continuousAt_const.div (continuousAt_const.mul s)
        (mul_ne_zero two_ne_zero (by simp)))
  have := hc.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
  simp only [mul_zero, zero_div, neg_zero, exp_zero, add_zero, sqrt_one, one_pow, inv_one, mul_one, one_mul] at this
  exact this.congr' (by filter_upwards [self_mem_nhdsWithin] with H hH using (mass_invGauss hθ D hH).symm)

/-- The central moments of the inverse Gaussian: `3 θ²` and `3 θ² + 15 θ³`. -/
theorem invGauss_around {θ : ℝ} (hθ : 0 ≤ θ) :
    Around (invGaussLaw θ) 1 θ (3 * θ ^ 2) (3 * θ ^ 2 + 15 * θ ^ 3) := by
  have := (invGaussLaw_isFrailty hθ).prob
  have i := fun D => (invGauss_raw hθ D).1
  refine ⟨this, around_int i, ?_, ?_, ?_, ?_⟩ <;>
  · rw [around_eq i]
    simp only [(invGauss_raw hθ _).2, Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty]
    norm_num [Nat.choose, Q]
    try ring

/-! ## The normal law of `log u` -/

lemma normal_pow_integrable (k : ℕ) : Integrable (fun z : ℝ => z ^ k) (gaussianReal 0 1) := by
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp
  · have := (memLp_id_gaussianReal (μ := 0) (v := 1) k).integrable_norm_pow hk.ne'
    refine (integrable_norm_iff (by fun_prop)).mp (this.congr (ae_of_all _ fun z => ?_))
    simp

lemma normal_step (k : ℕ) : ∫ z, z ^ (k + 2) ∂(gaussianReal 0 1) = (k + 1) * ∫ z, z ^ k ∂(gaussianReal 0 1) := by
  have h1 : (1 : ℝ≥0) ≠ 0 := one_ne_zero
  have dp (z : ℝ) : HasDerivAt (gaussianPDFReal 0 1) (-(z * gaussianPDFReal 0 1 z)) z := by
    have : gaussianPDFReal 0 1 = fun z => (√(2 * π * 1))⁻¹ * exp (-(z - 0) ^ 2 / (2 * 1)) := by
      ext z; simp [gaussianPDFReal]
    rw [this]
    refine ((((hasDerivAt_id' z).sub_const 0).fun_pow 2).fun_neg.div_const (2 * 1)).exp.const_mul _ |>.congr_deriv ?_
    push_cast; ring
  have ip (k : ℕ) : Integrable fun z => z ^ k * gaussianPDFReal 0 1 z := by
    have := normal_pow_integrable k
    rw [gaussianReal_of_var_ne_zero _ h1, integrable_withDensity_iff_integrable_smul'
      (measurable_gaussianPDF _ _) (ae_of_all _ fun _ => gaussianPDF_lt_top)] at this
    refine this.congr (ae_of_all _ fun z => ?_)
    simp [toReal_gaussianPDF, mul_comm]
  have parts := integral_mul_deriv_eq_deriv_mul_of_integrable (u := fun z : ℝ => z ^ (k + 1))
    (u' := fun z => ((k : ℝ) + 1) * z ^ k) (v := gaussianPDFReal 0 1) (v' := fun z => -(z * gaussianPDFReal 0 1 z))
    (fun z _ => by simpa using hasDerivAt_pow (k + 1) z) (fun z _ => dp z)
    ((ip (k + 2)).neg.congr (ae_of_all _ fun z => by simp [pow_succ]; ring))
    (((ip k).const_mul (k + 1)).congr (ae_of_all _ fun z => by simp [mul_assoc])) (ip (k + 1))
  rw [integral_gaussianReal_eq_integral_smul h1, integral_gaussianReal_eq_integral_smul h1]
  have e1 : ∫ z, gaussianPDFReal 0 1 z • z ^ (k + 2) = -∫ z, z ^ (k + 1) * -(z * gaussianPDFReal 0 1 z) := by
    rw [← integral_neg]; refine integral_congr_ae (ae_of_all _ fun z => ?_); simp [pow_succ]; ring
  rw [e1, parts, neg_neg, ← integral_const_mul]
  refine integral_congr_ae (ae_of_all _ fun z => ?_)
  simp; ring

lemma normal_scaled {θ : ℝ} (hθ : 0 ≤ θ) (k : ℕ) : Integrable (fun w : ℝ => w ^ k) (gaussianReal 0 θ.toNNReal) ∧
    ∫ w, w ^ k ∂(gaussianReal 0 θ.toNNReal) = √θ ^ k * ∫ z, z ^ k ∂(gaussianReal 0 1) := by
  have h : gaussianReal 0 θ.toNNReal = (gaussianReal 0 1).map (√θ * ·) := by
    rw [gaussianReal_map_const_mul]; congr 1
    · simp
    · ext; simp [sq_sqrt hθ, hθ]
  rw [h]
  constructor
  · rw [integrable_map_measure (by fun_prop) (by fun_prop)]
    refine ((normal_pow_integrable k).const_mul (√θ ^ k)).congr (ae_of_all _ fun z => ?_)
    simp [mul_pow]
  · rw [integral_map (by fun_prop) (by fun_prop), ← integral_const_mul]
    simp only [mul_pow]

lemma normal_zero : ∫ z, z ^ 0 ∂(gaussianReal 0 1) = 1 := by simp

lemma normal_one : ∫ z, z ^ 1 ∂(gaussianReal 0 1) = 0 := by simp

/-- The central moments of the normal law: 0 and `3 θ²`. -/
theorem normal_around {θ : ℝ} (hθ : 0 ≤ θ) : Around (gaussianReal 0 θ.toNNReal) 0 θ 0 (3 * θ ^ 2) := by
  have s2 := sq_sqrt hθ
  refine ⟨inferInstance, fun k => by simpa using (normal_scaled hθ k).1, ?_, ?_, ?_, ?_⟩ <;>
    simp only [sub_zero] <;> rw [(normal_scaled hθ _).2]
  · rw [normal_one, mul_zero]
  · rw [normal_step 0, normal_zero, s2]; norm_num
  · rw [normal_step 1, normal_one]; simp
  · rw [normal_step 2, normal_step 0, normal_zero, show √θ ^ 4 = (√θ ^ 2) ^ 2 by ring, s2]; push_cast; ring

/-- The eighth moment of the normal law. -/
theorem normal_eighth {θ : ℝ} (hθ : 0 ≤ θ) : ∫ w, (w - 0) ^ 8 ∂(gaussianReal 0 θ.toNNReal) = 105 * θ ^ 4 := by
  simp only [sub_zero]
  rw [(normal_scaled hθ _).2, normal_step 6, normal_step 4, normal_step 2, normal_step 0, normal_zero,
    show √θ ^ 8 = (√θ ^ 2) ^ 4 by ring, sq_sqrt hθ]
  push_cast; ring

/-- A normal variable is further than `r` from its mean with a chance of at most `2 exp (-r² / 2 θ)`. -/
theorem normal_strays {θ r : ℝ} (hθ : 0 < θ) (hr : 0 < r) :
    (gaussianReal 0 θ.toNNReal).real {w | r < |w - 0|} ≤ 2 * exp (-(r ^ 2 / (2 * θ))) := by
  have e (t : ℝ) : mgf (fun w => w) (gaussianReal 0 θ.toNNReal) t = exp (θ * t ^ 2 / 2) := by
    have := congrFun (mgf_id_gaussianReal (μ := 0) (v := θ.toNNReal)) t
    simp only [zero_mul, zero_add, Real.coe_toNNReal θ hθ.le] at this
    exact this
  have up := measure_ge_le_exp_mul_mgf (μ := gaussianReal 0 θ.toNNReal) (X := fun w => w) (t := r / θ) r
    (by positivity) (integrable_exp_mul_gaussianReal _)
  have dn := measure_le_le_exp_mul_mgf (μ := gaussianReal 0 θ.toNNReal) (X := fun w => w) (t := -(r / θ)) (-r)
    (neg_nonpos.mpr (by positivity)) (integrable_exp_mul_gaussianReal _)
  rw [e, ← exp_add] at up dn
  have e1 : -(r / θ) * r + θ * (r / θ) ^ 2 / 2 = -(r ^ 2 / (2 * θ)) := by field_simp; ring
  have e2 : -(-(r / θ)) * -r + θ * (-(r / θ)) ^ 2 / 2 = -(r ^ 2 / (2 * θ)) := by field_simp; ring
  rw [e1] at up; rw [e2] at dn
  have sub : {w : ℝ | r < |w - 0|} ⊆ {w | r ≤ w} ∪ {w | w ≤ -r} := by
    intro w hw
    simp only [mem_ofPred_eq, sub_zero] at hw
    rcases lt_abs.mp hw with h | h
    · left; exact h.le
    · right; simp only [mem_ofPred_eq]; linarith
  refine (measureReal_mono sub).trans ((measureReal_union_le _ _).trans ?_)
  linarith

#print axioms gamma_around
#print axioms gamma_eighth
#print axioms gamma_strays
#print axioms invGauss_around
#print axioms normal_around
#print axioms normal_eighth
#print axioms normal_strays

end Surpyval.FrailtyCentral
