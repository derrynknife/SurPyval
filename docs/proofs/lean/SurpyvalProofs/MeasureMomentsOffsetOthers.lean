import SurpyvalProofs.MeasureMomentsOffset
import Mathlib.Probability.Distributions.Gaussian.Real

/-!
# Fitting the moments with an offset: the Gamma and the LogNormal

Theorem 5 of `docs/proofs/other_measures.rst` for the Gamma and the LogNormal, whose `g_0` is 0. The LogLogistic is not here.

The laws are Mathlib's Gamma with the shape `a` and the rate `b`, moved by `γ` (`gammaAt`), and that of `γ + exp z` for a Normal `z` with the mean `μ` and the standard deviation `σ` (`logNormalAt`). Their
skewness is `2 / √a` (`gamma_numbers`), and `r ^ 3 + 3 r` with `r = √(exp (σ ^ 2) - 1)`, which is the page's `(exp (σ ^ 2) + 2) √(exp (σ ^ 2) - 1)` (`logNormal_numbers`). So each is solved by a formula:

* `gamma_three_moments`, `gamma_of_ages`: exactly one solution if `g > 0`, with the offset `m - 2 √v / g`, and none otherwise.
* `logNormal_three_moments`, `logNormal_of_ages`: the same, with the offset `m - √v / r` for the one `r > 0` with `r ^ 3 + 3 r = g`.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureMomentsOffset

open MeasureOffsetMomentsSkew MeasureOffsetMomentsTurns

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## A law that is moved -/

/-- The numbers of a law by its first three moments, moved by `γ`. -/
lemma moved_numbers {μ : Measure ℝ} [IsProbabilityMeasure μ] (i : Integrable (fun x : ℝ => x ^ 3) μ) {m₁ m₂ m₃ : ℝ} (h1 : ∫ x, x ^ 1 ∂μ = m₁) (h2 : ∫ x, x ^ 2 ∂μ = m₂)
    (h3 : ∫ x, x ^ 3 ∂μ = m₃) (γ : ℝ) : HasNumbers (μ.map fun x => γ + x) (γ + m₁) (m₂ - m₁ ^ 2) (skewBy m₁ m₂ m₃) := by
  have i2 := lower_moment (show 2 ≤ 3 by norm_num) i
  have i1 : Integrable (fun x : ℝ => x) μ := by simpa using lower_moment (show 1 ≤ 3 by norm_num) i
  have n1 : meanOf μ = m₁ := by rw [meanOf, ← h1]; simp
  have n2 : varOf μ = m₂ - m₁ ^ 2 := by rw [var_by_moments i2, h2, n1]
  have e1 : meanOf (μ.map fun x => γ + x) = γ + m₁ := by
    rw [meanOf, integral_map (by fun_prop) (by fun_prop), integral_add (integrable_const γ) i1, ← n1]; simp [meanOf]
  have mv : ∀ k : ℕ, ∫ x, (x - meanOf (μ.map fun x => γ + x)) ^ k ∂(μ.map fun x => γ + x) = ∫ x, (x - meanOf μ) ^ k ∂μ := fun k => by
    rw [integral_map (by fun_prop) (by fun_prop), e1, n1]
    exact integral_congr_ae (Eventually.of_forall fun x => by simp only; ring)
  have e2 : varOf (μ.map fun x => γ + x) = m₂ - m₁ ^ 2 := (mv 2).trans n2
  refine ⟨e1, e2, ?_⟩
  rw [skewOf, mv 3, e2, third_by_moments i, h2, h3, n1, skewBy]

/-! ## The Gamma -/

/-- The Gamma with the shape `a` and the rate `b`, and the offset `γ`. -/
noncomputable def gammaAt (γ a b : ℝ) : Measure ℝ := (gammaMeasure a b).map fun x => γ + x

lemma gamma_moment {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (k : ℕ) : ∫ x, x ^ k ∂gammaMeasure a b = Gamma (a + k) / Gamma a / b ^ k ∧ Integrable (fun x : ℝ => x ^ k) (gammaMeasure a b) := by
  have G0 := Gamma_pos_of_pos ha
  have Gk : 0 < Gamma (a + k) := Gamma_pos_of_pos (by positivity)
  have e : ∫ x, x ^ k ∂gammaMeasure a b = Gamma (a + k) / Gamma a / b ^ k := by
    rw [gammaMeasure, integral_withDensity_eq_integral_toReal_smul (show Measurable (gammaPDF a b) from (measurable_gammaPDFReal a b).ennreal_ofReal) (Eventually.of_forall fun x => ENNReal.ofReal_lt_top)]
    have z : ∀ x : ℝ, (gammaPDF a b x).toReal • x ^ k = (Ici (0 : ℝ)).indicator (fun x => b ^ a / Gamma a * (x ^ (a - 1) * exp (-(b * x)) * x ^ k)) x := fun x => by
      rw [gammaPDF, ENNReal.toReal_ofReal (gammaPDFReal_nonneg ha hb x), gammaPDFReal, smul_eq_mul]
      by_cases h : 0 ≤ x
      · rw [ite_eq_left h, indicator_of_mem (mem_Ici.mpr h)]; ring
      · rw [ite_eq_right h, indicator_of_notMem (by simpa using h), zero_mul]
    rw [integral_congr_ae (Eventually.of_forall z), integral_indicator measurableSet_Ici, integral_Ici_eq_integral_Ioi, integral_const_mul,
      setIntegral_congr_fun (g := fun x : ℝ => x ^ (a + k - 1) * exp (-(b * x))) measurableSet_Ioi fun x hx => by
        have hx : 0 < x := hx
        simp only; rw [show a + k - 1 = a - 1 + k by ring, rpow_add hx, rpow_natCast]; ring]
    rw [integral_rpow_mul_exp_neg_mul_Ioi (by positivity) hb, one_div, inv_rpow hb.le, rpow_add hb, rpow_natCast]
    have := rpow_pos_of_pos hb a
    field_simp
  refine ⟨e, ?_⟩
  by_contra q
  rw [integral_undef q] at e
  have : 0 < Gamma (a + k) / Gamma a / b ^ k := by positivity
  exact this.ne e

/-- The mean is `γ + a / b`, the variance `a / b ^ 2` and the skewness `2 / √a`. -/
theorem gamma_numbers (γ : ℝ) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : HasNumbers (gammaAt γ a b) (γ + a / b) (a / b ^ 2) (2 / √a) := by
  have := isProbabilityMeasure_gammaMeasure ha hb
  have G0 := (Gamma_pos_of_pos ha).ne'
  have g1 : Gamma (a + 1) = a * Gamma a := Gamma_add_one ha.ne'
  have g2 : Gamma (a + 2) = (a + 1) * (a * Gamma a) := by rw [← g1, ← Gamma_add_one (by positivity)]; ring_nf
  have g3 : Gamma (a + 3) = (a + 2) * ((a + 1) * (a * Gamma a)) := by rw [← g2, ← Gamma_add_one (by positivity)]; ring_nf
  have h := moved_numbers (gamma_moment ha hb 3).2 (gamma_moment ha hb 1).1 (gamma_moment ha hb 2).1 (gamma_moment ha hb 3).1 γ
  push_cast at h
  rw [g1, g2, g3] at h
  have e1 : a * Gamma a / Gamma a / b ^ 1 = a / b := by field_simp
  have e2 : (a + 1) * (a * Gamma a) / Gamma a / b ^ 2 = (a + 1) * a / b ^ 2 := by field_simp
  have e3 : (a + 2) * ((a + 1) * (a * Gamma a)) / Gamma a / b ^ 3 = (a + 2) * (a + 1) * a / b ^ 3 := by field_simp
  have ev : (a + 1) * a / b ^ 2 - (a / b) ^ 2 = a / b ^ 2 := by field_simp; ring
  have s0 := sqrt_pos.mpr ha
  rw [e1, e2, e3, skewBy, ev, sqrt_div' _ (by positivity), sqrt_sq hb.le,
    show (a + 2) * (a + 1) * a / b ^ 3 - 3 * (a / b) * ((a + 1) * a / b ^ 2) + 2 * (a / b) ^ 3 = 2 * a / b ^ 3 by field_simp; ring, div_pow,
    div_div_div_cancel_right₀ (by positivity), show √a ^ 3 = a * √a by rw [pow_succ, sq_sqrt ha.le], mul_comm 2 a, mul_div_mul_left _ _ ha.ne'] at h
  exact h

/-- **Theorem 5 for the Gamma**: the three numbers have a solution just if `g > 0`, and it is given by a formula. -/
theorem gamma_three_moments {m v g : ℝ} (hv : 0 < v) {γ a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    HasNumbers (gammaAt γ a b) m v g ↔ 0 < g ∧ γ = m - 2 * √v / g ∧ a = 4 / g ^ 2 ∧ b = 2 / (g * √v) := by
  obtain ⟨e1, e2, e3⟩ := gamma_numbers γ ha hb
  have s0 := sqrt_pos.mpr hv
  have sq := sq_sqrt hv.le
  rw [HasNumbers, e1, e2, e3]
  constructor
  · rintro ⟨h1, h2, rfl⟩
    have a0 := sqrt_pos.mpr ha
    have aq := sq_sqrt ha.le
    have k : √v = √a / b := by rw [← h2, sqrt_div' _ (by positivity), sqrt_sq hb.le]
    refine ⟨by positivity, ?_, ?_, ?_⟩
    · rw [k, ← h1]; field_simp; rw [aq]; ring
    · rw [div_pow, aq]; field_simp; norm_num
    · rw [k]; field_simp
  · rintro ⟨g0, rfl, rfl, rfl⟩
    refine ⟨by field_simp; ring, by field_simp; rw [sq]; ring, ?_⟩
    rw [sqrt_div' _ (by positivity), sqrt_sq g0.le, show √(4 : ℝ) = 2 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, sqrt_sq (by norm_num)]]; field_simp

/-! ## The LogNormal -/

/-- The LogNormal with the mean `μ` and the standard deviation `σ` of the log, and the offset `γ`. -/
noncomputable def logNormalAt (γ μ σ : ℝ) : Measure ℝ := ((gaussianReal μ (σ ^ 2).toNNReal).map exp).map fun x => γ + x

lemma logNormal_moment (μ σ : ℝ) (k : ℕ) : ∫ x, x ^ k ∂(gaussianReal μ (σ ^ 2).toNNReal).map exp = exp (k * μ + k ^ 2 * σ ^ 2 / 2) ∧
    Integrable (fun x : ℝ => x ^ k) ((gaussianReal μ (σ ^ 2).toNNReal).map exp) := by
  have e : ∀ z : ℝ, exp z ^ k = exp (k * z) := fun z => (exp_natCast_mul k z).symm
  constructor
  · rw [integral_map (by fun_prop) (by fun_prop)]
    simp only [e]
    have := congrFun (mgf_fun_id_gaussianReal (μ := μ) (v := (σ ^ 2).toNNReal)) k
    rw [mgf, Real.coe_toNNReal _ (sq_nonneg σ)] at this
    rw [this]; congr 1; ring
  · rw [integrable_map_measure (by fun_prop) (by fun_prop)]
    exact (integrable_exp_mul_gaussianReal (k : ℝ)).congr (Eventually.of_forall fun z => (e z).symm)

/-- With `r = √(exp (σ ^ 2) - 1)` the mean is `γ + exp μ √(1 + r ^ 2)`, the variance `exp (2 μ) (1 + r ^ 2) r ^ 2` and the skewness `r ^ 3 + 3 r`. -/
theorem logNormal_numbers (γ μ : ℝ) {σ r : ℝ} (hr : 0 < r) (e : exp (σ ^ 2) = 1 + r ^ 2) :
    HasNumbers (logNormalAt γ μ σ) (γ + exp μ * √(1 + r ^ 2)) ((exp μ * √(1 + r ^ 2) * r) ^ 2) (r ^ 3 + 3 * r) := by
  have : IsProbabilityMeasure ((gaussianReal μ (σ ^ 2).toNNReal).map exp) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).mpr inferInstance
  set q := √(1 + r ^ 2) with hq
  have q0 : 0 < q := sqrt_pos.mpr (by positivity)
  have q2 : q ^ 2 = 1 + r ^ 2 := sq_sqrt (by positivity)
  have eq : exp (σ ^ 2 / 2) = q := by rw [hq, ← e, sqrt_eq_rpow, ← exp_mul]; congr 1; ring
  have p0 := exp_pos μ
  have m : ∀ k : ℕ, ∫ x, x ^ k ∂(gaussianReal μ (σ ^ 2).toNNReal).map exp = exp μ ^ k * q ^ (k ^ 2) := fun k => by
    rw [(logNormal_moment μ σ k).1, exp_add, ← exp_natCast_mul, ← eq, ← exp_natCast_mul]; push_cast; congr 2; ring
  have h := moved_numbers (logNormal_moment μ σ 3).2 (m 1) (m 2) (m 3) γ
  have ev : exp μ ^ 2 * q ^ 2 ^ 2 - (exp μ ^ 1 * q ^ 1 ^ 2) ^ 2 = (exp μ * q * r) ^ 2 := by
    rw [show exp μ ^ 2 * q ^ 2 ^ 2 - (exp μ ^ 1 * q ^ 1 ^ 2) ^ 2 = exp μ ^ 2 * q ^ 2 * (q ^ 2 - 1) by ring, show q ^ 2 - 1 = r ^ 2 by rw [q2]; ring]; ring
  have ec : exp μ ^ 3 * q ^ 3 ^ 2 - 3 * (exp μ ^ 1 * q ^ 1 ^ 2) * (exp μ ^ 2 * q ^ 2 ^ 2) + 2 * (exp μ ^ 1 * q ^ 1 ^ 2) ^ 3 = (exp μ * q * r) ^ 3 * (r ^ 3 + 3 * r) := by
    have : exp μ ^ 3 * q ^ 3 ^ 2 - 3 * (exp μ ^ 1 * q ^ 1 ^ 2) * (exp μ ^ 2 * q ^ 2 ^ 2) + 2 * (exp μ ^ 1 * q ^ 1 ^ 2) ^ 3 = exp μ ^ 3 * q ^ 3 * ((q ^ 2) ^ 3 - 3 * q ^ 2 + 2) := by ring
    rw [this, q2]; ring
  rw [skewBy, ev, ec, sqrt_sq (by positivity), mul_div_cancel_left₀ _ (by positivity), pow_one, one_pow, pow_one] at h
  exact h

/-- `r ^ 3 + 3 r` takes each value above 0 once. -/
lemma one_cubic_root {g : ℝ} (hg : 0 < g) : ∃! r : ℝ, 0 < r ∧ r ^ 3 + 3 * r = g := by
  obtain ⟨r, hr, e⟩ := intermediate_value_Icc hg.le (f := fun r : ℝ => r ^ 3 + 3 * r) (by fun_prop) (show g ∈ Icc _ _ from ⟨by norm_num; exact hg.le, by have := pow_pos hg 3; change g ≤ g ^ 3 + 3 * g; linarith⟩)
  have e : r ^ 3 + 3 * r = g := e
  have r0 : 0 < r := lt_of_le_of_ne hr.1 fun q => by rw [← q] at e; norm_num at e; exact hg.ne e
  refine ⟨r, ⟨r0, e⟩, fun r' ⟨h1, h2⟩ => ?_⟩
  have : (r' - r) * (r' ^ 2 + r' * r + r ^ 2 + 3) = 0 := by linarith
  rcases mul_eq_zero.mp this with q | q
  · linarith
  · have := mul_pos h1 r0; nlinarith

/-- **Theorem 5 for the LogNormal**: the three numbers have a solution just if `g > 0`, and it is given by a formula in the one `r > 0` with `r ^ 3 + 3 r = g`. -/
theorem logNormal_three_moments {m v g : ℝ} (hv : 0 < v) {γ μ σ : ℝ} (hσ : 0 < σ) :
    HasNumbers (logNormalAt γ μ σ) m v g ↔ ∃ r, 0 < r ∧ r ^ 3 + 3 * r = g ∧ γ = m - √v / r ∧ μ = log (√v / (√(1 + r ^ 2) * r)) ∧ σ = √(log (1 + r ^ 2)) := by
  have s0 := sqrt_pos.mpr hv
  constructor
  · intro h
    have w : 1 < exp (σ ^ 2) := one_lt_exp_iff.mpr (by positivity)
    have r0 : 0 < √(exp (σ ^ 2) - 1) := sqrt_pos.mpr (by linarith)
    have e : exp (σ ^ 2) = 1 + √(exp (σ ^ 2) - 1) ^ 2 := by rw [sq_sqrt (by linarith)]; ring
    obtain ⟨e1, e2, e3⟩ := logNormal_numbers γ μ r0 e
    obtain ⟨h1, h2, h3⟩ := h
    generalize √(exp (σ ^ 2) - 1) = r at r0 e e1 e2 e3
    have q0 : 0 < √(1 + r ^ 2) := sqrt_pos.mpr (by positivity)
    have k : √v = exp μ * √(1 + r ^ 2) * r := by rw [← h2, e2, sqrt_sq (by positivity)]
    refine ⟨r, r0, e3.symm.trans h3, ?_, ?_, ?_⟩
    · rw [k, ← h1, e1]; field_simp; ring
    · rw [k, show exp μ * √(1 + r ^ 2) * r / (√(1 + r ^ 2) * r) = exp μ by field_simp, log_exp]
    · rw [← e, log_exp, sqrt_sq hσ.le]
  · rintro ⟨r, r0, rfl, rfl, rfl, rfl⟩
    have q0 : 0 < √(1 + r ^ 2) := sqrt_pos.mpr (by positivity)
    have e : exp (√(log (1 + r ^ 2)) ^ 2) = 1 + r ^ 2 := by
      rw [sq_sqrt (log_nonneg (by nlinarith [sq_nonneg r])), exp_log (by positivity)]
    have h := logNormal_numbers (m - √v / r) (log (√v / (√(1 + r ^ 2) * r))) r0 e
    rw [exp_log (by positivity), show √v / (√(1 + r ^ 2) * r) * √(1 + r ^ 2) = √v / r by field_simp, sub_add_cancel, div_mul_cancel₀ _ r0.ne', sq_sqrt hv.le] at h
    exact h

/-! ## The ages of a sample -/

section Sample

variable {ι : Type*} [Fintype ι] [Nonempty ι] (D : CountedAges ι)

/-- **The Gamma and the ages**: exactly one has their mean, variance and skewness if the skewness is above 0, and none otherwise; and there is one that starts before the first failure just if the skewness
is above 0 and `m - 2 √v / g` is below the first age. -/
theorem gamma_of_ages (h : D.NotOne) : (0 < D.skew → ∃! p : ℝ × ℝ × ℝ, 0 < p.2.1 ∧ 0 < p.2.2 ∧ D.SameThree (gammaAt p.1 p.2.1 p.2.2)) ∧
    (D.skew ≤ 0 → ¬∃ γ a b, 0 < a ∧ 0 < b ∧ D.SameThree (gammaAt γ a b)) ∧
    ((∃ γ a b, 0 < a ∧ 0 < b ∧ γ < D.first ∧ D.SameThree (gammaAt γ a b)) ↔ 0 < D.skew ∧ D.mean - 2 * √D.var / D.skew < D.first) := by
  have hv := (ages_var_pos D).mpr h
  have s0 := sqrt_pos.mpr hv
  refine ⟨fun g0 => ?_, ?_, ?_, ?_⟩
  · have a0 : 0 < 4 / D.skew ^ 2 := by positivity
    have b0 : 0 < 2 / (D.skew * √D.var) := by positivity
    refine ⟨(D.mean - 2 * √D.var / D.skew, 4 / D.skew ^ 2, 2 / (D.skew * √D.var)), ⟨a0, b0, (gamma_three_moments hv a0 b0).mpr ⟨g0, rfl, rfl, rfl⟩⟩, ?_⟩
    rintro ⟨γ, a, b⟩ ⟨ha, hb, q⟩
    obtain ⟨-, k1, k2, k3⟩ := (gamma_three_moments hv ha hb).mp q
    exact Prod.ext k1 (Prod.ext k2 k3)
  · rintro g0 ⟨γ, a, b, ha, hb, q⟩
    exact absurd ((gamma_three_moments hv ha hb).mp q).1 (not_lt.mpr g0)
  · rintro ⟨γ, a, b, ha, hb, l, q⟩
    obtain ⟨g0, rfl, -⟩ := (gamma_three_moments hv ha hb).mp q
    exact ⟨g0, l⟩
  · rintro ⟨g0, l⟩
    have a0 : 0 < 4 / D.skew ^ 2 := by positivity
    have b0 : 0 < 2 / (D.skew * √D.var) := by positivity
    exact ⟨_, _, _, a0, b0, l, (gamma_three_moments hv a0 b0).mpr ⟨g0, rfl, rfl, rfl⟩⟩

/-- **The LogNormal and the ages**, with the offset `m - √v / r` for the `r > 0` with `r ^ 3 + 3 r = g`. -/
theorem logNormal_of_ages (h : D.NotOne) : (0 < D.skew → ∃! p : ℝ × ℝ × ℝ, 0 < p.2.2 ∧ D.SameThree (logNormalAt p.1 p.2.1 p.2.2)) ∧
    (D.skew ≤ 0 → ¬∃ γ μ σ, 0 < σ ∧ D.SameThree (logNormalAt γ μ σ)) ∧
    ((∃ γ μ σ, 0 < σ ∧ γ < D.first ∧ D.SameThree (logNormalAt γ μ σ)) ↔ ∃ r, 0 < r ∧ r ^ 3 + 3 * r = D.skew ∧ D.mean - √D.var / r < D.first) := by
  have hv := (ages_var_pos D).mpr h
  have pos : ∀ r : ℝ, 0 < r → 0 < √(log (1 + r ^ 2)) := fun r hr => sqrt_pos.mpr (log_pos (by have := pow_pos hr 2; linarith))
  refine ⟨fun g0 => ?_, ?_, ?_, ?_⟩
  · obtain ⟨r, ⟨r0, e⟩, only⟩ := one_cubic_root g0
    refine ⟨(_, _, _), ⟨pos r r0, (logNormal_three_moments hv (pos r r0)).mpr ⟨r, r0, e, rfl, rfl, rfl⟩⟩, ?_⟩
    rintro ⟨γ, μ, σ⟩ ⟨hσ, q⟩
    obtain ⟨r', r0', e', k1, k2, k3⟩ := (logNormal_three_moments hv hσ).mp q
    obtain rfl := only r' ⟨r0', e'⟩
    exact Prod.ext k1 (Prod.ext k2 k3)
  · rintro g0 ⟨γ, μ, σ, hσ, q⟩
    obtain ⟨r, r0, e, -⟩ := (logNormal_three_moments hv hσ).mp q
    have := pow_pos r0 3
    linarith
  · rintro ⟨γ, μ, σ, hσ, l, q⟩
    obtain ⟨r, r0, e, rfl, -⟩ := (logNormal_three_moments hv hσ).mp q
    exact ⟨r, r0, e, l⟩
  · rintro ⟨r, r0, e, l⟩
    exact ⟨_, _, _, pos r r0, l, (logNormal_three_moments hv (pos r r0)).mpr ⟨r, r0, e, rfl, rfl, rfl⟩⟩

end Sample

end Surpyval.MeasureMomentsOffset

#print axioms Surpyval.MeasureMomentsOffset.gamma_of_ages
#print axioms Surpyval.MeasureMomentsOffset.logNormal_of_ages
