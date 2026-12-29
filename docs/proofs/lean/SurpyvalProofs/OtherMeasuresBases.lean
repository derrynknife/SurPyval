import SurpyvalProofs.OtherMeasuresPlans
import SurpyvalProofs.OtherMeasuresLeastTruth

/-!
# The laws of the families, as laws with a density

`docs/proofs/other_measures.rst`, Theorems 27 and 32 for the nine families: that the ages of independent units of a member have a density, which is what `OtherMeasuresPlans` asks of the law `base` of the `z`. For the seven families it is that of their `Law`;
the Exponential's and the Rayleigh's are those of `e ^ w` and of `√2 e ^ (w / 2)`, with `w` of the law of the smallest extreme value.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory
open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.OtherMeasuresSquaresFamilies Surpyval.OtherMeasuresTruth Surpyval.OtherMeasuresLeastTruth Surpyval.OtherMeasuresPivotLaw

namespace Surpyval.OtherMeasuresBases

/-- The standard law of a family, `Φ`. -/
noncomputable def baseOf (K : Law) : Measure ℝ := volume.withDensity fun w => ENNReal.ofReal (K.phi w)

lemma base_ac (K : Law) : baseOf K ≪ volume := withDensity_absolutelyContinuous _ _

lemma base_below (K : Law) (w : ℝ) : baseOf K (Iic w) = ENNReal.ofReal (K.F w) := by
  rw [baseOf, withDensity_apply _ measurableSet_Iic, ← ofReal_integral_eq_lintegral_ofReal K.integrable_phi.integrableOn (.of_forall fun w => (K.phi_pos w).le)]; rfl

instance base_prob (K : Law) : IsProbabilityMeasure (baseOf K) := ⟨by
  rw [baseOf, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ, ← ofReal_integral_eq_lintegral_ofReal K.integrable_phi (.of_forall fun w => (K.phi_pos w).le)]
  have : ∫ w, K.phi w = 1 := K.one
  rw [this, ENNReal.ofReal_one]⟩

/-- **A sample from the member** `(u, b)`. An age whose chance to be `y` or less is that of the member, `Φ ((y - u) / b)`, is `u + b z` with `z` of the standard law. -/
theorem member_law (K : Law) {u b : ℝ} (hb : 0 < b) {μ : Measure ℝ} [IsProbabilityMeasure μ] : (∀ y, μ.real (Iic y) = placed K (u, b) y) ↔ μ = (baseOf K).map fun z => u + b * z := by
  have m : Measurable fun z : ℝ => u + b * z := by fun_prop
  have pr : IsProbabilityMeasure ((baseOf K).map fun z => u + b * z) := (Measure.isProbabilityMeasure_map_iff m.aemeasurable).2 inferInstance
  have c : ∀ y, ((baseOf K).map fun z => u + b * z).real (Iic y) = placed K (u, b) y := fun y => by
    have e : (fun z => u + b * z) ⁻¹' Iic y = Iic ((y - u) / b) := by
      ext z; simp only [mem_preimage, mem_Iic, le_div_iff₀ hb]; constructor <;> intro h <;> linarith
    unfold Measure.real
    rw [Measure.map_apply m measurableSet_Iic, e, base_below, ENNReal.toReal_ofReal (K.F_nonneg _)]; rfl
  constructor
  · intro h
    refine Measure.eq_of_cdf _ _ (StieltjesFunction.ext fun y => ?_)
    rw [cdf_eq_real, cdf_eq_real, h, c]
  · rintro rfl; exact c

/-! ## The Exponential and the Rayleigh -/

/-- The law of `e ^ (a w + c)`, with `w` of the law of the smallest extreme value. -/
noncomputable def lifeBase (a c : ℝ) : Measure ℝ := (baseOf smallest).map fun w => exp (a * w + c)

lemma life_meas (a c : ℝ) : Measurable fun w : ℝ => exp (a * w + c) := by fun_prop

instance life_prob (a c : ℝ) : IsProbabilityMeasure (lifeBase a c) := (Measure.isProbabilityMeasure_map_iff (life_meas a c).aemeasurable).2 inferInstance

lemma life_above (a c : ℝ) : lifeBase a c (Iic 0) = 0 := by
  rw [lifeBase, Measure.map_apply (life_meas a c) measurableSet_Iic]
  have : (fun w => exp (a * w + c)) ⁻¹' Iic 0 = ∅ := by ext w; simp [exp_pos]
  rw [this, measure_empty]

lemma life_ac {a : ℝ} (ha : 0 < a) (c : ℝ) : lifeBase a c ≪ volume := by
  refine Measure.AbsolutelyContinuous.mk fun N hN h0 => ?_
  rw [lifeBase, Measure.map_apply (life_meas a c) hN]
  refine base_ac _ ?_
  have sub : (fun w => exp (a * w + c)) ⁻¹' N ⊆ (fun y => (log y - c) / a) '' (N ∩ Ioi 0) := fun w hw => by
    refine ⟨exp (a * w + c), ⟨hw, exp_pos _⟩, ?_⟩
    simp only [log_exp]; field_simp; ring
  refine measure_mono_null sub (addHaar_image_eq_zero_of_differentiableOn_of_addHaar_eq_zero volume (fun y hy => ?_) (measure_mono_null inter_subset_left h0))
  exact (((differentiableAt_log (ne_of_gt hy.2)).sub_const c).div_const a).differentiableWithinAt

lemma life_below {a : ℝ} (ha : 0 < a) (c : ℝ) {y : ℝ} (hy : 0 < y) : (lifeBase a c).real (Iic y) = 1 - exp (-exp ((log y - c) / a)) := by
  have e : (fun w => exp (a * w + c)) ⁻¹' Iic y = Iic ((log y - c) / a) := by
    ext w; simp only [mem_preimage, mem_Iic, le_div_iff₀ ha, ← le_log_iff_exp_le hy]; constructor <;> intro h <;> linarith
  unfold Measure.real
  rw [lifeBase, Measure.map_apply (life_meas a c) measurableSet_Iic, e, base_below, ENNReal.toReal_ofReal (smallest.F_nonneg _), smallest_F]

/-- **The Exponential**: `P(z ≤ y) = 1 - e ^ (-y)` for `y > 0`. -/
theorem exponential_base (y : ℝ) : (lifeBase 1 0).real (Iic y) = exponential y := by
  rcases le_or_gt y 0 with h | h
  · rw [exponential_from_zero.zero y h, measureReal_eq_zero_iff]; exact measure_mono_null (Iic_subset_Iic.2 h) (life_above _ _)
  · rw [life_below one_pos _ h, exponential, max_eq_left h.le, sub_zero, div_one, exp_log h]

/-- **The Rayleigh**: `P(z ≤ y) = 1 - e ^ (-y ^ 2 / 2)` for `y > 0`. -/
theorem rayleigh_base (y : ℝ) : (lifeBase (1 / 2) (log 2 / 2)).real (Iic y) = rayleigh y := by
  rcases le_or_gt y 0 with h | h
  · rw [rayleigh_from_zero.zero y h, measureReal_eq_zero_iff]; exact measure_mono_null (Iic_subset_Iic.2 h) (life_above _ _)
  · rw [life_below (by norm_num) _ h, rayleigh, max_eq_left h.le]
    have : exp ((log y - log 2 / 2) / (1 / 2)) = y ^ 2 / 2 := by
      rw [show (log y - log 2 / 2) / (1 / 2) = log (y ^ 2 / 2) by rw [log_div (by positivity) (by norm_num), log_pow]; push_cast; ring, exp_log (by positivity)]
    rw [this, neg_div]

/-- An age whose chance to be `y` or less is `Φ (y / b)` is `b z`, with `z` of the standard law. -/
theorem member_law_ray {base : Measure ℝ} [IsProbabilityMeasure base] {Φ : ℝ → ℝ} (hΦ : ∀ y, base.real (Iic y) = Φ y) {b : ℝ} (hb : 0 < b) {μ : Measure ℝ} [IsProbabilityMeasure μ] :
    (∀ y, μ.real (Iic y) = stretched Φ b y) ↔ μ = base.map fun z => 0 + b * z := by
  have m : Measurable fun z : ℝ => 0 + b * z := by fun_prop
  have pr : IsProbabilityMeasure (base.map fun z => 0 + b * z) := (Measure.isProbabilityMeasure_map_iff m.aemeasurable).2 inferInstance
  have c : ∀ y, (base.map fun z => 0 + b * z).real (Iic y) = stretched Φ b y := fun y => by
    have e : (fun z => 0 + b * z) ⁻¹' Iic y = Iic (y / b) := by
      ext z; simp only [mem_preimage, mem_Iic, le_div_iff₀ hb]; constructor <;> intro h <;> linarith
    rw [map_measureReal_apply m measurableSet_Iic, e, hΦ]; rfl
  constructor
  · intro h
    refine Measure.eq_of_cdf _ _ (StieltjesFunction.ext fun y => ?_)
    rw [cdf_eq_real, cdf_eq_real, h, c]
  · rintro rfl; exact c

end Surpyval.OtherMeasuresBases

#print axioms Surpyval.OtherMeasuresBases.member_law
#print axioms Surpyval.OtherMeasuresBases.member_law_ray
#print axioms Surpyval.OtherMeasuresBases.exponential_base
#print axioms Surpyval.OtherMeasuresBases.rayleigh_base
