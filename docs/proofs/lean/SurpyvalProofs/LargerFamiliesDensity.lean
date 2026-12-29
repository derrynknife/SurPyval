import SurpyvalProofs.LargerFamiliesOneAge

/-!
Fact 3 of larger_families.rst: how fast a log-concave density falls away from its highest value.
-/

open Real Set MeasureTheory

namespace Surpyval.LargerFamiliesDensity

/-- A density that is above 0 everywhere, with a concave log and the integral 1, whose highest value is at `t`. -/
structure Peaked (f : ℝ → ℝ) (t : ℝ) : Prop where
  pos : ∀ y, 0 < f y
  concave : ConcaveOn ℝ univ fun y => log (f y)
  integrable : Integrable f
  one : ∫ y, f y = 1
  top : ∀ y, f y ≤ f t

variable {f : ℝ → ℝ} {t : ℝ}

/-- The same of the ages reversed. -/
lemma Peaked.reversed (h : Peaked f t) : Peaked (fun y => f (-y)) (-t) where
  pos := fun y => h.pos _
  concave := by
    have := h.concave.comp_linearMap (-LinearMap.id : ℝ →ₗ[ℝ] ℝ)
    simpa [Function.comp_def] using this
  integrable := h.integrable.comp_neg
  one := by rw [integral_neg_eq_self f]; exact h.one
  top := fun y => by simpa using h.top (-y)

/-- Between `t` and `y` the log is above its chord. -/
lemma Peaked.above_chord (h : Peaked f t) {y : ℝ} (hy : t < y) {z : ℝ} (hz : z ∈ Icc t y) :
    f t * exp (-(log (f t / f y) / (y - t)) * (z - t)) ≤ f z := by
  have hd : 0 < y - t := by linarith
  have hc := h.concave.2 (mem_univ t) (mem_univ y)
    (show 0 ≤ (y - z) / (y - t) from div_nonneg (by linarith [hz.2]) hd.le)
    (show 0 ≤ (z - t) / (y - t) from div_nonneg (by linarith [hz.1]) hd.le) (by field_simp; ring)
  have e : (y - z) / (y - t) * t + (z - t) / (y - t) * y = z := by field_simp; ring
  simp only [smul_eq_mul, e] at hc
  rw [← exp_log (h.pos z), ← exp_log (h.pos t), ← exp_add, exp_le_exp, exp_log (h.pos t),
    log_div (h.pos t).ne' (h.pos y).ne']
  refine le_trans (le_of_eq ?_) hc
  field_simp; ring

/-- **Fact 3** of larger_families.rst, to the right: where `y - t = D > 2 / M`, with `M` the highest value, the density is at most
`M e^{-D M / 2}` and the chance past `y` at most `2 e^{-D M / 2}`. -/
theorem families_fall_right (h : Peaked f t) {y : ℝ} (hy : 2 / f t < y - t) :
    f y ≤ f t * exp (-((y - t) * f t / 2)) ∧ ∫ z in Ioi y, f z ≤ 2 * exp (-((y - t) * f t / 2)) := by
  set M := f t with hMdef
  have hM : 0 < M := h.pos t
  set D := y - t with hDdef
  have hD : 0 < D := lt_trans (by positivity) hy
  have hty : t < y := by linarith
  have hDM : 2 < D * M := by rwa [div_lt_iff₀ hM] at hy
  have hfy := h.pos y
  set L := log (M / f y) with hL
  have hL0 : 0 ≤ L := log_nonneg ((one_le_div hfy).2 (h.top y))
  have hfL : f y = M * exp (-L) := by
    rw [hL, ← log_inv, exp_log (by positivity), inv_div]; field_simp
  -- the chance between is at least that of the chord
  have part : ∫ z in Icc t y, f z ≤ 1 := by
    rw [← h.one]; exact setIntegral_le_integral h.integrable (.of_forall fun z => (h.pos z).le)
  have vol : volume.real (Icc t y) = D := by rw [Real.volume_real_Icc_of_le hty.le]
  -- first, `f y ≤ M / 2`
  have half : f y ≤ M / 2 := by
    by_contra! hgt
    have : ∫ _ in Icc t y, M / 2 ≤ ∫ z in Icc t y, f z := by
      refine setIntegral_mono_on (integrableOn_const (by simp)) h.integrable.integrableOn measurableSet_Icc fun z hz => ?_
      refine le_trans ?_ (h.above_chord hty hz)
      have hle : exp (-L) ≤ exp (-(L / D) * (z - t)) := by
        rw [exp_le_exp]
        have h1 : (z - t) / D ≤ 1 := (div_le_one hD).2 (by linarith [hz.2])
        have h2 : L / D * (z - t) = L * ((z - t) / D) := by ring
        have h3 := mul_le_mul_of_nonneg_left h1 hL0
        linarith
      have h4 := mul_le_mul_of_nonneg_left hle hM.le
      rw [← hfL] at h4
      exact hgt.le.trans h4
    rw [setIntegral_const, vol, smul_eq_mul] at this
    nlinarith
  have hLpos : 0 < L := log_pos (by rw [one_lt_div hfy]; linarith)
  -- then the integral of the chord's exponential
  have chord : ∫ z in Icc t y, M * exp (-(L / D) * (z - t)) = D * (M - f y) / L := by
    have hk : L / D ≠ 0 := (div_pos hLpos hD).ne'
    rw [integral_Icc_eq_integral_Ioc, ← intervalIntegral.integral_of_le hty.le]
    have hder : ∀ z ∈ uIcc t y, HasDerivAt (fun z => -(M * D / L) * exp (-(L / D) * (z - t)))
        (M * exp (-(L / D) * (z - t))) z := by
      intro z _
      have h1 := (((hasDerivAt_id z).sub_const t).const_mul (-(L / D))).exp.const_mul (-(M * D / L))
      refine h1.congr_deriv ?_
      simp only [id]; field_simp
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hder (by
      apply Continuous.intervalIntegrable; fun_prop)]
    have e1 : -(L / D) * (y - t) = -L := by rw [← hDdef]; field_simp
    rw [e1, sub_self, mul_zero, exp_zero, hfL]; field_simp; ring
  have hint : ∫ z in Icc t y, M * exp (-(L / D) * (z - t)) ≤ ∫ z in Icc t y, f z :=
    setIntegral_mono_on (Continuous.integrableOn_Icc (by fun_prop)) h.integrable.integrableOn measurableSet_Icc
      fun z hz => h.above_chord hty hz
  have key : D * M / 2 ≤ L := by
    have h1 : D * (M - f y) / L ≤ 1 := by rw [← chord]; exact hint.trans part
    rw [div_le_one hLpos] at h1
    nlinarith
  refine ⟨by rw [hfL]; exact mul_le_mul_of_nonneg_left (exp_le_exp.2 (by linarith)) hM.le, ?_⟩
  -- past `y` the density is below the chord's line
  have past : ∀ z ∈ Ioi y, f z ≤ f y * exp (-(M / 2) * (z - y)) := by
    intro z hz
    have hz : y < z := hz
    have hs := h.concave.slope_anti_adjacent (mem_univ t) (mem_univ z) hty hz
    rw [div_le_iff₀ (by linarith)] at hs
    have h1 : (log (f y) - log M) / (y - t) = -(L / D) := by
      rw [hL, log_div hM.ne' hfy.ne', ← hDdef]; ring
    have h2 : M / 2 ≤ L / D := by rw [le_div_iff₀ hD]; linarith
    have h3 : log (f z) ≤ log (f y) + -(M / 2) * (z - y) := by
      have : -(L / D) * (z - y) ≤ -(M / 2) * (z - y) := by nlinarith
      rw [h1] at hs; linarith
    calc f z = exp (log (f z)) := (exp_log (h.pos z)).symm
      _ ≤ exp (log (f y) + -(M / 2) * (z - y)) := exp_le_exp.2 h3
      _ = _ := by rw [exp_add, exp_log hfy]
  have tail : IntegrableOn (fun z => f y * exp (-(M / 2) * (z - y))) (Ioi y) ∧
      ∫ z in Ioi y, f y * exp (-(M / 2) * (z - y)) = f y * (2 / M) := by
    have e : (fun z => f y * exp (-(M / 2) * (z - y))) = fun z => f y * exp (M / 2 * y) * exp (-(M / 2) * z) := by
      ext z; rw [mul_assoc, ← exp_add]; congr 2; ring
    have hneg : -(M / 2) < 0 := by linarith
    refine ⟨by rw [e]; exact (integrableOn_exp_mul_Ioi hneg y).const_mul _, ?_⟩
    rw [e, integral_const_mul, integral_exp_mul_Ioi hneg, mul_assoc]
    congr 1
    rw [mul_div_assoc', mul_neg, ← exp_add, neg_div_neg_eq]
    have : M / 2 * y + -(M / 2) * y = 0 := by ring
    rw [this, exp_zero]; field_simp
  calc ∫ z in Ioi y, f z ≤ ∫ z in Ioi y, f y * exp (-(M / 2) * (z - y)) :=
        setIntegral_mono_on h.integrable.integrableOn tail.1 measurableSet_Ioi past
    _ = f y * (2 / M) := tail.2
    _ = 2 * exp (-L) := by rw [hfL]; field_simp
    _ ≤ 2 * exp (-(D * M / 2)) := by gcongr

/-- **Fact 3** of larger_families.rst, to the left. -/
theorem families_fall_left (h : Peaked f t) {y : ℝ} (hy : 2 / f t < t - y) :
    f y ≤ f t * exp (-((t - y) * f t / 2)) ∧ ∫ z in Iio y, f z ≤ 2 * exp (-((t - y) * f t / 2)) := by
  have h' := families_fall_right h.reversed (y := -y) (by simpa [neg_neg] using (by linarith : 2 / f t < -y + t))
  simp only [neg_neg, sub_neg_eq_add] at h'
  have e : -y + t = t - y := by ring
  rw [e] at h'
  refine ⟨h'.1, ?_⟩
  have := integral_comp_neg_Ioi (-y) f
  rw [neg_neg, integral_Iic_eq_integral_Iio] at this
  rw [← this]; exact h'.2

end Surpyval.LargerFamiliesDensity

#print axioms Surpyval.LargerFamiliesDensity.families_fall_right
#print axioms Surpyval.LargerFamiliesDensity.families_fall_left
