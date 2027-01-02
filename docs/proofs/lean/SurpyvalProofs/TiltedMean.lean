import SurpyvalProofs.OneLook

/-!
# The mean of a variable under weights that grow with it

`μ` is a measure and `X` a variable; `tiltMean μ X b` is the mean of `X` under the weights `exp (b X)`. It rises with `b`: its slope is the variance `tiltVar` under those weights, and the slope of that is the third central
moment `tiltThird`. If `|X - m|` is at most `k` in the mean, in the sense that the mean of its cube is at most `k` times that of its square, the curvature is at most `k` times the slope. So one look at `b` says how far off a root
of `tiltMean = g` is (`OneLook.lean`):

* `slowBend_bounded`: `X` lies in a range of the length `R`. Then `k = R`, for every `b`. This is Lemma 1 of `docs/proofs/weibull_direct_late.rst` for units that all came late, and Theorem 6 (c) of that page, for a Gompertz and other laws.
* `slowBend_tail`: a measure on the numbers up to `M`, that is even below some `α`: units watched from the start, on the scale of the log of the age. Then the curvature is at most `R + 3 / b` times the slope, `R = M - α`, and `k = R + 6 / b`, for `b > 0`.
* `bounded_root_iff`, `bounded_root_place`, `tilted_best_iff`: when there is a root and where it is, and that it is the best answer (Theorem 6).
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The integral of `X ^ k * exp (b X)`. -/
noncomputable def tiltInt (μ : Measure Ω) (X : Ω → ℝ) (k : ℕ) (b : ℝ) : ℝ := ∫ ω, X ω ^ k * exp (b * X ω) ∂μ

/-- The mean of `X` under the weights `exp (b X)`. -/
noncomputable def tiltMean (μ : Measure Ω) (X : Ω → ℝ) (b : ℝ) : ℝ := tiltInt μ X 1 b / tiltInt μ X 0 b

/-- Its variance. -/
noncomputable def tiltVar (μ : Measure Ω) (X : Ω → ℝ) (b : ℝ) : ℝ := (∫ ω, (X ω - tiltMean μ X b) ^ 2 * exp (b * X ω) ∂μ) / tiltInt μ X 0 b

/-- Its third central moment. -/
noncomputable def tiltThird (μ : Measure Ω) (X : Ω → ℝ) (b : ℝ) : ℝ := (∫ ω, (X ω - tiltMean μ X b) ^ 3 * exp (b * X ω) ∂μ) / tiltInt μ X 0 b

section Tilt

variable {μ : Measure Ω} {X : Ω → ℝ} {b : ℝ} (hb : b ∈ interior (integrableExpSet X μ))

include hb

lemma integrable_pow (k : ℕ) : Integrable (fun ω => X ω ^ k * exp (b * X ω)) μ := integrable_pow_mul_exp_of_mem_interior_integrableExpSet hb k

lemma integrable_central (m : ℝ) (k : ℕ) (hk : k ≤ 3) : Integrable (fun ω => (X ω - m) ^ k * exp (b * X ω)) μ := by
  have i0 := integrable_pow hb 0
  have i1 := integrable_pow hb 1
  have i2 := integrable_pow hb 2
  have i3 := integrable_pow hb 3
  interval_cases k
  · simpa using i0
  · refine (i1.sub (i0.const_mul m)).congr (Eventually.of_forall fun ω => ?_); simp only [Pi.sub_apply]; ring
  · refine ((i2.sub (i1.const_mul (2 * m))).add (i0.const_mul (m ^ 2))).congr (Eventually.of_forall fun ω => ?_); simp only [Pi.sub_apply, Pi.add_apply]; ring
  · refine (((i3.sub (i2.const_mul (3 * m))).add (i1.const_mul (3 * m ^ 2))).sub (i0.const_mul (m ^ 3))).congr (Eventually.of_forall fun ω => ?_)
    simp only [Pi.sub_apply, Pi.add_apply]; ring

lemma central_two (m : ℝ) : ∫ ω, (X ω - m) ^ 2 * exp (b * X ω) ∂μ = tiltInt μ X 2 b - 2 * m * tiltInt μ X 1 b + m ^ 2 * tiltInt μ X 0 b := by
  have i2 := integrable_pow hb 2
  have j1 := (integrable_pow hb 1).const_mul (2 * m)
  have j0 := (integrable_pow hb 0).const_mul (m ^ 2)
  have e1 := integral_add (i2.sub j1) j0
  have e2 := integral_sub i2 j1
  simp only [Pi.sub_apply] at e1
  rw [e2, integral_const_mul, integral_const_mul] at e1
  refine Eq.trans (integral_congr_ae (Eventually.of_forall fun ω => ?_)) e1
  simp only; ring

lemma central_three (m : ℝ) : ∫ ω, (X ω - m) ^ 3 * exp (b * X ω) ∂μ =
    tiltInt μ X 3 b - 3 * m * tiltInt μ X 2 b + 3 * m ^ 2 * tiltInt μ X 1 b - m ^ 3 * tiltInt μ X 0 b := by
  have i3 := integrable_pow hb 3
  have j2 := (integrable_pow hb 2).const_mul (3 * m)
  have j1 := (integrable_pow hb 1).const_mul (3 * m ^ 2)
  have j0 := (integrable_pow hb 0).const_mul (m ^ 3)
  have e0 := integral_sub ((i3.sub j2).add j1) j0
  have e1 := integral_add (i3.sub j2) j1
  have e2 := integral_sub i3 j2
  simp only [Pi.sub_apply, Pi.add_apply] at e0 e1
  rw [e1, e2, integral_const_mul, integral_const_mul, integral_const_mul] at e0
  refine Eq.trans (integral_congr_ae (Eventually.of_forall fun ω => ?_)) e0
  simp only; ring

lemma hasDeriv_tiltInt (k : ℕ) : HasDerivAt (tiltInt μ X k) (tiltInt μ X (k + 1) b) b := hasDerivAt_integral_pow_mul_exp_real hb k

variable (h0 : 0 < tiltInt μ X 0 b)

include h0

/-- **The mean rises at the rate of the variance**, and the variance at that of the third central moment. -/
lemma hasDeriv_tiltMean : HasDerivAt (tiltMean μ X) (tiltVar μ X b) b := by
  refine ((hasDeriv_tiltInt hb 1).div (hasDeriv_tiltInt hb 0) h0.ne').congr_deriv ?_
  unfold tiltVar; rw [central_two hb]; unfold tiltMean
  have := h0.ne'
  field_simp; ring

lemma tiltVar_eq : tiltVar μ X b = tiltInt μ X 2 b / tiltInt μ X 0 b - tiltMean μ X b ^ 2 := by
  unfold tiltVar; rw [central_two hb]; unfold tiltMean
  have := h0.ne'
  field_simp; ring

lemma hasDeriv_tiltVar (hev : ∀ᶠ b in 𝓝 b, b ∈ interior (integrableExpSet X μ) ∧ 0 < tiltInt μ X 0 b) : HasDerivAt (tiltVar μ X) (tiltThird μ X b) b := by
  have d := ((hasDeriv_tiltInt hb 2).div (hasDeriv_tiltInt hb 0) h0.ne').sub ((hasDeriv_tiltMean hb h0).pow 2)
  refine (d.congr_deriv ?_).congr_of_eventuallyEq (hev.mono fun c hc => by rw [tiltVar_eq hc.1 hc.2]; rfl)
  rw [tiltVar_eq hb h0]
  unfold tiltThird; rw [central_three hb]; unfold tiltMean
  have := h0.ne'
  push_cast; field_simp; ring

/-- If the mean of the cubes of the distances from the mean is at most `K` times that of the squares, the curvature is at most `K` times the slope. -/
lemma third_le {K : ℝ} (h : ∫ ω, (|X ω - tiltMean μ X b| ^ 3 - K * (X ω - tiltMean μ X b) ^ 2) * exp (b * X ω) ∂μ ≤ 0) : |tiltThird μ X b| ≤ K * tiltVar μ X b := by
  set m := tiltMean μ X b with hm
  have i3 := integrable_central hb m 3 le_rfl
  have i2 := integrable_central hb m 2 (by norm_num)
  have ia : Integrable (fun ω => |X ω - m| ^ 3 * exp (b * X ω)) μ := by
    refine i3.abs.congr (Eventually.of_forall fun ω => ?_)
    simp only [abs_mul, abs_pow, abs_exp]
  have e : ∫ ω, (|X ω - m| ^ 3 - K * (X ω - m) ^ 2) * exp (b * X ω) ∂μ = ∫ ω, |X ω - m| ^ 3 * exp (b * X ω) ∂μ - K * ∫ ω, (X ω - m) ^ 2 * exp (b * X ω) ∂μ := by
    rw [← integral_const_mul, ← integral_sub ia (i2.const_mul K)]
    exact integral_congr_ae (Eventually.of_forall fun ω => by simp only; ring)
  rw [e] at h
  have k : |∫ ω, (X ω - m) ^ 3 * exp (b * X ω) ∂μ| ≤ ∫ ω, |X ω - m| ^ 3 * exp (b * X ω) ∂μ := by
    refine abs_integral_le_integral_abs.trans (le_of_eq (integral_congr_ae (Eventually.of_forall fun ω => ?_)))
    simp only [abs_mul, abs_pow, abs_exp]
  unfold tiltThird tiltVar
  rw [← hm, abs_div, abs_of_pos h0, ← mul_div_assoc]
  exact div_le_div_of_nonneg_right (by linarith) h0.le

lemma tiltVar_pos (hvar : ∀ c, ¬X =ᵐ[μ] fun _ => c) : 0 < tiltVar μ X b := by
  set m := tiltMean μ X b with hm
  have i2 := integrable_central hb m 2 (by norm_num)
  refine div_pos ?_ h0
  have nn : 0 ≤ᵐ[μ] fun ω => (X ω - m) ^ 2 * exp (b * X ω) := Eventually.of_forall fun ω => mul_nonneg (sq_nonneg _) (exp_pos _).le
  refine lt_of_le_of_ne (integral_nonneg_of_ae nn) fun h => hvar m ?_
  have := (integral_eq_zero_iff_of_nonneg_ae nn i2).mp h.symm
  filter_upwards [this] with ω hω
  have h' : (X ω - m) ^ 2 * exp (b * X ω) = 0 := hω
  have := (mul_eq_zero.mp h').resolve_right (exp_ne_zero _)
  have := pow_eq_zero_iff (two_ne_zero) |>.mp this
  linarith

omit h0 in
lemma tiltInt_pos (hμ : μ ≠ 0) : 0 < tiltInt μ X 0 b := by
  have i0 := integrable_pow hb 0
  have nn : 0 ≤ᵐ[μ] fun ω => X ω ^ 0 * exp (b * X ω) := Eventually.of_forall fun ω => by
    show 0 ≤ X ω ^ 0 * exp (b * X ω); rw [pow_zero, one_mul]; exact (exp_pos _).le
  refine lt_of_le_of_ne (integral_nonneg_of_ae nn) fun h => hμ ?_
  have := (integral_eq_zero_iff_of_nonneg_ae nn i0).mp h.symm
  have f : ∀ᵐ _ω ∂μ, False := this.mono fun ω hω => by
    have h' : X ω ^ 0 * exp (b * X ω) = 0 := hω
    rw [pow_zero, one_mul] at h'
    exact exp_ne_zero _ h'
  rw [ae_iff] at f
  simpa using f

end Tilt

/-! ## A bounded variable -/

section Bounded

variable {μ : Measure Ω} [IsFiniteMeasure μ] {X : Ω → ℝ} {al M : ℝ} (hX : AEMeasurable X μ) (hal : ∀ᵐ ω ∂μ, al ≤ X ω) (hM : ∀ᵐ ω ∂μ, X ω ≤ M)

include hX hal hM

lemma bounded_all (b : ℝ) : b ∈ interior (integrableExpSet X μ) := by
  have : integrableExpSet X μ = Set.univ := by
    refine Set.eq_univ_of_forall fun t => ?_
    refine Integrable.of_bound (C := exp (|t| * (|al| + |M|))) ((measurable_exp.comp_aemeasurable (hX.const_mul t)).aestronglyMeasurable) ?_
    filter_upwards [hal, hM] with ω h1 h2
    rw [Real.norm_eq_abs, abs_exp, exp_le_exp]
    refine (le_abs_self _).trans ?_
    rw [abs_mul]
    refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg t)
    rw [abs_le]; constructor <;> linarith [neg_abs_le al, le_abs_self al, neg_abs_le M, le_abs_self M, abs_nonneg al, abs_nonneg M]
  rw [this, interior_univ]; exact mem_univ b

variable (hvar : ∀ c, ¬X =ᵐ[μ] fun _ => c)

include hvar

omit [IsFiniteMeasure μ] hX hal hM in
lemma measure_ne_zero : μ ≠ 0 := fun h => hvar 0 (by rw [h, Filter.EventuallyEq, ae_zero]; exact eventually_bot)

omit hvar in
/-- the mean is in the range -/
lemma tiltMean_mem (hμ : μ ≠ 0) (b : ℝ) : al ≤ tiltMean μ X b ∧ tiltMean μ X b ≤ M := by
  have hb := bounded_all hX hal hM b
  have p := tiltInt_pos hb hμ
  have i0 := integrable_pow hb 0
  have i1 := integrable_pow hb 1
  unfold tiltMean
  constructor
  · rw [le_div_iff₀ p]; unfold tiltInt; rw [← integral_const_mul]
    refine integral_mono_ae (i0.const_mul al) i1 ?_
    filter_upwards [hal] with ω h
    simp only [pow_zero, pow_one, one_mul]; exact mul_le_mul_of_nonneg_right h (exp_pos _).le
  · rw [div_le_iff₀ p]; unfold tiltInt; rw [← integral_const_mul]
    refine integral_mono_ae i1 (i0.const_mul M) ?_
    filter_upwards [hM] with ω h
    simp only [pow_zero, pow_one, one_mul]; exact mul_le_mul_of_nonneg_right h (exp_pos _).le

/-- **Lemma 1, a bounded range**, and Theorem 6 (c): the curvature is at most `R` times the slope, `R` the length of the range. -/
theorem third_bounded (b : ℝ) : |tiltThird μ X b| ≤ (M - al) * tiltVar μ X b := by
  have hb := bounded_all hX hal hM b
  have hμ := measure_ne_zero hvar
  obtain ⟨m1, m2⟩ := tiltMean_mem hX hal hM hμ b
  refine third_le hb (tiltInt_pos hb hμ) (integral_nonpos_of_ae ?_)
  filter_upwards [hal, hM] with ω h1 h2
  set m := tiltMean μ X b
  have k : |X ω - m| ≤ M - al := by rw [abs_le]; constructor <;> linarith
  have e : |X ω - m| ^ 3 - (M - al) * (X ω - m) ^ 2 = (|X ω - m| - (M - al)) * (X ω - m) ^ 2 := by rw [← sq_abs (X ω - m)]; ring
  rw [e]
  exact mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg (by linarith) (sq_nonneg _)) (exp_pos _).le

omit hvar [IsFiniteMeasure μ] hX in
lemma range_pos (hvar : ∀ c, ¬X =ᵐ[μ] fun _ => c) : 0 < M - al := by
  by_contra hcon
  refine hvar al ?_
  filter_upwards [hal, hM] with ω h1 h2
  linarith

/-- So Theorems 2 and 3 hold for the root of `tiltMean = g`, with `k = R`, at every `b`. -/
theorem slowBend_bounded (g : ℝ) : SlowBend (fun b => tiltMean μ X b - g) (tiltVar μ X) (tiltThird μ X) (fun _ => M - al) Set.univ where
  d0 b _ := (hasDeriv_tiltMean (bounded_all hX hal hM b) (tiltInt_pos (bounded_all hX hal hM b) (measure_ne_zero hvar))).sub_const g
  d1 b _ := hasDeriv_tiltVar (bounded_all hX hal hM b) (tiltInt_pos (bounded_all hX hal hM b) (measure_ne_zero hvar))
    (Eventually.of_forall fun c => ⟨bounded_all hX hal hM c, tiltInt_pos (bounded_all hX hal hM c) (measure_ne_zero hvar)⟩)
  pos b _ := tiltVar_pos (bounded_all hX hal hM b) (tiltInt_pos (bounded_all hX hal hM b) (measure_ne_zero hvar)) hvar
  kpos _ _ := range_pos hal hM hvar
  near b _ x _ := by
    have hR := range_pos hal hM hvar
    refine ⟨mem_univ x, third_bounded hX hal hM hvar x, ?_⟩
    have : 0 ≤ (M - al) * |x - b| := mul_nonneg hR.le (abs_nonneg _)
    nlinarith

/-- The mean rises strictly. -/
lemma tiltMean_strictMono : StrictMono (tiltMean μ X) := by
  refine strictMono_of_deriv_pos fun b => ?_
  have s := slowBend_bounded hX hal hM hvar 0
  have d := s.d0 b (mem_univ b)
  simp only [sub_zero] at d
  rw [d.deriv]; exact s.pos b (mem_univ b)

/-- The variance is at most a quarter of the square of the length. -/
lemma tiltVar_le (b : ℝ) : tiltVar μ X b ≤ (M - al) ^ 2 / 4 := by
  have hb := bounded_all hX hal hM b
  have p := tiltInt_pos hb (measure_ne_zero hvar)
  set m := tiltMean μ X b with hm
  have e : ∫ ω, (X ω - (al + M) / 2) ^ 2 * exp (b * X ω) ∂μ = ∫ ω, (X ω - m) ^ 2 * exp (b * X ω) ∂μ + (m - (al + M) / 2) ^ 2 * tiltInt μ X 0 b := by
    rw [central_two hb, central_two hb]
    have : tiltInt μ X 1 b = m * tiltInt μ X 0 b := by rw [hm]; unfold tiltMean; field_simp
    rw [this]; ring
  have k : ∫ ω, (X ω - (al + M) / 2) ^ 2 * exp (b * X ω) ∂μ ≤ (M - al) ^ 2 / 4 * tiltInt μ X 0 b := by
    unfold tiltInt; rw [← integral_const_mul]
    refine integral_mono_ae (integrable_central hb _ 2 (by norm_num)) ((integrable_pow hb 0).const_mul _) ?_
    filter_upwards [hal, hM] with ω h1 h2
    simp only [pow_zero, one_mul]
    exact mul_le_mul_of_nonneg_right (by nlinarith) (exp_pos _).le
  unfold tiltVar
  rw [← hm, div_le_iff₀ p]
  have := mul_nonneg (sq_nonneg (m - (al + M) / 2)) p.le
  linarith

/-- **Theorem 6 (b) and (c), where the root is**: above 0 exactly if the plain mean is below `g`; and at least `4 |F 0| / R ^ 2` from 0. -/
theorem bounded_root_place {g r : ℝ} (hr : tiltMean μ X r = g) :
    (0 < r ↔ tiltMean μ X 0 < g) ∧ (r = 0 ↔ tiltMean μ X 0 = g) ∧ 4 * |tiltMean μ X 0 - g| / (M - al) ^ 2 ≤ |r| := by
  have mono := tiltMean_strictMono hX hal hM hvar
  have hR := range_pos hal hM hvar
  refine ⟨by rw [← hr]; exact mono.lt_iff_lt.symm, by rw [← hr]; exact ⟨fun h => by rw [h], fun h => (mono.injective h).symm⟩, ?_⟩
  have k := (convex_univ (𝕜 := ℝ) (E := ℝ)).norm_image_sub_le_of_norm_hasDerivWithin_le (f := tiltMean μ X) (f' := tiltVar μ X) (C := (M - al) ^ 2 / 4)
    (fun b _ => (hasDeriv_tiltMean (bounded_all hX hal hM b) (tiltInt_pos (bounded_all hX hal hM b) (measure_ne_zero hvar))).hasDerivWithinAt)
    (fun b _ => by
      rw [Real.norm_eq_abs, abs_of_pos (tiltVar_pos (bounded_all hX hal hM b) (tiltInt_pos (bounded_all hX hal hM b) (measure_ne_zero hvar)) hvar)]
      exact tiltVar_le hX hal hM hvar b) (mem_univ 0) (mem_univ r)
  rw [hr, sub_zero, Real.norm_eq_abs, Real.norm_eq_abs, abs_sub_comm] at k
  rw [div_le_iff₀ (pow_pos hR 2)]
  linarith

omit hvar in
/-- Far out the mean is above any number that `X` exceeds with some weight. -/
lemma tiltMean_far {g M' : ℝ} (hg : g < M') (h' : ¬∀ᵐ ω ∂μ, X ω ≤ M') : ∃ b, g < tiltMean μ X b := by
  have hμ : μ ≠ 0 := fun h => h' (by rw [h, ae_zero]; exact eventually_bot)
  have ms : NullMeasurableSet {ω | M' < X ω} μ := hX.nullMeasurableSet_preimage (measurableSet_Ioi (a := M'))
  have p0 : 0 < μ.real {ω | M' < X ω} := by
    refine ENNReal.toReal_pos (fun h => h' ?_) (measure_ne_top μ _)
    rw [ae_iff]; simpa only [not_le] using h
  set D := |g - al| * μ.real Set.univ
  have big : Tendsto (fun b : ℝ => exp (b * (M' - g)) * ((M' - g) * μ.real {ω | M' < X ω})) atTop atTop :=
    (tendsto_exp_atTop.comp (tendsto_id.atTop_mul_const (sub_pos.mpr hg))).atTop_mul_const (mul_pos (sub_pos.mpr hg) p0)
  obtain ⟨b, hb1, hb0⟩ := ((big.eventually_gt_atTop D).and (eventually_ge_atTop 0)).exists
  refine ⟨b, ?_⟩
  have hb := bounded_all hX hal hM b
  have p := tiltInt_pos hb hμ
  have i1 := integrable_central hb g 1 (by norm_num)
  have k : 0 < ∫ ω, (X ω - g) ^ 1 * exp (b * X ω) ∂μ := by
    have low : ∫ ω, ({ω | M' < X ω}.indicator (fun _ => (M' - g) * exp (b * M')) ω - |g - al| * exp (b * g)) ∂μ ≤ ∫ ω, (X ω - g) ^ 1 * exp (b * X ω) ∂μ := by
      refine integral_mono_ae (((integrable_const _).indicator₀ ms).sub (integrable_const _)) i1 ?_
      filter_upwards [hal] with ω h1
      have e0 := exp_pos (b * X ω)
      have e1 := exp_pos (b * g)
      by_cases hω : M' < X ω
      · have hω' : ω ∈ {ω | M' < X ω} := hω
        simp only [Set.indicator_of_mem hω', pow_one]
        have e2 : exp (b * M') ≤ exp (b * X ω) := exp_le_exp.mpr (mul_le_mul_of_nonneg_left hω.le hb0)
        have e3 := mul_le_mul (show M' - g ≤ X ω - g by linarith) e2 (exp_pos _).le (by linarith)
        have : 0 ≤ |g - al| * exp (b * g) := by positivity
        linarith
      · have hω' : ω ∉ {ω | M' < X ω} := hω
        simp only [Set.indicator_of_notMem hω', pow_one, zero_sub]
        rcases le_total g (X ω) with h2 | h2
        · have : 0 ≤ (X ω - g) * exp (b * X ω) := mul_nonneg (by linarith) e0.le
          have : 0 ≤ |g - al| * exp (b * g) := by positivity
          linarith
        · have e2 : exp (b * X ω) ≤ exp (b * g) := exp_le_exp.mpr (mul_le_mul_of_nonneg_left h2 hb0)
          have e3 := mul_le_mul (show g - X ω ≤ |g - al| by linarith [le_abs_self (g - al)]) e2 e0.le (abs_nonneg _)
          linarith
    refine lt_of_lt_of_le ?_ low
    rw [integral_sub ((integrable_const _).indicator₀ ms) (integrable_const _), integral_indicator₀ ms, setIntegral_const, integral_const, smul_eq_mul, smul_eq_mul]
    have e : exp (b * M') = exp (b * (M' - g)) * exp (b * g) := by rw [← exp_add]; ring_nf
    rw [e]
    have := mul_lt_mul_of_pos_right hb1 (exp_pos (b * g))
    simp only [D] at this
    linarith
  have e : ∫ ω, (X ω - g) ^ 1 * exp (b * X ω) ∂μ = tiltInt μ X 1 b - g * tiltInt μ X 0 b := by
    have := integral_sub (integrable_pow hb 1) ((integrable_pow hb 0).const_mul g)
    rw [integral_const_mul] at this
    refine Eq.trans (integral_congr_ae (Eventually.of_forall fun ω => ?_)) this
    simp only; ring
  rw [e] at k
  unfold tiltMean; rw [lt_div_iff₀ p]; linarith

/-- **Theorem 6 (a), when there is a root** among all numbers: exactly if `g` is strictly between the bounds of `X`, where no closer bounds are possible. There is then one only (`tiltMean_strictMono`). -/
theorem bounded_root_iff (hal' : ∀ a, al < a → ¬∀ᵐ ω ∂μ, a ≤ X ω) (hM' : ∀ a, a < M → ¬∀ᵐ ω ∂μ, X ω ≤ a) (g : ℝ) :
    (∃ r, tiltMean μ X r = g) ↔ al < g ∧ g < M := by
  have mono := tiltMean_strictMono hX hal hM hvar
  have mem := tiltMean_mem hX hal hM (measure_ne_zero hvar)
  constructor
  · rintro ⟨r, rfl⟩
    exact ⟨(mem (r - 1)).1.trans_lt (mono (sub_one_lt r)), (mono (lt_add_one r)).trans_le (mem (r + 1)).2⟩
  · rintro ⟨h1, h2⟩
    obtain ⟨b2, hb2⟩ := tiltMean_far hX hal hM (show g < (g + M) / 2 by linarith) (hM' _ (by linarith))
    -- the other side, for `-X`
    obtain ⟨b1, hb1⟩ := tiltMean_far (μ := μ) (X := fun ω => -X ω) (al := -M) (M := -al) hX.neg (hM.mono fun ω h => neg_le_neg h) (hal.mono fun ω h => neg_le_neg h)
      (show -g < -((g + al) / 2) by linarith) (fun h => hal' ((g + al) / 2) (by linarith) (h.mono fun ω hω => by linarith))
    have flip : tiltMean μ (fun ω => -X ω) b1 = -tiltMean μ X (-b1) := by
      unfold tiltMean tiltInt
      rw [← neg_div, ← integral_neg]
      congr 1
      · exact integral_congr_ae (Eventually.of_forall fun ω => by simp only [pow_one]; ring_nf)
      · exact integral_congr_ae (Eventually.of_forall fun ω => by simp only [pow_zero]; ring_nf)
    rw [flip] at hb1
    have cts : Continuous (tiltMean μ X) := continuous_iff_continuousAt.mpr fun b =>
      (hasDeriv_tiltMean (bounded_all hX hal hM b) (tiltInt_pos (bounded_all hX hal hM b) (measure_ne_zero hvar))).continuousAt
    obtain ⟨r, hr⟩ := mem_range_of_exists_le_of_exists_ge cts ⟨-b1, by linarith⟩ ⟨b2, hb2.le⟩
    exact ⟨r, hr⟩

/-- **Theorem 6 (a), the likelihood**: `r` events at a rate `m k exp (th X)`, with `X` known at each and the mean `g` over them, and the time under watch, weighted by `k`, as the measure `μ`. The log-likelihood is, but for a number without `th`
and `m`, `r log m + r th g - m ∫ exp (th X)`. It is highest at `(th, m)` exactly if `tiltMean` is `g` at `th`, and `m` is `r` over the integral. For a Gompertz `X` is the age. -/
theorem tilted_best_iff {r g : ℝ} (hr : 0 < r) (th m : ℝ) :
    (0 < m ∧ ∀ th' m', 0 < m' → r * log m' + r * (th' * g) - m' * tiltInt μ X 0 th' ≤ r * log m + r * (th * g) - m * tiltInt μ X 0 th) ↔
      tiltMean μ X th = g ∧ m = r / tiltInt μ X 0 th := by
  have hμ := measure_ne_zero hvar
  have hb := bounded_all hX hal hM
  have I0 := fun b => tiltInt_pos (hb b) hμ
  have mono := tiltMean_strictMono hX hal hM hvar
  set P : ℝ → ℝ := fun th => th * g - log (tiltInt μ X 0 th) with hP
  have dP : ∀ th, HasDerivAt P (g - tiltMean μ X th) th := fun th => by
    refine (((hasDerivAt_id th).mul_const g).sub ((hasDeriv_tiltInt (hb th) 0).log (I0 th).ne')).congr_deriv ?_
    unfold tiltMean; simp only [zero_add, one_mul]
  -- in `m` it is highest where `m` times the integral is `r`
  have part : ∀ y, 0 < y → r * log y - y ≤ r * log r - r ∧ (r * log y - y = r * log r - r → y = r) := fun y hy => by
    have e : r * log y = r * log r + r * log (y / r) := by rw [log_div hy.ne' hr.ne']; ring
    have e2 : r * (y / r - 1) = y - r := by field_simp
    refine ⟨?_, fun heq => ?_⟩
    · have := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos hy hr)) hr.le
      linarith
    · by_contra hne'
      have k := mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos (div_pos hy hr) (by rw [Ne, div_eq_one_iff_eq hr.ne']; exact hne')) hr
      linarith
  have value : ∀ th m, 0 < m → r * log m + r * (th * g) - m * tiltInt μ X 0 th = (r * log (m * tiltInt μ X 0 th) - m * tiltInt μ X 0 th) + r * P th := fun th m hm => by
    rw [log_mul hm.ne' (I0 th).ne', hP]; ring
  have best_m : ∀ th, r / tiltInt μ X 0 th * tiltInt μ X 0 th = r := fun th => div_mul_cancel₀ _ (I0 th).ne'
  constructor
  · rintro ⟨hm, hbest⟩
    have k1 := hbest th (r / tiltInt μ X 0 th) (div_pos hr (I0 th))
    rw [value _ _ (div_pos hr (I0 th)), value _ _ hm, best_m] at k1
    have k2 := part _ (mul_pos hm (I0 th))
    have em := k2.2 (by linarith [k2.1])
    have top : ∀ th', P th' ≤ P th := fun th' => by
      have k3 := hbest th' (r / tiltInt μ X 0 th') (div_pos hr (I0 th'))
      rw [value _ _ (div_pos hr (I0 th')), value _ _ hm, best_m, em] at k3
      exact le_of_mul_le_mul_left (by linarith) hr
    have loc : IsLocalMax P th := Eventually.of_forall top
    have := loc.hasDerivAt_eq_zero (dP th)
    exact ⟨by linarith, by rw [eq_div_iff (I0 th).ne']; exact em⟩
  · rintro ⟨hg, rfl⟩
    refine ⟨div_pos hr (I0 th), fun th' m' hm' => ?_⟩
    rw [value _ _ hm', value _ _ (div_pos hr (I0 th)), best_m]
    have k2 := (part _ (mul_pos hm' (I0 th'))).1
    have k3 : P th' ≤ P th := by
      rcases le_total th' th with hle | hle
      · refine (monotoneOn_of_deriv_nonneg (convex_Iic th) (fun c _ => (dP c).continuousAt.continuousWithinAt) (fun c _ => (dP c).differentiableAt.differentiableWithinAt)
          fun c hc => ?_) (mem_Iic.mpr hle) (mem_Iic.mpr le_rfl) hle
        rw [(dP c).deriv, ← hg]; linarith [mono.monotone (show c ≤ th from interior_subset hc)]
      · refine (antitoneOn_of_deriv_nonpos (convex_Ici th) (fun c _ => (dP c).continuousAt.continuousWithinAt) (fun c _ => (dP c).differentiableAt.differentiableWithinAt)
          fun c hc => ?_) (mem_Ici.mpr le_rfl) (mem_Ici.mpr hle) hle
        rw [(dP c).deriv, ← hg]; linarith [mono.monotone (show th ≤ c from interior_subset hc)]
    linarith [mul_le_mul_of_nonneg_left k3 hr.le]

end Bounded

/-! ## An even measure below some point -/

section Tail

lemma power_exp_far {b : ℝ} (hb : 0 < b) (m : ℝ) (k : ℕ) : Tendsto (fun t : ℝ => (m - t) ^ k * exp (b * t)) atBot (𝓝 0) := by
  have h1 : Tendsto (fun t : ℝ => b * (m - t)) atBot atTop := (tendsto_atTop_add_const_left _ m tendsto_neg_atBot_atTop).const_mul_atTop hb
  have h2 := ((tendsto_pow_mul_exp_neg_atTop_nhds_zero k).comp h1).const_mul (exp (b * m) / b ^ k)
  rw [mul_zero] at h2
  refine h2.congr fun t => ?_
  simp only [Function.comp]
  have e : exp (b * t) = exp (b * m) * exp (-(b * (m - t))) := by rw [← exp_add]; ring_nf
  rw [e, mul_pow]; field_simp

lemma even_all {b : ℝ} (hb : 0 < b) (c : ℝ) : b ∈ interior (integrableExpSet (fun x : ℝ => x) (volume.restrict (Set.Iic c))) := by
  refine mem_interior.mpr ⟨Set.Ioi 0, fun t ht => ?_, isOpen_Ioi, hb⟩
  exact integrableOn_exp_mul_Iic ht c

/-- On an even stretch without a start the cubes weigh at most `(m - c) + 3 / b` times the squares. -/
lemma even_cubes {b : ℝ} (hb : 0 < b) {m c K : ℝ} (hc : c ≤ m) (hK : m - c + 3 / b ≤ K) :
    ∫ t in Set.Iic c, ((m - t) ^ 3 - K * (m - t) ^ 2) * exp (b * t) ≤ 0 := by
  set G : ℝ → ℝ := fun t => ((m - t) ^ 3 * exp (b * t) + (3 / b - K) * ((m - t) ^ 2 * exp (b * t)) + (6 / b ^ 2 - 2 * K / b) * ((m - t) ^ 1 * exp (b * t)) +
    (6 / b ^ 3 - 2 * K / b ^ 2) * ((m - t) ^ 0 * exp (b * t))) / b with hG
  have dG : ∀ t, HasDerivAt G (((m - t) ^ 3 - K * (m - t) ^ 2) * exp (b * t)) t := fun t => by
    have ds : HasDerivAt (fun t : ℝ => m - t) (-1) t := by simpa using (hasDerivAt_id t).const_sub m
    have de : HasDerivAt (fun t : ℝ => exp (b * t)) (exp (b * t) * b) t := by simpa using ((hasDerivAt_id t).const_mul b).exp
    have p := fun k : ℕ => (ds.pow k).mul de
    refine ((((p 3).add ((p 2).const_mul (3 / b - K))).add ((p 1).const_mul (6 / b ^ 2 - 2 * K / b))).add ((p 0).const_mul (6 / b ^ 3 - 2 * K / b ^ 2))).div_const b |>.congr_deriv ?_
    simp only [Pi.pow_apply]
    push_cast; field_simp; ring
  have lim : Tendsto G atBot (𝓝 0) := by
    have p := power_exp_far hb m
    have := ((((p 3).add ((p 2).const_mul (3 / b - K))).add ((p 1).const_mul (6 / b ^ 2 - 2 * K / b))).add ((p 0).const_mul (6 / b ^ 3 - 2 * K / b ^ 2))).div_const b
    simp only [mul_zero, add_zero, zero_div] at this
    exact this
  have int : IntegrableOn (fun t => ((m - t) ^ 3 - K * (m - t) ^ 2) * exp (b * t)) (Set.Iic c) := by
    have i3 := integrable_central (even_all hb c) m 3 le_rfl
    have i2 := integrable_central (even_all hb c) m 2 (by norm_num)
    refine (i3.neg.sub (i2.const_mul K)).congr (Eventually.of_forall fun t => ?_)
    simp only [Pi.sub_apply, Pi.neg_apply]; ring
  rw [integral_Iic_of_hasDerivAt_of_tendsto (dG c).continuousAt.continuousWithinAt (fun t _ => dG t) int lim, sub_zero]
  have e : G c = exp (b * c) * (((m - c) ^ 3 + 3 * (m - c) ^ 2 / b + 6 * (m - c) / b ^ 2 + 6 / b ^ 3) - K * ((m - c) ^ 2 + 2 * (m - c) / b + 2 / b ^ 2)) / b := by
    rw [hG]; field_simp; ring
  rw [e]
  refine div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (exp_pos _).le ?_) hb.le
  have d0 : 0 ≤ m - c := sub_nonneg.mpr hc
  have gp : 0 < 1 / b := one_div_pos.mpr hb
  have := mul_le_mul_of_nonneg_right hK (show 0 ≤ (m - c) ^ 2 + 2 * (m - c) / b + 2 / b ^ 2 by positivity)
  have e2 : (m - c + 3 / b) * ((m - c) ^ 2 + 2 * (m - c) / b + 2 / b ^ 2) = (m - c) ^ 3 + 5 * (m - c) ^ 2 / b + 8 * (m - c) / b ^ 2 + 6 / b ^ 3 := by field_simp; ring
  rw [e2] at this
  have q1 : 0 ≤ (m - c) ^ 2 / b := by positivity
  have q2 : 0 ≤ (m - c) / b ^ 2 := by positivity
  have e3 : 3 * (m - c) ^ 2 / b = 3 * ((m - c) ^ 2 / b) := by ring
  have e4 : 5 * (m - c) ^ 2 / b = 5 * ((m - c) ^ 2 / b) := by ring
  have e5 : 6 * (m - c) / b ^ 2 = 6 * ((m - c) / b ^ 2) := by ring
  have e6 : 8 * (m - c) / b ^ 2 = 8 * ((m - c) / b ^ 2) := by ring
  rw [e3, e5]; rw [e4, e6] at this
  linarith

variable {μ : Measure ℝ} {c0 : ENNReal} {al M : ℝ} (hc0 : c0 ≠ 0) (hc1 : c0 ≠ ⊤) (haM : al ≤ M)
  (ht : μ.restrict (Set.Iio al) = c0 • volume.restrict (Set.Iio al)) (hM : μ (Set.Ioi M) = 0) (hf : μ (Set.Icc al M) ≠ ⊤)

include hc1 ht hM hf

lemma tail_all {b : ℝ} (hb : 0 < b) : b ∈ interior (integrableExpSet (fun x : ℝ => x) μ) := by
  refine mem_interior.mpr ⟨Set.Ioi 0, fun t ht' => ?_, isOpen_Ioi, hb⟩
  have ht' : 0 < t := ht'
  have a1 : IntegrableOn (fun x : ℝ => exp (t * x)) (Set.Iio al) μ := by
    unfold IntegrableOn; rw [ht]
    exact Integrable.smul_measure ((integrableOn_exp_mul_Iic ht' al).mono_set Set.Iio_subset_Iic_self) hc1
  have fin : μ (Set.Ici al) < ⊤ := by
    refine (measure_mono (show Set.Ici al ⊆ Set.Icc al M ∪ Set.Ioi M from fun x hx => ?_)).trans_lt ((measure_union_le _ _).trans_lt (by rw [hM, add_zero]; exact lt_top_iff_ne_top.mpr hf))
    rcases le_or_gt x M with h | h
    exacts [Or.inl ⟨hx, h⟩, Or.inr h]
  have a2 : IntegrableOn (fun x : ℝ => exp (t * x)) (Set.Ici al) μ := by
    refine Measure.integrableOn_of_bounded (M := exp (t * M)) fin.ne (by fun_prop) ?_
    refine ae_restrict_of_ae ?_
    have : ∀ᵐ x ∂μ, x ≤ M := ae_iff.mpr (by simp only [not_le]; exact hM)
    filter_upwards [this] with x hx
    rw [Real.norm_eq_abs, abs_exp]; exact exp_le_exp.mpr (mul_le_mul_of_nonneg_left hx ht'.le)
  have := a1.union a2
  rw [Set.Iio_union_Ici] at this
  exact integrableOn_univ.mp this

omit hc1 hM hf in
lemma tail_set {c : ℝ} (hc : c ≤ al) (f : ℝ → ℝ) : ∫ x in Set.Iio c, f x ∂μ = c0.toReal * ∫ x in Set.Iic c, f x := by
  have e : μ.restrict (Set.Iio c) = c0 • volume.restrict (Set.Iio c) := by
    have h1 : μ.restrict (Set.Iio c) = (μ.restrict (Set.Iio al)).restrict (Set.Iio c) := by
      rw [Measure.restrict_restrict measurableSet_Iio, Set.inter_eq_left.mpr (Set.Iio_subset_Iio hc)]
    rw [h1, ht, Measure.restrict_smul, Measure.restrict_restrict measurableSet_Iio, Set.inter_eq_left.mpr (Set.Iio_subset_Iio hc)]
  rw [e, integral_smul_measure, smul_eq_mul, integral_Iic_eq_integral_Iio]

include hc0

omit hc1 hM hf in
lemma tail_not_const (c : ℝ) : ¬(fun x : ℝ => x) =ᵐ[μ] fun _ => c := by
  intro h
  have h1 : ∀ᵐ x ∂(μ.restrict (Set.Iio al)), x = c := ae_restrict_of_ae h
  rw [ht] at h1
  have h3 : volume.restrict (Set.Iio al) {x : ℝ | ¬x = c} = 0 := by
    have h2 := ae_iff.mp h1
    rw [smul_apply, smul_eq_mul] at h2
    exact (mul_eq_zero.mp h2).resolve_left hc0
  have h4 : volume.restrict (Set.Iio al) {x : ℝ | x = c} = 0 := by
    refine le_antisymm ((Measure.restrict_apply_le _ _).trans ?_) (by simp)
    simp
  have h5 : volume.restrict (Set.Iio al) Set.univ = 0 := by
    refine le_antisymm ((measure_mono (show Set.univ ⊆ {x : ℝ | ¬x = c} ∪ {x : ℝ | x = c} from fun x _ => (em (x = c)).symm)).trans ((measure_union_le _ _).trans ?_)) (by simp)
    rw [h3, h4, add_zero]
  rw [Measure.restrict_apply_univ, Real.volume_Iio] at h5
  exact absurd h5 (by simp)

omit hc1 hM hf in
lemma tail_ne_zero : μ ≠ 0 := fun h => tail_not_const hc0 ht 0 (by rw [h, Filter.EventuallyEq, ae_zero]; exact eventually_bot)

include haM

/-- **Lemma 1 with units watched from the start**: the curvature is at most `R + 3 / b` times the slope. -/
theorem third_tail {b : ℝ} (hb : 0 < b) : |tiltThird μ (fun x => x) b| ≤ (M - al + 3 / b) * tiltVar μ (fun x => x) b := by
  have hin := tail_all hc1 ht hM hf hb
  have p := tiltInt_pos hin (tail_ne_zero hc0 ht)
  have aeM : ∀ᵐ x ∂μ, x ≤ M := ae_iff.mpr (by simp only [not_le]; exact hM)
  have gp : 0 < 1 / b := one_div_pos.mpr hb
  have g3 : 3 / b = 3 * (1 / b) := by ring
  refine third_le hin p ?_
  set m := tiltMean μ (fun x => x) b with hm
  have i1 := fun c => integrable_central hin c 1 (by norm_num)
  have mom1 : ∀ c, ∫ x, (x - c) ^ 1 * exp (b * x) ∂μ = (m - c) * tiltInt μ (fun x => x) 0 b := fun c => by
    have h1 := integral_sub (integrable_pow hin 1) ((integrable_pow hin 0).const_mul c)
    rw [integral_const_mul] at h1
    refine (Eq.trans (integral_congr_ae (Eventually.of_forall fun ω => ?_)) h1).trans ?_
    · ring
    · change tiltInt μ (fun x => x) 1 b - c * tiltInt μ (fun x => x) 0 b = _
      have : tiltInt μ (fun x => x) 1 b = m * tiltInt μ (fun x => x) 0 b := by rw [hm]; unfold tiltMean; field_simp
      rw [this]; ring
  -- the mean is not above the last end, and not below that of the even part
  have hmM : m ≤ M := by
    have k : ∫ x, (x - M) ^ 1 * exp (b * x) ∂μ ≤ 0 := integral_nonpos_of_ae (aeM.mono fun x hx => by
      show (x - M) ^ 1 * exp (b * x) ≤ 0
      rw [pow_one]; exact mul_nonpos_of_nonpos_of_nonneg (by linarith) (exp_pos _).le)
    rw [mom1] at k
    by_contra hcon
    exact absurd k (not_le.mpr (mul_pos (by linarith) p))
  have hma : al - 1 / b ≤ m := by
    have low : ∫ t in Set.Iic al, (t - (al - 1 / b)) ^ 1 * exp (b * t) = 0 := by
      have dG : ∀ t, HasDerivAt (fun t => -((al - t) ^ 1 * exp (b * t)) / b) ((t - (al - 1 / b)) ^ 1 * exp (b * t)) t := fun t => by
        have ds : HasDerivAt (fun t : ℝ => al - t) (-1) t := by simpa using (hasDerivAt_id t).const_sub al
        have de : HasDerivAt (fun t : ℝ => exp (b * t)) (exp (b * t) * b) t := by simpa using ((hasDerivAt_id t).const_mul b).exp
        refine ((((ds.pow 1).mul de).neg).div_const b).congr_deriv ?_
        simp only [Pi.pow_apply]
        push_cast; field_simp; ring
      rw [integral_Iic_of_hasDerivAt_of_tendsto (dG al).continuousAt.continuousWithinAt (fun t _ => dG t) (integrable_central (even_all hb al) _ 1 (by norm_num))
        (by simpa using (power_exp_far hb al 1).neg.div_const b)]
      simp
    have k : 0 ≤ ∫ x, (x - (al - 1 / b)) ^ 1 * exp (b * x) ∂μ := by
      rw [← integral_add_compl (measurableSet_Iio (a := al)) (i1 _), tail_set ht le_rfl, low, mul_zero, zero_add]
      refine setIntegral_nonneg measurableSet_Iio.compl fun x hx => ?_
      have hx : al ≤ x := not_lt.mp hx
      rw [pow_one]; exact mul_nonneg (by linarith) (exp_pos _).le
    rw [mom1] at k
    by_contra hcon
    exact absurd k (not_le.mpr (mul_neg_of_neg_of_pos (by linarith) p))
  set K := M - al + 3 / b with hK
  set c := min al m with hc
  have i2 := integrable_central hin m 2 (by norm_num)
  have ia : Integrable (fun x : ℝ => (|x - m| ^ 3 - K * (x - m) ^ 2) * exp (b * x)) μ := by
    have i3 : Integrable (fun x : ℝ => |x - m| ^ 3 * exp (b * x)) μ := by
      refine (integrable_central hin m 3 le_rfl).abs.congr (Eventually.of_forall fun x => ?_)
      simp only [abs_mul, abs_pow, abs_exp]
    refine (i3.sub (i2.const_mul K)).congr (Eventually.of_forall fun x => ?_)
    simp only [Pi.sub_apply]; ring
  rw [← integral_add_compl (measurableSet_Iio (a := c)) ia]
  refine add_nonpos ?_ ?_
  · rw [tail_set ht (min_le_left _ _)]
    refine mul_nonpos_of_nonneg_of_nonpos ENNReal.toReal_nonneg ?_
    have e : ∫ x in Set.Iic c, (|x - m| ^ 3 - K * (x - m) ^ 2) * exp (b * x) = ∫ x in Set.Iic c, ((m - x) ^ 3 - K * (m - x) ^ 2) * exp (b * x) := by
      refine setIntegral_congr_fun measurableSet_Iic fun x hx => ?_
      have hx : x ≤ m := (show x ≤ c from hx).trans (min_le_right _ _)
      show (|x - m| ^ 3 - K * (x - m) ^ 2) * exp (b * x) = ((m - x) ^ 3 - K * (m - x) ^ 2) * exp (b * x)
      rw [abs_of_nonpos (by linarith)]; ring
    rw [e]
    refine even_cubes hb (min_le_right _ _) ?_
    have : m - c ≤ M - al := by
      rcases le_total al m with h | h
      · rw [hc, min_eq_left h]; linarith
      · rw [hc, min_eq_right h]; linarith
    linarith
  · refine setIntegral_nonpos_ae measurableSet_Iio.compl (aeM.mono fun x hxM hx => ?_)
    have hx : c ≤ x := not_lt.mp hx
    have k : |x - m| ≤ K := by
      rw [abs_le]
      constructor
      · rcases le_total al m with h | h
        · rw [hc, min_eq_left h] at hx; linarith
        · rw [hc, min_eq_right h] at hx; linarith
      · linarith
    have e : |x - m| ^ 3 - K * (x - m) ^ 2 = (|x - m| - K) * (x - m) ^ 2 := by rw [← sq_abs (x - m)]; ring
    rw [e]
    exact mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg (by linarith) (sq_nonneg _)) (exp_pos _).le

/-- So Theorems 2 and 3 hold, with `k = R + 6 / b`, for `b > 0`. -/
theorem slowBend_tail (g : ℝ) : SlowBend (fun b => tiltMean μ (fun x => x) b - g) (tiltVar μ fun x => x) (tiltThird μ fun x => x) (fun b => M - al + 6 / b) (Set.Ioi 0) where
  d0 b hb := (hasDeriv_tiltMean (tail_all hc1 ht hM hf hb) (tiltInt_pos (tail_all hc1 ht hM hf hb) (tail_ne_zero hc0 ht))).sub_const g
  d1 b hb := hasDeriv_tiltVar (tail_all hc1 ht hM hf hb) (tiltInt_pos (tail_all hc1 ht hM hf hb) (tail_ne_zero hc0 ht))
    ((eventually_gt_nhds (show 0 < b from hb)).mono fun c hc => ⟨tail_all hc1 ht hM hf hc, tiltInt_pos (tail_all hc1 ht hM hf hc) (tail_ne_zero hc0 ht)⟩)
  pos b hb := tiltVar_pos (tail_all hc1 ht hM hf hb) (tiltInt_pos (tail_all hc1 ht hM hf hb) (tail_ne_zero hc0 ht)) (tail_not_const hc0 ht)
  kpos b hb := by
    have : 0 < 6 / b := div_pos (by norm_num) hb
    have : 0 ≤ M - al := by linarith
    linarith
  near b hb x hx := by
    have hb : 0 < b := hb
    have hR : 0 ≤ M - al := by linarith
    have p6 : 0 < 6 / b := by positivity
    have k0 : 0 < M - al + 6 / b := by linarith
    have hx1 : |x - b| ≤ b / 2 := by
      refine hx.trans ?_
      rw [div_le_iff₀ k0]
      have : b / 2 * (6 / b) = 3 := by field_simp; norm_num
      have : 0 ≤ b / 2 * (M - al) := by positivity
      nlinarith [log_two_lt_d9]
    have hx2 : b / 2 ≤ x := by rw [abs_le] at hx1; linarith [hx1.1]
    have hx0 : 0 < x := by linarith
    refine ⟨hx0, (third_tail hc0 hc1 haM ht hM hf hx0).trans (mul_le_mul_of_nonneg_right ?_ ?_), ?_⟩
    · have : 3 / x ≤ 6 / b := by rw [div_le_div_iff₀ hx0 hb]; linarith
      linarith
    · exact (tiltVar_pos (tail_all hc1 ht hM hf hx0) (tiltInt_pos (tail_all hc1 ht hM hf hx0) (tail_ne_zero hc0 ht)) (tail_not_const hc0 ht)).le
    · set y := (M - al + 6 / b) * |x - b| / 6 with hy
      have y0 : 0 ≤ y := by positivity
      have hy1 : |x - b| ≤ b * y := by
        have : b * y = (M - al) * b * |x - b| / 6 + |x - b| := by rw [hy]; field_simp
        have : 0 ≤ (M - al) * b * |x - b| / 6 := by positivity
        linarith
      have hx3 : b * (1 - y) ≤ x := by rw [abs_le] at hx1; have := neg_abs_le (x - b); linarith
      have t : 6 / x * (1 - y) ≤ 6 / b := by
        rw [div_mul_eq_mul_div, div_le_div_iff₀ hx0 hb]; linarith
      have : 0 ≤ (M - al) * y := by positivity
      linarith

end Tail

end Surpyval

#print axioms Surpyval.third_bounded
#print axioms Surpyval.slowBend_bounded
#print axioms Surpyval.bounded_root_place
#print axioms Surpyval.bounded_root_iff
#print axioms Surpyval.third_tail
#print axioms Surpyval.slowBend_tail
#print axioms Surpyval.tilted_best_iff
