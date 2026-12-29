import SurpyvalProofs.NormalRegression
import SurpyvalProofs.NormalHazard
import SurpyvalProofs.NormalEnds
import SurpyvalProofs.CopulasPeaks

/-!
# The Gaussian copula of two series near perfect dependence

`docs/proofs/copulas.rst`, Lemma 4. What a row says of each series is put in normal scores: the
probability `u` is `Phi a`. Given the score `x` of one series, that of the other is normal with the
mean `r x` and the spread `√(1 - r²)`.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasGauss

open CopulasPeaks

/-- What a row says of one series: its score is `a`, or is between `a` and `b`. -/
inductive Score
  | at (a : ℝ)
  | range (a b : EReal)

def Score.Legal : Score → Prop
  | .at _ => True
  | .range a b => a < b

/-- The spread of one score given the other. -/
noncomputable def spread (r : ℝ) : ℝ := √(1 - r ^ 2)

/-- The chance of the range from `a` to `b` in one series, given the score `x` in the other. -/
noncomputable def cond (r x : ℝ) (a b : EReal) : ℝ := normalChance (r * x) (spread r) a b

/-- 1 in the range and 0 outside. -/
noncomputable def inside (a b : EReal) (x : ℝ) : ℝ :=
  open Classical in if a < x ∧ (x : EReal) < b then 1 else 0

/-- The likelihood of a row: the density of the scores seen over that of the two series alone, times
the chance, given them, of the ranges. -/
noncomputable def like (r : ℝ) : Score → Score → ℝ
  | .at a, .at b => gauss r a b
  | .at a, .range c d => cond r a c d
  | .range a b, .at c => cond r c a b
  | .range a b, .range c d => (∫ x, inside a b x * bell x * cond r x c d) / allArea

/-! ## The spread -/

lemma one_sub_pos {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) : 0 < 1 - r ^ 2 := by nlinarith [hr.1, hr.2]

lemma spread_pos {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) : 0 < spread r := Real.sqrt_pos.mpr (one_sub_pos hr)

lemma spread_sq {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) : spread r ^ 2 = 1 - r ^ 2 :=
  Real.sq_sqrt (one_sub_pos hr).le

lemma near_one : ∀ᶠ r in 𝓝[<] (1 : ℝ), r ∈ Ioo (1 / 2 : ℝ) 1 :=
  Ioo_mem_nhdsLT (by norm_num)

lemma near_one' : ∀ᶠ r in 𝓝[<] (1 : ℝ), r ∈ Ioo (-1 : ℝ) 1 := Ioo_mem_nhdsLT (by norm_num)

lemma to_one : Tendsto (fun r : ℝ => r) (𝓝[<] 1) (𝓝 1) := tendsto_id.mono_left nhdsWithin_le_nhds

lemma spread_to_zero : Tendsto spread (𝓝[<] 1) (𝓝[>] 0) := by
  refine tendsto_nhdsWithin_iff.mpr ⟨?_, near_one'.mono fun r hr => spread_pos hr⟩
  have c : Continuous spread := by unfold spread; fun_prop
  have := (c.tendsto 1).mono_left (nhdsWithin_le_nhds (s := Iio 1))
  simpa [spread] using this

/-- `(1 - r) / √(1 - r²) → 0`. -/
lemma gap_to_zero : Tendsto (fun r => (1 - r) / spread r) (𝓝[<] 1) (𝓝 0) := by
  have h := (spread_to_zero.mono_right nhdsWithin_le_nhds).div (to_one.const_add 1) (by norm_num)
  rw [zero_div] at h
  refine h.congr' ?_
  filter_upwards [near_one'] with r hr
  have s := spread_pos hr
  have e := spread_sq hr
  have p : (1 + r) ≠ 0 := by linarith [hr.1]
  simp only [Pi.div_apply]
  rw [div_eq_div_iff p s.ne']
  linear_combination e

/-! ## One end of a range, given a score -/

/-- The share of the law below an end above the score tends to all. -/
lemma end_above {x : ℝ} {e : EReal} (h : (x : EReal) < e) :
    Tendsto (fun r => areaE (std (r * x) (spread r) e)) (𝓝[<] 1) (𝓝 allArea) := by
  induction e with
  | bot => exact absurd h not_lt_bot
  | top => exact tendsto_const_nhds
  | coe e =>
    have h : x < e := EReal.coe_lt_coe_iff.mp h
    have n : Tendsto (fun r : ℝ => e - r * x) (𝓝[<] 1) (𝓝 (e - x)) := by
      simpa using (to_one.mul_const x).const_sub e
    have := n.pos_mul_atTop (sub_pos.mpr h) (tendsto_inv_nhdsGT_zero.comp spread_to_zero)
    exact area_atTop.comp (this.congr fun r => (div_eq_mul_inv _ _).symm)

lemma end_below {x : ℝ} {e : EReal} (h : e < x) :
    Tendsto (fun r => areaE (std (r * x) (spread r) e)) (𝓝[<] 1) (𝓝 0) := by
  induction e with
  | bot => exact tendsto_const_nhds
  | top => exact absurd h not_top_lt
  | coe e =>
    have h : e < x := EReal.coe_lt_coe_iff.mp h
    have n : Tendsto (fun r : ℝ => e - r * x) (𝓝[<] 1) (𝓝 (e - x)) := by
      simpa using (to_one.mul_const x).const_sub e
    have := n.neg_mul_atTop (sub_neg.mpr h) (tendsto_inv_nhdsGT_zero.comp spread_to_zero)
    exact area_atBot.comp (this.congr fun r => (div_eq_mul_inv _ _).symm)

lemma area_zero : area 0 = allArea / 2 := by have := area_neg 0; rw [neg_zero] at this; linarith

lemma end_at (x : ℝ) :
    Tendsto (fun r => areaE (std (r * x) (spread r) x)) (𝓝[<] 1) (𝓝 (allArea / 2)) := by
  have n := gap_to_zero.const_mul x
  rw [mul_zero] at n
  have := ((hasDeriv_area 0).continuousAt.tendsto).comp n
  rw [area_zero] at this
  refine this.congr fun r => ?_
  simp only [Function.comp, std_coe, areaE_coe]
  congr 1; ring

/-- **Lemma 4** of copulas.rst: one series seen, inside the range of the other. -/
lemma cond_inside {x : ℝ} {a b : EReal} (h1 : a < x) (h2 : (x : EReal) < b) :
    Tendsto (fun r => cond r x a b) (𝓝[<] 1) (𝓝 1) := by
  have := ((end_above h2).sub (end_below h1)).div_const allArea
  rwa [sub_zero, div_self allArea_pos.ne'] at this

lemma cond_outside {x : ℝ} {a b : EReal} (h : (x : EReal) < a ∧ (x : EReal) < b ∨ a < x ∧ b < x) :
    Tendsto (fun r => cond r x a b) (𝓝[<] 1) (𝓝 0) := by
  rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · have := ((end_above h2).sub (end_above h1)).div_const allArea
    rwa [sub_self, zero_div] at this
  · have := ((end_below h2).sub (end_below h1)).div_const allArea
    rwa [sub_self, zero_div] at this

/-- **Lemma 4** of copulas.rst: one series seen, at an end of the range of the other. -/
lemma cond_end {x : ℝ} {a b : EReal} (h : a = x ∧ (x : EReal) < b ∨ a < x ∧ b = x) :
    Tendsto (fun r => cond r x a b) (𝓝[<] 1) (𝓝 (1 / 2)) := by
  have p := allArea_pos.ne'
  rcases h with ⟨rfl, h2⟩ | ⟨h1, rfl⟩
  · have := ((end_above h2).sub (end_at x)).div_const allArea
    have e : (allArea - allArea / 2) / allArea = 1 / 2 := by field_simp; norm_num
    rwa [e] at this
  · have := ((end_at x).sub (end_below h1)).div_const allArea
    have e : (allArea / 2 - 0) / allArea = 1 / 2 := by field_simp; simp
    rwa [e] at this

/-! ## Rows that are ruled out -/

/-- The tail of the normal law past `δ / s` is at most `e^(-δ²/(2 s²))`. -/
lemma tail_small {δ : ℝ} (hδ : 0 < δ) : ∀ᶠ r in 𝓝[<] (1 : ℝ), ∀ z ≤ -(δ / spread r),
    area z ≤ Real.exp (-(δ ^ 2 / 2) / spread r ^ 2) := by
  have big := (tendsto_inv_nhdsGT_zero.comp spread_to_zero).const_mul_atTop hδ
  filter_upwards [big.eventually_ge_atTop 1, near_one'] with r h1 hr z hz
  have s := spread_pos hr
  simp only [Function.comp, ← div_eq_mul_inv] at h1
  refine (area_le_bell (by linarith)).trans ?_
  rw [bell]
  refine Real.exp_le_exp.mpr ?_
  have : (δ / spread r) ^ 2 ≤ z ^ 2 := by nlinarith
  rw [div_pow] at this
  have e : -(δ ^ 2 / 2) / spread r ^ 2 = -(δ ^ 2 / spread r ^ 2) / 2 := by ring
  rw [e]; linarith

lemma cond_nonneg {r x : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {a b : EReal} (h : a < b) :
    0 < cond r x a b := normalChance_pos (spread_pos hr) h

lemma cond_le_one {r x : ℝ} (a b : EReal) : cond r x a b ≤ 1 := by
  rw [cond, normalChance, div_le_one allArea_pos]
  linarith [areaE_le (std (r * x) (spread r) b), areaE_nonneg (std (r * x) (spread r) a)]

lemma cond_le_below {r x : ℝ} (a b : EReal) :
    cond r x a b ≤ areaE (std (r * x) (spread r) b) / allArea :=
  div_le_div_of_nonneg_right (by linarith [areaE_nonneg (std (r * x) (spread r) a)]) allArea_pos.le

lemma cond_le_above {r x : ℝ} (a b : EReal) :
    cond r x a b ≤ (allArea - areaE (std (r * x) (spread r) a)) / allArea :=
  div_le_div_of_nonneg_right (by linarith [areaE_le (std (r * x) (spread r) b)]) allArea_pos.le

/-- Given any score `x ≤ m` below the range by `m < a`, evenly in `x`. -/
lemma cond_far_above {m : ℝ} {a : EReal} (h : (m : EReal) < a) (b : EReal) : ∃ d > 0, ∃ C > 0,
    ∀ᶠ r in 𝓝[<] (1 : ℝ), ∀ x ≤ m, cond r x a b ≤ C * Real.exp (-d / spread r ^ 2) := by
  have pA := allArea_pos
  induction a with
  | bot => exact absurd h not_lt_bot
  | top =>
    refine ⟨1, one_pos, 1, one_pos, Eventually.of_forall fun r x _ => ?_⟩
    refine (cond_le_above ⊤ b).trans ?_
    simp only [std_top, areaE_top, sub_self, zero_div]
    positivity
  | coe a =>
    have h : m < a := EReal.coe_lt_coe_iff.mp h
    set δ := (a - m) / 2 with hδ
    have δ0 : 0 < δ := by rw [hδ]; linarith
    refine ⟨δ ^ 2 / 2, by positivity, 1 / allArea, by positivity, ?_⟩
    have n : Tendsto (fun r : ℝ => a - r * m) (𝓝[<] 1) (𝓝 (a - m)) := by
      simpa using (to_one.mul_const m).const_sub a
    filter_upwards [tail_small δ0, n.eventually_const_le (show δ < a - m by rw [hδ]; linarith),
      near_one] with r h1 h2 hr x hx
    have s : 0 < spread r := spread_pos ⟨by linarith [hr.1], hr.2⟩
    refine (cond_le_above _ b).trans ?_
    simp only [std_coe, areaE_coe]
    rw [← area_neg, div_eq_mul_inv, mul_comm, ← one_div]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    rw [show -(δ ^ 2 / 2) / spread r ^ 2 = -(δ ^ 2 / 2) / spread r ^ 2 from rfl]
    refine h1 _ (neg_le_neg (div_le_div_of_nonneg_right ?_ s.le))
    nlinarith [hr.1]

/-- The same for scores `x ≥ m` above the range. -/
lemma cond_far_below {m : ℝ} {b : EReal} (h : b < m) (a : EReal) : ∃ d > 0, ∃ C > 0,
    ∀ᶠ r in 𝓝[<] (1 : ℝ), ∀ x ≥ m, cond r x a b ≤ C * Real.exp (-d / spread r ^ 2) := by
  obtain ⟨d, hd, C, hC, h'⟩ := cond_far_above (m := -m) (a := -b)
    (by rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff.mpr h) (-a)
  refine ⟨d, hd, C, hC, h'.mono fun r hr x hx => ?_⟩
  have := hr (-x) (by linarith)
  rwa [cond, mul_neg, chance_flip] at this

/-! ## The four limits of rows seen in both series, and in none -/

/-- **Lemma 4** of copulas.rst: both seen at one score. -/
lemma tied_limit (a : ℝ) :
    Tendsto (fun r => gauss r a a * spread r) (𝓝[<] 1) (𝓝 (Real.exp (a ^ 2 / 2))) := by
  have : Tendsto (fun r : ℝ => Real.exp (r * a ^ 2 / (1 + r))) (𝓝[<] 1) (𝓝 (Real.exp (a ^ 2 / 2))) := by
    have h := ((to_one.mul_const (a ^ 2)).div (to_one.const_add 1) (by norm_num)).rexp
    have e : 1 * a ^ 2 / (1 + 1) = a ^ 2 / 2 := by norm_num
    rwa [e] at h
  refine this.congr' ?_
  filter_upwards [near_one'] with r hr
  have p := one_sub_pos hr
  have s : (1 - r ^ 2) ^ (-(1 / 2) : ℝ) * spread r = 1 := by
    rw [spread, Real.sqrt_eq_rpow, ← Real.rpow_add p]; norm_num
  have e : -(r ^ 2 * (a ^ 2 + a ^ 2) - 2 * r * a * a) / (2 * (1 - r ^ 2)) = r * a ^ 2 / (1 + r) := by
    have h1 : 1 + r ≠ 0 := by linarith [hr.1]
    have h2 := p.ne'
    rw [div_eq_div_iff (by positivity) h1]; ring
  rw [gauss, e]
  linear_combination -Real.exp (r * a ^ 2 / (1 + r)) * s

/-- **Lemma 4** of copulas.rst, the formula. -/
theorem gauss_formula {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (a b : ℝ) :
    Real.log (gauss r a b) = -(1 / 2) * Real.log (1 - r ^ 2) - r * (a - b) ^ 2 / (2 * (1 - r ^ 2))
      + r * (a ^ 2 + b ^ 2) / (2 * (1 + r)) := by
  have h1 : 1 + r ≠ 0 := by linarith [hr.1]
  have h2 := (one_sub_pos hr).ne'
  rw [log_gauss hr]
  have : 1 - r ≠ 0 := by linarith [hr.2]
  have e : 1 - r ^ 2 = (1 + r) * (1 - r) := by ring
  rw [e]
  field_simp
  ring

/-- **Lemma 4** of copulas.rst: both seen, at different scores. -/
lemma apart_small {a b : ℝ} (h : a ≠ b) : ∃ d > 0, ∃ C > 0, ∀ᶠ r in 𝓝[<] (1 : ℝ),
    gauss r a b * spread r ≤ C * Real.exp (-d / spread r ^ 2) := by
  have sq : 0 < (a - b) ^ 2 := by positivity
  refine ⟨(a - b) ^ 2 / 4, by positivity, Real.exp (a ^ 2 + b ^ 2), Real.exp_pos _, ?_⟩
  filter_upwards [near_one] with r hr
  have hr' : r ∈ Ioo (-1 : ℝ) 1 := ⟨by linarith [hr.1], hr.2⟩
  have p := one_sub_pos hr'
  have s := spread_pos hr'
  have g : 0 < gauss r a b := mul_pos (Real.rpow_pos_of_pos p _) (Real.exp_pos _)
  rw [← Real.exp_add, ← Real.log_le_iff_le_exp (mul_pos g s), Real.log_mul g.ne' s.ne',
    gauss_formula hr', spread_sq hr']
  have ls : Real.log (spread r) = 1 / 2 * Real.log (1 - r ^ 2) := by
    rw [spread, Real.log_sqrt p.le]; ring
  rw [ls]
  have k1 : r * (a ^ 2 + b ^ 2) / (2 * (1 + r)) ≤ a ^ 2 + b ^ 2 := by
    rw [div_le_iff₀ (by linarith [hr.1])]
    nlinarith [hr.1, hr.2, sq_nonneg a, sq_nonneg b]
  have k2 : (a - b) ^ 2 / 4 / (1 - r ^ 2) ≤ r * (a - b) ^ 2 / (2 * (1 - r ^ 2)) := by
    rw [div_div, div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [hr.1, mul_pos sq p]
  have k3 : -((a - b) ^ 2 / 4) / (1 - r ^ 2) = -((a - b) ^ 2 / 4 / (1 - r ^ 2)) := by ring
  rw [k3]
  linarith

lemma inside_nonneg (a b : EReal) (x : ℝ) : 0 ≤ inside a b x := by
  unfold inside; split_ifs <;> norm_num

lemma inside_le (a b : EReal) (x : ℝ) : inside a b x ≤ 1 := by
  unfold inside; split_ifs <;> norm_num

lemma measurable_inside (a b : EReal) : Measurable (inside a b) := by
  classical
  have : MeasurableSet {x : ℝ | a < x ∧ (x : EReal) < b} :=
    (measurableSet_lt measurable_const measurable_coe_real_ereal).inter
      (measurableSet_lt measurable_coe_real_ereal measurable_const)
  exact Measurable.ite this measurable_const measurable_const

lemma continuous_cond {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (a b : EReal) :
    Continuous fun x => cond r x a b := by
  have one : ∀ e : EReal, Continuous fun x : ℝ => areaE (std (r * x) (spread r) e) := fun e =>
    continuous_iff_continuousAt.mpr fun x =>
      ContinuousAt.comp (g := fun q : ℝ × ℝ => areaE (std q.2 q.1 e))
        (f := fun x : ℝ => (spread r, r * x)) (continuousAt_areaE (spread_pos hr) e) (by fun_prop)
  exact ((one b).sub (one a)).div_const _

/-- What is under the integral of a row seen in no series is at most the normal curve. -/
lemma under_le {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (a b c d : EReal) (hcd : c < d) (x : ℝ) :
    ‖inside a b x * bell x * cond r x c d‖ ≤ bell x := by
  have h1 := inside_nonneg a b x
  have h2 := inside_le a b x
  have h3 := (bell_pos x).le
  have h4 := (cond_nonneg (x := x) hr hcd).le
  have h5 := cond_le_one (r := r) (x := x) c d
  rw [Real.norm_of_nonneg (mul_nonneg (mul_nonneg h1 h3) h4)]
  calc inside a b x * bell x * cond r x c d ≤ 1 * bell x * 1 :=
        mul_le_mul (mul_le_mul_of_nonneg_right h2 h3) h5 h4 (by linarith)
    _ = bell x := by ring

lemma under_measurable {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (a b c d : EReal) :
    AEStronglyMeasurable (fun x => inside a b x * bell x * cond r x c d) volume :=
  (((measurable_inside a b).mul continuous_bell.measurable).mul
    (continuous_cond hr c d).measurable).aestronglyMeasurable

lemma under_integrable {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (a b c d : EReal) (hcd : c < d) :
    Integrable (fun x => inside a b x * bell x * cond r x c d) :=
  integrable_bell.mono' (under_measurable hr a b c d)
    (Eventually.of_forall (under_le hr a b c d hcd))

/-- **Theorem 1** of copulas.rst, a row seen in none that has room: its likelihood tends to the
chance that one normal score is in both ranges. -/
lemma room_limit (a b c d : EReal) (hcd : c < d) :
    Tendsto (fun r => ∫ x, inside a b x * bell x * cond r x c d) (𝓝[<] 1)
      (𝓝 (∫ x, inside a b x * bell x * inside c d x)) := by
  refine tendsto_integral_filter_of_dominated_convergence bell
    (near_one'.mono fun r hr => under_measurable hr a b c d)
    (near_one'.mono fun r hr => Eventually.of_forall (under_le hr a b c d hcd)) integrable_bell ?_
  -- but at the two ends of the second range
  have ae : ∀ e : EReal, ∀ᵐ x : ℝ, (x : EReal) ≠ e := by
    intro e
    induction e with
    | bot => exact Eventually.of_forall fun x => EReal.coe_ne_bot x
    | top => exact Eventually.of_forall fun x => EReal.coe_ne_top x
    | coe e =>
      filter_upwards [compl_mem_ae_iff.mpr (measure_singleton e)] with x hx h
      exact hx (EReal.coe_eq_coe_iff.mp h)
  filter_upwards [ae c, ae d] with x h1 h2
  refine Tendsto.const_mul _ ?_
  unfold inside
  split_ifs with h
  · exact cond_inside h.1 h.2
  · rcases lt_or_gt_of_ne h1 with h1 | h1
    · exact cond_outside (Or.inl ⟨h1, h1.trans hcd⟩)
    · rcases lt_or_gt_of_ne h2 with h2 | h2
      · exact absurd ⟨h1, h2⟩ h
      · exact cond_outside (Or.inr ⟨h1, h2⟩)

/-- That chance is above 0 where the ranges share an interval. -/
lemma room_pos {a b c d : EReal} {x y : ℝ} (hxy : x < y) (h1 : a ≤ x) (h2 : (y : EReal) ≤ b)
    (h3 : c ≤ x) (h4 : (y : EReal) ≤ d) : 0 < ∫ x, inside a b x * bell x * inside c d x := by
  have nn : ∀ z, 0 ≤ inside a b z * bell z * inside c d z := fun z =>
    mul_nonneg (mul_nonneg (inside_nonneg _ _ z) (bell_pos z).le) (inside_nonneg _ _ z)
  have int : Integrable fun z => inside a b z * bell z * inside c d z := by
    refine integrable_bell.mono' (((measurable_inside a b).mul continuous_bell.measurable).mul
      (measurable_inside c d)).aestronglyMeasurable (Eventually.of_forall fun z => ?_)
    rw [Real.norm_of_nonneg (nn z)]
    have p := (bell_pos z).le
    calc _ ≤ 1 * bell z * 1 := mul_le_mul (mul_le_mul_of_nonneg_right (inside_le _ _ z) p)
          (inside_le _ _ z) (inside_nonneg _ _ z) (by linarith)
      _ = _ := by ring
  rw [integral_pos_iff_support_of_nonneg nn int]
  refine lt_of_lt_of_le ?_ (measure_mono (s := Ioo x y) fun z hz => ?_)
  · rw [Real.volume_Ioo]; exact ENNReal.ofReal_pos.mpr (by linarith)
  · have z1 : (x : EReal) < z := EReal.coe_lt_coe_iff.mpr hz.1
    have z2 : (z : EReal) < y := EReal.coe_lt_coe_iff.mpr hz.2
    have e1 : inside a b z = 1 := by
      unfold inside; exact ite_eq_left ⟨h1.trans_lt z1, z2.trans_le h2⟩
    have e2 : inside c d z = 1 := by
      unfold inside; exact ite_eq_left ⟨h3.trans_lt z1, z2.trans_le h4⟩
    simp only [Function.mem_support, e1, e2, one_mul, mul_one]
    exact (bell_pos z).ne'

/-- **Theorem 1** of copulas.rst, a row seen in none whose ranges are apart. -/
lemma ranges_apart {a b c d : EReal} (hab : a < b) (hcd : c < d) (h : b < c ∨ d < a) :
    ∃ e > 0, ∃ C > 0, ∀ᶠ r in 𝓝[<] (1 : ℝ),
      ∫ x, inside a b x * bell x * cond r x c d ≤ C * Real.exp (-e / spread r ^ 2) := by
  -- a bound for the chance given any score in the first range
  have key : ∃ e > 0, ∃ C > 0, ∀ᶠ r in 𝓝[<] (1 : ℝ), ∀ x : ℝ, a < x → (x : EReal) < b →
      cond r x c d ≤ C * Real.exp (-e / spread r ^ 2) := by
    rcases h with h | h
    · have hb : b ≠ ⊥ := (bot_le.trans_lt hab).ne'
      have hb' : b ≠ ⊤ := (h.trans_le le_top).ne
      lift b to ℝ using ⟨hb', hb⟩
      obtain ⟨e, he, C, hC, h'⟩ := cond_far_above h d
      exact ⟨e, he, C, hC, h'.mono fun r hr x _ hx => hr x (EReal.coe_lt_coe_iff.mp hx).le⟩
    · have ha : a ≠ ⊤ := (hab.trans_le le_top).ne
      have ha' : a ≠ ⊥ := (bot_le.trans_lt h).ne'
      lift a to ℝ using ⟨ha, ha'⟩
      obtain ⟨e, he, C, hC, h'⟩ := cond_far_below h c
      exact ⟨e, he, C, hC, h'.mono fun r hr x hx _ => hr x (EReal.coe_lt_coe_iff.mp hx).le⟩
  obtain ⟨e, he, C, hC, h'⟩ := key
  refine ⟨e, he, C * allArea, mul_pos hC allArea_pos, ?_⟩
  filter_upwards [h', near_one'] with r h1 hr
  have : ∫ x, inside a b x * bell x * cond r x c d
      ≤ ∫ x, C * Real.exp (-e / spread r ^ 2) * bell x := by
    refine integral_mono (under_integrable hr a b c d hcd) (integrable_bell.const_mul _) fun x => ?_
    have p := (bell_pos x).le
    have q : 0 < C * Real.exp (-e / spread r ^ 2) := by positivity
    simp only [inside]
    split_ifs with hx
    · rw [one_mul, mul_comm]
      exact mul_le_mul_of_nonneg_right (h1 x hx.1 hx.2) p
    · rw [zero_mul, zero_mul]; exact mul_nonneg q.le p
  refine this.trans (le_of_eq ?_)
  rw [integral_const_mul, allArea]; ring

end Surpyval.CopulasGauss

#print axioms Surpyval.CopulasGauss.gauss_formula
