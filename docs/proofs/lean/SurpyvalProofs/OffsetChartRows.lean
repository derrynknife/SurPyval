import SurpyvalProofs.OffsetCharts

/-!
# The two charts say what the offsets say

`farLogLik` and `nearLogLik` (`OffsetCharts.lean`) are the log-likelihood of the data, `offsetLogLik`, in other coordinates. The rows are of all four kinds, with late entry or without, and no window has an end;
`x1` is the first age at which, or by which, a unit is known to have failed (`OffsetData`).

* far, `s > 0`: at `(a, b)`, `b > 0`, the value is that of the Weibull with the offset `x1 - 1 / s`, the shape `b / s` and the scale `farScale s a b` (`far_is_offset`), and each Weibull with that offset is met
  (`offset_is_far`). At `s = 0` it is that of the Gumbel with the place `x1 - a / b` and the spread `1 / b` (`far_is_gumbel`, `gumbel_is_far`). There is no constant between the two.
* near: at `(a, b)`, `b > 0`, it is that of the Weibull with the offset `x1 - e^(-q)`, the shape `b` and the scale `e^(-a / b)` (`near_is_offset`, `offset_is_near`).
* So `offsetProfile rows x1 s` is the highest value over `(a, b)` of either (`profile_is_far`, `profile_is_near`, and `profile_at_best`, `profile_at_best_near` where there is a highest one).
* Both are continuous in all three numbers at once, also where the offset passes an age (`far_continuous`, `near_continuous`).
* Where all units were watched from the start both are concave in `(a, b)` (`far_concave`, `near_concave`).

Before that, `rayMean k t`, the mean of `r^k / (1 + t r)^(k + 1)` over `r` from 0 to 1. `y` of the far chart is `d` times the first of them, and its derivatives in `s` are the next two, also at `s = 0` (`farAge_mean`, `farAge_deriv`, `farAge_deriv2`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

/-! ## The means -/

/-- The mean of `r^k / (1 + t r)^(k + 1)` over `r` in `(0, 1)`. -/
noncomputable def rayMean (k : ℕ) (t : ℝ) : ℝ := ∫ r in (0:ℝ)..1, r ^ k / (1 + t * r) ^ (k + 1)

lemma ahead_pos {t r : ℝ} (ht : -1 < t) (hr : r ∈ Icc (0:ℝ) 1) : 0 < 1 + t * r := by
  rcases le_or_gt 0 t with h | h
  · have := mul_nonneg h hr.1; linarith
  · nlinarith [hr.1, hr.2]

lemma rayMean_cont {t : ℝ} (ht : -1 < t) (k : ℕ) : ContinuousOn (fun r : ℝ => r ^ k / (1 + t * r) ^ (k + 1)) (Icc 0 1) := by
  have c1 : Continuous fun r : ℝ => r ^ k := continuous_pow k
  have c2 : Continuous fun r : ℝ => (1 + t * r) ^ (k + 1) := (continuous_const.add (continuous_const.mul continuous_id)).pow (k + 1)
  exact c1.continuousOn.div c2.continuousOn fun r hr => (pow_pos (ahead_pos ht hr) _).ne'

lemma rayMean_integrable {t : ℝ} (ht : -1 < t) (k : ℕ) : IntervalIntegrable (fun r : ℝ => r ^ k / (1 + t * r) ^ (k + 1)) volume 0 1 :=
  ContinuousOn.intervalIntegrable (by rw [uIcc_of_le zero_le_one]; exact rayMean_cont ht k)

/-- Each is above 0. -/
lemma rayMean_pos {t : ℝ} (ht : -1 < t) (k : ℕ) : 0 < rayMean k t := by
  refine intervalIntegral.intervalIntegral_pos_of_pos_on (rayMean_integrable ht k) (fun r hr => ?_) one_pos
  exact div_pos (pow_pos hr.1 _) (pow_pos (ahead_pos ht ⟨hr.1.le, hr.2.le⟩) _)

/-- Each falls. -/
lemma rayMean_anti (k : ℕ) {t u : ℝ} (ht : -1 < t) (htu : t ≤ u) : rayMean k u ≤ rayMean k t := by
  refine intervalIntegral.integral_mono_on zero_le_one (rayMean_integrable (ht.trans_le htu) k) (rayMean_integrable ht k) fun r hr => ?_
  have h1 := ahead_pos ht hr
  refine div_le_div_of_nonneg_left (pow_nonneg hr.1 _) (pow_pos h1 _) (pow_le_pow_left₀ h1.le ?_ _)
  have := mul_le_mul_of_nonneg_right htu hr.1
  linarith

/-- The derivative of each is the next, times a number. -/
lemma rayMean_deriv {t : ℝ} (ht : -1 < t) (k : ℕ) : HasDerivAt (rayMean k) (-((k + 1 : ℕ) : ℝ) * rayMean (k + 1) t) t := by
  set c := (t + 1) / 2 with hc
  have hc0 : 0 < c := by rw [hc]; linarith
  have near : ∀ x ∈ Ioi ((t - 1) / 2), ∀ r ∈ Icc (0:ℝ) 1, min 1 c ≤ 1 + x * r := fun x hx r hr => by
    have hx : (t - 1) / 2 < x := hx
    rcases le_or_gt 0 x with h | h
    · exact (min_le_left _ _).trans (by linarith [mul_nonneg h hr.1])
    · refine (min_le_right _ _).trans ?_
      have : x * 1 ≤ x * r := mul_le_mul_of_nonpos_left hr.2 h.le
      rw [hc]; linarith
  have hm : 0 < min 1 c := lt_min one_pos hc0
  have sub : ∀ r ∈ uIoc (0:ℝ) 1, r ∈ Icc (0:ℝ) 1 := fun r hr => by
    rw [uIoc_of_le zero_le_one] at hr; exact ⟨hr.1.le, hr.2⟩
  have key := (intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (a := 0) (b := 1) (x₀ := t)
    (F := fun x r => r ^ k / (1 + x * r) ^ (k + 1)) (F' := fun x r => -((k + 1 : ℕ) : ℝ) * (r ^ (k + 1) / (1 + x * r) ^ (k + 1 + 1)))
    (s := Ioi ((t - 1) / 2)) (bound := fun _ => ((k + 1 : ℕ) : ℝ) * (1 / (min 1 c) ^ (k + 1 + 1))) (Ioi_mem_nhds (by linarith)) ?_ (rayMean_integrable ht k) ?_ ?_
    intervalIntegrable_const ?_).2
  · refine key.congr_deriv ?_
    rw [intervalIntegral.integral_const_mul]; rfl
  · filter_upwards [lt_mem_nhds ht] with x hx
    exact ((rayMean_integrable hx k).def').aestronglyMeasurable
  · exact (((rayMean_integrable ht (k + 1)).const_mul _).def').aestronglyMeasurable
  · refine Eventually.of_forall fun r hr x hx => ?_
    have h0 := near x hx r (sub r hr)
    have h1 : 0 < 1 + x * r := hm.trans_le h0
    have hr' := sub r hr
    rw [norm_mul, norm_neg, Real.norm_of_nonneg (by positivity), Real.norm_of_nonneg (div_nonneg (pow_nonneg hr'.1 _) (pow_pos h1 _).le)]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    exact div_le_div₀ zero_le_one (pow_le_one₀ hr'.1 hr'.2) (pow_pos hm _) (pow_le_pow_left₀ hm.le h0 _)
  · refine Eventually.of_forall fun r hr x hx => ?_
    have h1 : 0 < 1 + x * r := hm.trans_le (near x hx r (sub r hr))
    have d1 : HasDerivAt (fun x : ℝ => 1 + x * r) r x := by simpa using ((hasDerivAt_id x).mul_const r).const_add 1
    refine ((hasDerivAt_const x (r ^ k)).div (d1.pow (k + 1)) (pow_pos h1 _).ne').congr_deriv ?_
    have h2 := h1.ne'
    simp only [Nat.add_sub_cancel, Pi.pow_apply]
    field_simp
    ring

lemma rayMean_continuousAt {t : ℝ} (ht : -1 < t) (k : ℕ) : ContinuousAt (rayMean k) t := (rayMean_deriv ht k).continuousAt

/-- The first of them is `log (1 + t) / t`. -/
lemma rayMean_log {t : ℝ} (ht : -1 < t) : t * rayMean 0 t = log (1 + t) := by
  unfold rayMean
  rw [← intervalIntegral.integral_const_mul]
  have e : ∀ r ∈ uIcc (0:ℝ) 1, HasDerivAt (fun r => log (1 + t * r)) (t * (r ^ 0 / (1 + t * r) ^ (0 + 1))) r := fun r hr => by
    rw [uIcc_of_le zero_le_one] at hr
    have d1 : HasDerivAt (fun r : ℝ => 1 + t * r) t r := by simpa using ((hasDerivAt_id r).const_mul t).const_add 1
    refine (d1.log (ahead_pos ht hr).ne').congr_deriv ?_
    simp [div_eq_mul_inv]
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt e ((rayMean_integrable ht 0).const_mul t)]
  simp

/-- The second, away from 0: as the package works it out there. -/
lemma rayMean_one {t : ℝ} (ht : -1 < t) (h0 : t ≠ 0) : rayMean 1 t = (rayMean 0 t - 1 / (1 + t)) / t := by
  have h1 : 0 < 1 + t := by linarith
  have d1 := (hasDerivAt_id t).mul (rayMean_deriv ht 0)
  have d2 : HasDerivAt (fun t : ℝ => log (1 + t)) (1 / (1 + t)) t := ((hasDerivAt_id t).const_add 1).log h1.ne'
  have ev : (id * rayMean 0) =ᶠ[𝓝 t] fun t : ℝ => log (1 + t) := by
    filter_upwards [lt_mem_nhds ht] with x hx using rayMean_log hx
  have e := (d1.congr_of_eventuallyEq ev.symm).unique d2
  simp only [id, zero_add, Nat.cast_one] at e
  rw [← e]; field_simp; ring

/-- And the third. -/
lemma rayMean_two {t : ℝ} (ht : -1 < t) (h0 : t ≠ 0) : rayMean 2 t = (2 * rayMean 1 t - 1 / (1 + t) ^ 2) / (2 * t) := by
  have h1 : 0 < 1 + t := by linarith
  have d1 := (hasDerivAt_id t).mul (rayMean_deriv ht 1)
  have d2 := (rayMean_deriv ht 0).sub (((hasDerivAt_id t).const_add 1).inv h1.ne')
  have ev : (id * rayMean 1) =ᶠ[𝓝 t] (rayMean 0 - fun t : ℝ => (1 + t)⁻¹) := by
    filter_upwards [lt_mem_nhds ht, isOpen_ne.mem_nhds h0] with x hx hx0
    have := rayMean_one hx hx0
    simp only [Pi.mul_apply, Pi.sub_apply, id]
    rw [this]; field_simp
  have e := (d1.congr_of_eventuallyEq ev.symm).unique d2
  simp only [id, Nat.reduceAdd, Nat.cast_one, Nat.cast_ofNat, zero_add] at e
  have h2 : (1 + t) ≠ 0 := h1.ne'
  field_simp at e ⊢
  linear_combination -e

/-! ## `y` of the far chart and its derivatives -/

lemma farAge_mean {s d : ℝ} (h : 0 < 1 + s * d) : farAge s d = d * rayMean 0 (s * d) := by
  unfold farAge
  split_ifs with hs
  · rw [hs, zero_mul]; simp [rayMean]
  · have := rayMean_log (t := s * d) (by linarith)
    rw [← this]; field_simp

/-- The derivative of `y` in `s`, also at `s = 0`. -/
lemma farAge_deriv {s d : ℝ} (h : 0 < 1 + s * d) : HasDerivAt (fun s => farAge s d) (-(d ^ 2 * rayMean 1 (s * d))) s := by
  have c : ContinuousAt (fun s : ℝ => 1 + s * d) s := by fun_prop
  have ev : (fun s => farAge s d) =ᶠ[𝓝 s] fun s => d * rayMean 0 (s * d) := by
    filter_upwards [c.eventually (lt_mem_nhds h)] with x hx using farAge_mean hx
  have d1 : HasDerivAt (fun s : ℝ => s * d) d s := by simpa using (hasDerivAt_id s).mul_const d
  refine (((rayMean_deriv (t := s * d) (by linarith) 0).comp s d1).const_mul d |>.congr_of_eventuallyEq ev).congr_deriv ?_
  push_cast; ring

/-- And the second. -/
lemma farAge_deriv2 {s d : ℝ} (h : 0 < 1 + s * d) : HasDerivAt (fun s => -(d ^ 2 * rayMean 1 (s * d))) (2 * d ^ 3 * rayMean 2 (s * d)) s := by
  have d1 : HasDerivAt (fun s : ℝ => s * d) d s := by simpa using (hasDerivAt_id s).mul_const d
  refine ((((rayMean_deriv (t := s * d) (by linarith) 1).comp s d1).const_mul (d ^ 2)).neg).congr_deriv ?_
  push_cast; ring

/-- `y` rises with the age. -/
lemma farAge_lt {s d e : ℝ} (hs : 0 ≤ s) (hd : 0 < 1 + s * d) (hde : d < e) : farAge s d < farAge s e := by
  unfold farAge
  split_ifs with h0
  · exact hde
  · have hs : 0 < s := lt_of_le_of_ne hs (Ne.symm h0)
    have := mul_lt_mul_of_pos_left hde hs
    gcongr

lemma nearAge_lt {q d e : ℝ} (hd : 0 < d + exp (-q)) (hde : d < e) : nearAge q d < nearAge q e :=
  log_lt_log hd (by linarith)

/-! ## A Weibull with an offset in the charts -/

/-- The scale at `(a, b)` of the far chart. -/
noncomputable def farScale (s a b : ℝ) : ℝ := exp (-(s * a / b)) / s

lemma farScale_pos {s : ℝ} (hs : 0 < s) (a b : ℝ) : 0 < farScale s a b := by unfold farScale; positivity

section Same

variable {x1 s a b : ℝ} (hs : 0 < s) (hb : 0 < b)
include hs hb

lemma farCum_is (t : ℝ) : farCum x1 s a b t = offsetCum (x1 - 1 / s) (farScale s a b) (b / s) t := by
  have e : t - (x1 - 1 / s) = (1 + s * (t - x1)) / s := by field_simp; ring
  unfold farCum offsetCum
  rw [e]
  split_ifs with h
  · have h' : 0 < (1 + s * (t - x1)) / s := by positivity
    have e2 : (1 + s * (t - x1)) / s / farScale s a b = exp (log (1 + s * (t - x1)) + s * a / b) := by
      unfold farScale; rw [exp_add, exp_log h, exp_neg]; field_simp
    rw [max_eq_left h'.le, e2, ← exp_mul, farAge, ite_eq_right hs.ne']
    congr 1; field_simp; ring
  · rw [max_eq_right (div_nonpos_of_nonpos_of_nonneg (not_lt.mp h) hs.le), zero_div, zero_rpow (by positivity)]

lemma farHaz_is {t : ℝ} (h : 0 < 1 + s * (t - x1)) : farHaz x1 s a b t = hazAt t (x1 - 1 / s) (farScale s a b) (b / s) := by
  have e : t - (x1 - 1 / s) = (1 + s * (t - x1)) / s := by field_simp; ring
  have hA := farScale_pos hs a b
  have h' : 0 < (1 + s * (t - x1)) / s / farScale s a b := by positivity
  have e2 : log ((1 + s * (t - x1)) / s / farScale s a b) = log (1 + s * (t - x1)) + s * a / b := by
    have : (1 + s * (t - x1)) / s / farScale s a b = exp (log (1 + s * (t - x1)) + s * a / b) := by
      unfold farScale; rw [exp_add, exp_log h, exp_neg]; field_simp
    rw [this, log_exp]
  have e3 : log (b / s / farScale s a b) = log b + s * a / b := by
    have : b / s / farScale s a b = exp (log b + s * a / b) := by
      unfold farScale; rw [exp_add, exp_log hb, exp_neg]; field_simp
    rw [this, log_exp]
  unfold hazAt farHaz
  rw [e, log_mul (by positivity) (rpow_pos_of_pos h' _).ne', log_rpow h', e2, e3, farAge, ite_eq_right hs.ne']
  field_simp; ring

end Same

lemma nearCum_is {x1 q a b : ℝ} (hb : 0 < b) (t : ℝ) : nearCum x1 q a b t = offsetCum (x1 - exp (-q)) (exp (-(a / b))) b t := by
  have e : t - (x1 - exp (-q)) = t - x1 + exp (-q) := by ring
  unfold nearCum offsetCum
  rw [e]
  split_ifs with h
  · have e2 : (t - x1 + exp (-q)) / exp (-(a / b)) = exp (nearAge q (t - x1) + a / b) := by
      unfold nearAge; rw [exp_add, exp_log h, exp_neg (a / b)]; field_simp
    rw [max_eq_left h.le, e2, ← exp_mul]
    congr 1; field_simp; ring
  · rw [max_eq_right (not_lt.mp h), zero_div, zero_rpow hb.ne']

lemma nearHaz_is {x1 q a b : ℝ} (hb : 0 < b) {t : ℝ} (h : 0 < t - x1 + exp (-q)) :
    nearHaz x1 q a b t = hazAt t (x1 - exp (-q)) (exp (-(a / b))) b := by
  have e : t - (x1 - exp (-q)) = t - x1 + exp (-q) := by ring
  have h' : 0 < (t - x1 + exp (-q)) / exp (-(a / b)) := by positivity
  have e2 : log ((t - x1 + exp (-q)) / exp (-(a / b))) = nearAge q (t - x1) + a / b := by
    rw [log_div h.ne' (exp_ne_zero _), log_exp]; unfold nearAge; ring
  have e3 : log (b / exp (-(a / b))) = log b + a / b := by rw [log_div hb.ne' (exp_ne_zero _), log_exp]; ring
  unfold hazAt nearHaz
  rw [e, log_mul (by positivity) (rpow_pos_of_pos h' _).ne', log_rpow h', e2, e3]
  field_simp; ring

/-- What a row adds depends on the log hazard at the age of a failure only. -/
lemma value_congr {row : OffsetRow} {g g' D D' : ℝ → ℝ} (hg : ∀ x, row.seen = .failedAt x → g x = g' x) (hD : ∀ t, D t = D' t) :
    row.value g D = row.value g' D' := by
  obtain rfl : D = D' := funext hD
  unfold OffsetRow.value
  cases h : row.seen with
  | failedAt x => simp only [hg x h]
  | _ => rfl

section Data

variable {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1)
include H

omit H in
/-- An offset before `x1` is before each failure at a known age. -/
lemma after_failure (H : OffsetData rows x1) {gamma : ℝ} (hg : gamma < x1) {row : OffsetRow} (hrow : row ∈ rows) {x : ℝ} (e : row.seen = .failedAt x) : gamma < x := by
  have := H.after hg row hrow
  unfold OffsetRow.After OffsetRow.knownBy at this; rw [e] at this
  exact WithTop.coe_lt_coe.mp this

/-- **The far chart, for `s > 0`.** At `(a, b)`, `b > 0`, its value is the log-likelihood of the Weibull with the offset `x1 - 1 / s`, the scale `farScale s a b` and the shape `b / s`. -/
theorem far_is_offset {s a b : ℝ} (hs : 0 < s) (hb : 0 < b) :
    farLogLik rows x1 s a b = offsetLogLik rows (x1 - 1 / s) (farScale s a b) (b / s) := by
  have hg : x1 - 1 / s < x1 := by have := one_div_pos.mpr hs; linarith
  unfold farLogLik offsetLogLik lawLogLik
  congr 1
  refine List.map_congr_left fun row hrow => ?_
  rw [offset_value (H.legal row hrow) (H.noEnd row hrow) (H.after hg row hrow) (farScale_pos hs a b) (by positivity)]
  refine value_congr (fun x e => farHaz_is hs hb ?_) fun t => ?_
  · have h1 := after_failure H hg hrow e
    have : 0 < s * (x - (x1 - 1 / s)) := mul_pos hs (by linarith)
    have e : s * (x - (x1 - 1 / s)) = 1 + s * (x - x1) := by field_simp; ring
    rwa [e] at this
  · rw [funext (farCum_is (x1 := x1) (a := a) hs hb)]

/-- And each Weibull with that offset is met, at one `(a, b)`. -/
theorem offset_is_far {s alpha beta : ℝ} (hs : 0 < s) (ha : 0 < alpha) (hb : 0 < beta) :
    offsetLogLik rows (x1 - 1 / s) alpha beta = farLogLik rows x1 s (-(beta * log (s * alpha))) (beta * s) := by
  rw [far_is_offset H hs (by positivity)]
  have e : farScale s (-(beta * log (s * alpha))) (beta * s) = alpha := by
    unfold farScale
    rw [show -(s * -(beta * log (s * alpha)) / (beta * s)) = log (s * alpha) by field_simp, exp_log (by positivity)]
    field_simp
  rw [e, mul_div_cancel_right₀ _ hs.ne']

/-- **The far chart at `s = 0`** is the Gumbel with the place `x1 - a / b` and the spread `1 / b`. -/
theorem far_is_gumbel {a b : ℝ} (hb : 0 < b) : farLogLik rows x1 0 a b = lawLogLik rows (gumbel (x1 - a / b) (1 / b)) := by
  unfold farLogLik lawLogLik
  congr 1
  refine List.map_congr_left fun row hrow => ?_
  have e : ∀ t, a + b * (t - x1) = (t - (x1 - a / b)) / (1 / b) := fun t => by field_simp; ring
  rw [gumbel_value (H.legal row hrow) (H.noEnd row hrow) (by positivity)]
  refine value_congr (fun x _ => ?_) fun t => ?_
  · unfold farHaz farAge
    simp only [ite_true, zero_mul, add_zero, log_one, sub_zero]
    rw [← e, one_div, log_inv]; ring
  · congr 1; funext t
    unfold farCum farAge
    simp only [ite_true, zero_mul, add_zero, zero_lt_one]
    rw [e]

theorem gumbel_is_far {mu sigma : ℝ} (hs : 0 < sigma) : lawLogLik rows (gumbel mu sigma) = farLogLik rows x1 0 ((x1 - mu) / sigma) (1 / sigma) := by
  rw [far_is_gumbel H (by positivity)]
  congr 2
  · field_simp; ring
  · field_simp

/-- **The near chart.** At `(a, b)`, `b > 0`, its value is the log-likelihood of the Weibull with the offset `x1 - e^(-q)`, the scale `e^(-a / b)` and the shape `b`. -/
theorem near_is_offset {q a b : ℝ} (hb : 0 < b) : nearLogLik rows x1 q a b = offsetLogLik rows (x1 - exp (-q)) (exp (-(a / b))) b := by
  have hg : x1 - exp (-q) < x1 := by have := exp_pos (-q); linarith
  unfold nearLogLik offsetLogLik lawLogLik
  congr 1
  refine List.map_congr_left fun row hrow => ?_
  rw [offset_value (H.legal row hrow) (H.noEnd row hrow) (H.after hg row hrow) (exp_pos _) hb]
  refine value_congr (fun x e => nearHaz_is hb ?_) fun t => ?_
  · have h1 := after_failure H hg hrow e; linarith
  · rw [funext (nearCum_is (x1 := x1) (a := a) hb)]

theorem offset_is_near {q alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) :
    offsetLogLik rows (x1 - exp (-q)) alpha beta = nearLogLik rows x1 q (-(beta * log alpha)) beta := by
  rw [near_is_offset H hb, show -(-(beta * log alpha) / beta) = log alpha by field_simp, exp_log ha]

/-! ## The profile -/

/-- **The profile is the highest value in the far chart**, at `s = 0` too. -/
theorem profile_is_far {s : ℝ} (hs : 0 ≤ s) : offsetProfile rows x1 s = sSup {y | ∃ a b, 0 < b ∧ y = farLogLik rows x1 s a b} := by
  unfold offsetProfile
  split_ifs with h
  · congr 1; ext y; constructor
    · rintro ⟨a, b, ha, hb, rfl⟩; exact ⟨_, _, by positivity, offset_is_far H h ha hb⟩
    · rintro ⟨a, b, hb, rfl⟩; exact ⟨_, _, farScale_pos h a b, by positivity, far_is_offset H h hb⟩
  · obtain rfl : s = 0 := le_antisymm (not_lt.mp h) hs
    congr 1; ext y; constructor
    · rintro ⟨mu, sigma, hs, rfl⟩; exact ⟨_, _, by positivity, gumbel_is_far H hs⟩
    · rintro ⟨a, b, hb, rfl⟩; exact ⟨_, _, by positivity, far_is_gumbel H hb⟩

/-- **And in the near chart**, at `s = e^q`. -/
theorem profile_is_near (q : ℝ) : offsetProfile rows x1 (exp q) = sSup {y | ∃ a b, 0 < b ∧ y = nearLogLik rows x1 q a b} := by
  unfold offsetProfile
  rw [ite_eq_left (exp_pos q), one_div, ← exp_neg]
  congr 1; ext y; constructor
  · rintro ⟨a, b, ha, hb, rfl⟩; exact ⟨_, _, hb, offset_is_near H ha hb⟩
  · rintro ⟨a, b, hb, rfl⟩; exact ⟨_, _, exp_pos _, hb, near_is_offset H hb⟩

/-- Where `(a, b)` is the best at `s`, the profile is the value there. -/
theorem profile_at_best {s a b : ℝ} (hs : 0 ≤ s) (hb : 0 < b) (best : ∀ a' b', 0 < b' → farLogLik rows x1 s a' b' ≤ farLogLik rows x1 s a b) :
    offsetProfile rows x1 s = farLogLik rows x1 s a b := by
  rw [profile_is_far H hs]
  refine IsGreatest.csSup_eq ⟨⟨a, b, hb, rfl⟩, ?_⟩
  rintro y ⟨a', b', hb', rfl⟩; exact best a' b' hb'

theorem profile_at_best_near {q a b : ℝ} (hb : 0 < b) (best : ∀ a' b', 0 < b' → nearLogLik rows x1 q a' b' ≤ nearLogLik rows x1 q a b) :
    offsetProfile rows x1 (exp q) = nearLogLik rows x1 q a b := by
  rw [profile_is_near H q]
  refine IsGreatest.csSup_eq ⟨⟨a, b, hb, rfl⟩, ?_⟩
  rintro y ⟨a', b', hb', rfl⟩; exact best a' b' hb'

/-! ## Continuous -/

/-- **The far chart is continuous in `s`, `a` and `b` at once**, for `s ≥ 0` and `b > 0`, also where the offset passes the age of a unit, and at `s = 0`. -/
theorem far_continuous {p : ℝ × ℝ × ℝ} (hs : 0 ≤ p.1) (hb : 0 < p.2.2) : ContinuousAt (fun p : ℝ × ℝ × ℝ => farLogLik rows x1 p.1 p.2.1 p.2.2) p := by
  have c1 : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.1) p := continuousAt_fst
  have c2 : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.1) p := (continuous_fst.comp continuous_snd).continuousAt
  have c3 : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.2) p := (continuous_snd.comp continuous_snd).continuousAt
  rcases hs.lt_or_eq with hs | hs
  · -- an offset
    have ev : (fun p : ℝ × ℝ × ℝ => farLogLik rows x1 p.1 p.2.1 p.2.2) =ᶠ[𝓝 p]
        fun p => offsetLogLik rows (x1 - 1 / p.1) (farScale p.1 p.2.1 p.2.2) (p.2.2 / p.1) := by
      filter_upwards [c1.eventually (lt_mem_nhds hs), c3.eventually (lt_mem_nhds hb)] with q h1 h2 using far_is_offset H h1 h2
    refine ContinuousAt.congr ?_ ev.symm
    have c : ContinuousAt (fun p : ℝ × ℝ × ℝ => (x1 - 1 / p.1, farScale p.1 p.2.1 p.2.2, p.2.2 / p.1)) p := by
      refine (continuousAt_const.sub (continuousAt_const.div c1 hs.ne')).prodMk (ContinuousAt.prodMk ?_ (c3.div c1 hs.ne'))
      exact (((c1.mul c2).div c3 hb.ne').neg.rexp).div c1 hs.ne'
    have hg : x1 - 1 / p.1 < x1 := by have := one_div_pos.mpr hs; linarith
    exact ContinuousAt.comp (g := fun p : ℝ × ℝ × ℝ => offsetLogLik rows p.1 p.2.1 p.2.2) (f := fun p : ℝ × ℝ × ℝ => (x1 - 1 / p.1, farScale p.1 p.2.1 p.2.2, p.2.2 / p.1))
      (offset_continuous H ⟨hg, farScale_pos hs _ _, by positivity⟩) c
  · -- the Gumbel
    have one : ∀ d : ℝ, 0 < 1 + p.1 * d := fun d => by rw [← hs]; simp
    have cw : ∀ d : ℝ, ContinuousAt (fun q : ℝ × ℝ × ℝ => 1 + q.1 * d) p := fun d => continuousAt_const.add (c1.mul continuousAt_const)
    have cy : ∀ d : ℝ, ContinuousAt (fun q : ℝ × ℝ × ℝ => farAge q.1 d) p := fun d =>
      ContinuousAt.comp (g := fun s => farAge s d) (f := fun q : ℝ × ℝ × ℝ => q.1) (farAge_deriv (one d)).continuousAt c1
    have cc : ∀ t, Tendsto (fun q : ℝ × ℝ × ℝ => farCum x1 q.1 q.2.1 q.2.2 t) (𝓝 p) (𝓝 (farCum x1 p.1 p.2.1 p.2.2 t)) := fun t => by
      have ev : (fun q : ℝ × ℝ × ℝ => farCum x1 q.1 q.2.1 q.2.2 t) =ᶠ[𝓝 p] fun q => exp (q.2.1 + q.2.2 * farAge q.1 (t - x1)) := by
        filter_upwards [(cw (t - x1)).eventually (lt_mem_nhds (one (t - x1)))] with q hq
        unfold farCum; rw [ite_eq_left hq]
      exact (ContinuousAt.congr ((c2.add (c3.mul (cy (t - x1)))).rexp) ev.symm).tendsto
    have up : ∀ t t', t < t' → farCum x1 p.1 p.2.1 p.2.2 t < farCum x1 p.1 p.2.1 p.2.2 t' := fun t t' h => by
      unfold farCum; rw [ite_eq_left (one _), ite_eq_left (one _)]
      have := mul_lt_mul_of_pos_left (farAge_lt (s := p.1) hs.le (one (t - x1)) (by linarith : t - x1 < t' - x1)) hb
      exact exp_lt_exp.mpr (by linarith)
    refine sum_tendsto fun row hrow => value_tendsto (fun x _ => ?_) (since_tendsto cc row.l) (fun x e => ?_) fun u v e => ?_
    · exact ((c2.add (c3.log hb.ne')).add (c3.mul (cy (x - x1)))).sub ((cw (x - x1)).log (one _).ne')
    · have hl := (H.legal row hrow).2
      rw [e] at hl
      unfold since
      generalize row.l = l at hl
      induction l with
      | bot => simp only [entryHaz, sub_zero]; unfold farCum; rw [ite_eq_left (one _)]; exact exp_pos _
      | coe l => exact sub_pos.mpr (up _ _ (WithBot.coe_lt_coe.mp hl.1))
    · have hl := (H.legal row hrow).2
      rw [e] at hl
      exact sub_lt_sub_right (up _ _ hl.2.1) _

/-- **So is the near chart**, for every `q`. -/
theorem near_continuous {p : ℝ × ℝ × ℝ} (hb : 0 < p.2.2) : ContinuousAt (fun p : ℝ × ℝ × ℝ => nearLogLik rows x1 p.1 p.2.1 p.2.2) p := by
  have c1 : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.1) p := continuousAt_fst
  have c2 : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.1) p := (continuous_fst.comp continuous_snd).continuousAt
  have c3 : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.2) p := (continuous_snd.comp continuous_snd).continuousAt
  have ev : (fun p : ℝ × ℝ × ℝ => nearLogLik rows x1 p.1 p.2.1 p.2.2) =ᶠ[𝓝 p] fun p => offsetLogLik rows (x1 - exp (-p.1)) (exp (-(p.2.1 / p.2.2))) p.2.2 := by
    filter_upwards [c3.eventually (lt_mem_nhds hb)] with q h2 using near_is_offset H h2
  refine ContinuousAt.congr ?_ ev.symm
  have c : ContinuousAt (fun p : ℝ × ℝ × ℝ => (x1 - exp (-p.1), exp (-(p.2.1 / p.2.2)), p.2.2)) p :=
    (continuousAt_const.sub c1.neg.rexp).prodMk (((c2.div c3 hb.ne').neg.rexp).prodMk c3)
  have hg : x1 - exp (-p.1) < x1 := by have := exp_pos (-p.1); linarith
  exact ContinuousAt.comp (g := fun p : ℝ × ℝ × ℝ => offsetLogLik rows p.1 p.2.1 p.2.2) (f := fun p : ℝ × ℝ × ℝ => (x1 - exp (-p.1), exp (-(p.2.1 / p.2.2)), p.2.2))
    (offset_continuous H ⟨hg, exp_pos _, hb⟩) c

/-! ## Concave where all units were watched from the start -/

omit H in
/-- the points with `b > 0` -/
lemma up_convex : Convex ℝ {p : ℝ × ℝ | 0 < p.2} := fun p hp q hq a b ha hb hab => by
  have hp : 0 < p.2 := hp
  have hq : 0 < q.2 := hq
  change 0 < a * p.2 + b * q.2
  rcases ha.eq_or_lt with h | h
  · rw [← h, zero_add] at hab; rw [← h, hab]; linarith
  · have := mul_pos h hp
    have := mul_nonneg hb hq.le
    linarith

omit H in
lemma line_concave {g : ℝ → ℝ} (hg : ConcaveOn ℝ univ g) (y : ℝ) : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => g (p.1 + p.2 * y) := by
  refine ⟨up_convex, fun p _ q _ a b ha hb hab => ?_⟩
  have h := hg.2 (mem_univ (p.1 + p.2 * y)) (mem_univ (q.1 + q.2 * y)) ha hb hab
  have e : (a • p + b • q).1 + (a • p + b • q).2 * y = a • (p.1 + p.2 * y) + b • (q.1 + q.2 * y) := by
    simp only [Prod.fst_add, Prod.smul_fst, Prod.snd_add, Prod.smul_snd, smul_eq_mul]; ring
  simp only [e]; exact h

omit H in
lemma sum_concave {ι : Type*} {l : List ι} {S : Set (ℝ × ℝ)} (hS : Convex ℝ S) {f : ι → ℝ × ℝ → ℝ} (h : ∀ i ∈ l, ConcaveOn ℝ S (f i)) :
    ConcaveOn ℝ S fun p => (l.map fun i => f i p).sum := by
  induction l with
  | nil => simpa using concaveOn_const (0:ℝ) hS
  | cons i l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h i List.mem_cons_self).add (ih fun j hj => h j (List.mem_cons_of_mem _ hj))

omit H in
lemma pair_concave {y y' : ℝ} (hy : y < y') :
    ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => log (exp (-exp (p.1 + p.2 * y)) - exp (-exp (p.1 + p.2 * y'))) := by
  refine concaveOn_iff_forall_pos.mpr ⟨up_convex, fun p hp q hq a b ha hb hab => ?_⟩
  have z1 : p.1 + p.2 * y < p.1 + p.2 * y' := by have := mul_lt_mul_of_pos_left hy hp; linarith
  have z2 : q.1 + q.2 * y < q.1 + q.2 * y' := by have := mul_lt_mul_of_pos_left hy hq; linarith
  have es : ∀ y, (a • p + b • q).1 + (a • p + b • q).2 * y = a * (p.1 + p.2 * y) + b * (q.1 + q.2 * y) := fun y => by
    simp only [Prod.fst_add, Prod.smul_fst, Prod.snd_add, Prod.smul_snd, smul_eq_mul]; ring
  change a * log _ + b * log _ ≤ log _
  rw [es, es]
  by_cases hne : p.1 + p.2 * y ≠ q.1 + q.2 * y ∨ p.1 + p.2 * y' ≠ q.1 + q.2 * y'
  · exact (strictConcave_logRange z1 z2 ha hb hab hne).le
  · push Not at hne
    rw [hne.1, hne.2, ← add_mul, ← add_mul, ← add_mul, hab, one_mul, one_mul, one_mul]

omit H in
/-- What a unit watched from the start adds is concave in `(a, b)`, where its cumulative hazard is `e^(a + b y)` at the ages the offset has not passed, and 0 at the others. -/
lemma row_concave {row : OffsetRow} (hr : row.Legal) (hl : row.l = ⊥) {y w : ℝ → ℝ} {on : ℝ → Prop} [DecidablePred on] (up : ∀ t t', t < t' → on t → y t < y t')
    (known : ∀ x : ℝ, row.knownBy = x → on x) :
    ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => row.value (fun t => p.1 + log p.2 + p.2 * y t - w t) (since (fun t => if on t then exp (p.1 + p.2 * y t) else 0) row.l) := by
  have since_bot : ∀ (D : ℝ → ℝ) t, since D row.l t = D t := fun D t => by rw [hl]; simp [since, entryHaz]
  have K1 : ∀ t, ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => -(if on t then exp (p.1 + p.2 * y t) else 0) := fun t => by
    by_cases h : on t
    · simp only [ite_eq_left h]; exact line_concave strictConcave_logS.concaveOn (y t)
    · simp only [ite_eq_right h, neg_zero]; exact concaveOn_const (0:ℝ) up_convex
  have K2 : ∀ t, on t → ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => log (1 - exp (-(if on t then exp (p.1 + p.2 * y t) else 0))) := fun t h => by
    simp only [ite_eq_left h]; exact line_concave strictConcave_logF.concaveOn (y t)
  have hn := hr.1.le
  have hs := hr.2
  unfold OffsetRow.value
  unfold OffsetRow.knownBy at known
  cases e : row.seen with
  | failedAt x =>
    simp only [since_bot]
    refine ConcaveOn.smul hn ?_
    have k1 : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => p.1 + p.2 * y x := line_concave (g := id) (concaveOn_id convex_univ) (y x)
    have k2 : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => log p.2 := by
      refine ⟨up_convex, fun p hp q hq a b ha hb hab => ?_⟩
      exact strictConcaveOn_log_Ioi.concaveOn.2 hp hq ha hb hab
    have k3 := ((k1.add k2).add_const (-w x)).add (K1 x)
    refine k3.congr fun p _ => ?_
    change p.1 + p.2 * y x + log p.2 + -w x + -(if on x then exp (p.1 + p.2 * y x) else 0) = p.1 + log p.2 + p.2 * y x - w x - (if on x then exp (p.1 + p.2 * y x) else 0)
    generalize (if on x then exp (p.1 + p.2 * y x) else 0) = D
    ring
  | running x => simp only [since_bot]; exact (K1 x).smul hn
  | failedBy x =>
    simp only [since_bot]
    rw [e] at known
    exact (K2 x (known x rfl)).smul hn
  | failedBetween u v =>
    simp only [since_bot]
    rw [e] at known hs
    have hv := known v rfl
    refine ConcaveOn.smul hn ?_
    have cv : ∀ p : ℝ × ℝ, (if on v then exp (p.1 + p.2 * y v) else 0) = exp (p.1 + p.2 * y v) := fun p => ite_eq_left hv
    by_cases hu : on u
    · have cu : ∀ p : ℝ × ℝ, (if on u then exp (p.1 + p.2 * y u) else 0) = exp (p.1 + p.2 * y u) := fun p => ite_eq_left hu
      refine (pair_concave (up u v hs.2.1 hu)).congr fun p _ => ?_
      change log _ = log _
      rw [cu p, cv p]
    · have cu : ∀ p : ℝ × ℝ, (if on u then exp (p.1 + p.2 * y u) else 0) = 0 := fun p => ite_eq_right hu
      refine (line_concave strictConcave_logF.concaveOn (y v)).congr fun p _ => ?_
      change log _ = log _
      rw [cu p, cv p, neg_zero, exp_zero]

/-- **With all units watched from the start the far chart is concave in `(a, b)`**, for each `s ≥ 0`. -/
theorem far_concave (start : ∀ row ∈ rows, row.l = ⊥) {s : ℝ} (hs : 0 ≤ s) : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => farLogLik rows x1 s p.1 p.2 := by
  refine sum_concave up_convex fun row hrow => ?_
  refine row_concave (H.legal row hrow) (start row hrow) (y := fun t => farAge s (t - x1)) (w := fun t => log (1 + s * (t - x1))) (on := fun t => 0 < 1 + s * (t - x1))
    (fun t t' h hd => farAge_lt hs hd (by linarith)) fun x e => ?_
  have h := H.first row hrow
  rw [e] at h
  have := mul_nonneg hs (sub_nonneg.mpr (WithTop.coe_le_coe.mp h))
  linarith

/-- **And so is the near chart**, for each `q`. -/
theorem near_concave (start : ∀ row ∈ rows, row.l = ⊥) (q : ℝ) : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => nearLogLik rows x1 q p.1 p.2 := by
  refine sum_concave up_convex fun row hrow => ?_
  refine row_concave (H.legal row hrow) (start row hrow) (y := fun t => nearAge q (t - x1)) (w := fun t => nearAge q (t - x1)) (on := fun t => 0 < t - x1 + exp (-q))
    (fun t t' h hd => nearAge_lt hd (by linarith)) fun x e => ?_
  have h := H.first row hrow
  rw [e] at h
  have := sub_nonneg.mpr (WithTop.coe_le_coe.mp h)
  have := exp_pos (-q)
  linarith

end Data

end Surpyval

#print axioms Surpyval.far_is_offset
#print axioms Surpyval.offset_is_far
#print axioms Surpyval.far_is_gumbel
#print axioms Surpyval.near_is_offset
#print axioms Surpyval.profile_is_far
#print axioms Surpyval.profile_is_near
#print axioms Surpyval.far_continuous
#print axioms Surpyval.near_continuous
#print axioms Surpyval.far_concave
#print axioms Surpyval.near_concave
