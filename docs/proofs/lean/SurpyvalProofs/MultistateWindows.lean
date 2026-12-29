import Mathlib

/-!
# Competing risks and multi-state models: the time within a window, and shares

Lemmas 1 and 2 of `docs/proofs/multistate.rst`. For a width `w > 0` and any real `κ`

* `total w κ` is `∫_0^w e^{-κ u} du`, and `logTotal w κ`, the page's `K_w(κ)`, its log;
* `meanIn w κ` and `varIn w κ` are the mean `m` and the variance `V` of `u` under the density proportional to
  `e^{-κ u}` on `(0, w)`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateWindows

/-- `∫_0^w u^n e^{-κ u} du`. -/
noncomputable def moment (n : ℕ) (w κ : ℝ) : ℝ := ∫ u in (0 : ℝ)..w, u ^ n * exp (-(κ * u))

/-- `∫_0^w e^{-κ u} du`. -/
noncomputable def total (w κ : ℝ) : ℝ := ∫ u in (0 : ℝ)..w, exp (-(κ * u))

/-- The page's `K_w(κ)`. -/
noncomputable def logTotal (w κ : ℝ) : ℝ := log (total w κ)

/-- The mean of `u` under the density proportional to `e^{-κ u}` on `(0, w)`. -/
noncomputable def meanIn (w κ : ℝ) : ℝ := (∫ u in (0 : ℝ)..w, u * exp (-(κ * u))) / total w κ

/-- Its variance. -/
noncomputable def varIn (w κ : ℝ) : ℝ :=
  (∫ u in (0 : ℝ)..w, (u - meanIn w κ) ^ 2 * exp (-(κ * u))) / total w κ

lemma moment_zero (w κ : ℝ) : moment 0 w κ = total w κ := by simp [moment, total]

lemma total_pos {w : ℝ} (hw : 0 < w) (κ : ℝ) : 0 < total w κ :=
  intervalIntegral.intervalIntegral_pos_of_pos
    ((by fun_prop : Continuous fun u : ℝ => exp (-(κ * u))).intervalIntegrable _ _) (fun _ => exp_pos _) hw

lemma hasDerivAt_moment (n : ℕ) (w κ : ℝ) : HasDerivAt (moment n w) (-moment (n + 1) w κ) κ := by
  have h := intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (a := 0) (b := w)
    (F := fun κ u : ℝ => u ^ n * exp (-(κ * u))) (F' := fun κ u : ℝ => -(u ^ (n + 1) * exp (-(κ * u)))) (x₀ := κ)
    (s := Metric.ball κ 1) (bound := fun u : ℝ => |u| ^ (n + 1) * exp ((|κ| + 1) * |u|)) (Metric.ball_mem_nhds κ one_pos)
    (Eventually.of_forall fun k => (by fun_prop : Continuous fun u : ℝ => u ^ n * exp (-(k * u))).aestronglyMeasurable)
    ((by fun_prop : Continuous fun u : ℝ => u ^ n * exp (-(κ * u))).intervalIntegrable _ _)
    (by fun_prop : Continuous fun u : ℝ => -(u ^ (n + 1) * exp (-(κ * u)))).aestronglyMeasurable
    (Eventually.of_forall fun u _ k hk => ?_)
    ((by fun_prop : Continuous fun u : ℝ => |u| ^ (n + 1) * exp ((|κ| + 1) * |u|)).intervalIntegrable _ _)
    (Eventually.of_forall fun u _ k _ => ?_)
  · have h2 := h.2
    rw [intervalIntegral.integral_neg] at h2
    exact h2
  · rw [norm_neg, norm_mul, norm_pow, Real.norm_eq_abs, Real.norm_eq_abs, abs_exp]
    gcongr
    have hk' : |k| ≤ |κ| + 1 := by
      have : |k - κ| < 1 := by simpa [Real.dist_eq] using hk
      calc |k| = |κ + (k - κ)| := by ring_nf
        _ ≤ |κ| + |k - κ| := abs_add_le _ _
        _ ≤ _ := by linarith
    calc -(k * u) ≤ |k * u| := neg_le_abs _
      _ = |k| * |u| := abs_mul _ _
      _ ≤ _ := by gcongr
  · have h1 : HasDerivAt (fun k : ℝ => -(k * u)) (-u) k := by simpa using ((hasDerivAt_id k).mul_const u).fun_neg
    convert (h1.exp.const_mul (u ^ n)) using 1
    ring

lemma varIn_eq {w : ℝ} (hw : 0 < w) (κ : ℝ) :
    varIn w κ = moment 2 w κ / total w κ - (moment 1 w κ / total w κ) ^ 2 := by
  have hp := (total_pos hw κ).ne'
  have hm : meanIn w κ = moment 1 w κ / total w κ := by simp [meanIn, moment]
  have : (∫ u in (0 : ℝ)..w, (u - meanIn w κ) ^ 2 * exp (-(κ * u)))
      = moment 2 w κ - 2 * meanIn w κ * moment 1 w κ + meanIn w κ ^ 2 * total w κ := by
    unfold moment total
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_sub, ← intervalIntegral.integral_add]
    · congr 1; ext u; ring
    all_goals exact (Continuous.intervalIntegrable (by fun_prop) _ _)
  rw [varIn, this, hm]
  field_simp
  ring

/-- `K_w' = -m`. -/
lemma hasDerivAt_logTotal {w : ℝ} (hw : 0 < w) (κ : ℝ) : HasDerivAt (logTotal w) (-meanIn w κ) κ := by
  have h := hasDerivAt_moment 0 w κ
  have e : moment 0 w = total w := funext (moment_zero w)
  rw [e] at h
  exact (h.log (total_pos hw κ).ne').congr_deriv (by simp [meanIn, moment, neg_div])

/-- `-m' = V`, that is `K_w'' = V`. -/
lemma hasDerivAt_neg_meanIn {w : ℝ} (hw : 0 < w) (κ : ℝ) :
    HasDerivAt (fun k => -meanIn w k) (varIn w κ) κ := by
  have h0 := hasDerivAt_moment 0 w κ
  have e : moment 0 w = total w := funext (moment_zero w)
  rw [e] at h0
  have h1 := hasDerivAt_moment 1 w κ
  have e2 : (fun k => -meanIn w k) = fun k => -(moment 1 w k / total w k) := by
    ext k; simp [meanIn, moment]
  rw [e2]
  have hp := (total_pos hw κ).ne'
  convert (h1.div h0 hp).neg using 1
  rw [varIn_eq hw]
  field_simp
  ring

/-- The variance is above 0. -/
lemma varIn_pos {w : ℝ} (hw : 0 < w) (κ : ℝ) : 0 < varIn w κ := by
  refine div_pos ?_ (total_pos hw κ)
  have hc : Continuous fun u : ℝ => (u - meanIn w κ) ^ 2 * exp (-(κ * u)) := by fun_prop
  refine intervalIntegral.integral_pos hw hc.continuousOn (fun u _ => by positivity) ?_
  by_cases h : meanIn w κ = 0
  · exact ⟨w, right_mem_Icc.mpr hw.le, by rw [h]; have := hw.ne'; positivity⟩
  · refine ⟨0, left_mem_Icc.mpr hw.le, ?_⟩
    have : (0 - meanIn w κ) ^ 2 ≠ 0 := by simpa using h
    have h2 : 0 < (0 - meanIn w κ) ^ 2 := lt_of_le_of_ne (sq_nonneg _) this.symm
    positivity

lemma meanIn_pos {w : ℝ} (hw : 0 < w) (κ : ℝ) : 0 < meanIn w κ := by
  refine div_pos ?_ (total_pos hw κ)
  exact intervalIntegral.integral_pos hw (by fun_prop) (fun u hu => mul_nonneg hu.1.le (exp_pos _).le)
    ⟨w, right_mem_Icc.mpr hw.le, by positivity⟩

/-! ## The three integrals, where `κ` is not 0 -/

lemma total_eq {κ : ℝ} (hκ : κ ≠ 0) (w : ℝ) : total w κ = (1 - exp (-(κ * w))) / κ := by
  have : ∀ u ∈ uIcc 0 w, HasDerivAt (fun u : ℝ => -exp (-(κ * u)) / κ) (exp (-(κ * u))) u := fun u _ => by
    have h1 : HasDerivAt (fun u : ℝ => -(κ * u)) (-κ) u := by simpa using ((hasDerivAt_id u).const_mul κ).fun_neg
    convert (h1.exp.neg.div_const κ) using 1
    field_simp
  rw [total, intervalIntegral.integral_eq_sub_of_hasDerivAt this (Continuous.intervalIntegrable (by fun_prop) _ _)]
  simp
  ring

lemma moment_one_eq {κ : ℝ} (hκ : κ ≠ 0) (w : ℝ) :
    moment 1 w κ = (1 - exp (-(κ * w)) - κ * w * exp (-(κ * w))) / κ ^ 2 := by
  have : ∀ u ∈ uIcc 0 w, HasDerivAt (fun u : ℝ => -(1 + κ * u) * exp (-(κ * u)) / κ ^ 2)
      (u ^ 1 * exp (-(κ * u))) u := fun u _ => by
    have h1 : HasDerivAt (fun u : ℝ => -(κ * u)) (-κ) u := by simpa using ((hasDerivAt_id u).const_mul κ).fun_neg
    have h2 : HasDerivAt (fun u : ℝ => -(1 + κ * u)) (-κ) u := by
      simpa using (((hasDerivAt_id u).const_mul κ).const_add 1).fun_neg
    convert ((h2.mul h1.exp).div_const (κ ^ 2)) using 1
    field_simp
    ring
  rw [moment, intervalIntegral.integral_eq_sub_of_hasDerivAt this (Continuous.intervalIntegrable (by fun_prop) _ _)]
  simp
  ring

lemma moment_two_eq {κ : ℝ} (hκ : κ ≠ 0) (w : ℝ) :
    moment 2 w κ = (2 - (2 + 2 * (κ * w) + (κ * w) ^ 2) * exp (-(κ * w))) / κ ^ 3 := by
  have : ∀ u ∈ uIcc 0 w, HasDerivAt (fun u : ℝ => -(2 + 2 * (κ * u) + (κ * u) ^ 2) * exp (-(κ * u)) / κ ^ 3)
      (u ^ 2 * exp (-(κ * u))) u := fun u _ => by
    have h0 : HasDerivAt (fun u : ℝ => κ * u) κ u := by simpa using (hasDerivAt_id u).const_mul κ
    have h1 : HasDerivAt (fun u : ℝ => -(κ * u)) (-κ) u := h0.neg
    have h2 : HasDerivAt (fun u : ℝ => -(2 + 2 * (κ * u) + (κ * u) ^ 2)) (-(2 * κ + 2 * (κ * u) * κ)) u := by
      convert (((h0.const_mul 2).const_add 2).add (h0.pow 2)).neg using 1
      simp
    convert ((h2.mul h1.exp).div_const (κ ^ 3)) using 1
    field_simp
    ring
  rw [moment, intervalIntegral.integral_eq_sub_of_hasDerivAt this (Continuous.intervalIntegrable (by fun_prop) _ _)]
  simp
  ring

lemma one_sub_exp_ne {y : ℝ} (hy : y ≠ 0) : 1 - exp (-y) ≠ 0 := by
  rw [sub_ne_zero]; intro h; exact hy (by simpa using (exp_eq_one_iff _).mp h.symm)

lemma mean_mul {κ w : ℝ} (hκ : κ ≠ 0) (hw : 0 < w) :
    κ * meanIn w κ = 1 - κ * w * exp (-(κ * w)) / (1 - exp (-(κ * w))) := by
  have hy := one_sub_exp_ne (mul_ne_zero hκ hw.ne')
  have hm : meanIn w κ = moment 1 w κ / total w κ := by simp [meanIn, moment]
  rw [hm, moment_one_eq hκ, total_eq hκ]
  field_simp

lemma var_mul {κ w : ℝ} (hκ : κ ≠ 0) (hw : 0 < w) :
    κ ^ 2 * varIn w κ = 1 - (κ * w) ^ 2 * exp (-(κ * w)) / (1 - exp (-(κ * w))) ^ 2 := by
  have hy := one_sub_exp_ne (mul_ne_zero hκ hw.ne')
  rw [varIn_eq hw, moment_one_eq hκ, moment_two_eq hκ, total_eq hκ]
  field_simp
  ring

/-- **Lemma 1 (a)** of multistate.rst. For `κ > 0` the mean time within the window is below `1 / κ`, and `κ V ≤ m`. -/
theorem multistate_window_mean {κ w : ℝ} (hκ : 0 < κ) (hw : 0 < w) :
    κ * meanIn w κ < 1 ∧ κ * varIn w κ ≤ meanIn w κ := by
  have hy : 0 < κ * w := mul_pos hκ hw
  have hE : exp (-(κ * w)) < 1 := by rw [exp_lt_one_iff]; linarith
  have hd : 0 < 1 - exp (-(κ * w)) := by linarith
  constructor
  · rw [mean_mul hκ.ne' hw]
    have : 0 < κ * w * exp (-(κ * w)) / (1 - exp (-(κ * w))) := by positivity
    linarith
  · have h : κ ^ 2 * varIn w κ ≤ κ * meanIn w κ := by
      rw [mean_mul hκ.ne' hw, var_mul hκ.ne' hw, sub_le_sub_iff_left, div_le_div_iff₀ hd (by positivity)]
      have h1 : 1 - κ * w ≤ exp (-(κ * w)) := by linarith [add_one_le_exp (-(κ * w))]
      have h2 : 0 ≤ κ * w * exp (-(κ * w)) * (1 - exp (-(κ * w))) := by positivity
      nlinarith [mul_nonneg h2 (by linarith : 0 ≤ κ * w - (1 - exp (-(κ * w))))]
    have : κ * (κ * varIn w κ) ≤ κ * meanIn w κ := by nlinarith
    exact le_of_mul_le_mul_left this hκ

/-! ## `V ≤ w² / 12` -/

lemma nonneg_of_deriv {f f' : ℝ → ℝ} (h : ∀ x, HasDerivAt f (f' x) x) (h0 : f 0 = 0) (h1 : ∀ x, 0 ≤ x → 0 ≤ f' x)
    {x : ℝ} (hx : 0 ≤ x) : 0 ≤ f x := by
  have : MonotoneOn f (Ici 0) := monotoneOn_of_deriv_nonneg (convex_Ici 0)
    (fun x _ => (h x).continuousAt.continuousWithinAt) (fun x _ => (h x).differentiableAt.differentiableWithinAt)
    (fun x hx => by rw [(h x).deriv]; exact h1 x (interior_subset hx))
  rw [← h0]; exact this self_mem_Ici hx hx

lemma sinh_le_mul_cosh {x : ℝ} (hx : 0 ≤ x) : sinh x ≤ x * cosh x := by
  have := nonneg_of_deriv (f := fun x => x * cosh x - sinh x) (f' := fun x => x * sinh x) (fun x => by
    exact (((hasDerivAt_id x).mul (hasDerivAt_cosh x)).sub (hasDerivAt_sinh x)).congr_deriv (by simp)) (by simp)
    (fun x hx => mul_nonneg hx (sinh_nonneg_iff.mpr hx)) hx
  linarith

lemma cosh_bound {y : ℝ} (hy : 0 ≤ y) : (12 - y ^ 2) * (2 * cosh y - 2) ≤ 12 * y ^ 2 := by
  have h3 : ∀ x : ℝ, 0 ≤ x → 0 ≤ -(12 * sinh x) + 12 * (x * cosh x) + 2 * x ^ 2 * sinh x := fun x hx => by
    have := sinh_le_mul_cosh hx
    have := mul_nonneg (sq_nonneg x) (sinh_nonneg_iff.mpr hx)
    linarith
  have h2 : ∀ x : ℝ, 0 ≤ x → 0 ≤ 20 - 20 * cosh x + 8 * (x * sinh x) + 2 * x ^ 2 * cosh x := fun x hx =>
    nonneg_of_deriv (f := fun x => 20 - 20 * cosh x + 8 * (x * sinh x) + 2 * x ^ 2 * cosh x) (fun x => by
      exact (((((hasDerivAt_const x (20 : ℝ)).sub ((hasDerivAt_cosh x).const_mul 20)).add
        (((hasDerivAt_id x).mul (hasDerivAt_sinh x)).const_mul 8)).add
        (((hasDerivAt_pow 2 x).const_mul 2).mul (hasDerivAt_cosh x)))).congr_deriv (by simp; ring)) (by simp) h3 hx
  have h1 : ∀ x : ℝ, 0 ≤ x → 0 ≤ 20 * x + 4 * (x * cosh x) - 24 * sinh x + 2 * x ^ 2 * sinh x := fun x hx =>
    nonneg_of_deriv (f := fun x => 20 * x + 4 * (x * cosh x) - 24 * sinh x + 2 * x ^ 2 * sinh x) (fun x => by
      exact (((((hasDerivAt_id x).const_mul 20).add (((hasDerivAt_id x).mul (hasDerivAt_cosh x)).const_mul 4)).sub
        ((hasDerivAt_sinh x).const_mul 24)).add (((hasDerivAt_pow 2 x).const_mul 2).mul (hasDerivAt_sinh x))).congr_deriv (by simp; ring)) (by simp) h2 hx
  have := nonneg_of_deriv (f := fun x => 12 * x ^ 2 - (12 - x ^ 2) * (2 * cosh x - 2)) (fun x => by
      exact (((hasDerivAt_pow 2 x).const_mul 12).sub (((hasDerivAt_pow 2 x).const_sub 12).mul
        (((hasDerivAt_cosh x).const_mul 2).sub_const 2))).congr_deriv (by simp; ring)) (by simp) h1 hy
  linarith

/-- **Lemma 1 (b)** of multistate.rst. For every `κ` the variance is at most that of a time equally likely anywhere in the
window, `w² / 12`. -/
theorem multistate_window_variance {w : ℝ} (hw : 0 < w) (κ : ℝ) : varIn w κ ≤ w ^ 2 / 12 := by
  rcases eq_or_ne κ 0 with rfl | hκ
  · rw [varIn_eq hw]
    simp [moment, total]
    apply le_of_eq
    field_simp
    ring
  have hy : κ * w ≠ 0 := mul_ne_zero hκ hw.ne'
  set y := κ * w with hy'
  have hd := one_sub_exp_ne hy
  have hd2 : 0 < (1 - exp (-y)) ^ 2 := by positivity
  have h := cosh_bound (abs_nonneg y)
  rw [cosh_abs, sq_abs, cosh_eq] at h
  have hE := exp_pos (-y)
  have e1 : exp y * exp (-y) = 1 := by rw [← exp_add]; simp
  have h2 : 12 * ((1 - exp (-y)) ^ 2 - y ^ 2 * exp (-y)) ≤ y ^ 2 * (1 - exp (-y)) ^ 2 := by
    have := mul_le_mul_of_nonneg_right h hE.le
    nlinarith [this]
  have h3 : κ ^ 2 * varIn w κ ≤ κ ^ 2 * (w ^ 2 / 12) := by
    rw [var_mul hκ hw, ← hy', show κ ^ 2 * (w ^ 2 / 12) = y ^ 2 / 12 by rw [hy']; ring,
      one_sub_div hd2.ne', div_le_div_iff₀ hd2 (by norm_num)]
    linarith
  exact le_of_mul_le_mul_left h3 (by positivity)

/-! ## Lemma 2 -/

lemma sub_log_nonneg {r : ℝ} (hr : -1 < r) : 0 ≤ r - log (1 + r) := by
  linarith [log_le_sub_one_of_pos (by linarith : 0 < 1 + r)]

lemma sub_log_pos {r : ℝ} (hr : -1 < r) (h0 : r ≠ 0) : 0 < r - log (1 + r) := by
  linarith [log_lt_sub_one_of_pos (by linarith : 0 < 1 + r) (by simpa using h0)]

variable {ι : Type*} [Fintype ι]

/-- **Lemma 2** of multistate.rst, the difference. The shares `p_k = D_k / D` are above any shares `π_k > 0` by
`∑ D_k (r_k - log (1 + r_k))`, `r_k = π_k / p_k - 1`. -/
theorem multistate_shares_difference {D q : ι → ℝ} (hD : ∀ k, 0 < D k) (hq : ∀ k, 0 < q k) (h1 : ∑ k, q k = 1) :
    ∑ k, D k * log (D k / ∑ j, D j) - ∑ k, D k * log (q k)
      = ∑ k, D k * ((q k / (D k / ∑ j, D j) - 1) - log (1 + (q k / (D k / ∑ j, D j) - 1))) := by
  have hne : Nonempty ι := by
    by_contra h
    rw [not_nonempty_iff] at h
    simp at h1
  have hS : 0 < ∑ j, D j := Finset.sum_pos (fun k _ => hD k) Finset.univ_nonempty
  have e : ∀ k, D k * ((q k / (D k / ∑ j, D j) - 1) - log (1 + (q k / (D k / ∑ j, D j) - 1)))
      = (q k * ∑ j, D j) - D k + (D k * log (D k / ∑ j, D j) - D k * log (q k)) := fun k => by
    have := hD k
    have := hq k
    rw [add_sub_cancel, log_div (hq k).ne' (by positivity)]
    field_simp
    ring
  simp_rw [e]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, h1]
  ring

/-- **Lemma 2** of multistate.rst, the highest. Among all shares with the sum 1, in which one of 0 stands for a log without end
downwards and so is not a rival, `∑ D_k log π_k` is highest at `p_k = D_k / D` and nowhere else. -/
theorem multistate_shares_best {D q : ι → ℝ} (hD : ∀ k, 0 < D k) (hq : ∀ k, 0 < q k) (h1 : ∑ k, q k = 1) :
    ∑ k, D k * log (q k) ≤ ∑ k, D k * log (D k / ∑ j, D j) ∧
      (∑ k, D k * log (q k) = ∑ k, D k * log (D k / ∑ j, D j) → q = fun k => D k / ∑ j, D j) := by
  have hne : Nonempty ι := by
    by_contra h
    rw [not_nonempty_iff] at h
    simp at h1
  have hS : 0 < ∑ j, D j := Finset.sum_pos (fun k _ => hD k) Finset.univ_nonempty
  have hd := multistate_shares_difference hD hq h1
  have hr : ∀ k, -1 < q k / (D k / ∑ j, D j) - 1 := fun k => by
    have : 0 < q k / (D k / ∑ j, D j) := div_pos (hq k) (div_pos (hD k) hS)
    linarith
  have hn : ∀ k ∈ Finset.univ, 0 ≤ D k * ((q k / (D k / ∑ j, D j) - 1) - log (1 + (q k / (D k / ∑ j, D j) - 1))) :=
    fun k _ => mul_nonneg (hD k).le (sub_log_nonneg (hr k))
  refine ⟨by linarith [Finset.sum_nonneg hn], fun he => funext fun k => ?_⟩
  rw [he, sub_self, eq_comm, Finset.sum_eq_zero_iff_of_nonneg hn] at hd
  have hk := (mul_eq_zero.mp (hd k (Finset.mem_univ k))).resolve_left (hD k).ne'
  by_contra hne
  refine (sub_log_pos (hr k) ?_).ne' hk
  have := div_pos (hD k) hS
  intro h0
  exact hne ((div_eq_one_iff_eq this.ne').mp (by linarith))

end Surpyval.MultistateWindows

#print axioms Surpyval.MultistateWindows.multistate_window_mean
#print axioms Surpyval.MultistateWindows.multistate_window_variance
#print axioms Surpyval.MultistateWindows.multistate_shares_difference
#print axioms Surpyval.MultistateWindows.multistate_shares_best
