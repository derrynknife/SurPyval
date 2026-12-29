import SurpyvalProofs.LargerFamiliesGamma

/-!
Lemma 6 of larger_families.rst: the highest value of the log density of the GeneralizedGamma's `w` less a line, and how fast it
bends in `Q`.
-/

open Real Set MeasureTheory intervalIntegral
open Surpyval.LargerFamiliesGamma

namespace Surpyval.LargerFamiliesTilt

/-- `c_w(Q)`, the log of the highest density of `w`. -/
noncomputable def cw (Q : ℝ) : ℝ :=
  log |Q| + 1 / Q ^ 2 * log (1 / Q ^ 2) - 1 / Q ^ 2 - log (Gamma (1 / Q ^ 2))

/-- `g(x)`, the integral of the page. -/
noncomputable def gee (x : ℝ) : ℝ := ∫ t in (0 : ℝ)..1, (1 - t) / (1 - x * t)

/-- Its first and second derivatives, under the integral. -/
noncomputable def gee1 (x : ℝ) : ℝ := ∫ t in (0 : ℝ)..1, t * (1 - t) / (1 - x * t) ^ 2
noncomputable def gee2 (x : ℝ) : ℝ := ∫ t in (0 : ℝ)..1, 2 * t ^ 2 * (1 - t) / (1 - x * t) ^ 3

/-- The log density of `w` at `mu = 0` and `sigma = 1` is `c_w` and a part that is highest, 0, at `w = 0`. -/
lemma log_ggamma {Q : ℝ} (hQ : Q ≠ 0) (w : ℝ) :
    log (ggamma 0 1 Q w) = cw Q + 1 / Q ^ 2 * (Q * w + 1 - exp (Q * w)) := by
  have hk : 0 < 1 / Q ^ 2 := by positivity
  have hG := Gamma_pos_of_pos hk
  have ha : 0 < |Q| := abs_pos.2 hQ
  have hp := rpow_pos_of_pos hk (1 / Q ^ 2)
  simp only [ggamma, sub_zero, div_one, one_mul]
  rw [log_mul (by positivity) (exp_pos _).ne', log_exp, log_div (by positivity) hG.ne', log_mul ha.ne' hp.ne',
    log_rpow hk, cw]
  ring

lemma denom_pos {x t : ℝ} (hx : x < 1) (ht : t ∈ Icc (0 : ℝ) 1) : 0 < 1 - x * t := by
  rcases le_or_gt x 0 with h | h
  · nlinarith [ht.1]
  · nlinarith [ht.1, ht.2]

lemma cont_one {x : ℝ} (hx : x < 1) : ContinuousOn (fun t : ℝ => (1 - t) / (1 - x * t)) (Icc 0 1) := by
  have h1 : ContinuousOn (fun t : ℝ => 1 - t) (Icc 0 1) := by fun_prop
  have h2 : ContinuousOn (fun t : ℝ => 1 - x * t) (Icc 0 1) := by fun_prop
  exact h1.div h2 fun t ht => (denom_pos hx ht).ne'

lemma cont_pow {f : ℝ → ℝ} (hf : Continuous f) {x : ℝ} (hx : x < 1) (n : ℕ) :
    ContinuousOn (fun t : ℝ => f t / (1 - x * t) ^ n) (Icc 0 1) := by
  have h2 : ContinuousOn (fun t : ℝ => (1 - x * t) ^ n) (Icc 0 1) := by fun_prop
  exact hf.continuousOn.div h2 fun t ht => pow_ne_zero _ (denom_pos hx ht).ne'

lemma cont_both {f : ℝ → ℝ} (hf : Continuous f) (n : ℕ) :
    ContinuousOn (fun p : ℝ × ℝ => f p.2 / (1 - p.1 * p.2) ^ n) (Iio 1 ×ˢ Icc 0 1) := by
  have h1 : ContinuousOn (fun p : ℝ × ℝ => f p.2) (Iio 1 ×ˢ Icc 0 1) := (hf.comp continuous_snd).continuousOn
  have h2 : ContinuousOn (fun p : ℝ × ℝ => (1 - p.1 * p.2) ^ n) (Iio 1 ×ˢ Icc 0 1) := by fun_prop
  exact h1.div h2 fun p hp => pow_ne_zero _ (denom_pos hp.1 hp.2).ne'

/-- `x² g(x) = x + (1 - x) log (1 - x)`. -/
lemma gee_closed {x : ℝ} (hx : x < 1) : x ^ 2 * gee x = x + (1 - x) * log (1 - x) := by
  have hder : ∀ t ∈ uIcc (0 : ℝ) 1, HasDerivAt (fun t => x * t + (1 - x) * log (1 - x * t)) (x ^ 2 * ((1 - t) / (1 - x * t))) t := by
    intro t ht
    rw [uIcc_of_le zero_le_one] at ht
    have hp := denom_pos hx ht
    have h1 : HasDerivAt (fun t => 1 - x * t) (-x) t := by
      simpa using ((hasDerivAt_id t).const_mul x).const_sub 1
    have h2 := ((hasDerivAt_id t).const_mul x).add ((h1.log hp.ne').const_mul (1 - x))
    refine h2.congr_deriv ?_
    field_simp; ring
  have hi : IntervalIntegrable (fun t => x ^ 2 * ((1 - t) / (1 - x * t))) volume 0 1 := by
    refine ContinuousOn.intervalIntegrable ?_
    rw [uIcc_of_le zero_le_one]
    exact continuousOn_const.mul (cont_one hx)
  rw [gee, ← intervalIntegral.integral_const_mul, integral_eq_sub_of_hasDerivAt hder hi]
  simp

/-- **Lemma 6** of larger_families.rst, first half. For `m Q < 1` the highest value over `w` of the log density less `m w` is
`c_w(Q) + m² g(m Q)`: nothing is above it, and it is reached where `e^{Q w} = 1 - m Q`. -/
theorem ggamma_tilted_highest {Q m : ℝ} (hQ : Q ≠ 0) (hx : m * Q < 1) :
    (∀ w, log (ggamma 0 1 Q w) - m * w ≤ cw Q + m ^ 2 * gee (m * Q)) ∧
      log (ggamma 0 1 Q (log (1 - m * Q) / Q)) - m * (log (1 - m * Q) / Q) = cw Q + m ^ 2 * gee (m * Q) := by
  have hk : 0 < 1 / Q ^ 2 := by positivity
  have hx' : 0 < 1 - m * Q := by linarith
  have hg : m ^ 2 * gee (m * Q) = 1 / Q ^ 2 * (m * Q + (1 - m * Q) * log (1 - m * Q)) := by
    rw [← gee_closed hx]; field_simp
  have e : ∀ w, log (ggamma 0 1 Q w) - m * w = cw Q + 1 / Q ^ 2 * ((1 - m * Q) * (Q * w) + 1 - exp (Q * w)) := by
    intro w; rw [log_ggamma hQ]; field_simp; ring
  constructor
  · intro w
    rw [e, hg]
    have h := add_one_le_exp (Q * w - log (1 - m * Q))
    rw [exp_sub, exp_log hx', le_div_iff₀ hx'] at h
    have : (1 - m * Q) * (Q * w) + 1 - exp (Q * w) ≤ m * Q + (1 - m * Q) * log (1 - m * Q) := by nlinarith
    linarith [mul_le_mul_of_nonneg_left this hk.le]
  · rw [e, hg, mul_div_cancel₀ _ hQ, exp_log hx']; ring

/-- The integrals under which `g` is differentiated. -/
lemma hasDeriv_under {F F' : ℝ → ℝ → ℝ} {x : ℝ} (hx : x < 1)
    (hF : ∀ y < 1, ContinuousOn (F y) (Icc 0 1)) (hF' : ContinuousOn (fun p : ℝ × ℝ => F' p.1 p.2) (Iio 1 ×ˢ Icc 0 1))
    (hd : ∀ y < 1, ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun y => F y t) (F' y t) y) :
    HasDerivAt (fun y => ∫ t in (0 : ℝ)..1, F y t) (∫ t in (0 : ℝ)..1, F' x t) x := by
  -- a closed neighbourhood of `x` below 1
  set d := (1 - x) / 2 with hdd
  have hd0 : 0 < d := by rw [hdd]; linarith
  have hsub : Icc (x - d) (x + d) ×ˢ Icc (0 : ℝ) 1 ⊆ Iio 1 ×ˢ Icc 0 1 := by
    rintro ⟨y, t⟩ ⟨hy, ht⟩
    exact ⟨show y < 1 by have := hy.2; simp only at this; rw [hdd] at this; linarith, ht⟩
  obtain ⟨M, hM⟩ := (isCompact_Icc.prod isCompact_Icc).exists_bound_of_continuousOn (hF'.mono hsub)
  have ball : ∀ y ∈ Metric.ball x d, y ∈ Icc (x - d) (x + d) := fun y hy => by
    rw [Real.ball_eq_Ioo] at hy; exact ⟨hy.1.le, hy.2.le⟩
  have lt1 : ∀ y ∈ Metric.ball x d, y < 1 := fun y hy => by
    have := (ball y hy).2; rw [hdd] at this; linarith
  have meas : ∀ {f : ℝ → ℝ}, ContinuousOn f (Icc 0 1) → AEStronglyMeasurable f (volume.restrict (uIoc 0 1)) := by
    intro f hf
    rw [uIoc_of_le zero_le_one]
    exact (hf.mono Ioc_subset_Icc_self).aestronglyMeasurable measurableSet_Ioc
  refine (intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le (bound := fun _ => M) (Metric.ball_mem_nhds x hd0) ?_ ?_ ?_ ?_ ?_ ?_).2
  · exact Filter.eventually_of_mem (Metric.ball_mem_nhds x hd0) fun y hy => meas (hF y (lt1 y hy))
  · refine ContinuousOn.intervalIntegrable ?_
    rw [uIcc_of_le zero_le_one]; exact hF x hx
  · refine meas ?_
    exact hF'.comp (continuousOn_const.prodMk continuousOn_id) fun t ht => ⟨hx, ht⟩
  · refine .of_forall fun t ht y hy => ?_
    rw [uIoc_of_le zero_le_one] at ht
    exact hM (y, t) ⟨ball y hy, ht.1.le, ht.2⟩
  · exact intervalIntegrable_const
  · refine .of_forall fun t ht y hy => ?_
    rw [uIoc_of_le zero_le_one] at ht
    exact hd y (lt1 y hy) t ⟨ht.1.le, ht.2⟩

lemma denom_deriv (t y : ℝ) : HasDerivAt (fun y => 1 - y * t) (-t) y := by
  simpa using ((hasDerivAt_id y).mul_const t).const_sub 1

lemma hasDeriv_gee {x : ℝ} (hx : x < 1) : HasDerivAt gee (gee1 x) x := by
  refine hasDeriv_under (F := fun y t => (1 - t) / (1 - y * t)) (F' := fun y t => t * (1 - t) / (1 - y * t) ^ 2) hx
    (fun y hy => cont_one hy) ?_ ?_
  · exact cont_both (f := fun t => t * (1 - t)) (by fun_prop) 2
  · intro y hy t ht
    have hp := denom_pos hy ht
    refine ((hasDerivAt_const y (1 - t)).div (denom_deriv t y) hp.ne').congr_deriv ?_
    field_simp; ring

lemma hasDeriv_gee1 {x : ℝ} (hx : x < 1) : HasDerivAt gee1 (gee2 x) x := by
  refine hasDeriv_under (F := fun y t => t * (1 - t) / (1 - y * t) ^ 2)
    (F' := fun y t => 2 * t ^ 2 * (1 - t) / (1 - y * t) ^ 3) hx
    (fun y hy => cont_pow (f := fun t => t * (1 - t)) (by fun_prop) hy 2) ?_ ?_
  · exact cont_both (f := fun t => 2 * t ^ 2 * (1 - t)) (by fun_prop) 3
  · intro y hy t ht
    have hp := denom_pos hy ht
    refine ((hasDerivAt_const y (t * (1 - t))).div ((denom_deriv t y).pow 2) (pow_ne_zero _ hp.ne')).congr_deriv ?_
    simp only [Pi.pow_apply]
    push_cast; field_simp; ring

/-- `g''(x) ≤ max(1, (1 - x)^{-2}) / 6`. -/
lemma gee2_le {x : ℝ} (hx : x < 1) : gee2 x ≤ 1 / 6 * max 1 (1 / (1 - x) ^ 2) := by
  have ci : ∀ {f : ℝ → ℝ}, ContinuousOn f (Icc 0 1) → IntervalIntegrable f volume 0 1 := fun hf =>
    ContinuousOn.intervalIntegrable (by rwa [uIcc_of_le zero_le_one])
  have hc : ContinuousOn (fun t : ℝ => 2 * t ^ 2 * (1 - t) / (1 - x * t) ^ 3) (Icc 0 1) :=
    cont_pow (f := fun t => 2 * t ^ 2 * (1 - t)) (by fun_prop) hx 3
  rcases le_or_gt x 0 with h0 | h0
  · have h1 : gee2 x ≤ ∫ t in (0 : ℝ)..1, 2 * t ^ 2 * (1 - t) := by
      refine integral_mono_on zero_le_one (ci hc) (ci (by fun_prop)) fun t ht => ?_
      have hd : 1 ≤ (1 - x * t) ^ 3 := one_le_pow₀ (by nlinarith [ht.1])
      exact div_le_self (mul_nonneg (by positivity) (by linarith [ht.2])) hd
    have h2 : ∫ t in (0 : ℝ)..1, 2 * t ^ 2 * (1 - t) = 1 / 6 := by
      have hder : ∀ t ∈ uIcc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => 2 / 3 * t ^ 3 - t ^ 4 / 2) (2 * t ^ 2 * (1 - t)) t := by
        intro t _
        refine (((hasDerivAt_pow 3 t).const_mul (2 / 3)).sub ((hasDerivAt_pow 4 t).div_const 2)).congr_deriv ?_
        push_cast; ring
      rw [integral_eq_sub_of_hasDerivAt hder (ci (by fun_prop))]; norm_num
    rw [h2] at h1
    exact h1.trans (by linarith [le_max_left 1 (1 / (1 - x) ^ 2)])
  · -- `(1 - x)^{-2} / 6` is the integral of the slope of `H = t³ (2/3 - t/2) / (1 - x t)²`
    set e := 2 * x / (1 - x * (2 / 3)) ^ 3 with he
    have hd3 : 0 < 1 - x * (2 / 3) := by linarith
    have he0 : 0 < e := by positivity
    have hder : ∀ t ∈ uIcc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => t ^ 3 * (2 / 3 - t / 2) / (1 - x * t) ^ 2 - e * (t ^ 5 / 10 - t ^ 4 / 12))
        (2 * t ^ 2 * (1 - t) / (1 - x * t) ^ 3 + 2 * x * t ^ 3 * (t / 2 - 1 / 3) / (1 - x * t) ^ 3 - e * (t ^ 3 * (t / 2 - 1 / 3))) t := by
      intro t ht
      rw [uIcc_of_le zero_le_one] at ht
      have hp := denom_pos hx ht
      have h1 : HasDerivAt (fun t => 1 - x * t) (-x) t := by
        simpa using ((hasDerivAt_id t).const_mul x).const_sub 1
      have h2 := (((hasDerivAt_pow 3 t).mul (((hasDerivAt_id t).div_const 2).const_sub (2 / 3))).div (h1.pow 2)
        (pow_ne_zero _ hp.ne')).sub ((((hasDerivAt_pow 5 t).div_const 10).sub ((hasDerivAt_pow 4 t).div_const 12)).const_mul e)
      refine h2.congr_deriv ?_
      simp only [id, Pi.mul_apply, Pi.pow_apply]
      push_cast; field_simp; ring
    have hcont : ContinuousOn (fun t : ℝ => 2 * t ^ 2 * (1 - t) / (1 - x * t) ^ 3 +
        2 * x * t ^ 3 * (t / 2 - 1 / 3) / (1 - x * t) ^ 3 - e * (t ^ 3 * (t / 2 - 1 / 3))) (Icc 0 1) :=
      (hc.add (cont_pow (f := fun t => 2 * x * t ^ 3 * (t / 2 - 1 / 3)) (by fun_prop) hx 3)).sub (by fun_prop)
    have hle : gee2 x ≤ ∫ t in (0 : ℝ)..1, (2 * t ^ 2 * (1 - t) / (1 - x * t) ^ 3 +
        2 * x * t ^ 3 * (t / 2 - 1 / 3) / (1 - x * t) ^ 3 - e * (t ^ 3 * (t / 2 - 1 / 3))) := by
      refine integral_mono_on zero_le_one (ci hc) (ci hcont) fun t ht => ?_
      have hp := denom_pos hx ht
      -- the weight grows, and the factor changes sign at 2/3
      have key : e * (t ^ 3 * (t / 2 - 1 / 3)) ≤ 2 * x * t ^ 3 * (t / 2 - 1 / 3) / (1 - x * t) ^ 3 := by
        have e2 : 2 * x * t ^ 3 * (t / 2 - 1 / 3) / (1 - x * t) ^ 3 = 2 * x / (1 - x * t) ^ 3 * (t ^ 3 * (t / 2 - 1 / 3)) := by ring
        rw [e2]
        have ht3 : 0 ≤ t ^ 3 := pow_nonneg ht.1 3
        rcases le_total t (2 / 3) with h | h
        · refine mul_le_mul_of_nonpos_right ?_ (mul_nonpos_of_nonneg_of_nonpos ht3 (by linarith))
          exact div_le_div_of_nonneg_left (by linarith) (by positivity) (pow_le_pow_left₀ hd3.le (by nlinarith) 3)
        · refine mul_le_mul_of_nonneg_right ?_ (mul_nonneg ht3 (by linarith))
          exact div_le_div_of_nonneg_left (by linarith) (by positivity) (pow_le_pow_left₀ hp.le (by nlinarith) 3)
      linarith
    rw [integral_eq_sub_of_hasDerivAt hder (ci hcont)] at hle
    have h1x : 0 < 1 - x := by linarith
    have : gee2 x ≤ 1 / 6 * (1 / (1 - x) ^ 2) := by
      refine hle.trans ?_
      have : (1 : ℝ) ^ 3 * (2 / 3 - 1 / 2) / (1 - x * 1) ^ 2 = 1 / 6 * (1 / (1 - x) ^ 2) := by
        rw [mul_one]; ring
      rw [this]; norm_num; linarith
    exact this.trans (by linarith [le_max_right 1 (1 / (1 - x) ^ 2)])

/-- **Lemma 6** of larger_families.rst, second half. As `Q` moves with the slope `m` held, `m² g(m Q)` has the second derivative
`m⁴ g''(m Q)`, which is at most `m⁴ max(1, (1 - m Q)^{-2}) / 6`. -/
theorem ggamma_tilted_bend {Q m : ℝ} (hx : m * Q < 1) :
    HasDerivAt (fun Q => m ^ 2 * gee (m * Q)) (m ^ 3 * gee1 (m * Q)) Q ∧
      HasDerivAt (fun Q => m ^ 3 * gee1 (m * Q)) (m ^ 4 * gee2 (m * Q)) Q ∧
        gee2 (m * Q) ≤ 1 / 6 * max 1 (1 / (1 - m * Q) ^ 2) := by
  have h1 : HasDerivAt (fun Q => m * Q) m Q := by simpa using (hasDerivAt_id Q).const_mul m
  refine ⟨?_, ?_, gee2_le hx⟩
  · exact (((hasDeriv_gee hx).comp Q h1).const_mul (m ^ 2)).congr_deriv (by ring)
  · exact (((hasDeriv_gee1 hx).comp Q h1).const_mul (m ^ 3)).congr_deriv (by ring)

end Surpyval.LargerFamiliesTilt

#print axioms Surpyval.LargerFamiliesTilt.ggamma_tilted_highest
#print axioms Surpyval.LargerFamiliesTilt.ggamma_tilted_bend
