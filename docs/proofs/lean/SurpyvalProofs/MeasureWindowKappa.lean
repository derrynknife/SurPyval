import SurpyvalProofs.EtaSigma

/-!
# Three functions of a hazard: `κ`, its slope and its second derivative

What Theorem 36a of `docs/proofs/other_measures.rst` (section "Units seen through windows") says first. `κ t = log ((1 - exp (-t)) / t)` is the log of the chance of a
failure by the hazard `t`, over `t`; `κ' t = 1 / (exp t - 1) - 1 / t` and `κ'' t = 1 / t ^ 2 - 1 / (4 sinh (t / 2) ^ 2)`. At `t = 0`, where the formulas say nothing,
they are 0, `-1 / 2` and `1 / 12` (`kappa`, `kappa1`, `kappa2`; `kappa_of_ne`, `kappa1_of_ne`, `kappa2_of_ne`).

* Each is the slope of the one before (`hasDerivAt_kappa`, `hasDerivAt_kappa1`), at 0 too, and for `t < 0`.
* For `t ≥ 0`: `κ` falls from 0 (`kappa_falls`); `κ'` rises from `-1 / 2` to 0 (`kappa1_rises`, `kappa1_lim`); `κ''` falls from `1 / 12` to 0 (`kappa2_falls`,
  `kappa2_lim`); `t κ' t` falls from 0 to -1 (`by_kappa1_falls`, `by_kappa1_lim`); and `t ^ 2 κ'' t` rises from 0 to 1 (`by_kappa2_rises`, `by_kappa2_lim`).
* So they lie between these numbers: `kappa_le`, `kappa1_mem`, `kappa2_mem`, `by_kappa1_mem`, `by_kappa2_mem`.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowKappa

/-- `κ t = log ((1 - exp (-t)) / t)`, and 0 at 0. -/
noncomputable def kappa (t : ℝ) : ℝ := if t = 0 then 0 else log ((1 - exp (-t)) / t)

/-- `κ' t = 1 / (exp t - 1) - 1 / t`, and `-1 / 2` at 0. -/
noncomputable def kappa1 (t : ℝ) : ℝ := if t = 0 then -(1 / 2) else 1 / (exp t - 1) - 1 / t

/-- `κ'' t = 1 / t ^ 2 - 1 / (4 sinh (t / 2) ^ 2)`, and `1 / 12` at 0. -/
noncomputable def kappa2 (t : ℝ) : ℝ := if t = 0 then 1 / 12 else 1 / t ^ 2 - 1 / (4 * sinh (t / 2) ^ 2)

lemma kappa_zero : kappa 0 = 0 := by simp [kappa]
lemma kappa1_zero : kappa1 0 = -(1 / 2) := by simp [kappa1]
lemma kappa2_zero : kappa2 0 = 1 / 12 := by simp [kappa2]

variable {s t : ℝ}

lemma kappa_of_ne (ht : t ≠ 0) : kappa t = log ((1 - exp (-t)) / t) := by rw [kappa, ite_eq_right ht]
lemma kappa1_of_ne (ht : t ≠ 0) : kappa1 t = 1 / (exp t - 1) - 1 / t := by rw [kappa1, ite_eq_right ht]
lemma kappa2_of_ne (ht : t ≠ 0) : kappa2 t = 1 / t ^ 2 - 1 / (4 * sinh (t / 2) ^ 2) := by rw [kappa2, ite_eq_right ht]

lemma expm1_ne (ht : t ≠ 0) : exp t - 1 ≠ 0 := fun h => ht ((exp_eq_one_iff t).mp (by linarith))

/-- `(1 - exp (-t)) / t > 0`, on either side of 0. -/
lemma gone_over_pos (ht : t ≠ 0) : 0 < (1 - exp (-t)) / t := by
  rcases lt_or_gt_of_ne ht with h | h
  · exact div_pos_of_neg_of_neg (sub_neg.mpr (one_lt_exp_iff.mpr (neg_pos.mpr h))) h
  · exact div_pos (sub_pos.mpr (exp_lt_one_iff.mpr (neg_lt_zero.mpr h))) h

/-- For `t > 0`, `κ t` is the log of `1 - exp (-t)` less the log of `t`. -/
lemma kappa_eq_sub (ht : 0 < t) : kappa t = log (1 - exp (-t)) - log t := by
  rw [kappa_of_ne ht.ne', log_div (sub_pos.mpr (exp_lt_one_iff.mpr (neg_lt_zero.mpr ht))).ne' ht.ne']

/-- `t exp (κ t) = 1 - exp (-t)`, at 0 too. -/
lemma mul_exp_kappa (t : ℝ) : t * exp (kappa t) = 1 - exp (-t) := by
  rcases eq_or_ne t 0 with rfl | ht
  · simp
  · rw [kappa_of_ne ht, exp_log (gone_over_pos ht), mul_div_cancel₀ _ ht]

/-- `κ' = -σ` and `κ'' = -σ'` of Lemma 1 of `turning_count.rst`. -/
lemma kappa1_eq (t : ℝ) : kappa1 t = -sigmaOf t := by
  rcases eq_or_ne t 0 with rfl | ht
  · rw [kappa1_zero, sigmaOf_zero]
  · rw [kappa1_of_ne ht, sigmaOf, ite_eq_right ht, etaOf]
    have := expm1_ne ht
    field_simp; ring

lemma kappa2_eq (t : ℝ) : kappa2 t = -sigmaMoves t := by
  rcases eq_or_ne t 0 with rfl | ht
  · rw [kappa2_zero, sigmaMoves, ite_eq_left rfl, neg_neg]
  · rw [kappa2_of_ne ht, sigmaMoves, ite_eq_right ht, neg_neg, chiOf]
    have h : sinh (t / 2) ≠ 0 := fun h => ht (by linarith [sinh_eq_zero.mp h])
    field_simp; ring

/-- `t κ' t = η t - 1` and `t ^ 2 κ'' t = χ t` for `t > 0`. -/
lemma by_kappa1_eq (ht : 0 < t) : t * kappa1 t = etaOf t - 1 := by rw [kappa1_eq, eta_sigma_eq ht]; ring
lemma by_kappa2_eq (ht : 0 < t) : t ^ 2 * kappa2 t = chiOf t := by
  rw [kappa2_eq, sigmaMoves, ite_eq_right ht.ne', neg_neg, mul_div_cancel₀ _ (pow_pos ht 2).ne']

lemma kappa2_neg (t : ℝ) : kappa2 (-t) = kappa2 t := by
  rcases eq_or_ne t 0 with rfl | ht
  · rw [neg_zero]
  · rw [kappa2_of_ne ht, kappa2_of_ne (neg_ne_zero.mpr ht), neg_div, sinh_neg, neg_sq, neg_sq]

/-! ## The bounds -/

/-- `-t / 2 ≤ κ t ≤ 0` for `t ≥ 0`. -/
lemma kappa_mem (ht : 0 ≤ t) : kappa t ∈ Icc (-(t / 2)) 0 := by
  rcases ht.eq_or_lt with rfl | ht
  · simp [kappa_zero]
  · have p := gone_over_pos ht.ne'
    rw [kappa_of_ne ht.ne']
    refine ⟨?_, log_nonpos p.le ((div_le_one ht).mpr (by linarith [add_one_le_exp (-t)]))⟩
    rw [le_log_iff_exp_le p, le_div_iff₀ ht]
    have k := self_le_sinh_iff.mpr (half_pos ht).le
    rw [sinh_eq] at k
    have e1 : exp (-(t / 2)) * exp (t / 2) = 1 := by rw [← exp_add]; simp
    have e2 : exp (-(t / 2)) * exp (-(t / 2)) = exp (-t) := by rw [← exp_add]; congr 1; ring
    have := mul_le_mul_of_nonneg_left k (exp_pos (-(t / 2))).le
    nlinarith

lemma kappa_le (ht : 0 ≤ t) : kappa t ≤ 0 := (kappa_mem ht).2

lemma kappa_mirror (t : ℝ) : kappa (-t) = kappa t + t := by
  rcases eq_or_ne t 0 with rfl | ht
  · simp [kappa_zero]
  · have e : (1 - exp (- -t)) / -t = (1 - exp (-t)) / t * exp t := by
      rw [neg_neg, exp_neg]; have := (exp_pos t).ne'; field_simp; ring
    rw [kappa_of_ne ht, kappa_of_ne (neg_ne_zero.mpr ht), e, log_mul (gone_over_pos ht).ne' (exp_pos t).ne', log_exp]

lemma abs_kappa_le (t : ℝ) : |kappa t| ≤ |t| := by
  rcases le_total 0 t with h | h
  · have := kappa_mem h
    rw [abs_of_nonneg h, abs_le]; exact ⟨by linarith [this.1], by linarith [this.2]⟩
  · have := kappa_mem (neg_nonneg.mpr h)
    rw [kappa_mirror] at this
    rw [abs_of_nonpos h, abs_le]; exact ⟨by linarith [this.1], by linarith [this.2]⟩

/-! ## Each is the slope of the one before -/

/-- **`κ'` is the slope of `κ`**, for every `t`. -/
theorem hasDerivAt_kappa (t : ℝ) : HasDerivAt kappa (kappa1 t) t := by
  have off : ∀ y ≠ (0 : ℝ), HasDerivAt kappa (kappa1 y) y := fun y hy => by
    have d1 : HasDerivAt (fun y : ℝ => 1 - exp (-y)) (exp (-y)) y := ((hasDerivAt_neg y).exp.const_sub 1).congr_deriv (by ring)
    have d : HasDerivAt (fun y : ℝ => log ((1 - exp (-y)) / y)) _ y := (d1.div (hasDerivAt_id' y) hy).log (gone_over_pos hy).ne'
    refine (d.congr_deriv ?_).congr_of_eventuallyEq ?_
    · rw [kappa1_of_ne hy]
      have h1 := expm1_ne hy
      have h2 := (exp_pos y).ne'
      have e : exp (-y) = 1 / exp y := by rw [exp_neg, one_div]
      have h3 : 1 - exp (-y) = (exp y - 1) / exp y := by rw [e]; field_simp
      have e2 : ((fun y : ℝ => 1 - exp (-y)) / (fun y : ℝ => y)) y = (exp y - 1) / exp y / y := by rw [← h3]; rfl
      rw [e2, h3, e]
      field_simp
    · filter_upwards [eventually_ne_nhds hy] with z hz
      rw [kappa_of_ne hz]
  rcases eq_or_ne t 0 with rfl | ht
  · refine hasDerivAt_of_hasDerivAt_of_ne off ?_ ?_
    · rw [ContinuousAt, kappa_zero]
      refine squeeze_zero_norm (fun t => ?_) (tendsto_norm_zero (E := ℝ))
      exact abs_kappa_le t
    · have : kappa1 = fun t => -sigmaOf t := funext kappa1_eq
      rw [this]; exact hasDeriv_sigma_zero.continuousAt.neg
  · exact off t ht

/-- **`κ''` is the slope of `κ'`**, for every `t`. -/
theorem hasDerivAt_kappa1 (t : ℝ) : HasDerivAt kappa1 (kappa2 t) t := by
  have e : kappa1 = fun t => -sigmaOf t := funext kappa1_eq
  rcases le_total 0 t with h | h
  · rw [e, kappa2_eq]; exact (sigma_slope h).neg
  · have d := (sigma_slope (neg_nonneg.mpr h)).comp t (hasDerivAt_neg t)
    have e' : kappa1 = fun t => sigmaOf (-t) - 1 := by funext t; rw [kappa1_eq, sigma_mirror]; ring
    rw [e']
    refine (d.sub_const 1).congr_deriv ?_
    rw [← kappa2_neg, kappa2_eq]; ring

theorem continuous_kappa : Continuous kappa := continuous_iff_continuousAt.mpr fun t => (hasDerivAt_kappa t).continuousAt
theorem continuous_kappa1 : Continuous kappa1 := continuous_iff_continuousAt.mpr fun t => (hasDerivAt_kappa1 t).continuousAt

/-- `κ''` is continuous, at 0 too. -/
theorem continuous_kappa2 : Continuous kappa2 := by
  rw [continuous_iff_continuousAt]
  intro t
  rcases eq_or_ne t 0 with rfl | ht
  · have b : ∀ t, 0 < t → |kappa2 t - 1 / 12| ≤ t ^ 2 / 144 := fun t ht => by
      have k := chi_between ht
      rw [← by_kappa2_eq ht, mul_div_cancel_left₀ _ (pow_pos ht 2).ne'] at k
      rw [abs_le]; exact ⟨by linarith [k.1], by linarith [k.2, sq_nonneg t]⟩
    have b' : ∀ t, |kappa2 t - 1 / 12| ≤ t ^ 2 / 144 := fun t => by
      rcases lt_trichotomy t 0 with h | rfl | h
      · rw [← kappa2_neg, ← neg_sq]; exact b _ (neg_pos.mpr h)
      · simp [kappa2_zero]
      · exact b _ h
    rw [ContinuousAt, kappa2_zero, tendsto_iff_norm_sub_tendsto_zero]
    have l : Tendsto (fun t : ℝ => t ^ 2 / 144) (𝓝 0) (𝓝 0) := by
      have : Continuous fun t : ℝ => t ^ 2 / 144 := by fun_prop
      simpa using this.tendsto 0
    exact squeeze_zero (fun _ => norm_nonneg _) b' l
  · have s0 : sinh (t / 2) ≠ 0 := fun h => ht (by linarith [sinh_eq_zero.mp h])
    have c : ContinuousAt (fun t : ℝ => 1 / t ^ 2 - 1 / (4 * sinh (t / 2) ^ 2)) t := by
      refine (continuousAt_const.div (continuousAt_id.pow 2) (pow_ne_zero 2 ht)).sub (continuousAt_const.div ?_ (mul_ne_zero four_ne_zero (pow_ne_zero 2 s0)))
      exact (continuous_const.mul ((continuous_sinh.comp (continuous_id.div_const 2)).pow 2)).continuousAt
    refine c.congr ?_
    filter_upwards [eventually_ne_nhds ht] with z hz
    rw [kappa2_of_ne hz]

/-! ## Up and down -/

/-- **`κ'` rises** for `t ≥ 0`. -/
theorem kappa1_rises : StrictMonoOn kappa1 (Ici 0) := by
  refine strictMonoOn_of_deriv_pos (convex_Ici 0) continuous_kappa1.continuousOn fun t ht => ?_
  rw [interior_Ici] at ht
  rw [(hasDerivAt_kappa1 t).deriv, kappa2_eq]
  have h := sigmaMoves_rises (mem_Ici.mpr (le_of_lt ht)) (mem_Ici.mpr (by linarith [mem_Ioi.mp ht] : (0 : ℝ) ≤ t + 1)) (lt_add_one t)
  have t1 : 0 < t + 1 := by linarith [mem_Ioi.mp ht]
  have : 0 ≤ chiOf (t + 1) / (t + 1) ^ 2 := div_nonneg (chiOf_nonneg t1) (by positivity)
  have k : sigmaMoves (t + 1) = -(chiOf (t + 1) / (t + 1) ^ 2) := by rw [sigmaMoves, ite_eq_right t1.ne']
  linarith

/-- ... **from `-1 / 2` at 0 to 0** at infinity. -/
theorem kappa1_lim : Tendsto kappa1 atTop (𝓝 0) := by
  have e : kappa1 = fun t => -sigmaOf t := funext kappa1_eq
  rw [e, ← neg_zero]; exact eta_sigma.2.2.2.1.neg

lemma kappa1_mem (ht : 0 ≤ t) : kappa1 t ∈ Ico (-(1 / 2)) 0 := by
  constructor
  · rw [← kappa1_zero]; exact kappa1_rises.monotoneOn (mem_Ici.mpr le_rfl) (mem_Ici.mpr ht) ht
  · rcases ht.eq_or_lt with rfl | ht
    · rw [kappa1_zero]; norm_num
    · rw [kappa1_eq]; linarith [sigma_pos ht]

/-- **`κ` falls** for `t ≥ 0`, from 0 at 0. -/
theorem kappa_falls : StrictAntiOn kappa (Ici 0) := by
  refine strictAntiOn_of_deriv_neg (convex_Ici 0) continuous_kappa.continuousOn fun t ht => ?_
  rw [interior_Ici] at ht
  rw [(hasDerivAt_kappa t).deriv]; exact (kappa1_mem (le_of_lt ht)).2

/-- **`κ''` falls** for `t ≥ 0`. -/
theorem kappa2_falls : StrictAntiOn kappa2 (Ici 0) := fun s hs t ht h => by
  rw [kappa2_eq, kappa2_eq]; exact neg_lt_neg (sigmaMoves_rises hs ht h)

lemma by_kappa2_le (ht : 0 < t) : t ^ 2 * kappa2 t < 1 := by
  rw [by_kappa2_eq ht, chiOf]
  have : 0 < (t / 2 / sinh (t / 2)) ^ 2 := by have := sinh_half_pos ht; positivity
  linarith

/-- ... **from `1 / 12` at 0 to 0** at infinity. -/
theorem kappa2_lim : Tendsto kappa2 atTop (𝓝 0) := by
  have l : Tendsto (fun t : ℝ => 1 / t ^ 2) atTop (𝓝 0) := by
    have := (tendsto_inv_atTop_zero (𝕜 := ℝ)).pow 2
    rw [zero_pow two_ne_zero] at this
    simpa only [one_div, inv_pow] using this
  refine squeeze_zero' ((eventually_gt_atTop 0).mono fun t ht => ?_) ((eventually_gt_atTop 0).mono fun t ht => ?_) l
  · have k := chiOf_nonneg ht
    rw [← by_kappa2_eq ht] at k
    exact nonneg_of_mul_nonneg_right k (pow_pos ht 2)
  · rw [le_div_iff₀ (pow_pos ht 2), mul_comm]; exact (by_kappa2_le ht).le

lemma kappa2_mem (ht : 0 ≤ t) : kappa2 t ∈ Ioc (0 : ℝ) (1 / 12) := by
  constructor
  · have t1 : 0 < t + 1 := by linarith
    have k := chiOf_nonneg t1
    rw [← by_kappa2_eq t1] at k
    exact (nonneg_of_mul_nonneg_right k (pow_pos t1 2)).trans_lt (kappa2_falls (mem_Ici.mpr ht) (mem_Ici.mpr t1.le) (lt_add_one t))
  · rw [← kappa2_zero]; exact kappa2_falls.antitoneOn (mem_Ici.mpr le_rfl) (mem_Ici.mpr ht) ht

/-- **`t κ' t` falls** for `t ≥ 0`, from 0 at 0. -/
theorem by_kappa1_falls : StrictAntiOn (fun t => t * kappa1 t) (Ici 0) := fun s hs t ht h => by
  have ht' : 0 < t := (mem_Ici.mp hs).trans_lt h
  change t * kappa1 t < s * kappa1 s
  rcases (mem_Ici.mp hs).eq_or_lt with rfl | hs
  · rw [zero_mul]; exact mul_neg_of_pos_of_neg ht' (kappa1_mem ht'.le).2
  · rw [by_kappa1_eq hs, by_kappa1_eq ht']; linarith [eta_sigma.1 (mem_Ioi.mpr hs) (mem_Ioi.mpr ht') h]

/-- ... **to -1** at infinity. -/
theorem by_kappa1_lim : Tendsto (fun t => t * kappa1 t) atTop (𝓝 (-1)) := by
  have := eta_sigma.2.1.sub_const 1
  rw [zero_sub] at this
  exact this.congr' ((eventually_gt_atTop 0).mono fun t ht => (by_kappa1_eq ht).symm)

lemma by_kappa1_mem (ht : 0 ≤ t) : t * kappa1 t ∈ Ioc (-1 : ℝ) 0 := by
  refine ⟨?_, mul_nonpos_of_nonneg_of_nonpos ht (kappa1_mem ht).2.le⟩
  rcases ht.eq_or_lt with rfl | ht
  · norm_num
  · rw [by_kappa1_eq ht]; linarith [etaOf_pos ht]

/-- **`t ^ 2 κ'' t` rises** for `t ≥ 0`, from 0 at 0. -/
theorem by_kappa2_rises : StrictMonoOn (fun t => t ^ 2 * kappa2 t) (Ici 0) := fun s hs t ht h => by
  have ht' : 0 < t := (mem_Ici.mp hs).trans_lt h
  change s ^ 2 * kappa2 s < t ^ 2 * kappa2 t
  rcases (mem_Ici.mp hs).eq_or_lt with rfl | hs
  · rw [zero_pow two_ne_zero, zero_mul]; exact mul_pos (pow_pos ht' 2) (kappa2_mem ht).1
  · rw [by_kappa2_eq hs, by_kappa2_eq ht', chiOf_eq, chiOf_eq]; linarith [cschPart_lt hs h]

/-- ... **to 1** at infinity. -/
theorem by_kappa2_lim : Tendsto (fun t => t ^ 2 * kappa2 t) atTop (𝓝 1) := by
  have l : Tendsto (fun u : ℝ => u / sinh u) atTop (𝓝 0) := by
    -- `sinh u ≥ u ^ 2 / 4`
    refine squeeze_zero' ((eventually_gt_atTop 0).mono fun u hu => (div_pos hu (sinh_pos_iff.mpr hu)).le) ((eventually_gt_atTop 2).mono fun u hu => ?_)
      (g := fun u => 4 * u⁻¹) (by simpa using (tendsto_inv_atTop_zero (𝕜 := ℝ)).const_mul 4)
    have u0 : 0 < u := by linarith
    have k := quadratic_le_exp_of_nonneg u0.le
    have k' : exp (-u) ≤ 1 := exp_le_one_iff.mpr (by linarith)
    have : u ^ 2 / 4 ≤ sinh u := by rw [sinh_eq]; linarith
    rw [div_le_iff₀ (sinh_pos_iff.mpr u0)]
    calc u = 4 * u⁻¹ * (u ^ 2 / 4) := by field_simp
      _ ≤ 4 * u⁻¹ * sinh u := mul_le_mul_of_nonneg_left this (by positivity)
  have l2 : Tendsto (fun t : ℝ => t / 2) atTop atTop := tendsto_id.atTop_div_const two_pos
  have := ((l.comp l2).pow 2).const_sub 1
  rw [zero_pow two_ne_zero, sub_zero] at this
  refine this.congr' ((eventually_gt_atTop 0).mono fun t ht => ?_)
  change 1 - (t / 2 / sinh (t / 2)) ^ 2 = t ^ 2 * kappa2 t
  rw [by_kappa2_eq ht, chiOf]

lemma by_kappa2_mem (ht : 0 ≤ t) : t ^ 2 * kappa2 t ∈ Ico (0 : ℝ) 1 := by
  refine ⟨mul_nonneg (sq_nonneg t) (kappa2_mem ht).1.le, ?_⟩
  rcases ht.eq_or_lt with rfl | ht
  · norm_num
  · exact by_kappa2_le ht

end Surpyval.MeasureWindowKappa

#print axioms Surpyval.MeasureWindowKappa.hasDerivAt_kappa
#print axioms Surpyval.MeasureWindowKappa.hasDerivAt_kappa1
#print axioms Surpyval.MeasureWindowKappa.continuous_kappa2
#print axioms Surpyval.MeasureWindowKappa.kappa_falls
#print axioms Surpyval.MeasureWindowKappa.kappa1_rises
#print axioms Surpyval.MeasureWindowKappa.kappa1_lim
#print axioms Surpyval.MeasureWindowKappa.kappa2_falls
#print axioms Surpyval.MeasureWindowKappa.kappa2_lim
#print axioms Surpyval.MeasureWindowKappa.by_kappa1_falls
#print axioms Surpyval.MeasureWindowKappa.by_kappa1_lim
#print axioms Surpyval.MeasureWindowKappa.by_kappa2_rises
#print axioms Surpyval.MeasureWindowKappa.by_kappa2_lim
