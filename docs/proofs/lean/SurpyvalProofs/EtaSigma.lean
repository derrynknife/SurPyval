import SurpyvalProofs.StripKinds

/-!
# The two functions `η` and `σ`

**Lemma 1** of `docs/proofs/turning_count.rst` (`eta_sigma`). `etaOf z = z / (e ^ z - 1)` is what a unit that is known to have failed in a stretch of the hazard `z` adds to the slope in the log of the scale, and `σ(z) = (1 - η(z)) / z`.
The page says that `σ'` rises on `[0, 1]`. It rises for all `z ≥ 0`.
-/

open Real Set Filter Topology

namespace Surpyval

/-- `σ(z) = (1 - η(z)) / z`, and `1 / 2` at 0. -/
noncomputable def sigmaOf (z : ℝ) : ℝ := if z = 0 then 1 / 2 else (1 - etaOf z) / z

/-- `σ'`: `-1 / 12` at 0. -/
noncomputable def sigmaMoves (z : ℝ) : ℝ := if z = 0 then -(1 / 12) else -(chiOf z / z ^ 2)

lemma sigmaOf_zero : sigmaOf 0 = 1 / 2 := by simp [sigmaOf]

lemma eta_sigma_eq {z : ℝ} (hz : 0 < z) : etaOf z = 1 - z * sigmaOf z := by
  unfold sigmaOf; rw [ite_eq_right hz.ne']; have := hz.ne'; field_simp; ring

lemma sigma_rest {z : ℝ} (hz : 0 < z) : 1 - z - etaOf z = -(z * (1 - sigmaOf z)) := by rw [eta_sigma_eq hz]; ring

/-- `η (1 - η - z) = χ - 1 + η`, both ways to write the slope. -/
lemma chi_eta {z : ℝ} (hz : 0 < z) : etaOf z * (1 - z - etaOf z) = etaOf z - 1 + chiOf z := by
  have e : exp z = exp (z / 2) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
  have p := exp_pos (z / 2)
  have g : 1 < exp (z / 2) := one_lt_exp_iff.mpr (by linarith)
  have s : sinh (z / 2) = (exp (z / 2) ^ 2 - 1) / (2 * exp (z / 2)) := by rw [sinh_eq, exp_neg]; field_simp
  have ne : exp (z / 2) ^ 2 - 1 ≠ 0 := by nlinarith
  unfold chiOf etaOf
  rw [s, e]; field_simp; ring

lemma hasDeriv_sigma {z : ℝ} (hz : 0 < z) : HasDerivAt sigmaOf (sigmaMoves z) z := by
  have d := ((hasDeriv_etaOf hz).const_sub 1).div (hasDerivAt_id z) hz.ne'
  refine (d.congr_deriv ?_).congr_of_eventuallyEq ?_
  · unfold sigmaMoves; rw [ite_eq_right hz.ne', chi_eta hz]; simp only [id]; have := hz.ne'; field_simp; ring
  · filter_upwards [eventually_ne_nhds hz.ne'] with y hy
    simp only [sigmaOf, ite_eq_right hy]; rfl

/-- `σ(-z) = 1 - σ(z)`. -/
lemma sigma_mirror (z : ℝ) : sigmaOf (-z) = 1 - sigmaOf z := by
  rcases eq_or_ne z 0 with rfl | hz
  · rw [neg_zero, sigmaOf_zero]; norm_num
  · unfold sigmaOf etaOf
    rw [ite_eq_right hz, ite_eq_right (neg_ne_zero.mpr hz), exp_neg]
    have : exp z - 1 ≠ 0 := fun h => hz (exp_eq_one_iff z |>.mp (by linarith))
    have p := exp_pos z
    have e : (exp z)⁻¹ - 1 = -(exp z - 1) / exp z := by field_simp; ring
    rw [e]; field_simp; ring

/-- `(1 - z ^ 2 / 12) / 12 ≤ χ(z) / z ^ 2 ≤ 1 / 12`. -/
lemma chi_between {z : ℝ} (hz : 0 < z) : (1 - z ^ 2 / 12) / 12 ≤ chiOf z / z ^ 2 ∧ chiOf z / z ^ 2 ≤ 1 / 12 := by
  have up := chiOf_le hz
  refine ⟨?_, by rw [div_le_div_iff₀ (by positivity) (by norm_num)]; linarith⟩
  have u : 0 < z / 2 := by linarith
  have cub : z / 2 + (z / 2) ^ 3 / 6 ≤ sinh (z / 2) := by
    have k2 := nonneg_of_deriv (F := fun w => sinh w - w) (F' := fun w => cosh w - 1) (by simp) (fun w => (hasDerivAt_sinh w).sub (hasDerivAt_id w)) fun w _ => by linarith [one_le_cosh w]
    have k1 := nonneg_of_deriv (F := fun w => cosh w - 1 - w ^ 2 / 2) (F' := fun w => sinh w - w) (by simp) (fun w => by
      exact (((hasDerivAt_cosh w).sub_const 1).sub (((hasDerivAt_id w).pow 2).div_const 2)).congr_deriv (by simp only [id]; ring)) fun w hw => k2 w hw.le
    have k0 := nonneg_of_deriv (F := fun w => sinh w - w - w ^ 3 / 6) (F' := fun w => cosh w - 1 - w ^ 2 / 2) (by simp) (fun w => by
      exact (((hasDerivAt_sinh w).sub (hasDerivAt_id w)).sub (((hasDerivAt_id w).pow 3).div_const 6)).congr_deriv (by simp only [id]; ring)) fun w hw => k1 w hw.le
    linarith [k0 (z / 2) u.le]
  have s := sinh_half_pos hz
  have sq : (z / 2) ^ 2 + (z / 2) ^ 4 / 3 ≤ sinh (z / 2) ^ 2 := by
    have := pow_le_pow_left₀ (by positivity) cub 2
    nlinarith [pow_pos u 6]
  have rat : (z / 2 / sinh (z / 2)) ^ 2 = 1 - chiOf z := by unfold chiOf; ring
  have low : (1 - chiOf z) * (z / 2) ^ 2 / 3 ≤ chiOf z := by
    rw [← rat]; unfold chiOf
    have : (z / 2 / sinh (z / 2)) ^ 2 * (z / 2) ^ 2 / 3 + (z / 2 / sinh (z / 2)) ^ 2 = ((z / 2) ^ 2 + (z / 2) ^ 4 / 3) / sinh (z / 2) ^ 2 := by field_simp; ring
    have : ((z / 2) ^ 2 + (z / 2) ^ 4 / 3) / sinh (z / 2) ^ 2 ≤ 1 := by rwa [div_le_one (by positivity)]
    linarith
  rw [le_div_iff₀ (by positivity)]
  nlinarith [mul_le_mul_of_nonneg_right (show 1 - z ^ 2 / 12 ≤ 1 - chiOf z by linarith) (show 0 ≤ (z / 2) ^ 2 / 3 by positivity)]

lemma sigmaMoves_lim : Tendsto sigmaMoves (𝓝[>] 0) (𝓝 (-(1 / 12))) := by
  have l : Tendsto (fun z : ℝ => (1 - z ^ 2 / 12) / 12) (𝓝[>] 0) (𝓝 (1 / 12)) := by
    have : Continuous fun z : ℝ => (1 - z ^ 2 / 12) / 12 := by fun_prop
    have := this.tendsto 0
    norm_num at this; norm_num; exact this.mono_left nhdsWithin_le_nhds
  have := (tendsto_of_tendsto_of_tendsto_of_le_of_le' l tendsto_const_nhds (eventually_nhdsWithin_of_forall fun z hz => (chi_between hz).1) (eventually_nhdsWithin_of_forall fun z hz => (chi_between hz).2)).neg
  refine this.congr' (eventually_nhdsWithin_of_forall fun z hz => ?_)
  unfold sigmaMoves; rw [ite_eq_right (ne_of_gt hz)]

lemma sigma_below {z : ℝ} (hz : 0 < z) : sigmaOf z ≤ 1 / 2 := by
  have := eta_half hz
  rw [eta_sigma_eq hz] at this
  by_contra hc; nlinarith [mul_lt_mul_of_pos_left (not_le.mp hc) hz]

lemma sigma_pos {z : ℝ} (hz : 0 < z) : 0 < sigmaOf z := by
  unfold sigmaOf; rw [ite_eq_right hz.ne']; exact div_pos (by linarith [etaOf_lt_one hz]) hz

/-- `σ` is at least the line from `1 / 2` with the slope `-1 / 12`, `1 / 2 - z / 12`. -/
lemma sigma_line {z : ℝ} (hz : 0 < z) : 1 / 2 - z / 12 ≤ sigmaOf z := by
  have h0 := exp_pos z
  have g := expm1_pos hz
  -- `z² + 6 z + 12 ≤ (z² - 6 z + 12) e ^ z`
  have k2 := nonneg_of_deriv (F := fun w => (w ^ 2 - 2 * w + 2) * exp w - 2) (F' := fun w => w ^ 2 * exp w) (by simp) (fun w =>
    (((((hasDerivAt_id w).pow 2).sub ((hasDerivAt_id w).const_mul 2)).add_const 2).mul (hasDerivAt_exp w)).sub_const 2 |>.congr_deriv (by simp only [id, Pi.pow_apply, Pi.sub_apply]; ring)) fun w _ => by positivity
  have k1 := nonneg_of_deriv (F := fun w => (w ^ 2 - 4 * w + 6) * exp w - 2 * w - 6) (F' := fun w => (w ^ 2 - 2 * w + 2) * exp w - 2) (by simp) (fun w =>
    ((((((hasDerivAt_id w).pow 2).sub ((hasDerivAt_id w).const_mul 4)).add_const 6).mul (hasDerivAt_exp w)).sub ((hasDerivAt_id w).const_mul 2)).sub_const 6 |>.congr_deriv (by simp only [id, Pi.pow_apply, Pi.sub_apply]; ring)) fun w hw => k2 w hw.le
  have k0 := nonneg_of_deriv (F := fun w => (w ^ 2 - 6 * w + 12) * exp w - w ^ 2 - 6 * w - 12) (F' := fun w => (w ^ 2 - 4 * w + 6) * exp w - 2 * w - 6) (by simp) (fun w =>
    (((((((hasDerivAt_id w).pow 2).sub ((hasDerivAt_id w).const_mul 6)).add_const 12).mul (hasDerivAt_exp w)).sub ((hasDerivAt_id w).pow 2)).sub ((hasDerivAt_id w).const_mul 6)).sub_const 12 |>.congr_deriv (by simp only [id, Pi.pow_apply, Pi.sub_apply]; ring)) fun w hw => k1 w hw.le
  have := k0 z hz.le
  unfold sigmaOf etaOf
  rw [ite_eq_right hz.ne', le_div_iff₀ hz, le_sub_iff_add_le, ← le_sub_iff_add_le', div_le_iff₀ g]
  nlinarith

lemma sigma_continuous : ContinuousOn sigmaOf (Ici 0) := by
  intro z hz
  rcases (mem_Ici.mp hz).eq_or_lt with rfl | hz
  · have l : Tendsto (fun z : ℝ => 1 / 2 - z / 12) (𝓝[≥] 0) (𝓝 (1 / 2)) := by
      have : Continuous fun z : ℝ => 1 / 2 - z / 12 := by fun_prop
      have := this.tendsto 0
      norm_num at this; norm_num; exact this.mono_left nhdsWithin_le_nhds
    rw [ContinuousWithinAt, sigmaOf_zero]
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' l tendsto_const_nhds (eventually_nhdsWithin_of_forall fun z hz => ?_) (eventually_nhdsWithin_of_forall fun z hz => ?_)
    · rcases (mem_Ici.mp hz).eq_or_lt with rfl | hz
      · rw [sigmaOf_zero]; norm_num
      · exact sigma_line hz
    · rcases (mem_Ici.mp hz).eq_or_lt with rfl | hz
      · exact sigmaOf_zero.le
      · exact sigma_below hz
  · exact (hasDeriv_sigma hz).continuousAt.continuousWithinAt

/-- The slope at 0. -/
lemma hasDeriv_sigma_zero : HasDerivAt sigmaOf (-(1 / 12)) 0 := by
  have right : HasDerivWithinAt sigmaOf (-(1 / 12)) (Ici 0) 0 := by
    refine hasDerivWithinAt_Ici_of_tendsto_deriv (s := Ioi 0) (fun z hz => (hasDeriv_sigma hz).differentiableAt.differentiableWithinAt)
      ((sigma_continuous 0 (mem_Ici.mpr le_rfl)).mono Ioi_subset_Ici_self) self_mem_nhdsWithin ?_
    exact sigmaMoves_lim.congr' (eventually_nhdsWithin_of_forall fun z hz => (hasDeriv_sigma hz).deriv.symm)
  have left : HasDerivWithinAt sigmaOf (-(1 / 12)) (Iic 0) 0 := by
    have e : sigmaOf = fun z => 1 - sigmaOf (-z) := by funext z; rw [sigma_mirror]; ring
    have n : HasDerivWithinAt (fun z : ℝ => -z) (-1) (Iic 0) 0 := (hasDerivAt_neg 0).hasDerivWithinAt
    have r : HasDerivWithinAt sigmaOf (-(1 / 12)) (Ici 0) (-0) := by rw [neg_zero]; exact right
    have := (r.comp (0:ℝ) n fun z hz => by simpa using hz).const_sub 1
    rw [e]
    exact this.congr_deriv (by norm_num)
  have := right.union left
  rwa [Ici_union_Iic, hasDerivWithinAt_univ] at this

/-- The function behind `χ(z) / z ^ 2`, and its slope. -/
lemma gap_slope {u : ℝ} (hu : 0 < u) : HasDerivAt (fun u : ℝ => (1 / u ^ 2 - 1 / sinh u ^ 2) / 4) ((-(2 / u ^ 3) + 2 * cosh u / sinh u ^ 3) / 4) u ∧
    (-(2 / u ^ 3) + 2 * cosh u / sinh u ^ 3) / 4 < 0 := by
  have hs : 0 < sinh u := sinh_pos_iff.mpr hu
  constructor
  · have h1 := ((hasDerivAt_id u).pow 2).inv (by simpa using hu.ne')
    have h2 := ((hasDerivAt_sinh u).pow 2).inv (by simpa using hs.ne')
    have h3 := (h1.sub h2).div_const 4
    refine (h3.congr_deriv ?_).congr_of_eventuallyEq (Eventually.of_forall fun x => ?_)
    · simp only [id, Pi.pow_apply]; field_simp; ring
    · simp only [one_div, Pi.sub_apply, Pi.pow_apply, Pi.inv_apply, id]
  · have h1 : 2 * cosh u / sinh u ^ 3 < 2 / u ^ 3 := by
      rw [div_lt_div_iff₀ (by positivity) (by positivity)]
      linarith [cosh_lt_cube hu]
    linarith

lemma chiSq_strict {v w : ℝ} (hv : 0 < v) (h : v < w) : chiOf w / w ^ 2 < chiOf v / v ^ 2 := by
  have anti : StrictAntiOn (fun u : ℝ => (1 / u ^ 2 - 1 / sinh u ^ 2) / 4) (Ioi 0) := by
    refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun x hx => (gap_slope hx).1.continuousAt.continuousWithinAt) fun x hx => ?_
    rw [interior_Ioi] at hx; rw [(gap_slope hx).1.deriv]; exact (gap_slope hx).2
  rw [chiSq_eq hv, chiSq_eq (hv.trans h)]
  exact anti (mem_Ioi.mpr (by linarith)) (mem_Ioi.mpr (by linarith)) (by linarith)

/-- `σ'` rises. -/
lemma sigmaMoves_rises : StrictMonoOn sigmaMoves (Ici 0) := by
  intro v hv w hw h
  have w0 : 0 < w := (mem_Ici.mp hv).trans_lt h
  rcases (mem_Ici.mp hv).eq_or_lt with rfl | v0
  · have := chiSq_strict (half_pos w0) (half_lt_self w0)
    have := (chi_between (half_pos w0)).2
    unfold sigmaMoves; rw [ite_eq_left rfl, ite_eq_right w0.ne']; linarith
  · have := chiSq_strict v0 h
    unfold sigmaMoves; rw [ite_eq_right v0.ne', ite_eq_right w0.ne']; linarith

lemma sigma_slope {z : ℝ} (hz : 0 ≤ z) : HasDerivAt sigmaOf (sigmaMoves z) z := by
  rcases hz.eq_or_lt with rfl | hz
  · have : sigmaMoves 0 = -(1 / 12) := by simp [sigmaMoves]
    rw [this]; exact hasDeriv_sigma_zero
  · exact hasDeriv_sigma hz

/-- `η'`, and its bounds. -/
lemma eta_slope {z : ℝ} (hz : 0 < z) : HasDerivAt etaOf (-(etaOf z * (1 - sigmaOf z))) z ∧ 0 < etaOf z * (1 - sigmaOf z) ∧ etaOf z * (1 - sigmaOf z) ≤ 1 / 2 := by
  have s1 := sigma_below hz
  have s2 := sigma_line hz
  refine ⟨(hasDeriv_etaOf hz).congr_deriv ?_, mul_pos (etaOf_pos hz) (by linarith), ?_⟩
  · rw [sigma_rest hz]; have := hz.ne'; field_simp
  · rcases le_total z 4 with c | c
    · have e1 : etaOf z ≤ 1 - z / 2 + z ^ 2 / 12 := by rw [eta_sigma_eq hz]; nlinarith
      have : etaOf z * (1 - sigmaOf z) ≤ (1 - z / 2 + z ^ 2 / 12) * (1 / 2 + z / 12) := mul_le_mul e1 (by linarith) (by linarith) (by nlinarith [sq_nonneg (z - 3)])
      nlinarith [mul_nonneg hz.le (sub_nonneg.mpr c), mul_nonneg (mul_nonneg hz.le hz.le) (sub_nonneg.mpr c)]
    · have a := eta_below hz
      have b : exp (-z / 2) ≤ 1 / 2 := by
        have := add_one_le_exp (z / 2)
        have e : exp (-z / 2) * exp (z / 2) = 1 := by rw [← exp_add]; ring_nf; simp
        have := exp_pos (-z / 2)
        nlinarith
      have := sigma_pos hz
      have := etaOf_pos hz
      nlinarith

/-- **Lemma 1.** For `z > 0` both `η` and `σ` fall, to 0; `0 ≤ - η' ≤ 1 / 2`; with `D = z d / dz`, `D η = η (1 - η - z) = - z η (1 - σ)`; and `σ'` rises on `[0, 1]` (and on), from `- 1 / 12` at 0. -/
theorem eta_sigma :
    StrictAntiOn etaOf (Ioi 0) ∧ Tendsto etaOf atTop (𝓝 0) ∧ StrictAntiOn sigmaOf (Ioi 0) ∧ Tendsto sigmaOf atTop (𝓝 0) ∧
    (∀ z, 0 < z → 0 ≤ -deriv etaOf z ∧ -deriv etaOf z ≤ 1 / 2) ∧
    (∀ z, 0 < z → z * deriv etaOf z = etaOf z * (1 - etaOf z - z) ∧ z * deriv etaOf z = -(z * etaOf z * (1 - sigmaOf z))) ∧
    StrictMonoOn (deriv sigmaOf) (Icc 0 1) ∧ deriv sigmaOf 0 = -(1 / 12) := by
  have lim : Tendsto etaOf atTop (𝓝 0) := by
    have l : Tendsto (fun z : ℝ => exp (-z / 2)) atTop (𝓝 0) := by
      refine tendsto_exp_neg_atTop_nhds_zero.comp (g := fun x => exp (-x)) (f := fun z : ℝ => z / 2) (tendsto_id.atTop_div_const (by norm_num)) |>.congr fun z => ?_
      simp only [Function.comp]; congr 1; ring
    exact squeeze_zero' ((eventually_gt_atTop 0).mono fun z hz => (etaOf_pos hz).le) ((eventually_gt_atTop 0).mono fun z hz => eta_below hz) l
  refine ⟨?_, lim, ?_, ?_, fun z hz => ?_, fun z hz => ?_, fun v hv w hw h => ?_, hasDeriv_sigma_zero.deriv⟩
  · refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun x hx => (eta_slope hx).1.continuousAt.continuousWithinAt) fun x hx => ?_
    rw [interior_Ioi] at hx; rw [(eta_slope hx).1.deriv]; linarith [(eta_slope hx).2.1]
  · refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun x hx => (hasDeriv_sigma hx).continuousAt.continuousWithinAt) fun x hx => ?_
    rw [interior_Ioi] at hx
    have hx : 0 < x := hx
    have := sigmaMoves_rises (mem_Ici.mpr hx.le) (mem_Ici.mpr (by linarith : (0:ℝ) ≤ x + 1)) (by linarith)
    have : sigmaMoves (x + 1) ≤ 0 := by unfold sigmaMoves; rw [ite_eq_right (by linarith)]; have := chiOf_nonneg (show 0 < x + 1 by linarith); have : 0 ≤ chiOf (x + 1) / (x + 1) ^ 2 := by positivity
                                        linarith
    rw [(hasDeriv_sigma hx).deriv]; linarith
  · refine squeeze_zero' ((eventually_gt_atTop 0).mono fun z hz => (sigma_pos hz).le) ((eventually_gt_atTop 0).mono fun z hz => ?_) (tendsto_inv_atTop_zero (𝕜 := ℝ))
    unfold sigmaOf; rw [ite_eq_right (ne_of_gt hz), div_eq_mul_inv]
    have := etaOf_pos hz
    have : 0 < z⁻¹ := inv_pos.mpr hz
    nlinarith
  · rw [(eta_slope hz).1.deriv]; exact ⟨by linarith [(eta_slope hz).2.1], by linarith [(eta_slope hz).2.2]⟩
  · rw [(eta_slope hz).1.deriv]; exact ⟨by have := sigma_rest hz; linear_combination etaOf z * (-1) * this, by ring⟩
  · rw [(sigma_slope hv.1).deriv, (sigma_slope hw.1).deriv]
    exact sigmaMoves_rises hv.1 hw.1 h

end Surpyval

#print axioms Surpyval.eta_sigma
