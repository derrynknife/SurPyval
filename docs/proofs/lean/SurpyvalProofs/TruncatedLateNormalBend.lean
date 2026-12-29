import SurpyvalProofs.TruncatedLateNormalRidge

/-!
# The third derivative of the log of the area above a place is never 3/10

`h2 z`, the second slope of the hazard of the normal law, is above 0 and below 3/10 at every `z` (`hazard_bend_small`). The package takes 0.3 for it in the check of a fit with late entry (`_BEND` of `one_peak.py`); the greatest value is 0.2957, near -1.

With `α = hazN z` and `g = α - z` the slope of `h2` is `α T`, `T = g³ + 4 g² α + g α² - 3 g - α`. Where `T = 0` its own slope has the sign of `α² + 2 α g - g²`, so below 0 where `α ≤ 0.45` and above 0 where `α ≥ 0.46`. With the hazard at -0.98 and at -0.62, `T ≤ 0` from -0.98 on; before that either `T ≤ 0`, which bounds `h2` by itself, or `h2` rises up to a place where it is so.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedLateNormalBend

open TruncatedLateNormalCurve TruncatedLateNormalRidge

/-! ## Two values of the hazard -/

lemma exp_low {u : ℝ} (h0 : 0 ≤ u) (h1 : u ≤ 1) : 1 - u + u ^ 2 / 2 - u ^ 3 / 6 ≤ exp (-u) ∧ exp (-u) ≤ 1 - u + u ^ 2 / 2 - u ^ 3 / 6 + u ^ 4 / 24 + u ^ 5 / 100 := by
  have h := Real.exp_bound (x := -u) (by rw [abs_neg, abs_of_nonneg h0]; exact h1) (n := 5) (by norm_num)
  rw [abs_neg, abs_of_nonneg h0] at h
  norm_num [Finset.sum_range_succ, Nat.factorial] at h
  rw [abs_le] at h
  have h5 : u ^ 5 ≤ u ^ 4 := pow_le_pow_of_le_one h0 h1 (by norm_num)
  have h4 := pow_nonneg h0 4
  constructor
  · nlinarith [h.1]
  · nlinarith [h.2]

/-- The area between 0 and `x`. -/
lemma area_low {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) : x - x ^ 3 / 6 + x ^ 5 / 40 - x ^ 7 / 336 ≤ area x - area 0 := by
  have mono : MonotoneOn (fun x => area x - area 0 - (x - x ^ 3 / 6 + x ^ 5 / 40 - x ^ 7 / 336)) (Icc 0 1) := by
    have d : ∀ x : ℝ, HasDerivAt (fun x => area x - area 0 - (x - x ^ 3 / 6 + x ^ 5 / 40 - x ^ 7 / 336)) (bell x - (1 - x ^ 2 / 2 + (x ^ 2 / 2) ^ 2 / 2 - (x ^ 2 / 2) ^ 3 / 6)) x := fun x => by
      refine (((hasDeriv_area x).sub_const _).sub ((((hasDerivAt_id x).sub ((hasDerivAt_pow 3 x).div_const 6)).add ((hasDerivAt_pow 5 x).div_const 40)).sub ((hasDerivAt_pow 7 x).div_const 336))).congr_deriv ?_
      push_cast; ring
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 1) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt) fun x hx => ?_
    rw [interior_Icc] at hx
    rw [(d x).deriv]
    have hx0 := hx.1
    have hx1 := hx.2
    have := (exp_low (u := x ^ 2 / 2) (by positivity) (by nlinarith)).1
    have e : bell x = exp (-(x ^ 2 / 2)) := by unfold bell; congr 1; ring
    rw [e]; linarith
  have := mono (left_mem_Icc.2 zero_le_one) ⟨h0, h1⟩ h0
  simp only at this; norm_num at this; linarith

lemma tail_low {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) : 1.2532 + (x - x ^ 3 / 6 + x ^ 5 / 40 - x ^ 7 / 336) ≤ tailN (-x) := by
  have e0 := area_neg 0
  rw [neg_zero] at e0
  have e : tailN (-x) = allArea / 2 + (area x - area 0) := by unfold tailN; rw [area_neg]; linarith
  have : 2.5064 ≤ allArea := by
    rw [allArea_eq]; refine Real.le_sqrt_of_sq_le ?_
    have := Real.pi_gt_d4; norm_num at this ⊢; linarith
  rw [e]; linarith [area_low h0 h1]

lemma haz_one : hazN (-0.98) ≤ 0.2955 := by
  unfold hazN
  rw [div_le_iff₀ (tailN_pos _)]
  have t := tail_low (x := 0.98) (by norm_num) (by norm_num)
  have b := (exp_low (u := 0.98 ^ 2 / 2) (by norm_num) (by norm_num)).2
  have e : bell (-0.98) = exp (-(0.98 ^ 2 / 2)) := by unfold bell; congr 1; ring
  rw [e]; norm_num at t b ⊢; linarith

lemma haz_two : hazN (-0.62) ≤ 0.45 := by
  unfold hazN
  rw [div_le_iff₀ (tailN_pos _)]
  have t := tail_low (x := 0.62) (by norm_num) (by norm_num)
  have b := (exp_low (u := 0.62 ^ 2 / 2) (by norm_num) (by norm_num)).2
  have e : bell (-0.62) = exp (-(0.62 ^ 2 / 2)) := by unfold bell; congr 1; ring
  rw [e]; norm_num at t b ⊢; linarith

/-! ## The sign of the slope -/

noncomputable def T (z : ℝ) : ℝ := let g := hazN z - z; g ^ 3 + 4 * g ^ 2 * hazN z + g * hazN z ^ 2 - 3 * g - hazN z
noncomputable def T1 (z : ℝ) : ℝ := let g := hazN z - z; let p := hazN z * g; (p - 1) * (3 * g ^ 2 + 8 * p + hazN z ^ 2 - 3) + p * (4 * g ^ 2 + 2 * p - 1)

lemma g_pos (z : ℝ) : 0 < hazN z - z := sub_pos.2 (lt_hazN z)

lemma hasDeriv_h2 (z : ℝ) : HasDerivAt h2 (hazN z * T z) z := by
  have a := hasDeriv_hazN z
  have g := a.sub (hasDerivAt_id z)
  refine (a.mul (((g.pow 2).add (a.mul g)).sub_const 1)).congr_deriv ?_
  simp only [T, Pi.sub_apply, Pi.pow_apply, Pi.mul_apply, Pi.add_apply, id]; push_cast; ring

lemma hasDeriv_T (z : ℝ) : HasDerivAt T (T1 z) z := by
  have a := hasDeriv_hazN z
  have g := a.sub (hasDerivAt_id z)
  refine ((((((g.pow 3).add (((g.pow 2).const_mul 4).mul a)).add (g.mul (a.pow 2))).sub (g.const_mul 3)).sub a)).congr_deriv ?_
  simp only [T1, Pi.sub_apply, Pi.pow_apply, id]; push_cast; ring

/-- Where `T = 0`, with `r = α / g`. -/
lemma T1_at {z : ℝ} (h : T z = 0) : ∃ r > 0, T1 z * (1 + 4 * r + r ^ 2) ^ 2 = 6 * (r ^ 2 + 2 * r - 1) ∧ hazN z ^ 2 * (1 + 4 * r + r ^ 2) = r ^ 2 * (3 + r) := by
  have hg := g_pos z
  have ha := hazN_pos z
  refine ⟨hazN z / (hazN z - z), div_pos ha hg, ?_⟩
  unfold T at h; unfold T1
  simp only at h ⊢
  generalize hazN z - z = g at *
  generalize hazN z = a at *
  set r := a / g with hr
  have ea : a = r * g := by rw [hr]; field_simp
  rw [ea] at h ⊢
  have k : g ^ 2 * (1 + 4 * r + r ^ 2) - (3 + r) = 0 := by
    have : g * (g ^ 2 * (1 + 4 * r + r ^ 2) - (3 + r)) = 0 := by linear_combination h
    exact (mul_eq_zero.1 this).resolve_left hg.ne'
  constructor
  · linear_combination ((7 * r + 10 * r ^ 2 + r ^ 3) * (g ^ 2 * (1 + 4 * r + r ^ 2) + (3 + r)) - (3 + 12 * r + r ^ 2) * (1 + 4 * r + r ^ 2)) * k
  · linear_combination r ^ 2 * k

lemma T1_neg {z : ℝ} (h : T z = 0) (ha : hazN z ≤ 0.45) : T1 z < 0 := by
  obtain ⟨r, hr, e1, e2⟩ := T1_at h
  have h0 := hazN_pos z
  have : hazN z ^ 2 ≤ 0.2025 := by norm_num at ha ⊢; nlinarith
  have hQ : 0 < 1 + 4 * r + r ^ 2 := by positivity
  have k : r ^ 2 + 2 * r - 1 < 0 := by
    by_contra hc
    push Not at hc
    have : r ^ 2 * (3 + r) ≤ 0.2025 * (1 + 4 * r + r ^ 2) := by rw [← e2]; exact mul_le_mul_of_nonneg_right this hQ.le
    have : 0.414 ≤ r := by by_contra h; push Not at h; norm_num at h; nlinarith
    norm_num at *
    nlinarith [mul_nonneg hr.le (sub_nonneg.2 hc)]
  by_contra hc
  push Not at hc
  have := mul_nonneg hc (sq_nonneg (1 + 4 * r + r ^ 2))
  linarith

lemma T1_pos {z : ℝ} (h : T z = 0) (ha : 0.46 ≤ hazN z) : 0 < T1 z := by
  obtain ⟨r, hr, e1, e2⟩ := T1_at h
  have : 0.2116 ≤ hazN z ^ 2 := by norm_num at ha ⊢; nlinarith
  have hQ : 0 < 1 + 4 * r + r ^ 2 := by positivity
  have k : 0 < r ^ 2 + 2 * r - 1 := by
    by_contra hc
    push Not at hc
    have : 0.2116 * (1 + 4 * r + r ^ 2) ≤ r ^ 2 * (3 + r) := by rw [← e2]; exact mul_le_mul_of_nonneg_right this hQ.le
    have : r ≤ 0.4143 := by by_contra h; push Not at h; norm_num at h; nlinarith
    norm_num at *
    nlinarith [mul_nonneg hr.le (sub_nonneg.2 hc)]
  by_contra hc
  push Not at hc
  have := mul_nonpos_of_nonpos_of_nonneg hc (sq_nonneg (1 + 4 * r + r ^ 2))
  linarith

/-! ## From -0.98 on `h2` falls -/

lemma h1_lt_one (z : ℝ) : h1 z < 1 := (hazN_slope z).2

lemma T_right {z : ℝ} (ha : 0.46 ≤ hazN z) : T z ≤ 0 := by
  by_contra hc
  push Not at hc
  have up : ∀ x, z ≤ x → 0 ≤ T x := fun x hx => by
    have := stays (d := fun x => -T x) (a := z) (b := x) (fun y _ => (hasDeriv_T y).neg) (fun y hy h0 => by
      have := T1_pos (neg_eq_zero.1 h0) (ha.trans (hazN_mono.monotone hy.1)); linarith) (by linarith) x ⟨hx, le_rfl⟩
    linarith
  have rise : MonotoneOn h2 (Ici z) := monotoneOn_of_deriv_nonneg (convex_Ici z) (fun x _ => (hasDeriv_h2 x).continuousAt.continuousWithinAt) (fun x _ => (hasDeriv_h2 x).differentiableAt.differentiableWithinAt) fun x hx => by
    rw [(hasDeriv_h2 x).deriv]; rw [interior_Ici] at hx; exact mul_nonneg (hazN_pos x).le (up x (le_of_lt hx))
  have p : 0 < h2 z := hazN_bend z
  have line : MonotoneOn (fun x => h1 x - h2 z * x) (Ici z) := monotoneOn_of_deriv_nonneg (convex_Ici z) (fun x _ => ((hasDeriv_h1 x).sub ((hasDerivAt_id x).const_mul (h2 z))).continuousAt.continuousWithinAt)
    (fun x _ => ((hasDeriv_h1 x).sub ((hasDerivAt_id x).const_mul (h2 z))).differentiableAt.differentiableWithinAt) fun x hx => by
      have := ((hasDeriv_h1 x).sub ((hasDerivAt_id x).const_mul (h2 z))).deriv
      have e : deriv (fun x => h1 x - h2 z * x) x = h2 x - h2 z * 1 := this
      rw [interior_Ici] at hx
      rw [e]; have hx : z < x := hx; have := rise (mem_Ici.2 le_rfl) (mem_Ici.2 hx.le) hx.le; linarith
  have q : z ≤ z + 1 / h2 z := by
    have : 0 < 1 / h2 z := by positivity
    linarith
  have k := line (mem_Ici.2 le_rfl) (mem_Ici.2 q) q
  have e : h2 z * (z + 1 / h2 z) = h2 z * z + 1 := by field_simp
  simp only at k
  rw [e] at k
  have : 0 < h1 z := (hazN_slope z).1
  linarith [h1_lt_one (z + 1 / h2 z)]

lemma T_from {z : ℝ} (hz : -0.98 ≤ z) : T z ≤ 0 := by
  rcases le_or_gt z (-0.62) with h | h
  · have t0 : T (-0.98) ≤ 0 := by
      have h1 := haz_one
      have h2 := hazN_pos (-0.98)
      unfold T
      simp only
      generalize hazN (-0.98) = a at *
      norm_num at *
      nlinarith [mul_pos h2 h2, mul_nonneg h2.le (sub_nonneg.2 h1), mul_nonneg (mul_pos h2 h2).le (sub_nonneg.2 h1)]
    exact stays (d := T) (a := -0.98) (b := z) (fun y _ => hasDeriv_T y) (fun y hy h0 => T1_neg h0 ((hazN_mono.monotone (hy.2.le.trans h)).trans haz_two)) t0 z ⟨hz, le_rfl⟩
  · rcases le_or_gt 0.46 (hazN z) with h3 | h3
    · exact T_right h3
    · have h2 := hazN_pos z
      have hg := g_pos z
      have hg2 : hazN z - z ≤ hazN z + 0.62 := by norm_num at h ⊢; linarith
      unfold T
      simp only
      generalize hazN z - z = g at *
      generalize hazN z = a at *
      norm_num at *
      have e : g ^ 3 + 4 * g ^ 2 * a + g * a ^ 2 - 3 * g - a = g * (g ^ 2 + 4 * a * g + a ^ 2 - 3) - a := by ring
      suffices g * (g ^ 2 + 4 * a * g + a ^ 2 - 3) - a ≤ 0 by linarith
      rcases le_or_gt (g ^ 2 + 4 * a * g + a ^ 2 - 3) 0 with hX | hX
      · nlinarith [mul_nonneg hg.le (neg_nonneg.2 hX)]
      · have m : g ^ 2 + 4 * a * g + a ^ 2 - 3 ≤ (a + 31 / 50) ^ 2 + 4 * a * (a + 31 / 50) + a ^ 2 - 3 := by nlinarith [mul_le_mul_of_nonneg_left hg2 h2.le]
        have k := mul_le_mul hg2 m hX.le (by linarith)
        have : (a + 31 / 50) * ((a + 31 / 50) ^ 2 + 4 * a * (a + 31 / 50) + a ^ 2 - 3) ≤ a := by nlinarith [mul_pos h2 h2, mul_pos h2 (sub_pos.2 h3), mul_pos (mul_pos h2 h2) (sub_pos.2 h3)]
        linarith

/-! ## Before it -/

/-- Where the slope of `h2` is not above 0 and the hazard is small, `h2` is small. -/
lemma small_at {z : ℝ} (ha : hazN z ≤ 0.2955) (h : T z ≤ 0) : h2 z ≤ 3 / 10 := by
  have h2' := hazN_pos z
  have hg := g_pos z
  unfold T at h; unfold h2
  simp only at h
  generalize hazN z - z = g at *
  generalize hazN z = a at *
  -- a line between the two curves
  have line : g ≤ 1.7325 - 1.5355 * a := by
    by_contra hc
    push Not at hc
    set l := 1.7325 - 1.5355 * a with hl
    have l1 : 1 < l := by rw [hl]; norm_num at *; linarith
    have low : 0 < l * (l ^ 2 + 4 * a * l + a ^ 2 - 3) - a := by
      have u : 0 ≤ 0.2955 - a := by linarith
      have w := mul_nonneg (mul_nonneg h2'.le u) (show 0 ≤ 1.4 - a by norm_num at *; linarith)
      have w2 := mul_nonneg h2'.le u
      rw [hl]; norm_num at w w2 ⊢
      nlinarith
    have m : l ^ 2 + 4 * a * l + a ^ 2 - 3 ≤ g ^ 2 + 4 * a * g + a ^ 2 - 3 := by nlinarith [mul_le_mul_of_nonneg_left hc.le h2'.le]
    have p : 0 < l ^ 2 + 4 * a * l + a ^ 2 - 3 := by by_contra h; push Not at h; nlinarith
    have := mul_le_mul hc.le m p.le hg.le
    nlinarith
  have m : a * (g ^ 2 + a * g - 1) ≤ a * ((1.7325 - 1.5355 * a) ^ 2 + a * (1.7325 - 1.5355 * a) - 1) := by
    refine mul_le_mul_of_nonneg_left ?_ h2'.le
    nlinarith [mul_le_mul_of_nonneg_left line h2'.le]
  refine m.trans ?_
  have u : 0 ≤ 0.2955 - a := by linarith
  have w := mul_nonneg (mul_nonneg u u) (show 0 ≤ 3.7 - a by norm_num at *; linarith)
  have w2 := mul_nonneg h2'.le u
  have w3 := mul_nonneg u u
  norm_num at w w2 w3 u ⊢
  nlinarith

/-- **The bend of the hazard** is above 0 and never 3/10: what `one_peak.py` takes for the third derivative. -/
theorem hazard_bend_small (z : ℝ) : 0 < h2 z ∧ h2 z ≤ 3 / 10 := by
  refine ⟨hazN_bend z, ?_⟩
  have small : ∀ {x}, x ≤ -0.98 → hazN x ≤ 0.2955 := fun hx => (hazN_mono.monotone hx).trans haz_one
  have hT : Continuous T := continuous_iff_continuousAt.2 fun x => (hasDeriv_T x).continuousAt
  rcases le_or_gt z (-0.98) with hz | hz
  · rcases le_or_gt (T z) 0 with h | h
    · exact small_at (small hz) h
    · -- the first zero after `z`
      have ne : (Icc z (-0.98) ∩ T ⁻¹' Iic 0).Nonempty := ⟨-0.98, ⟨hz, le_rfl⟩, T_from le_rfl⟩
      have cl : IsCompact (Icc z (-0.98) ∩ T ⁻¹' Iic 0) := isCompact_Icc.inter_right (isClosed_Iic.preimage hT)
      obtain ⟨m, ⟨hm, h0⟩, hmin⟩ := cl.exists_isLeast ne
      have rise : MonotoneOn h2 (Icc z m) := monotoneOn_of_deriv_nonneg (convex_Icc z m) (fun x _ => (hasDeriv_h2 x).continuousAt.continuousWithinAt) (fun x _ => (hasDeriv_h2 x).differentiableAt.differentiableWithinAt) fun x hx => by
        rw [interior_Icc] at hx
        rw [(hasDeriv_h2 x).deriv]
        refine mul_nonneg (hazN_pos x).le ?_
        by_contra hc
        push Not at hc
        exact absurd (hmin ⟨⟨hx.1.le, hx.2.le.trans hm.2⟩, hc.le⟩) (not_le.2 hx.2)
      exact (rise ⟨le_rfl, hm.1⟩ ⟨hm.1, le_rfl⟩ hm.1).trans (small_at (small hm.2) h0)
  · have fall : AntitoneOn h2 (Ici (-0.98)) := antitoneOn_of_deriv_nonpos (convex_Ici _) (fun x _ => (hasDeriv_h2 x).continuousAt.continuousWithinAt) (fun x _ => (hasDeriv_h2 x).differentiableAt.differentiableWithinAt) fun x hx => by
      rw [(hasDeriv_h2 x).deriv]; rw [interior_Ici] at hx; exact mul_nonpos_of_nonneg_of_nonpos (hazN_pos x).le (T_from (le_of_lt hx))
    exact (fall (mem_Ici.2 le_rfl) (mem_Ici.2 hz.le) hz.le).trans (small_at (small le_rfl) (T_from le_rfl))

end Surpyval.TruncatedLateNormalBend

#print axioms Surpyval.TruncatedLateNormalBend.hazard_bend_small
