import SurpyvalProofs.NormalStretch

/-!
# The hazard of the normal law

`hazN z`, the density of the standard normal law at `z` over the chance to be above `z`. It is above `z` (`lt_hazN`), rises at a rate between 0 and
1 (`hazN_slope`), its log is concave (`log_hazN_tangent`), and it is strictly convex (`hazN_convex`, an inequality of M. R. Sampford, 1953), so it is above each of its
tangents (`hazN_tangent`). Far out it is `z + 1 / z`, but for terms in `1 / z ^ 3` (`hazN_far`).

It is what the LogNormal needs with late entry (`LateNormal.lean`).
-/

open Real Set Filter Topology

namespace Surpyval

/-- The area under the bell curve above `z`. -/
noncomputable def tailN (z : ℝ) : ℝ := allArea - area z

lemma tailN_pos (z : ℝ) : 0 < tailN z := sub_pos.mpr (area_lt_all z)

lemma hasDeriv_tailN (z : ℝ) : HasDerivAt tailN (-bell z) z := (hasDeriv_area z).const_sub _

lemma tailN_atTop : Tendsto tailN atTop (𝓝 0) := by
  have := area_atTop.const_sub allArea
  rwa [sub_self] at this

noncomputable def hazN (z : ℝ) : ℝ := bell z / tailN z

lemma hazN_pos (z : ℝ) : 0 < hazN z := div_pos (bell_pos z) (tailN_pos z)

lemma hasDeriv_hazN (z : ℝ) : HasDerivAt hazN (hazN z * (hazN z - z)) z := by
  have h := (hasDeriv_bell z).div (hasDeriv_tailN z) (tailN_pos z).ne'
  refine h.congr_deriv ?_
  have := (tailN_pos z).ne'
  unfold hazN; field_simp; ring

/-- A function that falls to 0 is above 0. -/
lemma pos_of_falls {F F' : ℝ → ℝ} {a : ℝ} (d : ∀ x, a < x → HasDerivAt F (F' x) x) (hF : ∀ x, a < x → F' x < 0)
    (h0 : Tendsto F atTop (𝓝 0)) : ∀ x, a < x → 0 < F x := by
  have anti : StrictAntiOn F (Ioi a) := by
    refine strictAntiOn_of_deriv_neg (convex_Ioi a) (fun x hx => (d x hx).continuousAt.continuousWithinAt) fun x hx => ?_
    rw [interior_Ioi] at hx
    rw [(d x hx).deriv]; exact hF x hx
  intro x hx
  have h1 : 0 ≤ F (x + 1) := le_of_tendsto h0 (by
    filter_upwards [eventually_ge_atTop (x + 1)] with y hy
    exact anti.antitoneOn (mem_Ioi.mpr (by linarith)) (mem_Ioi.mpr (by linarith)) hy)
  exact h1.trans_lt (anti (mem_Ioi.mpr hx) (mem_Ioi.mpr (by linarith)) (by linarith))

lemma bell_over {f : ℝ → ℝ} (hf : Tendsto f atTop (𝓝 0)) : Tendsto (fun z => bell z * f z) atTop (𝓝 0) := by
  simpa using (sq_bell _ sq_atTop).2.mul hf

lemma inv_far (n : ℕ) (hn : n ≠ 0) : Tendsto (fun z : ℝ => 1 / z ^ n) atTop (𝓝 0) :=
  (tendsto_const_nhds (x := (1:ℝ))).div_atTop (tendsto_pow_atTop hn)

lemma hasDeriv_invPow (n : ℕ) {z : ℝ} (hz : 0 < z) : HasDerivAt (fun z : ℝ => 1 / z ^ n) (-(n / z ^ (n + 1))) z := by
  have h := (hasDerivAt_const z (1:ℝ)).div (hasDerivAt_pow n z) (pow_pos hz n).ne'
  refine h.congr_deriv ?_
  rcases n with _ | n
  · simp
  · have := hz.ne'
    simp only [Nat.add_sub_cancel]
    field_simp
    ring

/-- The first terms of the area far out. -/
lemma tailN_far {z : ℝ} (hz : 0 < z) : bell z * (1 / z - 1 / z ^ 3) < tailN z ∧ tailN z < bell z * (1 / z) ∧
    tailN z < bell z * (1 / z - 1 / z ^ 3 + 3 / z ^ 5) := by
  have e1 : ∀ z : ℝ, 1 / z ^ 1 = 1 / z := fun z => by rw [pow_one]
  refine ⟨?_, ?_, ?_⟩
  · have := pos_of_falls (F := fun z => tailN z - bell z * (1 / z ^ 1 - 1 / z ^ 3)) (F' := fun z => -(3 * bell z / z ^ 4)) (a := 0) (fun x hx => by
        have h := (hasDeriv_tailN x).sub ((hasDeriv_bell x).mul ((hasDeriv_invPow 1 hx).sub (hasDeriv_invPow 3 hx)))
        refine h.congr_deriv ?_
        have := (show 0 < x from hx).ne'
        simp only [Pi.sub_apply]; push_cast; field_simp; ring)
      (fun x hx => by have := bell_pos x; have : 0 < x := hx; have : 0 < 3 * bell x / x ^ 4 := by positivity
                      linarith)
      (by
        have t := bell_over (f := fun z => 1 / z ^ 1 - 1 / z ^ 3) (by simpa only [sub_zero] using (inv_far 1 one_ne_zero).sub (inv_far 3 three_ne_zero))
        simpa only [sub_zero] using tailN_atTop.sub t) z hz
    rw [e1] at this; linarith
  · have := pos_of_falls (F := fun z => bell z * (1 / z ^ 1) - tailN z) (F' := fun z => -(bell z / z ^ 2)) (a := 0) (fun x hx => by
        have h := ((hasDeriv_bell x).mul (hasDeriv_invPow 1 hx)).sub (hasDeriv_tailN x)
        refine h.congr_deriv ?_
        have := (show 0 < x from hx).ne'
        push_cast; field_simp; ring)
      (fun x hx => by have := bell_pos x; have : 0 < x := hx; have : 0 < bell x / x ^ 2 := by positivity
                      linarith)
      (by simpa using (bell_over (inv_far 1 one_ne_zero)).sub tailN_atTop) z hz
    rw [e1] at this; linarith
  · have := pos_of_falls (F := fun z => bell z * (1 / z ^ 1 - 1 / z ^ 3 + 3 * (1 / z ^ 5)) - tailN z)
      (F' := fun z => -(15 * bell z / z ^ 6)) (a := 0) (fun x hx => by
        have h := ((hasDeriv_bell x).mul (((hasDeriv_invPow 1 hx).sub (hasDeriv_invPow 3 hx)).add ((hasDeriv_invPow 5 hx).const_mul 3))).sub
          (hasDeriv_tailN x)
        refine h.congr_deriv ?_
        have := (show 0 < x from hx).ne'
        simp only [Pi.sub_apply, Pi.add_apply]; push_cast; field_simp; ring)
      (fun x hx => by have := bell_pos x; have : 0 < x := hx; have : 0 < 15 * bell x / x ^ 6 := by positivity
                      linarith)
      (by
        have t := bell_over (f := fun z => 1 / z ^ 1 - 1 / z ^ 3 + 3 * (1 / z ^ 5)) (by
          simpa only [sub_zero, mul_zero, add_zero] using ((inv_far 1 one_ne_zero).sub (inv_far 3 three_ne_zero)).add ((inv_far 5 (by norm_num)).const_mul 3))
        simpa only [sub_zero] using t.sub tailN_atTop) z hz
    rw [e1, show 3 * (1 / z ^ 5) = 3 / z ^ 5 by ring] at this; linarith

lemma lt_hazN (z : ℝ) : z < hazN z := by
  rcases le_or_gt z 0 with hz | hz
  · exact hz.trans_lt (hazN_pos z)
  · have h := (tailN_far hz).2.1
    unfold hazN
    rw [lt_div_iff₀ (tailN_pos z)]
    calc z * tailN z < z * (bell z * (1 / z)) := mul_lt_mul_of_pos_left h hz
      _ = bell z := by field_simp

/-- **Far out** the hazard is `z + 1 / z`, but for terms in `1 / z ^ 3`. -/
lemma hazN_far {z : ℝ} (hz : 2 ≤ z) : z + 1 / z - 3 / z ^ 3 ≤ hazN z ∧ hazN z ≤ z + 1 / z + 2 / z ^ 3 := by
  have hz0 : 0 < z := by linarith
  obtain ⟨h1, -, h2⟩ := tailN_far hz0
  have hb := bell_pos z
  have ht := tailN_pos z
  have z2 : 4 ≤ z ^ 2 := by nlinarith
  constructor
  · unfold hazN
    rw [le_div_iff₀ ht]
    have p0 : 0 < z + 1 / z - 3 / z ^ 3 := by
      have : 3 / z ^ 3 ≤ z := by rw [div_le_iff₀ (by positivity)]; nlinarith [mul_pos hz0 hz0]
      have : 0 < 1 / z := by positivity
      linarith
    refine (mul_le_mul_of_nonneg_left h2.le p0.le).trans ?_
    have e : (z + 1 / z - 3 / z ^ 3) * (bell z * (1 / z - 1 / z ^ 3 + 3 / z ^ 5)) =
        bell z * (1 - (1 / z ^ 4 - 6 / z ^ 6 + 9 / z ^ 8)) := by field_simp; ring
    rw [e]
    have : 0 ≤ 1 / z ^ 4 - 6 / z ^ 6 + 9 / z ^ 8 := by
      have : 1 / z ^ 4 - 6 / z ^ 6 + 9 / z ^ 8 = (1 / z ^ 2 - 3 / z ^ 4) ^ 2 := by field_simp; ring
      rw [this]; positivity
    nlinarith
  · unfold hazN
    rw [div_le_iff₀ ht]
    have p0 : 0 < z + 1 / z + 2 / z ^ 3 := by positivity
    refine le_trans ?_ (mul_le_mul_of_nonneg_left h1.le p0.le)
    have e : (z + 1 / z + 2 / z ^ 3) * (bell z * (1 / z - 1 / z ^ 3)) = bell z * (1 + (1 / z ^ 4 - 2 / z ^ 6)) := by field_simp; ring
    rw [e]
    have : 0 ≤ 1 / z ^ 4 - 2 / z ^ 6 := by
      have : 1 / z ^ 4 - 2 / z ^ 6 = (z ^ 2 - 2) / z ^ 6 := by field_simp
      rw [this]; exact div_nonneg (by linarith) (by positivity)
    nlinarith

/-! ## Sampford's inequality -/

lemma hazN_gt (z : ℝ) (hz : -1 < z) : (3 * z + √(z ^ 2 + 8)) / 4 < hazN z := by
  -- `u` is `3 z + ρ`
  have rho : ∀ x : ℝ, 0 < √(x ^ 2 + 8) ∧ √(x ^ 2 + 8) ^ 2 = x ^ 2 + 8 := fun x =>
    ⟨sqrt_pos.mpr (by positivity), sq_sqrt (by positivity)⟩
  have upos : ∀ x : ℝ, -1 < x → 0 < 3 * x + √(x ^ 2 + 8) := by
    intro x hx
    obtain ⟨r1, r2⟩ := rho x
    rcases le_or_gt 0 x with h | h
    · linarith
    · nlinarith [mul_pos r1 (show 0 < -x by linarith)]
  have d : ∀ x : ℝ, -1 < x → HasDerivAt (fun x => bell x * (4 / (3 * x + √(x ^ 2 + 8))) - tailN x)
      (bell x * (1 - x * (4 / (3 * x + √(x ^ 2 + 8))) - 4 * (3 + x / √(x ^ 2 + 8)) / (3 * x + √(x ^ 2 + 8)) ^ 2)) x := by
    intro x hx
    obtain ⟨r1, r2⟩ := rho x
    have h1 : HasDerivAt (fun x : ℝ => √(x ^ 2 + 8)) (x / √(x ^ 2 + 8)) x := by
      have := ((hasDerivAt_pow 2 x).add_const 8).sqrt (by positivity)
      refine this.congr_deriv ?_
      field_simp; norm_num
    have h2 := ((hasDerivAt_id x).const_mul 3).add h1
    have h3 := (hasDerivAt_const x (4:ℝ)).div h2 (upos x hx).ne'
    have h4 := ((hasDeriv_bell x).mul h3).sub (hasDeriv_tailN x)
    refine h4.congr_deriv ?_
    have := (upos x hx).ne'
    simp only [id, Pi.add_apply, Pi.div_apply]
    ring
  have key := pos_of_falls (a := -1) d (fun x hx => by
    obtain ⟨r1, r2⟩ := rho x
    have hu := upos x hx
    set ρ := √(x ^ 2 + 8)
    refine mul_neg_of_pos_of_neg (bell_pos x) ?_
    have e : 1 - x * (4 / (3 * x + ρ)) - 4 * (3 + x / ρ) / (3 * x + ρ) ^ 2 =
        2 * (x ^ 3 + 6 * x - (x ^ 2 + 2) * ρ) / (ρ * (3 * x + ρ) ^ 2) := by
      have hr := r1.ne'
      have hu' := hu.ne'
      rw [eq_div_iff (by positivity)]
      have e1 : (1 - x * (4 / (3 * x + ρ)) - 4 * (3 + x / ρ) / (3 * x + ρ) ^ 2) * (ρ * (3 * x + ρ) ^ 2) =
          ρ * (3 * x + ρ) ^ 2 - 4 * x * ρ * (3 * x + ρ) - 4 * (3 * ρ + x) := by
        generalize 3 * x + ρ = u at *
        field_simp
      rw [e1]
      linear_combination (2 * x + ρ) * r2
    rw [e]
    refine div_neg_of_neg_of_pos ?_ (by positivity)
    -- `(x² + 8) (x² + 2)² - (x³ + 6 x)² = 32`
    have : x ^ 3 + 6 * x < (x ^ 2 + 2) * ρ := by
      refine lt_of_pow_lt_pow_left₀ 2 (by positivity) ?_
      rw [mul_pow, r2]; nlinarith
    linarith) (by
      have h1 : Tendsto (fun x : ℝ => 4 / (3 * x + √(x ^ 2 + 8))) atTop (𝓝 0) := by
        refine tendsto_const_nhds.div_atTop (tendsto_atTop_mono (fun x => ?_) (tendsto_id.const_mul_atTop (show (0:ℝ) < 3 by norm_num)))
        have := (rho x).1
        simp only [id]; linarith
      simpa using (bell_over h1).sub tailN_atTop) z hz
  have hu := upos z hz
  have ht := tailN_pos z
  unfold hazN
  rw [lt_div_iff₀ ht]
  have k : tailN z * (3 * z + √(z ^ 2 + 8)) < bell z * 4 := by
    have := mul_lt_mul_of_pos_right (show tailN z < bell z * (4 / (3 * z + √(z ^ 2 + 8))) by linarith) hu
    calc _ < _ := this
      _ = _ := by field_simp
  linarith

/-- The second derivative of the hazard is above 0. -/
lemma hazN_bend (z : ℝ) : 0 < hazN z * ((hazN z - z) ^ 2 + hazN z * (hazN z - z) - 1) := by
  refine mul_pos (hazN_pos z) ?_
  have hh := hazN_pos z
  rcases le_or_gt z (-1) with hz | hz
  · nlinarith [mul_pos hh (show 0 < -z by linarith)]
  · have h1 := hazN_gt z hz
    have h2 := lt_hazN z
    have r1 : 0 < √(z ^ 2 + 8) := sqrt_pos.mpr (by positivity)
    have r2 : √(z ^ 2 + 8) ^ 2 = z ^ 2 + 8 := sq_sqrt (by positivity)
    set ρ := √(z ^ 2 + 8)
    have e : (hazN z - z) ^ 2 + hazN z * (hazN z - z) - 1 = 2 * (hazN z - (3 * z + ρ) / 4) * (hazN z - (3 * z - ρ) / 4) := by
      linear_combination (1 / 8) * r2
    rw [e]
    have : 0 < hazN z - (3 * z - ρ) / 4 := by linarith
    have : 0 < hazN z - (3 * z + ρ) / 4 := by linarith
    positivity

lemma hasDeriv_hazN2 (z : ℝ) : HasDerivAt (fun z => hazN z * (hazN z - z))
    (hazN z * ((hazN z - z) ^ 2 + hazN z * (hazN z - z) - 1)) z :=
  ((hasDeriv_hazN z).mul ((hasDeriv_hazN z).sub (hasDerivAt_id z))).congr_deriv (by simp only [Pi.sub_apply, id]; ring)

lemma hazN_slope_mono : StrictMono fun z => hazN z * (hazN z - z) :=
  strictMono_of_deriv_pos fun z => by rw [(hasDeriv_hazN2 z).deriv]; exact hazN_bend z

/-- **The slope of the hazard** is between 0 and 1. -/
lemma hazN_slope (z : ℝ) : 0 < hazN z * (hazN z - z) ∧ hazN z * (hazN z - z) < 1 := by
  refine ⟨mul_pos (hazN_pos z) (sub_pos.mpr (lt_hazN z)), ?_⟩
  by_contra hcon
  have hcon := not_lt.mp hcon
  -- then `hazN y - y` rises from `z` on, and it goes to 0
  have mono : MonotoneOn (fun y => hazN y - y) (Ici z) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici z)
      (fun y _ => ((hasDeriv_hazN y).sub (hasDerivAt_id y)).continuousAt.continuousWithinAt)
      (fun y _ => ((hasDeriv_hazN y).sub (hasDerivAt_id y)).differentiableAt.differentiableWithinAt) fun y hy => ?_
    rw [interior_Ici] at hy
    have h1 := hazN_slope_mono (show z < y from hy)
    have h2 : deriv (fun y => hazN y - y) y = hazN y * (hazN y - y) - 1 := ((hasDeriv_hazN y).sub (hasDerivAt_id y)).deriv
    rw [h2]; simp only at h1; linarith
  have hg := sub_pos.mpr (lt_hazN z)
  set c := hazN z - z
  set y := max (max z 2) (4 / c) with hy
  have y1 : z ≤ y := (le_max_left _ _).trans (le_max_left _ _)
  have y2 : 2 ≤ y := (le_max_right _ _).trans (le_max_left _ _)
  have y3 : 4 / c ≤ y := le_max_right _ _
  have h1 : c ≤ hazN y - y := mono (mem_Ici.mpr le_rfl) (mem_Ici.mpr y1) y1
  have h2 := (hazN_far y2).2
  rw [div_le_iff₀ hg] at y3
  have y0 : 0 < y := by linarith
  have h3 : 2 / y ^ 3 ≤ 1 / y := by
    rw [div_le_div_iff₀ (by positivity) y0]; nlinarith [mul_pos y0 y0]
  have h4 : c ≤ 2 / y := by
    have : 2 / y = 1 / y + 1 / y := by ring
    linarith
  rw [le_div_iff₀ y0] at h4
  linarith

lemma hazN_mono : StrictMono hazN := strictMono_of_deriv_pos fun z => by rw [(hasDeriv_hazN z).deriv]; exact (hazN_slope z).1

/-- `hazN` is above its tangents. -/
lemma hazN_tangent (z z0 : ℝ) : hazN z0 + hazN z0 * (hazN z0 - z0) * (z - z0) ≤ hazN z ∧
    (z ≠ z0 → hazN z0 + hazN z0 * (hazN z0 - z0) * (z - z0) < hazN z) := by
  have hc : StrictConvexOn ℝ univ hazN := by
    refine StrictMonoOn.strictConvexOn_of_deriv convex_univ (fun x _ => (hasDeriv_hazN x).continuousAt.continuousWithinAt) ?_
    have : deriv hazN = fun z => hazN z * (hazN z - z) := funext fun z => (hasDeriv_hazN z).deriv
    rw [this]; exact hazN_slope_mono.strictMonoOn _
  have strict : z ≠ z0 → hazN z0 + hazN z0 * (hazN z0 - z0) * (z - z0) < hazN z := by
    intro hne
    rcases lt_or_gt_of_ne hne with h | h
    · have k := hc.slope_lt_of_hasDerivAt (mem_univ z) (mem_univ z0) h (hasDeriv_hazN z0)
      rw [slope_def_field, div_lt_iff₀ (sub_pos.mpr h)] at k; linarith
    · have k := hc.lt_slope_of_hasDerivAt (mem_univ z0) (mem_univ z) h (hasDeriv_hazN z0)
      rw [slope_def_field, lt_div_iff₀ (sub_pos.mpr h)] at k; linarith
  refine ⟨?_, strict⟩
  by_cases h : z = z0
  · rw [h]; simp
  · exact (strict h).le

/-- The log of `hazN` is below its tangents. -/
lemma log_hazN_tangent (z z0 : ℝ) : log (hazN z) ≤ log (hazN z0) + (hazN z0 - z0) * (z - z0) := by
  have d : ∀ z, HasDerivAt (fun z => log (hazN z)) (hazN z - z) z := fun z => by
    refine ((hasDeriv_hazN z).log (hazN_pos z).ne').congr_deriv ?_
    exact mul_div_cancel_left₀ _ (hazN_pos z).ne'
  have hc : ConcaveOn ℝ univ fun z => log (hazN z) := by
    refine AntitoneOn.concaveOn_of_deriv convex_univ (fun x _ => (d x).continuousAt.continuousWithinAt)
      (fun x _ => (d x).differentiableAt.differentiableWithinAt) ?_
    have e : deriv (fun z => log (hazN z)) = fun z => hazN z - z := funext fun z => (d z).deriv
    rw [e]
    refine Antitone.antitoneOn (antitone_of_deriv_nonpos (fun y => ((hasDeriv_hazN y).sub (hasDerivAt_id y)).differentiableAt) fun y => ?_) _
    have h2 : deriv (fun y => hazN y - y) y = hazN y * (hazN y - y) - 1 := ((hasDeriv_hazN y).sub (hasDerivAt_id y)).deriv
    have := (hazN_slope y).2
    show deriv (fun y => hazN y - y) y ≤ 0
    linarith [h2.le]
  rcases lt_trichotomy z z0 with h | rfl | h
  · have k := hc.le_slope_of_hasDerivAt (mem_univ z) (mem_univ z0) h (d z0)
    rw [slope_def_field, le_div_iff₀ (sub_pos.mpr h)] at k; linarith
  · simp
  · have k := hc.slope_le_of_hasDerivAt (mem_univ z0) (mem_univ z) h (d z0)
    rw [slope_def_field, div_le_iff₀ (sub_pos.mpr h)] at k; linarith

end Surpyval

#print axioms Surpyval.hazN_tangent
#print axioms Surpyval.log_hazN_tangent
#print axioms Surpyval.hazN_far
