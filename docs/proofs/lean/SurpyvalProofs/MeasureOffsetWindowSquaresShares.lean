import SurpyvalProofs.MeasureOffsetWindowSquaresCells

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: the share of a part of a stretch

Theorem 44, part 1, of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows").

* `dens v l s t` is `g(t) = (1 - s t)⁻¹ exp (-λ N(v, t))`, and `spread v l s u u'` is `J(u, u')`, its integral. `spread_is`: `λ J(u, u') = e(u) - e(u')`.
* `shareTo v l s u w u'` is the share `J(u, w) / J(u, u')` of the part from `u` to `w`. It is 1 for `w = u'`, and else 0 where `J(u, u')` is infinite.
* `share_by_slope`: of two laws the one with the higher slope of `log g`, `(s - λ) / (1 - s t)`, at each place has the smaller share of the lower part.
* `Cell.first` and `Cell.second` are the two laws of the page, by the three kinds of cells, and **Theorem 44, part 1**, `share_in_cell`: the share of a law of the cell lies between theirs. It says which
  is which: `Cell.steep` is the one of the two with the highest slope, the second one in a slow cell and the first one in the others, and `Cell.flat` the other one.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N N_rises N_same proper_inside)

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-- `g(t) = (1 - s t)⁻¹ exp (-λ N(v, t))`. -/
noncomputable def dens (v l s t : ℝ) : ℝ := (1 - s * t)⁻¹ * exp (-(l * N v t s))

/-- `J(u, u')`, the integral of `g` from `u` to `u'`. (An integral that is infinite is the number 0 in Lean; see `shareTo`.) -/
noncomputable def spread (v l s u u' : ℝ) : ℝ := ∫ t in u..u', dens v l s t

/-- The share `J(u, w) / J(u, u')` of the part from `u` to `w`: 1 for `w = u'`, and else 0 where `J(u, u')` is infinite. -/
noncomputable def shareTo (v l s u w u' : ℝ) : ℝ := if w = u' then 1 else spread v l s u w / spread v l s u u'

section One

variable {v u w u' x y l s l' s' : ℝ}

lemma way_slope (hv : s * v < 1) (hy : s * y < 1) : HasDerivAt (fun t => N v t s) (1 - s * y)⁻¹ y := by
  have o : {t : ℝ | s * t < 1} ∈ 𝓝 y := (isOpen_lt (by fun_prop) continuous_const).mem_nhds hy
  have n : 1 - s * y ≠ 0 := by linarith
  have c : ContinuousAt (fun t : ℝ => 1 / (1 - s * t)) y := by fun_prop (disch := exact n)
  have h := intervalIntegral.integral_hasDerivAt_right (f := fun t => 1 / (1 - s * t)) (a := v) (b := y)
    (ContinuousOn.div (by fun_prop) (by fun_prop) fun t ht => (proper_inside hv hy ht).ne').intervalIntegrable
    (ContinuousOn.stronglyMeasurableAtFilter (s := {t : ℝ | s * t < 1}) (isOpen_lt (by fun_prop) continuous_const)
      (ContinuousOn.div (by fun_prop) (by fun_prop) fun t (ht : s * t < 1) => (by linarith : (1 : ℝ) - s * t ≠ 0)) y hy) c
  rwa [one_div] at h

lemma dens_above (hy : s * y < 1) : 0 < dens v l s y := mul_pos (inv_pos.mpr (by linarith)) (exp_pos _)

lemma dens_continuous (hv : s * v < 1) (hy : s * y < 1) : ContinuousAt (dens v l s) y := by
  have n : 1 - s * y ≠ 0 := by linarith
  have c : ContinuousAt (fun t : ℝ => (1 - s * t)⁻¹) y := by fun_prop (disch := exact n)
  exact c.mul ((way_slope hv hy).continuousAt.const_mul l).neg.rexp

/-- The slope of `log (1 - s t)` by `N`: from `x` to `y` `1 - s t` falls by the factor `exp (-s N(x, y))`. -/
lemma before_by_way (hx : s * x < 1) (hy : s * y < 1) : (1 - s * y)⁻¹ = (1 - s * x)⁻¹ * exp (s * N x y s) := by
  -- `(1 - s t) exp (s N(x, t))` has the slope 0
  have d : ∀ t, s * t < 1 → HasDerivAt (fun t => (1 - s * t) * exp (s * N x t s)) 0 t := fun t ht => by
    have h1 : HasDerivAt (fun t => 1 - s * t) (-s) t := by simpa using ((hasDerivAt_id t).const_mul s).const_sub 1
    refine (h1.mul ((way_slope hx ht).const_mul s).exp).congr_deriv ?_
    have : 1 - s * t ≠ 0 := by linarith
    field_simp; ring
  have conv : Convex ℝ {t : ℝ | s * t < 1} := convex_halfSpace_lt (IsLinearMap.isLinearMap_smul s) 1
  have e := conv.is_const_of_fderivWithin_eq_zero (𝕜 := ℝ) (f := fun t => (1 - s * t) * exp (s * N x t s)) (fun t ht => (d t ht).differentiableAt.differentiableWithinAt)
    (fun t ht => by
      have h := (d t ht).hasFDerivAt.hasFDerivWithinAt (s := {t : ℝ | s * t < 1})
      rw [h.fderivWithin ((isOpen_lt (by fun_prop) continuous_const : IsOpen {t : ℝ | s * t < 1}).uniqueDiffWithinAt ht)]; ext; simp) hx hy
  simp only [N_same, mul_zero, exp_zero, mul_one] at e
  have h1 : 1 - s * x ≠ 0 := by linarith
  have h2 : 1 - s * y ≠ 0 := by linarith
  rw [e, mul_inv, mul_assoc, inv_mul_cancel₀ (exp_pos _).ne', mul_one]

/-- From `x` to `y` `g` grows by the factor `exp ((s - λ) N(x, y))`. -/
lemma dens_ratio (hv : s * v < 1) (hx : s * x < 1) (hy : s * y < 1) : dens v l s y = dens v l s x * exp ((s - l) * N x y s) := by
  rw [dens, dens, before_by_way hx hy, ← N_add hv hx hy, mul_assoc, mul_assoc, ← exp_add, ← exp_add]; congr 2; ring

lemma hazard_slope (hv : s * v < 1) (hy : s * y < 1) : HasDerivAt (fun t => hazardAt v t l s) (-(l * dens v l s y)) y := by
  have o : ∀ᶠ t in 𝓝 y, hazardAt v t l s = exp (-(l * N v t s)) := by
    filter_upwards [(isOpen_lt (by fun_prop) continuous_const : IsOpen {t : ℝ | s * t < 1}).mem_nhds hy] with t ht using hazardAt_in ht
  refine (((way_slope hv hy).const_mul l).neg.exp.congr_deriv ?_).congr_of_eventuallyEq o
  simp only [dens, Pi.neg_apply]; ring

lemma dens_measurable (hv : s * v < 1) (s0 : 0 ≤ s) (hu' : s * u' ≤ 1) : AEStronglyMeasurable (dens v l s) (volume.restrict (Ioo u u')) := by
  refine ContinuousOn.aestronglyMeasurable (fun t ht => (dens_continuous hv ?_).continuousWithinAt) measurableSet_Ioo
  rcases s0.eq_or_lt with rfl | s0
  · simp
  · exact (mul_lt_mul_of_pos_left ht.2 s0).trans_le hu'

lemma inner (s0 : 0 ≤ s) (hu' : s * u' ≤ 1) (h : y < u') : s * y < 1 := by
  rcases s0.eq_or_lt with rfl | s0
  · simp
  · exact (mul_lt_mul_of_pos_left h s0).trans_le hu'

lemma dens_has_integral (hv : s * v < 1) (s0 : 0 ≤ s) (h : u ≤ w) (hw : s * w < 1) : IntervalIntegrable (dens v l s) volume u w :=
  ContinuousOn.intervalIntegrable fun t ht => (dens_continuous hv (proper_before s0 (by rw [uIcc_of_le h] at ht; exact ht.2) hw)).continuousWithinAt

/-- **Theorem 44, part 1, its first sentence.** `λ J(u, u') = e(u) - e(u')`, also where the offset just comes to `u'`, if `λ > 0`. -/
theorem spread_is (hv0 : 0 ≤ v) (hv1 : v < 1) (s0 : 0 ≤ s) (s1 : s ≤ 1) (l0 : 0 ≤ l) (h : u ≤ u') (hu' : s * u' ≤ 1) (z : l = 0 → s * u' < 1) :
    l * spread v l s u u' = hazardAt v u l s - hazardAt v u' l s := by
  have hv : s * v < 1 := (mul_le_of_le_one_left hv0 s1).trans_lt hv1
  rcases lt_or_ge (s * u') 1 with q | q
  · have e := intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => hazardAt v t l s) (f' := fun t => -(l * dens v l s t)) (a := u) (b := u')
      (fun t ht => hazard_slope hv (proper_before s0 (by rw [uIcc_of_le h] at ht; exact ht.2) q)) ((dens_has_integral hv s0 h q).const_mul l).neg
    rw [intervalIntegral.integral_neg, intervalIntegral.integral_const_mul] at e
    rw [spread]; linarith
  · have l0 : 0 < l := lt_of_le_of_ne l0 fun e => absurd (z e.symm) (not_lt.mpr q)
    have q : s * u' = 1 := le_antisymm hu' q
    have sp : 0 < s := lt_of_le_of_ne s0 fun e => by rw [← e, zero_mul] at q; exact zero_ne_one q
    have d : ∀ t ∈ Ioo u u', HasDerivAt (fun t => -hazardAt v t l s) (l * dens v l s t) t := fun t ht => by
      exact ((hazard_slope (l := l) hv (inner s0 hu' ht.2)).neg).congr_deriv (neg_neg _)
    have c : ContinuousOn (fun t => -hazardAt v t l s) (Icc u u') := by
      refine ContinuousOn.neg fun t ht => ?_
      rcases lt_or_eq_of_le ht.2 with r | r
      · exact (hazard_slope hv (inner s0 hu' r)).continuousAt.continuousWithinAt
      · -- at the place that is just reached
        rw [r]
        have val : hazardAt v u' l s = 0 := hazardAt_out q.ge
        have pw : ∀ t ≤ u', hazardAt v t l s = ((1 - s * t) / (1 - s * v)) ^ (l / s) := fun t ht => by
          rcases ht.eq_or_lt with rfl | ht
          · rw [val, q, sub_self, zero_div, zero_rpow (div_pos l0 sp).ne']
          · have ht := inner s0 hu' ht
            have e := before_by_way hv ht
            have h1 : 0 < 1 - s * v := by linarith
            have h2 : 0 < 1 - s * t := by linarith
            have e : (1 - s * t) / (1 - s * v) = exp (-(s * N v t s)) := by
              rw [exp_neg, ← inv_inv (1 - s * t), e, mul_inv, inv_inv]; field_simp
            rw [e, ← exp_mul, hazardAt_in ht]; congr 1; field_simp
        have g : ContinuousWithinAt (fun t => ((1 - s * t) / (1 - s * v)) ^ (l / s)) (Icc u u') u' :=
          (ContinuousAt.rpow_const (by fun_prop) (Or.inr (div_pos l0 sp).le)).continuousWithinAt
        exact g.congr (fun t ht => pw t ht.2) (pw u' le_rfl)
    have i : IntervalIntegrable (fun t => l * dens v l s t) volume u u' := by
      refine intervalIntegral.intervalIntegrable_deriv_of_nonneg (g := fun t => -hazardAt v t l s) (by rwa [uIcc_of_le h]) (by rwa [min_eq_left h, max_eq_right h]) ?_
      rw [min_eq_left h, max_eq_right h]
      exact fun t ht => (mul_pos l0 (dens_above (inner s0 hu' ht.2))).le
    have e := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le h c d i
    rw [intervalIntegral.integral_const_mul] at e
    rw [spread, e]; ring

lemma spread_nonneg (s0 : 0 ≤ s) (h : u ≤ u') (hu' : s * u' ≤ 1) : 0 ≤ spread v l s u u' := by
  rw [spread, intervalIntegral.integral_of_le h, integral_Ioc_eq_integral_Ioo]
  exact setIntegral_nonneg measurableSet_Ioo fun t ht => (dens_above (inner s0 hu' ht.2)).le

lemma spread_above (hv : s * v < 1) (s0 : 0 ≤ s) (h : u < w) (hw : s * w < 1) : 0 < spread v l s u w :=
  intervalIntegral.intervalIntegral_pos_of_pos_on (dens_has_integral hv s0 h.le hw) (fun _ ht => dens_above (proper_before s0 ht.2.le hw)) h

lemma shareTo_mem (hv : s * v < 1) (s0 : 0 ≤ s) (h1 : u ≤ w) (h2 : w ≤ u') (hu' : s * u' ≤ 1) : shareTo v l s u w u' ∈ Icc (0 : ℝ) 1 := by
  rw [shareTo]
  split_ifs with e
  · exact ⟨zero_le_one, le_rfl⟩
  have lt := lt_of_le_of_ne h2 e
  refine ⟨div_nonneg (spread_nonneg s0 h1 (inner s0 hu' lt).le) (spread_nonneg s0 (h1.trans h2) hu'), ?_⟩
  by_cases i : IntervalIntegrable (dens v l s) volume u u'
  · refine div_le_one_of_le₀ ?_ (spread_nonneg s0 (h1.trans h2) hu')
    have a := intervalIntegral.integral_add_adjacent_intervals (dens_has_integral (l := l) hv s0 h1 (inner s0 hu' lt))
      (i.mono_set (by rw [uIcc_of_le h2, uIcc_of_le (h1.trans h2)]; exact Icc_subset_Icc h1 le_rfl))
    have := spread_nonneg (v := v) (l := l) s0 h2 hu'
    simp only [spread] at this ⊢; linarith
  · rw [spread, spread, intervalIntegral.integral_undef i, div_zero]; exact zero_le_one

/-- **Of two laws the one with the higher slope of `log g` at each place has the smaller share of the lower part**, also where an integral is infinite. -/
theorem share_by_slope (hv : s * v < 1) (hv' : s' * v < 1) (s0 : 0 ≤ s) (s0' : 0 ≤ s') (h1 : u ≤ w) (h2 : w ≤ u') (hu : s * u' ≤ 1) (hu' : s' * u' ≤ 1)
    (slope : ∀ x y, u ≤ x → x ≤ y → y < u' → (s - l) * N x y s ≤ (s' - l') * N x y s') : shareTo v l' s' u w u' ≤ shareTo v l s u w u' := by
  rcases h2.eq_or_lt with rfl | lt
  · simp [shareTo]
  rw [shareTo, shareTo, ite_eq_right lt.ne, ite_eq_right lt.ne]
  have pos := fun {l s w} (s0 : 0 ≤ s) (h : u ≤ w) (hw : s * w ≤ 1) => spread_nonneg (v := v) (l := l) s0 h hw
  have p1 := pos (l := l) s0 h1 (inner s0 hu lt).le
  have p2 := pos (l := l) s0 (h1.trans h2) hu
  by_cases i' : IntervalIntegrable (dens v l' s') volume u u'
  swap
  · rw [spread, spread, intervalIntegral.integral_undef i', div_zero]; exact div_nonneg p1 p2
  rcases h1.eq_or_lt with rfl | lt1
  · simp [spread]
  have gw := dens_above (v := v) (l := l) (inner s0 hu lt)
  have fw := dens_above (v := v) (l := l') (inner s0' hu' lt)
  set R := dens v l' s' w / dens v l s w with hR
  have R0 : 0 < R := div_pos fw gw
  have i1 := dens_has_integral (l := l) hv s0 h1 (inner s0 hu lt)
  have i1' := dens_has_integral (l := l') hv' s0' h1 (inner s0' hu' lt)
  have i2' : IntervalIntegrable (dens v l' s') volume w u' := i'.mono_set (by rw [uIcc_of_le h2, uIcc_of_le (h1.trans h2)]; exact Icc_subset_Icc h1 le_rfl)
  -- below `w` the one is no more than `R` times the other, and above `w` no less
  have below : ∀ x ∈ Icc u w, dens v l' s' x ≤ R * dens v l s x := fun x hx => by
    have hs := inner s0 hu (hx.2.trans_lt lt)
    have hs' := inner s0' hu' (hx.2.trans_lt lt)
    have gx := dens_above (v := v) (l := l) hs
    have fx := dens_above (v := v) (l := l') hs'
    rw [hR, div_mul_eq_mul_div, le_div_iff₀ gw, dens_ratio (l := l) hv hs (inner s0 hu lt), dens_ratio (l := l') hv' hs' (inner s0' hu' lt), mul_right_comm, mul_assoc]
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (exp_le_exp.mpr (slope x w hx.1 hx.2 lt)) gx.le) fx.le
  have above : ∀ x ∈ Ioo w u', R * dens v l s x ≤ dens v l' s' x := fun x hx => by
    have hs := inner s0 hu hx.2
    have hs' := inner s0' hu' hx.2
    rw [hR, dens_ratio (l := l) hv (inner s0 hu lt) hs, dens_ratio (l := l') hv' (inner s0' hu' lt) hs', ← mul_assoc, div_mul_cancel₀ _ gw.ne']
    exact mul_le_mul_of_nonneg_left (exp_le_exp.mpr (slope w x h1 hx.1.le hx.2)) fw.le
  have i2 : IntervalIntegrable (dens v l s) volume w u' := by
    rw [intervalIntegrable_iff_integrableOn_Ioo_of_le h2] at i2' ⊢
    refine (i2'.const_mul R⁻¹).mono' (dens_measurable hv s0 hu) ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioo] with x hx
    rw [Real.norm_eq_abs, abs_of_pos (dens_above (inner s0 hu hx.2)), ← div_eq_inv_mul, le_div_iff₀' R0]
    exact above x hx
  have A : spread v l' s' u w ≤ R * spread v l s u w := by
    rw [spread, spread, ← intervalIntegral.integral_const_mul]
    exact intervalIntegral.integral_mono_on h1 i1' (i1.const_mul R) below
  have B : R * spread v l s w u' ≤ spread v l' s' w u' := by
    rw [spread, spread, ← intervalIntegral.integral_const_mul]
    exact intervalIntegral.integral_mono_on_of_le_Ioo h2 (i2.const_mul R) i2' above
  have e : spread v l s u w + spread v l s w u' = spread v l s u u' := intervalIntegral.integral_add_adjacent_intervals i1 i2
  have e' : spread v l' s' u w + spread v l' s' w u' = spread v l' s' u u' := intervalIntegral.integral_add_adjacent_intervals i1' i2'
  have q1 := spread_above (l := l) hv s0 lt1 (inner s0 hu lt)
  have q1' := spread_above (l := l') hv' s0' lt1 (inner s0' hu' lt)
  have q2 := spread_nonneg (v := v) (l := l) s0 h2 hu
  have q2' := spread_nonneg (v := v) (l := l') s0' h2 hu'
  rw [← e, ← e', div_le_div_iff₀ (by linarith) (by linarith)]
  have := mul_le_mul A B (mul_nonneg R0.le q2) (mul_nonneg R0.le q1.le)
  have : spread v l' s' u w * spread v l s w u' ≤ spread v l s u w * spread v l' s' w u' := by
    refine le_of_mul_le_mul_left ?_ R0
    calc R * (spread v l' s' u w * spread v l s w u') = spread v l' s' u w * (R * spread v l s w u') := by ring
      _ ≤ R * spread v l s u w * spread v l' s' w u' := this
      _ = R * (spread v l s u w * spread v l' s' w u') := by ring
  nlinarith

end One

/-! ## The two laws of a cell -/

/-- The ends of the sides as numbers: `c₁`, `s₁`, and `h₁` stays as it is. -/
noncomputable def Cell.c1 (K : Cell) : ℝ := (K.hi 1).untopD 0
noncomputable def Cell.s1 (K : Cell) : ℝ := (K.hi 2).untopD 0

/-- The first law `(λ, s)` of Theorem 44, part 1. -/
noncomputable def Cell.first (K : Cell) : ℝ × ℝ :=
  match K.piece.kind with
  | .fast => (K.lo 1 + K.lo 2, K.lo 2)
  | .slow => ((1 - K.lo 1) * K.lo 2, K.lo 2)
  | .passed => if K.s1 ≤ K.lo 1 then (K.lo 1 - K.s1 + K.lo 2, K.lo 2) else (K.lo 1, K.s1)

/-- The second law. -/
noncomputable def Cell.second (K : Cell) : ℝ × ℝ :=
  match K.piece.kind with
  | .fast => (K.c1 + K.s1, K.s1)
  | .slow => ((1 - K.c1) * K.s1, K.s1)
  | .passed => if K.lo 2 ≤ K.c1 then (K.c1 - K.lo 2 + K.s1, K.s1) else (K.c1, K.lo 2)

/-- The one of the two with the highest slope of `log g`, and the other one. -/
noncomputable def Cell.steep (K : Cell) : ℝ × ℝ := if K.piece.kind = .slow then K.second else K.first
noncomputable def Cell.flat (K : Cell) : ℝ × ℝ := if K.piece.kind = .slow then K.first else K.second

section Cells

variable {ι : Type*} [Fintype ι] {u : ι → ℝ} {a : ι → WithTop ℝ} {k : ι} {K : Cell} {y : Fin 3 → ℝ}

lemma Cell.Valid.c1_is (V : K.Valid u a k) : K.hi 1 = K.c1 := by
  obtain ⟨t, h⟩ := WithTop.ne_top_iff_exists.mp V.rate_end; rw [Cell.c1, ← h]; rfl

lemma Cell.Valid.s1_is (V : K.Valid u a k) : K.hi 2 = K.s1 := by
  obtain ⟨t, h⟩ := WithTop.ne_top_iff_exists.mp (ne_top_of_le_ne_top WithTop.coe_ne_top V.high); rw [Cell.s1, ← h]; rfl

/-- What is known of the numbers of a cell that has a point. -/
lemma Cell.Valid.sides (V : K.Valid u a k) (hy : K.Has y) : (0 ≤ K.lo 1 ∧ K.lo 1 ≤ y 1 ∧ y 1 ≤ K.c1) ∧ (0 ≤ K.lo 2 ∧ K.lo 2 ≤ y 2 ∧ y 2 ≤ K.s1 ∧ K.s1 ≤ K.piece.high ∧ K.s1 ≤ 1) ∧
    (K.piece.kind = .slow → K.c1 ≤ 1) := by
  have h1 := (hy 1).2; rw [V.c1_is] at h1
  have h2 := (hy 2).2; rw [V.s1_is] at h2
  have h3 := V.high; rw [V.s1_is] at h3
  have h3 := WithTop.coe_le_coe.mp h3
  refine ⟨⟨V.rate, (hy 1).1, WithTop.coe_le_coe.mp h1⟩, ⟨V.fits.low.trans V.low, (hy 2).1, WithTop.coe_le_coe.mp h2, h3, h3.trans V.fits.high⟩, fun e => ?_⟩
  have := V.slow e; rw [V.c1_is] at this; exact WithTop.coe_le_coe.mp this

/-- The two laws have a `λ` of 0 or more and an `s` of the cell. -/
lemma Cell.Valid.laws_in (V : K.Valid u a k) (hy : K.Has y) : (0 ≤ K.steep.1 ∧ K.lo 2 ≤ K.steep.2 ∧ K.steep.2 ≤ K.s1) ∧ 0 ≤ K.flat.1 ∧ K.lo 2 ≤ K.flat.2 ∧ K.flat.2 ≤ K.s1 := by
  obtain ⟨⟨c0, c1, c2⟩, ⟨s0, s1, s2, -, -⟩, c3⟩ := V.sides hy
  have cc := c1.trans c2
  have ss := s1.trans s2
  unfold Cell.steep Cell.flat Cell.first Cell.second
  cases e : K.piece.kind with
  | fast => simp only [reduceCtorEq, ite_false]; exact ⟨⟨by linarith, le_rfl, ss⟩, by linarith, ss, le_rfl⟩
  | slow =>
    have := c3 e
    simp only [ite_true]
    exact ⟨⟨mul_nonneg (by linarith) (by linarith), ss, le_rfl⟩, mul_nonneg (by linarith) s0, le_rfl, ss⟩
  | passed =>
    simp only [reduceCtorEq, ite_false]
    constructor
    · split_ifs with h
      · exact ⟨by simp only; linarith, le_rfl, ss⟩
      · exact ⟨c0, ss, le_rfl⟩
    · split_ifs with h
      · exact ⟨by simp only; linarith, ss, le_rfl⟩
      · exact ⟨by simp only; linarith, le_rfl, ss⟩

/-- Over the cell the slope of `log g`, all the way from `x` to `z`, lies between those of the two laws. -/
lemma Cell.Valid.slopes (V : K.Valid u a k) (hy : K.Has y) {x z : ℝ} (x0 : 0 ≤ x) (hxz : x ≤ z) (hz : K.s1 * z < 1) :
    (K.flat.2 - K.flat.1) * N x z K.flat.2 ≤ ((K.point y).2.2 - (K.point y).2.1) * N x z (K.point y).2.2 ∧
      ((K.point y).2.2 - (K.point y).2.1) * N x z (K.point y).2.2 ≤ (K.steep.2 - K.steep.1) * N x z K.steep.2 := by
  rcases hxz.eq_or_lt with rfl | lt
  · simp [N_same]
  obtain ⟨⟨c0, c1, c2⟩, ⟨s0, s1, s2, -, -⟩, c3⟩ := V.sides hy
  -- `N` rises with `s`, and is above 0
  have mono : ∀ {s r : ℝ}, s ≤ r → r ≤ K.s1 → N x z s ≤ N x z r ∧ 0 ≤ N x z s := fun {s r} h h' => by
    have hr : r * z < 1 := (mul_le_mul_of_nonneg_right h' (x0.trans hxz)).trans_lt hz
    have hs : s * z < 1 := (mul_le_mul_of_nonneg_right h (x0.trans hxz)).trans_lt hr
    rcases h.eq_or_lt with rfl | h
    · refine ⟨le_rfl, ?_⟩
      have := (N_rises x0 lt (sub_one_lt s) hs).1; exact (this.1.trans this.2).le
    · have := (N_rises x0 lt h hr).1; exact ⟨this.2.le, this.1.le⟩
  obtain ⟨m0, n0⟩ := mono s1 s2
  obtain ⟨m1, n1⟩ := mono s2 le_rfl
  have n2 := n1.trans m1
  unfold Cell.steep Cell.flat Cell.first Cell.second
  simp only [Cell.point]
  cases e : K.piece.kind with
  | fast =>
    simp only [reduceCtorEq, ite_false, Kind.rate, sub_add_cancel_right]
    constructor <;> nlinarith
  | slow =>
    have := c3 e
    have e1 : ∀ c s : ℝ, s - (1 - c) * s = c * s := fun c s => by ring
    simp only [ite_true, Kind.rate, e1]
    exact ⟨mul_le_mul (mul_le_mul c1 s1 s0 (c0.trans c1)) m0 n0 (mul_nonneg (c0.trans c1) (s0.trans s1)),
      mul_le_mul (mul_le_mul c2 s2 (s0.trans s1) (c0.trans (c1.trans c2))) m1 n1 (mul_nonneg (c0.trans (c1.trans c2)) (s0.trans (s1.trans s2)))⟩
  | passed =>
    simp only [reduceCtorEq, ite_false, Kind.rate]
    constructor
    · split_ifs with h
      · have e1 : K.s1 - (K.c1 - K.lo 2 + K.s1) = -(K.c1 - K.lo 2) := by ring
        simp only [e1]
        have := mul_le_mul_of_nonneg_left m1 (sub_nonneg.mpr h)
        nlinarith
      · simp only
        exact mul_le_mul (by linarith) m0 n0 (by linarith)
    · split_ifs with h
      · have e1 : K.lo 2 - (K.lo 1 - K.s1 + K.lo 2) = -(K.lo 1 - K.s1) := by ring
        simp only [e1]
        have := mul_le_mul_of_nonneg_left m0 (sub_nonneg.mpr h)
        nlinarith
      · simp only
        have : 0 ≤ K.s1 - K.lo 1 := by linarith
        have := mul_le_mul_of_nonneg_left m1 this
        nlinarith

/-- **Theorem 44, part 1.** For a law of the cell the share of the part from `p` to `r` of the stretch from `p` to `q` lies between its values at the two laws: it is no less than at the one
with the highest slope and no more than at the other. -/
theorem share_in_cell {v p r q : ℝ} (V : K.Valid u a k) (hy : K.Has y) (hv : K.s1 * v < 1) (v0 : 0 ≤ v) (p0 : 0 ≤ p) (h1 : p ≤ r) (h2 : r ≤ q) (hq : K.s1 * q ≤ 1) :
    shareTo v K.steep.1 K.steep.2 p r q ≤ shareTo v (K.point y).2.1 (K.point y).2.2 p r q ∧
      shareTo v (K.point y).2.1 (K.point y).2.2 p r q ≤ shareTo v K.flat.1 K.flat.2 p r q := by
  obtain ⟨⟨-, a1, a2⟩, -, b1, b2⟩ := V.laws_in hy
  obtain ⟨-, ⟨s0, s1, s2, -, -⟩, -⟩ := V.sides hy
  have at_v : ∀ {s : ℝ}, s ≤ K.s1 → s * v < 1 := fun h => (mul_le_mul_of_nonneg_right h v0).trans_lt hv
  have at_q : ∀ {s : ℝ}, s ≤ K.s1 → s * q ≤ 1 := fun h => (mul_le_mul_of_nonneg_right h (p0.trans (h1.trans h2))).trans hq
  have S := fun x z (hx : p ≤ x) (hxz : x ≤ z) (hz : z < q) => V.slopes hy (p0.trans hx) hxz (inner (s0.trans (s1.trans s2)) hq hz)
  exact ⟨share_by_slope (at_v s2) (at_v a2) (s0.trans s1) (s0.trans a1) h1 h2 (at_q s2) (at_q a2) fun x z h1 h2 h3 => (S x z h1 h2 h3).2,
    share_by_slope (at_v b2) (at_v s2) (s0.trans b1) (s0.trans s1) h1 h2 (at_q b2) (at_q s2) fun x z h1 h2 h3 => (S x z h1 h2 h3).1⟩

/-- The two are the first and the second law of the page. -/
theorem two_laws (K : Cell) : (K.steep = K.first ∧ K.flat = K.second) ∨ (K.steep = K.second ∧ K.flat = K.first) := by
  unfold Cell.steep Cell.flat; split_ifs <;> simp

end Cells

end Surpyval.MeasureOffsetWindowSquares
