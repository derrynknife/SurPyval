import SurpyvalProofs.OffsetPassing
import SurpyvalProofs.OffsetChartRows
import SurpyvalProofs.OffsetCellBound

/-!
# A peak of the profile at an age that the offset passes, or just before one

**Theorem 9b**, the bounds for it, and the heights of its peaks, of `docs/proofs/offsets_mixtures.rst`, for a Weibull with an offset, in both charts. The profile `offsetProfile`
is the highest log-likelihood at each offset. The data are of all four kinds, and *each unit was watched from the start* (`row.l = ⊥`). At an age `p`, before the first age `x1`
at which a unit is known to have failed, units were last seen running, or intervals start, or both. On a cell from `s0` to `v` the offset passes `p`, at `m`, and no other such
age (`PassChart.Alone`). `m` is `1 / (x1 - p)` in the far chart, and `-log (x1 - p)` in the near one.

The likelihood is split in two (`logLik_split`): that of the rows as they are beyond the age (`rowsBeyond`, `L_0` of the page: a running unit is gone, and an interval is a unit
found failed by its later age), and what the units at the age add, which is 0 from the passing on (`profile_beyond`).

* **(a) For shapes below 1** (`far_peak_at_age`, `near_peak_at_age`): before the age the profile rises, or falls and then rises; beyond it it falls. So it has exactly one peak
  inside the cell, which is at the age itself, whatever the profile does at the start.
* **(b) For shapes above 1, up to 2** (`far_peak_before_age`, `near_peak_before_age`): on the whole cell the profile falls, or rises and then falls. So it has one peak where its slope
  is above 0 at the start, before the age or at it, and else none. Where `L_0` falls with the offset at the passing, the peak is before the age.

All is said with `Run.Holds` of `OffsetCells.lean` on the stretches from `s0` to the passing and from there to `v`, or on the whole cell: so that the count of the peaks takes
these cells as it takes the others. The coordinate is that of the profile, `s`, in the near chart too, where it is `e^q`.

**What is asked** is what is worked out for a cell. `PassNumbers` holds the numbers for the units at the age, `PassNumbers.FarCell` and `PassNumbers.NearCell` say what these have
to be, and `PassNumbers.At` that `(a, b)` is in their ranges. The rest is asked as it is: that at each offset the best `(a, b)` is in the ranges, bounds of the second derivatives
of `L_0`, and that the profile of `L_0` falls beyond the passing. The first follows from the numbers of a cell by `far_best_on_cell` and `near_best_on_cell`, the second
derivatives are the formulas of `OffsetRowBounds.lean` by `far_second_on_cell` and `near_second_on_cell`, and the last is `cell_falls` of `OffsetCellBound.lean`, for the rows
beyond the age.

**The bounds for it** (`far_running_bend`, `near_running_bend`, `interval_bends`): minus the second derivative of `u` in the chart's coordinate is `u β (w'² / w²) (1 - β - ρ)`
with `|ρ| ≤ ρ_1 + β ρ_2`, and that of an interval's part is that of a running unit but for a share that is small with `u`.

**The heights** (`far_height_at_age`, `near_height_at_age`; the last part of `far_peak_before_age` and `near_peak_before_age`): a peak at the age has the height of the profile of
`L_0` there; and one before it is no higher than the profile at a point `s'` before it and the slope there times the way from `s'` to the passing.

That given data have cells with such numbers is a computation, and not shown here; nor is anything of the rounding in it.
-/

open Real Set Filter Topology

namespace Surpyval.Passing

/-! ## A function that curves one way, and then falls -/

/-- Where the second derivative is above 0 there is no local maximum. -/
lemma Twice.no_max {f f1 : ℝ → ℝ} {c x : ℝ} (h : Twice f f1 c x) (hc : 0 < c) : ¬IsLocalMax f x := fun hm => by
  have h0 : f1 x = 0 := hm.hasDerivAt_eq_zero h.at_
  have up : ∀ᶠ y in 𝓝[>] x, 0 < f1 y := by
    have t := (hasDerivAt_iff_tendsto_slope.mp h.2).mono_left (nhdsWithin_mono x (fun y (hy : x < y) => ne_of_gt hy) : 𝓝[>] x ≤ 𝓝[≠] x)
    filter_upwards [t.eventually (lt_mem_nhds hc), self_mem_nhdsWithin] with y hy hxy
    rw [slope_def_field, h0, sub_zero] at hy
    exact (div_pos_iff_of_pos_right (sub_pos.mpr hxy)).mp hy
  have all := up.and ((h.1.and hm).filter_mono nhdsWithin_le_nhds)
  obtain ⟨y, hy, hall⟩ := (mem_nhdsGT_iff_exists_Ioo_subset).mp all
  have hy : x < y := hy
  set z := (x + y) / 2 with hz
  have hxz : x < z := by rw [hz]; linarith
  have hzy : z < y := by rw [hz]; linarith
  have m : StrictMonoOn f (Icc x z) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc x z) (fun r hr => ?_) fun r hr => ?_
    · rcases hr.1.eq_or_lt with e | e
      · rw [← e]; exact h.at_.continuousAt.continuousWithinAt
      · exact (hall ⟨e, hr.2.trans_lt hzy⟩).2.1.continuousAt.continuousWithinAt
    · rw [interior_Icc] at hr
      have := hall ⟨hr.1, hr.2.trans hzy⟩
      rw [this.2.1.deriv]; exact this.1
  have := m (left_mem_Icc.mpr hxz.le) (right_mem_Icc.mpr hxz.le) hxz
  exact absurd (hall ⟨hxz, hzy⟩).2.2 (not_le.mpr this)

/-- A continuous function that has at each point inside a function below it, equal to it there and with a second derivative above 0, is strictly convex. -/
lemma convex_of_support {P : ℝ → ℝ} {u m : ℝ} (cont : ContinuousOn P (Icc u m))
    (sup : ∀ s ∈ Ioo u m, ∃ φ φ1 c, Twice φ φ1 c s ∧ 0 < c ∧ φ s = P s ∧ ∀ᶠ r in 𝓝 s, φ r ≤ P r) : StrictConvexOn ℝ (Icc u m) P := by
  -- no function `P - (k + g t)` has a highest point inside
  have none : ∀ k g x y, u ≤ x → y ≤ m → ∀ z ∈ Ioo x y, ¬∀ t ∈ Icc x y, P t - (k + g * t) ≤ P z - (k + g * z) := fun k g x y hx hy z hz hall => by
    obtain ⟨φ, φ1, c, h1, h2, h3, h4⟩ := sup z ⟨hx.trans_lt hz.1, hz.2.trans_le hy⟩
    have l : Twice (fun t => -(k + g * t)) (fun _ => -g) 0 z :=
      ⟨Eventually.of_forall fun t => (((hasDerivAt_id t).const_mul g).const_add k).neg.congr_deriv (by simp), hasDerivAt_const _ _⟩
    refine (h1.add l).no_max (by linarith) ?_
    filter_upwards [h4, Icc_mem_nhds hz.1 hz.2] with t h5 h6
    have := hall t h6
    rw [h3]; linarith
  refine LinearOrder.strictConvexOn_of_lt (convex_Icc u m) fun x hx y hy hxy a b ha hb hab => ?_
  simp only [smul_eq_mul]
  set g := (P y - P x) / (y - x) with hg
  set k := P x - g * x with hk
  have hyx : 0 < y - x := sub_pos.mpr hxy
  have ex : P x - (k + g * x) = 0 := by rw [hk]; ring
  have ey : P y - (k + g * y) = 0 := by
    have : g * (y - x) = P y - P x := by rw [hg]; field_simp
    rw [hk]; linarith
  set t := a * x + b * y with ht
  have t1 : x < t := by have := mul_lt_mul_of_pos_left hxy hb; have e : t = x + b * (y - x) := by rw [ht, show a = 1 - b by linarith]; ring
                        have := mul_pos hb hyx; linarith
  have t2 : t < y := by have e : t = y - a * (y - x) := by rw [ht, show b = 1 - a by linarith]; ring
                        have := mul_pos ha hyx; linarith
  have goal : P t - (k + g * t) < 0 := by
    by_contra hcon
    have hcon : 0 ≤ P t - (k + g * t) := not_lt.mp hcon
    have ct : ContinuousOn (fun t => P t - (k + g * t)) (Icc x y) := (cont.mono (Icc_subset_Icc hx.1 hy.2)).sub (by fun_prop)
    obtain ⟨z, hz, hmax⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hxy.le) ct
    have hmax : ∀ r ∈ Icc x y, P r - (k + g * r) ≤ P z - (k + g * z) := hmax
    have hzt := hmax t ⟨t1.le, t2.le⟩
    rcases hz.1.eq_or_lt with e | e
    · refine none k g x y hx.1 hy.2 t ⟨t1, t2⟩ fun r hr => (hmax r hr).trans ?_
      rw [← e, ex]; exact hcon
    · rcases hz.2.eq_or_lt with e' | e'
      · refine none k g x y hx.1 hy.2 t ⟨t1, t2⟩ fun r hr => (hmax r hr).trans ?_
        rw [e', ey]; exact hcon
      · exact none k g x y hx.1 hy.2 z ⟨e, e'⟩ hmax
  have e1 : a * (P x - (k + g * x)) + b * (P y - (k + g * y)) = 0 := by rw [ex, ey]; ring
  have e2 : a * (k + g * x) + b * (k + g * y) = k + g * t := by rw [ht]; linear_combination k * hab
  linarith

/-- A strictly convex continuous function falls up to one point and rises from there. -/
lemma convex_turn {P : ℝ → ℝ} {u m : ℝ} (hum : u ≤ m) (cont : ContinuousOn P (Icc u m)) (conv : StrictConvexOn ℝ (Icc u m) P) :
    ∃ z ∈ Icc u m, StrictAntiOn P (Icc u z) ∧ StrictMonoOn P (Icc z m) := by
  obtain ⟨z, hz, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hum) cont
  have hmin : ∀ r ∈ Icc u m, P z ≤ P r := hmin
  -- beyond the lowest point
  have far : ∀ x ∈ Icc u m, x ≠ z → P z < P x := fun x hx hne => by
    refine lt_of_le_of_ne (hmin x hx) fun e => ?_
    have := conv.2 hz hx (Ne.symm hne) (by norm_num : (0:ℝ) < 1 / 2) (by norm_num : (0:ℝ) < 1 / 2) (by norm_num)
    have k := hmin _ ((convex_Icc u m) hz hx (by norm_num : (0:ℝ) ≤ 1 / 2) (by norm_num : (0:ℝ) ≤ 1 / 2) (by norm_num))
    simp only [smul_eq_mul] at this k
    linarith
  refine ⟨z, hz, fun x hx y hy hxy => ?_, fun x hx y hy hxy => ?_⟩
  · have hxm : x ∈ Icc u m := ⟨hx.1, hx.2.trans hz.2⟩
    rcases hy.2.eq_or_lt with e | e
    · rw [e]; exact far x hxm (by rw [← e]; exact hxy.ne)
    · have k := conv.slope_strict_mono_adjacent hxm hz hxy e
      have h1 := hmin y ⟨hy.1, hy.2.trans hz.2⟩
      have h2 : (P z - P y) / (z - y) ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
      have h3 := k.trans_le h2
      rw [div_neg_iff] at h3
      rcases h3 with h3 | h3 <;> linarith [h3.1, h3.2]
  · have hym : y ∈ Icc u m := ⟨hz.1.trans hy.1, hy.2⟩
    rcases hx.1.eq_or_lt with e | e
    · rw [← e]; exact far y hym (by rw [e]; exact hxy.ne')
    · have k := conv.slope_strict_mono_adjacent hz hym e hxy
      have h1 := hmin x ⟨hz.1.trans hx.1, hx.2⟩
      have h2 : 0 ≤ (P x - P z) / (x - z) := div_nonneg (by linarith) (by linarith)
      have h3 := h2.trans_lt k
      rw [div_pos_iff] at h3
      rcases h3 with h3 | h3 <;> linarith [h3.1, h3.2]

/-- What a strictly convex function does that is higher at the end than at some point before it: it rises, or falls and then rises. -/
lemma convex_run {P : ℝ → ℝ} {u m : ℝ} (hum : u < m) (cont : ContinuousOn P (Icc u m)) (conv : StrictConvexOn ℝ (Icc u m) P) (top : ∃ s ∈ Ico u m, P s < P m) :
    Run.rises.Holds P u m ∨ Run.valley.Holds P u m := by
  obtain ⟨z, hz, h1, h2⟩ := convex_turn hum.le cont conv
  rcases hz.1.eq_or_lt with e | e
  · left; rw [← e] at h2; exact h2
  · right
    refine ⟨z, ⟨e, lt_of_le_of_ne hz.2 fun e' => ?_⟩, h1, h2⟩
    obtain ⟨s, hs, h⟩ := top
    rw [e'] at h1
    exact absurd h (not_lt.mpr (h1 ⟨hs.1, hs.2.le⟩ ⟨hum.le, le_rfl⟩ hs.2).le)

/-- A strictly concave continuous function rises up to one point and falls from there. -/
lemma concave_turn {P : ℝ → ℝ} {u m : ℝ} (hum : u ≤ m) (cont : ContinuousOn P (Icc u m)) (conc : StrictConcaveOn ℝ (Icc u m) P) :
    ∃ z ∈ Icc u m, StrictMonoOn P (Icc u z) ∧ StrictAntiOn P (Icc z m) := by
  obtain ⟨z, hz, h1, h2⟩ := convex_turn hum cont.neg conc.neg
  exact ⟨z, hz, fun x hx y hy h => neg_lt_neg_iff.mp (h1 hx hy h), fun x hx y hy h => neg_lt_neg_iff.mp (h2 hx hy h)⟩

/-- What a function does that is strictly concave up to `m` and falls from there: it falls, or rises and then falls. If it is higher at some point before `m` than at `m`, it does
so before `m` already. -/
lemma concave_run {P : ℝ → ℝ} {u m v : ℝ} (hum : u < m) (hmv : m < v) (cont : ContinuousOn P (Icc u m)) (conc : StrictConcaveOn ℝ (Icc u m) P) (fall : StrictAntiOn P (Icc m v)) :
    (Run.falls.Holds P u v ∨ Run.hill.Holds P u v) ∧ ((∃ s ∈ Ico u m, P m < P s) → Run.falls.Holds P u m ∨ Run.hill.Holds P u m) := by
  obtain ⟨z, hz, h1, h2⟩ := concave_turn hum.le cont conc
  have glue : StrictAntiOn P (Icc z v) := by
    have := h2.union fall (isGreatest_Icc hz.2) (isLeast_Icc hmv.le)
    rwa [Icc_union_Icc_eq_Icc hz.2 hmv.le] at this
  constructor
  · rcases hz.1.eq_or_lt with e | e
    · left; rw [← e] at glue; exact glue
    · right; exact ⟨z, ⟨e, hz.2.trans_lt hmv⟩, h1, glue⟩
  · rintro ⟨s, hs, h⟩
    rcases hz.1.eq_or_lt with e | e
    · left; rw [← e] at h2; exact h2
    · right
      refine ⟨z, ⟨e, lt_of_le_of_ne hz.2 fun e' => ?_⟩, h1, h2⟩
      rw [e'] at h1
      exact absurd h (not_lt.mpr (h1 ⟨hs.1, hs.2.le⟩ ⟨hum.le, le_rfl⟩ hs.2).le)

/-- The highest value over a compact set of a function of both is continuous. -/
lemma top_continuous {E : Type*} [PseudoMetricSpace E] {L : ℝ → E → ℝ} {P : ℝ → ℝ} {u m : ℝ} {K : Set E} (hK : IsCompact K) (cont : ContinuousOn (fun q : ℝ × E => L q.1 q.2)
    (Icc u m ×ˢ K))
    (high : ∀ s ∈ Icc u m, ∀ t ∈ K, L s t ≤ P s) (at_ : ∀ s ∈ Icc u m, ∃ t ∈ K, P s = L s t) : ContinuousOn P (Icc u m) := by
  have uc := (isCompact_Icc.prod hK).uniformContinuousOn_of_continuous cont
  rw [Metric.uniformContinuousOn_iff] at uc
  rw [Metric.continuousOn_iff]
  intro s hs e he
  obtain ⟨d, hd, h⟩ := uc (e / 2) (by linarith)
  refine ⟨d, hd, fun r hr hrs => ?_⟩
  obtain ⟨t, ht, h1⟩ := at_ s hs
  obtain ⟨t', ht', h2⟩ := at_ r hr
  have k1 := h (r, t) ⟨hr, ht⟩ (s, t) ⟨hs, ht⟩ (by rw [Prod.dist_eq]; exact max_lt hrs (by rw [dist_self]; exact hd))
  have k2 := h (r, t') ⟨hr, ht'⟩ (s, t') ⟨hs, ht'⟩ (by rw [Prod.dist_eq]; exact max_lt hrs (by rw [dist_self]; exact hd))
  have k3 := high r hr t ht
  have k4 := high s hs t' ht'
  rw [dist_eq] at k1 k2 ⊢
  rw [abs_lt] at k1 k2 ⊢
  simp only at k1 k2
  constructor <;> linarith [k1.1, k1.2, k2.1, k2.2]

end Surpyval.Passing

namespace Surpyval

open Passing

/-- How the coordinate `y = c log w` of an age moves as the offset comes to it: `V` is the size of `w'`, and `l` and `r` are what the slope and the second derivative of `y` are
beside `-c V / w` and `-c (V / w)^2`. -/
structure PassChart.Moves {x1 : ℝ} (C : PassChart x1) (p s lam r1 V l r : ℝ) : Prop where
  speed : 0 < V
  l_nonneg : 0 ≤ l
  l_one : l ≤ 1
  l_le : l ≤ lam
  r_le : |r| ≤ r1
  slope : deriv (fun s => C.y s p) s = -(C.c s * (V / C.w s p) * (1 - l))
  bend : deriv (deriv fun s => C.y s p) s = C.c s * (V / C.w s p) ^ 2 * (-1 + r)

lemma low_log {w W : ℝ} (hw : 0 < w) (h : w ≤ W) (hW : W < 0.3) : w * |log w| ≤ W * |log W| := by
  have hW0 := hw.trans_le h
  have e1 : ∀ x : ℝ, 0 < x → x < 0.3 → |log x| = -log x := fun x h1 h2 => abs_of_nonpos (log_nonpos h1.le (by linarith))
  rw [e1 w hw (h.trans_lt hW), e1 W hW0 hW]
  -- `x log x` falls up to `1 / e`
  have m : AntitoneOn (fun x => x * log x) (Icc w W) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc w W) (continuous_mul_log.continuousOn) (fun x hx => ?_) fun x hx => ?_
    · have := hw.trans_le (interior_subset hx).1
      exact ((hasDerivAt_mul_log this.ne').differentiableAt).differentiableWithinAt
    · have h0 := hw.trans_le (interior_subset hx).1
      have h1 := (interior_subset hx).2
      rw [(hasDerivAt_mul_log h0.ne').deriv]
      have k : log x ≤ log (exp (-1)) := log_le_log h0 (by
        have := exp_one_lt_d9
        have e : exp (-1) = 1 / exp 1 := by rw [exp_neg, one_div]
        rw [e, le_div_iff₀ (exp_pos 1)]
        nlinarith [exp_pos 1])
      rw [log_exp] at k; linarith
  have := m (left_mem_Icc.mpr h) (right_mem_Icc.mpr h) h
  simp only at this; linarith

/-- In the far chart, with `W < 0.3` the most that the time is, `g = 1 / (1 - W)` and `lam = g W |log W|`: `l ≤ lam` and `|r| ≤ 2 g W`. -/
lemma far_age_moves {x1 p s W : ℝ} (hs : 0 < s) (hp : p < x1) (hw : 0 < 1 + s * (p - x1)) (hW : 1 + s * (p - x1) ≤ W) (h3 : W < 0.3) :
    ∃ l r, (farPass x1).Moves p s (1 / (1 - W) * W * |log W|) (2 * (1 / (1 - W)) * W + 2 * (1 / (1 - W)) * W * (1 / (1 - W) * W * |log W|)) (x1 - p) l r := by
  have hd : 0 < x1 - p := sub_pos.mpr hp
  have t := far_twice hs hw
  have d1 : deriv (fun s => (farPass x1).y s p) s = farY1 (p - x1) s := t.at_.deriv
  have d2 : deriv (deriv fun s => (farPass x1).y s p) s = farY2 (p - x1) s := t.second
  have ew : (farPass x1).w s p = 1 + s * (p - x1) := rfl
  have ec : (farPass x1).c s = 1 / s := rfl
  set w := 1 + s * (p - x1) with hw'
  have ed : p - x1 = -((1 - w) / s) := by rw [hw']; field_simp; ring
  have w1 : w < 1 := by have := mul_pos hs hd; rw [hw']; linarith
  have q : 0 < 1 - w := by linarith
  have q' : 0 < 1 - W := by linarith
  have lw : log w ≤ 0 := log_nonpos hw.le w1.le
  have aw : |log w| = -log w := abs_of_nonpos lw
  have hW0 := hw.trans_le hW
  have g : 1 / (1 - w) ≤ 1 / (1 - W) := one_div_le_one_div_of_le q' (by linarith)
  set l := 1 / (1 - w) * (w * |log w|) with hl
  have l0 : 0 ≤ l := by positivity
  have l1 : l ≤ 1 := by
    rw [hl, aw, one_div, inv_mul_le_iff₀ q]
    have := mul_le_mul_of_nonneg_left (one_sub_inv_le_log_of_pos hw) hw.le
    rw [mul_sub, mul_inv_cancel₀ hw.ne'] at this; linarith
  have l2 : l ≤ 1 / (1 - W) * W * |log W| := by
    rw [mul_assoc]; exact mul_le_mul g (low_log hw hW h3) (by positivity) (by positivity)
  refine ⟨l, 2 * (1 / (1 - w)) * w * (1 - l), hd, l0, l1, l2, ?_, ?_, ?_⟩
  · have h0 : 0 ≤ 2 * (1 / (1 - w)) * w := by positivity
    have h1 : 2 * (1 / (1 - w)) * w ≤ 2 * (1 / (1 - W)) * W := by gcongr
    rw [abs_of_nonneg (mul_nonneg h0 (by linarith))]
    have h2 : 0 ≤ 2 * (1 / (1 - W)) * W * (1 / (1 - W) * W * |log W|) := by positivity
    have h4 : 2 * (1 / (1 - w)) * w * (1 - l) ≤ 2 * (1 / (1 - w)) * w * 1 := mul_le_mul_of_nonneg_left (by linarith) h0
    linarith
  · rw [d1, ew, ec, hl, aw, show x1 - p = (1 - w) / s by linarith]; unfold farY1; rw [← hw', ed]; field_simp; ring
  · rw [d2, ew, ec, hl, aw, show x1 - p = (1 - w) / s by linarith]; unfold farY2; rw [← hw', ed]; field_simp; ring

/-- In the near chart `l = 0` and `r` is the time over `e^(-s)`. -/
lemma near_age_moves {x1 p s v0 W : ℝ} (hw : 0 < p - x1 + exp (-s)) (hW : p - x1 + exp (-s) ≤ W) (hv : 0 < v0) (h0 : v0 ≤ exp (-s)) :
    (nearPass x1).Moves p s 0 (W / v0) (exp (-s)) 0 ((p - x1 + exp (-s)) / exp (-s)) := by
  have t := near_twice hw
  have d1 : deriv (fun s => (nearPass x1).y s p) s = nearY1 (p - x1) s := t.at_.deriv
  have d2 : deriv (deriv fun s => (nearPass x1).y s p) s = nearY2 (p - x1) s := t.second
  have ew : (nearPass x1).w s p = p - x1 + exp (-s) := rfl
  have ec : (nearPass x1).c s = 1 := rfl
  have he := exp_pos (-s)
  refine ⟨he, le_rfl, zero_le_one, le_rfl, ?_, ?_, ?_⟩
  · rw [abs_of_pos (div_pos hw he)]; exact div_le_div₀ (hw.le.trans hW) hW hv h0
  · rw [d1, ew, ec]; unfold nearY1; ring
  · rw [d2, ew, ec]; unfold nearY2; field_simp; ring

/-! ## The bounds for a peak at an age that is passed -/

namespace PassChart

variable {x1 : ℝ} {C : PassChart x1} {p s a b lam r1 V l r : ℝ}

/-- **The bounds for it, a running unit**, in either chart: with `(a, b)` held, `β = b c` and `r2 = 2 lam + lam^2`, minus the second derivative of the hazard `u` up to the age is
`u β (V / w)^2 (1 - β - ρ)` with `|ρ| ≤ r1 + β r2`; and the slope of `b y` has a size of at most `β V / w (1 + lam)`. -/
theorem running_bend (hs : s ∈ C.dom) (hw : 0 < C.w s p) (hb : 0 < b) (h : C.Moves p s lam r1 V l r) :
    (∃ ρ, deriv (deriv fun s => -C.cum s a b p) s = C.cum s a b p * (b * C.c s) * (V / C.w s p) ^ 2 * (1 - b * C.c s - ρ) ∧ |ρ| ≤ r1 + b * C.c s * (2 * lam + lam ^ 2)) ∧
      |b * deriv (fun s => C.y s p) s| ≤ b * C.c s * (V / C.w s p) * (1 + lam) := by
  have hβ : 0 < b * C.c s := mul_pos hb (C.c_pos s hs)
  have hX : 0 < V / C.w s p := div_pos h.speed hw
  constructor
  · refine ⟨b * C.c s * ((1 - l) ^ 2 - 1) + r, ?_, ?_⟩
    · have t := (line_path (Twice.of_smooth (C.y_smooth hs hw)) a b 1 0 0).run
      have e : (fun r => -C.cum (s + r) a b p) =ᶠ[𝓝 0] fun r => -exp (a + r * 0 + (b + r * 0) * C.y (s + r * 1) p) := by
        filter_upwards [(C.w_path (t := p) hs 1).eventually (lt_mem_nhds hw)] with r hr
        rw [mul_one] at hr; rw [C.cum_ahead hr]; simp
      have k := (t.congr e).second
      have shift : deriv (deriv fun r => -C.cum (s + r) a b p) 0 = deriv (deriv fun s => -C.cum s a b p) s := by
        have e1 : (deriv fun r => -C.cum (s + r) a b p) = fun r => deriv (fun s => -C.cum s a b p) (s + r) := by
          funext r; exact deriv_comp_const_add (f := fun s => -C.cum s a b p) s r
        rw [e1, deriv_comp_const_add (f := deriv fun s => -C.cum s a b p) s 0, add_zero]
      rw [← shift, k]
      simp only [zero_mul, mul_zero, add_zero, zero_add, mul_one, one_pow, C.cum_ahead hw]
      rw [h.slope, h.bend]; ring
    · have h1 := h.l_nonneg
      have h2 := h.l_one
      have h3 := h.l_le
      have k : |(1 - l) ^ 2 - 1| ≤ 2 * lam + lam ^ 2 := by rw [abs_le]; constructor <;> nlinarith
      calc |b * C.c s * ((1 - l) ^ 2 - 1) + r| ≤ |b * C.c s * ((1 - l) ^ 2 - 1)| + |r| := abs_add_le _ _
        _ ≤ b * C.c s * (2 * lam + lam ^ 2) + r1 := by
          rw [abs_mul, abs_of_pos hβ]; exact add_le_add (mul_le_mul_of_nonneg_left k hβ.le) h.r_le
        _ = _ := by ring
  · have h1 := h.l_nonneg
    have h2 := h.l_one
    have h3 := h.l_le
    rw [h.slope, show b * -(C.c s * (V / C.w s p) * (1 - l)) = -(b * C.c s * (V / C.w s p) * (1 - l)) by ring, abs_neg,
      abs_of_nonneg (mul_nonneg (mul_pos hβ hX).le (by linarith))]
    exact mul_le_mul_of_nonneg_left (by linarith) (mul_pos hβ hX).le

end PassChart

end Surpyval

namespace Surpyval

open Passing

namespace Passing

/-- The second derivative of an interval's part along a path on which the log hazards at its two ages have the slopes `x1` and `z1` and the second derivatives `x2` and `z2`. -/
noncomputable def pairBend (u V x1 z1 x2 z2 : ℝ) : ℝ :=
  bendXX u V * x1 ^ 2 + 2 * bendXZ u V * x1 * z1 + bendZZ u V * z1 ^ 2 - (1 + gapRate (V - u)) * u * x2 + laterSlope u V * z2

/-- **The bounds for it, an interval**: over `k_D u β (V / w)^2` its second derivative with `(a, b)` held is `1 - β (1 + j u) - ρ`, but for a number `e`. `u` and `V` are the
hazards up to its two ages, `β = b c`, `X = V / w` the speed over the time to its start, `Y1` and
`Y2` the most that the log hazard at the later age has as slope and second derivative. -/
lemma pair_bend {u V β X l r lam r1 z1 z2 Y1 Y2 : ℝ} (hu : 0 < u) (hV : u < V) (hβ : 0 < β) (hX : 0 < X) (h1 : 0 ≤ l) (h2 : l ≤ 1) (h3 : l ≤ lam) (hr : |r| ≤ r1)
    (hz1 : |z1| ≤ Y1) (hz2 : |z2| ≤ Y2) :
    ∃ e, pairBend u V (-(β * X * (1 - l))) z1 (β * X ^ 2 * (-1 + r)) z2 =
        (1 + gapRate (V - u)) * u * β * X ^ 2 * (1 - β * (1 + gapRate (V - u) * u) - ((1 + gapRate (V - u) * u) * β * ((1 - l) ^ 2 - 1) + r) + e) ∧
      |(1 + gapRate (V - u) * u) * β * ((1 - l) ^ 2 - 1) + r| ≤ r1 + (1 + gapRate (V - u) * u) * β * (2 * lam + lam ^ 2) ∧
      |e| ≤ 2 * (gapRate (V - u) * V) * Y1 * (1 / X) * (1 + lam) +
        (1 / X) ^ 2 / β * (Y2 + gapRate (V - u) * (1 + gapRate (V - u)) * V * (1 + V * (1 + 2 * gapRate (V - u))) * Y1 ^ 2) := by
  have hD : 0 < V - u := by linarith
  have hV0 : 0 < V := hu.trans hV
  have j0 := gapRate_pos hD
  obtain ⟨m0, m1⟩ := laterSlope_range hu hV
  have zz := bendZZ_size hu hV
  have hY1 := (abs_nonneg _).trans hz1
  have hY2 := (abs_nonneg _).trans hz2
  set j := gapRate (V - u) with hj
  set R := j * (1 + j) * V * (1 + V * (1 + 2 * j)) with hR
  have R0 : 0 ≤ R := by positivity
  set M := (1 + j) * u * β * X ^ 2 with hM
  have M0 : 0 < M := by positivity
  refine ⟨(2 * bendXZ u V * (-(β * X * (1 - l))) * z1 + bendZZ u V * z1 ^ 2 + laterSlope u V * z2) / M, ?_, ?_, ?_⟩
  · unfold pairBend bendXX
    rw [← hj, mul_add M, mul_div_cancel₀ _ M0.ne', hM]; ring
  · have k : |(1 - l) ^ 2 - 1| ≤ 2 * lam + lam ^ 2 := by rw [abs_le]; constructor <;> nlinarith
    have q : 0 ≤ (1 + j * u) * β := by positivity
    calc |(1 + j * u) * β * ((1 - l) ^ 2 - 1) + r| ≤ |(1 + j * u) * β * ((1 - l) ^ 2 - 1)| + |r| := abs_add_le _ _
      _ ≤ (1 + j * u) * β * (2 * lam + lam ^ 2) + r1 := by
        rw [abs_mul, abs_of_nonneg q]; exact add_le_add (mul_le_mul_of_nonneg_left k q) hr
      _ = _ := by ring
  · rw [abs_div, abs_of_pos M0, div_le_iff₀ M0]
    have e1 : |2 * bendXZ u V * (-(β * X * (1 - l))) * z1| ≤ 2 * ((1 + j) * u * (j * V)) * (β * X * (1 + lam)) * Y1 := by
      have : 2 * bendXZ u V * (-(β * X * (1 - l))) * z1 = -(2 * ((1 + j) * u * (j * V)) * (β * X * (1 - l)) * z1) := by unfold bendXZ; rw [← hj]; ring
      rw [this, abs_neg, abs_mul, abs_of_nonneg (by have : 0 ≤ 1 - l := by linarith
                                                    positivity)]
      have k1 : 1 - l ≤ 1 + lam := by linarith
      have k2 : 0 ≤ 1 - l := by linarith
      have k3 : 0 ≤ 1 + lam := k2.trans k1
      gcongr
    have e2 : |bendZZ u V * z1 ^ 2| ≤ (1 + j) * u * R * Y1 ^ 2 := by
      rw [abs_mul, abs_of_nonneg (sq_nonneg z1)]
      have a1 : z1 ^ 2 ≤ Y1 ^ 2 := by rw [← sq_abs z1]; gcongr
      have a2 : u * R ≤ (1 + j) * u * R := by have : 0 ≤ j * (u * R) := by positivity
                                              linarith
      calc _ ≤ u * R * Y1 ^ 2 := mul_le_mul zz a1 (sq_nonneg _) (by positivity)
        _ ≤ _ := mul_le_mul_of_nonneg_right a2 (sq_nonneg _)
    have e3 : |laterSlope u V * z2| ≤ (1 + j) * u * Y2 := by
      rw [abs_mul, abs_of_nonneg m0]; exact mul_le_mul m1 hz2 (abs_nonneg _) (by positivity)
    have e4 : (2 * (j * V) * Y1 * (1 / X) * (1 + lam) + (1 / X) ^ 2 / β * (Y2 + R * Y1 ^ 2)) * M =
        2 * ((1 + j) * u * (j * V)) * (β * X * (1 + lam)) * Y1 + (1 + j) * u * R * Y1 ^ 2 + (1 + j) * u * Y2 := by rw [hM]; field_simp; ring
    rw [e4]
    exact (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add e1 e2)) e3)

end Passing

open Passing

/-! ## The numbers that the package works out -/

/-- The numbers of a cell on which the offset passes an age: the ranges of the best `a` and `b`; of `c`, and of the speed `V` of the time to the age; the most that this time is;
`lam` and `r1` of `PassChart.Moves`; and for an interval, by its later age `q`: the least and the most that the
hazard up to `q` is, the most that the size of its coordinate is, and of that times `b` the most that the slope and the second derivative are. -/
structure PassNumbers where
  a0 : ℝ
  a1 : ℝ
  b0 : ℝ
  b1 : ℝ
  c0 : ℝ
  c1 : ℝ
  v0 : ℝ
  v1 : ℝ
  W : ℝ
  lam : ℝ
  r1 : ℝ
  V0 : ℝ → ℝ
  V1 : ℝ → ℝ
  Y : ℝ → ℝ
  Y1 : ℝ → ℝ
  Y2 : ℝ → ℝ

namespace PassNumbers

variable (N : PassNumbers)

/-- the least and the most that the shape is -/
def low : ℝ := N.b0 * N.c0
def high : ℝ := N.b1 * N.c1
/-- the most that the hazard up to the age is -/
noncomputable def u : ℝ := passTop N.a1 N.low N.W
/-- the least that `u β (V / w)^2` is, for a shape below 2 -/
noncomputable def main : ℝ := passTop N.a0 (N.high - 2) N.W * N.low * N.v0 ^ 2
def r2 : ℝ := 2 * N.lam + N.lam ^ 2
/-- the most that `j = 1 / (e^D - 1)` is, that `j u` is, and that the second derivative in the later log hazard is, over `u` -/
noncomputable def j (q : ℝ) : ℝ := gapRate (N.V0 q - N.u)
noncomputable def more (q : ℝ) : ℝ := N.u * N.j q
noncomputable def rest (q : ℝ) : ℝ := N.j q * (1 + N.j q) * N.V1 q * (1 + N.V1 q * (1 + 2 * N.j q))
/-- what is beside the bracket for an interval -/
noncomputable def less (q : ℝ) : ℝ :=
  2 * (N.V1 q * N.j q) * N.Y1 q * (N.W / N.v0) * (1 + N.lam) + (N.W / N.v0) ^ 2 / N.low * (N.Y2 q + N.rest q * N.Y1 q ^ 2)

/-- The least that a unit's second derivative is over `main`, for the shapes below 1. -/
noncomputable def upRunning : ℝ := 1 - N.high - (N.r1 + N.high * N.r2)
noncomputable def upInterval (q : ℝ) : ℝ := 1 - (1 + N.more q) * N.high - (N.r1 + (1 + N.more q) * N.high * N.r2) - N.less q
/-- The least that minus it is, for the shapes above 1. -/
noncomputable def downRunning : ℝ := N.low - 1 - (N.r1 + N.high * N.r2)
noncomputable def downInterval (q : ℝ) : ℝ := N.low - 1 - (N.r1 + (1 + N.more q) * N.high * N.r2) - N.less q

/-- What the numbers have to be on a stretch from `s0` to `m`, at the end of which the offset passes the age `p`. -/
structure Fits {x1 : ℝ} (C : PassChart x1) (p s0 m : ℝ) : Prop where
  b0_pos : 0 < N.b0
  c0_pos : 0 < N.c0
  v0_pos : 0 < N.v0
  W_one : N.W < 1
  lam_nonneg : 0 ≤ N.lam
  order : s0 < m
  dom : Icc s0 m ⊆ C.dom
  ahead : ∀ s ∈ Ico s0 m, 0 < C.w s p ∧ C.w s p ≤ N.W
  passed : C.w m p = 0
  scale : ∀ s ∈ Ico s0 m, N.c0 ≤ C.c s ∧ C.c s ≤ N.c1
  way : ∀ s ∈ Ico s0 m, N.v0 * (m - s) ≤ C.w s p ∧ C.w s p ≤ N.v1 * (m - s)
  moves : ∀ s ∈ Ico s0 m, ∃ V l r, C.Moves p s N.lam N.r1 V l r ∧ N.v0 ≤ V ∧ V ≤ N.v1

/-- That the numbers are right at a point `(s, a, b)`. -/
structure At {x1 : ℝ} (C : PassChart x1) (p : ℝ) (rows : List OffsetRow) (s a b : ℝ) : Prop where
  a_low : N.a0 ≤ a
  a_high : a ≤ N.a1
  b_low : N.b0 ≤ b
  b_high : b ≤ N.b1
  later : ∀ row ∈ rows, ∀ q, row.seen = .failedBetween p q → N.V0 q ≤ C.cum s a b q ∧ C.cum s a b q ≤ N.V1 q ∧ |C.y s q| ≤ N.Y q ∧
    b * |deriv (fun s => C.y s q) s| ≤ N.Y1 q ∧ b * |deriv (deriv fun s => C.y s q) s| ≤ N.Y2 q

section Point

variable {N} {x1 : ℝ} {C : PassChart x1} {p s0 m s a b : ℝ} {rows : List OffsetRow}

lemma Fits.low_pos (F : N.Fits C p s0 m) : 0 < N.low := mul_pos F.b0_pos F.c0_pos
lemma Fits.W_pos (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m) : 0 < N.W := (F.ahead s hs).1.trans_le (F.ahead s hs).2
lemma Fits.c_pos (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m) : 0 < C.c s := F.c0_pos.trans_le (F.scale s hs).1
lemma Fits.in_dom (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m) : s ∈ C.dom := F.dom ⟨hs.1, hs.2.le⟩
lemma At.b_pos (B : N.At C p rows s a b) (F : N.Fits C p s0 m) : 0 < b := F.b0_pos.trans_le B.b_low

lemma At.beta_low (B : N.At C p rows s a b) (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m) : N.low ≤ b * C.c s :=
  mul_le_mul B.b_low (F.scale s hs).1 F.c0_pos.le (B.b_pos F).le
lemma At.beta_high (B : N.At C p rows s a b) (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m) : b * C.c s ≤ N.high :=
  mul_le_mul B.b_high (F.scale s hs).2 (F.c_pos hs).le ((B.b_pos F).le.trans B.b_high)
lemma At.beta_pos (B : N.At C p rows s a b) (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m) : 0 < b * C.c s := F.low_pos.trans_le (B.beta_low F hs)

lemma At.cum_is (_B : N.At C p rows s a b) (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m) : C.cum s a b p = exp (a + b * C.c s * log (C.w s p)) := by
  rw [C.cum_ahead (F.ahead s hs).1, C.y_is p s (F.in_dom hs), mul_assoc]

lemma At.cum_pos (B : N.At C p rows s a b) (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m) : 0 < C.cum s a b p := by rw [B.cum_is F hs]; exact exp_pos _

/-- The hazard up to the age is at most `u`, and with `|y|` at most `u` times `passAge`. -/
lemma At.size (B : N.At C p rows s a b) (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m) {i n : ℝ} (hi : 0 ≤ i) (hn : 0 ≤ n) :
    C.cum s a b p * (i + n * |C.y s p|) ≤ N.u * (i + n * passAge N.c1 N.low N.W) := by
  obtain ⟨h1, h2⟩ := F.ahead s hs
  have hc := F.c_pos hs
  have hc1 := hc.trans_le (F.scale s hs).2
  have k := passing_size h1 h2 F.W_one.le B.a_high F.low_pos (B.beta_low F hs) hi (mul_nonneg hn hc1.le)
  rw [B.cum_is F hs, C.y_is p s (F.in_dom hs), abs_mul, abs_of_pos hc]
  have e : n * N.c1 * (|log N.W| + 1 / (exp 1 * N.low)) = n * passAge N.c1 N.low N.W := by unfold passAge; ring
  rw [e] at k
  refine le_trans ?_ k
  have : n * (C.c s * |log (C.w s p)|) ≤ n * N.c1 * |log (C.w s p)| := by
    rw [mul_assoc]; exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (F.scale s hs).2 (abs_nonneg _)) hn
  gcongr

lemma At.cum_le (B : N.At C p rows s a b) (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m) : C.cum s a b p ≤ N.u := by
  simpa using B.size F hs (i := 1) (n := 0) zero_le_one le_rfl

/-- `main` is at most `u β X^2`, where the shape is below 2. -/
lemma At.main_le (B : N.At C p rows s a b) (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m) {V : ℝ} (hV : N.v0 ≤ V) (h2 : N.high ≤ 2) :
    N.main ≤ C.cum s a b p * (b * C.c s) * (V / C.w s p) ^ 2 := by
  obtain ⟨h1, h3⟩ := F.ahead s hs
  have g1 := B.beta_low F hs
  have g2 := B.beta_high F hs
  have hW := F.W_pos hs
  have l1 : log (C.w s p) ≤ log N.W := log_le_log h1 h3
  have l2 : log N.W ≤ 0 := log_nonpos hW.le F.W_one.le
  have e : C.cum s a b p = exp (a + (b * C.c s - 2) * log (C.w s p)) * C.w s p ^ 2 := by
    rw [B.cum_is F hs, show C.w s p ^ 2 = exp (2 * log (C.w s p)) by rw [two_mul, exp_add, exp_log h1]; ring, ← exp_add]; ring_nf
  have k : passTop N.a0 (N.high - 2) N.W ≤ exp (a + (b * C.c s - 2) * log (C.w s p)) := by
    apply exp_le_exp.mpr
    have k1 : (N.high - 2) * log N.W ≤ (N.high - 2) * log (C.w s p) := mul_le_mul_of_nonpos_left l1 (by linarith)
    have k2 : (N.high - 2) * log (C.w s p) ≤ (b * C.c s - 2) * log (C.w s p) := mul_le_mul_of_nonpos_right (by linarith) (l1.trans l2)
    linarith [B.a_low]
  have hv := F.v0_pos
  have hl := F.low_pos
  have hE := exp_pos (a + (b * C.c s - 2) * log (C.w s p))
  have e2 : C.cum s a b p * (b * C.c s) * (V / C.w s p) ^ 2 = exp (a + (b * C.c s - 2) * log (C.w s p)) * (b * C.c s) * V ^ 2 := by
    rw [e]; field_simp
  rw [e2]
  unfold main
  have h0 : 0 ≤ passTop N.a0 (N.high - 2) N.W := (exp_pos _).le
  have h4 := B.beta_pos F hs
  gcongr

lemma Fits.main_pos (F : N.Fits C p s0 m) : 0 < N.main := by
  have := F.low_pos; have := F.v0_pos; have : 0 < passTop N.a0 (N.high - 2) N.W := exp_pos _
  unfold main; positivity

end Point

end PassNumbers

end Surpyval

namespace Surpyval

open Passing

namespace Passing

/-- The mixed derivative of an interval's part, in the direction `(da, db)` of `(a, b)` and that of the chart. -/
noncomputable def pairCross (u V X1 Z1 y yq y1 yq1 da db : ℝ) : ℝ :=
  bendXX u V * (da + db * y) * X1 + bendXZ u V * ((da + db * y) * Z1 + X1 * (da + db * yq)) + bendZZ u V * (da + db * yq) * Z1 -
    (1 + gapRate (V - u)) * u * (db * y1) + laterSlope u V * (db * yq1)

lemma pairBend_line (u V X1 Z1 y yq y1 yq1 x2 z2 da db δ : ℝ) :
    pairBend u V (da + db * y + X1 * δ) (da + db * yq + Z1 * δ) (2 * db * y1 * δ + x2 * δ ^ 2) (2 * db * yq1 * δ + z2 * δ ^ 2) =
      δ ^ 2 * pairBend u V X1 Z1 x2 z2 + 2 * δ * pairCross u V X1 Z1 y yq y1 yq1 da db +
        (bendXX u V * (da + db * y) ^ 2 + 2 * bendXZ u V * (da + db * y) * (da + db * yq) + bendZZ u V * (da + db * yq) ^ 2) := by
  unfold pairBend pairCross; ring

lemma abs_mul_le {x y a b : ℝ} (h1 : |x| ≤ a) (h2 : |y| ≤ b) : |x * y| ≤ a * b := by
  rw [abs_mul]; exact mul_le_mul h1 h2 (abs_nonneg _) ((abs_nonneg _).trans h1)

lemma pairCross_le {u V X1 Z1 y yq y1 yq1 U J M V1 R f ff fu g Y Y1 G : ℝ} (da db : ℝ) (hu : 0 < u) (hV : u < V) (hU : u ≤ U) (hJ : gapRate (V - u) ≤ J)
    (hM : gapRate (V - u) * u ≤ M)
    (hV1 : V ≤ V1) (hR : gapRate (V - u) * (1 + gapRate (V - u)) * V * (1 + V * (1 + 2 * gapRate (V - u))) ≤ R) (h1 : u * |X1| ≤ f) (h2 : u * |X1| * |y| ≤ ff)
    (h3 : u * |y| ≤ fu) (h4 : u * |y1| ≤ g) (h5 : |Z1| ≤ Y1) (h6 : |yq| ≤ Y) (h7 : |yq1| ≤ G) :
    |pairCross u V X1 Z1 y yq y1 yq1 da db| ≤ (1 + J) * (f * (1 + M + V1 * J) + Y1 * U * (V1 * J + R)) * |da| +
      (1 + J) * (g + (1 + M) * ff + V1 * J * f * Y + (G * U + Y1 * (V1 * J * fu + R * U * Y))) * |db| := by
  have hD : 0 < V - u := by linarith
  have hV0 : 0 < V := hu.trans hV
  have j0 := gapRate_pos hD
  obtain ⟨m0, m1⟩ := laterSlope_range hu hV
  have zz := bendZZ_size hu hV
  unfold pairCross bendXX bendXZ
  set j := gapRate (V - u) with hj
  set R' := j * (1 + j) * V * (1 + V * (1 + 2 * j)) with hR'
  have r0 : 0 ≤ R' := by positivity
  have J0 : 0 < J := j0.trans_le hJ
  have U0 : 0 < U := hu.trans_le hU
  have V10 : 0 < V1 := hV0.trans_le hV1
  have M0 : 0 ≤ M := le_trans (by positivity) hM
  have R0 := r0.trans hR
  have f0 : 0 ≤ f := le_trans (by positivity) h1
  have ff0 : 0 ≤ ff := le_trans (by positivity) h2
  have fu0 : 0 ≤ fu := le_trans (by positivity) h3
  have g0 : 0 ≤ g := le_trans (by positivity) h4
  have Y10 := (abs_nonneg _).trans h5
  have Y0 := (abs_nonneg _).trans h6
  have G0 := (abs_nonneg _).trans h7
  -- each term
  have t1 : |(1 + j) * (1 + j * u) * (u * X1)| ≤ (1 + J) * (1 + M) * f := abs_mul_le (by rw [abs_of_pos (by positivity)]; gcongr) (by rw [abs_mul, abs_of_pos hu]; exact h1)
  have t2 : |(1 + j) * (j * V) * (u * Z1)| ≤ (1 + J) * (J * V1) * (U * Y1) := abs_mul_le (by rw [abs_of_pos (by positivity)]; gcongr) (by rw [abs_mul, abs_of_pos hu]; gcongr)
  have t3 : |(1 + j) * (j * V) * (u * X1)| ≤ (1 + J) * (J * V1) * f := abs_mul_le (by rw [abs_of_pos (by positivity)]; gcongr) (by rw [abs_mul, abs_of_pos hu]; exact h1)
  have zz' : |bendZZ u V| ≤ (1 + J) * (U * R) := by
    refine zz.trans ?_
    have : u * R' ≤ U * R := by gcongr
    have : 0 ≤ J * (U * R) := by positivity
    linarith
  have t4 : |bendZZ u V * Z1| ≤ (1 + J) * (U * R) * Y1 := abs_mul_le zz' h5
  have t5 : |(1 + j) * (1 + j * u) * (u * X1 * y)| ≤ (1 + J) * (1 + M) * ff := abs_mul_le (by rw [abs_of_pos (by positivity)]; gcongr)
      (by rw [abs_mul, abs_mul, abs_of_pos hu]; exact h2)
  have t6 : |(1 + j) * (j * V) * (u * y) * Z1| ≤ (1 + J) * (J * V1) * fu * Y1 :=
    abs_mul_le (abs_mul_le (by rw [abs_of_pos (by positivity)]; gcongr) (by rw [abs_mul, abs_of_pos hu]; exact h3)) h5
  have t7 : |(1 + j) * (j * V) * (u * X1) * yq| ≤ (1 + J) * (J * V1) * f * Y := abs_mul_le t3 h6
  have t8 : |bendZZ u V * Z1 * yq| ≤ (1 + J) * (U * R) * Y1 * Y := abs_mul_le t4 h6
  have t9 : |(1 + j) * (u * y1)| ≤ (1 + J) * g := abs_mul_le (by rw [abs_of_pos (by positivity)]; gcongr) (by rw [abs_mul, abs_of_pos hu]; exact h4)
  have t10 : |laterSlope u V * yq1| ≤ (1 + J) * U * G := abs_mul_le (by rw [abs_of_nonneg m0]; refine m1.trans ?_; gcongr) h7
  have e : -((1 + j) * u * (1 + j * u)) * (da + db * y) * X1 + (1 + j) * u * (j * V) * ((da + db * y) * Z1 + X1 * (da + db * yq)) + bendZZ u V * (da + db * yq) * Z1 - (1 +
      j) * u * (db * y1) +
      laterSlope u V * (db * yq1) =
      (-((1 + j) * (1 + j * u) * (u * X1)) + (1 + j) * (j * V) * (u * Z1) + (1 + j) * (j * V) * (u * X1) + bendZZ u V * Z1) * da +
      (-((1 + j) * (1 + j * u) * (u * X1 * y)) + (1 + j) * (j * V) * (u * y) * Z1 + (1 + j) * (j * V) * (u * X1) * yq + bendZZ u V * Z1 * yq - (1 + j) * (u * y1) +
          laterSlope u V * yq1) * db := by ring
  rw [e]
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [abs_mul]
    refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
    rw [abs_le] at t1 t2 t3 t4 ⊢
    constructor <;> linarith [t1.1, t1.2, t2.1, t2.2, t3.1, t3.2, t4.1, t4.2]
  · rw [abs_mul]
    refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
    rw [abs_le] at t5 t6 t7 t8 t9 t10 ⊢
    constructor <;> linarith [t5.1, t5.2, t6.1, t6.2, t7.1, t7.2, t8.1, t8.2, t9.1, t9.2, t10.1, t10.2]

end Passing

end Surpyval

namespace Surpyval

open Passing

namespace PassNumbers

variable (N : PassNumbers)

/-- For a shape above 1: the most that `u` times the slope of the log hazard at the age is, and with the size of the coordinate too, and that `u` is with that. -/
noncomputable def first : ℝ := passTop N.a1 (N.low - 1) N.W * N.high * N.v1 * (1 + N.lam)
noncomputable def farFirst : ℝ := N.first * passAge N.c1 (N.low - 1) N.W
noncomputable def farU : ℝ := N.u * passAge N.c1 N.low N.W

/-- The most that a unit's two mixed derivatives are, in `a` and in `b`. -/
noncomputable def crossRunningA : ℝ := N.first
noncomputable def crossRunningB : ℝ := N.first / N.b0 + N.farFirst
noncomputable def crossIntervalA (q : ℝ) : ℝ := (1 + N.j q) * (N.first * (1 + N.more q + N.V1 q * N.j q) + N.Y1 q * N.u * (N.V1 q * N.j q + N.rest q))
noncomputable def crossIntervalB (q : ℝ) : ℝ :=
  (1 + N.j q) * (N.first / N.b0 + (1 + N.more q) * N.farFirst + N.V1 q * N.j q * N.first * N.Y q + N.Y1 q * (N.u / N.b0 + N.V1 q * N.j q * N.farU + N.rest q * N.u * N.Y q))

variable {N} {x1 : ℝ} {C : PassChart x1} {p s0 m s a b : ℝ} {rows : List OffsetRow} (B : N.At C p rows s a b) (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m)

/-- `y` of the age and its first two derivatives -/
local notation "yp" => C.y s p
local notation "yp1" => deriv (fun s => C.y s p) s
local notation "yp2" => deriv (deriv fun s => C.y s p) s

include B F hs

lemma At.bracket {V l r : ℝ} (M : C.Moves p s N.lam N.r1 V l r) {k K : ℝ} (h1 : 1 ≤ k) (h2 : k ≤ K) :
    1 - K * N.high - (N.r1 + K * N.high * N.r2) ≤ 1 - b * C.c s * k - (k * (b * C.c s) * ((1 - l) ^ 2 - 1) + r) ∧
      1 - b * C.c s * k - (k * (b * C.c s) * ((1 - l) ^ 2 - 1) + r) ≤ -(N.low - 1 - (N.r1 + K * N.high * N.r2)) := by
  have g0 := B.beta_pos F hs
  have g1 := B.beta_low F hs
  have g2 := B.beta_high F hs
  have hr := abs_le.mp M.r_le
  have l0 := M.l_nonneg
  have l1 := M.l_one
  have l2 := M.l_le
  have e : 1 - b * C.c s * k - (k * (b * C.c s) * ((1 - l) ^ 2 - 1) + r) = 1 - r - k * (b * C.c s) * (1 - l) ^ 2 := by ring
  rw [e]
  have hlam := F.lam_nonneg
  have r2 : 0 ≤ N.r2 := by unfold r2; positivity
  have q1 : (1 - l) ^ 2 ≤ 1 + N.r2 := by nlinarith
  have q2 : 1 - N.r2 ≤ (1 - l) ^ 2 := by unfold PassNumbers.r2; nlinarith
  have k0 : 0 ≤ k := by linarith
  have kb : k * (b * C.c s) ≤ K * N.high := mul_le_mul h2 g2 g0.le (by linarith)
  have kb0 : 0 ≤ k * (b * C.c s) := by positivity
  constructor
  · have := mul_le_mul kb q1 (sq_nonneg _) (kb0.trans kb); linarith [hr.2]
  · have a1 := mul_le_mul_of_nonneg_left q2 kb0
    have a2 : N.low ≤ k * (b * C.c s) := g1.trans (by have := mul_le_mul_of_nonneg_right h1 g0.le; linarith)
    have a3 := mul_le_mul_of_nonneg_right kb r2
    linarith [hr.1]

lemma At.running_level (h2 : N.high ≤ 2) : (0 ≤ N.upRunning → N.main * N.upRunning ≤ -(C.cum s a b p * ((b * yp1) ^ 2 + b * yp2))) ∧
    (0 ≤ N.downRunning → -(C.cum s a b p * ((b * yp1) ^ 2 + b * yp2)) ≤ -(N.main * N.downRunning)) := by
  obtain ⟨V, l, r, M, v0, v1⟩ := F.moves s hs
  have k := B.main_le F hs v0 h2
  obtain ⟨b1, b2⟩ := B.bracket F hs M (k := 1) (K := 1) le_rfl le_rfl
  have hm := F.main_pos
  have e : -(C.cum s a b p * ((b * yp1) ^ 2 + b * yp2)) =
      C.cum s a b p * (b * C.c s) * (V / C.w s p) ^ 2 * (1 - b * C.c s * 1 - (1 * (b * C.c s) * ((1 - l) ^ 2 - 1) + r)) := by rw [M.slope, M.bend]; ring
  rw [e]
  rw [one_mul] at b1 b2
  constructor
  · intro h
    unfold upRunning at h ⊢
    exact mul_le_mul k b1 h (hm.le.trans k)
  · intro h
    unfold downRunning at h ⊢
    have := mul_le_mul k (show N.low - 1 - (N.r1 + N.high * N.r2) ≤ -(1 - b * C.c s * 1 - (1 * (b * C.c s) * ((1 - l) ^ 2 - 1) + r)) by rw [one_mul]; linarith) h (hm.le.trans k)
    linarith

/-- The bounds for the slopes where the shape is above 1. -/
lemma At.firsts (h1 : 1 < N.low) : C.cum s a b p * |b * yp1| ≤ N.first ∧ C.cum s a b p * |b * yp1| * |yp| ≤ N.farFirst ∧ C.cum s a b p * |yp| ≤ N.farU ∧
    C.cum s a b p * |yp1| ≤ N.first / N.b0 := by
  obtain ⟨V, l, r, M, v0, v1⟩ := F.moves s hs
  obtain ⟨w1, w2⟩ := F.ahead s hs
  have g0 := B.beta_pos F hs
  have g1 := B.beta_low F hs
  have g2 := B.beta_high F hs
  have hc := F.c_pos hs
  have hc1 := hc.trans_le (F.scale s hs).2
  have hb := B.b_pos F
  have hV := M.speed
  have hlam := F.lam_nonneg
  have k0 : 0 < N.low - 1 := by linarith
  have T := (exp_pos (N.a1 + (N.low - 1) * log N.W))
  have T : 0 < passTop N.a1 (N.low - 1) N.W := T
  have ew : C.cum s a b p / C.w s p = exp (a + (b * C.c s - 1) * log (C.w s p)) := by
    rw [B.cum_is F hs, show a + (b * C.c s - 1) * log (C.w s p) = a + b * C.c s * log (C.w s p) - log (C.w s p) by ring, exp_sub, exp_log w1]
  -- `u |b y'|` with any weight
  have key : ∀ i n : ℝ, 0 ≤ i → 0 ≤ n → C.cum s a b p * |b * yp1| * (i + n * |yp|) ≤ N.first * (i + n * passAge N.c1 (N.low - 1) N.W) := fun i n hi hn => by
    have k := passing_size w1 w2 F.W_one.le B.a_high k0 (by linarith : N.low - 1 ≤ b * C.c s - 1) hi (mul_nonneg hn hc1.le)
    have e1 : |b * yp1| = b * C.c s * V * (1 - l) / C.w s p := by
      rw [M.slope, show b * -(C.c s * (V / C.w s p) * (1 - l)) = -(b * C.c s * V * (1 - l) / C.w s p) by ring, abs_neg,
        abs_of_nonneg (div_nonneg (mul_nonneg (mul_pos g0 hV).le (by linarith [M.l_one])) w1.le)]
    have e2 : |yp| ≤ N.c1 * |log (C.w s p)| := by
      rw [C.y_is p s (F.in_dom hs), abs_mul, abs_of_pos hc]; exact mul_le_mul_of_nonneg_right (F.scale s hs).2 (abs_nonneg _)
    have e3 : i + n * |yp| ≤ i + n * N.c1 * |log (C.w s p)| := by have := mul_le_mul_of_nonneg_left e2 hn; linarith
    have e4 : b * C.c s * V * (1 - l) ≤ N.high * N.v1 * (1 + N.lam) := by
      have := M.l_nonneg
      have := M.l_one
      have q1 : b * C.c s * V ≤ N.high * N.v1 := mul_le_mul g2 v1 hV.le (g0.le.trans g2)
      exact mul_le_mul q1 (by linarith) (by linarith) ((mul_pos g0 hV).le.trans q1)
    have p0 : 0 ≤ i + n * |yp| := by positivity
    have p1 : 0 ≤ i + n * passAge N.c1 (N.low - 1) N.W := by unfold passAge; positivity
    have p2 : 0 ≤ b * C.c s * V * (1 - l) := mul_nonneg (mul_pos g0 hV).le (by linarith [M.l_one])
    calc C.cum s a b p * |b * yp1| * (i + n * |yp|) = (C.cum s a b p / C.w s p) * (i + n * |yp|) * (b * C.c s * V * (1 - l)) := by rw [e1]; ring
      _ ≤ passTop N.a1 (N.low - 1) N.W * (i + n * passAge N.c1 (N.low - 1) N.W) * (N.high * N.v1 * (1 + N.lam)) := by
          refine mul_le_mul ?_ e4 p2 (by positivity)
          rw [ew]
          refine (mul_le_mul_of_nonneg_left e3 (exp_pos _).le).trans (k.trans (le_of_eq ?_))
          unfold passTop passAge; ring
      _ = _ := by unfold first; ring
  have hu := B.cum_pos F hs
  have f1 := key 1 0 zero_le_one le_rfl
  have f2 := key 0 1 le_rfl zero_le_one
  simp only [one_mul, zero_mul, add_zero, mul_one, zero_add] at f1 f2
  refine ⟨f1, f2, ?_, ?_⟩
  · have := B.size F hs (i := 0) (n := 1) le_rfl zero_le_one
    simpa [farU] using this
  · rw [le_div_iff₀ F.b0_pos]
    rw [abs_mul, abs_of_pos hb] at f1
    have := mul_le_mul_of_nonneg_left B.b_low (mul_nonneg hu.le (abs_nonneg yp1))
    linarith

lemma At.running_cross (h1 : 1 < N.low) (da db : ℝ) :
    |-(C.cum s a b p * ((da + db * yp) * (b * yp1) + db * yp1))| ≤ N.crossRunningA * |da| + N.crossRunningB * |db| := by
  obtain ⟨f1, f2, -, f4⟩ := B.firsts F hs h1
  have hu := B.cum_pos F hs
  set u := C.cum s a b p
  rw [abs_neg, show u * ((da + db * yp) * (b * yp1) + db * yp1) = u * (b * yp1) * da + (u * (b * yp1) * yp + u * yp1) * db by ring]
  unfold crossRunningA crossRunningB
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [abs_mul, abs_mul, abs_of_pos hu]; exact mul_le_mul_of_nonneg_right f1 (abs_nonneg _)
  · rw [abs_mul]
    refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
    have e1 : |u * (b * yp1) * yp| ≤ N.farFirst := by rw [abs_mul, abs_mul u, abs_of_pos hu]; exact f2
    have e2 : |u * yp1| ≤ N.first / N.b0 := by rw [abs_mul, abs_of_pos hu]; exact f4
    linarith [abs_add_le (u * (b * yp1) * yp) (u * yp1)]

end PassNumbers

end Surpyval

namespace Surpyval

open Passing

namespace PassNumbers

variable {N : PassNumbers} {x1 : ℝ} {C : PassChart x1} {p s0 m s a b : ℝ} {rows : List OffsetRow}

local notation "yp" => C.y s p
local notation "yp1" => deriv (fun s => C.y s p) s
local notation "yp2" => deriv (deriv fun s => C.y s p) s
local notation "yq" q => C.y s q
local notation "yq1" q => deriv (fun s => C.y s q) s
local notation "yq2" q => deriv (deriv fun s => C.y s q) s

/-- What is known of an interval that starts at `p` and ends at `q`, at a point. -/
lemma At.interval (B : N.At C p rows s a b) (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m) {row : OffsetRow} (hrow : row ∈ rows) {q : ℝ} (e : row.seen = .failedBetween p q)
    (hpq : p < q)
    (gap : N.u < N.V0 q) :
    C.cum s a b p < C.cum s a b q ∧ 0 < gapRate (C.cum s a b q - C.cum s a b p) ∧ gapRate (C.cum s a b q - C.cum s a b p) ≤ N.j q ∧
      gapRate (C.cum s a b q - C.cum s a b p) * C.cum s a b p ≤ N.more q ∧
      gapRate (C.cum s a b q - C.cum s a b p) * (1 + gapRate (C.cum s a b q - C.cum s a b p)) * C.cum s a b q * (1 + C.cum s a b q * (1 +
          2 * gapRate (C.cum s a b q - C.cum s a b p))) ≤ N.rest q := by
  obtain ⟨h0, h1, -⟩ := B.later row hrow q e
  have hu := B.cum_pos F hs
  have hU := B.cum_le F hs
  have lt := C.cum_lt (a := a) (F.in_dom hs) (B.b_pos F) hpq ((F.ahead s hs).1.trans (C.w_lt s (F.in_dom hs) p q hpq))
  have j0 := gapRate_pos (sub_pos.mpr lt)
  have j1 : gapRate (C.cum s a b q - C.cum s a b p) ≤ N.j q := gapRate_anti (sub_pos.mpr gap) (by linarith)
  have hV := hu.trans lt
  refine ⟨lt, j0, j1, ?_, ?_⟩
  · unfold more; rw [mul_comm N.u]; exact mul_le_mul j1 hU hu.le (j0.le.trans j1)
  · unfold rest
    set j := gapRate (C.cum s a b q - C.cum s a b p)
    have J0 := j0.trans_le j1
    have V0 := hV.trans_le h1
    gcongr

lemma At.interval_level (B : N.At C p rows s a b) (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m) {row : OffsetRow} (hrow : row ∈ rows) {q : ℝ} (e : row.seen = .failedBetween p q)
    (hpq : p < q)
    (gap : N.u < N.V0 q) (h2 : N.high ≤ 2) :
    (0 ≤ N.upInterval q → N.main * N.upInterval q ≤ pairBend (C.cum s a b p) (C.cum s a b q) (b * yp1) (b * yq1 q) (b * yp2) (b * yq2 q)) ∧
    (0 ≤ N.downInterval q → pairBend (C.cum s a b p) (C.cum s a b q) (b * yp1) (b * yq1 q) (b * yp2) (b * yq2 q) ≤ -(N.main * N.downInterval q)) := by
  obtain ⟨lt, j0, j1, jm, jr⟩ := B.interval F hs hrow e hpq gap
  obtain ⟨-, hV1, -, hY1, hY2⟩ := B.later row hrow q e
  obtain ⟨V, l, r, M, v0, v1⟩ := F.moves s hs
  obtain ⟨w1, w2⟩ := F.ahead s hs
  have hu := B.cum_pos F hs
  have hU := B.cum_le F hs
  have hb := B.b_pos F
  have g0 := B.beta_pos F hs
  have g1 := B.beta_low F hs
  have hX : 0 < V / C.w s p := div_pos M.speed w1
  have hV0 := hu.trans lt
  have k := B.main_le F hs v0 h2
  have hm := F.main_pos
  have hz1 : |b * yq1 q| ≤ N.Y1 q := by rw [abs_mul, abs_of_pos hb]; exact hY1
  have hz2 : |b * yq2 q| ≤ N.Y2 q := by rw [abs_mul, abs_of_pos hb]; exact hY2
  have Y10 := (abs_nonneg _).trans hz1
  have Y20 := (abs_nonneg _).trans hz2
  obtain ⟨ε, e1, -, e3⟩ := pair_bend hu lt g0 hX M.l_nonneg M.l_one M.l_le M.r_le hz1 hz2
  have es : b * yp1 = -(b * C.c s * (V / C.w s p) * (1 - l)) := by rw [M.slope]; ring
  have eb : b * yp2 = b * C.c s * (V / C.w s p) ^ 2 * (-1 + r) := by rw [M.bend]; ring
  rw [es, eb, e1]
  have jn : 1 + gapRate (C.cum s a b q - C.cum s a b p) * C.cum s a b p ≤ 1 + N.more q := by linarith
  have j1' : 1 ≤ 1 + gapRate (C.cum s a b q - C.cum s a b p) * C.cum s a b p := by have := mul_pos j0 hu; linarith
  obtain ⟨b1, b2⟩ := B.bracket F hs M j1' jn
  -- what is beside the bracket
  have ex : 1 / (V / C.w s p) ≤ N.W / N.v0 := by
    rw [one_div_div]; exact div_le_div₀ (w1.le.trans w2) w2 F.v0_pos v0
  have hlam := F.lam_nonneg
  have hl := F.low_pos
  have J0 := j0.trans_le j1
  have ε1 : |ε| ≤ N.less q := by
    refine e3.trans ?_
    unfold less
    have V10 := hV0.trans_le hV1
    have W0 := F.W_pos hs
    have v00 := F.v0_pos
    have a1 : gapRate (C.cum s a b q - C.cum s a b p) * C.cum s a b q ≤ N.V1 q * N.j q := by rw [mul_comm (N.V1 q)]; gcongr
    have a2 : (1 / (V / C.w s p)) ^ 2 / (b * C.c s) ≤ (N.W / N.v0) ^ 2 / N.low := by gcongr
    have r0 : 0 ≤ gapRate (C.cum s a b q - C.cum s a b p) * (1 + gapRate (C.cum s a b q - C.cum s a b p)) * C.cum s a b q *
        (1 + C.cum s a b q * (1 + 2 * gapRate (C.cum s a b q - C.cum s a b p))) := by positivity
    refine add_le_add ?_ (mul_le_mul a2 (add_le_add le_rfl (mul_le_mul_of_nonneg_right jr (sq_nonneg _))) (add_nonneg Y20 (mul_nonneg r0 (sq_nonneg _))) (by positivity))
    gcongr
  have ε2 := abs_le.mp ε1
  set u := C.cum s a b p
  set v := C.cum s a b q
  set j := gapRate (v - u) with hj
  set Q := 1 - b * C.c s * (1 + j * u) - ((1 + j * u) * (b * C.c s) * ((1 - l) ^ 2 - 1) + r) with hQ
  have k' : N.main ≤ (1 + j) * u * (b * C.c s) * (V / C.w s p) ^ 2 := by
    have : 0 ≤ j * (u * (b * C.c s) * (V / C.w s p) ^ 2) := by positivity
    linarith
  constructor
  · intro h
    exact mul_le_mul k' (by unfold upInterval; linarith) h (hm.le.trans k')
  · intro h
    have := mul_le_mul k' (show N.downInterval q ≤ -(Q + ε) by unfold downInterval; linarith) h (hm.le.trans k')
    linarith

lemma At.interval_cross (B : N.At C p rows s a b) (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m) {row : OffsetRow} (hrow : row ∈ rows) {q : ℝ} (e : row.seen = .failedBetween p q)
    (hpq : p < q)
    (gap : N.u < N.V0 q) (h1 : 1 < N.low) (da db : ℝ) :
    |pairCross (C.cum s a b p) (C.cum s a b q) (b * yp1) (b * yq1 q) yp (yq q) yp1 (yq1 q) da db| ≤ N.crossIntervalA q * |da| + N.crossIntervalB q * |db| := by
  obtain ⟨lt, j0, j1, jm, jr⟩ := B.interval F hs hrow e hpq gap
  obtain ⟨-, hV1, hY, hY1, -⟩ := B.later row hrow q e
  obtain ⟨f1, f2, f3, f4⟩ := B.firsts F hs h1
  have hb := B.b_pos F
  have hz1 : |b * yq1 q| ≤ N.Y1 q := by rw [abs_mul, abs_of_pos hb]; exact hY1
  have hz3 : |yq1 q| ≤ N.Y1 q / N.b0 := by
    rw [le_div_iff₀ F.b0_pos]
    have := mul_le_mul_of_nonneg_left B.b_low (abs_nonneg (yq1 q))
    linarith
  have := pairCross_le da db (B.cum_pos F hs) lt (B.cum_le F hs) j1 jm hV1 jr f1 f2 f3 f4 hz1 hY hz3
  refine this.trans (le_of_eq ?_)
  unfold crossIntervalA crossIntervalB; ring

lemma At.interval_across (B : N.At C p rows s a b) (F : N.Fits C p s0 m) (hs : s ∈ Ico s0 m) {row : OffsetRow} (hrow : row ∈ rows) {q : ℝ} (e : row.seen = .failedBetween p q)
    (hpq : p < q)
    (gap : N.u < N.V0 q) (da db : ℝ) :
    bendXX (C.cum s a b p) (C.cum s a b q) * (da + db * yp) ^ 2 + 2 * bendXZ (C.cum s a b p) (C.cum s a b q) * (da + db * yp) * (da + db * yq q) +
      bendZZ (C.cum s a b p) (C.cum s a b q) * (da + db * yq q) ^ 2 ≤ N.u * (1 + (1 + N.j q)) * (|da| + |db| * N.Y q) ^ 2 := by
  obtain ⟨lt, j0, j1, -, -⟩ := B.interval F hs hrow e hpq gap
  obtain ⟨-, -, hY, -, -⟩ := B.later row hrow q e
  have hu := B.cum_pos F hs
  have hU := B.cum_le F hs
  refine (pair_level hu lt).trans ?_
  have a1 : |da + db * yq q| ≤ |da| + |db| * N.Y q := (abs_add_le _ _).trans (add_le_add le_rfl (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left hY (abs_nonneg _)))
  have a2 : (da + db * yq q) ^ 2 ≤ (|da| + |db| * N.Y q) ^ 2 := by rw [← sq_abs (da + db * yq q)]; exact pow_le_pow_left₀ (abs_nonneg _) a1 2
  have a3 : (1 + gapRate (C.cum s a b q - C.cum s a b p)) * C.cum s a b p ≤ N.u * (1 + (1 + N.j q)) := by
    rw [mul_comm]
    exact mul_le_mul hU (by linarith) (by linarith) (hu.le.trans hU)
  exact mul_le_mul a3 a2 (sq_nonneg _) (mul_nonneg (hu.le.trans hU) (by linarith))

end PassNumbers

end Surpyval

namespace Surpyval

open Passing

/-! ## The rows beyond the age, and what the passed units add -/

/-- The row as it is once the offset is past the age `p`: a unit last seen running at `p` is gone, and one found failed between `p` and a later age is one found failed by that.
-/
noncomputable def OffsetRow.beyondAge (p : ℝ) (row : OffsetRow) : Option OffsetRow :=
  match row.seen with
  | .running t => if t = p then none else some row
  | .failedBetween t q => if t = p then some { row with seen := .failedBy q } else some row
  | _ => some row

/-- The rows as they are once the offset is past the age `p`: `L_0` of the page is their log-likelihood. -/
noncomputable def rowsBeyond (p : ℝ) (rows : List OffsetRow) : List OffsetRow := rows.filterMap (OffsetRow.beyondAge p)

/-- A number for each unit that the offset passes at `p`: `f` for one last seen running then, `g q` for one found failed between `p` and `q`. -/
noncomputable def OffsetRow.atAge (p f : ℝ) (g : ℝ → ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .running t => if t = p then row.n * f else 0
  | .failedBetween t q => if t = p then row.n * g q else 0
  | _ => 0

/-- Its sum over the units. -/
noncomputable def sumAtAge (rows : List OffsetRow) (p f : ℝ) (g : ℝ → ℝ) : ℝ := (rows.map (OffsetRow.atAge p f g)).sum

section Sums

variable {rows : List OffsetRow} {p : ℝ}

lemma sumAtAge_le {f f' : ℝ} {g g' : ℝ → ℝ} (hn : ∀ row ∈ rows, 0 < row.n) (h1 : ∀ row ∈ rows, row.seen = .running p → f ≤ f')
    (h2 : ∀ row ∈ rows, ∀ q, row.seen = .failedBetween p q → g q ≤ g' q) : sumAtAge rows p f g ≤ sumAtAge rows p f' g' := by
  refine List.sum_le_sum fun row hrow => ?_
  have a1 := h1 row hrow
  have a2 := h2 row hrow
  have a3 := (hn row hrow).le
  unfold OffsetRow.atAge
  split
  · next t e => split_ifs with h
                · exact mul_le_mul_of_nonneg_left (a1 (by rw [e, h])) a3
                · exact le_rfl
  · next t q e => split_ifs with h
                  · exact mul_le_mul_of_nonneg_left (a2 q (by rw [e, h])) a3
                  · exact le_rfl
  · exact le_rfl

lemma sumAtAge_congr {f f' : ℝ} {g g' : ℝ → ℝ} (h1 : ∀ row ∈ rows, row.seen = .running p → f = f')
    (h2 : ∀ row ∈ rows, ∀ q, row.seen = .failedBetween p q → g q = g' q) : sumAtAge rows p f g = sumAtAge rows p f' g' := by
  unfold sumAtAge
  congr 1
  refine List.map_congr_left fun row hrow => ?_
  have a1 := h1 row hrow
  have a2 := h2 row hrow
  unfold OffsetRow.atAge
  split
  · next t e => split_ifs with h
                · rw [a1 (by rw [e, h])]
                · rfl
  · next t q e => split_ifs with h
                  · rw [a2 q (by rw [e, h])]
                  · rfl
  · rfl

lemma sumAtAge_add (f f' : ℝ) (g g' : ℝ → ℝ) : sumAtAge rows p (f + f') (fun q => g q + g' q) = sumAtAge rows p f g + sumAtAge rows p f' g' := by
  unfold sumAtAge
  rw [← List.sum_map_add]
  congr 1
  refine List.map_congr_left fun row _ => ?_
  unfold OffsetRow.atAge
  split <;> first | (split_ifs <;> ring) | ring

lemma sumAtAge_mul (k f : ℝ) (g : ℝ → ℝ) : sumAtAge rows p (k * f) (fun q => k * g q) = k * sumAtAge rows p f g := by
  unfold sumAtAge
  rw [← List.sum_map_mul_left]
  congr 1
  refine List.map_congr_left fun row _ => ?_
  unfold OffsetRow.atAge
  split <;> first | (split_ifs <;> ring) | ring

lemma sumAtAge_zero : sumAtAge rows p 0 (fun _ => 0) = 0 := by
  unfold sumAtAge
  refine List.sum_eq_zero fun x hx => ?_
  obtain ⟨row, -, rfl⟩ := List.mem_map.mp hx
  unfold OffsetRow.atAge
  split <;> first | (split_ifs <;> ring) | rfl

/-- A path's sum has the derivatives of the parts. -/
lemma sumAtAge_twice {f f1 : ℝ → ℝ} {f2 t : ℝ} {g g1 : ℝ → ℝ → ℝ} {g2 : ℝ → ℝ} (h1 : (∃ row ∈ rows, row.seen = .running p) → Twice f f1 f2 t)
    (h2 : ∀ row ∈ rows, ∀ q, row.seen = .failedBetween p q → Twice (g q) (g1 q) (g2 q) t) :
    Twice (fun r => sumAtAge rows p (f r) fun q => g q r) (fun r => sumAtAge rows p (f1 r) fun q => g1 q r) (sumAtAge rows p f2 g2) t := by
  unfold sumAtAge
  induction rows with
  | nil => simpa using Twice.const (x := t) 0
  | cons row rows ih =>
    simp only [List.map_cons, List.sum_cons]
    refine Twice.add ?_ (ih (fun ⟨r, hr, e⟩ => h1 ⟨r, List.mem_cons_of_mem _ hr, e⟩) fun r hr => h2 r (List.mem_cons_of_mem _ hr))
    have a1 : row.seen = .running p → Twice f f1 f2 t := fun e => h1 ⟨row, List.mem_cons_self, e⟩
    have a2 := h2 row List.mem_cons_self
    obtain ⟨seen, l, r, n⟩ := row
    unfold OffsetRow.atAge
    cases seen with
    | failedAt x => exact Twice.const 0
    | failedBy x => exact Twice.const 0
    | running x =>
      simp only
      split_ifs with h
      · subst h; exact (a1 rfl).const_mul n
      · exact Twice.const 0
    | failedBetween x q =>
      simp only
      split_ifs with h
      · subst h; exact (a2 q rfl).const_mul n
      · exact Twice.const 0

/-- If some unit is passed, a sum of numbers above 0 is above 0. -/
lemma sumAtAge_pos {f : ℝ} {g : ℝ → ℝ} (hn : ∀ row ∈ rows, 0 < row.n) (some : ∃ row ∈ rows, row.seen = .running p ∨ ∃ q, row.seen = .failedBetween p q)
    (h1 : 0 < f) (h2 : ∀ q, 0 < g q) : 0 < sumAtAge rows p f g := by
  have nn : ∀ row ∈ rows, 0 ≤ row.atAge p f g := fun row hrow => by
    have := hn row hrow
    unfold OffsetRow.atAge
    split
    · split_ifs <;> positivity
    · next q e => split_ifs
                  · exact mul_nonneg this.le (h2 _).le
                  · exact le_rfl
    · exact le_rfl
  obtain ⟨row, hrow, h⟩ := some
  have pos : 0 < row.atAge p f g := by
    have := hn row hrow
    unfold OffsetRow.atAge
    rcases h with e | ⟨q, e⟩ <;> rw [e] <;> simp only [ite_true]
    · positivity
    · exact mul_pos this (h2 q)
  unfold sumAtAge
  refine pos.trans_le ?_
  exact List.single_le_sum (fun x hx => by obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hx; exact nn r hr) _ (List.mem_map_of_mem hrow)

end Sums

namespace PassChart

variable {x1 : ℝ} (C : PassChart x1) {rows : List OffsetRow} {p : ℝ}

/-- What the units that the offset passes at `p` add before the passing: `X = L - L_0` of the page. -/
noncomputable def passed (rows : List OffsetRow) (p s a b : ℝ) : ℝ := sumAtAge rows p (-C.cum s a b p) fun q => pairPart (C.cum s a b p) (C.cum s a b q)

/-- On units watched from the start the likelihood is that of the rows as they are beyond `p` and what the units that the offset passes at `p` add. -/
lemma logLik_split (start : ∀ row ∈ rows, row.l = ⊥) (s a b : ℝ) : C.logLik rows s a b = C.logLik (rowsBeyond p rows) s a b + C.passed rows p s a b := by
  unfold logLik passed sumAtAge rowsBeyond
  induction rows with
  | nil => simp
  | cons row rows ih =>
    have h := ih fun r hr => start r (List.mem_cons_of_mem _ hr)
    have hl := start row List.mem_cons_self
    obtain ⟨seen, l, r, n⟩ := row
    obtain rfl : l = ⊥ := hl
    rw [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons, h, List.filterMap_cons]
    cases seen with
    | failedAt x => simp only [OffsetRow.beyondAge, OffsetRow.atAge, List.map_cons, List.sum_cons]; ring
    | failedBy x => simp only [OffsetRow.beyondAge, OffsetRow.atAge, List.map_cons, List.sum_cons]; ring
    | running x =>
      simp only [OffsetRow.beyondAge, OffsetRow.atAge]
      split_ifs with h
      · subst h; simp only [running_adds]; ring
      · simp only [List.map_cons, List.sum_cons]; ring
    | failedBetween x q =>
      simp only [OffsetRow.beyondAge, OffsetRow.atAge]
      split_ifs with h
      · subst h; simp only [List.map_cons, List.sum_cons, interval_adds]; ring
      · simp only [List.map_cons, List.sum_cons]; ring

/-- Beyond the age they add nothing. -/
lemma passed_beyond {s : ℝ} (a b : ℝ) (h : C.w s p ≤ 0) : C.passed rows p s a b = 0 := by
  unfold passed
  rw [← sumAtAge_zero (rows := rows) (p := p)]
  exact sumAtAge_congr (fun _ _ _ => by rw [C.cum_passed h, neg_zero]) fun _ _ q _ => by rw [C.cum_passed h, pairPart_zero]

/-- The profile of the chart: at each coordinate the highest log-likelihood over `a` and `b > 0`. -/
noncomputable def profile (rows : List OffsetRow) (s : ℝ) : ℝ := sSup {y | ∃ a b, 0 < b ∧ y = C.logLik rows s a b}

/-- `(a, b)` is the best at the coordinate `s`. -/
def IsBest (rows : List OffsetRow) (s a b : ℝ) : Prop := 0 < b ∧ ∀ a' b', 0 < b' → C.logLik rows s a' b' ≤ C.logLik rows s a b

variable {C}

lemma IsBest.top {s a b : ℝ} (h : C.IsBest rows s a b) : C.profile rows s = C.logLik rows s a b := by
  have up : ∀ y ∈ {y | ∃ a b, 0 < b ∧ y = C.logLik rows s a b}, y ≤ C.logLik rows s a b := by
    rintro y ⟨a', b', hb, rfl⟩; exact h.2 a' b' hb
  exact le_antisymm (csSup_le ⟨_, a, b, h.1, rfl⟩ up) (le_csSup ⟨_, up⟩ ⟨a, b, h.1, rfl⟩)

lemma IsBest.le {s a b a' b' : ℝ} (h : C.IsBest rows s a b) (hb : 0 < b') : C.logLik rows s a' b' ≤ C.profile rows s := by rw [h.top]; exact h.2 a' b' hb

end PassChart

end Surpyval

namespace Surpyval

open Passing

lemma Passing.Twice.own {f f1 : ℝ → ℝ} {c x : ℝ} (h : Twice f f1 c x) : Twice f (deriv f) c x := by
  refine ⟨by filter_upwards [h.1] with y hy using hy.differentiableAt.hasDerivAt, h.2.congr_of_eventuallyEq ?_⟩
  filter_upwards [h.1] with y hy using hy.deriv

section Beyond

variable {rows : List OffsetRow} {x1 p : ℝ}

lemma mem_beyond {r : OffsetRow} (h : r ∈ rowsBeyond p rows) : ∃ row ∈ rows, row.beyondAge p = some r := List.mem_filterMap.mp h

/-- The rows beyond the age are of the same kind. -/
lemma beyond_data (H : OffsetData rows x1) : OffsetData (rowsBeyond p rows) x1 := by
  have key : ∀ r ∈ rowsBeyond p rows, r.Legal ∧ r.r = ⊤ ∧ (x1 : WithTop ℝ) ≤ r.knownBy := fun r hr => by
    obtain ⟨row, hrow, e⟩ := mem_beyond hr
    have h1 := H.legal row hrow
    have h2 := H.noEnd row hrow
    have h3 := H.first row hrow
    unfold OffsetRow.beyondAge at e
    split at e
    · split_ifs at e
      obtain rfl := Option.some.inj e; exact ⟨h1, h2, h3⟩
    · next t q e' =>
      split_ifs at e
      · obtain rfl := Option.some.inj e
        obtain ⟨n, h1⟩ := h1
        rw [e'] at h1
        refine ⟨⟨n, ?_⟩, h2, ?_⟩
        · exact ⟨h1.1.trans_lt (WithBot.coe_lt_coe.mpr h1.2.1), h1.2.2⟩
        · unfold OffsetRow.knownBy at h3 ⊢; rw [e'] at h3; exact h3
      · obtain rfl := Option.some.inj e; exact ⟨h1, h2, h3⟩
    · obtain rfl := Option.some.inj e; exact ⟨h1, h2, h3⟩
  exact ⟨fun r hr => (key r hr).1, fun r hr => (key r hr).2.1, fun r hr => (key r hr).2.2⟩

lemma beyond_start (start : ∀ row ∈ rows, row.l = ⊥) : ∀ r ∈ rowsBeyond p rows, r.l = ⊥ := fun r hr => by
  obtain ⟨row, hrow, e⟩ := mem_beyond hr
  have h := start row hrow
  unfold OffsetRow.beyondAge at e
  split at e
  · split_ifs at e
    obtain rfl := Option.some.inj e; exact h
  · split_ifs at e
    · obtain rfl := Option.some.inj e; exact h
    · obtain rfl := Option.some.inj e; exact h
  · obtain rfl := Option.some.inj e; exact h

/-- The ages at which a unit was last seen running, or an interval starts, are those of the rows without `p`. -/
lemma beyond_ages {r : OffsetRow} (hr : r ∈ rowsBeyond p rows) {t : ℝ} (h : r.seen = .running t ∨ ∃ q, r.seen = .failedBetween t q) :
    t ≠ p ∧ r ∈ rows := by
  obtain ⟨row, hrow, e⟩ := mem_beyond hr
  unfold OffsetRow.beyondAge at e
  split at e
  · next x e' =>
    split_ifs at e with c
    obtain rfl := Option.some.inj e
    rcases h with h | ⟨q, h⟩ <;> rw [e'] at h
    · obtain rfl := Seen.running.inj h; exact ⟨c, hrow⟩
    · exact nomatch h
  · next x q e' =>
    split_ifs at e with c
    · obtain rfl := Option.some.inj e
      rcases h with h | ⟨q, h⟩ <;> exact nomatch h
    · obtain rfl := Option.some.inj e
      rcases h with h | ⟨q, h⟩ <;> rw [e'] at h
      · exact nomatch h
      · obtain ⟨rfl, -⟩ := Seen.failedBetween.inj h; exact ⟨c, hrow⟩
  · next h1 h2 =>
    obtain rfl := Option.some.inj e
    rcases h with h | ⟨q, h⟩
    · exact absurd h (h1 t)
    · exact absurd h (h2 t q)

end Beyond

namespace PassChart

variable {x1 : ℝ} {C : PassChart x1} {rows : List OffsetRow} {p s a b : ℝ}

/-- About `s` the offset passes no age at which a unit was last seen running or an interval starts. -/
def Quiet (C : PassChart x1) (rows : List OffsetRow) (s : ℝ) : Prop :=
  ∀ row ∈ rows, ∀ t, (row.seen = .running t ∨ ∃ q, row.seen = .failedBetween t q) → 0 < C.w s t ∨ ∀ᶠ r in 𝓝 s, C.w r t ≤ 0

lemma cum_smooth {t : ℝ} (hs : s ∈ C.dom) (h : 0 < C.w s t ∨ ∀ᶠ r in 𝓝 s, C.w r t ≤ 0) : ContDiffAt ℝ 2 (fun q : ℝ × ℝ × ℝ => C.cum q.1 q.2.1 q.2.2 t) (s, a, b) := by
  have c1 : Tendsto (fun q : ℝ × ℝ × ℝ => q.1) (𝓝 (s, a, b)) (𝓝 s) := continuousAt_fst
  rcases h with h | h
  · have e : (fun q : ℝ × ℝ × ℝ => C.cum q.1 q.2.1 q.2.2 t) =ᶠ[𝓝 (s, a, b)] fun q => exp (q.2.1 + q.2.2 * C.y q.1 t) := by
      filter_upwards [c1.eventually ((C.w_smooth t s hs).continuousAt.eventually (lt_mem_nhds h))] with q hq using C.cum_ahead hq
    refine ContDiffAt.congr_of_eventuallyEq ?_ e
    have y : ContDiffAt ℝ 2 (fun q : ℝ × ℝ × ℝ => C.y q.1 t) (s, a, b) := ContDiffAt.comp (g := fun s => C.y s t) (s, a, b) (C.y_smooth hs h) contDiffAt_fst
    exact ((contDiffAt_fst.comp _ contDiffAt_snd).add ((contDiffAt_snd.comp _ contDiffAt_snd).mul y)).exp
  · have e : (fun q : ℝ × ℝ × ℝ => C.cum q.1 q.2.1 q.2.2 t) =ᶠ[𝓝 (s, a, b)] fun _ => 0 := by
      filter_upwards [c1.eventually h] with q hq using C.cum_passed hq
    exact contDiffAt_const.congr_of_eventuallyEq e

/-- The likelihood is smooth where the offset passes no age. -/
lemma logLik_smooth (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (hs : s ∈ C.dom) (hb : 0 < b) (quiet : C.Quiet rows s) :
    ContDiffAt ℝ 2 (fun q : ℝ × ℝ × ℝ => C.logLik rows q.1 q.2.1 q.2.2) (s, a, b) := by
  unfold logLik
  suffices h : ∀ row ∈ rows, ContDiffAt ℝ 2 (fun q : ℝ × ℝ × ℝ => row.value (C.haz q.1 q.2.1 q.2.2) (since (C.cum q.1 q.2.1 q.2.2) row.l)) (s, a, b) by
    clear H start quiet
    induction rows with
    | nil => simpa using contDiffAt_const
    | cons row rows ih =>
      simp only [List.map_cons, List.sum_cons]
      exact (h row List.mem_cons_self).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))
  intro row hrow
  have q1 := quiet row hrow
  have hl := start row hrow
  have fst := H.first row hrow
  have leg := (H.legal row hrow).2
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : l = ⊥ := hl
  have w1 : ∀ t, x1 ≤ t → 0 < C.w s t := C.ahead s hs
  have pos : ∀ t, x1 ≤ t → 0 < C.cum s a b t := fun t ht => by rw [C.cum_ahead (w1 t ht)]; exact exp_pos _
  cases seen with
  | failedAt x =>
    have hx : x1 ≤ x := WithTop.coe_le_coe.mp fst
    simp only [OffsetRow.value, since, entryHaz, sub_zero, haz]
    refine contDiffAt_const.mul (ContDiffAt.sub ?_ (cum_smooth hs (.inl (w1 x hx))))
    have y : ContDiffAt ℝ 2 (fun q : ℝ × ℝ × ℝ => C.y q.1 x) (s, a, b) := ContDiffAt.comp (g := fun s => C.y s x) (s, a, b) (C.y_smooth hs (w1 x hx)) contDiffAt_fst
    have o : ContDiffAt ℝ 2 (fun q : ℝ × ℝ × ℝ => C.own q.1 x) (s, a, b) := ContDiffAt.comp (g := fun s => C.own s x) (s, a, b) (C.own_smooth x s hs (w1 x hx)) contDiffAt_fst
    have b1 : ContDiffAt ℝ 2 (fun q : ℝ × ℝ × ℝ => q.2.2) (s, a, b) := contDiffAt_snd.comp _ contDiffAt_snd
    exact (((contDiffAt_fst.comp _ contDiffAt_snd).add (b1.log hb.ne')).add (b1.mul y)).sub o
  | running x =>
    simp only [OffsetRow.value, since, entryHaz, sub_zero]
    exact contDiffAt_const.mul (cum_smooth hs (q1 x (.inl rfl))).neg
  | failedBy x =>
    have hx : x1 ≤ x := WithTop.coe_le_coe.mp fst
    simp only [OffsetRow.value, since, entryHaz, sub_zero]
    refine contDiffAt_const.mul (ContDiffAt.log (contDiffAt_const.sub (cum_smooth hs (.inl (w1 x hx))).neg.exp) ?_)
    have : exp (-C.cum s a b x) < 1 := exp_lt_one_iff.mpr (by linarith [pos x hx])
    exact (by linarith : 0 < 1 - exp (-C.cum s a b x)).ne'
  | failedBetween x q =>
    have hx : x1 ≤ q := WithTop.coe_le_coe.mp fst
    simp only [OffsetRow.value, since, entryHaz, sub_zero]
    refine contDiffAt_const.mul (ContDiffAt.log ((cum_smooth hs (q1 x (.inr ⟨q, rfl⟩))).neg.exp.sub (cum_smooth hs (.inl (w1 q hx))).neg.exp) ?_)
    have := exp_lt_exp.mpr (neg_lt_neg (C.cum_lt (a := a) hs hb leg.2.1 (w1 q hx)))
    exact (by linarith : 0 < exp (-C.cum s a b x) - exp (-C.cum s a b q)).ne'

lemma line_smooth {f : ℝ × ℝ × ℝ → ℝ} {δ da db r : ℝ} (h : ContDiffAt ℝ 2 f (s + r * δ, a + r * da, b + r * db)) :
    ContDiffAt ℝ 2 (fun r => f (s + r * δ, a + r * da, b + r * db)) r :=
  ContDiffAt.comp (g := f) (f := fun r : ℝ => (s + r * δ, a + r * da, b + r * db)) r h (by fun_prop)

/-- What the passed units add, along a line: its second derivative. -/
lemma passed_twice (H : OffsetData rows x1) (hs : s ∈ C.dom) (hw : 0 < C.w s p) (hb : 0 < b) (δ da db : ℝ) :
    ∃ f1, Twice (fun r => C.passed rows p (s + r * δ) (a + r * da) (b + r * db)) f1
      (sumAtAge rows p (-(C.cum s a b p * ((da + db * C.y s p + b * deriv (fun s => C.y s p) s * δ) ^ 2 + (2 * db * deriv (fun s => C.y s p) s * δ +
          b * deriv (deriv fun s => C.y s p) s * δ ^ 2)))) fun q =>
        pairBend (C.cum s a b p) (C.cum s a b q) (da + db * C.y s p + b * deriv (fun s => C.y s p) s * δ) (da + db * C.y s q + b * deriv (fun s => C.y s q) s * δ)
          (2 * db * deriv (fun s => C.y s p) s * δ + b * deriv (deriv fun s => C.y s p) s * δ ^ 2)
              (2 * db * deriv (fun s => C.y s q) s * δ + b * deriv (deriv fun s => C.y s q) s * δ ^ 2)) 0 := by
  have lp : ∀ {t : ℝ}, 0 < C.w s t → Twice (fun r => a + r * da + (b + r * db) * C.y (s + r * δ) t)
      (fun r => da + db * C.y (s + r * δ) t + (b + r * db) * (deriv (fun s => C.y s t) (s + r * δ) * δ))
      (2 * db * deriv (fun s => C.y s t) s * δ + b * deriv (deriv fun s => C.y s t) s * δ ^ 2) 0 := fun {t} ht =>
    (line_path (Twice.of_smooth (C.y_smooth hs ht)) a b δ da db).congr' (by ring)
  have e0 : s + 0 * δ = s := by ring
  have P := lp hw
  have near : ∀ {t : ℝ}, 0 < C.w s t → (fun r => C.cum (s + r * δ) (a + r * da) (b + r * db) t) =ᶠ[𝓝 0] fun r => exp (a + r * da + (b + r * db) * C.y (s + r * δ) t) :=
      fun {t} ht => by
    filter_upwards [(C.w_path (t := t) hs δ).eventually (lt_mem_nhds ht)] with r hr using C.cum_ahead hr
  have R := (P.run.congr (g := fun r => -C.cum (s + r * δ) (a + r * da) (b + r * db) p) (by filter_upwards [near hw] with r hr; rw [hr])).congr'
    (d := -(C.cum s a b p * ((da + db * C.y s p + b * deriv (fun s => C.y s p) s * δ) ^ 2 + (2 * db * deriv (fun s => C.y s p) s * δ +
        b * deriv (deriv fun s => C.y s p) s * δ ^ 2))))
    (by simp only [zero_mul, add_zero, C.cum_ahead hw]; ring)
  refine ⟨_, sumAtAge_twice (fun _ => R.own) (g1 := fun q => deriv fun r => pairPart (C.cum (s + r * δ) (a + r * da) (b + r * db) p) (C.cum (s + r * δ) (a + r * da)
      (b + r * db) q))
    fun row hrow q e => ?_⟩
  have leg := (H.legal row hrow).2
  have fst := H.first row hrow
  rw [e] at leg
  unfold OffsetRow.knownBy at fst; rw [e] at fst
  have hq : x1 ≤ q := WithTop.coe_le_coe.mp fst
  have hwq := C.ahead s hs q hq
  have lt : a + 0 * da + (b + 0 * db) * C.y (s + 0 * δ) p < a + 0 * da + (b + 0 * db) * C.y (s + 0 * δ) q := by
    have := mul_lt_mul_of_pos_left (C.y_lt hs hw leg.2.1) hb
    simp only [zero_mul, add_zero]; linarith
  have Q := (P.pair (lp hwq) lt).congr (g := fun r => pairPart (C.cum (s + r * δ) (a + r * da) (b + r * db) p) (C.cum (s + r * δ) (a + r * da) (b + r * db) q))
    (by filter_upwards [near hw, near hwq] with r h1 h2; rw [h1, h2])
  refine Q.own.congr' ?_
  unfold pairBend; simp only [zero_mul, add_zero, C.cum_ahead hw, C.cum_ahead hwq]; ring

end PassChart

end Surpyval

namespace Surpyval

open Passing

lemma Passing.Twice.shift {f f1 : ℝ → ℝ} {c s : ℝ} (h : Twice (fun r => f (s + r)) f1 c 0) : Twice f (fun y => f1 (y - s)) c s := by
  have m : ∀ y, HasDerivAt (fun y : ℝ => y - s) 1 y := fun y => (hasDerivAt_id y).sub_const s
  have t : Tendsto (fun y : ℝ => y - s) (𝓝 s) (𝓝 0) := by simpa using (m s).continuousAt.tendsto
  have e : (fun y => f (s + (y - s))) = f := by funext y; rw [add_sub_cancel]
  constructor
  · filter_upwards [t.eventually h.1] with y hy
    have := HasDerivAt.comp y hy (m y)
    simp only [Function.comp_def, e, mul_one] at this
    exact this
  · exact HasDerivAt.comp_sub_const s s (by rw [sub_self]; exact h.2)

namespace PassChart

variable {x1 : ℝ} {C : PassChart x1} {rows : List OffsetRow} {p s a b : ℝ}

/-- The likelihood is continuous in the three numbers, at a passing too. -/
lemma logLik_continuous (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (hs : s ∈ C.dom) (hb : 0 < b) :
    ContinuousAt (fun q : ℝ × ℝ × ℝ => C.logLik rows q.1 q.2.1 q.2.2) (s, a, b) := by
  unfold logLik
  refine tendsto_list_sum rows fun row hrow => ?_
  have hl := start row hrow
  have fst := H.first row hrow
  have leg := (H.legal row hrow).2
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : l = ⊥ := hl
  have w1 : ∀ t, x1 ≤ t → 0 < C.w s t := C.ahead s hs
  have pos : ∀ t, x1 ≤ t → 0 < C.cum s a b t := fun t ht => by rw [C.cum_ahead (w1 t ht)]; exact exp_pos _
  have cc : ∀ t, ContinuousAt (fun q : ℝ × ℝ × ℝ => C.cum q.1 q.2.1 q.2.2 t) (s, a, b) := C.cum_continuous hs hb
  cases seen with
  | failedAt x =>
    have hx : x1 ≤ x := WithTop.coe_le_coe.mp fst
    simp only [OffsetRow.value, since, entryHaz, sub_zero, haz]
    refine tendsto_const_nhds.mul (Tendsto.sub ?_ (cc x))
    have y : ContinuousAt (fun q : ℝ × ℝ × ℝ => C.y q.1 x) (s, a, b) := ContinuousAt.comp (g := fun s => C.y s x) (C.y_smooth hs (w1 x hx)).continuousAt continuousAt_fst
    have o : ContinuousAt (fun q : ℝ × ℝ × ℝ => C.own q.1 x) (s, a, b) := ContinuousAt.comp (g := fun s => C.own s x)
        (C.own_smooth x s hs (w1 x hx)).continuousAt continuousAt_fst
    have a1 : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.1) (s, a, b) := by fun_prop
    have b1 : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.2) (s, a, b) := by fun_prop
    exact ((a1.add (b1.log hb.ne')).add (b1.mul y)).sub o
  | running x =>
    simp only [OffsetRow.value, since, entryHaz, sub_zero]
    exact tendsto_const_nhds.mul (cc x).neg
  | failedBy x =>
    have hx : x1 ≤ x := WithTop.coe_le_coe.mp fst
    simp only [OffsetRow.value, since, entryHaz, sub_zero]
    refine tendsto_const_nhds.mul (ContinuousAt.log (continuousAt_const.sub (cc x).neg.rexp) ?_)
    have : exp (-C.cum s a b x) < 1 := exp_lt_one_iff.mpr (by linarith [pos x hx])
    exact (by linarith : 0 < 1 - exp (-C.cum s a b x)).ne'
  | failedBetween x q =>
    have hx : x1 ≤ q := WithTop.coe_le_coe.mp fst
    simp only [OffsetRow.value, since, entryHaz, sub_zero]
    refine tendsto_const_nhds.mul (ContinuousAt.log ((cc x).neg.rexp.sub (cc q).neg.rexp) ?_)
    have := exp_lt_exp.mpr (neg_lt_neg (C.cum_lt (a := a) hs hb leg.2.1 (w1 q hx)))
    exact (by linarith : 0 < exp (-C.cum s a b x) - exp (-C.cum s a b q)).ne'

/-- What is known of an interval from `p`: it ends later, and not before `x1`. -/
lemma interval_known (H : OffsetData rows x1) {row : OffsetRow} (hrow : row ∈ rows) {q : ℝ} (e : row.seen = .failedBetween p q) : p < q ∧ x1 ≤ q := by
  have leg := (H.legal row hrow).2
  have fst := H.first row hrow
  rw [e] at leg
  unfold OffsetRow.knownBy at fst; rw [e] at fst
  exact ⟨leg.2.1, WithTop.coe_le_coe.mp fst⟩

/-- From the passing on the likelihood is that of the rows beyond the age, and so is the profile. -/
lemma logLik_beyond (start : ∀ row ∈ rows, row.l = ⊥) (h : C.w s p ≤ 0) (a b : ℝ) : C.logLik rows s a b = C.logLik (rowsBeyond p rows) s a b := by
  rw [C.logLik_split (p := p) start, C.passed_beyond a b h, add_zero]

lemma profile_beyond (start : ∀ row ∈ rows, row.l = ⊥) (h : C.w s p ≤ 0) : C.profile rows s = C.profile (rowsBeyond p rows) s := by
  unfold profile; simp only [logLik_beyond start h]

end PassChart

namespace PassNumbers

variable {N : PassNumbers} {x1 : ℝ} {C : PassChart x1} {rows : List OffsetRow} {p s0 m s a b : ℝ}

lemma Fits.age_low (F : N.Fits C p s0 m) : p < x1 := by
  by_contra h
  have := C.ahead m (F.dom ⟨F.order.le, le_rfl⟩) p (not_lt.mp h)
  rw [F.passed] at this; exact lt_irrefl _ this

/-- The profile is continuous up to the passing. -/
lemma Fits.profile_continuous (F : N.Fits C p s0 m) (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥)
    (best : ∀ s ∈ Icc s0 m, ∃ a b, N.At C p rows s a b ∧ C.IsBest rows s a b) : ContinuousOn (C.profile rows) (Icc s0 m) := by
  refine top_continuous (L := fun s (t : ℝ × ℝ) => C.logLik rows s t.1 t.2) (K := Icc N.a0 N.a1 ×ˢ Icc N.b0 N.b1) (isCompact_Icc.prod isCompact_Icc) ?_ ?_ ?_
  · rintro ⟨s, a, b⟩ ⟨hs, -, hb⟩
    exact (C.logLik_continuous H start (F.dom hs) (F.b0_pos.trans_le hb.1)).continuousWithinAt
  · rintro s hs ⟨a, b⟩ ⟨-, hb⟩
    obtain ⟨a', b', -, h⟩ := best s hs
    exact h.le (F.b0_pos.trans_le hb.1)
  · intro s hs
    obtain ⟨a, b, B, h⟩ := best s hs
    exact ⟨(a, b), ⟨⟨B.a_low, B.a_high⟩, ⟨B.b_low, B.b_high⟩⟩, h.top⟩

/-- The least that the second derivative of what the passed units add is, over `main`, and the least that minus it is. -/
noncomputable def up (N : PassNumbers) (rows : List OffsetRow) (p : ℝ) : ℝ := sumAtAge rows p N.upRunning N.upInterval
noncomputable def down (N : PassNumbers) (rows : List OffsetRow) (p : ℝ) : ℝ := sumAtAge rows p N.downRunning N.downInterval

/-- What is checked of the passed units for shapes below 1: that the later hazards are away from `u`, and that each number that is summed is at least 0. -/
structure Rises (N : PassNumbers) (rows : List OffsetRow) (p : ℝ) : Prop where
  running : ∀ row ∈ rows, row.seen = .running p → 0 ≤ N.upRunning
  interval : ∀ row ∈ rows, ∀ q, row.seen = .failedBetween p q → N.u < N.V0 q ∧ 0 ≤ N.upInterval q

/-- With `(a, b)` held, the second derivative of what they add is at least `main * up`. -/
lemma At.passed_up (B : N.At C p rows s a b) (F : N.Fits C p s0 m) (H : OffsetData rows x1) (hs : s ∈ Ico s0 m) (R : N.Rises rows p) (h2 : N.high ≤ 2) :
    ∃ f1 c, Twice (fun s => C.passed rows p s a b) f1 c s ∧ N.main * N.up rows p ≤ c := by
  obtain ⟨f1, t⟩ := C.passed_twice (a := a) H (F.in_dom hs) (F.ahead s hs).1 (B.b_pos F) 1 0 0
  simp only [mul_one, mul_zero, add_zero] at t
  refine ⟨_, _, t.shift (f := fun s => C.passed rows p s a b), ?_⟩
  unfold up
  rw [← sumAtAge_mul]
  refine sumAtAge_le (fun row hrow => (H.legal row hrow).1) (fun row hrow e => ?_) fun row hrow q e => ?_
  · have := (B.running_level F hs h2).1 (R.running row hrow e)
    refine this.trans (le_of_eq ?_); ring
  · obtain ⟨g1, g2⟩ := R.interval row hrow q e
    have := (B.interval_level F hs hrow e (PassChart.interval_known H hrow e).1 g1 h2).1 g2
    refine this.trans (le_of_eq ?_); simp

/-- What the passed units add is at most `-κ (m - s)^high`, `κ > 0`, as the offset comes to the age. -/
lemma Fits.passed_low (F : N.Fits C p s0 m) (H : OffsetData rows x1) (some : ∃ row ∈ rows, row.seen = .running p ∨ ∃ q, row.seen = .failedBetween p q) :
    ∃ κ, 0 < κ ∧ ∀ s ∈ Ico s0 m, ∀ a b, N.At C p rows s a b → C.passed rows p s a b ≤ -(κ * (m - s) ^ N.high) := by
  have cnt : 0 < sumAtAge rows p 1 fun _ => 1 := sumAtAge_pos (fun row hrow => (H.legal row hrow).1) some one_pos fun _ => one_pos
  refine ⟨exp N.a0 * N.v0 ^ N.high * sumAtAge rows p 1 fun _ => 1, by have := F.v0_pos; positivity, fun s hs a b B => ?_⟩
  obtain ⟨w1, w2⟩ := F.ahead s hs
  have hms : 0 < m - s := sub_pos.mpr hs.2
  have hv := F.v0_pos
  have low : exp N.a0 * N.v0 ^ N.high * (m - s) ^ N.high ≤ C.cum s a b p := by
    rw [B.cum_is F hs, exp_add, mul_assoc, ← mul_rpow hv.le hms.le]
    refine mul_le_mul (exp_le_exp.mpr B.a_low) ?_ (by positivity) (exp_pos _).le
    rw [mul_comm _ (log _), ← rpow_def_of_pos w1]
    have h0 : 0 < N.high := (B.beta_pos F hs).trans_le (B.beta_high F hs)
    refine (rpow_le_rpow (by positivity) (F.way s hs).1 h0.le).trans ?_
    exact rpow_le_rpow_of_exponent_ge w1 (w2.trans F.W_one.le) (B.beta_high F hs)
  have k : C.passed rows p s a b ≤ sumAtAge rows p (-C.cum s a b p * 1) fun _ => -C.cum s a b p * 1 := by
    refine sumAtAge_le (fun row hrow => (H.legal row hrow).1) (fun _ _ _ => by rw [mul_one]) fun row hrow q e => ?_
    obtain ⟨g1, g2⟩ := PassChart.interval_known H hrow e
    rw [mul_one]
    exact pairPart_le (C.cum_nonneg s a b p) (C.cum_lt (F.in_dom hs) (B.b_pos F) g1 (C.ahead s (F.in_dom hs) q g2))
  rw [sumAtAge_mul] at k
  have := mul_le_mul_of_nonneg_right low cnt.le
  linarith

end PassNumbers

end Surpyval

namespace Surpyval

open Passing

/-! ## A peak at the age itself: shapes below 1 -/

namespace Passing

/-- A number above 0 is not at most `K h^r` for every small `h` when `r > 0`. -/
lemma power_small {κ K r : ℝ} (hκ : 0 < κ) (hr : 0 < r) {h : ℕ → ℝ} (h0 : Tendsto h atTop (𝓝 0)) : ∀ᶠ n in atTop, K * (h n) ^ r < κ := by
  have : Tendsto (fun n => K * (h n) ^ r) atTop (𝓝 (K * 0 ^ r)) := ((continuousAt_rpow_const 0 r (.inr hr.le)).tendsto.comp h0).const_mul K
  rw [zero_rpow hr.ne', mul_zero] at this
  exact this.eventually (gt_mem_nhds hκ)

end Passing

namespace PassNumbers

variable {N : PassNumbers} {x1 : ℝ} {C : PassChart x1} {rows : List OffsetRow} {p s0 m v s a b level : ℝ}

/-- **Theorem 9b (a)** in a chart. -/
theorem corner (F : N.Fits C p s0 m) (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (some : ∃ row ∈ rows, row.seen = .running p ∨ ∃ q, row.seen = .failedBetween p q)
    (hmv : m < v) (dom : Icc s0 v ⊆ C.dom) (quiet : ∀ s ∈ Ioo s0 v, C.Quiet (rowsBeyond p rows) s)
    (best : ∀ s ∈ Icc s0 m, ∃ a b, N.At C p rows s a b ∧ C.IsBest rows s a b)
    (one : N.high < 1) (R : N.Rises rows p)
    (bend : ∀ s ∈ Ioo s0 m, ∀ a b, N.At C p rows s a b → C.IsBest rows s a b → level ≤ deriv (deriv fun s => C.logLik (rowsBeyond p rows) s a b) s)
    (total : 0 < N.main * N.up rows p + level)
    (fall : StrictAntiOn (C.profile (rowsBeyond p rows)) (Icc m v)) :
    StrictConvexOn ℝ (Icc s0 m) (C.profile rows) ∧ (Run.rises.Holds (C.profile rows) s0 m ∨ Run.valley.Holds (C.profile rows) s0 m) ∧ Run.falls.Holds (C.profile rows) m v := by
  have hp := F.age_low
  have cont := F.profile_continuous H start best
  have H0 := beyond_data (p := p) H
  have start0 := beyond_start (p := p) start
  have bpos : ∀ {s a b}, N.At C p rows s a b → 0 < b := fun B => B.b_pos F
  have hmm : m ∈ Icc s0 m := ⟨F.order.le, le_rfl⟩
  have mdom : m ∈ C.dom := F.dom hmm
  -- strictly convex up to the age
  have conv : StrictConvexOn ℝ (Icc s0 m) (C.profile rows) := by
    refine convex_of_support cont fun s hs => ?_
    have hs' : s ∈ Ico s0 m := ⟨hs.1.le, hs.2⟩
    obtain ⟨a, b, B, h⟩ := best s ⟨hs.1.le, hs.2.le⟩
    obtain ⟨f1, c, t1, hc⟩ := B.passed_up F H hs' R (by linarith)
    have sm := C.logLik_smooth (a := a) H0 start0 (F.in_dom hs') (B.b_pos F) (quiet s ⟨hs.1, hs.2.trans hmv⟩)
    have t0 : Twice (fun s => C.logLik (rowsBeyond p rows) s a b) _ _ s :=
      Twice.of_smooth (ContDiffAt.comp (g := fun q : ℝ × ℝ × ℝ => C.logLik (rowsBeyond p rows) q.1 q.2.1 q.2.2) (f := fun s : ℝ => (s, a, b)) s sm (by fun_prop))
    have t := t0.add t1
    refine ⟨fun s => C.logLik rows s a b, _, _, t.congr (Eventually.of_forall fun r => C.logLik_split start r a b), ?_, h.top.symm, ?_⟩
    · have := bend s hs a b B h; linarith
    · filter_upwards [Icc_mem_nhds hs.1 hs.2] with r hr
      obtain ⟨a', b', -, h'⟩ := best r hr
      exact h'.le (B.b_pos F)
  -- higher at the age than at some point before it
  have top : ∃ s ∈ Ico s0 m, C.profile rows s < C.profile rows m := by
    by_contra none
    push Not at none
    obtain ⟨κ, hκ, low⟩ := F.passed_low (C := C) H some
    choose! f g B h using best
    -- a sequence that comes to the age
    set x : ℕ → ℝ := fun n => m - (m - s0) / (n + 1) with hx
    have d0 : 0 < m - s0 := sub_pos.mpr F.order
    have xin : ∀ n, x n ∈ Ico s0 m := fun n => by
      have k : (0:ℝ) < n + 1 := by positivity
      have k1 : (m - s0) / (n + 1) ≤ m - s0 := div_le_self d0.le (by have : (0:ℝ) ≤ n := by positivity
                                                                     linarith)
      have k2 : 0 < (m - s0) / (n + 1) := by positivity
      exact ⟨by rw [hx]; simp only; linarith, by rw [hx]; simp only; linarith⟩
    have xlim : Tendsto (fun n => m - x n) atTop (𝓝 0) := by
      have := (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).const_mul (m - s0)
      rw [mul_zero] at this
      refine this.congr fun n => ?_
      rw [hx]; simp only; ring
    have inbox : ∀ n, (f (x n), g (x n)) ∈ Icc N.a0 N.a1 ×ˢ Icc N.b0 N.b1 := fun n => by
      have := B (x n) ⟨(xin n).1, (xin n).2.le⟩
      exact ⟨⟨this.a_low, this.a_high⟩, this.b_low, this.b_high⟩
    obtain ⟨⟨a, b⟩, hab, φ, hφ, lim⟩ := (isCompact_Icc.prod isCompact_Icc).tendsto_subseq inbox
    have hb : 0 < b := F.b0_pos.trans_le hab.2.1
    have sm := C.logLik_smooth (a := a) H0 start0 mdom hb (quiet m ⟨F.order, hmv⟩)
    have big := HasStrictFDerivAt.isBigO_sub (sm.hasStrictFDerivAt_fderiv two_ne_zero)
    obtain ⟨K, hK⟩ := big.bound
    have l1 : Tendsto (fun n => m - x (φ n)) atTop (𝓝 0) := xlim.comp hφ.tendsto_atTop
    have l2 : Tendsto (fun n => x (φ n)) atTop (𝓝 m) := by simpa using l1.const_sub m
    have l3 : Tendsto (fun n => ((x (φ n), f (x (φ n)), g (x (φ n))), (m, f (x (φ n)), g (x (φ n))))) atTop (𝓝 ((m, a, b), (m, a, b))) :=
      (l2.prodMk_nhds lim).prodMk_nhds (tendsto_const_nhds.prodMk_nhds lim)
    obtain ⟨n, h1, h2⟩ := ((l3.eventually hK).and (power_small (K := K) hκ (show 0 < 1 - N.high by linarith) l1)).exists
    set r := x (φ n)
    have hr := xin (φ n)
    have hr' : r ∈ Icc s0 m := ⟨hr.1, hr.2.le⟩
    have hmr : 0 < m - r := sub_pos.mpr hr.2
    have k1 := none r hr
    have k2 := (h m hmm).le (a' := f r) (bpos (B r hr'))
    rw [(h r hr').top] at k1
    rw [C.logLik_beyond start F.passed.le] at k2
    rw [C.logLik_split (p := p) start] at k1
    have k3 := low r hr _ _ (B r hr')
    have e1 : ‖((r, f r, g r) : ℝ × ℝ × ℝ) - (m, f r, g r)‖ = m - r := by
      simp only [Prod.mk_sub_mk, sub_self, Prod.norm_mk, norm_zero]
      rw [max_eq_left (norm_nonneg _), Real.norm_eq_abs, abs_sub_comm, abs_of_pos hmr]
    simp only at h1
    rw [e1, Real.norm_eq_abs] at h1
    have k4 := (le_abs_self _).trans h1
    have k5 : κ * (m - r) ^ N.high ≤ K * (m - r) := by linarith
    have e2 : K * (m - r) = K * (m - r) ^ (1 - N.high) * (m - r) ^ N.high := by
      rw [mul_assoc, ← rpow_add hmr]; simp
    rw [e2] at k5
    have := le_of_mul_le_mul_right k5 (rpow_pos_of_pos hmr _)
    linarith
  refine ⟨conv, convex_run F.order cont conv top, fun x hx y hy hxy => ?_⟩
  have past : ∀ s ∈ Icc m v, C.w s p ≤ 0 := fun s hs => by
    rw [← F.passed]
    exact (C.anti p hp).antitoneOn mdom (dom ⟨F.order.le.trans hs.1, hs.2⟩) hs.1
  rw [C.profile_beyond start (past x hx), C.profile_beyond start (past y hy)]
  exact fall hx hy hxy

end PassNumbers

end Surpyval

namespace Surpyval

open Passing

/-! ## A peak before the age: shapes above 1 -/

/-- One standard error of `(a, b)` in every direction, `(da, db) = S h` for `h = (h0, h1)`, and what is known of the second derivatives of the likelihood of the rows beyond the
age: the most that the one in the chart's coordinate is, with `(a, b)` held (`level`); the size of the
mixed ones (`held`), and the least that it curves down in `(a, b)` (`under`), both in standard errors. -/
structure Errors where
  Sa0 : ℝ
  Sa1 : ℝ
  Sb0 : ℝ
  Sb1 : ℝ
  level : ℝ
  held : ℝ
  under : ℝ

/-- The step in `(a, b)`. -/
def Errors.da (E : Errors) (h0 h1 : ℝ) : ℝ := E.Sa0 * h0 + E.Sa1 * h1
def Errors.db (E : Errors) (h0 h1 : ℝ) : ℝ := E.Sb0 * h0 + E.Sb1 * h1

namespace PassNumbers

/-- The most that the two mixed derivatives of what the passed units add are, in standard errors, and that they take from what the others curve. -/
noncomputable def cross0 (N : PassNumbers) (E : Errors) (rows : List OffsetRow) (p : ℝ) : ℝ :=
  sumAtAge rows p (|E.Sa0| * N.crossRunningA + |E.Sb0| * N.crossRunningB) fun q => |E.Sa0| * N.crossIntervalA q + |E.Sb0| * N.crossIntervalB q
noncomputable def cross1 (N : PassNumbers) (E : Errors) (rows : List OffsetRow) (p : ℝ) : ℝ :=
  sumAtAge rows p (|E.Sa1| * N.crossRunningA + |E.Sb1| * N.crossRunningB) fun q => |E.Sa1| * N.crossIntervalA q + |E.Sb1| * N.crossIntervalB q
noncomputable def lost (N : PassNumbers) (E : Errors) (rows : List OffsetRow) (p : ℝ) : ℝ :=
  sumAtAge rows p 0 fun q => N.u * (1 + (1 + N.j q)) * ((|E.Sa0| + |E.Sb0| * N.Y q) ^ 2 + (|E.Sa1| + |E.Sb1| * N.Y q) ^ 2)

/-- What is checked of the passed units for shapes above 1. -/
structure Falls (N : PassNumbers) (rows : List OffsetRow) (p : ℝ) : Prop where
  running : ∀ row ∈ rows, row.seen = .running p → 0 ≤ N.downRunning
  interval : ∀ row ∈ rows, ∀ q, row.seen = .failedBetween p q → N.u < N.V0 q ∧ 0 ≤ N.downInterval q

variable {N : PassNumbers} {x1 : ℝ} {C : PassChart x1} {rows : List OffsetRow} {p s0 m v s a b : ℝ} {E : Errors}

/-- The least that a direction's step is, by the two standard errors. -/
lemma step_le {A B S0 S1 T0 T1 h0 h1 : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) :
    A * |S0 * h0 + S1 * h1| + B * |T0 * h0 + T1 * h1| ≤ (|S0| * A + |T0| * B) * |h0| + (|S1| * A + |T1| * B) * |h1| := by
  have k1 : |S0 * h0 + S1 * h1| ≤ |S0| * |h0| + |S1| * |h1| := by rw [← abs_mul, ← abs_mul]; exact abs_add_le _ _
  have k2 : |T0 * h0 + T1 * h1| ≤ |T0| * |h0| + |T1| * |h1| := by rw [← abs_mul, ← abs_mul]; exact abs_add_le _ _
  have := mul_le_mul_of_nonneg_left k1 hA
  have := mul_le_mul_of_nonneg_left k2 hB
  linarith

lemma sum_square {a b x y : ℝ} : (a * x + b * y) ^ 2 ≤ (a ^ 2 + b ^ 2) * (x ^ 2 + y ^ 2) := by nlinarith [sq_nonneg (a * y - b * x)]

/-- Along a line with the step `δ` in the chart and `h` standard errors in `(a, b)`, the second derivative of what the passed units add. -/
lemma At.passed_down (B : N.At C p rows s a b) (F : N.Fits C p s0 m) (H : OffsetData rows x1) (hs : s ∈ Ico s0 m) (R : N.Falls rows p) (h1 : 1 < N.low) (h2 : N.high ≤ 2)
    (δ h0 h1' : ℝ) :
    ∃ f1 c, Twice (fun r => C.passed rows p (s + r * δ) (a + r * E.da h0 h1') (b + r * E.db h0 h1')) f1 c 0 ∧
      c ≤ -(N.main * N.down rows p) * δ ^ 2 + 2 * |δ| * (N.cross0 E rows p * |h0| + N.cross1 E rows p * |h1'|) + N.lost E rows p * (h0 ^ 2 + h1' ^ 2) := by
  obtain ⟨f1, t⟩ := C.passed_twice (a := a) H (F.in_dom hs) (F.ahead s hs).1 (B.b_pos F) δ (E.da h0 h1') (E.db h0 h1')
  refine ⟨_, _, t, ?_⟩
  have hu := B.cum_pos F hs
  have hU := B.cum_le F hs
  obtain ⟨f1', f2', -, f4'⟩ := B.firsts F hs h1
  have cA : 0 ≤ N.crossRunningA := (mul_nonneg hu.le (abs_nonneg _)).trans f1'
  have cB : 0 ≤ N.crossRunningB := add_nonneg ((mul_nonneg hu.le (abs_nonneg _)).trans f4') ((mul_nonneg (mul_nonneg hu.le (abs_nonneg _)) (abs_nonneg _)).trans f2')
  -- the bound as one sum over the units
  set f : ℝ := -(N.main * N.downRunning) * δ ^ 2 + 2 * |δ| * ((|E.Sa0| * N.crossRunningA + |E.Sb0| * N.crossRunningB) * |h0| + (|E.Sa1| * N.crossRunningA +
      |E.Sb1| * N.crossRunningB) * |h1'|) + 0 with hf
  set g : ℝ → ℝ := fun q => -(N.main * N.downInterval q) * δ ^ 2 + 2 * |δ| * ((|E.Sa0| * N.crossIntervalA q + |E.Sb0| * N.crossIntervalB q) * |h0| +
      (|E.Sa1| * N.crossIntervalA q + |E.Sb1| * N.crossIntervalB q) * |h1'|) +
    N.u * (1 + (1 + N.j q)) * ((|E.Sa0| + |E.Sb0| * N.Y q) ^ 2 + (|E.Sa1| + |E.Sb1| * N.Y q) ^ 2) * (h0 ^ 2 + h1' ^ 2) with hg
  have eq : sumAtAge rows p f g = -(N.main * N.down rows p) * δ ^ 2 + 2 * |δ| * (N.cross0 E rows p * |h0| + N.cross1 E rows p * |h1'|) + N.lost E rows p * (h0 ^ 2 + h1' ^ 2) :=
      by
    have e1 : sumAtAge rows p f g = sumAtAge rows p (-(N.main * δ ^ 2) * N.downRunning + (2 * |δ| * |h0| * (|E.Sa0| * N.crossRunningA + |E.Sb0| * N.crossRunningB) +
        (2 * |δ| * |h1'| * (|E.Sa1| * N.crossRunningA + |E.Sb1| * N.crossRunningB) + (h0 ^ 2 + h1' ^ 2) * 0)))
        fun q => -(N.main * δ ^ 2) * N.downInterval q + (2 * |δ| * |h0| * (|E.Sa0| * N.crossIntervalA q + |E.Sb0| * N.crossIntervalB q) +
        (2 * |δ| * |h1'| * (|E.Sa1| * N.crossIntervalA q + |E.Sb1| * N.crossIntervalB q) +
          (h0 ^ 2 + h1' ^ 2) * (N.u * (1 + (1 + N.j q)) * ((|E.Sa0| + |E.Sb0| * N.Y q) ^ 2 + (|E.Sa1| + |E.Sb1| * N.Y q) ^ 2)))) :=
      sumAtAge_congr (fun _ _ _ => by rw [hf]; ring) fun _ _ q _ => by rw [hg]; ring
    rw [e1, sumAtAge_add, sumAtAge_add, sumAtAge_add, sumAtAge_mul, sumAtAge_mul, sumAtAge_mul, sumAtAge_mul]
    unfold down cross0 cross1 lost; ring
  rw [← eq]
  refine sumAtAge_le (fun row hrow => (H.legal row hrow).1) (fun row hrow e => ?_) fun row hrow q e => ?_
  · have l := (B.running_level F hs h2).2 (R.running row hrow e)
    have k := B.running_cross F hs h1 (E.da h0 h1') (E.db h0 h1')
    have k' := k.trans (step_le (S0 := E.Sa0) (S1 := E.Sa1) (T0 := E.Sb0) (T1 := E.Sb1) (h0 := h0) (h1 := h1') cA cB)
    set da := E.da h0 h1'
    set db := E.db h0 h1'
    set u := C.cum s a b p
    set y := C.y s p
    set y1 := deriv (fun s => C.y s p) s
    set y2 := deriv (deriv fun s => C.y s p) s
    have e : -(u * ((da + db * y + b * y1 * δ) ^ 2 + (2 * db * y1 * δ + b * y2 * δ ^ 2))) =
        -(u * ((b * y1) ^ 2 + b * y2)) * δ ^ 2 + 2 * (δ * -(u * ((da + db * y) * (b * y1) + db * y1))) - u * (da + db * y) ^ 2 := by ring
    rw [e, hf]
    have q1 := mul_le_mul_of_nonneg_right l (sq_nonneg δ)
    have q2 : δ * -(u * ((da + db * y) * (b * y1) + db * y1)) ≤
        |δ| * ((|E.Sa0| * N.crossRunningA + |E.Sb0| * N.crossRunningB) * |h0| + (|E.Sa1| * N.crossRunningA + |E.Sb1| * N.crossRunningB) * |h1'|) :=
      (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left k' (abs_nonneg _))
    have q3 : 0 ≤ u * (da + db * y) ^ 2 := by positivity
    linarith
  · obtain ⟨g1, g2⟩ := R.interval row hrow q e
    obtain ⟨hpq, -⟩ := PassChart.interval_known H hrow e
    have l := (B.interval_level F hs hrow e hpq g1 h2).2 g2
    have k := B.interval_cross F hs hrow e hpq g1 h1 (E.da h0 h1') (E.db h0 h1')
    have w := B.interval_across F hs hrow e hpq g1 (E.da h0 h1') (E.db h0 h1')
    obtain ⟨lt, j0, j1, jm, jr⟩ := B.interval F hs hrow e hpq g1
    obtain ⟨hV0, hV1, hY, hY1, hY2⟩ := B.later row hrow q e
    have Y0 := (abs_nonneg _).trans hY
    have Y10 : 0 ≤ N.Y1 q := le_trans (mul_nonneg (B.b_pos F).le (abs_nonneg _)) hY1
    have J0 := j0.trans_le j1
    have U0 := hu.trans_le hU
    have V10 : 0 < N.V1 q := (hu.trans lt).trans_le hV1
    have M0 : 0 ≤ N.more q := le_trans (by positivity) jm
    have R0 : 0 ≤ N.rest q := by unfold rest; positivity
    have f0 : 0 ≤ N.first := (mul_nonneg hu.le (abs_nonneg _)).trans f1'
    have ff0 : 0 ≤ N.farFirst := (mul_nonneg (mul_nonneg hu.le (abs_nonneg _)) (abs_nonneg _)).trans f2'
    have fu0 : 0 ≤ N.farU := le_trans (by positivity) (B.firsts F hs h1).2.2.1
    have b0 := F.b0_pos
    have cA' : 0 ≤ N.crossIntervalA q := by unfold crossIntervalA; positivity
    have cB' : 0 ≤ N.crossIntervalB q := by unfold crossIntervalB; positivity
    have k' := k.trans (step_le (S0 := E.Sa0) (S1 := E.Sa1) (T0 := E.Sb0) (T1 := E.Sb1) (h0 := h0) (h1 := h1') cA' cB')
    have w' : (|E.da h0 h1'| + |E.db h0 h1'| * N.Y q) ^ 2 ≤ ((|E.Sa0| + |E.Sb0| * N.Y q) ^ 2 + (|E.Sa1| + |E.Sb1| * N.Y q) ^ 2) * (h0 ^ 2 + h1' ^ 2) := by
      have a1 := step_le (S0 := E.Sa0) (S1 := E.Sa1) (T0 := E.Sb0) (T1 := E.Sb1) (h0 := h0) (h1 := h1') zero_le_one Y0
      have a2 : |E.da h0 h1'| + |E.db h0 h1'| * N.Y q ≤ (|E.Sa0| + |E.Sb0| * N.Y q) * |h0| + (|E.Sa1| + |E.Sb1| * N.Y q) * |h1'| := by
        simp only [mul_one, one_mul] at a1; unfold Errors.da Errors.db; linarith
      refine (pow_le_pow_left₀ (by positivity) a2 2).trans ?_
      have := sum_square (a := |E.Sa0| + |E.Sb0| * N.Y q) (b := |E.Sa1| + |E.Sb1| * N.Y q) (x := |h0|) (y := |h1'|)
      simpa only [sq_abs] using this
    have w'' := w.trans (mul_le_mul_of_nonneg_left w' (by positivity))
    rw [pairBend_line, hg]
    simp only
    set K := pairCross (C.cum s a b p) (C.cum s a b q) (b * deriv (fun s => C.y s p) s) (b * deriv (fun s => C.y s q) s) (C.y s p) (C.y s q) (deriv (fun s => C.y s p) s)
        (deriv (fun s => C.y s q) s) (E.da h0 h1') (E.db h0 h1')
    have q1 := mul_le_mul_of_nonneg_left l (sq_nonneg δ)
    have q2 : δ * K ≤ |δ| * ((|E.Sa0| * N.crossIntervalA q + |E.Sb0| * N.crossIntervalB q) * |h0| + (|E.Sa1| * N.crossIntervalA q + |E.Sb1| * N.crossIntervalB q) * |h1'|) :=
      (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left k' (abs_nonneg _))
    linarith

end PassNumbers

end Surpyval

namespace Surpyval

open Passing

namespace PassNumbers

variable {N : PassNumbers} {x1 : ℝ} {C : PassChart x1} {rows : List OffsetRow} {p s0 m v s a b : ℝ} {E : Errors} {Q : Set (ℝ × ℝ × ℝ)}

/-- What is checked of the numbers for a peak before the age, but for the shapes. -/
structure Turns (N : PassNumbers) (E : Errors) (rows : List OffsetRow) (p : ℝ) : Prop where
  whole : E.Sa0 * E.Sb1 - E.Sa1 * E.Sb0 ≠ 0
  left : 0 < E.under - N.lost E rows p
  total : E.level + (E.held + √(N.cross0 E rows p ^ 2 + N.cross1 E rows p ^ 2)) ^ 2 / (E.under - N.lost E rows p) - N.main * N.down rows p < 0

/-- Along every line that moves in the chart the likelihood curves down before the passing. -/
lemma At.line_down (B : N.At C p rows s a b) (F : N.Fits C p s0 m) (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (hs : s ∈ Ico s0 m)
    (quiet : C.Quiet (rowsBeyond p rows) s)
    (R : N.Falls rows p) (h1 : 1 < N.low) (h2 : N.high ≤ 2) (T : N.Turns E rows p)
    (curve : ∀ δ h0 h1, deriv (deriv fun r => C.logLik (rowsBeyond p rows) (s + r * δ) (a + r * E.da h0 h1) (b + r * E.db h0 h1)) 0 ≤
      E.level * δ ^ 2 + 2 * |δ| * (E.held * √(h0 ^ 2 + h1 ^ 2)) - E.under * (h0 ^ 2 + h1 ^ 2))
    {δ da db : ℝ} (hδ : δ ≠ 0) : ∃ f1 c, Twice (fun r => C.logLik rows (s + r * δ) (a + r * da) (b + r * db)) f1 c 0 ∧ c < 0 := by
  set Δ := E.Sa0 * E.Sb1 - E.Sa1 * E.Sb0 with hΔ
  have hΔ0 : Δ ≠ 0 := T.whole
  set k0 := (E.Sb1 * da - E.Sa1 * db) / Δ with hk0
  set k1 := (E.Sa0 * db - E.Sb0 * da) / Δ with hk1
  have ea : E.da k0 k1 = da := by unfold Errors.da; rw [hk0, hk1]; field_simp; rw [hΔ]; ring
  have eb : E.db k0 k1 = db := by unfold Errors.db; rw [hk0, hk1]; field_simp; rw [hΔ]; ring
  obtain ⟨f1, c, t1, hc⟩ := B.passed_down (E := E) F H hs R h1 h2 δ k0 k1
  have c0 := curve δ k0 k1
  rw [ea, eb] at t1 c0
  have sm := C.logLik_smooth (a := a) (beyond_data (p := p) H) (beyond_start (p := p) start) (F.in_dom hs) (B.b_pos F) quiet
  have t0 : Twice (fun r => C.logLik (rowsBeyond p rows) (s + r * δ) (a + r * da) (b + r * db)) _ _ 0 :=
    Twice.of_smooth (PassChart.line_smooth (f := fun q : ℝ × ℝ × ℝ => C.logLik (rowsBeyond p rows) q.1 q.2.1 q.2.2) (r := 0) (by simpa using sm))
  refine ⟨_, _, (t0.add t1).congr (Eventually.of_forall fun r => C.logLik_split start _ _ _), ?_⟩
  -- the square of the step in standard errors
  set η := √(k0 ^ 2 + k1 ^ 2) with hη
  have e2 : k0 ^ 2 + k1 ^ 2 = η ^ 2 := (sq_sqrt (by positivity)).symm
  set r := √(N.cross0 E rows p ^ 2 + N.cross1 E rows p ^ 2) with hr
  have cs : N.cross0 E rows p * |k0| + N.cross1 E rows p * |k1| ≤ r * η := by
    rw [hr, hη, ← sqrt_mul (by positivity)]
    refine le_sqrt_of_sq_le ?_
    have := sum_square (a := N.cross0 E rows p) (b := N.cross1 E rows p) (x := |k0|) (y := |k1|)
    simpa only [sq_abs] using this
  rw [e2] at c0 hc
  set L := E.under - N.lost E rows p with hL
  have hL0 : 0 < L := T.left
  have tot := T.total
  rw [← hr, ← hL] at tot
  set M := E.held + r with hM
  have q1 := mul_le_mul_of_nonneg_left cs (by positivity : 0 ≤ 2 * |δ|)
  have q2 : 2 * |δ| * (M * η) - L * η ^ 2 ≤ M ^ 2 / L * δ ^ 2 := by
    rw [← sub_nonneg]
    have : M ^ 2 / L * δ ^ 2 - (2 * |δ| * (M * η) - L * η ^ 2) = (M * |δ| - L * η) ^ 2 / L := by rw [← sq_abs δ]; field_simp; ring
    rw [this]; positivity
  have q3 := mul_neg_of_neg_of_pos tot (pow_pos (abs_pos.mpr hδ) 2)
  rw [sq_abs] at q3
  have q4 : 2 * |δ| * (M * η) = 2 * |δ| * (E.held * η) + 2 * |δ| * (r * η) := by rw [hM]; ring
  have q5 : L * η ^ 2 = E.under * η ^ 2 - N.lost E rows p * η ^ 2 := by rw [hL]; ring
  linarith

/-- **Theorem 9b (b)** in a chart. -/
theorem bend (F : N.Fits C p s0 m) (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥)
    (hmv : m < v) (dom : Icc s0 v ⊆ C.dom) (quiet : ∀ s ∈ Ioo s0 v, C.Quiet (rowsBeyond p rows) s)
    (conv : Convex ℝ Q) (right : ∀ s ∈ Icc s0 m, ∀ a b, (s, a, b) ∈ Q → N.At C p rows s a b)
    (best : ∀ s ∈ Icc s0 m, ∃ a b, (s, a, b) ∈ Q ∧ C.IsBest rows s a b)
    (h1 : 1 < N.low) (h2 : N.high ≤ 2) (R : N.Falls rows p) (T : N.Turns E rows p)
    (curve : ∀ s ∈ Ioo s0 m, ∀ a b, (s, a, b) ∈ Q → ∀ δ h0 h1, deriv (deriv fun r => C.logLik (rowsBeyond p rows) (s + r * δ) (a + r * E.da h0 h1) (b + r * E.db h0 h1)) 0 ≤
      E.level * δ ^ 2 + 2 * |δ| * (E.held * √(h0 ^ 2 + h1 ^ 2)) - E.under * (h0 ^ 2 + h1 ^ 2))
    (fall : StrictAntiOn (C.profile (rowsBeyond p rows)) (Icc m v)) :
    ContinuousOn (C.profile rows) (Icc s0 m) ∧ StrictConcaveOn ℝ (Icc s0 m) (C.profile rows) ∧ Run.falls.Holds (C.profile rows) m v := by
  have hp := F.age_low
  have mdom : m ∈ C.dom := F.dom ⟨F.order.le, le_rfl⟩
  have cont := F.profile_continuous H start fun s hs => by obtain ⟨a, b, h, h'⟩ := best s hs; exact ⟨a, b, right s hs a b h, h'⟩
  refine ⟨cont, ?_, fun x hx y hy hxy => ?_⟩
  · refine LinearOrder.strictConcaveOn_of_lt (convex_Icc s0 m) fun y hy x hx hxy w' w hw' hw e' => ?_
    have e : w + w' = 1 := by linarith
    rw [add_comm (w' • _), add_comm (w' • _)]
    obtain ⟨a, b, q1, k1⟩ := best x hx
    obtain ⟨a', b', q2, k2⟩ := best y hy
    have hyx : 0 < y - x := sub_pos.mpr hxy
    -- the segment between the two best points
    set h : ℝ → ℝ := fun r => C.logLik rows (x + r * (y - x)) (a + r * (a' - a)) (b + r * (b' - b)) with hh
    have on : ∀ r ∈ Icc (0:ℝ) 1, (x + r * (y - x), a + r * (a' - a), b + r * (b' - b)) ∈ Q ∧ x + r * (y - x) ∈ Icc x y := fun r hr => by
      have := conv q1 q2 (sub_nonneg.mpr hr.2) hr.1 (by ring)
      refine ⟨?_, ?_⟩
      · convert this using 1
        simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, Prod.mk.injEq]
        refine ⟨by ring, by ring, by ring⟩
      · constructor
        · have := mul_nonneg hr.1 hyx.le; linarith
        · have := mul_le_mul_of_nonneg_right hr.2 hyx.le; linarith
    have conc : StrictConcaveOn ℝ (Icc 0 1) h := by
      refine strictConcaveOn_of_deriv2_neg (convex_Icc 0 1) (fun r hr => ?_) fun r hr => ?_
      · obtain ⟨o1, o2⟩ := on r hr
        have hs : x + r * (y - x) ∈ Icc s0 m := ⟨hx.1.trans o2.1, o2.2.trans hy.2⟩
        have B := right _ hs _ _ o1
        have k := C.logLik_continuous (a := a + r * (a' - a)) H start (F.dom hs) (B.b_pos F)
        exact (ContinuousAt.comp (g := fun q : ℝ × ℝ × ℝ => C.logLik rows q.1 q.2.1 q.2.2) (f := fun r : ℝ => (x + r * (y - x), a + r * (a' - a),
            b + r * (b' - b))) k (by fun_prop)).continuousWithinAt
      · rw [interior_Icc] at hr
        obtain ⟨o1, -⟩ := on r ⟨hr.1.le, hr.2.le⟩
        have g1 := mul_pos hr.1 hyx
        have g2 := mul_lt_mul_of_pos_right hr.2 hyx
        have hs : x + r * (y - x) ∈ Ioo s0 m := ⟨by linarith [hx.1], by linarith [hy.2]⟩
        have B := right _ ⟨hs.1.le, hs.2.le⟩ _ _ o1
        obtain ⟨f1, c, t, hc⟩ := B.line_down (E := E) (da := a' - a) (db := b' - b) F H start ⟨hs.1.le, hs.2⟩ (quiet _ ⟨hs.1,
            hs.2.trans hmv⟩) R h1 h2 T (curve _ hs _ _ o1) hyx.ne'
        have t' : Twice (fun k => h (r + k)) f1 c 0 := t.congr (Eventually.of_forall fun k => by
          rw [hh]; simp only; congr 1 <;> ring)
        show deriv^[2] h r < 0
        rw [Function.iterate_succ, Function.iterate_one, Function.comp_apply, t'.shift.second]; exact hc
    have key := conc.2 (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_ne_one hw hw' e
    simp only [smul_eq_mul, mul_zero, mul_one, zero_add] at key ⊢
    have ew : w = 1 - w' := by linarith
    have e0 : h 0 = C.profile rows x := by rw [k1.top, hh]; simp
    have e1 : h 1 = C.profile rows y := by rw [k2.top, hh]; simp
    rw [e0, e1] at key
    refine key.trans_le ?_
    have hw1 : w' ∈ Icc (0:ℝ) 1 := ⟨hw'.le, by linarith⟩
    obtain ⟨o1, o2⟩ := on w' hw1
    have hs : x + w' * (y - x) ∈ Icc s0 m := ⟨hx.1.trans o2.1, o2.2.trans hy.2⟩
    obtain ⟨a2, b2, -, k3⟩ := best _ hs
    rw [show w * x + w' * y = x + w' * (y - x) by rw [ew]; ring]
    exact k3.le ((right _ hs _ _ o1).b_pos F)
  · have past : ∀ s ∈ Icc m v, C.w s p ≤ 0 := fun s hs => by
      rw [← F.passed]
      exact (C.anti p hp).antitoneOn mdom (dom ⟨F.order.le.trans hs.1, hs.2⟩) hs.1
    rw [C.profile_beyond start (past x hx), C.profile_beyond start (past y hy)]
    exact fall hx hy hxy

end PassNumbers

end Surpyval

namespace Surpyval

open Passing

namespace Passing

/-! ## The slope at the start of the cell, and how high a peak is -/

/-- From its slope `g` at a point on (from the right) a strictly convex function is above the line. -/
lemma above_line {P : ℝ → ℝ} {u m g x y : ℝ} (h : StrictConvexOn ℝ (Icc u m) P) (hx : x ∈ Ico u m) (hy : y ∈ Ioc x m)
    (d : HasDerivWithinAt P g (Ici x) x) : P x + g * (y - x) < P y := by
  have hyx : 0 < y - x := sub_pos.mpr hy.1
  have k := h.lt_slope_of_hasDerivWithinAt_Ioi ⟨hx.1, hx.2.le⟩ ⟨hx.1.trans hy.1.le, hy.2⟩ hy.1 (d.mono Ioi_subset_Ici_self)
  rw [slope_def_field, lt_div_iff₀ hyx] at k
  linarith

/-- The slope at the start says which of the two a strictly convex cell is. -/
lemma convex_start {P : ℝ → ℝ} {u m g : ℝ} (hum : u < m) (h : StrictConvexOn ℝ (Icc u m) P) (run : Run.rises.Holds P u m ∨ Run.valley.Holds P u m)
    (d : HasDerivWithinAt P g (Ici u) u) :
    (g < 0 → Run.valley.Holds P u m) ∧ (0 ≤ g → Run.rises.Holds P u m) := by
  have huu : u ∈ Ico u m := ⟨le_rfl, hum⟩
  constructor
  · intro hg
    refine run.resolve_left fun r => ?_
    -- a function that rises has no slope below 0
    have r : StrictMonoOn P (Icc u m) := r
    have t := ((hasDerivWithinAt_iff_tendsto_slope' self_notMem_Ioi).mp (d.mono Ioi_subset_Ici_self)).eventually (gt_mem_nhds hg)
    obtain ⟨y, h1, h2⟩ := (t.and (Ioc_mem_nhdsGT hum)).exists
    have := r (left_mem_Icc.mpr hum.le) ⟨h2.1.le, h2.2⟩ h2.1
    rw [slope_def_field] at h1
    have := div_pos (sub_pos.mpr this) (sub_pos.mpr h2.1)
    linarith
  · intro hg
    refine run.resolve_right fun ⟨z, hz, r, _⟩ => ?_
    have := r (left_mem_Icc.mpr hz.1.le) (right_mem_Icc.mpr hz.1.le) hz.1
    have k := above_line h huu ⟨hz.1, hz.2.le⟩ d
    have := mul_nonneg hg (sub_nonneg.mpr hz.1.le)
    linarith

/-- The slope at the start says which of the two a cell is that is strictly concave up to `m` and falls from there. -/
lemma concave_start {P : ℝ → ℝ} {u m v g : ℝ} (hum : u < m) (hmv : m ≤ v) (h : StrictConcaveOn ℝ (Icc u m) P) (run : Run.falls.Holds P u v ∨ Run.hill.Holds P u v)
    (d : HasDerivWithinAt P g (Ici u) u) :
    (0 < g → Run.hill.Holds P u v) ∧ (g ≤ 0 → Run.falls.Holds P u v) := by
  have huu : u ∈ Ico u m := ⟨le_rfl, hum⟩
  constructor
  · intro hg
    refine run.resolve_left fun r => ?_
    have r : StrictAntiOn P (Icc u v) := r
    have t := ((hasDerivWithinAt_iff_tendsto_slope' self_notMem_Ioi).mp (d.mono Ioi_subset_Ici_self)).eventually (lt_mem_nhds hg)
    obtain ⟨y, h1, h2⟩ := (t.and (Ioc_mem_nhdsGT hum)).exists
    have := r (left_mem_Icc.mpr (hum.le.trans hmv)) ⟨h2.1.le, h2.2.trans hmv⟩ h2.1
    rw [slope_def_field] at h1
    have := div_neg_of_neg_of_pos (sub_neg.mpr this) (sub_pos.mpr h2.1)
    linarith
  · intro hg
    refine run.resolve_right fun ⟨z, hz, r, _⟩ => ?_
    set y := min z m
    have hy : y ∈ Ioc u m := ⟨lt_min hz.1 hum, min_le_right _ _⟩
    have := r (left_mem_Icc.mpr hz.1.le) ⟨hy.1.le, min_le_left _ _⟩ hy.1
    have k := above_line (P := fun s => -P s) h.neg huu hy d.neg
    have := mul_nonneg (neg_nonneg.mpr hg) (sub_nonneg.mpr hy.1.le)
    linarith

/-- Of a function that is strictly concave up to `m` and falls from there: from a point with the slope `g ≥ 0` (from the right) it is nowhere higher than by `g` times the
distance to `m`. -/
lemma top_bound {P : ℝ → ℝ} {u m v g x : ℝ} (h : StrictConcaveOn ℝ (Icc u m) P) (fall : StrictAntiOn P (Icc m v)) (hx : x ∈ Ico u m) (d : HasDerivWithinAt P g (Ici x) x)
    (hg : 0 ≤ g) :
    ∀ s ∈ Icc u v, P s ≤ P x + g * (m - x) := by
  have hxm := hx.2
  have right : ∀ s ∈ Icc x m, P s ≤ P x + g * (m - x) := fun s hs => by
    rcases hs.1.eq_or_lt with e | e
    · rw [← e]; have := mul_nonneg hg (sub_nonneg.mpr hxm.le); linarith
    · have k := above_line (P := fun s => -P s) h.neg hx ⟨e, hs.2⟩ d.neg
      have := mul_le_mul_of_nonneg_left (sub_le_sub_right hs.2 x) hg
      linarith
  intro s hs
  rcases le_total s m with c | c
  · rcases le_or_gt x s with c' | c'
    · exact right s ⟨c', c⟩
    · -- before the point it is lower than there
      have low : P s ≤ P x := by
        by_contra k
        have k := not_le.mp k
        -- then it falls beyond the point faster than some rate
        have all : ∀ y ∈ Ioc x m, slope P x y < (P x - P s) / (x - s) := fun y hy => by
          rw [slope_def_field]
          exact h.slope_anti_adjacent ⟨hs.1, c⟩ ⟨hx.1.trans hy.1.le, hy.2⟩ c' hy.1
        have t := (hasDerivWithinAt_iff_tendsto_slope' self_notMem_Ioi).mp (d.mono Ioi_subset_Ici_self)
        have := le_of_tendsto t (by filter_upwards [Ioc_mem_nhdsGT hxm] with y hy using (all y hy).le)
        have := div_neg_of_neg_of_pos (sub_neg.mpr k) (sub_pos.mpr c')
        linarith
      have := mul_nonneg hg (sub_nonneg.mpr hxm.le)
      linarith
  · have := fall.antitoneOn (left_mem_Icc.mpr (c.trans hs.2)) ⟨c, hs.2⟩ c
    exact this.trans (right m ⟨hxm.le, le_rfl⟩)

/-- A function whose slopes on a stretch have a size of at most `g` changes by at most `g` times its width. -/
lemma slope_bound {P dP : ℝ → ℝ} {l r g x y : ℝ} (d : ∀ s ∈ Icc l r, HasDerivWithinAt P (dP s) (Icc l r) s) (hg : ∀ s ∈ Icc l r, |dP s| ≤ g) (hx : x ∈ Icc l r)
    (hy : y ∈ Icc l r) :
    P y ≤ P x + g * (r - l) := by
  have k := (convex_Icc l r).norm_image_sub_le_of_norm_hasDerivWithin_le d hg hx hy
  rw [Real.norm_eq_abs, Real.norm_eq_abs] at k
  have g0 := (abs_nonneg _).trans (hg x hx)
  have : |y - x| ≤ r - l := abs_le.mpr ⟨by linarith [hx.2, hy.1], by linarith [hx.1, hy.2]⟩
  have := mul_le_mul_of_nonneg_left this g0
  linarith [le_abs_self (P y - P x)]

/-- `log(1 - (1 - e^-u) / (1 - e^-V))` is at least `-u / (e^-u - e^-V)`. -/
lemma pairPart_ge {u V : ℝ} (hu : 0 ≤ u) (hV : u < V) : -(u / (exp (-u) - exp (-V))) ≤ pairPart u V := by
  have h1 : 0 < exp (-u) - exp (-V) := by have := exp_lt_exp.mpr (neg_lt_neg hV); linarith
  have h2 : 0 < 1 - exp (-V) := by have : exp (-V) < 1 := exp_lt_one_iff.mpr (by linarith); linarith
  unfold pairPart
  rw [← log_div h1.ne' h2.ne']
  refine le_trans ?_ (one_sub_inv_le_log_of_pos (div_pos h1 h2))
  rw [inv_div, one_sub_div h1.ne', ← neg_div]
  refine div_le_div_of_nonneg_right ?_ h1.le
  have := add_one_le_exp (-u); linarith

end Passing

namespace PassNumbers

variable {N : PassNumbers} {x1 : ℝ} {C : PassChart x1} {rows : List OffsetRow} {p s0 m v s a b : ℝ}

/-- For shapes above 1: where the likelihood without the passed units falls at the best `(a, b)` at the age, the profile is higher at some point before the age than at it. -/
lemma Fits.before (F : N.Fits C p s0 m) (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (quiet : C.Quiet (rowsBeyond p rows) m)
    (best : ∀ s ∈ Icc s0 m, ∃ a b, C.IsBest rows s a b) (ha : a ≤ N.a1) (hb : N.b0 ≤ b) (h : C.IsBest rows m a b) (h1 : 1 < N.low)
    (down : deriv (fun s => C.logLik (rowsBeyond p rows) s a b) m < 0) : ∃ s ∈ Ico s0 m, C.profile rows m < C.profile rows s := by
  have mdom : m ∈ C.dom := F.dom ⟨F.order.le, le_rfl⟩
  have bpos : 0 < b := F.b0_pos.trans_le hb
  set g := deriv (fun s => C.logLik (rowsBeyond p rows) s a b) m with hg
  have sm := C.logLik_smooth (a := a) (beyond_data (p := p) H) (beyond_start (p := p) start) mdom bpos quiet
  have d : HasDerivAt (fun s => C.logLik (rowsBeyond p rows) s a b) g m :=
    ((ContDiffAt.comp (g := fun q : ℝ × ℝ × ℝ => C.logLik (rowsBeyond p rows) q.1 q.2.1 q.2.2) (f := fun s : ℝ => (s, a,
        b)) m sm (by fun_prop)).differentiableAt two_ne_zero).hasDerivAt
  have sl := (hasDerivAt_iff_tendsto_slope.mp d).mono_left (nhdsWithin_mono m (fun y (hy : y < m) => ne_of_lt hy) : 𝓝[<] m ≤ 𝓝[≠] m)
  -- the hazard up to the age is small beside the distance to it
  have low : ∀ s ∈ Ico s0 m, C.cum s a b p ≤ exp N.a1 * (N.v1 * (m - s)) ^ N.low := fun s hs => by
    obtain ⟨w1, w2⟩ := F.ahead s hs
    have hβ : N.low ≤ b * C.c s := mul_le_mul hb (F.scale s hs).1 F.c0_pos.le bpos.le
    rw [C.cum_ahead w1, C.y_is p s (F.in_dom hs), exp_add, ← mul_assoc, mul_comm (b * C.c s), ← rpow_def_of_pos w1]
    refine mul_le_mul (exp_le_exp.mpr ha) ?_ (by positivity) (exp_pos _).le
    exact (rpow_le_rpow_of_exponent_ge w1 (w2.trans F.W_one.le) hβ).trans (rpow_le_rpow w1.le (F.way s hs).2 F.low_pos.le)
  have cont : ∀ t, ContinuousAt (fun s => C.cum s a b t) m := fun t =>
    ContinuousAt.comp (g := fun q : ℝ × ℝ × ℝ => C.cum q.1 q.2.1 q.2.2 t) (f := fun s : ℝ => (s, a, b)) (C.cum_continuous mdom bpos t) (by fun_prop)
  have cp : C.cum m a b p = 0 := C.cum_passed F.passed.le
  -- what an interval adds is at most `K` times that
  have ex : ∀ row ∈ rows, ∀ q, row.seen = .failedBetween p q → ∀ᶠ s in 𝓝 m, 1 / (exp (-C.cum s a b p) - exp (-C.cum s a b q)) ≤ 2 / (1 - exp (-C.cum m a b q)) :=
      fun row hrow q e => by
    obtain ⟨-, hq⟩ := PassChart.interval_known H hrow e
    have pos : 0 < C.cum m a b q := by rw [C.cum_ahead (C.ahead m mdom q hq)]; exact exp_pos _
    have lt : exp (-C.cum m a b q) < 1 := exp_lt_one_iff.mpr (by linarith)
    have ne : exp (-C.cum m a b p) - exp (-C.cum m a b q) ≠ 0 := by rw [cp, neg_zero, exp_zero]; exact (sub_pos.mpr lt).ne'
    have k : ContinuousAt (fun s => 1 / (exp (-C.cum s a b p) - exp (-C.cum s a b q))) m := continuousAt_const.div ((cont p).neg.rexp.sub (cont q).neg.rexp) ne
    have : 1 / (exp (-C.cum m a b p) - exp (-C.cum m a b q)) < 2 / (1 - exp (-C.cum m a b q)) := by
      rw [cp, neg_zero, exp_zero]; exact div_lt_div_of_pos_right one_lt_two (by linarith)
    exact (k.eventually (gt_mem_nhds this)).mono fun _ h => h.le
  have all : ∀ᶠ s in 𝓝 m, ∀ row ∈ rows, ∀ q, row.seen = .failedBetween p q → 1 / (exp (-C.cum s a b p) - exp (-C.cum s a b q)) ≤ 2 / (1 - exp (-C.cum m a b q)) := by
    refine (eventually_all_finite (I := {row | row ∈ rows}) (List.finite_toSet rows)).mpr fun row hrow => ?_
    by_cases e : ∃ q, row.seen = .failedBetween p q
    · obtain ⟨q, e⟩ := e
      filter_upwards [ex row hrow q e] with s hs q' e'
      obtain ⟨-, rfl⟩ := Seen.failedBetween.inj (e.symm.trans e'); exact hs
    · exact Eventually.of_forall fun s q e' => absurd ⟨q, e'⟩ e
  set K := sumAtAge rows p 1 fun q => 2 / (1 - exp (-C.cum m a b q)) with hK
  have X : ∀ᶠ s in 𝓝[<] m, -(C.cum s a b p * K) ≤ C.passed rows p s a b := by
    filter_upwards [all.filter_mono nhdsWithin_le_nhds, Ico_mem_nhdsLT F.order] with s hs hs'
    have e : -(C.cum s a b p * K) = sumAtAge rows p (-C.cum s a b p * 1) fun q => -C.cum s a b p * (2 / (1 - exp (-C.cum m a b q))) := by rw [sumAtAge_mul]; ring
    rw [e]
    refine sumAtAge_le (fun row hrow => (H.legal row hrow).1) (fun _ _ _ => by rw [mul_one]) fun row hrow q e => ?_
    obtain ⟨g1, g2⟩ := PassChart.interval_known H hrow e
    have u0 := C.cum_nonneg s a b p
    refine le_trans ?_ (pairPart_ge u0 (C.cum_lt (F.in_dom hs') bpos g1 (C.ahead s (F.in_dom hs') q g2)))
    have := mul_le_mul_of_nonneg_left (hs row hrow q e) u0
    rw [mul_one_div] at this
    linarith
  -- and so it is small beside the distance
  have small : Tendsto (fun s => exp N.a1 * N.v1 ^ N.low * |K| * (m - s) ^ (N.low - 1)) (𝓝[<] m) (𝓝 0) := by
    have t : Tendsto (fun s : ℝ => m - s) (𝓝[<] m) (𝓝 0) := by
      have : ContinuousAt (fun s : ℝ => m - s) m := by fun_prop
      have := this.tendsto; rw [sub_self] at this; exact this.mono_left nhdsWithin_le_nhds
    have := ((continuousAt_rpow_const 0 (N.low - 1) (.inr (by linarith))).tendsto.comp t).const_mul (exp N.a1 * N.v1 ^ N.low * |K|)
    rwa [zero_rpow (by linarith), mul_zero] at this
  obtain ⟨s, h2, h3, h4, hs⟩ := ((sl.eventually (gt_mem_nhds (by linarith : g < g / 2))).and (X.and ((small.eventually (gt_mem_nhds (by linarith : 0 < -(g / 2)))).and (Ico_mem_nhdsLT F.order)))).exists
  refine ⟨s, hs, ?_⟩
  have hms : 0 < m - s := sub_pos.mpr hs.2
  have v1 : 0 ≤ N.v1 := by
    obtain ⟨w1, -⟩ := F.ahead s hs
    have := w1.trans_le (F.way s hs).2
    exact ((pos_iff_pos_of_mul_pos this).mpr hms).le
  obtain ⟨a', b', k⟩ := best s ⟨hs.1, hs.2.le⟩
  refine lt_of_lt_of_le ?_ (k.le (a' := a) bpos)
  rw [h.top, C.logLik_beyond (p := p) start F.passed.le, C.logLik_split (p := p) start s]
  have q1 : C.cum s a b p * K ≤ exp N.a1 * N.v1 ^ N.low * |K| * (m - s) ^ (N.low - 1) * (m - s) := by
    have e : exp N.a1 * N.v1 ^ N.low * |K| * (m - s) ^ (N.low - 1) * (m - s) = exp N.a1 * (N.v1 * (m - s)) ^ N.low * |K| := by
      rw [mul_rpow v1 hms.le, mul_assoc (_ * _) _ (m - s), ← rpow_add_one hms.ne']; ring_nf
    rw [e]
    exact (mul_le_mul_of_nonneg_left (le_abs_self K) (C.cum_nonneg s a b p)).trans (mul_le_mul_of_nonneg_right (low s hs) (abs_nonneg K))
  have q2 := mul_lt_mul_of_pos_right h4 hms
  rw [slope_def_field, div_lt_iff_of_neg (by linarith)] at h2
  linarith

end PassNumbers

end Surpyval

namespace Surpyval

open Passing

/-! ## The bounds, in each chart -/

namespace PassChart

variable {x1 : ℝ} {C : PassChart x1} {p s a b lam r1 V l r : ℝ}

/-- **The bounds for it, an interval** from `p` to `q`, in either chart: with `(a, b)` held, `u` and `v` the hazards up to its two ages, `j = 1 / (e^(v - u) - 1)`, `β = b c` and
`X = V / w`, the second derivative of its part `E` (`pairPart`) is
`(1 + j) u β X^2 (1 - β (1 + j u) - ρ + e)` with `|ρ| ≤ r1 + (1 + j u) β r2`, `r2 = 2 lam + lam^2`, and `e` at most `2 j v Y1 (1 + lam) / X + (Y2 + j (1 + j) v (1 + v (1 + 2 j))
Y1^2) / (β X^2)`, where `Y1` and `Y2` are the most that the log hazard at `q` has as slope and second derivative. -/
theorem interval_bend (hs : s ∈ C.dom) (hw : 0 < C.w s p) (hb : 0 < b) (h : C.Moves p s lam r1 V l r) {q Y1 Y2 : ℝ} (hpq : p < q)
    (h1 : b * |deriv (fun s => C.y s q) s| ≤ Y1) (h2 : b * |deriv (deriv fun s => C.y s q) s| ≤ Y2) :
    ∃ ρ e, deriv (deriv fun s => pairPart (C.cum s a b p) (C.cum s a b q)) s =
        (1 + gapRate (C.cum s a b q - C.cum s a b p)) * C.cum s a b p * (b * C.c s) * (V / C.w s p) ^ 2 *
          (1 - b * C.c s * (1 + gapRate (C.cum s a b q - C.cum s a b p) * C.cum s a b p) - ρ + e) ∧
      |ρ| ≤ r1 + (1 + gapRate (C.cum s a b q - C.cum s a b p) * C.cum s a b p) * (b * C.c s) * (2 * lam + lam ^ 2) ∧
      |e| ≤ 2 * (gapRate (C.cum s a b q - C.cum s a b p) * C.cum s a b q) * Y1 * (1 / (V / C.w s p)) * (1 + lam) + (1 / (V / C.w s p)) ^ 2 / (b * C.c s) *
        (Y2 + gapRate (C.cum s a b q - C.cum s a b p) * (1 + gapRate (C.cum s a b q - C.cum s a b p)) * C.cum s a b q * (1 + C.cum s a b q * (1 +
            2 * gapRate (C.cum s a b q - C.cum s a b p))) * Y1 ^ 2) := by
  have hwq : 0 < C.w s q := hw.trans (C.w_lt s hs p q hpq)
  have hβ : 0 < b * C.c s := mul_pos hb (C.c_pos s hs)
  have hX : 0 < V / C.w s p := div_pos h.speed hw
  have hu : 0 < C.cum s a b p := by rw [C.cum_ahead hw]; exact exp_pos _
  have lt := C.cum_lt (a := a) hs hb hpq hwq
  obtain ⟨e, e1, e2, e3⟩ := pair_bend hu lt hβ hX h.l_nonneg h.l_one h.l_le h.r_le (z1 := b * deriv (fun s => C.y s q) s) (z2 := b * deriv (deriv fun s => C.y s q) s) (Y1 := Y1)
      (Y2 := Y2)
    (by rw [abs_mul, abs_of_pos hb]; exact h1) (by rw [abs_mul, abs_of_pos hb]; exact h2)
  refine ⟨_, e, ?_, e2, e3⟩
  rw [← e1]
  have ty : ∀ {t : ℝ}, 0 < C.w s t → Twice (fun s => a + b * C.y s t) (fun r => 0 + b * deriv (fun s => C.y s t) r) (0 + b * deriv (deriv fun s => C.y s t) s) s := fun {t} ht =>
    (Twice.const a).add ((Twice.of_smooth (C.y_smooth hs ht)).const_mul b)
  have near : ∀ {t : ℝ}, 0 < C.w s t → (fun s => C.cum s a b t) =ᶠ[𝓝 s] fun s => exp (a + b * C.y s t) := fun {t} ht => by
    filter_upwards [(C.w_smooth t s hs).continuousAt.eventually (lt_mem_nhds ht)] with r hr using C.cum_ahead hr
  have t := (((ty hw).pair (ty hwq) (by have := mul_lt_mul_of_pos_left (C.y_lt hs hw hpq) hb; linarith)).congr
    (g := fun s => pairPart (C.cum s a b p) (C.cum s a b q)) (by filter_upwards [near hw, near hwq] with r h1 h2; rw [h1, h2])).second
  rw [t]
  unfold pairBend
  rw [show -(b * C.c s * (V / C.w s p) * (1 - l)) =
      b * deriv (fun s => C.y s p) s by rw [h.slope]; ring, show b * C.c s * (V / C.w s p) ^ 2 * (-1 + r) = b * deriv (deriv fun s => C.y s p) s by rw [h.bend]; ring]
  simp only [zero_add, C.cum_ahead hw, C.cum_ahead hwq]

end PassChart

section Bounds

variable {x1 p s a b W : ℝ}

/-- **The bounds for Theorem 9b in the far chart, a running unit.** At a coordinate `s > 0` let the time to the age, `w = 1 + s (p - x1)`, be above 0 and at most `W < 0.3`, and
write `β = b / s`, `X = (x1 - p) / w`, `g = 1 / (1 - W)` and `λ = g W |log W|`.
Minus the second derivative of the hazard `u` up to the age, with `(a, b)` held, is `u β X^2 (1 - β - ρ)` with `|ρ| ≤ 2 g W + 2 g W λ + β (2 λ + λ^2)`; and the slope of `b y` has
a size of at most `β X (1 + λ)`. -/
theorem far_running_bend (hs : 0 < s) (hp : p < x1) (hb : 0 < b) (hw : 0 < 1 + s * (p - x1)) (hW : 1 + s * (p - x1) ≤ W) (h3 : W < 0.3) :
    (∃ ρ, deriv (deriv fun s => -farCum x1 s a b p) s = farCum x1 s a b p * (b * (1 / s)) * ((x1 - p) / (1 + s * (p - x1))) ^ 2 * (1 - b * (1 / s) - ρ) ∧
      |ρ| ≤ 2 * (1 / (1 - W)) * W + 2 * (1 / (1 - W)) * W * (1 / (1 - W) * W * |log W|) + b * (1 / s) * (2 * (1 / (1 - W) * W * |log W|) + (1 / (1 - W) * W * |log W|) ^ 2)) ∧
      |b * deriv (fun s => farAge s (p - x1)) s| ≤ b * (1 / s) * ((x1 - p) / (1 + s * (p - x1))) * (1 + 1 / (1 - W) * W * |log W|) := by
  obtain ⟨l, r, M⟩ := far_age_moves hs hp hw hW h3
  exact (farPass x1).running_bend hs hw hb M

/-- **The same in the near chart**, where `w = p - x1 + e^(-s)`, `X = e^(-s) / w`, `β = b` and `λ = 0`: `|ρ| ≤ W / e^(-s)`. -/
theorem near_running_bend (hb : 0 < b) (hw : 0 < p - x1 + exp (-s)) (hW : p - x1 + exp (-s) ≤ W) :
    (∃ ρ, deriv (deriv fun s => -nearCum x1 s a b p) s = nearCum x1 s a b p * b * (exp (-s) / (p - x1 + exp (-s))) ^ 2 * (1 - b - ρ) ∧ |ρ| ≤ W / exp (-s)) ∧
      |b * deriv (fun s => nearAge s (p - x1)) s| ≤ b * (exp (-s) / (p - x1 + exp (-s))) := by
  have := (nearPass x1).running_bend (a := a) (mem_univ s) hw hb (near_age_moves hw hW (exp_pos _) le_rfl)
  simp only [show (nearPass x1).c s = 1 from rfl, mul_one, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, add_zero] at this
  exact this

/-- **The bounds for Theorem 9b, an interval's part** `E` in the log hazards `x < z` at its two ages. With `u = e^x`, `V = e^z` and `j = 1 / (e^(V - u) - 1)`: along any two paths
of `x` and `z` its second derivative is
`E_xx x'^2 + 2 E_xz x' z' + E_zz z'^2 + E_x x'' + E_z z''` with `E_x = -(1 + j) u`, `0 ≤ E_z ≤ (1 + j) u`, `E_xx = -(1 + j) u (1 + j u)`, `E_xz = (1 + j) u j V` and `|E_zz| ≤ u j
(1 + j) V (1 + V (1 + 2 j))`. -/
theorem interval_bends {x z : ℝ} (h : x < z) : ∃ Ez Ezz,
    (∀ {f f1 g g1 : ℝ → ℝ} {f2 g2 t : ℝ}, Twice f f1 f2 t → Twice g g1 g2 t → f t = x → g t = z → deriv (deriv fun r => pairPart (exp (f r)) (exp (g r))) t =
      -((1 + 1 / (exp (exp z - exp x) - 1)) * exp x * (1 + 1 / (exp (exp z - exp x) - 1) * exp x)) * f1 t ^ 2 +
        2 * ((1 + 1 / (exp (exp z - exp x) - 1)) * exp x * (1 / (exp (exp z - exp x) - 1) * exp z)) * f1 t * g1 t + Ezz * g1 t ^ 2 -
        (1 + 1 / (exp (exp z - exp x) - 1)) * exp x * f2 + Ez * g2) ∧
    0 ≤ Ez ∧ Ez ≤ (1 + 1 / (exp (exp z - exp x) - 1)) * exp x ∧
    |Ezz| ≤ exp x * (1 / (exp (exp z - exp x) - 1) * (1 + 1 / (exp (exp z - exp x) - 1)) * exp z * (1 + exp z * (1 + 2 * (1 / (exp (exp z - exp x) - 1))))) := by
  have hV := exp_lt_exp.mpr h
  refine ⟨laterSlope (exp x) (exp z), bendZZ (exp x) (exp z), fun {f f1 g g1 f2 g2 t} hf hg e1 e2 => ?_, (laterSlope_range (exp_pos x) hV).1,
      (laterSlope_range (exp_pos x) hV).2, bendZZ_size (exp_pos x) hV⟩
  subst e1 e2
  exact (hf.pair hg h).second

end Bounds

/-! ## The cells of the page -/

/-- What a function does on a cell only asks for its values there. -/
lemma Run.congr {P P' : ℝ → ℝ} {u v : ℝ} (e : EqOn P P' (Icc u v)) {k : Run} (h : k.Holds P u v) : k.Holds P' u v := by
  cases k with
  | rises => exact StrictMonoOn.congr h e
  | falls => exact StrictAntiOn.congr h e
  | hill =>
    obtain ⟨m, hm, h1, h2⟩ := h
    exact ⟨m, hm, h1.congr (e.mono (Icc_subset_Icc le_rfl hm.2.le)), h2.congr (e.mono (Icc_subset_Icc hm.1.le le_rfl))⟩
  | valley =>
    obtain ⟨m, hm, h1, h2⟩ := h
    exact ⟨m, hm, h1.congr (e.mono (Icc_subset_Icc le_rfl hm.2.le)), h2.congr (e.mono (Icc_subset_Icc hm.1.le le_rfl))⟩

/-- The near chart's `q` is `log s` of the profile's coordinate `s`: what the profile does in `q` it does in `s`. -/
lemma Run.of_exp {P : ℝ → ℝ} {u v : ℝ} {k : Run} (h : k.Holds (fun q => P (exp q)) u v) : k.Holds P (exp u) (exp v) := by
  have mem : ∀ {u v x : ℝ}, x ∈ Icc (exp u) (exp v) → log x ∈ Icc u v ∧ exp (log x) = x := fun {u v x} hx => by
    have h0 := (exp_pos u).trans_le hx.1
    exact ⟨⟨(le_log_iff_exp_le h0).mpr hx.1, (log_le_iff_le_exp h0).mpr hx.2⟩, exp_log h0⟩
  have up : ∀ {u v : ℝ}, StrictMonoOn (fun q => P (exp q)) (Icc u v) → StrictMonoOn P (Icc (exp u) (exp v)) := fun {u v} h x hx y hy hxy => by
    have := h (mem hx).1 (mem hy).1 (log_lt_log ((exp_pos u).trans_le hx.1) hxy)
    simpa only [(mem hx).2, (mem hy).2] using this
  have dn : ∀ {u v : ℝ}, StrictAntiOn (fun q => P (exp q)) (Icc u v) → StrictAntiOn P (Icc (exp u) (exp v)) := fun {u v} h x hx y hy hxy => by
    have := h (mem hx).1 (mem hy).1 (log_lt_log ((exp_pos u).trans_le hx.1) hxy)
    simpa only [(mem hx).2, (mem hy).2] using this
  cases k with
  | rises => exact up h
  | falls => exact dn h
  | hill => obtain ⟨m, hm, h1, h2⟩ := h; exact ⟨exp m, ⟨exp_lt_exp.mpr hm.1, exp_lt_exp.mpr hm.2⟩, up h1, dn h2⟩
  | valley => obtain ⟨m, hm, h1, h2⟩ := h; exact ⟨exp m, ⟨exp_lt_exp.mpr hm.1, exp_lt_exp.mpr hm.2⟩, dn h1, up h2⟩

/-- A function that rises up to `m`, or falls and then rises, and falls beyond it has one peak there, at `m`. -/
lemma peak_at {P : ℝ → ℝ} {u m v : ℝ} (hum : u < m) (hmv : m < v) (h1 : Run.rises.Holds P u m ∨ Run.valley.Holds P u m) (h2 : Run.falls.Holds P m v) {s : ℝ} (hs : s ∈ Ioo u v) :
    IsLocalMax P s ↔ s = m := by
  constructor
  · intro h
    rcases lt_trichotomy s m with c | c | c
    · rcases h1 with h1 | h1
      · exact absurd h ((Run.inside h1).2 (by decide) s ⟨hs.1, c⟩)
      · exact absurd h ((Run.inside h1).2 (by decide) s ⟨hs.1, c⟩)
    · exact c
    · exact absurd h ((Run.inside h2).2 (by decide) s ⟨c, hs.2⟩)
  · rintro rfl
    rcases h1 with h1 | h1
    · exact (Run.border h1 h2 hum hmv).mpr ⟨trivial, id⟩
    · exact (Run.border h1 h2 hum hmv).mpr ⟨trivial, id⟩

namespace PassNumbers

/-- **What the numbers have to be on a cell of the far chart**, from `s0 > 0` to `v`, inside which the offset passes the age `p`, at `1 / (x1 - p)`: inequalities between the
numbers that are worked out for the cell. `c = 1 / s` is between `c0` and `c1`,
the speed `x1 - p` of the time to the age between `v0` and `v1`, that time at most `W < 0.3`; and `lam` and `r1` are `λ` and `ρ_1` of the page, or more. -/
structure FarCell (N : PassNumbers) (x1 p s0 v : ℝ) : Prop where
  age : p < x1
  s0_pos : 0 < s0
  b0_pos : 0 < N.b0
  ahead : 0 < 1 + s0 * (p - x1)
  behind : 1 + v * (p - x1) < 0
  c0_pos : 0 < N.c0
  c_low : N.c0 ≤ 1 / v
  c_high : 1 / s0 ≤ N.c1
  v0_pos : 0 < N.v0
  v_low : N.v0 ≤ x1 - p
  v_high : x1 - p ≤ N.v1
  W_high : 1 + s0 * (p - x1) ≤ N.W
  W_small : N.W < 0.3
  lam_high : 1 / (1 - N.W) * N.W * |log N.W| ≤ N.lam
  r1_high : 2 * (1 / (1 - N.W)) * N.W + 2 * (1 / (1 - N.W)) * N.W * N.lam ≤ N.r1

/-- **The same on a cell of the near chart**, from `s0` to `v`, inside which the offset passes the age `p`, at `-log (x1 - p)`: `c` is 1, `λ` is 0, the speed is `e^(-s)`, and the
time to the age `p - x1 + e^(-s)`. -/
structure NearCell (N : PassNumbers) (x1 p s0 v : ℝ) : Prop where
  age : p < x1
  b0_pos : 0 < N.b0
  ahead : 0 < p - x1 + exp (-s0)
  behind : p - x1 + exp (-v) < 0
  c0_one : N.c0 = 1
  c1_one : N.c1 = 1
  v0_pos : 0 < N.v0
  v_low : N.v0 ≤ exp (-v)
  v_high : exp (-s0) ≤ N.v1
  W_high : p - x1 + exp (-s0) ≤ N.W
  W_small : N.W < 1
  lam_zero : N.lam = 0
  r1_high : N.W / N.v0 ≤ N.r1

variable {N : PassNumbers} {x1 p s0 v : ℝ}

lemma FarCell.order (G : N.FarCell x1 p s0 v) : s0 < 1 / (x1 - p) ∧ 1 / (x1 - p) < v := by
  have hd : 0 < x1 - p := sub_pos.mpr G.age
  rw [lt_div_iff₀ hd, div_lt_iff₀ hd]
  exact ⟨by linarith [G.ahead], by linarith [G.behind]⟩

lemma FarCell.fits (G : N.FarCell x1 p s0 v) : N.Fits (farPass x1) p s0 (1 / (x1 - p)) := by
  have hd : 0 < x1 - p := sub_pos.mpr G.age
  obtain ⟨o1, o2⟩ := G.order
  have hW0 : 0 < N.W := G.ahead.trans_le G.W_high
  have hg : 0 < 1 - N.W := by linarith [G.W_small]
  have way : ∀ s, 1 + s * (p - x1) = (x1 - p) * (1 / (x1 - p) - s) := fun s => by field_simp; ring
  have ah : ∀ s ∈ Ico s0 (1 / (x1 - p)), 0 < 1 + s * (p - x1) ∧ 1 + s * (p - x1) ≤ N.W := fun s hs => by
    refine ⟨by rw [way]; exact mul_pos hd (sub_pos.mpr hs.2), le_trans ?_ G.W_high⟩
    have := mul_le_mul_of_nonpos_right hs.1 (sub_neg.mpr G.age).le; linarith
  refine ⟨G.b0_pos, G.c0_pos, G.v0_pos, by linarith [G.W_small], le_trans (by positivity) G.lam_high, o1, fun s hs => G.s0_pos.trans_le hs.1, ah, ?_, fun s hs => ?_,
      fun s hs => ?_, fun s hs => ?_⟩
  · show 1 + 1 / (x1 - p) * (p - x1) = 0
    rw [way]; ring
  · have h0 := G.s0_pos.trans_le hs.1
    exact ⟨G.c_low.trans (one_div_le_one_div_of_le h0 (hs.2.trans o2).le), (one_div_le_one_div_of_le G.s0_pos hs.1).trans G.c_high⟩
  · show _ ≤ 1 + s * (p - x1) ∧ 1 + s * (p - x1) ≤ _
    rw [way]
    have := (sub_pos.mpr hs.2).le
    exact ⟨mul_le_mul_of_nonneg_right G.v_low this, mul_le_mul_of_nonneg_right G.v_high this⟩
  · obtain ⟨w1, w2⟩ := ah s hs
    obtain ⟨l, r, M⟩ := far_age_moves (G.s0_pos.trans_le hs.1) G.age w1 w2 G.W_small
    refine ⟨x1 - p, l, r, ⟨M.speed, M.l_nonneg, M.l_one, M.l_le.trans G.lam_high, M.r_le.trans (le_trans ?_ G.r1_high), M.slope, M.bend⟩, G.v_low, G.v_high⟩
    have : 0 ≤ 2 * (1 / (1 - N.W)) * N.W := by positivity
    have := mul_le_mul_of_nonneg_left G.lam_high this
    linarith

lemma NearCell.order (G : N.NearCell x1 p s0 v) : s0 < -log (x1 - p) ∧ -log (x1 - p) < v := by
  have hd : 0 < x1 - p := sub_pos.mpr G.age
  constructor
  · rw [lt_neg, log_lt_iff_lt_exp hd]; linarith [G.ahead]
  · rw [neg_lt, lt_log_iff_exp_lt hd]; linarith [G.behind]

lemma NearCell.fits (G : N.NearCell x1 p s0 v) : N.Fits (nearPass x1) p s0 (-log (x1 - p)) := by
  have hd : 0 < x1 - p := sub_pos.mpr G.age
  obtain ⟨o1, o2⟩ := G.order
  set m := -log (x1 - p) with hm
  have em : exp (-m) = x1 - p := by rw [hm, neg_neg, exp_log hd]
  have way : ∀ s, p - x1 + exp (-s) = exp (-s) - exp (-m) := fun s => by rw [em]; ring
  have ah : ∀ s ∈ Ico s0 m, 0 < p - x1 + exp (-s) ∧ p - x1 + exp (-s) ≤ N.W := fun s hs => by
    refine ⟨by rw [way]; exact sub_pos.mpr (exp_lt_exp.mpr (neg_lt_neg hs.2)), le_trans ?_ G.W_high⟩
    have := exp_le_exp.mpr (neg_le_neg hs.1); linarith
  have low : ∀ s ∈ Ico s0 m, N.v0 ≤ exp (-s) := fun s hs => G.v_low.trans (exp_le_exp.mpr (by linarith [hs.2]))
  have high : ∀ s ∈ Ico s0 m, exp (-s) ≤ N.v1 := fun s hs => (exp_le_exp.mpr (neg_le_neg hs.1)).trans G.v_high
  refine ⟨G.b0_pos, by rw [G.c0_one]; exact one_pos, G.v0_pos, G.W_small, G.lam_zero.ge, o1, fun s _ => mem_univ s, ah, ?_, fun s hs => ?_, fun s hs => ?_, fun s hs => ?_⟩
  · show p - x1 + exp (-m) = 0
    rw [em]; ring
  · rw [G.c0_one, G.c1_one]; exact ⟨le_rfl, le_rfl⟩
  · show _ ≤ p - x1 + exp (-s) ∧ p - x1 + exp (-s) ≤ _
    rw [way]
    have hms : 0 < m - s := sub_pos.mpr hs.2
    have e1 : exp (-s) = exp (-m) * exp (m - s) := by rw [← exp_add]; ring_nf
    have e2 : exp (-m) = exp (-s) * exp (-(m - s)) := by rw [← exp_add]; ring_nf
    constructor
    · have k := add_one_le_exp (m - s)
      have : N.v0 * (m - s) ≤ exp (-m) * (m - s) := mul_le_mul_of_nonneg_right (G.v_low.trans (exp_le_exp.mpr (by linarith))) hms.le
      have := mul_le_mul_of_nonneg_left k (exp_pos (-m)).le
      rw [← e1] at this; linarith
    · have k := add_one_le_exp (-(m - s))
      have : exp (-s) * (m - s) ≤ N.v1 * (m - s) := mul_le_mul_of_nonneg_right (high s hs) hms.le
      have := mul_le_mul_of_nonneg_left k (exp_pos (-s)).le
      rw [← e2] at this; linarith
  · obtain ⟨w1, w2⟩ := ah s hs
    have M := near_age_moves w1 w2 G.v0_pos (low s hs)
    exact ⟨exp (-s), 0, _, ⟨M.speed, M.l_nonneg, M.l_one, G.lam_zero.ge, M.r_le.trans G.r1_high, M.slope, M.bend⟩, low s hs, high s hs⟩

end PassNumbers

end Surpyval

namespace Surpyval

open Passing

/-- The offset passes no other age on the cell: each other age at which a unit was last seen running, or an interval starts, is ahead of it at the end of the cell, or passed at
its start. -/
def PassChart.Alone {x1 : ℝ} (C : PassChart x1) (rows : List OffsetRow) (p s0 v : ℝ) : Prop :=
  ∀ row ∈ rows, ∀ t, t ≠ p → (row.seen = .running t ∨ ∃ q, row.seen = .failedBetween t q) → 0 < C.w v t ∨ C.w s0 t ≤ 0

lemma PassChart.Alone.quiet {x1 : ℝ} {C : PassChart x1} {rows : List OffsetRow} {p s0 v : ℝ} (h : C.Alone rows p s0 v) (dom : Icc s0 v ⊆ C.dom) :
    ∀ s ∈ Ioo s0 v, C.Quiet (rowsBeyond p rows) s := fun s hs r hr t ht => by
  obtain ⟨hne, hrow⟩ := beyond_ages hr ht
  have sd : s ∈ C.dom := dom ⟨hs.1.le, hs.2.le⟩
  have hv : v ∈ C.dom := dom ⟨(hs.1.trans hs.2).le, le_rfl⟩
  have h0 : s0 ∈ C.dom := dom ⟨le_rfl, (hs.1.trans hs.2).le⟩
  rcases le_or_gt x1 t with c | c
  · exact .inl (C.ahead s sd t c)
  · rcases h r hrow t hne ht with k | k
    · exact .inl (k.trans_le ((C.anti t c).antitoneOn sd hv hs.2.le))
    · right
      filter_upwards [Ioo_mem_nhds hs.1 hs.2] with q hq
      exact ((C.anti t c).antitoneOn h0 (dom ⟨hq.1.le, hq.2.le⟩) hq.1.le).trans k

/-- The points within `r` standard errors of a line are a convex set. -/
lemma Frame.region_convex (w : Frame) (u v r : ℝ) : Convex ℝ (w.region u v r) := by
  rintro _ ⟨s, hs, x, y, hr, rfl⟩ _ ⟨s', hs', x', y', hr', rfl⟩ i j hi hj hij
  refine ⟨i * s + j * s', convex_Icc u v hs hs' hi hj hij, i * x + j * x', i * y + j * y', ?_, ?_⟩
  · have e : i * r ^ 2 + j * r ^ 2 - ((i * x + j * x') ^ 2 + (i * y + j * y') ^ 2) = i * (r ^ 2 - (x ^ 2 + y ^ 2)) + j * (r ^ 2 - (x' ^ 2 + y' ^ 2)) + i * j * ((x - x') ^ 2 +
      (y - y') ^ 2) := by
      obtain rfl : j = 1 - i := by linarith
      ring
    have h1 := mul_nonneg hi (sub_nonneg.mpr hr)
    have h2 := mul_nonneg hj (sub_nonneg.mpr hr')
    have h3 : 0 ≤ i * j * ((x - x') ^ 2 + (y - y') ^ 2) := by positivity
    have h4 : i * r ^ 2 + j * r ^ 2 = r ^ 2 := by rw [← add_mul, hij, one_mul]
    linarith
  · obtain rfl : j = 1 - i := by linarith
    simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, Prod.mk.injEq, Frame.A, Frame.B]
    refine ⟨trivial, by ring, by ring⟩

/-- What the theorem on a cell gives (`passing_best`), in the form that is asked here: at each offset there is a best `(a, b)`, and it is among those points. -/
lemma best_in_region {w : Frame} {d : Partials} {L L0 X : ℝ → ℝ → ℝ → ℝ} {P : ℝ → ℝ} {u v h r m k B1 B2 f eps : ℝ} (c : Checked w d u v h r m k B1 B2 f eps)
    (hd : d.Of L0 (w.region u v r))
    (small : SmallAcross w X u v r eps) (hL : ∀ s ∈ Icc u v, ∀ a b, 0 < b → L s a b = L0 s a b + X s a b) (tops : ∀ s ∈ Icc u v, OneTop L P s) :
    ∀ s ∈ Icc u v, ∃ a b, (s, a, b) ∈ w.region u v r ∧ 0 < b ∧ ∀ a' b', 0 < b' → L s a' b' ≤ L s a b := fun s hs => by
  obtain ⟨x, y, h1, h2, h3, -⟩ := passing_best c hd small hL tops s hs
  refine ⟨_, _, ⟨s, hs, x, y, h1.trans ?_, rfl⟩, h2, h3⟩
  have h0 : 0 ≤ (f + k * h + eps) / m := div_nonneg (add_nonneg (add_nonneg c.f_nonneg (mul_nonneg c.k_nonneg ((abs_nonneg _).trans (c.half s hs)))) c.eps_nonneg) c.m_pos.le
  exact pow_le_pow_left₀ h0 c.need.le 2

namespace PassNumbers

variable {rows : List OffsetRow} {x1 p s0 v level : ℝ} {N : PassNumbers}

section FarChart

variable (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (G : N.FarCell x1 p s0 v) (alone : (farPass x1).Alone rows p s0 v)
include H start G alone

omit alone start in
lemma far_same : EqOn (offsetProfile rows x1) ((farPass x1).profile rows) (Ici s0) := fun _ hs => profile_is_far H (G.s0_pos.le.trans hs)

/-- **Theorem 9b (a) in the far chart: one peak at the age itself, for shapes below 1.** All units were watched from the start; units were last seen running at `p < x1`, or
intervals start there, and on the cell from `s0` to `v` the offset passes no other such
age. With the numbers `N` of the cell (`FarCell`), if at each `s` up to the passing the best `(a, b)` is where they are right (`At`), the shape is below 1 (`N.high < 1`), the
numbers of the passed units are above 0 (`Rises`), the second derivative in `s` of the likelihood
`L_0` of the rows beyond the age is at least `level` at the best `(a, b)`, held, and `main * up + level > 0`; and if the profile of these rows falls beyond the passing. Then the
profile falls beyond the passing, and before it it rises all the way, or falls and then rises: the
second exactly if its slope at the start of the cell is below 0. So it has one peak inside the cell, at `s = 1 / (x1 - p)`, where the offset is `p`. -/
theorem far_peak_at_age (some : ∃ row ∈ rows, row.seen = .running p ∨ ∃ q, row.seen = .failedBetween p q)
    (best : ∀ s ∈ Icc s0 (1 / (x1 - p)), ∃ a b, N.At (farPass x1) p rows s a b ∧ ∀ a' b', 0 < b' → farLogLik rows x1 s a' b' ≤ farLogLik rows x1 s a b)
    (below : N.high < 1) (R : N.Rises rows p)
    (bend : ∀ s ∈ Ioo s0 (1 / (x1 - p)), ∀ a b, N.At (farPass x1) p rows s a b → (∀ a' b', 0 < b' → farLogLik rows x1 s a' b' ≤ farLogLik rows x1 s a b) →
      level ≤ deriv (deriv fun s => farLogLik (rowsBeyond p rows) x1 s a b) s)
    (total : 0 < N.main * N.up rows p + level) (fall : StrictAntiOn (offsetProfile (rowsBeyond p rows) x1) (Icc (1 / (x1 - p)) v)) :
    (Run.rises.Holds (offsetProfile rows x1) s0 (1 / (x1 - p)) ∨ Run.valley.Holds (offsetProfile rows x1) s0 (1 / (x1 - p))) ∧ Run.falls.Holds (offsetProfile rows x1)
        (1 / (x1 - p)) v ∧
      (∀ s ∈ Ioo s0 v, IsLocalMax (offsetProfile rows x1) s ↔ s = 1 / (x1 - p)) ∧
      ∀ g, HasDerivWithinAt (offsetProfile rows x1) g (Ici s0) s0 →
        (g < 0 → Run.valley.Holds (offsetProfile rows x1) s0 (1 / (x1 - p))) ∧ (0 ≤ g → Run.rises.Holds (offsetProfile rows x1) s0 (1 / (x1 - p))) := by
  obtain ⟨o1, o2⟩ := G.order
  have F := G.fits
  have dom : Icc s0 v ⊆ (farPass x1).dom := fun s hs => G.s0_pos.trans_le hs.1
  have e := far_same H G
  have m0 : 0 < 1 / (x1 - p) := G.s0_pos.trans o1
  obtain ⟨k1, k2, k3⟩ := corner F H start some o2 dom (alone.quiet dom) (fun s hs => by obtain ⟨a, b, B, h⟩ := best s hs; exact ⟨a, b, B, B.b_pos F, h⟩) below R
    (fun s hs a b B h => bend s hs a b B h.2) total (StrictAntiOn.congr fall fun s hs => profile_is_far (beyond_data H) (m0.le.trans hs.1))
  have e1 : EqOn ((farPass x1).profile rows) (offsetProfile rows x1) (Icc s0 (1 / (x1 - p))) := fun s hs => (e hs.1).symm
  have e2 : EqOn ((farPass x1).profile rows) (offsetProfile rows x1) (Icc (1 / (x1 - p)) v) := fun s hs => (e (o1.le.trans hs.1)).symm
  have r1 := k2.imp (Run.congr e1) (Run.congr e1)
  have r2 := Run.congr e2 k3
  refine ⟨r1, r2, fun s hs => peak_at o1 o2 r1 r2 hs, fun g hg => ?_⟩
  exact convex_start o1 (k1.congr e1) r1 hg

/-- **Theorem 9b (b) in the far chart: one peak before the age at most, for shapes above 1.** The data and the cell are those of `far_peak_at_age`. The points `(s, a, b)` of a
convex set `Q` (as those within some standard errors of a line, `Frame.region_convex`) are where the numbers are
right, and at each `s` up to the passing a best `(a, b)` is among them. Let the shapes be between 1 and 2 (`1 < N.low`, `N.high ≤ 2`), the numbers of the passed units above 0
(`Falls`); the second derivative of `L_0` along a line with the step `δ` in `s` and `h` standard errors in `(a, b)`
at most `level δ^2 + 2 held |δ| |h| - under |h|^2` on `Q`; and `under - lost > 0`, `level + (held + cross)^2 / (under - lost) - main * down < 0` (`Turns`). Let the profile of the
rows beyond the age fall beyond the passing. Then

* on the whole cell the profile falls, or rises and then falls: the second exactly if its slope at the start is above 0. So it has one peak inside the cell then, and else none;
* where `L_0` has a slope below 0 in `s` at the best `(a, b)` at the passing, it does so before the passing already: the peak is before the age;
* from a point `s'` before the passing at which the slope of the profile is `g ≥ 0`, it is nowhere on the cell higher than there by more than `g` times the way from `s'` to the
  passing. -/
theorem far_peak_before_age {E : Errors} {Q : Set (ℝ × ℝ × ℝ)} (conv : Convex ℝ Q) (right : ∀ s ∈ Icc s0 (1 / (x1 - p)), ∀ a b, (s, a, b) ∈ Q → N.At (farPass x1) p rows s a b)
    (best : ∀ s ∈ Icc s0 (1 / (x1 - p)), ∃ a b, (s, a, b) ∈ Q ∧ ∀ a' b', 0 < b' → farLogLik rows x1 s a' b' ≤ farLogLik rows x1 s a b)
    (above : 1 < N.low) (two : N.high ≤ 2) (R : N.Falls rows p) (T : N.Turns E rows p)
    (curve : ∀ s ∈ Ioo s0 (1 / (x1 - p)), ∀ a b, (s, a, b) ∈ Q → ∀ δ h0 h1, deriv (deriv fun r => farLogLik (rowsBeyond p rows) x1 (s + r * δ) (a + r * E.da h0 h1)
        (b + r * E.db h0 h1)) 0 ≤
      E.level * δ ^ 2 + 2 * |δ| * (E.held * √(h0 ^ 2 + h1 ^ 2)) - E.under * (h0 ^ 2 + h1 ^ 2))
    (fall : StrictAntiOn (offsetProfile (rowsBeyond p rows) x1) (Icc (1 / (x1 - p)) v)) :
    (Run.falls.Holds (offsetProfile rows x1) s0 v ∨ Run.hill.Holds (offsetProfile rows x1) s0 v) ∧
      (∀ g, HasDerivWithinAt (offsetProfile rows x1) g (Ici s0) s0 → (0 < g → Run.hill.Holds (offsetProfile rows x1) s0 v) ∧ (g ≤ 0 →
          Run.falls.Holds (offsetProfile rows x1) s0 v)) ∧
      ((∀ a b, (1 / (x1 - p), a, b) ∈ Q → (∀ a' b', 0 < b' → farLogLik rows x1 (1 / (x1 - p)) a' b' ≤ farLogLik rows x1 (1 / (x1 - p)) a b) →
          deriv (fun s => farLogLik (rowsBeyond p rows) x1 s a b) (1 / (x1 - p)) < 0) →
        (Run.falls.Holds (offsetProfile rows x1) s0 (1 / (x1 - p)) ∨ Run.hill.Holds (offsetProfile rows x1) s0 (1 / (x1 - p))) ∧ Run.falls.Holds (offsetProfile rows x1)
            (1 / (x1 - p)) v) ∧
      ∀ s' ∈ Ico s0 (1 / (x1 - p)), ∀ g, 0 ≤ g → HasDerivWithinAt (offsetProfile rows x1) g (Ici s') s' →
        ∀ s ∈ Icc s0 v, offsetProfile rows x1 s ≤ offsetProfile rows x1 s' + g * (1 / (x1 - p) - s') := by
  obtain ⟨o1, o2⟩ := G.order
  have F := G.fits
  have dom : Icc s0 v ⊆ (farPass x1).dom := fun s hs => G.s0_pos.trans_le hs.1
  have e := far_same H G
  have m0 : 0 < 1 / (x1 - p) := G.s0_pos.trans o1
  have best' : ∀ s ∈ Icc s0 (1 / (x1 - p)), ∃ a b, (s, a, b) ∈ Q ∧ (farPass x1).IsBest rows s a b := fun s hs => by
    obtain ⟨a, b, q, h⟩ := best s hs; exact ⟨a, b, q, (right s hs a b q).b_pos F, h⟩
  obtain ⟨k0, k1, k3⟩ := PassNumbers.bend F H start o2 dom (alone.quiet dom) conv right best' above two R T curve (
      StrictAntiOn.congr fall fun s hs => profile_is_far (beyond_data H) (m0.le.trans hs.1))
  have e1 : EqOn ((farPass x1).profile rows) (offsetProfile rows x1) (Icc s0 (1 / (x1 - p))) := fun s hs => (e hs.1).symm
  have e2 : EqOn ((farPass x1).profile rows) (offsetProfile rows x1) (Icc (1 / (x1 - p)) v) := fun s hs => (e (o1.le.trans hs.1)).symm
  have c1 : ContinuousOn (offsetProfile rows x1) (Icc s0 (1 / (x1 - p))) := k0.congr fun s hs => (e1 hs).symm
  have c2 := k1.congr e1
  have c3 : StrictAntiOn (offsetProfile rows x1) (Icc (1 / (x1 - p)) v) := Run.congr (k := .falls) e2 k3
  obtain ⟨r1, r2⟩ := concave_run o1 o2 c1 c2 c3
  refine ⟨r1, fun g hg => concave_start o1 o2.le c2 r1 hg, fun down => ⟨r2 ?_, c3⟩, fun s' hs' g hg d => top_bound c2 c3 hs' d hg⟩
  have hm : 1 / (x1 - p) ∈ Icc s0 (1 / (x1 - p)) := ⟨o1.le, le_rfl⟩
  obtain ⟨a, b, q, h⟩ := best' _ hm
  have B := right _ hm a b q
  obtain ⟨s, hs, k⟩ := F.before H start (alone.quiet dom _ ⟨o1, o2⟩) (fun s hs => by obtain ⟨a, b, -, h⟩ := best' s hs; exact ⟨a, b, h⟩) B.a_high B.b_low h above (down a b q h.2)
  exact ⟨s, hs, by rw [e hm.1, e hs.1]; exact k⟩

omit alone in
/-- **The height of a peak at the age, in the far chart**: at the passing the profile is that of the rows beyond the age, on which the offset passes nothing there. So where the
slope of that profile has a size of at most `g` on a stretch from `l` to `r` that the passing is on, the peak is
no higher than it is at any point `s'` of the stretch and `g (r - l)`. (`cell_height` bounds that, too: it can be used of these rows as it is.) -/
theorem far_height_at_age : offsetProfile rows x1 (1 / (x1 - p)) = offsetProfile (rowsBeyond p rows) x1 (1 / (x1 - p)) ∧
    ∀ {l r g : ℝ} {dP : ℝ → ℝ}, 1 / (x1 - p) ∈ Icc l r → (∀ s ∈ Icc l r, HasDerivWithinAt (offsetProfile (rowsBeyond p rows) x1) (dP s) (Icc l r) s) → (∀ s ∈ Icc l r, |dP s| ≤
        g) →
      ∀ s' ∈ Icc l r, offsetProfile rows x1 (1 / (x1 - p)) ≤ offsetProfile (rowsBeyond p rows) x1 s' + g * (r - l) := by
  have m0 : 0 ≤ 1 / (x1 - p) := (G.s0_pos.trans G.order.1).le
  have e : offsetProfile rows x1 (1 / (x1 - p)) = offsetProfile (rowsBeyond p rows) x1 (1 / (x1 - p)) := by
    rw [profile_is_far H m0, profile_is_far (beyond_data H) m0]; exact (farPass x1).profile_beyond start G.fits.passed.le
  exact ⟨e, fun hm d hg s' hs' => by rw [e]; exact slope_bound d hg hs' hm⟩

end FarChart

section NearChart

variable (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (G : N.NearCell x1 p s0 v) (alone : (nearPass x1).Alone rows p s0 v)
include H start G alone

omit alone H start in
lemma near_passing_at : exp (-log (x1 - p)) = 1 / (x1 - p) := by rw [exp_neg, exp_log (sub_pos.mpr G.age), one_div]

/-- **Theorem 9b (a) in the near chart**: as `far_peak_at_age`, on the cell from `s0` to `v` in `q`, that is from `e^s0` to `e^v` in the coordinate of the profile. The peak is at
`q = -log (x1 - p)`, where the offset is `p`. -/
theorem near_peak_at_age (some : ∃ row ∈ rows, row.seen = .running p ∨ ∃ q, row.seen = .failedBetween p q)
    (best : ∀ s ∈ Icc s0 (-log (x1 - p)), ∃ a b, N.At (nearPass x1) p rows s a b ∧ ∀ a' b', 0 < b' → nearLogLik rows x1 s a' b' ≤ nearLogLik rows x1 s a b)
    (below : N.high < 1) (R : N.Rises rows p)
    (bend : ∀ s ∈ Ioo s0 (-log (x1 - p)), ∀ a b, N.At (nearPass x1) p rows s a b → (∀ a' b', 0 < b' → nearLogLik rows x1 s a' b' ≤ nearLogLik rows x1 s a b) →
      level ≤ deriv (deriv fun s => nearLogLik (rowsBeyond p rows) x1 s a b) s)
    (total : 0 < N.main * N.up rows p + level) (fall : StrictAntiOn (fun q => offsetProfile (rowsBeyond p rows) x1 (exp q)) (Icc (-log (x1 - p)) v)) :
    (Run.rises.Holds (offsetProfile rows x1) (exp s0) (1 / (x1 - p)) ∨ Run.valley.Holds (offsetProfile rows x1) (exp s0) (1 / (x1 - p))) ∧
        Run.falls.Holds (offsetProfile rows x1) (1 / (x1 - p)) (exp v) ∧
      (∀ s ∈ Ioo (exp s0) (exp v), IsLocalMax (offsetProfile rows x1) s ↔ s = 1 / (x1 - p)) ∧
      ∀ g, HasDerivWithinAt (fun q => offsetProfile rows x1 (exp q)) g (Ici s0) s0 →
        (g < 0 → Run.valley.Holds (offsetProfile rows x1) (exp s0) (1 / (x1 - p))) ∧ (0 ≤ g → Run.rises.Holds (offsetProfile rows x1) (exp s0) (1 / (x1 - p))) := by
  obtain ⟨o1, o2⟩ := G.order
  have F := G.fits
  have dom : Icc s0 v ⊆ (nearPass x1).dom := fun s _ => mem_univ s
  have e : (nearPass x1).profile rows = fun q => offsetProfile rows x1 (exp q) := funext fun q => (profile_is_near H q).symm
  obtain ⟨k1, k2, k3⟩ := corner F H start some o2 dom (alone.quiet dom) (fun s hs => by obtain ⟨a, b, B, h⟩ := best s hs; exact ⟨a, b, B, B.b_pos F, h⟩) below R
    (fun s hs a b B h => bend s hs a b B h.2) total (StrictAntiOn.congr fall fun s hs => profile_is_near (beyond_data H) s)
  rw [e] at k1 k2 k3
  have at_ := near_passing_at G
  have r1 := k2.imp Run.of_exp Run.of_exp
  have r2 := Run.of_exp k3
  rw [at_] at r1 r2
  have o1' : exp s0 < 1 / (x1 - p) := by rw [← at_]; exact exp_lt_exp.mpr o1
  have o2' : 1 / (x1 - p) < exp v := by rw [← at_]; exact exp_lt_exp.mpr o2
  refine ⟨r1, r2, fun s hs => peak_at o1' o2' r1 r2 hs, fun g hg => ?_⟩
  obtain ⟨q1, q2⟩ := convex_start o1 k1 k2 hg
  rw [← at_]
  exact ⟨fun h => Run.of_exp (q1 h), fun h => Run.of_exp (q2 h)⟩

/-- **Theorem 9b (b) in the near chart**: as `far_peak_before_age`, on the cell from `s0` to `v` in `q`, that is from `e^s0` to `e^v` in the coordinate of the profile. -/
theorem near_peak_before_age {E : Errors} {Q : Set (ℝ × ℝ × ℝ)} (conv : Convex ℝ Q) (right : ∀ s ∈ Icc s0 (-log (x1 - p)), ∀ a b, (s, a, b) ∈ Q → N.At (nearPass x1) p rows s a b)
    (best : ∀ s ∈ Icc s0 (-log (x1 - p)), ∃ a b, (s, a, b) ∈ Q ∧ ∀ a' b', 0 < b' → nearLogLik rows x1 s a' b' ≤ nearLogLik rows x1 s a b)
    (above : 1 < N.low) (two : N.high ≤ 2) (R : N.Falls rows p) (T : N.Turns E rows p)
    (curve : ∀ s ∈ Ioo s0 (-log (x1 - p)), ∀ a b, (s, a, b) ∈ Q → ∀ δ h0 h1, deriv (deriv fun r => nearLogLik (rowsBeyond p rows) x1 (s + r * δ) (a + r * E.da h0 h1)
        (b + r * E.db h0 h1)) 0 ≤
      E.level * δ ^ 2 + 2 * |δ| * (E.held * √(h0 ^ 2 + h1 ^ 2)) - E.under * (h0 ^ 2 + h1 ^ 2))
    (fall : StrictAntiOn (fun q => offsetProfile (rowsBeyond p rows) x1 (exp q)) (Icc (-log (x1 - p)) v)) :
    (Run.falls.Holds (offsetProfile rows x1) (exp s0) (exp v) ∨ Run.hill.Holds (offsetProfile rows x1) (exp s0) (exp v)) ∧
      (∀ g, HasDerivWithinAt (fun q => offsetProfile rows x1 (exp q)) g (Ici s0) s0 →
        (0 < g → Run.hill.Holds (offsetProfile rows x1) (exp s0) (exp v)) ∧ (g ≤ 0 → Run.falls.Holds (offsetProfile rows x1) (exp s0) (exp v))) ∧
      ((∀ a b, (-log (x1 - p), a, b) ∈ Q → (∀ a' b', 0 < b' → nearLogLik rows x1 (-log (x1 - p)) a' b' ≤ nearLogLik rows x1 (-log (x1 - p)) a b) →
          deriv (fun s => nearLogLik (rowsBeyond p rows) x1 s a b) (-log (x1 - p)) < 0) →
        (Run.falls.Holds (offsetProfile rows x1) (exp s0) (1 / (x1 - p)) ∨ Run.hill.Holds (offsetProfile rows x1) (exp s0) (1 / (x1 - p))) ∧
            Run.falls.Holds (offsetProfile rows x1) (1 / (x1 - p)) (exp v)) ∧
      ∀ s' ∈ Ico s0 (-log (x1 - p)), ∀ g, 0 ≤ g → HasDerivWithinAt (fun q => offsetProfile rows x1 (exp q)) g (Ici s') s' →
        ∀ s ∈ Icc s0 v, offsetProfile rows x1 (exp s) ≤ offsetProfile rows x1 (exp s') + g * (-log (x1 - p) - s') := by
  obtain ⟨o1, o2⟩ := G.order
  have F := G.fits
  have dom : Icc s0 v ⊆ (nearPass x1).dom := fun s _ => mem_univ s
  have e : (nearPass x1).profile rows = fun q => offsetProfile rows x1 (exp q) := funext fun q => (profile_is_near H q).symm
  have best' : ∀ s ∈ Icc s0 (-log (x1 - p)), ∃ a b, (s, a, b) ∈ Q ∧ (nearPass x1).IsBest rows s a b := fun s hs => by
    obtain ⟨a, b, q, h⟩ := best s hs; exact ⟨a, b, q, (right s hs a b q).b_pos F, h⟩
  obtain ⟨k0, k1, k3⟩ := PassNumbers.bend F H start o2 dom (alone.quiet dom) conv right best' above two R T curve (
      StrictAntiOn.congr fall fun s hs => profile_is_near (beyond_data H) s)
  have hm : -log (x1 - p) ∈ Icc s0 (-log (x1 - p)) := ⟨o1.le, le_rfl⟩
  obtain ⟨a, b, q, h⟩ := best' _ hm
  have B := right _ hm a b q
  have low := F.before H start (alone.quiet dom _ ⟨o1, o2⟩) (fun s hs => by obtain ⟨a, b, -, h⟩ := best' s hs; exact ⟨a, b, h⟩) B.a_high B.b_low h above
  rw [e] at k0 k1 k3 low
  have at_ := near_passing_at G
  obtain ⟨r1, r2⟩ := concave_run o1 o2 k0 k1 k3
  refine ⟨r1.imp Run.of_exp Run.of_exp, fun g hg => ?_, fun down => ?_, fun s' hs' g hg d => top_bound k1 k3 hs' d hg⟩
  · obtain ⟨q1, q2⟩ := concave_start o1 o2.le k1 r1 hg
    exact ⟨fun h => Run.of_exp (q1 h), fun h => Run.of_exp (q2 h)⟩
  · rw [← at_]
    exact ⟨(r2 (low (down a b q h.2))).imp Run.of_exp Run.of_exp, Run.of_exp (k := .falls) k3⟩

omit alone in
/-- **The height of a peak at the age, in the near chart**: as `far_height_at_age`, with the stretch and the slopes in `q`. -/
theorem near_height_at_age : offsetProfile rows x1 (1 / (x1 - p)) = offsetProfile (rowsBeyond p rows) x1 (1 / (x1 - p)) ∧
    ∀ {l r g : ℝ} {dP : ℝ → ℝ}, -log (x1 - p) ∈ Icc l r → (∀ s ∈ Icc l r, HasDerivWithinAt (fun q => offsetProfile (rowsBeyond p rows) x1 (exp q)) (dP s) (Icc l r) s) →
        (∀ s ∈ Icc l r, |dP s| ≤ g) →
      ∀ s' ∈ Icc l r, offsetProfile rows x1 (1 / (x1 - p)) ≤ offsetProfile (rowsBeyond p rows) x1 (exp s') + g * (r - l) := by
  have at_ := near_passing_at G
  have e : offsetProfile rows x1 (1 / (x1 - p)) = offsetProfile (rowsBeyond p rows) x1 (1 / (x1 - p)) := by
    rw [← at_, profile_is_near H, profile_is_near (beyond_data H)]; exact (nearPass x1).profile_beyond start G.fits.passed.le
  refine ⟨e, fun hm d hg s' hs' => ?_⟩
  have := slope_bound d hg hs' hm
  rw [e, ← at_]; exact this

end NearChart

end PassNumbers

end Surpyval

namespace Surpyval

open Passing

section Links

variable {rows : List OffsetRow} {x1 : ℝ} {on : ℝ → Prop} [DecidablePred on] {w : Frame} {u v h r m k B1 B2 f eps : ℝ}

/-- **The best `(a, b)` on a cell on which ages are passed, far chart**: what `far_peak_at_age` and `far_peak_before_age` ask of it follows from the numbers of the cell for the
ages that are kept (`Checked`, `far_cell`) and those for the ages that are left out (`far_left_changes`). -/
theorem far_best_on_cell (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (hu : 0 ≤ u) (hon : ∀ d, on d → 0 < 1 + v * d)
    (c : Checked w (partsPartials farAges (allParts rows x1 on)) u v h r m k B1 B2 f eps)
    (hd : (partsPartials farAges (allParts rows x1 on)).Of (fun s a b => partsLogLik farAges (allParts rows x1 on) (s, a, b)) (w.region u v r))
    (small : SmallAcross w (fun s a b => (rows.map (OffsetRow.leftOut (farCum x1 s a b) x1 on)).sum) u v r eps) :
    ∀ s ∈ Icc u v, ∃ a b, (s, a, b) ∈ w.region u v r ∧ 0 < b ∧ ∀ a' b', 0 < b' → farLogLik rows x1 s a' b' ≤ farLogLik rows x1 s a b :=
  best_in_region c hd small (fun s hs a b hb => far_split H (hu.trans hs.1) hb fun d h => by
    rcases le_or_gt 0 d with q | q
    · have := mul_nonneg (hu.trans hs.1) q; linarith
    · have := mul_le_mul_of_nonpos_right hs.2 q.le; linarith [hon d h]) fun s hs => far_one_top H start (hu.trans hs.1)

/-- The same in the near chart. -/
theorem near_best_on_cell (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (hon : ∀ d, on d → 0 < d + exp (-v))
    (c : Checked w (partsPartials nearAges (allParts rows x1 on)) u v h r m k B1 B2 f eps)
    (hd : (partsPartials nearAges (allParts rows x1 on)).Of (fun s a b => partsLogLik nearAges (allParts rows x1 on) (s, a, b)) (w.region u v r))
    (small : SmallAcross w (fun s a b => (rows.map (OffsetRow.leftOut (nearCum x1 s a b) x1 on)).sum) u v r eps) :
    ∀ s ∈ Icc u v, ∃ a b, (s, a, b) ∈ w.region u v r ∧ 0 < b ∧ ∀ a' b', 0 < b' → nearLogLik rows x1 s a' b' ≤ nearLogLik rows x1 s a b :=
  best_in_region (P := fun q => offsetProfile rows x1 (exp q)) c hd small (fun s hs a b hb => near_split H hb fun d h => by
    have := exp_le_exp.mpr (neg_le_neg hs.2); linarith [hon d h]) fun s _ => near_one_top H start s

omit [DecidablePred on] in
/-- The second derivative along a line of a sum over parts. -/
lemma parts_line {C : ChartAges} {parts : List (RowPart × ℝ)} {L : ℝ → ℝ → ℝ → ℝ} {s a b : ℝ} (hs : s ∈ Ioo u v) (hb : 0 < b) (e : ∀ r ∈ Icc u v, ∀ a b, 0 < b →
    L r a b = partsLogLik C parts (r, a, b))
    (ah : ∀ r ∈ Icc u v, ∀ k ∈ parts, k.1.Ahead C r) (δ da db : ℝ) :
    deriv (deriv fun r => L (s + r * δ) (a + r * da) (b + r * db)) 0 = partsSecond C parts (s, a, b) (δ, da, db) (δ, da, db) := by
  set P : ℝ × ℝ × ℝ := (s, a, b) with hP
  set ξ : ℝ × ℝ × ℝ := (δ, da, db) with hξ
  have pt : ∀ τ : ℝ, P + τ • ξ = (s + τ * δ, a + τ * da, b + τ * db) := fun τ => by simp [hP, hξ]
  have near : ∀ᶠ τ : ℝ in 𝓝 0, s + τ * δ ∈ Ioo u v ∧ 0 < b + τ * db := by
    have c1 : Tendsto (fun τ : ℝ => s + τ * δ) (𝓝 0) (𝓝 s) := by
      have : Continuous fun τ : ℝ => s + τ * δ := by fun_prop
      simpa using this.tendsto 0
    have c2 : Tendsto (fun τ : ℝ => b + τ * db) (𝓝 0) (𝓝 b) := by
      have : Continuous fun τ : ℝ => b + τ * db := by fun_prop
      simpa using this.tendsto 0
    exact (c1.eventually (Ioo_mem_nhds hs.1 hs.2)).and (c2.eventually (lt_mem_nhds hb))
  have f1 : deriv (fun r => L (s + r * δ) (a + r * da) (b + r * db)) =ᶠ[𝓝 0] fun τ => partsFirst C parts (P + τ • ξ) ξ := by
    filter_upwards [near.eventually_nhds] with τ hτ
    have h0 := hτ.self_of_nhds
    have d : HasDerivAt (fun τ : ℝ => partsLogLik C parts (P + τ • ξ)) (partsFirst C parts (P + τ • ξ) ξ) τ :=
      SlopesAt.line (parts_first (by rw [pt]; exact h0.2) fun k hk => by rw [pt]; exact ah _ ⟨h0.1.1.le, h0.1.2.le⟩ k hk)
    refine (d.congr_of_eventuallyEq ?_).deriv
    filter_upwards [hτ] with r hr
    rw [pt]; exact e _ ⟨hr.1.1.le, hr.1.2.le⟩ _ _ hr.2
  rw [f1.deriv_eq]
  have e0 : P + (0:ℝ) • ξ = P := by simp
  have d : HasDerivAt (fun τ : ℝ => partsFirst C parts (P + τ • ξ) ξ) (partsSecond C parts P ξ ξ) 0 :=
    SlopesAt.line (by rw [e0]; exact parts_second hb (ah s ⟨hs.1.le, hs.2.le⟩) ξ)
  exact d.deriv

omit [DecidablePred on] in
/-- With `(a, b)` held it is the second derivative in the chart's coordinate, which `far_peak_at_age` asks for. -/
lemma held_line (L : ℝ → ℝ → ℝ → ℝ) (s a b : ℝ) : deriv (deriv fun r => L (s + r * 1) (a + r * 0) (b + r * 0)) 0 = deriv (deriv fun s => L s a b) s := by
  have e : (fun r => L (s + r * 1) (a + r * 0) (b + r * 0)) = fun r => (fun s => L s a b) (s + r) := by funext r; simp
  have e1 : deriv (fun r => (fun s => L s a b) (s + r)) = fun r => deriv (fun s => L s a b) (s + r) := by funext r; exact deriv_comp_const_add (f := fun s => L s a b) s r
  rw [e, e1, deriv_comp_const_add (f := deriv fun s => L s a b) s 0, add_zero]

/-- **The second derivatives of the rows beyond the age, far chart**: those along lines, which `far_peak_at_age` and `far_peak_before_age` ask for, are the formulas `partsSecond`
for the ages that are kept, whose ranges over a cell `second_in_range` gives. `rows` stands here for the rows beyond the
age: of those the offset passes none. -/
theorem far_second_on_cell (H : OffsetData rows x1) (hu : 0 ≤ u) (hon : ∀ d, on d → 0 < 1 + v * d) (none : ∀ row ∈ rows, ∀ t, row.HasAge t → 0 < 1 + u * (t - x1) →
    on (t - x1)) {s a b : ℝ} (hs : s ∈ Ioo u v) (hb : 0 < b)
    (δ da db : ℝ) : deriv (deriv fun r => farLogLik rows x1 (s + r * δ) (a + r * da) (b + r * db)) 0 = partsSecond farAges (allParts rows x1 on) (s, a, b) (δ, da, db) (δ, da,
        db) := by
  refine parts_line hs hb (far_on_cell H hu hon none) (fun r hr => allParts_ahead H (fun d hd => ⟨hu.trans hr.1, ?_⟩) fun d h => ⟨hu.trans hr.1, ?_⟩) δ da db
  · have := mul_nonneg (hu.trans hr.1) hd; linarith
  · rcases le_or_gt 0 d with q | q
    · have := mul_nonneg (hu.trans hr.1) q; linarith
    · have := mul_le_mul_of_nonpos_right hr.2 q.le; linarith [hon d h]

/-- The same in the near chart. -/
theorem near_second_on_cell (H : OffsetData rows x1) (hon : ∀ d, on d → 0 < d + exp (-v)) (none : ∀ row ∈ rows, ∀ t, row.HasAge t → 0 < t - x1 + exp (-u) →
    on (t - x1)) {s a b : ℝ} (hs : s ∈ Ioo u v) (hb : 0 < b)
    (δ da db : ℝ) : deriv (deriv fun r => nearLogLik rows x1 (s + r * δ) (a + r * da) (b + r * db)) 0 = partsSecond nearAges (allParts rows x1 on) (s, a, b) (δ, da, db) (δ, da,
        db) := by
  refine parts_line hs hb (near_on_cell H hon none) (fun r hr => allParts_ahead H (fun d hd => ?_) fun d h => ?_) δ da db
  · exact add_pos_of_nonneg_of_pos hd (exp_pos _)
  · have := exp_le_exp.mpr (neg_le_neg hr.2); exact lt_of_lt_of_le (hon d h) (by linarith)

end Links

end Surpyval

#print axioms Surpyval.PassNumbers.far_peak_at_age
#print axioms Surpyval.PassNumbers.near_peak_at_age
#print axioms Surpyval.PassNumbers.far_peak_before_age
#print axioms Surpyval.PassNumbers.near_peak_before_age
#print axioms Surpyval.PassNumbers.far_height_at_age
#print axioms Surpyval.PassNumbers.near_height_at_age
#print axioms Surpyval.PassChart.interval_bend
#print axioms Surpyval.far_running_bend
#print axioms Surpyval.near_running_bend
#print axioms Surpyval.interval_bends
#print axioms Surpyval.far_best_on_cell
#print axioms Surpyval.near_best_on_cell
#print axioms Surpyval.far_second_on_cell
#print axioms Surpyval.near_second_on_cell
