import SurpyvalProofs.LateEntry
import SurpyvalProofs.OffsetRows

/-!
# Late entry: one best scale and shape at each offset, and on which side of 1 the shape is

**Theorem 8a**, and Theorem 10a (c), of `docs/proofs/offsets_mixtures.rst`. The data are failures at known ages and units still running, some
of which may have entered late; no window has an end. The offset is held, below the first failure. Then

* the log-likelihood has one stationary scale and shape at most, and there it is higher than at every other (`offset_stationary_is_best`);
* that shape is above 1 exactly if `offsetGap` is above 0, and below 1 exactly if it is below 0 (`offset_stationary_side`). This number is `G` of the page:
  the mean log age of the failures less the mean of the log over all the time that the units were watched, all ages from the offset;
* so where it is below 0 no peak has a shape of 1 or more (`offset_peak_side`).

The first half is `top_is_best_followed` of `LateEntry.lean` with the ages taken from the offset. What is new is that a stationary point is enough,
and the side of 1.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## Without an offset -/

/-- A stationary point: the slopes in the scale and in the shape are both 0. -/
def IsStationary (rows : List Row) (alpha beta : ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ HasDerivAt (fun a => logLik rows a beta) 0 alpha ∧ HasDerivAt (fun b => logLik rows alpha b) 0 beta

/-- The mean of the log over all the time that the units were watched: `∫ N(t) log t dt / ∫ N(t) dt`, with `N(t)` the count of the units
watched at the age `t`, as a sum over the rows. -/
noncomputable def meanLogWatched (rows : List Row) : ℝ :=
  (rows.map fun row => row.n * ∫ t in row.l..row.last, log t).sum / (rows.map fun row => row.n * (row.last - row.l)).sum

/-- The mean log age of the failures less the mean of the log over the time watched: `G` of the page. -/
noncomputable def ageGap (rows : List Row) : ℝ := meanLogAge rows - meanLogWatched rows

lemma power_deriv {x b : ℝ} (hx : 0 ≤ x) (hb : 0 < b) : HasDerivAt (fun b => x ^ b) (x ^ b * log x) b := by
  rcases hx.eq_or_lt with h | h
  · rw [← h, zero_rpow hb.ne', zero_mul]
    refine (hasDerivAt_const b (0:ℝ)).congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds hb] with y hy using zero_rpow hy.ne'
  · exact ((hasDerivAt_id b).const_rpow h).congr_deriv (by simp only [id, mul_one]; ring)

/-- the slope of `Row.watch` in the shape -/
noncomputable def Row.watchSlope (row : Row) (b : ℝ) : ℝ :=
  ((row.last ^ b * log row.last - row.l ^ b * log row.l) * b - (row.last ^ b - row.l ^ b)) / b ^ 2

lemma watch_deriv {row : Row} (hl : 0 ≤ row.l) (hx : 0 ≤ row.last) {b : ℝ} (hb : 0 < b) :
    HasDerivAt (Row.watch row) (row.watchSlope b) b := by
  unfold Row.watch Row.watchSlope
  refine (((power_deriv hx hb).sub (power_deriv hl hb)).div (hasDerivAt_id b) hb.ne').congr_deriv ?_
  simp only [id, mul_one]; rfl

section
variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed)
include h hf

lemma total_deriv {b : ℝ} (hb : 0 < b) : HasDerivAt (total rows) (rows.map fun row => row.n * row.watchSlope b).sum b := by
  unfold total
  induction rows with
  | nil => simpa using hasDerivAt_const b (0:ℝ)
  | cons r rows ih =>
    simp only [List.map_cons, List.sum_cons]
    have ha := Row.ages (h r List.mem_cons_self) (hf r List.mem_cons_self)
    exact ((watch_deriv ha.2.1 (ha.2.1.trans ha.2.2.1) hb).const_mul r.n).add
      (ih (fun row hrow => h row (List.mem_cons_of_mem _ hrow)) fun row hrow => hf row (List.mem_cons_of_mem _ hrow))

omit h hf in
/-- At the shape 1 the slope is over the time watched, and the hazard that time. -/
lemma total_one : total rows 1 = (rows.map fun row => row.n * (row.last - row.l)).sum ∧
    (rows.map fun row => row.n * row.watchSlope 1).sum = (rows.map fun row => row.n * ∫ t in row.l..row.last, log t).sum := by
  refine ⟨?_, ?_⟩
  · unfold total Row.watch; simp
  · congr 1
    refine List.map_congr_left fun row _ => ?_
    unfold Row.watchSlope
    rw [integral_log]; simp only [rpow_one, one_pow, mul_one, div_one]; ring

variable (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)
include hd

/-- The highest value at each shape is strictly concave in the shape. -/
lemma ridge_strict : StrictConcaveOn ℝ (Ioi 0) (ridge rows) := by
  have hs := strict_followed h hf hd
  refine ⟨convex_Ioi 0, fun b1 hb1 b2 hb2 hne s t hs0 ht0 hst => ?_⟩
  have hb1 : 0 < b1 := hb1
  have hb2 : 0 < b2 := hb2
  have k := hs.2 (x := (b1, log (failedWeight rows / total rows b1))) hb1 (y := (b2, log (failedWeight rows / total rows b2))) hb2
    (fun e => hne (Prod.mk.inj e).1) hs0 ht0 hst
  simp only [smul_eq_mul] at k ⊢
  rw [eq_ridge h hf hd hb1, eq_ridge h hf hd hb2] at k
  exact k.trans_le (le_ridge h hf hd (by positivity : 0 < s * b1 + t * b2) _)

lemma ridge_deriv {b : ℝ} (hb : 0 < b) : HasDerivAt (ridge rows)
    (failedWeight rows * (meanLogAge rows - (rows.map fun row => row.n * row.watchSlope b).sum / total rows b)) b := by
  have k := (((total_deriv h hf hb).log (total_pos h hf hd hb).ne').sub ((hasDerivAt_id b).mul_const (meanLogAge rows)))
  have k2 := (((k.const_sub (log (failedWeight rows))).sub_const (meanLogAge rows)).sub_const 1).const_mul (failedWeight rows)
  refine (k2.congr_of_eventuallyEq ?_).congr_deriv (by ring)
  filter_upwards [lt_mem_nhds hb] with y hy
  unfold ridge
  rw [log_scaled h hf hd hy]; rfl

/-- The log-likelihood in the scale and the shape. -/
lemma logLik_followed {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : logLik rows a b =
    failedWeight rows * (log b - b * log a + b * meanLogAge rows - meanLogAge rows) - b * exp (-(b * log a)) * total rows b := by
  have e := sum_followed h hf (failedWeight_pos h hf hd).ne' (log (b * a ^ (-b))) hb
  have hp : a ^ (-b) = exp (-(b * log a)) := by rw [rpow_def_of_pos ha]; ring_nf
  rw [scaleOf_chart a b ha hb, exp_log (by positivity), log_mul hb.ne' (by positivity), hp, log_exp] at e
  rw [e]; ring

lemma slope_scale {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : HasDerivAt (fun a => logLik rows a b)
    (b / a * (b * exp (-(b * log a)) * total rows b - failedWeight rows)) a := by
  have k1 := (hasDerivAt_log ha.ne').const_mul b
  have k2 := (((k1.const_sub (log b)).add_const (b * meanLogAge rows)).sub_const (meanLogAge rows)).const_mul (failedWeight rows)
  have k3 := ((k1.neg.exp).const_mul b).mul_const (total rows b)
  refine ((k2.sub k3).congr_of_eventuallyEq ?_).congr_deriv ?_
  · filter_upwards [lt_mem_nhds ha] with y hy using logLik_followed h hf hd hy hb
  · have e : (-fun y => b * log y) a = -(b * log a) := rfl
    rw [e]; field_simp; ring

lemma slope_shape {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : HasDerivAt (fun b => logLik rows a b)
    (failedWeight rows * (b⁻¹ - log a + meanLogAge rows) - (exp (-(b * log a)) * total rows b - b * log a * exp (-(b * log a)) * total rows b +
      b * exp (-(b * log a)) * (rows.map fun row => row.n * row.watchSlope b).sum)) b := by
  have k1 := (hasDerivAt_id b).mul_const (log a)
  have k2 := ((((hasDerivAt_log hb.ne').sub k1).add ((hasDerivAt_id b).mul_const (meanLogAge rows))).sub_const (meanLogAge rows)).const_mul
    (failedWeight rows)
  have k3 := ((hasDerivAt_id b).mul k1.neg.exp).mul (total_deriv h hf hb)
  refine ((k2.sub k3).congr_of_eventuallyEq ?_).congr_deriv ?_
  · filter_upwards [lt_mem_nhds hb] with y hy using logLik_followed h hf hd ha hy
  · have e : (-fun y => id y * log a) b = -(b * log a) := rfl
    simp only [Pi.mul_apply, id] at e ⊢
    rw [e]; ring

/-- At a stationary point the scale is the best for the shape, and the shape is stationary for the highest value. -/
lemma stationary_ridge {alpha beta : ℝ} (hs : IsStationary rows alpha beta) :
    logLik rows alpha beta = ridge rows beta ∧ HasDerivAt (ridge rows) 0 beta := by
  obtain ⟨ha, hb, s1, s2⟩ := hs
  have hT := total_pos h hf hd hb
  have hR := failedWeight_pos h hf hd
  have e1 := (slope_scale h hf hd ha hb).unique s1
  have e2 := (slope_shape h hf hd ha hb).unique s2
  set u := exp (-(beta * log alpha)) with hu
  have hu0 : 0 < u := exp_pos _
  have e3 : beta * u * total rows beta = failedWeight rows := by
    rcases mul_eq_zero.mp e1 with h0 | h0
    · exact absurd h0 (by positivity)
    · linarith
  have e4 : meanLogAge rows - (rows.map fun row => row.n * row.watchSlope beta).sum / total rows beta = 0 := by
    have k : failedWeight rows * (meanLogAge rows - (rows.map fun row => row.n * row.watchSlope beta).sum / total rows beta) = 0 := by
      have k1 : failedWeight rows * ((rows.map fun row => row.n * row.watchSlope beta).sum / total rows beta) =
          beta * u * (rows.map fun row => row.n * row.watchSlope beta).sum := by rw [← e3]; field_simp
      have k2 : failedWeight rows * beta⁻¹ = u * total rows beta := by rw [← e3]; field_simp
      have k3 : failedWeight rows * log alpha = beta * log alpha * u * total rows beta := by rw [← e3]; ring
      rw [mul_sub, k1]
      linarith
    exact (mul_eq_zero.mp k).resolve_left hR.ne'
  refine ⟨?_, (ridge_deriv h hf hd hb).congr_deriv (by rw [e4, mul_zero])⟩
  have k := eq_ridge h hf hd hb
  rw [← k, ← scaleOf_chart alpha beta ha hb]
  congr 2
  rw [rpow_def_of_pos ha, show log alpha * -beta = -(beta * log alpha) by ring, ← e3]
  rw [← hu]; congr 2; field_simp

/-- **A stationary point is higher than every other Weibull.** So there is one at most. -/
theorem stationary_is_best {alpha beta : ℝ} (hs : IsStationary rows alpha beta) :
    ∀ a b : ℝ, 0 < a → 0 < b → (a, b) ≠ (alpha, beta) → logLik rows a b < logLik rows alpha beta := by
  obtain ⟨e, d⟩ := stationary_ridge h hf hd hs
  have best : ∀ b, 0 < b → ridge rows b ≤ ridge rows beta := by
    intro b hb
    have hc : StrictConcaveOn ℝ (Ioi 0) (ridge rows) := ridge_strict h hf hd
    have hb0 : 0 < beta := hs.2.1
    rcases lt_trichotomy b beta with hlt | rfl | hlt
    · have := hc.lt_slope_of_hasDerivAt (show b ∈ Ioi 0 from hb) (show beta ∈ Ioi 0 from hb0) hlt d
      rw [slope_def_field, lt_div_iff₀ (by linarith)] at this; linarith
    · exact le_rfl
    · have := hc.slope_lt_of_hasDerivAt (show beta ∈ Ioi 0 from hb0) (show b ∈ Ioi 0 from hb) hlt d
      rw [slope_def_field, div_lt_iff₀ (by linarith)] at this; linarith
  have isBest : IsBest rows alpha beta := ⟨hs.1, hs.2.1, fun a b ha hb => by
    rw [e]
    refine le_trans ?_ (best b hb)
    have := le_ridge h hf hd hb (log (b * a ^ (-b)))
    rwa [scaleOf_chart a b ha hb] at this⟩
  exact top_is_best_followed h hf hd isBest.isTop

/-- **The side of 1.** The shape of a stationary point is above 1 exactly if `ageGap` is above 0, and below 1 exactly if it is below 0. -/
theorem stationary_side {alpha beta : ℝ} (hs : IsStationary rows alpha beta) :
    (1 < beta ↔ 0 < ageGap rows) ∧ (beta < 1 ↔ ageGap rows < 0) := by
  obtain ⟨-, d⟩ := stationary_ridge h hf hd hs
  have hR := failedWeight_pos h hf hd
  have d1 := ridge_deriv h hf hd one_pos
  rw [total_one.1, total_one.2] at d1
  have d1 : HasDerivAt (ridge rows) (failedWeight rows * ageGap rows) 1 := d1
  have hc : StrictConcaveOn ℝ (Ioi 0) (ridge rows) := ridge_strict h hf hd
  have hb : beta ∈ Ioi (0:ℝ) := hs.2.1
  have h1 : (1:ℝ) ∈ Ioi (0:ℝ) := mem_Ioi.mpr one_pos
  have up : 1 < beta → 0 < ageGap rows := fun hlt => by
    have k := (hc.lt_slope_of_hasDerivAt h1 hb hlt d).trans (hc.slope_lt_of_hasDerivAt h1 hb hlt d1)
    exact (mul_pos_iff_of_pos_left hR).mp k
  have down : beta < 1 → ageGap rows < 0 := fun hlt => by
    have k := (hc.lt_slope_of_hasDerivAt hb h1 hlt d1).trans (hc.slope_lt_of_hasDerivAt hb h1 hlt d)
    by_contra hc'
    exact absurd k (not_lt.mpr (mul_nonneg hR.le (not_lt.mp hc')))
  have same : beta = 1 → ageGap rows = 0 := fun e => by
    subst e
    exact (mul_eq_zero.mp (d1.unique d)).resolve_left hR.ne'
  refine ⟨⟨up, fun h0 => ?_⟩, ⟨down, fun h0 => ?_⟩⟩
  · rcases lt_trichotomy beta 1 with hlt | e | hlt
    · exact absurd (down hlt) (not_lt.mpr h0.le)
    · exact absurd (same e) h0.ne'
    · exact hlt
  · rcases lt_trichotomy beta 1 with hlt | e | hlt
    · exact hlt
    · exact absurd (same e) h0.ne
    · exact absurd (up hlt) (not_lt.mpr h0.le)

/-- A top is stationary. -/
lemma IsTop.isStationary {alpha beta : ℝ} (ht : IsTop rows alpha beta) : IsStationary rows alpha beta := by
  obtain ⟨ha, hb, ht⟩ := ht
  have d1 := slope_scale h hf hd ha hb
  have d2 := slope_shape h hf hd ha hb
  have m1 : IsLocalMax (fun a => logLik rows a beta) alpha := by
    have c : ContinuousAt (fun a : ℝ => (a, beta)) alpha := continuousAt_id.prodMk continuousAt_const
    exact c.eventually ht
  have m2 : IsLocalMax (fun b => logLik rows alpha b) beta := by
    have c : ContinuousAt (fun b : ℝ => (alpha, b)) beta := continuousAt_const.prodMk continuousAt_id
    exact c.eventually ht
  exact ⟨ha, hb, d1.congr_deriv (m1.hasDerivAt_eq_zero d1), d2.congr_deriv (m2.hasDerivAt_eq_zero d2)⟩

end

/-! ## With an offset -/

/-- A failure at a known age or a unit still running, in a window without an end. The unit may have entered late. -/
def OffsetRow.Followed (row : OffsetRow) : Prop :=
  row.r = ⊤ ∧ ∃ x, row.seen = .failedAt x ∨ row.seen = .running x

/-- A stationary scale and shape at the held offset `gamma`: the slopes in both are 0. -/
def IsOffsetStationary (rows : List OffsetRow) (gamma alpha beta : ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ HasDerivAt (fun a => offsetLogLik rows gamma a beta) 0 alpha ∧
    HasDerivAt (fun b => offsetLogLik rows gamma alpha b) 0 beta

/-- `G(gamma)` of Theorem 8a: the mean of `log (x - gamma)` over the failures, less the mean of `log (t - gamma)` over all the time after the
offset that the units were watched. (An age before the offset counts as the offset itself, `OffsetRow.less`.) -/
noncomputable def offsetGap (rows : List OffsetRow) (gamma : ℝ) : ℝ := ageGap (rows.map (OffsetRow.less gamma))

section Offset

variable {rows : List OffsetRow} (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed)
  (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) {gamma : ℝ} (hg : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → gamma < x)
include h hf hg

omit h in
lemma followed_after : ∀ row ∈ rows, row.After gamma := fun row hrow => by
  obtain ⟨hr, x, e | e⟩ := hf row hrow
  · unfold OffsetRow.After OffsetRow.knownBy; rw [e]; exact WithTop.coe_lt_coe.mpr (hg row hrow x e)
  · unfold OffsetRow.After OffsetRow.knownBy; rw [e]; simp only [hr]; exact WithTop.coe_lt_top _

lemma moved_legal : (∀ row ∈ rows.map (OffsetRow.less gamma), row.Legal) ∧ ∀ row ∈ rows.map (OffsetRow.less gamma), row.Followed := by
  refine ⟨fun r hr => ?_, fun r hr => ?_⟩ <;> obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hr
  · exact OffsetRow.less_legal (h row hrow) (followed_after hf hg row hrow)
  · obtain ⟨hr, x, e | e⟩ := hf row hrow
    · exact ⟨by simp [OffsetRow.less, hr], max (x - gamma) 0, Or.inl (by simp only [OffsetRow.less, e])⟩
    · exact ⟨by simp [OffsetRow.less, hr], max (x - gamma) 0, Or.inr (by simp only [OffsetRow.less, e])⟩

omit h hf hg in
include hd in
lemma moved_failure (gamma : ℝ) : ∃ row ∈ rows.map (OffsetRow.less gamma), ∃ x, row.seen = .failedAt x := by
  obtain ⟨row, hrow, x, e⟩ := hd
  exact ⟨_, List.mem_map_of_mem hrow, max (x - gamma) 0, by simp only [OffsetRow.less, e]⟩

omit h in
lemma moved_stationary {alpha beta : ℝ} (hs : IsOffsetStationary rows gamma alpha beta) :
    IsStationary (rows.map (OffsetRow.less gamma)) alpha beta := by
  obtain ⟨ha, hb, s1, s2⟩ := hs
  have e := followed_after hf hg
  refine ⟨ha, hb, ?_, ?_⟩
  · refine s1.congr_of_eventuallyEq (Eventually.of_forall fun a => ?_)
    exact (offsetLogLik_less hb e).symm
  · refine s2.congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds hb] with b hb'
    exact (offsetLogLik_less hb' e).symm

include hd

/-- **Theorem 8a, the first half.** The data are failures at known ages and units still running, each watched from the start or from an age of its own, in windows
without an end, with a failure among them. The offset `gamma` is held below every failure. If the slopes of the log-likelihood in the
scale and in the shape are both 0 at `(alpha, beta)`, it is lower at every other scale and shape. So there is one such point at most, and it is the best for that offset. -/
theorem offset_stationary_is_best {alpha beta : ℝ} (hs : IsOffsetStationary rows gamma alpha beta) :
    ∀ a b : ℝ, 0 < a → 0 < b → (a, b) ≠ (alpha, beta) → offsetLogLik rows gamma a b < offsetLogLik rows gamma alpha beta := by
  intro a b ha hb hne
  have e := followed_after hf hg
  rw [offsetLogLik_less hb e, offsetLogLik_less hs.2.1 e]
  exact stationary_is_best (moved_legal h hf hg).1 (moved_legal h hf hg).2 (moved_failure hd gamma) (moved_stationary hf hg hs) a b ha hb hne

/-- **Theorem 8a, the second half.** On the same data the shape of that point is above 1 exactly if `offsetGap` is above 0, and below 1 exactly if it is
below 0. -/
theorem offset_stationary_side {alpha beta : ℝ} (hs : IsOffsetStationary rows gamma alpha beta) :
    (1 < beta ↔ 0 < offsetGap rows gamma) ∧ (beta < 1 ↔ offsetGap rows gamma < 0) :=
  stationary_side (moved_legal h hf hg).1 (moved_legal h hf hg).2 (moved_failure hd gamma) (moved_stationary hf hg hs)

/-- **Theorem 10a (c).** A peak in the offset, the scale and the shape at once has a shape above 1 exactly if `offsetGap` at its offset is above 0, and below 1
exactly if it is below 0. So over offsets at which the number is below 0 there is no peak with a shape of 1 or more. And at its offset no other scale and shape is as good. -/
theorem offset_peak_side {alpha beta : ℝ} (hp : IsOffsetPeak rows gamma alpha beta) :
    ((1 < beta ↔ 0 < offsetGap rows gamma) ∧ (beta < 1 ↔ offsetGap rows gamma < 0)) ∧
      ∀ a b : ℝ, 0 < a → 0 < b → (a, b) ≠ (alpha, beta) → offsetLogLik rows gamma a b < offsetLogLik rows gamma alpha beta := by
  obtain ⟨ha, hb, hp⟩ := hp
  have e := followed_after hf hg
  have c : ContinuousAt (fun p : ℝ × ℝ => (gamma, p.1, p.2)) (alpha, beta) := by fun_prop
  have top : IsTop (rows.map (OffsetRow.less gamma)) alpha beta := by
    refine ⟨ha, hb, ?_⟩
    have pos : ∀ᶠ p : ℝ × ℝ in 𝓝 (alpha, beta), 0 < p.2 := continuousAt_snd.eventually (lt_mem_nhds hb)
    filter_upwards [c.eventually hp, pos] with p h1 h2
    rw [← offsetLogLik_less h2 e, ← offsetLogLik_less hb e]; exact h1
  have k1 := (moved_legal h hf hg).1
  have k2 := (moved_legal h hf hg).2
  have k3 := moved_failure hd gamma
  refine ⟨stationary_side k1 k2 k3 (IsTop.isStationary k1 k2 k3 top), fun a b ha' hb' hne => ?_⟩
  rw [offsetLogLik_less hb' e, offsetLogLik_less hb e]
  exact top_is_best_followed k1 k2 k3 top a b ha' hb' hne

end Offset

end Surpyval

#print axioms Surpyval.offset_stationary_is_best
#print axioms Surpyval.offset_stationary_side
#print axioms Surpyval.offset_peak_side
