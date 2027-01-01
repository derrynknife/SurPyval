import SurpyvalProofs.MeasureWindowGumbel
import SurpyvalProofs.MeasureWindowOne
import SurpyvalProofs.MeasureWindowTilts

/-!
# Units seen through windows: that there is a best answer, by the limits alone

Theorem 36c, part 2, of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MSE"`), for the Weibull, the Gumbel and the GumbelLEV, and with the shape
held. By Theorem 35 there is a best answer if some member is no worse than every limit law. The package shows that (`_off_the_limits`) from finitely many numbers, and these are
the ones here. With the ages of the Weibull (for a Gumbel the exponentials of its ages) the limit laws are

* the steps, with 0 at every age and 1 at every age: the step at the age of each point, with the mean of the plotted chances there, is enough (`steps_by_means`);
* the power laws, `powerTo β`, for the shapes `β` from 0 on. That at `β = 0` is the corner `h = 0`, `β = 0`, and at `β = ∞` the chance is 0;
* the limits with `β = 0`. Points without a start (`a i = 0`) and others can be there together, and then there are two lines of them:
  `evenZero (goneTo h)`, in which the points with neither a start nor an end have the chance `1 - exp (-h)`, those without a start that have an end the chance 1, and the others
  no hazard beside them (`log (x / a) / log (b / a)`, and 0 without an end); and `evenTo l`, in which all points without a start have the chance 1 and the others the even
  hazard `l`. The first is asked for only if some point has no start, and the second only if some point has one.

In the plane of `(h, β)` of Theorem 36 these lines are its two sides (`plane_power`, `plane_lone`, `plane_even`), but for the points with a start beside others without one.

Along each of these lines the chance at a point goes one way, so over a range of the line it is between its values at the two ends of the range (`power_between`,
`lone_between`, `even_between`), and the sum of squares is no less than `rangeBound`, Theorem 36, part 1. `LineAbove` is that ranges cover a line from 0 on, over each of which
this number is `s` or more, and `LimitsAbove` is that for the lines, and the steps.

* `limits_above`: then **every** limit law of Theorem 35 has a sum of squares of `s` or more; none is left out.
* `best_by_limits`, `gumbel_best_by_limits`, `lev_best_by_limits`: if `s` is the sum of squares of a member, or more, there is a best answer.
* `line_best_by_limits`: the same with the shape held (an Exponential, a Rayleigh), where the limits are two.
-/

open Real Set

namespace Surpyval.MeasureWindowByLimits

open MeasureWindowSquares MeasureWindowCorners MeasureWindowOne MeasureWindowGumbel
open MeasureWindowTilts (meanAt steps_by_means)

set_option linter.unusedSectionVars false

/-! ## The limits that are not steps, as lines -/

/-- `1 - exp (-h)`, and 1 for an infinite `h`. -/
noncomputable def goneTo : WithTop ℝ → ℝ
  | ⊤ => 1
  | (h : ℝ) => gone h

/-- The chance under the power law `β`, for `0 ≤ β ≤ ∞`. At `β = 0` it is the limit `log (x / a) / log (b / a)`, 1 for a point without a start that has an end, and 0 for one
without an end; at `β = ∞` it is 0. -/
noncomputable def powerTo (β : WithTop ℝ) (a x : ℝ) (b : WithTop ℝ) : ℝ :=
  match β with
  | ⊤ => 0
  | (β : ℝ) => if β = 0 then evenZero 0 a x b else powerLaw β a x b

/-- The chance under the even hazard `l`, for `0 ≤ l ≤ ∞`, where the points without a start (`a = 0`) all have the chance 1. At `l = 0` the others have
`log (x / a) / log (b / a)`, and 0 without an end; at `l = ∞` they have 1. -/
noncomputable def evenTo (l : WithTop ℝ) (a x : ℝ) (b : WithTop ℝ) : ℝ :=
  match l with
  | ⊤ => 1
  | (l : ℝ) => if l = 0 then evenZero 1 a x b else evenHazard l a x b

section One

variable {a x u t : ℝ} {b v : WithTop ℝ}

lemma goneTo_coe (h : ℝ) : goneTo h = gone h := rfl

/-- `goneTo` rises. -/
lemma goneTo_rises (h : (t : WithTop ℝ) ≤ v) : gone t ≤ goneTo v := by
  induction v using WithTop.recTopCoe with
  | top => exact (gone_lt_one t).le
  | coe v => exact gone_mono (WithTop.coe_le_coe.mp h)

lemma powerTo_top : powerTo t a x ⊤ = 0 := by
  change (if t = 0 then evenZero 0 a x ⊤ else powerLaw t a x ⊤) = 0
  split_ifs
  · simp [evenZero]
  · rfl

lemma powerTo_coe (c : ℝ) : powerTo t a x c = part t a x c := by
  change (if t = 0 then evenZero 0 a x c else powerLaw t a x c) = _
  rw [part]
  split_ifs with h h'
  · simp [evenZero, h']
  · simp [evenZero, h']
  · rfl

/-- **The power law's chance falls as `β` rises**, so over a range of `β` it is between its values at the two ends. -/
theorem power_between (ha : 0 ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) (u0 : 0 ≤ u) (h1 : u ≤ t) (h2 : (t : WithTop ℝ) ≤ v) :
    powerTo v a x b ≤ powerTo t a x b ∧ powerTo t a x b ≤ powerTo u a x b := by
  have t0 := u0.trans h1
  induction b using WithTop.recTopCoe with
  | top =>
    rw [powerTo_top, powerTo_top]
    refine ⟨?_, le_rfl⟩
    induction v using WithTop.recTopCoe with
    | top => exact le_rfl
    | coe v => rw [powerTo_top]
  | coe c =>
    have hb := (WithTop.coe_lt_coe.mp hb).le
    rw [powerTo_coe, powerTo_coe]
    refine ⟨?_, part_falls ha hx hb u0 h1⟩
    induction v using WithTop.recTopCoe with
    | top => exact (part_mem' ha hx hb t0).1.le
    | coe v => rw [powerTo_coe]; exact part_falls ha hx hb t0 (WithTop.coe_le_coe.mp h2)

/-- The chance of a point with neither a start nor an end rises with `h`, and the others do not change. -/
theorem lone_between (h1 : u ≤ t) (h2 : (t : WithTop ℝ) ≤ v) :
    evenZero (goneTo u) a x b ≤ evenZero (goneTo t) a x b ∧ evenZero (goneTo t) a x b ≤ evenZero (goneTo v) a x b := by
  induction b using WithTop.recTopCoe with
  | top =>
    simp only [evenZero]
    split_ifs
    · exact ⟨gone_mono h1, goneTo_rises h2⟩
    · exact ⟨le_rfl, le_rfl⟩
  | coe c => exact ⟨le_rfl, le_rfl⟩

/-- For a point without a start it is 1. -/
lemma evenTo_lone (l : WithTop ℝ) (ht : 0 ≤ l) : evenTo l 0 x b = 1 := by
  induction l using WithTop.recTopCoe with
  | top => rfl
  | coe l =>
    change (if l = 0 then evenZero 1 0 x b else evenHazard l 0 x b) = 1
    split_ifs with h
    · induction b using WithTop.recTopCoe with
      | top => simp [evenZero]
      | coe c => simp [evenZero]
    · exact evenHazard_start (lt_of_le_of_ne (WithTop.coe_le_coe.mp ht) (Ne.symm h)) x b

/-- For one with a start it is a chance by the hazard `l log (b / a)` of the window and the share of the age in it. -/
lemma evenTo_coe {c : ℝ} (ha : 0 < a) (hx : a < x) (hb : x < c) (ht : 0 ≤ t) : evenTo t a x c = byShare (t * log (c / a)) (log (x / a) / log (c / a)) := by
  have lc := log_pos ((one_lt_div ha).mpr (hx.trans hb))
  change (if t = 0 then evenZero 1 a x c else evenHazard t a x c) = _
  split_ifs with h
  · rw [h, zero_mul, byShare, ite_eq_left rfl]; simp only [evenZero, ite_eq_right ha.ne']
  · have e : ∀ {y : ℝ}, 0 < y → 1 - (a / y) ^ t = gone (t * log (y / a)) := fun {y} hy => by
      rw [gone, rpow_def_of_pos (div_pos ha hy), ← inv_div y, log_inv]; congr 2; ring
    have t0 := lt_of_le_of_ne ht (Ne.symm h)
    change (1 - (a / x) ^ t) / (1 - (a / c) ^ t) = _
    rw [byShare_of_pos (mul_pos t0 lc), e (ha.trans hx), e (ha.trans (hx.trans hb))]
    congr 2; field_simp

lemma evenTo_top (ha : 0 < a) (hx : a < x) : evenTo t a x ⊤ = gone (t * log (x / a)) := by
  change (if t = 0 then evenZero 1 a x ⊤ else evenHazard t a x ⊤) = _
  split_ifs with h
  · rw [h, zero_mul, gone_zero]; simp only [evenZero, ite_eq_right ha.ne']
  · change 1 - (a / x) ^ t = _
    rw [gone, rpow_def_of_pos (div_pos ha (ha.trans hx)), ← inv_div x, log_inv]; congr 2; ring

/-- **The even hazard's chance rises with `l`**, so over a range of `l` it is between its values at the two ends. -/
theorem even_between (ha : 0 ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) (u0 : 0 ≤ u) (h1 : u ≤ t) (h2 : (t : WithTop ℝ) ≤ v) :
    evenTo u a x b ≤ evenTo t a x b ∧ evenTo t a x b ≤ evenTo v a x b := by
  have t0 := u0.trans h1
  have v0 : (0 : WithTop ℝ) ≤ v := (WithTop.coe_le_coe.mpr t0).trans h2
  rcases ha.eq_or_lt with rfl | ha
  · rw [evenTo_lone _ (WithTop.coe_le_coe.mpr u0), evenTo_lone _ (WithTop.coe_le_coe.mpr t0), evenTo_lone _ v0]; exact ⟨le_rfl, le_rfl⟩
  have lx := log_pos ((one_lt_div ha).mpr hx)
  induction b using WithTop.recTopCoe with
  | top =>
    rw [evenTo_top ha hx, evenTo_top ha hx]
    refine ⟨gone_mono (mul_le_mul_of_nonneg_right h1 lx.le), ?_⟩
    induction v using WithTop.recTopCoe with
    | top => exact (gone_lt_one _).le
    | coe v => rw [evenTo_top ha hx]; exact gone_mono (mul_le_mul_of_nonneg_right (WithTop.coe_le_coe.mp h2) lx.le)
  | coe c =>
    have hb := WithTop.coe_lt_coe.mp hb
    have lc := log_pos ((one_lt_div ha).mpr (hx.trans hb))
    have q := (part_by_log ha hx hb.le one_pos).1
    rw [evenTo_coe ha hx hb u0, evenTo_coe ha hx hb t0]
    refine ⟨byShare_mono_left (mul_nonneg u0 lc.le) (mul_le_mul_of_nonneg_right h1 lc.le) ⟨q.1.le, q.2⟩, ?_⟩
    induction v using WithTop.recTopCoe with
    | top =>
      change _ ≤ (1 : ℝ)
      refine (byShare_mono_right (mul_nonneg t0 lc.le) q.2).trans ?_
      rw [byShare]; split_ifs
      · exact le_rfl
      · rw [mul_one]; exact div_self_le_one _
    | coe v =>
      rw [evenTo_coe ha hx hb (WithTop.coe_le_coe.mp v0)]
      exact byShare_mono_left (mul_nonneg t0 lc.le) (mul_le_mul_of_nonneg_right (WithTop.coe_le_coe.mp h2) lc.le) ⟨q.1.le, q.2⟩

/-- The limits `(0, β)` of the plane of `(h, β)` are the power laws. -/
theorem plane_power {A P : ℝ} : chanceAt A P 0 t a x b = powerTo t a x b := by
  induction b using WithTop.recTopCoe with
  | top => rw [powerTo_top, chanceAt_top, zero_mul, gone_zero]
  | coe c => rw [powerTo_coe, chanceAt_real, zero_mul, byShare, ite_eq_left rfl]

/-- Its limits `(h, 0)` are the line of `h` if the first start is 0, and some point may have no start. (Those with a start have no hazard there.) -/
theorem plane_lone {P h : ℝ} (hh : 0 ≤ h) : chanceAt 0 P h 0 a x b = evenZero (goneTo h) a x b := by
  rw [goneTo_coe]
  induction b using WithTop.recTopCoe with
  | top => rw [chanceAt_top, rho, ite_eq_left rfl, ite_eq_left rfl]; simp only [evenZero]; split_ifs <;> simp [gone_zero]
  | coe c =>
    rw [chanceAt_real, rho, ite_eq_left rfl, ite_eq_left rfl, part, ite_eq_left rfl]
    simp only [evenZero]
    split_ifs
    · rw [mul_one, byShare]
      split_ifs with k
      · rfl
      · rw [mul_one, div_self (gone_pos (hh.lt_of_ne (Ne.symm k))).ne']
    · rw [mul_zero, byShare, ite_eq_left rfl]

/-- And they are the even hazards, with `l = h / log (P / A)`, if the first start `A` is above 0, and so every point has one. -/
theorem plane_even {A P h : ℝ} (hA : 0 < A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) (hh : 0 ≤ h) :
    chanceAt A P h 0 a x b = evenTo ((h / log (P / A) : ℝ) : WithTop ℝ) a x b := by
  have lP := log_pos ((one_lt_div hA).mpr hP)
  have a0 := hA.trans_le ha
  have r : ∀ v, h * rho A P 0 a v = h / log (P / A) * log (v / a) := fun v => by rw [rho, ite_eq_left rfl, ite_eq_right hA.ne']; ring
  induction b using WithTop.recTopCoe with
  | top => rw [chanceAt_top, r, evenTo_top a0 hx]
  | coe c =>
    have hb := WithTop.coe_lt_coe.mp hb
    rw [chanceAt_real, r, part, ite_eq_left rfl, ite_eq_right a0.ne', evenTo_coe a0 hx hb (div_nonneg hh lP.le)]

end One

/-! ## Ranges that cover a line, and all of the limits -/

variable {ι : Type*} [Fintype ι] {w p a x : ι → ℝ} {b : ι → WithTop ℝ} {s : ℝ}

/-- **A line of laws is above `s`**, by ranges: `F t i` is the chance at the point `i` of the law at the place `t` of the line, `0 ≤ t ≤ ∞`. Ranges `(u, v)`, from `u ≥ 0` to a
`v` that can be infinite, hold every number from 0 on between them. Over each of them there are numbers `lo i` and `hi i`, the values `F u i` and `F v i` at the two ends of the
range or wider apart, from which the sum of squares is by Theorem 36, part 1, `s` or more. -/
def LineAbove (w p : ι → ℝ) (F : WithTop ℝ → ι → ℝ) (s : ℝ) : Prop :=
  ∃ K : Set (ℝ × WithTop ℝ), (∀ t : ℝ, 0 ≤ t → ∃ k ∈ K, k.1 ≤ t ∧ (t : WithTop ℝ) ≤ k.2) ∧
    ∀ k ∈ K, 0 ≤ k.1 ∧ ∃ lo hi : ι → ℝ, (∀ i, lo i ≤ min (F k.1 i) (F k.2 i) ∧ max (F k.1 i) (F k.2 i) ≤ hi i) ∧ s ≤ rangeBound w p lo hi

/-- Then so is every law on it, if over a range each chance is between those at the two ends. -/
lemma LineAbove.law {F : WithTop ℝ → ι → ℝ} (h : LineAbove w p F s) (hw : ∀ i, 0 < w i)
    (between : ∀ i (u t : ℝ) (v : WithTop ℝ), 0 ≤ u → u ≤ t → (t : WithTop ℝ) ≤ v → min (F u i) (F v i) ≤ F t i ∧ F t i ≤ max (F u i) (F v i)) {t : ℝ} (ht : 0 ≤ t) :
    s ≤ off w p (F t) := by
  obtain ⟨K, cover, far⟩ := h
  obtain ⟨k, hk, h1, h2⟩ := cover t ht
  obtain ⟨k0, lo, hi, e, c⟩ := far k hk
  refine c.trans (range_bound hw fun i => ?_)
  have m := between i k.1 t k.2 k0 h1 h2
  exact ⟨(e i).1.trans m.1, m.2.trans (e i).2⟩

/-- **What the package asks of the limits** (`_off_the_limits`), for a number `s`: the step at the age of each point, with the mean of the plotted chances there, has a sum of
squares of `s` or more; and ranges show it of the line of the power laws, if some point has no start of the line with `β = 0` on which these have the chance `1 - exp (-h)`
(or 1, with an end), and if some point has a start of the line with `β = 0` of the even hazards. -/
structure LimitsAbove (w p a x : ι → ℝ) (b : ι → WithTop ℝ) (s : ℝ) : Prop where
  steps : ∀ j, s ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)
  power : LineAbove w p (fun β i => powerTo β (a i) (x i) (b i)) s
  lone : (∃ i, a i = 0) → LineAbove w p (fun h i => evenZero (goneTo h) (a i) (x i) (b i)) s
  started : (∃ i, 0 < a i) → LineAbove w p (fun l i => evenTo l (a i) (x i) (b i)) s

/-- **No limit law of Theorem 35 is left out**: each has a sum of squares of `s` or more. -/
theorem limits_above (hs : Points w p a x b) (h : LimitsAbove w p a x b s) : ∀ L, IsLimitLaw a x b L → s ≤ off w p L := fun L hL => by
  rcases isEmpty_or_nonempty ι with e | e
  · obtain ⟨K, cover, far⟩ := h.power
    obtain ⟨k, hk, -⟩ := cover 0 le_rfl
    obtain ⟨-, lo, hi, -, c⟩ := far k hk
    simpa [rangeBound, off] using c
  obtain ⟨zero, one, step⟩ := steps_by_means hs.weight h.steps
  have evens : (∃ i, 0 < a i) → ∀ l : ℝ, 0 ≤ l → s ≤ off w p fun i => evenTo l (a i) (x i) (b i) := fun c l hl =>
    (h.started c).law hs.weight (fun i u t v u0 h1 h2 => by
      have k := even_between (hs.start i) (hs.after i) (hs.before i) u0 h1 h2
      exact ⟨(min_le_left _ _).trans k.1, k.2.trans (le_max_right _ _)⟩) hl
  -- if no point has a start, the chance 1 to all of those without one is the chance 1 at every age
  have alone : (¬∃ i, 0 < a i) → ∀ i, a i = 0 := fun c i => le_antisymm (not_lt.mp fun k => c ⟨i, k⟩) (hs.start i)
  -- the points without a start at 1, and the others without a hazard
  have first : s ≤ off w p fun i => evenZero 1 (a i) (x i) (b i) := by
    by_cases c : ∃ i, 0 < a i
    · have k := evens c 0 le_rfl
      have z : (fun i => evenTo ((0 : ℝ) : WithTop ℝ) (a i) (x i) (b i)) = fun i => evenZero 1 (a i) (x i) (b i) :=
        funext fun i => by change (if (0 : ℝ) = 0 then _ else _) = _; rw [ite_eq_left rfl]
      rwa [z] at k
    · convert one using 2
      ext i
      rw [alone c i]
      generalize b i = b
      induction b using WithTop.recTopCoe with
      | top => simp [evenZero]
      | coe b => simp [evenZero]
  cases hL with
  | zero => exact zero
  | one => exact one
  | step _ _ => exact step _ _
  | @power β hβ =>
    have k := h.power.law hs.weight (fun i u t v u0 h1 h2 => by
      have k := power_between (hs.start i) (hs.after i) (hs.before i) u0 h1 h2
      exact ⟨(min_le_right _ _).trans k.1, k.2.trans (le_max_left _ _)⟩) hβ.le
    have z : (fun i => powerTo (β : WithTop ℝ) (a i) (x i) (b i)) = fun i => powerLaw β (a i) (x i) (b i) :=
      funext fun i => by change (if β = 0 then _ else _) = _; rw [ite_eq_right hβ.ne']
    rwa [z] at k
  | @even l hl =>
    by_cases c : ∃ i, 0 < a i
    · have k := evens c l hl.le
      have z : (fun i => evenTo (l : WithTop ℝ) (a i) (x i) (b i)) = fun i => evenHazard l (a i) (x i) (b i) :=
        funext fun i => by change (if l = 0 then _ else _) = _; rw [ite_eq_right hl.ne']
      rwa [z] at k
    · convert one using 2
      ext i
      rw [alone c i, evenHazard_start hl]
  | @evenZero q hq =>
    rcases hq.2.lt_or_eq with q1 | rfl
    · by_cases c : ∃ i, a i = 0
      · have k := (h.lone c).law hs.weight (fun i u t v _ h1 h2 => by
          have k := lone_between (a := a i) (x := x i) (b := b i) h1 h2
          exact ⟨(min_le_left _ _).trans k.1, k.2.trans (le_max_right _ _)⟩) (t := -log (1 - q)) (neg_nonneg.mpr (log_nonpos (by linarith) (by linarith [hq.1])))
        have e : goneTo ((-log (1 - q) : ℝ) : WithTop ℝ) = q := by rw [goneTo_coe, gone, neg_neg, exp_log (by linarith)]; ring
        rwa [e] at k
      · -- every point has a start, and `q` is the chance of none
        convert first using 2
        ext i
        have a0 : a i ≠ 0 := fun k => c ⟨i, k⟩
        generalize b i = b
        induction b using WithTop.recTopCoe with
        | top => simp only [evenZero, ite_eq_right a0]
        | coe b => rfl
    · exact first

/-- **Theorem 36c, part 2, for the Weibull**: a member with a sum of squares of at most `s`, which that of every limit law is not below. Then there is a best answer. -/
theorem best_by_limits {α β : ℝ} (hs : Points w p a x b) (hα : 0 < α) (hβ : 0 < β) (hS : squares w p a x b α β ≤ s) (h : LimitsAbove w p a x b s) :
    ∃ α β, IsLeast w p a x b α β :=
  (window_least_iff_no_worse hs).mpr ⟨α, β, hα, hβ, fun L hL => hS.trans (limits_above hs h L hL)⟩

/-- **The same with the shape held** at `β` (an Exponential for `β = 1`, a Rayleigh for `β = 2`). Its limits are two, the power law with that `β` and the chance 1 at every
age, and the package works out the sum of squares of each. -/
theorem line_best_by_limits {α β : ℝ} (hs : Points w p a x b) (hβ : 0 < β) (hα : 0 < α) (h1 : squares w p a x b α β ≤ off w p (powerAt a x b β))
    (h2 : squares w p a x b α β ≤ off w p (atOnce ι)) : ∃ α, MeasureWindowOne.IsBest w p a x b β α := (line_least_iff hs hβ).mpr ⟨α, hα, h1, h2⟩

section Gumbels

variable {m : ι → WithBot ℝ} {μ σ : ℝ}

/-- **Theorem 36c, part 2, for the Gumbel.** Its limits are those of the Weibull at the exponentials of the ages and of the ends of the windows (`gumbel_limit_iff`), where
`evenHazard`, `evenZero` and `powerLaw` are the even hazard, its limit and the power law on the scale of the Gumbel's own ages (`even_is`, `flat_is`, `power_is`). -/
theorem gumbel_best_by_limits (hs : Ages w p m x b) (hσ : 0 < σ) (hS : gumbelSquares w p m x b μ σ ≤ s)
    (h : LimitsAbove w p (fun i => start (m i)) (fun i => exp (x i)) (fun i => finish (b i)) s) : ∃ μ σ, Best (gumbelSquares w p m x b) μ σ := by
  rw [gumbel_exists]
  rw [gumbel_squares hσ] at hS
  exact best_by_limits (weibull_points hs) (exp_pos μ) (one_div_pos.mpr hσ) hS h

/-- **And for the GumbelLEV**: the same at the points turned round, the ages `-x i`, the windows `[-b i, -m i)` and the plotted chances `1 - p i`. -/
theorem lev_best_by_limits (hs : Ages w p m x b) (hσ : 0 < σ) (hS : levSquares w p m x b μ σ ≤ s)
    (h : LimitsAbove w (fun i => 1 - p i) (fun i => start (turnEnd (b i))) (fun i => exp (-x i)) (fun i => finish (turnStart (m i))) s) :
    ∃ μ σ, Best (levSquares w p m x b) μ σ := by
  rw [lev_exists hs]
  rw [lev_squares hs hσ] at hS
  exact gumbel_best_by_limits (turned_points hs) hσ hS h

end Gumbels

end Surpyval.MeasureWindowByLimits

#print axioms Surpyval.MeasureWindowByLimits.power_between
#print axioms Surpyval.MeasureWindowByLimits.lone_between
#print axioms Surpyval.MeasureWindowByLimits.even_between
#print axioms Surpyval.MeasureWindowByLimits.plane_power
#print axioms Surpyval.MeasureWindowByLimits.plane_lone
#print axioms Surpyval.MeasureWindowByLimits.plane_even
#print axioms Surpyval.MeasureWindowByLimits.limits_above
#print axioms Surpyval.MeasureWindowByLimits.best_by_limits
#print axioms Surpyval.MeasureWindowByLimits.line_best_by_limits
#print axioms Surpyval.MeasureWindowByLimits.gumbel_best_by_limits
#print axioms Surpyval.MeasureWindowByLimits.lev_best_by_limits
