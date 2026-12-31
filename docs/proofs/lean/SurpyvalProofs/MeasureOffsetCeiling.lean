import SurpyvalProofs.MeasureOffsetSpacings
import SurpyvalProofs.OffsetRowBounds
import SurpyvalProofs.GeneralLogConcave

/-!
# The product of spacings of a Weibull with an offset: the ceiling over a piece of offsets

Theorem 13 of `docs/proofs/other_measures.rst`, for a fit of a Weibull with an offset by `how="MPS"`. The rows are of every kind without windows: failures at
known ages, units still running, units found failed and units that failed between two ages. (The spacings are the log-likelihood of such rows: `MeasureOffsetSpacings.lean`.) The number
that comes of it is in `MeasureOffsetPieces.lean`.

With a middle age `m` and `s = 1 / (m - offset)` the place of an age `x` on the log scale is `z = a + b y_s(x - m)`, `y_s(d) = log (1 + s d) / s`. On a piece `[l, h]` of the `s` put
`t = b (s - l) / (h - l)`. Then

* each `z` lies between two linear functions of `(a, b, t)`, the tangent and the chord of `y_s` (`under_le`, `le_over`); the width of a range and the slope of `z` at a failure are at most a
  linear function (`le_width`, `le_steep`);
* so each row has a bound that is a concave function of `(a, b, t)` (`rowTop`), and their sum, `ceiling`, is concave and no lower than the log-likelihood of any member with its `s` in the piece
  (`ceiling_concave`, `ceiling_above`), and is equal to it at the start of the piece, if no offset of the piece passes the age of a unit still running or the earlier end of a range
  (`ceiling_exact`).

A range can be bounded in three ways (`Way`): by its place and its width, by each of its ends, and from the start, as a unit found failed at its later end.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffset

open GeneralBest GeneralLogConcave

/-! ## Linear functions of `(a, b, t)` -/

/-- `c0 a + c1 b + c2 t`. -/
noncomputable def form (c0 c1 c2 : ℝ) : (ℝ × ℝ × ℝ) →ₗ[ℝ] ℝ :=
  c0 • LinearMap.fst ℝ ℝ (ℝ × ℝ) + c1 • (LinearMap.fst ℝ ℝ ℝ ∘ₗ LinearMap.snd ℝ ℝ (ℝ × ℝ)) + c2 • (LinearMap.snd ℝ ℝ ℝ ∘ₗ LinearMap.snd ℝ ℝ (ℝ × ℝ))

lemma form_apply (c0 c1 c2 : ℝ) (v : ℝ × ℝ × ℝ) : form c0 c1 c2 v = c0 * v.1 + c1 * v.2.1 + c2 * v.2.2 := by simp [form]

/-- The place of the age `x` by the tangent of `y` at the start of the piece. -/
noncomputable def tangentOf (m l h x : ℝ) : (ℝ × ℝ × ℝ) →ₗ[ℝ] ℝ := form 1 (farAge l (x - m)) ((h - l) * farAge1 l (x - m))

/-- The place of the age `x` by the chord of `y` over the piece. -/
noncomputable def chordOf (m l h x : ℝ) : (ℝ × ℝ × ℝ) →ₗ[ℝ] ℝ := form 1 (farAge l (x - m)) (farAge h (x - m) - farAge l (x - m))

/-- The linear function below the place of `x`: `y_s(d)` is convex in `s` for `d > 0` and concave for `d < 0`. -/
noncomputable def lowLine (m l h x : ℝ) : (ℝ × ℝ × ℝ) →ₗ[ℝ] ℝ := if m < x then tangentOf m l h x else chordOf m l h x

/-- The linear function above it. -/
noncomputable def highLine (m l h x : ℝ) : (ℝ × ℝ × ℝ) →ₗ[ℝ] ℝ := if m < x then chordOf m l h x else tangentOf m l h x

/-- The linear function above the width of the range from `p` to `q`: its chord. -/
noncomputable def width (m l h p q : ℝ) : (ℝ × ℝ × ℝ) →ₗ[ℝ] ℝ :=
  form 0 (farAge l (q - m) - farAge l (p - m)) (farAge h (q - m) - farAge h (p - m) - (farAge l (q - m) - farAge l (p - m)))

/-- The linear function above the slope of `z` at `x`: its chord. -/
noncomputable def steep (m l h x : ℝ) : (ℝ × ℝ × ℝ) →ₗ[ℝ] ℝ := form 0 (1 / (1 + l * (x - m))) (1 / (1 + h * (x - m)) - 1 / (1 + l * (x - m)))

/-- The `t` of the member with `s` and `b`. -/
noncomputable def along (l h s b : ℝ) : ℝ := b * ((s - l) / (h - l))

variable {m l h s a b t0 x p q : ℝ}

lemma along_mul (hs : s ∈ Icc l h) : along l h s b * (h - l) = b * (s - l) := by
  unfold along
  rcases (hs.1.trans hs.2).eq_or_lt with e | e
  · have : s = l := le_antisymm (e ▸ hs.2) hs.1
    subst e; rw [this]; simp
  · have := (sub_pos.mpr e).ne'
    field_simp

lemma along_range (hs : s ∈ Icc l h) (hb : 0 < b) : 0 ≤ along l h s b ∧ along l h s b ≤ b := by
  unfold along
  have h0 : 0 ≤ (s - l) / (h - l) := div_nonneg (by linarith [hs.1]) (by linarith [hs.1, hs.2])
  have h1 : (s - l) / (h - l) ≤ 1 := div_le_one_of_le₀ (by linarith [hs.2]) (by linarith [hs.1, hs.2])
  exact ⟨mul_nonneg hb.le h0, mul_le_of_le_one_right hb.le h1⟩

/-! ## Tangents and chords -/

/-- A convex function is not below its tangent. -/
lemma not_below_tangent {f f1 f2 : ℝ → ℝ} (hs : l ≤ s) (d : ∀ u ∈ Icc l s, HasDerivAt f (f1 u) u ∧ HasDerivAt f1 (f2 u) u ∧ 0 ≤ f2 u) : f l + (s - l) * f1 l ≤ f s := by
  have k := (convex_Icc l s).mul_sub_le_image_sub_of_le_deriv (C := f1 l) (fun u hu => (d u hu).1.continuousAt.continuousWithinAt)
    (fun u hu => (d u (interior_subset hu)).1.differentiableAt.differentiableWithinAt) (fun u hu => ?_) l (left_mem_Icc.mpr hs) s (right_mem_Icc.mpr hs) hs
  · linarith
  · have hu := interior_subset hu
    rw [(d u hu).1.deriv]
    exact (mem_ends_of_mono (right_mem_Icc.mpr hu.1) (fun w hw => (d w ⟨hw.1, hw.2.trans hu.2⟩).2.1) fun w hw => (d w ⟨hw.1, hw.2.trans hu.2⟩).2.2).1

/-- And not above its chord, times `b`. -/
lemma below_chord {f f1 f2 : ℝ → ℝ} (hs : s ∈ Icc l h) (hb : 0 < b) (d : ∀ u ∈ Icc l h, HasDerivAt f (f1 u) u ∧ HasDerivAt f1 (f2 u) u ∧ 0 ≤ f2 u) :
    b * f s ≤ f l * b + (f h - f l) * along l h s b := by
  have hlh := hs.1.trans hs.2
  have hc : ConcaveOn ℝ (Icc l h) fun u => -f u :=
    concaveOn_of_derivs (convex_Icc l h) fun u hu => ⟨(d u hu).1.neg, (d u hu).2.1.neg, neg_nonpos.mpr (d u hu).2.2⟩
  obtain ⟨t0, t1⟩ := along_range hs one_pos
  have e : (1 - along l h s 1) • l + along l h s 1 • h = s := by
    have := along_mul (b := 1) hs
    simp only [smul_eq_mul]; linarith
  have k := hc.2 (left_mem_Icc.mpr hlh) (right_mem_Icc.mpr hlh) (sub_nonneg.mpr t1) t0 (by ring)
  rw [e] at k
  simp only [smul_eq_mul] at k
  have e2 : along l h s b = b * along l h s 1 := by unfold along; ring
  rw [e2]
  nlinarith

lemma ahead_within (h1 : 0 < 1 + l * x) (h2 : 0 < 1 + h * x) (hs : s ∈ Icc l h) : 0 < 1 + s * x := far_between h1 h2 hs

lemma age_derivs (hu : 0 < 1 + s * x) : HasDerivAt (fun s => farAge s x) (farAge1 s x) s ∧ HasDerivAt (fun s => farAge1 s x) (farAge2 s x) s := ⟨farAge_deriv hu, farAge_deriv2 hu⟩

lemma age2_sign (hu : 0 < 1 + s * x) : (0 ≤ x → 0 ≤ farAge2 s x) ∧ (x ≤ 0 → farAge2 s x ≤ 0) := by
  have k := rayMean_pos (t := s * x) (by linarith) 2
  refine ⟨fun h => mul_nonneg (mul_nonneg zero_le_two (pow_nonneg h 3)) k.le, fun h => mul_nonpos_of_nonpos_of_nonneg ?_ k.le⟩
  have : x ^ 3 ≤ 0 := by have := mul_nonneg_of_nonpos_of_nonpos h h; nlinarith
  linarith

section Places

variable (hs : s ∈ Icc l h) (hb : 0 < b) (h1 : 0 < 1 + l * (x - m))
include hs

lemma tangent_at : tangentOf m l h x (a, b, along l h s b) = a + b * (farAge l (x - m) + (s - l) * farAge1 l (x - m)) := by
  rw [tangentOf, form_apply]
  have := along_mul (b := b) hs
  linear_combination farAge1 l (x - m) * this

omit hs in
lemma chord_at : chordOf m l h x (a, b, along l h s b) = a + (farAge l (x - m) * b + (farAge h (x - m) - farAge l (x - m)) * along l h s b) := by
  rw [chordOf, form_apply]; ring

include hb h1

/-- The place of an age of the member is not above the upper linear function. -/
lemma le_over (h2 : 0 < 1 + s * (x - m)) (h0 : 0 ≤ h) : a + b * farAge s (x - m) ≤ highLine m l h x (a, b, along l h s b) := by
  unfold highLine
  split_ifs with hx
  · have hh : 0 < 1 + h * (x - m) := by have := mul_nonneg h0 (sub_pos.mpr hx).le; linarith
    rw [chord_at]
    have := below_chord (f := fun s => farAge s (x - m)) hs hb fun u hu => ⟨(age_derivs (ahead_within h1 hh hu)).1, (age_derivs (ahead_within h1 hh hu)).2, (age2_sign (ahead_within h1 hh hu)).1 (by linarith)⟩
    linarith
  · rw [tangent_at hs]
    have := not_below_tangent (f := fun s => -farAge s (x - m)) (f1 := fun s => -farAge1 s (x - m)) (f2 := fun s => -farAge2 s (x - m)) hs.1 fun u hu =>
      ⟨(age_derivs (ahead_within h1 h2 hu)).1.neg, (age_derivs (ahead_within h1 h2 hu)).2.neg, neg_nonneg.mpr ((age2_sign (ahead_within h1 h2 hu)).2 (by linarith [not_lt.mp hx]))⟩
    have k : farAge s (x - m) ≤ farAge l (x - m) + (s - l) * farAge1 l (x - m) := by linarith
    have := mul_le_mul_of_nonneg_left k hb.le
    linarith

/-- And not below the lower one. -/
lemma under_le (h2 : 0 < 1 + h * (x - m)) : lowLine m l h x (a, b, along l h s b) ≤ a + b * farAge s (x - m) := by
  unfold lowLine
  have hh := fun u hu => ahead_within (s := u) h1 h2 hu
  split_ifs with hx
  · rw [tangent_at hs]
    have := not_below_tangent (f := fun s => farAge s (x - m)) hs.1 fun u hu =>
      ⟨(age_derivs (hh u ⟨hu.1, hu.2.trans hs.2⟩)).1, (age_derivs (hh u ⟨hu.1, hu.2.trans hs.2⟩)).2, (age2_sign (hh u ⟨hu.1, hu.2.trans hs.2⟩)).1 (by linarith)⟩
    have := mul_le_mul_of_nonneg_left this hb.le
    linarith
  · rw [chord_at]
    have := below_chord (f := fun s => -farAge s (x - m)) (f1 := fun s => -farAge1 s (x - m)) (f2 := fun s => -farAge2 s (x - m)) hs hb fun u hu =>
      ⟨(age_derivs (hh u hu)).1.neg, (age_derivs (hh u hu)).2.neg, neg_nonneg.mpr ((age2_sign (hh u hu)).2 (by linarith [not_lt.mp hx]))⟩
    linarith

/-- The slope of `z` at a failure is not above its linear function. -/
lemma le_steep (h2 : 0 < 1 + h * (x - m)) : b / (1 + s * (x - m)) ≤ steep m l h x (a, b, along l h s b) := by
  rw [steep, form_apply]
  have k := below_chord (f := fun s => 1 / (1 + s * (x - m))) (f1 := fun s => -(x - m) / (1 + s * (x - m)) ^ 2) (f2 := fun s => 2 * (x - m) ^ 2 / (1 + s * (x - m)) ^ 3) hs hb fun u hu => by
    have h3 := ahead_within h1 h2 hu
    have h4 := h3.ne'
    have d1 : HasDerivAt (fun s : ℝ => 1 + s * (x - m)) (x - m) u := by simpa using ((hasDerivAt_id u).mul_const (x - m)).const_add 1
    refine ⟨((hasDerivAt_const u (1:ℝ)).div d1 h4).congr_deriv (by ring), ((hasDerivAt_const u (-(x - m))).div (d1.pow 2) (pow_ne_zero 2 h4)).congr_deriv ?_, by positivity⟩
    simp only [Pi.pow_apply]
    field_simp; ring
  rw [mul_one_div] at k
  linarith

end Places

/-- The width of a range is not above its linear function. -/
lemma le_width (hl : 0 ≤ l) (hs : s ∈ Icc l h) (hb : 0 < b) (h1 : 0 < 1 + l * (p - m)) (h2 : 0 < 1 + h * (p - m)) (hpq : p < q) :
    b * (farAge s (q - m) - farAge s (p - m)) ≤ width m l h p q (a, b, along l h s b) := by
  rw [width, form_apply]
  have k := below_chord (f := fun s => farAge s (q - m) - farAge s (p - m)) (f1 := fun s => farAge1 s (q - m) - farAge1 s (p - m)) (f2 := fun s => farAge2 s (q - m) - farAge2 s (p - m)) hs hb
    fun u hu => by
      have h3 := ahead_within h1 h2 hu
      have hu0 : 0 ≤ u := hl.trans hu.1
      have later : ∀ y ∈ Icc (p - m) (q - m), 0 < 1 + u * y := fun y hy => by have := mul_le_mul_of_nonneg_left hy.1 hu0; linarith
      have h4 := later (q - m) ⟨by linarith, le_rfl⟩
      refine ⟨(age_derivs h4).1.sub (age_derivs h3).1, (age_derivs h4).2.sub (age_derivs h3).2, sub_nonneg.mpr ?_⟩
      exact (mem_ends_of_mono (f := fun y => farAge2 u y) (f' := fun y => 2 * y ^ 2 / (1 + u * y) ^ 3) (right_mem_Icc.mpr (by linarith)) (fun y hy => farAge2_age (later y hy))
        fun y hy => div_nonneg (by positivity) (pow_pos (later y hy) 3).le).1
  linarith

/-- The two linear functions of an age are in order wherever `t` is not below 0. -/
lemma under_le_over (hlh : l ≤ h) (h1 : 0 < 1 + l * (x - m)) (h2 : 0 < 1 + h * (x - m)) {v : ℝ × ℝ × ℝ} (ht : 0 ≤ v.2.2) : lowLine m l h x v ≤ highLine m l h x v := by
  have hh := fun u (hu : u ∈ Icc l h) => ahead_within (s := u) h1 h2 hu
  unfold lowLine highLine
  split_ifs with hx
  · have := not_below_tangent (f := fun s => farAge s (x - m)) hlh fun u hu => ⟨(age_derivs (hh u hu)).1, (age_derivs (hh u hu)).2, (age2_sign (hh u hu)).1 (by linarith)⟩
    rw [tangentOf, chordOf, form_apply, form_apply]
    nlinarith
  · have := not_below_tangent (f := fun s => -farAge s (x - m)) (f1 := fun s => -farAge1 s (x - m)) (f2 := fun s => -farAge2 s (x - m)) hlh fun u hu =>
      ⟨(age_derivs (hh u hu)).1.neg, (age_derivs (hh u hu)).2.neg, neg_nonneg.mpr ((age2_sign (hh u hu)).2 (by linarith [not_lt.mp hx]))⟩
    rw [tangentOf, chordOf, form_apply, form_apply]
    nlinarith

/-! ## The highest value over the place -/

/-- The highest value of `f z w` over the places `z` from `lo` to `up`. -/
noncomputable def topOver (f : ℝ → ℝ → ℝ) (lo up w : ℝ) : ℝ := sSup ((fun z => f z w) '' Icc lo up)

/-- What a unit adds that failed in a range of the width `w` that starts at the place `z`. -/
noncomputable def rangeLog (z w : ℝ) : ℝ := log (exp (-exp z) - exp (-exp (z + w)))

/-- What a failure adds at the place `z`, where the place rises with the age with the slope `w`. -/
noncomputable def failLog (z w : ℝ) : ℝ := z - exp z + log w

lemma rangeLog_continuous {w : ℝ} (hw : 0 < w) : Continuous fun z => rangeLog z w := by
  unfold rangeLog
  refine Continuous.log (by fun_prop) fun z => ?_
  have : exp (-exp (z + w)) < exp (-exp z) := exp_lt_exp.mpr (neg_lt_neg (exp_lt_exp.mpr (by linarith)))
  exact (sub_pos.mpr this).ne'

lemma failLog_continuous (w : ℝ) : Continuous fun z => failLog z w := by unfold failLog; fun_prop

lemma rangeLog_concave : ConcaveOn ℝ {q : ℝ × ℝ | 0 < q.2} fun q => rangeLog q.1 q.2 := by
  have k := sev_law.log_range_concave.comp_linearMap ((LinearMap.fst ℝ ℝ ℝ).prod (LinearMap.fst ℝ ℝ ℝ + LinearMap.snd ℝ ℝ ℝ))
  have e : (LinearMap.fst ℝ ℝ ℝ).prod (LinearMap.fst ℝ ℝ ℝ + LinearMap.snd ℝ ℝ ℝ) ⁻¹' {q : ℝ × ℝ | q.1 < q.2} = {q : ℝ × ℝ | 0 < q.2} := by ext q; simp
  rw [e] at k
  refine k.congr fun q _ => ?_
  simp only [Function.comp_apply, LinearMap.prod_apply, LinearMap.add_apply, LinearMap.fst_apply, LinearMap.snd_apply, Function.prod, rangeLog]
  congr 1; ring

lemma failLog_concave : ConcaveOn ℝ {q : ℝ × ℝ | 0 < q.2} fun q => failLog q.1 q.2 := by
  have c : Convex ℝ {q : ℝ × ℝ | 0 < q.2} := convex_halfSpace_gt (f := fun q : ℝ × ℝ => q.2) (IsLinearMap.mk (fun _ _ => rfl) fun _ _ => rfl) 0
  have k1 : ConcaveOn ℝ {q : ℝ × ℝ | 0 < q.2} fun q => q.1 := ⟨c, fun _ _ _ _ _ _ _ _ _ => le_of_eq (by simp)⟩
  have k2 := (convexOn_exp.comp_linearMap (LinearMap.fst ℝ ℝ ℝ)).neg.subset (subset_univ _) c
  have k3 := strictConcaveOn_log_Ioi.concaveOn.comp_linearMap (LinearMap.snd ℝ ℝ ℝ)
  refine ((k1.add k2).add (k3.subset (fun q hq => hq) c)).congr fun q _ => ?_
  simp only [Pi.add_apply, Pi.neg_apply, Function.comp_apply, LinearMap.fst_apply, LinearMap.snd_apply, failLog]
  ring

lemma rangeLog_mono {z w w' : ℝ} (hw : 0 < w) (h : w ≤ w') : rangeLog z w ≤ rangeLog z w' := by
  unfold rangeLog
  have h1 : exp (-exp (z + w)) < exp (-exp z) := exp_lt_exp.mpr (neg_lt_neg (exp_lt_exp.mpr (by linarith)))
  have h2 : exp (-exp (z + w')) ≤ exp (-exp (z + w)) := exp_le_exp.mpr (neg_le_neg (exp_le_exp.mpr (by linarith)))
  exact log_le_log (by linarith) (by linarith)

lemma failLog_mono {z w w' : ℝ} (hw : 0 < w) (h : w ≤ w') : failLog z w ≤ failLog z w' := by
  unfold failLog; linarith [log_le_log hw h]

section Top

variable {f : ℝ → ℝ → ℝ} {lo up w : ℝ}

lemma le_topOver (c : Continuous fun z => f z w) {z : ℝ} (hz : z ∈ Icc lo up) : f z w ≤ topOver f lo up w :=
  le_csSup (isCompact_Icc.image c).bddAbove (mem_image_of_mem _ hz)

lemma topOver_met (c : Continuous fun z => f z w) (h : lo ≤ up) : ∃ z ∈ Icc lo up, topOver f lo up w = f z w := by
  obtain ⟨z, hz, e⟩ := (isCompact_Icc.image c).sSup_mem ((nonempty_Icc.mpr h).image _)
  exact ⟨z, hz, e.symm⟩

lemma topOver_one (z : ℝ) : topOver f z z w = f z w := by simp [topOver]

/-- The highest value over the place, between two linear functions, of a function that is concave in the place and the width at once, with a linear width: concave. -/
lemma topOver_concave {E : Type*} [AddCommGroup E] [Module ℝ E] {K : Set E} (hK : Convex ℝ K) (hf : ConcaveOn ℝ {q : ℝ × ℝ | 0 < q.2} fun q => f q.1 q.2)
    (c : ∀ w, 0 < w → Continuous fun z => f z w) {lo up w : E →ₗ[ℝ] ℝ} (hle : ∀ v ∈ K, lo v ≤ up v) (hw : ∀ v ∈ K, 0 < w v) :
    ConcaveOn ℝ K fun v => topOver f (lo v) (up v) (w v) := by
  refine ⟨hK, fun p hp q hq α β hα hβ hαβ => ?_⟩
  obtain ⟨z1, h1, e1⟩ := topOver_met (c _ (hw p hp)) (hle p hp)
  obtain ⟨z2, h2, e2⟩ := topOver_met (c _ (hw q hq)) (hle q hq)
  simp only [e1, e2]
  have k := hf.2 (x := (z1, w p)) (y := (z2, w q)) (hw p hp) (hw q hq) hα hβ hαβ
  refine k.trans ?_
  have ew : w (α • p + β • q) = α * w p + β * w q := by simp
  have el : lo (α • p + β • q) = α * lo p + β * lo q := by simp
  have eu : up (α • p + β • q) = α * up p + β * up q := by simp
  have hm : 0 < α * w p + β * w q := by rw [← ew]; exact hw _ (hK hp hq hα hβ hαβ)
  simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul]
  rw [ew, el, eu]
  exact le_topOver (c _ hm) ⟨add_le_add (mul_le_mul_of_nonneg_left h1.1 hα) (mul_le_mul_of_nonneg_left h2.1 hβ), add_le_add (mul_le_mul_of_nonneg_left h1.2 hα) (mul_le_mul_of_nonneg_left h2.2 hβ)⟩

end Top

/-! ## The bound of a row -/

/-- How a row is bounded. `whole`: by its own place, and a range by its place and its width. `apart`: a range by its two ends, each by its own linear function. `start`: a range as a unit found
failed at its later end, and a unit still running by 0. -/
inductive Way
  | whole
  | apart
  | start

/-- The bound of a row, a function of `(a, b, t)`. -/
noncomputable def rowTop (m l h : ℝ) (row : OffsetRow) (w : Way) (v : ℝ × ℝ × ℝ) : ℝ :=
  row.n * match row.seen, w with
    | .failedAt x, _ => topOver failLog (lowLine m l h x v) (highLine m l h x v) (steep m l h x v)
    | .failedBy x, _ => log (1 - exp (-exp (highLine m l h x v)))
    | .running _, .start => 0
    | .running x, _ => -exp (lowLine m l h x v)
    | .failedBetween _ q, .start => log (1 - exp (-exp (highLine m l h q v)))
    | .failedBetween p q, .apart => log (exp (-exp (lowLine m l h p v)) - exp (-exp (highLine m l h q v)))
    | .failedBetween p q, .whole => topOver rangeLog (lowLine m l h p v) (highLine m l h p v) (width m l h p q v)

/-- The ages that no offset of the piece may reach: those whose chord is used. -/
def Fits (m h : ℝ) (row : OffsetRow) (w : Way) : Prop :=
  match row.seen, w with
  | .failedAt x, _ => 0 < 1 + h * (x - m)
  | .failedBy _, _ => True
  | .running _, .start => True
  | .running x, _ => 0 < 1 + h * (x - m)
  | .failedBetween _ _, .start => True
  | .failedBetween p _, _ => 0 < 1 + h * (p - m)

/-- Where the row's bound is a number: its linear slope and width are above 0. -/
def Sound (m l h : ℝ) (row : OffsetRow) (w : Way) (v : ℝ × ℝ × ℝ) : Prop :=
  match row.seen, w with
  | .failedAt x, _ => 0 < steep m l h x v
  | .failedBetween p q, .whole => 0 < width m l h p q v
  | .failedBetween p q, .apart => lowLine m l h p v < highLine m l h q v
  | _, _ => True

/-- The points `(a, b, t)` at which the ceiling is taken. -/
def Region (m l h : ℝ) (rows : List (OffsetRow × Way)) : Set (ℝ × ℝ × ℝ) := {v | (0 < v.2.1 ∧ 0 ≤ v.2.2) ∧ ∀ k ∈ rows, Sound m l h k.1 k.2 v}

/-- **The ceiling** of the piece. -/
noncomputable def ceiling (m l h : ℝ) (rows : List (OffsetRow × Way)) (v : ℝ × ℝ × ℝ) : ℝ := (rows.map fun k => rowTop m l h k.1 k.2 v).sum

lemma above_convex (f : (ℝ × ℝ × ℝ) →ₗ[ℝ] ℝ) : Convex ℝ {v | 0 < f v} := convex_halfSpace_gt f.isLinear 0

lemma sound_convex (row : OffsetRow) (w : Way) : Convex ℝ {v | Sound m l h row w v} := by
  obtain ⟨seen, l', r, n⟩ := row
  unfold Sound
  cases seen with
  | failedAt x => exact above_convex _
  | running x => cases w <;> exact convex_univ
  | failedBy x => cases w <;> exact convex_univ
  | failedBetween p q =>
    cases w with
    | whole => exact above_convex _
    | start => exact convex_univ
    | apart =>
      have := above_convex (highLine m l h q - lowLine m l h p)
      simpa [sub_pos] using this

lemma region_convex (rows : List (OffsetRow × Way)) : Convex ℝ (Region m l h rows) := by
  have c1 : Convex ℝ {v : ℝ × ℝ × ℝ | 0 < v.2.1} := convex_halfSpace_gt (f := fun v : ℝ × ℝ × ℝ => v.2.1) (IsLinearMap.mk (fun _ _ => rfl) fun _ _ => rfl) 0
  have c2 : Convex ℝ {v : ℝ × ℝ × ℝ | 0 ≤ v.2.2} := convex_halfSpace_ge (f := fun v : ℝ × ℝ × ℝ => v.2.2) (IsLinearMap.mk (fun _ _ => rfl) fun _ _ => rfl) 0
  have c3 : Convex ℝ (⋂ k ∈ rows, {v | Sound m l h k.1 k.2 v}) := convex_iInter₂ fun k _ => sound_convex k.1 k.2
  have e : Region m l h rows = ({v : ℝ × ℝ × ℝ | 0 < v.2.1} ∩ {v : ℝ × ℝ × ℝ | 0 ≤ v.2.2}) ∩ ⋂ k ∈ rows, {v | Sound m l h k.1 k.2 v} := by
    ext v; simp [Region]
  rw [e]
  exact (c1.inter c2).inter c3

lemma later_ahead (h0 : 0 ≤ s) (hpq : p ≤ q) (hp : 0 < 1 + s * (p - m)) : 0 < 1 + s * (q - m) := by
  have := mul_le_mul_of_nonneg_left (sub_le_sub_right hpq m) h0; linarith

lemma earlier_ahead (hl : 0 ≤ l) (hls : l ≤ s) (hs : 0 < 1 + s * (x - m)) : 0 < 1 + l * (x - m) := by
  rcases le_or_gt 0 (x - m) with k | k
  · have := mul_nonneg hl k; linarith
  · have := mul_le_mul_of_nonpos_right hls k.le; linarith

/-- Each row's bound is concave. -/
lemma rowTop_concave {row : OffsetRow} {w : Way} (hn : 0 ≤ row.n) (hl : 0 ≤ l) (hlh : l ≤ h) (F : Fits m h row w) {K : Set (ℝ × ℝ × ℝ)} (hK : Convex ℝ K)
    (hK2 : ∀ v ∈ K, 0 ≤ v.2.2 ∧ Sound m l h row w v) : ConcaveOn ℝ K (rowTop m l h row w) := by
  obtain ⟨seen, l', r, n⟩ := row
  have failed : ∀ x, ConcaveOn ℝ K fun v => log (1 - exp (-exp (highLine m l h x v))) := fun x =>
    (strictConcave_logF.concaveOn.comp_linearMap (highLine m l h x)).subset (subset_univ _) hK
  have run : ∀ x, ConcaveOn ℝ K fun v => -exp (lowLine m l h x v) := fun x =>
    (strictConcave_logS.concaveOn.comp_linearMap (lowLine m l h x)).subset (subset_univ _) hK
  unfold rowTop
  unfold Fits at F
  unfold Sound at hK2
  simp only at hn F hK2 ⊢
  refine ConcaveOn.smul (c := n) hn ?_
  cases seen with
  | failedAt x =>
    exact topOver_concave hK failLog_concave (fun w _ => failLog_continuous w) (fun v hv => under_le_over hlh (earlier_ahead hl hlh F) F (hK2 v hv).1) fun v hv => (hK2 v hv).2
  | running x =>
    cases w with
    | start => exact concaveOn_const 0 hK
    | _ => exact run x
  | failedBy x => exact failed x
  | failedBetween p q =>
    cases w with
    | start => exact failed q
    | whole => exact topOver_concave hK rangeLog_concave (fun w hw => rangeLog_continuous hw) (fun v hv => under_le_over hlh (earlier_ahead hl hlh F) F (hK2 v hv).1) fun v hv => (hK2 v hv).2
    | apart =>
      have k := sev_law.log_range_concave.comp_linearMap ((lowLine m l h p).prod (highLine m l h q))
      refine (k.subset (fun v hv => (hK2 v hv).2) hK).congr fun v _ => ?_
      simp only [Function.comp_apply, LinearMap.prod_apply, Function.prod]
      congr 1; ring

lemma list_concave {E ι : Type*} [AddCommGroup E] [Module ℝ E] {rows : List ι} {K : Set E} (hK : Convex ℝ K) {f : ι → E → ℝ} (h : ∀ i ∈ rows, ConcaveOn ℝ K (f i)) :
    ConcaveOn ℝ K fun v => (rows.map fun i => f i v).sum := by
  induction rows with
  | nil => simpa using concaveOn_const (0:ℝ) hK
  | cons i l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h i List.mem_cons_self).add (ih fun j hj => h j (List.mem_cons_of_mem _ hj))

/-- **Theorem 13, the first part.** The ceiling of a piece is concave in `(a, b, t)`. -/
theorem ceiling_concave {rows : List (OffsetRow × Way)} (hn : ∀ k ∈ rows, 0 ≤ k.1.n) (hl : 0 ≤ l) (hlh : l ≤ h) (F : ∀ k ∈ rows, Fits m h k.1 k.2) :
    ConcaveOn ℝ (Region m l h rows) (ceiling m l h rows) :=
  list_concave (region_convex rows) fun k hk => rowTop_concave (hn k hk) hl hlh (F k hk) (region_convex rows) fun _ hv => ⟨hv.1.2, hv.2 k hk⟩

/-! ## No member is above it -/

lemma farCum_ahead (h2 : 0 < 1 + s * (x - m)) : farCum m s a b x = exp (a + b * farAge s (x - m)) := by unfold farCum; rw [ite_eq_left h2]

lemma farCum_passed (h2 : ¬0 < 1 + s * (x - m)) : farCum m s a b x = 0 := by unfold farCum; rw [ite_eq_right h2]

/-- A row at a member with `s` in the piece: its bound is a number there, and the row is not above it. -/
lemma row_below {row : OffsetRow} {w : Way} (hr : row.Legal) (hst : row.l = ⊥) (hl : 0 ≤ l) (hs : s ∈ Icc l h) (hb : 0 < b) (F : Fits m h row w)
    (known : ∀ x : ℝ, row.knownBy = x → 0 < 1 + s * (x - m)) :
    Sound m l h row w (a, b, along l h s b) ∧ adds m s a b row ≤ rowTop m l h row w (a, b, along l h s b) := by
  obtain ⟨seen, l', r, n⟩ := row
  obtain rfl : l' = ⊥ := hst
  have hn : 0 < n := hr.1
  have hr2 := hr.2
  have h0 : 0 ≤ s := hl.trans hs.1
  have hh : 0 ≤ h := h0.trans hs.2
  have start : ∀ {x}, 0 < 1 + s * (x - m) → 0 < 1 + l * (x - m) := fun k => earlier_ahead hl hs.1 k
  have back : ∀ {x}, 0 < 1 + h * (x - m) → 0 < 1 + s * (x - m) := fun k => earlier_ahead h0 hs.2 k
  -- a unit found failed
  have failed : ∀ x u, 0 < 1 + s * (x - m) → 0 ≤ u → u < exp (a + b * farAge s (x - m)) →
      log (exp (-u) - exp (-farCum m s a b x)) ≤ log (1 - exp (-exp (highLine m l h x (a, b, along l h s b)))) := fun x u k hu hux => by
    have h1 := exp_le_exp.mpr (le_over (a := a) hs hb (start k) k hh)
    rw [farCum_ahead k]
    have h2 : exp (-exp (a + b * farAge s (x - m))) < exp (-u) := exp_lt_exp.mpr (by linarith)
    have h3 : exp (-u) ≤ 1 := exp_le_one_iff.mpr (by linarith)
    have h4 : exp (-exp (highLine m l h x (a, b, along l h s b))) ≤ exp (-exp (a + b * farAge s (x - m))) := exp_le_exp.mpr (by linarith)
    exact log_le_log (by linarith) (by linarith)
  unfold Sound adds OffsetRow.value rowTop
  unfold Fits at F
  unfold OffsetRow.knownBy at known
  simp only at F known hr2 ⊢
  cases seen with
  | failedAt x =>
    have k := known x rfl
    have k1 := le_steep (a := a) (m := m) (x := x) hs hb (start k) F
    have pos : 0 < b / (1 + s * (x - m)) := div_pos hb k
    refine ⟨pos.trans_le k1, mul_le_mul_of_nonneg_left ?_ hn.le⟩
    simp only [since, entryHaz, sub_zero]
    rw [farCum_ahead k, farHaz]
    have e : a + log b + b * farAge s (x - m) - log (1 + s * (x - m)) - exp (a + b * farAge s (x - m)) = failLog (a + b * farAge s (x - m)) (b / (1 + s * (x - m))) := by
      rw [failLog, log_div hb.ne' k.ne']; ring
    rw [e]
    exact (failLog_mono pos k1).trans (le_topOver (failLog_continuous _) ⟨under_le hs hb (start k) F, le_over hs hb (start k) k hh⟩)
  | running x =>
    cases w with
    | start =>
      refine ⟨trivial, mul_le_mul_of_nonneg_left ?_ hn.le⟩
      simp only [since, entryHaz, sub_zero]
      linarith [farCum_nonneg (t0 := m) s a b x]
    | _ =>
      refine ⟨trivial, mul_le_mul_of_nonneg_left ?_ hn.le⟩
      simp only [since, entryHaz, sub_zero]
      rw [farCum_ahead (back F)]
      exact neg_le_neg (exp_le_exp.mpr (under_le hs hb (start (back F)) F))
  | failedBy x =>
    refine ⟨trivial, mul_le_mul_of_nonneg_left ?_ hn.le⟩
    simp only [since, entryHaz, sub_zero]
    have := failed x 0 (known x rfl) le_rfl (exp_pos _)
    rwa [neg_zero, exp_zero] at this
  | failedBetween p q =>
    have k := known q rfl
    have hpq : p < q := hr2.2.1
    simp only [since, entryHaz, sub_zero]
    have lt : farCum m s a b p < exp (a + b * farAge s (q - m)) := by
      by_cases kp : 0 < 1 + s * (p - m)
      · rw [farCum_ahead kp]
        have := mul_lt_mul_of_pos_left (farAge_lt h0 kp (sub_lt_sub_right hpq m)) hb
        exact exp_lt_exp.mpr (by linarith)
      · rw [farCum_passed kp]; exact exp_pos _
    cases w with
    | start => exact ⟨trivial, mul_le_mul_of_nonneg_left (failed q _ k (farCum_nonneg _ _ _ _) lt) hn.le⟩
    | apart =>
      have kp := back F
      have h1 := under_le (a := a) hs hb (start kp) F
      have h2 := le_over (a := a) hs hb (start k) k hh
      have h3 := mul_lt_mul_of_pos_left (farAge_lt h0 kp (sub_lt_sub_right hpq m)) hb
      refine ⟨by linarith, mul_le_mul_of_nonneg_left ?_ hn.le⟩
      rw [farCum_ahead kp, farCum_ahead k]
      have h4 := exp_le_exp.mpr h1
      have h5 := exp_le_exp.mpr h2
      have h6 := exp_lt_exp.mpr (show a + b * farAge s (p - m) < a + b * farAge s (q - m) by linarith)
      refine log_le_log (sub_pos.mpr (exp_lt_exp.mpr (by linarith))) (sub_le_sub (exp_le_exp.mpr (by linarith)) (exp_le_exp.mpr (by linarith)))
    | whole =>
      have kp := back F
      have h1 := le_width (a := a) hl hs hb (start kp) F hpq
      have h2 := mul_lt_mul_of_pos_left (farAge_lt h0 kp (sub_lt_sub_right hpq m)) hb
      have pos : 0 < b * (farAge s (q - m) - farAge s (p - m)) := by linarith
      refine ⟨pos.trans_le h1, mul_le_mul_of_nonneg_left ?_ hn.le⟩
      rw [farCum_ahead kp, farCum_ahead k]
      have e : log (exp (-exp (a + b * farAge s (p - m))) - exp (-exp (a + b * farAge s (q - m)))) =
          rangeLog (a + b * farAge s (p - m)) (b * (farAge s (q - m) - farAge s (p - m))) := by
        unfold rangeLog; rw [show a + b * farAge s (p - m) + b * (farAge s (q - m) - farAge s (p - m)) = a + b * farAge s (q - m) by ring]
      rw [e]
      exact (rangeLog_mono pos h1).trans (le_topOver (rangeLog_continuous (pos.trans_le h1)) ⟨under_le hs hb (start kp) F, le_over hs hb (start kp) kp hh⟩)

/-- **Theorem 13, the second part.** The ceiling of a piece is at least the log-likelihood of each member with its `s` in the piece, and the point `(a, b, t)` of such a member is one at which
the ceiling is taken. -/
theorem ceiling_above {rows : List (OffsetRow × Way)} (hr : ∀ k ∈ rows, k.1.Legal ∧ k.1.l = ⊥) (hl : 0 ≤ l) (hs : s ∈ Icc l h) (hb : 0 < b) (F : ∀ k ∈ rows, Fits m h k.1 k.2)
    (first : ∀ k ∈ rows, (t0 : WithTop ℝ) ≤ k.1.knownBy) (h0 : 0 < 1 + s * (t0 - m)) :
    (a, b, along l h s b) ∈ Region m l h rows ∧ farLogLik (rows.map Prod.fst) m s a b ≤ ceiling m l h rows (a, b, along l h s b) := by
  have k := fun k hk => row_below (a := a) (hr k hk).1 (hr k hk).2 hl hs hb (F k hk) fun x hx => later_ahead (hl.trans hs.1) (WithTop.coe_le_coe.mp (hx ▸ first k hk)) h0
  refine ⟨⟨⟨hb, (along_range hs hb).1⟩, fun j hj => (k j hj).1⟩, ?_⟩
  unfold farLogLik ceiling
  rw [List.map_map]
  exact List.sum_le_sum fun j hj => (k j hj).2

/-- The ways at which nothing is given away at the start of the piece: a unit still running is counted as 0, and a range from the start, only where the offset at the start of the piece is at or
past the age, or the earlier end. -/
def Exact (m l : ℝ) (row : OffsetRow) (w : Way) : Prop :=
  match row.seen, w with
  | .running x, .start => ¬0 < 1 + l * (x - m)
  | .failedBetween p _, .start => ¬0 < 1 + l * (p - m)
  | _, _ => True

lemma lines_meet (x : ℝ) : lowLine m l h x (a, b, 0) = a + b * farAge l (x - m) ∧ highLine m l h x (a, b, 0) = a + b * farAge l (x - m) := by
  unfold lowLine highLine tangentOf chordOf
  split_ifs <;> simp only [form_apply] <;> constructor <;> ring

lemma row_exact {row : OffsetRow} {w : Way} (hr : row.Legal) (hst : row.l = ⊥) (hl : 0 ≤ l) (hlh : l ≤ h) (hb : 0 < b) (F : Fits m h row w) (X : Exact m l row w)
    (known : ∀ x : ℝ, row.knownBy = x → 0 < 1 + l * (x - m)) : rowTop m l h row w (a, b, 0) = adds m l a b row := by
  obtain ⟨seen, l', r, n⟩ := row
  obtain rfl : l' = ⊥ := hst
  have hr2 := hr.2
  have back : ∀ {x}, 0 < 1 + h * (x - m) → 0 < 1 + l * (x - m) := fun k => earlier_ahead hl hlh k
  unfold adds OffsetRow.value rowTop
  unfold Fits at F
  unfold Exact at X
  unfold OffsetRow.knownBy at known
  simp only [(lines_meet _).1, (lines_meet _).2, topOver_one] at F X known hr2 ⊢
  cases seen with
  | failedAt x =>
    have k := known x rfl
    simp only [since, entryHaz, sub_zero]
    rw [farCum_ahead k, farHaz, failLog, steep, form_apply]
    simp only [zero_mul, zero_add, mul_zero, add_zero]
    rw [one_div_mul_eq_div, log_div hb.ne' k.ne']; ring
  | running x =>
    cases w with
    | start => simp only [since, entryHaz, sub_zero]; rw [farCum_passed X]; simp
    | _ => simp only [since, entryHaz, sub_zero]; rw [farCum_ahead (back F)]
  | failedBy x => simp only [since, entryHaz, sub_zero]; rw [farCum_ahead (known x rfl)]
  | failedBetween p q =>
    have k := known q rfl
    cases w with
    | start => simp only [since, entryHaz, sub_zero]; rw [farCum_ahead k, farCum_passed X]; simp
    | apart => simp only [since, entryHaz, sub_zero]; rw [farCum_ahead k, farCum_ahead (back F)]
    | whole =>
      simp only [since, entryHaz, sub_zero]; rw [farCum_ahead k, farCum_ahead (back F), rangeLog, width, form_apply]
      congr 5; ring_nf

/-- **Theorem 13, the third part.** At `t = 0` the ceiling is the log-likelihood at the start of the piece, if no offset of the piece passes the age of a unit still running or the earlier end of a
range, and also where the offset at its start is such an age. -/
theorem ceiling_exact {rows : List (OffsetRow × Way)} (hr : ∀ k ∈ rows, k.1.Legal ∧ k.1.l = ⊥) (hl : 0 ≤ l) (hlh : l ≤ h) (hb : 0 < b) (F : ∀ k ∈ rows, Fits m h k.1 k.2)
    (X : ∀ k ∈ rows, Exact m l k.1 k.2) (first : ∀ k ∈ rows, (t0 : WithTop ℝ) ≤ k.1.knownBy) (h0 : 0 < 1 + l * (t0 - m)) :
    ceiling m l h rows (a, b, 0) = farLogLik (rows.map Prod.fst) m l a b := by
  unfold farLogLik ceiling
  rw [List.map_map]
  exact congrArg List.sum (List.map_congr_left fun k hk =>
    row_exact (hr k hk).1 (hr k hk).2 hl hlh hb (F k hk) (X k hk) fun x hx => later_ahead hl (WithTop.coe_le_coe.mp (hx ▸ first k hk)) h0)

end Surpyval.MeasureOffset

#print axioms Surpyval.MeasureOffset.ceiling_concave
#print axioms Surpyval.MeasureOffset.ceiling_above
#print axioms Surpyval.MeasureOffset.ceiling_exact
