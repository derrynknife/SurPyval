import SurpyvalProofs.OffsetKinks

/-!
# From the numbers of a cell to a peak at an age that the offset passes

**Theorem 9b** of `docs/proofs/offsets_mixtures.rst` once more, for a Weibull with an offset: here from the numbers that are worked out for a cell straight to what the profile
does on it. The data are of all four kinds, and *each unit was watched from the start* (`row.l = ⊥`). At an age `p`, before the first age `x1` at which a unit is known to have
failed, units were last seen running, or intervals start, or both; and on the cell, from `u` to `v` in the coordinate of a chart, the offset passes `p` and no other such age.

**What is asked** is one structure of plain inequalities for each chart and kind: `FarAtAge`, `FarBeforeAge`, `NearAtAge` and `NearBeforeAge`, of the numbers `KinkNumbers`. They
are:

* those of any cell (`Checks`), for the rows at the ages that are kept: the line, the ranges of the hazards and of the ages (`farRange`, `nearRange`), the bounds of the second
  derivatives over these ranges (`WorkedOut`), and that the best `(a, b)` is within `r` of the line (`need`), with what the passed units add (`left`);
* that the profile of the rows without the passed units falls on the cell (`falls`);
* those of the units at the age (`PassNumbers.FarCell`, `PassNumbers.NearCell`), and for the two kinds `PassNumbers.Rises` or `PassNumbers.Falls`, with `total`.

**What follows**:

* **for shapes below 1** (`far_kink_at_age`, `near_kink_at_age`): before the age the profile rises, or falls and then rises; beyond it it falls. The one peak inside the cell is
  at the age, and `far_kink_height`, `near_kink_height` bound its height;
* **for shapes above 1, up to 2** (`far_kink_before_age`, `near_kink_before_age`): on the whole cell the profile falls, or rises and then falls; and the height is bounded by the
  profile and its slope at one place where it still rises.

**On the way** it is shown that there is one best `(a, b)` at each offset of the cell (`FarChecked.unique`, `NearChecked.unique`): the passed units take nothing from the curve in
`(a, b)` that the others have (`all_curve`), whether or not a failure has a known age.

The slope of the profile is asked where it is used (`HasDerivWithinAt`, to the right). That given data have a cell with such numbers is a computation, and not shown here; nor is
anything of the rounding in it.
-/

open Real Set Filter Topology

namespace Surpyval

open Passing

/-- **The numbers of a cell on which the offset passes the age `p`.** -/
structure KinkNumbers where
  /-- the age that is passed -/
  p : ℝ
  /-- the two sides of the cell, in the chart's coordinate -/
  u : ℝ
  v : ℝ
  /-- the middle, the line of the best `(a, b)` through it, and the two steps across the line -/
  w : Frame
  /-- half the width of the cell -/
  h : ℝ
  /-- how far from the line is looked, in steps -/
  r : ℝ
  /-- the most that `b`, and `a`, change in one step -/
  g : ℝ
  ga : ℝ
  /-- the range of `b` -/
  bl : ℝ
  bh : ℝ
  /-- of the rows beyond the age: the least that it curves down across the line, the most of the mixed second derivatives, and the range of the one along the line -/
  m : ℝ
  k : ℝ
  B1 : ℝ
  B2 : ℝ
  /-- the most that the slope across the line is at the middle, and what the rows left out add to it -/
  f : ℝ
  eps : ℝ
  /-- with `(a, b)` held: the bound of the second derivative in the chart's coordinate (below for shapes under 1, above for shapes over 1), and the most of the mixed ones -/
  level : ℝ
  held : ℝ
  /-- the range of the log hazard at each part -/
  J : RowPart × ℝ → HazardRange
  /-- the times from `x1` of the ages that the offset has not passed on the cell -/
  on : ℝ → Prop
  /-- the numbers for the units at the age -/
  N : PassNumbers

namespace KinkNumbers

section Defs

variable (K : KinkNumbers) (A : ChartAges) (R : RowPart → PartRange) (rows : List OffsetRow) (x1 : ℝ)

open Classical in
/-- What the rows add at the ages that are kept. -/
noncomputable def parts : List (RowPart × ℝ) := allParts rows x1 K.on

/-- The slope at the middle in a direction, of the sum over these. -/
noncomputable def slopeIn (ξ : ℝ × ℝ × ℝ) : ℝ := partsFirst A (K.parts rows x1) (K.w.s0, K.w.a0, K.w.b0) ξ

/-- **What is checked of them in either chart**: first that some unit is at the age; then that the rows at the other ages have the bounds of a cell, with the ranges `R` of the
ages, that the best `(a, b)` is within `r`, and that the profile of the rows beyond the age falls; and that the ranges of `(a, b)` and of the later ages are among the numbers for
the units at the age. -/
structure Checks : Prop where
  some : ∃ row ∈ rows, row.seen = .running K.p ∨ ∃ q, row.seen = .failedBetween K.p q
  passed : ¬K.on (K.p - x1)
  later_on : ∀ d, 0 ≤ d → K.on d
  middle : K.w.s0 ∈ Icc K.u K.v
  h_low : K.w.s0 - K.u ≤ K.h
  h_high : K.v - K.w.s0 ≤ K.h
  g_nonneg : 0 ≤ K.g
  g_high : K.w.b1 ^ 2 + K.w.b2 ^ 2 ≤ K.g ^ 2
  ga_nonneg : 0 ≤ K.ga
  ga_high : K.w.a1 ^ 2 + K.w.a2 ^ 2 ≤ K.ga ^ 2
  b_low : K.bl ≤ K.w.b0 - (|K.w.tb| * K.h + K.r * K.g)
  b_high : K.w.b0 + (|K.w.tb| * K.h + K.r * K.g) ≤ K.bh
  ends : ∀ k ∈ K.parts rows x1, k.1.Ends A K.w K.h K.r K.bl K.bh (R k.1) (K.J k)
  worked : WorkedOut K.w (K.parts rows x1) (fun k => R k.1) K.J K.bl K.bh K.m K.k K.B1 K.B2
  across : K.slopeIn A rows x1 K.w.out1 ^ 2 + K.slopeIn A rows x1 K.w.out2 ^ 2 ≤ K.f ^ 2
  m_pos : 0 < K.m
  k_nonneg : 0 ≤ K.k
  f_nonneg : 0 ≤ K.f
  eps_nonneg : 0 ≤ K.eps
  need : (K.f + K.k * K.h + K.eps) / K.m < K.r
  falls : K.slopeIn A rows x1 K.w.line + (K.k * K.f / K.m + K.h * max |K.B1| |K.B2 + K.k ^ 2 / K.m|) < 0
  a_low : K.N.a0 ≤ K.w.a0 - (|K.w.ta| * K.h + K.r * K.ga)
  a_high : K.w.a0 + (|K.w.ta| * K.h + K.r * K.ga) ≤ K.N.a1
  b0_low : K.N.b0 ≤ K.bl
  b1_high : K.bh ≤ K.N.b1
  later : ∀ row ∈ rows, ∀ q, row.seen = .failedBetween K.p q →
    K.N.V0 q ≤ exp (K.J (.failedBy (q - x1), row.n)).zl ∧ exp (K.J (.failedBy (q - x1), row.n)).zh ≤ K.N.V1 q ∧ (∀ y ∈ (R (.failedBy (q - x1))).Y, |y| ≤ K.N.Y q) ∧
      (∀ y ∈ (R (.failedBy (q - x1))).Y1, K.bh * |y| ≤ K.N.Y1 q) ∧ ∀ y ∈ (R (.failedBy (q - x1))).Y2, K.bh * |y| ≤ K.N.Y2 q

end Defs

/-! ## The rows beyond the age -/

/-- The rows beyond the age have the same parts at the ages that are kept. -/
lemma allParts_beyond {rows : List OffsetRow} {x1 p : ℝ} {on : ℝ → Prop} [DecidablePred on] (start : ∀ row ∈ rows, row.l = ⊥) (hp : ¬on (p - x1)) :
    allParts (rowsBeyond p rows) x1 on = allParts rows x1 on := by
  induction rows with
  | nil => rfl
  | cons row rows ih =>
    have ih := ih fun r hr => start r (List.mem_cons_of_mem _ hr)
    have h0 := start row List.mem_cons_self
    obtain ⟨seen, l, r, n⟩ := row
    obtain rfl : l = ⊥ := h0
    unfold allParts rowsBeyond at ih ⊢
    rw [List.filterMap_cons, List.flatMap_cons]
    cases seen with
    | failedAt x => simp only [OffsetRow.beyondAge, List.flatMap_cons, ih]
    | failedBy x => simp only [OffsetRow.beyondAge, List.flatMap_cons, ih]
    | running t =>
      by_cases e : t = p
      · subst e
        simp only [OffsetRow.beyondAge, ite_true, ih, OffsetRow.parts, OffsetRow.seenPart, OffsetRow.entryPart, hp, ite_false, List.nil_append]
      · simp only [OffsetRow.beyondAge, e, ite_false, List.flatMap_cons, ih]
    | failedBetween t q =>
      by_cases e : t = p
      · subst e
        simp only [OffsetRow.beyondAge, ite_true, List.flatMap_cons, ih, OffsetRow.parts, OffsetRow.seenPart, OffsetRow.entryPart, hp, ite_false]
      · simp only [OffsetRow.beyondAge, e, ite_false, List.flatMap_cons, ih]

/-- An age of a row beyond is one of the rows, and not `p`. -/
lemma beyond_has {rows : List OffsetRow} {x1 p : ℝ} (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (hp : p < x1) {r : OffsetRow} (hr : r ∈ rowsBeyond p rows) {t : ℝ}
    (ht : r.HasAge t) : t ≠ p ∧ ∃ row ∈ rows, row.HasAge t := by
  constructor
  · rintro rfl
    have h1 := (beyond_data (p := t) H).first r hr
    have h3 := beyond_start start r hr
    have h4 := fun h => (beyond_ages (t := t) hr h).1 rfl
    have late : ∀ x : ℝ, (x1 : WithTop ℝ) ≤ x → t ≠ x := fun x h e => by rw [← e] at h; exact absurd (WithTop.coe_le_coe.mp h) (not_le.mpr hp)
    obtain ⟨seen, l, r', n⟩ := r
    obtain rfl : l = ⊥ := h3
    rcases ht with ht | ht
    · exact absurd ht.symm (WithBot.coe_ne_bot)
    cases seen with
    | failedAt x => exact late x h1 ht
    | failedBy x => exact late x h1 ht
    | running x => exact h4 (.inl (congrArg Seen.running ht.symm))
    | failedBetween x q =>
      rcases ht with ht | ht
      · exact h4 (.inr ⟨q, by rw [ht]⟩)
      · exact late q h1 ht
  · obtain ⟨row, hrow, e⟩ := mem_beyond hr
    refine ⟨row, hrow, ?_⟩
    obtain ⟨seen, l, r', n⟩ := row
    cases seen with
    | failedAt x => obtain rfl := Option.some.inj e; exact ht
    | failedBy x => obtain rfl := Option.some.inj e; exact ht
    | running x =>
      simp only [OffsetRow.beyondAge] at e
      split_ifs at e
      obtain rfl := Option.some.inj e; exact ht
    | failedBetween x q =>
      simp only [OffsetRow.beyondAge] at e
      split_ifs at e
      · obtain rfl := Option.some.inj e
        rcases ht with ht | ht
        · exact .inl ht
        · exact .inr (.inr ht)
      · obtain rfl := Option.some.inj e; exact ht

/-! ## What the numbers of a cell say of its points -/

section Inside

variable {K : KinkNumbers} {A : ChartAges} {R : RowPart → PartRange} {rows : List OffsetRow} {x1 : ℝ}

namespace Checks

variable (c : K.Checks A R rows x1)
include c

lemma order : K.u ≤ K.v := c.middle.1.trans c.middle.2

lemma half : ∀ s ∈ Icc K.u K.v, |s - K.w.s0| ≤ K.h := fun s hs => by
  rw [abs_le]; constructor <;> linarith [hs.1, hs.2, c.h_low, c.h_high]

lemma h_pos : 0 ≤ K.h := by linarith [c.middle.1, c.h_low]

lemma r_pos : 0 < K.r :=
  lt_of_le_of_lt (div_nonneg (add_nonneg (add_nonneg c.f_nonneg (mul_nonneg c.k_nonneg c.h_pos)) c.eps_nonneg) c.m_pos.le) c.need

/-- How far `a` goes on the cell. -/
lemma a_reach : ∀ q ∈ K.w.region K.u K.v K.r, |q.2.1 - K.w.a0| ≤ |K.w.ta| * K.h + K.r * K.ga := by
  rintro q ⟨s, hs, x, y, hxy, rfl⟩
  have e : K.w.A s x y - K.w.a0 = K.w.ta * (s - K.w.s0) + (K.w.a1 * x + K.w.a2 * y) := by unfold Frame.A; ring
  change |K.w.A s x y - K.w.a0| ≤ _
  rw [e]
  refine (abs_add_le _ _).trans (add_le_add ?_ (two_abs c.r_pos.le c.ga_nonneg hxy c.ga_high))
  rw [abs_mul]; exact mul_le_mul_of_nonneg_left (c.half s hs) (abs_nonneg _)

section Region

variable (ah : ∀ s ∈ Icc K.u K.v, ∀ k ∈ K.parts rows x1, k.1.Ahead A s) (hR : ∀ s ∈ Icc K.u K.v, ∀ k ∈ K.parts rows x1, k.1.InRange A s (R k.1))
include ah hR

lemma inside : AllInside A K.w (K.parts rows x1) (fun k => R k.1) K.J K.bl K.bh K.u K.v K.r :=
  all_inside c.r_pos.le c.middle c.half c.g_nonneg c.g_high c.b_low c.b_high ah hR c.ends

lemma derivs : (partsPartials A (K.parts rows x1)).Of (fun s a b => partsLogLik A (K.parts rows x1) (s, a, b)) (K.w.region K.u K.v K.r) := by
  have off : ∀ q ∈ K.w.region K.u K.v K.r, q.1 ∈ Icc K.u K.v := by rintro q ⟨s, hs, x, y, hxy, rfl⟩; exact hs
  exact parts_partials _ (fun q hq => c.worked.up.trans_le (c.inside ah hR q hq).1.1) fun q hq => ah _ (off q hq)

lemma bounds : CellBounds K.w (partsPartials A (K.parts rows x1)) K.u K.v K.r K.m K.k K.B1 K.B2 := cell_bounds (c.inside ah hR) c.worked

/-- The cell's numbers are those that the theorem on a cell asks, with `eps` for the passed age or, for the rows beyond it, without. -/
lemma checked {e : ℝ} (he : e = K.eps ∨ e = 0) : Checked K.w (partsPartials A (K.parts rows x1)) K.u K.v K.h K.r K.m K.k K.B1 K.B2 K.f e where
  middle := c.middle
  half := c.half
  bounds := c.bounds ah hR
  start := by
    obtain ⟨e1, e2, -⟩ := slopes_are A (K.parts rows x1) K.w K.w.s0 K.w.a0 K.w.b0
    rw [e1, e2]; exact c.across
  m_pos := c.m_pos
  k_nonneg := c.k_nonneg
  f_nonneg := c.f_nonneg
  eps_nonneg := by rcases he with rfl | rfl; exacts [c.eps_nonneg, le_rfl]
  need := by
    rcases he with rfl | rfl
    · exact c.need
    · refine lt_of_le_of_lt (div_le_div_of_nonneg_right ?_ c.m_pos.le) c.need
      linarith [c.eps_nonneg]

end Region

end Checks

end Inside

/-! ## The passed units on the cell, and the rows beyond the age -/

section Inside

variable {K : KinkNumbers} {A : ChartAges} {R : RowPart → PartRange} {rows : List OffsetRow} {x1 : ℝ} {C : PassChart x1}

/-- The two ways in which a chart is written down are the same. -/
structure SameChart (A : ChartAges) (C : PassChart x1) : Prop where
  y : ∀ s t, C.y s t = A.y s (t - x1)
  ahead : ∀ s ∈ C.dom, ∀ t, 0 < C.w s t → A.ahead s (t - x1)

lemma SameChart.later (S : SameChart A C) {s d : ℝ} (hs : s ∈ C.dom) (hd : 0 ≤ d) : A.ahead s d := by
  have := S.ahead s hs (x1 + d) (C.ahead s hs _ (by linarith))
  rwa [add_sub_cancel_left] at this

/-- The slopes of the coordinate of an age from `x1` on. -/
lemma SameChart.slopes (S : SameChart A C) {s q : ℝ} (hs : s ∈ C.dom) (hq : x1 ≤ q) :
    deriv (fun s => C.y s q) s = A.y1 s (q - x1) ∧ deriv (deriv fun s => C.y s q) s = A.y2 s (q - x1) := by
  have e : (fun s => C.y s q) = fun s => A.y s (q - x1) := funext fun s => S.y s q
  have d : ∀ r ∈ C.dom, HasDerivAt (fun s => A.y s (q - x1)) (A.y1 r (q - x1)) r := fun r hr => A.dy (S.later hr (sub_nonneg.mpr hq))
  rw [e]
  refine ⟨(d s hs).deriv, ?_⟩
  have e1 : deriv (fun s => A.y s (q - x1)) =ᶠ[𝓝 s] fun s => A.y1 s (q - x1) := by
    filter_upwards [C.dom_open.mem_nhds hs] with r hr using (d r hr).deriv
  rw [e1.deriv_eq]
  exact (A.dy1 (S.later hs (sub_nonneg.mpr hq))).deriv

/-- An interval from `p` counts, beyond the age, as a unit found failed by its later age. -/
lemma interval_part (start : ∀ row ∈ rows, row.l = ⊥) (hp : ¬K.on (K.p - x1)) {row : OffsetRow} (hrow : row ∈ rows) {q : ℝ} (e : row.seen = .failedBetween K.p q) :
    (RowPart.failedBy (q - x1), row.n) ∈ K.parts rows x1 := by
  classical
  refine List.mem_flatMap.mpr ⟨row, hrow, ?_⟩
  have h0 := start row hrow
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : l = ⊥ := h0
  obtain rfl : seen = .failedBetween K.p q := e
  simp only [OffsetRow.parts, OffsetRow.seenPart, hp, ite_false]
  exact List.mem_append_left _ List.mem_cons_self

namespace Checks

variable (c : K.Checks A R rows x1)
include c

/-- **The numbers of the passing are right all over the cell.** -/
lemma at_ (S : SameChart A C) (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (dom : Icc K.u K.v ⊆ C.dom)
    (inside : AllInside A K.w (K.parts rows x1) (fun k => R k.1) K.J K.bl K.bh K.u K.v K.r) {s a b : ℝ} (hq : (s, a, b) ∈ K.w.region K.u K.v K.r) :
    K.N.At C K.p rows s a b := by
  have hs : s ∈ Icc K.u K.v := by obtain ⟨s', hs, x, y, hxy, e⟩ := hq; rw [(Prod.mk.inj e).1]; exact hs
  have ha := abs_le.mp (c.a_reach _ hq)
  have hb := (inside _ hq).1
  simp only at ha hb
  refine ⟨by linarith [ha.1, c.a_low], by linarith [ha.2, c.a_high], c.b0_low.trans hb.1, hb.2.trans c.b1_high, fun row hrow q e => ?_⟩
  obtain ⟨-, h1q⟩ := PassChart.interval_known H hrow e
  obtain ⟨n1, n2, n3, n4, n5⟩ := c.later row hrow q e
  obtain ⟨⟨r1, r2, r3⟩, r4⟩ := (inside _ hq).2 _ (interval_part start c.passed hrow e)
  have b0 : 0 < b := c.worked.up.trans_le hb.1
  have bh0 : ∀ {x y : ℝ}, K.bh * |x| ≤ y → b * |x| ≤ y := fun h => (mul_le_mul_of_nonneg_right hb.2 (abs_nonneg _)).trans h
  obtain ⟨e1, e2⟩ := S.slopes (dom hs) h1q
  have e3 : C.cum s a b q = exp (a + b * A.y s (q - x1)) := by rw [C.cum_ahead (C.ahead s (dom hs) q h1q), S.y]
  rw [e1, e2, e3, S.y]
  exact ⟨n1.trans (exp_le_exp.mpr r4.1), (exp_le_exp.mpr r4.2).trans n2, n3 _ r1, bh0 (n4 _ r2), bh0 (n5 _ r3)⟩

section Beyond

variable (ah : ∀ s ∈ Icc K.u K.v, ∀ k ∈ K.parts rows x1, k.1.Ahead A s) (hR : ∀ s ∈ Icc K.u K.v, ∀ k ∈ K.parts rows x1, k.1.InRange A s (R k.1))
  {L0 : ℝ → ℝ → ℝ → ℝ} (whole : ∀ s ∈ Icc K.u K.v, ∀ a b, 0 < b → L0 s a b = partsLogLik A (K.parts rows x1) (s, a, b))
include ah hR whole

/-- `L0` is the log-likelihood of the rows beyond the age: its derivatives are those of the sum over the parts. -/
lemma derivs0 : (partsPartials A (K.parts rows x1)).Of L0 (K.w.region K.u K.v K.r) := by
  refine (c.derivs ah hR).congr ?_
  rintro q ⟨s, hs, x, y, hxy, rfl⟩
  exact whole s hs _ _ ((c.bounds ah hR).up s hs x y hxy)

/-- The profile of the rows beyond the age falls all over the cell. -/
lemma falls0 {P0 : ℝ → ℝ} (tops : ∀ s ∈ Icc K.u K.v, OneTop L0 P0 s) : StrictAntiOn P0 (Icc K.u K.v) := by
  refine (cell_falls (c.checked ah hR (.inr rfl)) (c.derivs0 ah hR whole) tops ?_).1
  rw [(slopes_are A (K.parts rows x1) K.w K.w.s0 K.w.a0 K.w.b0).2.2]
  exact c.falls

/-- Its second derivative in the chart's coordinate, with `(a, b)` held, is among those worked out. -/
lemma held0 {S : Set ℝ} (hS : ∀ V O b, InBoxes (K.parts rows x1) (fun k => R k.1) K.J K.bl K.bh V O b → secondOf (K.parts rows x1) V O b (1, 0, 0) (1, 0, 0) ∈ S)
    {s a b : ℝ} (hs : s ∈ Ioo K.u K.v) (hq : (s, a, b) ∈ K.w.region K.u K.v K.r) : deriv (deriv fun s => L0 s a b) s ∈ S := by
  have hb : 0 < b := c.worked.up.trans_le (c.inside ah hR _ hq).1.1
  rw [← held_line, parts_line hs hb whole ah]
  exact second_in_range (c.inside ah hR) hS _ hq

/-- And those along a line, in steps of the frame. -/
lemma curve0 {level held : ℝ} (hh : 0 ≤ held) (lev : ∀ V O b, InBoxes (K.parts rows x1) (fun k => R k.1) K.J K.bl K.bh V O b → secondOf (K.parts rows x1) V O b (1, 0, 0) (1, 0,
    0) ≤ level)
    {c1 c2 : ℝ} (mix : ∀ V O b, InBoxes (K.parts rows x1) (fun k => R k.1) K.J K.bl K.bh V O b →
      |secondOf (K.parts rows x1) V O b K.w.out1 (1, 0, 0)| ≤ c1 ∧ |secondOf (K.parts rows x1) V O b K.w.out2 (1, 0, 0)| ≤ c2) (hc : c1 ^ 2 + c2 ^ 2 ≤ held ^ 2)
    {s a b : ℝ} (hs : s ∈ Ioo K.u K.v) (hq : (s, a, b) ∈ K.w.region K.u K.v K.r) (δ h0 h1 : ℝ) :
    deriv (deriv fun r => L0 (s + r * δ) (a + r * (K.w.a1 * h0 + K.w.a2 * h1)) (b + r * (K.w.b1 * h0 + K.w.b2 * h1))) 0 ≤
      level * δ ^ 2 + 2 * |δ| * (held * √(h0 ^ 2 + h1 ^ 2)) - K.m * (h0 ^ 2 + h1 ^ 2) := by
  have ins := c.inside ah hR
  have hb : 0 < b := c.worked.up.trans_le (ins _ hq).1.1
  rw [parts_line hs hb whole ah]
  have k1 := second_in_range (S := Iic level) ins lev _ hq
  have k2 := second_in_range (S := {x | |x| ≤ c1}) ins (fun V O b h => (mix V O b h).1) _ hq
  have k3 := second_in_range (S := {x | |x| ≤ c2}) ins (fun V O b h => (mix V O b h).2) _ hq
  have k4 := (c.bounds ah hR).curve
  obtain ⟨s', hs', x, y, hxy, e⟩ := hq
  have k4 := k4 s' hs' x y hxy h0 h1
  obtain ⟨e1, e⟩ := Prod.mk.inj e
  obtain ⟨e2, e3⟩ := Prod.mk.inj e
  rw [← e2, ← e3, ← e1] at k4
  rw [mem_Iic] at k1
  rw [mem_ofPred_eq, parts_second_expand] at k2 k3
  rw [parts_second_expand]
  simp only [Frame.curve11, Frame.curve12, Frame.curve22, partsPartials] at k4
  simp only [Frame.out1, Frame.out2] at k2 k3
  generalize partsSecond A (K.parts rows x1) (s, a, b) (1, 0, 0) (1, 0, 0) = Sss at *
  generalize partsSecond A (K.parts rows x1) (s, a, b) (1, 0, 0) (0, 1, 0) = Ssa at *
  generalize partsSecond A (K.parts rows x1) (s, a, b) (1, 0, 0) (0, 0, 1) = Ssb at *
  generalize partsSecond A (K.parts rows x1) (s, a, b) (0, 1, 0) (0, 1, 0) = Saa at *
  generalize partsSecond A (K.parts rows x1) (s, a, b) (0, 1, 0) (0, 0, 1) = Sab at *
  generalize partsSecond A (K.parts rows x1) (s, a, b) (0, 0, 1) (0, 0, 1) = Sbb at *
  simp only [zero_mul, mul_zero, mul_one, add_zero, zero_add] at k2 k3
  have sum : (K.w.a1 * Ssa + K.w.b1 * Ssb) ^ 2 + (K.w.a2 * Ssa + K.w.b2 * Ssb) ^ 2 ≤ held ^ 2 := by
    refine le_trans (add_le_add ?_ ?_) hc
    · exact sq_le_sq' (by linarith [(abs_le.mp k2).1]) (abs_le.mp k2).2
    · exact sq_le_sq' (by linarith [(abs_le.mp k3).1]) (abs_le.mp k3).2
  have k5 := two_abs (x := h0) (y := h1) (sqrt_nonneg (h0 ^ 2 + h1 ^ 2)) hh (by rw [sq_sqrt (by positivity)]) sum
  have k6 : δ * ((K.w.a1 * Ssa + K.w.b1 * Ssb) * h0 + (K.w.a2 * Ssa + K.w.b2 * Ssb) * h1) ≤ |δ| * (√(h0 ^ 2 + h1 ^ 2) * held) :=
    (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left k5 (abs_nonneg _))
  have k7 := mul_le_mul_of_nonneg_right k1 (sq_nonneg δ)
  linarith

end Beyond

end Checks

end Inside

/-! ## There is one best `(a, b)` at an offset -/

section One

variable {A : ChartAges} {q : ℝ × ℝ × ℝ} {rows : List OffsetRow} {x1 p : ℝ}

/-- What an interval adds, with the offset held, is strictly concave in `(a, b)`. -/
lemma between_second {d e : ℝ} (hb : 0 < q.2.2) (hk : (RowPart.failedBetween d e).Ahead A q.1) (da db : ℝ) :
    (RowPart.failedBetween d e).second A q (0, da, db) (0, da, db) ≤ 0 ∧ ((RowPart.failedBetween d e).second A q (0, da, db) (0, da, db) = 0 → da + db * A.y q.1 e = 0) := by
  have h1 := below_later hb hk.1 hk.2
  have hD : 0 < exp (q.2.1 + q.2.2 * A.y q.1 e) - exp (q.2.1 + q.2.2 * A.y q.1 d) := sub_pos.mpr (exp_lt_exp.mpr h1)
  have hw : 0 < q.2.2 * (A.y q.1 e - A.y q.1 d) := mul_pos hb (sub_pos.mpr (A.later hk.1 hk.2).2)
  have form : (RowPart.failedBetween d e).second A q (0, da, db) (0, da, db) =
      -(exp (q.2.1 + q.2.2 * A.y q.1 d) * (da + db * A.y q.1 d) ^ 2 +
        smallHazard (exp (q.2.1 + q.2.2 * A.y q.1 e) - exp (q.2.1 + q.2.2 * A.y q.1 d)) * (largeHazard (exp (q.2.1 + q.2.2 * A.y q.1 e) - exp (q.2.1 + q.2.2 * A.y q.1 d)) - 1) *
          (da + db * A.y q.1 e + wayShare (q.2.2 * (A.y q.1 e - A.y q.1 d)) * (db * (A.y q.1 e - A.y q.1 d))) ^ 2 +
        wayShare (q.2.2 * (A.y q.1 e - A.y q.1 d)) * (1 + wayShare (q.2.2 * (A.y q.1 e - A.y q.1 d))) *
          smallHazard (exp (q.2.1 + q.2.2 * A.y q.1 e) - exp (q.2.1 + q.2.2 * A.y q.1 d)) * (db * (A.y q.1 e - A.y q.1 d)) ^ 2) := by
    simp only [RowPart.second, RowPart.numbers, RowPart.own2, RowNumbers.second, RowNumbers.bent, RowNumbers.slope, goes, goes2]; ring
  rw [form]
  have u0 := exp_pos (q.2.1 + q.2.2 * A.y q.1 d)
  have s0 := small_pos hD
  have l0 := sub_pos.mpr (large_gt hD)
  have k0 := way_pos hw
  have t1 := mul_nonneg u0.le (sq_nonneg (da + db * A.y q.1 d))
  have t2 := mul_nonneg (mul_pos s0 l0).le (sq_nonneg (da + db * A.y q.1 e + wayShare (q.2.2 * (A.y q.1 e - A.y q.1 d)) * (db * (A.y q.1 e - A.y q.1 d))))
  have c3 : 0 < wayShare (q.2.2 * (A.y q.1 e - A.y q.1 d)) * (1 + wayShare (q.2.2 * (A.y q.1 e - A.y q.1 d))) *
      smallHazard (exp (q.2.1 + q.2.2 * A.y q.1 e) - exp (q.2.1 + q.2.2 * A.y q.1 d)) := mul_pos (mul_pos k0 (by linarith)) s0
  have t3 := mul_nonneg c3.le (sq_nonneg (db * (A.y q.1 e - A.y q.1 d)))
  refine ⟨by linarith, fun h => ?_⟩
  have e1 : (da + db * A.y q.1 d) ^ 2 = 0 := (mul_eq_zero.mp (by linarith)).resolve_left u0.ne'
  have e3 : (db * (A.y q.1 e - A.y q.1 d)) ^ 2 = 0 := (mul_eq_zero.mp (by linarith)).resolve_left c3.ne'
  have e1 := pow_eq_zero_iff (two_ne_zero) |>.mp e1
  have e3 := pow_eq_zero_iff (two_ne_zero) |>.mp e3
  linear_combination e1 + e3

/-- What a unit found failed by an age adds has no second derivative in a direction in which `z` does not move. -/
lemma found_second {d : ℝ} (da db : ℝ) (h : da + db * A.y q.1 d = 0) : (RowPart.failedBy d).second A q (0, da, db) (0, da, db) = 0 := by
  have : (RowPart.failedBy d).second A q (0, da, db) (0, da, db) =
      -(smallHazard (exp (q.2.1 + q.2.2 * A.y q.1 d)) * (largeHazard (exp (q.2.1 + q.2.2 * A.y q.1 d)) - 1) * (da + db * A.y q.1 d) ^ 2) := by
    simp only [RowPart.second, RowPart.numbers, RowPart.own2, RowNumbers.second, RowNumbers.bent, RowNumbers.slope, goes, goes2]; ring
  rw [this, h]; ring

/-- What a row adds, with the offset held, is concave in `(a, b)`. -/
lemma second_nonpos {k : RowPart} (hb : 0 < q.2.2) (hk : k.Ahead A q.1) (da db : ℝ) : k.second A q (0, da, db) (0, da, db) ≤ 0 := by
  have own : ∀ x : ℝ, 0 ≤ x * x / q.2.2 ^ 2 := fun x => div_nonneg (mul_self_nonneg x) (sq_nonneg _)
  cases k with
  | failedAt d =>
    simp only [RowPart.second, RowPart.numbers, RowPart.own2, RowNumbers.second, RowNumbers.bent, RowNumbers.slope, goes, goes2]
    have := own db
    have := mul_nonneg (exp_pos (q.2.1 + q.2.2 * A.y q.1 d)).le (sq_nonneg (da + db * A.y q.1 d))
    nlinarith
  | running d =>
    simp only [RowPart.second, RowPart.numbers, RowPart.own2, RowNumbers.second, RowNumbers.bent, RowNumbers.slope, goes, goes2]
    have := mul_nonneg (exp_pos (q.2.1 + q.2.2 * A.y q.1 d)).le (sq_nonneg (da + db * A.y q.1 d))
    nlinarith
  | failedBy d =>
    simp only [RowPart.second, RowPart.numbers, RowPart.own2, RowNumbers.second, RowNumbers.bent, RowNumbers.slope, goes, goes2]
    have h0 := exp_pos (q.2.1 + q.2.2 * A.y q.1 d)
    have := mul_nonneg (mul_nonneg (small_pos h0).le (sub_pos.mpr (large_gt h0)).le) (sq_nonneg (da + db * A.y q.1 d))
    nlinarith
  | failedBetween d e => exact (between_second hb hk da db).1

lemma sums_zero {ι : Type*} {l : List ι} {f g : ι → ℝ} (h : ∀ i ∈ l, f i ≤ 0 ∧ (f i = 0 → g i = 0)) : (l.map f).sum ≤ 0 ∧ ((l.map f).sum = 0 → (l.map g).sum = 0) := by
  induction l with
  | nil => simp
  | cons i l ih =>
    obtain ⟨h1, h2⟩ := ih fun j hj => h j (List.mem_cons_of_mem _ hj)
    obtain ⟨h3, h4⟩ := h i List.mem_cons_self
    simp only [List.map_cons, List.sum_cons]
    exact ⟨by linarith, fun e => by rw [h2 (by linarith), h4 (by linarith), add_zero]⟩

/-- **The passed units take nothing from the curve in `(a, b)` that the others have**: where the sum over the rows beyond the age `p` curves down in a direction, with the offset
held, so does that over all rows. -/
lemma all_curve {on on' : ℝ → Prop} [DecidablePred on] [DecidablePred on'] (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (hp : p < x1) (gone : ¬on (p - x1))
    (same : ∀ row ∈ rows, ∀ t, row.HasAge t → t ≠ p → (on (t - x1) ↔ on' (t - x1))) (hb : 0 < q.2.2) (ah : ∀ k ∈ allParts rows x1 on', k.1.Ahead A q.1) {da db : ℝ}
    (h : partsSecond A (allParts rows x1 on) q (0, da, db) (0, da, db) < 0) : partsSecond A (allParts rows x1 on') q (0, da, db) (0, da, db) < 0 := by
  set f : RowPart × ℝ → ℝ := fun k => k.2 * k.1.second A q (0, da, db) (0, da, db) with hf
  have e : ∀ (on : ℝ → Prop) [DecidablePred on], partsSecond A (allParts rows x1 on) q (0, da, db) (0, da, db) = (rows.map fun row => ((row.parts x1 on).map f).sum).sum :=
    fun on _ => sum_flat f (OffsetRow.parts x1 on) rows
  rw [e] at h ⊢
  have key : ∀ row ∈ rows, ((row.parts x1 on').map f).sum ≤ 0 ∧ (((row.parts x1 on').map f).sum = 0 → ((row.parts x1 on).map f).sum = 0) := fun row hrow => by
    have ah' : ∀ k ∈ row.parts x1 on', k.1.Ahead A q.1 := fun k hk => ah k (List.mem_flatMap.mpr ⟨row, hrow, hk⟩)
    have hn := (H.legal row hrow).1
    have hf1 := H.first row hrow
    have hl := start row hrow
    have hs := same row hrow
    have late : ∀ x : ℝ, (x1 : WithTop ℝ) ≤ x → x ≠ p := fun x h e => by rw [e] at h; exact absurd (WithTop.coe_le_coe.mp h) (not_le.mpr hp)
    obtain ⟨seen, l, r, n⟩ := row
    obtain rfl : l = ⊥ := hl
    have one : ∀ k, (k, n) ∈ OffsetRow.parts x1 on' ⟨seen, ⊥, r, n⟩ → n * k.second A q (0, da, db) (0, da, db) ≤ 0 := fun k hk =>
      mul_nonpos_of_nonneg_of_nonpos (le_of_lt hn) (second_nonpos hb (ah' _ hk) da db)
    cases seen with
    | failedAt x =>
      have := one (.failedAt (x - x1)) (by simp [OffsetRow.parts, OffsetRow.seenPart])
      simp only [OffsetRow.parts, OffsetRow.seenPart, OffsetRow.entryPart, List.append_nil, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, hf]
      exact ⟨this, id⟩
    | failedBy x =>
      have := one (.failedBy (x - x1)) (by simp [OffsetRow.parts, OffsetRow.seenPart])
      simp only [OffsetRow.parts, OffsetRow.seenPart, OffsetRow.entryPart, List.append_nil, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, hf]
      exact ⟨this, id⟩
    | running x =>
      have ho' : on' (x - x1) → n * (RowPart.running (x - x1)).second A q (0, da, db) (0, da, db) ≤ 0 := fun h => one _ (by simp [OffsetRow.parts, OffsetRow.seenPart, h])
      by_cases h1 : on' (x - x1) <;> by_cases h2 : on (x - x1) <;>
        simp only [OffsetRow.parts, OffsetRow.seenPart, OffsetRow.entryPart, h1, h2, ite_true, ite_false, List.append_nil, List.map_cons, List.map_nil, List.sum_cons,
            List.sum_nil, add_zero, hf]
      · exact ⟨ho' h1, id⟩
      · exact ⟨ho' h1, fun _ => trivial⟩
      · exact absurd ((hs x (.inr rfl) fun e => gone (e ▸ h2)).mp h2) h1
      · exact ⟨le_rfl, id⟩
    | failedBetween x y =>
      have ho' : on' (x - x1) → n * (RowPart.failedBetween (x - x1) (y - x1)).second A q (0, da, db) (0, da, db) ≤ 0 := fun h =>
        one _ (by simp [OffsetRow.parts, OffsetRow.seenPart, h])
      have ho : ¬on' (x - x1) → n * (RowPart.failedBy (y - x1)).second A q (0, da, db) (0, da, db) ≤ 0 := fun h => one _ (by simp [OffsetRow.parts, OffsetRow.seenPart, h])
      by_cases h1 : on' (x - x1) <;> by_cases h2 : on (x - x1) <;>
        simp only [OffsetRow.parts, OffsetRow.seenPart, OffsetRow.entryPart, h1, h2, ite_true, ite_false, List.append_nil, List.map_cons, List.map_nil, List.sum_cons,
            List.sum_nil, add_zero, hf]
      · exact ⟨ho' h1, id⟩
      · refine ⟨ho' h1, fun h => ?_⟩
        have hk := ah' (.failedBetween (x - x1) (y - x1), n) (by simp [OffsetRow.parts, OffsetRow.seenPart, h1])
        rw [found_second da db ((between_second hb hk da db).2 ((mul_eq_zero.mp h).resolve_left (ne_of_gt hn))), mul_zero]
      · exact absurd ((hs x (.inr (.inl rfl)) fun e => gone (e ▸ h2)).mp h2) h1
      · exact ⟨ho h1, id⟩
  obtain ⟨k1, k2⟩ := sums_zero key
  exact lt_of_le_of_ne k1 fun e => h.ne (k2 e)

end One

section One

variable {A : ChartAges}

/-- A function that is 0 just after a place, and has a slope there, has the slope 0. -/
lemma slope_zero {g : ℝ → ℝ} {c : ℝ} (d : HasDerivAt g c 0) (z : ∀ᶠ t in 𝓝[>] (0:ℝ), g t = 0) : c = 0 := by
  have g0 : g 0 = 0 := tendsto_nhds_unique ((d.continuousAt.tendsto).mono_left nhdsWithin_le_nhds) (tendsto_const_nhds.congr' (z.mono fun t h => h.symm))
  have k := (hasDerivAt_iff_tendsto_slope.mp d).mono_left (nhdsWithin_mono (0:ℝ) (show Ioi (0:ℝ) ⊆ {0}ᶜ from fun t ht => ne_of_gt ht))
  refine tendsto_nhds_unique k (tendsto_const_nhds.congr' ?_)
  filter_upwards [z] with t ht
  rw [slope_def_field, ht, g0]; simp

/-- **There is one best `(a, b)`**, if the sum over the parts curves down in each direction at one that is the best. -/
lemma best_one {parts : List (RowPart × ℝ)} {F : ℝ → ℝ → ℝ} {s : ℝ} (e : ∀ a b, 0 < b → F a b = partsLogLik A parts (s, a, b)) (ah : ∀ k ∈ parts, k.1.Ahead A s)
    (conc : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => F p.1 p.2) {a b a' b' : ℝ} (hb : 0 < b) (hb' : 0 < b') (h : ∀ a' b', 0 < b' → F a' b' ≤ F a b)
    (h' : ∀ a b, 0 < b → F a b ≤ F a' b') (curve : (a' - a, b' - b) ≠ (0, 0) → partsSecond A parts (s, a, b) (0, a' - a, b' - b) (0, a' - a, b' - b) < 0) : (a', b') = (a, b) :=
        by
  by_contra hne
  set da := a' - a with hda
  set db := b' - b with hdb
  have ne : (da, db) ≠ (0, 0) := fun k => hne (by obtain ⟨k1, k2⟩ := Prod.mk.inj k; exact Prod.ext (sub_eq_zero.mp k1) (sub_eq_zero.mp k2))
  have c := curve ne
  set P : ℝ × ℝ × ℝ := (s, a, b) with hP
  set ξ : ℝ × ℝ × ℝ := (0, da, db) with hξ
  have pt : ∀ τ : ℝ, P + τ • ξ = (s, a + τ * da, b + τ * db) := fun τ => by simp [hP, hξ]
  have near : ∀ᶠ τ : ℝ in 𝓝 0, 0 < b + τ * db := by
    have : Continuous fun τ : ℝ => b + τ * db := by fun_prop
    have t := this.tendsto 0
    simp only [zero_mul, add_zero] at t
    exact t.eventually (lt_mem_nhds hb)
  -- between the two best it is flat
  have flat : ∀ τ ∈ Ioo (0:ℝ) 1, F (a + τ * da) (b + τ * db) = F a b := fun τ hτ => by
    have k := conc.2 (show (a, b) ∈ {p : ℝ × ℝ | 0 < p.2} from hb) (show (a', b') ∈ {p : ℝ × ℝ | 0 < p.2} from hb') (sub_nonneg.mpr hτ.2.le) hτ.1.le (by ring : 1 - τ + τ = 1)
    simp only [smul_eq_mul, Prod.smul_mk, Prod.mk_add_mk] at k
    have e1 : (1 - τ) * a + τ * a' = a + τ * da := by rw [hda]; ring
    have e2 : (1 - τ) * b + τ * b' = b + τ * db := by rw [hdb]; ring
    rw [e1, e2] at k
    have pos : 0 < b + τ * db := by rw [← e2]; have := mul_pos (sub_pos.mpr hτ.2) hb; have := mul_pos hτ.1 hb'; linarith
    have same : F a' b' = F a b := le_antisymm (h a' b' hb') (h' a b hb)
    rw [same] at k
    exact le_antisymm (h _ _ pos) (by linarith)
  have d1 : ∀ᶠ τ : ℝ in 𝓝 0, HasDerivAt (fun τ => F (a + τ * da) (b + τ * db)) (partsFirst A parts (P + τ • ξ) ξ) τ := by
    filter_upwards [near.eventually_nhds] with τ hτ
    have d : HasDerivAt (fun τ : ℝ => partsLogLik A parts (P + τ • ξ)) (partsFirst A parts (P + τ • ξ) ξ) τ :=
      SlopesAt.line (parts_first (by rw [pt]; exact hτ.self_of_nhds) fun k hk => by rw [pt]; exact ah k hk)
    refine d.congr_of_eventuallyEq ?_
    filter_upwards [hτ] with r hr
    rw [pt]; exact e _ _ hr
  have zero : ∀ᶠ τ : ℝ in 𝓝[>] 0, partsFirst A parts (P + τ • ξ) ξ = 0 := by
    filter_upwards [d1.filter_mono nhdsWithin_le_nhds, Ioo_mem_nhdsGT (one_pos : (0:ℝ) < 1)] with τ h1 h2
    have : HasDerivAt (fun τ => F (a + τ * da) (b + τ * db)) 0 τ := (hasDerivAt_const τ (F a b)).congr_of_eventuallyEq (by
      filter_upwards [Ioo_mem_nhds h2.1 h2.2] with r hr using flat r hr)
    exact h1.unique this
  have d2 : HasDerivAt (fun τ : ℝ => partsFirst A parts (P + τ • ξ) ξ) (partsSecond A parts P ξ ξ) 0 := by
    have e0 : P + (0:ℝ) • ξ = P := by simp
    exact SlopesAt.line (by rw [e0]; exact parts_second hb ah ξ)
  exact c.ne (slope_zero d2 zero)

end One

section Inside

variable {K : KinkNumbers} {A : ChartAges} {R : RowPart → PartRange} {rows : List OffsetRow} {x1 : ℝ}

/-- On the cell the sum over the kept ages curves down in every direction of `(a, b)`. -/
lemma Checks.curve_down (c : K.Checks A R rows x1) (ah : ∀ s ∈ Icc K.u K.v, ∀ k ∈ K.parts rows x1, k.1.Ahead A s)
    (hR : ∀ s ∈ Icc K.u K.v, ∀ k ∈ K.parts rows x1, k.1.InRange A s (R k.1)) {s a b da db : ℝ} (hq : (s, a, b) ∈ K.w.region K.u K.v K.r) (ne : (da, db) ≠ (0, 0)) :
    partsSecond A (K.parts rows x1) (s, a, b) (0, da, db) (0, da, db) < 0 := by
  have D := (c.bounds ah hR).apart c.m_pos c.order
  have k4 := (c.bounds ah hR).curve
  obtain ⟨s', hs', x, y, hxy, e⟩ := hq
  set h0 := (K.w.b2 * da - K.w.a2 * db) / (K.w.a1 * K.w.b2 - K.w.a2 * K.w.b1) with hh0
  set h1 := (K.w.a1 * db - K.w.b1 * da) / (K.w.a1 * K.w.b2 - K.w.a2 * K.w.b1) with hh1
  have k4 := k4 s' hs' x y hxy h0 h1
  obtain ⟨e1, e⟩ := Prod.mk.inj e
  obtain ⟨e2, e3⟩ := Prod.mk.inj e
  rw [← e2, ← e3, ← e1] at k4
  have ea : da = K.w.a1 * h0 + K.w.a2 * h1 := by rw [hh0, hh1, mul_div_assoc', mul_div_assoc', ← add_div, eq_div_iff D]; ring
  have eb : db = K.w.b1 * h0 + K.w.b2 * h1 := by rw [hh0, hh1, mul_div_assoc', mul_div_assoc', ← add_div, eq_div_iff D]; ring
  have pos : 0 < h0 ^ 2 + h1 ^ 2 := by
    refine lt_of_le_of_ne (by positivity) fun z => ne ?_
    have z0 : h0 = 0 := by nlinarith [sq_nonneg h0, sq_nonneg h1]
    have z1 : h1 = 0 := by nlinarith [sq_nonneg h0, sq_nonneg h1]
    rw [ea, eb, z0, z1]; simp
  have := mul_pos c.m_pos pos
  rw [parts_second_expand, ea, eb]
  simp only [Frame.curve11, Frame.curve12, Frame.curve22, partsPartials] at k4
  linarith

end Inside

/-! ## The two charts -/

section Defs

variable (K : KinkNumbers) (rows : List OffsetRow) (x1 : ℝ)

/-- The square of the most that the slope across the line of the rows left out is. -/
noncomputable def leftSize (C : PassChart x1) (L : LeftNumbers) : ℝ :=
  (|K.w.a1| * L.al C K.u K.on rows + |K.w.b1| * L.be C K.u K.on rows) ^ 2 + (|K.w.a2| * L.al C K.u K.on rows + |K.w.b2| * L.be C K.u K.on rows) ^ 2

/-- What the rows left out add, in the far chart and in the near one. -/
noncomputable def farLeft : LeftNumbers := Surpyval.farLeft x1 K.N.a1 K.N.b0 K.N.b1 K.u K.v K.N.V0 K.N.Y fun q => K.N.Y1 q / K.bl
noncomputable def nearLeft : LeftNumbers := Surpyval.nearLeft x1 K.N.a1 K.N.b0 K.N.b1 K.u K.N.V0 K.N.Y fun q => K.N.Y1 q / K.bl

/-- **What is checked in the far chart.** The ages other than `p` are ahead of the offset all over the cell, or behind it from its start. -/
structure FarChecked : Prop extends K.Checks farAges (farRange K.u K.v) rows x1, K.N.FarCell x1 K.p K.u K.v where
  kept : ∀ d, K.on d → 0 < 1 + K.v * d
  other : ∀ row ∈ rows, ∀ t, row.HasAge t → t ≠ K.p → K.on (t - x1) ∨ 1 + K.u * (t - x1) ≤ 0
  left : K.leftSize rows x1 (farPass x1) (K.farLeft x1) ≤ K.eps ^ 2

/-- **What is checked in the near chart.** -/
structure NearChecked : Prop extends K.Checks nearAges (nearRange K.u K.v) rows x1, K.N.NearCell x1 K.p K.u K.v where
  u_nonneg : 0 ≤ K.u
  kept : ∀ d, K.on d → 0 < d + exp (-K.v)
  other : ∀ row ∈ rows, ∀ t, row.HasAge t → t ≠ K.p → K.on (t - x1) ∨ t - x1 + exp (-K.u) ≤ 0
  left : K.leftSize rows x1 (nearPass x1) (K.nearLeft x1) ≤ K.eps ^ 2

end Defs

variable {K : KinkNumbers} {rows : List OffsetRow} {x1 : ℝ}

lemma pair_age (start : ∀ row ∈ rows, row.l = ⊥) {row : OffsetRow} (hrow : row ∈ rows) {p q : ℝ} (h : row.Pair p q) : row.seen = .failedBetween p q ∧ row.HasAge p := by
  rcases h with h | ⟨-, h⟩
  · refine ⟨h, .inr ?_⟩; rw [h]; exact .inl rfl
  · rw [start row hrow] at h; exact absurd h.symm (WithBot.coe_ne_bot)

lemma age_of {row : OffsetRow} {t : ℝ} (h : row.seen = .running t ∨ ∃ q, row.seen = .failedBetween t q) : row.HasAge t := by
  rcases h with h | ⟨q, h⟩
  · refine .inr ?_; rw [h]
  · refine .inr ?_; rw [h]; exact .inl rfl

/-- The most that the hazard up to the age is, with the time to the age as it is at the start, is no more than with `W`. -/
lemma top_le {A k k0 w W : ℝ} (hw : 0 < w) (hW : w ≤ W) (h1 : W ≤ 1) (hk : 0 ≤ k) (h : k0 ≤ k) : passTop A k w ≤ passTop A k0 W := by
  unfold passTop
  refine exp_le_exp.mpr ?_
  have e1 := mul_le_mul_of_nonneg_left (log_le_log hw hW) hk
  have e2 := mul_le_mul_of_nonpos_right h (log_nonpos (hw.le.trans hW) h1)
  linarith

namespace FarChecked

variable (c : K.FarChecked rows x1)
include c

lemma dom : Icc K.u K.v ⊆ (farPass x1).dom := fun _ hs => c.s0_pos.trans_le hs.1

lemma before {s d : ℝ} (hs : s ∈ Icc K.u K.v) (hd : K.on d) : 0 < 1 + s * d := by
  rcases le_or_gt 0 d with q | q
  · have := mul_nonneg (c.s0_pos.le.trans hs.1) q; linarith
  · have := mul_le_mul_of_nonpos_right hs.2 q.le; linarith [c.kept d hd]

/-- No other such age is passed on the cell. -/
lemma alone : (farPass x1).Alone rows K.p K.u K.v := fun row hrow t ne h =>
  (c.other row hrow t (age_of h) ne).imp (fun h => c.kept _ h) id

variable (H : OffsetData rows x1)
include H

lemma parts_ahead : ∀ s ∈ Icc K.u K.v, ∀ k ∈ K.parts rows x1, k.1.Ahead farAges s := fun s hs => by
  classical
  have h0 := c.s0_pos.le.trans hs.1
  exact allParts_ahead H (fun d hd => ⟨h0, by have := mul_nonneg h0 hd; linarith⟩) fun d hd => ⟨h0, c.before hs hd⟩

lemma ranges : ∀ s ∈ Icc K.u K.v, ∀ k ∈ K.parts rows x1, k.1.InRange farAges s (farRange K.u K.v k.1) := fun _ hs k hk =>
  far_in_range (c.parts_ahead H _ ⟨le_rfl, c.order⟩ k hk) (c.parts_ahead H _ ⟨c.order, le_rfl⟩ k hk) hs

variable (start : ∀ row ∈ rows, row.l = ⊥)
include start

lemma none : ∀ r ∈ rowsBeyond K.p rows, ∀ t, r.HasAge t → 0 < 1 + K.u * (t - x1) → K.on (t - x1) := fun r hr t ht h => by
  obtain ⟨ne, row, hrow, h'⟩ := beyond_has H start c.age hr ht
  exact (c.other row hrow t h' ne).resolve_right (not_le.mpr h)

/-- The likelihood of the rows beyond the age is the sum over the parts that are kept. -/
lemma whole : ∀ s ∈ Icc K.u K.v, ∀ a b, 0 < b → farLogLik (rowsBeyond K.p rows) x1 s a b = partsLogLik farAges (K.parts rows x1) (s, a, b) := by
  classical
  have := far_on_cell (on := K.on) (beyond_data (p := K.p) H) c.s0_pos.le c.kept (c.none H start)
  rw [allParts_beyond start c.passed] at this
  exact this

/-- Near the line the numbers for the units at the age are right. -/
lemma right {s a b : ℝ} (hq : (s, a, b) ∈ K.w.region K.u K.v K.r) : K.N.At (farPass x1) K.p rows s a b :=
  c.at_ (C := farPass x1) ⟨fun _ _ => rfl, fun _ hs _ h => ⟨le_of_lt hs, h⟩⟩ H start c.dom (c.inside (c.parts_ahead H) (c.ranges H)) hq

/-- The passed units add little to the slopes across the line. -/
lemma small (gap : ∀ row ∈ rows, ∀ q, row.seen = .failedBetween K.p q → K.N.u < K.N.V0 q) :
    open Classical in SmallAcross K.w (fun s a b => (rows.map (OffsetRow.leftOut (farCum x1 s a b) x1 K.on)).sum) K.u K.v K.r K.eps := by
  classical
  have mid := c.right H start (s := K.w.s0) (a := K.w.A K.w.s0 0 0) (b := K.w.B K.w.s0 0 0) ⟨_, c.middle, 0, 0, by simp [sq_nonneg], rfl⟩
  refine (far_left_changes H c.s0_pos c.order c.later_on c.b0_pos (mid.b_low.trans mid.b_high) (fun s a b hq => ?_) (fun row hrow p q hpq off h0 => ?_) c.eps_nonneg c.left).1
  · have := c.right H start hq; exact ⟨this.a_high, this.b_low, this.b_high⟩
  · obtain ⟨e, hage⟩ := pair_age start hrow hpq
    obtain rfl : p = K.p := by
      by_contra ne
      rcases c.other row hrow p hage ne with h | h
      · exact off h
      · linarith
    have v0 := c.s0_pos.trans_le c.order
    refine ⟨lt_of_le_of_lt (top_le c.ahead c.W_high (by linarith [c.W_small]) (mul_nonneg c.b0_pos.le (one_div_pos.mpr v0).le) (mul_le_mul_of_nonneg_left c.c_low c.b0_pos.le))
        (gap row hrow q e),
      fun s a b hq => ?_⟩
    have k := (c.right H start hq).later row hrow q e
    have hb := (c.inside (c.parts_ahead H) (c.ranges H) _ hq).1
    refine ⟨k.1, k.2.2.1, ?_⟩
    rw [le_div_iff₀ c.worked.up, mul_comm]
    exact (mul_le_mul_of_nonneg_right hb.1 (abs_nonneg _)).trans k.2.2.2.1

/-- At each offset of the cell the best `(a, b)` is near the line. -/
lemma best (gap : ∀ row ∈ rows, ∀ q, row.seen = .failedBetween K.p q → K.N.u < K.N.V0 q) :
    ∀ s ∈ Icc K.u K.v, ∃ a b, (s, a, b) ∈ K.w.region K.u K.v K.r ∧ 0 < b ∧ ∀ a' b', 0 < b' → farLogLik rows x1 s a' b' ≤ farLogLik rows x1 s a b := by
  classical
  exact far_best_on_cell H start c.s0_pos.le c.kept (c.checked (c.parts_ahead H) (c.ranges H) (.inl rfl)) (c.derivs (c.parts_ahead H) (c.ranges H)) (c.small H start gap)

lemma falls_beyond : StrictAntiOn (offsetProfile (rowsBeyond K.p rows) x1) (Icc K.u K.v) :=
  c.falls0 (c.parts_ahead H) (c.ranges H) (c.whole H start) fun _ hs => far_one_top (beyond_data H) (beyond_start start) (c.s0_pos.le.trans hs.1)

/-- The best `(a, b)` at an offset of the cell is near the line, and there is no other. -/
lemma unique (gap : ∀ row ∈ rows, ∀ q, row.seen = .failedBetween K.p q → K.N.u < K.N.V0 q) {s a b : ℝ} (hs : s ∈ Icc K.u K.v) (hb : 0 < b)
    (h : ∀ a' b', 0 < b' → farLogLik rows x1 s a' b' ≤ farLogLik rows x1 s a b) : (s, a, b) ∈ K.w.region K.u K.v K.r := by
  classical
  obtain ⟨a', b', hq, hb', h'⟩ := c.best H start gap s hs
  have h0 := c.s0_pos.le.trans hs.1
  have ah : ∀ k ∈ allParts rows x1 (fun d => 0 < 1 + s * d), k.1.Ahead farAges s :=
    allParts_ahead H (fun d hd => ⟨h0, by have := mul_nonneg h0 hd; linarith⟩) fun d hd => ⟨h0, hd⟩
  have k := best_one (F := farLogLik rows x1 s) (fun a b hb => far_is_parts H h0 hb fun _ _ _ _ => Iff.rfl) ah (far_concave H start h0) hb' hb h' h fun ne =>
    all_curve (q := (s, a', b')) H start c.age c.passed (fun row hrow t ht ne => ⟨fun h => c.before hs h, fun h => (c.other row hrow t ht ne).resolve_right fun k => ?_⟩) hb' ah
      (c.curve_down (c.parts_ahead H) (c.ranges H) hq ne)
  · rw [← (Prod.mk.inj k).1, ← (Prod.mk.inj k).2] at hq; exact hq
  · rcases le_or_gt x1 t with q | q
    · have := mul_nonneg c.s0_pos.le (sub_nonneg.mpr q); linarith
    · have := mul_le_mul_of_nonpos_right hs.1 (sub_neg.mpr q).le; linarith

end FarChecked

namespace NearChecked

variable (c : K.NearChecked rows x1)
include c

omit c in
lemma earlier {s t : ℝ} (h : s ≤ t) : exp (-t) ≤ exp (-s) := exp_le_exp.mpr (neg_le_neg h)

lemma before {s d : ℝ} (hs : s ∈ Icc K.u K.v) (hd : K.on d) : 0 < d + exp (-s) := by linarith [c.kept d hd, earlier hs.2]

/-- No other such age is passed on the cell. -/
lemma alone : (nearPass x1).Alone rows K.p K.u K.v := fun row hrow t ne h =>
  (c.other row hrow t (age_of h) ne).imp (fun h => c.kept _ h) id

variable (H : OffsetData rows x1)
include H

lemma parts_ahead : ∀ s ∈ Icc K.u K.v, ∀ k ∈ K.parts rows x1, k.1.Ahead nearAges s := fun s hs => by
  classical
  exact allParts_ahead H (fun d hd => add_pos_of_nonneg_of_pos hd (exp_pos _)) fun d hd => c.before hs hd

lemma ranges : ∀ s ∈ Icc K.u K.v, ∀ k ∈ K.parts rows x1, k.1.InRange nearAges s (nearRange K.u K.v k.1) := fun _ hs k hk =>
  near_in_range (c.parts_ahead H _ ⟨le_rfl, c.order⟩ k hk) (c.parts_ahead H _ ⟨c.order, le_rfl⟩ k hk) hs

variable (start : ∀ row ∈ rows, row.l = ⊥)
include start

lemma none : ∀ r ∈ rowsBeyond K.p rows, ∀ t, r.HasAge t → 0 < t - x1 + exp (-K.u) → K.on (t - x1) := fun r hr t ht h => by
  obtain ⟨ne, row, hrow, h'⟩ := beyond_has H start c.age hr ht
  exact (c.other row hrow t h' ne).resolve_right (not_le.mpr h)

/-- The likelihood of the rows beyond the age is the sum over the parts that are kept. -/
lemma whole : ∀ s ∈ Icc K.u K.v, ∀ a b, 0 < b → nearLogLik (rowsBeyond K.p rows) x1 s a b = partsLogLik nearAges (K.parts rows x1) (s, a, b) := by
  classical
  have := near_on_cell (on := K.on) (beyond_data (p := K.p) H) c.kept (c.none H start)
  rw [allParts_beyond start c.passed] at this
  exact this

/-- Near the line the numbers for the units at the age are right. -/
lemma right {s a b : ℝ} (hq : (s, a, b) ∈ K.w.region K.u K.v K.r) : K.N.At (nearPass x1) K.p rows s a b :=
  c.at_ (C := nearPass x1) ⟨fun _ _ => rfl, fun _ _ _ h => h⟩ H start (fun s _ => mem_univ s) (c.inside (c.parts_ahead H) (c.ranges H)) hq

/-- The passed units add little to the slopes across the line. -/
lemma small (gap : ∀ row ∈ rows, ∀ q, row.seen = .failedBetween K.p q → K.N.u < K.N.V0 q) :
    open Classical in SmallAcross K.w (fun s a b => (rows.map (OffsetRow.leftOut (nearCum x1 s a b) x1 K.on)).sum) K.u K.v K.r K.eps := by
  classical
  have mid := c.right H start (s := K.w.s0) (a := K.w.A K.w.s0 0 0) (b := K.w.B K.w.s0 0 0) ⟨_, c.middle, 0, 0, by simp [sq_nonneg], rfl⟩
  refine (near_left_changes H c.u_nonneg c.later_on c.b0_pos (mid.b_low.trans mid.b_high) (fun s a b hq => ?_) (fun row hrow p q hpq off h0 => ?_) c.eps_nonneg c.left).1
  · have := c.right H start hq; exact ⟨this.a_high, this.b_low, this.b_high⟩
  · obtain ⟨e, hage⟩ := pair_age start hrow hpq
    obtain rfl : p = K.p := by
      by_contra ne
      rcases c.other row hrow p hage ne with h | h
      · exact off h
      · linarith
    refine ⟨lt_of_le_of_lt (top_le c.ahead c.W_high c.W_small.le (mul_nonneg c.b0_pos.le zero_le_one) (mul_le_mul_of_nonneg_left c.c0_one.le c.b0_pos.le)) (gap row hrow q e),
      fun s a b hq => ?_⟩
    have k := (c.right H start hq).later row hrow q e
    have hb := (c.inside (c.parts_ahead H) (c.ranges H) _ hq).1
    refine ⟨k.1, k.2.2.1, ?_⟩
    rw [le_div_iff₀ c.worked.up, mul_comm]
    exact (mul_le_mul_of_nonneg_right hb.1 (abs_nonneg _)).trans k.2.2.2.1

/-- At each offset of the cell the best `(a, b)` is near the line. -/
lemma best (gap : ∀ row ∈ rows, ∀ q, row.seen = .failedBetween K.p q → K.N.u < K.N.V0 q) :
    ∀ s ∈ Icc K.u K.v, ∃ a b, (s, a, b) ∈ K.w.region K.u K.v K.r ∧ 0 < b ∧ ∀ a' b', 0 < b' → nearLogLik rows x1 s a' b' ≤ nearLogLik rows x1 s a b := by
  classical
  exact near_best_on_cell H start c.kept (c.checked (c.parts_ahead H) (c.ranges H) (.inl rfl)) (c.derivs (c.parts_ahead H) (c.ranges H)) (c.small H start gap)

lemma falls_beyond : StrictAntiOn (fun q => offsetProfile (rowsBeyond K.p rows) x1 (exp q)) (Icc K.u K.v) :=
  c.falls0 (c.parts_ahead H) (c.ranges H) (c.whole H start) fun s _ => near_one_top (beyond_data H) (beyond_start start) s

/-- The best `(a, b)` at an offset of the cell is near the line, and there is no other. -/
lemma unique (gap : ∀ row ∈ rows, ∀ q, row.seen = .failedBetween K.p q → K.N.u < K.N.V0 q) {s a b : ℝ} (hs : s ∈ Icc K.u K.v) (hb : 0 < b)
    (h : ∀ a' b', 0 < b' → nearLogLik rows x1 s a' b' ≤ nearLogLik rows x1 s a b) : (s, a, b) ∈ K.w.region K.u K.v K.r := by
  classical
  obtain ⟨a', b', hq, hb', h'⟩ := c.best H start gap s hs
  have ah : ∀ k ∈ allParts rows x1 (fun d => 0 < d + exp (-s)), k.1.Ahead nearAges s :=
    allParts_ahead H (fun d hd => add_pos_of_nonneg_of_pos hd (exp_pos _)) fun d hd => hd
  have k := best_one (F := nearLogLik rows x1 s) (fun a b hb => near_is_parts H hb fun _ _ _ _ => Iff.rfl) ah (near_concave H start s) hb' hb h' h fun ne =>
    all_curve (q := (s, a', b')) H start c.age c.passed (fun row hrow t ht ne => ⟨fun h => c.before hs h, fun h => (c.other row hrow t ht ne).resolve_right fun k => by
      linarith [earlier hs.1]⟩) hb' ah (c.curve_down (c.parts_ahead H) (c.ranges H) hq ne)
  rw [← (Prod.mk.inj k).1, ← (Prod.mk.inj k).2] at hq; exact hq

end NearChecked

/-! ## The two kinds of cell -/

section Defs

variable (K : KinkNumbers) (A : ChartAges) (R : RowPart → PartRange) (rows : List OffsetRow) (x1 : ℝ)

/-- **For shapes below 1**: the shape is below 1; each unit at the age curves up; and together they do so by more than the rest can curve down. -/
structure AtAge : Prop where
  below : K.N.high < 1
  rises : K.N.Rises rows K.p
  held_low : ∀ V O b, InBoxes (K.parts rows x1) (fun k => R k.1) K.J K.bl K.bh V O b → K.level ≤ secondOf (K.parts rows x1) V O b (1, 0, 0) (1, 0, 0)
  total : 0 < K.N.main * K.N.up rows K.p + K.level

/-- The numbers of `Errors`, from those of the cell. -/
def errors : Errors := ⟨K.w.a1, K.w.a2, K.w.b1, K.w.b2, K.level, K.held, K.m⟩

/-- **For shapes above 1, up to 2**: each unit at the age curves down; and together they do so by more than the rest can curve up, with what `(a, b)` can win by moving. -/
structure BeforeAge : Prop where
  above : 1 < K.N.low
  two : K.N.high ≤ 2
  downs : K.N.Falls rows K.p
  held_high : ∀ V O b, InBoxes (K.parts rows x1) (fun k => R k.1) K.J K.bl K.bh V O b → secondOf (K.parts rows x1) V O b (1, 0, 0) (1, 0, 0) ≤ K.level
  held_nonneg : 0 ≤ K.held
  mixed : ∃ c1 c2 : ℝ, (∀ V O b, InBoxes (K.parts rows x1) (fun k => R k.1) K.J K.bl K.bh V O b →
    |secondOf (K.parts rows x1) V O b K.w.out1 (1, 0, 0)| ≤ c1 ∧ |secondOf (K.parts rows x1) V O b K.w.out2 (1, 0, 0)| ≤ c2) ∧ c1 ^ 2 + c2 ^ 2 ≤ K.held ^ 2
  left_over : 0 < K.m - K.N.lost K.errors rows K.p
  total : K.level + (K.held + √(K.N.cross0 K.errors rows K.p ^ 2 + K.N.cross1 K.errors rows K.p ^ 2)) ^ 2 / (K.m - K.N.lost K.errors rows K.p) - K.N.main * K.N.down rows K.p < 0

/-- **All that is asked of a cell**, for each chart and kind. -/
structure FarAtAge : Prop extends K.FarChecked rows x1, K.AtAge (farRange K.u K.v) rows x1
structure FarBeforeAge : Prop extends K.FarChecked rows x1, K.BeforeAge (farRange K.u K.v) rows x1
structure NearAtAge : Prop extends K.NearChecked rows x1, K.AtAge (nearRange K.u K.v) rows x1
structure NearBeforeAge : Prop extends K.NearChecked rows x1, K.BeforeAge (nearRange K.u K.v) rows x1

end Defs

variable {K : KinkNumbers} {rows : List OffsetRow} {x1 : ℝ}

/-! ## What the profile does on such a cell -/

/-- **A peak at an age that the offset passes, from the numbers of the cell**, in the far chart (Theorem 9b (a)). The passing, at `1 / (x1 - p)`, is inside the cell. Before it
the profile rises, or falls and then rises; beyond it it falls. So the one peak inside the cell is at the age itself. Which of the two runs it is before the age is told by the
slope at the start of the cell. And the peak has the height of the profile of the rows beyond the age. -/
theorem far_kink_at_age (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (t : K.FarAtAge rows x1) :
    1 / (x1 - K.p) ∈ Ioo K.u K.v ∧
      (Run.rises.Holds (offsetProfile rows x1) K.u (1 / (x1 - K.p)) ∨ Run.valley.Holds (offsetProfile rows x1) K.u (1 / (x1 - K.p))) ∧
      Run.falls.Holds (offsetProfile rows x1) (1 / (x1 - K.p)) K.v ∧
      (∀ s ∈ Ioo K.u K.v, IsLocalMax (offsetProfile rows x1) s ↔ s = 1 / (x1 - K.p)) ∧
      (∀ g, HasDerivWithinAt (offsetProfile rows x1) g (Ici K.u) K.u →
        (g < 0 → Run.valley.Holds (offsetProfile rows x1) K.u (1 / (x1 - K.p))) ∧ (0 ≤ g → Run.rises.Holds (offsetProfile rows x1) K.u (1 / (x1 - K.p)))) ∧
      offsetProfile rows x1 (1 / (x1 - K.p)) = offsetProfile (rowsBeyond K.p rows) x1 (1 / (x1 - K.p)) := by
  have c := t.toFarChecked
  have gap := fun row hrow q e => (t.rises.interval row hrow q e).1
  obtain ⟨o1, o2⟩ := c.toFarCell.order
  have sub : ∀ {s}, s ∈ Icc K.u (1 / (x1 - K.p)) → s ∈ Icc K.u K.v := fun hs => ⟨hs.1, hs.2.trans o2.le⟩
  obtain ⟨k1, k2, k3, k4⟩ := PassNumbers.far_peak_at_age H start c.toFarCell c.alone c.some
    (fun s hs => by obtain ⟨a, b, hq, -, h⟩ := c.best H start gap s (sub hs); exact ⟨a, b, c.right H start hq, h⟩) t.below t.rises
    (fun s hs a b B h => c.held0 (c.parts_ahead H) (c.ranges H) (c.whole H start) (S := Ici K.level) t.held_low ⟨hs.1, hs.2.trans o2⟩
      (c.unique H start gap (sub ⟨hs.1.le, hs.2.le⟩) (c.b0_pos.trans_le B.b_low) h)) t.total ((c.falls_beyond H start).mono (Icc_subset_Icc o1.le le_rfl))
  exact ⟨⟨o1, o2⟩, k1, k2, k3, k4, (PassNumbers.far_height_at_age H start c.toFarCell).1⟩

/-- A function that falls just after a place has no slope above 0 there. -/
lemma falls_slope {P : ℝ → ℝ} {s v g : ℝ} (hs : s < v) (fall : StrictAntiOn P (Icc s v)) (d : HasDerivWithinAt P g (Ici s) s) : g ≤ 0 := by
  have t := (hasDerivWithinAt_iff_tendsto_slope' self_notMem_Ioi).mp (d.mono Ioi_subset_Ici_self)
  refine le_of_tendsto t ?_
  filter_upwards [Ioo_mem_nhdsGT hs] with r hr
  rw [slope_def_field]
  exact div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (fall ⟨le_rfl, hs.le⟩ ⟨hr.1.le, hr.2.le⟩ hr.1).le) (sub_nonneg.mpr hr.1.le)

/-- **At most one peak on the whole cell, from its numbers**, in the far chart (Theorem 9b (b)). The profile falls, or rises and then falls, and falls beyond the passing; the
slope at the start of the cell tells which. From a place `s'` before the passing `m` with the slope `g`, not below 0, nothing on the cell is higher than the profile at `s'` and
`g (m - s')`. And with numbers that need not be exact: where the slope is above 0 at a place `s'` of the cell, `G` at most, and the profile at most `y` there, nothing on the cell
is higher than `y + G (z - s')`, `z` any place from the passing on. -/
theorem far_kink_before_age (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (t : K.FarBeforeAge rows x1) :
    1 / (x1 - K.p) ∈ Ioo K.u K.v ∧
      (Run.falls.Holds (offsetProfile rows x1) K.u K.v ∨ Run.hill.Holds (offsetProfile rows x1) K.u K.v) ∧
      Run.falls.Holds (offsetProfile rows x1) (1 / (x1 - K.p)) K.v ∧
      (∀ g, HasDerivWithinAt (offsetProfile rows x1) g (Ici K.u) K.u →
        (0 < g → Run.hill.Holds (offsetProfile rows x1) K.u K.v) ∧ (g ≤ 0 → Run.falls.Holds (offsetProfile rows x1) K.u K.v)) ∧
      (∀ s' ∈ Ico K.u (1 / (x1 - K.p)), ∀ g, 0 ≤ g → HasDerivWithinAt (offsetProfile rows x1) g (Ici s') s' →
        ∀ s ∈ Icc K.u K.v, offsetProfile rows x1 s ≤ offsetProfile rows x1 s' + g * (1 / (x1 - K.p) - s')) ∧
      ∀ s' ∈ Ico K.u K.v, ∀ g G y z, HasDerivWithinAt (offsetProfile rows x1) g (Ici s') s' → 0 < g → g ≤ G → offsetProfile rows x1 s' ≤ y → 1 / (x1 - K.p) ≤ z →
        ∀ s ∈ Icc K.u K.v, offsetProfile rows x1 s ≤ y + G * (z - s') := by
  have c := t.toFarChecked
  have gap := fun row hrow q e => (t.downs.interval row hrow q e).1
  obtain ⟨o1, o2⟩ := c.toFarCell.order
  have sub : ∀ {s}, s ∈ Icc K.u (1 / (x1 - K.p)) → s ∈ Icc K.u K.v := fun hs => ⟨hs.1, hs.2.trans o2.le⟩
  obtain ⟨c1, c2, mix, hc⟩ := t.mixed
  have fall := (c.falls_beyond H start).mono (Icc_subset_Icc o1.le le_rfl)
  obtain ⟨k1, k2, -, k4⟩ := PassNumbers.far_peak_before_age H start c.toFarCell c.alone (E := K.errors) (K.w.region_convex K.u K.v K.r) (fun s hs a b hq => c.right H start hq)
    (fun s hs => by obtain ⟨a, b, hq, -, h⟩ := c.best H start gap s (sub hs); exact ⟨a, b, hq, h⟩) t.above t.two t.downs
    ⟨(c.bounds (c.parts_ahead H) (c.ranges H)).apart c.m_pos c.order, t.left_over, t.total⟩
    (fun s hs a b hq δ h0 h1 => c.curve0 (c.parts_ahead H) (c.ranges H) (c.whole H start) t.held_nonneg t.held_high mix hc ⟨hs.1, hs.2.trans o2⟩ hq δ h0 h1) fall
  have k3 : StrictAntiOn (offsetProfile rows x1) (Icc (1 / (x1 - K.p)) K.v) := by
    refine StrictAntiOn.congr fall fun s hs => ?_
    have h0 := c.s0_pos.trans_le (o1.le.trans hs.1)
    have past : (farPass x1).w s K.p ≤ 0 := by
      rw [← c.toFarCell.fits.passed]
      exact ((farPass x1).anti K.p c.age).antitoneOn (c.s0_pos.trans o1) h0 hs.1
    rw [profile_is_far H h0.le, profile_is_far (beyond_data H) h0.le]
    exact ((farPass x1).profile_beyond start past).symm
  refine ⟨⟨o1, o2⟩, k1, k3, k2, k4, fun s' hs' g G y z d g0 gG hy hz s hs => ?_⟩
  have before : s' < 1 / (x1 - K.p) := by
    by_contra no
    exact absurd (falls_slope hs'.2 (k3.mono (Icc_subset_Icc (not_lt.mp no) le_rfl)) d) (not_le.mpr g0)
  have e1 := k4 s' ⟨hs'.1, before⟩ g g0.le d s hs
  have e2 : g * (1 / (x1 - K.p) - s') ≤ G * (z - s') := mul_le_mul gG (by linarith) (sub_pos.mpr before).le (g0.le.trans gG)
  linarith

/-- **The height of a peak at the age**, in the far chart, from the numbers of a second cell, from `l` to `r'`, that has the passing in it, for the rows beyond the age. -/
theorem far_kink_height (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (c : K.FarChecked rows x1) {w : Frame} {d : Partials} {l r' h r m k B1 B2 f G : ℝ} (hl : 0 ≤ l)
    (on : 1 / (x1 - K.p) ∈ Icc l r') (c' : Checked w d l r' h r m k B1 B2 f 0) (hd : d.Of (farLogLik (rowsBeyond K.p rows) x1) (w.region l r' r))
    (hG : |w.along d w.s0 w.a0 w.b0| + (k * f / m + h * max |B1| |B2 + k ^ 2 / m|) ≤ G) :
    offsetProfile rows x1 (1 / (x1 - K.p)) ≤ farLogLik (rowsBeyond K.p rows) x1 w.s0 w.a0 w.b0 + G * (r' - l) + f ^ 2 / (2 * m) := by
  rw [(PassNumbers.far_height_at_age H start c.toFarCell).1]
  exact cell_height c' hd (fun s hs => far_one_top (beyond_data H) (beyond_start start) (hl.trans hs.1)) hG _ on

/-- **A peak at an age that the offset passes, from the numbers of the cell**, in the near chart: as `far_kink_at_age`, on the cell from `e^u` to `e^v` in the coordinate of the
profile. The slope at the start is that in the near chart's own coordinate. -/
theorem near_kink_at_age (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (t : K.NearAtAge rows x1) :
    1 / (x1 - K.p) ∈ Ioo (exp K.u) (exp K.v) ∧
      (Run.rises.Holds (offsetProfile rows x1) (exp K.u) (1 / (x1 - K.p)) ∨ Run.valley.Holds (offsetProfile rows x1) (exp K.u) (1 / (x1 - K.p))) ∧
      Run.falls.Holds (offsetProfile rows x1) (1 / (x1 - K.p)) (exp K.v) ∧
      (∀ s ∈ Ioo (exp K.u) (exp K.v), IsLocalMax (offsetProfile rows x1) s ↔ s = 1 / (x1 - K.p)) ∧
      (∀ g, HasDerivWithinAt (fun q => offsetProfile rows x1 (exp q)) g (Ici K.u) K.u →
        (g < 0 → Run.valley.Holds (offsetProfile rows x1) (exp K.u) (1 / (x1 - K.p))) ∧ (0 ≤ g → Run.rises.Holds (offsetProfile rows x1) (exp K.u) (1 / (x1 - K.p)))) ∧
      offsetProfile rows x1 (1 / (x1 - K.p)) = offsetProfile (rowsBeyond K.p rows) x1 (1 / (x1 - K.p)) := by
  have c := t.toNearChecked
  have gap := fun row hrow q e => (t.rises.interval row hrow q e).1
  obtain ⟨o1, o2⟩ := c.toNearCell.order
  have at_ := PassNumbers.near_passing_at c.toNearCell
  have sub : ∀ {s}, s ∈ Icc K.u (-log (x1 - K.p)) → s ∈ Icc K.u K.v := fun hs => ⟨hs.1, hs.2.trans o2.le⟩
  obtain ⟨k1, k2, k3, k4⟩ := PassNumbers.near_peak_at_age H start c.toNearCell c.alone c.some
    (fun s hs => by obtain ⟨a, b, hq, -, h⟩ := c.best H start gap s (sub hs); exact ⟨a, b, c.right H start hq, h⟩) t.below t.rises
    (fun s hs a b B h => c.held0 (c.parts_ahead H) (c.ranges H) (c.whole H start) (S := Ici K.level) t.held_low ⟨hs.1, hs.2.trans o2⟩
      (c.unique H start gap (sub ⟨hs.1.le, hs.2.le⟩) (c.b0_pos.trans_le B.b_low) h)) t.total ((c.falls_beyond H start).mono (Icc_subset_Icc o1.le le_rfl))
  exact ⟨by rw [← at_]; exact ⟨exp_lt_exp.mpr o1, exp_lt_exp.mpr o2⟩, k1, k2, k3, k4, (PassNumbers.near_height_at_age H start c.toNearCell).1⟩

/-- **At most one peak on the whole cell, from its numbers**, in the near chart: as `far_kink_before_age`; `s'`, `z` and the slopes are in the near chart's own coordinate. -/
theorem near_kink_before_age (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (t : K.NearBeforeAge rows x1) :
    1 / (x1 - K.p) ∈ Ioo (exp K.u) (exp K.v) ∧
      (Run.falls.Holds (offsetProfile rows x1) (exp K.u) (exp K.v) ∨ Run.hill.Holds (offsetProfile rows x1) (exp K.u) (exp K.v)) ∧
      Run.falls.Holds (offsetProfile rows x1) (1 / (x1 - K.p)) (exp K.v) ∧
      (∀ g, HasDerivWithinAt (fun q => offsetProfile rows x1 (exp q)) g (Ici K.u) K.u →
        (0 < g → Run.hill.Holds (offsetProfile rows x1) (exp K.u) (exp K.v)) ∧ (g ≤ 0 → Run.falls.Holds (offsetProfile rows x1) (exp K.u) (exp K.v))) ∧
      (∀ s' ∈ Ico K.u (-log (x1 - K.p)), ∀ g, 0 ≤ g → HasDerivWithinAt (fun q => offsetProfile rows x1 (exp q)) g (Ici s') s' →
        ∀ s ∈ Icc K.u K.v, offsetProfile rows x1 (exp s) ≤ offsetProfile rows x1 (exp s') + g * (-log (x1 - K.p) - s')) ∧
      ∀ s' ∈ Ico K.u K.v, ∀ g G y z, HasDerivWithinAt (fun q => offsetProfile rows x1 (exp q)) g (Ici s') s' → 0 < g → g ≤ G → offsetProfile rows x1 (exp s') ≤ y →
        -log (x1 - K.p) ≤ z → ∀ s ∈ Icc (exp K.u) (exp K.v), offsetProfile rows x1 s ≤ y + G * (z - s') := by
  have c := t.toNearChecked
  have gap := fun row hrow q e => (t.downs.interval row hrow q e).1
  obtain ⟨o1, o2⟩ := c.toNearCell.order
  have at_ := PassNumbers.near_passing_at c.toNearCell
  have sub : ∀ {s}, s ∈ Icc K.u (-log (x1 - K.p)) → s ∈ Icc K.u K.v := fun hs => ⟨hs.1, hs.2.trans o2.le⟩
  obtain ⟨c1, c2, mix, hc⟩ := t.mixed
  have fall := (c.falls_beyond H start).mono (Icc_subset_Icc o1.le le_rfl)
  obtain ⟨k1, k2, -, k4⟩ := PassNumbers.near_peak_before_age H start c.toNearCell c.alone (E := K.errors) (K.w.region_convex K.u K.v K.r) (fun s hs a b hq => c.right H start hq)
    (fun s hs => by obtain ⟨a, b, hq, -, h⟩ := c.best H start gap s (sub hs); exact ⟨a, b, hq, h⟩) t.above t.two t.downs
    ⟨(c.bounds (c.parts_ahead H) (c.ranges H)).apart c.m_pos c.order, t.left_over, t.total⟩
    (fun s hs a b hq δ h0 h1 => c.curve0 (c.parts_ahead H) (c.ranges H) (c.whole H start) t.held_nonneg t.held_high mix hc ⟨hs.1, hs.2.trans o2⟩ hq δ h0 h1) fall
  have k3 : StrictAntiOn (fun q => offsetProfile rows x1 (exp q)) (Icc (-log (x1 - K.p)) K.v) := by
    refine StrictAntiOn.congr fall fun s hs => ?_
    have past : (nearPass x1).w s K.p ≤ 0 := by
      rw [← c.toNearCell.fits.passed]
      exact ((nearPass x1).anti K.p c.age).antitoneOn (mem_univ _) (mem_univ _) hs.1
    show offsetProfile (rowsBeyond K.p rows) x1 (exp s) = offsetProfile rows x1 (exp s)
    rw [profile_is_near H, profile_is_near (beyond_data H)]
    exact ((nearPass x1).profile_beyond start past).symm
  refine ⟨by rw [← at_]; exact ⟨exp_lt_exp.mpr o1, exp_lt_exp.mpr o2⟩, k1, by rw [← at_]; exact Run.of_exp (k := .falls) k3, k2, k4, fun s' hs' g G y z d g0 gG hy hz s hs => ?_⟩
  have before : s' < -log (x1 - K.p) := by
    by_contra no
    exact absurd (falls_slope hs'.2 (k3.mono (Icc_subset_Icc (not_lt.mp no) le_rfl)) d) (not_le.mpr g0)
  have s0 := (exp_pos _).trans_le hs.1
  have e1 := k4 s' ⟨hs'.1, before⟩ g g0.le d (log s) ⟨(le_log_iff_exp_le s0).mpr hs.1, (log_le_iff_le_exp s0).mpr hs.2⟩
  rw [exp_log s0] at e1
  have e2 : g * (-log (x1 - K.p) - s') ≤ G * (z - s') := mul_le_mul gG (by linarith) (sub_pos.mpr before).le (g0.le.trans gG)
  linarith

/-- **The height of a peak at the age**, in the near chart. -/
theorem near_kink_height (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (c : K.NearChecked rows x1) {w : Frame} {d : Partials} {l r' h r m k B1 B2 f G : ℝ}
    (on : -log (x1 - K.p) ∈ Icc l r') (c' : Checked w d l r' h r m k B1 B2 f 0) (hd : d.Of (nearLogLik (rowsBeyond K.p rows) x1) (w.region l r' r))
    (hG : |w.along d w.s0 w.a0 w.b0| + (k * f / m + h * max |B1| |B2 + k ^ 2 / m|) ≤ G) :
    offsetProfile rows x1 (1 / (x1 - K.p)) ≤ nearLogLik (rowsBeyond K.p rows) x1 w.s0 w.a0 w.b0 + G * (r' - l) + f ^ 2 / (2 * m) := by
  rw [(PassNumbers.near_height_at_age H start c.toNearCell).1, ← PassNumbers.near_passing_at c.toNearCell]
  exact cell_height (P := fun q => offsetProfile (rowsBeyond K.p rows) x1 (exp q)) c' hd (fun s _ => near_one_top (beyond_data H) (beyond_start start) s) hG _ on

end KinkNumbers

end Surpyval

#print axioms Surpyval.KinkNumbers.far_kink_at_age
#print axioms Surpyval.KinkNumbers.far_kink_before_age
#print axioms Surpyval.KinkNumbers.far_kink_height
#print axioms Surpyval.KinkNumbers.near_kink_at_age
#print axioms Surpyval.KinkNumbers.near_kink_before_age
#print axioms Surpyval.KinkNumbers.near_kink_height
