import SurpyvalProofs.OffsetNoLimit
import SurpyvalProofs.OffsetWindowSettled

/-!
# The product of spacings of a Weibull with an offset, in windows

**Theorem 6a** of `docs/proofs/direct_moments_and_spacings.rst` ("Spacings in windows"), for a fit of a Weibull with an offset by `how="MPS"` to any data: failures at known ages, units still
running, units found failed and ranges, each row in a window of its own, with or without a start and with or without an end.

The measure (`windowSpacings`) is written out as on the page, in `F`, the chance to fail by an age, and the density. Let `x_1 < ... < x_k` be the different ages of the failures at known ages. At each
`x_j` one unit that failed there has *the gap*: the first to come under observation, and of those the one with the latest end. With its window `(l, r]` the factor is
`(F(x_j) - F(p_j)) / (F(r) - F(l))`, `p_j = max(x_{j-1}, l)`, and `p_1 = l`. The unit that has the last gap has the one after it too, `(F(r) - F(x_k)) / (F(r) - F(l))`, if `r > x_k`. Every other unit
that failed at `x_j` has the density there, over the chance of its own window, and every unit whose age of failure is not known the chance of what is known, over that of its own window. It is a
product and not its log, so that it can be read for every offset, also one past some of the ages.

* Part 1. `windowSpacings_is_likelihood`: the product is the likelihood (`likelihood` in `OffsetWindowBest.lean`) of made-up rows, which are legal. `windowSpacings_log` says it of the logs.
  `spaced_row_at_most` and `windowSpacings_no_exact` are the last two sentences of Theorem 6 for these laws, and `keptRows_same` is that the made-up rows that fill their windows can be left out.
* Part 2. `windowSpacings_ceiling` and `windowSpacings_within`: a ceiling over the strips and cells of Theorem 11h of `docs/proofs/offsets_mixtures.rst` for the made-up rows is one for the product, and a
  fit near it is near the best. `keptRows_ceiling` and `keptRows_within` say it of the cells for the rows that the package keeps.
* Part 3. `windowSpacings_no_limit` and `windowSpacings_no_best`: with two units or more that failed at the first known age there is no upper limit, and no best answer.
* `spaced_ceiling_can_hold` and `tied_first_can_hold` are examples of data that meet the conditions of parts 2 and 3.

The laws of part 2 are those that give every window of the data a chance (`WindowsOpen`), as in `OffsetWindowBest.lean`. Where a window has none its factor is over `0`, which is `0` in Lean and
nothing on the page. In Lean the density of a shape other than 1 is `0` at the offset itself, where on paper that of a shape below 1 has no value.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetWindow

open Surpyval.OffsetWindow

/-! ## The data -/

/-- The age of a failure at a known age. -/
def exactAge (row : WindowRow) : Option ℝ :=
  match row.seen with
  | .exact x => some x
  | .range _ _ => none

/-- The rows: legal ones of any kind, in any windows, and one unit or more in a row of failures at a known age. -/
def WindowData (rows : List WindowRow) : Prop := ∀ row ∈ rows, row.Legal ∧ ((∃ x, row.seen = .exact x) → 1 ≤ row.n)

/-- The different ages `x_1 < ... < x_k` of the failures at known ages. -/
noncomputable def spacedAges (rows : List WindowRow) : Finset ℝ := (rows.filterMap exactAge).toFinset

/-- The rows of the units that failed at the age `x`. -/
noncomputable def exactsAt (rows : List WindowRow) (x : ℝ) : List WindowRow := rows.filter fun row => exactAge row = some x

/-- The number `n_j` of the units that failed at the age `x`. -/
noncomputable def unitsFailedAt (rows : List WindowRow) (x : ℝ) : ℝ := ((exactsAt rows x).map WindowRow.n).sum

/-- What the unit that has the gap is chosen by: the start of its window, and then the end, the later the better. -/
def underWatch (row : WindowRow) : WithBot ℝ ×ₗ (WithTop ℝ)ᵒᵈ := toLex (row.l, OrderDual.toDual row.r)

/-- The unit that has the gap at the age `x`: of those that failed there the first to come under observation, and of these the one with the latest end. (See `gapUnitAt_is`; the row after `getD` is
never used.) -/
noncomputable def gapUnitAt (rows : List WindowRow) (x : ℝ) : WindowRow := ((exactsAt rows x).argmin underWatch).getD ⟨⊥, .exact x, ⊤, 1⟩

open Classical in
/-- Every other unit that failed at the age `x`: those of the other rows, and those of the row of the one that has the gap but for itself, if there are any. -/
noncomputable def otherExacts (rows : List WindowRow) (x : ℝ) : List WindowRow :=
  (if 1 < (gapUnitAt rows x).n then [{gapUnitAt rows x with n := (gapUnitAt rows x).n - 1}] else []) ++ (exactsAt rows x).erase (gapUnitAt rows x)

/-- The age of the failure before `x`: `x_{j-1}` for `x = x_j`, and `⊥` for the first. -/
noncomputable def spacedBefore (rows : List WindowRow) (x : ℝ) : WithBot ℝ := ((spacedAges rows).filter (· < x)).max

/-- `p_j`, the start of the gap before `x`: the age of the failure before it or the start of the window of the unit that has the gap, whichever is later. For the first failure it is the start of the
window (`first_gap_start`), so `⊥`, no start, for a unit watched from the start. -/
noncomputable def gapFrom (rows : List WindowRow) (x : ℝ) : WithBot ℝ := max (spacedBefore rows x) (gapUnitAt rows x).l

/-- The rows of the units whose age of failure is not known. -/
noncomputable def rangesOf (rows : List WindowRow) : List WindowRow := rows.filter fun row => exactAge row = none

/-! ## The product of spacings -/

/-- `F(t)`, the chance to fail by the age `t`, for the Weibull with the offset `gamma`, the scale `alpha` and the shape `beta`. -/
noncomputable def failBy (gamma alpha beta t : ℝ) : ℝ := 1 - exp (-(max (t - gamma) 0 / alpha) ^ beta)

/-- `F` at the start of a window or a gap: `0` where there is no start. -/
noncomputable def failByStart (gamma alpha beta : ℝ) : WithBot ℝ → ℝ
  | ⊥ => 0
  | (p : ℝ) => failBy gamma alpha beta p

/-- `F` at the end of a window or a range: `1` where there is no end. -/
noncomputable def failByEnd (gamma alpha beta : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 1
  | (q : ℝ) => failBy gamma alpha beta q

/-- `F(q) - F(p)`, the chance to fail after `p` and by `q`. -/
noncomputable def failWithin (gamma alpha beta : ℝ) (p : WithBot ℝ) (q : WithTop ℝ) : ℝ := failByEnd gamma alpha beta q - failByStart gamma alpha beta p

/-- The factor of the gap before `x`: `(F(x_j) - F(p_j)) / (F(r) - F(l))`, in the window of the unit that has it. -/
noncomputable def gapFactor (rows : List WindowRow) (x gamma alpha beta : ℝ) : ℝ :=
  failWithin gamma alpha beta (gapFrom rows x) x / failWithin gamma alpha beta (gapUnitAt rows x).l (gapUnitAt rows x).r

/-- The factors of the other units that failed at `x`: for each the density `f(x_j) / (F(r_i) - F(l_i))`, in its own window. -/
noncomputable def otherFactors (rows : List WindowRow) (x gamma alpha beta : ℝ) : ℝ :=
  ((otherExacts rows x).map fun row => (densityAt gamma alpha beta x / failWithin gamma alpha beta row.l row.r) ^ row.n).prod

/-- The factor of the gap after the last failure: `(F(r) - F(x_k)) / (F(r) - F(l))`, in the window of the unit that has the gap before it, if that window ends later; and `1`, so none, if not. -/
noncomputable def lastFactor (rows : List WindowRow) (gamma alpha beta : ℝ) : ℝ :=
  if h : (spacedAges rows).Nonempty then
    if (((spacedAges rows).max' h : ℝ) : WithTop ℝ) < (gapUnitAt rows ((spacedAges rows).max' h)).r then
      failWithin gamma alpha beta ((spacedAges rows).max' h) (gapUnitAt rows ((spacedAges rows).max' h)).r /
        failWithin gamma alpha beta (gapUnitAt rows ((spacedAges rows).max' h)).l (gapUnitAt rows ((spacedAges rows).max' h)).r
    else 1
  else 1

/-- The factor of a unit that failed after `p` and by `q`: `(F(q) - F(p)) / (F(r_i) - F(l_i))`. With `q` the end of its window this is a unit still running at `p`, and with `p` the start of it one that
was found failed at `q`. (It is asked of no exact row.) -/
noncomputable def rangeFactor (gamma alpha beta : ℝ) (row : WindowRow) : ℝ :=
  match row.seen with
  | .range p q => (failWithin gamma alpha beta p q / failWithin gamma alpha beta row.l row.r) ^ row.n
  | .exact _ => 1

/-- So it is for the package's rows: the last point of the page's list. (`packageRow` in `OffsetWindowRows.lean` is how such a row is read here.) -/
lemma rangeFactor_package (row : OffsetRow) (gamma alpha beta : ℝ) : rangeFactor gamma alpha beta (packageRow row) =
    match row.seen with
    | .failedAt _ => 1
    | .running x => ((failByEnd gamma alpha beta row.r - failBy gamma alpha beta x) / failWithin gamma alpha beta row.l row.r) ^ row.n
    | .failedBy x => ((failBy gamma alpha beta x - failByStart gamma alpha beta row.l) / failWithin gamma alpha beta row.l row.r) ^ row.n
    | .failedBetween p q => ((failBy gamma alpha beta q - failBy gamma alpha beta p) / failWithin gamma alpha beta row.l row.r) ^ row.n := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> rfl

/-- **The product of spacings in windows**, of the Weibull with the offset `gamma`, the scale `alpha` and the shape `beta`, as the page has it. -/
noncomputable def windowSpacings (rows : List WindowRow) (gamma alpha beta : ℝ) : ℝ :=
  (∏ x ∈ spacedAges rows, gapFactor rows x gamma alpha beta * otherFactors rows x gamma alpha beta) * lastFactor rows gamma alpha beta *
    ((rangesOf rows).map (rangeFactor gamma alpha beta)).prod

/-- The law gives every window of the data a chance. Under any other a unit could not have been seen at all. -/
def WindowsOpen (rows : List WindowRow) (gamma alpha beta : ℝ) : Prop := ∀ row ∈ rows, 0 < failWithin gamma alpha beta row.l row.r

/-! ## The made-up rows -/

/-- One unit that failed in the gap before `x`, in the window of the unit that has it. -/
noncomputable def gapMade (rows : List WindowRow) (x : ℝ) : WindowRow := ⟨(gapUnitAt rows x).l, .range (gapFrom rows x) x, (gapUnitAt rows x).r, 1⟩

/-- One unit still running at the last age of failure, in the window of the unit that has the gap there; no row if that window ends there, or if no age of failure is known. -/
noncomputable def lastMade (rows : List WindowRow) : List WindowRow :=
  if h : (spacedAges rows).Nonempty then
    if (((spacedAges rows).max' h : ℝ) : WithTop ℝ) < (gapUnitAt rows ((spacedAges rows).max' h)).r then
      [⟨(gapUnitAt rows ((spacedAges rows).max' h)).l, .range (((spacedAges rows).max' h : ℝ) : WithBot ℝ) (gapUnitAt rows ((spacedAges rows).max' h)).r,
        (gapUnitAt rows ((spacedAges rows).max' h)).r, 1⟩] else []
  else []

/-- **The made-up rows**: a unit that failed in each gap, the tied failures but one at each age, a unit still running at the last age, and the other rows as they are. -/
noncomputable def spacedRows (rows : List WindowRow) : List WindowRow :=
  (spacedAges rows).toList.flatMap (fun x => gapMade rows x :: otherExacts rows x) ++ lastMade rows ++ rangesOf rows

open Classical in
/-- The made-up rows that the package keeps: a row that fills its window is left out, unless all do. -/
noncomputable def keptRows (rows : List WindowRow) : List WindowRow :=
  if ∃ row ∈ spacedRows rows, row.Says then (spacedRows rows).filter fun row => row.Says else spacedRows rows

/-- A list of rows as the family of rows that the theorems of `OffsetWindowRows.lean` and after it are about. -/
def asFamily (rows : List WindowRow) : Fin rows.length → WindowRow := fun i => rows[i]

/-! ## What the definitions say -/

variable {rows : List WindowRow} {x : ℝ}

lemma exactAge_iff {row : WindowRow} : exactAge row = some x ↔ row.seen = .exact x := by
  obtain ⟨l, seen, r, n⟩ := row
  cases seen <;> simp [exactAge]

lemma exactAge_none {row : WindowRow} : exactAge row = none ↔ ∀ x, row.seen ≠ .exact x := by
  obtain ⟨l, seen, r, n⟩ := row
  cases seen <;> simp [exactAge]

lemma mem_spacedAges : x ∈ spacedAges rows ↔ ∃ row ∈ rows, row.seen = .exact x := by
  simp [spacedAges, exactAge_iff]

lemma mem_exactsAt {row : WindowRow} : row ∈ exactsAt rows x ↔ row ∈ rows ∧ row.seen = .exact x := by
  simp [exactsAt, exactAge_iff]

lemma mem_rangesOf {row : WindowRow} : row ∈ rangesOf rows ↔ row ∈ rows ∧ ∀ x, row.seen ≠ .exact x := by
  simp [rangesOf, exactAge_none]

/-- The unit that has the gap failed at `x`; no other unit that did came under observation earlier, and none that came with it has a window that ends later. -/
theorem gapUnitAt_is (hx : x ∈ spacedAges rows) : (gapUnitAt rows x ∈ rows ∧ (gapUnitAt rows x).seen = .exact x) ∧
    ∀ row ∈ rows, row.seen = .exact x → (gapUnitAt rows x).l < row.l ∨ (gapUnitAt rows x).l = row.l ∧ row.r ≤ (gapUnitAt rows x).r := by
  obtain ⟨row, hr, hs⟩ := mem_spacedAges.mp hx
  have hm : row ∈ exactsAt rows x := mem_exactsAt.mpr ⟨hr, hs⟩
  obtain ⟨c, hc⟩ : ∃ c, (exactsAt rows x).argmin underWatch = some c := by
    refine Option.ne_none_iff_exists'.mp fun e => ?_
    rw [List.argmin_eq_none] at e
    simp [e] at hm
  have e : gapUnitAt rows x = c := by rw [gapUnitAt, hc]; rfl
  rw [e]
  refine ⟨mem_exactsAt.mp (List.argmin_mem hc), fun row' hr' hs' => ?_⟩
  have k := List.le_of_mem_argmin (mem_exactsAt.mpr ⟨hr', hs'⟩) hc
  rcases Prod.Lex.le_iff.mp k with k | ⟨k1, k2⟩
  · exact Or.inl k
  · exact Or.inr ⟨k1, k2⟩

/-- `spacedBefore` is an age of failure before `x`, or `⊥`, and none lies between the two. -/
theorem spacedBefore_is : spacedBefore rows x < x ∧ (∀ p : ℝ, spacedBefore rows x = p → p ∈ spacedAges rows) ∧ ∀ y ∈ spacedAges rows, y < x → (y : WithBot ℝ) ≤ spacedBefore rows x := by
  refine ⟨?_, fun p hp => (Finset.mem_filter.mp (Finset.mem_of_max hp)).1, fun y hy h => Finset.le_max (Finset.mem_filter.mpr ⟨hy, h⟩)⟩
  unfold spacedBefore
  cases e : ((spacedAges rows).filter (· < x)).max with
  | bot => exact WithBot.bot_lt_coe x
  | coe p => exact WithBot.coe_lt_coe.mpr (Finset.mem_filter.mp (Finset.mem_of_max e)).2

/-- The gap before the first failure starts where the window of its unit does, and has no start if that has none. -/
theorem first_gap_start (hf : ∀ y ∈ spacedAges rows, x ≤ y) : gapFrom rows x = (gapUnitAt rows x).l := by
  have e : (spacedAges rows).filter (· < x) = ∅ := Finset.filter_eq_empty_iff.mpr fun y hy => not_lt.mpr (hf y hy)
  rw [gapFrom, spacedBefore, e, Finset.max_empty]
  exact max_eq_right bot_le

lemma gapUnitAt_window (h : WindowData rows) (hx : x ∈ spacedAges rows) : (gapUnitAt rows x).l < x ∧ (x : WithTop ℝ) ≤ (gapUnitAt rows x).r ∧ 1 ≤ (gapUnitAt rows x).n := by
  obtain ⟨⟨hm, hs⟩, -⟩ := gapUnitAt_is hx
  obtain ⟨⟨-, hk⟩, h1⟩ := h _ hm
  rw [hs] at hk
  exact ⟨hk.1, hk.2, h1 ⟨x, hs⟩⟩

lemma mem_otherExacts (hx : x ∈ spacedAges rows) {row : WindowRow} (hr : row ∈ otherExacts rows x) :
    row.seen = .exact x ∧ ∃ row' ∈ rows, row'.seen = .exact x ∧ row.l = row'.l ∧ row.r = row'.r ∧ (row'.Legal → row.Legal) := by
  rcases List.mem_append.mp hr with hr | hr
  · split_ifs at hr with h1
    · obtain rfl := List.mem_singleton.mp hr
      obtain ⟨⟨hm, hs⟩, -⟩ := gapUnitAt_is hx
      exact ⟨hs, _, hm, hs, rfl, rfl, fun h => ⟨sub_pos.mpr h1, h.2⟩⟩
    · simp at hr
  · classical
    obtain ⟨hm, hs⟩ := mem_exactsAt.mp (List.mem_of_mem_erase hr)
    exact ⟨hs, row, hm, hs, rfl, rfl, id⟩

lemma gapMade_legal (h : WindowData rows) (hx : x ∈ spacedAges rows) : (gapMade rows x).Legal := by
  obtain ⟨h1, h2, -⟩ := gapUnitAt_window h hx
  refine ⟨one_pos, le_max_right _ _, fun a b ha hb => ?_, h2⟩
  obtain rfl : x = b := WithTop.coe_injective hb
  have k : gapFrom rows x < x := max_lt spacedBefore_is.1 h1
  rw [ha] at k
  exact WithBot.coe_lt_coe.mp k

lemma mem_lastMade {row : WindowRow} (hr : row ∈ lastMade rows) :
    ∃ h : (spacedAges rows).Nonempty, (((spacedAges rows).max' h : ℝ) : WithTop ℝ) < (gapUnitAt rows ((spacedAges rows).max' h)).r ∧
      row = ⟨(gapUnitAt rows ((spacedAges rows).max' h)).l, .range (((spacedAges rows).max' h : ℝ) : WithBot ℝ) (gapUnitAt rows ((spacedAges rows).max' h)).r,
        (gapUnitAt rows ((spacedAges rows).max' h)).r, 1⟩ := by
  unfold lastMade at hr
  split_ifs at hr with h1 h2
  · exact ⟨h1, h2, List.mem_singleton.mp hr⟩
  all_goals simp at hr

lemma mem_spacedRows {row : WindowRow} :
    row ∈ spacedRows rows ↔ (∃ x ∈ spacedAges rows, row = gapMade rows x ∨ row ∈ otherExacts rows x) ∨ row ∈ lastMade rows ∨ row ∈ rangesOf rows := by
  simp [spacedRows]

/-- The made-up rows make sense. -/
theorem spacedRows_legal (h : WindowData rows) : ∀ row ∈ spacedRows rows, row.Legal := by
  intro row hr
  rcases mem_spacedRows.mp hr with ⟨x, hx, rfl | hr⟩ | hr | hr
  · exact gapMade_legal h hx
  · obtain ⟨-, row', hm, -, -, -, k⟩ := mem_otherExacts hx hr
    exact k (h row' hm).1
  · obtain ⟨hn, hlt, rfl⟩ := mem_lastMade hr
    obtain ⟨h1, -, -⟩ := gapUnitAt_window h ((spacedAges rows).max'_mem hn)
    refine ⟨one_pos, h1.le, fun a b ha hb => ?_, le_rfl⟩
    obtain rfl : (spacedAges rows).max' hn = a := WithBot.coe_injective ha
    rw [hb] at hlt
    exact WithTop.coe_lt_coe.mp hlt
  · exact (h row (mem_rangesOf.mp hr).1).1

/-- Each made-up row is in the window of a unit of the data, which is not known to have failed by an earlier age. -/
lemma spacedRows_from {row : WindowRow} (hr : row ∈ spacedRows rows) : ∃ row' ∈ rows, row.l = row'.l ∧ row.r = row'.r ∧ row'.known ≤ row.known := by
  rcases mem_spacedRows.mp hr with ⟨x, hx, rfl | hr⟩ | hr | hr
  · obtain ⟨⟨hm, hs⟩, -⟩ := gapUnitAt_is hx
    exact ⟨_, hm, rfl, rfl, by simp only [WindowRow.known, gapMade, hs]; exact le_rfl⟩
  · obtain ⟨hs, row', hm, hs', e1, e2, -⟩ := mem_otherExacts hx hr
    exact ⟨row', hm, e1, e2, by simp only [WindowRow.known, hs, hs']; exact le_rfl⟩
  · obtain ⟨hn, hlt, rfl⟩ := mem_lastMade hr
    obtain ⟨⟨hm, hs⟩, -⟩ := gapUnitAt_is ((spacedAges rows).max'_mem hn)
    exact ⟨_, hm, rfl, rfl, by simp only [WindowRow.known, hs]; exact hlt.le⟩
  · exact ⟨row, (mem_rangesOf.mp hr).1, rfl, rfl, le_rfl⟩

/-- Each age by which a unit is known to have failed is that of a made-up row. -/
lemma spacedRows_reach {row : WindowRow} (hr : row ∈ rows) : ∃ row' ∈ spacedRows rows, row'.known = row.known := by
  by_cases k : ∃ x, row.seen = .exact x
  · obtain ⟨x, hs⟩ := k
    exact ⟨gapMade rows x, mem_spacedRows.mpr (Or.inl ⟨x, mem_spacedAges.mpr ⟨row, hr, hs⟩, Or.inl rfl⟩), by simp only [WindowRow.known, gapMade, hs]⟩
  · push Not at k
    exact ⟨row, mem_spacedRows.mpr (Or.inr (Or.inr (mem_rangesOf.mpr ⟨hr, k⟩))), rfl⟩

lemma family_all {P : WindowRow → Prop} : (∀ i, P (asFamily rows i)) ↔ ∀ row ∈ rows, P row := by
  constructor
  · intro h row hr
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hr
    exact h ⟨i, hi⟩
  · exact fun h i => h _ (List.getElem_mem i.2)

lemma family_some {P : WindowRow → Prop} : (∃ i, P (asFamily rows i)) ↔ ∃ row ∈ rows, P row := by
  constructor
  · exact fun ⟨i, h⟩ => ⟨_, List.getElem_mem i.2, h⟩
  · rintro ⟨row, hr, h⟩
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hr
    exact ⟨⟨i, hi⟩, h⟩

/-- The made-up rows have the same first known age as the data. -/
theorem spacedRows_first (rows : List WindowRow) (e0 : ℝ) : FirstKnown (asFamily (spacedRows rows)) e0 ↔ FirstKnown (asFamily rows) e0 := by
  have h1 : (∀ i, (e0 : WithTop ℝ) ≤ (asFamily (spacedRows rows) i).known) ↔ ∀ i, (e0 : WithTop ℝ) ≤ (asFamily rows i).known := by
    rw [family_all (P := fun row => (e0 : WithTop ℝ) ≤ row.known), family_all (P := fun row => (e0 : WithTop ℝ) ≤ row.known)]
    constructor
    · intro k row hr
      obtain ⟨row', hr', e⟩ := spacedRows_reach hr
      exact e ▸ k row' hr'
    · intro k row hr
      obtain ⟨row', hr', -, -, e⟩ := spacedRows_from hr
      exact (k row' hr').trans e
  unfold FirstKnown
  rw [h1]
  refine and_congr_right fun k => ?_
  rw [family_some (P := fun row => row.known = e0), family_some (P := fun row => row.known = e0)]
  constructor
  · rintro ⟨row, hr, e⟩
    obtain ⟨row', hr', -, -, e'⟩ := spacedRows_from hr
    exact ⟨row', hr', le_antisymm (e'.trans e.le) ((family_all (P := fun row => (e0 : WithTop ℝ) ≤ row.known)).mp k row' hr')⟩
  · rintro ⟨row, hr, e⟩
    obtain ⟨row', hr', e'⟩ := spacedRows_reach hr
    exact ⟨row', hr', e'.trans e⟩

lemma spacedRows_before {gamma : ℝ} (hg : Before (asFamily rows) gamma) : Before (asFamily (spacedRows rows)) gamma := by
  refine (family_all (P := fun row => (gamma : WithTop ℝ) < row.known)).mpr fun row hr => ?_
  obtain ⟨row', hr', -, -, e⟩ := spacedRows_from hr
  exact ((family_all (P := fun row => (gamma : WithTop ℝ) < row.known)).mp hg row' hr').trans_le e

/-! ## Part 1: the product is a likelihood -/

/-- What a row gives to the likelihood. -/
noncomputable def factorOf (gamma alpha beta : ℝ) (row : WindowRow) : ℝ := (row.seenAt gamma alpha beta / row.windowAt gamma alpha beta) ^ row.n

lemma likelihood_family (rows : List WindowRow) (gamma alpha beta : ℝ) : likelihood (asFamily rows) gamma alpha beta = (rows.map (factorOf gamma alpha beta)).prod := by
  rw [← Fin.prod_univ_fun_getElem]; rfl

lemma failWithin_eq (gamma alpha beta : ℝ) (p : WithBot ℝ) (q : WithTop ℝ) :
    failWithin gamma alpha beta p q = exp (-atStart (offsetCum gamma alpha beta) p) - fade (q.map (offsetCum gamma alpha beta)) := by
  induction p <;> induction q <;> simp [failWithin, failByStart, failByEnd, failBy, offsetCum]

lemma windowAt_eq (row : WindowRow) (gamma alpha beta : ℝ) : row.windowAt gamma alpha beta = failWithin gamma alpha beta row.l row.r := (failWithin_eq _ _ _ _ _).symm

lemma factorOf_range {row : WindowRow} {p : WithBot ℝ} {q : WithTop ℝ} (e : row.seen = .range p q) (gamma alpha beta : ℝ) :
    factorOf gamma alpha beta row = (failWithin gamma alpha beta p q / failWithin gamma alpha beta row.l row.r) ^ row.n := by
  simp only [factorOf, windowAt_eq, WindowRow.seenAt, e, ← failWithin_eq]

lemma factorOf_one (l p : WithBot ℝ) (q r : WithTop ℝ) (gamma alpha beta : ℝ) :
    factorOf gamma alpha beta ⟨l, .range p q, r, 1⟩ = failWithin gamma alpha beta p q / failWithin gamma alpha beta l r :=
  (factorOf_range (row := ⟨l, .range p q, r, 1⟩) rfl gamma alpha beta).trans (rpow_one _)

lemma factorOf_exact {row : WindowRow} (e : row.seen = .exact x) (gamma alpha beta : ℝ) :
    factorOf gamma alpha beta row = (densityAt gamma alpha beta x / failWithin gamma alpha beta row.l row.r) ^ row.n := by
  simp only [factorOf, windowAt_eq, WindowRow.seenAt, e]

lemma prod_flatMap_ages (s : Finset ℝ) (f : ℝ → List WindowRow) (g : WindowRow → ℝ) : ((s.toList.flatMap f).map g).prod = ∏ x ∈ s, ((f x).map g).prod := by
  rw [← Finset.prod_map_toList s]
  induction s.toList with
  | nil => simp
  | cons x l ih => rw [List.flatMap_cons, List.map_append, List.prod_append, ih, List.map_cons, List.prod_cons]

/-- **Theorem 6a, part 1.** The product of spacings in windows is the likelihood of the made-up rows, for the Weibull with any offset, before some of the ages or past them, and any scale and shape; and the
made-up rows are legal. (As the factors are the same one by one, nothing is asked of the law. Under one that gives some window no chance both sides have a factor over `0`, which is `0` in Lean.) -/
theorem windowSpacings_is_likelihood (h : WindowData rows) : (∀ row ∈ spacedRows rows, row.Legal) ∧
    ∀ gamma alpha beta, windowSpacings rows gamma alpha beta = likelihood (asFamily (spacedRows rows)) gamma alpha beta := by
  refine ⟨spacedRows_legal h, fun gamma alpha beta => ?_⟩
  rw [likelihood_family, spacedRows, List.map_append, List.map_append, List.prod_append, List.prod_append, prod_flatMap_ages, windowSpacings]
  congr 2
  · refine Finset.prod_congr rfl fun x hx => ?_
    rw [List.map_cons, List.prod_cons, factorOf_range (row := gapMade rows x) rfl, show (gapMade rows x).n = 1 from rfl, rpow_one]
    refine congrArg₂ _ rfl (congrArg List.prod (List.map_congr_left fun row hr => ?_))
    exact (factorOf_exact (mem_otherExacts hx hr).1 _ _ _).symm
  · unfold lastFactor lastMade
    split_ifs with h1 h2
    · rw [List.map_singleton, List.prod_singleton, factorOf_one]
    all_goals rfl
  · refine List.map_congr_left fun row hr => ?_
    have k := (mem_rangesOf.mp hr).2
    cases e : row.seen with
    | exact x => exact absurd e (k x)
    | range p q => rw [factorOf_range e, rangeFactor, e]

/-- **Theorem 6a, part 1, for the logs.** With the offset before every age by which a unit is known to have failed the product is above 0, and its log is the log-likelihood of the made-up rows. -/
theorem windowSpacings_log (h : WindowData rows) {gamma alpha beta : ℝ} (hg : Before (asFamily rows) gamma) (ha : 0 < alpha) (hb : 0 < beta) :
    0 < windowSpacings rows gamma alpha beta ∧ log (windowSpacings rows gamma alpha beta) = weibullWindow (asFamily (spacedRows rows)) gamma alpha beta := by
  rw [(windowSpacings_is_likelihood h).2, likelihood_early ((family_all (P := WindowRow.Legal)).mpr (spacedRows_legal h)) (spacedRows_before hg) ha hb, log_exp]
  exact ⟨exp_pos _, rfl⟩

/-- The chance of what is known of a legal row that is not an exact one is at most that of its window. -/
lemma range_in_window {row : WindowRow} (hr : row.Legal) {p : WithBot ℝ} {q : WithTop ℝ} (e : row.seen = .range p q) {gamma alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) :
    0 ≤ failWithin gamma alpha beta p q ∧ failWithin gamma alpha beta p q ≤ failWithin gamma alpha beta row.l row.r := by
  have W := weibull_rises (gamma := gamma) ha hb
  have k := hr.2
  rw [e] at k
  have h1 : atStart (offsetCum gamma alpha beta) row.l ≤ atStart (offsetCum gamma alpha beta) p := W.start_le k.1
  have h2 := fade_le (W.end_le k.2.2)
  have h3 : (atStart (offsetCum gamma alpha beta) p : WithTop ℝ) ≤ q.map (offsetCum gamma alpha beta) := by
    induction q with
    | top => exact le_top
    | coe q =>
      refine WithTop.coe_le_coe.mpr ?_
      induction p with
      | bot => exact W.nonneg q
      | coe p => exact W.mono _ _ (k.2.1 p q rfl rfl).le
  have h4 := fade_le h3
  rw [fade_coe] at h4
  have h5 := exp_le_exp.mpr (neg_le_neg h1)
  rw [failWithin_eq, failWithin_eq]
  constructor <;> linarith

/-- **Theorem 6a, part 1**, with Theorem 6's "each made-up row but the exact failures has a chance of at most 1": what a made-up row gives to the likelihood is from 0 to 1, or the row is one of the tied
failures. -/
theorem spaced_row_at_most (h : WindowData rows) {row : WindowRow} (hr : row ∈ spacedRows rows) {gamma alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) :
    (∃ x ∈ spacedAges rows, row ∈ otherExacts rows x) ∨ 0 ≤ factorOf gamma alpha beta row ∧ factorOf gamma alpha beta row ≤ 1 := by
  have hl := spacedRows_legal h row hr
  have key : ∀ p q, row.seen = .range p q → 0 ≤ factorOf gamma alpha beta row ∧ factorOf gamma alpha beta row ≤ 1 := fun p q e => by
    obtain ⟨h1, h2⟩ := range_in_window hl e (gamma := gamma) ha hb
    rw [factorOf_range e]
    have h3 := div_nonneg h1 (h1.trans h2)
    exact ⟨rpow_nonneg h3 _, rpow_le_one h3 (div_le_one_of_le₀ h2 (h1.trans h2)) hl.1.le⟩
  rcases mem_spacedRows.mp hr with ⟨x, hx, rfl | hr⟩ | hr | hr
  · exact Or.inr (key _ _ rfl)
  · exact Or.inl ⟨x, hx, hr⟩
  · obtain ⟨hn, hlt, rfl⟩ := mem_lastMade hr
    exact Or.inr (key _ _ rfl)
  · cases e : row.seen with
    | exact x => exact absurd e ((mem_rangesOf.mp hr).2 x)
    | range p q => exact Or.inr (key p q e)

/-- **Theorem 6a, part 1**, with Theorem 6's last sentence: without a failure at a known age the made-up rows are the data, and the measure is their likelihood. -/
theorem windowSpacings_no_exact (hn : ∀ row ∈ rows, ∀ x, row.seen ≠ .exact x) :
    spacedRows rows = rows ∧ ∀ gamma alpha beta, windowSpacings rows gamma alpha beta = likelihood (asFamily rows) gamma alpha beta := by
  have e : spacedAges rows = ∅ := Finset.eq_empty_iff_forall_notMem.mpr fun x hx => by
    obtain ⟨row, hr, hs⟩ := mem_spacedAges.mp hx
    exact hn row hr x hs
  have e2 : spacedRows rows = rows := by
    have e3 : rangesOf rows = rows := List.filter_eq_self.mpr fun row hr => by simpa [exactAge_none] using hn row hr
    simp [spacedRows, lastMade, e, e3]
  have hd : ∀ row ∈ rows, ∀ gamma alpha beta, rangeFactor gamma alpha beta row = factorOf gamma alpha beta row := fun row hr gamma alpha beta => by
    cases k : row.seen with
    | exact x => exact absurd k (hn row hr x)
    | range p q => rw [factorOf_range k, rangeFactor, k]
  refine ⟨e2, fun gamma alpha beta => ?_⟩
  have e3 : rangesOf rows = rows := List.filter_eq_self.mpr fun row hr => by simpa [exactAge_none] using hn row hr
  rw [likelihood_family, windowSpacings, lastFactor, e3, List.map_congr_left fun row hr => hd row hr gamma alpha beta]
  simp [e]

/-! ## Rows that say nothing -/

/-- A row that fills its window has a chance of 1 there, under every law that gives the window one. -/
lemma fills_window {row : WindowRow} (hs : ¬ row.Says) {gamma alpha beta : ℝ} (hw : 0 < row.windowAt gamma alpha beta) : factorOf gamma alpha beta row = 1 := by
  cases e : row.seen with
  | exact x => simp [WindowRow.Says, e] at hs
  | range p q =>
    simp only [WindowRow.Says, e, not_not] at hs
    rw [windowAt_eq] at hw
    rw [factorOf_range e, hs.1, hs.2, div_self hw.ne', one_rpow]

lemma prod_filter_ones (l : List WindowRow) (g : WindowRow → ℝ) (P : WindowRow → Prop) [DecidablePred P] (h1 : ∀ row ∈ l, ¬ P row → g row = 1) :
    ((l.filter fun row => P row).map g).prod = (l.map g).prod := by
  induction l with
  | nil => rfl
  | cons row l ih =>
    have ih := ih fun row' hr => h1 row' (List.mem_cons_of_mem _ hr)
    by_cases k : P row
    · rw [List.filter_cons_of_pos (by simpa using k), List.map_cons, List.prod_cons, ih, List.map_cons, List.prod_cons]
    · rw [List.filter_cons_of_neg (by simpa using k), ih, List.map_cons, List.prod_cons, h1 row List.mem_cons_self k, one_mul]

lemma keptRows_sub {row : WindowRow} (hr : row ∈ keptRows rows) : row ∈ spacedRows rows := by
  unfold keptRows at hr
  split_ifs at hr
  · exact (List.mem_filter.mp hr).1
  · exact hr

lemma spacedRows_open {gamma alpha beta : ℝ} (hw : WindowsOpen rows gamma alpha beta) : ∀ row ∈ spacedRows rows, 0 < row.windowAt gamma alpha beta := by
  intro row hr
  obtain ⟨row', hr', e1, e2, -⟩ := spacedRows_from hr
  rw [windowAt_eq, e1, e2]
  exact hw row' hr'

/-- **The rows that the package leaves out.** Under every law that gives each window of the data a chance, the product of spacings is the likelihood of the made-up rows that do not fill their windows, or
of all if all do. -/
theorem keptRows_same (h : WindowData rows) {gamma alpha beta : ℝ} (hw : WindowsOpen rows gamma alpha beta) :
    windowSpacings rows gamma alpha beta = likelihood (asFamily (keptRows rows)) gamma alpha beta := by
  classical
  rw [(windowSpacings_is_likelihood h).2, likelihood_family, likelihood_family, keptRows]
  split_ifs with k
  · exact (prod_filter_ones _ _ _ fun row hr hs => fills_window hs (spacedRows_open hw row hr)).symm
  · rfl

/-! ## Part 2: the ceiling -/

section Ceiling

variable {made : List WindowRow} {m u e0 M ε : ℝ} {strips : Set Strip} {gamma alpha beta gamma₀ alpha₀ beta₀ : ℝ}

/-- `best_by_cells_all` for a list of rows, and the same in logs. -/
lemma rows_ceiling (hl : ∀ row ∈ made, row.Legal) (hu : 0 < u) (hm : e0 < m) (h0 : FirstKnown (asFamily made) e0) (cover : ∀ s ∈ Icc 0 (lastPlace m u e0), ∃ S ∈ strips, s ∈ Icc S.lo S.hi)
    (settled : ∀ S ∈ strips, S.Settled (asFamily made) m u e0 M) (ha : 0 < alpha) (hb : 1 ≤ beta) (hw : ∀ row ∈ made, 0 < row.windowAt gamma alpha beta) :
    likelihood (asFamily made) gamma alpha beta * u ^ exactCount (asFamily made) ≤ exp M ∧
      (0 < likelihood (asFamily made) gamma alpha beta → log (likelihood (asFamily made) gamma alpha beta) + exactCount (asFamily made) * log u ≤ M) := by
  have k := best_by_cells_all ((family_all (P := WindowRow.Legal)).mpr hl) hu hm h0 cover settled ha hb ((family_all (P := fun row => 0 < row.windowAt gamma alpha beta)).mpr hw)
  refine ⟨k, fun hp => ?_⟩
  have hc := rpow_pos_of_pos hu (exactCount (asFamily made))
  have k2 := log_le_log (mul_pos hp hc) k
  rwa [log_exp, log_mul hp.ne' hc.ne', log_rpow hu] at k2

/-- `best_by_cells_all_within` for a list of rows, and the same in logs. -/
lemma rows_within (hl : ∀ row ∈ made, row.Legal) (hu : 0 < u) (hm : e0 < m) (h0 : FirstKnown (asFamily made) e0) (cover : ∀ s ∈ Icc 0 (lastPlace m u e0), ∃ S ∈ strips, s ∈ Icc S.lo S.hi)
    (settled : ∀ S ∈ strips, S.Settled (asFamily made) m u e0 M) (hp : 0 < likelihood (asFamily made) gamma₀ alpha₀ beta₀)
    (near : M - ε ≤ log (likelihood (asFamily made) gamma₀ alpha₀ beta₀) + exactCount (asFamily made) * log u) (ha : 0 < alpha) (hb : 1 ≤ beta)
    (hw : ∀ row ∈ made, 0 < row.windowAt gamma alpha beta) :
    likelihood (asFamily made) gamma alpha beta ≤ exp ε * likelihood (asFamily made) gamma₀ alpha₀ beta₀ ∧
      (0 < likelihood (asFamily made) gamma alpha beta → log (likelihood (asFamily made) gamma alpha beta) ≤ log (likelihood (asFamily made) gamma₀ alpha₀ beta₀) + ε) := by
  have near' : exp (M - ε) ≤ likelihood (asFamily made) gamma₀ alpha₀ beta₀ * u ^ exactCount (asFamily made) := by
    rw [← exp_log hp, rpow_def_of_pos hu, ← exp_add, exp_le_exp, mul_comm (log u)]
    exact near
  refine ⟨best_by_cells_all_within ((family_all (P := WindowRow.Legal)).mpr hl) hu hm h0 cover settled near' ha hb
    ((family_all (P := fun row => 0 < row.windowAt gamma alpha beta)).mpr hw), fun k => ?_⟩
  have := (rows_ceiling hl hu hm h0 cover settled ha hb hw).2 k
  linarith

/-- **Theorem 6a, part 2, the ceiling.** Strips that cover `[0, s_∞]` and are settled for `M`, as Theorem 11h (a) of `docs/proofs/offsets_mixtures.rst` asks, for the made-up rows. Then no Weibull with an
offset, anywhere, and a shape of 1 or more that gives every window of the data a chance has a log product of spacings above `M`. (That is for a density in the unit `u`: it has `log u` more for each tied
failure. `e0` is the first known age of the data, and by `spacedRows_first` that of the made-up rows.) -/
theorem windowSpacings_ceiling (h : WindowData rows) (hu : 0 < u) (hm : e0 < m) (h0 : FirstKnown (asFamily rows) e0)
    (cover : ∀ s ∈ Icc 0 (lastPlace m u e0), ∃ S ∈ strips, s ∈ Icc S.lo S.hi) (settled : ∀ S ∈ strips, S.Settled (asFamily (spacedRows rows)) m u e0 M)
    (ha : 0 < alpha) (hb : 1 ≤ beta) (hw : WindowsOpen rows gamma alpha beta) :
    windowSpacings rows gamma alpha beta * u ^ exactCount (asFamily (spacedRows rows)) ≤ exp M ∧
      (0 < windowSpacings rows gamma alpha beta → log (windowSpacings rows gamma alpha beta) + exactCount (asFamily (spacedRows rows)) * log u ≤ M) := by
  rw [(windowSpacings_is_likelihood h).2]
  exact rows_ceiling (spacedRows_legal h) hu hm ((spacedRows_first rows e0).mpr h0) cover settled ha hb (spacedRows_open hw)

/-- **Theorem 6a, part 2, the fit.** If in addition a Weibull with an offset has a log product within `ε` of `M`, then that of no Weibull with an offset and a shape of 1 or more that gives every window a
chance is above it by more than `ε`. -/
theorem windowSpacings_within (h : WindowData rows) (hu : 0 < u) (hm : e0 < m) (h0 : FirstKnown (asFamily rows) e0)
    (cover : ∀ s ∈ Icc 0 (lastPlace m u e0), ∃ S ∈ strips, s ∈ Icc S.lo S.hi) (settled : ∀ S ∈ strips, S.Settled (asFamily (spacedRows rows)) m u e0 M)
    (hp : 0 < windowSpacings rows gamma₀ alpha₀ beta₀)
    (near : M - ε ≤ log (windowSpacings rows gamma₀ alpha₀ beta₀) + exactCount (asFamily (spacedRows rows)) * log u)
    (ha : 0 < alpha) (hb : 1 ≤ beta) (hw : WindowsOpen rows gamma alpha beta) :
    windowSpacings rows gamma alpha beta ≤ exp ε * windowSpacings rows gamma₀ alpha₀ beta₀ ∧
      (0 < windowSpacings rows gamma alpha beta → log (windowSpacings rows gamma alpha beta) ≤ log (windowSpacings rows gamma₀ alpha₀ beta₀) + ε) := by
  rw [(windowSpacings_is_likelihood h).2] at hp near ⊢
  rw [(windowSpacings_is_likelihood h).2]
  exact rows_within (spacedRows_legal h) hu hm ((spacedRows_first rows e0).mpr h0) cover settled hp near ha hb (spacedRows_open hw)

/-- **Theorem 6a, part 2, the ceiling, for the rows that the package keeps**: the strips and cells, and the first known age, can be those of the made-up rows that do not fill their windows. -/
theorem keptRows_ceiling (h : WindowData rows) (hu : 0 < u) (hm : e0 < m) (h0 : FirstKnown (asFamily (keptRows rows)) e0)
    (cover : ∀ s ∈ Icc 0 (lastPlace m u e0), ∃ S ∈ strips, s ∈ Icc S.lo S.hi) (settled : ∀ S ∈ strips, S.Settled (asFamily (keptRows rows)) m u e0 M)
    (ha : 0 < alpha) (hb : 1 ≤ beta) (hw : WindowsOpen rows gamma alpha beta) :
    windowSpacings rows gamma alpha beta * u ^ exactCount (asFamily (keptRows rows)) ≤ exp M ∧
      (0 < windowSpacings rows gamma alpha beta → log (windowSpacings rows gamma alpha beta) + exactCount (asFamily (keptRows rows)) * log u ≤ M) := by
  rw [keptRows_same h hw]
  exact rows_ceiling (fun row hr => spacedRows_legal h row (keptRows_sub hr)) hu hm h0 cover settled ha hb fun row hr => spacedRows_open hw row (keptRows_sub hr)

/-- **Theorem 6a, part 2, the fit, for the rows that the package keeps.** Here the fit must give every window of the data a chance too: the window of a row that is left out is
not among those of the rows kept. -/
theorem keptRows_within (h : WindowData rows) (hu : 0 < u) (hm : e0 < m) (h0 : FirstKnown (asFamily (keptRows rows)) e0)
    (cover : ∀ s ∈ Icc 0 (lastPlace m u e0), ∃ S ∈ strips, s ∈ Icc S.lo S.hi) (settled : ∀ S ∈ strips, S.Settled (asFamily (keptRows rows)) m u e0 M)
    (hw₀ : WindowsOpen rows gamma₀ alpha₀ beta₀) (hp : 0 < windowSpacings rows gamma₀ alpha₀ beta₀)
    (near : M - ε ≤ log (windowSpacings rows gamma₀ alpha₀ beta₀) + exactCount (asFamily (keptRows rows)) * log u)
    (ha : 0 < alpha) (hb : 1 ≤ beta) (hw : WindowsOpen rows gamma alpha beta) :
    windowSpacings rows gamma alpha beta ≤ exp ε * windowSpacings rows gamma₀ alpha₀ beta₀ ∧
      (0 < windowSpacings rows gamma alpha beta → log (windowSpacings rows gamma alpha beta) ≤ log (windowSpacings rows gamma₀ alpha₀ beta₀) + ε) := by
  rw [keptRows_same h hw₀] at hp near ⊢
  rw [keptRows_same h hw]
  exact rows_within (fun row hr => spacedRows_legal h row (keptRows_sub hr)) hu hm h0 cover settled hp near ha hb fun row hr => spacedRows_open hw row (keptRows_sub hr)

end Ceiling

/-! ## Part 3: two units or more that failed at the first known age -/

/-- A `WindowRow` as a row of `OffsetRows.lean`; none for a unit of which nothing is known and that was watched from the start and without an end. -/
def asOffsetRow (row : WindowRow) : Option OffsetRow :=
  match row.seen with
  | .exact x => some ⟨.failedAt x, row.l, row.r, row.n⟩
  | .range ⊥ ⊤ => none
  | .range ⊥ (q : ℝ) => some ⟨.failedBy q, row.l, row.r, row.n⟩
  | .range (p : ℝ) ⊤ => some ⟨.running p, row.l, row.r, row.n⟩
  | .range (p : ℝ) (q : ℝ) => some ⟨.failedBetween p q, row.l, row.r, row.n⟩

lemma asOffsetRow_back {row : WindowRow} (hr : row.Legal) {o : OffsetRow} (e : asOffsetRow row = some o) : packageRow o = row ∧ o.Legal := by
  obtain ⟨l, seen, r, n⟩ := row
  obtain ⟨hn, hr⟩ := hr
  cases seen with
  | exact x => obtain rfl := Option.some.inj e; exact ⟨rfl, hn, hr⟩
  | range p q =>
    obtain ⟨h1, h2, h3⟩ := hr
    induction p with
    | bot =>
      obtain rfl : l = ⊥ := le_bot_iff.mp h1
      induction q with
      | top => exact absurd e (by simp [asOffsetRow])
      | coe q => obtain rfl := Option.some.inj e; exact ⟨rfl, hn, WithBot.bot_lt_coe q, h3⟩
    | coe p =>
      induction q with
      | top =>
        obtain rfl : r = ⊤ := top_le_iff.mp h3
        obtain rfl := Option.some.inj e; exact ⟨rfl, hn, h1, WithTop.coe_lt_top p⟩
      | coe q => obtain rfl := Option.some.inj e; exact ⟨rfl, hn, h1, h2 p q rfl rfl, h3⟩

lemma asOffsetRow_none {row : WindowRow} (hr : row.Legal) (e : asOffsetRow row = none) (g H : ℝ → ℝ) : row.term g H = 0 := by
  obtain ⟨l, seen, r, n⟩ := row
  obtain ⟨-, hr⟩ := hr
  cases seen with
  | exact x => exact absurd e (by simp [asOffsetRow])
  | range p q =>
    obtain ⟨h1, -, h3⟩ := hr
    induction p with
    | bot =>
      obtain rfl : l = ⊥ := le_bot_iff.mp h1
      induction q with
      | top =>
        obtain rfl : r = ⊤ := top_le_iff.mp h3
        simp [WindowRow.term, rangeTerm]
      | coe q => exact absurd e (by simp [asOffsetRow])
    | coe p => induction q <;> exact absurd e (by simp [asOffsetRow])

lemma weibullWindow_family (l : List WindowRow) (gamma alpha beta : ℝ) :
    weibullWindow (asFamily l) gamma alpha beta = (l.map fun row => row.n * row.term (fun t => hazAt t gamma alpha beta) (offsetCum gamma alpha beta)).sum := by
  rw [← Fin.sum_univ_fun_getElem]; rfl

/-- The log-likelihood of `WindowRow`s is that of the rows of `OffsetRows.lean`. -/
lemma weibullWindow_offset {l : List WindowRow} (hl : ∀ row ∈ l, row.Legal) {gamma alpha beta : ℝ} (hg : ∀ row ∈ l, (gamma : WithTop ℝ) < row.known) (ha : 0 < alpha) (hb : 0 < beta) :
    weibullWindow (asFamily l) gamma alpha beta = offsetLogLik (l.filterMap asOffsetRow) gamma alpha beta := by
  rw [weibullWindow_family]
  induction l with
  | nil => rfl
  | cons row l ih =>
    have ih := ih (fun row' hr => hl row' (List.mem_cons_of_mem _ hr)) fun row' hr => hg row' (List.mem_cons_of_mem _ hr)
    rw [List.map_cons, List.sum_cons, ih]
    have h1 := hl row List.mem_cons_self
    cases e : asOffsetRow row with
    | none => rw [List.filterMap_cons_none e, asOffsetRow_none h1 e, mul_zero, zero_add]
    | some o =>
      obtain ⟨h2, h3⟩ := asOffsetRow_back h1 e
      have h4 : o.After gamma := by
        have := hg row List.mem_cons_self
        rwa [← h2, packageRow_known] at this
      have h5 : ∀ l', offsetLogLik (o :: l') gamma alpha beta = o.logLik (offsetWeibull gamma alpha beta) + offsetLogLik l' gamma alpha beta := fun l' => by
        simp [offsetLogLik, lawLogLik]
      rw [List.filterMap_cons_some e, h5, packageRow_logLik h3 h4 ha hb, h2]

/-- Theorem 5 of `docs/proofs/offsets_mixtures.rst` (`offset_no_limit`) for `WindowRow`s: if one of them is a failure at the first known age, the log-likelihood has no upper limit. -/
theorem first_exact_no_limit {l : List WindowRow} (hl : ∀ row ∈ l, row.Legal) {e0 : ℝ} (h0 : ∀ row ∈ l, (e0 : WithTop ℝ) ≤ row.known) (hx : ∃ row ∈ l, row.seen = .exact e0) (c : ℝ) :
    ∃ gamma alpha beta, gamma < e0 ∧ 0 < alpha ∧ 0 < beta ∧ beta < 1 ∧ c < weibullWindow (asFamily l) gamma alpha beta := by
  obtain ⟨g, a, b, h1, h2, h3, h4, h5⟩ := offset_no_limit (rows := l.filterMap asOffsetRow) (x1 := e0)
    (fun o ho => by
      obtain ⟨row, hr, e⟩ := List.mem_filterMap.mp ho
      exact (asOffsetRow_back (hl row hr) e).2)
    (fun o ho => by
      obtain ⟨row, hr, e⟩ := List.mem_filterMap.mp ho
      rw [← packageRow_known, (asOffsetRow_back (hl row hr) e).1]
      exact h0 row hr)
    (by
      obtain ⟨row, hr, hs⟩ := hx
      exact ⟨⟨.failedAt e0, row.l, row.r, row.n⟩, List.mem_filterMap.mpr ⟨row, hr, by simp [asOffsetRow, hs]⟩, rfl⟩) c
  exact ⟨g, a, b, h1, h2, h3, h4, by rwa [weibullWindow_offset hl (fun row hr => (WithTop.coe_lt_coe.mpr h1).trans_le (h0 row hr)) h2 h3]⟩

/-- Two units or more failed at `x`: then there is another beside the one that has the gap. -/
lemma otherExacts_some (ht : 1 < unitsFailedAt rows x) : x ∈ spacedAges rows ∧ ∃ row ∈ otherExacts rows x, row.seen = .exact x := by
  have hx : x ∈ spacedAges rows := by
    obtain ⟨row, hr⟩ : ∃ row, row ∈ exactsAt rows x := List.exists_mem_of_ne_nil _ fun e => by
      rw [unitsFailedAt, e] at ht
      simp at ht
      linarith
    obtain ⟨hm, hs⟩ := mem_exactsAt.mp hr
    exact mem_spacedAges.mpr ⟨row, hm, hs⟩
  refine ⟨hx, ?_⟩
  obtain ⟨row, hr⟩ : ∃ row, row ∈ otherExacts rows x := by
    refine List.exists_mem_of_ne_nil _ fun e => ?_
    classical
    obtain ⟨e1, e2⟩ := List.append_eq_nil_iff.mp e
    have h1 : ¬ 1 < (gapUnitAt rows x).n := fun h1 => by rw [ite_eq_left h1] at e1; simp at e1
    have hp := List.perm_cons_erase (mem_exactsAt.mpr (gapUnitAt_is hx).1)
    rw [unitsFailedAt, (hp.map WindowRow.n).sum_eq, List.map_cons, List.sum_cons, e2] at ht
    simp at ht
    exact h1 ht
  exact ⟨row, hr, (mem_otherExacts hx hr).1⟩

/-- A law with an offset before the first known age gives every window a chance. -/
lemma open_before (h : WindowData rows) {gamma alpha beta : ℝ} (hg : Before (asFamily rows) gamma) (ha : 0 < alpha) (hb : 0 < beta) : WindowsOpen rows gamma alpha beta := by
  intro row hr
  have hl := (h row hr).1
  rw [← windowAt_eq]
  refine (window_has_chance hl ha hb).1.mpr (((family_all (P := fun row => (gamma : WithTop ℝ) < row.known)).mp hg row hr).trans_le ?_)
  have k := hl.2
  unfold WindowRow.known
  cases e : row.seen with
  | exact x => rw [e] at k; exact k.2
  | range p q => rw [e] at k; exact k.2.2

/-- **Theorem 6a, part 3.** `e0` is the first known age: the least of the ages at which, and by which, a unit is known to have failed. Two units or more failed at it. Then the product of spacings has no
upper limit: for each number there is a Weibull with an offset before `e0`, and a shape below 1, whose log product is above it. It gives every window a chance. -/
theorem windowSpacings_no_limit (h : WindowData rows) {e0 : ℝ} (h0 : FirstKnown (asFamily rows) e0) (ht : 1 < unitsFailedAt rows e0) (c : ℝ) :
    ∃ gamma alpha beta, gamma < e0 ∧ 0 < alpha ∧ 0 < beta ∧ beta < 1 ∧ WindowsOpen rows gamma alpha beta ∧ 0 < windowSpacings rows gamma alpha beta ∧
      c < log (windowSpacings rows gamma alpha beta) := by
  obtain ⟨hx, row, hr, hs⟩ := otherExacts_some ht
  obtain ⟨g, a, b, h1, h2, h3, h4, h5⟩ := first_exact_no_limit (spacedRows_legal h)
    ((family_all (P := fun row => (e0 : WithTop ℝ) ≤ row.known)).mp ((spacedRows_first rows e0).mpr h0).1) ⟨row, mem_spacedRows.mpr (Or.inl ⟨e0, hx, Or.inr hr⟩), hs⟩ c
  have hg := (before_iff h0 g).mpr h1
  obtain ⟨k1, k2⟩ := windowSpacings_log h hg h2 h3
  exact ⟨g, a, b, h1, h2, h3, h4, open_before h hg h2 h3, k1, by rwa [k2]⟩

/-- **Theorem 6a, part 3.** So there is no best answer: no Weibull has a product of spacings at least as large as that of every other that gives every window a chance. -/
theorem windowSpacings_no_best (h : WindowData rows) {e0 : ℝ} (h0 : FirstKnown (asFamily rows) e0) (ht : 1 < unitsFailedAt rows e0) :
    ¬ ∃ gamma alpha beta, ∀ g a b, 0 < a → 0 < b → WindowsOpen rows g a b → windowSpacings rows g a b ≤ windowSpacings rows gamma alpha beta := by
  rintro ⟨gamma, alpha, beta, best⟩
  obtain ⟨g, a, b, -, ha, hb, -, hw, hp, hc⟩ := windowSpacings_no_limit h h0 ht (log (windowSpacings rows gamma alpha beta))
  exact absurd (log_le_log hp (best g a b ha hb hw)) (not_le.mpr hc)

/-! ## Examples -/

/-- One unit that came under observation at 1 and failed at 2. -/
def lateOne : List WindowRow := [⟨((1 : ℝ) : WithBot ℝ), .exact 2, ⊤, 1⟩]

lemma lateOne_data : WindowData lateOne ∧ FirstKnown (asFamily lateOne) 2 := by
  have h : WindowData lateOne := by
    intro row hr
    obtain rfl := List.mem_singleton.mp hr
    exact ⟨⟨one_pos, WithBot.coe_lt_coe.mpr one_lt_two, le_top⟩, fun _ => le_rfl⟩
  exact ⟨h, (family_all (P := fun row => ((2 : ℝ) : WithTop ℝ) ≤ row.known)).mpr fun row hr => by obtain rfl := List.mem_singleton.mp hr; exact le_rfl,
    (family_some (P := fun row => row.known = (2 : ℝ))).mpr ⟨_, List.mem_singleton.mpr rfl, rfl⟩⟩

/-- Its made-up rows: failed after 1 and by 2, and still running at 2, both from 1 on. -/
lemma lateOne_made : spacedRows lateOne = [⟨((1 : ℝ) : WithBot ℝ), .range (1 : ℝ) (2 : ℝ), ⊤, 1⟩, ⟨((1 : ℝ) : WithBot ℝ), .range (2 : ℝ) ⊤, ⊤, 1⟩] := by
  have e1 : spacedAges lateOne = {2} := by simp [spacedAges, exactAge, lateOne]
  have e2 : exactsAt lateOne 2 = lateOne := by simp [exactsAt, exactAge, lateOne]
  have e3 : gapUnitAt lateOne 2 = ⟨((1 : ℝ) : WithBot ℝ), .exact 2, ⊤, 1⟩ := by rw [gapUnitAt, e2, lateOne, List.argmin_singleton]; rfl
  have e4 : otherExacts lateOne 2 = [] := by rw [otherExacts, e2, e3]; simp [lateOne]
  have e5 : gapFrom lateOne 2 = ((1 : ℝ) : WithBot ℝ) := by rw [first_gap_start fun y hy => by rw [e1, Finset.mem_singleton] at hy; exact hy.ge, e3]
  have e6 : rangesOf lateOne = [] := by simp [rangesOf, exactAge, lateOne]
  simp [spacedRows, lastMade, gapMade, e1, e3, e4, e5, e6]

/-- Its product of spacings is the chance to fail by 2 for a unit that lived to 1, times the chance to live on. -/
lemma lateOne_product (gamma alpha beta : ℝ) : windowSpacings lateOne gamma alpha beta =
    failWithin gamma alpha beta (1 : ℝ) (2 : ℝ) / failWithin gamma alpha beta (1 : ℝ) ⊤ * (failWithin gamma alpha beta (2 : ℝ) ⊤ / failWithin gamma alpha beta (1 : ℝ) ⊤) := by
  rw [(windowSpacings_is_likelihood lateOne_data.1).2, likelihood_family, lateOne_made, List.map_cons, List.map_singleton, List.prod_cons, List.prod_singleton, factorOf_one, factorOf_one]

/-- The two chances add to 1, so the product is at most a quarter. -/
lemma lateOne_quarter {gamma alpha beta : ℝ} (hw : WindowsOpen lateOne gamma alpha beta) : windowSpacings lateOne gamma alpha beta ≤ 1 / 4 := by
  have h : 0 < failWithin gamma alpha beta (1 : ℝ) ⊤ := hw _ (List.mem_singleton.mpr rfl)
  have e : failWithin gamma alpha beta (1 : ℝ) (2 : ℝ) / failWithin gamma alpha beta (1 : ℝ) ⊤ + failWithin gamma alpha beta (2 : ℝ) ⊤ / failWithin gamma alpha beta (1 : ℝ) ⊤ = 1 := by
    rw [← add_div, div_eq_one_iff_eq h.ne']
    simp only [failWithin, failByStart, failByEnd]
    ring
  rw [lateOne_product]
  nlinarith [sq_nonneg (failWithin gamma alpha beta (1 : ℝ) (2 : ℝ) / failWithin gamma alpha beta (1 : ℝ) ⊤ - failWithin gamma alpha beta (2 : ℝ) ⊤ / failWithin gamma alpha beta (1 : ℝ) ⊤)]

/-- The conditions of part 2 can hold. One unit came under observation at 1 and failed at 2: its product is the chance to fail by 2 for a unit that lived to 1, times the chance to live on, so at most a
quarter. That is a ceiling for which one strip with one cell is settled (`settled_can_hold`), and the Weibull with the offset 1, the scale `1 / log 2` and the shape 1 is at it, so `ε` is 0. The package
keeps both made-up rows. -/
theorem spaced_ceiling_can_hold : ∃ (rows : List WindowRow) (strips : Set Strip) (m u e0 M gamma₀ alpha₀ beta₀ : ℝ), WindowData rows ∧ keptRows rows = spacedRows rows ∧ 0 < u ∧ e0 < m ∧
    FirstKnown (asFamily rows) e0 ∧ (∀ s ∈ Icc 0 (lastPlace m u e0), ∃ S ∈ strips, s ∈ Icc S.lo S.hi) ∧ (∀ S ∈ strips, S.Settled (asFamily (spacedRows rows)) m u e0 M) ∧
    0 < alpha₀ ∧ 1 ≤ beta₀ ∧ WindowsOpen rows gamma₀ alpha₀ beta₀ ∧ 0 < windowSpacings rows gamma₀ alpha₀ beta₀ ∧
    M - 0 ≤ log (windowSpacings rows gamma₀ alpha₀ beta₀) + exactCount (asFamily (spacedRows rows)) * log u := by
  obtain ⟨hd, h0⟩ := lateOne_data
  have l2 : 0 < log 2 := log_pos one_lt_two
  have f1 : failWithin 1 (1 / log 2) 1 (1 : ℝ) ⊤ = 1 := by simp [failWithin, failByStart, failByEnd, failBy]
  have f2 : failBy 1 (1 / log 2) 1 2 = 1 / 2 := by
    have e : max ((2 : ℝ) - 1) 0 / (1 / log 2) = log 2 := by rw [max_eq_left (by norm_num)]; field_simp; norm_num
    rw [failBy, e, rpow_one, exp_neg, exp_log two_pos]; norm_num
  have hw : WindowsOpen lateOne 1 (1 / log 2) 1 := fun row hr => by
    obtain rfl := List.mem_singleton.mp hr
    exact one_pos.trans_eq f1.symm
  have hp : windowSpacings lateOne 1 (1 / log 2) 1 = 1 / 4 := by
    have f3 : failBy 1 (1 / log 2) 1 1 = 0 := by simp [failBy]
    rw [lateOne_product, f1]
    simp only [failWithin, failByStart, failByEnd, f2, f3]
    norm_num
  refine ⟨lateOne, {⟨0, lastPlace 3 1 2, 1, {univ}⟩}, 3, 1, 2, log (1 / 4), 1, 1 / log 2, 1, hd, ?_, one_pos, by norm_num, h0, fun s hs => ⟨_, rfl, hs⟩, ?_, by positivity, le_rfl, hw,
    by rw [hp]; norm_num, by rw [hp]; simp⟩
  · have all : ∀ row ∈ spacedRows lateOne, row.Says := by
      rw [lateOne_made]
      intro row hr
      rcases List.mem_cons.mp hr with rfl | hr
      · simp [WindowRow.Says]
      · obtain rfl := List.mem_singleton.mp hr
        simp [WindowRow.Says]
    rw [keptRows]
    split_ifs
    · exact List.filter_eq_self.mpr fun row hr => by simpa using all row hr
    · rfl
  · rintro S rfl
    refine settled_can_hold one_pos (by norm_num) ((spacedRows_first lateOne 2).mpr h0) ?_
    rintro y ⟨gamma, alpha, beta, hg, ha, hb, rfl⟩
    have hg' : Before (asFamily lateOne) gamma := (before_iff h0 gamma).mpr ((before_iff ((spacedRows_first lateOne 2).mpr h0) gamma).mp hg)
    have hb' : 0 < beta := by linarith
    obtain ⟨k1, k2⟩ := windowSpacings_log hd hg' ha hb'
    rw [log_one, mul_zero, add_zero, ← k2]
    exact log_le_log k1 (lateOne_quarter (open_before hd hg' ha hb'))

/-- The conditions of part 3 can hold: two units that failed at 2, one watched from the start and one from 1 on. -/
theorem tied_first_can_hold : ∃ (rows : List WindowRow) (e0 : ℝ), WindowData rows ∧ FirstKnown (asFamily rows) e0 ∧ 1 < unitsFailedAt rows e0 := by
  refine ⟨[⟨⊥, .exact 2, ⊤, 1⟩, ⟨((1 : ℝ) : WithBot ℝ), .exact 2, ⊤, 1⟩], 2, ?_, ⟨?_, ?_⟩, ?_⟩
  · intro row hr
    rcases List.mem_cons.mp hr with rfl | hr
    · exact ⟨⟨one_pos, WithBot.bot_lt_coe _, le_top⟩, fun _ => le_rfl⟩
    · obtain rfl := List.mem_singleton.mp hr
      exact ⟨⟨one_pos, WithBot.coe_lt_coe.mpr one_lt_two, le_top⟩, fun _ => le_rfl⟩
  · refine (family_all (P := fun row => ((2 : ℝ) : WithTop ℝ) ≤ row.known)).mpr fun row hr => ?_
    rcases List.mem_cons.mp hr with rfl | hr
    · exact le_rfl
    · obtain rfl := List.mem_singleton.mp hr
      exact le_rfl
  · exact (family_some (P := fun row => row.known = (2 : ℝ))).mpr ⟨_, List.mem_cons_self, rfl⟩
  · simp [unitsFailedAt, exactsAt, exactAge]

end Surpyval.MeasureOffsetWindow
