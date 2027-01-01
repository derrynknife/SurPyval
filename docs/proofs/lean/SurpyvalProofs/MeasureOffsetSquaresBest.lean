import SurpyvalProofs.MeasureOffsetSquaresEdge
import SurpyvalProofs.MeasureOffsetSquaresFar

/-!
# A Weibull with an offset fitted by least squares: the fit in hand

Theorem 42 of `docs/proofs/other_measures.rst` (section "A Weibull with an offset"). The points, the box and its cells are those of `MeasureOffsetSquares.lean`, the numbers
of a cell those of `MeasureOffsetSquaresBend.lean`, and those of what is far out those of `MeasureOffsetSquaresFar.lean`. A member is a Weibull with an offset below `E`,
`(γ, α, β)` in `members E`.

* **The condition on `b0` and `b1`** is `AboveOutside`: `S > f` at every member whose `b` is outside. `above_by_the_pivot`: the square at the pivot alone can show it;
  `outside_by_numbers`: that, or Theorem 41a, at each of the two ends.
* **Part 1**, `offset_fit_by_cells`: where `S ≥ f` at every member in every cell, no member has a sum of squares below `f`, and one within `ε` of `f` is within `ε` of every other.
* **Part 2**, `offset_best_by_cells`: there is a best answer, where the cells that reach a side of the box have `S > f` and some member has at most `f`.
* **Part 3**, `offset_none_by_cells`: for every member there is a better member, where `f` is the `S` of a law of the side `s = 0` or `s = 1`, and each cell has `S > f`, or `S`
  rises with `s` at each of its members, or falls at each. `near_the_sides`: members come as near to `f` as one likes.
* **Part 4**, `slope_within`: how far the slope of `S*` in `s` is from that at the middle. `edge_slope`: the bound for the square of a point at `E`. `never_rises`: that of a point
  before `E` with `p i = 0`. What they are for: `rises_by_slope` and `falls_by_slope`, that `S` rises or falls with `s` at a member.
* **Part 5**, `better_than_at_E`: where a point at `E` has `p i > 0`, some member is better than any Weibull with the offset `E` and a shape below 1. `offset_best_near_E`: so in
  part 2 nothing is asked of the cells with shapes below 1 that reach no side but `s = 1`.
* **Theorems 40 to 42 together**, `settled_by_numbers`: the three conclusions, where all that is asked are inequalities between numbers worked out from the sides of the cells
  and the points (`LowByNumbers`, `HighByNumbers`, `CellNumber`, `RisesByNumbers`, `FallsByNumbers`). `settled_for_the_data`: the same of the data's own sum of squares, by a
  cover for the points taken together by their ages (Theorem 40, part 4).

All of it is about exact numbers. A bound on the rounding is not proven.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.MeasureOffsetSquares

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι] {κ : Type*} {E m : ℝ} {x u w p : ι → ℝ} {k : ι} {f b0 b1 : ℝ} {cell : κ → Cell}

/-! ## The cover -/

/-- The cells cover the box for `b` from `b0` to `b1`. Used is only that each member with such a `b` is in one of them: no cell is asked to hold the sides of the box. -/
def Covers (cell : κ → Cell) (b0 b1 : ℝ) : Prop := ∀ b l s, b ∈ Icc b0 b1 → 0 < l → 0 < s → s < 1 → ∃ j, (cell j).Has b l s

/-- Cells that cover the box with its sides, `[b0, b1] × [0, ∞) × [0, 1]`, do so. -/
theorem covers_of_box (H : ∀ b ∈ Icc b0 b1, ∀ l, 0 ≤ l → ∀ s ∈ Icc (0 : ℝ) 1, ∃ j, (cell j).Has b l s) : Covers cell b0 b1 :=
  fun b l s hb hl h0 h1 => H b hb l hl.le s ⟨h0.le, h1.le⟩

/-- **The condition on `b0` and `b1`**: `S > f` at every member whose `b` is outside `[b0, b1]`. -/
def AboveOutside (u w p : ι → ℝ) (k : ι) (f b0 b1 : ℝ) : Prop := ∀ b l s, 0 < l → 0 < s → s < 1 → b ∉ Icc b0 b1 → f < squaresAt u w p k b l s

/-- Outside `[b0, b1]` the square at the pivot alone is above `f`. -/
def PivotAbove (w p : ι → ℝ) (k : ι) (f b0 b1 : ℝ) : Prop := ∀ b, b ∉ Icc b0 b1 → f < w k * (G b - p k) ^ 2

/-- That is so if `p k` lies between `G b0` and `G b1`, and the square at the pivot is `f` or more for these two. -/
theorem pivot_above (hw : 0 < w k) (h0 : G b0 ≤ p k) (h1 : p k ≤ G b1) (f0 : f ≤ w k * (G b0 - p k) ^ 2) (f1 : f ≤ w k * (G b1 - p k) ^ 2) :
    PivotAbove w p k f b0 b1 := fun b hb => by
  rcases lt_or_ge b b0 with q | q
  · have := G_mono q
    exact f0.trans_lt (mul_lt_mul_of_pos_left (by nlinarith) hw)
  · have q : b1 < b := by by_contra n; exact hb ⟨q, not_lt.mp n⟩
    have := G_mono q
    exact f1.trans_lt (mul_lt_mul_of_pos_left (by nlinarith) hw)

/-- The cell reaches one of the sides `λ = 0`, `λ = ∞`, `s = 0` and `s = 1`. -/
def Cell.Reaches (C : Cell) : Prop := C.l0 ≤ 0 ∨ C.l1 = ⊤ ∨ C.s0 ≤ 0 ∨ 1 ≤ C.s1

/-- At each of its members `S` has the property `P`. -/
def Cell.AtMembers (C : Cell) (P : ℝ → ℝ → ℝ → Prop) : Prop := ∀ b l s, 0 < l → 0 < s → s < 1 → C.Has b l s → P b l s

/-- At `(b, λ, s)` `S` rises with `s`: it is lower at every slightly lower `s`. -/
def RisesAt (u w p : ι → ℝ) (k : ι) (b l s : ℝ) : Prop := ∀ᶠ r in 𝓝[<] s, squaresAt u w p k b l r < squaresAt u w p k b l s

/-- At `(b, λ, s)` `S` falls as `s` rises: it is lower at every slightly higher `s`. -/
def FallsAt (u w p : ι → ℝ) (k : ι) (b l s : ℝ) : Prop := ∀ᶠ r in 𝓝[>] s, squaresAt u w p k b l r < squaresAt u w p k b l s

lemma pivot_square (h : Shares u w p k) (b l : ℝ) {s : ℝ} (hs1 : s ≤ 1) : w k * (G b - p k) ^ 2 ≤ squaresAt u w p k b l s := by
  rw [← chance_level (b := b) (l := l) ((mul_le_of_le_one_left (h.nonneg k) hs1).trans_lt h.pivot)]
  exact Finset.single_le_sum (f := fun i => w i * (chance (u k) (u i) b l s - p i) ^ 2) (fun i _ => mul_nonneg (h.weight i).le (sq_nonneg _)) (Finset.mem_univ k)

/-- **The square at the pivot alone can show the condition.** -/
theorem above_by_the_pivot (h : Shares u w p k) (hout : PivotAbove w p k f b0 b1) : AboveOutside u w p k f b0 b1 := fun b l _ _ _ hs1 hb =>
  (hout b hb).trans_le (pivot_square h b l hs1.le)

/-- What can be worked out at the lower end `b0`, and shows that `S > f` below it: the square at the pivot is `f` or more there; or, for some `Λ`, both the number of Theorem
41a, part 1 (for `λ ≥ Λ`), and that of its part 2 with `B = -b0` (for `λ ≤ Λ`) are above `f`. -/
def LowByNumbers (u w p : ι → ℝ) (k : ι) (f b0 : ℝ) : Prop :=
  (G b0 ≤ p k ∧ f ≤ w k * (G b0 - p k) ^ 2) ∨ ∃ Λ t, SteepNumber u w p Λ t ∧ f < t ∧ f < ∑ i, w i * max 0 (p i - highFar (u k) (u i) Λ (-b0)) ^ 2

/-- The same at the upper end `b1`, with `B = b1`. -/
def HighByNumbers (u w p : ι → ℝ) (k : ι) (f b1 : ℝ) : Prop :=
  (p k ≤ G b1 ∧ f ≤ w k * (G b1 - p k) ^ 2) ∨ ∃ Λ t, SteepNumber u w p Λ t ∧ f < t ∧ f < ∑ i, w i * max 0 (lowFar (u k) (u i) Λ b1 - p i) ^ 2

/-- **The condition on `b0` and `b1`, by numbers**: by the square at the pivot, or by Theorem 41a, at each of the two ends. -/
theorem outside_by_numbers (h : Shares u w p k) (hlow : LowByNumbers u w p k f b0) (hhigh : HighByNumbers u w p k f b1) : AboveOutside u w p k f b0 b1 := by
  intro b l s hl h0 h1 hb
  rcases lt_or_ge b b0 with q | q
  · rcases hlow with ⟨a, c⟩ | ⟨Λ, t, ht, a, c⟩
    · have := G_mono q
      exact (c.trans_lt (mul_lt_mul_of_pos_left (by nlinarith) (h.weight k))).trans_le (pivot_square h b l h1.le)
    · rcases le_total Λ l with r | r
      · exact a.trans_le (steep_number_holds h ht hl.le r h0.le h1.le)
      · exact c.trans_le (squares_far_below h hl.le r h0.le h1.le (by linarith))
  · have q : b1 < b := by by_contra n; exact hb ⟨q, not_lt.mp n⟩
    rcases hhigh with ⟨a, c⟩ | ⟨Λ, t, ht, a, c⟩
    · have := G_mono q
      exact (c.trans_lt (mul_lt_mul_of_pos_left (by nlinarith) (h.weight k))).trans_le (pivot_square h b l h1.le)
    · rcases le_total Λ l with r | r
      · exact a.trans_le (steep_number_holds h ht hl.le r h0.le h1.le)
      · exact c.trans_le (squares_far_above h hl.le r h1.le q.le)

/-- What is so of the `S` of every Weibull with an offset below `E` is so at every member of the box, and the other way round. -/
lemma all_members (h : Points E m x w p k) (P : ℝ → Prop) :
    (∀ θ ∈ members E, P (squares x w p θ.1 θ.2.1 θ.2.2)) ↔ ∀ q ∈ box, P (squaresAt (fun i => share E m (x i)) w p k q.1 q.2.1 q.2.2) := by
  have B := (members_are_the_box h.start h.pivot).1
  constructor
  · intro H q hq
    obtain ⟨θ, hθ, rfl⟩ := B.surjOn hq
    rw [squares_over_the_box h hθ]; exact H θ hθ
  · intro H θ hθ
    rw [← squares_over_the_box h hθ]; exact H _ (B.mapsTo hθ)

/-- The same of "some". -/
lemma some_member (h : Points E m x w p k) (P : ℝ → Prop) :
    (∃ θ ∈ members E, P (squares x w p θ.1 θ.2.1 θ.2.2)) ↔ ∃ q ∈ box, P (squaresAt (fun i => share E m (x i)) w p k q.1 q.2.1 q.2.2) := by
  have := (all_members h fun t => ¬P t).not
  push Not at this; exact this

/-! ## Theorem 42, parts 1, 2, 3 and 5 -/

/-- **Theorem 42, part 1.** `S > f` at every member whose `b` is outside `[b0, b1]`, and the cells cover the box. If `S ≥ f` at every member in every cell, no Weibull with
an offset below `E` has a sum of squares below `f`, and one within `ε` of `f` is within `ε` of every other. -/
theorem offset_fit_by_cells (h : Points E m x w p k) (hout : AboveOutside (fun i => share E m (x i)) w p k f b0 b1) (cover : Covers cell b0 b1)
    (hf : ∀ j, (cell j).AtMembers fun b l s => f ≤ squaresAt (fun i => share E m (x i)) w p k b l s) :
    (∀ θ ∈ members E, f ≤ squares x w p θ.1 θ.2.1 θ.2.2) ∧
      ∀ ε, ∀ θ ∈ members E, squares x w p θ.1 θ.2.1 θ.2.2 ≤ f + ε → ∀ θ' ∈ members E, squares x w p θ.1 θ.2.1 θ.2.2 ≤ squares x w p θ'.1 θ'.2.1 θ'.2.2 + ε := by
  have all : ∀ θ ∈ members E, f ≤ squares x w p θ.1 θ.2.1 θ.2.2 := (all_members h (f ≤ ·)).mpr fun ⟨b, l, s⟩ ⟨hl, h0, h1⟩ => by
    by_cases hb : b ∈ Icc b0 b1
    · obtain ⟨j, hj⟩ := cover b l s hb hl h0 h1
      exact hf j b l s hl h0 h1 hj
    · exact (hout b l s hl h0 h1 hb).le
  exact ⟨all, fun ε θ _ hε θ' hθ' => by linarith [all θ' hθ']⟩

/-- **Theorem 42, part 5.** Let a point at `E` (`u i = 1`) have `p i > 0`. Then for each Weibull with the offset `E` and a shape below 1, a law of the side `s = 1` with
`0 < λ < 1`, there is a member with a lower `S`. -/
theorem better_than_at_E (h : Points E m x w p k) (lifted : ∃ i, x i = E ∧ 0 < p i) {α β : ℝ} (hα : 0 < α) (hβ : 0 < β) (hβ1 : β < 1) :
    ∃ θ ∈ members E, squares x w p θ.1 θ.2.1 θ.2.2 < squares x w p E α β := by
  have e : squares x w p E α β = squaresAt (fun i => share E m (x i)) w p k (β * log ((x k - E) / α)) β 1 :=
    Finset.sum_congr rfl fun i _ => by rw [(side_of_offset_E h.start h.pivot).2 α β hα hβ]
  obtain ⟨i, hi, hp⟩ := lifted
  obtain ⟨s, hs, h0, h1⟩ := ((lower_before_the_edge h.shares ⟨i, by rw [hi, share, div_self (sub_pos.mpr h.start).ne'], hp⟩ (β * log ((x k - E) / α)) hβ hβ1).and
    (Ioo_mem_nhdsLT one_pos)).exists
  rw [e]
  exact (some_member h (· < _)).mpr ⟨(_, _, s), ⟨hβ, h0, h1⟩, hs⟩

/-- The cells of part 5: `λ0 > 0`, `λ1 < 1` and `s0 > 0`. They reach no side but `s = 1`. -/
def Cell.NearE (C : Cell) : Prop := 0 < C.l0 ∧ C.l1 < 1 ∧ 0 < C.s0

/-- **Theorem 42, part 2, with what part 5 adds.** Let the cells be finitely many. Some member has an `S` of at most `f`. Every cell that reaches `λ = 0`, `λ = ∞`, `s = 0`
or `s = 1` has `S > f` at each of its members; or, where a point at `E` has `p i > 0`, it has `λ0 > 0`, `λ1 < 1` and `s0 > 0`. Then there is a best answer. -/
theorem offset_best_near_E [Finite κ] (h : Points E m x w p k) (hout : AboveOutside (fun i => share E m (x i)) w p k f b0 b1) (cover : Covers cell b0 b1)
    (hsome : ∃ θ ∈ members E, squares x w p θ.1 θ.2.1 θ.2.2 ≤ f)
    (hside : ∀ j, (cell j).Reaches → ((cell j).AtMembers fun b l s => f < squaresAt (fun i => share E m (x i)) w p k b l s) ∨
      (∃ i, x i = E ∧ 0 < p i) ∧ (cell j).NearE) :
    ∃ θ ∈ members E, ∀ θ' ∈ members E, squares x w p θ.1 θ.2.1 θ.2.2 ≤ squares x w p θ'.1 θ'.2.1 θ'.2.2 := by
  set S : ℝ × ℝ × ℝ → ℝ := fun q => squaresAt (fun i => share E m (x i)) w p k q.1 q.2.1 q.2.2 with hS
  -- the cells that reach no side, and those of part 5, together
  set J : Set κ := {j | ¬(cell j).Reaches ∨ (∃ i, x i = E ∧ 0 < p i) ∧ (cell j).NearE} with hJ
  have known : ∀ j ∈ J, 0 < (cell j).l0 ∧ (cell j).l1 ≠ ⊤ ∧ 0 < (cell j).s0 := by
    rintro j (hj | ⟨-, a, c, d⟩)
    · simp only [Cell.Reaches, not_or, not_le] at hj; exact ⟨hj.1, hj.2.1, hj.2.2.1⟩
    · exact ⟨a, c.ne_top, d⟩
  set K : Set (ℝ × ℝ × ℝ) := ⋃ j ∈ J, {q | (cell j).Has q.1 q.2.1 q.2.2 ∧ q.2.2 ≤ 1} with hK
  have inK : ∀ q ∈ box, S q ≤ f → q ∈ K := by
    rintro ⟨b, l, s⟩ ⟨hl, h0, h1⟩ hq
    have hb : b ∈ Icc b0 b1 := by by_contra hb; exact absurd hq (not_le.mpr (hout b l s hl h0 h1 hb))
    obtain ⟨j, hj⟩ := cover b l s hb hl h0 h1
    refine mem_iUnion₂.mpr ⟨j, ?_, hj, h1.le⟩
    by_cases r : (cell j).Reaches
    · exact Or.inr ((hside j r).resolve_left fun t => absurd hq (not_le.mpr (t b l s hl h0 h1 hj)))
    · exact Or.inl r
  have sub : ∀ q ∈ K, 0 < q.2.1 ∧ 0 < q.2.2 ∧ q.2.2 ≤ 1 := by
    intro q hq
    obtain ⟨j, hj, a, c⟩ := mem_iUnion₂.mp hq
    obtain ⟨d, -, e⟩ := known j hj
    exact ⟨d.trans_le a.2.1.1, e.trans_le a.2.2.1, c⟩
  have cK : IsCompact K := by
    refine (Set.toFinite _).isCompact_biUnion fun j hj => ?_
    have e : {q : ℝ × ℝ × ℝ | (cell j).Has q.1 q.2.1 q.2.2 ∧ q.2.2 ≤ 1} =
        Icc (cell j).b0 (cell j).b1 ×ˢ Icc (cell j).l0 (cell j).top ×ˢ Icc (cell j).s0 (min (cell j).s1 1) := by
      ext q
      simp only [Cell.Has, mem_ofPred_eq, mem_prod, mem_Icc, le_min_iff]
      rw [(cell j).top_eq (known j hj).2.1, WithTop.coe_le_coe]
      tauto
    rw [e]; exact isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc)
  obtain ⟨q0, hq0, hf0⟩ := (some_member h (· ≤ f)).mp hsome
  have cS : ContinuousOn S K := (squares_continuous h.shares).mono fun q hq => ⟨(sub q hq).1, (sub q hq).2.1.le, (sub q hq).2.2⟩
  obtain ⟨q1, hq1, hmin⟩ := cK.exists_isMinOn ⟨q0, inK q0 hq0 hf0⟩ cS
  have at1 : S q1 ≤ f := (hmin (inK q0 hq0 hf0)).trans hf0
  have best : ∀ q ∈ box, S q1 ≤ S q := fun q hq => by
    rcases le_or_gt (S q) f with c | c
    · exact hmin (inK q hq c)
    · exact at1.trans c.le
  -- a law of the side `s = 1` is not the lowest
  have inside : q1.2.2 < 1 := by
    refine lt_of_le_of_ne (sub q1 hq1).2.2 fun e1 => ?_
    obtain ⟨j, hj, a, -⟩ := mem_iUnion₂.mp hq1
    rcases hj with hj | ⟨⟨i, hi, hp⟩, -, c, -⟩
    · simp only [Cell.Reaches, not_or, not_le] at hj
      exact absurd (e1 ▸ a.2.2.2 : (1 : ℝ) ≤ (cell j).s1) (not_le.mpr hj.2.2.2)
    · have l1 : q1.2.1 < 1 := by exact_mod_cast a.2.1.2.trans_lt c
      obtain ⟨s, hs, h0, h1⟩ := ((lower_before_the_edge h.shares ⟨i, by rw [hi, share, div_self (sub_pos.mpr h.start).ne'], hp⟩ q1.1 (sub q1 hq1).1 l1).and
        (Ioo_mem_nhdsLT one_pos)).exists
      have t := best (q1.1, q1.2.1, s) ⟨(sub q1 hq1).1, h0, h1⟩
      simp only [hS] at t
      rw [e1] at t
      exact absurd t (not_le.mpr hs)
  refine (some_member h fun t => ∀ θ' ∈ members E, t ≤ squares x w p θ'.1 θ'.2.1 θ'.2.2).mpr ⟨q1, ⟨(sub q1 hq1).1, (sub q1 hq1).2.1, inside⟩, ?_⟩
  exact (all_members h (S q1 ≤ ·)).mpr best

/-- **Theorem 42, part 2.** Let the cells be finitely many. If some member has an `S` of at most `f`, and every cell that reaches `λ = 0`, `λ = ∞`, `s = 0` or `s = 1` has
`S > f` at each of its members, there is a best answer. -/
theorem offset_best_by_cells [Finite κ] (h : Points E m x w p k) (hout : AboveOutside (fun i => share E m (x i)) w p k f b0 b1) (cover : Covers cell b0 b1)
    (hsome : ∃ θ ∈ members E, squares x w p θ.1 θ.2.1 θ.2.2 ≤ f)
    (hside : ∀ j, (cell j).Reaches → (cell j).AtMembers fun b l s => f < squaresAt (fun i => share E m (x i)) w p k b l s) :
    ∃ θ ∈ members E, ∀ θ' ∈ members E, squares x w p θ.1 θ.2.1 θ.2.2 ≤ squares x w p θ'.1 θ'.2.1 θ'.2.2 :=
  offset_best_near_E h hout cover hsome fun j r => Or.inl (hside j r)

/-- The sum of squares of a Gumbel. -/
noncomputable def gumbelSquares (x w p : ι → ℝ) (μ σ : ℝ) : ℝ := ∑ i, w i * (gumbel μ σ (x i) - p i) ^ 2

/-- **Members come as near as one likes to the `S` of a law of a side**: a Gumbel (`s = 0`), or a Weibull with the offset `E` (`s = 1`). -/
theorem near_the_sides (h : Points E m x w p k) (hlaw : (∃ μ σ, 0 < σ ∧ f = gumbelSquares x w p μ σ) ∨ ∃ α β, 0 < α ∧ 0 < β ∧ f = squares x w p E α β) {a : ℝ}
    (ha : f < a) : ∃ θ ∈ members E, squares x w p θ.1 θ.2.1 θ.2.2 < a := by
  refine (some_member h (· < a)).mpr ?_
  rcases hlaw with ⟨μ, σ, hσ, rfl⟩ | ⟨α, β, hα, hβ, rfl⟩
  · have hl : 0 < (m - E) / σ := div_pos (sub_pos.mpr h.start) hσ
    have e : gumbelSquares x w p μ σ = squaresAt (fun i => share E m (x i)) w p k ((x k - μ) / σ) ((m - E) / σ) 0 :=
      Finset.sum_congr rfl fun i _ => by rw [(side_of_gumbels h.start).2 μ σ hσ]
    rw [e] at ha
    obtain ⟨s, hs, h0, h1⟩ := (((squares_to_the_sides h.shares _ hl).1.eventually (gt_mem_nhds ha)).and (Ioo_mem_nhdsGT one_pos)).exists
    exact ⟨(_, _, s), ⟨hl, h0, h1⟩, hs⟩
  · have e : squares x w p E α β = squaresAt (fun i => share E m (x i)) w p k (β * log ((x k - E) / α)) β 1 :=
      Finset.sum_congr rfl fun i _ => by rw [(side_of_offset_E h.start h.pivot).2 α β hα hβ]
    rw [e] at ha
    obtain ⟨s, hs, h0, h1⟩ := (((squares_to_the_sides h.shares _ hβ).2.eventually (gt_mem_nhds ha)).and (Ioo_mem_nhdsLT one_pos)).exists
    exact ⟨(_, _, s), ⟨hβ, h0, h1⟩, hs⟩

/-- **Theorem 42, part 3.** Let `f` be the `S` of a law of the side `s = 0`, a Gumbel, or `s = 1`, a Weibull with the offset `E`. Let each cell be of one of two kinds:
`S > f` at each of its members; or at each of its members `S` rises with `s`, or at each it falls. Then for every member there is a better member. (The better one can lie
outside the cell.) -/
theorem offset_none_by_cells (h : Points E m x w p k) (hout : AboveOutside (fun i => share E m (x i)) w p k f b0 b1) (cover : Covers cell b0 b1)
    (hlaw : (∃ μ σ, 0 < σ ∧ f = gumbelSquares x w p μ σ) ∨ ∃ α β, 0 < α ∧ 0 < β ∧ f = squares x w p E α β)
    (hkind : ∀ j, ((cell j).AtMembers fun b l s => f < squaresAt (fun i => share E m (x i)) w p k b l s) ∨
      (cell j).AtMembers (RisesAt (fun i => share E m (x i)) w p k) ∨ (cell j).AtMembers (FallsAt (fun i => share E m (x i)) w p k)) :
    ∀ θ ∈ members E, ∃ θ' ∈ members E, squares x w p θ'.1 θ'.2.1 θ'.2.2 < squares x w p θ.1 θ.2.1 θ.2.2 := by
  refine (all_members h fun t => ∃ θ' ∈ members E, squares x w p θ'.1 θ'.2.1 θ'.2.2 < t).mpr ?_
  rintro ⟨b, l, s⟩ ⟨hl, h0, h1⟩
  simp only at hl h0 h1
  by_cases hb : b ∈ Icc b0 b1
  · obtain ⟨j, hj⟩ := cover b l s hb hl h0 h1
    rcases hkind j with q | q | q
    · exact near_the_sides h hlaw (q b l s hl h0 h1 hj)
    · obtain ⟨r, hr, r0, r1⟩ := ((q b l s hl h0 h1 hj).and (Ioo_mem_nhdsLT h0)).exists
      exact (some_member h (· < _)).mpr ⟨(b, l, r), ⟨hl, r0, r1.trans h1⟩, hr⟩
    · obtain ⟨r, hr, r0, r1⟩ := ((q b l s hl h0 h1 hj).and (Ioo_mem_nhdsGT h1)).exists
      exact (some_member h (· < _)).mpr ⟨(b, l, r), ⟨hl, h0.trans r0, r1⟩, hr⟩
  · exact near_the_sides h hlaw (hout b l s hl h0 h1 hb)

/-! ## Theorem 42, part 4: the slope in `s` -/

section Slope

variable {b l s : ℝ} {C : Cell}

/-- **Theorem 42, part 4, the first bound.** Over a cell with finite sides and the middle `c` the slope of `S*` in `s` is within `Σ B l d l` of that at `c`: `d l` are half
the sides, and `B l` is at least the largest size of the second derivative by `s` and the `l`-th. (So for the slopes in `b` and `λ`, `j = 0` and `1`; that in `s` is
`j = 2`.) -/
theorem slope_within (h : Shares u w p k) (hC : C.InBox) (hL : C.l1 ≠ ⊤) (j : Fin 3) {B : Fin 3 → ℝ}
    (hB : ∀ b l s, C.Has b l s → ∀ j', |bendAt u w p k (free u C) b l s j j'| ≤ B j') (hq : C.Has b l s) :
    |slopeAt u w p k (free u C) b l s j - slopeAt u w p k (free u C) (C.mid 0) (C.mid 1) (C.mid 2) j| ≤ ∑ j', B j' * C.half j' := by
  obtain ⟨⟨b0, b1⟩, ⟨l0, l1⟩, s0, s1⟩ := hq
  rw [C.top_eq hL] at l1
  have l1 := WithTop.coe_le_coe.mp l1
  have m0 : C.mid 0 = (C.b0 + C.b1) / 2 := rfl
  have m1 : C.mid 1 = (C.l0 + C.top) / 2 := rfl
  have m2 : C.mid 2 = (C.s0 + C.s1) / 2 := rfl
  have h0 : C.half 0 = (C.b1 - C.b0) / 2 := rfl
  have h1 : C.half 1 = (C.top - C.l0) / 2 := rfl
  have h2 : C.half 2 = (C.s1 - C.s0) / 2 := rfl
  set y : Fin 3 → ℝ := ![b - C.mid 0, l - C.mid 1, s - C.mid 2] with hy
  have y0 : y 0 = b - C.mid 0 := rfl
  have y1 : y 1 = l - C.mid 1 := rfl
  have y2 : y 2 = s - C.mid 2 := rfl
  have size : ∀ j, |y j| ≤ C.half j := fun j => by
    fin_cases j
    · change |b - C.mid 0| ≤ C.half 0; rw [m0, h0, abs_le]; constructor <;> linarith
    · change |l - C.mid 1| ≤ C.half 1; rw [m1, h1, abs_le]; constructor <;> linarith
    · change |s - C.mid 2| ≤ C.half 2; rw [m2, h2, abs_le]; constructor <;> linarith
  have inside : ∀ t ∈ Icc (0 : ℝ) 1, C.Has (C.mid 0 + t * y 0) (C.mid 1 + t * y 1) (C.mid 2 + t * y 2) := fun t ht => by
    have cv : ∀ {lo hi c x : ℝ}, c ∈ Icc lo hi → x ∈ Icc lo hi → c + t * (x - c) ∈ Icc lo hi := fun {lo hi c x} hc hx => by
      have := (convex_Icc lo hi).add_smul_sub_mem hc hx ht
      simpa using this
    have j0 := cv (lo := C.b0) (hi := C.b1) (c := C.mid 0) (x := b) ⟨by rw [m0]; linarith, by rw [m0]; linarith⟩ ⟨b0, b1⟩
    have j1 := cv (lo := C.l0) (hi := C.top) (c := C.mid 1) (x := l) ⟨by rw [m1]; linarith, by rw [m1]; linarith⟩ ⟨l0, l1⟩
    have j2 := cv (lo := C.s0) (hi := C.s1) (c := C.mid 2) (x := s) ⟨by rw [m2]; linarith, by rw [m2]; linarith⟩ ⟨s0, s1⟩
    rw [y0, y1, y2]
    exact ⟨j0, ⟨j1.1, by rw [C.top_eq hL]; exact WithTop.coe_le_coe.mpr j1.2⟩, j2⟩
  have d : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t => slopeAt u w p k (free u C) (C.mid 0 + t * y 0) (C.mid 1 + t * y 1) (C.mid 2 + t * y 2) j)
      (∑ j', bendAt u w p k (free u C) (C.mid 0 + t * y 0) (C.mid 1 + t * y 1) (C.mid 2 + t * y 2) j j' * y j') t := fun t ht => by
    have i2 := (inside t ht).2.2.2
    exact (slopes_and_bends ((mul_le_of_le_one_left (h.nonneg k) (i2.trans hC.s1)).trans_lt h.pivot) fun i hi =>
      (mul_le_mul_of_nonneg_right i2 (h.nonneg i)).trans_lt (mem_free.mp hi)).2 j
  have bound : ∀ t ∈ Icc (0 : ℝ) 1, ‖∑ j', bendAt u w p k (free u C) (C.mid 0 + t * y 0) (C.mid 1 + t * y 1) (C.mid 2 + t * y 2) j j' * y j'‖ ≤ ∑ j', B j' * C.half j' :=
    fun t ht => by
      rw [norm_eq_abs]
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j' _ => ?_)
      rw [abs_mul]
      have b := hB _ _ _ (inside t ht) j'
      exact mul_le_mul b (size j') (abs_nonneg _) ((abs_nonneg _).trans b)
  have k := (convex_Icc (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le (fun t ht => (d t ht).hasDerivWithinAt) bound (left_mem_Icc.mpr zero_le_one)
    (right_mem_Icc.mpr zero_le_one)
  simp only [one_mul, zero_mul, add_zero, y0, y1, y2, add_sub_cancel, sub_zero, norm_one, mul_one, norm_eq_abs] at k
  exact k

/-- The bound of part 4 for the slope in `s` of the square of a point with `u = 1`: `2 w p λ1 exp b1 (1 - s0) ^ (λ0 - 1) / (s0 (1 - v) ^ λ0)`. -/
noncomputable def edgeSlope (w p v : ℝ) (C : Cell) : ℝ := 2 * w * p * C.top * exp C.b1 * ((1 - C.s0) ^ (C.l0 - 1) / (C.s0 * (1 - v) ^ C.l0))

/-- **Theorem 42, part 4, the second bound**: with `s0 > 0` and `λ0 ≥ 1` the square of a point with `u = 1` has, at each member in the cell, a slope in `s` of at most
`edgeSlope`. (The page asks for it in a cell with `s1 = 1`; it holds in any.) -/
theorem edge_slope {v w p : ℝ} (hv : 0 ≤ v) (hv1 : v < 1) (hw : 0 < w) (hp : 0 ≤ p) (hL : C.l1 ≠ ⊤) (s0 : 0 < C.s0) (l0 : 1 ≤ C.l0) (hq : C.Has b l s) (hs : s < 1) :
    ∃ d, HasDerivAt (fun s => w * (chance v 1 b l s - p) ^ 2) d s ∧ d ≤ edgeSlope w p v C := by
  obtain ⟨⟨-, b1⟩, ⟨l0', l1⟩, s0', -⟩ := hq
  rw [C.top_eq hL] at l1
  have l1 := WithTop.coe_le_coe.mp l1
  have hs0 := s0.trans_le s0'
  have hl : 0 < l := by linarith
  have pv : s * v < 1 := (mul_le_of_le_one_left hv hs.le).trans_lt hv1
  have pu : s * 1 < 1 := by linarith
  have q1 : 0 < 1 - s := by linarith
  have q2 : 0 < 1 - v := by linarith
  have q3 : 1 - v ≤ 1 - s * v := by linarith [mul_le_of_le_one_left hv hs.le]
  refine ⟨_, (((square_line (p := p) (((N_slope pv pu).const_mul l).const_sub b)).1.const_mul w).congr_of_eventuallyEq ?_), ?_⟩
  · filter_upwards [Iio_mem_nhds hs] with r hr
    rw [chance_in (by simpa using hr)]
  set z := b - l * N v 1 s with hz
  have n1 : 0 < N1 v 1 s := by have := (power_rises 1 hv hv1 pu pu).1; simpa [N1] using this
  -- `N' ≤ 1 / (s (1 - s))`
  have n2 : N1 v 1 s ≤ 1 / (s * (1 - s)) := by
    have n0 : 0 < N v 1 s := by have := (power_rises 0 hv hv1 pu pu).1; simpa [N] using this
    have n3 : 0 ≤ v / (1 - s * v) := div_nonneg hv (by linarith)
    rw [N1_closed hs0.ne' pv pu, one_div_mul_eq_div, mul_one, div_le_div_iff₀ hs0 (mul_pos hs0 q1)]
    have e : 1 / (1 - s) * (s * (1 - s)) = s := by field_simp
    have := mul_nonneg (add_nonneg n3 n0.le) (mul_pos hs0 q1).le
    linarith
  -- `exp z ≤ exp b1 (1 - s) ^ λ0 / (1 - v) ^ λ0`
  have ez : exp z ≤ exp C.b1 * ((1 - s) ^ C.l0 / (1 - v) ^ C.l0) := by
    rw [hz, exp_z hs0 pv pu, mul_one]
    refine mul_le_mul (exp_le_exp.mpr b1) ?_ (rpow_nonneg (div_nonneg q1.le (by linarith)) _) (exp_pos _).le
    have ex : C.l0 ≤ l / s := l0'.trans ((le_div_iff₀ hs0).mpr (mul_le_of_le_one_right hl.le hs.le))
    refine (rpow_le_rpow_of_exponent_ge (div_pos q1 (by linarith)) ((div_le_one (by linarith)).mpr (by linarith [mul_le_of_le_one_right hs0.le hv1.le])) ex).trans ?_
    rw [← div_rpow q1.le q2.le]
    exact rpow_le_rpow (div_nonneg q1.le (by linarith)) (div_le_div_of_nonneg_left q1.le q2 q3) (by linarith)
  have gz : g z ≤ exp z := exp_le_exp.mpr (by linarith [exp_pos z])
  have Gz := (G_pos z).le
  have gp := (g_pos z).le
  have ln := mul_pos hl n1
  calc w * (2 * (pull p z * -(l * N1 v 1 s))) = 2 * w * ((p - G z) * g z * (l * N1 v 1 s)) := by rw [pull]; ring
    _ ≤ 2 * w * (p * (exp C.b1 * ((1 - s) ^ C.l0 / (1 - v) ^ C.l0)) * (C.top * (1 / (s * (1 - s))))) := by
        refine mul_le_mul_of_nonneg_left (mul_le_mul ?_ (mul_le_mul l1 n2 n1.le (hl.le.trans l1)) ln.le ?_) (by positivity)
        · exact (mul_le_mul_of_nonneg_right (by linarith) gp).trans (mul_le_mul_of_nonneg_left (gz.trans ez) hp)
        · exact mul_nonneg hp ((exp_pos z).le.trans ez)
    _ = 2 * w * p * C.top * exp C.b1 * ((1 - s) ^ (C.l0 - 1) / (s * (1 - v) ^ C.l0)) := by
        rw [rpow_sub_one q1.ne']
        have := (rpow_pos_of_pos q2 C.l0).ne'
        field_simp
    _ ≤ edgeSlope w p v C := by
        refine mul_le_mul_of_nonneg_left ?_ (by have := hl.le.trans l1; positivity)
        refine div_le_div₀ (rpow_nonneg (by linarith) _) (rpow_le_rpow q1.le (by linarith) (by linarith)) (mul_pos s0 (rpow_pos_of_pos q2 _)) ?_
        exact mul_le_mul_of_nonneg_right s0' (rpow_nonneg q2.le _)

/-- **Theorem 42, part 4, the last sentence**: the square of a point with `u > 1` and `p = 0` never rises with `s`. (So for every point with `u > v`.) -/
theorem never_rises {v u w : ℝ} (hv : 0 ≤ v) (h : v < u) (hw : 0 < w) (b : ℝ) {l s r : ℝ} (hl : 0 ≤ l) (hsr : s ≤ r) :
    w * (chance v u b l r - 0) ^ 2 ≤ w * (chance v u b l s - 0) ^ 2 := by
  rw [sub_zero, sub_zero]
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ chance_from_zero (chance_falls_above hv h hl le_rfl hsr).1 2) hw.le

/-! ## What the numbers of a cell settle -/

/-- A cell in which `S` rises with `s`, by its numbers: its sides are finite, the offset reaches no point in it, and the slope of `S*` in `s` at the middle is above
`Σ B l d l`, with the `B l` of Theorem 41, part 1 (`bendRange`). -/
structure RisesByNumbers (u w p : ι → ℝ) (k : ι) (C : Cell) : Prop where
  finite : C.l1 ≠ ⊤
  reached : ∀ i, C.s1 * u i < 1
  slope : ∑ j, (bendRange u w p k (free u C) C 2 j).size * C.half j < slopeAt u w p k (free u C) (C.mid 0) (C.mid 1) (C.mid 2) 2

/-- A cell in which `S` falls as `s` rises, by its numbers: its sides are finite, each point that the offset can reach in it has the chance `p i = 0`, or is at `E` (`u i = 1`)
where `s0 > 0` and `λ0 ≥ 1`, and the slope of `S*` in `s` at the middle, `Σ B l d l` and the bounds `edgeSlope` of these points add up to less than 0. (`edgeSlope` is 0 for
a point with `p i = 0`.) -/
structure FallsByNumbers (u w p : ι → ℝ) (k : ι) (C : Cell) : Prop where
  finite : C.l1 ≠ ⊤
  reached : ∀ i, 1 ≤ C.s1 * u i → p i = 0 ∨ u i = 1 ∧ 0 < C.s0 ∧ 1 ≤ C.l0
  slope : slopeAt u w p k (free u C) (C.mid 0) (C.mid 1) (C.mid 2) 2 + ∑ j, (bendRange u w p k (free u C) C 2 j).size * C.half j +
    ∑ i ∈ cut u C, edgeSlope (w i) (p i) (u k) C < 0

lemma slope_by_s {J : Finset ι} (hv : s * u k < 1) (hu : ∀ i ∈ J, s * u i < 1) :
    HasDerivAt (fun r => squaresOn u w p k J b l r) (slopeAt u w p k J b l s 2) s := by
  have d := (slopes_and_bends (b := b) (l := l) (s := 0) (y := ![0, 0, 1]) (t := s) (w := w) (p := p) (J := J) (k := k) (u := u) (by simpa using hv)
    (by simpa using hu)).1
  simpa [Fin.sum_univ_three] using d

lemma lower_after {F : ℝ → ℝ} {d : ℝ} (hd : HasDerivAt F d s) (h : d < 0) : ∀ᶠ r in 𝓝[>] s, F r < F s := by
  have sub : Ioi s ⊆ {s}ᶜ := by intro r hr; exact ne_of_gt (mem_Ioi.mp hr)
  have k := ((hasDerivAt_iff_tendsto_slope.mp hd).mono_left (nhdsWithin_mono s sub)).eventually (gt_mem_nhds h)
  filter_upwards [k, self_mem_nhdsWithin] with r hr h0
  have h0 : 0 < r - s := sub_pos.mpr h0
  rw [slope_def_field, div_lt_iff₀ h0, zero_mul] at hr
  linarith

lemma lower_before {F : ℝ → ℝ} {d : ℝ} (hd : HasDerivAt F d s) (h : 0 < d) : ∀ᶠ r in 𝓝[<] s, F r < F s := by
  have sub : Iio s ⊆ {s}ᶜ := by intro r hr; exact ne_of_lt (mem_Iio.mp hr)
  have k := ((hasDerivAt_iff_tendsto_slope.mp hd).mono_left (nhdsWithin_mono s sub)).eventually (lt_mem_nhds h)
  filter_upwards [k, self_mem_nhdsWithin] with r hr h0
  have h0 : r - s < 0 := sub_neg.mpr h0
  rw [slope_def_field, lt_div_iff_of_neg h0, zero_mul] at hr
  linarith

lemma slope_by_numbers (h : Shares u w p k) (hC : C.InBox) (hL : C.l1 ≠ ⊤) (hq : C.Has b l s) :
    |slopeAt u w p k (free u C) b l s 2 - slopeAt u w p k (free u C) (C.mid 0) (C.mid 1) (C.mid 2) 2| ≤ ∑ j, (bendRange u w p k (free u C) C 2 j).size * C.half j :=
  slope_within h hC hL 2 (fun _ _ _ hq j => Range.size_holds (bends_between h hC hL (fun _ hi => mem_free.mp hi) hq 2 j)) hq

/-- **The slope shows that `S` rises with `s`** at a member of a cell in which the offset reaches no point: that of `S*` in `s` is above 0 there. -/
theorem rises_by_slope (h : Shares u w p k) (reached : ∀ i, C.s1 * u i < 1) (h1 : s < 1) (hq : C.Has b l s) (slope : 0 < slopeAt u w p k (free u C) b l s 2) :
    RisesAt u w p k b l s := by
  have all : free u C = Finset.univ := Finset.filter_true_of_mem fun i _ => reached i
  have d := slope_by_s (w := w) (p := p) (k := k) (J := free u C) (b := b) (l := l) ((mul_le_of_le_one_left (h.nonneg k) h1.le).trans_lt h.pivot)
    fun i hi => (mul_le_mul_of_nonneg_right hq.2.2.2 (h.nonneg i)).trans_lt (mem_free.mp hi)
  have k := lower_before d slope
  rw [all] at k
  exact k

/-- **The slope shows that `S` falls as `s` rises** at a member of a cell with finite sides: each point that the offset can reach in the cell has the chance `p i = 0`, or is
at `E` (`u i = 1`) where `s0 > 0` and `λ0 ≥ 1`, and the slope of `S*` in `s` there and the bounds `edgeSlope` of these points add up to less than 0. (`edgeSlope` is 0 for a
point with `p i = 0`.) -/
theorem falls_by_slope (h : Shares u w p k) (hC : C.InBox) (hL : C.l1 ≠ ⊤) (reached : ∀ i, 1 ≤ C.s1 * u i → p i = 0 ∨ u i = 1 ∧ 0 < C.s0 ∧ 1 ≤ C.l0) (hl : 0 < l)
    (h1 : s < 1) (hq : C.Has b l s) (slope : slopeAt u w p k (free u C) b l s 2 + ∑ i ∈ cut u C, edgeSlope (w i) (p i) (u k) C < 0) : FallsAt u w p k b l s := by
  have d := slope_by_s (w := w) (p := p) (k := k) (J := free u C) (b := b) (l := l) ((mul_le_of_le_one_left (h.nonneg k) h1.le).trans_lt h.pivot)
    fun i hi => (mul_le_mul_of_nonneg_right hq.2.2.2 (h.nonneg i)).trans_lt (mem_free.mp hi)
  -- the points the offset can reach lie at `E` or before it
  have past : ∀ i ∈ cut u C, u k < u i := fun i hi => by
    have := (mem_cut.mp hi).trans (mul_le_of_le_one_left (h.nonneg i) hC.s1)
    linarith [h.pivot]
  -- at each of them the square is below one with the slope `edgeSlope` or less
  have each : ∀ i ∈ cut u C, ∃ (F : ℝ → ℝ) (d : ℝ), HasDerivAt F d s ∧ d ≤ edgeSlope (w i) (p i) (u k) C ∧
      ∀ r, s < r → w i * (chance (u k) (u i) b l r - p i) ^ 2 - w i * (chance (u k) (u i) b l s - p i) ^ 2 ≤ F r - F s := fun i hi => by
    rcases reached i (mem_cut.mp hi) with p0 | ⟨u1, s0, l0⟩
    · refine ⟨fun _ => 0, 0, hasDerivAt_const _ _, by simp [edgeSlope, p0], fun r hr => ?_⟩
      rw [p0]
      have := never_rises (h.nonneg k) (past i hi) (h.weight i) b hl.le hr.le
      linarith
    · obtain ⟨d, hd, hd'⟩ := edge_slope (b := b) (l := l) (h.nonneg k) h.pivot (h.weight i) (h.chance i).1 hL s0 l0 hq h1
      exact ⟨_, d, hd, hd', fun r _ => by rw [u1]⟩
  choose! F d' dF dle diff using each
  have D := d.add (HasDerivAt.fun_sum fun i hi => dF i hi)
  have lt := lower_after D (by have := Finset.sum_le_sum dle; linarith)
  filter_upwards [lt, self_mem_nhdsWithin] with r hr h0
  have h0 : s < r := h0
  have t := Finset.sum_le_sum fun i hi => diff i hi r h0
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib] at t
  rw [squares_split (C := C), squares_split (C := C) (s := s)]
  simp only [Pi.add_apply] at hr
  simp only [squaresOn] at hr ⊢
  linarith

/-- **The numbers show that `S` rises with `s`** at each member in the cell. -/
theorem rises_by_numbers (h : Shares u w p k) (hC : C.InBox) (hR : RisesByNumbers u w p k C) : C.AtMembers (RisesAt u w p k) := fun b l s _ _ h1 hq => by
  have a := (abs_le.mp (slope_by_numbers h hC hR.finite hq)).1
  have b' := hR.slope
  exact rises_by_slope h hR.reached h1 hq (by linarith)

/-- **The numbers show that `S` falls as `s` rises** at each member in the cell. -/
theorem falls_by_numbers (h : Shares u w p k) (hC : C.InBox) (hF : FallsByNumbers u w p k C) : C.AtMembers (FallsAt u w p k) := fun b l s hl _ h1 hq => by
  have a := (abs_le.mp (slope_by_numbers h hC hF.finite hq)).2
  have b' := hF.slope
  exact falls_by_slope h hC hF.finite hF.reached hl h1 hq (by linarith)

/-- The numbers that can be worked out for a cell and that `S` is not below in it: the sum by the corners (Theorem 40, part 3), and, with finite sides, that by the
parabola (Theorem 41), for any `μ` with which the matrix has no eigenvalue below 0 and any `e`; and, for any `Λ` up to `λ0`, that of steep laws (Theorem 41a, part 1), which
is there for the cells from `Λ` to infinity. -/
inductive CellNumber (u w p : ι → ℝ) (k : ι) (C : Cell) : ℝ → Prop
  | corners : CellNumber u w p k C (cornerSum u w p k C Finset.univ)
  | parabola {μ : ℝ} (e : Fin 3 → ℝ) (hL : C.l1 ≠ ⊤) (hμ : 0 ≤ μ) (hT : (lowered (bendMid u w p k C) (bendWidth u w p k C) μ).PosSemidef) :
      CellNumber u w p k C (cornerSum u w p k C (cut u C) + parabolaFloor (squaresOn u w p k (free u C) (C.mid 0) (C.mid 1) (C.mid 2))
        (fun j => C.half j * slopeAt u w p k (free u C) (C.mid 0) (C.mid 1) (C.mid 2) j) (lowered (bendMid u w p k C) (bendWidth u w p k C) μ) μ e)
  | steep {Λ t : ℝ} (ht : SteepNumber u w p Λ t) (hΛ : Λ ≤ C.l0) : CellNumber u w p k C t

theorem cell_number_holds {n : ℝ} (h : Shares u w p k) (hC : C.InBox) (hn : CellNumber u w p k C n) (hq : C.Has b l s) : n ≤ squaresAt u w p k b l s := by
  cases hn with
  | corners => exact corners_bound h hC hq
  | parabola e hL hμ hT => exact parabola_by_numbers h hC hL hμ hT e hq
  | steep ht hΛ => exact steep_number_holds h ht (hC.l0.trans hq.2.1.1) (hΛ.trans hq.2.1.1) (hC.s0.trans hq.2.2.1) (hq.2.2.2.trans hC.s1)

end Slope

/-- **Theorems 40 to 42 together.** Finitely many cells cover the box for `b` from `b0` to `b1`. All that is asked of them and of the two ends are inequalities between numbers
worked out from the sides of the cells and the points.

1. If each cell has a number of `f` or more, no Weibull with an offset below `E` has a sum of squares below `f`, and one within `ε` of `f` is within `ε` of every other.
2. If some member has an `S` of at most `f`, and each cell that reaches a side of the box has a number above `f`, or is one of those of part 5, there is a best answer.
3. If `f` is the `S` of a law of the side `s = 0` or `s = 1`, and each cell has a number above `f`, or numbers that show `S` to rise with `s`, or to fall, then for every
   member there is a better one. -/
theorem settled_by_numbers [Finite κ] (h : Points E m x w p k) (hu : u = fun i => share E m (x i)) (hC : ∀ j, (cell j).InBox) (cover : Covers cell b0 b1)
    (hlow : LowByNumbers u w p k f b0) (hhigh : HighByNumbers u w p k f b1) :
    ((∀ j, ∃ n, CellNumber u w p k (cell j) n ∧ f ≤ n) → (∀ θ ∈ members E, f ≤ squares x w p θ.1 θ.2.1 θ.2.2) ∧
      ∀ ε, ∀ θ ∈ members E, squares x w p θ.1 θ.2.1 θ.2.2 ≤ f + ε → ∀ θ' ∈ members E, squares x w p θ.1 θ.2.1 θ.2.2 ≤ squares x w p θ'.1 θ'.2.1 θ'.2.2 + ε) ∧
    ((∃ θ ∈ members E, squares x w p θ.1 θ.2.1 θ.2.2 ≤ f) →
      (∀ j, (cell j).Reaches → (∃ n, CellNumber u w p k (cell j) n ∧ f < n) ∨ (∃ i, x i = E ∧ 0 < p i) ∧ (cell j).NearE) →
      ∃ θ ∈ members E, ∀ θ' ∈ members E, squares x w p θ.1 θ.2.1 θ.2.2 ≤ squares x w p θ'.1 θ'.2.1 θ'.2.2) ∧
    (((∃ μ σ, 0 < σ ∧ f = gumbelSquares x w p μ σ) ∨ ∃ α β, 0 < α ∧ 0 < β ∧ f = squares x w p E α β) →
      (∀ j, (∃ n, CellNumber u w p k (cell j) n ∧ f < n) ∨ RisesByNumbers u w p k (cell j) ∨ FallsByNumbers u w p k (cell j)) →
      ∀ θ ∈ members E, ∃ θ' ∈ members E, squares x w p θ'.1 θ'.2.1 θ'.2.2 < squares x w p θ.1 θ.2.1 θ.2.2) := by
  subst hu
  have sh := h.shares
  have hout := outside_by_numbers sh hlow hhigh
  have above : ∀ j, (∃ n, CellNumber (fun i => share E m (x i)) w p k (cell j) n ∧ f < n) →
      (cell j).AtMembers fun b l s => f < squaresAt (fun i => share E m (x i)) w p k b l s :=
    fun j ⟨n, hn, lt⟩ b l s _ _ _ hq => lt.trans_le (cell_number_holds sh (hC j) hn hq)
  refine ⟨fun H => offset_fit_by_cells h hout cover fun j b l s _ _ _ hq => ?_, fun hs H => offset_best_near_E h hout cover hs fun j r => (H j r).imp_left (above j),
    fun hl H => offset_none_by_cells h hout cover hl fun j => ?_⟩
  · obtain ⟨n, hn, le⟩ := H j
    exact le.trans (cell_number_holds sh (hC j) hn hq)
  · exact (H j).imp (above j) (Or.imp (rises_by_numbers sh (hC j)) (falls_by_numbers sh (hC j)))

variable {δ : Type*} [Fintype δ] [DecidableEq ι] {y a q : δ → ℝ} {k' : δ} {of : δ → ι} {rest : ℝ}

/-- **The same of the data's own sum of squares.** The data are the ages `y j`, with the weights `a j` and the chances `q j`, and can have several points at one age. Taken
together as the points `of j` they have the ages `x i`, the weights `w i`, the chances `p i` and the fixed sum `rest` (Theorem 40, part 4). The cover is one for these, and
`rest` is a part of each `S` and of each bound: so `f` is compared with `rest + n`, and `f - rest` stands for it at the two ends and in the numbers of a cell. -/
theorem settled_for_the_data [Finite κ] (h : Points E m y a q k') (hof : Function.Surjective of) (hy : ∀ j, y j = x (of j)) (hw : w = weightOf of a) (hp : p = meanOf of a q)
    (hr : rest = restOf of a q) (hk : k = of k') (hu : u = fun i => share E m (x i)) (hC : ∀ j, (cell j).InBox) (cover : Covers cell b0 b1)
    (hlow : LowByNumbers u w p k (f - rest) b0) (hhigh : HighByNumbers u w p k (f - rest) b1) :
    ((∀ j, ∃ n, CellNumber u w p k (cell j) n ∧ f ≤ rest + n) → (∀ θ ∈ members E, f ≤ squares y a q θ.1 θ.2.1 θ.2.2) ∧
      ∀ ε, ∀ θ ∈ members E, squares y a q θ.1 θ.2.1 θ.2.2 ≤ f + ε → ∀ θ' ∈ members E, squares y a q θ.1 θ.2.1 θ.2.2 ≤ squares y a q θ'.1 θ'.2.1 θ'.2.2 + ε) ∧
    ((∃ θ ∈ members E, squares y a q θ.1 θ.2.1 θ.2.2 ≤ f) →
      (∀ j, (cell j).Reaches → (∃ n, CellNumber u w p k (cell j) n ∧ f < rest + n) ∨ (∃ i, x i = E ∧ 0 < p i) ∧ (cell j).NearE) →
      ∃ θ ∈ members E, ∀ θ' ∈ members E, squares y a q θ.1 θ.2.1 θ.2.2 ≤ squares y a q θ'.1 θ'.2.1 θ'.2.2) ∧
    (((∃ μ σ, 0 < σ ∧ f = gumbelSquares y a q μ σ) ∨ ∃ α β, 0 < α ∧ 0 < β ∧ f = squares y a q E α β) →
      (∀ j, (∃ n, CellNumber u w p k (cell j) n ∧ f < rest + n) ∨ RisesByNumbers u w p k (cell j) ∨ FallsByNumbers u w p k (cell j)) →
      ∀ θ ∈ members E, ∃ θ' ∈ members E, squares y a q θ'.1 θ'.2.1 θ'.2.2 < squares y a q θ.1 θ.2.1 θ.2.2) := by
  have S : ∀ γ α β, squares y a q γ α β = rest + squares x w p γ α β := by subst hw hp hr; exact (squares_together (E := E) (m := m) (k := k') h.weight hy q).1
  have g : ∀ μ σ, gumbelSquares y a q μ σ = rest + gumbelSquares x w p μ σ := fun μ σ => by
    subst hw hp hr
    rw [gumbelSquares, gumbelSquares, ← sum_together of h.weight q fun i => gumbel μ σ (x i)]
    exact Finset.sum_congr rfl fun j _ => by rw [hy]
  have pts : Points E m x w p k := by subst hw hp hk; exact h.together hof hy
  obtain ⟨A, B, C⟩ := settled_by_numbers pts hu hC cover hlow hhigh
  simp only [S, g]
  refine ⟨fun H => ?_, fun ⟨θ, hθ, le⟩ H => ?_, fun hl H => ?_⟩
  · obtain ⟨a1, a2⟩ := A fun j => (H j).imp fun n hn => ⟨hn.1, by linarith [hn.2]⟩
    refine ⟨fun θ hθ => by linarith [a1 θ hθ], fun ε θ hθ le θ' hθ' => ?_⟩
    have := a2 ε θ hθ (by linarith) θ' hθ'
    linarith
  · obtain ⟨θ', hθ', all⟩ := B ⟨θ, hθ, by linarith⟩ fun j r => (H j r).imp_left fun ⟨n, hn, lt⟩ => ⟨n, hn, by linarith⟩
    exact ⟨θ', hθ', fun t ht => by linarith [all t ht]⟩
  · intro θ hθ
    obtain ⟨θ', hθ', lt⟩ := C (hl.imp (fun ⟨μ, σ, hσ, e⟩ => ⟨μ, σ, hσ, by linarith⟩) fun ⟨α, β, hα, hβ, e⟩ => ⟨α, β, hα, hβ, by linarith⟩)
      (fun j => (H j).imp_left fun ⟨n, hn, lt⟩ => ⟨n, hn, by linarith⟩) θ hθ
    exact ⟨θ', hθ', by linarith⟩

end Surpyval.MeasureOffsetSquares
