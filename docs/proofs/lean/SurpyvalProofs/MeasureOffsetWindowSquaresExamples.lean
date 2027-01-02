import SurpyvalProofs.MeasureOffsetWindowSquaresFit
import SurpyvalProofs.MeasureOffsetWindowSquaresLoose

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: examples of a whole cover

For Theorem 48 of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows"): that what it asks can be met, by four points, one of them with a window that has a start and an end, whose
plotted chances are those of a law of the box.

* `seen_points`: the ages 1, 2, 3 and 2, of which the last is seen from 3/2 to 3. `on_places`: their places.
* `example_best_seen` (Theorem 48, parts 1 and 2): the law is a Weibull with an offset below 1. Six cells show that there is a best answer, `S ≥ g > 0` being shown for those that reach a side.
* `example_best_near_E_seen` (part 4): the same, with nothing known of the cell with `λ ≤ 5/6` that reaches `s = 1`.

That there is none (part 3) is in `MeasureOffsetWindowSquaresExampleNone.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N N_rises N_closed share members)
open MeasureWindowSquares (gone gone_pos gone_zero gone_mono gone_nonneg gone_lt_one gone_continuous)

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-- `exp (-λ log 2) ≤ e(1/2) ≤ exp (-λ / 2)`: `N(0, 1/2)` rises from 1/2 to `log 2`. -/
lemma half_between {l s : ℝ} (hl : 0 ≤ l) (s0 : 0 ≤ s) (s1 : s ≤ 1) : exp (-(l * log 2)) ≤ hazardAt 0 (1 / 2) l s ∧ hazardAt 0 (1 / 2) l s ≤ exp (-(l * (1 / 2))) := by
  have n0 : N 0 (1 / 2) 0 = 1 / 2 := by rw [N]; simp
  have n1 : N 0 (1 / 2) 1 = log 2 := by rw [N_closed one_ne_zero (by norm_num) (by norm_num)]; norm_num
  have up : ∀ {x y : ℝ}, x ≤ y → y ≤ 1 → N 0 (1 / 2) x ≤ N 0 (1 / 2) y := fun {x y} h hy => by
    rcases h.eq_or_lt with rfl | h
    · exact le_rfl
    · exact (N_rises (v := 0) (u := 1 / 2) le_rfl (by norm_num) h (by linarith)).1.2.le
  rw [hazardAt_in (by linarith)]
  have a := up s0 s1
  have b := up s1 le_rfl
  rw [n0] at a; rw [n1] at b
  exact ⟨exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_left b hl)), exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_left a hl))⟩

/-! ## The points -/

/-- Four failures, at 1, 2, 3 and 2. The last is seen from 3/2 to 3; the others from the first on, without an end. -/
noncomputable def seenAges : Fin 4 → ℝ := ![1, 2, 3, 2]
noncomputable def seenFrom : Fin 4 → WithBot ℝ := ![⊥, ⊥, ⊥, ((3 / 2 : ℝ) : WithBot ℝ)]
noncomputable def seenTo : Fin 4 → WithTop ℝ := ![⊤, ⊤, ⊤, ((3 : ℝ) : WithTop ℝ)]

/-- Their places, with `E = 1` and `m = 3`. -/
noncomputable def agePlaces : Fin 4 → ℝ := ![1, 1 / 2, 0, 1 / 2]
noncomputable def fromPlaces : Fin 4 → WithTop ℝ := ![⊤, ⊤, ⊤, ((3 / 4 : ℝ) : WithTop ℝ)]
noncomputable def toPlaces : Fin 4 → WithBot ℝ := ![⊥, ⊥, ⊥, ((0 : ℝ) : WithBot ℝ)]

theorem on_places : PlacesOf 1 3 seenAges seenFrom seenTo agePlaces fromPlaces toPlaces := by
  refine ⟨?_, ?_, ?_⟩ <;> ext1 i <;> fin_cases i <;>
    first
    | rfl
    | (norm_num [agePlaces, seenAges, share]; done)
    | (change ((3 / 4 : ℝ) : WithTop ℝ) = ((share 1 3 (3 / 2) : ℝ) : WithTop ℝ); congr 1; rw [share]; norm_num)
    | (change ((0 : ℝ) : WithBot ℝ) = ((share 1 3 3 : ℝ) : WithBot ℝ); congr 1; rw [share]; norm_num)

/-- The chances of the law `q` at the points. -/
noncomputable def chancesOf (q : ℝ × ℝ × ℝ) : Fin 4 → ℝ := fun i => seenChance 0 ⊤ (agePlaces i) (fromPlaces i) (toPlaces i) q.1 q.2.1 q.2.2

section Points

variable {h l s : ℝ} {p : Fin 4 → ℝ}

/-- Without a window the chance is `1 - exp (-h e(u))`, and 0 if the age is reached. -/
lemma open_chance (hl : 0 < l) (u : ℝ) : seenChance 0 ⊤ u ⊤ ⊥ h l s = gone (h * hazardAt 0 u l s) := by
  rcases lt_or_ge (s * u) 1 with hu | hu
  · rw [chance_no_end hu, ratio_of_ne hl.ne', hazardFrom_top, sub_zero, sub_zero, div_one]
  · rw [chance_reached hu, hazardAt_out hu, mul_zero, gone_zero]

lemma chancesOf_mem (hh : 0 < h) (hl : 0 < l) (s0 : 0 ≤ s) (s1 : s ≤ 1) (i : Fin 4) : chancesOf (h, l, s) i ∈ Icc (0 : ℝ) 1 := by
  have one : ∀ u : ℝ, seenChance 0 ⊤ u ⊤ ⊥ h l s ∈ Icc (0 : ℝ) 1 := fun u => by
    rw [open_chance hl]; exact ⟨gone_nonneg (mul_nonneg hh.le hazardAt_from_zero), (gone_lt_one _).le⟩
  fin_cases i
  · exact one 1
  · exact one (1 / 2)
  · exact one 0
  · change seenChance 0 ⊤ (1 / 2) ((3 / 4 : ℝ) : WithTop ℝ) ((0 : ℝ) : WithBot ℝ) h l s ∈ Icc (0 : ℝ) 1
    have hv : s * 0 < 1 := by simp
    have hu : s * (1 / 2) < 1 := by linarith
    have ha : (((1 / 2 : ℝ)) : WithTop ℝ) < ((3 / 4 : ℝ) : WithTop ℝ) := WithTop.coe_lt_coe.mpr (by norm_num)
    have h0 : (((0 : ℝ)) : WithTop ℝ) < ((3 / 4 : ℝ) : WithTop ℝ) := WithTop.coe_lt_coe.mpr (by norm_num)
    have r1 := ratio_above (A := ⊤) hl.le hv hu (WithTop.coe_lt_top _) ha fun e => absurd e hl.ne'
    have r2 := ratio_above (A := ⊤) hl.le hv hv (WithTop.coe_lt_top _) h0 fun e => absurd e hl.ne'
    have le : ratioTo 0 ⊤ ((3 / 4 : ℝ) : WithTop ℝ) (1 / 2) l s ≤ ratioTo 0 ⊤ ((3 / 4 : ℝ) : WithTop ℝ) 0 l s := by
      rw [ratio_of_ne hl.ne', ratio_of_ne hl.ne', hazardFrom_top, sub_zero, div_one, div_one]
      rw [hazardAt_pivot hv]
      exact sub_le_sub_right ((half_between hl.le s0 s1).2.trans (exp_le_one_iff.mpr (by linarith))) _
    unfold seenChance
    rw [ite_eq_right (not_le.mpr hu)]
    simp only
    rw [ite_eq_right hh.ne']
    have g2 := gone_pos (mul_pos hh r2)
    exact ⟨div_nonneg (gone_nonneg (mul_pos hh r1).le) g2.le, (div_le_one g2).mpr (gone_mono (mul_le_mul_of_nonneg_left le hh.le))⟩

/-- **The data are units seen through windows**, whatever the chances. -/
theorem seen_points (hp : ∀ i, p i ∈ Icc (0 : ℝ) 1) : Seen 1 3 seenAges (fun _ => 1) p seenFrom seenTo 2 where
  last i := by fin_cases i <;> norm_num [seenAges]
  finish i c e := by
    fin_cases i
    · exact absurd e WithTop.top_ne_coe
    · exact absurd e WithTop.top_ne_coe
    · exact absurd e WithTop.top_ne_coe
    · exact (WithTop.coe_injective e).symm.le
  known i c e := by
    fin_cases i
    · exact absurd e WithTop.top_ne_coe
    · exact absurd e WithTop.top_ne_coe
    · exact absurd e WithTop.top_ne_coe
    · rw [← WithTop.coe_injective e]; norm_num
  after i := by
    fin_cases i
    · exact WithBot.bot_lt_coe _
    · exact WithBot.bot_lt_coe _
    · exact WithBot.bot_lt_coe _
    · exact WithBot.coe_lt_coe.mpr (by norm_num [seenAges])
  before i := by
    fin_cases i
    · exact WithTop.coe_lt_top _
    · exact WithTop.coe_lt_top _
    · exact WithTop.coe_lt_top _
    · exact WithTop.coe_lt_coe.mpr (by norm_num [seenAges])
  pivot := by norm_num [seenAges]
  weight _ := one_pos
  chance := hp

lemma points_placed (hp : ∀ i, p i ∈ Icc (0 : ℝ) 1) : Placed agePlaces (fun _ => 1) p fromPlaces toPlaces 2 := by
  have := (seen_points hp).placed
  obtain ⟨e1, e2, e3⟩ := on_places
  rwa [← e1, ← e2, ← e3] at this

/-- `S` is at least the squares of the first three points. -/
lemma three_squares (hl : 0 < l) : (gone (h * hazardAt 0 1 l s) - p 0) ^ 2 + (gone (h * hazardAt 0 (1 / 2) l s) - p 1) ^ 2 + (gone h - p 2) ^ 2 ≤
    sumAt agePlaces (fun _ => 1) p fromPlaces toPlaces 2 (h, l, s) := by
  have e0 : hazardAt 0 0 l s = 1 := hazardAt_pivot (by simp)
  have a0 : seenChance (agePlaces 2) (fromPlaces 2) (agePlaces 0) (fromPlaces 0) (toPlaces 0) h l s = gone (h * hazardAt 0 1 l s) := open_chance hl 1
  have a1 : seenChance (agePlaces 2) (fromPlaces 2) (agePlaces 1) (fromPlaces 1) (toPlaces 1) h l s = gone (h * hazardAt 0 (1 / 2) l s) := open_chance hl (1 / 2)
  have a2 : seenChance (agePlaces 2) (fromPlaces 2) (agePlaces 2) (fromPlaces 2) (toPlaces 2) h l s = gone h := by
    have := open_chance (h := h) (s := s) hl 0
    rw [e0, mul_one] at this; exact this
  rw [sumAt, seenSquares, Fin.sum_univ_four]
  simp only [one_mul]
  rw [a0, a1, a2]
  have := sq_nonneg (seenChance (agePlaces 2) (fromPlaces 2) (agePlaces 3) (fromPlaces 3) (toPlaces 3) h l s - p 3)
  linarith

/-- At the law itself `S` is 0. -/
lemma at_the_law (q : ℝ × ℝ × ℝ) : sumAt agePlaces (fun _ => 1) (chancesOf q) fromPlaces toPlaces 2 q = 0 := by
  rw [sumAt, seenSquares]
  refine Finset.sum_eq_zero fun i _ => ?_
  change 1 * (chancesOf q i - chancesOf q i) ^ 2 = 0
  rw [sub_self]; norm_num

end Points

/-! ## Numbers above 0 -/

/-- A continuous function that is above 0 on a closed and bounded set is above some number that is. -/
lemma least_above {E : Type*} [TopologicalSpace E] {C : Set E} (hC : IsCompact C) {F : E → ℝ} (hF : ContinuousOn F C) (pos : ∀ q ∈ C, 0 < F q) : ∃ g, 0 < g ∧ ∀ q ∈ C, g ≤ F q := by
  rcases C.eq_empty_or_nonempty with rfl | n
  · exact ⟨1, one_pos, fun _ h => absurd h (notMem_empty _)⟩
  · obtain ⟨q, hq, H⟩ := hC.exists_isMinOn n hF
    exact ⟨F q, pos q hq, fun r hr => H hr⟩

/-- **The pivot and the point at 1/2 tell `h` and `e(1/2)`**: if `e(1/2)` is in a closed set without the `r` of the law, the two squares are not small, whatever `h` is. -/
lemma two_tell {R : Set ℝ} (hR : IsCompact R) {r : ℝ} (hr : r ∉ R) :
    ∃ g, 0 < g ∧ ∀ h, 0 ≤ h → ∀ e ∈ R, g ≤ (gone (h * e) - gone (1 * r)) ^ 2 + (gone h - gone 1) ^ 2 := by
  have inj : ∀ {x y : ℝ}, gone x = gone y → x = y := fun {x y} e => by
    rw [gone, gone, sub_right_inj] at e; linarith [exp_injective e]
  have cont : Continuous fun q : ℝ × ℝ => (gone (q.1 * q.2) - gone (1 * r)) ^ 2 + (gone q.1 - gone 1) ^ 2 :=
    (((gone_continuous.comp (continuous_fst.mul continuous_snd)).sub continuous_const).pow 2).add (((gone_continuous.comp continuous_fst).sub continuous_const).pow 2)
  have pos : ∀ q ∈ Icc (0 : ℝ) 2 ×ˢ R, 0 < (gone (q.1 * q.2) - gone (1 * r)) ^ 2 + (gone q.1 - gone 1) ^ 2 := fun q hq => by
    by_contra n
    have a := sq_nonneg (gone (q.1 * q.2) - gone (1 * r))
    have b := sq_nonneg (gone q.1 - gone 1)
    have b0 : (gone q.1 - gone 1) ^ 2 = 0 := by linarith
    have a0 : (gone (q.1 * q.2) - gone (1 * r)) ^ 2 = 0 := by linarith
    have h1 := inj (sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp b0))
    have h2 := inj (sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp a0))
    rw [h1, one_mul, one_mul] at h2
    exact hr (h2 ▸ hq.2)
  obtain ⟨g, g0, H⟩ := least_above (isCompact_Icc.prod hR) cont.continuousOn pos
  have far : 0 < gone 2 - gone 1 := by rw [gone, gone]; have := exp_lt_exp.mpr (show (-2 : ℝ) < -1 by norm_num); linarith
  refine ⟨min g ((gone 2 - gone 1) ^ 2), lt_min g0 (pow_pos far 2), fun h h0 e he => ?_⟩
  rcases le_total h 2 with c | c
  · exact (min_le_left _ _).trans (H (h, e) ⟨⟨h0, c⟩, he⟩)
  · refine (min_le_right _ _).trans ?_
    have := gone_mono c
    nlinarith [sq_nonneg (gone (h * e) - gone (1 * r))]

/-- Away from `h = 1` the square of the pivot is not small. -/
lemma pivot_tells : ∃ g, 0 < g ∧ ∀ h, h < 1 / 2 ∨ 2 < h → g ≤ (gone h - gone 1) ^ 2 := by
  have a : 0 < gone 1 - gone (1 / 2) := by rw [gone, gone]; have := exp_lt_exp.mpr (show (-1 : ℝ) < -(1 / 2) by norm_num); linarith
  have b : 0 < gone 2 - gone 1 := by rw [gone, gone]; have := exp_lt_exp.mpr (show (-2 : ℝ) < -1 by norm_num); linarith
  refine ⟨min ((gone 1 - gone (1 / 2)) ^ 2) ((gone 2 - gone 1) ^ 2), lt_min (pow_pos a 2) (pow_pos b 2), fun h hh => ?_⟩
  rcases hh with c | c
  · refine (min_le_left _ _).trans ?_
    have := gone_mono c.le; nlinarith
  · refine (min_le_right _ _).trans ?_
    have := gone_mono c.le; nlinarith

/-! ## The cells -/

/-- The one piece: the offset passes no age and no start before `s = 1`. As the pivot has no start, `c` is `λ`. -/
def wholePiece : Piece := ⟨.passed, 0, 1⟩

/-- The cell `h₀ ≤ h ≤ h₁`, `l₀ ≤ λ ≤ l₁`, `s₀ ≤ s ≤ s₁`. -/
noncomputable def cellOf (h0 h1 l0 l1 s0 s1 : ℝ) : Cell := ⟨wholePiece, ![h0, l0, s0], ![(h1 : WithTop ℝ), (l1 : WithTop ℝ), (s1 : WithTop ℝ)]⟩

section Cells

variable {h0 h1 l0 l1 s0 s1 : ℝ} {y : Fin 3 → ℝ}

lemma whole_fits : wholePiece.Fits agePlaces fromPlaces 2 where
  low := le_rfl
  order := zero_le_one
  high := le_rfl
  starts i := by
    fin_cases i
    · exact Or.inl trivial
    · exact Or.inl trivial
    · exact Or.inl trivial
    · exact Or.inr ⟨3 / 4, rfl, by norm_num [wholePiece]⟩
  ages i := by fin_cases i <;> norm_num [wholePiece, agePlaces]
  kind := ⟨fun _ => trivial, fun _ => rfl⟩

lemma cellOf_has : (cellOf h0 h1 l0 l1 s0 s1).Has y ↔ (h0 ≤ y 0 ∧ y 0 ≤ h1) ∧ (l0 ≤ y 1 ∧ y 1 ≤ l1) ∧ s0 ≤ y 2 ∧ y 2 ≤ s1 := by
  rw [Cell.Has, Fin.forall_fin_succ, Fin.forall_fin_succ, Fin.forall_fin_succ]
  simp only [IsEmpty.forall_iff, and_true]
  refine and_congr (and_congr Iff.rfl WithTop.coe_le_coe) (and_congr (and_congr Iff.rfl WithTop.coe_le_coe) (and_congr Iff.rfl WithTop.coe_le_coe))

lemma cellOf_point : (cellOf h0 h1 l0 l1 s0 s1).point y = (y 0, y 1, y 2) := rfl

lemma cellOf_valid (a0 : 0 ≤ h0) (a1 : 0 ≤ l0) (a2 : 0 ≤ s0) (a3 : s1 ≤ 1) : (cellOf h0 h1 l0 l1 s0 s1).Valid agePlaces fromPlaces 2 where
  fits := whole_fits
  height := a0
  rate := a1
  rate_end := WithTop.coe_ne_top
  slow e := by exact absurd e (by simp [cellOf, wholePiece])
  low := a2
  high := WithTop.coe_le_coe.mpr a3

lemma cut_rate (t : ℝ) : (cellOf h0 h1 l0 l1 s0 s1).below 1 t = cellOf h0 h1 l0 t s0 s1 ∧ (cellOf h0 h1 l0 l1 s0 s1).above 1 t = cellOf h0 h1 t l1 s0 s1 := by
  constructor <;> simp only [cellOf, Cell.below, Cell.above, Cell.mk.injEq, true_and, and_true] <;> ext1 j <;> fin_cases j <;> rfl
lemma cut_place (t : ℝ) : (cellOf h0 h1 l0 l1 s0 s1).below 2 t = cellOf h0 h1 l0 l1 s0 t ∧ (cellOf h0 h1 l0 l1 s0 s1).above 2 t = cellOf h0 h1 l0 l1 t s1 := by
  constructor <;> simp only [cellOf, Cell.below, Cell.above, Cell.mk.injEq, true_and, and_true] <;> ext1 j <;> fin_cases j <;> rfl

variable {S : ℝ × ℝ × ℝ → ℝ} {Put : Cell → Prop}

/-- A cut across `λ`, and one across `s`. -/
lemma finished_rate (t : ℝ) (a0 : l0 ≤ t) (a1 : t ≤ l1) (A : Finished S agePlaces fromPlaces 2 Put (cellOf h0 h1 l0 t s0 s1)) (B : Finished S agePlaces fromPlaces 2 Put (cellOf h0 h1 t l1 s0 s1)) :
    Finished S agePlaces fromPlaces 2 Put (cellOf h0 h1 l0 l1 s0 s1) :=
  .cut _ 1 t a0 (WithTop.coe_le_coe.mpr a1) ((cut_rate t).1 ▸ A) ((cut_rate t).2 ▸ B)
lemma finished_place (t : ℝ) (a0 : s0 ≤ t) (a1 : t ≤ s1) (A : Finished S agePlaces fromPlaces 2 Put (cellOf h0 h1 l0 l1 s0 t)) (B : Finished S agePlaces fromPlaces 2 Put (cellOf h0 h1 l0 l1 t s1)) :
    Finished S agePlaces fromPlaces 2 Put (cellOf h0 h1 l0 l1 s0 s1) :=
  .cut _ 2 t a0 (WithTop.coe_le_coe.mpr a1) ((cut_place t).1 ▸ A) ((cut_place t).2 ▸ B)

/-- **The first cell covers the members** with `1/2 ≤ h ≤ 2` and `λ ≤ 2`, and the others have `S ≥ g` if the two squares say so. -/
lemma covered_by_one {p : Fin 4 → ℝ} {g : ℝ} (steep : ∀ h l s : ℝ, 0 < h → 2 ≤ l → 0 ≤ s → s ≤ 1 → g ≤ sumAt agePlaces (fun _ => 1) p fromPlaces toPlaces 2 (h, l, s))
    (off : ∀ h l s : ℝ, 0 < l → h < 1 / 2 ∨ 2 < h → g ≤ sumAt agePlaces (fun _ => 1) p fromPlaces toPlaces 2 (h, l, s))
    (done : Finished (sumAt agePlaces (fun _ => 1) p fromPlaces toPlaces 2) agePlaces fromPlaces 2 Put (cellOf (1 / 2) 2 0 2 0 1)) :
    Covered agePlaces (fun _ => 1) p fromPlaces toPlaces 2 g 2 (1 / 2) ((2 : ℝ) : WithTop ℝ) (fun _ : Unit => cellOf (1 / 2) 2 0 2 0 1) Put where
  above := fun ⟨h, l, s⟩ ⟨i1, i2, i3, i4⟩ c => by
    rcases c with c | c | c
    · exact steep h l s i1 c i3.le i4.le
    · exact off h l s i2 (Or.inl c)
    · exact off h l s i2 (Or.inr (WithTop.coe_lt_coe.mp c))
  cells _ := cellOf_valid (by norm_num) le_rfl le_rfl le_rfl
  cover := fun ⟨h, l, s⟩ ⟨_, i2, i3, i4⟩ c1 c2 c3 =>
    ⟨(), ![h, l, s], cellOf_has.mpr ⟨⟨c1, WithTop.coe_le_coe.mp c2⟩, ⟨i2.le, c3⟩, i3.le, i4.le⟩, rfl⟩
  done _ := done

end Cells

/-- `S` is continuous on a box with `λ > 0`. -/
lemma sum_continuous_on {p : Fin 4 → ℝ} (hp : ∀ i, p i ∈ Icc (0 : ℝ) 1) {C : Set (ℝ × ℝ × ℝ)} (hC : ∀ q ∈ C, 0 ≤ q.1 ∧ 0 < q.2.1 ∧ 0 ≤ q.2.2 ∧ q.2.2 ≤ 1) :
    ContinuousOn (sumAt agePlaces (fun _ => 1) p fromPlaces toPlaces 2) C := fun q hq => by
  obtain ⟨a1, a2, a3, a4⟩ := hC q hq
  exact (seenSquares_continuous (points_placed hp) (good_of_pos a1 a2 a3 a4 : Good fromPlaces (q.1, q.2.1, q.2.2))).mono fun r hr => by
    obtain ⟨b1, b2, b3, b4⟩ := hC r hr; exact ⟨b1, b2.le, b3, b4⟩

/-- A number that `S` is above on a side `s = t` of such a box, it is above a little beside it too. -/
lemma beside_a_side {p : Fin 4 → ℝ} (hp : ∀ i, p i ∈ Icc (0 : ℝ) 1) {l0 t : ℝ} (hl0 : 0 < l0) (t0 : 0 ≤ t) (t1 : t ≤ 1)
    (pos : ∀ h ∈ Icc (1 / 2 : ℝ) 2, ∀ l ∈ Icc l0 2, 0 < sumAt agePlaces (fun _ => 1) p fromPlaces toPlaces 2 (h, l, t)) :
    ∃ g δ, 0 < g ∧ 0 < δ ∧ ∀ h ∈ Icc (1 / 2 : ℝ) 2, ∀ l ∈ Icc l0 2, ∀ s ∈ Icc (0 : ℝ) 1, |s - t| < δ → g ≤ sumAt agePlaces (fun _ => 1) p fromPlaces toPlaces 2 (h, l, s) := by
  set C : Set (ℝ × ℝ × ℝ) := Icc (1 / 2 : ℝ) 2 ×ˢ Icc l0 2 ×ˢ Icc (0 : ℝ) 1 with hC
  have cC : IsCompact C := isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc)
  have cont := sum_continuous_on hp (C := C) fun q hq => ⟨by linarith [hq.1.1], hl0.trans_le hq.2.1.1, hq.2.2.1, hq.2.2.2⟩
  obtain ⟨g, g0, H⟩ := least_above (isCompact_Icc.prod (isCompact_Icc.prod isCompact_singleton) : IsCompact (Icc (1 / 2 : ℝ) 2 ×ˢ Icc l0 2 ×ˢ {t}))
    (cont.mono fun q hq => ⟨hq.1, hq.2.1, by rw [mem_singleton_iff.mp hq.2.2]; exact ⟨t0, t1⟩⟩) fun q hq => by
      have := pos q.1 hq.1 q.2.1 hq.2.1
      rw [← mem_singleton_iff.mp hq.2.2] at this; exact this
  obtain ⟨δ, δ0, D⟩ := Metric.uniformContinuousOn_iff.mp (cC.uniformContinuousOn_of_continuous cont) (g / 2) (by linarith)
  refine ⟨g / 2, δ, by linarith, δ0, fun h hh l hl s hs c => ?_⟩
  have a := D (h, l, s) ⟨hh, hl, hs⟩ (h, l, t) ⟨hh, hl, t0, t1⟩ (by simpa [Prod.dist_eq, Real.dist_eq] using c)
  rw [Real.dist_eq] at a
  have b := H (h, l, t) ⟨hh, hl, rfl⟩
  have := (abs_lt.mp a).1; linarith

/-! ## Theorem 48, parts 1, 2 and 4 -/

/-- The law: `h = 1`, `λ = s = 1/2`, a Weibull with the shape 1 and the offset `3 - 2 / s = -1`. -/
noncomputable def bestLaw : ℝ × ℝ × ℝ := (1, 1 / 2, 1 / 2)

lemma best_mem (i : Fin 4) : chancesOf bestLaw i ∈ Icc (0 : ℝ) 1 := chancesOf_mem one_pos (by norm_num) (by norm_num) (by norm_num) i

/-- At this law `e` is 1/2 at the first age, and 3/4 at the second. -/
lemma best_places_are : hazardAt 0 1 (1 / 2) (1 / 2) = 1 / 2 ∧ hazardAt 0 (1 / 2) (1 / 2) (1 / 2) = 3 / 4 := by
  constructor
  · rw [hazard_is_power (by norm_num) (by norm_num) (by norm_num), zeta_in (by norm_num)]; norm_num
  · rw [hazard_is_power (by norm_num) (by norm_num) (by norm_num), zeta_in (by norm_num)]; norm_num

lemma best_chances : chancesOf bestLaw 0 = gone (1 * (1 / 2)) ∧ chancesOf bestLaw 1 = gone (1 * (3 / 4)) ∧ chancesOf bestLaw 2 = gone 1 := by
  have l : (0 : ℝ) < 1 / 2 := by norm_num
  have a0 := open_chance (h := 1) (s := 1 / 2) l 1
  have a1 := open_chance (h := 1) (s := 1 / 2) l (1 / 2)
  have a2 := open_chance (h := 1) (s := 1 / 2) l 0
  rw [best_places_are.1] at a0
  rw [best_places_are.2] at a1
  rw [hazardAt_pivot (by norm_num), mul_one] at a2
  exact ⟨a0, a1, a2⟩

/-- **The numbers of the cover**: there are a `g > 0` and an `s` before 1/2 and one after it for which `S ≥ g` outside `1/2 ≤ h ≤ 2`, for `λ ≤ 1/4`, for `λ ≥ 5/6`, and for the other `λ` up to the first `s` and
from the second on. -/
lemma best_numbers : ∃ g t r : ℝ, 0 < g ∧ 0 < t ∧ t < 1 / 2 ∧ 1 / 2 < r ∧ r < 1 ∧
    (∀ h l s : ℝ, 0 < l → h < 1 / 2 ∨ 2 < h → g ≤ sumAt agePlaces (fun _ => 1) (chancesOf bestLaw) fromPlaces toPlaces 2 (h, l, s)) ∧
    (∀ h l s : ℝ, 0 ≤ h → 0 < l → l ≤ 1 / 4 ∨ 5 / 6 ≤ l → 0 ≤ s → s ≤ 1 → g ≤ sumAt agePlaces (fun _ => 1) (chancesOf bestLaw) fromPlaces toPlaces 2 (h, l, s)) ∧
    ∀ h ∈ Icc (1 / 2 : ℝ) 2, ∀ l ∈ Icc (1 / 4 : ℝ) 2, ∀ s ∈ Icc (0 : ℝ) 1, s ≤ t ∨ r ≤ s → g ≤ sumAt agePlaces (fun _ => 1) (chancesOf bestLaw) fromPlaces toPlaces 2 (h, l, s) := by
  obtain ⟨p0, p1, p2⟩ := best_chances
  have inj : ∀ {x y : ℝ}, gone x = gone y → x = y := fun {x y} e => by rw [gone, gone, sub_right_inj] at e; linarith [exp_injective e]
  obtain ⟨g1, g10, H1⟩ := pivot_tells
  -- `e(1/2)` is at least `2 ^ (-1/4) > 3/4` for `λ ≤ 1/4`, and at most `exp (-5/12) < 3/4` for `λ ≥ 5/6`
  have big : 3 / 4 < exp (-(1 / 4 * log 2)) := by
    have : exp (-(1 / 4 * log 2)) ^ 4 = 1 / 2 := by rw [← exp_natCast_mul]; push_cast; rw [show (4 : ℝ) * -(1 / 4 * log 2) = -log 2 by ring, exp_neg, exp_log two_pos]; norm_num
    by_contra n
    have := pow_le_pow_left₀ (exp_pos _).le (not_lt.mp n) 4
    norm_num at this; linarith
  have small : exp (-(5 / 6 * (1 / 2) : ℝ)) < 3 / 4 := by
    have := add_one_lt_exp (show (5 / 6 * (1 / 2) : ℝ) ≠ 0 by norm_num)
    rw [exp_neg, inv_lt_comm₀ (exp_pos _) (by norm_num)]; linarith
  set R : Set ℝ := Icc 0 (exp (-(5 / 6 * (1 / 2)))) ∪ Icc (exp (-(1 / 4 * log 2))) 1 with hR
  obtain ⟨g2, g20, H2⟩ := two_tell (R := R) (isCompact_Icc.union isCompact_Icc) (r := 3 / 4)
    (by rintro (h | h); exacts [absurd h.2 (not_le.mpr small), absurd h.1 (not_le.mpr big)])
  -- on the two sides
  have side0 : ∀ h ∈ Icc (1 / 2 : ℝ) 2, ∀ l ∈ Icc (1 / 4 : ℝ) 2, 0 < sumAt agePlaces (fun _ => 1) (chancesOf bestLaw) fromPlaces toPlaces 2 (h, l, 0) := fun h hh l hl => by
    have l0 : 0 < l := by linarith [hl.1]
    refine lt_of_lt_of_le ?_ (three_squares l0)
    rw [p0, p1, p2]
    by_contra n
    have a := sq_nonneg (gone (h * hazardAt 0 1 l 0) - gone (1 * (1 / 2)))
    have b := sq_nonneg (gone (h * hazardAt 0 (1 / 2) l 0) - gone (1 * (3 / 4)))
    have c := sq_nonneg (gone h - gone 1)
    have z : ∀ {x : ℝ}, x ^ 2 = 0 → x = 0 := fun h => pow_eq_zero_iff two_ne_zero |>.mp h
    have c0 := inj (sub_eq_zero.mp (z (show (gone h - gone 1) ^ 2 = 0 by linarith)))
    have a0 := inj (sub_eq_zero.mp (z (show (gone (h * hazardAt 0 1 l 0) - gone (1 * (1 / 2))) ^ 2 = 0 by linarith)))
    have b0 := inj (sub_eq_zero.mp (z (show (gone (h * hazardAt 0 (1 / 2) l 0) - gone (1 * (3 / 4))) ^ 2 = 0 by linarith)))
    rw [c0, one_mul, one_mul, hazardAt_in (by simp)] at a0 b0
    have n1 : N 0 1 0 = 1 := by rw [N]; simp
    have n2 : N 0 (1 / 2) 0 = 1 / 2 := by rw [N]; simp
    rw [n1] at a0; rw [n2] at b0
    have : exp (-(l * 1)) = exp (-(l * (1 / 2))) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
    rw [a0, b0] at this; norm_num at this
  have side1 : ∀ h ∈ Icc (1 / 2 : ℝ) 2, ∀ l ∈ Icc (1 / 4 : ℝ) 2, 0 < sumAt agePlaces (fun _ => 1) (chancesOf bestLaw) fromPlaces toPlaces 2 (h, l, 1) := fun h hh l hl => by
    have l0 : 0 < l := by linarith [hl.1]
    refine lt_of_lt_of_le ?_ (three_squares l0)
    rw [p0, hazardAt_out (by norm_num), mul_zero, gone_zero]
    have := gone_pos (show (0 : ℝ) < 1 * (1 / 2) by norm_num)
    have b := sq_nonneg (gone (h * hazardAt 0 (1 / 2) l 1) - chancesOf bestLaw 1)
    have c := sq_nonneg (gone h - chancesOf bestLaw 2)
    nlinarith
  obtain ⟨g3, δ, g30, δ0, H3⟩ := beside_a_side best_mem (by norm_num : (0 : ℝ) < 1 / 4) le_rfl zero_le_one side0
  obtain ⟨g4, ε, g40, ε0, H4⟩ := beside_a_side best_mem (by norm_num : (0 : ℝ) < 1 / 4) zero_le_one le_rfl side1
  refine ⟨min (min g1 g2) (min g3 g4), min (δ / 2) (1 / 4), max (1 - ε / 2) (3 / 4), lt_min (lt_min g10 g20) (lt_min g30 g40), lt_min (by linarith) (by norm_num),
    lt_of_le_of_lt (min_le_right _ _) (by norm_num), lt_of_lt_of_le (by norm_num) (le_max_right _ _), max_lt (by linarith) (by norm_num), fun h l s hl c => ?_, fun h l s hh hl c s0 s1 => ?_,
    fun h hh l hl s hs c => ?_⟩
  · refine ((min_le_left _ _).trans (min_le_left _ _)).trans ((H1 h c).trans (le_trans ?_ (three_squares hl)))
    rw [p2]
    have a := sq_nonneg (gone (h * hazardAt 0 1 l s) - chancesOf bestLaw 0)
    have b := sq_nonneg (gone (h * hazardAt 0 (1 / 2) l s) - chancesOf bestLaw 1)
    linarith
  · obtain ⟨b1, b2⟩ := half_between hl.le s0 s1
    have inR : hazardAt 0 (1 / 2) l s ∈ R := by
      rcases c with c | c
      · refine Or.inr ⟨(exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_right c (log_pos one_lt_two).le))).trans b1, b2.trans (exp_le_one_iff.mpr (by linarith))⟩
      · exact Or.inl ⟨hazardAt_from_zero, b2.trans (exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_right c (by norm_num))))⟩
    refine ((min_le_left _ _).trans (min_le_right _ _)).trans ((H2 h hh _ inR).trans (le_trans ?_ (three_squares hl)))
    rw [p1, p2]
    have a := sq_nonneg (gone (h * hazardAt 0 1 l s) - chancesOf bestLaw 0)
    linarith
  · rcases c with c | c
    · refine ((min_le_right _ _).trans (min_le_left _ _)).trans (H3 h hh l hl s hs ?_)
      rw [sub_zero, abs_of_nonneg hs.1]
      have := c.trans (min_le_left _ _); linarith
    · refine ((min_le_right _ _).trans (min_le_right _ _)).trans (H4 h hh l hl s hs ?_)
      rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr hs.2)]
      have := (le_max_left _ _).trans c; linarith

lemma reached_side {h0 h1 l0 l1 s0 s1 : ℝ} (a0 : 0 < h0) (a1 : 0 < l0) (a2 : 0 < s0) (a3 : s1 < 1) : ¬(cellOf h0 h1 l0 l1 s0 s1).Reaches := by
  rintro (h | ⟨y, hy, h⟩)
  · exact absurd h WithTop.coe_ne_top
  · obtain ⟨⟨c0, -⟩, ⟨c1, -⟩, c2, c3⟩ := cellOf_has.mp hy
    rw [cellOf_point] at h
    simp only at h
    rcases h with h | h | h | h <;> linarith

/-- **Theorem 48, parts 1 and 2, by a cover of cells.** There is a best Weibull with an offset below 1 for the four points, and no Weibull has an `S` below 0, as the cells say. -/
theorem example_best_seen :
    (∃ θ ∈ members 1, ∀ θ' ∈ members 1, windowSquares seenAges (fun _ => 1) (chancesOf bestLaw) seenFrom seenTo θ.1 θ.2.1 θ.2.2 ≤
      windowSquares seenAges (fun _ => 1) (chancesOf bestLaw) seenFrom seenTo θ'.1 θ'.2.1 θ'.2.2) ∧
    ∀ θ ∈ members 1, 0 - 0 ≤ windowSquares seenAges (fun _ => 1) (chancesOf bestLaw) seenFrom seenTo θ.1 θ.2.1 θ.2.2 := by
  obtain ⟨g, t, r, g0, t0, t1, r0, r1, H1, H2, H3⟩ := best_numbers
  set S := sumAt agePlaces (fun _ => 1) (chancesOf bestLaw) fromPlaces toPlaces 2 with hS
  set Put : Cell → Prop := fun K => K.Reaches → ∀ y, K.Has y → Good fromPlaces (K.point y) → g ≤ S (K.point y) with hPut
  have pos : ∀ {y : Fin 3 → ℝ} {h0 h1 l0 l1 s0 s1 : ℝ}, Good fromPlaces ((cellOf h0 h1 l0 l1 s0 s1).point y) → 0 < y 1 := fun {y h0 h1 l0 l1 s0 s1} G =>
    lt_of_le_of_ne G.1.2.1 fun e => G.ahead e.symm 0 trivial
  have C : Covered agePlaces (fun _ => 1) (chancesOf bestLaw) fromPlaces toPlaces 2 g 2 (1 / 2) ((2 : ℝ) : WithTop ℝ) (fun _ : Unit => cellOf (1 / 2) 2 0 2 0 1) Put := by
    refine covered_by_one (fun h l s hh hl s0 s1 => H2 h l s hh.le (by linarith) (Or.inr (by linarith)) s0 s1) (fun h l s hl c => H1 h l s hl c) ?_
    refine finished_rate (1 / 4) (by norm_num) (by norm_num) (.putBy _ fun _ y hy G => ?_) (finished_place t t0.le (by linarith) (.putBy _ fun _ y hy G => ?_)
      (finished_place r (by linarith) r1.le (.putBy _ fun n => absurd n (reached_side (by norm_num) (by norm_num) t0 r1)) (.putBy _ fun _ y hy G => ?_)))
    · obtain ⟨⟨c0, -⟩, ⟨-, c1⟩, c2, c3⟩ := cellOf_has.mp hy
      exact H2 _ _ _ (by linarith) (pos G) (Or.inl c1) c2 c3
    · obtain ⟨c0, c1, c2, c3⟩ := cellOf_has.mp hy
      exact H3 _ c0 _ c1 _ ⟨c2, by linarith⟩ (Or.inl c3)
    · obtain ⟨c0, c1, c2, c3⟩ := cellOf_has.mp hy
      exact H3 _ c0 _ c1 _ ⟨by linarith, c3⟩ (Or.inr c2)
  have some : ∃ q, Good fromPlaces q ∧ S q ≤ 0 := ⟨bestLaw, good_of_pos zero_le_one (by norm_num) (by norm_num) (by norm_num), (at_the_law _).le⟩
  exact ⟨window_best_by_cells (seen_points best_mem) on_places C g0 some fun K hK => hK, (window_fit_by_cells (seen_points best_mem) on_places C g0 some (δ := 0) fun K _ y _ _ => by
    rw [sub_zero]; exact sumAt_nonneg (points_placed best_mem) _).1⟩

/-- **Theorem 48, part 4.** The same where nothing is known of the cell with `1/4 ≤ λ ≤ 5/6` that reaches `s = 1`: the point at the age 1 has a chance above 0, and no start is at 1. -/
theorem example_best_near_E_seen : ∃ θ ∈ members 1, ∀ θ' ∈ members 1, windowSquares seenAges (fun _ => 1) (chancesOf bestLaw) seenFrom seenTo θ.1 θ.2.1 θ.2.2 ≤
    windowSquares seenAges (fun _ => 1) (chancesOf bestLaw) seenFrom seenTo θ'.1 θ'.2.1 θ'.2.2 := by
  obtain ⟨g, t, r, g0, t0, t1, r0, r1, H1, H2, H3⟩ := best_numbers
  set S := sumAt agePlaces (fun _ => 1) (chancesOf bestLaw) fromPlaces toPlaces 2 with hS
  set Put : Cell → Prop := fun K => (∀ y, K.Has y → Good fromPlaces (K.point y) → g ≤ S (K.point y)) ∨ K.NearE with hPut
  have pos : ∀ {y : Fin 3 → ℝ} {h0 h1 l0 l1 s0 s1 : ℝ}, Good fromPlaces ((cellOf h0 h1 l0 l1 s0 s1).point y) → 0 < y 1 := fun {y h0 h1 l0 l1 s0 s1} G =>
    lt_of_le_of_ne G.1.2.1 fun e => G.ahead e.symm 0 trivial
  have C : Covered agePlaces (fun _ => 1) (chancesOf bestLaw) fromPlaces toPlaces 2 g 2 (1 / 2) ((2 : ℝ) : WithTop ℝ) (fun _ : Unit => cellOf (1 / 2) 2 0 2 0 1) Put := by
    refine covered_by_one (fun h l s hh hl s0 s1 => H2 h l s hh.le (by linarith) (Or.inr (by linarith)) s0 s1) (fun h l s hl c => H1 h l s hl c) ?_
    refine finished_rate (1 / 4) (by norm_num) (by norm_num) (.putBy _ (Or.inl fun y hy G => ?_)) (finished_rate (5 / 6) (by norm_num) (by norm_num)
      (finished_place t t0.le (by linarith) (.putBy _ (Or.inl fun y hy G => ?_)) (.putBy _ (Or.inr ⟨WithTop.coe_ne_top, fun y hy => ?_⟩))) (.putBy _ (Or.inl fun y hy G => ?_)))
    · obtain ⟨⟨c0, -⟩, ⟨-, c1⟩, c2, c3⟩ := cellOf_has.mp hy
      exact H2 _ _ _ (by linarith) (pos G) (Or.inl c1) c2 c3
    · obtain ⟨c0, c1, c2, c3⟩ := cellOf_has.mp hy
      exact H3 _ c0 _ ⟨c1.1, by linarith [c1.2]⟩ _ ⟨c2, by linarith⟩ (Or.inl c3)
    · obtain ⟨c0, c1, c2, c3⟩ := cellOf_has.mp hy
      rw [cellOf_point]; simp only
      exact ⟨by linarith [c0.1], by linarith [c1.1], by linarith, by linarith [c1.2]⟩
    · obtain ⟨⟨c0, -⟩, ⟨c1, -⟩, c2, c3⟩ := cellOf_has.mp hy
      exact H2 _ _ _ (by linarith) (pos G) (Or.inr c1) c2 c3
  refine window_best_near_E (seen_points best_mem) on_places C g0 ⟨bestLaw, good_of_pos zero_le_one (by norm_num) (by norm_num) (by norm_num), (at_the_law _).le⟩ fun K hK _ => hK.imp id fun n =>
    ⟨⟨⟨0, rfl, ?_⟩, fun i => ?_⟩, n⟩
  · rw [best_chances.1]; exact gone_pos (by norm_num)
  · fin_cases i
    · exact WithBot.bot_ne_coe
    · exact WithBot.bot_ne_coe
    · exact WithBot.bot_ne_coe
    · exact fun e => absurd (WithBot.coe_injective e) (by norm_num)

end Surpyval.MeasureOffsetWindowSquares
