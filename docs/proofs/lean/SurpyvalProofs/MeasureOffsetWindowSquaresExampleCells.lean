import SurpyvalProofs.MeasureOffsetWindowSquaresExamples
import SurpyvalProofs.MeasureOffsetWindowSquaresChances
import SurpyvalProofs.MeasureOffsetWindowSquaresSteep

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: examples for a cell, for steep laws and for the parabola

For Theorems 44, 45 and 47 of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows"): that what they ask can be met.

* `example_cell_seen` (Theorem 44, part 4): a cell and the four points of `MeasureOffsetWindowSquaresExamples.lean`.
* `example_steep_seen` (Theorem 45, part 1): a unit that failed at 2 with the chance 1, and one seen from 3/2 on that failed at 3 with the chance 0. The least number is above 0 for every `Λ > 0`.
* `example_parabola_seen`, `example_parabola_by_start_seen` (Theorem 47, part 1): one unit, seen from 3/2 on, and a cell with sides of some length. The numbers that the theorem asks for are there, and the floor that
  they give is above 3/10, by `(h, c, s)` and by `(h, c, s, η)`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N N_closed placeAt)
open MeasureWindowSquares (gone gone_pos gone_zero gone_mono gone_nonneg gone_lt_one)
open MeasureWindowCorners (rangeBound)

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## Theorem 44 -/

/-- **A cell of Theorem 44**: at the law `h = 1`, `λ = s = 1/2` the four points of the first example have `S = 0`, so the number of a cell with this law in it is 0; and that of no cell of the piece is above `S`. -/
theorem example_cell_seen {h0 h1 l0 l1 s0 s1 : ℝ} (a0 : 0 ≤ h0) (a1 : 0 < l0) (a2 : 0 ≤ s0) (a3 : s1 ≤ 1) :
    let K := cellOf h0 h1 l0 l1 s0 s1
    let low := rangeBound (fun _ => 1) (chancesOf bestLaw) (fun i => K.lowAt (agePlaces 2) (fromPlaces 2) (agePlaces i) (fromPlaces i) (toPlaces i))
      fun i => K.highAt (agePlaces 2) (fromPlaces 2) (agePlaces i) (fromPlaces i) (toPlaces i)
    (∀ h ∈ Icc h0 h1, ∀ l ∈ Icc l0 l1, ∀ s ∈ Icc s0 s1, low ≤ sumAt agePlaces (fun _ => 1) (chancesOf bestLaw) fromPlaces toPlaces 2 (h, l, s)) ∧
      (1 ∈ Icc h0 h1 → 1 / 2 ∈ Icc l0 l1 → 1 / 2 ∈ Icc s0 s1 → low = 0) := by
  intro K low
  have all : ∀ h ∈ Icc h0 h1, ∀ l ∈ Icc l0 l1, ∀ s ∈ Icc s0 s1, low ≤ sumAt agePlaces (fun _ => 1) (chancesOf bestLaw) fromPlaces toPlaces 2 (h, l, s) := fun h hh l hl s hs =>
    cell_squares (y := ![h, l, s]) (points_placed best_mem) (cellOf_valid a0 a1.le a2 a3) (cellOf_has.mpr ⟨hh, hl, hs⟩)
      (good_of_pos (a0.trans hh.1) (a1.trans_le hl.1) (a2.trans hs.1) (hs.2.trans a3))
  refine ⟨all, fun c1 c2 c3 => le_antisymm ((all 1 c1 (1 / 2) c2 (1 / 2) c3).trans (at_the_law bestLaw).le) ?_⟩
  exact Finset.sum_nonneg fun i _ => mul_nonneg zero_le_one (sq_nonneg _)

/-! ## Theorem 45 -/

/-- One point before the jump with a chance that none of its laws reaches, or one after it, makes the number of a jump above 0. -/
lemma steepSum_above {n : ℕ} {u w p : Fin n → ℝ} {a : Fin n → WithTop ℝ} {b : Fin n → WithBot ℝ} {Λ : ℝ} {j i : Fin n} {m : ℕ} (hw : ∀ i, 0 < w i) (hj : ∀ H, 0 < H → mostAt Λ (u j) (b j) H < p j)
    (hi : ∀ H, 0 < H → p i < leastAt Λ (u i) (a i) H) (h : j.val < m ∨ ¬i.val < m) (α α' : ℝ) : 0 < steepSum u w p a b Λ m α α' := by
  have n1 : ∀ i (t : ℝ), 0 ≤ w i * max 0 t ^ 2 := fun i t => mul_nonneg (hw i).le (sq_nonneg _)
  have n2 : ∀ i (t : ℝ), 0 < t → 0 < w i * max 0 t ^ 2 := fun i t ht => by rw [max_eq_right ht.le]; exact mul_pos (hw i) (pow_pos ht 2)
  rcases h with h | h
  · exact add_pos_of_pos_of_nonneg (Finset.sum_pos' (fun _ _ => n1 _ _) ⟨j, Finset.mem_filter.mpr ⟨Finset.mem_univ j, h⟩, n2 _ _ (sub_pos.mpr (hj _ (exp_pos _)))⟩)
      (Finset.sum_nonneg fun _ _ => n1 _ _)
  · exact add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun _ _ => n1 _ _)
      (Finset.sum_pos' (fun _ _ => n1 _ _) ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, h⟩, n2 _ _ (sub_pos.mpr (hi _ (exp_pos _)))⟩)

/-- **The number of Theorem 45 can be above 0**, here for each `Λ`. -/
theorem example_steep_seen {Λ : ℝ} (hΛ : 0 < Λ) :
    let low := steepLeast ![1 / 2, 0] (fun _ => 1) ![1, 0] ![⊤, ((3 / 4 : ℝ) : WithTop ℝ)] (fun _ => ⊥) Λ
    0 < low ∧ ∀ h l s : ℝ, 0 < h → Λ ≤ l → 0 ≤ s → s ≤ 1 → low ≤ seenSquares ![1 / 2, 0] (fun _ => 1) ![1, 0] ![⊤, ((3 / 4 : ℝ) : WithTop ℝ)] (fun _ => ⊥) 1 h l s := by
  intro low
  have hp : Placed ![1 / 2, 0] (fun _ => 1) ![1, 0] ![⊤, ((3 / 4 : ℝ) : WithTop ℝ)] (fun _ => ⊥) 1 :=
    { nonneg := fun i => by fin_cases i <;> norm_num
      start := fun i => by
        fin_cases i
        · exact WithTop.coe_lt_top _
        · exact WithTop.coe_lt_coe.mpr (by norm_num)
      finish := fun i => WithBot.bot_lt_coe _
      last := fun i => by intro _ e; exact absurd e WithBot.bot_ne_coe
      known := fun i => by intro _ e; exact absurd e WithBot.bot_ne_coe
      pivot := by norm_num
      weight := fun _ => one_pos
      chance := fun i => by fin_cases i <;> norm_num }
  refine ⟨?_, fun h l s hh hl s0 s1 => steep_laws_seen hp (fun i j hij => by fin_cases i <;> fin_cases j <;> first | exact absurd hij (by decide) | norm_num) hΛ hl hh s0 s1⟩
  have each : ∀ (m : ℕ) (α α' : ℝ), 0 < steepSum ![1 / 2, 0] (fun _ => 1) ![1, 0] ![⊤, ((3 / 4 : ℝ) : WithTop ℝ)] (fun _ => ⊥) Λ m α α' := fun m α α' => by
    refine steepSum_above (j := 0) (i := 1) (fun _ => one_pos) (fun H _ => gone_lt_one H) (fun H hH => gone_pos (mul_pos hH (sub_pos.mpr (exp_lt_one_iff.mpr ?_)))) ?_ α α'
    · exact neg_neg_of_pos (mul_pos hΛ (show (0 : ℝ) < 3 / 4 - 0 by norm_num))
    · rcases Nat.eq_zero_or_pos m with rfl | hm
      · exact Or.inr (Nat.not_lt_zero _)
      · exact Or.inl hm
  exact (Finset.lt_inf'_iff _).mpr fun m hm => lt_min (each m _ _) (each m _ _)

/-! ## Theorem 47 -/

section Parabola

variable {n : ℕ}

/-- One unit, with the chance 0: its place, and that of its start at 3/2. -/
noncomputable def alonePlace : Fin 1 → ℝ := fun _ => 0
noncomputable def aloneStart : Fin 1 → WithTop ℝ := fun _ => ((3 / 4 : ℝ) : WithTop ℝ)

/-- The cell `9/10 ≤ h ≤ 11/10`, `1/2 ≤ c ≤ 1`, `0 ≤ s ≤ 1/2` of the fast piece. -/
noncomputable def aloneCell : Cell := ⟨⟨.fast, 0, 1⟩, ![9 / 10, 1 / 2, 0], ![((11 / 10 : ℝ) : WithTop ℝ), ((1 : ℝ) : WithTop ℝ), ((1 / 2 : ℝ) : WithTop ℝ)]⟩

lemma alone_placed : Placed alonePlace (fun _ => 1) (fun _ => 0) aloneStart (fun _ => ⊥) 0 where
  nonneg _ := le_rfl
  start _ := WithTop.coe_lt_coe.mpr (by norm_num [alonePlace])
  finish _ := WithBot.bot_lt_coe _
  last _ := by intro _ e; exact absurd e WithBot.bot_ne_coe
  known _ := by intro _ e; exact absurd e WithBot.bot_ne_coe
  pivot := by norm_num [alonePlace]
  weight _ := one_pos
  chance _ := ⟨le_rfl, zero_le_one⟩

lemma alone_valid : aloneCell.Valid alonePlace aloneStart 0 where
  fits :=
    { low := le_rfl
      order := zero_le_one
      high := le_rfl
      starts := fun _ => Or.inr ⟨3 / 4, rfl, by norm_num [aloneCell]⟩
      ages := fun _ => Or.inr (by norm_num [alonePlace])
      kind := ⟨fun h => absurd h (by decide), fun h => by
        have : (1 : ℝ) ≤ 0 * (3 / 4) := h
        norm_num at this⟩ }
  height := show (0 : ℝ) ≤ 9 / 10 by norm_num
  rate := show (0 : ℝ) ≤ 1 / 2 by norm_num
  rate_end := WithTop.coe_ne_top
  slow e := absurd e (by decide)
  low := le_rfl
  high := WithTop.coe_le_coe.mpr (show (1 / 2 : ℝ) ≤ 1 by norm_num)

lemma alone_top : aloneCell.top = ![11 / 10, 1, 1 / 2] := by ext j; fin_cases j <;> rfl
lemma alone_hold (y : Fin 3 → ℝ) : hold aloneCell.lo aloneCell.top y = y := by
  ext j; rw [hold, ite_eq_right]; rw [alone_top]; fin_cases j <;> norm_num [aloneCell]

/-- Inside the cell. -/
lemma alone_inner {y : Fin 3 → ℝ} (hy : Inner aloneCell.lo aloneCell.top y) : (9 / 10 < y 0 ∧ y 0 < 11 / 10) ∧ (1 / 2 < y 1 ∧ y 1 < 1) ∧ 0 < y 2 ∧ y 2 < 1 / 2 := by
  have h : ∀ j, aloneCell.lo j < y j ∧ y j < aloneCell.top j := fun j => (hy j).resolve_left fun e => by
    have := e.1; rw [alone_top] at this; revert this; fin_cases j <;> norm_num [aloneCell]
  rw [alone_top] at h
  exact ⟨h 0, h 1, h 2⟩

lemma alone_firm : firm alonePlace aloneCell = Finset.univ ∧ loose alonePlace aloneCell = ∅ := by
  have : ∀ i, ¬(aloneCell.lo 2 * alonePlace i < 1 ∧ 1 ≤ aloneCell.s1 * alonePlace i) := fun i h => by
    have := h.2; rw [alonePlace, mul_zero] at this; norm_num at this
  exact ⟨Finset.filter_true_of_mem fun i _ => this i, Finset.filter_false_of_mem fun i _ => this i⟩

lemma alone_rest {h l s : ℝ} (hh : 0 ≤ h) (hl : 0 < l) (s0 : 0 ≤ s) (s1 : s ≤ 1) :
    restAt alonePlace (fun _ => 1) (fun _ => 0) aloneStart (fun _ => ⊥) 0 aloneCell (h, l, s) = gone h ^ 2 := by
  have := (pivot_least alone_placed (good_of_pos hh hl s0 s1)).2 rfl
  rw [restAt, alone_firm.1, Fin.sum_univ_one]
  simp only
  rw [this, gone]; ring

lemma alone_by_start {h l s η : ℝ} (hη : η ≠ 1) : restBy (3 / 4) alonePlace (fun _ => 1) (fun _ => 0) aloneStart (fun _ => ⊥) 0 aloneCell (h, l, s) η = gone h ^ 2 := by
  have e : hazardBy (3 / 4) η 0 l s ((3 / 4 : ℝ) : WithTop ℝ) = η := ite_eq_left rfl
  have r : ratioBy (3 / 4) η 0 ((3 / 4 : ℝ) : WithTop ℝ) ((3 / 4 : ℝ) : WithTop ℝ) 0 l s = 1 := by
    rw [ratioBy, e, hazardAt_pivot (by simp), div_self (sub_ne_zero.mpr hη.symm)]
  have c : chanceBy (3 / 4) η 0 ((3 / 4 : ℝ) : WithTop ℝ) 0 ((3 / 4 : ℝ) : WithTop ℝ) ⊥ h l s = gone h := by
    unfold chanceBy
    rw [ite_eq_right (by norm_num)]
    simp only
    rw [r, mul_one]
  rw [restBy, alone_firm.1, Fin.sum_univ_one]
  change 1 * (chanceBy (3 / 4) η 0 ((3 / 4 : ℝ) : WithTop ℝ) 0 ((3 / 4 : ℝ) : WithTop ℝ) ⊥ h l s - 0) ^ 2 = _
  rw [c]; ring

lemma alone_middle : aloneCell.point (middle aloneCell.lo aloneCell.top) = (1, 1, 1 / 4) := by
  rw [alone_top]; norm_num [aloneCell, Cell.point, middle, Kind.rate]

lemma alone_by_start_at (q : ℝ × ℝ × ℝ) {η : ℝ} (hη : η ≠ 1) :
    restBy (3 / 4) alonePlace (fun _ => 1) (fun _ => 0) aloneStart (fun _ => ⊥) 0 aloneCell q η = gone q.1 ^ 2 := alone_by_start hη

/-- The square of the chance of the pivot, by its slopes and second derivatives. -/
lemma pivot_bends (y : Fin (n + 1) → ℝ) :
    Bends (fun q : Fin (n + 1) → ℝ => gone (q 0) ^ 2) y (fun d => 2 * gone (y 0) * exp (-y 0) * d 0) fun d d' => 2 * exp (-y 0) * (2 * exp (-y 0) - 1) * d 0 * d' 0 := by
  have e1 : ∀ t : ℝ, HasDerivAt (fun t : ℝ => exp (-t)) (-exp (-t)) t := fun t => by simpa using (hasDerivAt_id t).neg.exp
  have g1 : ∀ t : ℝ, HasDerivAt gone (exp (-t)) t := fun t => by
    have : HasDerivAt (fun t : ℝ => 1 - exp (-t)) (exp (-t)) t := by simpa using (e1 t).const_sub 1
    exact this
  have d1 : ∀ t : ℝ, HasDerivAt (fun t => gone t ^ 2) (2 * gone t * exp (-t)) t := fun t => ((g1 t).pow 2).congr_deriv (by push_cast; ring)
  have d2 : HasDerivAt (fun t => 2 * gone t * exp (-t)) (2 * exp (-y 0) * (2 * exp (-y 0) - 1)) (y 0) :=
    (((g1 (y 0)).const_mul 2).mul (e1 (y 0))).congr_deriv (by rw [gone]; ring)
  exact ((bends_linear (x := y) (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin (n + 1) => ℝ) 0)).by (Eventually.of_forall d1) d2).congr (fun u => by simp) fun u v => by simp

/-- `M = 0`, `D` and `μ`: only the height matters, and the half of its side is 1/10. -/
noncomputable def spareOf (n : ℕ) : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ := Matrix.of fun j l => if j = 0 ∧ l = 0 then 1 / 100 else 0

lemma spare_semidef : (loweredBy 0 (spareOf n) (1 / 100)).PosSemidef := by
  have e : loweredBy 0 (spareOf n) (1 / 100) = diagonal fun j => 1 / 100 - ∑ l, spareOf n j l := by
    ext j l; rcases eq_or_ne j l with rfl | c
    · simp [loweredBy]; ring
    · simp [loweredBy, diagonal_apply_ne _ c, one_apply_ne c]
  rw [e]
  refine PosSemidef.diagonal fun j => ?_
  rcases eq_or_ne j 0 with rfl | c
  · simp [spareOf]
  · simp [spareOf, c]

lemma height_bounds {h : ℝ} (h0 : 9 / 10 ≤ h) : |2 * exp (-h) * (2 * exp (-h) - 1)| ≤ 1 := by
  have a := exp_pos (-h)
  have b : exp (-h) ≤ 1 := exp_le_one_iff.mpr (by linarith)
  have c : exp (-h) ≤ 1 / 2 := by
    have := add_one_le_exp h
    have k : 0 < exp h := exp_pos h
    rw [exp_neg, inv_le_comm₀ k (by norm_num)]
    have := exp_le_exp.mpr h0
    have q : (1 : ℝ) + 9 / 10 + (9 / 10) ^ 2 / 2 ≤ exp (9 / 10) := quadratic_le_exp_of_nonneg (by norm_num)
    norm_num at q ⊢; linarith
  rw [abs_le]; constructor <;> nlinarith

lemma spare_enough {lo hi y : Fin (n + 1) → ℝ} (l0 : lo 0 = 9 / 10) (h0 : hi 0 = 11 / 10) (hy : lo 0 ≤ y 0) (j l : Fin (n + 1)) :
    |halves lo hi j * halves lo hi l * (2 * exp (-y 0) * (2 * exp (-y 0) - 1) * unit j 0 * unit l 0) - (0 : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ) j l| ≤ spareOf n j l := by
  rw [Matrix.zero_apply, sub_zero]
  rcases eq_or_ne j 0 with rfl | c
  · rcases eq_or_ne l 0 with rfl | c'
    · have b := height_bounds (l0 ▸ hy)
      have e : halves lo hi 0 = 1 / 10 := by rw [halves, l0, h0]; norm_num
      rw [e, unit_self, mul_one, mul_one, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 10 * (1 / 10))]
      simp only [spareOf, of_apply, and_self, ite_true]
      linarith
    · rw [unit_ne c'.symm]; simp [spareOf, c']
  · rw [unit_ne c.symm]; simp [spareOf, c]

/-- The floor at `ε = 0`, for no more than four numbers. -/
lemma spare_floor {lo hi : Fin (n + 1) → ℝ} (l0 : lo 0 = 9 / 10) (h0 : hi 0 = 11 / 10) (hn : n ≤ 3) :
    3 / 10 ≤ floorOf (gone 1 ^ 2) (fun j => halves lo hi j * (2 * gone (middle lo hi 0) * exp (-middle lo hi 0) * unit j 0)) (loweredBy 0 (spareOf n) (1 / 100)) (1 / 100) 0 := by
  have e : halves lo hi 0 = 1 / 10 := by rw [halves, l0, h0]; norm_num
  have m : middle lo hi 0 = 1 := by rw [middle, l0, h0]; norm_num
  have y1 : 36 / 100 < exp (-1) := by have := exp_neg_one_gt_d9; linarith
  have y2 : exp (-1) < 37 / 100 := by have := exp_neg_one_lt_d9; linarith
  have n3 : (n : ℝ) ≤ 3 := by exact_mod_cast hn
  rw [floorOf]
  simp only [dotProduct_zero, mulVec_zero, add_zero, Pi.zero_apply, mul_zero]
  rw [Finset.sum_eq_single 0 (fun j _ c => by rw [unit_ne c.symm]; simp) (fun c => absurd (Finset.mem_univ _) c), e, m, unit_self, mul_one, gone, abs_of_nonneg (by nlinarith)]
  push_cast
  nlinarith

/-- **The numbers of Theorem 47, part 1, can be met**, and the floor is above 3/10: so `S ≥ 3/10` all over the cell. -/
theorem example_parabola_seen : ∃ (g : (Fin 3 → ℝ) → (Fin 3 → ℝ) → ℝ) (H : (Fin 3 → ℝ) → (Fin 3 → ℝ) → (Fin 3 → ℝ) → ℝ) (M D : Matrix (Fin 3) (Fin 3) ℝ) (μ : ℝ), 0 ≤ μ ∧
    (∀ y, Inner aloneCell.lo aloneCell.top y →
      Bends (fun y => restAt alonePlace (fun _ => 1) (fun _ => 0) aloneStart (fun _ => ⊥) 0 aloneCell (aloneCell.point (hold aloneCell.lo aloneCell.top y))) y (g y) (H y)) ∧
    (∀ y, Inner aloneCell.lo aloneCell.top y → ∀ j l, |halves aloneCell.lo aloneCell.top j * halves aloneCell.lo aloneCell.top l * H y (unit j) (unit l) - M j l| ≤ D j l) ∧
    (loweredBy M D μ).PosSemidef ∧
    3 / 10 ≤ looseLow alonePlace (fun _ => 1) (fun _ => 0) aloneStart (fun _ => ⊥) 0 aloneCell +
      floorOf (restAt alonePlace (fun _ => 1) (fun _ => 0) aloneStart (fun _ => ⊥) 0 aloneCell (aloneCell.point (middle aloneCell.lo aloneCell.top)))
        (fun j => halves aloneCell.lo aloneCell.top j * g (middle aloneCell.lo aloneCell.top) (unit j)) (loweredBy M D μ) μ 0 := by
  have t0 : aloneCell.top 0 = 11 / 10 := rfl
  have b0 : aloneCell.lo 0 = 9 / 10 := rfl
  refine ⟨fun y d => 2 * gone (y 0) * exp (-y 0) * d 0, fun y d d' => 2 * exp (-y 0) * (2 * exp (-y 0) - 1) * d 0 * d' 0, 0, spareOf 2, 1 / 100, by norm_num, fun y hy => ?_, fun y hy j l => ?_,
    spare_semidef, ?_⟩
  · refine (pivot_bends y).near ?_
    obtain ⟨⟨c0, -⟩, ⟨c1, -⟩, c2, c3⟩ := alone_inner hy
    have up : ∀ j, 0 < y j → ∀ᶠ r : Fin 3 → ℝ in 𝓝 y, 0 < r j := fun j hj => (isOpen_lt continuous_const (continuous_apply j)).mem_nhds hj
    have s1 : ∀ᶠ r : Fin 3 → ℝ in 𝓝 y, r 2 < 1 := (isOpen_lt (continuous_apply 2) continuous_const).mem_nhds (show y 2 < 1 by linarith)
    filter_upwards [up 0 (by linarith), up 1 (by linarith), up 2 c2, s1] with r r0 r1 r2 r3
    rw [alone_hold]
    exact alone_rest r0.le (add_pos r1 r2) r2.le r3.le
  · exact spare_enough b0 t0 (hy.within 0).1 j l
  · have R : looseLow alonePlace (fun _ => 1) (fun _ => 0) aloneStart (fun _ => ⊥) 0 aloneCell = 0 := by rw [looseLow, alone_firm.2, Finset.sum_empty]
    have S : restAt alonePlace (fun _ => 1) (fun _ => 0) aloneStart (fun _ => ⊥) 0 aloneCell (aloneCell.point (middle aloneCell.lo aloneCell.top)) = gone 1 ^ 2 := by
      rw [alone_middle]; exact alone_rest zero_le_one one_pos (by norm_num) (by norm_num)
    rw [R, S, zero_add]
    exact spare_floor b0 t0 (by norm_num)

/-- **And by `(h, c, s, η)`**, with `η` between 0 and 3/4 in the place of `e` at the start: the floor is above 3/10 too. -/
theorem example_parabola_by_start_seen : ∃ (g : (Fin 4 → ℝ) → (Fin 4 → ℝ) → ℝ) (H : (Fin 4 → ℝ) → (Fin 4 → ℝ) → (Fin 4 → ℝ) → ℝ) (M D : Matrix (Fin 4) (Fin 4) ℝ) (μ : ℝ), 0 ≤ μ ∧
    0 < aloneCell.l1 ∧ (∀ y, Inner aloneCell.lo aloneCell.top y → hazardAt 0 (3 / 4) (aloneCell.point y).2.1 (aloneCell.point y).2.2 ∈ Icc (0 : ℝ) (3 / 4)) ∧
    (∀ q ∈ InFour aloneCell 0 (3 / 4), Bends (restFour (3 / 4) alonePlace (fun _ => 1) (fun _ => 0) aloneStart (fun _ => ⊥) 0 aloneCell) q (g q) (H q)) ∧
    (∀ q ∈ InFour aloneCell 0 (3 / 4), ∀ j l,
      |halves (lowFour aloneCell 0) (topFour aloneCell (3 / 4)) j * halves (lowFour aloneCell 0) (topFour aloneCell (3 / 4)) l * H q (unit j) (unit l) - M j l| ≤ D j l) ∧
    (loweredBy M D μ).PosSemidef ∧
    3 / 10 ≤ looseLow alonePlace (fun _ => 1) (fun _ => 0) aloneStart (fun _ => ⊥) 0 aloneCell +
      floorOf (restBy (3 / 4) alonePlace (fun _ => 1) (fun _ => 0) aloneStart (fun _ => ⊥) 0 aloneCell (aloneCell.point (middle aloneCell.lo aloneCell.top)) ((0 + 3 / 4) / 2))
        (fun j => halves (lowFour aloneCell 0) (topFour aloneCell (3 / 4)) j * g (middle (lowFour aloneCell 0) (topFour aloneCell (3 / 4))) (unit j)) (loweredBy M D μ) μ 0 := by
  have t0 : topFour aloneCell (3 / 4) 0 = 11 / 10 := rfl
  have b0 : lowFour aloneCell 0 0 = 9 / 10 := rfl
  refine ⟨fun y d => 2 * gone (y 0) * exp (-y 0) * d 0, fun y d d' => 2 * exp (-y 0) * (2 * exp (-y 0) - 1) * d 0 * d' 0, 0, spareOf 3, 1 / 100, by norm_num, ?_, fun y hy => ?_, fun q hq => ?_, fun q hq j l => ?_,
    spare_semidef, ?_⟩
  · change (0 : ℝ) < aloneCell.c1 + aloneCell.s1
    norm_num [Cell.c1, Cell.s1, aloneCell]
  · obtain ⟨-, ⟨c1, -⟩, c2, c3⟩ := alone_inner hy
    have l0 : 1 / 2 ≤ y 1 + y 2 := by linarith
    refine ⟨hazardAt_from_zero, ?_⟩
    change hazardAt 0 (3 / 4) (y 1 + y 2) (y 2) ≤ 3 / 4
    have n1 : 3 / 4 ≤ N 0 (3 / 4) (y 2) := by
      have a : N 0 (3 / 4) 0 = 3 / 4 := by rw [N]; simp
      have b := (MeasureOffsetSquares.N_rises (v := 0) (u := 3 / 4) le_rfl (by norm_num) c2 (by linarith)).1.2
      rw [a] at b; exact b.le
    rw [hazardAt_in (by linarith)]
    have x := add_one_le_exp (3 / 8 : ℝ)
    have : exp (-(3 / 8 : ℝ)) ≤ 3 / 4 := by rw [exp_neg, inv_le_comm₀ (exp_pos _) (by norm_num)]; linarith
    exact (exp_le_exp.mpr (by nlinarith)).trans this
  · refine (pivot_bends q).near ?_
    have : ∀ᶠ r : Fin 4 → ℝ in 𝓝 q, r 3 < 1 := (isOpen_lt (continuous_apply 3) continuous_const).mem_nhds (show q 3 < 1 from (hq.within (Fin.last 3)).2.trans_lt (by change (3 / 4 : ℝ) < 1; norm_num))
    filter_upwards [this] with r hr
    rw [restFour, alone_hold]
    have e : (aloneCell.point (Fin.init (α := fun _ => ℝ) r)).1 = r 0 := rfl
    rw [← e]
    exact alone_by_start_at _ (ne_of_lt hr)
  · exact spare_enough b0 t0 (hq.within 0).1 j l
  · have R : looseLow alonePlace (fun _ => 1) (fun _ => 0) aloneStart (fun _ => ⊥) 0 aloneCell = 0 := by rw [looseLow, alone_firm.2, Finset.sum_empty]
    have S : restBy (3 / 4) alonePlace (fun _ => 1) (fun _ => 0) aloneStart (fun _ => ⊥) 0 aloneCell (aloneCell.point (middle aloneCell.lo aloneCell.top)) ((0 + 3 / 4) / 2) = gone 1 ^ 2 := by
      rw [alone_middle]; exact alone_by_start (by norm_num)
    rw [R, S, zero_add]
    exact spare_floor b0 t0 le_rfl

end Parabola

end Surpyval.MeasureOffsetWindowSquares
