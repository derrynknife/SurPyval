import SurpyvalProofs.MeasureOffsetWindowSquaresSteep
import SurpyvalProofs.MeasureOffsetWindowSquaresSteps

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: a finished cover by its numbers

Theorems 44, 45 and 47 of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows") put into Theorem 48: what inequalities between the numbers of a cover say.

* `CellFloor u w p a b k K n`: `n` is a number of the cell `K`, by Theorem 44, part 4, or by Theorem 47, part 1, with `(h, c, s)` or with `(h, c, s, η)`. `cell_floor_holds`: no good point of the cell has an `S` below
  it.
* `outside_seen`: by the numbers of Theorem 45 `S ≥ g` at each member outside the first cells.
* `seen_settled_by_numbers` (Theorem 48, part 1), `seen_best_by_numbers` (parts 2 and 4) and `seen_none_by_numbers` (part 3).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (members share)
open MeasureWindowCorners (rangeBound)

set_option linter.unusedSectionVars false
set_option autoImplicit false

variable {ι : Type*} [Fintype ι] {u w p : ι → ℝ} {a : ι → WithTop ℝ} {b : ι → WithBot ℝ} {k : ι} {K : Cell} {y : Fin 3 → ℝ}

/-- **The numbers of a cell.** -/
inductive CellFloor (u w p : ι → ℝ) (a : ι → WithTop ℝ) (b : ι → WithBot ℝ) (k : ι) (K : Cell) : ℝ → Prop
  | corners : CellFloor u w p a b k K (rangeBound w p (fun i => K.lowAt (u k) (a k) (u i) (a i) (b i)) fun i => K.highAt (u k) (a k) (u i) (a i) (b i))
  | parabola {g : (Fin 3 → ℝ) → (Fin 3 → ℝ) → ℝ} {H : (Fin 3 → ℝ) → (Fin 3 → ℝ) → (Fin 3 → ℝ) → ℝ} {M D : Matrix (Fin 3) (Fin 3) ℝ} {μ : ℝ} (ε : Fin 3 → ℝ) : K.hi 0 ≠ ⊤ →
      (∀ y, Inner K.lo K.top y → Bends (fun y => restAt u w p a b k K (K.point (hold K.lo K.top y))) y (g y) (H y)) → 0 ≤ μ →
      (∀ y, Inner K.lo K.top y → ∀ j l, |halves K.lo K.top j * halves K.lo K.top l * H y (unit j) (unit l) - M j l| ≤ D j l) → (loweredBy M D μ).PosSemidef →
      CellFloor u w p a b k K (looseLow u w p a b k K +
        floorOf (restAt u w p a b k K (K.point (middle K.lo K.top))) (fun j => halves K.lo K.top j * g (middle K.lo K.top) (unit j)) (loweredBy M D μ) μ ε)
  | byStart {z η0 η1 : ℝ} {g : (Fin 4 → ℝ) → (Fin 4 → ℝ) → ℝ} {H : (Fin 4 → ℝ) → (Fin 4 → ℝ) → (Fin 4 → ℝ) → ℝ} {M D : Matrix (Fin 4) (Fin 4) ℝ} {μ : ℝ} (ε : Fin 4 → ℝ) : K.hi 0 ≠ ⊤ →
      0 < K.l1 → (∀ y, Inner K.lo K.top y → hazardAt (u k) z (K.point y).2.1 (K.point y).2.2 ∈ Icc η0 η1) →
      (∀ q ∈ InFour K η0 η1, Bends (restFour z u w p a b k K) q (g q) (H q)) → 0 ≤ μ →
      (∀ q ∈ InFour K η0 η1, ∀ j l, |halves (lowFour K η0) (topFour K η1) j * halves (lowFour K η0) (topFour K η1) l * H q (unit j) (unit l) - M j l| ≤ D j l) → (loweredBy M D μ).PosSemidef →
      CellFloor u w p a b k K (looseLow u w p a b k K + floorOf (restBy z u w p a b k K (K.point (middle K.lo K.top)) ((η0 + η1) / 2))
        (fun j => halves (lowFour K η0) (topFour K η1) j * g (middle (lowFour K η0) (topFour K η1)) (unit j)) (loweredBy M D μ) μ ε)

/-- **No good point of a cell has an `S` below a number of it.** -/
theorem cell_floor_holds (hp : Placed u w p a b k) (V : K.Valid u a k) {n : ℝ} (F : CellFloor u w p a b k K n) (hy : K.Has y) (hq : Good a (K.point y)) : n ≤ sumAt u w p a b k (K.point y) := by
  cases F with
  | corners => exact cell_squares hp V hy hq
  | parabola ε hK hf hμ hM hT => exact parabola_over_cell hp V hK hf hμ hM hT ε hy hq
  | byStart ε hK hl hη hf hμ hM hT => exact parabola_by_start hp V hK hl hη hf hμ hM hT ε hy hq

/-- **Outside the first cells, by Theorem 45**: for a numbering `σ` of the points from the first age to the last. `high` is infinite, or the pivot says enough from there on; and `low` is 0, or the pivot has no end and
says enough up to there. -/
theorem outside_seen {n : ℕ} (hp : Placed u w p a b k) (σ : Fin n ≃ ι) (order : Antitone (u ∘ σ)) {Λ low g : ℝ} {high : WithTop ℝ} (hΛ0 : 0 < Λ)
    (steep : g ≤ steepLeast (u ∘ σ) (w ∘ σ) (p ∘ σ) (a ∘ σ) (b ∘ σ) Λ) (top : ∀ h1 : ℝ, high = h1 → g ≤ w k * max 0 (1 - exp (-h1) - p k) ^ 2)
    (bottom : low ≤ 0 ∨ b k = ⊥ ∧ g ≤ w k * max 0 (p k - (1 - exp (-low))) ^ 2) :
    ∀ q ∈ inside, Λ ≤ q.2.1 ∨ q.1 < low ∨ high < (q.1 : WithTop ℝ) → g ≤ sumAt u w p a b k q := by
  rintro ⟨h, l, s⟩ ⟨i1, i2, i3, i4⟩ c
  have i1 : 0 < h := i1
  have i2 : 0 < l := i2
  have i3 : 0 ≤ s := le_of_lt i3
  have i4 : s ≤ 1 := le_of_lt i4
  have G := good_of_pos (a := a) i1.le i2 i3 i4
  have least := pivot_least hp G
  have wk := (hp.weight k).le
  have piv : w k * (seenChance (u k) (a k) (u k) (a k) (b k) h l s - p k) ^ 2 ≤ sumAt u w p a b k (h, l, s) := pivot_square_seen hp
  have sq : ∀ {x z : ℝ}, x ≤ |z| → max 0 x ^ 2 ≤ z ^ 2 := fun {x z} h => by
    rw [← sq_abs z]; exact pow_le_pow_left₀ (le_max_left _ _) (max_le (abs_nonneg _) h) 2
  rcases c with c | c | c
  · exact steep.trans (steep_laws_any_order hp σ order hΛ0 c i1 i3 i4)
  · have c : h < low := c
    obtain ⟨e, hg⟩ := bottom.resolve_left (not_le.mpr (i1.trans c))
    refine hg.trans ((mul_le_mul_of_nonneg_left (sq ?_) wk).trans piv)
    rw [least.2 e, abs_sub_comm]
    have : exp (-low) ≤ exp (-h) := exp_le_exp.mpr (neg_le_neg c.le)
    exact le_trans (by linarith) (le_abs_self _)
  · cases high with
    | top => exact absurd c (not_lt.mpr le_top)
    | coe h1 =>
      have c : h1 < h := WithTop.coe_lt_coe.mp c
      refine (top h1 rfl).trans ((mul_le_mul_of_nonneg_left (sq ?_) wk).trans piv)
      have : exp (-h) ≤ exp (-h1) := exp_le_exp.mpr (neg_le_neg c.le)
      have := least.1
      exact le_trans (by linarith) (le_abs_self _)

section Data

variable {κ : Type*} [Finite κ] {E m : ℝ} {x : ι → ℝ} {start : ι → WithBot ℝ} {finish : ι → WithTop ℝ} {f g Λ low : ℝ} {high : WithTop ℝ} {first : κ → Cell}

lemma placed_by (h : Seen E m x w p start finish k) (pl : PlacesOf E m x start finish u a b) : Placed u w p a b k := by
  obtain ⟨rfl, rfl, rfl⟩ := pl; exact h.placed

/-- **Theorem 48, part 1, by numbers**: every cell that is put by has a number of at least `f - δ`. -/
theorem seen_settled_by_numbers (h : Seen E m x w p start finish k) (pl : PlacesOf E m x start finish u a b) {δ : ℝ}
    (C : Covered u w p a b k g Λ low high first fun K => K.Valid u a k ∧ ∃ n, CellFloor u w p a b k K n ∧ f - δ ≤ n) (fg : f < g) (some : ∃ q, Good a q ∧ sumAt u w p a b k q ≤ f) :
    (∀ θ ∈ members E, f - δ ≤ windowSquares x w p start finish θ.1 θ.2.1 θ.2.2) ∧ ∀ ε, ∀ θ ∈ members E, windowSquares x w p start finish θ.1 θ.2.1 θ.2.2 = f + ε →
      ∀ θ' ∈ members E, windowSquares x w p start finish θ.1 θ.2.1 θ.2.2 ≤ windowSquares x w p start finish θ'.1 θ'.2.1 θ'.2.2 + (ε + δ) :=
  window_fit_by_cells h pl C fg some fun _ ⟨V, _, F, hn⟩ _ hy hq => hn.trans (cell_floor_holds (placed_by h pl) V F hy hq)

/-- **Theorem 48, parts 2 and 4, by numbers**: every cell that is put by and reaches one of the sides has a number of at least `g`, or is one of those of part 4. -/
theorem seen_best_by_numbers (h : Seen E m x w p start finish k) (pl : PlacesOf E m x start finish u a b)
    (C : Covered u w p a b k g Λ low high first fun K => K.Valid u a k ∧ (K.Reaches → (∃ n, CellFloor u w p a b k K n ∧ g ≤ n) ∨
      ((∃ i, x i = E ∧ 0 < p i) ∧ ∀ i, start i ≠ (E : WithBot ℝ)) ∧ K.NearE)) (fg : f < g) (some : ∃ q, Good a q ∧ sumAt u w p a b k q ≤ f) :
    ∃ θ ∈ members E, ∀ θ' ∈ members E, windowSquares x w p start finish θ.1 θ.2.1 θ.2.2 ≤ windowSquares x w p start finish θ'.1 θ'.2.1 θ'.2.2 :=
  window_best_near_E h pl C fg some fun _ ⟨V, c⟩ r => (c r).imp_left fun ⟨_, F, hn⟩ _ hy hq => hn.trans (cell_floor_holds (placed_by h pl) V F hy hq)

/-- **Theorem 48, part 3, by numbers**: every cell that is put by and has a member in it has a number of at least `g`. -/
theorem seen_none_by_numbers (h : Seen E m x w p start finish k) (pl : PlacesOf E m x start finish u a b)
    (C : Covered u w p a b k g Λ low high first fun K => K.Valid u a k ∧ ((∃ y, K.Has y ∧ K.point y ∈ inside) → ∃ n, CellFloor u w p a b k K n ∧ g ≤ n)) (fg : f < g)
    (some : ∃ q, Good a q ∧ sumAt u w p a b k q ≤ f) :
    ∀ θ ∈ members E, ∃ θ' ∈ members E, windowSquares x w p start finish θ'.1 θ'.2.1 θ'.2.2 < windowSquares x w p start finish θ.1 θ.2.1 θ.2.2 :=
  window_none_by_cells h pl C fg some fun _ ⟨V, c⟩ r _ hy hq => by
    obtain ⟨_, F, hn⟩ := c r
    exact hn.trans (cell_floor_holds (placed_by h pl) V F hy hq)

end Data

end Surpyval.MeasureOffsetWindowSquares
