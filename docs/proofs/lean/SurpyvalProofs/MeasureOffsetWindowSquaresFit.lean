import SurpyvalProofs.MeasureOffsetWindowSquaresCover
import SurpyvalProofs.MeasureOffsetSquaresEdge

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: the fit in hand

Theorem 48 of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows"). The points are those of `Seen`: ages, each with a window of its own, a plotted chance and
a weight. A member is a Weibull with an offset below `E`, `(γ, α, β)` in `members E`, and `windowSquares` its sum of squares, with the chances given the windows.

`Covered` is what the theorem starts from: `S ≥ g` at each member with a `λ` of `Λ` or more or with an `h` outside `[h⁻, h⁺]`; finitely many first cells that have every other member; and each of
them dealt with in finitely many steps (`Finished`), where every cell that is put by in the end has the property `Put`. What is asked of the cells that are put by is asked of every cell
with the property `Put`, at its good points (`Good`: in the box, and not in `Z`; each point of a cell has a finite `h`).

* **Part 1**, `window_fit_by_cells`; **part 2**, `window_best_by_cells`; **part 3**, `window_none_by_cells`; **part 4**, `window_best_near_E`, which rests on `lower_near_E`: at `s = 1`, with
  `0 < λ < 1`, some `s` slightly below 1 has a lower `S`.
* `first_cells_cover`: the pieces between the cuts can be the first cells.
* `Cell.Reaches`: the cell has a point with `h = 0`, `λ = 0`, `s = 0` or `s = 1`, or goes to `h = ∞`.

All of it is about exact numbers. A bound on the rounding is not proven.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (share members edge_chance_slow chance chance_in G)
open MeasureWindowSquares (gone)
open MeasureWindowKappa

set_option linter.unusedSectionVars false
set_option autoImplicit false

variable {ι : Type*} [Fintype ι]

/-! ## Next to the first failure -/

section Edge

variable {v l h : ℝ} {A a : WithTop ℝ} {b : WithBot ℝ}

lemma at_one_place (hv : 0 ≤ v) (hv1 : v < 1) (hl : 0 < l) (a : WithTop ℝ) : Tendsto (fun s => hazardFrom v l s a) (𝓝[<] 1) (𝓝 (hazardFrom v l 1 a)) := by
  have c := hazardFrom_continuous (a := a) hv hv1 ((0 : ℝ), l, (1 : ℝ)) ⟨hl, zero_le_one, le_rfl⟩
  have t : Tendsto (fun s : ℝ => ((0 : ℝ), l, s)) (𝓝[<] 1) (𝓝[{q : ℝ × ℝ × ℝ | 0 < q.2.1 ∧ 0 ≤ q.2.2 ∧ q.2.2 ≤ 1}] ((0 : ℝ), l, (1 : ℝ))) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨((by fun_prop : Continuous fun s : ℝ => ((0 : ℝ), l, s)).tendsto 1).mono_left nhdsWithin_le_nhds, ?_⟩
    filter_upwards [Ioo_mem_nhdsLT zero_lt_one] with s hs using ⟨hl, hs.1.le, hs.2.le⟩
  exact c.tendsto.comp t

/-- The chance at `E`, where its start is before `E`, goes to 0 as a number above 0 times the hazard there. -/
lemma edge_goes (hv : 0 ≤ v) (hv1 : v < 1) (hA : (v : WithTop ℝ) < A) (ha : ((1 : ℝ) : WithTop ℝ) < a) (hb : b < ((1 : ℝ) : WithBot ℝ)) (h0 : 0 < h) (l0 : 0 < l) :
    ∃ c, 0 < c ∧ Tendsto (fun s => seenChance v A 1 a b h l s / hazardAt v 1 l s) (𝓝[<] 1) (𝓝 c) := by
  have D := (tendsto_const_nhds (x := (1 : ℝ))).sub (at_one_place hv hv1 l0 A)
  have D1 : 0 < 1 - hazardFrom v l 1 A := pivot_pos l0 (by linarith) hA
  have T0 : Tendsto (fun s => hazardAt v 1 l s) (𝓝[<] 1) (𝓝 0) := by
    have := at_one_place hv hv1 l0 ((1 : ℝ) : WithTop ℝ)
    rwa [hazardFrom_coe, hazardAt_out (by simp)] at this
  have gone_by : ∀ᶠ s in 𝓝[<] (1 : ℝ), hazardFrom v l s a = 0 := by
    cases a with
    | top => exact Eventually.of_forall fun s => rfl
    | coe y =>
      have hy := WithTop.coe_lt_coe.mp ha
      refine nhdsWithin_le_nhds ?_
      filter_upwards [(isOpen_lt continuous_const (by fun_prop) : IsOpen {s : ℝ | 1 < s * y}).mem_nhds (show 1 < 1 * y by linarith)] with s hs using hazardAt_out (le_of_lt hs)
  have R : ∀ᶠ s in 𝓝[<] (1 : ℝ), ∀ y, ratioTo v A a y l s = hazardAt v y l s / (1 - hazardFrom v l s A) := by
    filter_upwards [gone_by] with s hs y
    rw [ratio_of_ne l0.ne', hs, sub_zero]
  have ρ0 : Tendsto (fun s => hazardAt v 1 l s / (1 - hazardFrom v l s A)) (𝓝[<] 1) (𝓝 0) := by have := T0.div D D1.ne'; rwa [zero_div] at this
  have small : Tendsto (fun s => kappa (h * (hazardAt v 1 l s / (1 - hazardFrom v l s A)))) (𝓝[<] 1) (𝓝 0) := by
    have := (continuous_kappa.tendsto _).comp (ρ0.const_mul h); rwa [mul_zero, kappa_zero] at this
  have below : ∀ᶠ s in 𝓝[<] (1 : ℝ), s * 1 < 1 := by filter_upwards [self_mem_nhdsWithin] with s hs; rwa [mul_one]
  cases b with
  | bot =>
    refine ⟨h * (1 - hazardFrom v l 1 A)⁻¹ * exp 0, by positivity, (((D.inv₀ D1.ne').const_mul h).mul ((continuous_exp.tendsto _).comp small)).congr' ?_⟩
    filter_upwards [R, below] with s hs h1
    have t := (exp_pos (-(l * MeasureOffsetSquares.N v 1 s))).ne'
    rw [chance_no_end h1, hs, gone_by_kappa, Function.comp_apply, hazardAt_in h1]
    field_simp
  | coe c =>
    have hc := WithBot.coe_lt_coe.mp hb
    have S1 : Tendsto (fun s => hazardAt v c l s / (1 - hazardFrom v l s A)) (𝓝[<] 1) (𝓝 (hazardAt v c l 1 / (1 - hazardFrom v l 1 A))) := (at_one_place hv hv1 l0 (c : WithTop ℝ)).div D D1.ne'
    have σ0 : 0 < hazardAt v c l 1 / (1 - hazardFrom v l 1 A) := div_pos (by rw [hazardAt_in (by linarith)]; exact exp_pos _) D1
    refine ⟨(1 - hazardFrom v l 1 A)⁻¹ * (hazardAt v c l 1 / (1 - hazardFrom v l 1 A))⁻¹ * exp (0 - kappa (h * (hazardAt v c l 1 / (1 - hazardFrom v l 1 A)))), by positivity,
      (((D.inv₀ D1.ne').mul (S1.inv₀ σ0.ne')).mul ((continuous_exp.tendsto _).comp (small.sub ((continuous_kappa.tendsto _).comp (S1.const_mul h))))).congr' ?_⟩
    filter_upwards [R, below] with s hs h1
    have t := (exp_pos (-(l * MeasureOffsetSquares.N v 1 s))).ne'
    rw [seen_by_kappa h1, hs, hs, Function.comp_apply, hazardAt_in h1]
    simp only [Function.comp_apply]
    rw [div_eq_mul_inv (_ / _) (_ / _), div_eq_mul_inv (exp _) (1 - _)]
    field_simp

/-- For `0 < λ < 1` the hazard at `E` goes to 0 more slowly than `1 - s`. -/
lemma edge_slow (hv : 0 ≤ v) (hv1 : v < 1) (l0 : 0 < l) (l1 : l < 1) : Tendsto (fun s => (1 - s) / hazardAt v 1 l s) (𝓝[<] 1) (𝓝 0) := by
  refine squeeze_zero' ?_ ?_ (edge_chance_slow hv hv1 0 l0 l1)
  · filter_upwards [self_mem_nhdsWithin] with s hs using div_nonneg (sub_nonneg.mpr (le_of_lt hs)) hazardAt_from_zero
  · filter_upwards [self_mem_nhdsWithin] with s hs
    have hs : s < 1 := hs
    have h1 : s * 1 < 1 := by linarith
    have e : chance v 1 0 l s ≤ hazardAt v 1 l s := by
      rw [chance_in h1, hazardAt_in h1, G, zero_sub]; linarith [add_one_le_exp (-exp (-(l * MeasureOffsetSquares.N v 1 s)))]
    exact div_le_div_of_nonneg_left (sub_nonneg.mpr hs.le) (by rw [chance_in h1]; exact MeasureOffsetSquares.G_pos _) e

variable {u w p : ι → ℝ} {c : ι → WithTop ℝ} {d : ι → WithBot ℝ} {k : ι}

/-- **Next to the side `s = 1`**: where a point with `u i = 1` has `p i > 0`, no start is at `E`, and `0 < λ < 1`, `S` is lower at every `s` slightly below 1 than at `s = 1`. -/
theorem lower_near_E (hp : Placed u w p c d k) (lifted : ∃ i, u i = 1 ∧ 0 < p i) (apart : ∀ i, c i ≠ ((1 : ℝ) : WithTop ℝ)) (h0 : 0 < h) (l0 : 0 < l) (l1 : l < 1) :
    ∀ᶠ s in 𝓝[<] 1, seenSquares u w p c d k h l s < seenSquares u w p c d k h l 1 := by
  have hv := hp.nonneg k
  have hv1 := hp.pivot
  set F : ℝ → ℝ := fun s => hazardAt (u k) 1 l s with hF
  have slow : Tendsto (fun s => (1 - s) / F s) (𝓝[<] 1) (𝓝 0) := edge_slow hv hv1 l0 l1
  have pos : ∀ᶠ s in 𝓝[<] 1, 0 < F s := by
    filter_upwards [self_mem_nhdsWithin] with s hs
    have hs : s < 1 := hs
    rw [hF]; simp only; rw [hazardAt_in (by linarith)]; exact exp_pos _
  have F0 : Tendsto F (𝓝[<] 1) (𝓝 0) := by
    have := at_one_place hv hv1 l0 ((1 : ℝ) : WithTop ℝ)
    rwa [hazardFrom_coe, hazardAt_out (by simp)] at this
  have clear : ∀ i, Clear 1 (c i) := fun i => by
    cases e : c i with
    | top => trivial
    | coe y => exact fun q => apart i (by rw [e, ← q, one_mul])
  -- each square's change, measured by that hazard
  have each : ∀ i, ∃ r, r ≤ 0 ∧ (u i = 1 → 0 < p i → r < 0) ∧
      Tendsto (fun s => (w i * (seenChance (u k) (c k) (u i) (c i) (d i) h l s - p i) ^ 2 - w i * (seenChance (u k) (c k) (u i) (c i) (d i) h l 1 - p i) ^ 2) / F s) (𝓝[<] 1) (𝓝 r) :=
    fun i => by
    rcases lt_trichotomy (u i) 1 with q | q | q
    · refine ⟨0, le_rfl, fun e => absurd e q.ne, ?_⟩
      have g := chance_smooth_in_law (s := 1) zero_le_one l0.le (by linarith) (hp.start k) (hp.start i) (hp.finish i) (by linarith [q.ne] : (1 : ℝ) * u i ≠ 1) (clear k) (clear i)
        (fun e => absurd e l0.ne') h
      have g : DifferentiableAt ℝ (fun s => seenChance (u k) (c k) (u i) (c i) (d i) h l s) 1 :=
        (ContDiffAt.comp (g := fun q : ℝ × ℝ => seenChance (u k) (c k) (u i) (c i) (d i) h q.1 q.2) (f := fun s : ℝ => (l, s)) 1 g (by fun_prop)).differentiableAt one_ne_zero
      have t := ((((g.sub_const (p i)).pow 2).const_mul (w i)).hasDerivAt.tendsto_slope.mono_left (nhdsWithin_mono 1 (fun s hs => ne_of_lt hs))).mul slow.neg
      rw [neg_zero, mul_zero] at t
      refine t.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with s hs
      have hs : s - 1 ≠ 0 := (sub_neg.mpr hs).ne
      rw [slope_def_field, ← neg_div, neg_sub, div_mul_div_comm, mul_comm (s - 1) (F s), mul_div_mul_right _ _ hs]; rfl
    · obtain ⟨κ, κ0, t⟩ := edge_goes (A := c k) (a := c i) (b := d i) hv hv1 (hp.start k)
        (by have := hp.start i; rwa [q] at this) (by have := hp.finish i; rwa [q] at this) h0 l0
      refine ⟨-(2 * w i * p i * κ), by have := mul_nonneg (mul_nonneg (hp.weight i).le (hp.chance i).1) κ0.le; linarith,
        fun _ p0 => by have := mul_pos (mul_pos (hp.weight i) p0) κ0; linarith, ?_⟩
      have f := t.mul F0
      rw [mul_zero] at f
      have t := ((t.mul (f.sub_const (2 * p i))).const_mul (w i))
      have e : w i * (κ * (0 - 2 * p i)) = -(2 * w i * p i * κ) := by ring
      rw [e] at t
      refine t.congr' ?_
      filter_upwards [pos] with s hs
      have hs' : hazardAt (u k) 1 l s ≠ 0 := hs.ne'
      rw [q, chance_reached (s := 1) (u := 1) (by simp), eq_div_iff hs.ne', hF]
      field_simp; ring
    · refine ⟨0, le_rfl, fun e => absurd e (ne_of_gt q), tendsto_const_nhds.congr' ?_⟩
      filter_upwards [Ioo_mem_nhdsLT (show 1 / u i < 1 by rw [div_lt_one (by linarith)]; exact q)] with s hs
      have : 1 ≤ s * u i := by have := hs.1; rw [div_lt_iff₀ (by linarith)] at this; exact this.le
      rw [chance_reached this, chance_reached (by linarith), sub_self, zero_div]
  choose r r0 r1 t using each
  have all := tendsto_finsetSum Finset.univ fun i _ => t i
  have neg : ∑ i, r i < 0 := by
    obtain ⟨i, u1, p0⟩ := lifted
    exact Finset.sum_neg' (fun j _ => r0 j) ⟨i, Finset.mem_univ i, r1 i u1 p0⟩
  filter_upwards [all.eventually (gt_mem_nhds neg), pos] with s hs hF0
  rw [← Finset.sum_div, div_lt_iff₀ hF0, zero_mul, Finset.sum_sub_distrib] at hs
  exact sub_neg.mp hs

end Edge

/-! ## Theorem 48 -/

/-- The cell reaches `h = 0`, `λ = 0`, `s = 0` or `s = 1`, or goes to `h = ∞`. -/
def Cell.Reaches (K : Cell) : Prop :=
  K.hi 0 = ⊤ ∨ ∃ y, K.Has y ∧ ((K.point y).1 = 0 ∨ (K.point y).2.1 = 0 ∨ (K.point y).2.2 = 0 ∨ (K.point y).2.2 = 1)

/-- It reaches none of these but `s = 1`, and has `λ < 1` all over. -/
def Cell.NearE (K : Cell) : Prop :=
  K.hi 0 ≠ ⊤ ∧ ∀ y, K.Has y → (K.point y).1 ≠ 0 ∧ (K.point y).2.1 ≠ 0 ∧ (K.point y).2.2 ≠ 0 ∧ (K.point y).2.1 < 1

/-- **What Theorem 48 starts from**, with `low` and `high` for `h⁻` and `h⁺`. -/
structure Covered {κ : Type*} (u w p : ι → ℝ) (a : ι → WithTop ℝ) (b : ι → WithBot ℝ) (k : ι) (g Λ low : ℝ) (high : WithTop ℝ) (first : κ → Cell) (Put : Cell → Prop) : Prop where
  above : ∀ q ∈ inside, Λ ≤ q.2.1 ∨ q.1 < low ∨ high < (q.1 : WithTop ℝ) → g ≤ sumAt u w p a b k q
  cells : ∀ j, (first j).Valid u a k
  cover : ∀ q ∈ inside, low ≤ q.1 → (q.1 : WithTop ℝ) ≤ high → q.2.1 ≤ Λ → ∃ j y, (first j).Has y ∧ (first j).point y = q
  done : ∀ j, Finished (sumAt u w p a b k) u a k Put (first j)

/-- **The first cells can be the pieces**: finitely many cells, the pieces between the cuts with `low ≤ h ≤ high` and `c ≤ Λ` (`c ≤ 1` in a slow one), have every point of the box with such an `h`
and with `λ ≤ Λ`. -/
theorem first_cells_cover {u w p : ι → ℝ} {a : ι → WithTop ℝ} {b : ι → WithBot ℝ} {k : ι} {Λ low : ℝ} (hp : Placed u w p a b k) (h0 : 0 ≤ low) (high : WithTop ℝ) :
    ∃ (κ : Type) (_ : Finite κ) (first : κ → Cell), (∀ j, (first j).Valid u a k) ∧
      ∀ q ∈ box, low ≤ q.1 → (q.1 : WithTop ℝ) ≤ high → q.2.1 ≤ Λ → ∃ j y, (first j).Has y ∧ (first j).point y = q := by
  classical
  let P : Type := {P : Piece // P.Fits u a k ∧ P.low ∈ cuts u a ∧ P.high ∈ cuts u a}
  have fin : Finite P := by
    refine Finite.of_injective (fun P : P => (P.1.kind, (⟨P.1.low, P.2.2.1⟩ : cuts u a), (⟨P.1.high, P.2.2.2⟩ : cuts u a))) ?_
    rintro ⟨⟨k1, l1, h1⟩, _⟩ ⟨⟨k2, l2, h2⟩, _⟩ e
    simp only [Prod.mk.injEq, Subtype.mk.injEq] at e
    obtain ⟨rfl, rfl, rfl⟩ := e; rfl
  refine ⟨P, fin, fun P => ⟨P.1, ![low, 0, P.1.low], ![high, if P.1.kind = .slow then ((1 : ℝ) : WithTop ℝ) else Λ, P.1.high]⟩, fun P => ?_, fun q hq h1 h2 h3 => ?_⟩
  · exact ⟨P.2.1, h0, le_rfl, by simp only [Matrix.cons_val_one, Matrix.cons_val_zero]; split <;> exact WithTop.coe_ne_top, fun e => by
      have e : P.1.kind = .slow := e
      simp [e], le_rfl, le_rfl⟩
  · obtain ⟨Q, F, l1, l2, -, s0, s1, c, c0, c1, e⟩ := pieces_cover (h := q.1) (l := q.2.1) (s := q.2.2) hp hq
    have n := hq.2.2.1
    refine ⟨⟨Q, F, l1, l2⟩, ![q.1, c, q.2.2], fun j => ?_, by simp only [Cell.point, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]; rw [e]⟩
    fin_cases j
    · exact ⟨h1, h2⟩
    · refine ⟨c0, ?_⟩
      simp only [Fin.mk_one, Matrix.cons_val_one, Matrix.cons_val_zero]
      split_ifs with i
      · exact WithTop.coe_le_coe.mpr (c1 i)
      · refine WithTop.coe_le_coe.mpr (le_trans ?_ h3)
        cases k' : Q.kind with
        | fast => rw [k'] at e; simp only [Kind.rate] at e; linarith
        | slow => exact absurd k' i
        | passed => rw [k'] at e; simp only [Kind.rate] at e; linarith
    · exact ⟨s0, WithTop.coe_le_coe.mpr s1⟩

section Fit

variable {κ : Type*} [Finite κ] {u w p : ι → ℝ} {a : ι → WithTop ℝ} {b : ι → WithBot ℝ} {k : ι} {f g Λ low T : ℝ} {high : WithTop ℝ} {first : κ → Cell} {Put : Cell → Prop}

/-- There is a largest number that no member has an `S` below. -/
lemma lowest_number (hp : Placed u w p a b k) : ∃ T, (∀ q ∈ inside, T ≤ sumAt u w p a b k q) ∧ ∀ ε > 0, ∃ q ∈ inside, sumAt u w p a b k q < T + ε := by
  have ne : (sumAt u w p a b k '' inside).Nonempty := ⟨_, (1, 1, 1 / 2), ⟨one_pos, one_pos, by norm_num, by norm_num⟩, rfl⟩
  have bd : BddBelow (sumAt u w p a b k '' inside) := ⟨0, by rintro _ ⟨q, -, rfl⟩; exact sumAt_nonneg hp q⟩
  refine ⟨sInf (sumAt u w p a b k '' inside), fun q hq => csInf_le bd ⟨q, hq, rfl⟩, fun ε hε => ?_⟩
  obtain ⟨_, ⟨q, hq, rfl⟩, h⟩ := exists_lt_of_csInf_lt ne (lt_add_of_pos_right _ hε)
  exact ⟨q, hq, h⟩

/-- A cell that is put by in the end has what the best is. -/
lemma put_by_the_best (hp : Placed u w p a b k) (C : Covered u w p a b k g Λ low high first Put) (fg : f < g) (some : ∃ q, Good a q ∧ sumAt u w p a b k q ≤ f)
    (hT : ∀ q ∈ inside, T ≤ sumAt u w p a b k q) (near : ∀ ε > 0, ∃ q ∈ inside, sumAt u w p a b k q < T + ε) :
    T ≤ f ∧ ∃ K, Put K ∧ K.Valid u a k ∧ (Near u w p a b k T K ∨ ∃ y, K.Has y ∧ Good a (K.point y) ∧ sumAt u w p a b k (K.point y) = T) := by
  have all : ∀ q, Good a q → T ≤ sumAt u w p a b k q := fun q hq => good_above hp hT hq
  obtain ⟨q0, g0, f0⟩ := some
  have Tf : T ≤ f := (all q0 g0).trans f0
  have gT : 0 < g - T := by linarith
  have mem : ∀ q ∈ inside, sumAt u w p a b k q < g → ∃ j y, (first j).Has y ∧ (first j).point y = q := fun q hq h => by
    have n : ¬(Λ ≤ q.2.1 ∨ q.1 < low ∨ high < (q.1 : WithTop ℝ)) := fun c => absurd (C.above q hq c) (not_le.mpr h)
    simp only [not_or, not_le, not_lt] at n
    exact C.cover q hq n.2.1 n.2.2 n.1.le
  refine ⟨Tf, ?_⟩
  have one : ∃ j, Near u w p a b k T (first j) := by
    by_contra c
    simp only [not_exists, Near, not_forall, not_and, not_lt] at c
    choose ε ε0 c using c
    obtain ⟨q1, hq1, h1⟩ := near _ gT
    obtain ⟨j1, -⟩ := mem q1 hq1 (by linarith)
    have : Nonempty κ := ⟨j1⟩
    obtain ⟨j0, m⟩ := Finite.exists_min ε
    obtain ⟨q, hq, h⟩ := near (min (ε j0) (g - T)) (lt_min (ε0 j0) gT)
    obtain ⟨j, y, hy, rfl⟩ := mem q hq (by have := min_le_right (ε j0) (g - T); linarith)
    have := c j y hy hq
    have := m j
    have := min_le_left (ε j0) (g - T)
    linarith
  obtain ⟨j, n⟩ := one
  exact follow_near hp all (C.done j) (C.cells j) n

lemma fit_places (hp : Placed u w p a b k) (C : Covered u w p a b k g Λ low high first Put) (fg : f < g) (some : ∃ q, Good a q ∧ sumAt u w p a b k q ≤ f) {δ : ℝ}
    (cells : ∀ K, Put K → ∀ y, K.Has y → Good a (K.point y) → f - δ ≤ sumAt u w p a b k (K.point y)) : ∀ q ∈ inside, f - δ ≤ sumAt u w p a b k q := by
  obtain ⟨T, hT, near⟩ := lowest_number hp
  obtain ⟨-, K, hK, -, h⟩ := put_by_the_best hp C fg some hT near
  refine fun q hq => le_trans ?_ (hT q hq)
  rcases h with h | ⟨y, h1, h2, h3⟩
  · refine le_of_forall_pos_lt_add fun ε hε => ?_
    obtain ⟨y, h1, h2, h3⟩ := h ε hε
    exact (cells K hK y h1 (inside_good h2)).trans_lt h3
  · rw [← h3]; exact cells K hK y h1 h2

lemma best_places (hp : Placed u w p a b k) (C : Covered u w p a b k g Λ low high first Put) (fg : f < g) (some : ∃ q, Good a q ∧ sumAt u w p a b k q ≤ f)
    (cells : ∀ K, Put K → K.Reaches → (∀ y, K.Has y → Good a (K.point y) → g ≤ sumAt u w p a b k (K.point y)) ∨
      ((∃ i, u i = 1 ∧ 0 < p i) ∧ ∀ i, a i ≠ ((1 : ℝ) : WithTop ℝ)) ∧ K.NearE) :
    ∃ q ∈ inside, ∀ r ∈ inside, sumAt u w p a b k q ≤ sumAt u w p a b k r := by
  obtain ⟨T, hT, near⟩ := lowest_number hp
  obtain ⟨Tf, K, hK, V, h⟩ := put_by_the_best hp C fg some hT near
  have all : ∀ q, Good a q → T ≤ sumAt u w p a b k q := fun q hq => good_above hp hT hq
  have small : ¬∀ y, K.Has y → Good a (K.point y) → g ≤ sumAt u w p a b k (K.point y) := fun c => by
    rcases h with h | ⟨y, h1, h2, h3⟩
    · obtain ⟨y, h1, h2, h3⟩ := h (g - T) (by linarith)
      have := c y h1 (inside_good h2); linarith
    · have := c y h1 h2; linarith
  -- the cell is bounded, and it reaches no side, or only `s = 1` with `λ < 1`
  have kind : ¬K.Reaches ∨ ((∃ i, u i = 1 ∧ 0 < p i) ∧ ∀ i, a i ≠ ((1 : ℝ) : WithTop ℝ)) ∧ K.NearE := by
    by_cases r : K.Reaches
    · exact Or.inr ((cells K hK r).resolve_left small)
    · exact Or.inl r
  have bounded : K.hi 0 ≠ ⊤ ∧ ∀ y, K.Has y → (K.point y).1 ≠ 0 ∧ (K.point y).2.1 ≠ 0 ∧ (K.point y).2.2 ≠ 0 := by
    rcases kind with r | ⟨-, r⟩
    · refine ⟨fun c => r (Or.inl c), fun y hy => ⟨fun c => r (Or.inr ⟨y, hy, Or.inl c⟩), fun c => r (Or.inr ⟨y, hy, Or.inr (Or.inl c)⟩), fun c => r (Or.inr ⟨y, hy, Or.inr (Or.inr (Or.inl c))⟩)⟩⟩
    · exact ⟨r.1, fun y hy => ⟨(r.2 y hy).1, (r.2 y hy).2.1, (r.2 y hy).2.2.1⟩⟩
  have hz : K.NoZed a := fun y hy c => (bounded.2 y hy).2.1 c.1
  obtain ⟨y, hy, e⟩ : ∃ y, K.Has y ∧ sumAt u w p a b k (K.point y) = T := by
    rcases h with h | ⟨y, h1, -, h3⟩
    · exact lowest_within hp all V bounded.1 hz h
    · exact ⟨y, h1, h3⟩
  have bx := V.in_box hy
  obtain ⟨n1, n2, n3⟩ := bounded.2 y hy
  have p1 : 0 < (K.point y).1 := lt_of_le_of_ne bx.1 (Ne.symm n1)
  have p2 : 0 < (K.point y).2.1 := lt_of_le_of_ne bx.2.1 (Ne.symm n2)
  have p3 : 0 < (K.point y).2.2 := lt_of_le_of_ne bx.2.2.1 (Ne.symm n3)
  have n4 : (K.point y).2.2 ≠ 1 := fun c => by
    rcases kind with r | ⟨⟨l1, l2⟩, r⟩
    · exact r (Or.inr ⟨y, hy, Or.inr (Or.inr (Or.inr c))⟩)
    · obtain ⟨s, lt, s0, s1⟩ := ((lower_near_E hp l1 l2 p1 p2 (r.2 y hy).2.2.2).and (Ioo_mem_nhdsLT zero_lt_one)).exists
      have i : ((K.point y).1, (K.point y).2.1, s) ∈ inside := ⟨p1, p2, s0, s1⟩
      have := hT _ i
      have e' : seenSquares u w p a b k (K.point y).1 (K.point y).2.1 1 = T := by rw [← e, ← c]; rfl
      rw [e'] at lt
      exact absurd this (not_le.mpr lt)
  exact ⟨K.point y, ⟨p1, p2, p3, lt_of_le_of_ne bx.2.2.2 n4⟩, fun r hr => by rw [e]; exact hT r hr⟩

lemma none_places (hp : Placed u w p a b k) (C : Covered u w p a b k g Λ low high first Put) (fg : f < g) (some : ∃ q, Good a q ∧ sumAt u w p a b k q ≤ f)
    (cells : ∀ K, Put K → (∃ y, K.Has y ∧ K.point y ∈ inside) → ∀ y, K.Has y → Good a (K.point y) → g ≤ sumAt u w p a b k (K.point y)) :
    ∀ q ∈ inside, ∃ r ∈ inside, sumAt u w p a b k r < sumAt u w p a b k q := by
  intro q hq
  by_contra c
  simp only [not_exists, not_and, not_lt] at c
  have all : ∀ r, Good a r → sumAt u w p a b k q ≤ sumAt u w p a b k r := fun r hr => good_above hp c hr
  obtain ⟨q0, g0, f0⟩ := some
  have lt : sumAt u w p a b k q < g := ((all q0 g0).trans f0).trans_lt fg
  have n : ¬(Λ ≤ q.2.1 ∨ q.1 < low ∨ high < (q.1 : WithTop ℝ)) := fun c => absurd (C.above q hq c) (not_le.mpr lt)
  simp only [not_or, not_le, not_lt] at n
  obtain ⟨j, y, hy, e⟩ := C.cover q hq n.2.1 n.2.2 n.1.le
  obtain ⟨K, hK, V, y', h1, h2⟩ := follow_point hp all (C.done j) (C.cells j) hy (by rw [e])
  have i : K.point y' ∈ inside := by rw [h2, e]; exact hq
  have := cells K hK ⟨y', h1, i⟩ y' h1 (inside_good i)
  rw [h2, e] at this
  exact absurd this (not_le.mpr lt)

end Fit

section Data

variable {κ : Type*} [Finite κ] {E m : ℝ} {x w p u : ι → ℝ} {a : ι → WithBot ℝ} {b : ι → WithTop ℝ} {a' : ι → WithTop ℝ} {b' : ι → WithBot ℝ} {k : ι} {f g Λ low : ℝ}
  {high : WithTop ℝ} {first : κ → Cell} {Put : Cell → Prop}

/-- The places of the points and of their windows. -/
def PlacesOf (E m : ℝ) (x : ι → ℝ) (a : ι → WithBot ℝ) (b : ι → WithTop ℝ) (u : ι → ℝ) (a' : ι → WithTop ℝ) (b' : ι → WithBot ℝ) : Prop :=
  u = (fun i => share E m (x i)) ∧ a' = (fun i => placeFrom E m (a i)) ∧ b' = fun i => placeTo E m (b i)

/-- **Theorem 48, part 1.** If `S ≥ f - δ` at each good point of each cell that is put by, no Weibull with an offset below `E` has a sum of squares below `f - δ`, and one with
`f + ε` is at most `ε + δ` above every other. -/
theorem window_fit_by_cells (h : Seen E m x w p a b k) (pl : PlacesOf E m x a b u a' b') (C : Covered u w p a' b' k g Λ low high first Put) (fg : f < g)
    (some : ∃ q, Good a' q ∧ sumAt u w p a' b' k q ≤ f) {δ : ℝ} (cells : ∀ K, Put K → ∀ y, K.Has y → Good a' (K.point y) → f - δ ≤ sumAt u w p a' b' k (K.point y)) :
    (∀ θ ∈ members E, f - δ ≤ windowSquares x w p a b θ.1 θ.2.1 θ.2.2) ∧ ∀ ε, ∀ θ ∈ members E, windowSquares x w p a b θ.1 θ.2.1 θ.2.2 = f + ε →
      ∀ θ' ∈ members E, windowSquares x w p a b θ.1 θ.2.1 θ.2.2 ≤ windowSquares x w p a b θ'.1 θ'.2.1 θ'.2.2 + (ε + δ) := by
  obtain ⟨rfl, rfl, rfl⟩ := pl
  have H := (over_members h fun t => f - δ ≤ t).mpr (fit_places h.placed C fg some cells)
  exact ⟨H, fun ε θ _ e θ' hθ' => by have := H θ' hθ'; linarith⟩

lemma some_point (h : Seen E m x w p a b k) (P : ℝ → Prop) : (∃ θ ∈ members E, P (windowSquares x w p a b θ.1 θ.2.1 θ.2.2)) ↔
    ∃ q ∈ inside, P (sumAt (fun i => share E m (x i)) w p (fun i => placeFrom E m (a i)) (fun i => placeTo E m (b i)) k q) := by
  have := over_members h fun t => ¬P t
  constructor
  · rintro ⟨θ, hθ, c⟩; by_contra n; simp only [not_exists, not_and] at n; exact this.mpr (fun q hq => n q hq) θ hθ c
  · rintro ⟨q, hq, c⟩; by_contra n; simp only [not_exists, not_and] at n; exact this.mp (fun θ hθ => n θ hθ) q hq c

/-- **Theorem 48, parts 2 and 4.** There is a best answer if every cell that is put by and reaches `h = 0`, `h = ∞`, `λ = 0`, `s = 0` or `s = 1` has `S ≥ g` at each good point; where some point with
`x i = E` has `p i > 0` and no start is at `E`, this need not be so for a cell with `λ < 1` all over that reaches `s = 1` and none of the other sides. (The page has the last for cells of a
passed piece only.) -/
theorem window_best_near_E (h : Seen E m x w p a b k) (pl : PlacesOf E m x a b u a' b') (C : Covered u w p a' b' k g Λ low high first Put) (fg : f < g)
    (some : ∃ q, Good a' q ∧ sumAt u w p a' b' k q ≤ f)
    (cells : ∀ K, Put K → K.Reaches → (∀ y, K.Has y → Good a' (K.point y) → g ≤ sumAt u w p a' b' k (K.point y)) ∨
      ((∃ i, x i = E ∧ 0 < p i) ∧ ∀ i, a i ≠ (E : WithBot ℝ)) ∧ K.NearE) :
    ∃ θ ∈ members E, ∀ θ' ∈ members E, windowSquares x w p a b θ.1 θ.2.1 θ.2.2 ≤ windowSquares x w p a b θ'.1 θ'.2.1 θ'.2.2 := by
  obtain ⟨rfl, rfl, rfl⟩ := pl
  have mE := (sub_pos.mpr h.start).ne'
  have one : share E m E = 1 := div_self mE
  have inj : ∀ y, share E m y = 1 → y = E := fun y e => by rw [share, div_eq_one_iff_eq mE] at e; linarith
  obtain ⟨q, hq, H⟩ := best_places h.placed C fg some fun K hK r => (cells K hK r).imp id fun ⟨⟨⟨i, e, p0⟩, l2⟩, n⟩ =>
    ⟨⟨⟨i, (congrArg (share E m) e).trans one, p0⟩, fun i e => l2 i (by
      cases c : a i with
      | bot => rw [c] at e; exact absurd e (by simp [placeFrom])
      | coe y => rw [c, placeFrom_coe] at e; rw [inj y (WithTop.coe_injective e)])⟩, n⟩
  obtain ⟨θ, hθ, H⟩ := (some_point h fun t => ∀ r ∈ inside, t ≤ sumAt (fun i => share E m (x i)) w p (fun i => placeFrom E m (a i)) (fun i => placeTo E m (b i)) k r).mpr ⟨q, hq, H⟩
  exact ⟨θ, hθ, (over_members h fun t => windowSquares x w p a b θ.1 θ.2.1 θ.2.2 ≤ t).mpr H⟩

/-- **Theorem 48, part 2.** There is a best answer if every cell that is put by and reaches `h = 0`, `h = ∞`, `λ = 0`, `s = 0` or `s = 1` has `S ≥ g` at each good point. -/
theorem window_best_by_cells (h : Seen E m x w p a b k) (pl : PlacesOf E m x a b u a' b') (C : Covered u w p a' b' k g Λ low high first Put) (fg : f < g)
    (some : ∃ q, Good a' q ∧ sumAt u w p a' b' k q ≤ f)
    (cells : ∀ K, Put K → K.Reaches → ∀ y, K.Has y → Good a' (K.point y) → g ≤ sumAt u w p a' b' k (K.point y)) :
    ∃ θ ∈ members E, ∀ θ' ∈ members E, windowSquares x w p a b θ.1 θ.2.1 θ.2.2 ≤ windowSquares x w p a b θ'.1 θ'.2.1 θ'.2.2 :=
  window_best_near_E h pl C fg some fun K hK r => Or.inl (cells K hK r)

/-- **Theorem 48, part 3.** There is no best answer, for every member there is a better one, if every cell that is put by and has a member in it has `S ≥ g` at each good point. -/
theorem window_none_by_cells (h : Seen E m x w p a b k) (pl : PlacesOf E m x a b u a' b') (C : Covered u w p a' b' k g Λ low high first Put) (fg : f < g)
    (some : ∃ q, Good a' q ∧ sumAt u w p a' b' k q ≤ f)
    (cells : ∀ K, Put K → (∃ y, K.Has y ∧ K.point y ∈ inside) → ∀ y, K.Has y → Good a' (K.point y) → g ≤ sumAt u w p a' b' k (K.point y)) :
    ∀ θ ∈ members E, ∃ θ' ∈ members E, windowSquares x w p a b θ'.1 θ'.2.1 θ'.2.2 < windowSquares x w p a b θ.1 θ.2.1 θ.2.2 := by
  obtain ⟨rfl, rfl, rfl⟩ := pl
  have H := none_places h.placed C fg some cells
  exact (over_members h fun t => ∃ θ' ∈ members E, windowSquares x w p a b θ'.1 θ'.2.1 θ'.2.2 < t).mpr fun q hq => (some_point h fun t => t < _).mpr (H q hq)

end Data

end Surpyval.MeasureOffsetWindowSquares
