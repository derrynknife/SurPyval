import SurpyvalProofs.MeasureOffsetWindowSquaresShares
import SurpyvalProofs.MeasureOffsetWindowSquaresCover

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: the ratios of hazards in a cell

Theorem 44, parts 2 and 3, of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows").

* **Part 2.** `ratio_products` gives the products of the page for `ρ` (and, with the place of an end for that of an age, for `σ`) at a point of a cell that is not in `Z`. `Cell.one` and `Cell.two` are the
  two factors, by shares as in part 1 where both starts are ahead, `Cell.ends` the two laws that a factor lies between, and `ratio_in_cell` says that `ρ` lies between `Cell.ratioLow` and
  `Cell.ratioHigh`, the products of the lower and of the higher numbers.
* **Part 3.** `share_by_products` is `q = ρ / σ` by `J`, or by `e` where the start is passed, and `part_between` the range of it, between `Cell.partLow` and `Cell.partHigh`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N N_rises N_same N_turned proper_inside)

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-- `x` lies between `p` and `q`, whichever is the lower one. -/
def Between {α : Type*} [LinearOrder α] (x p q : α) : Prop := min p q ≤ x ∧ x ≤ max p q

lemma Between.up {α : Type*} [LinearOrder α] {x p q : α} (h1 : p ≤ x) (h2 : x ≤ q) : Between x p q := ⟨(min_le_left _ _).trans h1, h2.trans (le_max_right _ _)⟩
lemma Between.down {α : Type*} [LinearOrder α] {x p q : α} (h1 : q ≤ x) (h2 : x ≤ p) : Between x p q := ⟨(min_le_right _ _).trans h1, h2.trans (le_max_left _ _)⟩
lemma Between.swap {α : Type*} [LinearOrder α] {x p q : α} (h : Between x p q) : Between x q p := by rwa [Between, min_comm, max_comm]

/-! ## The integral, and the ratios by it -/

section One

variable {v u w u' y l s l' s' : ℝ} {A a : WithTop ℝ}

/-- The two parts of a stretch, where its `J` is finite. -/
lemma spread_add (hv0 : 0 ≤ v) (hv1 : v < 1) (s0 : 0 ≤ s) (s1 : s ≤ 1) (l0 : 0 ≤ l) (h1 : u ≤ w) (h2 : w ≤ u') (hu' : s * u' ≤ 1) (z : l = 0 → s * u' < 1) :
    spread v l s u w + spread v l s w u' = spread v l s u u' := by
  have hv : s * v < 1 := (mul_le_of_le_one_left hv0 s1).trans_lt hv1
  rcases l0.eq_or_lt with e | l0
  · have q := z e.symm
    exact intervalIntegral.integral_add_adjacent_intervals (dens_has_integral hv s0 h1 (proper_before s0 h2 q)) (dens_has_integral hv s0 h2 q)
  · have hw : s * w ≤ 1 := (mul_le_mul_of_nonneg_left h2 s0).trans hu'
    have a := spread_is hv0 hv1 s0 s1 l0.le h1 hw fun e => absurd e l0.ne'
    have b := spread_is hv0 hv1 s0 s1 l0.le h2 hu' z
    have c := spread_is hv0 hv1 s0 s1 l0.le (h1.trans h2) hu' z
    refine mul_left_cancel₀ l0.ne' ?_
    rw [mul_add, a, b, c]; ring

lemma spread_pos_to (hv0 : 0 ≤ v) (hv1 : v < 1) (s0 : 0 ≤ s) (s1 : s ≤ 1) (l0 : 0 ≤ l) (h : u < u') (hu' : s * u' ≤ 1) (z : l = 0 → s * u' < 1) : 0 < spread v l s u u' := by
  have hv : s * v < 1 := (mul_le_of_le_one_left hv0 s1).trans_lt hv1
  have m : (u + u') / 2 < u' := by linarith
  rw [← spread_add hv0 hv1 s0 s1 l0 (by linarith) m.le hu' z]
  exact add_pos_of_pos_of_nonneg (spread_above hv s0 (by linarith) (inner s0 hu' m)) (spread_nonneg s0 m.le hu')

lemma shareTo_lt (hv0 : 0 ≤ v) (hv1 : v < 1) (s0 : 0 ≤ s) (s1 : s ≤ 1) (h1 : u ≤ w) (h2 : w < u') (hu' : s * u' ≤ 1) : shareTo v l s u w u' < 1 := by
  have hv : s * v < 1 := (mul_le_of_le_one_left hv0 s1).trans_lt hv1
  rw [shareTo, ite_eq_right h2.ne]
  by_cases i : IntervalIntegrable (dens v l s) volume u u'
  · have a : spread v l s u w + spread v l s w u' = spread v l s u u' := intervalIntegral.integral_add_adjacent_intervals
      (i.mono_set (by rw [uIcc_of_le h1, uIcc_of_le (h1.trans h2.le)]; exact Icc_subset_Icc le_rfl h2.le))
      (i.mono_set (by rw [uIcc_of_le h2.le, uIcc_of_le (h1.trans h2.le)]; exact Icc_subset_Icc h1 le_rfl))
    have p : 0 < spread v l s w u' := by
      refine intervalIntegral.intervalIntegral_pos_of_pos_on (i.mono_set (by rw [uIcc_of_le h2.le, uIcc_of_le (h1.trans h2.le)]; exact Icc_subset_Icc h1 le_rfl))
        (fun t ht => dens_above (inner s0 hu' ht.2)) h2
    have n := spread_nonneg (v := v) (l := l) s0 h1 (inner s0 hu' h2).le
    rw [← a, div_lt_one (by linarith)]; linarith
  · rw [spread, spread, intervalIntegral.integral_undef i, div_zero]; exact zero_lt_one

/-- The share of the upper part, where `J` is finite. -/
lemma rest_is (hv0 : 0 ≤ v) (hv1 : v < 1) (s0 : 0 ≤ s) (s1 : s ≤ 1) (l0 : 0 ≤ l) (h1 : u ≤ w) (h2 : w ≤ u') (h3 : u < u') (hu' : s * u' ≤ 1) (z : l = 0 → s * u' < 1) :
    1 - shareTo v l s u w u' = spread v l s w u' / spread v l s u u' := by
  have a := spread_add hv0 hv1 s0 s1 l0 h1 h2 hu' z
  have p := spread_pos_to hv0 hv1 s0 s1 l0 h3 hu' z
  rw [shareTo]
  split_ifs with e
  · rw [e]; simp [spread]
  · rw [eq_div_iff p.ne', sub_mul, one_mul, div_mul_cancel₀ _ p.ne']; linarith

lemma share_is (hv0 : 0 ≤ v) (hv1 : v < 1) (s0 : 0 ≤ s) (s1 : s ≤ 1) (l0 : 0 ≤ l) (h3 : u < u') (hu' : s * u' ≤ 1) (z : l = 0 → s * u' < 1) :
    shareTo v l s u w u' = spread v l s u w / spread v l s u u' := by
  rw [shareTo]
  split_ifs with e
  · rw [e, div_self (spread_pos_to hv0 hv1 s0 s1 l0 h3 hu' z).ne']
  · rfl

/-- `ρ` is `J(u, a) / J(v, A)` if both starts are ahead. -/
lemma ratio_by_spread (hv0 : 0 ≤ v) (hv1 : v < 1) (s0 : 0 ≤ s) (s1 : s ≤ 1) (l0 : 0 ≤ l) {A a : ℝ} (hA : v < A) (ha : y < a) (hA' : s * A ≤ 1) (ha' : s * a ≤ 1)
    (z : l = 0 → s * A < 1 ∧ s * a < 1) : ratioTo v A a y l s = spread v l s y a / spread v l s v A := by
  have hv : s * v < 1 := (mul_le_of_le_one_left hv0 s1).trans_lt hv1
  rcases eq_or_ne l 0 with rfl | hl
  · have e : ∀ p q : ℝ, spread v 0 s p q = N p q s := fun p q => by simp [spread, dens, N]
    rw [ratioTo, ite_eq_left rfl, wayFrom_coe, wayFrom_coe, e, e]
  · have a1 := spread_is hv0 hv1 s0 s1 l0 ha.le ha' fun e => (z e).2
    have a2 := spread_is hv0 hv1 s0 s1 l0 hA.le hA' fun e => (z e).1
    rw [hazardAt_pivot hv] at a2
    rw [ratio_of_ne hl, hazardFrom_coe, hazardFrom_coe, ← a1, ← a2, mul_div_mul_left _ _ hl]

/-- **Theorem 44, part 2, the products.** `ρ` for an age (or `σ` for an end) at the place `y` that the offset has not passed: with both starts ahead, for a start that is at the pivot's start or after
it, and for one before it; with the pivot's start alone ahead; with that of the point alone; and with neither. (`l = 0` only where no start is passed.) -/
theorem ratio_products (hv0 : 0 ≤ v) (hv1 : v < 1) (s0 : 0 ≤ s) (s1 : s ≤ 1) (l0 : 0 ≤ l) :
    (∀ A a : ℝ, v < A → y < a → a ≤ A → s * A ≤ 1 → (l = 0 → s * A < 1) →
      ratioTo v A a y l s = spread v l s y A / spread v l s v A * (spread v l s y a / spread v l s y A)) ∧
    (∀ A a : ℝ, v < A → y < a → A < a → s * a ≤ 1 → (l = 0 → s * a < 1) →
      ratioTo v A a y l s = spread v l s y a / spread v l s v a * (spread v l s v a / spread v l s v A)) ∧
    (∀ A : ℝ, ∀ a, Passed s a → 0 < l → ratioTo v A a y l s = hazardAt v y l s * (1 - hazardAt v A l s)⁻¹) ∧
    (∀ A, ∀ a : ℝ, Passed s A → 0 < l → s * y < 1 → s * a < 1 → ratioTo v A a y l s = hazardAt v y l s * (1 - exp (-(l * N y a s)))) ∧
    (∀ A a, Passed s A → Passed s a → 0 < l → ratioTo v A a y l s = hazardAt v y l s) := by
  have hv : s * v < 1 := (mul_le_of_le_one_left hv0 s1).trans_lt hv1
  refine ⟨fun A a hA ha h hA' z => ?_, fun A a hA ha h ha' z => ?_, fun A a pa hl => ?_, fun A a pA hl hy ha => ?_, fun A a pA pa hl => ?_⟩
  · have ha' := (mul_le_mul_of_nonneg_left h s0).trans hA'
    rw [ratio_by_spread hv0 hv1 s0 s1 l0 hA ha hA' ha' fun e => ⟨z e, (mul_le_mul_of_nonneg_left h s0).trans_lt (z e)⟩]
    have := (spread_pos_to hv0 hv1 s0 s1 l0 (ha.trans_le h) hA' z).ne'
    field_simp
  · have hA' := (mul_le_mul_of_nonneg_left h.le s0).trans ha'
    rw [ratio_by_spread hv0 hv1 s0 s1 l0 hA ha hA' ha' fun e => ⟨(mul_le_mul_of_nonneg_left h.le s0).trans_lt (z e), z e⟩]
    have := (spread_pos_to hv0 hv1 s0 s1 l0 (hA.trans h) ha' z).ne'
    field_simp
  · rw [ratio_of_ne hl.ne', hazardFrom_passed pa, sub_zero, hazardFrom_coe, div_eq_mul_inv]
  · rw [ratio_of_ne hl.ne', hazardFrom_passed pA, sub_zero, div_one, hazardFrom_coe, hazard_between hv hy ha, mul_left_comm, mul_begun]
  · rw [ratio_of_ne hl.ne', hazardFrom_passed pA, hazardFrom_passed pa]; simp

lemma hazardAt_le_one (l0 : 0 ≤ l) (h : v ≤ y) (s0 : 0 ≤ s) : hazardAt v y l s ≤ 1 := by
  rcases lt_or_ge (s * y) 1 with q | q
  · rw [hazardAt_in q, exp_le_one_iff, neg_nonpos]
    rcases h.eq_or_lt with rfl | h
    · simp [N_same]
    · exact mul_nonneg l0 (way_above h (proper_before s0 h.le q) q).le
  · rw [hazardAt_out q]; exact zero_le_one

/-- `e(y)` falls with `λ` and with `s` at a place after the pivot's. -/
lemma hazard_down (v0 : 0 ≤ v) (h : v ≤ y) (l0 : 0 ≤ l) (hl : l ≤ l') (hs : s ≤ s') : hazardAt v y l' s' ≤ hazardAt v y l s := by
  rcases lt_or_ge (s' * y) 1 with q | q
  · have q' : s * y < 1 := (mul_le_mul_of_nonneg_right hs (v0.trans h)).trans_lt q
    rw [hazardAt_in q, hazardAt_in q', exp_le_exp, neg_le_neg_iff]
    rcases h.eq_or_lt with rfl | h
    · simp [N_same]
    have p : 0 ≤ N v y s ∧ N v y s ≤ N v y s' := by
      rcases hs.eq_or_lt with rfl | hs
      · refine ⟨?_, le_rfl⟩
        have := (N_rises v0 h (sub_one_lt s) q).1; exact (this.1.trans this.2).le
      · have := (N_rises v0 h hs q).1; exact ⟨this.1.le, this.2.le⟩
    exact mul_le_mul hl p.2 p.1 (l0.trans hl)
  · rw [hazardAt_out q]; exact hazardAt_from_zero

/-- And it rises with both at one before. -/
lemma hazard_up_to (y0 : 0 ≤ y) (h : y < v) (hv : s' * v < 1) (l0 : 0 ≤ l) (hl : l ≤ l') (hs : s ≤ s') : hazardAt v y l s ≤ hazardAt v y l' s' := by
  have q : s' * y < 1 := by
    rcases le_or_gt s' 0 with r | r
    · exact (mul_nonpos_of_nonpos_of_nonneg r y0).trans_lt one_pos
    · exact (mul_lt_mul_of_pos_left h r).trans hv
  have q' : s * y < 1 := (mul_le_mul_of_nonneg_right hs y0).trans_lt q
  rw [hazardAt_in q, hazardAt_in q', exp_le_exp, neg_le_neg_iff, N_turned, N_turned (s := s)]
  have p : 0 ≤ N y v s ∧ N y v s ≤ N y v s' := by
    rcases hs.eq_or_lt with rfl | hs
    · refine ⟨?_, le_rfl⟩
      have := (N_rises y0 h (sub_one_lt s) hv).1; exact (this.1.trans this.2).le
    · have := (N_rises y0 h hs hv).1; exact ⟨this.1.le, this.2.le⟩
  have := mul_le_mul hl p.2 p.1 (l0.trans hl)
  linarith

end One

/-! ## The factors over a cell -/

/-- One over a number, infinite at 0. -/
noncomputable def oneOver (x : ℝ) : WithTop ℝ := if x = 0 then ⊤ else ((x⁻¹ : ℝ) : WithTop ℝ)

/-- `J(y, z) / J(v, z)` by a share as in part 1: the remainder of the share of `v` to `y`, or one over that of `y` to `v`. -/
noncomputable def toPivot (v z y : ℝ) (θ : ℝ × ℝ) : ℝ := if v ≤ y then 1 - shareTo v θ.1 θ.2 v y z else (1 - shareTo v θ.1 θ.2 y v z)⁻¹

/-- The start is ahead in the piece of the cell. -/
def Cell.Ahead (K : Cell) (t : WithTop ℝ) : Prop := ¬Passed K.piece.low t

/-- `λ₀` and `λ₁` of the page. -/
noncomputable def Cell.l0 (K : Cell) : ℝ :=
  match K.piece.kind with
  | .fast => K.lo 1 + K.lo 2
  | .slow => (1 - K.c1) * K.lo 2
  | .passed => K.lo 1
noncomputable def Cell.l1 (K : Cell) : ℝ :=
  match K.piece.kind with
  | .fast => K.c1 + K.s1
  | .slow => (1 - K.lo 1) * K.s1
  | .passed => K.c1

open Classical in
/-- The first factor of `ρ` at a law `(λ, s)`. -/
noncomputable def Cell.one (K : Cell) (v : ℝ) (A a : WithTop ℝ) (y : ℝ) (θ : ℝ × ℝ) : ℝ :=
  if K.Ahead A ∧ K.Ahead a then toPivot v ((max A a).untopD 0) y θ else hazardAt v y θ.1 θ.2

open Classical in
/-- The second factor, which can be infinite at one of the two laws. (`1 - e` from the place `y` is `1 - exp (-λ N(y, a))`, and 1 where the offset just comes to `a`.) -/
noncomputable def Cell.two (K : Cell) (v : ℝ) (A a : WithTop ℝ) (y : ℝ) (θ : ℝ × ℝ) : WithTop ℝ :=
  if K.Ahead A then
    if K.Ahead a then
      if a ≤ A then ((shareTo v θ.1 θ.2 y (a.untopD 0) (A.untopD 0) : ℝ) : WithTop ℝ) else oneOver (shareTo v θ.1 θ.2 v (A.untopD 0) (a.untopD 0))
    else oneOver (1 - hazardFrom v θ.1 θ.2 A)
  else if K.Ahead a then ((1 - hazardFrom y θ.1 θ.2 a : ℝ) : WithTop ℝ) else 1

open Classical in
/-- The two laws between which the factors lie: those of part 1 where both starts are ahead, and else `(λ₀, s₀)` and `(λ₁, s₁)`. -/
noncomputable def Cell.ends (K : Cell) (A a : WithTop ℝ) : (ℝ × ℝ) × ℝ × ℝ := if K.Ahead A ∧ K.Ahead a then (K.first, K.second) else ((K.l0, K.lo 2), (K.l1, K.s1))

/-- **The product of the lower numbers, and that of the higher ones.** -/
noncomputable def Cell.ratioLow (K : Cell) (v : ℝ) (A a : WithTop ℝ) (y : ℝ) : ℝ :=
  min (K.one v A a y (K.ends A a).1) (K.one v A a y (K.ends A a).2) * (min (K.two v A a y (K.ends A a).1) (K.two v A a y (K.ends A a).2)).untopD 0
noncomputable def Cell.ratioHigh (K : Cell) (v : ℝ) (A a : WithTop ℝ) (y : ℝ) : WithTop ℝ :=
  ((max (K.one v A a y (K.ends A a).1) (K.one v A a y (K.ends A a).2) : ℝ) : WithTop ℝ) * max (K.two v A a y (K.ends A a).1) (K.two v A a y (K.ends A a).2)

lemma oneOver_down {x z : ℝ} (hx : 0 ≤ x) (h : x ≤ z) : oneOver z ≤ oneOver x := by
  unfold oneOver
  rcases hx.eq_or_lt with rfl | hx
  · simp
  · rw [ite_eq_right hx.ne', ite_eq_right (hx.trans_le h).ne']; exact WithTop.coe_le_coe.mpr (inv_anti₀ hx h)

lemma oneOver_nonneg {x : ℝ} (hx : 0 ≤ x) : 0 ≤ oneOver x := by
  unfold oneOver; split_ifs
  · exact le_top
  · exact WithTop.coe_le_coe.mpr (inv_nonneg.mpr hx)

section Cells

variable {ι : Type*} [Fintype ι] {u w p : ι → ℝ} {a : ι → WithTop ℝ} {b : ι → WithBot ℝ} {k : ι} {K : Cell} {y : Fin 3 → ℝ} {z : ℝ} {i : ι}

/-- `λ₀ ≤ λ ≤ λ₁`. -/
lemma Cell.Valid.rates (V : K.Valid u a k) (hy : K.Has y) : 0 ≤ K.l0 ∧ K.l0 ≤ (K.point y).2.1 ∧ (K.point y).2.1 ≤ K.l1 := by
  obtain ⟨⟨c0, c1, c2⟩, ⟨s0, s1, s2, -, -⟩, c3⟩ := V.sides hy
  unfold Cell.l0 Cell.l1
  simp only [Cell.point]
  cases e : K.piece.kind with
  | fast => simp only [Kind.rate]; exact ⟨by linarith, by linarith, by linarith⟩
  | slow =>
    have := c3 e
    simp only [Kind.rate]
    exact ⟨mul_nonneg (by linarith) s0, mul_le_mul (by linarith) s1 s0 (by linarith), mul_le_mul (by linarith) s2 (s0.trans s1) (by linarith)⟩
  | passed => exact ⟨c0, c1, c2⟩

/-- The two laws of `ends` have a `λ` of 0 or more and an `s` of the cell. -/
lemma Cell.Valid.ends_in (V : K.Valid u a k) (hy : K.Has y) (A a' : WithTop ℝ) : ∀ θ, θ = (K.ends A a').1 ∨ θ = (K.ends A a').2 → 0 ≤ θ.1 ∧ 0 ≤ θ.2 ∧ θ.2 ≤ K.s1 := by
  obtain ⟨-, ⟨s0, s1, s2, -, -⟩, -⟩ := V.sides hy
  obtain ⟨r0, r1, r2⟩ := V.rates hy
  obtain ⟨⟨a0, a1, a2⟩, b0, b1, b2⟩ := V.laws_in hy
  have A' : (0 ≤ K.first.1 ∧ 0 ≤ K.first.2 ∧ K.first.2 ≤ K.s1) ∧ 0 ≤ K.second.1 ∧ 0 ≤ K.second.2 ∧ K.second.2 ≤ K.s1 := by
    rcases two_laws K with ⟨e1, e2⟩ | ⟨e1, e2⟩ <;> rw [← e1, ← e2]
    exacts [⟨⟨a0, s0.trans a1, a2⟩, b0, s0.trans b1, b2⟩, ⟨⟨b0, s0.trans b1, b2⟩, a0, s0.trans a1, a2⟩]
  unfold Cell.ends
  split_ifs with h
  · rintro θ (rfl | rfl)
    exacts [A'.1, A'.2]
  · rintro θ (rfl | rfl)
    exacts [⟨r0, s0, s1.trans s2⟩, ⟨r0.trans (r1.trans r2), s0.trans (s1.trans s2), le_rfl⟩]

/-- A start that is ahead in the piece has a place, which the offset reaches at the end of the piece or not at all. -/
lemma Cell.Valid.place (V : K.Valid u a k) (hy : K.Has y) (h : K.Ahead (a i)) : ∃ t : ℝ, a i = t ∧ K.s1 * t ≤ 1 := by
  obtain ⟨t, e, q⟩ := (V.fits.starts i).resolve_left h
  refine ⟨t, e, ?_⟩
  obtain ⟨-, ⟨s0, s1, s2, s3, -⟩, -⟩ := V.sides hy
  rcases le_total 0 t with r | r
  · exact (mul_le_mul_of_nonneg_right s3 r).trans q
  · exact (mul_nonpos_of_nonneg_of_nonpos (s0.trans (s1.trans s2)) r).trans zero_le_one

lemma share_between_ends {v p r q : ℝ} (V : K.Valid u a k) (hy : K.Has y) (hv : K.s1 * v < 1) (v0 : 0 ≤ v) (p0 : 0 ≤ p) (h1 : p ≤ r) (h2 : r ≤ q) (hq : K.s1 * q ≤ 1)
    {α : Type*} [LinearOrder α] {f : ℝ → α} {T : Set ℝ} (hT : ∀ l s, 0 ≤ l → 0 ≤ s → s ≤ K.s1 → shareTo v l s p r q ∈ T) (hf : MonotoneOn f T ∨ AntitoneOn f T) :
    Between (f (shareTo v (K.point y).2.1 (K.point y).2.2 p r q)) (f (shareTo v K.first.1 K.first.2 p r q)) (f (shareTo v K.second.1 K.second.2 p r q)) := by
  have B := share_in_cell V hy hv v0 p0 h1 h2 hq
  obtain ⟨-, ⟨s0, s1, s2, -, -⟩, -⟩ := V.sides hy
  obtain ⟨⟨a0, a1, a2⟩, b0, b1, b2⟩ := V.laws_in hy
  have m0 := hT _ _ (V.in_box hy).2.1 (s0.trans s1) s2
  have m1 := hT _ _ a0 (s0.trans a1) a2
  have m2 := hT _ _ b0 (s0.trans b1) b2
  rcases two_laws K with ⟨e1, e2⟩ | ⟨e1, e2⟩ <;> rw [← e1, ← e2] <;> rcases hf with hf | hf
  · exact .up (hf m1 m0 B.1) (hf m0 m2 B.2)
  · exact .down (hf m0 m2 B.2) (hf m1 m0 B.1)
  · exact .down (hf m1 m0 B.1) (hf m0 m2 B.2)
  · exact .up (hf m0 m2 B.2) (hf m1 m0 B.1)

variable (hp : Placed u w p a b k) (V : K.Valid u a k) (hy : K.Has y)

include hp V hy in
lemma pivot_in : (0 ≤ u k ∧ u k < 1) ∧ K.s1 * u k < 1 ∧ 0 ≤ K.s1 ∧ K.s1 ≤ 1 := by
  obtain ⟨-, ⟨s0, s1, s2, s3, s4⟩, -⟩ := V.sides hy
  exact ⟨⟨hp.nonneg k, hp.pivot⟩, hp.within s4, s0.trans (s1.trans s2), s4⟩

include hp V hy in
lemma hazard_between_ends (z0 : 0 ≤ z) :
    (u k ≤ z → hazardAt (u k) z K.l1 K.s1 ≤ hazardAt (u k) z (K.point y).2.1 (K.point y).2.2 ∧ hazardAt (u k) z (K.point y).2.1 (K.point y).2.2 ≤ hazardAt (u k) z K.l0 (K.lo 2)) ∧
    (z < u k → hazardAt (u k) z K.l0 (K.lo 2) ≤ hazardAt (u k) z (K.point y).2.1 (K.point y).2.2 ∧ hazardAt (u k) z (K.point y).2.1 (K.point y).2.2 ≤ hazardAt (u k) z K.l1 K.s1) := by
  obtain ⟨⟨v0, v1⟩, hv, -, -⟩ := pivot_in hp V hy
  obtain ⟨-, ⟨s0, s1, s2, -, -⟩, -⟩ := V.sides hy
  obtain ⟨r0, r1, r2⟩ := V.rates hy
  have sv : (K.point y).2.2 * u k < 1 := (mul_le_mul_of_nonneg_right s2 v0).trans_lt hv
  exact ⟨fun h => ⟨hazard_down v0 h (r0.trans r1) r2 s2, hazard_down v0 h r0 r1 s1⟩, fun h => ⟨hazard_up_to z0 h sv r0 r1 s1, hazard_up_to z0 h hv (r0.trans r1) r2 s2⟩⟩

include hp V hy in
/-- The first factor lies between its values at the two laws. -/
lemma one_between (z0 : 0 ≤ z) (hz : (z : WithTop ℝ) < a i) :
    Between (K.one (u k) (a k) (a i) z (K.point y).2) (K.one (u k) (a k) (a i) z (K.ends (a k) (a i)).1) (K.one (u k) (a k) (a i) z (K.ends (a k) (a i)).2) := by
  obtain ⟨⟨v0, v1⟩, hv, t0, t1⟩ := pivot_in hp V hy
  by_cases h : K.Ahead (a k) ∧ K.Ahead (a i)
  · obtain ⟨A, eA, hA⟩ := V.place hy h.1
    obtain ⟨a', ea, ha⟩ := V.place hy h.2
    have vA : u k < A := by have := hp.start k; rw [eA] at this; exact WithTop.coe_lt_coe.mp this
    have za : z < a' := by rw [ea] at hz; exact WithTop.coe_lt_coe.mp hz
    have eZ : (max (a k) (a i)).untopD 0 = max A a' := by rw [eA, ea, ← WithTop.coe_max]; rfl
    have hZ : K.s1 * max A a' ≤ 1 := by rcases le_total A a' with q | q <;> simp [q, hA, ha]
    unfold Cell.one Cell.ends
    simp only [ite_eq_left h, eZ]
    unfold toPivot
    have vZ := vA.trans_le (le_max_left A a')
    have zZ := za.trans_le (le_max_right A a')
    have in_ : ∀ {s q : ℝ}, 0 ≤ q → s ≤ K.s1 → K.s1 * q ≤ 1 → s * q ≤ 1 := fun h h' h'' => (mul_le_mul_of_nonneg_right h' h).trans h''
    split_ifs with c
    · exact share_between_ends V hy hv v0 v0 c zZ.le hZ (f := fun x => 1 - x) (T := univ) (fun _ _ _ _ _ => trivial) (.inr fun x _ y _ h => by simp only; linarith)
    · exact share_between_ends V hy hv v0 z0 (not_le.mp c).le vZ.le hZ (f := fun x => (1 - x)⁻¹) (T := Iio 1)
        (fun l s _ s0 h => shareTo_lt v0 v1 s0 (h.trans t1) (not_le.mp c).le vZ (in_ (v0.trans vZ.le) h hZ))
        (.inl fun x hx y hy h => by simp only; exact inv_anti₀ (sub_pos.mpr hy) (by linarith))
  · unfold Cell.one Cell.ends
    simp only [ite_eq_right h]
    obtain ⟨d, r⟩ := hazard_between_ends hp V hy z0
    rcases le_or_gt (u k) z with c | c
    · exact .down (d c).1 (d c).2
    · exact .up (r c).1 (r c).2

include hp V hy in
/-- So does the second one. -/
lemma two_between (z0 : 0 ≤ z) (hz : (z : WithTop ℝ) < a i) :
    Between (K.two (u k) (a k) (a i) z (K.point y).2) (K.two (u k) (a k) (a i) z (K.ends (a k) (a i)).1) (K.two (u k) (a k) (a i) z (K.ends (a k) (a i)).2) := by
  obtain ⟨⟨v0, v1⟩, hv, t0, t1⟩ := pivot_in hp V hy
  obtain ⟨-, ⟨s0, s1, s2, -, -⟩, -⟩ := V.sides hy
  obtain ⟨r0, r1, r2⟩ := V.rates hy
  have mem : ∀ {l s x r q : ℝ}, 0 ≤ q → x ≤ r → r ≤ q → K.s1 * q ≤ 1 → 0 ≤ s → s ≤ K.s1 → shareTo (u k) l s x r q ∈ Icc (0 : ℝ) 1 := fun q0 h1 h2 hq h h' =>
    shareTo_mem ((mul_le_mul_of_nonneg_right h' v0).trans_lt hv) h h1 h2 ((mul_le_mul_of_nonneg_right h' q0).trans hq)
  unfold Cell.two Cell.ends
  by_cases h1 : K.Ahead (a k)
  · obtain ⟨A, eA, hA⟩ := V.place hy h1
    have vA : u k < A := by have := hp.start k; rw [eA] at this; exact WithTop.coe_lt_coe.mp this
    by_cases h2 : K.Ahead (a i)
    · obtain ⟨a', ea, ha⟩ := V.place hy h2
      have za : z < a' := by rw [ea] at hz; exact WithTop.coe_lt_coe.mp hz
      simp only [h1, h2, and_self, ite_true]
      simp only [eA, ea, WithTop.untopD_coe, WithTop.coe_le_coe]
      split_ifs with c
      · exact share_between_ends V hy hv v0 z0 za.le c hA (f := fun x => (x : WithTop ℝ)) (T := univ) (fun _ _ _ _ _ => trivial) (.inl fun x _ y _ h => WithTop.coe_le_coe.mpr h)
      · have c := not_le.mp c
        exact share_between_ends V hy hv v0 v0 vA.le c.le ha (f := oneOver) (T := Ici 0) (fun l s _ h h' => (mem (v0.trans (vA.trans c).le) vA.le c.le ha h h').1)
          (.inr fun x hx y _ h => oneOver_down hx h)
    · simp only [h1, h2, and_false, ite_true, ite_false]
      simp only [eA, hazardFrom_coe]
      have le : ∀ {l s : ℝ}, 0 ≤ l → 0 ≤ s → 0 ≤ 1 - hazardAt (u k) A l s := fun l0 s0 => sub_nonneg.mpr (hazardAt_le_one l0 vA.le s0)
      refine .down ?_ ?_
      · exact oneOver_down (le (r0.trans r1) (s0.trans s1)) (sub_le_sub_left (hazard_down v0 vA.le (r0.trans r1) r2 s2) 1)
      · exact oneOver_down (le r0 s0) (sub_le_sub_left (hazard_down v0 vA.le r0 r1 s1) 1)
  · by_cases h2 : K.Ahead (a i)
    · obtain ⟨a', ea, ha⟩ := V.place hy h2
      have za : z < a' := by rw [ea] at hz; exact WithTop.coe_lt_coe.mp hz
      simp only [h1, h2, false_and, ite_false, ite_true]
      simp only [ea, hazardFrom_coe]
      exact .up (WithTop.coe_le_coe.mpr (sub_le_sub_left (hazard_down z0 za.le r0 r1 s1) 1)) (WithTop.coe_le_coe.mpr (sub_le_sub_left (hazard_down z0 za.le (r0.trans r1) r2 s2) 1))
    · simp only [h1, h2, ite_false]; exact .up le_rfl le_rfl

include hp V hy in
/-- **The product of the two factors is `ρ`** (or `σ`), at a point that is not in `Z` at which the offset has not passed the place; and both are above 0. -/
lemma ratio_by_factors (hq : Good a (K.point y)) (hz : (z : WithTop ℝ) < a i) (hz1 : (K.point y).2.2 * z < 1) :
    ∃ r : ℝ, K.two (u k) (a k) (a i) z (K.point y).2 = r ∧ 0 < r ∧ 0 < K.one (u k) (a k) (a i) z (K.point y).2 ∧
      ratioTo (u k) (a k) (a i) z (K.point y).2.1 (K.point y).2.2 = K.one (u k) (a k) (a i) z (K.point y).2 * r := by
  obtain ⟨⟨v0, v1⟩, hv, t0, t1⟩ := pivot_in hp V hy
  obtain ⟨-, l0, s0, s1⟩ := hq.1
  obtain ⟨-, l1, -, -, -⟩ := V.within hy
  have s2 : (K.point y).2.2 ≤ K.s1 := (V.sides hy).2.1.2.2.1
  set l := (K.point y).2.1 with hl
  set s := (K.point y).2.2 with hs
  have sv : s * u k < 1 := (mul_le_mul_of_nonneg_right s2 v0).trans_lt hv
  have pos := ratio_above (A := a k) (a := a i) l0 sv hz1 (hp.start k) hz fun e => ⟨hq.ahead e k, hq.ahead e i⟩
  -- a start that is passed in the piece is passed at the point, and so `λ > 0`
  have back : ∀ j, ¬K.Ahead (a j) → Passed s (a j) ∧ 0 < l := fun j h => by
    have q := (not_not.mp h).mono (fun r hr => (hp.start_pos j r hr).le) l1
    exact ⟨q, lt_of_le_of_ne l0 fun e => hq.ahead e.symm j q⟩
  have at_s : ∀ {t : ℝ}, 0 ≤ t → K.s1 * t ≤ 1 → s * t ≤ 1 := fun h h' => (mul_le_mul_of_nonneg_right s2 h).trans h'
  have P := ratio_products (v := u k) (y := z) v0 v1 s0 s1 l0
  -- it is enough to have the second factor as a number with which the formula holds
  suffices h : ∃ r : ℝ, K.two (u k) (a k) (a i) z (K.point y).2 = r ∧ 0 < r ∧ ratioTo (u k) (a k) (a i) z l s = K.one (u k) (a k) (a i) z (K.point y).2 * r by
    obtain ⟨r, e1, r0, e2⟩ := h
    exact ⟨r, e1, r0, by rw [e2] at pos; exact pos_of_mul_pos_left pos r0.le, e2⟩
  unfold Cell.one Cell.two
  by_cases h1 : K.Ahead (a k)
  · obtain ⟨A, eA, hA⟩ := V.place hy h1
    have vA : u k < A := by have := hp.start k; rw [eA] at this; exact WithTop.coe_lt_coe.mp this
    have hA' := at_s (v0.trans vA.le) hA
    have zA : l = 0 → s * A < 1 := fun e => by have := hq.ahead e k; rw [eA] at this; exact not_le.mp this
    by_cases h2 : K.Ahead (a i)
    · obtain ⟨a', ea, ha⟩ := V.place hy h2
      have za : z < a' := by rw [ea] at hz; exact WithTop.coe_lt_coe.mp hz
      have a0 : 0 ≤ a' := (hp.start_pos i a' ea).le
      have ha' := at_s a0 ha
      have zi : l = 0 → s * a' < 1 := fun e => by have := hq.ahead e i; rw [ea] at this; exact not_le.mp this
      have toP : ∀ Z, u k < Z → z < Z → s * Z ≤ 1 → (l = 0 → s * Z < 1) → toPivot (u k) Z z (K.point y).2 = spread (u k) l s z Z / spread (u k) l s (u k) Z := fun Z h1 h2 h3 h4 => by
        unfold toPivot
        split_ifs with c
        · exact rest_is v0 v1 s0 s1 l0 c h2.le h1 h3 h4
        · rw [rest_is v0 v1 s0 s1 l0 (not_le.mp c).le h1.le h2 h3 h4, inv_div]
      simp only [h1, h2, and_self, ite_true]
      simp only [eA, ea, ← WithTop.coe_max, WithTop.untopD_coe, WithTop.coe_le_coe]
      split_ifs with c
      · rw [max_eq_left c, toP A vA (za.trans_le c) hA' zA, P.1 A a' vA za c hA' zA]
        refine ⟨_, rfl, ?_, by rw [← hl, ← hs, share_is v0 v1 s0 s1 l0 (za.trans_le c) hA' zA]⟩
        rw [← hl, ← hs, share_is v0 v1 s0 s1 l0 (za.trans_le c) hA' zA]
        exact div_pos (spread_pos_to v0 v1 s0 s1 l0 za ha' zi) (spread_pos_to v0 v1 s0 s1 l0 (za.trans_le c) hA' zA)
      · have c := not_le.mp c
        have j := spread_pos_to v0 v1 s0 s1 l0 vA hA' zA
        have j' := spread_pos_to v0 v1 s0 s1 l0 (vA.trans c) ha' zi
        rw [max_eq_right c.le, toP a' (vA.trans c) za ha' zi, P.2.1 A a' vA za c ha' zi, ← hl, ← hs, share_is v0 v1 s0 s1 l0 (vA.trans c) ha' zi, oneOver,
          ite_eq_right (div_pos j j').ne', inv_div]
        exact ⟨_, rfl, div_pos j' j, rfl⟩
    · obtain ⟨pa, hl0⟩ := back i h2
      have d := pivot_pos (A := (A : WithTop ℝ)) hl0 sv (WithTop.coe_lt_coe.mpr vA)
      simp only [h1, h2, and_false, ite_true, ite_false]
      simp only [eA, ← hl, ← hs, oneOver, ite_eq_right d.ne']
      exact ⟨_, rfl, inv_pos.mpr d, P.2.2.1 A (a i) pa hl0⟩
  · obtain ⟨pA, hl0⟩ := back k h1
    by_cases h2 : K.Ahead (a i)
    · obtain ⟨a', ea, ha⟩ := V.place hy h2
      have za : z < a' := by rw [ea] at hz; exact WithTop.coe_lt_coe.mp hz
      simp only [h1, h2, false_and, ite_true, ite_false]
      simp only [ea, hazardFrom_coe, ← hl, ← hs]
      rcases lt_or_ge (s * a') 1 with c | c
      · refine ⟨_, rfl, ?_, by rw [P.2.2.2.1 (a k) a' pA hl0 hz1 c, hazardAt_in c]⟩
        rw [hazardAt_in c, sub_pos, exp_lt_one_iff]; have := mul_pos hl0 (way_above za hz1 c); linarith
      · refine ⟨_, rfl, by rw [hazardAt_out c]; norm_num, ?_⟩
        rw [P.2.2.2.2 (a k) a' pA c hl0, hazardAt_out c, sub_zero, mul_one]
    · obtain ⟨pa, -⟩ := back i h2
      simp only [h1, h2, false_and, ite_false, ← hl, ← hs]
      exact ⟨1, rfl, one_pos, by rw [P.2.2.2.2 (a k) (a i) pA pa hl0, mul_one]⟩

include hp V hy in
/-- At the two laws the factors are not below 0. -/
lemma factors_nonneg (hz : (z : WithTop ℝ) < a i) : ∀ θ, θ = (K.ends (a k) (a i)).1 ∨ θ = (K.ends (a k) (a i)).2 →
    0 ≤ K.one (u k) (a k) (a i) z θ ∧ 0 ≤ K.two (u k) (a k) (a i) z θ := by
  intro θ hθ
  obtain ⟨t0, t1, t2⟩ := V.ends_in hy _ _ θ hθ
  obtain ⟨⟨v0, v1⟩, hv, t3, t4⟩ := pivot_in hp V hy
  have mem : ∀ {x r q : ℝ}, 0 ≤ q → x ≤ r → r ≤ q → K.s1 * q ≤ 1 → shareTo (u k) θ.1 θ.2 x r q ∈ Icc (0 : ℝ) 1 := fun q0 h1 h2 hq =>
    shareTo_mem ((mul_le_mul_of_nonneg_right t2 v0).trans_lt hv) t1 h1 h2 ((mul_le_mul_of_nonneg_right t2 q0).trans hq)
  have toP : ∀ Z, u k < Z → z < Z → K.s1 * Z ≤ 1 → 0 ≤ toPivot (u k) Z z θ := fun Z h1 h2 h3 => by
    unfold toPivot
    split_ifs with c
    · exact sub_nonneg.mpr (mem (v0.trans h1.le) c h2.le h3).2
    · exact inv_nonneg.mpr (sub_nonneg.mpr (mem (v0.trans h1.le) (not_le.mp c).le h1.le h3).2)
  unfold Cell.one Cell.two
  by_cases h1 : K.Ahead (a k)
  · obtain ⟨A, eA, hA⟩ := V.place hy h1
    have vA : u k < A := by have := hp.start k; rw [eA] at this; exact WithTop.coe_lt_coe.mp this
    by_cases h2 : K.Ahead (a i)
    · obtain ⟨a', ea, ha⟩ := V.place hy h2
      have za : z < a' := by rw [ea] at hz; exact WithTop.coe_lt_coe.mp hz
      simp only [h1, h2, and_self, ite_true]
      simp only [eA, ea, ← WithTop.coe_max, WithTop.untopD_coe, WithTop.coe_le_coe]
      refine ⟨toP _ (vA.trans_le (le_max_left A a')) (za.trans_le (le_max_right A a')) (by rcases le_total A a' with q | q <;> simp [q, hA, ha]), ?_⟩
      split_ifs with c
      · exact WithTop.coe_le_coe.mpr (mem (v0.trans vA.le) za.le c hA).1
      · exact oneOver_nonneg (mem (v0.trans (vA.trans (not_le.mp c)).le) vA.le (not_le.mp c).le ha).1
    · simp only [h1, h2, and_false, ite_true, ite_false]
      simp only [eA, hazardFrom_coe]
      exact ⟨hazardAt_from_zero, oneOver_nonneg (sub_nonneg.mpr (hazardAt_le_one t0 vA.le t1))⟩
  · by_cases h2 : K.Ahead (a i)
    · obtain ⟨a', ea, ha⟩ := V.place hy h2
      have za : z < a' := by rw [ea] at hz; exact WithTop.coe_lt_coe.mp hz
      simp only [h1, h2, false_and, ite_true, ite_false]
      simp only [ea, hazardFrom_coe]
      exact ⟨hazardAt_from_zero, WithTop.coe_le_coe.mpr (sub_nonneg.mpr (hazardAt_le_one t0 za.le t1))⟩
    · simp only [h1, h2, false_and, ite_false]
      exact ⟨hazardAt_from_zero, zero_le_one⟩

lemma untopD_nonneg {x : WithTop ℝ} (h : 0 ≤ x) : 0 ≤ x.untopD 0 := by
  induction x using WithTop.recTopCoe with
  | top => exact le_rfl
  | coe x => exact WithTop.coe_le_coe.mp h

include hp V hy in
lemma ratioLow_nonneg (hz : (z : WithTop ℝ) < a i) : 0 ≤ K.ratioLow (u k) (a k) (a i) z := by
  have h1 := factors_nonneg hp V hy hz _ (Or.inl rfl)
  have h2 := factors_nonneg hp V hy hz _ (Or.inr rfl)
  exact mul_nonneg (le_min h1.1 h2.1) (untopD_nonneg (le_min h1.2 h2.2))

lemma times_from_zero {x : ℝ} {m : WithTop ℝ} (hx : 0 ≤ x) (hm : 0 ≤ m) : 0 ≤ (x : WithTop ℝ) * m := by
  induction m using WithTop.recTopCoe with
  | top =>
    rcases hx.eq_or_lt with rfl | hx
    · simp
    · rw [WithTop.mul_top (WithTop.coe_ne_zero.mpr hx.ne')]; exact le_top
  | coe m => rw [← WithTop.coe_mul]; exact WithTop.coe_le_coe.mpr (mul_nonneg hx (WithTop.coe_le_coe.mp hm))

include hp V hy in
lemma ratioHigh_nonneg (hz : (z : WithTop ℝ) < a i) : 0 ≤ K.ratioHigh (u k) (a k) (a i) z := by
  have h1 := factors_nonneg hp V hy hz _ (Or.inl rfl)
  have h2 := factors_nonneg hp V hy hz _ (Or.inr rfl)
  exact times_from_zero (h1.1.trans (le_max_left _ _)) (h1.2.trans (le_max_left _ _))

include hp V hy in
/-- **Theorem 44, part 2, the range.** At a point of the cell that is not in `Z`, and at which the offset has not passed the place `z`, `ρ` (for the place of an age; `σ` for that of an end)
lies between the product of the lower numbers and that of the higher ones. -/
theorem ratio_in_cell (hq : Good a (K.point y)) (z0 : 0 ≤ z) (hz : (z : WithTop ℝ) < a i) (hz1 : (K.point y).2.2 * z < 1) :
    K.ratioLow (u k) (a k) (a i) z ≤ ratioTo (u k) (a k) (a i) z (K.point y).2.1 (K.point y).2.2 ∧
      ((ratioTo (u k) (a k) (a i) z (K.point y).2.1 (K.point y).2.2 : ℝ) : WithTop ℝ) ≤ K.ratioHigh (u k) (a k) (a i) z := by
  obtain ⟨r, e, r0, o0, f⟩ := ratio_by_factors hp V hy hq hz hz1
  have B1 := one_between hp V hy z0 hz
  have B2 := two_between hp V hy z0 hz
  have n1 := factors_nonneg hp V hy hz _ (Or.inl rfl)
  have n2 := factors_nonneg hp V hy hz _ (Or.inr rfl)
  rw [e] at B2
  rw [f]
  constructor
  · refine mul_le_mul B1.1 ?_ (untopD_nonneg (le_min n1.2 n2.2)) o0.le
    obtain ⟨t, h⟩ := WithTop.ne_top_iff_exists.mp (ne_top_of_le_ne_top WithTop.coe_ne_top B2.1)
    have := B2.1
    rw [← h] at this ⊢
    exact WithTop.coe_le_coe.mp this
  · unfold Cell.ratioHigh
    have h1 := B1.2
    have h2 := B2.2
    generalize max (K.two _ _ _ _ _) (K.two _ _ _ _ _) = m2 at h2 ⊢
    generalize max (K.one _ _ _ _ _) (K.one _ _ _ _ _) = m1 at h1 ⊢
    have m0 : 0 < m1 := o0.trans_le h1
    induction m2 using WithTop.recTopCoe with
    | top => rw [WithTop.mul_top (WithTop.coe_ne_zero.mpr m0.ne')]; exact le_top
    | coe m2 => rw [← WithTop.coe_mul]; exact WithTop.coe_le_coe.mpr (mul_le_mul h1 (WithTop.coe_le_coe.mp h2) r0.le m0.le)

/-! ## The share `q` -/

open Classical in
/-- `q = ρ / σ` at a law: the remainder of the share of `c` to `z`, or `exp (-λ N(c, z))` if the start is passed. -/
noncomputable def Cell.part (K : Cell) (v : ℝ) (a : WithTop ℝ) (c z : ℝ) (θ : ℝ × ℝ) : ℝ := if K.Ahead a then 1 - shareTo v θ.1 θ.2 c z (a.untopD 0) else hazardAt c z θ.1 θ.2

open Classical in
noncomputable def Cell.partEnds (K : Cell) (a : WithTop ℝ) : (ℝ × ℝ) × ℝ × ℝ := if K.Ahead a then (K.first, K.second) else ((K.l0, K.lo 2), (K.l1, K.s1))

noncomputable def Cell.partLow (K : Cell) (v : ℝ) (a : WithTop ℝ) (c z : ℝ) : ℝ := min (K.part v a c z (K.partEnds a).1) (K.part v a c z (K.partEnds a).2)
noncomputable def Cell.partHigh (K : Cell) (v : ℝ) (a : WithTop ℝ) (c z : ℝ) : ℝ := max (K.part v a c z (K.partEnds a).1) (K.part v a c z (K.partEnds a).2)

/-- **Theorem 44, part 3, what `q` is**: with a start that is ahead `J(u, a) / J(b, a)`, and else `exp (-λ N(b, u))`, which falls as `λ` and as `s` rise (`hazard_down`). -/
theorem share_by_products {v l s : ℝ} (hv0 : 0 ≤ v) (hv1 : v < 1) (s0 : 0 ≤ s) (s1 : s ≤ 1) (l0 : 0 ≤ l) {A : WithTop ℝ} (hA : (v : WithTop ℝ) < A) (pA : l = 0 → ¬Passed s A) {c z : ℝ} (cz : c < z)
    (hz : s * z < 1) :
    (∀ a : ℝ, z < a → s * a ≤ 1 → (l = 0 → s * a < 1) → ratioTo v A a z l s / ratioTo v A a c l s = spread v l s z a / spread v l s c a) ∧
    (∀ a, Passed s a → 0 < l → ratioTo v A a z l s / ratioTo v A a c l s = exp (-(l * N c z s))) := by
  have hv : s * v < 1 := (mul_le_of_le_one_left hv0 s1).trans_lt hv1
  have hc : s * c < 1 := proper_before s0 cz.le hz
  constructor
  · intro a za ha z0
    rcases l0.eq_or_lt with rfl | hl
    · obtain ⟨A, rfl, h1⟩ := not_passed (pA rfl)
      have vA := WithTop.coe_lt_coe.mp hA
      have e := fun y (hy : y < a) => ratio_by_spread hv0 hv1 s0 s1 le_rfl (y := y) vA hy h1.le ha fun _ => ⟨h1, z0 rfl⟩
      rw [e z za, e c (cz.trans za), div_div_div_cancel_right₀ (spread_pos_to hv0 hv1 s0 s1 le_rfl vA h1.le fun _ => h1).ne']
    · have a1 := spread_is hv0 hv1 s0 s1 l0 za.le ha z0
      have a2 := spread_is hv0 hv1 s0 s1 l0 (cz.trans za).le ha z0
      rw [ratio_of_ne hl.ne', ratio_of_ne hl.ne', hazardFrom_coe, ← a1, ← a2, div_div_div_cancel_right₀ (pivot_pos hl hv hA).ne', mul_div_mul_left _ _ hl.ne']
  · intro a pa hl
    rw [ratio_of_ne hl.ne', ratio_of_ne hl.ne', hazardFrom_passed pa, sub_zero, sub_zero, div_div_div_cancel_right₀ (pivot_pos hl hv hA).ne', hazardAt_in hz, hazardAt_in hc, ← exp_sub,
      ← N_add hv hc hz]
    congr 1; ring

include hp V hy in
/-- **Theorem 44, part 3, the range.** `q = ρ / σ` lies between its values at the two laws. -/
theorem part_between (hq : Good a (K.point y)) {c : ℝ} (c0 : 0 ≤ c) (cz : c < z) (hz : (z : WithTop ℝ) < a i) (hz1 : (K.point y).2.2 * z < 1) :
    K.partLow (u k) (a i) c z ≤ ratioTo (u k) (a k) (a i) z (K.point y).2.1 (K.point y).2.2 / ratioTo (u k) (a k) (a i) c (K.point y).2.1 (K.point y).2.2 ∧
      ratioTo (u k) (a k) (a i) z (K.point y).2.1 (K.point y).2.2 / ratioTo (u k) (a k) (a i) c (K.point y).2.1 (K.point y).2.2 ≤ K.partHigh (u k) (a i) c z := by
  obtain ⟨⟨v0, v1⟩, hv, t0, t1⟩ := pivot_in hp V hy
  obtain ⟨-, l0, s0, s1⟩ := hq.1
  obtain ⟨-, l1, -, -, -⟩ := V.within hy
  obtain ⟨-, ⟨r0, r1, s2, -, -⟩, -⟩ := V.sides hy
  obtain ⟨m0, m1, m2⟩ := V.rates hy
  have P := share_by_products v0 v1 s0 s1 l0 (hp.start k) (fun e => hq.ahead e k) cz hz1
  change Between _ _ _
  unfold Cell.part Cell.partEnds
  by_cases h : K.Ahead (a i)
  · obtain ⟨a', ea, ha⟩ := V.place hy h
    have za : z < a' := by rw [ea] at hz; exact WithTop.coe_lt_coe.mp hz
    have a0 : 0 ≤ a' := (hp.start_pos i a' ea).le
    have ha' : (K.point y).2.2 * a' ≤ 1 := (mul_le_mul_of_nonneg_right s2 a0).trans ha
    have zi : (K.point y).2.1 = 0 → (K.point y).2.2 * a' < 1 := fun e => by have := hq.ahead e i; rw [ea] at this; exact not_le.mp this
    simp only [h, ite_true]
    simp only [ea, WithTop.untopD_coe]
    rw [P.1 a' za ha' zi, ← rest_is v0 v1 s0 s1 l0 cz.le za.le (cz.trans za) ha' zi]
    exact share_between_ends V hy hv v0 c0 cz.le za.le ha (f := fun x => 1 - x) (T := univ) (fun _ _ _ _ _ => trivial) (.inr fun x _ y _ h => by simp only; linarith)
  · have q := (not_not.mp h).mono (fun r hr => (hp.start_pos i r hr).le) l1
    simp only [h, ite_false]
    rw [P.2 (a i) q (lt_of_le_of_ne l0 fun e => hq.ahead e.symm i q), ← hazardAt_in hz1]
    exact .down (hazard_down c0 cz.le (m0.trans m1) m2 s2) (hazard_down c0 cz.le m0 m1 r1)

include hp V hy in
lemma partLow_nonneg {c : ℝ} (c0 : 0 ≤ c) (cz : c < z) (hz : (z : WithTop ℝ) < a i) : 0 ≤ K.partLow (u k) (a i) c z ∧ 0 ≤ K.partHigh (u k) (a i) c z := by
  obtain ⟨⟨v0, v1⟩, hv, t0, t1⟩ := pivot_in hp V hy
  have n : ∀ θ, θ = (K.partEnds (a i)).1 ∨ θ = (K.partEnds (a i)).2 → 0 ≤ K.part (u k) (a i) c z θ := fun θ hθ => by
    unfold Cell.part
    split_ifs with h
    · obtain ⟨a', ea, ha⟩ := V.place hy h
      have za : z < a' := by rw [ea] at hz; exact WithTop.coe_lt_coe.mp hz
      have e : ∀ A, K.Ahead A → K.ends A (a i) = K.partEnds (a i) := fun A hA => by unfold Cell.ends Cell.partEnds; simp only [hA, h, and_self, ite_true]
      have e := e (a i) h
      obtain ⟨-, t1, t2⟩ := V.ends_in hy (a i) (a i) θ (by rwa [e])
      rw [ea]
      exact sub_nonneg.mpr (shareTo_mem ((mul_le_mul_of_nonneg_right t2 v0).trans_lt hv) t1 cz.le za.le ((mul_le_mul_of_nonneg_right t2 (c0.trans (cz.trans za).le)).trans ha)).2
    · exact hazardAt_from_zero
  exact ⟨le_min (n _ (Or.inl rfl)) (n _ (Or.inr rfl)), (n _ (Or.inl rfl)).trans (le_max_left _ _)⟩

end Cells

end Surpyval.MeasureOffsetWindowSquares
