import SurpyvalProofs.MeasureOffsetWindowSquaresLoose
import SurpyvalProofs.MeasureOffsetWindowSquaresGrowth
import SurpyvalProofs.MeasureOffsetWindowSquaresFormulas

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: between which numbers the slopes lie

Theorem 47, parts 2, 3 and 4, of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows").

* `Span`: two numbers, either of which can be infinite; `Holds` that a number is between them. `times`, `less` and `flip` are the ranges of a product, of a difference and of minus a number.
* **Part 3 over a cell** of any kind: `Kind.logSpan` is `[Λ⁻, Λ⁺]` and `Kind.waySpan` `[W⁻, W⁺]` (`log_over_cell`, `way_over_cell`), and `Kind.rateSpan` and `Kind.placeSpan` are the two numbers of the slopes of `e` in `c` and in `s`
  (`power_rate_between`, `power_place_between`).
* **Part 4**: `Cell.heightSpan`, `Cell.otherBy` and `Cell.squareSpan` are the two numbers for the slopes of the chance of a point that the offset reaches within the cell, by `h`, by `c` and `s`, and for those of its square.
  `loose_numbers`: the slopes lie between them. `loose_sum_numbers`: the same for the sum of the squares of all these points.
* `loose_numbers_finite`: the numbers by `h` are finite, those by `c` if `s₀ > 0` and `λ₀ > 0`, and those by `s` if `s₀ > 0` and `λ₀ ≥ s₁`, that is with no shape below 1 in the cell. `loose_slopes_bounded`: with no shape below 1 the slopes
  have a bound, also where `s₀ = 0`. `pow_no_bound`: for a shape below 1 there need not be one.
* **Part 2**: `slopes_by_start_between`: the slopes of the sum of the other points by `c` and `s`, with that of `e` at the start in the range of part 3. `formula_range_open`, `formula_range_end` and `rest_slope_range`: the range that the
  formulas of Theorem 46, part 3, give for a slope.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N N1 N_slope N_same N1_same)
open MeasureWindowSquares (gone)
open MeasureWindowKappa

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## Two numbers, which can be infinite -/

/-- Two numbers, of which either can be infinite. -/
structure Span where
  lo : EReal
  hi : EReal

/-- A number between them. -/
def Span.Holds (r : Span) (x : ℝ) : Prop := r.lo ≤ x ∧ (x : EReal) ≤ r.hi

/-- Both are finite. -/
def Span.Finite (r : Span) : Prop := ∃ x y : ℝ, r = ⟨x, y⟩

/-- The range of a product: the least and the largest of the four products of the ends (with `0 * ∞ = 0`). -/
noncomputable def Span.times (a b : Span) : Span :=
  ⟨min (min (a.lo * b.lo) (a.lo * b.hi)) (min (a.hi * b.lo) (a.hi * b.hi)), max (max (a.lo * b.lo) (a.lo * b.hi)) (max (a.hi * b.lo) (a.hi * b.hi))⟩

/-- That of a difference, and of minus a number. -/
noncomputable def Span.less (a b : Span) : Span := ⟨a.lo - b.hi, a.hi - b.lo⟩
noncomputable def Span.flip (a : Span) : Span := ⟨-a.hi, -a.lo⟩

/-- Of two numbers the lower and the higher. -/
noncomputable def Span.hull (x y : ℝ) : Span := ⟨((min x y : ℝ) : EReal), ((max x y : ℝ) : EReal)⟩

lemma one_side {x1 x2 x c : EReal} (h1 : x1 ≤ x) (h2 : x ≤ x2) : min (x1 * c) (x2 * c) ≤ x * c ∧ x * c ≤ max (x1 * c) (x2 * c) := by
  rcases le_total 0 c with h | h
  · exact ⟨(min_le_left _ _).trans (mul_le_mul_of_nonneg_right h1 h), (mul_le_mul_of_nonneg_right h2 h).trans (le_max_right _ _)⟩
  · exact ⟨(min_le_right _ _).trans (EReal.mul_le_mul_of_nonpos_right h2 h), (EReal.mul_le_mul_of_nonpos_right h1 h).trans (le_max_left _ _)⟩

theorem span_times {a b : Span} {x y : ℝ} (ha : a.Holds x) (hb : b.Holds y) : (a.times b).Holds (x * y) := by
  have A := one_side (c := (y : EReal)) ha.1 ha.2
  have B : ∀ z : EReal, min (z * b.lo) (z * b.hi) ≤ z * y ∧ z * y ≤ max (z * b.lo) (z * b.hi) := fun z => by
    have := one_side (c := z) hb.1 hb.2
    simpa only [mul_comm] using this
  rw [Span.Holds, EReal.coe_mul]
  exact ⟨(min_le_min (B a.lo).1 (B a.hi).1).trans A.1, A.2.trans (max_le_max (B a.lo).2 (B a.hi).2)⟩

theorem span_less {a b : Span} {x y : ℝ} (ha : a.Holds x) (hb : b.Holds y) : (a.less b).Holds (x - y) := by
  rw [Span.Holds, EReal.coe_sub]; exact ⟨EReal.sub_le_sub ha.1 hb.2, EReal.sub_le_sub ha.2 hb.1⟩

theorem span_flip {a : Span} {x : ℝ} (ha : a.Holds x) : a.flip.Holds (-x) := by
  rw [Span.Holds, EReal.coe_neg]; exact ⟨EReal.neg_le_neg_iff.mpr ha.2, EReal.neg_le_neg_iff.mpr ha.1⟩

lemma span_of_two {p q x : ℝ} (h1 : p ≤ x) (h2 : x ≤ q) : (Span.mk p q).Holds x := ⟨EReal.coe_le_coe_iff.mpr h1, EReal.coe_le_coe_iff.mpr h2⟩
lemma span_hull {p q x : ℝ} (h1 : min p q ≤ x) (h2 : x ≤ max p q) : (Span.hull p q).Holds x := span_of_two h1 h2

lemma finite_real (p q : ℝ) : (Span.mk p q).Finite := ⟨p, q, rfl⟩
lemma finite_times {a b : Span} (ha : a.Finite) (hb : b.Finite) : (a.times b).Finite := by
  obtain ⟨x, y, rfl⟩ := ha
  obtain ⟨z, t, rfl⟩ := hb
  exact ⟨min (min (x * z) (x * t)) (min (y * z) (y * t)), max (max (x * z) (x * t)) (max (y * z) (y * t)), by simp only [Span.times, ← EReal.coe_mul, ← EReal.coe_strictMono.monotone.map_min, ← EReal.coe_strictMono.monotone.map_max]⟩
lemma finite_less {a b : Span} (ha : a.Finite) (hb : b.Finite) : (a.less b).Finite := by
  obtain ⟨x, y, rfl⟩ := ha
  obtain ⟨z, t, rfl⟩ := hb
  exact ⟨x - t, y - z, by simp only [Span.less, EReal.coe_sub]⟩
lemma finite_flip {a : Span} (ha : a.Finite) : a.flip.Finite := by
  obtain ⟨x, y, rfl⟩ := ha
  exact ⟨-y, -x, by simp only [Span.flip, EReal.coe_neg]⟩

/-! ## The slopes of a power -/

section Power

variable {β b0 b1 t t0 t1 : ℝ}

/-- `ζ ^ β log (1 / ζ)` at the two ends of `ζ`, the lower of them. -/
noncomputable def logLow (β t0 t1 : ℝ) : ℝ := min (t0 ^ β * log (1 / t0)) (t1 ^ β * log (1 / t1))

open Classical in
/-- The highest that it is from `t₁` to `t₀`: `1 / (e β)` if `e ^ (-1 / β)` is between them, and else at an end. For `β = 0` it has no bound at 0. -/
noncomputable def logHigh (β t0 t1 : ℝ) : EReal :=
  if β ≤ 0 then ⊤ else if t1 < exp (-(1 / β)) ∧ exp (-(1 / β)) < t0 then ((1 / (exp 1 * β) : ℝ) : EReal) else ((max (t0 ^ β * log (1 / t0)) (t1 ^ β * log (1 / t1)) : ℝ) : EReal)

open Classical in
/-- `ζ ^ (β - 1)`, which is infinite at 0 for `β < 1`. -/
noncomputable def powAt (β t : ℝ) : EReal := if t = 0 ∧ β < 1 then ⊤ else ((t ^ (β - 1) : ℝ) : EReal)

/-- **Between which numbers `ζ ^ β log (1 / ζ)` lies**, for `ζ` from `t₁` to `t₀` and `β` from `b₀` to `b₁`. At `ζ = 0` it is 0. -/
theorem log_part_between (h1 : 0 ≤ t1) (h2 : t1 ≤ t) (h3 : t ≤ t0) (h4 : t0 ≤ 1) (hb : b0 ≤ β) (hb' : β ≤ b1) (hβ : 0 ≤ β) :
    (Span.mk (logLow b1 t0 t1) (logHigh b0 t0 t1)).Holds (t ^ β * log (1 / t)) := by
  have tm : t ∈ Icc (0 : ℝ) 1 := ⟨h1.trans h2, h3.trans h4⟩
  have mem0 : t0 ∈ Icc (0 : ℝ) 1 := ⟨tm.1.trans h3, h4⟩
  constructor
  · refine EReal.coe_le_coe_iff.mpr (le_trans ?_ (power_log_falls tm hb'))
    rcases (hβ.trans hb').eq_or_lt with z | z
    · -- for the shape 0 it is `log (1 / ζ)`
      unfold logLow
      simp only [← z, rpow_zero, one_mul]
      rcases tm.1.eq_or_lt with q | q
      · rw [← q, le_antisymm (h2.trans q.ge) h1]; exact min_le_right _ _
      · exact (min_le_left _ _).trans (log_le_log (one_div_pos.mpr (q.trans_le h3)) (one_div_le_one_div_of_le q h3))
    obtain ⟨up, down, -⟩ := power_log_hump z
    rcases le_total t (exp (-(1 / b1))) with q | q
    · exact (min_le_right _ _).trans (up.monotoneOn ⟨h1, h2.trans q⟩ ⟨tm.1, q⟩ h2)
    · exact (min_le_left _ _).trans (down.antitoneOn ⟨q, tm.2⟩ ⟨q.trans h3, h4⟩ h3)
  · unfold logHigh
    split_ifs with c0 c1
    · exact le_top
    · refine EReal.coe_le_coe_iff.mpr ((power_log_falls tm hb).trans ?_)
      obtain ⟨up, down, top⟩ := power_log_hump (not_le.mp c0)
      have small : exp (-(1 / b0)) ≤ 1 := c1.2.le.trans h4
      rw [← top]
      rcases le_total t (exp (-(1 / b0))) with q | q
      · exact up.monotoneOn ⟨tm.1, q⟩ ⟨(exp_pos _).le, le_rfl⟩ q
      · exact down.antitoneOn ⟨le_rfl, small⟩ ⟨q, tm.2⟩ q
    · refine EReal.coe_le_coe_iff.mpr ((power_log_falls tm hb).trans ?_)
      obtain ⟨up, down, -⟩ := power_log_hump (not_le.mp c0)
      rcases not_and_or.mp c1 with q | q
      · have q := not_lt.mp q
        exact (down.antitoneOn ⟨q, h2.trans tm.2⟩ ⟨q.trans h2, tm.2⟩ h2).trans (le_max_right _ _)
      · have q := not_lt.mp q
        exact (up.monotoneOn ⟨tm.1, h3.trans q⟩ ⟨mem0.1, q⟩ h3).trans (le_max_left _ _)

lemma log_part_nonneg (ht : t ∈ Icc (0 : ℝ) 1) : 0 ≤ t ^ β * log (1 / t) := by
  rcases ht.1.eq_or_lt with h | h
  · rw [← h]; simp
  · exact mul_nonneg (rpow_nonneg ht.1 _) (log_nonneg ((one_le_div h).mpr ht.2))

lemma powAt_from_zero (ht : 0 ≤ t) : 0 ≤ powAt β t := by
  unfold powAt; split_ifs
  · exact le_top
  · exact EReal.coe_nonneg.mpr (rpow_nonneg ht _)

/-- `ζ ^ (β - 1)` goes one way in `ζ`: up for `β ≥ 1`, and down for `β < 1`. -/
lemma pow_one_way (h1 : 0 ≤ t1) (h2 : t1 ≤ t) (h3 : t ≤ t0) (h0 : 0 < t) : min (powAt β t0) (powAt β t1) ≤ ((t ^ (β - 1) : ℝ) : EReal) ∧ ((t ^ (β - 1) : ℝ) : EReal) ≤ max (powAt β t0) (powAt β t1) := by
  have n0 : ¬(t0 = 0 ∧ β < 1) := fun h => by have := h0.trans_le h3; exact this.ne' h.1
  rcases le_or_gt 1 β with q | q
  · have n1 : ¬(t1 = 0 ∧ β < 1) := fun h => absurd h.2 (not_lt.mpr q)
    rw [powAt, powAt, ite_eq_right n0, ite_eq_right n1]
    exact ⟨(min_le_right _ _).trans (EReal.coe_le_coe_iff.mpr (rpow_le_rpow h1 h2 (by linarith))), (EReal.coe_le_coe_iff.mpr (rpow_le_rpow h0.le h3 (by linarith))).trans (le_max_left _ _)⟩
  · rw [powAt, powAt, ite_eq_right n0]
    refine ⟨(min_le_left _ _).trans (EReal.coe_le_coe_iff.mpr (rpow_le_rpow_of_nonpos h0 h3 (by linarith))), le_trans ?_ (le_max_right _ _)⟩
    split_ifs with e
    · exact le_top
    · exact EReal.coe_le_coe_iff.mpr (rpow_le_rpow_of_nonpos (lt_of_le_of_ne h1 fun r => e ⟨r.symm, q⟩) h2 (by linarith))

/-- **Between which numbers `β ζ ^ (β - 1) r` lies**, for a factor `r` from `r₀` to `r₁`. -/
theorem pow_part_between {r r0 r1 : ℝ} (h1 : 0 ≤ t1) (h2 : t1 ≤ t) (h3 : t ≤ t0) (h4 : t0 ≤ 1) (h0 : 0 < t) (hb0 : 0 ≤ b0) (hb : b0 ≤ β) (hb' : β ≤ b1) (r0' : 0 ≤ r0) (hr : r0 ≤ r) (hr' : r ≤ r1) :
    (Span.mk ((b0 : EReal) * min (powAt b1 t0) (powAt b1 t1) * r0) (b1 * max (powAt b0 t0) (powAt b0 t1) * r1)).Holds (β * t ^ (β - 1) * r) := by
  have t1' := h3.trans h4
  have p := rpow_nonneg h0.le (β - 1)
  have lo := (pow_one_way (β := b1) h1 h2 h3 h0).1.trans (EReal.coe_le_coe_iff.mpr (power_falls h0 t1' hb'))
  have hi := (EReal.coe_le_coe_iff.mpr (power_falls h0 t1' hb)).trans (pow_one_way (β := b0) h1 h2 h3 h0).2
  have β0 := hb0.trans hb
  have n1 : 0 ≤ min (powAt b1 t0) (powAt b1 t1) := le_min (powAt_from_zero (h0.le.trans h3)) (powAt_from_zero h1)
  rw [Span.Holds, EReal.coe_mul, EReal.coe_mul]
  have c := fun {x : ℝ} (h : 0 ≤ x) => EReal.coe_nonneg.mpr h
  constructor
  · exact mul_le_mul (mul_le_mul (EReal.coe_le_coe_iff.mpr hb) lo n1 (c β0)) (EReal.coe_le_coe_iff.mpr hr) (c r0') (EReal.mul_nonneg (c β0) (c p))
  · exact mul_le_mul (mul_le_mul (EReal.coe_le_coe_iff.mpr hb') hi (c p) (c (β0.trans hb'))) (EReal.coe_le_coe_iff.mpr hr') (c (r0'.trans hr))
      (EReal.mul_nonneg (c (β0.trans hb')) ((c p).trans hi))

/-- **For a shape below 1 `β ζ ^ (β - 1)` has no bound** as `ζ` goes to 0, so that one of the numbers has to be infinite where the age is reached at the end of the cell. -/
theorem pow_no_bound (h0 : 0 < β) (h1 : β < 1) : Tendsto (fun t : ℝ => β * t ^ (β - 1)) (𝓝[>] 0) atTop := (tendsto_rpow_neg_nhdsGT_zero (by linarith)).const_mul_atTop h0

end Power

/-! ## The slopes of `e` over a cell -/

section Hazard

/-- The least and the largest `β = λ / s` of a cell: `1 - c` in a slow one, `1 + c / s` in a fast and `c / s` in a passed one. -/
noncomputable def Kind.shapeLow (κ : Kind) (c0 c1 s1 : ℝ) : ℝ := match κ with
  | .fast => 1 + c0 / s1
  | .slow => 1 - c1
  | .passed => c0 / s1
noncomputable def Kind.shapeHigh (κ : Kind) (c0 c1 s0 : ℝ) : ℝ := match κ with
  | .fast => 1 + c1 / s0
  | .slow => 1 - c0
  | .passed => c1 / s0

variable {κ : Kind} {c c0 c1 s s0 s1 v z : ℝ}

lemma shape_between (h0 : 0 ≤ c0) (h1 : c0 ≤ c) (h2 : c ≤ c1) (h4 : s0 ≤ s) (h5 : s ≤ s1) (hs : 0 < s) (hk : κ = .slow → c1 ≤ 1) :
    0 ≤ κ.shapeLow c0 c1 s1 ∧ κ.shapeLow c0 c1 s1 ≤ κ.rate c s / s ∧ (κ = .slow ∨ 0 < s0 → κ.rate c s / s ≤ κ.shapeHigh c0 c1 s0) := by
  have s1' := hs.trans_le h5
  have a : 0 ≤ c0 / s1 := div_nonneg h0 s1'.le
  have b : c0 / s1 ≤ c / s := div_le_div₀ (h0.trans h1) h1 hs h5
  have d : 0 < s0 → c / s ≤ c1 / s0 := fun p => div_le_div₀ ((h0.trans h1).trans h2) h2 p h4
  have n := hs.ne'
  cases κ with
  | fast =>
    have e : Kind.fast.rate c s / s = 1 + c / s := by simp only [Kind.rate]; field_simp; ring
    rw [e]; exact ⟨show 0 ≤ 1 + c0 / s1 by linarith, show 1 + c0 / s1 ≤ _ by linarith, fun q => show _ ≤ 1 + c1 / s0 by have := d (q.resolve_left (by simp)); linarith⟩
  | slow =>
    have e : Kind.slow.rate c s / s = 1 - c := by simp only [Kind.rate]; field_simp
    have := hk rfl
    rw [e]; exact ⟨show 0 ≤ 1 - c1 by linarith, show 1 - c1 ≤ _ by linarith, fun _ => show _ ≤ 1 - c0 by linarith⟩
  | passed => exact ⟨a, b, fun q => d (q.resolve_left (by simp))⟩

/-- **`Λ⁻` and `Λ⁺`**, between which `ζ ^ β log (1 / ζ)` lies over the cell. -/
noncomputable def Kind.logSpan (κ : Kind) (c0 c1 s0 s1 v z : ℝ) : Span := ⟨logLow (κ.shapeHigh c0 c1 s0) (zeta v z s0) (zeta v z s1), logHigh (κ.shapeLow c0 c1 s1) (zeta v z s0) (zeta v z s1)⟩

/-- **The two numbers of the slope of `e` in `c`**: `[Λ⁻, Λ⁺]` in a slow cell, and `[-Λ⁺ / s₀, -Λ⁻ / s₁]` in another. Where `s₀ = 0` and the cell is not slow the first of them is infinite, and the second 0 as `ζ₀ = 1`. -/
noncomputable def Kind.rateSpan (κ : Kind) (c0 c1 s0 s1 v z : ℝ) : Span :=
  if κ = .slow then κ.logSpan c0 c1 s0 s1 v z
  else if s0 = 0 then ⟨⊥, 0⟩
  else ⟨-(logHigh (κ.shapeLow c0 c1 s1) (zeta v z s0) (zeta v z s1) * ((1 / s0 : ℝ) : EReal)), ((-(logLow (κ.shapeHigh c0 c1 s0) (zeta v z s0) (zeta v z s1) * (1 / s1)) : ℝ) : EReal)⟩

/-- **`W⁻` and `W⁺`**, between which `β ζ ^ (β - 1) (z - v) / (1 - s v)²` lies over the cell. -/
noncomputable def Kind.waySpan (κ : Kind) (c0 c1 s0 s1 v z : ℝ) : Span :=
  ⟨(κ.shapeLow c0 c1 s1 : EReal) * min (powAt (κ.shapeHigh c0 c1 s0) (zeta v z s0)) (powAt (κ.shapeHigh c0 c1 s0) (zeta v z s1)) * (((z - v) / (1 - s0 * v) ^ 2 : ℝ) : EReal),
    (κ.shapeHigh c0 c1 s0 : EReal) * max (powAt (κ.shapeLow c0 c1 s1) (zeta v z s0)) (powAt (κ.shapeLow c0 c1 s1) (zeta v z s1)) * (((z - v) / (1 - s1 * v) ^ 2 : ℝ) : EReal)⟩

/-- **And those of the slope in `s`**: `[-W⁺, -W⁻]` in a slow cell, and `[c₀ Λ⁻ / s₁² - W⁺, c₁ Λ⁺ / s₀² - W⁻]` in another. Where `s₀ = 0` and the cell is not slow both are infinite. -/
noncomputable def Kind.placeSpan (κ : Kind) (c0 c1 s0 s1 v z : ℝ) : Span :=
  if κ = .slow then (κ.waySpan c0 c1 s0 s1 v z).flip
  else if s0 = 0 then ⟨⊥, ⊤⟩
  else Span.less ⟨((c0 / s1 ^ 2 * logLow (κ.shapeHigh c0 c1 s0) (zeta v z s0) (zeta v z s1) : ℝ) : EReal), ((c1 / s0 ^ 2 : ℝ) : EReal) * logHigh (κ.shapeLow c0 c1 s1) (zeta v z s0) (zeta v z s1)⟩
    (κ.waySpan c0 c1 s0 s1 v z)

variable (v0 : 0 ≤ v) (vz : v < z) (hv : s1 * v < 1) (h0 : 0 ≤ c0) (h1 : c0 ≤ c) (h2 : c ≤ c1) (h3 : 0 ≤ s0) (h4 : s0 ≤ s) (h5 : s ≤ s1) (hs : 0 < s) (hk : κ = .slow → c1 ≤ 1)

include v0 vz hv in
/-- `ζ` falls as `s` rises. -/
lemma zeta_falls {r r' : ℝ} (h : r ≤ r') (h' : r' ≤ s1) : zeta v z r' ≤ zeta v z r := by
  have p : ∀ {q : ℝ}, q ≤ s1 → 0 < 1 - q * v := fun h => by have := mul_le_mul_of_nonneg_right h v0; linarith
  rw [zeta, zeta, div_le_div_iff₀ (p h') (p (h.trans h'))]
  rcases le_total (1 - r' * z) 0 with q | q
  · rw [max_eq_left q, zero_mul]; exact mul_nonneg (le_max_left _ _) (p h').le
  · have q' : 0 ≤ 1 - r * z := by have := mul_le_mul_of_nonneg_right h (v0.trans vz.le); linarith
    rw [max_eq_right q, max_eq_right q']; nlinarith

include v0 vz hv h3 h4 h5 in
lemma zeta_range : 0 ≤ zeta v z s1 ∧ zeta v z s1 ≤ zeta v z s ∧ zeta v z s ≤ zeta v z s0 ∧ zeta v z s0 ≤ 1 := by
  have p : ∀ {q : ℝ}, q ≤ s1 → q * v < 1 := fun h => (mul_le_mul_of_nonneg_right h v0).trans_lt hv
  exact ⟨(zeta_mem (h3.trans (h4.trans h5)) hv vz.le).1, zeta_falls v0 vz hv h5 le_rfl, zeta_falls v0 vz hv h4 h5, (zeta_mem h3 (p (h4.trans h5)) vz.le).2⟩

include v0 vz hv h0 h1 h2 h3 h4 h5 hs hk

/-- **Theorem 47, part 3, over a cell, `Λ⁻` and `Λ⁺`.** -/
theorem log_over_cell (h : κ = .slow ∨ 0 < s0) : (κ.logSpan c0 c1 s0 s1 v z).Holds (zeta v z s ^ (κ.rate c s / s) * log (1 / zeta v z s)) := by
  obtain ⟨z1, z2, z3, z4⟩ := zeta_range v0 vz hv h3 h4 h5
  obtain ⟨b0, b1, b2⟩ := shape_between h0 h1 h2 h4 h5 hs hk
  exact log_part_between z1 z2 z3 z4 b1 (b2 h) (b0.trans b1)

/-- **Theorem 47, part 3, over a cell, the slope in `c`.** (Where the age is reached it is 0.) -/
theorem power_rate_between : (κ.rateSpan c0 c1 s0 s1 v z).Holds
    (if κ = .slow then zeta v z s ^ (κ.rate c s / s) * log (1 / zeta v z s) else -(zeta v z s ^ (κ.rate c s / s) * log (1 / zeta v z s) / s)) := by
  obtain ⟨z1, z2, z3, z4⟩ := zeta_range v0 vz hv h3 h4 h5
  have logs := log_over_cell v0 vz hv h0 h1 h2 h3 h4 h5 hs hk
  unfold Kind.rateSpan
  split_ifs with e e'
  · exact logs (Or.inl e)
  · exact ⟨bot_le, EReal.coe_nonpos.mpr (neg_nonpos.mpr (div_nonneg (log_part_nonneg ⟨z1.trans z2, z3.trans z4⟩) hs.le))⟩
  · have s0' : 0 < s0 := lt_of_le_of_ne h3 (Ne.symm e')
    obtain ⟨l1, l2⟩ := logs (Or.inr s0')
    have n : 0 ≤ zeta v z s ^ (κ.rate c s / s) * log (1 / zeta v z s) := log_part_nonneg ⟨z1.trans z2, z3.trans z4⟩
    have a : 1 / s ≤ 1 / s0 := one_div_le_one_div_of_le s0' h4
    have a' : 1 / s1 ≤ 1 / s := one_div_le_one_div_of_le hs h5
    have l1 := EReal.coe_le_coe_iff.mp l1
    have s1' : 0 < 1 / s1 := one_div_pos.mpr (hs.trans_le h5)
    have e1 : zeta v z s ^ (κ.rate c s / s) * log (1 / zeta v z s) / s = zeta v z s ^ (κ.rate c s / s) * log (1 / zeta v z s) * (1 / s) := div_eq_mul_one_div _ _
    rw [e1]
    constructor
    · change -(_ : EReal) ≤ _
      rw [EReal.coe_neg]
      refine EReal.neg_le_neg_iff.mpr ?_
      rw [EReal.coe_mul]
      exact mul_le_mul l2 (EReal.coe_le_coe_iff.mpr a) (EReal.coe_nonneg.mpr (one_div_pos.mpr hs).le) ((EReal.coe_nonneg.mpr n).trans l2)
    · refine EReal.coe_le_coe_iff.mpr (neg_le_neg ?_)
      exact (mul_le_mul_of_nonneg_right l1 s1'.le).trans (mul_le_mul_of_nonneg_left a' n)

variable (hz : s * z < 1)
include hz

/-- **Theorem 47, part 3, over a cell, `W⁻` and `W⁺`.** -/
theorem way_over_cell (h : κ = .slow ∨ 0 < s0) : (κ.waySpan c0 c1 s0 s1 v z).Holds (κ.rate c s / s * zeta v z s ^ (κ.rate c s / s - 1) * ((z - v) / (1 - s * v) ^ 2)) := by
  obtain ⟨z1, z2, z3, z4⟩ := zeta_range v0 vz hv h3 h4 h5
  obtain ⟨b0, b1, b2⟩ := shape_between h0 h1 h2 h4 h5 hs hk
  have q : ∀ {r : ℝ}, r ≤ s1 → 0 < 1 - r * v := fun h => by have := mul_le_mul_of_nonneg_right h v0; linarith
  have d : 0 < z - v := sub_pos.mpr vz
  have f : ∀ {r r' : ℝ}, r ≤ r' → r' ≤ s1 → (z - v) / (1 - r * v) ^ 2 ≤ (z - v) / (1 - r' * v) ^ 2 := fun h h' =>
    div_le_div_of_nonneg_left d.le (pow_pos (q h') 2) (pow_le_pow_left₀ (q h').le (by have := mul_le_mul_of_nonneg_right h v0; linarith) 2)
  exact pow_part_between z1 z2 z3 z4 (zeta_pos ((mul_le_mul_of_nonneg_right h5 v0).trans_lt hv) hz) b0 b1 (b2 h) (div_nonneg d.le (sq_nonneg _)) (f h4 h5) (f h5 le_rfl)

/-- **Theorem 47, part 3, over a cell, the slope in `s`.** -/
theorem power_place_between : (κ.placeSpan c0 c1 s0 s1 v z).Holds
    (-(κ.rate c s / s * zeta v z s ^ (κ.rate c s / s - 1) * ((z - v) / (1 - s * v) ^ 2)) +
      if κ = .slow then 0 else c / s ^ 2 * (zeta v z s ^ (κ.rate c s / s) * log (1 / zeta v z s))) := by
  obtain ⟨z1, z2, z3, z4⟩ := zeta_range v0 vz hv h3 h4 h5
  have way := way_over_cell v0 vz hv h0 h1 h2 h3 h4 h5 hs hk hz
  unfold Kind.placeSpan
  split_ifs with e e'
  · rw [add_zero]; exact span_flip (way (Or.inl e))
  · exact ⟨bot_le, le_top⟩
  · have s0' : 0 < s0 := lt_of_le_of_ne h3 (Ne.symm e')
    obtain ⟨l1, l2⟩ := log_over_cell v0 vz hv h0 h1 h2 h3 h4 h5 hs hk (Or.inr s0')
    have n : 0 ≤ zeta v z s ^ (κ.rate c s / s) * log (1 / zeta v z s) := log_part_nonneg ⟨z1.trans z2, z3.trans z4⟩
    have c' := h0.trans h1
    have a : c / s ^ 2 ≤ c1 / s0 ^ 2 := div_le_div₀ (c'.trans h2) h2 (pow_pos s0' 2) (pow_le_pow_left₀ h3 h4 2)
    have a' : c0 / s1 ^ 2 ≤ c / s ^ 2 := div_le_div₀ c' h1 (pow_pos hs 2) (pow_le_pow_left₀ hs.le h5 2)
    have a0 : 0 ≤ c0 / s1 ^ 2 := div_nonneg h0 (sq_nonneg _)
    rw [neg_add_eq_sub]
    refine span_less ⟨EReal.coe_le_coe_iff.mpr ?_, ?_⟩ (way (Or.inr s0'))
    · exact (mul_le_mul_of_nonneg_left (EReal.coe_le_coe_iff.mp l1) a0).trans (mul_le_mul_of_nonneg_right a' n)
    · rw [EReal.coe_mul]
      exact mul_le_mul (EReal.coe_le_coe_iff.mpr a) l2 (EReal.coe_nonneg.mpr n) (EReal.coe_nonneg.mpr ((a0.trans a').trans a))

end Hazard

/-! ## The numbers of a point that the offset reaches within the cell -/

section Terms

variable {h h0 h1 r r0 r1 C C0 C1 : ℝ}

/-- `r κ'(h r)` falls as `r` rises and rises with `h`. -/
lemma over_between (hh0 : 0 ≤ h0) (hh : h0 ≤ h) (hh' : h ≤ h1) (hr0 : 0 ≤ r0) (hr : r0 ≤ r) (hr' : r ≤ r1) :
    (Span.mk ((r1 * kappa1 (h0 * r1) : ℝ) : EReal) ((r0 * kappa1 (h1 * r0) : ℝ) : EReal)).Holds (r * kappa1 (h * r)) := by
  have n := hh0.trans hh
  have up : ∀ {m x y : ℝ}, 0 ≤ m → 0 ≤ x → x ≤ y → m * kappa1 (x * m) ≤ m * kappa1 (y * m) := fun {m x y} hm hx hxy => by
    rcases hm.eq_or_lt with rfl | hm
    · simp
    · exact (by_rate hm).1.monotoneOn hx (hx.trans hxy) hxy
  have down : ∀ {x y : ℝ}, 0 ≤ x → x ≤ y → y * kappa1 (h * y) ≤ x * kappa1 (h * x) := fun hx hxy => (by_way n).1.antitoneOn hx (hx.trans hxy) hxy
  exact span_of_two ((up ((hr0.trans hr).trans hr') hh0 hh).trans (down (hr0.trans hr) hr')) ((down hr0 hr).trans (up hr0 n hh'))

/-- `C + ψ(C)` rises. -/
lemma psi_sum_rises : MonotoneOn (fun C => C + psi C) (Ici 0) := by
  refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun C _ => ((hasDerivAt_id C).add (psi_has_slope C)).continuousAt.continuousWithinAt) (fun C _ => ((hasDerivAt_id C).add (psi_has_slope C)).differentiableAt.differentiableWithinAt)
    fun C hC => ?_
  rw [interior_Ici] at hC
  have d : HasDerivAt (fun C => C + psi C) (1 + psi1 C) C := (hasDerivAt_id C).add (psi_has_slope C)
  rw [d.deriv]
  have := psi1_rises.2.1.monotoneOn (mem_Ici.mpr le_rfl) (mem_Ici.mpr (le_of_lt hC)) (le_of_lt hC)
  rw [psi1_zero] at this; linarith

end Terms

section Cells

variable {ι : Type*} [Fintype ι] {u w p : ι → ℝ} {a : ι → WithTop ℝ} {b : ι → WithBot ℝ} {k : ι} {K : Cell} {y : Fin 3 → ℝ} {i : ι}

/-- The higher number of `ρ` and of `σ` (Theorem 44, part 2) as a number. -/
noncomputable def Cell.ratioTop (K : Cell) (v : ℝ) (A a : WithTop ℝ) (z : ℝ) : ℝ := (K.ratioHigh v A a z).untopD 0

/-- The ranges of `ρ` or `σ`, of `h`, of `exp (-D)` and of `F`. -/
noncomputable def Cell.ratioSpan (K : Cell) (v : ℝ) (A a : WithTop ℝ) (z : ℝ) : Span := ⟨(K.ratioLow v A a z : ℝ), (K.ratioTop v A a z : ℝ)⟩
noncomputable def Cell.sizeSpan (K : Cell) : Span := ⟨(K.lo 0 : ℝ), (K.top 0 : ℝ)⟩
noncomputable def Cell.leftSpan (K : Cell) (v : ℝ) (A a : WithTop ℝ) (z : ℝ) : Span :=
  ⟨(exp (-(K.top 0 * K.ratioTop v A a z)) : ℝ), (exp (-(K.lo 0 * K.ratioLow v A a z)) : ℝ)⟩
noncomputable def Cell.chanceSpan (K : Cell) (v : ℝ) (A : WithTop ℝ) (z : ℝ) (a : WithTop ℝ) (b : WithBot ℝ) : Span := ⟨(K.lowAt v A z a b : ℝ), (K.highAt v A z a b : ℝ)⟩

/-- That of `r κ'(h r)` for `ρ` or `σ`. -/
noncomputable def Cell.overSpan (K : Cell) (v : ℝ) (A a : WithTop ℝ) (z : ℝ) : Span :=
  ⟨(K.ratioTop v A a z * kappa1 (K.lo 0 * K.ratioTop v A a z) : ℝ), (K.ratioLow v A a z * kappa1 (K.top 0 * K.ratioLow v A a z) : ℝ)⟩

/-- That of `(C + ψ(C)) / σ`, and that of `ψ(C)`. -/
noncomputable def Cell.sumSpan (K : Cell) (v : ℝ) (A a : WithTop ℝ) (c : ℝ) : Span :=
  ⟨((K.lo 0 * K.ratioLow v A a c + psi (K.lo 0 * K.ratioLow v A a c)) / K.ratioTop v A a c : ℝ), ((K.top 0 * K.ratioTop v A a c + psi (K.top 0 * K.ratioTop v A a c)) / K.ratioLow v A a c : ℝ)⟩
noncomputable def Cell.psiSpan (K : Cell) (v : ℝ) (A a : WithTop ℝ) (c : ℝ) : Span := ⟨(psi (K.top 0 * K.ratioTop v A a c) : ℝ), (psi (K.lo 0 * K.ratioLow v A a c) : ℝ)⟩

/-- Those of the slopes of `log σ = -λ N(v, c)` in `c` (`j = 1`) and in `s` (`j = 2`), by Theorem 46, part 2. -/
noncomputable def Cell.endSpan (K : Cell) (v c : ℝ) (j : Fin 3) : Span :=
  if j = 1 then (Span.hull (N v c (K.lo 2)) (N v c K.s1)).flip else (Span.times ⟨(K.lo 1 : ℝ), (K.c1 : ℝ)⟩ (Span.hull (N1 v c (K.lo 2)) (N1 v c K.s1))).flip

/-- Those of the slopes of `e` at the age, by part 3. -/
noncomputable def Cell.ageSpan (K : Cell) (v z : ℝ) (j : Fin 3) : Span := if j = 1 then K.piece.kind.rateSpan (K.lo 1) K.c1 (K.lo 2) K.s1 v z else K.piece.kind.placeSpan (K.lo 1) K.c1 (K.lo 2) K.s1 v z

/-- **The two numbers of the slope of a chance in `h`**: `exp (-D) ρ` without an end, and `F (ρ κ'(D) - σ κ'(C))` with one. -/
noncomputable def Cell.heightSpan (K : Cell) (v : ℝ) (A : WithTop ℝ) (z : ℝ) (a : WithTop ℝ) (b : WithBot ℝ) : Span := match b with
  | ⊥ => (K.ratioSpan v A a z).times (K.leftSpan v A a z)
  | (c : ℝ) => (K.chanceSpan v A z a c).times ((K.overSpan v A a z).less (K.overSpan v A a c))

/-- **Those of its slopes in `c` and `s`**, with the two numbers `R` of the slope `e(x) j`: `exp (-D) h e(x) j`, and `exp (-D) (C + ψ(C)) / σ e(x) j - F ψ(C) (log σ) j`. -/
noncomputable def Cell.otherBy (K : Cell) (R : Span) (v : ℝ) (A : WithTop ℝ) (z : ℝ) (a : WithTop ℝ) (b : WithBot ℝ) (j : Fin 3) : Span := match b with
  | ⊥ => (K.leftSpan v A a z).times (K.sizeSpan.times R)
  | (c : ℝ) => (((K.leftSpan v A a z).times (K.sumSpan v A a c)).times R).less (((K.chanceSpan v A z a c).times (K.psiSpan v A a c)).times (K.endSpan v c j))

/-- The two numbers of the slopes of the square, `2 w (F - p)` times those, with the two numbers `R` of the slope `e(x) j`. -/
noncomputable def Cell.squareBy (K : Cell) (R : Span) (v : ℝ) (A : WithTop ℝ) (z : ℝ) (a : WithTop ℝ) (b : WithBot ℝ) (w p : ℝ) (j : Fin 3) : Span :=
  Span.times ⟨(2 * w * (K.lowAt v A z a b - p) : ℝ), (2 * w * (K.highAt v A z a b - p) : ℝ)⟩ (if j = 0 then K.heightSpan v A z a b else K.otherBy R v A z a b j)

/-- **The two numbers of the slopes of the square**, with those of `e(x) j` that part 3 gives. -/
noncomputable def Cell.squareSpan (K : Cell) (v : ℝ) (A : WithTop ℝ) (z : ℝ) (a : WithTop ℝ) (b : WithBot ℝ) (w p : ℝ) (j : Fin 3) : Span := K.squareBy (K.ageSpan v z j) v A z a b w p j

lemma ends_passed {v z : ℝ} {A a : WithTop ℝ} (hA : Passed K.piece.low A) :
    K.ratioLow v A a z = min (hazardAt v z K.l0 (K.lo 2)) (hazardAt v z K.l1 K.s1) * (min (K.two v A a z (K.ends A a).1) (K.two v A a z (K.ends A a).2)).untopD 0 := by
  have n : ¬(K.Ahead A ∧ K.Ahead a) := fun h => h.1 hA
  rw [Cell.ratioLow, Cell.ends, ite_eq_right n, Cell.one, Cell.one, ite_eq_right n, ite_eq_right n]

/-- With both starts passed the two numbers of `ρ` and `σ` are finite. -/
lemma ratio_passed_numbers {v z : ℝ} {A a : WithTop ℝ} (hA : Passed K.piece.low A) (ha : Passed K.piece.low a) :
    K.ratioLow v A a z = min (hazardAt v z K.l0 (K.lo 2)) (hazardAt v z K.l1 K.s1) ∧ K.ratioHigh v A a z = ((K.ratioTop v A a z : ℝ) : WithTop ℝ) ∧
      K.ratioTop v A a z = max (hazardAt v z K.l0 (K.lo 2)) (hazardAt v z K.l1 K.s1) := by
  have n : ¬(K.Ahead A ∧ K.Ahead a) := fun h => h.1 hA
  have one : ∀ θ, K.two v A a z θ = 1 := fun θ => by
    have n1 : ¬K.Ahead A := not_not.mpr hA
    have n2 : ¬K.Ahead a := not_not.mpr ha
    unfold Cell.two; rw [ite_eq_right n1, ite_eq_right n2]
  have hi : K.ratioHigh v A a z = ((max (hazardAt v z K.l0 (K.lo 2)) (hazardAt v z K.l1 K.s1) : ℝ) : WithTop ℝ) := by
    rw [Cell.ratioHigh, one, one, Cell.ends, ite_eq_right n, Cell.one, Cell.one, ite_eq_right n, ite_eq_right n, max_self, mul_one]
  have top : K.ratioTop v A a z = max (hazardAt v z K.l0 (K.lo 2)) (hazardAt v z K.l1 K.s1) := by rw [Cell.ratioTop, hi]; rfl
  refine ⟨?_, by rw [hi, top], top⟩
  rw [ends_passed hA, one, one, min_self]; simp

/-- What is known at a point of a cell of a passed piece that reaches an age later. -/
lemma loose_facts (hp : Placed u w p a b k) (V : K.Valid u a k) (hi : 1 ≤ K.s1 * u i) (hi' : K.lo 2 * u i < 1) (hy : K.Has y) :
    u k < u i ∧ 0 < K.s1 ∧ K.lo 2 < K.s1 ∧ K.s1 * u i = 1 := by
  obtain ⟨-, ⟨s0, s1, s2, s3, s4⟩, -⟩ := V.sides hy
  have u0 := hp.nonneg i
  have h1 : 0 < K.s1 := lt_of_le_of_ne (s0.trans (s1.trans s2)) fun e => by rw [← e, zero_mul] at hi; linarith
  have h2 : K.lo 2 < K.s1 := by by_contra n; have := mul_le_mul_of_nonneg_right (not_lt.mp n) u0; linarith
  have h3 : K.piece.high * u i ≤ 1 := (V.fits.ages i).resolve_left fun q => by have := mul_le_mul_of_nonneg_right V.low u0; linarith
  have h4 := mul_le_mul_of_nonneg_right s3 u0
  refine ⟨?_, h1, h2, by linarith⟩
  have := hp.pivot
  have := mul_le_mul_of_nonneg_right s4 u0
  linarith

/-- The slopes of `e` at a place that is not reached, for `s = 0` too: `-N e` in `λ`, and `-λ N' e` in `s`. -/
lemma age_slope {v z : ℝ} (hv : y 2 * v < 1) (hz : y 2 * z < 1) {j : Fin 3} (hj : j ≠ 0) :
    HasDerivAt (fun t => -(Function.update y j t 1 * N v z (Function.update y j t 2))) (if j = 1 then -N v z (y 2) else -(y 1 * N1 v z (y 2))) (y j) ∧
      HasDerivAt (fun t => hazardAt v z (Function.update y j t 1) (Function.update y j t 2)) (hazardAt v z (y 1) (y 2) * if j = 1 then -N v z (y 2) else -(y 1 * N1 v z (y 2))) (y j) := by
  have self : Function.update y j (y j) = y := Function.update_eq_self j y
  have line : HasDerivAt (fun t => -(Function.update y j t 1 * N v z (Function.update y j t 2))) (if j = 1 then -N v z (y 2) else -(y 1 * N1 v z (y 2))) (y j) := by
    obtain rfl | rfl : j = 1 ∨ j = 2 := by fin_cases j <;> simp_all
    · have e : (fun t => -(Function.update y 1 t 1 * N v z (Function.update y 1 t 2))) = fun t => -(t * N v z (y 2)) := by ext t; simp
      rw [e, ite_eq_left rfl]
      exact ((hasDerivAt_id (y 1)).mul_const (N v z (y 2))).neg.congr_deriv (by ring)
    · have e : (fun t => -(Function.update y 2 t 1 * N v z (Function.update y 2 t 2))) = fun t => -(y 1 * N v z t) := by ext t; simp
      rw [e, ite_eq_right (by decide)]
      exact ((N_slope hv hz).const_mul (y 1)).neg
  refine ⟨line, ?_⟩
  have all0 : Continuous fun t => Function.update y j t := continuous_const.update j continuous_id
  have all : Continuous fun t => Function.update y j t 2 := (continuous_apply 2).comp all0
  have near : ∀ᶠ t in 𝓝 (y j), Function.update y j t 2 * z < 1 := (all.mul continuous_const).continuousAt.eventually (gt_mem_nhds (by change Function.update y j (y j) 2 * z < 1; rw [self]; exact hz))
  have d := line.exp
  simp only [self] at d
  rw [hazardAt_in hz]
  refine d.congr_of_eventuallyEq ?_
  filter_upwards [near] with t ht using hazardAt_in ht

/-- `N(v, z)` and `N'` at a place of the stretch lie between their values at its ends. -/
lemma way_between {v z s s0 s1 : ℝ} (v0 : 0 ≤ v) (z0 : 0 ≤ z) (h : s0 ≤ s) (h' : s ≤ s1) (hv : s1 * v < 1) (hz : s1 * z < 1) :
    (Span.hull (N v z s0) (N v z s1)).Holds (N v z s) ∧ (Span.hull (N1 v z s0) (N1 v z s1)).Holds (N1 v z s) := by
  have up : v < z → ∀ {r r' : ℝ}, r ≤ r' → r' ≤ s1 → N v z r ≤ N v z r' ∧ N1 v z r ≤ N1 v z r' := fun c r r' q q' => by
    rcases q.eq_or_lt with rfl | q
    · exact ⟨le_rfl, le_rfl⟩
    · obtain ⟨a1, a2, -⟩ := (line_grows v0 z0 q ((mul_le_mul_of_nonneg_right q' v0).trans_lt hv) ((mul_le_mul_of_nonneg_right q' z0).trans_lt hz)).1 c
      exact ⟨a1.2.le, a2.2.le⟩
  have down : z ≤ v → ∀ {r r' : ℝ}, r ≤ r' → r' ≤ s1 → N v z r' ≤ N v z r ∧ N1 v z r' ≤ N1 v z r := fun c r r' q q' => by
    rcases q.eq_or_lt with rfl | q
    · exact ⟨le_rfl, le_rfl⟩
    · have B := line_grows v0 z0 q ((mul_le_mul_of_nonneg_right q' v0).trans_lt hv) ((mul_le_mul_of_nonneg_right q' z0).trans_lt hz)
      rcases c.eq_or_lt with rfl | c
      · simp [N_same, N1_same]
      · obtain ⟨a1, a2, -⟩ := B.2.1 c
        exact ⟨a1.2.le, a2.2.le⟩
  rcases lt_or_ge v z with c | c
  · obtain ⟨a1, a2⟩ := up c h h'
    obtain ⟨b1, b2⟩ := up c h' le_rfl
    exact ⟨span_hull ((min_le_left _ _).trans a1) (b1.trans (le_max_right _ _)), span_hull ((min_le_left _ _).trans a2) (b2.trans (le_max_right _ _))⟩
  · obtain ⟨a1, a2⟩ := down c h h'
    obtain ⟨b1, b2⟩ := down c h' le_rfl
    exact ⟨span_hull ((min_le_right _ _).trans b1) (a1.trans (le_max_left _ _)), span_hull ((min_le_right _ _).trans b2) (a2.trans (le_max_left _ _))⟩

/-- The slope of `e` at an age lies between the two numbers of part 3, at `s = 0` too. -/
lemma age_numbers (V : K.Valid u a k) (hk : K.piece.kind = .passed) (hy : K.Has y) {v z : ℝ} (v0 : 0 ≤ v) (vz : v < z) (hv : K.s1 * v < 1) (hz : y 2 * z < 1) {j : Fin 3} (hj : j ≠ 0) :
    (K.ageSpan v z j).Holds (hazardAt v z (y 1) (y 2) * if j = 1 then -N v z (y 2) else -(y 1 * N1 v z (y 2))) := by
  obtain ⟨⟨c0', c1', c2'⟩, ⟨s0, s1, s2, s3, s4⟩, -⟩ := V.sides hy
  have hv' : y 2 * v < 1 := (mul_le_mul_of_nonneg_right s2 v0).trans_lt hv
  have D := (age_slope (y := y) hv' hz hj).2
  have no : ¬Kind.passed = Kind.slow := by decide
  rcases (s0.trans s1).eq_or_lt with e | sp
  · have z0 : K.lo 2 = 0 := le_antisymm (e ▸ s1) s0
    unfold Cell.ageSpan Kind.rateSpan Kind.placeSpan
    rw [hk, ite_eq_right no, ite_eq_left z0, ite_eq_right no, ite_eq_left z0]
    split_ifs with h
    · refine ⟨bot_le, EReal.coe_nonpos.mpr ?_⟩
      have := mul_nonneg (hazardAt_from_zero (v := v) (y := z) (l := y 1) (s := y 2)) (way_above vz hv' hz).le
      linarith
    · exact ⟨bot_le, le_top⟩
  · obtain rfl | rfl : j = 1 ∨ j = 2 := by fin_cases j <;> simp_all
    · have P := power_slope_rate .passed sp hv' hz (c := y 1)
      have e : (fun t => hazardAt v z (Function.update y 1 t 1) (Function.update y 1 t 2)) = fun c => hazardAt v z (Kind.passed.rate c (y 2)) (y 2) := by ext t; simp [Kind.rate]
      rw [e] at D
      rw [D.unique P, Cell.ageSpan, ite_eq_left rfl, hk]
      exact power_rate_between v0 vz hv c0' c1' c2' s0 s1 s2 sp fun h => absurd h no
    · have P := power_slope_place .passed sp hv' hz (c := y 1)
      have e : (fun t => hazardAt v z (Function.update y 2 t 1) (Function.update y 2 t 2)) = fun s => hazardAt v z (Kind.passed.rate (y 1) s) s := by ext t; simp [Kind.rate]
      rw [e] at D
      rw [D.unique P, Cell.ageSpan, ite_eq_right (by decide), hk]
      exact power_place_between v0 vz hv c0' c1' c2' s0 s1 s2 sp (fun h => absurd h no) hz

/-- Theorem 47, part 4, with any two numbers `R` that the slope of `e` at the age lies between. -/
theorem loose_numbers_by (hp : Placed u w p a b k) (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) (hk : K.piece.kind = .passed) (hi : 1 ≤ K.s1 * u i) (hy : K.Has y) (hu : y 2 * u i < 1)
    (c0 : 0 < y 1) (j : Fin 3) {R : Span} (hR : j ≠ 0 → R.Holds (hazardAt (u k) (u i) (y 1) (y 2) * if j = 1 then -N (u k) (u i) (y 2) else -(y 1 * N1 (u k) (u i) (y 2)))) :
    ∃ d, HasDerivWithinAt (fun t => w i * (seenChance (u k) (a k) (u i) (a i) (b i) (Function.update y j t 0) (Function.update y j t 1) (Function.update y j t 2) - p i) ^ 2) d (K.along y j) (y j) ∧
      (K.squareBy R (u k) (a k) (u i) (a i) (b i) (w i) (p i) j).Holds d := by
  have hi' : K.lo 2 * u i < 1 := (mul_le_mul_of_nonneg_right (hy 2).1 (hp.nonneg i)).trans_lt hu
  obtain ⟨vu, s1', ss, s1u⟩ := loose_facts hp V hi hi' hy
  obtain ⟨⟨c0', c1', c2'⟩, ⟨s0, s1, s2, s3, s4⟩, -⟩ := V.sides hy
  obtain ⟨pA, pa⟩ := loose_passed hp V hk hi
  obtain ⟨⟨v0, v1⟩, sv, -, -⟩ := pivot_in hp V hy
  have sv' : y 2 * u k < 1 := (mul_le_mul_of_nonneg_right s2 v0).trans_lt sv
  have point : K.point y = (y 0, y 1, y 2) := by rw [Cell.point, hk]; rfl
  have h0 := V.height
  have h1 := (hy 0).1
  have h2 : y 0 ≤ K.top 0 := (((V.has_iff hK).mp hy) 0).2
  have hn := h0.trans h1
  have good : Good a (K.point y) := by rw [point]; exact good_of_pos hn c0 (s0.trans s1) (s2.trans s4)
  have l0 : K.l0 = K.lo 1 := by unfold Cell.l0; rw [hk]
  have l1 : K.l1 = K.c1 := by unfold Cell.l1; rw [hk]
  -- the ranges of `ρ` and `σ`
  have ratio : ∀ z : ℝ, 0 ≤ z → (z : WithTop ℝ) < a i → y 2 * z < 1 → 0 ≤ K.ratioLow (u k) (a k) (a i) z ∧ K.ratioLow (u k) (a k) (a i) z ≤ ratioTo (u k) (a k) (a i) z (y 1) (y 2) ∧
      ratioTo (u k) (a k) (a i) z (y 1) (y 2) ≤ K.ratioTop (u k) (a k) (a i) z := fun z z0 hz hz1 => by
    have B := ratio_in_cell hp V hy good z0 hz (by rw [point]; exact hz1)
    rw [point, (ratio_passed_numbers pA pa).2.1] at B
    exact ⟨ratioLow_nonneg hp V hy hz, B.1, WithTop.coe_le_coe.mp B.2⟩
  obtain ⟨r0, r1, r2⟩ := ratio (u i) (hp.nonneg i) (hp.start i) hu
  set ρ := ratioTo (u k) (a k) (a i) (u i) (y 1) (y 2) with hρ
  have F := chance_in_cell hp V hy good i
  rw [point] at F
  set f := seenChance (u k) (a k) (u i) (a i) (b i) (y 0) (y 1) (y 2) with hf
  have F' : (K.chanceSpan (u k) (a k) (u i) (a i) (b i)).Holds f := span_of_two F.1 F.2
  have P0 : (K.ratioSpan (u k) (a k) (a i) (u i)).Holds ρ := span_of_two r1 r2
  have L : (K.leftSpan (u k) (a k) (a i) (u i)).Holds (exp (-(y 0 * ρ))) :=
    span_of_two (exp_le_exp.mpr (neg_le_neg (mul_le_mul h2 r2 (r0.trans r1) (hn.trans h2)))) (exp_le_exp.mpr (neg_le_neg (mul_le_mul h1 r1 r0 hn)))
  have W := (hp.weight i).le
  have self : Function.update y j (y j) = y := Function.update_eq_self j y
  -- from the slope of the chance to that of the square
  have key : ∀ d, HasDerivWithinAt (fun t => seenChance (u k) (a k) (u i) (a i) (b i) (Function.update y j t 0) (Function.update y j t 1) (Function.update y j t 2)) d (K.along y j) (y j) →
      (if j = 0 then K.heightSpan (u k) (a k) (u i) (a i) (b i) else K.otherBy R (u k) (a k) (u i) (a i) (b i) j).Holds d →
      ∃ d, HasDerivWithinAt (fun t => w i * (seenChance (u k) (a k) (u i) (a i) (b i) (Function.update y j t 0) (Function.update y j t 1) (Function.update y j t 2) - p i) ^ 2) d (K.along y j) (y j) ∧
        (K.squareBy R (u k) (a k) (u i) (a i) (b i) (w i) (p i) j).Holds d := fun d D H => by
    have D := square_slope (w := w i) (p := p i) D
    simp only [self] at D
    refine ⟨_, D, span_times (span_of_two ?_ ?_) H⟩
    · exact mul_le_mul_of_nonneg_left (sub_le_sub_right F.1 _) (by linarith)
    · exact mul_le_mul_of_nonneg_left (sub_le_sub_right F.2 _) (by linarith)
  have end_there : b i = ⊥ ∨ ∃ c : ℝ, b i = c := by
    cases b i with
    | bot => exact Or.inl rfl
    | coe c => exact Or.inr ⟨c, rfl⟩
  rcases eq_or_ne j 0 with rfl | nj
  · -- by the height
    have e : ∀ t, seenChance (u k) (a k) (u i) (a i) (b i) (Function.update y 0 t 0) (Function.update y 0 t 1) (Function.update y 0 t 2) = seenChance (u k) (a k) (u i) (a i) (b i) t (y 1) (y 2) := fun t => by simp
    simp only [e, ite_true] at key ⊢
    have D := fun c => chance_slope_height (v := u k) (u := u i) (h := y 0) (A := a k) (a := a i) (l := y 1) (s := y 2) (c := c) hu
    rcases end_there with hb | ⟨c, hb⟩
    · rw [hb] at key ⊢
      exact key _ ((D 0).1.hasDerivWithinAt) (by rw [mul_comm]; exact span_times P0 L)
    · have cu : c < u i := by have := hp.finish i; rw [hb] at this; exact WithBot.coe_lt_coe.mp this
      obtain ⟨q0, q1, q2⟩ := ratio c (hp.last i c hb) ((WithTop.coe_lt_coe.mpr cu).trans (hp.start i)) (proper_before (s0.trans s1) cu.le hu)
      rw [hf, hb] at F'
      rw [hb] at key ⊢
      exact key _ ((D c).2.hasDerivWithinAt) (span_times F' (span_less (over_between h0 h1 h2 r0 r1 r2) (over_between h0 h1 h2 q0 q1 q2)))
  · -- by `c` and by `s`
    have e0 : ∀ t, Function.update y j t 0 = y 0 := fun t => Function.update_of_ne nj.symm t y
    simp only [e0] at key ⊢
    rw [ite_eq_right nj] at key
    obtain ⟨-, D⟩ := age_slope (y := y) sv' hu nj
    obtain ⟨S1, S2⟩ := loose_slopes hp V hk hi hy hu c0 D
    set d := hazardAt (u k) (u i) (y 1) (y 2) * if j = 1 then -N (u k) (u i) (y 2) else -(y 1 * N1 (u k) (u i) (y 2)) with hd
    have A : R.Holds d := hR nj
    have H : K.sizeSpan.Holds (y 0) := span_of_two h1 h2
    rcases end_there with hb | ⟨c, hb⟩
    · have D := S1 hb
      rw [hb] at key D ⊢
      exact key _ D (span_times L (span_times H A))
    · have cu : c < u i := by have := hp.finish i; rw [hb] at this; exact WithBot.coe_lt_coe.mp this
      have c00 := hp.last i c hb
      have ca := (WithTop.coe_lt_coe.mpr cu).trans (hp.start i)
      have hc := proper_before (s0.trans s1) cu.le hu
      have hc1 : K.s1 * c < 1 := by rw [← s1u]; exact mul_lt_mul_of_pos_left cu s1'
      have hc0 : K.lo 2 * c < 1 := (mul_le_mul_of_nonneg_right ss.le c00).trans_lt hc1
      obtain ⟨q0, q1, q2⟩ := ratio c c00 ca hc
      have qp : 0 < K.ratioLow (u k) (a k) (a i) c := by
        rw [(ratio_passed_numbers pA pa).1, hazardAt_in hc1, hazardAt_in hc0]; exact lt_min (exp_pos _) (exp_pos _)
      have C0 : 0 ≤ K.lo 0 * K.ratioLow (u k) (a k) (a i) c := mul_nonneg h0 q0
      have C1 : K.lo 0 * K.ratioLow (u k) (a k) (a i) c ≤ y 0 * ratioTo (u k) (a k) (a i) c (y 1) (y 2) := mul_le_mul h1 q1 q0 hn
      have C2 : y 0 * ratioTo (u k) (a k) (a i) c (y 1) (y 2) ≤ K.top 0 * K.ratioTop (u k) (a k) (a i) c := mul_le_mul h2 q2 (q0.trans q1) (hn.trans h2)
      have up := fun {x z : ℝ} (hx : 0 ≤ x) (h : x ≤ z) => psi_sum_rises (mem_Ici.mpr hx) (mem_Ici.mpr (hx.trans h)) h
      have pos : ∀ {x : ℝ}, 0 ≤ x → 0 ≤ x + psi x := fun {x} hx => by have := up le_rfl hx; simp only [psi_zero] at this; linarith
      have S : (K.sumSpan (u k) (a k) (a i) c).Holds ((y 0 * ratioTo (u k) (a k) (a i) c (y 1) (y 2) + psi (y 0 * ratioTo (u k) (a k) (a i) c (y 1) (y 2))) / ratioTo (u k) (a k) (a i) c (y 1) (y 2)) :=
        span_of_two (div_le_div₀ (pos (C0.trans C1)) (up C0 C1) (qp.trans_le q1) q2) (div_le_div₀ (pos ((C0.trans C1).trans C2)) (up (C0.trans C1) C2) qp q1)
      have P : (K.psiSpan (u k) (a k) (a i) c).Holds (psi (y 0 * ratioTo (u k) (a k) (a i) c (y 1) (y 2))) :=
        span_of_two (psi_falls.2.1.antitoneOn (mem_Ici.mpr (C0.trans C1)) (mem_Ici.mpr ((C0.trans C1).trans C2)) C2) (psi_falls.2.1.antitoneOn (mem_Ici.mpr C0) (mem_Ici.mpr (C0.trans C1)) C1)
      -- the slope of `log σ`
      have G : HasDerivAt (fun t => log (hazardAt (u k) c (Function.update y j t 1) (Function.update y j t 2))) (if j = 1 then -N (u k) c (y 2) else -(y 1 * N1 (u k) c (y 2))) (y j) := by
        have G := (age_slope (y := y) sv' hc nj).2.log (by rw [self, hazardAt_in hc]; exact (exp_pos _).ne')
        refine G.congr_deriv ?_
        have : hazardAt (u k) c (y 1) (y 2) ≠ 0 := by rw [hazardAt_in hc]; exact (exp_pos _).ne'
        rw [self]; field_simp
      have E : (K.endSpan (u k) c j).Holds (if j = 1 then -N (u k) c (y 2) else -(y 1 * N1 (u k) c (y 2))) := by
        obtain ⟨B1, B2⟩ := way_between v0 c00 s1 s2 sv hc1
        unfold Cell.endSpan
        split_ifs
        · exact span_flip B1
        · exact span_flip (span_times (span_of_two c1' c2') B2)
      have D := S2 c hb _ G
      rw [hf, hb] at F'
      rw [hb] at key D ⊢
      exact key _ D (span_less (span_times (span_times L S) A) (span_times (span_times F' P) E))

/-- **Theorem 47, part 4.** In a cell of a passed piece with finite sides let `x i` be reached for a later `s` of the cell, `1 ≤ s₁ u`, and not at the point `y`, at which `λ > 0` (else it is in `Z`). Then the square of this point has
there a slope by each of `h`, `c` and `s` (`j = 0, 1, 2`), and it lies between the two numbers `squareSpan`, of which one or both can be infinite. (By `s` at `s⁻` it is the slope to the right.) -/
theorem loose_numbers (hp : Placed u w p a b k) (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) (hk : K.piece.kind = .passed) (hi : 1 ≤ K.s1 * u i) (hy : K.Has y) (hu : y 2 * u i < 1)
    (c0 : 0 < y 1) (j : Fin 3) :
    ∃ d, HasDerivWithinAt (fun t => w i * (seenChance (u k) (a k) (u i) (a i) (b i) (Function.update y j t 0) (Function.update y j t 1) (Function.update y j t 2) - p i) ^ 2) d (K.along y j) (y j) ∧
      (K.squareSpan (u k) (a k) (u i) (a i) (b i) (w i) (p i) j).Holds d := by
  have hi' : K.lo 2 * u i < 1 := (mul_le_mul_of_nonneg_right (hy 2).1 (hp.nonneg i)).trans_lt hu
  obtain ⟨⟨v0, -⟩, sv, -, -⟩ := pivot_in hp V hy
  exact loose_numbers_by hp V hK hk hi hy hu c0 j fun nj => age_numbers V hk hy v0 (loose_facts hp V hi hi' hy).1 sv hu nj

/-- **The same for the sum of the squares of all the points that the offset reaches within the cell**, at a point of it with `s < s₁`. -/
theorem loose_sum_numbers (hp : Placed u w p a b k) (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) (hk : K.piece.kind = .passed) (hy : K.Has y) (hs : y 2 < K.s1) (c0 : 0 < y 1) (j : Fin 3) :
    ∃ d, HasDerivWithinAt (fun t => ∑ i ∈ loose u K, w i * (seenChance (u k) (a k) (u i) (a i) (b i) (Function.update y j t 0) (Function.update y j t 1) (Function.update y j t 2) - p i) ^ 2) d
        (K.along y j) (y j) ∧
      (Span.mk (∑ i ∈ loose u K, (K.squareSpan (u k) (a k) (u i) (a i) (b i) (w i) (p i) j).lo) (∑ i ∈ loose u K, (K.squareSpan (u k) (a k) (u i) (a i) (b i) (w i) (p i) j).hi)).Holds d := by
  have each : ∀ i, ∃ d, i ∈ loose u K →
      HasDerivWithinAt (fun t => w i * (seenChance (u k) (a k) (u i) (a i) (b i) (Function.update y j t 0) (Function.update y j t 1) (Function.update y j t 2) - p i) ^ 2) d (K.along y j) (y j) ∧
        (K.squareSpan (u k) (a k) (u i) (a i) (b i) (w i) (p i) j).Holds d := fun i => by
    by_cases h : i ∈ loose u K
    · have h' := (Finset.mem_filter.mp h).2
      obtain ⟨-, s1', -, s1u⟩ := loose_facts hp V h'.2 h'.1 hy
      have ui : 0 < u i := lt_of_le_of_ne (hp.nonneg i) fun e => by rw [← e, mul_zero] at s1u; exact zero_ne_one s1u
      obtain ⟨d, D⟩ := loose_numbers hp V hK hk h'.2 hy (s1u ▸ mul_lt_mul_of_pos_right hs ui) c0 j
      exact ⟨d, fun _ => D⟩
    · exact ⟨0, fun q => absurd q h⟩
  choose d D using each
  refine ⟨∑ i ∈ loose u K, d i, HasDerivWithinAt.fun_sum fun i hi => (D i hi).1, ?_, ?_⟩
  · rw [EReal.coe_finsetSum]; exact Finset.sum_le_sum fun i hi => (D i hi).2.1
  · rw [EReal.coe_finsetSum]; exact Finset.sum_le_sum fun i hi => (D i hi).2.2

/-! ## Where the numbers are finite -/

lemma finite_age {v z : ℝ} (V : K.Valid u a k) (hk : K.piece.kind = .passed) (hy : K.Has y) (s0' : 0 < K.lo 2) :
    (0 < K.lo 1 → (K.ageSpan v z 1).Finite) ∧ (K.s1 ≤ K.lo 1 → (K.ageSpan v z 2).Finite) := by
  obtain ⟨⟨-, c1', c2'⟩, ⟨s0, s1, s2, -, -⟩, -⟩ := V.sides hy
  have s1' : 0 < K.s1 := s0'.trans_le (s1.trans s2)
  have no : ¬Kind.passed = Kind.slow := by decide
  have logs : 0 < K.lo 1 → ∃ x : ℝ, logHigh (Kind.passed.shapeLow (K.lo 1) K.c1 K.s1) (zeta v z (K.lo 2)) (zeta v z K.s1) = x := fun h => by
    have : 0 < Kind.passed.shapeLow (K.lo 1) K.c1 K.s1 := div_pos h s1'
    unfold logHigh
    rw [ite_eq_right (not_le.mpr this)]
    split_ifs
    exacts [⟨_, rfl⟩, ⟨_, rfl⟩]
  have pows : ∀ {β : ℝ}, 1 ≤ β → ∀ r, powAt β r = ((r ^ (β - 1) : ℝ) : EReal) := fun h r => by rw [powAt, ite_eq_right fun q => absurd q.2 (not_lt.mpr h)]
  constructor
  · intro h
    obtain ⟨x, hx⟩ := logs h
    rw [Cell.ageSpan, ite_eq_left rfl, hk, Kind.rateSpan, ite_eq_right no, ite_eq_right s0'.ne', hx, ← EReal.coe_mul, ← EReal.coe_neg]
    exact finite_real _ _
  · intro h
    have h1 : 1 ≤ Kind.passed.shapeLow (K.lo 1) K.c1 K.s1 := (one_le_div s1').mpr h
    have h2 : 1 ≤ Kind.passed.shapeHigh (K.lo 1) K.c1 (K.lo 2) := (one_le_div s0').mpr ((s1.trans s2).trans (h.trans (c1'.trans c2')))
    obtain ⟨x, hx⟩ := logs (s1'.trans_le h)
    rw [Cell.ageSpan, ite_eq_right (by decide), hk, Kind.placeSpan, ite_eq_right no, ite_eq_right s0'.ne', hx, ← EReal.coe_mul, Kind.waySpan, pows h1, pows h1, pows h2, pows h2,
      ← EReal.coe_strictMono.monotone.map_min, ← EReal.coe_strictMono.monotone.map_max, ← EReal.coe_mul, ← EReal.coe_mul, ← EReal.coe_mul, ← EReal.coe_mul]
    exact finite_less (finite_real _ _) (finite_real _ _)

lemma square_by_finite (v z : ℝ) (A t : WithTop ℝ) (e : WithBot ℝ) (r q : ℝ) (j : Fin 3) {R : Span} (F : j ≠ 0 → R.Finite) : (K.squareBy R v A z t e r q j).Finite := by
  rw [Cell.squareBy]
  refine finite_times (finite_real _ _) ?_
  split_ifs with nj
  · cases e with
    | bot => exact finite_times (finite_real _ _) (finite_real _ _)
    | coe c => exact finite_times (finite_real _ _) (finite_less (finite_real _ _) (finite_real _ _))
  · cases e with
    | bot => exact finite_times (finite_real _ _) (finite_times (finite_real _ _) (F nj))
    | coe c =>
      refine finite_less (finite_times (finite_times (finite_real _ _) (finite_real _ _)) (F nj)) (finite_times (finite_times (finite_real _ _) (finite_real _ _)) ?_)
      unfold Cell.endSpan
      split_ifs
      · exact finite_flip (finite_real _ _)
      · exact finite_flip (finite_times (finite_real _ _) (finite_real _ _))

/-- **Which of the numbers are finite**: those by `h` always, those by `c` where `s₀ > 0` and `λ₀ > 0`, and those by `s` where `s₀ > 0` and `λ₀ ≥ s₁`, that is with no shape `λ / s` below 1 in the cell. -/
theorem loose_numbers_finite (V : K.Valid u a k) (hk : K.piece.kind = .passed) (hy : K.Has y) (v z : ℝ) (A t : WithTop ℝ) (e : WithBot ℝ) (r q : ℝ) :
    (K.squareSpan v A z t e r q 0).Finite ∧ (0 < K.lo 2 → 0 < K.lo 1 → (K.squareSpan v A z t e r q 1).Finite) ∧ (0 < K.lo 2 → K.s1 ≤ K.lo 1 → (K.squareSpan v A z t e r q 2).Finite) :=
  ⟨square_by_finite v z A t e r q 0 fun h => absurd rfl h, fun h h' => square_by_finite v z A t e r q 1 fun _ => (finite_age V hk hy h).1 h',
    fun h h' => square_by_finite v z A t e r q 2 fun _ => (finite_age V hk hy h).2 h'⟩

/-! ## Only a shape below 1 leaves a slope without a bound -/

/-- `m exp (-l m) ≤ 1 / l`. -/
lemma way_damped {l : ℝ} (hl : 0 < l) (m : ℝ) : m * exp (-(l * m)) ≤ 1 / l := by
  have h : l * m ≤ exp (l * m) := by have := add_one_le_exp (l * m); linarith
  rw [le_div_iff₀ hl, exp_neg]
  calc m * (exp (l * m))⁻¹ * l = l * m / exp (l * m) := by rw [div_eq_mul_inv]; ring
    _ ≤ 1 := (div_le_one (exp_pos _)).mpr h

/-- The slopes of `e` at a place have a bound over a cell of a passed piece with no shape below 1, `λ₀ ≥ s₁`, also where `s₀ = 0`. -/
lemma age_slope_bound (V : K.Valid u a k) {v z : ℝ} (v0 : 0 ≤ v) (vz : v < z) (hv : K.s1 * v < 1) (s1' : 0 < K.s1) (hs : K.s1 ≤ K.lo 1) :
    ∃ B : ℝ, ∀ y, K.Has y → y 2 * z < 1 → ∀ j : Fin 3, j ≠ 0 → |hazardAt v z (y 1) (y 2) * if j = 1 then -N v z (y 2) else -(y 1 * N1 v z (y 2))| ≤ B := by
  have z0 := v0.trans_lt vz
  have δ0 : 0 < 1 / (2 * z) := by positivity
  have δz : 1 / (2 * z) * z < 1 := by field_simp; norm_num
  refine ⟨max (1 / K.lo 1) (max (K.c1 * N1 v z (1 / (2 * z))) (K.c1 / (1 / (2 * z)) * ((z - v) / (1 - K.s1 * v) ^ 2))), fun y hy hz j hj => ?_⟩
  obtain ⟨⟨c0', c1', c2'⟩, ⟨s0, q1, q2, -, -⟩, -⟩ := V.sides hy
  have l0 : 0 < K.lo 1 := s1'.trans_le hs
  have y1 : 0 < y 1 := l0.trans_le c1'
  have hv' : y 2 * v < 1 := (mul_le_mul_of_nonneg_right q2 v0).trans_lt hv
  have up := fun {r : ℝ} (h : r * z < 1) => start_grows v0 vz (sub_one_lt r) h
  have n0 : 0 < N v z (y 2) := (up hz).1.1.trans (up hz).1.2
  have n1 : 0 < N1 v z (y 2) := (up hz).2.1.1.trans (up hz).2.1.2
  have e0 : 0 ≤ hazardAt v z (y 1) (y 2) := hazardAt_from_zero
  have e1 : hazardAt v z (y 1) (y 2) ≤ 1 := by rw [hazardAt_in hz, exp_le_one_iff, neg_nonpos]; exact (mul_pos y1 n0).le
  split_ifs with h
  · rw [mul_neg, abs_neg, abs_of_nonneg (mul_nonneg e0 n0.le), mul_comm, hazardAt_in hz]
    exact (way_damped y1 _).trans ((one_div_le_one_div_of_le l0 c1').trans (le_max_left _ _))
  · rw [mul_neg, abs_neg, abs_of_nonneg (mul_nonneg e0 (mul_pos y1 n1).le)]
    refine le_trans ?_ (le_max_right _ _)
    rcases le_total (y 2) (1 / (2 * z)) with q | q
    · refine le_trans ?_ (le_max_left _ _)
      have g : N1 v z (y 2) ≤ N1 v z (1 / (2 * z)) := by
        rcases q.eq_or_lt with e | e
        · rw [e]
        · exact (start_grows v0 vz e δz).2.1.2.le
      calc hazardAt v z (y 1) (y 2) * (y 1 * N1 v z (y 2)) ≤ 1 * (y 1 * N1 v z (y 2)) := mul_le_mul_of_nonneg_right e1 (mul_pos y1 n1).le
        _ ≤ K.c1 * N1 v z (1 / (2 * z)) := by rw [one_mul]; exact mul_le_mul c2' g n1.le (y1.le.trans c2')
    · refine le_trans ?_ (le_max_right _ _)
      have sp := δ0.trans_le q
      obtain rfl : j = 2 := by fin_cases j <;> simp_all
      have P := power_slope_place .passed sp hv' hz (c := y 1)
      have D := (age_slope (y := y) hv' hz hj).2
      have e : (fun t => hazardAt v z (Function.update y 2 t 1) (Function.update y 2 t 2)) = fun s => hazardAt v z (Kind.passed.rate (y 1) s) s := by ext t; simp [Kind.rate]
      rw [e] at D
      have E := D.unique P
      rw [ite_eq_right (by decide), ite_eq_right (by decide)] at E
      have ζm := zeta_mem sp.le hv' vz.le
      have E : hazardAt v z (y 1) (y 2) * -(y 1 * N1 v z (y 2)) =
          -(y 1 / y 2 * zeta v z (y 2) ^ (y 1 / y 2 - 1) * ((z - v) / (1 - y 2 * v) ^ 2)) + y 1 / y 2 ^ 2 * (zeta v z (y 2) ^ (y 1 / y 2) * log (1 / zeta v z (y 2))) := E
      have L := mul_nonneg (div_nonneg y1.le (sq_nonneg (y 2))) (log_part_nonneg (β := y 1 / y 2) ζm)
      have β1 : 1 ≤ y 1 / y 2 := (one_le_div sp).mpr (q2.trans (hs.trans c1'))
      have t1 : zeta v z (y 2) ^ (y 1 / y 2 - 1) ≤ 1 := rpow_le_one ζm.1 ζm.2 (by linarith)
      have d1 : 0 < 1 - K.s1 * v := by linarith
      have t2 : (z - v) / (1 - y 2 * v) ^ 2 ≤ (z - v) / (1 - K.s1 * v) ^ 2 :=
        div_le_div_of_nonneg_left (sub_pos.mpr vz).le (pow_pos d1 2) (pow_le_pow_left₀ d1.le (by have := mul_le_mul_of_nonneg_right q2 v0; linarith) 2)
      have t3 : y 1 / y 2 ≤ K.c1 / (1 / (2 * z)) := div_le_div₀ (y1.le.trans c2') c2' δ0 q
      have t4 : y 1 / y 2 * zeta v z (y 2) ^ (y 1 / y 2 - 1) ≤ K.c1 / (1 / (2 * z)) :=
        (mul_le_of_le_one_right (by linarith) t1).trans t3
      have t5 := mul_le_mul t4 t2 (div_nonneg (sub_pos.mpr vz).le (sq_nonneg _)) (by linarith)
      linarith

/-- **Theorem 47, part 4, its last words.** With no shape `λ / s` below 1 in the cell, `λ₀ ≥ s₁`, the slopes of the square of such a point have a bound, even where `s₀ = 0` and one of the numbers of the page is infinite. (Below 1
they need not: `pow_no_bound`.) -/
theorem loose_slopes_bounded (hp : Placed u w p a b k) (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) (hk : K.piece.kind = .passed) (hi : 1 ≤ K.s1 * u i) (hs : K.s1 ≤ K.lo 1) :
    ∃ B : ℝ, ∀ y, K.Has y → y 2 * u i < 1 → ∀ j : Fin 3, ∃ d,
      HasDerivWithinAt (fun t => w i * (seenChance (u k) (a k) (u i) (a i) (b i) (Function.update y j t 0) (Function.update y j t 1) (Function.update y j t 2) - p i) ^ 2) d (K.along y j) (y j) ∧ |d| ≤ B := by
  rcases em (∃ y, K.Has y ∧ y 2 * u i < 1) with ⟨y', hy', hu'⟩ | none
  swap
  · exact ⟨0, fun y hy hu => absurd ⟨y, hy, hu⟩ none⟩
  have hi' : K.lo 2 * u i < 1 := (mul_le_mul_of_nonneg_right (hy' 2).1 (hp.nonneg i)).trans_lt hu'
  obtain ⟨vu, s1', -, -⟩ := loose_facts hp V hi hi' hy'
  obtain ⟨⟨v0, -⟩, sv, -, -⟩ := pivot_in hp V hy'
  obtain ⟨B, hB⟩ := age_slope_bound V v0 vu sv s1' hs
  have F : ∀ j, ∃ x z : ℝ, K.squareBy ⟨((-B : ℝ) : EReal), (B : EReal)⟩ (u k) (a k) (u i) (a i) (b i) (w i) (p i) j = ⟨x, z⟩ := fun j =>
    square_by_finite (u k) (u i) (a k) (a i) (b i) (w i) (p i) j fun _ => finite_real _ _
  choose x z e using F
  refine ⟨∑ j, (|x j| + |z j|), fun y hy hu j => ?_⟩
  obtain ⟨d, D, H⟩ := loose_numbers_by hp V hK hk hi hy hu (s1'.trans_le (hs.trans (hy 1).1)) j (R := ⟨((-B : ℝ) : EReal), (B : EReal)⟩) fun nj => by
    obtain ⟨b1, b2⟩ := abs_le.mp (hB y hy hu j nj)
    exact span_of_two b1 b2
  refine ⟨d, D, ?_⟩
  rw [e j] at H
  have h1 : x j ≤ d := EReal.coe_le_coe_iff.mp H.1
  have h2 : d ≤ z j := EReal.coe_le_coe_iff.mp H.2
  have m : |d| ≤ |x j| + |z j| := abs_le.mpr ⟨by linarith [neg_abs_le (x j), abs_nonneg (z j)], by linarith [le_abs_self (z j), abs_nonneg (x j)]⟩
  exact m.trans (Finset.single_le_sum (f := fun j => |x j| + |z j|) (fun j _ => add_nonneg (abs_nonneg _) (abs_nonneg _)) (Finset.mem_univ j))

/-! ## The slopes of the other points -/

/-- **The slopes of `e` at a start that is ahead lie in the range of part 3**, in a cell of any kind, where `λ > 0`: by `c` (`j = 1`) and by `s` (`j = 2`), each of a side of some length. `1 ≥ s₁ u(a)`, as of each start that is ahead. -/
theorem start_slope_between (hp : Placed u w p a b k) (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) (hy : Inner K.lo K.top y) (hl : 0 < (K.point y).2.1) {j : Fin 3} (nj : j ≠ 0) (hj : K.lo j ≠ K.top j) {z : ℝ}
    (vz : u k < z) (hz : K.s1 * z ≤ 1) :
    ∃ d, (K.ageSpan (u k) z j).Holds d ∧ HasDerivAt (fun t => hazardAt (u k) z (K.point (Function.update y j t)).2.1 (K.point (Function.update y j t)).2.2) d (y j) := by
  have hy' := (V.has_iff hK).mpr hy.within
  obtain ⟨⟨c0, c1, c2⟩, ⟨s0, s1, s2, -, -⟩, -⟩ := V.sides hy'
  obtain ⟨⟨v0, -⟩, sv, -, -⟩ := pivot_in hp V hy'
  have hv : y 2 * u k < 1 := (mul_le_mul_of_nonneg_right s2 v0).trans_lt sv
  have z0 := v0.trans_lt vz
  have slow : K.piece.kind = .slow → K.c1 ≤ 1 := fun h => by
    have := V.slow h; rw [V.top_is hK 1] at this; exact WithTop.coe_le_coe.mp this
  have hl : 0 < K.piece.kind.rate (y 1) (y 2) := hl
  have i2 := hy 2
  have top2 : K.top 2 = K.s1 := rfl
  rw [top2] at i2
  obtain rfl | rfl : j = 1 ∨ j = 2 := by fin_cases j <;> simp_all
  · simp only [point_rate, Cell.ageSpan, ite_true]
    rcases (s0.trans s1).eq_or_lt with e | sp
    · -- `s = 0` all over the cell
      have lo2 : K.lo 2 = 0 := le_antisymm (e ▸ s1) s0
      have ns : K.piece.kind ≠ .slow := fun h => by rw [h, ← e] at hl; simp [Kind.rate] at hl
      have n0 : 0 ≤ N (u k) z 0 := (way_above vz (by simp) (by simp)).le
      refine ⟨-(hazardAt (u k) z (K.piece.kind.rate (y 1) 0) 0 * N (u k) z 0), ?_, ?_⟩
      · rw [Kind.rateSpan, ite_eq_right ns, ite_eq_left lo2]
        exact ⟨bot_le, EReal.coe_nonpos.mpr (neg_nonpos.mpr (mul_nonneg hazardAt_from_zero n0))⟩
      · rw [← e]
        have f : ∀ t, hazardAt (u k) z (K.piece.kind.rate t 0) 0 = exp (-(t * N (u k) z 0)) := fun t => by
          rw [hazardAt_in (by simp)]; cases h : K.piece.kind <;> simp_all [Kind.rate]
        simp only [f]
        exact ((hasDerivAt_id (y 1)).mul_const (N (u k) z 0)).neg.exp.congr_deriv (by simp)
    · have R := power_rate_between v0 vz sv c0 c1 c2 s0 s1 s2 sp slow
      rcases lt_or_ge (y 2 * z) 1 with q | q
      · exact ⟨_, R, power_slope_rate K.piece.kind sp hv q⟩
      · refine ⟨_, R, (hasDerivAt_const _ _).congr_deriv ?_ |>.congr_of_eventuallyEq (Eventually.of_forall fun t => hazardAt_out q)⟩
        have : zeta (u k) z (y 2) = 0 := by rw [zeta, max_eq_left (by linarith), zero_div]
        rw [this]; simp
  · rw [top2] at hj
    obtain ⟨q1, q2⟩ := i2.resolve_left fun h => hj h.1
    have sp := s0.trans_lt q1
    have q : y 2 * z < 1 := (mul_lt_mul_of_pos_right q2 z0).trans_le hz
    simp only [point_place, Cell.ageSpan]
    rw [ite_eq_right (by decide)]
    exact ⟨_, power_place_between v0 vz sv c0 c1 c2 s0 s1 s2 sp slow q, power_slope_place K.piece.kind sp hv q⟩

/-- **Theorem 47, part 2, its second sentence.** So the slopes of the sum of the squares of these points by `c` and by `s` are `S̃ j + S̃ η e(a) j`, with `e(a) j` in the range of part 3. (By `h` it is `S̃ h`: `slope_by_start_height`.) -/
theorem slopes_by_start_between (hp : Placed u w p a b k) (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) (hy : Inner K.lo K.top y) (hl : 0 < (K.point y).2.1) {j : Fin 3} (nj : j ≠ 0) (hj : K.lo j ≠ K.top j) {z : ℝ}
    (vz : u k < z) (hz : K.s1 * z ≤ 1) {G : (Fin 4 → ℝ) → ℝ} {H' : (Fin 4 → ℝ) → (Fin 4 → ℝ) → ℝ}
    (hf : Bends (restFour z u w p a b k K) (Fin.snoc (α := fun _ => ℝ) y (hazardAt (u k) z (K.point y).2.1 (K.point y).2.2)) G H') :
    ∃ d, (K.ageSpan (u k) z j).Holds d ∧ HasDerivAt (fun t => restAt u w p a b k K (K.point (Function.update y j t))) (G (unit j.castSucc) + G (unit (Fin.last 3)) * d) (y j) := by
  obtain ⟨d, h1, h2⟩ := start_slope_between hp V hK hy hl nj hj vz hz
  exact ⟨d, h1, slopes_by_start hy hj hl hf h2⟩

/-- **Theorem 47, part 2, the range that the formulas of Theorem 46, part 3, give, without an end.** With any ranges of `F - p`, `ρ`, `exp (-D)`, `D` and of a slope of `log ρ` (as by Theorem 46, part 2) the slopes of half the square,
by `h` and by another number, lie in the range that the same products of these are. -/
theorem formula_range_open {f ρ E D L : ℝ} {F P X Y S : Span} (hf : F.Holds f) (hρ : P.Holds ρ) (hE : X.Holds E) (hD : Y.Holds D) (hL : S.Holds L) :
    ((F.times P).times X).Holds (f * ρ * E) ∧ (((F.times Y).times X).times S).Holds (f * D * E * L) :=
  ⟨span_times (span_times hf hρ) hE, span_times (span_times (span_times hf hD) hE) hL⟩

/-- **And with an end**, with ranges of `F`, `F - p`, `ρ κ'(D)`, `σ κ'(C)`, `ψ(D)`, `ψ(C)` and of the slopes of `log ρ` and `log σ`. -/
theorem formula_range_end {g f r t x y L M : ℝ} {G F R T X Y S U : Span} (hg : G.Holds g) (hf : F.Holds f) (hr : R.Holds r) (ht : T.Holds t) (hx : X.Holds x) (hy : Y.Holds y) (hL : S.Holds L)
    (hM : U.Holds M) : ((G.times F).times (R.less T)).Holds (g * f * (r - t)) ∧ ((G.times F).times ((X.times S).less (Y.times U))).Holds (g * f * (x * L - y * M)) :=
  ⟨span_times (span_times hg hf) (span_less hr ht), span_times (span_times hg hf) (span_less (span_times hx hL) (span_times hy hM))⟩

lemma slopeBy_zero (κ : Kind) (v y c s : ℝ) (A a : WithTop ℝ) : slopeBy κ v A a y c s 0 = 0 := by
  have st : ∀ (y l : ℝ) (t : WithTop ℝ), startSlope y l s t (0, 0) = 0 := fun y l t => by cases t <;> simp [startSlope]
  have e : (κ.step c s 0, (0 : ℝ × ℝ).2) = ((0 : ℝ), (0 : ℝ)) := by cases κ <;> simp [Kind.step]
  rw [slopeBy, e, logSlope, st, st]; simp

/-- **These are the slopes of a point** by `h` and by `c` and `s`: what Lean writes for them is what stands in the two theorems above. -/
theorem point_slope_is (κ : Kind) {v u p h c s : ℝ} {A a : WithTop ℝ} (hu : s * u < 1) (e : ℝ × ℝ) :
    (let F := seenChance v A u a ⊥ h (κ.rate c s) s
      let ρ := ratioTo v A a u (κ.rate c s) s
      pointSlope κ v A u a ⊥ p h c s (1, 0) = (F - p) * ρ * exp (-(h * ρ)) ∧ pointSlope κ v A u a ⊥ p h c s (0, e) = (F - p) * (h * ρ) * exp (-(h * ρ)) * slopeBy κ v A a u c s e) ∧
    ∀ t : ℝ,
      let F := seenChance v A u a (t : ℝ) h (κ.rate c s) s
      let ρ := ratioTo v A a u (κ.rate c s) s
      let σ := ratioTo v A a t (κ.rate c s) s
      pointSlope κ v A u a (t : ℝ) p h c s (1, 0) = F * (F - p) * (ρ * kappa1 (h * ρ) - σ * kappa1 (h * σ)) ∧
        pointSlope κ v A u a (t : ℝ) p h c s (0, e) = F * (F - p) * (psi (h * ρ) * slopeBy κ v A a u c s e - psi (h * σ) * slopeBy κ v A a t c s e) := by
  have n : ¬1 ≤ s * u := not_le.mpr hu
  refine ⟨⟨?_, ?_⟩, fun t => ⟨?_, ?_⟩⟩ <;> (unfold pointSlope; rw [ite_eq_right n]; simp [slopeBy_zero])

/-- **And the sum**: if each of these points has a range of its slope, the slope of `S°` lies in that of `2 w i` times these, put together. -/
theorem rest_slope_range {r : ι → Span} {d : ι → ℝ} (h : ∀ i ∈ firm u K, (r i).Holds (d i)) :
    (Span.mk (∑ i ∈ firm u K, ((Span.hull (2 * w i) (2 * w i)).times (r i)).lo) (∑ i ∈ firm u K, ((Span.hull (2 * w i) (2 * w i)).times (r i)).hi)).Holds (∑ i ∈ firm u K, 2 * w i * d i) := by
  have each := fun i hi => span_times (span_hull (min_self (2 * w i)).le (max_self (2 * w i)).ge) (h i hi)
  constructor
  · rw [EReal.coe_finsetSum]; exact Finset.sum_le_sum fun i hi => (each i hi).1
  · rw [EReal.coe_finsetSum]; exact Finset.sum_le_sum fun i hi => (each i hi).2

end Cells

end Surpyval.MeasureOffsetWindowSquares
