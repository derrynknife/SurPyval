import SurpyvalProofs.MeasureWindowRanges

/-!
# Units seen through windows: the ranges of the chances, as the package works them out

Theorem 36a, parts 4 and 5, of `docs/proofs/other_measures.rst` (section "Units seen through windows"). `MeasureWindowRanges.lean` has the ranges `rhoLow`, `rhoHigh` of `ρ` and
of `σ` over a side of shapes. Here they are put into the numbers below and above the chance of a point over a rectangle of `(h, β)`, the sides of which can begin at 0 and have
no end (`Rect`).

* `endLow` and `endHigh`: the two numbers for a window with an end, from a range of `ρ`, one of `σ`, and `ρ / σ` at the two ends of the side; each is the narrower of two, by
  `h σ` and `ρ / σ` (`byShare`) and by `h`, `ρ` and `σ` (`byTwo`, `twoHigh`). `endLow_is`, `endHigh_is`, `ageLow_is`, `ageHigh_is`: for any ranges of `ρ` and `σ` they are
  numbers of the kinds that Theorem 36, part 1, takes (`LowBy`, `HighBy`).
* `cellLow` and `cellHigh`: the package's numbers for a point, with `rhoLow` and `rhoHigh` put in; for a window from the first start to the last age or later the numbers at
  two corners. `cellLow_is`, `cellHigh_is`, and `chance_between` (Theorem 36a, part 4): the chance lies between them over the whole rectangle.
* `ranges_bound`: so the bound of Theorem 36, part 1, holds with these numbers, and no range is taken as given. `ranges_settled`: and a rectangle where that bound is `f` or
  more is settled for `f`, which is what Theorem 36, part 3, takes.
* `steep_hazards`, `steep_between`, `steep_ranges` (part 5): the same over a steep rectangle of `(α, β)`, where the package also takes 1 if that is less.
* `squares_least`: the package's way to write how far a plotted chance is outside a range. `short_chance`: its short form of a chance for `h σ` next to 0 is off by less than
  `(h σ) ^ 2 / 4` of it, and `kappa_short`: `κ t` is between `-t / 2` and that of the package for `t` next to 0.
* `gumbel_ranges_bound`, `lev_ranges_bound`, `line_ranges_bound`: the Gumbel, the GumbelLEV, and a Weibull with its shape held (an Exponential, a Rayleigh), which follow.
  `line_ranges_settled`: with the shape held, a piece that the package's numbers settle is settled by the chances at its ends.

All of it is about exact numbers. A bound on the rounding is not proven.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowRanges

open MeasureWindowKappa MeasureWindowSquares MeasureWindowCorners MeasureWindowCells MeasureWindowOne MeasureWindowGumbel

set_option linter.unusedSectionVars false

variable {A P a x c h β rl sl : ℝ} {rh sh : WithTop ℝ} {R : Rect}

/-- `lo` and `hi` are numbers between which `r` lies over the side of shapes of `R`: with `v = x i` a range of `ρ i`, and with `v = b i` one of `σ i`. -/
def RangeOn (A P : ℝ) (R : Rect) (u v lo : ℝ) (hi : WithTop ℝ) : Prop :=
  ∀ β : ℝ, 0 < β → R.b0 ≤ β → (β : WithTop ℝ) ≤ R.b1 → lo ≤ rho A P β u v ∧ ((rho A P β u v : ℝ) : WithTop ℝ) ≤ hi

/-- The numbers of Theorem 36a, parts 2 and 3, are such a range. -/
theorem rho_range (hA : 0 ≤ A) (hP : A < P) {u v : ℝ} (hu : A ≤ u) (hv : u < v) (b0 : 0 ≤ R.b0) :
    RangeOn A P R u v (rhoLow A P R.b0 R.b1 u v) (rhoHigh A P R.b0 R.b1 u v) := fun _ hβ k0 k1 => rho_ranges hA hP hu hv b0 hβ k0 k1

/-- So is any wider one. -/
lemma RangeOn.wider {u v lo lo' : ℝ} {hi hi' : WithTop ℝ} (k : RangeOn A P R u v lo hi) (h1 : lo' ≤ lo) (h2 : hi ≤ hi') : RangeOn A P R u v lo' hi' := fun β hβ k0 k1 =>
  ⟨h1.trans (k β hβ k0 k1).1, (k β hβ k0 k1).2.trans h2⟩

/-! ## The chance from ranges of `ρ` and `σ` -/

/-- `(1 - exp (-h r)) / (1 - exp (-h s))`: for `h = 0` its limit `r / s`, and for an infinite `s` the chance `1 - exp (-h r)`. -/
noncomputable def byTwo (h r : ℝ) : WithTop ℝ → ℝ
  | ⊤ => gone (h * r)
  | (s : ℝ) => if h = 0 then r / s else gone (h * r) / gone (h * s)

/-- **The number below the chance in a window with an end**: the greater of the chance by `h0 s`, with the least `s` that `σ` can be, and the share `q = ρ / σ` at the greatest
shape, and of the chance by `h0`, the least `ρ` and the greatest `σ`. -/
noncomputable def endLow (h0 rl sl : ℝ) (sh : WithTop ℝ) (q : ℝ) : ℝ := max (byShare (h0 * sl) q) (byTwo h0 rl sh)

/-- The chance by `h1` and the greatest `ρ`, without an end: `1 - exp (-h1 ρ)`, and 1 if one of the two is infinite. -/
noncomputable def ageHigh (h1 rh : WithTop ℝ) : ℝ :=
  match h1 with
  | ⊤ => 1
  | (h : ℝ) => match rh with
    | ⊤ => 1
    | (r : ℝ) => gone (h * r)

/-- The chance by `h1 s`, with the greatest `s` that `σ` can be, and the share `q = ρ / σ` at the least shape; 1 if `h1` or `s` is infinite. -/
noncomputable def shareHigh (h1 sh : WithTop ℝ) (q : ℝ) : ℝ :=
  match h1 with
  | ⊤ => 1
  | (h : ℝ) => match sh with
    | ⊤ => 1
    | (s : ℝ) => byShare (h * s) q

/-- The chance by `h1`, the greatest `ρ` and the least `σ`; 1 if `h1` or `ρ` is infinite, or the least `σ` is 0. -/
noncomputable def twoHigh (h1 rh : WithTop ℝ) (sl : ℝ) : ℝ :=
  match h1 with
  | ⊤ => 1
  | (h : ℝ) => match rh with
    | ⊤ => 1
    | (r : ℝ) => if sl = 0 then 1 else gone (h * r) / gone (h * sl)

/-- **The number above the chance in a window with an end**: the least of these two and of 1. -/
noncomputable def endHigh (h1 rh : WithTop ℝ) (sl : ℝ) (sh : WithTop ℝ) (q : ℝ) : ℝ := min (shareHigh h1 sh q) (min (twoHigh h1 rh sl) 1)

/-- The least `ρ` over the greatest `σ` is not above `ρ / σ` at the greatest shape (0 at infinity). -/
lemma least_ratio_le (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hb : x < c) {s : ℝ} (hr : RangeOn A P R a x rl rh) (hs : RangeOn A P R a c sl s)
    (side : 0 < R.b1 ∧ (R.b0 : WithTop ℝ) ≤ R.b1) : rl / s ≤ partTo R.b1 a x c := by
  have a0 := hA.trans ha
  have k : ∀ β : ℝ, 0 < β → R.b0 ≤ β → (β : WithTop ℝ) ≤ R.b1 → rl / s ≤ part β a x c := fun β hβ k0 k1 => by
    rw [part_eq hA hP hβ]
    have ps := rho_pos hA hP hβ a0 (hx.trans hb)
    exact div_le_div₀ (rho_pos hA hP hβ a0 hx).le (hr β hβ k0 k1).1 ps (WithTop.coe_le_coe.mp (hs β hβ k0 k1).2)
  generalize R.b1 = b1 at k side
  induction b1 using WithTop.recTopCoe with
  | top => exact ge_of_tendsto (share_lim a0 hx hb) ((eventually_gt_atTop (max 0 R.b0)).mono fun β hβ =>
      k β ((le_max_left _ _).trans_lt hβ) ((le_max_right _ _).trans hβ.le) le_top)
  | coe b => exact k b (WithTop.coe_lt_coe.mp side.1) (WithTop.coe_le_coe.mp side.2) le_rfl

/-- Without an end: the number below. -/
theorem ageLow_is (hr : RangeOn A P R a x rl rh) : LowBy A P R a x ⊤ (gone (R.h0 * rl)) := LowBy.age fun β hβ k0 k1 => (hr β hβ k0 k1).1

/-- Without an end: the number above. -/
theorem ageHigh_is (hr : RangeOn A P R a x rl rh) : HighBy A P R a x ⊤ (ageHigh R.h1 rh) := by
  generalize e : R.h1 = h1
  induction h1 using WithTop.recTopCoe with
  | top => exact .one
  | coe h =>
    induction rh using WithTop.recTopCoe with
    | top => exact .one
    | coe r => exact .age rfl e fun β hβ k0 k1 => WithTop.coe_le_coe.mp (hr β hβ k0 k1).2

/-- **The number below the chance is one of those that Theorem 36, part 1, takes.** -/
theorem endLow_is (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hb : x < c) (s0 : 0 ≤ sl) (hr : RangeOn A P R a x rl rh) (hs : RangeOn A P R a c sl sh)
    (side : 0 < R.b1 ∧ (R.b0 : WithTop ℝ) ≤ R.b1) : LowBy A P R a x c (endLow R.h0 rl sl sh (partTo R.b1 a x c)) := by
  have one : LowBy A P R a x c (byShare (R.h0 * sl) (partTo R.b1 a x c)) := .share rfl s0 fun β hβ k0 k1 => (hs β hβ k0 k1).1
  induction sh using WithTop.recTopCoe with
  | top => exact .both one (.age fun β hβ k0 k1 => (hr β hβ k0 k1).1)
  | coe s =>
    change LowBy A P R a x c (max _ (if R.h0 = 0 then rl / s else gone (R.h0 * rl) / gone (R.h0 * s)))
    split_ifs with h
    · rw [max_eq_left]
      · exact one
      · rw [h, zero_mul, byShare, ite_eq_left rfl]; exact least_ratio_le hA hP ha hx hb hr hs side
    · exact .both one (.parts rfl (fun β hβ k0 k1 => (hr β hβ k0 k1).1) fun β hβ k0 k1 => WithTop.coe_le_coe.mp (hs β hβ k0 k1).2)

/-- **The number above the chance is one of those that Theorem 36, part 1, takes.** -/
theorem endHigh_is (s0 : 0 ≤ sl) (hr : RangeOn A P R a x rl rh) (hs : RangeOn A P R a c sl sh) : HighBy A P R a x c (endHigh R.h1 rh sl sh (part R.b0 a x c)) := by
  refine .both ?_ (.both ?_ .one)
  · generalize e : R.h1 = h1
    induction h1 using WithTop.recTopCoe with
    | top => exact .one
    | coe h =>
      induction sh using WithTop.recTopCoe with
      | top => exact .one
      | coe s => exact .share rfl e fun β hβ k0 k1 => WithTop.coe_le_coe.mp (hs β hβ k0 k1).2
  · generalize e : R.h1 = h1
    induction h1 using WithTop.recTopCoe with
    | top => exact .one
    | coe h =>
      induction rh using WithTop.recTopCoe with
      | top => exact .one
      | coe r =>
        change HighBy A P R a x c (if sl = 0 then 1 else gone (h * r) / gone (h * sl))
        split_ifs with h0
        · exact .one
        · exact .parts rfl e (lt_of_le_of_ne s0 (Ne.symm h0)) (fun β hβ k0 k1 => WithTop.coe_le_coe.mp (hr β hβ k0 k1).2) fun β hβ k0 k1 => (hs β hβ k0 k1).1

/-! ## The package's numbers over a rectangle -/

/-- **The package's number below the chance of a point over a rectangle.** For a window from the first start `A` to the last age `P` or later it is the chance at the corner
`(h0, b1)`; else it is worked out from the ranges of `ρ` and, with an end, of `σ` and of `ρ / σ`. -/
noncomputable def cellLow (A P : ℝ) (R : Rect) (a x : ℝ) (b : WithTop ℝ) : ℝ :=
  if a = A ∧ (P : WithTop ℝ) ≤ b then lowCorner A P R a x b else match b with
    | ⊤ => gone (R.h0 * rhoLow A P R.b0 R.b1 a x)
    | (c : ℝ) => endLow R.h0 (rhoLow A P R.b0 R.b1 a x) (rhoLow A P R.b0 R.b1 a c) (rhoHigh A P R.b0 R.b1 a c) (partTo R.b1 a x c)

/-- **The package's number above it**, in the same way. -/
noncomputable def cellHigh (A P : ℝ) (R : Rect) (a x : ℝ) (b : WithTop ℝ) : ℝ :=
  if a = A ∧ (P : WithTop ℝ) ≤ b then highCorner A P R a x b else match b with
    | ⊤ => ageHigh R.h1 (rhoHigh A P R.b0 R.b1 a x)
    | (c : ℝ) => endHigh R.h1 (rhoHigh A P R.b0 R.b1 a x) (rhoLow A P R.b0 R.b1 a c) (rhoHigh A P R.b0 R.b1 a c) (part R.b0 a x c)

section Point

variable {b : WithTop ℝ}

/-- It is a number below the chance of one of the kinds of Theorem 36, part 1. -/
theorem cellLow_is (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hxP : x ≤ P) (hb : (x : WithTop ℝ) < b) (b0 : 0 ≤ R.b0)
    (side : 0 < R.b1 ∧ (R.b0 : WithTop ℝ) ≤ R.b1) : LowBy A P R a x b (cellLow A P R a x b) := by
  rw [cellLow.eq_def]; split_ifs with h
  · exact .corner h.1 hxP h.2
  · induction b using WithTop.recTopCoe with
    | top => exact ageLow_is (rho_range hA hP ha hx b0)
    | coe c =>
      have hb := WithTop.coe_lt_coe.mp hb
      exact endLow_is hA hP ha hx hb (rhoLow_nonneg hA hP ha (hx.trans hb) b0) (rho_range hA hP ha hx b0) (rho_range hA hP ha (hx.trans hb) b0) side

/-- And this one above it. -/
theorem cellHigh_is (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hxP : x ≤ P) (hb : (x : WithTop ℝ) < b) (b0 : 0 ≤ R.b0) :
    HighBy A P R a x b (cellHigh A P R a x b) := by
  rw [cellHigh.eq_def]; split_ifs with h
  · exact .corner h.1 hxP h.2
  · induction b using WithTop.recTopCoe with
    | top => exact ageHigh_is (rho_range hA hP ha hx b0)
    | coe c =>
      have hb := WithTop.coe_lt_coe.mp hb
      exact endHigh_is (rhoLow_nonneg hA hP ha (hx.trans hb) b0) (rho_range hA hP ha hx b0) (rho_range hA hP ha (hx.trans hb) b0)

lemma side_of (hβ : 0 < β) (hR : R.Holds h β) : 0 < R.b1 ∧ (R.b0 : WithTop ℝ) ≤ R.b1 :=
  ⟨(WithTop.coe_lt_coe.mpr hβ).trans_le hR.2.2, (WithTop.coe_le_coe.mpr hR.2.1).trans hR.2.2⟩

/-- **Theorem 36a, part 4.** Over a rectangle of `(h, β)`, the sides of which can begin at 0 and have no end, the chance of a point lies between the package's two numbers. -/
theorem chance_between (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hxP : x ≤ P) (hb : (x : WithTop ℝ) < b) (h0 : 0 ≤ R.h0) (b0 : 0 ≤ R.b0) (hh : 0 < h) (hβ : 0 < β)
    (hR : R.Holds h β) : cellLow A P R a x b ≤ chanceAt A P h β a x b ∧ chanceAt A P h β a x b ≤ cellHigh A P R a x b :=
  ⟨low_holds hA hP ha hx hb h0 b0 hh hβ hR (cellLow_is hA hP ha hx hxP hb b0 (side_of hβ hR)), high_holds hA hP ha hx hb h0 b0 hh hβ hR (cellHigh_is hA hP ha hx hxP hb b0)⟩

/-- With the shape held the chance is continuous in `h`, at 0 too. -/
lemma continuous_in_h (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) : Continuous fun h => chanceAt A P h β a x b := by
  have k : Continuous fun z : ℝ × ℝ => chanceAt A P z.1 z.2 a x b := (MeasureWindowEdges.chance_plane hA hP ha hx hb).continuous
  have l : Continuous fun h : ℝ => (h, β) := continuous_id.prodMk continuous_const
  have m := k.comp l
  simp only [Function.comp_def] at m
  exact m

end Point

/-! ## The bound of the sum of squares -/

section Sum

variable {ι : Type*} [Fintype ι] {w p a x : ι → ℝ} {b : ι → WithTop ℝ} {f : ℝ}

/-- **Theorem 36, part 1, with the package's numbers.** All windows start at `A` or later, and no age is after `P`. Over a rectangle of `(h, β)` the sum of squares is at
least that of how far the plotted chances are outside the ranges `cellLow` to `cellHigh`, which are worked out from the sides of the rectangle and the ages alone. -/
theorem ranges_bound (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hx : ∀ i, x i ≤ P) (h0 : 0 ≤ R.h0) (b0 : 0 ≤ R.b0) (hh : 0 < h) (hβ : 0 < β)
    (hR : R.Holds h β) :
    rangeBound w p (fun i => cellLow A P R (a i) (x i) (b i)) (fun i => cellHigh A P R (a i) (x i) (b i)) ≤ squaresAt w p a x b A P h β :=
  cell_bound hs hA hP ha h0 b0 (fun i => cellLow_is hA hP (ha i) (hs.after i) (hx i) (hs.before i) b0 (side_of hβ hR))
    (fun i => cellHigh_is hA hP (ha i) (hs.after i) (hx i) (hs.before i) b0) hh hβ hR

/-- The same of the Weibull `(α, β)`, by its `h`. -/
theorem weibull_ranges_bound {α : ℝ} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hx : ∀ i, x i ≤ P) (h0 : 0 ≤ R.h0) (b0 : 0 ≤ R.b0) (hα : 0 < α)
    (hβ : 0 < β) (hR : R.Holds (height A P α β) β) :
    rangeBound w p (fun i => cellLow A P R (a i) (x i) (b i)) (fun i => cellHigh A P R (a i) (x i) (b i)) ≤ squares w p a x b α β := by
  rw [squares_by_height hs hA hP hα hβ]; exact ranges_bound hs hA hP ha hx h0 b0 (height_pos hA hP hα hβ) hβ hR

/-- **A rectangle where that bound is `f` or more is settled for `f`**, as Theorem 36, part 3 (`fit_by_cells`, `best_by_cells_to_limits`), asks. -/
theorem ranges_settled (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hx : ∀ i, x i ≤ P) (b0 : 0 ≤ R.b0)
    (side : 0 < R.b1 ∧ (R.b0 : WithTop ℝ) ≤ R.b1)
    (hf : f ≤ rangeBound w p (fun i => cellLow A P R (a i) (x i) (b i)) fun i => cellHigh A P R (a i) (x i) (b i)) : Settled w p a x b A P f R :=
  .range (fun i => cellLow_is hA hP (ha i) (hs.after i) (hx i) (hs.before i) b0 side) (fun i => cellHigh_is hA hP (ha i) (hs.after i) (hx i) (hs.before i) b0) hf

/-- The package adds the two distances, of which one is 0, where the page has the greater. -/
theorem squares_least {l u p : ℝ} (h : l ≤ u) : (max (l - p) 0 + max (p - u) 0) ^ 2 = max 0 (max (l - p) (p - u)) ^ 2 := by
  congr 1
  rcases le_total l p with k | k
  · rw [max_eq_right (sub_nonpos.mpr k), zero_add, max_comm]
    rcases le_total p u with j | j
    · rw [max_eq_left (sub_nonpos.mpr j), max_eq_left (max_le (sub_nonpos.mpr k) (sub_nonpos.mpr j))]
    · rw [max_eq_right (sub_nonneg.mpr j), max_eq_right (by linarith : l - p ≤ p - u), max_eq_right (sub_nonneg.mpr j)]
  · have j : p - u ≤ 0 := by linarith
    rw [max_eq_left (sub_nonneg.mpr k), max_eq_right j, add_zero, max_eq_left (by linarith : p - u ≤ l - p), max_eq_right (sub_nonneg.mpr k)]

/-! ## Steep rectangles -/

/-- **Theorem 36a, part 5, the hazards.** Over a steep rectangle the hazard between two ages `u < v`, `(v / α) ^ β - (u / α) ^ β`, lies between `betLow` and `betHigh`: the
least, and the greatest, that the hazard `(v / α) ^ β` by `v` can be (`hazLow`, `hazHigh`), times `1 - (u / v) ^ β` at the least and at the greatest `β`. -/
theorem steep_hazards {R : Steep} {α u v : ℝ} (a0 : 0 ≤ R.a0) (b0 : 0 ≤ R.b0) (hα : 0 < α) (hR : R.Holds α β) (hu : 0 ≤ u) (hv : u < v) :
    (hazLow R v ≤ (v / α) ^ β ∧ (((v / α) ^ β : ℝ) : WithTop ℝ) ≤ hazHigh R v) ∧
      betLow R u v ≤ (v / α) ^ β - (u / α) ^ β ∧ (((v / α) ^ β - (u / α) ^ β : ℝ) : WithTop ℝ) ≤ betHigh R u v :=
  ⟨⟨(hazLow_le b0 hα hR (hu.trans_lt hv)).1, le_hazHigh a0 b0 hα hR (hu.trans_lt hv)⟩, (betLow_le b0 hα hR hu hv).1, le_betHigh a0 b0 hα hR hu hv⟩

/-- **Theorem 36a, part 5.** Over a steep rectangle of `(α, β)` the chance of a point lies between the two numbers worked out from its corners (`steep_holds`), of which the
package takes the upper one with 1. -/
theorem steep_between {R : Steep} {α a x : ℝ} {b : WithTop ℝ} (a0 : 0 ≤ R.a0) (b0 : 0 ≤ R.b0) (hα : 0 < α) (hβ : 0 < β) (hR : R.Holds α β) (ha : 0 ≤ a) (hx : a < x)
    (hb : (x : WithTop ℝ) < b) : steepLow R a x b ≤ given α β a x b ∧ given α β a x b ≤ min (steepHigh R a x b) 1 := by
  obtain ⟨k1, k2⟩ := steep_holds a0 b0 hα hβ hR ha hx hb
  exact ⟨k1, le_min k2 (given_mem hα hβ ha hx hb).2.le⟩

/-- No plotted chance is above 1, so that the 1 does not change the bound. -/
lemma rangeBound_one (hp : ∀ i, p i ≤ 1) (l u : ι → ℝ) : (rangeBound w p l fun i => min (u i) 1) = rangeBound w p l u := by
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 2
  change max 0 (max (l i - p i) (p i - min (u i) 1)) = _
  have k := hp i
  rcases le_total (u i) 1 with h | h
  · rw [min_eq_left h]
  · rw [min_eq_right h, ← max_assoc, ← max_assoc, max_eq_left ((sub_nonpos.mpr k).trans (le_max_left _ _)),
      max_eq_left ((show p i - u i ≤ 0 by linarith).trans (le_max_left _ _))]

/-- **The bound over a steep rectangle with the package's numbers**, and that it settles the rectangle as Theorem 36, part 3, asks. -/
theorem steep_ranges {R : Steep} (hs : Points w p a x b) (a0 : 0 ≤ R.a0) (b0 : 0 ≤ R.b0) :
    (∀ α β, 0 < α → 0 < β → R.Holds α β →
      rangeBound w p (fun i => steepLow R (a i) (x i) (b i)) (fun i => min (steepHigh R (a i) (x i) (b i)) 1) ≤ squares w p a x b α β) ∧
      (f ≤ rangeBound w p (fun i => steepLow R (a i) (x i) (b i)) (fun i => min (steepHigh R (a i) (x i) (b i)) 1) → SteepSettled w p a x b f R) := by
  rw [rangeBound_one fun i => (hs.chance i).2]
  exact ⟨fun α β hα hβ hR => steep_bound hs a0 b0 hα hβ hR, id⟩

/-! ## The short form for a hazard next to 0 -/

/-- `κ t + t / 2` rises and `κ t + t / 2 - t ^ 2 / 24` falls for `t ≥ 0`. -/
lemma kappa_bounds : MonotoneOn (fun t => kappa t + t / 2) (Ici 0) ∧ AntitoneOn (fun t => kappa t + t / 2 - t ^ 2 / 24) (Ici 0) := by
  constructor
  · have d : ∀ t, HasDerivAt (fun t => kappa t + t / 2) (kappa1 t + 1 / 2) t := fun t => (hasDerivAt_kappa t).add ((hasDerivAt_id t).div_const 2)
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun t _ => (d t).continuousAt.continuousWithinAt) (fun t _ => (d t).differentiableAt.differentiableWithinAt) fun t ht => ?_
    rw [interior_Ici] at ht; rw [(d t).deriv]; linarith [(kappa1_mem (le_of_lt ht)).1]
  · have d : ∀ t, HasDerivAt (fun t => kappa t + t / 2 - t ^ 2 / 24) (kappa1 t + 1 / 2 - t / 12) t := fun t =>
      (((hasDerivAt_kappa t).add ((hasDerivAt_id t).div_const 2)).sub (((hasDerivAt_id t).pow 2).div_const 24)).congr_deriv (by simp only [id]; ring)
    refine antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun t _ => (d t).continuousAt.continuousWithinAt) (fun t _ => (d t).differentiableAt.differentiableWithinAt) fun t ht => ?_
    rw [interior_Ici] at ht; rw [(d t).deriv, kappa1_eq]; linarith [sigma_line ht]

/-- **For `t` next to 0** the package takes `-t / 2 + t ^ 2 / 24` for `κ t`, which is not below it, nor above it by more than `t ^ 2 / 24`. -/
theorem kappa_short {t : ℝ} (ht : 0 ≤ t) : -(t / 2) ≤ kappa t ∧ kappa t ≤ -(t / 2) + t ^ 2 / 24 := by
  obtain ⟨up, down⟩ := kappa_bounds
  have k1 := up (mem_Ici.mpr le_rfl) (mem_Ici.mpr ht) ht
  have k2 := down (mem_Ici.mpr le_rfl) (mem_Ici.mpr ht) ht
  simp only [kappa_zero, zero_div, zero_pow two_ne_zero, add_zero, sub_zero] at k1 k2
  exact ⟨by linarith, by linarith⟩

/-- **For `E = h σ` next to 0** the package takes `q (1 + (E - E q) / 2)` for the chance `byShare E q`, `q = ρ / σ`. It is less than `E ^ 2 / 4` of it away: for the
`E < 1e-8` where it does so that is below the last digit of its numbers. -/
theorem short_chance {E q : ℝ} (hE : 0 < E) (hE1 : E ≤ 1) (hq : q ∈ Icc (0 : ℝ) 1) : |byShare E q - q * (1 + (E - E * q) / 2)| ≤ q * (E ^ 2 / 4) := by
  have D0 := mul_nonneg hE.le hq.1
  have DE := mul_le_of_le_one_right hE.le hq.2
  have g : ∀ t, gone t = t * exp (kappa t) := fun t => (mul_exp_kappa t).symm
  have e : byShare E q = q * exp (kappa (E * q) - kappa E) := by
    rw [byShare_of_pos hE, g, g, exp_sub]; have := (exp_pos (kappa E)).ne'; field_simp
  obtain ⟨up, down⟩ := kappa_bounds
  have k1 := up (mem_Ici.mpr D0) (mem_Ici.mpr hE.le) DE
  have k2 := down (mem_Ici.mpr D0) (mem_Ici.mpr hE.le) DE
  simp only at k1 k2
  set d := kappa (E * q) - kappa E with hd
  have d1 : d ≤ (E - E * q) / 2 := by linarith
  have d2 : (E - E * q) / 2 - E ^ 2 / 24 ≤ d := by nlinarith [sq_nonneg (E * q)]
  have d0 : 0 ≤ d := sub_nonneg.mpr (kappa_falls.antitoneOn (mem_Ici.mpr D0) (mem_Ici.mpr hE.le) DE)
  have x1 := (abs_le.mp (abs_exp_sub_one_sub_id_le (by rw [abs_of_nonneg d0]; linarith : |d| ≤ 1))).2
  have x2 := add_one_le_exp d
  have d3 : d ^ 2 ≤ E ^ 2 / 4 := by
    have := pow_le_pow_left₀ d0 (by linarith : d ≤ E / 2) 2
    linarith
  rw [e, ← mul_sub, abs_mul, abs_of_nonneg hq.1]
  refine mul_le_mul_of_nonneg_left (abs_le.mpr ⟨by linarith [sq_nonneg E], by linarith⟩) hq.1

/-! ## With the shape held -/

/-- The rectangle of an interval of `h` with the shape `β` alone. -/
def thin (I : Piece) (β : ℝ) : Rect := ⟨I.h0, I.h1, β, β⟩

lemma rangeBound_mono (hw : ∀ i, 0 < w i) {l l' u u' : ι → ℝ} (hl : ∀ i, l i ≤ l' i) (hu : ∀ i, u' i ≤ u i) : rangeBound w p l u ≤ rangeBound w p l' u' :=
  Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (le_max_left _ _) (max_le_max le_rfl (max_le_max (sub_le_sub_right (hl i) _) (sub_le_sub_left (hu i) _))) 2) (hw i).le

/-- **With the shape held** (an Exponential, a Rayleigh) the bound is that over the rectangle whose side of shapes is one number. -/
theorem line_ranges_bound {I : Piece} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hx : ∀ i, x i ≤ P) (h0 : 0 ≤ I.h0) (hh : 0 < h) (hβ : 0 < β)
    (hI : I.Holds h) :
    rangeBound w p (fun i => cellLow A P (thin I β) (a i) (x i) (b i)) (fun i => cellHigh A P (thin I β) (a i) (x i) (b i)) ≤ squaresAt w p a x b A P h β :=
  ranges_bound (R := thin I β) hs hA hP ha hx h0 hβ.le hh hβ ⟨hI, le_rfl, le_rfl⟩

/-- **And an interval that the package's numbers settle is settled** by the chances at its two ends, as `line_fit_by_pieces` asks. -/
theorem line_ranges_settled {I : Piece} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hx : ∀ i, x i ≤ P) (hβ : 0 < β) (h0 : 0 ≤ I.h0)
    (side : 0 < I.h1 ∧ (I.h0 : WithTop ℝ) ≤ I.h1)
    (hf : f ≤ rangeBound w p (fun i => cellLow A P (thin I β) (a i) (x i) (b i)) fun i => cellHigh A P (thin I β) (a i) (x i) (b i)) : PieceSettled w p a x b A P β f I := by
  have all : ∀ i (h : ℝ), 0 < h → I.Holds h → cellLow A P (thin I β) (a i) (x i) (b i) ≤ chanceAt A P h β (a i) (x i) (b i) ∧
      chanceAt A P h β (a i) (x i) (b i) ≤ cellHigh A P (thin I β) (a i) (x i) (b i) := fun i h hh hI =>
    chance_between (R := thin I β) hA hP (ha i) (hs.after i) (hx i) (hs.before i) h0 hβ.le hh hβ ⟨hI, le_rfl, le_rfl⟩
  refine .range (hf.trans (rangeBound_mono hs.weight (fun i => ?_) fun i => ?_))
  · change _ ≤ chanceAt A P I.h0 β (a i) (x i) (b i)
    rcases h0.eq_or_lt with e | h0
    · -- at `h = 0` by the limit
      rw [← e]
      have c0 : Tendsto (fun h => chanceAt A P h β (a i) (x i) (b i)) (𝓝[>] 0) (𝓝 (chanceAt A P 0 β (a i) (x i) (b i))) :=
        ((continuous_in_h hA hP (ha i) (hs.after i) (hs.before i)).tendsto 0).mono_left nhdsWithin_le_nhds
      have near : ∀ᶠ t : ℝ in 𝓝[>] (0 : ℝ), (t : WithTop ℝ) ≤ I.h1 := by
        have k := side.1
        generalize I.h1 = h1 at k
        induction h1 using WithTop.recTopCoe with
        | top => exact Eventually.of_forall fun _ => le_top
        | coe t => exact (eventually_nhdsWithin_of_eventually_nhds (eventually_le_nhds (WithTop.coe_lt_coe.mp k))).mono fun s hs => WithTop.coe_le_coe.mpr hs
      refine ge_of_tendsto c0 ?_
      filter_upwards [near, self_mem_nhdsWithin] with t ht ht'
      exact (all i t ht' ⟨by rw [← e]; exact le_of_lt ht', ht⟩).1
    · exact (all i _ h0 ⟨le_rfl, side.2⟩).1
  · obtain ⟨u, v⟩ := I
    induction v using WithTop.recTopCoe with
    | top =>
      change (1 : ℝ) ≤ cellHigh A P ⟨u, ⊤, β, β⟩ (a i) (x i) (b i)
      rw [cellHigh.eq_def]; split_ifs
      · exact le_rfl
      · generalize b i = c
        induction c using WithTop.recTopCoe with
        | top => exact le_rfl
        | coe c => exact le_min le_rfl (le_min le_rfl le_rfl)
    | coe v => exact (all i v (WithTop.coe_lt_coe.mp side.1) ⟨WithTop.coe_le_coe.mp side.2, le_rfl⟩).2

end Sum

/-! ## The Gumbel and the GumbelLEV -/

section Extremes

variable {ι : Type*} [Fintype ι] {w p x : ι → ℝ} {a : ι → WithBot ℝ} {b : ι → WithTop ℝ} {A : WithBot ℝ} {P μ σ f : ℝ}

/-- **For the Gumbel** the numbers are those of the Weibull at the ages `exp y`, with the start 0 for none. -/
theorem gumbel_ranges_bound (hs : Ages w p a x b) (hP : A < P) (ha : ∀ i, A ≤ a i) (hx : ∀ i, x i ≤ P) (h0 : 0 ≤ R.h0) (b0 : 0 ≤ R.b0) (hσ : 0 < σ)
    (hR : R.Holds (gumbelHeight A P μ σ) (1 / σ)) :
    rangeBound w p (fun i => cellLow (start A) (exp P) R (start (a i)) (exp (x i)) (finish (b i)))
      (fun i => cellHigh (start A) (exp P) R (start (a i)) (exp (x i)) (finish (b i))) ≤ gumbelSquares w p a x b μ σ := by
  rw [gumbel_squares hσ]
  exact weibull_ranges_bound (weibull_points hs) (start_nonneg A) (start_lt hP) (fun i => start_le (ha i)) (fun i => exp_le_exp.mpr (hx i)) h0 b0 (exp_pos μ)
    (one_div_pos.mpr hσ) (by rw [height_is hσ]; exact hR)

/-- **For the GumbelLEV** they are those of the Gumbel `(-μ, σ)` at the points turned round: the ages `-x i`, the windows `[-b i, -a i)` and the plotted chances `1 - p i`. -/
theorem lev_ranges_bound (hs : Ages w p a x b) (hP : A < P) (ha : ∀ i, A ≤ turnEnd (b i)) (hx : ∀ i, -x i ≤ P) (h0 : 0 ≤ R.h0) (b0 : 0 ≤ R.b0) (hσ : 0 < σ)
    (hR : R.Holds (gumbelHeight A P (-μ) σ) (1 / σ)) :
    rangeBound w (fun i => 1 - p i) (fun i => cellLow (start A) (exp P) R (start (turnEnd (b i))) (exp (-x i)) (finish (turnStart (a i))))
      (fun i => cellHigh (start A) (exp P) R (start (turnEnd (b i))) (exp (-x i)) (finish (turnStart (a i)))) ≤ levSquares w p a x b μ σ := by
  rw [lev_squares hs hσ]
  exact gumbel_ranges_bound (turned_points hs) hP ha hx h0 b0 hσ hR

/-- A rectangle where the Gumbel's bound is `f` or more is settled for `f`, as `gumbel_fit_by_cells` asks (`AllSettled`); and so for the GumbelLEV, at the points turned round. -/
theorem gumbel_ranges_settled (hs : Ages w p a x b) (hP : A < P) (ha : ∀ i, A ≤ a i) (hx : ∀ i, x i ≤ P) (b0 : 0 ≤ R.b0) (side : 0 < R.b1 ∧ (R.b0 : WithTop ℝ) ≤ R.b1)
    (hf : f ≤ rangeBound w p (fun i => cellLow (start A) (exp P) R (start (a i)) (exp (x i)) (finish (b i)))
      fun i => cellHigh (start A) (exp P) R (start (a i)) (exp (x i)) (finish (b i))) :
    Settled w p (fun i => start (a i)) (fun i => exp (x i)) (fun i => finish (b i)) (start A) (exp P) f R :=
  ranges_settled (weibull_points hs) (start_nonneg A) (start_lt hP) (fun i => start_le (ha i)) (fun i => exp_le_exp.mpr (hx i)) b0 side hf

/-- **The numbers on the page's scale**, for ages `exp u`, `exp v` in `(A, P]`: the slope of `log r`, and the least of it over a side, are
`v - P + (v - u) κ' (β (v - u)) - (P - A) κ' (β (P - A))` with each term at one end. -/
theorem on_the_log_scale (A P u v β b0 : ℝ) (b1 : WithTop ℝ) :
    slopeAt (exp A) (exp P) (exp u) (exp v) β = v - P + (v - u) * kappa1 (β * (v - u)) - (P - A) * kappa1 (β * (P - A)) ∧
      slopeLow (exp A) (exp P) b0 b1 (exp u) (exp v) =
        (if u = A ∧ v = P then 0 else v - P + (v - u) * kappa1 (b0 * (v - u)) - (P - A) * kappa1To (P - A) b1) ∧
      slopeHigh (exp A) (exp P) b0 b1 (exp u) (exp v) =
        if u = A ∧ v = P then ((0 : ℝ) : WithTop ℝ) else (v - P + (v - u) * kappa1To (v - u) b1 - (P - A) * kappa1 (b0 * (P - A)) : ℝ) := by
  have e : ∀ s t : ℝ, log (exp s / exp t) = s - t := fun s t => by rw [← exp_sub, log_exp]
  simp only [slopeAt, slopeLow, slopeHigh, e, (exp_pos _).ne', ite_eq_right, not_false_eq_true, exp_eq_exp, and_self]

end Extremes

end Surpyval.MeasureWindowRanges

#print axioms Surpyval.MeasureWindowRanges.rho_range
#print axioms Surpyval.MeasureWindowRanges.endLow_is
#print axioms Surpyval.MeasureWindowRanges.endHigh_is
#print axioms Surpyval.MeasureWindowRanges.cellLow_is
#print axioms Surpyval.MeasureWindowRanges.cellHigh_is
#print axioms Surpyval.MeasureWindowRanges.chance_between
#print axioms Surpyval.MeasureWindowRanges.ranges_bound
#print axioms Surpyval.MeasureWindowRanges.weibull_ranges_bound
#print axioms Surpyval.MeasureWindowRanges.ranges_settled
#print axioms Surpyval.MeasureWindowRanges.squares_least
#print axioms Surpyval.MeasureWindowRanges.steep_between
#print axioms Surpyval.MeasureWindowRanges.steep_ranges
#print axioms Surpyval.MeasureWindowRanges.steep_hazards
#print axioms Surpyval.MeasureWindowRanges.kappa_short
#print axioms Surpyval.MeasureWindowRanges.short_chance
#print axioms Surpyval.MeasureWindowRanges.line_ranges_bound
#print axioms Surpyval.MeasureWindowRanges.line_ranges_settled
#print axioms Surpyval.MeasureWindowRanges.gumbel_ranges_bound
#print axioms Surpyval.MeasureWindowRanges.lev_ranges_bound
#print axioms Surpyval.MeasureWindowRanges.gumbel_ranges_settled
#print axioms Surpyval.MeasureWindowRanges.on_the_log_scale
