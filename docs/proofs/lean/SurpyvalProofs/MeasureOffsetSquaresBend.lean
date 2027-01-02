import SurpyvalProofs.MeasureOffsetSquares
import SurpyvalProofs.MeasureWindowCells

/-!
# A Weibull with an offset fitted by least squares: a parabola below the sum of squares

Theorem 41 of `docs/proofs/other_measures.rst` (section "A Weibull with an offset"). The points, the box and its cells are those of `MeasureOffsetSquares.lean`. `S*` is
`squaresOn` with the points that the offset does not reach in the cell, those with `s1 u i < 1` (`free`); the others (`cut`) are counted by their corners.

* **Part 1**, `second_derivative_along_a_line`: the second derivative of `S*` along a step `(ḃ, λ̇, ṡ)`, in the page's form. `slopes_and_bends`: `slopeAt` are the slopes of `S*`
  by `b`, `λ` and `s`, and `bendAt` is the matrix of its second derivatives. (`G_slope` and `g_slope` are the slopes of `G` and `g`. That `N'` and `N''` are slopes, with their
  sign and growth, is in `MeasureOffsetSquares.lean`.)
* `bends_between`: over a cell with finite sides each entry lies between two numbers (`bendRange`). They are got by the rules for sums, products and squares of ranges (`Range`)
  from the values at two corners of `z`, `N`, `λ N'`, `N'` and `λ N''`.
* **Part 2**, `parabola_below`: the lower bound of `S` with `M`, `D`, `T`, `μ`, `e` and `r`. `no_eigenvalue_below_zero`: what `PosSemidef` says. Two conditions of the page are
  not needed: `D` can be any matrix of bounds, symmetric or not, and `e` any three numbers.
* `parabola_by_numbers`: both parts together, with the middles and half widths of the ranges for `M` and `D`. `some_mu`: there always is a `μ` for it.

All of it is about exact numbers. A bound on the rounding is not proven.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.MeasureOffsetSquares

set_option linter.unusedSectionVars false

/-! ## The slopes at one point -/

/-- `g z = exp (z - exp z)`, the slope of `G`. -/
noncomputable def g (z : ℝ) : ℝ := exp (z - exp z)

/-- `z = b - λ N s`. -/
noncomputable def zAt (v u b l s : ℝ) : ℝ := b - l * N v u s

/-- `g ^ 2 + (F - p) g (1 - exp z)`. -/
noncomputable def brace (p z : ℝ) : ℝ := g z ^ 2 + (G z - p) * g z * (1 - exp z)

/-- `(F - p) g`. -/
noncomputable def pull (p z : ℝ) : ℝ := (G z - p) * g z

/-- The slopes of `z` by `b`, `λ` and `s`: `1`, `-N` and `-λ N'`. -/
noncomputable def zSlope (v u l s : ℝ) : Fin 3 → ℝ := ![1, -N v u s, -(l * N1 v u s)]

/-- The second derivatives of `z` by `b`, `λ` and `s`: `-N'` by `λ` and `s`, `-λ N''` by `s` twice, and 0 else. -/
noncomputable def zBend (v u l s : ℝ) : Matrix (Fin 3) (Fin 3) ℝ := !![0, 0, 0; 0, 0, -N1 v u s; 0, -N1 v u s, -(l * N2 v u s)]

section One

variable {v u b l s p z : ℝ}

lemma g_pos (z : ℝ) : 0 < g z := exp_pos _

/-- **Theorem 41, part 1**: the slope of `G` is `g`. -/
theorem G_slope (z : ℝ) : HasDerivAt G (g z) z := by
  refine ((hasDerivAt_exp z).fun_neg.exp.const_sub 1).congr_deriv ?_
  rw [g, sub_eq_add_neg, exp_add]; ring

/-- And that of `g` is `g (1 - exp z)`. -/
theorem g_slope (z : ℝ) : HasDerivAt g (g z * (1 - exp z)) z := ((hasDerivAt_id z).sub (hasDerivAt_exp z)).exp

/-- Along a line, the step `y = (ḃ, λ̇, ṡ)` from `(b, l, s)`: the slopes of `z`, of its own slopes, and both in the page's form. -/
lemma z_line {y : Fin 3 → ℝ} {t : ℝ} (hv : (s + t * y 2) * v < 1) (hu : (s + t * y 2) * u < 1) :
    HasDerivAt (fun t => zAt v u (b + t * y 0) (l + t * y 1) (s + t * y 2)) (∑ j, zSlope v u (l + t * y 1) (s + t * y 2) j * y j) t ∧
      ∀ j, HasDerivAt (fun t => zSlope v u (l + t * y 1) (s + t * y 2) j) (∑ k, zBend v u (l + t * y 1) (s + t * y 2) j k * y k) t := by
  have line : ∀ a d : ℝ, HasDerivAt (fun t => a + t * d) d t := fun a d => by simpa using ((hasDerivAt_id t).mul_const d).const_add a
  have n0 := HasDerivAt.comp (h₂ := N v u) t (N_slope hv hu) (line s (y 2))
  have n1 := HasDerivAt.comp (h₂ := N1 v u) t (N1_slope hv hu) (line s (y 2))
  refine ⟨((line b (y 0)).sub ((line l (y 1)).mul n0)).congr_deriv ?_, fun j => ?_⟩
  · simp only [Function.comp_apply, zSlope, Fin.sum_univ_three, Matrix.cons_val]; ring
  · fin_cases j
    · refine (hasDerivAt_const t (1 : ℝ)).congr_deriv ?_
      simp [zBend, Fin.sum_univ_three]
    · refine n0.neg.congr_deriv ?_
      simp only [zBend, Fin.sum_univ_three]
      simp
    · refine ((line l (y 1)).mul n1).neg.congr_deriv ?_
      simp only [Function.comp_apply, zBend, Fin.sum_univ_three]
      simp; ring

/-- The square of one point along a curve `ζ`, and its slope. -/
lemma square_line {ζ : ℝ → ℝ} {ζ1 t : ℝ} (d : HasDerivAt ζ ζ1 t) :
    HasDerivAt (fun t => (G (ζ t) - p) ^ 2) (2 * (pull p (ζ t) * ζ1)) t ∧ HasDerivAt (fun t => pull p (ζ t)) (brace p (ζ t) * ζ1) t := by
  have d1 := HasDerivAt.comp (h₂ := G) t (G_slope (ζ t)) d
  have d2 := HasDerivAt.comp (h₂ := g) t (g_slope (ζ t)) d
  refine ⟨((d1.sub_const p).pow 2).congr_deriv ?_, ((d1.sub_const p).mul d2).congr_deriv ?_⟩
  · simp only [Function.comp_apply, pull]; push_cast; ring
  · simp only [Function.comp_apply, brace]; ring

end One

/-! ## The sum of squares along a line -/

variable {ι : Type*} [Fintype ι]

/-- The sum of the squares of the points in `J`. With the points that the offset cannot reach in a cell, those with `s1 u i < 1`, this is the page's `S*`. -/
noncomputable def squaresOn (u w p : ι → ℝ) (k : ι) (J : Finset ι) (b l s : ℝ) : ℝ := ∑ i ∈ J, w i * (chance (u k) (u i) b l s - p i) ^ 2

/-- The slope of `S*` by `b`, `λ` or `s` (`j = 0, 1, 2`). -/
noncomputable def slopeAt (u w p : ι → ℝ) (k : ι) (J : Finset ι) (b l s : ℝ) (j : Fin 3) : ℝ :=
  2 * ∑ i ∈ J, w i * (pull (p i) (zAt (u k) (u i) b l s) * zSlope (u k) (u i) l s j)

/-- The matrix of second derivatives of `S*` by `b`, `λ` and `s`. -/
noncomputable def bendAt (u w p : ι → ℝ) (k : ι) (J : Finset ι) (b l s : ℝ) : Matrix (Fin 3) (Fin 3) ℝ := fun j j' =>
  2 * ∑ i ∈ J, w i * (brace (p i) (zAt (u k) (u i) b l s) * (zSlope (u k) (u i) l s j * zSlope (u k) (u i) l s j') +
    pull (p i) (zAt (u k) (u i) b l s) * zBend (u k) (u i) l s j j')

section Lines

variable {u w p : ι → ℝ} {k : ι} {J : Finset ι} {b l s : ℝ} {y : Fin 3 → ℝ}

lemma bend_symm (j j' : Fin 3) : bendAt u w p k J b l s j j' = bendAt u w p k J b l s j' j := by
  have e : ∀ i, zBend (u k) (u i) l s j j' = zBend (u k) (u i) l s j' j := fun i => by fin_cases j <;> fin_cases j' <;> rfl
  simp only [bendAt, e, mul_comm (zSlope _ _ _ _ j)]

/-- **The slopes are slopes, and the matrix is that of the second derivatives**: along every line through a point at which no square of `J` is that of a point that the
offset has reached, `S*` has the slope `Σ slope j · y j`, and the slope `j` has the slope `Σ bend j j' · y j'`. (With `y` one of the three unit steps: the derivatives by
`b`, by `λ` and by `s`.) -/
theorem slopes_and_bends {t : ℝ} (hv : (s + t * y 2) * u k < 1) (hu : ∀ i ∈ J, (s + t * y 2) * u i < 1) :
    HasDerivAt (fun t => squaresOn u w p k J (b + t * y 0) (l + t * y 1) (s + t * y 2))
        (∑ j, slopeAt u w p k J (b + t * y 0) (l + t * y 1) (s + t * y 2) j * y j) t ∧
      ∀ j, HasDerivAt (fun t => slopeAt u w p k J (b + t * y 0) (l + t * y 1) (s + t * y 2) j)
        (∑ j', bendAt u w p k J (b + t * y 0) (l + t * y 1) (s + t * y 2) j j' * y j') t := by
  constructor
  · have d : ∀ i ∈ J, HasDerivAt (fun t => w i * (chance (u k) (u i) (b + t * y 0) (l + t * y 1) (s + t * y 2) - p i) ^ 2)
        (w i * (2 * (pull (p i) (zAt (u k) (u i) (b + t * y 0) (l + t * y 1) (s + t * y 2)) * ∑ j, zSlope (u k) (u i) (l + t * y 1) (s + t * y 2) j * y j))) t :=
      fun i hi => by
        refine ((square_line (z_line hv (hu i hi)).1).1.const_mul (w i)).congr_of_eventuallyEq ?_
        have o : IsOpen {t : ℝ | (s + t * y 2) * u i < 1} := isOpen_lt (by fun_prop) continuous_const
        filter_upwards [o.mem_nhds (hu i hi)] with r hr
        rw [chance_in hr]; rfl
    refine (HasDerivAt.fun_sum d).congr_deriv ?_
    simp only [slopeAt, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
  · intro j
    have d : ∀ i ∈ J, HasDerivAt (fun t => w i * (pull (p i) (zAt (u k) (u i) (b + t * y 0) (l + t * y 1) (s + t * y 2)) * zSlope (u k) (u i) (l + t * y 1) (s + t * y 2) j))
        (w i * (brace (p i) (zAt (u k) (u i) (b + t * y 0) (l + t * y 1) (s + t * y 2)) * (∑ j', zSlope (u k) (u i) (l + t * y 1) (s + t * y 2) j' * y j') *
          zSlope (u k) (u i) (l + t * y 1) (s + t * y 2) j + pull (p i) (zAt (u k) (u i) (b + t * y 0) (l + t * y 1) (s + t * y 2)) *
          ∑ j', zBend (u k) (u i) (l + t * y 1) (s + t * y 2) j j' * y j')) t := fun i hi => by
      obtain ⟨z1, z2⟩ := z_line (b := b) (l := l) hv (hu i hi)
      exact ((square_line z1).2.mul (z2 j)).const_mul (w i)
    refine ((HasDerivAt.fun_sum d).const_mul 2).congr_deriv ?_
    simp only [bendAt, Finset.mul_sum, Finset.sum_mul, ← Finset.sum_add_distrib]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring

/-- **Theorem 41, part 1, the second derivative along a line**, as on the page. At the point `(b, l, s)` a step `(ḃ, λ̇, ṡ)` has `ż = ḃ - N λ̇ - λ N' ṡ` and
`z̈ = -2 N' λ̇ ṡ - λ N'' ṡ ^ 2`, and the second derivative of `S*` along it is `2 Σ w i {(g ^ 2 + (F - p) g (1 - exp z)) ż ^ 2 + (F - p) g z̈}`. -/
theorem second_derivative_along_a_line {db dl ds : ℝ} (hv : s * u k < 1) (hu : ∀ i ∈ J, s * u i < 1) :
    let z := fun i => b - l * N (u k) (u i) s
    let z1 := fun i => db - N (u k) (u i) s * dl - l * N1 (u k) (u i) s * ds
    let z2 := fun i => -2 * N1 (u k) (u i) s * dl * ds - l * N2 (u k) (u i) s * ds ^ 2
    ∃ S1 : ℝ → ℝ, (∀ᶠ t in 𝓝 0, HasDerivAt (fun t => squaresOn u w p k J (b + t * db) (l + t * dl) (s + t * ds)) (S1 t) t) ∧
      HasDerivAt S1 (2 * ∑ i ∈ J, w i * ((g (z i) ^ 2 + (G (z i) - p i) * g (z i) * (1 - exp (z i))) * z1 i ^ 2 + (G (z i) - p i) * g (z i) * z2 i)) 0 := by
  intro z z1 z2
  set y : Fin 3 → ℝ := ![db, dl, ds] with hy
  have e0 : y 0 = db := rfl
  have e1 : y 1 = dl := rfl
  have e2 : y 2 = ds := rfl
  refine ⟨fun t => ∑ j, slopeAt u w p k J (b + t * y 0) (l + t * y 1) (s + t * y 2) j * y j, ?_, ?_⟩
  · have o : ∀ c, s * c < 1 → ∀ᶠ t in 𝓝 (0 : ℝ), (s + t * ds) * c < 1 := fun c hc => by
      have o : IsOpen {t : ℝ | (s + t * ds) * c < 1} := isOpen_lt (by fun_prop) continuous_const
      exact o.mem_nhds (by simpa using hc)
    have all : ∀ᶠ t in 𝓝 (0 : ℝ), ∀ i ∈ J, (s + t * ds) * u i < 1 := (Filter.eventually_all_finset J).mpr fun i hi => o _ (hu i hi)
    filter_upwards [o _ hv, all] with t h1 h2
    exact (slopes_and_bends (y := y) h1 h2).1
  · have d : ∀ j, HasDerivAt (fun t => slopeAt u w p k J (b + t * y 0) (l + t * y 1) (s + t * y 2) j * y j) _ 0 := fun j =>
      ((slopes_and_bends (y := y) (t := 0) (by simpa using hv) (by simpa using hu)).2 j).mul_const (y j)
    refine (HasDerivAt.fun_sum fun j _ => d j).congr_deriv ?_
    simp only [zero_mul, add_zero, Fin.sum_univ_three, bendAt, Finset.mul_sum, Finset.sum_mul, ← Finset.sum_add_distrib, e0, e1, e2]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [zSlope, zBend, brace, pull, zAt, z, z1, z2, Matrix.cons_val, Matrix.of_apply]
    simp
    ring

end Lines

/-! ## Numbers that hold the second derivatives over a cell -/

/-- Two numbers between which another lies. -/
structure Range where
  lo : ℝ
  hi : ℝ

namespace Range

/-- `t` lies between the two. -/
def Has (r : Range) (t : ℝ) : Prop := r.lo ≤ t ∧ t ≤ r.hi

/-- From the values at two corners. -/
noncomputable def ends (a b : ℝ) : Range := ⟨min a b, max a b⟩

/-- The rule for a sum. -/
noncomputable def plus (r q : Range) : Range := ⟨r.lo + q.lo, r.hi + q.hi⟩

/-- The rule for a product: the least and the greatest of the four products of the ends. -/
noncomputable def times (r q : Range) : Range :=
  ⟨min (min (r.lo * q.lo) (r.lo * q.hi)) (min (r.hi * q.lo) (r.hi * q.hi)), max (max (r.lo * q.lo) (r.lo * q.hi)) (max (r.hi * q.lo) (r.hi * q.hi))⟩

/-- The rule for a square: 0 is the least if it lies between the ends. -/
noncomputable def sq (r : Range) : Range := ⟨if r.lo ≤ 0 ∧ 0 ≤ r.hi then 0 else min (r.lo ^ 2) (r.hi ^ 2), max (r.lo ^ 2) (r.hi ^ 2)⟩

/-- The rule for `-t`. -/
noncomputable def neg (r : Range) : Range := ⟨-r.hi, -r.lo⟩

/-- The rule for `2 Σ w i t i` over the points in `J`. -/
noncomputable def sumOf {ι : Type*} (J : Finset ι) (w : ι → ℝ) (r : ι → Range) : Range := ⟨2 * ∑ i ∈ J, w i * (r i).lo, 2 * ∑ i ∈ J, w i * (r i).hi⟩

variable {r q : Range} {t t' a b : ℝ}

lemma has_ends (h : t ∈ uIcc a b) : (ends a b).Has t := ⟨h.1, h.2⟩

lemma plus_holds (h : r.Has t) (h' : q.Has t') : (r.plus q).Has (t + t') := ⟨add_le_add h.1 h'.1, add_le_add h.2 h'.2⟩

lemma neg_holds (h : r.Has t) : r.neg.Has (-t) := ⟨neg_le_neg h.2, neg_le_neg h.1⟩

lemma product_between (h : r.Has t) (c : ℝ) : min (r.lo * c) (r.hi * c) ≤ t * c ∧ t * c ≤ max (r.lo * c) (r.hi * c) := by
  rcases le_total 0 c with k | k
  · exact ⟨(min_le_left _ _).trans (mul_le_mul_of_nonneg_right h.1 k), (mul_le_mul_of_nonneg_right h.2 k).trans (le_max_right _ _)⟩
  · exact ⟨(min_le_right _ _).trans (mul_le_mul_of_nonpos_right h.2 k), (mul_le_mul_of_nonpos_right h.1 k).trans (le_max_left _ _)⟩

lemma times_holds (h : r.Has t) (h' : q.Has t') : (r.times q).Has (t * t') := by
  obtain ⟨l1, l2⟩ := product_between h t'
  have c : ∀ e : ℝ, min (e * q.lo) (e * q.hi) ≤ e * t' ∧ e * t' ≤ max (e * q.lo) (e * q.hi) := fun e => by
    have := product_between h' e
    rwa [mul_comm q.lo, mul_comm q.hi, mul_comm t'] at this
  exact ⟨(min_le_min (c r.lo).1 (c r.hi).1).trans l1, l2.trans (max_le_max (c r.lo).2 (c r.hi).2)⟩

lemma sq_holds (h : r.Has t) : r.sq.Has (t ^ 2) := by
  obtain ⟨h1, h2⟩ := h
  refine ⟨?_, ?_⟩
  · simp only [Range.sq]
    split_ifs with c
    · exact sq_nonneg t
    · rcases not_and_or.mp c with k | k
      · exact (min_le_left _ _).trans (by nlinarith [not_le.mp k])
      · exact (min_le_right _ _).trans (by nlinarith [not_le.mp k])
  · simp only [Range.sq]
    rcases le_total 0 t with k | k
    · exact le_max_of_le_right (by nlinarith)
    · exact le_max_of_le_left (by nlinarith)

lemma sumOf_holds {ι : Type*} {J : Finset ι} {w : ι → ℝ} (hw : ∀ i, 0 < w i) {r : ι → Range} {t : ι → ℝ} (h : ∀ i ∈ J, (r i).Has (t i)) :
    (Range.sumOf J w r).Has (2 * ∑ i ∈ J, w i * t i) :=
  ⟨mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (h i hi).1 (hw i).le) two_pos.le,
    mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (h i hi).2 (hw i).le) two_pos.le⟩

/-- The largest size of a number in the range. -/
noncomputable def size (r : Range) : ℝ := max |r.lo| |r.hi|

lemma size_holds (h : r.Has t) : |t| ≤ r.size := abs_le_max_abs_abs h.1 h.2

end Range

/-- The upper end of `λ` over a cell, as a number. (Of use where it is not infinite.) -/
noncomputable def Cell.top (C : Cell) : ℝ := C.l1.untopD 0

/-- The range of `z = b - λ N` over a cell, from its values at two corners: `(b0, l1, s1)` and `(b1, l0, s0)` for `u > v`, and `(b0, l0, s0)` and `(b1, l1, s1)` else. -/
noncomputable def zRange (v u : ℝ) (C : Cell) : Range :=
  if v < u then ⟨zAt v u C.b0 C.top C.s1, zAt v u C.b1 C.l0 C.s0⟩ else ⟨zAt v u C.b0 C.l0 C.s0, zAt v u C.b1 C.top C.s1⟩

/-- The range of `g z`, which rises up to `z = 0`, where it is `exp (-1)`, and falls from there. -/
noncomputable def gRange (r : Range) : Range := ⟨min (g r.lo) (g r.hi), if r.lo ≤ 0 ∧ 0 ≤ r.hi then exp (-1) else max (g r.lo) (g r.hi)⟩

/-- The range of `F - p = G z - p`. -/
noncomputable def offRange (p : ℝ) (r : Range) : Range := ⟨G r.lo - p, G r.hi - p⟩

/-- The range of `(F - p) g`. -/
noncomputable def pullRange (p : ℝ) (r : Range) : Range := (offRange p r).times (gRange r)

/-- The range of `g ^ 2 + (F - p) g (1 - exp z)`. -/
noncomputable def braceRange (p : ℝ) (r : Range) : Range := (gRange r).sq.plus ((pullRange p r).times ⟨1 - exp r.hi, 1 - exp r.lo⟩)

/-- The ranges of the slopes `1`, `-N` and `-λ N'` of `z`. -/
noncomputable def zSlopeRange (v u : ℝ) (C : Cell) : Fin 3 → Range :=
  ![⟨1, 1⟩, (Range.ends (N v u C.s0) (N v u C.s1)).neg, (Range.ends (C.l0 * N1 v u C.s0) (C.top * N1 v u C.s1)).neg]

/-- The ranges of its second derivatives `0`, `-N'` and `-λ N''`. -/
noncomputable def zBendRange (v u : ℝ) (C : Cell) : Matrix (Fin 3) (Fin 3) Range :=
  !![⟨0, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩; ⟨0, 0⟩, ⟨0, 0⟩, (Range.ends (N1 v u C.s0) (N1 v u C.s1)).neg;
    ⟨0, 0⟩, (Range.ends (N1 v u C.s0) (N1 v u C.s1)).neg, (Range.ends (C.l0 * N2 v u C.s0) (C.top * N2 v u C.s1)).neg]

/-- The range of an entry of the matrix of second derivatives of `S*`. -/
noncomputable def bendRange (u w p : ι → ℝ) (k : ι) (J : Finset ι) (C : Cell) (j j' : Fin 3) : Range :=
  Range.sumOf J w fun i =>
    ((braceRange (p i) (zRange (u k) (u i) C)).times
      (if j = j' then (zSlopeRange (u k) (u i) C j).sq else (zSlopeRange (u k) (u i) C j).times (zSlopeRange (u k) (u i) C j'))).plus
    ((pullRange (p i) (zRange (u k) (u i) C)).times (zBendRange (u k) (u i) C j j'))

section Ranges

variable {v b l s z : ℝ} {C : Cell} {r : Range}

lemma Cell.top_eq (hL : C.l1 ≠ ⊤) : C.l1 = (C.top : WithTop ℝ) := by
  rcases h : C.l1 with _ | L
  · exact absurd h hL
  · rw [Cell.top, h]; rfl

lemma g_has (h : r.Has z) : (gRange r).Has (g z) := by
  have up : MonotoneOn g (Iic 0) := monotoneOn_of_deriv_nonneg (convex_Iic 0) (fun z _ => (g_slope z).continuousAt.continuousWithinAt)
    (fun z _ => (g_slope z).differentiableAt.differentiableWithinAt) fun z hz => by
      rw [interior_Iic] at hz
      rw [(g_slope z).deriv]; exact mul_nonneg (g_pos z).le (sub_nonneg.mpr (exp_le_one_iff.mpr (le_of_lt hz)))
  have down : AntitoneOn g (Ici 0) := antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun z _ => (g_slope z).continuousAt.continuousWithinAt)
    (fun z _ => (g_slope z).differentiableAt.differentiableWithinAt) fun z hz => by
      rw [interior_Ici] at hz
      rw [(g_slope z).deriv]; exact mul_nonpos_of_nonneg_of_nonpos (g_pos z).le (sub_nonpos.mpr (one_le_exp (le_of_lt hz)))
  obtain ⟨h1, h2⟩ := h
  refine ⟨?_, ?_⟩
  · rcases le_total z 0 with k | k
    · exact (min_le_left _ _).trans (up (h1.trans k) k h1)
    · exact (min_le_right _ _).trans (down k (k.trans h2) h2)
  · simp only [gRange]
    split_ifs with c
    · rw [g, exp_le_exp]; linarith [add_one_le_exp z]
    · rcases not_and_or.mp c with k | k
      · have k := (not_le.mp k).le
        exact le_max_of_le_left (down k (k.trans h1) h1)
      · have k := (not_le.mp k).le
        exact le_max_of_le_right (up (h2.trans k) k h2)

lemma pull_has (h : r.Has z) (p : ℝ) : (pullRange p r).Has (pull p z) :=
  Range.times_holds ⟨sub_le_sub_right (G_mono.monotone h.1) _, sub_le_sub_right (G_mono.monotone h.2) _⟩ (g_has h)

lemma brace_has (h : r.Has z) (p : ℝ) : (braceRange p r).Has (brace p z) :=
  Range.plus_holds (Range.sq_holds (g_has h)) (Range.times_holds (pull_has h p) ⟨sub_le_sub_left (exp_le_exp.mpr h.2) _, sub_le_sub_left (exp_le_exp.mpr h.1) _⟩)

/-- What is used of a cell with finite sides, and of a point that the offset does not reach in it. -/
lemma factors_has (hC : C.InBox) (hL : C.l1 ≠ ⊤) {u : ℝ} (hv : 0 ≤ v) (hv1 : v < 1) (hu : 0 ≤ u) (hu1 : C.s1 * u < 1) (h : C.Has b l s) :
    (zRange v u C).Has (zAt v u b l s) ∧ (∀ j, (zSlopeRange v u C j).Has (zSlope v u l s j)) ∧ ∀ j j', (zBendRange v u C j j').Has (zBend v u l s j j') := by
  obtain ⟨⟨b0, b1⟩, ⟨l0, l1⟩, s0, s1⟩ := h
  rw [C.top_eq hL] at l1
  have l1 := WithTop.coe_le_coe.mp l1
  have l0' := hC.l0.trans l0
  have t0 := hC.s0.trans s0
  have v1 : C.s1 * v < 1 := (mul_le_of_le_one_left hv hC.s1).trans_lt hv1
  -- the three integrals go one way, and the same way with `λ` before them
  have main : ∀ M : ℝ → ℝ → ℝ → ℝ, (∀ v u s, M v u s = -M u v s) → (∀ v s, M v v s = 0) →
      (∀ {v u s r : ℝ}, 0 ≤ v → v < u → s < r → r * u < 1 → 0 < M v u s ∧ M v u s < M v u r) →
      M v u s ∈ uIcc (M v u C.s0) (M v u C.s1) ∧ l * M v u s ∈ uIcc (C.l0 * M v u C.s0) (C.top * M v u C.s1) ∧
        (v < u → C.l0 * M v u C.s0 ≤ l * M v u s ∧ l * M v u s ≤ C.top * M v u C.s1) ∧
        (¬v < u → l * M v u s ≤ C.l0 * M v u C.s0 ∧ C.top * M v u C.s1 ≤ l * M v u s) := by
    intro M turn same rise
    have key : ∀ {v u : ℝ}, 0 ≤ v → v < u → C.s1 * u < 1 → (M v u C.s0 ≤ M v u s ∧ M v u s ≤ M v u C.s1) ∧
        C.l0 * M v u C.s0 ≤ l * M v u s ∧ l * M v u s ≤ C.top * M v u C.s1 := fun {v u} hv h hu => by
      have u0 := hv.trans_lt h
      have hs : s * u < 1 := (mul_le_mul_of_nonneg_right s1 u0.le).trans_lt hu
      have m : ∀ {s r : ℝ}, s ≤ r → r * u < 1 → 0 < M v u s ∧ M v u s ≤ M v u r := fun {s r} hsr hr => by
        rcases hsr.eq_or_lt with rfl | hsr
        · have hr' : (s - 1) * u < 1 := by nlinarith
          have := rise hv h (sub_one_lt s) hr
          exact ⟨this.1.trans this.2, le_rfl⟩
        · exact ⟨(rise hv h hsr hr).1, (rise hv h hsr hr).2.le⟩
      obtain ⟨m0, m1⟩ := m s0 hs
      obtain ⟨m2, m3⟩ := m s1 hu
      exact ⟨⟨m1, m3⟩, mul_le_mul l0 m1 m0.le l0', mul_le_mul l1 m3 m2.le (l0'.trans l1)⟩
    rcases lt_trichotomy v u with k | rfl | k
    · obtain ⟨⟨a1, a2⟩, a3, a4⟩ := key hv k hu1
      exact ⟨mem_uIcc_of_le a1 a2, mem_uIcc_of_le a3 a4, fun _ => ⟨a3, a4⟩, fun n => absurd k n⟩
    · simp [same]
    · obtain ⟨⟨a1, a2⟩, a3, a4⟩ := key hu k v1
      rw [turn v u s, turn v u C.s0, turn v u C.s1]
      simp only [mul_neg]
      exact ⟨mem_uIcc_of_ge (neg_le_neg a2) (neg_le_neg a1), mem_uIcc_of_ge (neg_le_neg a4) (neg_le_neg a3), fun n => absurd n k.not_gt, fun _ => ⟨neg_le_neg a3, neg_le_neg a4⟩⟩
  obtain ⟨n1, -, n3, n4⟩ := main N (fun _ _ _ => N_turned) (fun _ _ => N_same) fun hv h hs hr => (N_rises hv h hs hr).1
  obtain ⟨m1, m2, -, -⟩ := main N1 (fun _ _ _ => N1_turned) (fun _ _ => N1_same) fun hv h hs hr => (N_rises hv h hs hr).2.1
  obtain ⟨-, k2, -, -⟩ := main N2 (fun _ _ _ => N2_turned) (fun _ _ => N2_same) fun hv h hs hr => (N_rises hv h hs hr).2.2
  have zero : Range.Has ⟨0, 0⟩ 0 := ⟨le_rfl, le_rfl⟩
  refine ⟨?_, fun j => ?_, fun j j' => ?_⟩
  · rw [zRange]
    split_ifs with c
    · exact ⟨sub_le_sub b0 (n3 c).2, sub_le_sub b1 (n3 c).1⟩
    · exact ⟨sub_le_sub b0 (n4 c).1, sub_le_sub b1 (n4 c).2⟩
  · fin_cases j
    exacts [⟨le_rfl, le_rfl⟩, Range.neg_holds (Range.has_ends n1), Range.neg_holds (Range.has_ends m2)]
  · fin_cases j <;> fin_cases j'
    exacts [zero, zero, zero, zero, zero, Range.neg_holds (Range.has_ends m1), zero, Range.neg_holds (Range.has_ends m1), Range.neg_holds (Range.has_ends k2)]

variable {u w p : ι → ℝ} {k : ι} {J : Finset ι}

/-- **Theorem 41, part 1, the numbers**: over a cell with finite sides each entry of the matrix of second derivatives of `S*` lies between the two numbers of
`bendRange`, which are got from the values of `z`, `N`, `λ N'`, `N'` and `λ N''` at two corners. (`J` are points that the offset does not reach in the cell.) -/
theorem bends_between (h : Shares u w p k) (hC : C.InBox) (hL : C.l1 ≠ ⊤) (hJ : ∀ i ∈ J, C.s1 * u i < 1) (hq : C.Has b l s) (j j' : Fin 3) :
    (bendRange u w p k J C j j').Has (bendAt u w p k J b l s j j') := by
  refine Range.sumOf_holds h.weight fun i hi => ?_
  obtain ⟨f1, f2, f3⟩ := factors_has hC hL (h.nonneg k) h.pivot (h.nonneg i) (hJ i hi) hq
  refine Range.plus_holds (Range.times_holds (brace_has f1 _) ?_) (Range.times_holds (pull_has f1 _) (f3 j j'))
  split_ifs with c
  · subst c
    rw [← pow_two]; exact Range.sq_holds (f2 j)
  · exact Range.times_holds (f2 j) (f2 j')

end Ranges

/-! ## The parabola below -/

/-- The middle of a cell. -/
noncomputable def Cell.mid (C : Cell) : Fin 3 → ℝ := ![(C.b0 + C.b1) / 2, (C.l0 + C.top) / 2, (C.s0 + C.s1) / 2]

/-- The halves of its sides. -/
noncomputable def Cell.half (C : Cell) : Fin 3 → ℝ := ![(C.b1 - C.b0) / 2, (C.top - C.l0) / 2, (C.s1 - C.s0) / 2]

/-- The points that the offset does not reach in the cell: `s1 u i < 1`. -/
noncomputable def free (u : ι → ℝ) (C : Cell) : Finset ι := Finset.univ.filter fun i => C.s1 * u i < 1

/-- The others: `s1 u i ≥ 1`. -/
noncomputable def cut (u : ι → ℝ) (C : Cell) : Finset ι := Finset.univ.filter fun i => ¬C.s1 * u i < 1

/-- `T = M - diag (Σ D j l)` and `μ` on its diagonal. -/
noncomputable def lowered (M D : Matrix (Fin 3) (Fin 3) ℝ) (μ : ℝ) : Matrix (Fin 3) (Fin 3) ℝ := M - diagonal (fun j => ∑ l, D j l) + μ • 1

/-- The lowest that the tangent at `e` of the parabola `a + q · y + y · T y / 2` gives over `[-1, 1] ^ 3`, less `3 μ / 2`:
`a + q · e + e · T e / 2 - Σ (|r j| + r j e j) - 3 μ / 2` with `r = q + T e`. -/
noncomputable def parabolaFloor (a : ℝ) (q : Fin 3 → ℝ) (T : Matrix (Fin 3) (Fin 3) ℝ) (μ : ℝ) (e : Fin 3 → ℝ) : ℝ :=
  a + q ⬝ᵥ e + 1 / 2 * (e ⬝ᵥ (T *ᵥ e)) - ∑ j, (|(q + T *ᵥ e) j| + (q + T *ᵥ e) j * e j) - 3 / 2 * μ

section Parabola

variable {u w p : ι → ℝ} {k : ι} {b l s : ℝ} {C : Cell}

lemma mem_free {i : ι} : i ∈ free u C ↔ C.s1 * u i < 1 := by simp [free]
lemma mem_cut {i : ι} : i ∈ cut u C ↔ 1 ≤ C.s1 * u i := by simp [cut]

/-- The sum of squares is that of the points the offset can reach in the cell, and `S*`. -/
lemma squares_split : squaresAt u w p k b l s = squaresOn u w p k (cut u C) b l s + squaresOn u w p k (free u C) b l s := by
  rw [add_comm]; exact (Finset.sum_filter_add_sum_filter_not _ _ _).symm

/-- For a real matrix "no eigenvalue below 0" and `PosSemidef` are the same. -/
theorem no_eigenvalue_below_zero {T : Matrix (Fin 3) (Fin 3) ℝ} (hT : T.IsHermitian) : T.PosSemidef ↔ ∀ j, 0 ≤ hT.eigenvalues j :=
  hT.posSemidef_iff_eigenvalues_nonneg

lemma pair_low {h D D' : ℝ} (a b : ℝ) (h1 : |h| ≤ D) (h2 : |h| ≤ D') : -(D * a ^ 2 + D' * b ^ 2) ≤ 2 * h * (a * b) := by
  have k1 := mul_le_mul_of_nonneg_right h1 (sq_nonneg a)
  have k2 := mul_le_mul_of_nonneg_right h2 (sq_nonneg b)
  have k3 := neg_abs_le (h * (a * b))
  rw [abs_mul, abs_mul] at k3
  have k4 := mul_nonneg (abs_nonneg h) (sq_nonneg (|a| - |b|))
  rw [sub_sq, sq_abs, sq_abs] at k4
  linarith

/-- A matrix whose entries are within `D` of those of `M` is at least `T = M - diag (Σ D)`. -/
lemma above_lowered {H M D : Matrix (Fin 3) (Fin 3) ℝ} (hH : ∀ j j', H j j' = H j' j) (hM : ∀ j j', M j j' = M j' j) (h : ∀ j j', |H j j' - M j j'| ≤ D j j') (μ : ℝ)
    (y : Fin 3 → ℝ) : y ⬝ᵥ (lowered M D μ *ᵥ y) - μ * (y 0 ^ 2 + y 1 ^ 2 + y 2 ^ 2) ≤ ∑ j, ∑ j', H j j' * y j * y j' := by
  have s : ∀ j j', |H j j' - M j j'| ≤ D j' j := fun j j' => by rw [hH, hM]; exact h j' j
  have p01 := pair_low (y 0) (y 1) (h 0 1) (s 0 1)
  have p02 := pair_low (y 0) (y 2) (h 0 2) (s 0 2)
  have p12 := pair_low (y 1) (y 2) (h 1 2) (s 1 2)
  have d : ∀ j, -(D j j * y j ^ 2) ≤ (H j j - M j j) * y j ^ 2 := fun j => by
    have := mul_le_mul_of_nonneg_right (abs_le.mp (h j j)).1 (sq_nonneg (y j)); linarith
  have d0 := d 0; have d1 := d 1; have d2 := d 2
  have e : y ⬝ᵥ (lowered M D μ *ᵥ y) = ∑ j, ∑ j', M j j' * y j * y j' - ∑ j, (∑ l, D j l) * y j ^ 2 + μ * (y 0 ^ 2 + y 1 ^ 2 + y 2 ^ 2) := by
    simp only [lowered, dotProduct, mulVec, Fin.sum_univ_three, Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, diagonal_apply, smul_eq_mul]
    simp; ring
  rw [e]
  simp only [Fin.sum_univ_three]
  rw [hH 1 0, hH 2 0, hH 2 1, hM 1 0, hM 2 0, hM 2 1]
  linarith

/-- The tangent at `e` of a parabola that opens up, over `[-1, 1] ^ 3`. -/
lemma tangent_low {a μ : ℝ} {q e y : Fin 3 → ℝ} {T : Matrix (Fin 3) (Fin 3) ℝ} (hT : T.PosSemidef) (hy : ∀ j, |y j| ≤ 1) :
    parabolaFloor a q T μ e ≤ a + q ⬝ᵥ y + 1 / 2 * (y ⬝ᵥ (T *ᵥ y)) - 3 / 2 * μ := by
  have t : ∀ j j', T j j' = T j' j := fun j j' => by simpa using hT.1.apply j' j
  have n := hT.dotProduct_mulVec_nonneg (y - e)
  have r : ∀ j, -|(q + T *ᵥ e) j| ≤ (q + T *ᵥ e) j * y j := fun j => by
    have k := neg_abs_le ((q + T *ᵥ e) j * y j)
    rw [abs_mul] at k
    have := mul_le_mul_of_nonneg_left (hy j) (abs_nonneg ((q + T *ᵥ e) j))
    linarith
  have r0 := r 0; have r1 := r 1; have r2 := r 2
  rw [parabolaFloor]
  generalize hc : (fun j => |(q + T *ᵥ e) j|) = c at *
  have c' : ∀ j, |(q + T *ᵥ e) j| = c j := fun j => by rw [← hc]
  simp only [c'] at r0 r1 r2 ⊢
  simp only [dotProduct, mulVec, Fin.sum_univ_three, Pi.add_apply, Pi.sub_apply, star_trivial] at n r0 r1 r2 ⊢
  rw [t 1 0, t 2 0, t 2 1] at *
  linarith

/-- **Theorem 41, part 2.** A cell with finite sides and the middle `c`, each side measured from `c` in halves of it. `q` are the slopes of `S*` at `c`, the entries of
the matrix of second derivatives are within `D` of `M` over the cell, and `T = M - diag (Σ D j l)` with `μ` on its diagonal (`lowered M D μ`) has no eigenvalue below 0.
Then over the cell `S` is at least `R + S* c + q · e + e · T e / 2 - Σ (|r j| + r j e j) - 3 μ / 2`, with `r = q + T e` and `R` the sum by corners over the other points.
(This holds for every `e`. That of the page is in `[-1, 1] ^ 3`.) -/
theorem parabola_below (h : Shares u w p k) (hC : C.InBox) (hL : C.l1 ≠ ⊤) {M D : Matrix (Fin 3) (Fin 3) ℝ} {μ : ℝ} (hμ : 0 ≤ μ)
    (hM : ∀ b l s, C.Has b l s → ∀ j j', |C.half j * C.half j' * bendAt u w p k (free u C) b l s j j' - M j j'| ≤ D j j') (hT : (lowered M D μ).PosSemidef)
    (e : Fin 3 → ℝ) (hq : C.Has b l s) :
    cornerSum u w p k C (cut u C) + parabolaFloor (squaresOn u w p k (free u C) (C.mid 0) (C.mid 1) (C.mid 2))
      (fun j => C.half j * slopeAt u w p k (free u C) (C.mid 0) (C.mid 1) (C.mid 2) j) (lowered M D μ) μ e ≤ squaresAt u w p k b l s := by
  rw [squares_split (C := C)]
  refine add_le_add (corners_bound_part h hC hq _) ?_
  obtain ⟨⟨b0, b1⟩, ⟨l0, l1⟩, s0, s1⟩ := hq
  rw [C.top_eq hL] at l1
  have l1 := WithTop.coe_le_coe.mp l1
  set m := C.mid with hm
  have m0 : m 0 = (C.b0 + C.b1) / 2 := rfl
  have m1 : m 1 = (C.l0 + C.top) / 2 := rfl
  have m2 : m 2 = (C.s0 + C.s1) / 2 := rfl
  have h0 : C.half 0 = (C.b1 - C.b0) / 2 := rfl
  have h1 : C.half 1 = (C.top - C.l0) / 2 := rfl
  have h2 : C.half 2 = (C.s1 - C.s0) / 2 := rfl
  -- the point, in halves of the sides
  have part : ∀ {d a : ℝ}, |a| ≤ d → ∃ y, |y| ≤ 1 ∧ a = d * y := fun {d a} hd => by
    rcases ((abs_nonneg a).trans hd).eq_or_lt with k | k
    · exact ⟨0, by simp, by rw [← k] at hd; rw [abs_nonpos_iff.mp hd, ← k, zero_mul]⟩
    · exact ⟨a / d, by rw [abs_div, abs_of_pos k]; exact (div_le_one k).mpr hd, by field_simp⟩
  obtain ⟨y0, k0, a0⟩ := part (d := C.half 0) (a := b - m 0) (by rw [h0, m0, abs_le]; constructor <;> linarith)
  obtain ⟨y1, k1, a1⟩ := part (d := C.half 1) (a := l - m 1) (by rw [h1, m1, abs_le]; constructor <;> linarith)
  obtain ⟨y2, k2, a2⟩ := part (d := C.half 2) (a := s - m 2) (by rw [h2, m2, abs_le]; constructor <;> linarith)
  set y : Fin 3 → ℝ := ![y0, y1, y2] with hy
  have hy1 : ∀ j, |y j| ≤ 1 := fun j => by fin_cases j; exacts [k0, k1, k2]
  set z : Fin 3 → ℝ := fun j => C.half j * y j with hz
  have z0 : z 0 = b - m 0 := a0.symm
  have z1 : z 1 = l - m 1 := a1.symm
  have z2 : z 2 = s - m 2 := a2.symm
  have inside : ∀ t ∈ Icc (0 : ℝ) 1, C.Has (m 0 + t * z 0) (m 1 + t * z 1) (m 2 + t * z 2) := fun t ht => by
    have cv : ∀ {lo hi c x : ℝ}, c ∈ Icc lo hi → x ∈ Icc lo hi → c + t * (x - c) ∈ Icc lo hi := fun {lo hi c x} hc hx => by
      have := (convex_Icc lo hi).add_smul_sub_mem hc hx ht
      simpa using this
    have j0 := cv (lo := C.b0) (hi := C.b1) (c := m 0) (x := b) ⟨by rw [m0]; linarith, by rw [m0]; linarith⟩ ⟨b0, b1⟩
    have j1 := cv (lo := C.l0) (hi := C.top) (c := m 1) (x := l) ⟨by rw [m1]; linarith, by rw [m1]; linarith⟩ ⟨l0, l1⟩
    have j2 := cv (lo := C.s0) (hi := C.s1) (c := m 2) (x := s) ⟨by rw [m2]; linarith, by rw [m2]; linarith⟩ ⟨s0, s1⟩
    rw [z0, z1, z2]
    exact ⟨j0, ⟨j1.1, by rw [C.top_eq hL]; exact WithTop.coe_le_coe.mpr j1.2⟩, j2⟩
  have ok : ∀ t ∈ Icc (0 : ℝ) 1, (m 2 + t * z 2) * u k < 1 ∧ ∀ i ∈ free u C, (m 2 + t * z 2) * u i < 1 := fun t ht => by
    have i2 := (inside t ht).2.2.2
    exact ⟨(mul_le_of_le_one_left (h.nonneg k) (i2.trans hC.s1)).trans_lt h.pivot, fun i hi => (mul_le_mul_of_nonneg_right i2 (h.nonneg i)).trans_lt (mem_free.mp hi)⟩
  set S := fun t => squaresOn u w p k (free u C) (m 0 + t * z 0) (m 1 + t * z 1) (m 2 + t * z 2) with hS
  set S1 := fun t => ∑ j, slopeAt u w p k (free u C) (m 0 + t * z 0) (m 1 + t * z 1) (m 2 + t * z 2) j * z j with hS1
  set S2 := fun t => ∑ j, (∑ j', bendAt u w p k (free u C) (m 0 + t * z 0) (m 1 + t * z 1) (m 2 + t * z 2) j j' * z j') * z j with hS2
  have d1 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt S (S1 t) t := fun t ht => (slopes_and_bends (ok t ht).1 (ok t ht).2).1
  have d2 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt S1 (S2 t) t := fun t ht =>
    HasDerivAt.fun_sum fun j _ => ((slopes_and_bends (ok t ht).1 (ok t ht).2).2 j).mul_const (z j)
  have sym : ∀ j j', M j j' = M j' j := fun j j' => by
    have a := hT.1.apply j' j
    rcases eq_or_ne j j' with rfl | n
    · rfl
    · simpa [lowered, diagonal_apply, one_apply, n, n.symm] using a
  have y3 : y 0 ^ 2 + y 1 ^ 2 + y 2 ^ 2 ≤ 3 := by
    have o : ∀ j, y j ^ 2 ≤ 1 := fun j => (sq_le_one_iff_abs_le_one _).mpr (hy1 j)
    linarith [o 0, o 1, o 2]
  have low : ∀ t ∈ Icc (0 : ℝ) 1, y ⬝ᵥ (lowered M D μ *ᵥ y) - 3 * μ ≤ S2 t := fun t ht => by
    have a := above_lowered (H := fun j j' => C.half j * C.half j' * bendAt u w p k (free u C) (m 0 + t * z 0) (m 1 + t * z 1) (m 2 + t * z 2) j j')
      (fun j j' => by rw [bend_symm]; ring) sym (hM _ _ _ (inside t ht)) μ y
    have e2 : S2 t = ∑ j, ∑ j', C.half j * C.half j' * bendAt u w p k (free u C) (m 0 + t * z 0) (m 1 + t * z 1) (m 2 + t * z 2) j j' * y j * y j' := by
      simp only [hS2, hz, Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun j' _ => by ring
    rw [e2]
    have := mul_le_mul_of_nonneg_left y3 hμ
    linarith
  have key := MeasureWindowCells.line_low d1 d2 low
  have t := tangent_low (a := squaresOn u w p k (free u C) (m 0) (m 1) (m 2)) (μ := μ) (q := fun j => C.half j * slopeAt u w p k (free u C) (m 0) (m 1) (m 2) j)
    (e := e) hT hy1
  refine t.trans ?_
  have e0 : S 0 = squaresOn u w p k (free u C) (m 0) (m 1) (m 2) := by simp only [hS, zero_mul, add_zero]
  have e1 : S 1 = squaresOn u w p k (free u C) b l s := by simp only [hS, one_mul, z0, z1, z2, add_sub_cancel]
  have e2 : S1 0 = (fun j => C.half j * slopeAt u w p k (free u C) (m 0) (m 1) (m 2) j) ⬝ᵥ y := by
    simp only [hS1, zero_mul, add_zero, dotProduct, hz]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [e0, e1, e2] at key
  linarith

/-- `M`, from the numbers of `bendRange`: the middle of each range, for a cell measured in halves of its sides. -/
noncomputable def bendMid (u w p : ι → ℝ) (k : ι) (C : Cell) : Matrix (Fin 3) (Fin 3) ℝ := fun j j' =>
  C.half j * C.half j' * (((bendRange u w p k (free u C) C j j').lo + (bendRange u w p k (free u C) C j j').hi) / 2)

/-- And `D`: half the width of each. -/
noncomputable def bendWidth (u w p : ι → ℝ) (k : ι) (C : Cell) : Matrix (Fin 3) (Fin 3) ℝ := fun j j' =>
  C.half j * C.half j' * (((bendRange u w p k (free u C) C j j').hi - (bendRange u w p k (free u C) C j j').lo) / 2)

lemma half_nonneg (hL : C.l1 ≠ ⊤) (hq : C.Has b l s) (j : Fin 3) : 0 ≤ C.half j := by
  obtain ⟨⟨b0, b1⟩, ⟨l0, l1⟩, s0, s1⟩ := hq
  rw [C.top_eq hL] at l1
  have l1 := WithTop.coe_le_coe.mp l1
  have e0 : 0 ≤ (C.b1 - C.b0) / 2 := by linarith
  have e1 : 0 ≤ (C.top - C.l0) / 2 := by linarith
  have e2 : 0 ≤ (C.s1 - C.s0) / 2 := by linarith
  fin_cases j
  exacts [e0, e1, e2]

/-- **Theorem 41, both parts**: with the `M` and `D` of the numbers of part 1. What is left to know is that `T` with `μ` on its diagonal has no eigenvalue below 0. -/
theorem parabola_by_numbers (h : Shares u w p k) (hC : C.InBox) (hL : C.l1 ≠ ⊤) {μ : ℝ} (hμ : 0 ≤ μ)
    (hT : (lowered (bendMid u w p k C) (bendWidth u w p k C) μ).PosSemidef) (e : Fin 3 → ℝ) (hq : C.Has b l s) :
    cornerSum u w p k C (cut u C) + parabolaFloor (squaresOn u w p k (free u C) (C.mid 0) (C.mid 1) (C.mid 2))
      (fun j => C.half j * slopeAt u w p k (free u C) (C.mid 0) (C.mid 1) (C.mid 2) j) (lowered (bendMid u w p k C) (bendWidth u w p k C) μ) μ e ≤
      squaresAt u w p k b l s := by
  refine parabola_below h hC hL hμ (fun b l s hq j j' => ?_) hT e hq
  obtain ⟨n1, n2⟩ := bends_between h hC hL (fun i hi => mem_free.mp hi) hq j j'
  have d := mul_nonneg (half_nonneg hL hq j) (half_nonneg hL hq j')
  rw [bendMid, bendWidth, ← mul_sub, abs_mul, abs_of_nonneg d]
  refine mul_le_mul_of_nonneg_left (abs_le.mpr ⟨?_, ?_⟩) d <;> linarith

lemma Range.times_comm (r q : Range) : r.times q = q.times r := by
  simp only [Range.times, mul_comm q.lo, mul_comm q.hi]
  rw [min_min_min_comm, max_max_max_comm]

lemma bendRange_symm (J : Finset ι) (j j' : Fin 3) : bendRange u w p k J C j j' = bendRange u w p k J C j' j := by
  have e : ∀ i, zBendRange (u k) (u i) C j j' = zBendRange (u k) (u i) C j' j := fun i => by fin_cases j <;> fin_cases j' <;> rfl
  rcases eq_or_ne j j' with rfl | n
  · rfl
  · simp only [bendRange, e, n, n.symm, ite_false, Range.times_comm (zSlopeRange _ _ _ j)]

/-- **There always is such a `μ`**, so that the bound of part 2 can be worked out for every cell with finite sides. -/
theorem some_mu (u w p : ι → ℝ) (k : ι) (C : Cell) : ∃ μ, 0 ≤ μ ∧ (lowered (bendMid u w p k C) (bendWidth u w p k C) μ).PosSemidef := by
  set T := bendMid u w p k C - diagonal (fun j => ∑ l, bendWidth u w p k C j l) with hT
  have sym : ∀ j j', T j j' = T j' j := fun j j' => by
    rcases eq_or_ne j j' with rfl | n
    · rfl
    · simp only [hT, Matrix.sub_apply, diagonal_apply, n, n.symm, ite_false, bendMid]
      rw [bendRange_symm, mul_comm (C.half j)]
  refine ⟨∑ j, ∑ j', |T j j'|, Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _, ?_⟩
  have e : ∀ μ, lowered (bendMid u w p k C) (bendWidth u w p k C) μ = T + μ • 1 := fun μ => rfl
  rw [e]
  refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun y => ?_
  · ext j j'
    simp only [conjTranspose_apply, star_trivial, Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul, sym j' j, eq_comm]
  · have q : ∀ j j', -(|T j j'| * (y 0 ^ 2 + y 1 ^ 2 + y 2 ^ 2)) ≤ T j j' * y j * y j' := fun j j' => by
      have a := neg_abs_le (T j j' * (y j * y j'))
      rw [abs_mul] at a
      have one : ∀ j, y j ^ 2 ≤ y 0 ^ 2 + y 1 ^ 2 + y 2 ^ 2 := fun j => by fin_cases j <;> simp <;> nlinarith [sq_nonneg (y 0), sq_nonneg (y 1), sq_nonneg (y 2)]
      have b : |y j * y j'| ≤ y 0 ^ 2 + y 1 ^ 2 + y 2 ^ 2 := abs_le.mpr ⟨by nlinarith [sq_nonneg (y j + y j'), one j, one j'], by nlinarith [sq_nonneg (y j - y j'), one j, one j']⟩
      have c := mul_le_mul_of_nonneg_left b (abs_nonneg (T j j'))
      linarith
    have q00 := q 0 0; have q01 := q 0 1; have q02 := q 0 2; have q10 := q 1 0; have q11 := q 1 1; have q12 := q 1 2
    have q20 := q 2 0; have q21 := q 2 1; have q22 := q 2 2
    simp only [dotProduct, mulVec, Fin.sum_univ_three, star_trivial, Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
    simp only [Fin.isValue, Fin.reduceEq, ite_true, ite_false]
    linarith

end Parabola

end Surpyval.MeasureOffsetSquares
