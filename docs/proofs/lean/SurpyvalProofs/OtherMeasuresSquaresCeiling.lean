import SurpyvalProofs.OtherMeasuresSquaresFamilies

/-!
# Least squares: the bound for the fit in hand

`docs/proofs/other_measures.rst`, Theorem 18, and the numbers 0.61, 0.17 and 0.60 that the package has for the highest value of `3 |φ φ'| + |φ''|`.

A plotted age has `z = k + a u + b v`: with `(u, v)` the `z` of the first and the last age this is `k = 0`, `a = 1 - ρ`, `b = ρ`; for an Exponential or a Rayleigh, with the one number `u = log λ`,
it is `a = 1`, `b = 0` and `k` the log of the age, or of half its square.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresSquaresCeiling

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit

/-- The slope of the density. -/
noncomputable def slope1 (K : Law) (z : ℝ) : ℝ := K.phi z * K.h1 z
/-- Its second derivative. -/
noncomputable def slope2 (K : Law) (z : ℝ) : ℝ := K.phi z * (K.h1 z ^ 2 + K.h2 z)
/-- The page's `3 |φ φ'| + |φ''|`. -/
noncomputable def change (K : Law) (z : ℝ) : ℝ := 3 * |K.phi z * slope1 K z| + |slope2 K z|
/-- Half the second derivative in `z` of `(Φ - p) ^ 2`: the page's braces, but for `D Q`. -/
noncomputable def brace (K : Law) (p z : ℝ) : ℝ := K.phi z ^ 2 + (K.F z - p) * slope1 K z

variable (K : Law)

lemma phi_slope (z : ℝ) : HasDerivAt K.phi (slope1 K z) z := (K.d1 z).exp

lemma slope1_slope (z : ℝ) : HasDerivAt (slope1 K) (slope2 K z) z :=
  ((phi_slope K z).mul (K.d2 z)).congr_deriv (by unfold slope1 slope2; ring)

lemma brace_slope (p z : ℝ) : HasDerivAt (brace K p) (3 * (K.phi z * slope1 K z) + (K.F z - p) * slope2 K z) z :=
  (((phi_slope K z).pow 2).add (((K.hasDerivAt_F z).sub_const p).mul (slope1_slope K z))).congr_deriv (by push_cast; ring)

/-- The braces change by no more than `Q` for each unit of `z`. -/
lemma brace_near {p : ℝ} (hp : p ∈ Icc (0:ℝ) 1) {c D Q : ℝ} (hQ : ∀ z ∈ Icc (c - D) (c + D), change K z ≤ Q) {z : ℝ} (hz : z ∈ Icc (c - D) (c + D)) : brace K p c - D * Q ≤ brace K p z := by
  have D0 : 0 ≤ D := by linarith [hz.1, hz.2]
  have cc : c ∈ Icc (c - D) (c + D) := ⟨by linarith, by linarith⟩
  have Q0 : 0 ≤ Q := le_trans (by unfold change; positivity) (hQ c cc)
  have b : ∀ x ∈ Icc (c - D) (c + D), ‖3 * (K.phi x * slope1 K x) + (K.F x - p) * slope2 K x‖ ≤ Q := fun x hx => by
    refine le_trans ?_ (hQ x hx)
    have f : |K.F x - p| ≤ 1 := abs_le.2 ⟨by linarith [(K.F_pos x).le, hp.2], by linarith [(OtherMeasuresSquaresFamilies.F_lt_one K x).le, hp.1]⟩
    rw [Real.norm_eq_abs]
    refine (abs_add_le _ _).trans (add_le_add (le_of_eq (by rw [abs_mul]; norm_num)) ?_)
    rw [abs_mul]; exact mul_le_of_le_one_left (abs_nonneg _) f
  have := (convex_Icc (c - D) (c + D)).norm_image_sub_le_of_norm_hasDerivWithin_le (fun x _ => (brace_slope K p x).hasDerivWithinAt) b cc hz
  rw [Real.norm_eq_abs, Real.norm_eq_abs] at this
  have d : |z - c| ≤ D := abs_le.2 ⟨by linarith [hz.1], by linarith [hz.2]⟩
  have k := (abs_le.1 (this.trans (mul_le_mul_of_nonneg_left d Q0))).1
  linarith

/-- One row, from the middle: it is above its parabola. -/
lemma row_above {p : ℝ} (hp : p ∈ Icc (0:ℝ) 1) {c D Q : ℝ} (hQ : ∀ z ∈ Icc (c - D) (c + D), change K z ≤ Q) {z : ℝ} (hz : z ∈ Icc (c - D) (c + D)) :
    (K.F c - p) ^ 2 + 2 * (K.F c - p) * K.phi c * (z - c) + (brace K p c - D * Q) * (z - c) ^ 2 ≤ (K.F z - p) ^ 2 := by
  set m := brace K p c - D * Q
  have D0 : 0 ≤ D := by linarith [hz.1, hz.2]
  have cc : c ∈ Icc (c - D) (c + D) := ⟨by linarith, by linarith⟩
  -- what is left is convex and flat at `c`
  have d1 : ∀ x, HasDerivAt (fun x => (K.F x - p) ^ 2 - m * (x - c) ^ 2) (2 * ((K.F x - p) * K.phi x) - 2 * m * (x - c)) x := fun x =>
    ((((K.hasDerivAt_F x).sub_const p).pow 2).sub ((((hasDerivAt_id x).sub_const c).pow 2).const_mul m)).congr_deriv (by simp only [id]; push_cast; ring)
  have d2 : ∀ x, HasDerivAt (fun x => 2 * ((K.F x - p) * K.phi x) - 2 * m * (x - c)) (2 * (brace K p x - m)) x := fun x =>
    (((((K.hasDerivAt_F x).sub_const p).mul (phi_slope K x)).const_mul 2).sub (((hasDerivAt_id x).sub_const c).const_mul (2 * m))).congr_deriv (by unfold brace; ring)
  have cv : ConvexOn ℝ (Icc (c - D) (c + D)) fun x => (K.F x - p) ^ 2 - m * (x - c) ^ 2 :=
    convexOn_of_hasDerivWithinAt2_nonneg (convex_Icc _ _) (fun x _ => (d1 x).continuousAt.continuousWithinAt) (fun x _ => (d1 x).hasDerivWithinAt) (fun x _ => (d2 x).hasDerivWithinAt)
      fun x hx => mul_nonneg two_pos.le (sub_nonneg.2 (brace_near K hp hQ (interior_subset hx)))
  have t : (K.F c - p) ^ 2 - m * (c - c) ^ 2 + (2 * ((K.F c - p) * K.phi c) - 2 * m * (c - c)) * (z - c) ≤ (K.F z - p) ^ 2 - m * (z - c) ^ 2 := by
    rcases lt_trichotomy z c with h | h | h
    · have := cv.slope_le_of_hasDerivAt hz cc h (d1 c)
      rw [slope_def_field, div_le_iff₀ (sub_pos.2 h)] at this; linarith
    · subst h; simp
    · have := cv.le_slope_of_hasDerivAt cc hz h (d1 c)
      rw [slope_def_field, le_div_iff₀ (sub_pos.2 h)] at this; linarith
  nlinarith

/-! ## All rows -/

variable {ι : Type*} [Fintype ι]

/-- The plotted points as the bound has them: `z = k + a u + b v` at each age, its chance and its weight. -/
structure Rows (ι : Type*) where
  k : ι → ℝ
  a : ι → ℝ
  b : ι → ℝ
  p : ι → ℝ
  w : ι → ℝ
  heavy : ∀ i, 0 ≤ w i
  chance : ∀ i, p i ∈ Icc (0:ℝ) 1

variable (R : Rows ι)

/-- `z` of the row `i`. -/
def Rows.z (u v : ℝ) (i : ι) : ℝ := R.k i + R.a i * u + R.b i * v

/-- The sum of squares. -/
noncomputable def total (u v : ℝ) : ℝ := ∑ i, R.w i * (K.F (R.z u v i) - R.p i) ^ 2

/-- **Theorem 18, 1** of other_measures.rst. If the chance of failure at each age is between `lo` and `hi`, the sum of squares is no less than with the nearest to the plotted chance of each. With `lo` and `hi` 0 or 1
this is the bound of a rectangle without end. -/
theorem squares_over_ranges {lo hi : ι → ℝ} {u v : ℝ} (hl : ∀ i, lo i ≤ K.F (R.z u v i)) (hh : ∀ i, K.F (R.z u v i) ≤ hi i) : ∑ i, R.w i * max 0 (max (lo i - R.p i) (R.p i - hi i)) ^ 2 ≤ total K R u v := by
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (R.heavy i)
  rw [← sq_abs (K.F _ - _)]
  refine pow_le_pow_left₀ (le_max_left _ _) (max_le (abs_nonneg _) (max_le ?_ ?_)) 2
  · exact le_trans (by linarith [hl i]) (le_abs_self _)
  · linarith [hh i, neg_le_abs (K.F (R.z u v i) - R.p i)]

/-- The same with ranges of `z`. -/
theorem squares_over_places {lo hi : ι → ℝ} {u v : ℝ} (hl : ∀ i, lo i ≤ R.z u v i) (hh : ∀ i, R.z u v i ≤ hi i) : ∑ i, R.w i * max 0 (max (K.F (lo i) - R.p i) (R.p i - K.F (hi i))) ^ 2 ≤ total K R u v :=
  squares_over_ranges K R (fun i => K.F_strictMono.monotone (hl i)) fun i => K.F_strictMono.monotone (hh i)

/-- The slopes of the sum of squares in `u` and in `v`. -/
noncomputable def slopeU (u v : ℝ) : ℝ := ∑ i, R.w i * (2 * (K.F (R.z u v i) - R.p i) * K.phi (R.z u v i)) * R.a i
noncomputable def slopeV (u v : ℝ) : ℝ := ∑ i, R.w i * (2 * (K.F (R.z u v i) - R.p i) * K.phi (R.z u v i)) * R.b i

/-- They are its slopes. -/
lemma total_slope (u v : ℝ) : HasDerivAt (fun u => total K R u v) (slopeU K R u v) u ∧ HasDerivAt (fun v => total K R u v) (slopeV K R u v) v := by
  have zu : ∀ i, HasDerivAt (fun u => R.z u v i) (R.a i) u := fun i => by
    unfold Rows.z; exact ((((hasDerivAt_id u).const_mul (R.a i)).const_add (R.k i)).add_const _).congr_deriv (mul_one _)
  have zv : ∀ i, HasDerivAt (fun v => R.z u v i) (R.b i) v := fun i => by
    unfold Rows.z; exact (((hasDerivAt_id v).const_mul (R.b i)).const_add _).congr_deriv (mul_one _)
  constructor
  · exact HasDerivAt.fun_sum fun i _ => (((((K.hasDerivAt_F _).comp u (zu i)).sub_const (R.p i)).pow 2).const_mul (R.w i)).congr_deriv (by simp only [Function.comp_apply]; push_cast; ring)
  · exact HasDerivAt.fun_sum fun i _ => (((((K.hasDerivAt_F _).comp v (zv i)).sub_const (R.p i)).pow 2).const_mul (R.w i)).congr_deriv (by simp only [Function.comp_apply]; push_cast; ring)

/-- The page's `H`, at the middle `(u, v)`, with the numbers `D` and `Q` of each row: its three entries. -/
noncomputable def bendUU (D Q : ι → ℝ) (u v : ℝ) : ℝ := 2 * ∑ i, R.w i * (brace K (R.p i) (R.z u v i) - D i * Q i) * R.a i ^ 2
noncomputable def bendUV (D Q : ι → ℝ) (u v : ℝ) : ℝ := 2 * ∑ i, R.w i * (brace K (R.p i) (R.z u v i) - D i * Q i) * (R.a i * R.b i)
noncomputable def bendVV (D Q : ι → ℝ) (u v : ℝ) : ℝ := 2 * ∑ i, R.w i * (brace K (R.p i) (R.z u v i) - D i * Q i) * R.b i ^ 2

/-- What the numbers of a rectangle are: `D i` is the most that `z i` moves from its value at the middle `(u, v)`, and `Q i` no less than `3 |φ φ'| + |φ''|` over that range. -/
structure Around (D Q : ι → ℝ) (u v u' v' : ℝ) : Prop where
  moves : ∀ i, |R.z u' v' i - R.z u v i| ≤ D i
  most : ∀ i, ∀ z ∈ Icc (R.z u v i - D i) (R.z u v i + D i), change K z ≤ Q i

/-- **Theorem 18, 2** of other_measures.rst. On the rectangle about the middle `(u, v)` the sum of squares is above the parabola with its height and slopes there, and with `H` for the second derivative. -/
theorem squares_above_parabola {D Q : ι → ℝ} {u v u' v' : ℝ} (h : Around K R D Q u v u' v') :
    total K R u v + (slopeU K R u v * (u' - u) + slopeV K R u v * (v' - v)) + 1 / 2 * (bendUU K R D Q u v * (u' - u) ^ 2 + 2 * bendUV K R D Q u v * ((u' - u) * (v' - v)) + bendVV K R D Q u v * (v' - v) ^ 2) ≤ total K R u' v' := by
  have e : total K R u v + (slopeU K R u v * (u' - u) + slopeV K R u v * (v' - v)) + 1 / 2 * (bendUU K R D Q u v * (u' - u) ^ 2 + 2 * bendUV K R D Q u v * ((u' - u) * (v' - v)) + bendVV K R D Q u v * (v' - v) ^ 2) =
      ∑ i, R.w i * ((K.F (R.z u v i) - R.p i) ^ 2 + 2 * (K.F (R.z u v i) - R.p i) * K.phi (R.z u v i) * (R.z u' v' i - R.z u v i) + (brace K (R.p i) (R.z u v i) - D i * Q i) * (R.z u' v' i - R.z u v i) ^ 2) := by
    have x : 1 / 2 * (bendUU K R D Q u v * (u' - u) ^ 2 + 2 * bendUV K R D Q u v * ((u' - u) * (v' - v)) + bendVV K R D Q u v * (v' - v) ^ 2) =
        ∑ i, R.w i * (brace K (R.p i) (R.z u v i) - D i * Q i) * (R.a i * (u' - u) + R.b i * (v' - v)) ^ 2 := by
      have y : ∀ i, R.w i * (brace K (R.p i) (R.z u v i) - D i * Q i) * (R.a i * (u' - u) + R.b i * (v' - v)) ^ 2 = R.w i * (brace K (R.p i) (R.z u v i) - D i * Q i) * R.a i ^ 2 * (u' - u) ^ 2 +
          2 * (R.w i * (brace K (R.p i) (R.z u v i) - D i * Q i) * (R.a i * R.b i) * ((u' - u) * (v' - v))) + R.w i * (brace K (R.p i) (R.z u v i) - D i * Q i) * R.b i ^ 2 * (v' - v) ^ 2 := fun i => by ring
      simp only [y, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, bendUU, bendUV, bendVV]; ring
    rw [x]; unfold total slopeU slopeV
    rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by unfold Rows.z; ring
  rw [e]
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (R.heavy i)
  have m := abs_le.1 (h.moves i)
  exact row_above K (R.chance i) (h.most i) ⟨by linarith [m.1], by linarith [m.2]⟩

/-- The least value of a parabola in two numbers that opens upwards. -/
lemma parabola_least {A B C : ℝ} (hA : 0 < A) (hd : 0 < A * C - B ^ 2) (g h x y : ℝ) :
    -(1 / 2 * ((C * g ^ 2 - 2 * B * (g * h) + A * h ^ 2) / (A * C - B ^ 2))) ≤ g * x + h * y + 1 / 2 * (A * x ^ 2 + 2 * B * (x * y) + C * y ^ 2) := by
  set d := A * C - B ^ 2 with hd'
  -- the place of the bottom
  have e : g * x + h * y + 1 / 2 * (A * x ^ 2 + 2 * B * (x * y) + C * y ^ 2) + 1 / 2 * ((C * g ^ 2 - 2 * B * (g * h) + A * h ^ 2) / d) =
      1 / (2 * A) * ((A * x + B * y + g) ^ 2 + (d * y + (A * h - B * g)) ^ 2 / d) := by
    field_simp; rw [hd']; ring
  have : 0 ≤ 1 / (2 * A) * ((A * x + B * y + g) ^ 2 + (d * y + (A * h - B * g)) ^ 2 / d) := by positivity
  linarith

/-- **Theorem 18, 3** of other_measures.rst. If `H` is positive definite, the sum of squares is on the rectangle at least `S(c) - ∇S(c) H⁻¹ ∇S(c) / 2`, with `H⁻¹` written out. -/
theorem squares_in_valley {D Q : ι → ℝ} {u v u' v' : ℝ} (h : Around K R D Q u v u' v') (hA : 0 < bendUU K R D Q u v) (hd : 0 < bendUU K R D Q u v * bendVV K R D Q u v - bendUV K R D Q u v ^ 2) :
    total K R u v - 1 / 2 * ((bendVV K R D Q u v * slopeU K R u v ^ 2 - 2 * bendUV K R D Q u v * (slopeU K R u v * slopeV K R u v) + bendUU K R D Q u v * slopeV K R u v ^ 2) /
      (bendUU K R D Q u v * bendVV K R D Q u v - bendUV K R D Q u v ^ 2)) ≤ total K R u' v' := by
  have a := squares_above_parabola K R h
  have b := parabola_least hA hd (slopeU K R u v) (slopeV K R u v) (u' - u) (v' - v)
  linarith

/-- **Theorem 18, 3** with one number, as for the Exponential and the Rayleigh. -/
theorem squares_in_valley_one {D Q : ι → ℝ} {u v u' : ℝ} (h : Around K R D Q u v u' v) (hA : 0 < bendUU K R D Q u v) : total K R u v - slopeU K R u v ^ 2 / (2 * bendUU K R D Q u v) ≤ total K R u' v := by
  have a := squares_above_parabola K R h
  rw [sub_self] at a
  set A := bendUU K R D Q u v
  set g := slopeU K R u v
  have e : g * (u' - u) + 1 / 2 * (A * (u' - u) ^ 2) + g ^ 2 / (2 * A) = 1 / (2 * A) * (A * (u' - u) + g) ^ 2 := by field_simp; ring
  have : 0 ≤ 1 / (2 * A) * (A * (u' - u) + g) ^ 2 := by positivity
  linarith

/-- What the package has for a small rectangle without a valley: `H` can be anything. With `s` and `t` half its sides, the sum of squares is at least the height in the middle, less what the slopes and the bends can take. -/
theorem squares_over_small {D Q : ι → ℝ} {u v u' v' s t : ℝ} (h : Around K R D Q u v u' v') (hs : |u' - u| ≤ s) (ht : |v' - v| ≤ t) {A B C : ℝ} (hA : A = bendUU K R D Q u v) (hB : B = bendUV K R D Q u v) (hC : C = bendVV K R D Q u v) :
    total K R u v - (|slopeU K R u v| * s + |slopeV K R u v| * t) + 1 / 2 * (min A 0 * s ^ 2 + min C 0 * t ^ 2 - 2 * max (|B| - √(max A 0 * max C 0)) 0 * s * t) ≤ total K R u' v' := by
  have a := squares_above_parabola K R h
  rw [← hA, ← hB, ← hC] at a
  refine le_trans ?_ a
  set x := u' - u
  set y := v' - v
  have s0 := (abs_nonneg x).trans hs
  have t0 := (abs_nonneg y).trans ht
  have g1 : -(|slopeU K R u v| * s) ≤ slopeU K R u v * x := by
    have := neg_abs_le (slopeU K R u v * x); rw [abs_mul] at this
    linarith [mul_le_mul_of_nonneg_left hs (abs_nonneg (slopeU K R u v))]
  have g2 : -(|slopeV K R u v| * t) ≤ slopeV K R u v * y := by
    have := neg_abs_le (slopeV K R u v * y); rw [abs_mul] at this
    linarith [mul_le_mul_of_nonneg_left ht (abs_nonneg (slopeV K R u v))]
  have x2 : x ^ 2 ≤ s ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hs 2
  have y2 : y ^ 2 ≤ t ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) ht 2
  -- each entry in its part above 0 and its part below
  have pA : A = max A 0 + min A 0 := by rw [max_add_min, add_zero]
  have pC : C = max C 0 + min C 0 := by rw [max_add_min, add_zero]
  set A' := max A 0
  set C' := max C 0
  have A0 : 0 ≤ A' := le_max_right _ _
  have C0 : 0 ≤ C' := le_max_right _ _
  have q : 2 * √(A' * C') * (|x| * |y|) ≤ A' * x ^ 2 + C' * y ^ 2 := by
    have := sq_nonneg (√A' * |x| - √C' * |y|)
    have e1 := sq_sqrt A0
    have e2 := sq_sqrt C0
    rw [sqrt_mul A0]
    have : (√A' * |x| - √C' * |y|) ^ 2 = A' * x ^ 2 + C' * y ^ 2 - 2 * (√A' * √C') * (|x| * |y|) := by
      rw [sub_sq, mul_pow, mul_pow, e1, e2, sq_abs, sq_abs]; ring
    linarith
  have xy : |x| * |y| ≤ s * t := mul_le_mul hs ht (abs_nonneg _) s0
  have xy0 : 0 ≤ |x| * |y| := by positivity
  have b1 : -(|B| * (|x| * |y|)) ≤ B * (x * y) := by
    have := neg_abs_le (B * (x * y)); rwa [abs_mul, abs_mul] at this
  set m := max (|B| - √(A' * C')) 0
  have m0 : 0 ≤ m := le_max_right _ _
  have m1 : |B| - √(A' * C') ≤ m := le_max_left _ _
  have b2 := mul_le_mul_of_nonneg_right m1 xy0
  have b3 := mul_le_mul_of_nonneg_left xy m0
  have n1 := mul_le_mul_of_nonpos_left x2 (min_le_right A 0)
  have n2 := mul_le_mul_of_nonpos_left y2 (min_le_right C 0)
  have main : min A 0 * s ^ 2 + min C 0 * t ^ 2 - 2 * m * s * t ≤ A * x ^ 2 + 2 * B * (x * y) + C * y ^ 2 := by
    calc _ ≤ min A 0 * x ^ 2 + min C 0 * y ^ 2 - 2 * (m * (|x| * |y|)) := by linarith
      _ ≤ min A 0 * x ^ 2 + min C 0 * y ^ 2 + (A' * x ^ 2 + C' * y ^ 2) + 2 * (B * (x * y)) := by linarith
      _ = (A' + min A 0) * x ^ 2 + 2 * B * (x * y) + (C' + min C 0) * y ^ 2 := by ring
      _ = _ := by rw [← pA, ← pC]
  linarith

end Surpyval.OtherMeasuresSquaresCeiling

#print axioms Surpyval.OtherMeasuresSquaresCeiling.squares_over_ranges
#print axioms Surpyval.OtherMeasuresSquaresCeiling.squares_above_parabola
#print axioms Surpyval.OtherMeasuresSquaresCeiling.squares_in_valley
#print axioms Surpyval.OtherMeasuresSquaresCeiling.squares_in_valley_one
#print axioms Surpyval.OtherMeasuresSquaresCeiling.squares_over_small
