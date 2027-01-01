import SurpyvalProofs.MeasureSquares

/-!
# The ceiling that proves a fit by least squares the best

Theorem 18 of `docs/proofs/other_measures.rst`, and the cover that follows it, for every law of the line, and written out for the two-parameter Weibull. The points are those of
`MeasureSquares.lean`.

A member is `(u, v)`, its `z` at the first and at the last age, and its `z` at the age `x i` is `(1 - ρ i) u + ρ i v`.

* `cell_range` (part 1): where every `z i` lies in a range, the sum of squares is at least that of how far the plotted chances are outside the chances of its ends.
* `cell_parabola` (part 2): on a rectangle the sum of squares is above a parabola that touches it in the middle.
* `cell_bowl` (part 3): where that parabola is a bowl, it is at least its lowest value; `cell_box` is what the package takes where it is not.
* `Settled` and `SettledSteep` are the rectangles that a search has done with: by one of these bounds, or in two parts. `squares_by_cells`: if the rectangles of the cover are settled for a
  number, no member has a smaller sum of squares; `weibull_fit_by_cells` says so of a Weibull.

All of it is about exact numbers. A bound on the rounding is not proven.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureSquares

open FirstPageLaw FirstPageRows FirstPageFamilies FirstPageMembers

set_option linter.unusedSectionVars false

/-! ## One point -/

section One

variable (L : Law) (h2 : ℝ → ℝ)

/-- `φ ^ 2 + (F - p) φ'`, half the second slope of `(F - p) ^ 2`. -/
noncomputable def brace (p z : ℝ) : ℝ := L.φ z ^ 2 + (L.F z - p) * (L.φ z * L.h' z)

/-- `3 |φ φ'| + |φ''|`. (`φ' = φ h'` and `φ'' = φ (h' ^ 2 + h'')`.) -/
noncomputable def change (z : ℝ) : ℝ := 3 * |L.φ z * (L.φ z * L.h' z)| + |L.φ z * (L.h' z ^ 2 + h2 z)|

variable {L h2}

lemma brace_moves (hh : ∀ z, HasDerivAt L.h' (h2 z) z) {p : ℝ} (hp : p ∈ Icc (0 : ℝ) 1) {s t D Q : ℝ} (hD : |t - s| ≤ D) (hQ : ∀ z ∈ uIcc s t, change L h2 z ≤ Q) :
    brace L p s - D * Q ≤ brace L p t := by
  have d : ∀ z, HasDerivAt (brace L p) (3 * (L.φ z * (L.φ z * L.h' z)) + (L.F z - p) * (L.φ z * (L.h' z ^ 2 + h2 z))) z := fun z => by
    have k := ((L.hasDeriv_φ z).pow 2).add (((L.hasDeriv_F z).sub_const p).mul ((L.hasDeriv_φ z).mul (hh z)))
    refine k.congr_deriv ?_
    simp only [Pi.mul_apply]; push_cast; ring
  have b : ∀ z ∈ uIcc s t, ‖3 * (L.φ z * (L.φ z * L.h' z)) + (L.F z - p) * (L.φ z * (L.h' z ^ 2 + h2 z))‖ ≤ Q := fun z hz => by
    refine le_trans ?_ (hQ z hz)
    rw [norm_eq_abs]
    refine (abs_add_le _ _).trans (add_le_add (by rw [abs_mul, abs_of_pos (three_pos : (0 : ℝ) < 3)]) ?_)
    rw [abs_mul]
    have := L.F_pos z
    have := L.F_lt_one z
    exact mul_le_of_le_one_left (abs_nonneg _) (abs_le.mpr ⟨by linarith [hp.2], by linarith [hp.1]⟩)
  have k := (convex_uIcc s t).norm_image_sub_le_of_norm_hasDerivWithin_le (fun z _ => (d z).hasDerivWithinAt) b left_mem_uIcc right_mem_uIcc
  rw [norm_eq_abs, norm_eq_abs] at k
  have Q0 : 0 ≤ Q := (norm_nonneg _).trans (b s left_mem_uIcc)
  have k2 := (abs_le.mp k).1
  have k3 := mul_le_mul_of_nonneg_left hD Q0
  linarith

/-- The square at one point is above a parabola that touches it at `s`. -/
lemma point_parabola (hh : ∀ z, HasDerivAt L.h' (h2 z) z) {p : ℝ} (hp : p ∈ Icc (0 : ℝ) 1) {s t D Q : ℝ} (hD : |t - s| ≤ D) (hQ : ∀ z ∈ uIcc s t, change L h2 z ≤ Q) :
    (L.F s - p) ^ 2 + 2 * (L.F s - p) * L.φ s * (t - s) + (brace L p s - D * Q) * (t - s) ^ 2 ≤ (L.F t - p) ^ 2 := by
  set m := brace L p s - D * Q with hm
  set G : ℝ → ℝ := fun z => (L.F z - p) ^ 2 - 2 * (L.F s - p) * L.φ s * (z - s) - m * (z - s) ^ 2 with hG
  set G1 : ℝ → ℝ := fun z => 2 * (L.F z - p) * L.φ z - 2 * (L.F s - p) * L.φ s - 2 * m * (z - s) with hG1
  have d1 : ∀ z, HasDerivAt G (G1 z) z := fun z => by
    have i1 : HasDerivAt (fun z : ℝ => z - s) 1 z := (hasDerivAt_id z).sub_const s
    have k := ((((L.hasDeriv_F z).sub_const p).pow 2).sub (i1.const_mul (2 * (L.F s - p) * L.φ s))).sub ((i1.pow 2).const_mul m)
    refine k.congr_deriv ?_
    simp only [hG1]; push_cast; ring
  have d2 : ∀ z, HasDerivAt G1 (2 * (brace L p z - m)) z := fun z => by
    have i1 : HasDerivAt (fun z : ℝ => z - s) 1 z := (hasDerivAt_id z).sub_const s
    have k := ((((L.hasDeriv_F z).sub_const p).const_mul 2).mul (L.hasDeriv_φ z)).sub_const (2 * (L.F s - p) * L.φ s) |>.sub (i1.const_mul (2 * m))
    refine k.congr_deriv ?_
    simp only [brace]; ring
  have cv : ConvexOn ℝ (uIcc s t) G := by
    refine convexOn_of_hasDerivWithinAt2_nonneg (convex_uIcc s t) (fun z _ => (d1 z).continuousAt.continuousWithinAt) (f' := G1) (f'' := fun z => 2 * (brace L p z - m))
      (fun z _ => (d1 z).hasDerivWithinAt) (fun z _ => (d2 z).hasDerivWithinAt) fun z hz => ?_
    have hz := interior_subset hz
    have sub : uIcc s z ⊆ uIcc s t := uIcc_subset_uIcc_left hz
    have k := brace_moves hh hp (D := D) (Q := Q) ((abs_sub_left_of_mem_uIcc hz).trans hD) fun y hy => hQ y (sub hy)
    linarith
  have g0 : G1 s = 0 := by simp [hG1]
  have key : G s ≤ G t := by
    rcases lt_trichotomy s t with h | h | h
    · have k := cv.le_slope_of_hasDerivAt left_mem_uIcc right_mem_uIcc h (d1 s)
      rw [g0, slope_def_field, le_div_iff₀ (sub_pos.mpr h)] at k
      linarith
    · rw [h]
    · have k := cv.slope_le_of_hasDerivAt right_mem_uIcc left_mem_uIcc h (d1 s)
      rw [g0, slope_def_field, div_le_iff₀ (sub_pos.mpr h)] at k
      linarith
  simp only [hG, sub_self] at key
  linarith

end One

/-! ## Theorem 18 -/

variable {ι : Type*} [Fintype ι] [LinearOrder ι] {L : Law} {h2 : ℝ → ℝ} {y w p ρ : ι → ℝ}

/-- The `z` of the member `(u, v)` at each age. -/
noncomputable def mix (ρ : ι → ℝ) (θ : ℝ × ℝ) (i : ι) : ℝ := (1 - ρ i) * θ.1 + ρ i * θ.2

/-- The sum of squares over the plane of `(u, v)`. -/
noncomputable def lossAt (L : Law) (w p ρ : ι → ℝ) (θ : ℝ × ℝ) : ℝ := loss w p fun i => L.F (mix ρ θ i)

/-- The number of part 1, from the ends of the ranges of the `z`. -/
noncomputable def rangeBound (L : Law) (w p : ι → ℝ) (low high : ι → EReal) : ℝ := ∑ i, w i * max 0 (max (L.Fe (low i) - p i) (p i - L.Fe (high i))) ^ 2

/-- **Theorem 18, part 1.** The ends of the ranges can be infinite. -/
theorem cell_range (hw : ∀ i, 0 < w i) {z : ι → ℝ} {low high : ι → EReal} (h : ∀ i, low i ≤ z i ∧ (z i : EReal) ≤ high i) :
    rangeBound L w p low high ≤ loss w p fun i => L.F (z i) := by
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hw i).le
  have k1 := L.Fe_mono.monotone (h i).1
  have k2 := L.Fe_mono.monotone (h i).2
  rw [Law.Fe_coe] at k1 k2
  rw [← sq_abs (L.F (z i) - p i)]
  refine pow_le_pow_left₀ (le_max_left _ _) (max_le (abs_nonneg _) (max_le ?_ ?_)) 2
  · exact (sub_le_sub_right k1 _).trans (le_abs_self _)
  · rw [abs_sub_comm]; exact (sub_le_sub_left k2 _).trans (le_abs_self _)

/-- The slope of the sum of squares in the direction in which the `z i` move by `J i`. -/
noncomputable def slopeAt (L : Law) (w p ρ : ι → ℝ) (J : ι → ℝ) (c : ℝ × ℝ) : ℝ := 2 * ∑ i, w i * ((L.F (mix ρ c i) - p i) * L.φ (mix ρ c i) * J i)

/-- An entry of `H`: `2 Σ w i {φ ^ 2 + (F - p i) φ' - D i Q i} J i J' i`, taken at `c`. -/
noncomputable def bendAt (L : Law) (w p ρ D Q : ι → ℝ) (J J' : ι → ℝ) (c : ℝ × ℝ) : ℝ := 2 * ∑ i, w i * ((brace L (p i) (mix ρ c i) - D i * Q i) * (J i * J' i))

/-- The share of `u` in the `z i`. -/
def shareU (ρ : ι → ℝ) (i : ι) : ℝ := 1 - ρ i

/-- What a rectangle around `c`, or any part of the plane, needs for parts 2 and 3: at a member `θ` of it no `z i` is further than `D i` from where it is at `c`, and `3 |φ φ'| + |φ''|` is at
most `Q i` as far as that. -/
def Near (L : Law) (h2 : ℝ → ℝ) (ρ D Q : ι → ℝ) (c θ : ℝ × ℝ) : Prop :=
  ∀ i, |mix ρ θ i - mix ρ c i| ≤ D i ∧ ∀ z, |z - mix ρ c i| ≤ D i → change L h2 z ≤ Q i

variable {D Q : ι → ℝ} {c θ : ℝ × ℝ}

/-- **Theorem 18, part 2.** -/
theorem cell_parabola (hw : ∀ i, 0 < w i) (hp : ∀ i, p i ∈ Icc (0 : ℝ) 1) (hh : ∀ z, HasDerivAt L.h' (h2 z) z) (h : Near L h2 ρ D Q c θ) :
    lossAt L w p ρ c + (slopeAt L w p ρ (shareU ρ) c * (θ.1 - c.1) + slopeAt L w p ρ ρ c * (θ.2 - c.2)) + 1 / 2 *
      (bendAt L w p ρ D Q (shareU ρ) (shareU ρ) c * (θ.1 - c.1) ^ 2 + 2 * bendAt L w p ρ D Q (shareU ρ) ρ c * ((θ.1 - c.1) * (θ.2 - c.2)) +
        bendAt L w p ρ D Q ρ ρ c * (θ.2 - c.2) ^ 2) ≤ lossAt L w p ρ θ := by
  have each : ∀ i, w i * ((L.F (mix ρ c i) - p i) ^ 2 + 2 * (L.F (mix ρ c i) - p i) * L.φ (mix ρ c i) * (mix ρ θ i - mix ρ c i) +
      (brace L (p i) (mix ρ c i) - D i * Q i) * (mix ρ θ i - mix ρ c i) ^ 2) ≤ w i * (L.F (mix ρ θ i) - p i) ^ 2 := fun i => by
    refine mul_le_mul_of_nonneg_left (point_parabola hh (hp i) (h i).1 fun z hz => (h i).2 z ?_) (hw i).le
    exact (abs_sub_left_of_mem_uIcc hz).trans (h i).1
  refine le_trans (le_of_eq ?_) (Finset.sum_le_sum fun i _ => each i)
  simp only [lossAt, loss, slopeAt, bendAt, Finset.mul_sum, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have e : mix ρ θ i - mix ρ c i = (1 - ρ i) * (θ.1 - c.1) + ρ i * (θ.2 - c.2) := by simp only [mix]; ring
  rw [e]; simp only [shareU]; ring

/-- The lowest value of the parabola: `S(c) - 1/2 ∇ᵀ H⁻¹ ∇`, with the inverse written out. -/
noncomputable def bowlBound (s gu gv uu uv vv : ℝ) : ℝ := s - 1 / 2 * ((vv * gu ^ 2 - 2 * uv * gu * gv + uu * gv ^ 2) / (uu * vv - uv ^ 2))

lemma bowl_low {uu uv vv : ℝ} (h1 : 0 < uu) (hdet : 0 < uu * vv - uv ^ 2) (s gu gv d e : ℝ) :
    bowlBound s gu gv uu uv vv ≤ s + (gu * d + gv * e) + 1 / 2 * (uu * d ^ 2 + 2 * uv * (d * e) + vv * e ^ 2) := by
  set q := uu * vv - uv ^ 2 with hq
  have e1 : s + (gu * d + gv * e) + 1 / 2 * (uu * d ^ 2 + 2 * uv * (d * e) + vv * e ^ 2) - bowlBound s gu gv uu uv vv =
      1 / 2 * ((uu * d + uv * e + gu) ^ 2 / uu + (q * e + (uu * gv - uv * gu)) ^ 2 / (uu * q)) := by
    have hq0 := hdet.ne'
    rw [bowlBound, ← hq]
    field_simp
    rw [hq]; ring
  have : 0 ≤ 1 / 2 * ((uu * d + uv * e + gu) ^ 2 / uu + (q * e + (uu * gv - uv * gu)) ^ 2 / (uu * q)) := by positivity
  linarith

/-- **Theorem 18, part 3.** (`H` is positive definite: its first entry and its determinant are above 0.) -/
theorem cell_bowl (hw : ∀ i, 0 < w i) (hp : ∀ i, p i ∈ Icc (0 : ℝ) 1) (hh : ∀ z, HasDerivAt L.h' (h2 z) z) (h : Near L h2 ρ D Q c θ)
    (h1 : 0 < bendAt L w p ρ D Q (shareU ρ) (shareU ρ) c)
    (hdet : 0 < bendAt L w p ρ D Q (shareU ρ) (shareU ρ) c * bendAt L w p ρ D Q ρ ρ c - bendAt L w p ρ D Q (shareU ρ) ρ c ^ 2) :
    bowlBound (lossAt L w p ρ c) (slopeAt L w p ρ (shareU ρ) c) (slopeAt L w p ρ ρ c) (bendAt L w p ρ D Q (shareU ρ) (shareU ρ) c) (bendAt L w p ρ D Q (shareU ρ) ρ c)
      (bendAt L w p ρ D Q ρ ρ c) ≤ lossAt L w p ρ θ :=
  (bowl_low h1 hdet _ _ _ _ _).trans (cell_parabola hw hp hh h)

/-- What the package takes for a small rectangle with the half sides `a` and `b`, where the parabola need not be a bowl: each side by itself, and the two together at their worst. -/
noncomputable def boxBound (s gu gv uu uv vv a b : ℝ) : ℝ :=
  s - (|gu| * a + |gv| * b) + 1 / 2 * (min uu 0 * a ^ 2 + min vv 0 * b ^ 2 - 2 * max (|uv| - √(max uu 0 * max vv 0)) 0 * a * b)

lemma box_low (s gu gv uu uv vv : ℝ) {a b d e : ℝ} (hd : |d| ≤ a) (he : |e| ≤ b) :
    boxBound s gu gv uu uv vv a b ≤ s + (gu * d + gv * e) + 1 / 2 * (uu * d ^ 2 + 2 * uv * (d * e) + vv * e ^ 2) := by
  have a0 := (abs_nonneg d).trans hd
  have b0 := (abs_nonneg e).trans he
  have l1 : -(|gu| * a) ≤ gu * d := by
    have := neg_abs_le (gu * d)
    rw [abs_mul] at this
    linarith [mul_le_mul_of_nonneg_left hd (abs_nonneg gu)]
  have l2 : -(|gv| * b) ≤ gv * e := by
    have := neg_abs_le (gv * e)
    rw [abs_mul] at this
    linarith [mul_le_mul_of_nonneg_left he (abs_nonneg gv)]
  have sd : d ^ 2 ≤ a ^ 2 := sq_le_sq' (abs_le.mp hd).1 (abs_le.mp hd).2
  have se : e ^ 2 ≤ b ^ 2 := sq_le_sq' (abs_le.mp he).1 (abs_le.mp he).2
  have q1 : min uu 0 * a ^ 2 + max uu 0 * d ^ 2 ≤ uu * d ^ 2 := by
    have k : uu = min uu 0 + max uu 0 := by rw [min_add_max, add_zero]
    nlinarith [mul_le_mul_of_nonpos_left sd (min_le_right uu 0)]
  have q2 : min vv 0 * b ^ 2 + max vv 0 * e ^ 2 ≤ vv * e ^ 2 := by
    have k : vv = min vv 0 + max vv 0 := by rw [min_add_max, add_zero]
    nlinarith [mul_le_mul_of_nonpos_left se (min_le_right vv 0)]
  set A := max uu 0 with hA
  set B := max vv 0 with hB
  have A0 : 0 ≤ A := le_max_right _ _
  have B0 : 0 ≤ B := le_max_right _ _
  have q3 : 2 * √(A * B) * (|d| * |e|) ≤ A * d ^ 2 + B * e ^ 2 := by
    rw [sqrt_mul A0]
    have k := sq_nonneg (√A * |d| - √B * |e|)
    have k1 := sq_sqrt A0
    have k2 := sq_sqrt B0
    have k3 := sq_abs d
    have k4 := sq_abs e
    have : (√A * |d| - √B * |e|) ^ 2 = √A ^ 2 * |d| ^ 2 + √B ^ 2 * |e| ^ 2 - 2 * (√A * √B) * (|d| * |e|) := by ring
    rw [this, k1, k2, k3, k4] at k
    linarith
  have q4 : -(|uv| * (|d| * |e|)) ≤ uv * (d * e) := by
    have := neg_abs_le (uv * (d * e))
    rwa [abs_mul, abs_mul d e] at this
  have q5 : (|uv| - √(A * B)) * (|d| * |e|) ≤ max (|uv| - √(A * B)) 0 * (a * b) :=
    mul_le_mul (le_max_left _ _) (mul_le_mul hd he (abs_nonneg _) a0) (by positivity) (le_max_right _ _)
  unfold boxBound
  nlinarith

/-- The parabola over a small rectangle, as the package bounds it. -/
theorem cell_box (hw : ∀ i, 0 < w i) (hp : ∀ i, p i ∈ Icc (0 : ℝ) 1) (hh : ∀ z, HasDerivAt L.h' (h2 z) z) (h : Near L h2 ρ D Q c θ) {a b : ℝ} (ha : |θ.1 - c.1| ≤ a) (hb : |θ.2 - c.2| ≤ b) :
    boxBound (lossAt L w p ρ c) (slopeAt L w p ρ (shareU ρ) c) (slopeAt L w p ρ ρ c) (bendAt L w p ρ D Q (shareU ρ) (shareU ρ) c) (bendAt L w p ρ D Q (shareU ρ) ρ c)
      (bendAt L w p ρ D Q ρ ρ c) a b ≤ lossAt L w p ρ θ :=
  (box_low _ _ _ _ _ _ ha hb).trans (cell_parabola hw hp hh h)

/-! ## The rectangles of a search -/

/-- The `z` at the share `r` of the way, for ends that may be infinite: a share of 0 leaves its end out. -/
noncomputable def mixE (r : ℝ) (u v : EReal) : EReal := (if r < 1 then ((1 - r : ℝ) : EReal) * u else 0) + if 0 < r then (r : EReal) * v else 0

lemma mixE_coe {r : ℝ} (h0 : 0 ≤ r) (h1 : r ≤ 1) (u v : ℝ) : mixE r u v = (((1 - r) * u + r * v : ℝ) : EReal) := by
  rw [mixE, EReal.coe_add, EReal.coe_mul, EReal.coe_mul]
  congr 1
  · split_ifs with h
    · rfl
    · rw [show r = 1 by linarith]; simp
  · split_ifs with h
    · rfl
    · rw [show r = 0 by linarith]; simp

lemma mixE_mono (r : ℝ) {u u' v v' : EReal} (hu : u ≤ u') (hv : v ≤ v') : mixE r u v ≤ mixE r u' v' := by
  refine add_le_add ?_ ?_
  · split_ifs with h
    · exact mul_le_mul_of_nonneg_left hu (EReal.coe_nonneg.mpr (by linarith))
    · exact le_rfl
  · split_ifs with h
    · exact mul_le_mul_of_nonneg_left hv (EReal.coe_nonneg.mpr h.le)
    · exact le_rfl

/-- A rectangle `[u0, u1] × [v0, v1]` of the plane of `(u, v)` that is settled for the number `s`: it holds no member (`u < v`); or one of the bounds of Theorem 18 is `s` or above on it; or it
is cut in two, and both parts are settled. -/
inductive Settled (L : Law) (h2 : ℝ → ℝ) (w p ρ : ι → ℝ) (s : ℝ) : EReal → EReal → EReal → EReal → Prop
  | empty {u0 u1 v0 v1 : EReal} (h : v1 ≤ u0) : Settled L h2 w p ρ s u0 u1 v0 v1
  | range {u0 u1 v0 v1 : EReal} (h : s ≤ rangeBound L w p (fun i => mixE (ρ i) u0 v0) fun i => mixE (ρ i) u1 v1) : Settled L h2 w p ρ s u0 u1 v0 v1
  | box {c : ℝ × ℝ} {a b : ℝ} {Q : ι → ℝ} (hQ : ∀ i z, |z - mix ρ c i| ≤ (1 - ρ i) * a + ρ i * b → change L h2 z ≤ Q i)
      (h : s ≤ boxBound (lossAt L w p ρ c) (slopeAt L w p ρ (shareU ρ) c) (slopeAt L w p ρ ρ c) (bendAt L w p ρ (fun i => (1 - ρ i) * a + ρ i * b) Q (shareU ρ) (shareU ρ) c)
        (bendAt L w p ρ (fun i => (1 - ρ i) * a + ρ i * b) Q (shareU ρ) ρ c) (bendAt L w p ρ (fun i => (1 - ρ i) * a + ρ i * b) Q ρ ρ c) a b)
      {u0 u1 v0 v1 : EReal} (hu : ((c.1 - a : ℝ) : EReal) ≤ u0 ∧ u1 ≤ ((c.1 + a : ℝ) : EReal)) (hv : ((c.2 - b : ℝ) : EReal) ≤ v0 ∧ v1 ≤ ((c.2 + b : ℝ) : EReal)) :
      Settled L h2 w p ρ s u0 u1 v0 v1
  | bowl {c : ℝ × ℝ} {a b : ℝ} {Q : ι → ℝ} (hQ : ∀ i z, |z - mix ρ c i| ≤ (1 - ρ i) * a + ρ i * b → change L h2 z ≤ Q i)
      (h1 : 0 < bendAt L w p ρ (fun i => (1 - ρ i) * a + ρ i * b) Q (shareU ρ) (shareU ρ) c)
      (hdet : 0 < bendAt L w p ρ (fun i => (1 - ρ i) * a + ρ i * b) Q (shareU ρ) (shareU ρ) c * bendAt L w p ρ (fun i => (1 - ρ i) * a + ρ i * b) Q ρ ρ c -
        bendAt L w p ρ (fun i => (1 - ρ i) * a + ρ i * b) Q (shareU ρ) ρ c ^ 2)
      (h : s ≤ bowlBound (lossAt L w p ρ c) (slopeAt L w p ρ (shareU ρ) c) (slopeAt L w p ρ ρ c) (bendAt L w p ρ (fun i => (1 - ρ i) * a + ρ i * b) Q (shareU ρ) (shareU ρ) c)
        (bendAt L w p ρ (fun i => (1 - ρ i) * a + ρ i * b) Q (shareU ρ) ρ c) (bendAt L w p ρ (fun i => (1 - ρ i) * a + ρ i * b) Q ρ ρ c))
      {u0 u1 v0 v1 : EReal} (hu : ((c.1 - a : ℝ) : EReal) ≤ u0 ∧ u1 ≤ ((c.1 + a : ℝ) : EReal)) (hv : ((c.2 - b : ℝ) : EReal) ≤ v0 ∧ v1 ≤ ((c.2 + b : ℝ) : EReal)) :
      Settled L h2 w p ρ s u0 u1 v0 v1
  | cut_u (m : EReal) {u0 u1 v0 v1 : EReal} (h : Settled L h2 w p ρ s u0 m v0 v1) (h' : Settled L h2 w p ρ s m u1 v0 v1) : Settled L h2 w p ρ s u0 u1 v0 v1
  | cut_v (m : EReal) {u0 u1 v0 v1 : EReal} (h : Settled L h2 w p ρ s u0 u1 v0 m) (h' : Settled L h2 w p ρ s u0 u1 m v1) : Settled L h2 w p ρ s u0 u1 v0 v1

lemma near_box (h0 : ∀ i, 0 ≤ ρ i) (h1 : ∀ i, ρ i ≤ 1) {a b : ℝ} (hQ : ∀ i z, |z - mix ρ c i| ≤ (1 - ρ i) * a + ρ i * b → change L h2 z ≤ Q i)
    (ha : |θ.1 - c.1| ≤ a) (hb : |θ.2 - c.2| ≤ b) : Near L h2 ρ (fun i => (1 - ρ i) * a + ρ i * b) Q c θ := fun i => by
  refine ⟨?_, hQ i⟩
  have e : mix ρ θ i - mix ρ c i = (1 - ρ i) * (θ.1 - c.1) + ρ i * (θ.2 - c.2) := by simp only [mix]; ring
  rw [e]
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [abs_mul, abs_of_nonneg (sub_nonneg.mpr (h1 i))]; exact mul_le_mul_of_nonneg_left ha (sub_nonneg.mpr (h1 i))
  · rw [abs_mul, abs_of_nonneg (h0 i)]; exact mul_le_mul_of_nonneg_left hb (h0 i)

/-- No member in a settled rectangle has a sum of squares below its number. -/
theorem settled_bound (hw : ∀ i, 0 < w i) (hp : ∀ i, p i ∈ Icc (0 : ℝ) 1) (hh : ∀ z, HasDerivAt L.h' (h2 z) z) (h0 : ∀ i, 0 ≤ ρ i) (h1 : ∀ i, ρ i ≤ 1) {s : ℝ} {u0 u1 v0 v1 : EReal}
    (h : Settled L h2 w p ρ s u0 u1 v0 v1) {θ : ℝ × ℝ} (hθ : θ.1 < θ.2) (hu : u0 ≤ θ.1 ∧ (θ.1 : EReal) ≤ u1) (hv : v0 ≤ θ.2 ∧ (θ.2 : EReal) ≤ v1) : s ≤ lossAt L w p ρ θ := by
  have inside : ∀ {c x r : ℝ} {x0 x1 : EReal}, ((c - r : ℝ) : EReal) ≤ x0 ∧ x1 ≤ ((c + r : ℝ) : EReal) → x0 ≤ x ∧ (x : EReal) ≤ x1 → |x - c| ≤ r := by
    intro c x r x0 x1 h h'
    have k1 := EReal.coe_le_coe_iff.mp (h.1.trans h'.1)
    have k2 := EReal.coe_le_coe_iff.mp (h'.2.trans h.2)
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  induction h with
  | empty h => exact absurd (EReal.coe_le_coe_iff.mp (hv.2.trans (h.trans hu.1))) (not_le.mpr hθ)
  | range h =>
    refine h.trans (cell_range hw fun i => ?_)
    rw [mix, ← mixE_coe (h0 i) (h1 i)]
    exact ⟨mixE_mono _ hu.1 hv.1, mixE_mono _ hu.2 hv.2⟩
  | box hQ h hu' hv' => exact h.trans (cell_box hw hp hh (near_box h0 h1 hQ (inside hu' hu) (inside hv' hv)) (inside hu' hu) (inside hv' hv))
  | bowl hQ k1 kd h hu' hv' => exact h.trans (cell_bowl hw hp hh (near_box h0 h1 hQ (inside hu' hu) (inside hv' hv)) k1 kd)
  | cut_u m _ _ ih ih' =>
    rcases le_total (θ.1 : EReal) m with k | k
    · exact ih ⟨hu.1, k⟩ hv
    · exact ih' ⟨k, hu.2⟩ hv
  | cut_v m _ _ ih ih' =>
    rcases le_total (θ.2 : EReal) m with k | k
    · exact ih hu ⟨hv.1, k⟩
    · exact ih' hu ⟨k, hv.2⟩

/-- `b t`, for a `b` that may be infinite. -/
noncomputable def timesE (b : EReal) (t : ℝ) : EReal := b * (t : EReal)

/-- The least that `b (y - m)` can be for `m ≤ m1` and `b` from `b0` to `b1`, and the most for `m0 ≤ m`. -/
noncomputable def lowZ (y m1 b0 : ℝ) (b1 : EReal) : EReal := if 0 ≤ y - m1 then ((b0 * (y - m1) : ℝ) : EReal) else timesE b1 (y - m1)
noncomputable def highZ (y m0 b0 : ℝ) (b1 : EReal) : EReal := if 0 < y - m0 then timesE b1 (y - m0) else ((b0 * (y - m0) : ℝ) : EReal)

/-- The steep members: `z i = b (y i - m)` with `m` in `[m0, m1]` and `b` in `[b0, b1]`, where `b1` may be infinite. They are settled by part 1, or in two parts. -/
inductive SettledSteep (L : Law) (y w p : ι → ℝ) (s : ℝ) : ℝ → ℝ → ℝ → EReal → Prop
  | range {m0 m1 b0 : ℝ} {b1 : EReal} (h : s ≤ rangeBound L w p (fun i => lowZ (y i) m1 b0 b1) fun i => highZ (y i) m0 b0 b1) : SettledSteep L y w p s m0 m1 b0 b1
  | cut_m (m : ℝ) {m0 m1 b0 : ℝ} {b1 : EReal} (h : SettledSteep L y w p s m0 m b0 b1) (h' : SettledSteep L y w p s m m1 b0 b1) : SettledSteep L y w p s m0 m1 b0 b1
  | cut_b (b : ℝ) (hb : 0 ≤ b) {m0 m1 b0 : ℝ} {b1 : EReal} (h : SettledSteep L y w p s m0 m1 b0 (b : EReal)) (h' : SettledSteep L y w p s m0 m1 b b1) : SettledSteep L y w p s m0 m1 b0 b1

theorem settledSteep_bound (hw : ∀ i, 0 < w i) {s m0 m1 b0 : ℝ} {b1 : EReal} (h : SettledSteep L y w p s m0 m1 b0 b1) (hb0 : 0 ≤ b0) {m b : ℝ} (hm : m0 ≤ m ∧ m ≤ m1)
    (hb : b0 ≤ b ∧ (b : EReal) ≤ b1) : s ≤ loss w p fun i => L.F (b * (y i - m)) := by
  induction h with
  | @range m0 m1 b0 b1 h =>
    refine h.trans (cell_range hw fun i => ⟨?_, ?_⟩)
    · rw [lowZ]
      split_ifs with k
      · exact EReal.coe_le_coe_iff.mpr (mul_le_mul hb.1 (by linarith [hm.2]) k (hb0.trans hb.1))
      · push Not at k
        have k1 : b * (y i - m1) ≤ b * (y i - m) := mul_le_mul_of_nonneg_left (by linarith [hm.2]) (hb0.trans hb.1)
        refine le_trans ?_ (EReal.coe_le_coe_iff.mpr k1)
        rw [timesE, EReal.coe_mul]
        exact EReal.mul_le_mul_of_nonpos_right hb.2 (EReal.coe_nonpos.mpr k.le)
    · rw [highZ]
      split_ifs with k
      · have k1 : b * (y i - m) ≤ b * (y i - m0) := mul_le_mul_of_nonneg_left (by linarith [hm.1]) (hb0.trans hb.1)
        refine (EReal.coe_le_coe_iff.mpr k1).trans ?_
        rw [timesE, EReal.coe_mul]
        exact mul_le_mul_of_nonneg_right hb.2 (EReal.coe_nonneg.mpr k.le)
      · push Not at k
        have k1 : b * (y i - m) ≤ b * (y i - m0) := mul_le_mul_of_nonneg_left (by linarith [hm.1]) (hb0.trans hb.1)
        exact EReal.coe_le_coe_iff.mpr (k1.trans (mul_le_mul_of_nonpos_right hb.1 k))
  | cut_m m' _ _ ih ih' =>
    rcases le_total m m' with k | k
    · exact ih hb0 ⟨hm.1, k⟩ hb
    · exact ih' hb0 ⟨k, hm.2⟩ hb
  | cut_b b' hb' _ _ ih ih' =>
    rcases le_total b b' with k | k
    · exact ih hb0 hm ⟨hb.1, EReal.coe_le_coe_iff.mpr k⟩
    · exact ih' hb' hm ⟨k, hb.2⟩

/-! ## The cover -/

/-- Cuts of the line from one end to the other leave no gap. -/
lemma cut_finds (cut : ℕ → EReal) (n : ℕ) {x : EReal} (h0 : cut 0 ≤ x) (h1 : x ≤ cut (n + 1)) : ∃ k ≤ n, cut k ≤ x ∧ x ≤ cut (k + 1) := by
  induction n with
  | zero => exact ⟨0, le_rfl, h0, h1⟩
  | succ n ih =>
    rcases le_total x (cut (n + 1)) with k | k
    · obtain ⟨j, hj, h⟩ := ih k
      exact ⟨j, hj.trans n.le_succ, h⟩
    · exact ⟨n + 1, le_rfl, k, h1⟩

/-- The share of the way from the first age to the last. -/
noncomputable def shareOf (y : ι → ℝ) (i0 i1 i : ι) : ℝ := (y i - y i0) / (y i1 - y i0)

/-- **The proof that a fit is the best.** The line of `u` is cut at `cu 0 = -∞`, `cu 1 = U`, ..., `cu (n + 1) = ∞`, and that of `v` at `cv 0 = -∞`, ..., `cv m = V`, `cv (m + 1) = ∞`, with
`U < 0 < V`. All the rectangles between the cuts are settled for the number `s`, but the one with `u ≤ U` and `v ≥ V`; and in its place the steep members are, with `m` between the
first and the last age and `b` from `(V - U) / (y i1 - y i0)` up. Then every member has a sum of squares of at least `s`. -/
theorem squares_by_cells (hy : StrictMono y) (hw : ∀ i, 0 < w i) (hp : ∀ i, p i ∈ Icc (0 : ℝ) 1) (hh : ∀ z, HasDerivAt L.h' (h2 z) z) {i0 i1 : ι} (h01 : i0 < i1)
    (hall : ∀ i, i0 ≤ i ∧ i ≤ i1) {s U V : ℝ} (hU : U < 0) (hV : 0 < V) {cu cv : ℕ → EReal} {n m : ℕ} (u0 : cu 0 = ⊥) (uU : cu 1 = U) (un : cu (n + 1) = ⊤)
    (v0 : cv 0 = ⊥) (vV : cv m = V) (vm : cv (m + 1) = ⊤)
    (cells : ∀ k ≤ n, ∀ l ≤ m, ¬(k = 0 ∧ l = m) → Settled L h2 w p (shareOf y i0 i1) s (cu k) (cu (k + 1)) (cv l) (cv (l + 1)))
    (steep : SettledSteep L y w p s (y i0) (y i1) ((V - U) / (y i1 - y i0)) ⊤) {θ : ℝ × ℝ} (hθ : 0 < θ.2) : s ≤ loss w p (on L y θ) := by
  have wide : 0 < y i1 - y i0 := sub_pos.mpr (hy h01)
  set u := θ.2 * y i0 - θ.1 with hu
  set v := θ.2 * y i1 - θ.1 with hv
  have e2 : v - u = θ.2 * (y i1 - y i0) := by rw [hu, hv]; ring
  have huv : u < v := by have := mul_pos hθ wide; linarith
  have eon : on L y θ = fun i => L.F (mix (shareOf y i0 i1) (u, v) i) := funext fun i => by
    rw [on]; congr 1
    simp only [mix, shareOf, hu, hv]; field_simp; ring
  obtain ⟨k, hk, k1, k2⟩ := cut_finds cu n (x := (u : EReal)) (by rw [u0]; exact bot_le) (by rw [un]; exact le_top)
  obtain ⟨l, hl, l1, l2⟩ := cut_finds cv m (x := (v : EReal)) (by rw [v0]; exact bot_le) (by rw [vm]; exact le_top)
  by_cases corner : k = 0 ∧ l = m
  · obtain ⟨rfl, rfl⟩ := corner
    rw [zero_add, uU] at k2
    rw [vV] at l1
    have k2 := EReal.coe_le_coe_iff.mp k2
    have l1 := EReal.coe_le_coe_iff.mp l1
    -- its `z` is 0 between the ages
    have em : ∀ t, θ.2 * (t - θ.1 / θ.2) = θ.2 * t - θ.1 := fun t => by field_simp
    have b1 : y i0 ≤ θ.1 / θ.2 := by rw [le_div_iff₀ hθ]; linarith
    have b2 : θ.1 / θ.2 ≤ y i1 := by rw [div_le_iff₀ hθ]; linarith
    have b3 : (V - U) / (y i1 - y i0) ≤ θ.2 := by rw [div_le_iff₀ wide]; linarith
    have := settledSteep_bound hw steep (div_nonneg (by linarith) wide.le) ⟨b1, b2⟩ ⟨b3, le_top⟩
    simp only [em] at this
    exact this
  · rw [eon]
    refine settled_bound hw hp hh (fun i => ?_) (fun i => ?_) (cells k hk l hl corner) (θ := (u, v)) huv ⟨k1, k2⟩ ⟨l1, l2⟩
    · exact div_nonneg (sub_nonneg.mpr (hy.monotone (hall i).1)) wide.le
    · exact (div_le_one wide).mpr (sub_le_sub_right (hy.monotone (hall i).2) _)

/-- **The proof that a Weibull's fit is the best.** The rectangles of the cover are settled for the number `s` (`squares_by_cells`, with the logs of the ages). Then no Weibull has a sum of squares
below `s`: with `s` the fit's own less `e`, none is better than it by more than `e`. -/
theorem weibull_fit_by_cells {x : ι → ℝ} (hx : ∀ i, 0 < x i) (h : Points x w p) {i0 i1 : ι} (h01 : i0 < i1) (hall : ∀ i, i0 ≤ i ∧ i ≤ i1) {s U V : ℝ} (hU : U < 0) (hV : 0 < V)
    {cu cv : ℕ → EReal} {n m : ℕ} (u0 : cu 0 = ⊥) (uU : cu 1 = U) (un : cu (n + 1) = ⊤) (v0 : cv 0 = ⊥) (vV : cv m = V) (vm : cv (m + 1) = ⊤)
    (cells : ∀ k ≤ n, ∀ l ≤ m, ¬(k = 0 ∧ l = m) →
      Settled smallest (fun z => -exp z) w p (shareOf (fun i => log (x i)) i0 i1) s (cu k) (cu (k + 1)) (cv l) (cv (l + 1)))
    (steep : SettledSteep smallest (fun i => log (x i)) w p s (log (x i0)) (log (x i1)) ((V - U) / (log (x i1) - log (x i0))) ⊤) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    s ≤ squares x w p a b := by
  have hy : StrictMono fun i => log (x i) := fun i j hij => log_lt_log (hx i) (h.rises hij)
  have hh : ∀ z, HasDerivAt smallest.h' (-exp z) z := fun z => (hasDerivAt_exp z).const_sub 1
  have k := squares_by_cells (L := smallest) hy h.weight (fun i => ⟨h.nonneg i, (h.below i).le⟩) hh h01 hall hU hV u0 uU un v0 vV vm cells steep (θ := ofScale (a, b)) hb
  refine k.trans (le_of_eq ?_)
  refine Finset.sum_congr rfl fun i _ => ?_
  have e := weibull_member.dist (a, b) ⟨ha, hb⟩ (x i) (hx i)
  simp only at e
  rw [e]; rfl

end Surpyval.MeasureSquares

#print axioms Surpyval.MeasureSquares.cell_range
#print axioms Surpyval.MeasureSquares.cell_parabola
#print axioms Surpyval.MeasureSquares.cell_bowl
#print axioms Surpyval.MeasureSquares.cell_box
#print axioms Surpyval.MeasureSquares.settled_bound
#print axioms Surpyval.MeasureSquares.settledSteep_bound
#print axioms Surpyval.MeasureSquares.squares_by_cells
#print axioms Surpyval.MeasureSquares.weibull_fit_by_cells
