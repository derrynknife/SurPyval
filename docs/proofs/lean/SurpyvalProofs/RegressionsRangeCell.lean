import SurpyvalProofs.RegressionsCeilingWays

/-!
# The ceiling of a range over a cell

Part 5 of `docs/proofs/regressions.rst`, as the package works it out for the ranges of the data (`_Ranges` in `_baseline_cover.py`): `range_cell_most` is the parabola that it has above `c ω(d)`, `range_most` its bound of `d`, and `range_unclear` what it takes in a cell next to `b = 0`.
-/

open Real Set Filter Topology

namespace Surpyval.RegressionsRangeCell

open Surpyval.RegressionsBent Surpyval.RegressionsCurves Surpyval.RegressionsCeiling Surpyval.RegressionsCeilingWays

variable {C : Curve} {m : ℕ}

/-- A point of the cell: `x` with `|x_k| ≤ 1` along each edge. -/
def OnSquare (x : Fin m → ℝ) : Prop := ∀ k, |x k| ≤ 1

/-- How far a number with the slopes `V` along the edges moves. -/
def moveBy (V x : Fin m → ℝ) : ℝ := ∑ k, V k * x k

lemma moveBy_le (V : Fin m → ℝ) {x : Fin m → ℝ} (hx : OnSquare x) : |moveBy V x| ≤ ∑ k, |V k| :=
  (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => by rw [abs_mul]; exact mul_le_of_le_one_right (abs_nonneg _) (hx k))

/-- The square of a move, and the product of two, as sums over the edges: so the parabola of `range_cell_most` is `x'Mx / 2` with the matrix of the package. -/
lemma moveBy_mul (V W x : Fin m → ℝ) : moveBy V x * moveBy W x = ∑ k, ∑ l, x k * (V k * W l) * x l := by
  unfold moveBy; rw [Finset.sum_mul_sum]; exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => by ring

/-- Taylor's rule on the way from 0 to 1, from below as well. -/
lemma taylor_both {f f' f'' : ℝ → ℝ} {c : ℝ} (h1 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt f (f' t) t) (h2 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt f' (f'' t) t) (hc : ∀ t ∈ Icc (0 : ℝ) 1, |f'' t| ≤ c) : |f 1 - f 0 - f' 0| ≤ c / 2 := by
  have a := RegressionsCeiling.taylor_le (f := f) (f' := f') (f'' := f'') (x := 0) (w := 1) (c := c) (by simpa using h1) (by simpa using h2) (by simpa using fun t h h' => (abs_le.1 (hc t ⟨h, h'⟩)).2)
  have b := RegressionsCeiling.taylor_le (f := fun t => -f t) (f' := fun t => -f' t) (f'' := fun t => -f'' t) (x := 0) (w := 1) (c := c) (fun t ht => by simp only [zero_add, mul_one]; exact (h1 t ht).fun_neg) (fun t ht => by simp only [zero_add, mul_one]; exact (h2 t ht).fun_neg)
    (fun t ht => by have := (abs_le.1 (hc t ht)).1; simp only [zero_add, mul_one]; linarith)
  simp only [zero_add, mul_one, one_pow] at a b
  exact abs_le.2 ⟨by linarith, by linarith⟩

/-- What the package has of a range in a cell. The two ages are at `one` and `two` in the middle; along the edges the first moves by `V` and the second by `V + G`. `sq` and `cr` are the two numbers of the second slope of `d` in the middle, and `sqOff` and `crOff` how far each can be off. -/
structure RangeCell (C : Curve) (ψ2 ψ3 ψ4 : ℝ → ℝ) (one two : ℝ) (V G : Fin m → ℝ) (third fourth crOff : ℝ) : Prop where
  h2 : ∀ v, HasDerivAt C.ψ' (ψ2 v) v
  h3 : ∀ v, HasDerivAt ψ2 (ψ3 v) v
  h4 : ∀ v, HasDerivAt ψ3 (ψ4 v) v
  clear : one < two
  third_le : ∀ v ∈ Icc (one - ∑ k, |V k|) (two + ∑ k, |V k| + ∑ k, |G k|), |ψ3 v| ≤ third
  fourth_le : ∀ v ∈ Icc (one - ∑ k, |V k|) (two + ∑ k, |V k| + ∑ k, |G k|), |ψ4 v| ≤ fourth
  cross_le : ∀ v ∈ Icc (two - ∑ k, |V k| - ∑ k, |G k|) (two + ∑ k, |V k| + ∑ k, |G k|), |ψ2 v - ψ2 two| ≤ crOff

variable {ψ2 ψ3 ψ4 : ℝ → ℝ} {one two third fourth crOff : ℝ} {V G : Fin m → ℝ}

/-- How far the first number of the second slope can be off its value in the middle. -/
def sqOff (one two third fourth : ℝ) (V G : Fin m → ℝ) : ℝ := fourth * (max (two - one) 0 + ∑ k, |G k|) * ∑ k, |V k| + third * ∑ k, |G k|

/-- `d` at a point of the cell. -/
noncomputable def widthAt (C : Curve) (one two : ℝ) (V G x : Fin m → ℝ) : ℝ := C.ψ (two + (moveBy V x + moveBy G x)) - C.ψ (one + moveBy V x)

/-- The slopes of `d` along the edges, in the middle. -/
noncomputable def widthMoves (C : Curve) (one two : ℝ) (V G : Fin m → ℝ) (k : Fin m) : ℝ := C.ψ' two * (V k + G k) - C.ψ' one * V k

/-- The most that `d` can be off its line. -/
noncomputable def widthOff (ψ2 : ℝ → ℝ) (one two third fourth crOff : ℝ) (V G : Fin m → ℝ) : ℝ :=
  ((|ψ2 two - ψ2 one| + sqOff one two third fourth V G) * (∑ k, |V k|) ^ 2 + (|ψ2 two| + crOff) * (2 * (∑ k, |V k|) * (∑ k, |G k|) + (∑ k, |G k|) ^ 2)) / 2

/-- On the way from the middle to a point of the cell at which `b > 0`, the two ages keep their order and stay where the bounds are. -/
lemma on_way (hR : RangeCell C ψ2 ψ3 ψ4 one two V G third fourth crOff) {x : Fin m → ℝ} (hx : OnSquare x) (hb : one + moveBy V x < two + (moveBy V x + moveBy G x)) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) :
    one + t * moveBy V x < two + t * (moveBy V x + moveBy G x) ∧ one - ∑ k, |V k| ≤ one + t * moveBy V x ∧ two + t * (moveBy V x + moveBy G x) ≤ two + ∑ k, |V k| + ∑ k, |G k| ∧
      two - ∑ k, |V k| - ∑ k, |G k| ≤ two + t * (moveBy V x + moveBy G x) := by
  have a := abs_le.1 (moveBy_le V hx); have b := abs_le.1 (moveBy_le G hx)
  have w0 : 0 ≤ ∑ k, |V k| := Finset.sum_nonneg fun k _ => abs_nonneg _
  have g0 : 0 ≤ ∑ k, |G k| := Finset.sum_nonneg fun k _ => abs_nonneg _
  have key : ∀ {y B : ℝ}, 0 ≤ B → -B ≤ y ∧ y ≤ B → -B ≤ t * y ∧ t * y ≤ B := fun {y B} hB h => by
    constructor
    · nlinarith [mul_nonneg ht.1 (show 0 ≤ y + B by linarith [h.1]), mul_nonneg (sub_nonneg.2 ht.2) hB]
    · nlinarith [mul_nonneg ht.1 (show 0 ≤ B - y by linarith [h.2]), mul_nonneg (sub_nonneg.2 ht.2) hB]
  have k1 := key w0 a; have k2 := key g0 b
  have := hR.clear
  refine ⟨?_, by linarith, by rw [mul_add]; linarith, by rw [mul_add]; linarith⟩
  rcases ht.1.eq_or_lt with rfl | h
  · linarith
  · have : 0 < (1 - t) * (two - one) + t * (two + (moveBy V x + moveBy G x) - (one + moveBy V x)) := by
      have p1 := mul_nonneg (sub_nonneg.2 ht.2) (sub_pos.2 hR.clear).le
      have p2 := mul_pos h (sub_pos.2 hb); linarith
    linarith

/-- The two numbers of the second slope of `d` on the way. -/
lemma second_slope (hR : RangeCell C ψ2 ψ3 ψ4 one two V G third fourth crOff) {x : Fin m → ℝ} (hx : OnSquare x) (hb : one + moveBy V x < two + (moveBy V x + moveBy G x)) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) :
    |(ψ2 (two + t * (moveBy V x + moveBy G x)) - ψ2 (one + t * moveBy V x)) - (ψ2 two - ψ2 one)| ≤ sqOff one two third fourth V G ∧ |ψ2 (two + t * (moveBy V x + moveBy G x)) - ψ2 two| ≤ crOff := by
  set a := moveBy V x; set b := moveBy G x
  have ha : |a| ≤ ∑ k, |V k| := moveBy_le V hx; have hg : |b| ≤ ∑ k, |G k| := moveBy_le G hx
  have w0 : 0 ≤ ∑ k, |V k| := Finset.sum_nonneg fun k _ => abs_nonneg _
  have g0 : 0 ≤ ∑ k, |G k| := Finset.sum_nonneg fun k _ => abs_nonneg _
  refine ⟨?_, hR.cross_le _ ⟨(on_way hR hx hb ht).2.2.2, (on_way hR hx hb ht).2.2.1⟩⟩
  have f0 : 0 ≤ fourth := (abs_nonneg _).trans (hR.fourth_le one ⟨by linarith, by linarith [hR.clear]⟩)
  have t0 : 0 ≤ third := (abs_nonneg _).trans (hR.third_le one ⟨by linarith, by linarith [hR.clear]⟩)
  have slope : ∀ u ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t => ψ2 (two + t * (a + b)) - ψ2 (one + t * a)) ((ψ3 (two + u * (a + b)) - ψ3 (one + u * a)) * a + ψ3 (two + u * (a + b)) * b) u := fun u _ => (range_bend hR.h2 hR.h3 hR.h4 one two a b u).2.2.1
  have bound : ∀ u ∈ Icc (0 : ℝ) 1, |(ψ3 (two + u * (a + b)) - ψ3 (one + u * a)) * a + ψ3 (two + u * (a + b)) * b| ≤ sqOff one two third fourth V G := fun u hu => by
    obtain ⟨o1, o2, o3, o4⟩ := on_way hR hx hb hu
    refine ((range_bend hR.h2 hR.h3 hR.h4 one two a b u).2.2.2 (M4 := fourth) (M3 := third) (fun v hv => ?_) (hR.third_le _ ⟨o2.trans o1.le, o3⟩)).trans ?_
    · rw [uIcc_of_le o1.le] at hv; exact hR.fourth_le v ⟨o2.trans hv.1, hv.2.trans o3⟩
    · have wide : |two + u * (a + b) - (one + u * a)| ≤ max (two - one) 0 + ∑ k, |G k| := by
        rw [abs_of_pos (sub_pos.2 o1)]
        have : u * b ≤ ∑ k, |G k| := by
          have := abs_le.1 hg; nlinarith [mul_nonneg hu.1 (show 0 ≤ (∑ k, |G k|) - b by linarith), mul_nonneg (sub_nonneg.2 hu.2) g0]
        linarith [le_max_left (two - one) 0]
      unfold sqOff
      gcongr
  have := (convex_Icc (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ) (f := fun t => ψ2 (two + t * (a + b)) - ψ2 (one + t * a)) (fun u hu => (slope u hu).hasDerivWithinAt) bound (left_mem_Icc.2 zero_le_one) ht
  simp only [norm_eq_abs, zero_mul, add_zero, sub_zero] at this
  refine this.trans ?_
  rw [abs_of_nonneg ht.1]
  exact mul_le_of_le_one_right ((abs_nonneg _).trans (bound 0 (left_mem_Icc.2 zero_le_one))) ht.2

/-- `d` and its slope on the way. -/
lemma width_way (hR : RangeCell C ψ2 ψ3 ψ4 one two V G third fourth crOff) (x : Fin m → ℝ) (t : ℝ) :
    HasDerivAt (fun t => C.ψ (two + t * (moveBy V x + moveBy G x)) - C.ψ (one + t * moveBy V x)) (C.ψ' (two + t * (moveBy V x + moveBy G x)) * (moveBy V x + moveBy G x) - C.ψ' (one + t * moveBy V x) * moveBy V x) t ∧
    HasDerivAt (fun t => C.ψ' (two + t * (moveBy V x + moveBy G x)) * (moveBy V x + moveBy G x) - C.ψ' (one + t * moveBy V x) * moveBy V x)
      ((ψ2 (two + t * (moveBy V x + moveBy G x)) - ψ2 (one + t * moveBy V x)) * moveBy V x ^ 2 + ψ2 (two + t * (moveBy V x + moveBy G x)) * (2 * moveBy V x * moveBy G x + moveBy G x ^ 2)) t :=
  ⟨(range_bend hR.h2 hR.h3 hR.h4 one two _ _ t).2.1, (range_bend hR.h2 hR.h3 hR.h4 one two _ _ t).1⟩

lemma moves_line (x : Fin m → ℝ) : C.ψ' two * (moveBy V x + moveBy G x) - C.ψ' one * moveBy V x = moveBy (widthMoves C one two V G) x := by
  simp only [moveBy, widthMoves, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun k _ => by ring

/-- `d` is at most `off` from its line. -/
theorem width_off (hR : RangeCell C ψ2 ψ3 ψ4 one two V G third fourth crOff) {x : Fin m → ℝ} (hx : OnSquare x) (hb : one + moveBy V x < two + (moveBy V x + moveBy G x)) :
    |widthAt C one two V G x - (C.ψ two - C.ψ one) - moveBy (widthMoves C one two V G) x| ≤ widthOff ψ2 one two third fourth crOff V G := by
  have ha := moveBy_le V hx; have hg := moveBy_le G hx
  have w0 : 0 ≤ ∑ k, |V k| := Finset.sum_nonneg fun k _ => abs_nonneg _
  have g0 : 0 ≤ ∑ k, |G k| := Finset.sum_nonneg fun k _ => abs_nonneg _
  have T := taylor_both (fun t _ => (width_way hR x t).1) (fun t _ => (width_way hR x t).2)
    (c := (|ψ2 two - ψ2 one| + sqOff one two third fourth V G) * (∑ k, |V k|) ^ 2 + (|ψ2 two| + crOff) * (2 * (∑ k, |V k|) * (∑ k, |G k|) + (∑ k, |G k|) ^ 2)) fun t ht => by
      obtain ⟨s1, s2⟩ := second_slope hR hx hb ht
      refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
      · rw [abs_mul, abs_pow]
        refine mul_le_mul ?_ (pow_le_pow_left₀ (abs_nonneg _) ha 2) (by positivity) (add_nonneg (abs_nonneg _) ((abs_nonneg _).trans s1))
        have := abs_sub_abs_le_abs_sub (ψ2 (two + t * (moveBy V x + moveBy G x)) - ψ2 (one + t * moveBy V x)) (ψ2 two - ψ2 one); linarith
      · rw [abs_mul]
        refine mul_le_mul ?_ ?_ (abs_nonneg _) (add_nonneg (abs_nonneg _) ((abs_nonneg _).trans s2))
        · have := abs_sub_abs_le_abs_sub (ψ2 (two + t * (moveBy V x + moveBy G x))) (ψ2 two); linarith
        · refine (abs_add_le _ _).trans (add_le_add ?_ (by rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) hg 2))
          rw [abs_mul, abs_mul, abs_two]
          exact mul_le_mul (mul_le_mul_of_nonneg_left ha zero_le_two) hg (abs_nonneg _) (by positivity)
  simp only [one_mul, zero_mul, add_zero] at T
  rw [moves_line] at T
  exact T

/-- **The bound of `d` in the cell**: by the ends' own extremes, and by the range times the largest slope `S`. -/
theorem range_most {x : Fin m → ℝ} (hx : OnSquare x) (hb : one + moveBy V x < two + (moveBy V x + moveBy G x)) {S : ℝ} (hS : ∀ v ∈ Icc (one - ∑ k, |V k|) (two + ∑ k, |V k| + ∑ k, |G k|), C.ψ' v ≤ S) :
    widthAt C one two V G x ≤ min (C.ψ (two + ∑ k, |V k| + ∑ k, |G k|) - C.ψ (one - ∑ k, |V k|)) ((max (two - one) 0 + ∑ k, |G k|) * S) := by
  have a := abs_le.1 (moveBy_le V hx); have b := abs_le.1 (moveBy_le G hx)
  have g0 : 0 ≤ ∑ k, |G k| := Finset.sum_nonneg fun k _ => abs_nonneg _
  have rise : Monotone C.ψ := monotone_of_deriv_nonneg (fun v => (C.slope v).differentiableAt) fun v => by rw [(C.slope v).deriv]; exact (C.pos v).le
  unfold widthAt
  refine le_min (sub_le_sub (rise (by linarith)) (rise (by linarith))) ?_
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope C.ψ C.ψ' hb (fun v _ => (C.slope v).continuousAt.continuousWithinAt) fun v _ => C.slope v
  have d0 := sub_pos.2 hb
  rw [eq_div_iff d0.ne'] at e
  rw [← e, mul_comm]
  have s1 := hS c ⟨by linarith [hc.1], by linarith [hc.2]⟩
  have p := C.pos c
  exact mul_le_mul (by linarith [le_max_left (two - one) 0]) s1 p.le (add_nonneg (le_max_right _ _) g0)

/-- Minus the second slope of `ω` falls in `d`, so that at the most of `d` it is the least. -/
lemma bend_falls {d e : ℝ} (hd : 0 < d) (hde : d ≤ e) : omegaSlope e * (1 + omegaSlope e) ≤ omegaSlope d * (1 + omegaSlope d) := by
  have s := (omega_slope hd).2; have s' := (omega_slope (hd.trans_le hde)).2
  have : omegaSlope e ≤ omegaSlope d := by
    unfold omegaSlope
    exact div_le_div₀ (exp_pos _).le (exp_le_exp.2 (by linarith)) (omega_arg hd) (by linarith [exp_le_exp.2 (by linarith : -e ≤ -d)])
  exact mul_le_mul this (by linarith) (by linarith) s.le

/-- The same number as the package has it. -/
lemma bend_form {d : ℝ} (h : 0 < d) : omegaSlope d * (1 + omegaSlope d) = exp (-d) / (1 - exp (-d)) ^ 2 ∧ omegaSlope d = 1 / (exp d - 1) := by
  have q := omega_arg h
  have e : exp d * exp (-d) = 1 := by rw [← exp_add, add_neg_cancel, exp_zero]
  have q' : 0 < exp d - 1 := by linarith [add_one_lt_exp h.ne']
  constructor
  · unfold omegaSlope; field_simp; ring
  · unfold omegaSlope; rw [div_eq_div_iff q.ne' q'.ne']; linarith

/-- **The parabola above a range in a cell** (Part 5 of regressions.rst; the package's `_Ranges.most`). In a cell whose middle has `b > 0`, at each of its points `x` with `b > 0`, for a number `c` between `low ≥ 0` and `high`, any `k > 0` and any share between 0 and 1: `c ω(d)` is at most its value and slope in the middle, half of a form of degree two in `x`, and half of `high · K (1/share - 1) off²`. `K` is minus the second slope of `ω` at the most that `d` can be. -/
theorem range_cell_most (hR : RangeCell C ψ2 ψ3 ψ4 one two V G third fourth crOff) {most : ℝ} (hmost : ∀ y : Fin m → ℝ, OnSquare y → one + moveBy V y < two + (moveBy V y + moveBy G y) → widthAt C one two V G y ≤ most)
    {low high c k share : ℝ} (h0 : 0 ≤ low) (hl : low ≤ c) (hh : c ≤ high) (hk : 0 < k) (s0 : 0 < share) (s1 : share < 1) {x : Fin m → ℝ} (hx : OnSquare x) (hb : one + moveBy V x < two + (moveBy V x + moveBy G x)) :
    c * omega (widthAt C one two V G x) ≤ c * omega (C.ψ two - C.ψ one) + c * omegaSlope (C.ψ two - C.ψ one) * moveBy (widthMoves C one two V G) x +
      (omegaSlope (C.ψ two - C.ψ one) *
          (((low + high) / 2 * (ψ2 two - ψ2 one) + (high * sqOff one two third fourth V G + (high - low) / 2 * |ψ2 two - ψ2 one|) + k * (high * crOff + (high - low) / 2 * |ψ2 two|)) * moveBy V x ^ 2 +
            2 * ((low + high) / 2 * ψ2 two) * (moveBy V x * moveBy G x) + ((low + high) / 2 * ψ2 two + (1 + 1 / k) * (high * crOff + (high - low) / 2 * |ψ2 two|)) * moveBy G x ^ 2) -
        low * (omegaSlope most * (1 + omegaSlope most)) * (1 - share) * moveBy (widthMoves C one two V G) x ^ 2) / 2 +
      high * (omegaSlope most * (1 + omegaSlope most)) * (1 / share - 1) * widthOff ψ2 one two third fourth crOff V G ^ 2 / 2 := by
  have c0 : 0 ≤ c := h0.trans hl
  have rise : StrictMono C.ψ := strictMono_of_deriv_pos fun v => by rw [(C.slope v).deriv]; exact C.pos v
  have d0 : 0 < C.ψ two - C.ψ one := sub_pos.2 (rise hR.clear)
  have dx : 0 < widthAt C one two V G x := sub_pos.2 (rise hb)
  set K := omegaSlope most * (1 + omegaSlope most) with hK
  set a := moveBy V x with ha
  set b := moveBy G x with hbb
  set L := moveBy (widthMoves C one two V G) x with hL
  set S := omegaSlope (C.ψ two - C.ψ one) with hS
  have S0 : 0 < S := (omega_slope d0).2
  have m0 : 0 < most := dx.trans_le (hmost x hx hb)
  have K0 : 0 < K := (omega_bend m0).2
  set η := widthAt C one two V G x - (C.ψ two - C.ψ one) - L with hη
  have off := width_off hR hx hb
  have eW : widthAt C one two V G x = C.ψ two - C.ψ one + (L + η) := by rw [hη]; ring
  have mst : C.ψ two - C.ψ one ≤ most := by
    have z : ∀ V : Fin m → ℝ, moveBy V (fun _ => 0) = 0 := fun V => by simp [moveBy]
    have := hmost (fun _ => 0) (fun k => by simp) (by rw [z, z]; simpa using hR.clear)
    simpa [widthAt, z] using this
  -- `ω` is below its tangent less a parabola
  have B := omega_below (ξ := L) (η := η) (e := widthOff ψ2 one two third fourth crOff V G) (k := K) (ε := share) d0 (by rw [← eW]; exact dx) off K0.le (fun t ht => by
    refine bend_falls ?_ ?_
    · have e : C.ψ two - C.ψ one + t * (L + η) = (1 - t) * (C.ψ two - C.ψ one) + t * widthAt C one two V G x := by rw [eW]; ring
      rw [e]
      rcases ht.1.eq_or_lt with rfl | h
      · simpa using d0
      · have := mul_pos h dx; have := mul_nonneg (sub_nonneg.2 ht.2) d0.le; linarith
    · have e : C.ψ two - C.ψ one + t * (L + η) = (1 - t) * (C.ψ two - C.ψ one) + t * widthAt C one two V G x := by rw [eW]; ring
      rw [e]
      nlinarith [mul_le_mul_of_nonneg_left (hmost x hx hb) ht.1, mul_le_mul_of_nonneg_left mst (sub_nonneg.2 ht.2)]) s0 s1
  rw [← eW] at B
  -- `c` times what `d` is off its line, by Taylor's rule
  set Q := ((low + high) / 2 * (ψ2 two - ψ2 one) + (high * sqOff one two third fourth V G + (high - low) / 2 * |ψ2 two - ψ2 one|) + k * (high * crOff + (high - low) / 2 * |ψ2 two|)) * a ^ 2 +
            2 * ((low + high) / 2 * ψ2 two) * (a * b) + ((low + high) / 2 * ψ2 two + (1 + 1 / k) * (high * crOff + (high - low) / 2 * |ψ2 two|)) * b ^ 2 with hQ
  have near : |c - (low + high) / 2| ≤ (high - low) / 2 := abs_le.2 ⟨by linarith, by linarith⟩
  have one_ : ∀ {q q0 e : ℝ}, |q - q0| ≤ e → |c * q - (low + high) / 2 * q0| ≤ high * e + (high - low) / 2 * |q0| := fun {q q0 e} h => by
    have : c * q - (low + high) / 2 * q0 = c * (q - q0) + (c - (low + high) / 2) * q0 := by ring
    rw [this]
    refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
    · rw [abs_mul, abs_of_nonneg c0]; exact mul_le_mul hh h (abs_nonneg _) (c0.trans hh)
    · rw [abs_mul]; exact mul_le_mul_of_nonneg_right near (abs_nonneg _)
  have mix : |2 * a * b + b ^ 2| ≤ k * a ^ 2 + (1 + 1 / k) * b ^ 2 := by
    have p1 : 0 ≤ (k * a - b) ^ 2 / k := by positivity
    have p2 : 0 ≤ (k * a + b) ^ 2 / k := by positivity
    have e1 : (k * a - b) ^ 2 / k = k * a ^ 2 - 2 * a * b + 1 / k * b ^ 2 := by field_simp; ring
    have e2 : (k * a + b) ^ 2 / k = k * a ^ 2 + 2 * a * b + 1 / k * b ^ 2 := by field_simp; ring
    rw [e1] at p1; rw [e2] at p2
    exact abs_le.2 ⟨by nlinarith [sq_nonneg b], by nlinarith [sq_nonneg b]⟩
  have T := RegressionsCeiling.taylor_le (x := 0) (w := 1) (c := Q) (f := fun t => c * (C.ψ (two + t * (a + b)) - C.ψ (one + t * a))) (f' := fun t => c * (C.ψ' (two + t * (a + b)) * (a + b) - C.ψ' (one + t * a) * a))
    (f'' := fun t => c * ((ψ2 (two + t * (a + b)) - ψ2 (one + t * a)) * a ^ 2 + ψ2 (two + t * (a + b)) * (2 * a * b + b ^ 2)))
    (fun t _ => (width_way hR x _).1.const_mul c) (fun t _ => (width_way hR x _).2.const_mul c) (fun t ht => by
      simp only [zero_add, mul_one]
      obtain ⟨t1, t2⟩ := second_slope hR hx hb ht
      have u1 := (abs_le.1 (one_ t1)).2
      have u2 := one_ t2
      set Y := ψ2 (two + t * (a + b)) with hY
      set X := Y - ψ2 (one + t * a) with hX
      have v1 := mul_le_mul_of_nonneg_right u1 (sq_nonneg a)
      have v2 : (c * Y - (low + high) / 2 * ψ2 two) * (2 * a * b + b ^ 2) ≤ (high * crOff + (high - low) / 2 * |ψ2 two|) * (k * a ^ 2 + (1 + 1 / k) * b ^ 2) :=
        (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul u2 mix (abs_nonneg _) ((abs_nonneg _).trans u2))
      rw [hQ]; linarith)
  simp only [zero_add, mul_one, one_mul, zero_mul, add_zero, one_pow] at T
  have eL : C.ψ' two * (a + b) - C.ψ' one * a = L := moves_line x
  rw [eL] at T
  have E : c * η ≤ Q / 2 := by
    have e : widthAt C one two V G x = C.ψ (two + (a + b)) - C.ψ (one + a) := rfl
    rw [← e] at T
    rw [hη]; linarith
  -- together
  have r1 := mul_le_mul_of_nonneg_left B c0
  have r2 := mul_le_mul_of_nonneg_left E S0.le
  have r3 : low * (K * ((1 - share) * L ^ 2)) ≤ c * (K * ((1 - share) * L ^ 2)) := mul_le_mul_of_nonneg_right hl (mul_nonneg K0.le (mul_nonneg (by linarith) (sq_nonneg _)))
  have r4 : c * (K * ((1 / share - 1) * widthOff ψ2 one two third fourth crOff V G ^ 2)) ≤ high * (K * ((1 / share - 1) * widthOff ψ2 one two third fourth crOff V G ^ 2)) :=
    mul_le_mul_of_nonneg_right hh (mul_nonneg K0.le (mul_nonneg (by rw [sub_nonneg, one_le_div s0]; exact s1.le) (sq_nonneg _)))
  linarith

/-- In a cell that is not clear of `b = 0` the package takes for `ω` the most that it can be, with no slope and no bend. -/
theorem range_unclear {d most c : ℝ} (hd : 0 < d) (hm : d ≤ most) (hc : 0 ≤ c) : c * omega d ≤ c * omega most :=
  mul_le_mul_of_nonneg_left (omega_concave_rises.2.monotoneOn hd (hd.trans_le hm) hm) hc

end Surpyval.RegressionsRangeCell

#print axioms Surpyval.RegressionsRangeCell.width_off
#print axioms Surpyval.RegressionsRangeCell.range_most
#print axioms Surpyval.RegressionsRangeCell.range_cell_most
#print axioms Surpyval.RegressionsRangeCell.range_unclear
