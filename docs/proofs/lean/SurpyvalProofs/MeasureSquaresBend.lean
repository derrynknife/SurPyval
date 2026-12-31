import SurpyvalProofs.MeasureSquaresCells

/-!
# How fast the second slope of a square can change, for the two-parameter Weibull

The number that Theorem 18 of `docs/proofs/other_measures.rst` takes for the highest value of `3 |φ φ'| + |φ''|` over a range of `z`, for the law of a Weibull, the smallest extreme value. The page
says of its value over the whole line, 0.60, that it was worked out numerically. Here both are shown: `change_everywhere`, that it is at most 0.60 at every `z` (its highest value is 0.5891...), and
`change_between`, the number that the package works out for a range from its two ends and its highest density. So the numbers `Q i` that the rectangles of `MeasureSquaresCells.lean` ask for can be these.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureSquares

open FirstPageLaw FirstPageRows FirstPageFamilies FirstPageMembers

/-- The second slope of the log density. -/
noncomputable def smallestBend (z : ℝ) : ℝ := -exp z

lemma smallest_bend (z : ℝ) : HasDerivAt smallest.h' (smallestBend z) z := (hasDerivAt_exp z).const_sub 1

/-- `t e^(-t)`. -/
noncomputable def tilted (t : ℝ) : ℝ := t * exp (-t)

lemma tilted_pos {t : ℝ} (ht : 0 < t) : 0 < tilted t := mul_pos ht (exp_pos _)

lemma change_smallest (z : ℝ) : change smallest smallestBend z = 3 * tilted (exp z) ^ 2 * |1 - exp z| + tilted (exp z) * |1 - 3 * exp z + exp z ^ 2| := by
  have e : smallest.φ z = tilted (exp z) := by show exp (z - exp z) = exp z * exp (-exp z); rw [← exp_add]; ring_nf
  have p := tilted_pos (exp_pos z)
  unfold change
  rw [e]
  show 3 * |tilted (exp z) * (tilted (exp z) * (1 - exp z))| + |tilted (exp z) * ((1 - exp z) ^ 2 + -exp z)| = _
  rw [abs_mul, abs_mul, abs_mul, abs_of_pos p, show (1 - exp z) ^ 2 + -exp z = 1 - 3 * exp z + exp z ^ 2 by ring]
  ring

/-- `t e^(-t)` falls from 1 on. -/
lemma tilted_falls {s t : ℝ} (hs : 1 ≤ s) (hst : s ≤ t) : tilted t ≤ tilted s := by
  unfold tilted
  have k := add_one_le_exp (t - s)
  have e : exp (-s) = exp (-t) * exp (t - s) := by rw [← exp_add]; ring_nf
  rw [e]
  have h1 : t ≤ s * exp (t - s) := by nlinarith
  calc t * exp (-t) ≤ s * exp (t - s) * exp (-t) := mul_le_mul_of_nonneg_right h1 (exp_pos _).le
    _ = _ := by ring

lemma tilted_at {t c r : ℝ} (h : r ≤ exp t) (hc : t ≤ c * r) (h0 : 0 ≤ c) : tilted t ≤ c := by
  unfold tilted
  rw [exp_neg, ← div_eq_mul_inv, div_le_iff₀ (exp_pos t)]
  exact hc.trans (mul_le_mul_of_nonneg_left h h0)

/-- `e^x` is above the start of its series, for every `x`. -/
lemma series_le_exp (x : ℝ) : 1 + x + x ^ 2 / 2 + x ^ 3 / 6 ≤ exp x := by
  have d : ∀ x, HasDerivAt (fun x => exp (-x) * (1 + x + x ^ 2 / 2 + x ^ 3 / 6)) (exp (-x) * (-(x ^ 3 / 6))) x := fun x => by
    have d1 : HasDerivAt (fun x : ℝ => 1 + x + x ^ 2 / 2 + x ^ 3 / 6) (1 + x + x ^ 2 / 2) x :=
      ((((hasDerivAt_id x).const_add 1).add ((hasDerivAt_pow 2 x).div_const 2)).add ((hasDerivAt_pow 3 x).div_const 6)).congr_deriv (by push_cast; ring)
    refine ((hasDerivAt_neg x).exp.mul d1).congr_deriv ?_
    ring
  have top : exp (-x) * (1 + x + x ^ 2 / 2 + x ^ 3 / 6) ≤ 1 := by
    have e0 : exp (-0) * (1 + 0 + 0 ^ 2 / 2 + 0 ^ 3 / 6) = (1:ℝ) := by simp
    rcases le_total 0 x with h | h
    · have := antitoneOn_of_deriv_nonpos (convex_Ici (0:ℝ)) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt)
        (fun x hx => by
          rw [interior_Ici] at hx
          have hx : 0 < x := hx
          rw [(d x).deriv]
          exact mul_nonpos_of_nonneg_of_nonpos (exp_pos _).le (by have := pow_pos hx 3; linarith)) (mem_Ici.mpr le_rfl) (mem_Ici.mpr h) h
      simpa only [e0] using this
    · have := monotoneOn_of_deriv_nonneg (convex_Iic (0:ℝ)) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt)
        (fun x hx => by
          rw [interior_Iic] at hx
          have hx : x < 0 := hx
          rw [(d x).deriv]
          have : x ^ 3 ≤ 0 := by have := mul_nonneg_of_nonpos_of_nonpos hx.le hx.le; nlinarith
          exact mul_nonneg (exp_pos _).le (by linarith)) (mem_Iic.mpr h) (mem_Iic.mpr le_rfl) h
      simpa only [e0] using this
  have := mul_le_mul_of_nonneg_left top (exp_pos x).le
  rw [← mul_assoc, ← exp_add, add_neg_cancel, exp_zero, one_mul, mul_one] at this
  exact this

/-- The bound in `t = e^z`. -/
lemma change_poly {t : ℝ} (ht : 0 < t) : 3 * tilted t ^ 2 * |1 - t| + tilted t * |1 - 3 * t + t ^ 2| ≤ 0.60 := by
  have T0 := tilted_pos ht
  have e1 := exp_one_gt_d9
  have E1 : exp (1:ℝ) = exp 1 := rfl
  -- a bound `c` of `t e^(-t)`, and what is left to look at
  have put : ∀ {c A B : ℝ}, tilted t ≤ c → 0 ≤ c → |1 - t| ≤ A → |1 - 3 * t + t ^ 2| ≤ B → 3 * c ^ 2 * A + c * B ≤ 0.60 → 3 * tilted t ^ 2 * |1 - t| + tilted t * |1 - 3 * t + t ^ 2| ≤ 0.60 :=
    fun {c A B} hc c0 hA hB h => by
      have h1 : tilted t ^ 2 ≤ c ^ 2 := pow_le_pow_left₀ T0.le hc 2
      have h2 := mul_le_mul (mul_le_mul_of_nonneg_left h1 zero_le_three) hA (abs_nonneg _) (by positivity)
      have h3 := mul_le_mul hc hB (abs_nonneg _) c0
      linarith
  have small : tilted t ≤ t := by
    unfold tilted
    exact mul_le_of_le_one_right ht.le (exp_le_one_iff.mpr (by linarith))
  rcases le_total t 0.43 with h | h
  · -- next to 0
    rcases le_total 0 (1 - 3 * t + t ^ 2) with k | k
    · refine put small ht.le (le_of_eq (abs_of_nonneg (by linarith))) (le_of_eq (abs_of_nonneg k)) ?_
      nlinarith [pow_pos ht 2, pow_pos ht 3]
    · refine put small ht.le (le_of_eq (abs_of_nonneg (by linarith))) (le_of_eq (abs_of_nonpos k)) ?_
      nlinarith [pow_pos ht 2, pow_pos ht 3, mul_pos ht ht]
  have T1 : tilted t ≤ 0.368 := by
    have : tilted t ≤ tilted 1 := by
      unfold tilted
      have k := add_one_le_exp (t - 1)
      have e : exp (-1) = exp (-t) * exp (t - 1) := by rw [← exp_add]; ring_nf
      rw [one_mul, e, mul_comm]
      exact mul_le_mul_of_nonneg_left (by linarith) (exp_pos _).le
    exact this.trans (tilted_at (r := 2.7182818283) (by linarith) (by norm_num) (by norm_num))
  rcases le_total t 1 with h1 | h1
  · -- up to 1
    have k : 1 - 3 * t + t ^ 2 ≤ 0 := by nlinarith
    refine put T1 (by norm_num) (le_of_eq (abs_of_nonneg (by linarith))) (le_of_eq (abs_of_nonpos k)) ?_
    nlinarith
  rcases le_total t 2 with h2 | h2
  · -- up to 2, where the highest value is: by the tangent of `t e^(-t)` at 3 / 2
    have E : (4.4816:ℝ) ≤ exp (3 / 2) := by
      have : exp (3 / 2) ^ 2 = exp 1 ^ 3 := by rw [← exp_natCast_mul, ← exp_natCast_mul]; norm_num
      by_contra no
      push Not at no
      have h3 := pow_lt_pow_left₀ no (exp_pos _).le two_ne_zero
      rw [this] at h3
      have h4 : (2.7182818283:ℝ) ^ 3 ≤ exp 1 ^ 3 := pow_le_pow_left₀ (by norm_num) e1.le 3
      norm_num at h3 h4
      linarith
    have line : tilted t ≤ 0.2232 * (9 / 4 - t / 2) := by
      have k := series_le_exp (t - 3 / 2)
      have k2 : t ≤ exp (t - 3 / 2) * (9 / 4 - t / 2) := by
        have p : 0 ≤ 9 / 4 - t / 2 := by linarith
        refine le_trans ?_ (mul_le_mul_of_nonneg_right k p)
        have hx : -(1 / 2) ≤ t - 3 / 2 ∧ t - 3 / 2 ≤ 1 / 2 := ⟨by linarith, by linarith⟩
        have e : (1 + (t - 3 / 2) + (t - 3 / 2) ^ 2 / 2 + (t - 3 / 2) ^ 3 / 6) * (9 / 4 - t / 2) = t + (t - 3 / 2) ^ 2 * (1 / 4 - (t - 3 / 2) ^ 2 / 12) := by ring
        rw [e]
        have : 0 ≤ (t - 3 / 2) ^ 2 * (1 / 4 - (t - 3 / 2) ^ 2 / 12) := mul_nonneg (sq_nonneg _) (by nlinarith)
        linarith
      have k3 : tilted t ≤ exp (-(3 / 2)) * (9 / 4 - t / 2) := by
        unfold tilted
        have e : exp (-(3 / 2)) = exp (-t) * exp (t - 3 / 2) := by rw [← exp_add]; ring_nf
        rw [e, mul_comm t, mul_assoc]
        exact mul_le_mul_of_nonneg_left k2 (exp_pos _).le
      have k4 : exp (-(3 / 2)) ≤ 0.2232 := by
        rw [exp_neg, inv_le_comm₀ (exp_pos _) (by norm_num)]
        exact le_trans (by norm_num) E
      exact k3.trans (mul_le_mul_of_nonneg_right k4 (by linarith))
    have k : 1 - 3 * t + t ^ 2 ≤ 0 := by nlinarith
    refine put line (by linarith) (le_of_eq (abs_of_nonpos (by linarith))) (le_of_eq (abs_of_nonpos k)) ?_
    nlinarith [sq_nonneg (t - 1.565), mul_nonneg (sub_nonneg.mpr h1) (sq_nonneg (t - 1.565)), mul_nonneg (sub_nonneg.mpr h2) (sq_nonneg (t - 1.565))]
  have pw : ∀ (n : ℕ) {c : ℝ}, 0 ≤ c → c ≤ 2.7182818283 ^ n → c ≤ exp n := fun n c c0 hc => by
    have : exp (n:ℝ) = exp 1 ^ n := by rw [← exp_natCast_mul, mul_one]
    rw [this]; exact hc.trans (pow_le_pow_left₀ (by norm_num) e1.le n)
  rcases le_total t (5 / 2) with h3 | h3
  · have T2 : tilted t ≤ 0.271 := (tilted_falls one_le_two h2).trans (tilted_at (r := 7.389) (by have := pw 2 (c := 7.389) (by norm_num) (by norm_num); simpa using this) (by linarith) (by norm_num))
    have k : 1 - 3 * t + t ^ 2 ≤ 0 := by nlinarith
    refine put T2 (by norm_num) (le_of_eq (abs_of_nonpos (by linarith))) (le_of_eq (abs_of_nonpos k)) ?_
    nlinarith
  rcases le_total t 3 with h4 | h4
  · have E : (12.18:ℝ) ≤ exp (5 / 2) := by
      have : exp (5 / 2) ^ 2 = exp 1 ^ 5 := by rw [← exp_natCast_mul, ← exp_natCast_mul]; norm_num
      by_contra no
      push Not at no
      have h3 := pow_lt_pow_left₀ no (exp_pos _).le two_ne_zero
      rw [this] at h3
      have h4 : (2.7182818283:ℝ) ^ 5 ≤ exp 1 ^ 5 := pow_le_pow_left₀ (by norm_num) e1.le 5
      norm_num at h3 h4
      linarith
    have T2 : tilted t ≤ 0.206 := (tilted_falls (by norm_num) h3).trans (tilted_at E (by linarith) (by norm_num))
    refine put T2 (by norm_num) (A := 2) (B := 1) (by rw [abs_of_nonpos (by linarith)]; linarith) (abs_le.mpr ⟨by nlinarith, by nlinarith⟩) (by norm_num)
  · have T2 : tilted t ≤ 0.15 := (tilted_falls (by norm_num) h4).trans (tilted_at (r := 20.08) (by have := pw 3 (c := 20.08) (by norm_num) (by norm_num); simpa using this) (by linarith) (by norm_num))
    have k : 0 ≤ 1 - 3 * t + t ^ 2 := by nlinarith
    rcases le_total t (33 / 10) with h5 | h5
    · refine put T2 (by norm_num) (le_of_eq (abs_of_nonpos (by linarith))) (le_of_eq (abs_of_nonneg k)) ?_
      nlinarith
    · -- far out
      rw [abs_of_nonpos (by linarith : 1 - t ≤ 0), abs_of_nonneg k]
      have s1 : 3 * tilted t ^ 2 * -(1 - t) ≤ tilted t * (0.45 * (t - 1)) := by
        have := mul_le_mul_of_nonneg_left T2 (mul_nonneg T0.le (show 0 ≤ t - 1 by linarith))
        nlinarith
      have E : (90:ℝ) ≤ exp (9 / 2) := by
        have : exp (9 / 2) ^ 2 = exp 1 ^ 9 := by rw [← exp_natCast_mul, ← exp_natCast_mul]; norm_num
        by_contra no
        push Not at no
        have h3 := pow_lt_pow_left₀ no (exp_pos _).le two_ne_zero
        rw [this] at h3
        have h4 : (2.7182818283:ℝ) ^ 9 ≤ exp 1 ^ 9 := pow_le_pow_left₀ (by norm_num) e1.le 9
        norm_num at h3 h4
        linarith
      set x := t - 9 / 2 with hx
      have xl : -(6 / 5) ≤ x := by rw [hx]; linarith
      have c0 : 0 ≤ 1 + x + x ^ 2 / 2 + x ^ 3 / 6 := by nlinarith [sq_nonneg (x + 1), sq_nonneg x, mul_nonneg (show 0 ≤ x + 6 / 5 by linarith) (sq_nonneg x)]
      have big : 90 * (1 + x + x ^ 2 / 2 + x ^ 3 / 6) ≤ exp t := by
        have e : exp t = exp (9 / 2) * exp x := by rw [← exp_add, hx]; congr 1; ring
        rw [e]
        exact mul_le_mul E (series_le_exp x) c0 (exp_pos _).le
      have poly : t * (0.45 * (t - 1) + (1 - 3 * t + t ^ 2)) ≤ 0.60 * (90 * (1 + x + x ^ 2 / 2 + x ^ 3 / 6)) := by
        have et : t = x + 9 / 2 := by rw [hx]; ring
        rw [et]
        nlinarith [sq_nonneg (x + 1), sq_nonneg x, mul_nonneg (show 0 ≤ x + 6 / 5 by linarith) (sq_nonneg x), mul_nonneg (show 0 ≤ x + 6 / 5 by linarith) (sq_nonneg (x + 1))]
      have whole : tilted t * (0.45 * (t - 1) + (1 - 3 * t + t ^ 2)) ≤ 0.60 := by
        unfold tilted
        rw [exp_neg, mul_right_comm, ← div_eq_mul_inv, div_le_iff₀ (exp_pos t)]
        exact poly.trans (mul_le_mul_of_nonneg_left big (by norm_num))
      linarith

/-- **0.60 is enough everywhere**, for the smallest extreme value. -/
theorem change_everywhere (z : ℝ) : change smallest smallestBend z ≤ 0.60 := by
  rw [change_smallest]; exact change_poly (exp_pos z)

/-- What the package takes for a range of `z` from `low` to `high`: `g (3 g s + s ^ 2 + t)` with the highest density `g`, at the place of the range that is nearest to 0, the higher `s` of the two
scores at its ends, and the highest `t = e^z`; and 0.60 where that is less. -/
noncomputable def rangeChange (low high : ℝ) : ℝ :=
  min (smallest.φ (max low (min 0 high)) *
    (3 * smallest.φ (max low (min 0 high)) * max |smallest.h' low| |smallest.h' high| + max |smallest.h' low| |smallest.h' high| ^ 2 + max (max (exp low) (exp high)) (exp (max low (min 0 high))))) 0.60

/-- **The number for a range** is not below the highest value on it. -/
theorem change_between {low high z : ℝ} (hz : z ∈ Icc low high) : change smallest smallestBend z ≤ rangeChange low high := by
  refine le_min ?_ (change_everywhere z)
  set top := max low (min 0 high) with htop
  set S := max |smallest.h' low| |smallest.h' high| with hS
  have p := smallest.φ_pos z
  -- the density rises to 0 and falls from there
  have g : smallest.φ z ≤ smallest.φ top := by
    have up : ∀ {a b : ℝ}, a ≤ b → b ≤ 0 → smallest.φ a ≤ smallest.φ b := fun {a b} hab hb => by
      show exp (a - exp a) ≤ exp (b - exp b)
      have k := add_one_le_exp (a - b)
      have e : exp a = exp b * exp (a - b) := by rw [← exp_add]; ring_nf
      have k1 : exp b ≤ 1 := exp_le_one_iff.mpr hb
      refine exp_le_exp.mpr ?_
      nlinarith [exp_pos b]
    have down : ∀ {a b : ℝ}, a ≤ b → 0 ≤ a → smallest.φ b ≤ smallest.φ a := fun {a b} hab ha => by
      show exp (b - exp b) ≤ exp (a - exp a)
      have k := add_one_le_exp (b - a)
      have e : exp b = exp a * exp (b - a) := by rw [← exp_add]; ring_nf
      have k1 : 1 ≤ exp a := one_le_exp ha
      refine exp_le_exp.mpr ?_
      nlinarith [exp_pos a]
    rcases le_total 0 low with h | h
    · have e : top = low := by rw [htop]; exact max_eq_left ((min_le_left _ _).trans h)
      rw [e]; exact down hz.1 h
    rcases le_total high 0 with h' | h'
    · have e : top = high := by rw [htop, min_eq_right h']; exact max_eq_right (hz.1.trans hz.2)
      rw [e]; exact up hz.2 h'
    · have e : top = 0 := by rw [htop, min_eq_left h']; exact max_eq_right h
      rw [e]
      rcases le_total z 0 with k | k
      · exact up k le_rfl
      · exact down k le_rfl
  have s1 : |smallest.h' z| ≤ S := by
    have h1 := exp_le_exp.mpr hz.1
    have h2 := exp_le_exp.mpr hz.2
    have k1 : |smallest.h' low| ≤ S := le_max_left _ _
    have k2 : |smallest.h' high| ≤ S := le_max_right _ _
    have k3 := le_abs_self (smallest.h' low)
    have k4 := neg_abs_le (smallest.h' high)
    have e1 : smallest.h' low = 1 - exp low := rfl
    have e2 : smallest.h' high = 1 - exp high := rfl
    have e3 : smallest.h' z = 1 - exp z := rfl
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  have S0 : 0 ≤ S := (abs_nonneg _).trans s1
  have t1 : exp z ≤ max (max (exp low) (exp high)) (exp top) := (exp_le_exp.mpr hz.2).trans ((le_max_right _ _).trans (le_max_left _ _))
  have sq : smallest.h' z ^ 2 ≤ S ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) s1 2
  unfold change
  rw [abs_mul, abs_mul, abs_mul, abs_of_pos p]
  have b : |smallest.h' z ^ 2 + smallestBend z| ≤ S ^ 2 + max (max (exp low) (exp high)) (exp top) := by
    have := sq_nonneg (smallest.h' z)
    have := exp_pos z
    unfold smallestBend
    exact abs_le.mpr ⟨by linarith [sq_nonneg S], by linarith⟩
  have q := p.le.trans g
  calc 3 * (smallest.φ z * (smallest.φ z * |smallest.h' z|)) + smallest.φ z * |smallest.h' z ^ 2 + smallestBend z|
      ≤ 3 * (smallest.φ top * (smallest.φ top * S)) + smallest.φ top * (S ^ 2 + max (max (exp low) (exp high)) (exp top)) := by gcongr
    _ = _ := by ring

end Surpyval.MeasureSquares

#print axioms Surpyval.MeasureSquares.change_everywhere
#print axioms Surpyval.MeasureSquares.change_between
