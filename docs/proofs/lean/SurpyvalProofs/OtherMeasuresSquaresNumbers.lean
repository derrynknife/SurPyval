import SurpyvalProofs.OtherMeasuresSquaresCeiling

/-!
# Least squares: the numbers of the bound, and its cover

`docs/proofs/other_measures.rst`, after Theorem 18. The highest values of `3 |φ φ'| + |φ''|` over the line, for which the package has 0.61 (Normal), 0.17 (Logistic) and 0.60 (the smallest and the largest extreme value):
the page has them from a computation, here they are proven. And the corner of the plane of `(u, v)` that is covered by another pair of numbers.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresSquaresNumbers

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.OtherMeasuresSquaresCeiling

/-- With `φ ≤ g`, `|h'| ≤ s` and `0 ≤ -h'' ≤ t` the number of the package for a range, `g (3 g s + s ^ 2 + t)`, is enough. -/
theorem change_over_range (K : Law) {z g s t : ℝ} (hg : K.phi z ≤ g) (hs : |K.h1 z| ≤ s) (ht : -K.h2 z ≤ t) : change K z ≤ g * (3 * g * s + s ^ 2 + t) := by
  have p : 0 < K.phi z := exp_pos _
  have b := K.bends z
  have s0 := (abs_nonneg _).trans hs
  have a1 : |K.phi z * slope1 K z| ≤ g * g * s := by
    unfold slope1
    rw [abs_mul, abs_mul, abs_of_pos p, ← mul_assoc]
    exact mul_le_mul (mul_le_mul hg hg p.le (p.le.trans hg)) hs (abs_nonneg _) (mul_self_nonneg _)
  have a2 : |slope2 K z| ≤ g * (s ^ 2 + t) := by
    unfold slope2
    rw [abs_mul, abs_of_pos p]
    have k : K.h1 z ^ 2 ≤ s ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hs 2
    have : |K.h1 z ^ 2 + K.h2 z| ≤ s ^ 2 + t := abs_le.2 ⟨by linarith [sq_nonneg (K.h1 z), sq_nonneg s], by linarith⟩
    exact mul_le_mul hg this (abs_nonneg _) (p.le.trans hg)
  unfold change; nlinarith

lemma score_falls (K : Law) : StrictAnti K.h1 := strictAnti_of_hasDerivAt_neg (fun w => K.d2 w) K.bends

/-- The score goes down all the way, so its size is largest at an end of a range. -/
theorem score_at_ends (K : Law) {l r z : ℝ} (hz : z ∈ Icc l r) : |K.h1 z| ≤ max |K.h1 l| |K.h1 r| := by
  have a := (score_falls K).antitone hz.1
  have b := (score_falls K).antitone hz.2
  refine abs_le.2 ⟨?_, ?_⟩
  · have := neg_abs_le (K.h1 r); have := le_max_right |K.h1 l| |K.h1 r|; linarith
  · have := le_abs_self (K.h1 l); have := le_max_left |K.h1 l| |K.h1 r|; linarith

/-- The density rises to the zero of the score and falls from there: with that at 0, it is highest at the place of the range nearest to 0. -/
theorem density_nearest_zero (K : Law) (h0 : K.h1 0 = 0) {l r z : ℝ} (hz : z ∈ Icc l r) : K.phi z ≤ K.phi (max l (min 0 r)) := by
  have up : MonotoneOn K.h (Iic 0) := monotoneOn_of_deriv_nonneg (convex_Iic 0) (fun x _ => (K.d1 x).continuousAt.continuousWithinAt) (fun x _ => (K.d1 x).differentiableAt.differentiableWithinAt) fun x hx => by
    rw [(K.d1 x).deriv, ← h0]; rw [interior_Iic] at hx; exact (score_falls K).antitone (le_of_lt hx)
  have dn : AntitoneOn K.h (Ici 0) := antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun x _ => (K.d1 x).continuousAt.continuousWithinAt) (fun x _ => (K.d1 x).differentiableAt.differentiableWithinAt) fun x hx => by
    rw [(K.d1 x).deriv, ← h0]; rw [interior_Ici] at hx; exact (score_falls K).antitone (le_of_lt hx)
  refine exp_le_exp.2 ?_
  have lr := hz.1.trans hz.2
  rcases le_total 0 l with h | h
  · rw [max_eq_left (min_le_of_left_le h)]; exact dn h (h.trans hz.1) hz.1
  · rcases le_total 0 r with k | k
    · rw [min_eq_left k, max_eq_right h]
      rcases le_total z 0 with c | c
      · exact up c (mem_Iic.2 (le_refl (0:ℝ))) c
      · exact dn (mem_Ici.2 (le_refl (0:ℝ))) c c
    · rw [min_eq_right k, max_eq_right lr]; exact up (hz.2.trans k) k hz.2

theorem scores_at_zero : normal.h1 0 = 0 ∧ logistic.h1 0 = 0 ∧ smallest.h1 0 = 0 ∧ smallest.mirror.h1 0 = 0 := by
  refine ⟨by simp [normal], ?_, by simp [smallest], by simp [smallest, Law.mirror]⟩
  simp only [logistic, exp_zero]; norm_num

/-- `-h''` over a range is highest at an end, or at the place of the range nearest to 0: it is 1 for the Normal, twice the density for the Logistic, and `e ^ z` or `e ^ (-z)` for the two others. -/
theorem bend_at_ends {K : Law} (hK : K = normal ∨ K = logistic ∨ K = smallest ∨ K = smallest.mirror) {l r z : ℝ} (hz : z ∈ Icc l r) : -K.h2 z ≤ max (max (-K.h2 l) (-K.h2 r)) (-K.h2 (max l (min 0 r))) := by
  rcases hK with rfl | rfl | rfl | rfl
  · exact (le_max_left _ _).trans (le_max_left _ _)
  · refine le_max_of_le_right ?_
    have := density_nearest_zero logistic scores_at_zero.2.1 hz
    have e : ∀ w, -logistic.h2 w = 2 * logistic.phi w := fun w => by show -(-(2 * exp _)) = _; rw [neg_neg]; rfl
    rw [e, e]; linarith
  · refine le_max_of_le_left (le_max_of_le_right ?_)
    show -(-exp z) ≤ -(-exp r)
    rw [neg_neg, neg_neg]; exact exp_le_exp.2 hz.2
  · refine le_max_of_le_left (le_max_of_le_left ?_)
    show -(-exp (-z)) ≤ -(-exp (-l))
    rw [neg_neg, neg_neg]; exact exp_le_exp.2 (neg_le_neg hz.1)

/-- The number of the package for a range: with `g` the density at the place nearest to 0, `s` the larger size of the score at the ends and `t` the largest of `-h''` at the ends and at that place, `3 |φ φ'| + |φ''|` is at most `g (3 g s + s ^ 2 + t)` all over the range. -/
theorem change_of_range {K : Law} (hK : K = normal ∨ K = logistic ∨ K = smallest ∨ K = smallest.mirror) {l r z : ℝ} (hz : z ∈ Icc l r) :
    let g := K.phi (max l (min 0 r)); let s := max |K.h1 l| |K.h1 r|; let t := max (max (-K.h2 l) (-K.h2 r)) (-K.h2 (max l (min 0 r)))
    change K z ≤ g * (3 * g * s + s ^ 2 + t) := by
  have h0 : K.h1 0 = 0 := by
    obtain ⟨a, b, c, d⟩ := scores_at_zero
    rcases hK with rfl | rfl | rfl | rfl <;> assumption
  exact change_over_range K (density_nearest_zero K h0 hz) (score_at_ends K hz) (bend_at_ends hK hz)

/-! ## The highest values -/

/-- For the Normal it is at most 0.61. -/
theorem change_normal (z : ℝ) : change normal z ≤ 0.61 := by
  set E := exp (-(z ^ 2 / 2)) with hE
  have E0 : 0 < E := exp_pos _
  have c0 : 0 < √(2 * π) := by positivity
  have cc : √(2 * π) ^ 2 = 2 * π := sq_sqrt (by positivity)
  have ph : normal.phi z = E / √(2 * π) := by
    simp only [Law.phi, normal]; rw [exp_sub, exp_log c0, hE]; ring_nf
  -- `|z| E ^ 2 ≤ 0.43`
  have a : |z| * E ^ 2 ≤ 0.43 := by
    have k := add_one_le_exp (2 * z ^ 2 - 1)
    have e : E ^ 4 = exp (-(2 * z ^ 2)) := by rw [hE, ← exp_natCast_mul]; congr 1; push_cast; ring
    have m : 2 * z ^ 2 * E ^ 4 ≤ exp (-1) := by
      rw [e]
      calc 2 * z ^ 2 * exp (-(2 * z ^ 2)) ≤ exp (2 * z ^ 2 - 1) * exp (-(2 * z ^ 2)) := mul_le_mul_of_nonneg_right (by linarith) (exp_pos _).le
        _ = exp (-1) := by rw [← exp_add]; ring_nf
    have l : exp (-1) < 0.3679 := by have := exp_neg_one_lt_d9; linarith
    refine abs_le_of_sq_le_sq' (a := |z| * E ^ 2) ?_ (by norm_num) |>.2
    rw [mul_pow, sq_abs]; nlinarith
  -- `|z ^ 2 - 1| E ≤ 1`
  have b : |z ^ 2 - 1| * E ≤ 1 := by
    have k := add_one_le_exp (z ^ 2 / 2)
    have k2 := quadratic_le_exp_of_nonneg (show 0 ≤ z ^ 2 / 2 by positivity)
    have e : exp (z ^ 2 / 2) * E = 1 := by rw [hE, ← exp_add]; simp
    have : |z ^ 2 - 1| ≤ exp (z ^ 2 / 2) := abs_le.2 ⟨by nlinarith [sq_nonneg z], by nlinarith [sq_nonneg (z ^ 2 / 2 - 1)]⟩
    calc _ ≤ exp (z ^ 2 / 2) * E := mul_le_mul_of_nonneg_right this E0.le
      _ = 1 := e
  have f : change normal z = 3 / (2 * π) * (|z| * E ^ 2) + 1 / √(2 * π) * (|z ^ 2 - 1| * E) := by
    unfold change slope1 slope2
    rw [ph]
    simp only [normal, abs_mul, abs_div, abs_of_pos E0, abs_of_pos c0, abs_neg, neg_sq, ← sub_eq_add_neg]
    generalize √(2 * π) = c at *
    rw [← cc]; field_simp
  have p1 := pi_gt_d2
  have r : 1 / √(2 * π) ≤ 0.3993 := by
    rw [div_le_iff₀ c0]
    have : (2.505:ℝ) ≤ √(2 * π) := le_sqrt_of_sq_le (by norm_num; linarith)
    linarith
  have s : 3 / (2 * π) ≤ 0.478 := by rw [div_le_iff₀ (by positivity)]; linarith
  rw [f]
  have t1 := mul_le_mul s a (by positivity) (by norm_num)
  have t2 := mul_le_mul r b (by positivity) (by norm_num)
  linarith

/-- For the Logistic it is at most 0.17. -/
theorem change_logistic (z : ℝ) : change logistic z ≤ 0.17 := by
  set s := 1 - 2 * (1 - 1 / (1 + exp z)) with hs
  have e0 := exp_pos z
  have s1 : s < 1 := by rw [hs]; have : 1 / (1 + exp z) < 1 := by rw [div_lt_one (by positivity)]; linarith
                        linarith
  have s2 : -1 < s := by rw [hs]; have : 0 < 1 / (1 + exp z) := by positivity
                         linarith
  have ph : logistic.phi z = (1 - s ^ 2) / 4 := by
    simp only [Law.phi, logistic]
    rw [exp_sub, show 2 * log (1 + exp z) = log ((1 + exp z) ^ 2) by rw [log_pow]; norm_num, exp_log (by positivity), hs]
    field_simp; ring
  have h1 : logistic.h1 z = s := rfl
  have h2 : logistic.h2 z = -((1 - s ^ 2) / 2) := by
    have : logistic.h2 z = -(2 * logistic.phi z) := rfl
    rw [this, ph]; ring
  have q : 0 ≤ 1 - s ^ 2 := by nlinarith
  have f : change logistic z = 3 / 16 * ((1 - s ^ 2) ^ 2 * |s|) + (1 - s ^ 2) / 8 * |3 * s ^ 2 - 1| := by
    unfold change slope1 slope2
    rw [ph, h1, h2, show (1 - s ^ 2) / 4 * ((1 - s ^ 2) / 4 * s) = (1 - s ^ 2) ^ 2 / 16 * s by ring, show (1 - s ^ 2) / 4 * (s ^ 2 + -((1 - s ^ 2) / 2)) = (1 - s ^ 2) / 8 * (3 * s ^ 2 - 1) by ring, abs_mul, abs_mul,
      abs_of_nonneg (by positivity : 0 ≤ (1 - s ^ 2) ^ 2 / 16), abs_of_nonneg (by positivity : 0 ≤ (1 - s ^ 2) / 8)]
    ring
  rw [f, ← sq_abs s]
  set r := |s|
  have r0 : 0 ≤ r := abs_nonneg s
  have r1 : r < 1 := abs_lt.2 ⟨s2, s1⟩
  have q' : 0 ≤ 1 - r ^ 2 := by nlinarith
  rcases le_total (3 * r ^ 2) 1 with h | h
  · rw [abs_of_nonpos (by linarith)]
    have a : (1 - r ^ 2) ^ 2 * r ≤ r - r ^ 3 := by nlinarith [mul_nonneg (mul_nonneg r0 q') (sq_nonneg r)]
    nlinarith [mul_nonneg r0 (sq_nonneg (r - 1 / 5)), sq_nonneg (r - 1 / 5), mul_nonneg r0 r0, sq_nonneg (r ^ 2 - 1 / 25)]
  · rw [abs_of_nonneg (by linarith)]
    have a : (1 - r ^ 2) ^ 2 * r ≤ 4 / 9 := by nlinarith [mul_nonneg (mul_nonneg q' q') (sub_nonneg.2 r1.le)]
    nlinarith [sq_nonneg (3 * r ^ 2 - 2)]

/-- For the smallest extreme value it is at most 0.60. -/
theorem change_smallest (z : ℝ) : change smallest z ≤ 0.60 := by
  set t := exp z with ht
  have t0 : 0 < t := exp_pos z
  set y := t * exp (-t) with hy
  have y0 : 0 < y := by positivity
  have ph : smallest.phi z = y := by simp only [Law.phi, smallest]; rw [sub_eq_add_neg, exp_add]
  have f : change smallest z = y * (3 * y * |1 - t| + |1 - 3 * t + t ^ 2|) := by
    unfold change slope1 slope2
    rw [ph]
    simp only [smallest]
    rw [← ht, show y * (y * (1 - t)) = y * y * (1 - t) by ring, show (1 - t) ^ 2 + -t = 1 - 3 * t + t ^ 2 by ring, abs_mul, abs_mul y, abs_mul y, abs_of_pos y0]; ring
  rw [f]
  clear f ph
  clear_value y t
  have E1 : exp (-1) < 0.3679 := by have := exp_neg_one_lt_d9; linarith
  have yt : y ≤ t := by rw [hy]; exact mul_le_of_le_one_right t0.le (exp_le_one_iff.2 (by linarith))
  have y1 : y ≤ 0.3679 := by
    have k := add_one_le_exp (t - 1)
    have : y ≤ exp (t - 1) * exp (-t) := by rw [hy]; exact mul_le_mul_of_nonneg_right (by linarith) (exp_pos _).le
    rw [← exp_add, show t - 1 + -t = -1 by ring] at this; linarith
  rcases le_total t 0.38 with h | h
  · rw [abs_of_nonneg (by linarith : 0 ≤ 1 - t), abs_of_nonneg (by nlinarith : 0 ≤ 1 - 3 * t + t ^ 2)]
    have : y * (3 * y * (1 - t) + (1 - 3 * t + t ^ 2)) ≤ t * (3 * t * (1 - t) + (1 - 3 * t + t ^ 2)) :=
      mul_le_mul yt (by nlinarith) (by nlinarith [mul_nonneg y0.le (by linarith : 0 ≤ 1 - t)]) t0.le
    nlinarith [mul_pos t0 (mul_pos t0 t0)]
  rcases le_total t 1 with h1 | h1
  · rw [abs_of_nonneg (by linarith : 0 ≤ 1 - t)]
    have b : |1 - 3 * t + t ^ 2| ≤ 3 * t - 1 - t ^ 2 + 0.01 := abs_le.2 ⟨by nlinarith, by nlinarith⟩
    have m : 3 * y * (1 - t) ≤ 3 * 0.3679 * (1 - t) := by nlinarith
    calc _ ≤ 0.3679 * (3 * 0.3679 * (1 - t) + (3 * t - 1 - t ^ 2 + 0.01)) := mul_le_mul y1 (by linarith) (by have := abs_nonneg (1 - 3 * t + t ^ 2); nlinarith [mul_nonneg y0.le (by linarith : 0 ≤ 1 - t)]) (by norm_num)
      _ ≤ _ := by nlinarith
  rw [abs_of_nonpos (by linarith : 1 - t ≤ 0)]
  -- the numbers used
  have E16 : exp (-1.6) ≤ 0.20191 := by
    have k : exp (-1.6) ^ 5 = exp (-1) ^ 8 := by rw [← exp_natCast_mul, ← exp_natCast_mul]; norm_num
    refine le_of_pow_le_pow_left₀ (n := 5) (by norm_num) (by norm_num) ?_
    rw [k]
    calc exp (-1) ^ 8 ≤ 0.3678794413 ^ 8 := pow_le_pow_left₀ (exp_pos _).le (by have := exp_neg_one_lt_d9; linarith) 8
      _ ≤ _ := by norm_num
  have En : ∀ n : ℕ, exp (-(n:ℝ)) ≤ 0.3678794413 ^ n := fun n => by
    have k : exp (-(n:ℝ)) = exp (-1) ^ n := by rw [← exp_natCast_mul]; ring_nf
    rw [k]; exact pow_le_pow_left₀ (exp_pos _).le (by have := exp_neg_one_lt_d9; linarith) n
  have E2 : exp (-2) ≤ 0.13534 := by have := En 2; norm_num at this ⊢; linarith
  have E4 : exp (-4) ≤ 0.018316 := by have := En 4; norm_num at this ⊢; linarith
  rcases le_total t 2 with h2 | h2
  · rw [abs_of_nonpos (by nlinarith : 1 - 3 * t + t ^ 2 ≤ 0)]
    -- `y` is below its tangent at 1.6
    set d := t - 1.6 with hd
    have dd : |d| ≤ 0.6 := abs_le.2 ⟨by rw [hd]; linarith, by rw [hd]; linarith⟩
    have key : 1 + d / 1.6 ≤ (1 - 0.375 * d) * exp d := by
      have T := exp_bound (x := d) (by linarith) (n := 4) (by norm_num)
      have c4 : |d| ^ 4 = d ^ 4 := by rw [← abs_pow, abs_of_nonneg (by positivity)]
      rw [c4] at T
      have T' := (abs_le.1 T).1
      simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at T'
      norm_num at T'
      have u := (abs_le.1 dd)
      have pos : 0 < 1 - 0.375 * d := by linarith [u.2]
      have c : 1 + d + d ^ 2 / 2 + d ^ 3 / 6 - d ^ 4 * (5 / 96) ≤ exp d := by linarith
      refine le_trans ?_ (mul_le_mul_of_nonneg_left c pos.le)
      have d2 : d ^ 2 ≤ 0.36 := by nlinarith [u.1, u.2]
      have g : 0 ≤ 0.125 - 1 / 48 * d - 0.0625 * d ^ 2 - 5 / 96 * d ^ 2 * (1 - 0.375 * d) := by nlinarith [mul_nonneg (sq_nonneg d) (by linarith [u.1] : 0 ≤ 0.6 + d)]
      have := mul_nonneg (sq_nonneg d) g
      have e : (1 - 0.375 * d) * (1 + d + d ^ 2 / 2 + d ^ 3 / 6 - d ^ 4 * (5 / 96)) = 1 + d / 1.6 + d ^ 2 * (0.125 - 1 / 48 * d - 0.0625 * d ^ 2 - 5 / 96 * d ^ 2 * (1 - 0.375 * d)) := by ring
      rw [e]; linarith
    have Y : y ≤ 0.32306 * (1 - 0.375 * d) := by
      have e : y = exp (-1.6) * (t * exp (-d)) := by rw [hy, hd, mul_left_comm, ← exp_add]; ring_nf
      have k : t * exp (-d) ≤ 1.6 * (1 - 0.375 * d) := by
        have := mul_le_mul_of_nonneg_right key (exp_pos (-d)).le
        rw [mul_assoc, ← exp_add, add_neg_cancel, exp_zero, mul_one] at this
        have t' : t = 1.6 * (1 + d / 1.6) := by rw [hd]; ring
        rw [t', mul_assoc]; linarith
      have pos : 0 ≤ 1.6 * (1 - 0.375 * d) := by linarith [(abs_le.1 dd).2]
      rw [e]
      have := mul_le_mul E16 k (by positivity) (by norm_num)
      linarith
    set V := 0.32306 * (1 - 0.375 * d) with hV
    have inner : 3 * y * -(1 - t) + -(1 - 3 * t + t ^ 2) ≤ 3 * V * -(1 - t) + -(1 - 3 * t + t ^ 2) := by nlinarith
    have pos : 0 ≤ 3 * y * -(1 - t) + -(1 - 3 * t + t ^ 2) := by nlinarith [mul_nonneg y0.le (by linarith : 0 ≤ t - 1)]
    refine (mul_le_mul Y inner pos (y0.le.trans Y)).trans ?_
    rw [hV, hd]
    nlinarith [mul_nonneg (sq_nonneg (t - 1.56)) (by linarith : 0 ≤ 2 - t), sq_nonneg (t - 1.56)]
  rcases le_total t 2.62 with h3 | h3
  · have b : |1 - 3 * t + t ^ 2| ≤ 3 * t - 1 - t ^ 2 + 0.01 := abs_le.2 ⟨by nlinarith, by nlinarith⟩
    have Y : y ≤ 0.27068 := by
      have k := add_one_le_exp (t - 2)
      have : t * exp (-t) ≤ 2 * exp (t - 2) * exp (-t) := mul_le_mul_of_nonneg_right (by linarith) (exp_pos _).le
      rw [mul_assoc, ← exp_add, show t - 2 + -t = -2 by ring] at this
      rw [hy]; linarith
    have pos : 0 ≤ 3 * y * -(1 - t) + |1 - 3 * t + t ^ 2| := by nlinarith [mul_nonneg y0.le (by linarith : 0 ≤ t - 1), abs_nonneg (1 - 3 * t + t ^ 2)]
    calc _ ≤ 0.27068 * (3 * 0.27068 * (t - 1) + (3 * t - 1 - t ^ 2 + 0.01)) := mul_le_mul Y (by nlinarith) pos (by norm_num)
      _ ≤ _ := by nlinarith
  · rw [abs_of_nonneg (by nlinarith : 0 ≤ 1 - 3 * t + t ^ 2)]
    have Y : y * t ^ 3 ≤ 4.689 := by
      have k := add_one_le_exp (t / 4 - 1)
      have k4 : (t / 4) ^ 4 ≤ exp (t - 4) := by
        have := pow_le_pow_left₀ (by positivity) (show t / 4 ≤ exp (t / 4 - 1) by linarith) 4
        rwa [← exp_natCast_mul, show ((4:ℕ):ℝ) * (t / 4 - 1) = t - 4 by push_cast; ring] at this
      have : (t / 4) ^ 4 * exp (-t) ≤ exp (-4) := by
        have := mul_le_mul_of_nonneg_right k4 (exp_pos (-t)).le
        rwa [← exp_add, show t - 4 + -t = -4 by ring] at this
      have e : y * t ^ 3 = 256 * ((t / 4) ^ 4 * exp (-t)) := by rw [hy]; ring
      rw [e]; linarith
    have q0 : 0 ≤ 1 - 3 * t + t ^ 2 := by nlinarith
    set Z := y * t ^ 3 with hZ
    have Z0 : 0 < Z := by positivity
    have t6 : 0 < t ^ 6 := by positivity
    refine le_of_mul_le_mul_right ?_ t6
    have e : y * (3 * y * -(1 - t) + (1 - 3 * t + t ^ 2)) * t ^ 6 = 3 * Z ^ 2 * (t - 1) + Z * (t ^ 3 * (1 - 3 * t + t ^ 2)) := by rw [hZ]; ring
    rw [e]
    have b1 : Z ^ 2 ≤ 4.689 ^ 2 := pow_le_pow_left₀ Z0.le Y 2
    have b2 : Z * (t ^ 3 * (1 - 3 * t + t ^ 2)) ≤ 4.689 * (t ^ 3 * (1 - 3 * t + t ^ 2)) := mul_le_mul_of_nonneg_right Y (by positivity)
    have b3 : 3 * Z ^ 2 * (t - 1) ≤ 3 * 4.689 ^ 2 * (t - 1) := mul_le_mul_of_nonneg_right (by linarith) (by linarith)
    refine (add_le_add b3 b2).trans ?_
    obtain ⟨r, r0, rfl⟩ : ∃ r, 0 ≤ r ∧ t = r + 2.62 := ⟨t - 2.62, by linarith, by ring⟩
    refine sub_nonneg.1 ?_
    have : 0.60 * (r + 2.62) ^ 6 - (3 * 4.689 ^ 2 * (r + 2.62 - 1) + 4.689 * ((r + 2.62) ^ 3 * (1 - 3 * (r + 2.62) + (r + 2.62) ^ 2))) ≥ 0 := by ring_nf; positivity
    exact this

/-- And so for the largest. -/
theorem change_largest (z : ℝ) : change smallest.mirror z ≤ 0.60 := by
  have e : change smallest.mirror z = change smallest (-z) := by
    unfold change slope1 slope2
    simp only [Law.phi, Law.mirror, neg_sq, mul_neg, abs_neg]
  rw [e]; exact change_smallest _

/-! ## The cover -/

/-- A member as the bound has it: with `(u, v)` the `z` of the first age `y₀` and the last `y₁`, that of the age `y` is `(1 - r) u + r v` with `r = (y - y₀) / (y₁ - y₀)`, and `b > 0` is `u < v`. -/
theorem member_of_ends {y₀ y₁ : ℝ} (h : y₀ < y₁) (a b y : ℝ) :
    b * y - a = (1 - (y - y₀) / (y₁ - y₀)) * (b * y₀ - a) + (y - y₀) / (y₁ - y₀) * (b * y₁ - a) ∧ (0 < b ↔ b * y₀ - a < b * y₁ - a) := by
  have d := sub_pos.2 h
  refine ⟨by field_simp; ring, ⟨fun hb => by linarith [mul_lt_mul_of_pos_left h hb], fun k => ?_⟩⟩
  exact pos_of_mul_pos_left (show 0 < b * (y₁ - y₀) by linarith) d.le

/-- The corner of the cover: where the first age has `z` below `u₁ ≤ 0` and the last above `v₁ ≥ 0`, `z` is `b (y - m)` with `m` between them and `b` at least `(v₁ - u₁) / (y₁ - y₀)`. -/
theorem corner {y₀ y₁ a b u₁ v₁ : ℝ} (h : y₀ < y₁) (hu : b * y₀ - a < u₁) (hv : v₁ < b * y₁ - a) (hu₁ : u₁ ≤ 0) (hv₁ : 0 ≤ v₁) :
    ∃ m ∈ Ioo y₀ y₁, (v₁ - u₁) / (y₁ - y₀) ≤ b ∧ ∀ y, b * y - a = b * (y - m) := by
  have d := sub_pos.2 h
  have k : v₁ - u₁ < b * (y₁ - y₀) := by linarith
  have b0 : 0 < b := pos_of_mul_pos_left (show 0 < b * (y₁ - y₀) by linarith) d.le
  refine ⟨a / b, ⟨(lt_div_iff₀ b0).2 (by linarith), (div_lt_iff₀ b0).2 (by linarith)⟩, (div_le_iff₀ d).2 k.le, fun y => ?_⟩
  field_simp

/-- A cell of that corner: with `m` from `m₀` to `m₁` and `b` from `b₀` up, and to `b₁` where there is an end, `b (y - m)` is between the two numbers of the package, or beyond none where `b` has no end and `y` is on that side. -/
theorem corner_cell {b b₀ m m₀ m₁ y : ℝ} (hb₀ : 0 ≤ b₀) (hb : b₀ ≤ b) (hm : m ∈ Icc m₀ m₁) :
    (0 ≤ y - m₁ → b₀ * (y - m₁) ≤ b * (y - m)) ∧ (y - m₀ ≤ 0 → b * (y - m) ≤ b₀ * (y - m₀)) ∧
      ∀ b₁, b ≤ b₁ → (y - m₁ < 0 → b₁ * (y - m₁) ≤ b * (y - m)) ∧ (0 < y - m₀ → b * (y - m) ≤ b₁ * (y - m₀)) := by
  have b0 := hb₀.trans hb
  have h1 : b * (y - m₁) ≤ b * (y - m) := mul_le_mul_of_nonneg_left (by linarith [hm.2]) b0
  have h2 : b * (y - m) ≤ b * (y - m₀) := mul_le_mul_of_nonneg_left (by linarith [hm.1]) b0
  refine ⟨fun h => (mul_le_mul_of_nonneg_right hb h).trans h1, fun h => h2.trans (mul_le_mul_of_nonpos_right hb h), fun b₁ hb₁ => ⟨fun h => (mul_le_mul_of_nonpos_right hb₁ h.le).trans h1, fun h => h2.trans (mul_le_mul_of_nonneg_right hb₁ h.le)⟩⟩

end Surpyval.OtherMeasuresSquaresNumbers

#print axioms Surpyval.OtherMeasuresSquaresNumbers.change_over_range
#print axioms Surpyval.OtherMeasuresSquaresNumbers.change_of_range
#print axioms Surpyval.OtherMeasuresSquaresNumbers.change_normal
#print axioms Surpyval.OtherMeasuresSquaresNumbers.change_logistic
#print axioms Surpyval.OtherMeasuresSquaresNumbers.change_smallest
#print axioms Surpyval.OtherMeasuresSquaresNumbers.change_largest
#print axioms Surpyval.OtherMeasuresSquaresNumbers.corner
#print axioms Surpyval.OtherMeasuresSquaresNumbers.corner_cell
