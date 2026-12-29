import SurpyvalProofs.GammaRunningLists

/-!
# The curve `G(y) = y / (e^y - 1)`

What Theorem 19 of `docs/proofs/gamma_beta_gompertz.rst` needs of it, for shapes above 2. `y` is the log of an age over the shape. With `M_n(y) = ∫ u^n e^{u y} du` over `0 ≤ u ≤ 1`, `G = 1 / M₀`, and `G₁`, `G₂`, `G₃` are its slopes; so nothing is special at `y = 0`, where they are `1`, `-1/2`, `1/6`.
-/

open Real Set MeasureTheory intervalIntegral

namespace Surpyval.GammaRunningCurve

open GammaRunningLists

/-! ## The integrals -/

noncomputable def Mn (n : ℕ) (y : ℝ) : ℝ := ∫ u in (0 : ℝ)..1, u ^ n * exp (u * y)

lemma Mn_slope (n : ℕ) (y : ℝ) : HasDerivAt (Mn n) (Mn (n + 1) y) y := by
  have h := intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (a := 0) (b := 1) (F := fun x u => u ^ n * exp (u * x)) (F' := fun x u => u ^ (n + 1) * exp (u * x)) (x₀ := y) (s := Metric.ball y 1) (bound := fun _ => exp (|y| + 1))
    (Metric.ball_mem_nhds y one_pos) (Filter.Eventually.of_forall fun x => (by fun_prop : Continuous fun u : ℝ => u ^ n * exp (u * x)).aestronglyMeasurable) ((by fun_prop : Continuous fun u : ℝ => u ^ n * exp (u * y)).intervalIntegrable _ _)
    (by fun_prop : Continuous fun u : ℝ => u ^ (n + 1) * exp (u * y)).aestronglyMeasurable (Filter.Eventually.of_forall fun u hu x hx => ?_) (continuous_const.intervalIntegrable _ _) (Filter.Eventually.of_forall fun u hu x hx => ?_)
  · exact h.2
  · rw [uIoc_of_le zero_le_one] at hu
    have hu0 := hu.1.le
    rw [norm_mul, norm_pow, norm_of_nonneg hu0, norm_of_nonneg (exp_pos _).le]
    have a : u ^ (n + 1) ≤ 1 := pow_le_one₀ hu0 hu.2
    have b : u * x ≤ |y| + 1 := by
      have : |x| ≤ |y| + 1 := by
        have h1 := Metric.mem_ball.1 hx; rw [dist_eq] at h1
        have := abs_sub_abs_le_abs_sub x y; linarith
      calc u * x ≤ u * |x| := mul_le_mul_of_nonneg_left (le_abs_self x) hu0
        _ ≤ 1 * |x| := mul_le_mul_of_nonneg_right hu.2 (abs_nonneg _)
        _ ≤ _ := by linarith
    calc _ ≤ 1 * exp (|y| + 1) := mul_le_mul a (exp_le_exp.2 b) (exp_pos _).le zero_le_one
      _ = _ := one_mul _
  · have := (((hasDerivAt_id x).const_mul u).exp).const_mul (u ^ n)
    exact this.congr_deriv (by simp only [id, mul_one]; ring)

lemma Mn_zero (n : ℕ) : Mn n 0 = 1 / (n + 1) := by unfold Mn; simp

lemma M0_pos (y : ℝ) : 0 < Mn 0 y := by
  unfold Mn
  refine intervalIntegral.intervalIntegral_pos_of_pos ((by fun_prop : Continuous fun u : ℝ => u ^ 0 * exp (u * y)).intervalIntegrable _ _) (fun u => by positivity) zero_lt_one

lemma y_M0 (y : ℝ) : y * Mn 0 y = exp y - 1 := by
  unfold Mn
  rw [← intervalIntegral.integral_const_mul]
  have d : ∀ u ∈ uIcc (0 : ℝ) 1, HasDerivAt (fun u => exp (u * y)) (y * (u ^ 0 * exp (u * y))) u := fun u _ => by
    have := ((hasDerivAt_id u).mul_const y).exp
    exact this.congr_deriv (by simp only [id, one_mul, pow_zero]; ring)
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d (Continuous.intervalIntegrable (by fun_prop) _ _)]; simp

lemma y_M1 (y : ℝ) : y * Mn 1 y = exp y - Mn 0 y := by
  have a := (hasDerivAt_id y).mul (Mn_slope 0 y)
  have b : HasDerivAt (id * Mn 0) (exp y) y := by
    have e : id * Mn 0 = fun y => exp y - 1 := funext y_M0
    rw [e]; exact (hasDerivAt_exp y).sub_const 1
  have := a.unique b
  simp only [id, one_mul, zero_add] at this; linarith

lemma y_M2 (y : ℝ) : y * Mn 2 y = exp y - 2 * Mn 1 y := by
  have a := (hasDerivAt_id y).mul (Mn_slope 1 y)
  have b : HasDerivAt (id * Mn 1) (exp y - Mn 1 y) y := by
    have e : id * Mn 1 = fun y => exp y - Mn 0 y := funext y_M1
    rw [e]; exact (hasDerivAt_exp y).sub (Mn_slope 0 y)
  have := a.unique b
  simp only [id, one_mul] at this
  norm_num at this; linarith

lemma y_M3 (y : ℝ) : y * Mn 3 y = exp y - 3 * Mn 2 y := by
  have a := (hasDerivAt_id y).mul (Mn_slope 2 y)
  have b : HasDerivAt (id * Mn 2) (exp y - 2 * Mn 2 y) y := by
    have e : id * Mn 2 = fun y => exp y - 2 * Mn 1 y := funext y_M2
    rw [e]; exact (hasDerivAt_exp y).sub ((Mn_slope 1 y).const_mul 2)
  have := a.unique b
  simp only [id, one_mul] at this
  norm_num at this; linarith

/-! ## `G` and its slopes -/

noncomputable def G (y : ℝ) : ℝ := 1 / Mn 0 y
noncomputable def G1 (y : ℝ) : ℝ := -Mn 1 y / Mn 0 y ^ 2
noncomputable def G2 (y : ℝ) : ℝ := (2 * Mn 1 y ^ 2 - Mn 0 y * Mn 2 y) / Mn 0 y ^ 3
noncomputable def G3 (y : ℝ) : ℝ := (6 * Mn 0 y * Mn 1 y * Mn 2 y - 6 * Mn 1 y ^ 3 - Mn 0 y ^ 2 * Mn 3 y) / Mn 0 y ^ 4

lemma G_slope (y : ℝ) : HasDerivAt G (G1 y) y := by
  have h := (M0_pos y).ne'
  have := (Mn_slope 0 y).inv h
  have e : G = (Mn 0)⁻¹ := by funext y; simp [G]
  rw [e]; exact this

lemma G1_slope (y : ℝ) : HasDerivAt G1 (G2 y) y := by
  have h := (M0_pos y).ne'
  have := (Mn_slope 1 y).neg.div ((Mn_slope 0 y).fun_pow 2) (pow_ne_zero 2 h)
  refine this.congr_deriv ?_
  unfold G2; simp only [Pi.neg_apply]; norm_num; field_simp; ring

lemma G2_slope (y : ℝ) : HasDerivAt G2 (G3 y) y := by
  have h := (M0_pos y).ne'
  have := (((((Mn_slope 1 y).fun_pow 2).const_mul 2).sub ((Mn_slope 0 y).mul (Mn_slope 2 y)))).div ((Mn_slope 0 y).fun_pow 3) (pow_ne_zero 3 h)
  refine this.congr_deriv ?_
  unfold G3; simp only [Pi.sub_apply, Pi.mul_apply]; norm_num; field_simp; ring

lemma G_pos (y : ℝ) : 0 < G y := div_pos one_pos (M0_pos y)

lemma continuous_G : Continuous G := continuous_iff_continuousAt.2 fun y => (G_slope y).continuousAt
lemma continuous_G1 : Continuous G1 := continuous_iff_continuousAt.2 fun y => (G1_slope y).continuousAt
lemma continuous_G2 : Continuous G2 := continuous_iff_continuousAt.2 fun y => (G2_slope y).continuousAt

lemma at_zero : G 0 = 1 ∧ G1 0 = -(1 / 2) ∧ G2 0 = 1 / 6 ∧ G3 0 = 0 := by
  unfold G G1 G2 G3; rw [Mn_zero, Mn_zero, Mn_zero, Mn_zero]; norm_num

/-- `y = -(1 - e^y) G`. -/
lemma y_G (y : ℝ) : y = -(1 - exp y) * G y := by
  have h := (M0_pos y).ne'
  have := y_M0 y
  unfold G; field_simp; linarith

/-- `(1 - e^y) G₁ = -(1 - e^y G)`. -/
lemma one_G (y : ℝ) : (1 - exp y) * G1 y = -(1 - exp y * G y) := by
  have h := (M0_pos y).ne'
  have a := y_M0 y; have b := y_M1 y
  have e : exp y = y * Mn 0 y + 1 := by linarith
  have : (1 - exp y) * Mn 1 y = Mn 0 y ^ 2 - exp y * Mn 0 y := by
    have : (1 - exp y) * Mn 1 y = -(Mn 0 y * (y * Mn 1 y)) := by rw [e]; ring
    rw [this, b]; ring
  unfold G G1; field_simp; linarith

/-- In terms of `y` and `e^y`, away from 0. -/
lemma closed {y : ℝ} (hy : y ≠ 0) : G y = y / (exp y - 1) ∧ G1 y = 1 / (exp y - 1) - y * exp y / (exp y - 1) ^ 2 ∧ G2 y = exp y * ((y - 2) * exp y + y + 2) / (exp y - 1) ^ 3 ∧
    G3 y = exp y * (3 * (exp y ^ 2 - 1) - y * (exp y ^ 2 + 4 * exp y + 1)) / (exp y - 1) ^ 4 := by
  have e : exp y - 1 ≠ 0 := by have := add_one_lt_exp hy; rcases lt_or_gt_of_ne hy with h | h
                               · have := exp_lt_one_iff.2 h; linarith
                               · have := one_lt_exp_iff.2 h; linarith
  have m0 : Mn 0 y = (exp y - 1) / y := by rw [eq_div_iff hy, mul_comm]; exact y_M0 y
  have m1 : Mn 1 y = (exp y - (exp y - 1) / y) / y := by rw [eq_div_iff hy, mul_comm, y_M1, m0]
  have m2 : Mn 2 y = (exp y - 2 * ((exp y - (exp y - 1) / y) / y)) / y := by rw [eq_div_iff hy, mul_comm, y_M2, m1]
  have m3 : Mn 3 y = (exp y - 3 * ((exp y - 2 * ((exp y - (exp y - 1) / y) / y)) / y)) / y := by rw [eq_div_iff hy, mul_comm, y_M3, m2]
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold G; rw [m0]; field_simp
  · unfold G1; rw [m0, m1]; field_simp; ring
  · unfold G2; rw [m0, m1, m2]; field_simp; ring
  · unfold G3; rw [m0, m1, m2, m3]; field_simp; ring

/-- The same to the left of 0, in terms of `p = -y` and `e^p`. -/
lemma closed_left {p : ℝ} (hp : 0 < p) : G (-p) = p * exp p / (exp p - 1) ∧ G1 (-p) = (p * exp p - exp p ^ 2 + exp p) / (exp p - 1) ^ 2 ∧ G2 (-p) = exp p * ((p - 2) * exp p + p + 2) / (exp p - 1) ^ 3 ∧
    G3 (-p) = -(exp p * (3 * (exp p ^ 2 - 1) - p * (exp p ^ 2 + 4 * exp p + 1))) / (exp p - 1) ^ 4 := by
  obtain ⟨h0, h1, h2, h3⟩ := closed (neg_ne_zero.2 hp.ne')
  have e := exp_pos p
  have e1 : exp p - 1 ≠ 0 := by have := one_lt_exp_iff.2 hp; linarith
  have e2 : 1 - exp p ≠ 0 := fun h => e1 (by linarith)
  have i : exp (-p) - 1 = (1 - exp p) / exp p := by rw [exp_neg]; field_simp
  have n1 : (1 - exp p) ^ 2 = (exp p - 1) ^ 2 := by ring
  have n2 : (1 - exp p) ^ 3 = -(exp p - 1) ^ 3 := by ring
  have n3 : (1 - exp p) ^ 4 = (exp p - 1) ^ 4 := by ring
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [h0, i, show 1 - exp p = -(exp p - 1) by ring]; field_simp
  · rw [h1, i, exp_neg, show 1 - exp p = -(exp p - 1) by ring]; field_simp; ring
  · rw [h2, i, exp_neg, show 1 - exp p = -(exp p - 1) by ring]; field_simp; ring
  · rw [h3, i, exp_neg, show 1 - exp p = -(exp p - 1) by ring]; field_simp; ring

/-! ## What is needed of them -/

lemma em_pos {p : ℝ} (hp : 0 < p) : 0 < exp p - 1 := by have := one_lt_exp_iff.2 hp; linarith

/-- `0 ≤ G₂ ≤ 1/6` and `G₃ ≤ G₂` everywhere. -/
lemma G2_bounds (y : ℝ) : 0 ≤ G2 y ∧ G2 y ≤ 1 / 6 ∧ G3 y ≤ G2 y := by
  rcases lt_trichotomy y 0 with h | h | h
  · obtain ⟨p, hp, rfl⟩ : ∃ p, 0 < p ∧ y = -p := ⟨-y, by linarith, by ring⟩
    obtain ⟨-, -, h2, h3⟩ := closed_left hp
    have e := em_pos hp
    have ne := e.ne'
    rw [h2, h3]
    refine ⟨?_, ?_, ?_⟩
    · rw [show exp p * ((p - 2) * exp p + p + 2) / (exp p - 1) ^ 3 = (1 * p * exp p ^ 2 + 1 * p * exp p - 2 * exp p ^ 2 + 2 * exp p) / (exp p - 1) ^ 3 by field_simp; ring]
      exact div_nonneg (two_ge hp.le) (by positivity)
    · rw [← sub_nonneg, show 1 / 6 - exp p * ((p - 2) * exp p + p + 2) / (exp p - 1) ^ 3 = (-6 * p * exp p ^ 2 - 6 * p * exp p + 1 * exp p ^ 3 + 9 * exp p ^ 2 - 9 * exp p - 1) / (6 * (exp p - 1) ^ 3) by field_simp; ring]
      exact div_nonneg (two_le hp.le) (by positivity)
    · rw [← sub_nonneg, show exp p * ((p - 2) * exp p + p + 2) / (exp p - 1) ^ 3 - -(exp p * (3 * (exp p ^ 2 - 1) - p * (exp p ^ 2 + 4 * exp p + 1))) / (exp p - 1) ^ 4 =
        (-4 * p * exp p ^ 2 - 2 * p * exp p + 1 * exp p ^ 3 + 4 * exp p ^ 2 - 5 * exp p) / (exp p - 1) ^ 4 by field_simp; ring]
      exact div_nonneg (three_left hp.le) (by positivity)
  · subst h; rw [at_zero.2.2.1, at_zero.2.2.2]; norm_num
  · obtain ⟨-, -, h2, h3⟩ := closed h.ne'
    have e := em_pos h
    have ne := e.ne'
    rw [h2, h3]
    refine ⟨?_, ?_, ?_⟩
    · rw [show exp y * ((y - 2) * exp y + y + 2) / (exp y - 1) ^ 3 = (1 * y * exp y ^ 2 + 1 * y * exp y - 2 * exp y ^ 2 + 2 * exp y) / (exp y - 1) ^ 3 by field_simp; ring]
      exact div_nonneg (two_ge h.le) (by positivity)
    · rw [← sub_nonneg, show 1 / 6 - exp y * ((y - 2) * exp y + y + 2) / (exp y - 1) ^ 3 = (-6 * y * exp y ^ 2 - 6 * y * exp y + 1 * exp y ^ 3 + 9 * exp y ^ 2 - 9 * exp y - 1) / (6 * (exp y - 1) ^ 3) by field_simp; ring]
      exact div_nonneg (two_le h.le) (by positivity)
    · rw [← sub_nonneg, show exp y * ((y - 2) * exp y + y + 2) / (exp y - 1) ^ 3 - exp y * (3 * (exp y ^ 2 - 1) - y * (exp y ^ 2 + 4 * exp y + 1)) / (exp y - 1) ^ 4 =
        (2 * y * exp y ^ 3 + 4 * y * exp y ^ 2 - 5 * exp y ^ 3 + 4 * exp y ^ 2 + 1 * exp y) / (exp y - 1) ^ 4 by field_simp; ring]
      exact div_nonneg (three_right h.le) (by positivity)

lemma G1_mono : Monotone G1 := monotone_of_deriv_nonneg (fun y => (G1_slope y).differentiableAt) fun y => by rw [(G1_slope y).deriv]; exact (G2_bounds y).1

lemma G1_left {y : ℝ} (h : y ≤ 0) : G1 y ≤ -(1 / 2) := (G1_mono h).trans at_zero.2.1.le
lemma G1_right {y : ℝ} (h : 0 ≤ y) : -(1 / 2) ≤ G1 y := at_zero.2.1.ge.trans (G1_mono h)

lemma G1_low (y : ℝ) : -1 ≤ G1 y := by
  rcases le_or_gt 0 y with h | h
  · linarith [G1_right h]
  · obtain ⟨p, hp, rfl⟩ : ∃ p, 0 < p ∧ y = -p := ⟨-y, by linarith, by ring⟩
    obtain ⟨-, h1, -, -⟩ := closed_left hp
    have e := em_pos hp
    have ne := e.ne'
    rw [h1, ← sub_nonneg, show (p * exp p - exp p ^ 2 + exp p) / (exp p - 1) ^ 2 - -1 = (1 * p * exp p - 1 * exp p + 1) / (exp p - 1) ^ 2 by field_simp; ring]
    exact div_nonneg (one_left_low hp.le) (by positivity)

lemma G1_neg (y : ℝ) : G1 y ≤ 0 := by
  rcases le_or_gt y 0 with h | h
  · linarith [G1_left h]
  · obtain ⟨-, h1, -, -⟩ := closed h.ne'
    have e := em_pos h
    have ne := e.ne'
    rw [h1, ← sub_nonneg, show 0 - (1 / (exp y - 1) - y * exp y / (exp y - 1) ^ 2) = (1 * y * exp y - 1 * exp y + 1) / (exp y - 1) ^ 2 by field_simp; ring]
    exact div_nonneg (one_right_up h.le) (by positivity)

lemma G_anti : Antitone G := antitone_of_deriv_nonpos (fun y => (G_slope y).differentiableAt) fun y => by rw [(G_slope y).deriv]; exact G1_neg y

lemma G_left {y : ℝ} (h : y ≤ 0) : 1 ≤ G y := at_zero.1.ge.trans (G_anti h)
lemma G_right {y : ℝ} (h : 0 ≤ y) : G y ≤ 1 := (G_anti h).trans at_zero.1.le

/-- To the left of 0 the leading part of the slope has the sign of `1 - e^y`, with room: for `a = 1/2` and for `a = 0`. -/
lemma lead_left {y : ℝ} (h : y ≤ 0) : (1 - exp y) * (1 / 4 - exp y / 12) ≤ (G y - 1) * G2 y - 1 / 2 * (1 / 2 + G1 y) ∧ (1 - exp y) * (1 / 4) ≤ (G y - 1) * G2 y - (1 / 2 + G1 y) := by
  rcases h.eq_or_lt with h | h
  · subst h; rw [at_zero.1, at_zero.2.1]; norm_num
  obtain ⟨p, hp, rfl⟩ : ∃ p, 0 < p ∧ y = -p := ⟨-y, by linarith, by ring⟩
  obtain ⟨h0, h1, h2, -⟩ := closed_left hp
  have e := em_pos hp
  have ne := e.ne'
  have ep := exp_pos p
  rw [h0, h1, h2, exp_neg]
  constructor
  · rw [← sub_nonneg, show (p * exp p / (exp p - 1) - 1) * (exp p * ((p - 2) * exp p + p + 2) / (exp p - 1) ^ 3) - 1 / 2 * (1 / 2 + (p * exp p - exp p ^ 2 + exp p) / (exp p - 1) ^ 2) - (1 - (exp p)⁻¹) * (1 / 4 - (exp p)⁻¹ / 12) =
      (12 * p ^ 2 * exp p ^ 5 + 12 * p ^ 2 * exp p ^ 4 - 42 * p * exp p ^ 5 + 36 * p * exp p ^ 4 + 6 * p * exp p ^ 3 + 34 * exp p ^ 5 - 83 * exp p ^ 4 + 70 * exp p ^ 3 - 28 * exp p ^ 2 + 8 * exp p - 1) / (12 * exp p ^ 2 * (exp p - 1) ^ 4) by field_simp; ring]
    exact div_nonneg (lead_half hp.le) (by positivity)
  · rw [← sub_nonneg, show (p * exp p / (exp p - 1) - 1) * (exp p * ((p - 2) * exp p + p + 2) / (exp p - 1) ^ 3) - (1 / 2 + (p * exp p - exp p ^ 2 + exp p) / (exp p - 1) ^ 2) - (1 - (exp p)⁻¹) * (1 / 4) =
      (4 * p ^ 2 * exp p ^ 4 + 4 * p ^ 2 * exp p ^ 3 - 16 * p * exp p ^ 4 + 16 * p * exp p ^ 3 + 1 * exp p ^ 5 + 9 * exp p ^ 4 - 26 * exp p ^ 3 + 22 * exp p ^ 2 - 7 * exp p + 1) / (4 * exp p * (exp p - 1) ^ 4) by field_simp; ring]
    exact div_nonneg (lead_zero hp.le) (by positivity)

/-- `G + G₁`, which falls, is at least 0.92 from `y = -1` down; so `G₁ ≥ -1 + 0.92 e^y`. -/
lemma G1_far {y : ℝ} (h : y ≤ -1) : 0.92 * exp y - 1 ≤ G1 y := by
  have anti : AntitoneOn (fun y => G y + G1 y) (Iic 0) := by
    refine antitoneOn_of_deriv_nonpos (convex_Iic 0) (continuous_G.add continuous_G1).continuousOn (fun y _ => ((G_slope y).add (G1_slope y)).differentiableAt.differentiableWithinAt) fun y hy => ?_
    rw [interior_Iic] at hy
    have := ((G_slope y).add (G1_slope y)).deriv
    rw [show (fun y => G y + G1 y) = G + G1 from rfl, this]; linarith [G1_left (mem_Iio.1 hy).le, (G2_bounds y).2.1]
  have a := anti (show y ∈ Iic (0 : ℝ) by simp only [mem_Iic]; linarith) (show (-1 : ℝ) ∈ Iic (0 : ℝ) by simp) h
  have b : 0.92 ≤ G (-1) + G1 (-1) := by
    obtain ⟨h0, h1, -, -⟩ := closed_left one_pos
    have e1 := exp_one_gt_d9; have e2 := exp_one_lt_d9
    have ne : exp 1 - 1 ≠ 0 := by linarith
    have : G (-1) + G1 (-1) = exp 1 / (exp 1 - 1) ^ 2 := by rw [h0, h1]; field_simp; ring
    rw [this, le_div_iff₀ (by positivity)]; nlinarith
  simp only at a
  -- `G₁ = -1 + e^y (G + G₁)`
  have e := one_G y
  have : G1 y = -1 + exp y * (G y + G1 y) := by linarith
  rw [this]
  have := mul_le_mul_of_nonneg_left (b.trans a) (exp_pos y).le
  linarith

end Surpyval.GammaRunningCurve
