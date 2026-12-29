import SurpyvalProofs.LargerFamiliesNormalShape

/-!
**Lemma 7** of larger_families.rst: what the mean of `λ⁴ max(1, (1 - λ Q)^{-2})` over a range is at most, from the row's two slopes; for ranges
with two finite ends (an open end is a far one).
-/

open Real Set MeasureTheory intervalIntegral
open Surpyval.LargerFamiliesNormalShape

namespace Surpyval.LargerFamiliesMoments

/-- The density of `w`. -/
noncomputable def gw (Q t : ℝ) : ℝ := exp (fw (Q, t))

/-- What the mean is taken of. -/
noncomputable def fourth (Q t : ℝ) : ℝ := lam Q t ^ 4 * max 1 (1 / (1 - lam Q t * Q) ^ 2)

variable {Q x y h : ℝ}

lemma gw_pos (Q t : ℝ) : 0 < gw Q t := exp_pos _

lemma hasDeriv_lam (hQ : Q ≠ 0) (t : ℝ) : HasDerivAt (lam Q) (-exp (Q * t)) t := by
  have h1 : HasDerivAt (fun t => Q * t) Q t := by simpa using (hasDerivAt_id t).const_mul Q
  refine ((h1.exp.const_sub 1).div_const Q).congr_deriv ?_
  field_simp

lemma hasDeriv_gw (hQ : Q ≠ 0) (t : ℝ) : HasDerivAt (gw Q) (lam Q t * gw Q t) t := by
  have h1 : HasDerivAt (fun t => Q * t) Q t := by simpa using (hasDerivAt_id t).const_mul Q
  have h2 : HasDerivAt (fun t => fw (Q, t)) (lam Q t) t := by
    refine ((((h1.add_const 1).sub h1.exp).div_const (Q ^ 2)).const_add (Surpyval.LargerFamiliesTilt.cw Q)).congr_deriv ?_
    rw [lam]; field_simp
  exact h2.exp.congr_deriv (by rw [gw]; ring)

lemma lam_cont (hQ : Q ≠ 0) : Continuous (lam Q) := continuous_iff_continuousAt.2 fun t => (hasDeriv_lam hQ t).continuousAt
lemma gw_cont (hQ : Q ≠ 0) : Continuous (gw Q) := continuous_iff_continuousAt.2 fun t => (hasDeriv_gw hQ t).continuousAt

lemma lam_sign (hQ : 0 < Q) (t : ℝ) : (0 ≤ t → lam Q t ≤ 0) ∧ (t ≤ 0 → 0 ≤ lam Q t) := by
  constructor <;> intro ht <;> rw [lam]
  · exact div_nonpos_of_nonpos_of_nonneg (by linarith [one_le_exp (mul_nonneg hQ.le ht)]) hQ.le
  · exact div_nonneg (by linarith [exp_le_one_iff.2 (mul_nonpos_of_nonneg_of_nonpos hQ.le ht)]) hQ.le

lemma lam_anti (hQ : 0 < Q) : Antitone (lam Q) := fun s t hst => by
  rw [lam, lam]
  refine div_le_div_of_nonneg_right ?_ hQ.le
  linarith [exp_le_exp.2 (mul_le_mul_of_nonneg_left hst hQ.le)]

lemma ii {φ : ℝ → ℝ} (hφ : Continuous φ) (x y : ℝ) : IntervalIntegrable φ volume x y := hφ.intervalIntegrable _ _

/-- Integrals of a slope. -/
lemma ftc {F F' : ℝ → ℝ} (hd : ∀ t, HasDerivAt F (F' t) t) (hF : Continuous F') (x y : ℝ) : ∫ t in x..y, F' t = F y - F x :=
  integral_eq_sub_of_hasDerivAt (fun t _ => hd t) (ii hF x y)

lemma area_pos (hQ : Q ≠ 0) (hxy : x < y) : 0 < ∫ t in x..y, gw Q t :=
  intervalIntegral_pos_of_pos (ii (gw_cont hQ) x y) (gw_pos Q) hxy

/-! ## A range to the right of 0 -/

/-- `R(h)`. -/
noncomputable def bound2 (h Q : ℝ) : ℝ := 1 + h * Q + h ^ 2
noncomputable def bound3 (h Q : ℝ) : ℝ := 2 * Q * bound2 h Q + 2 * h + h ^ 3
noncomputable def boundR (h Q : ℝ) : ℝ := 3 * Q * bound3 h Q + 3 * bound2 h Q + h ^ 4

/-- The integrals by parts, in `X = -λ`. -/
lemma parts_right (hQ : 0 < Q) (n : ℕ) (x y : ℝ) :
    ∫ t in x..y, (-lam Q t) ^ (n + 2) * gw Q t = (-lam Q x) ^ (n + 1) * gw Q x - (-lam Q y) ^ (n + 1) * gw Q y +
      (n + 1) * ((∫ t in x..y, (-lam Q t) ^ n * gw Q t) + Q * ∫ t in x..y, (-lam Q t) ^ (n + 1) * gw Q t) := by
  have hl := lam_cont hQ.ne'
  have hg := gw_cont hQ.ne'
  have hd : ∀ t, HasDerivAt (fun t => (-lam Q t) ^ (n + 1) * gw Q t)
      ((n + 1) * ((-lam Q t) ^ n * gw Q t + Q * ((-lam Q t) ^ (n + 1) * gw Q t)) - (-lam Q t) ^ (n + 2) * gw Q t) t := by
    intro t
    refine (((hasDeriv_lam hQ.ne' t).neg.pow (n + 1)).mul (hasDeriv_gw hQ.ne' t)).congr_deriv ?_
    have e := one_sub_lam (Q := Q) (w := t) hQ.ne'
    simp only [Pi.pow_apply, Pi.neg_apply, neg_neg, ← e]
    push_cast; ring
  have h1 := ftc hd (by fun_prop) x y
  rw [intervalIntegral.integral_sub (ii (by fun_prop) x y) (ii (by fun_prop) x y), intervalIntegral.integral_const_mul,
    intervalIntegral.integral_add (ii (by fun_prop) x y) (ii (by fun_prop) x y), intervalIntegral.integral_const_mul] at h1
  linarith

lemma parts_one (hQ : 0 < Q) (x y : ℝ) : ∫ t in x..y, lam Q t * gw Q t = gw Q y - gw Q x :=
  ftc (hasDeriv_gw hQ.ne') ((lam_cont hQ.ne').mul (gw_cont hQ.ne')) x y

lemma fourth_right (hQ : 0 < Q) {t : ℝ} (ht : 0 ≤ t) : fourth Q t = (-lam Q t) ^ 4 := by
  have h1 : 1 ≤ 1 - lam Q t * Q := by nlinarith [(lam_sign hQ t).1 ht]
  have h2 : 1 / (1 - lam Q t * Q) ^ 2 ≤ 1 := by rw [div_le_one (by positivity)]; exact one_le_pow₀ h1
  rw [fourth, max_eq_left h2]; ring

/-- **Lemma 7**, a range that begins at `x ≥ 0`: with the density at `x` at most `h` times the chance, and `x₀ = -λ(x) ≤ b ≤ h`. -/
lemma right_moment (hQ : 0 < Q) (hx : 0 ≤ x) (hxy : x < y) (hh : gw Q x ≤ h * ∫ t in x..y, gw Q t) {b : ℝ} (hb : -lam Q x ≤ b) (hb0 : 0 ≤ b) :
    ∫ t in x..y, fourth Q t * gw Q t ≤
      (3 * Q * (2 * Q * (1 + h * Q + b * h) + 2 * h + b ^ 2 * h) + 3 * (1 + h * Q + b * h) + b ^ 3 * h) * ∫ t in x..y, gw Q t := by
  set I := ∫ t in x..y, gw Q t with hI
  have hI0 : 0 < I := area_pos hQ.ne' hxy
  have x0 : 0 ≤ -lam Q x := by linarith [(lam_sign hQ x).1 hx]
  have y0 : 0 ≤ -lam Q y := by linarith [(lam_sign hQ y).1 (hx.trans hxy.le)]
  have gx := (gw_pos Q x).le
  have gy := (gw_pos Q y).le
  have top : ∀ n : ℕ, (-lam Q x) ^ n * gw Q x ≤ b ^ n * h * I := fun n => by
    calc _ ≤ b ^ n * (h * I) := mul_le_mul (pow_le_pow_left₀ x0 hb n) hh gx (by positivity)
      _ = _ := by ring
  have low : ∀ n : ℕ, 0 ≤ (-lam Q y) ^ n * gw Q y := fun n => mul_nonneg (pow_nonneg y0 n) gy
  have a1 : ∫ t in x..y, (-lam Q t) ^ 1 * gw Q t ≤ h * I := by
    have h1 := parts_one hQ x y
    have : ∫ t in x..y, (-lam Q t) ^ 1 * gw Q t = -∫ t in x..y, lam Q t * gw Q t := by
      rw [← intervalIntegral.integral_neg]; congr 1; ext t; ring
    rw [this, h1]; linarith
  have a0 : ∫ t in x..y, (-lam Q t) ^ 0 * gw Q t = I := by simp only [pow_zero, one_mul]; rfl
  have b2 := parts_right hQ 0 x y
  have b3 := parts_right hQ 1 x y
  have b4 := parts_right hQ 2 x y
  norm_num only at b2 b3 b4
  rw [a0] at b2
  have t1 := top 1
  have t2 := top 2
  have t3 := top 3
  have l1 := low 1
  have l2 := low 2
  have l3 := low 3
  have a2 : ∫ t in x..y, (-lam Q t) ^ 2 * gw Q t ≤ (1 + h * Q + b * h) * I := by
    rw [b2]; nlinarith [mul_le_mul_of_nonneg_left a1 hQ.le]
  have a3 : ∫ t in x..y, (-lam Q t) ^ 3 * gw Q t ≤ (2 * Q * (1 + h * Q + b * h) + 2 * h + b ^ 2 * h) * I := by
    rw [b3]; nlinarith [mul_le_mul_of_nonneg_left a2 hQ.le]
  have e : ∫ t in x..y, fourth Q t * gw Q t = ∫ t in x..y, (-lam Q t) ^ 4 * gw Q t := by
    refine intervalIntegral.integral_congr fun t ht => ?_
    rw [uIcc_of_le hxy.le] at ht
    rw [fourth_right hQ (hx.trans ht.1)]
  rw [e, b4]
  nlinarith [mul_le_mul_of_nonneg_left a3 hQ.le]

/-- The slope at the near end is at most `h`. -/
lemma right_edge (hQ : 0 < Q) (hxy : x < y) (hh : gw Q x ≤ h * ∫ t in x..y, gw Q t) : -lam Q x ≤ h := by
  set I := ∫ t in x..y, gw Q t with hI
  have hI0 : 0 < I := area_pos hQ.ne' hxy
  have hl := lam_cont hQ.ne'
  have hg := gw_cont hQ.ne'
  have h1 := parts_one hQ x y
  have h2 : ∫ t in x..y, lam Q t * gw Q t ≤ ∫ t in x..y, lam Q x * gw Q t :=
    integral_mono_on hxy.le (ii (by fun_prop) x y) (ii (by fun_prop) x y) fun t ht =>
      mul_le_mul_of_nonneg_right (lam_anti hQ ht.1) (gw_pos Q t).le
  rw [intervalIntegral.integral_const_mul, h1] at h2
  have h3 : -lam Q x * I ≤ h * I := by linarith [(gw_pos Q y).le]
  exact le_of_mul_le_mul_right h3 hI0

theorem ggamma_fourth_right (hQ : 0 < Q) (hx : 0 ≤ x) (hxy : x < y) (hh : gw Q x ≤ h * ∫ t in x..y, gw Q t) :
    ∫ t in x..y, fourth Q t * gw Q t ≤ boundR h Q * ∫ t in x..y, gw Q t := by
  have h1 := right_edge hQ hxy hh
  have h0 : 0 ≤ h := by linarith [(lam_sign hQ x).1 hx]
  refine (right_moment hQ hx hxy hh h1 h0).trans (le_of_eq ?_)
  simp only [boundR, bound3, bound2]; ring

/-! ## A range to the left of 0 -/

/-- `L(h)`. -/
noncomputable def boundL (h Q : ℝ) : ℝ :=
  (3 + 2 * Q ^ 2) / ((1 - Q ^ 2) * (1 - 2 * Q ^ 2)) * (1 + h * Q / (1 - h * Q) + h * Q / (1 - h * Q) ^ 2) +
    (h * Q + 3 * h ^ 2 + h ^ 4) / (1 - h * Q) ^ 2

lemma hasDeriv_e (Q t : ℝ) (c : ℝ) : HasDerivAt (fun t => exp (-(c * (Q * t)))) (-(c * Q) * exp (-(c * (Q * t)))) t := by
  have h0 : HasDerivAt (fun t => c * (Q * t)) (c * Q) t := by simpa using ((hasDerivAt_id t).const_mul Q).const_mul c
  have h1 : HasDerivAt (fun t => -(c * (Q * t))) (-(c * Q)) t := h0.neg
  exact h1.exp.congr_deriv (by ring)

lemma fourth_left (hQ : 0 < Q) {t : ℝ} (ht : t ≤ 0) : fourth Q t = lam Q t ^ 4 * exp (-(2 * (Q * t))) := by
  have e := one_sub_lam (Q := Q) (w := t) hQ.ne'
  have h1 : exp (Q * t) ≤ 1 := exp_le_one_iff.2 (mul_nonpos_of_nonneg_of_nonpos hQ.le ht)
  have h2 : 1 / exp (Q * t) ^ 2 = exp (-(2 * (Q * t))) := by rw [exp_neg, ← exp_nat_mul, one_div]; norm_num
  have h3 : 1 ≤ 1 / exp (Q * t) ^ 2 := by
    rw [le_div_iff₀ (by positivity), one_mul]; exact pow_le_one₀ (exp_pos _).le h1
  rw [fourth, e, max_eq_right h3, h2]

/-- With the weight `(1 - λ Q)^{-2}`: the moments of `λ`, from the one of order 0. `b ≥ λ(y)`, and `B` is at least `(1 - λ(y) Q)^{-2}` times the density
at `y`. -/
lemma left_moment (hQ : 0 < Q) (hQ1 : Q ≤ 1 / 4) (hy : y ≤ 0) (hxy : x < y) {b B : ℝ} (hb : lam Q y ≤ b) (hB : exp (-(2 * (Q * y))) * gw Q y ≤ B)
    (hbQ : b * Q ≤ 1) :
    ∫ t in x..y, fourth Q t * gw Q t ≤ (3 + 2 * Q ^ 2) * (∫ t in x..y, exp (-(2 * (Q * t))) * gw Q t) + B * (Q + 3 * b + b ^ 3) := by
  have hl := lam_cont hQ.ne'
  have hg := gw_cont hQ.ne'
  -- one slope gives all
  let W : ℝ → ℝ := fun t => exp (-(2 * (Q * t))) * gw Q t
  have hW : Continuous W := by simp only [W]; fun_prop
  have hd : ∀ t, HasDerivAt (fun t => (Q + 3 * lam Q t - Q * lam Q t ^ 2 + lam Q t ^ 3) * W t)
      (lam Q t ^ 4 * W t - (3 + 2 * Q ^ 2) * W t) t := by
    intro t
    have d1 := hasDeriv_lam hQ.ne' t
    have dW : HasDerivAt W ((lam Q t - 2 * Q) * W t) t :=
      ((hasDeriv_e Q t 2).mul (hasDeriv_gw hQ.ne' t)).congr_deriv (by simp only [W]; ring)
    have e := one_sub_lam (Q := Q) (w := t) hQ.ne'
    refine ((((d1.const_mul 3).const_add Q).sub ((d1.pow 2).const_mul Q)).add (d1.pow 3) |>.mul dW).congr_deriv ?_
    simp only [Pi.add_apply, Pi.sub_apply, Pi.pow_apply, ← e]
    push_cast; ring
  have h1 := ftc hd (by fun_prop) x y
  rw [intervalIntegral.integral_sub (ii (by fun_prop) x y) (ii (by fun_prop) x y), intervalIntegral.integral_const_mul] at h1
  have e : ∫ t in x..y, fourth Q t * gw Q t = ∫ t in x..y, lam Q t ^ 4 * W t := by
    refine intervalIntegral.integral_congr fun t ht => ?_
    rw [uIcc_of_le hxy.le] at ht
    simp only [W]
    rw [fourth_left hQ (ht.2.trans hy)]; ring
  have ly := (lam_sign hQ y).2 hy
  have lx := (lam_sign hQ x).2 (hxy.le.trans hy)
  have xq : lam Q x * Q ≤ 1 := by have := one_sub_lam (Q := Q) (w := x) hQ.ne'; have := exp_pos (Q * x); linarith
  have Wx : 0 < W x := mul_pos (exp_pos _) (gw_pos _ _)
  have Wy : 0 < W y := mul_pos (exp_pos _) (gw_pos _ _)
  have h2 : 0 ≤ (Q + 3 * lam Q x - Q * lam Q x ^ 2 + lam Q x ^ 3) * W x := by
    refine mul_nonneg ?_ Wx.le
    have : Q * lam Q x ^ 2 ≤ lam Q x := by nlinarith
    have : 0 ≤ lam Q x ^ 3 := by positivity
    linarith
  have h3 : (Q + 3 * lam Q y - Q * lam Q y ^ 2 + lam Q y ^ 3) * W y ≤ B * (Q + 3 * b + b ^ 3) := by
    have b0 : 0 ≤ b := ly.trans hb
    have c1 : Q + 3 * lam Q y - Q * lam Q y ^ 2 + lam Q y ^ 3 ≤ Q + 3 * b + b ^ 3 := by
      have := pow_le_pow_left₀ ly hb 3
      have : 0 ≤ Q * lam Q y ^ 2 := by positivity
      linarith
    calc _ ≤ (Q + 3 * b + b ^ 3) * W y := mul_le_mul_of_nonneg_right c1 Wy.le
      _ ≤ (Q + 3 * b + b ^ 3) * B := mul_le_mul_of_nonneg_left hB (by positivity)
      _ = _ := by ring
  rw [e]
  have h4 : ∫ t in x..y, exp (-(2 * (Q * t))) * gw Q t = ∫ t in x..y, W t := rfl
  rw [h4]
  linarith

/-- The moment of order 0, with the weight `(1 - λ Q)^{-2}`; `u ≥ (1 - λ(y) Q)^{-1}`. -/
lemma left_weight (hQ : 0 < Q) (hQ1 : Q ≤ 1 / 4) (hxy : x < y) (hh : gw Q y ≤ h * ∫ t in x..y, gw Q t) (h0 : 0 ≤ h) {u : ℝ}
    (hu : exp (-(Q * y)) ≤ u) : ∫ t in x..y, exp (-(2 * (Q * t))) * gw Q t ≤
      1 / ((1 - Q ^ 2) * (1 - 2 * Q ^ 2)) * (1 + h * Q * u + h * Q * u ^ 2) * ∫ t in x..y, gw Q t := by
  have hg := gw_cont hQ.ne'
  set I := ∫ t in x..y, gw Q t with hI
  have hI0 : 0 < I := area_pos hQ.ne' hxy
  have u0 : 0 < u := (exp_pos _).trans_le hu
  have q1 : 0 < 1 - Q ^ 2 := by nlinarith
  have q2 : 0 < 1 - 2 * Q ^ 2 := by nlinarith
  -- `(1 - j Q²) E r^{-j} = E r^{1 - j}` and what the ends give
  have step : ∀ c : ℝ, (1 - c * Q ^ 2) * (∫ t in x..y, exp (-(c * (Q * t))) * gw Q t) ≤
      (∫ t in x..y, exp (-((c - 1) * (Q * t))) * gw Q t) + Q * (exp (-(c * (Q * y))) * gw Q y) := by
    intro c
    have hd : ∀ t, HasDerivAt (fun t => Q * (exp (-(c * (Q * t))) * gw Q t))
        ((1 - c * Q ^ 2) * (exp (-(c * (Q * t))) * gw Q t) - exp (-((c - 1) * (Q * t))) * gw Q t) t := by
      intro t
      refine (((hasDeriv_e Q t c).mul (hasDeriv_gw hQ.ne' t)).const_mul Q).congr_deriv ?_
      have e : exp (-((c - 1) * (Q * t))) = exp (-(c * (Q * t))) * exp (Q * t) := by rw [← exp_add]; congr 1; ring
      rw [e, lam]; field_simp; ring
    have h1 := ftc hd (by fun_prop) x y
    rw [intervalIntegral.integral_sub (ii (by fun_prop) x y) (ii (by fun_prop) x y), intervalIntegral.integral_const_mul] at h1
    have : 0 ≤ Q * (exp (-(c * (Q * x))) * gw Q x) := by have := gw_pos Q x; positivity
    linarith
  have s1 := step 1
  have s2 := step 2
  norm_num only at s1 s2
  have e0 : ∫ t in x..y, exp (-(0 * (Q * t))) * gw Q t = I := by simp only [zero_mul, neg_zero, exp_zero, one_mul]; rfl
  rw [e0] at s1
  have w1 : exp (-(1 * (Q * y))) * gw Q y ≤ u * (h * I) :=
    mul_le_mul (by rwa [one_mul]) hh (gw_pos Q y).le u0.le
  have w2 : exp (-(2 * (Q * y))) * gw Q y ≤ u ^ 2 * (h * I) := by
    refine mul_le_mul ?_ hh (gw_pos Q y).le (by positivity)
    have : exp (-(2 * (Q * y))) = exp (-(Q * y)) ^ 2 := by rw [← exp_nat_mul]; congr 1; push_cast; ring
    rw [this]; exact pow_le_pow_left₀ (exp_pos _).le hu 2
  set A := ∫ t in x..y, exp (-(1 * (Q * t))) * gw Q t with hA
  set Z := ∫ t in x..y, exp (-(2 * (Q * t))) * gw Q t with hZ
  have r1 : (1 - Q ^ 2) * A ≤ (1 + h * Q * u) * I := by nlinarith [mul_le_mul_of_nonneg_left w1 hQ.le]
  have r2 : (1 - 2 * Q ^ 2) * Z ≤ A + h * Q * u ^ 2 * I := by nlinarith [mul_le_mul_of_nonneg_left w2 hQ.le]
  have r3 : (1 - Q ^ 2) * (h * Q * u ^ 2 * I) ≤ h * Q * u ^ 2 * I := by
    have : 0 ≤ h * Q * u ^ 2 * I := by positivity
    nlinarith [sq_nonneg Q]
  have r4 : (1 - Q ^ 2) * (1 - 2 * Q ^ 2) * Z ≤ (1 + h * Q * u + h * Q * u ^ 2) * I := by
    have := mul_le_mul_of_nonneg_left r2 q1.le
    linarith
  rw [mul_assoc, one_div, ← div_eq_inv_mul, le_div_iff₀ (by positivity)]
  linarith

lemma left_edge (hQ : 0 < Q) (hxy : x < y) (hh : gw Q y ≤ h * ∫ t in x..y, gw Q t) : lam Q y ≤ h := by
  set I := ∫ t in x..y, gw Q t with hI
  have hI0 : 0 < I := area_pos hQ.ne' hxy
  have hl := lam_cont hQ.ne'
  have hg := gw_cont hQ.ne'
  have h1 := parts_one hQ x y
  have h2 : ∫ t in x..y, lam Q y * gw Q t ≤ ∫ t in x..y, lam Q t * gw Q t :=
    integral_mono_on hxy.le (ii (by fun_prop) x y) (ii (by fun_prop) x y) fun t ht =>
      mul_le_mul_of_nonneg_right (lam_anti hQ ht.2) (gw_pos Q t).le
  rw [intervalIntegral.integral_const_mul, h1] at h2
  have h3 : lam Q y * I ≤ h * I := by linarith [(gw_pos Q x).le]
  exact le_of_mul_le_mul_right h3 hI0

/-- **Lemma 7**, a range that ends at `y ≤ 0`. -/
theorem ggamma_fourth_left (hQ : 0 < Q) (hQ1 : Q ≤ 1 / 4) (hy : y ≤ 0) (hxy : x < y) (hh : gw Q y ≤ h * ∫ t in x..y, gw Q t) (hp : h * Q < 1) :
    ∫ t in x..y, fourth Q t * gw Q t ≤ boundL h Q * ∫ t in x..y, gw Q t := by
  have h1 := left_edge hQ hxy hh
  have h0 : 0 ≤ h := ((lam_sign hQ y).2 hy).trans h1
  have p0 : 0 < 1 - h * Q := by linarith
  have hu : exp (-(Q * y)) ≤ 1 / (1 - h * Q) := by
    have e := one_sub_lam (Q := Q) (w := y) hQ.ne'
    rw [exp_neg, ← one_div, ← e]
    exact one_div_le_one_div_of_le p0 (by nlinarith)
  set I := ∫ t in x..y, gw Q t with hI
  have hI0 : 0 < I := area_pos hQ.ne' hxy
  have hB : exp (-(2 * (Q * y))) * gw Q y ≤ (1 / (1 - h * Q)) ^ 2 * (h * I) := by
    refine mul_le_mul ?_ hh (gw_pos Q y).le (by positivity)
    have : exp (-(2 * (Q * y))) = exp (-(Q * y)) ^ 2 := by rw [← exp_nat_mul]; congr 1; push_cast; ring
    rw [this]; exact pow_le_pow_left₀ (exp_pos _).le hu 2
  have m := left_moment hQ hQ1 hy hxy h1 hB hp.le
  have w := mul_le_mul_of_nonneg_left (left_weight hQ hQ1 hxy hh h0 hu) (show 0 ≤ 3 + 2 * Q ^ 2 by positivity)
  refine (m.trans (add_le_add_left w _)).trans (le_of_eq ?_)
  have q1 : 1 - Q ^ 2 ≠ 0 := by nlinarith
  have q2 : 1 - 2 * Q ^ 2 ≠ 0 := by nlinarith
  have p1 : 1 - Q * h ≠ 0 := by rw [mul_comm]; exact p0.ne'
  rw [boundL, mul_comm h Q]
  field_simp
  ring

end Surpyval.LargerFamiliesMoments

#print axioms Surpyval.LargerFamiliesMoments.ggamma_fourth_right
#print axioms Surpyval.LargerFamiliesMoments.ggamma_fourth_left
