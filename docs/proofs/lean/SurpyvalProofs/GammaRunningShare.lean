import SurpyvalProofs.GammaRunningCurve
import SurpyvalProofs.GammaDirectScale

/-!
# The numbers `a` and `λ` for shapes above 2

For a direction `s > 0` let `y₀` be the number with `G(y₀) = k s`, `G` as in `GammaRunningCurve`. `share y₀` is the page's `a`, and `Ch y y₀` what is left of (ii) beside a square and a part without `y₀`: `half_square`, it is at least `-(G(y) - G(y₀))² / 2`.
-/

open Real Set Filter Topology

namespace Surpyval.GammaRunningShare

open GammaRunningLists GammaRunningCurve GammaDirectScale

lemma mix_a_form {p q P Q : ℝ} (e0 : P ≠ 0) (e0' : Q ≠ 0) (e1 : P - 1 ≠ 0) (e2 : Q - 1 ≠ 0) (e3 : P * Q - 1 ≠ 0) :
    ((1 + (1 / P)) / 2 * ((p * P / (P - 1)) - ((p + q) * (P * Q) / (P * Q - 1))) ^ 2 * ((P * Q) - 1 + (-(p + q))) - (((p + q) * (P * Q) / (P * Q - 1)) - 1) ^ 2 * ((1 / P) * (P * Q) - 1 - -p + (-(p + q)))) =
      (-1 * p ^ 3 * P ^ 2 * Q ^ 2 + 2 * p ^ 3 * P ^ 2 * Q - 1 * p ^ 3 * P ^ 2 - 1 * p ^ 3 * P * Q ^ 2 + 2 * p ^ 3 * P * Q - 1 * p ^ 3 * P + 2 * p ^ 2 * q * P ^ 4 * Q ^ 2 - 2 * p ^ 2 * q * P ^ 3 * Q ^ 2 - 2 * p ^ 2 * q * P ^ 3 * Q + 1 * p ^ 2 * q * P ^ 2 * Q ^ 2 + 2 * p ^ 2 * q * P ^ 2 * Q - 1 * p ^ 2 * q * P ^ 2 - 3 * p ^ 2 * q * P * Q ^ 2 + 4 * p ^ 2 * q * P * Q - 1 * p ^ 2 * q * P - 2 * p ^ 2 * P ^ 4 * Q ^ 3 + 2 * p ^ 2 * P ^ 4 * Q ^ 2 + 5 * p ^ 2 * P ^ 3 * Q ^ 3 - 6 * p ^ 2 * P ^ 3 * Q ^ 2 + 1 * p ^ 2 * P ^ 3 * Q - 1 * p ^ 2 * P ^ 2 * Q ^ 3 - 1 * p ^ 2 * P ^ 2 * Q ^ 2 + 3 * p ^ 2 * P ^ 2 * Q - 1 * p ^ 2 * P ^ 2 - 1 * p ^ 2 * P * Q ^ 2 + 2 * p ^ 2 * P * Q - 1 * p ^ 2 * P + 3 * p * q ^ 2 * P ^ 4 * Q ^ 2 - 5 * p * q ^ 2 * P ^ 3 * Q ^ 2 - 2 * p * q ^ 2 * P ^ 3 * Q + 5 * p * q ^ 2 * P ^ 2 * Q ^ 2 - 3 * p * q ^ 2 * P * Q ^ 2 + 2 * p * q ^ 2 * P * Q - 6 * p * q * P ^ 4 * Q ^ 3 + 2 * p * q * P ^ 4 * Q ^ 2 + 8 * p * q * P ^ 3 * Q ^ 3 + 2 * p * q * P ^ 3 * Q ^ 2 + 2 * p * q * P ^ 3 * Q - 2 * p * q * P ^ 2 * Q ^ 3 - 2 * p * q * P ^ 2 * Q ^ 2 - 8 * p * q * P ^ 2 * Q - 2 * p * q * P * Q ^ 2 + 6 * p * q * P * Q + 4 * p * P ^ 4 * Q ^ 3 - 4 * p * P ^ 4 * Q ^ 2 - 8 * p * P ^ 3 * Q ^ 3 + 4 * p * P ^ 3 * Q ^ 2 + 4 * p * P ^ 3 * Q + 4 * p * P ^ 2 * Q ^ 3 + 4 * p * P ^ 2 * Q ^ 2 - 8 * p * P ^ 2 * Q - 4 * p * P * Q ^ 2 + 4 * p * P * Q + 1 * q ^ 3 * P ^ 4 * Q ^ 2 - 3 * q ^ 3 * P ^ 3 * Q ^ 2 + 3 * q ^ 3 * P ^ 2 * Q ^ 2 - 1 * q ^ 3 * P * Q ^ 2 + 1 * q ^ 2 * P ^ 5 * Q ^ 3 - 3 * q ^ 2 * P ^ 4 * Q ^ 3 - 3 * q ^ 2 * P ^ 4 * Q ^ 2 + 3 * q ^ 2 * P ^ 3 * Q ^ 3 + 5 * q ^ 2 * P ^ 3 * Q ^ 2 + 4 * q ^ 2 * P ^ 3 * Q - 1 * q ^ 2 * P ^ 2 * Q ^ 3 - 1 * q ^ 2 * P ^ 2 * Q ^ 2 - 8 * q ^ 2 * P ^ 2 * Q - 1 * q ^ 2 * P * Q ^ 2 + 4 * q ^ 2 * P * Q + 4 * q * P ^ 4 * Q ^ 3 - 2 * q * P ^ 4 * Q ^ 2 - 8 * q * P ^ 3 * Q ^ 3 + 4 * q * P ^ 2 * Q ^ 3 + 6 * q * P ^ 2 * Q ^ 2 + 2 * q * P ^ 2 - 4 * q * P * Q ^ 2 - 4 * q * P + 2 * q - 2 * P ^ 4 * Q ^ 3 + 2 * P ^ 4 * Q ^ 2 + 4 * P ^ 3 * Q ^ 3 - 4 * P ^ 3 * Q - 2 * P ^ 2 * Q ^ 3 - 6 * P ^ 2 * Q ^ 2 + 6 * P ^ 2 * Q + 2 * P ^ 2 + 4 * P * Q ^ 2 - 4 * P - 2 * Q + 2) / (2 * (P - 1) ^ 2 * (P * Q - 1) ^ 2) := by
  field_simp
  ring

lemma mix_a_sign {p q : ℝ} (hp : 0 < p) (hq : 0 < q) : 0 ≤ ((1 + (1 / exp p)) / 2 * ((p * exp p / (exp p - 1)) - ((p + q) * (exp p * exp q) / (exp p * exp q - 1))) ^ 2 * ((exp p * exp q) - 1 + (-(p + q))) - (((p + q) * (exp p * exp q) / (exp p * exp q - 1)) - 1) ^ 2 * ((1 / exp p) * (exp p * exp q) - 1 - -p + (-(p + q)))) := by
  have h := mix_a hp.le hq.le
  rw [mix_a_form (exp_ne_zero p) (exp_ne_zero q) (em_pos hp).ne' (em_pos hq).ne' (by rw [← exp_add]; exact (em_pos (add_pos hp hq)).ne')]
  exact div_nonneg h (by positivity)

lemma mix_b_form {p q P Q : ℝ} (e0 : P ≠ 0) (e0' : Q ≠ 0) (e1 : P - 1 ≠ 0) (e2 : Q - 1 ≠ 0) (e3 : P * Q - 1 ≠ 0) :
    ((1 + (1 / (P * Q))) / 2 * (((p + q) * (P * Q) / (P * Q - 1)) - (p * P / (P - 1))) ^ 2 * (P - 1 + -p) - ((p * P / (P - 1)) - 1) ^ 2 * ((1 / (P * Q)) * P - 1 - (-(p + q)) + -p)) =
      (-1 * p ^ 3 * P ^ 2 * Q ^ 3 + 2 * p ^ 3 * P ^ 2 * Q ^ 2 - 1 * p ^ 3 * P ^ 2 * Q - 1 * p ^ 3 * P * Q ^ 2 + 2 * p ^ 3 * P * Q - 1 * p ^ 3 * P - 2 * p ^ 2 * q * P ^ 4 * Q ^ 3 + 2 * p ^ 2 * q * P ^ 3 * Q ^ 3 + 2 * p ^ 2 * q * P ^ 3 * Q ^ 2 - 2 * p ^ 2 * q * P ^ 2 * Q ^ 3 + 4 * p ^ 2 * q * P ^ 2 * Q ^ 2 - 4 * p ^ 2 * q * P ^ 2 * Q - 2 * p ^ 2 * q * P * Q ^ 2 + 2 * p ^ 2 * q * P * Q + 2 * p ^ 2 * P ^ 4 * Q ^ 3 - 2 * p ^ 2 * P ^ 4 * Q ^ 2 + 1 * p ^ 2 * P ^ 3 * Q ^ 3 - 6 * p ^ 2 * P ^ 3 * Q ^ 2 + 5 * p ^ 2 * P ^ 3 * Q - 1 * p ^ 2 * P ^ 2 * Q ^ 3 + 3 * p ^ 2 * P ^ 2 * Q ^ 2 - 1 * p ^ 2 * P ^ 2 * Q - 1 * p ^ 2 * P ^ 2 - 1 * p ^ 2 * P * Q ^ 2 + 2 * p ^ 2 * P * Q - 1 * p ^ 2 * P - 1 * p * q ^ 2 * P ^ 4 * Q ^ 3 + 2 * p * q ^ 2 * P ^ 3 * Q ^ 3 - 1 * p * q ^ 2 * P ^ 3 * Q ^ 2 - 1 * p * q ^ 2 * P ^ 2 * Q ^ 3 + 2 * p * q ^ 2 * P ^ 2 * Q ^ 2 - 1 * p * q ^ 2 * P * Q ^ 2 + 2 * p * q * P ^ 4 * Q ^ 3 + 2 * p * q * P ^ 4 * Q ^ 2 - 14 * p * q * P ^ 3 * Q ^ 2 + 2 * p * q * P ^ 3 * Q - 2 * p * q * P ^ 2 * Q ^ 3 + 14 * p * q * P ^ 2 * Q ^ 2 - 2 * p * q * P * Q ^ 2 - 2 * p * q * P * Q - 4 * p * P ^ 4 * Q ^ 3 + 4 * p * P ^ 4 * Q ^ 2 + 4 * p * P ^ 3 * Q ^ 3 + 4 * p * P ^ 3 * Q ^ 2 - 8 * p * P ^ 3 * Q - 8 * p * P ^ 2 * Q ^ 2 + 4 * p * P ^ 2 * Q + 4 * p * P ^ 2 + 4 * p * P * Q - 4 * p * P + 1 * q ^ 2 * P ^ 5 * Q ^ 3 - 3 * q ^ 2 * P ^ 4 * Q ^ 3 + 1 * q ^ 2 * P ^ 4 * Q ^ 2 + 3 * q ^ 2 * P ^ 3 * Q ^ 3 - 3 * q ^ 2 * P ^ 3 * Q ^ 2 - 1 * q ^ 2 * P ^ 2 * Q ^ 3 + 3 * q ^ 2 * P ^ 2 * Q ^ 2 - 1 * q ^ 2 * P * Q ^ 2 - 2 * q * P ^ 4 * Q ^ 3 + 4 * q * P ^ 3 * Q ^ 3 + 4 * q * P ^ 3 * Q ^ 2 - 2 * q * P ^ 2 * Q ^ 3 - 8 * q * P ^ 2 * Q ^ 2 - 2 * q * P ^ 2 * Q + 4 * q * P * Q ^ 2 + 4 * q * P * Q - 2 * q * Q + 2 * P ^ 4 * Q ^ 3 - 2 * P ^ 4 * Q ^ 2 - 4 * P ^ 3 * Q ^ 3 + 4 * P ^ 3 * Q + 2 * P ^ 2 * Q ^ 3 + 6 * P ^ 2 * Q ^ 2 - 6 * P ^ 2 * Q - 2 * P ^ 2 - 4 * P * Q ^ 2 + 4 * P + 2 * Q - 2) / (2 * Q * (P - 1) ^ 2 * (P * Q - 1) ^ 2) := by
  field_simp
  ring

lemma mix_b_sign {p q : ℝ} (hp : 0 < p) (hq : 0 < q) : 0 ≤ ((1 + (1 / (exp p * exp q))) / 2 * (((p + q) * (exp p * exp q) / (exp p * exp q - 1)) - (p * exp p / (exp p - 1))) ^ 2 * (exp p - 1 + -p) - ((p * exp p / (exp p - 1)) - 1) ^ 2 * ((1 / (exp p * exp q)) * exp p - 1 - (-(p + q)) + -p)) := by
  have h := mix_b hp.le hq.le
  rw [mix_b_form (exp_ne_zero p) (exp_ne_zero q) (em_pos hp).ne' (em_pos hq).ne' (by rw [← exp_add]; exact (em_pos (add_pos hp hq)).ne')]
  exact div_nonneg h (by positivity)

lemma mix_c_form {p q P Q : ℝ} (e0 : P ≠ 0) (e0' : Q ≠ 0) (e1 : P - 1 ≠ 0) (e2 : Q - 1 ≠ 0) (e3 : P * Q - 1 ≠ 0) :
    -((1 + P) / 2 * ((p / (P - 1)) - (q * Q / (Q - 1))) ^ 2 * (Q - 1 + -q) - ((q * Q / (Q - 1)) - 1) ^ 2 * (P * Q - 1 - p + -q)) =
      (1 * p ^ 2 * q * P * Q ^ 2 - 2 * p ^ 2 * q * P * Q + 1 * p ^ 2 * q * P + 1 * p ^ 2 * q * Q ^ 2 - 2 * p ^ 2 * q * Q + 1 * p ^ 2 * q - 1 * p ^ 2 * P * Q ^ 3 + 3 * p ^ 2 * P * Q ^ 2 - 3 * p ^ 2 * P * Q + 1 * p ^ 2 * P - 1 * p ^ 2 * Q ^ 3 + 3 * p ^ 2 * Q ^ 2 - 3 * p ^ 2 * Q + 1 * p ^ 2 - 4 * p * q ^ 2 * P ^ 2 * Q ^ 2 + 2 * p * q ^ 2 * P ^ 2 * Q + 4 * p * q ^ 2 * P * Q ^ 2 - 2 * p * q ^ 2 * Q + 2 * p * q * P ^ 2 * Q ^ 3 - 2 * p * q * P ^ 2 * Q - 8 * p * q * P * Q ^ 2 + 8 * p * q * P * Q - 2 * p * q * Q ^ 3 + 8 * p * q * Q ^ 2 - 6 * p * q * Q - 2 * p * P ^ 2 * Q ^ 2 + 4 * p * P ^ 2 * Q - 2 * p * P ^ 2 + 4 * p * P * Q ^ 2 - 8 * p * P * Q + 4 * p * P - 2 * p * Q ^ 2 + 4 * p * Q - 2 * p + 1 * q ^ 3 * P ^ 3 * Q ^ 2 - 3 * q ^ 3 * P ^ 2 * Q ^ 2 + 3 * q ^ 3 * P * Q ^ 2 - 1 * q ^ 3 * Q ^ 2 + 1 * q ^ 2 * P ^ 3 * Q ^ 3 + 1 * q ^ 2 * P ^ 3 * Q ^ 2 - 3 * q ^ 2 * P ^ 2 * Q ^ 3 + 1 * q ^ 2 * P ^ 2 * Q ^ 2 - 4 * q ^ 2 * P ^ 2 * Q + 3 * q ^ 2 * P * Q ^ 3 - 5 * q ^ 2 * P * Q ^ 2 + 8 * q ^ 2 * P * Q - 1 * q ^ 2 * Q ^ 3 + 3 * q ^ 2 * Q ^ 2 - 4 * q ^ 2 * Q - 4 * q * P ^ 3 * Q ^ 3 + 4 * q * P ^ 3 * Q ^ 2 + 8 * q * P ^ 2 * Q ^ 3 - 6 * q * P ^ 2 * Q ^ 2 - 2 * q * P ^ 2 - 4 * q * P * Q ^ 3 + 4 * q * P + 2 * q * Q ^ 2 - 2 * q + 2 * P ^ 3 * Q ^ 3 - 4 * P ^ 3 * Q ^ 2 + 2 * P ^ 3 * Q - 4 * P ^ 2 * Q ^ 3 + 6 * P ^ 2 * Q ^ 2 - 2 * P ^ 2 + 2 * P * Q ^ 3 - 6 * P * Q + 4 * P - 2 * Q ^ 2 + 4 * Q - 2) / (2 * (P - 1) ^ 2 * (Q - 1) ^ 2) := by
  field_simp
  ring

lemma mix_c_sign {p q : ℝ} (hp : 0 < p) (hq : 0 < q) : 0 ≤ -((1 + exp p) / 2 * ((p / (exp p - 1)) - (q * exp q / (exp q - 1))) ^ 2 * (exp q - 1 + -q) - ((q * exp q / (exp q - 1)) - 1) ^ 2 * (exp p * exp q - 1 - p + -q)) := by
  have h := mix_c hp.le hq.le
  rw [mix_c_form (exp_ne_zero p) (exp_ne_zero q) (em_pos hp).ne' (em_pos hq).ne' (by rw [← exp_add]; exact (em_pos (add_pos hp hq)).ne')]
  exact div_nonneg h (by positivity)

lemma mix_d_form {p q P Q : ℝ} (e0 : P ≠ 0) (e0' : Q ≠ 0) (e1 : P - 1 ≠ 0) (e2 : Q - 1 ≠ 0) (e3 : P * Q - 1 ≠ 0) :
    -((1 + (P * Q)) / 2 * (((p + q) / (P * Q - 1)) - (p / (P - 1))) ^ 2 * ((1 / P) - 1 + p) - ((p / (P - 1)) - 1) ^ 2 * ((P * Q) * (1 / P) - 1 - (p + q) + p)) =
      (-1 * p ^ 3 * P ^ 4 * Q ^ 3 + 2 * p ^ 3 * P ^ 4 * Q ^ 2 - 1 * p ^ 3 * P ^ 4 * Q - 1 * p ^ 3 * P ^ 3 * Q ^ 2 + 2 * p ^ 3 * P ^ 3 * Q - 1 * p ^ 3 * P ^ 3 + 2 * p ^ 2 * q * P ^ 4 * Q ^ 2 - 2 * p ^ 2 * q * P ^ 4 * Q - 4 * p ^ 2 * q * P ^ 3 * Q ^ 2 + 4 * p ^ 2 * q * P ^ 3 * Q - 2 * p ^ 2 * q * P ^ 3 + 2 * p ^ 2 * q * P ^ 2 * Q + 2 * p ^ 2 * q * P ^ 2 - 2 * p ^ 2 * q * P + 1 * p ^ 2 * P ^ 4 * Q ^ 3 - 2 * p ^ 2 * P ^ 4 * Q ^ 2 + 1 * p ^ 2 * P ^ 4 * Q + 1 * p ^ 2 * P ^ 3 * Q ^ 3 + 1 * p ^ 2 * P ^ 3 * Q ^ 2 - 3 * p ^ 2 * P ^ 3 * Q + 1 * p ^ 2 * P ^ 3 - 5 * p ^ 2 * P ^ 2 * Q ^ 2 + 6 * p ^ 2 * P ^ 2 * Q - 1 * p ^ 2 * P ^ 2 + 2 * p ^ 2 * P * Q - 2 * p ^ 2 * P - 1 * p * q ^ 2 * P ^ 4 * Q + 2 * p * q ^ 2 * P ^ 3 * Q - 1 * p * q ^ 2 * P ^ 3 - 1 * p * q ^ 2 * P ^ 2 * Q + 2 * p * q ^ 2 * P ^ 2 - 1 * p * q ^ 2 * P + 2 * p * q * P ^ 4 * Q ^ 2 + 2 * p * q * P ^ 4 * Q - 14 * p * q * P ^ 3 * Q + 2 * p * q * P ^ 3 - 2 * p * q * P ^ 2 * Q ^ 2 + 14 * p * q * P ^ 2 * Q - 2 * p * q * P * Q - 2 * p * q * P - 4 * p * P ^ 4 * Q ^ 3 + 4 * p * P ^ 4 * Q ^ 2 + 4 * p * P ^ 3 * Q ^ 3 + 4 * p * P ^ 3 * Q ^ 2 - 8 * p * P ^ 3 * Q - 8 * p * P ^ 2 * Q ^ 2 + 4 * p * P ^ 2 * Q + 4 * p * P ^ 2 + 4 * p * P * Q - 4 * p * P + 1 * q ^ 2 * P ^ 4 * Q - 3 * q ^ 2 * P ^ 3 * Q + 1 * q ^ 2 * P ^ 3 + 3 * q ^ 2 * P ^ 2 * Q - 3 * q ^ 2 * P ^ 2 - 1 * q ^ 2 * P * Q + 3 * q ^ 2 * P - 1 * q ^ 2 - 2 * q * P ^ 5 * Q ^ 2 + 4 * q * P ^ 4 * Q ^ 2 + 4 * q * P ^ 4 * Q - 2 * q * P ^ 3 * Q ^ 2 - 8 * q * P ^ 3 * Q - 2 * q * P ^ 3 + 4 * q * P ^ 2 * Q + 4 * q * P ^ 2 - 2 * q * P + 2 * P ^ 5 * Q ^ 3 - 2 * P ^ 5 * Q ^ 2 - 4 * P ^ 4 * Q ^ 3 + 4 * P ^ 4 * Q + 2 * P ^ 3 * Q ^ 3 + 6 * P ^ 3 * Q ^ 2 - 6 * P ^ 3 * Q - 2 * P ^ 3 - 4 * P ^ 2 * Q ^ 2 + 4 * P ^ 2 + 2 * P * Q - 2 * P) / (2 * P * (P - 1) ^ 2 * (P * Q - 1) ^ 2) := by
  field_simp
  ring

lemma mix_d_sign {p q : ℝ} (hp : 0 < p) (hq : 0 < q) : 0 ≤ -((1 + (exp p * exp q)) / 2 * (((p + q) / (exp p * exp q - 1)) - (p / (exp p - 1))) ^ 2 * ((1 / exp p) - 1 + p) - ((p / (exp p - 1)) - 1) ^ 2 * ((exp p * exp q) * (1 / exp p) - 1 - (p + q) + p)) := by
  have h := mix_d hp.le hq.le
  rw [mix_d_form (exp_ne_zero p) (exp_ne_zero q) (em_pos hp).ne' (em_pos hq).ne' (by rw [← exp_add]; exact (em_pos (add_pos hp hq)).ne')]
  exact div_nonneg h (by positivity)

lemma mix_e_form {p q P Q : ℝ} (e0 : P ≠ 0) (e0' : Q ≠ 0) (e1 : P - 1 ≠ 0) (e2 : Q - 1 ≠ 0) (e3 : P * Q - 1 ≠ 0) :
    -((1 + P) / 2 * ((p / (P - 1)) - ((p + q) / (P * Q - 1))) ^ 2 * ((1 / (P * Q)) - 1 + (p + q)) - (((p + q) / (P * Q - 1)) - 1) ^ 2 * (P * (1 / (P * Q)) - 1 - p + (p + q))) =
      (-1 * p ^ 3 * P ^ 4 * Q ^ 3 + 2 * p ^ 3 * P ^ 4 * Q ^ 2 - 1 * p ^ 3 * P ^ 4 * Q - 1 * p ^ 3 * P ^ 3 * Q ^ 3 + 2 * p ^ 3 * P ^ 3 * Q ^ 2 - 1 * p ^ 3 * P ^ 3 * Q - 1 * p ^ 2 * q * P ^ 4 * Q ^ 3 + 4 * p ^ 2 * q * P ^ 4 * Q ^ 2 - 3 * p ^ 2 * q * P ^ 4 * Q - 1 * p ^ 2 * q * P ^ 3 * Q ^ 3 + 2 * p ^ 2 * q * P ^ 3 * Q ^ 2 + 1 * p ^ 2 * q * P ^ 3 * Q - 2 * p ^ 2 * q * P ^ 2 * Q ^ 2 - 2 * p ^ 2 * q * P ^ 2 * Q + 2 * p ^ 2 * q * P * Q + 1 * p ^ 2 * P ^ 4 * Q ^ 3 - 2 * p ^ 2 * P ^ 4 * Q ^ 2 + 1 * p ^ 2 * P ^ 4 * Q + 1 * p ^ 2 * P ^ 3 * Q ^ 3 - 3 * p ^ 2 * P ^ 3 * Q ^ 2 + 1 * p ^ 2 * P ^ 3 * Q + 1 * p ^ 2 * P ^ 3 - 1 * p ^ 2 * P ^ 2 * Q ^ 2 + 6 * p ^ 2 * P ^ 2 * Q - 5 * p ^ 2 * P ^ 2 - 2 * p ^ 2 * P * Q + 2 * p ^ 2 * P + 2 * p * q ^ 2 * P ^ 4 * Q ^ 2 - 3 * p * q ^ 2 * P ^ 4 * Q + 5 * p * q ^ 2 * P ^ 3 * Q - 2 * p * q ^ 2 * P ^ 2 * Q ^ 2 - 5 * p * q ^ 2 * P ^ 2 * Q + 3 * p * q ^ 2 * P * Q - 6 * p * q * P ^ 4 * Q ^ 2 + 2 * p * q * P ^ 4 * Q + 8 * p * q * P ^ 3 * Q ^ 2 + 2 * p * q * P ^ 3 * Q + 2 * p * q * P ^ 3 - 2 * p * q * P ^ 2 * Q ^ 2 - 2 * p * q * P ^ 2 * Q - 8 * p * q * P ^ 2 - 2 * p * q * P * Q + 6 * p * q * P + 4 * p * P ^ 4 * Q ^ 2 - 4 * p * P ^ 4 * Q - 8 * p * P ^ 3 * Q ^ 2 + 4 * p * P ^ 3 * Q + 4 * p * P ^ 3 + 4 * p * P ^ 2 * Q ^ 2 + 4 * p * P ^ 2 * Q - 8 * p * P ^ 2 - 4 * p * P * Q + 4 * p * P - 1 * q ^ 3 * P ^ 4 * Q + 3 * q ^ 3 * P ^ 3 * Q - 3 * q ^ 3 * P ^ 2 * Q + 1 * q ^ 3 * P * Q - 4 * q ^ 2 * P ^ 4 * Q ^ 2 + 1 * q ^ 2 * P ^ 4 * Q + 8 * q ^ 2 * P ^ 3 * Q ^ 2 + 1 * q ^ 2 * P ^ 3 * Q + 1 * q ^ 2 * P ^ 3 - 4 * q ^ 2 * P ^ 2 * Q ^ 2 - 5 * q ^ 2 * P ^ 2 * Q - 3 * q ^ 2 * P ^ 2 + 3 * q ^ 2 * P * Q + 3 * q ^ 2 * P - 1 * q ^ 2 + 2 * q * P ^ 5 * Q ^ 3 - 4 * q * P ^ 4 * Q ^ 3 - 4 * q * P ^ 4 * Q + 2 * q * P ^ 3 * Q ^ 3 + 6 * q * P ^ 3 * Q + 4 * q * P ^ 3 - 8 * q * P ^ 2 - 2 * q * P * Q + 4 * q * P - 2 * P ^ 5 * Q ^ 3 + 2 * P ^ 5 * Q ^ 2 + 4 * P ^ 4 * Q ^ 3 - 4 * P ^ 4 * Q - 2 * P ^ 3 * Q ^ 3 - 6 * P ^ 3 * Q ^ 2 + 6 * P ^ 3 * Q + 2 * P ^ 3 + 4 * P ^ 2 * Q ^ 2 - 4 * P ^ 2 - 2 * P * Q + 2 * P) / (2 * P * Q * (P - 1) ^ 2 * (P * Q - 1) ^ 2) := by
  field_simp
  ring

lemma mix_e_sign {p q : ℝ} (hp : 0 < p) (hq : 0 < q) : 0 ≤ -((1 + exp p) / 2 * ((p / (exp p - 1)) - ((p + q) / (exp p * exp q - 1))) ^ 2 * ((1 / (exp p * exp q)) - 1 + (p + q)) - (((p + q) / (exp p * exp q - 1)) - 1) ^ 2 * (exp p * (1 / (exp p * exp q)) - 1 - p + (p + q))) := by
  have h := mix_e hp.le hq.le
  rw [mix_e_form (exp_ne_zero p) (exp_ne_zero q) (em_pos hp).ne' (em_pos hq).ne' (by rw [← exp_add]; exact (em_pos (add_pos hp hq)).ne')]
  exact div_nonneg h (by positivity)

lemma mix_f_form {p q P Q : ℝ} (e0 : P ≠ 0) (e0' : Q ≠ 0) (e1 : P - 1 ≠ 0) (e2 : Q - 1 ≠ 0) (e3 : P * Q - 1 ≠ 0) :
    ((1 + (1 / P)) / 2 * ((p * P / (P - 1)) - (q / (Q - 1))) ^ 2 * ((1 / Q) - 1 + q) - ((q / (Q - 1)) - 1) ^ 2 * ((1 / P) * (1 / Q) - 1 - -p + q)) =
      (1 * p ^ 2 * q * P ^ 3 * Q ^ 3 - 2 * p ^ 2 * q * P ^ 3 * Q ^ 2 + 1 * p ^ 2 * q * P ^ 3 * Q + 1 * p ^ 2 * q * P ^ 2 * Q ^ 3 - 2 * p ^ 2 * q * P ^ 2 * Q ^ 2 + 1 * p ^ 2 * q * P ^ 2 * Q - 1 * p ^ 2 * P ^ 3 * Q ^ 3 + 3 * p ^ 2 * P ^ 3 * Q ^ 2 - 3 * p ^ 2 * P ^ 3 * Q + 1 * p ^ 2 * P ^ 3 - 1 * p ^ 2 * P ^ 2 * Q ^ 3 + 3 * p ^ 2 * P ^ 2 * Q ^ 2 - 3 * p ^ 2 * P ^ 2 * Q + 1 * p ^ 2 * P ^ 2 - 2 * p * q ^ 2 * P ^ 3 * Q ^ 2 + 4 * p * q ^ 2 * P ^ 2 * Q + 2 * p * q ^ 2 * P * Q ^ 2 - 4 * p * q ^ 2 * P * Q + 6 * p * q * P ^ 3 * Q ^ 2 - 8 * p * q * P ^ 3 * Q + 2 * p * q * P ^ 3 - 8 * p * q * P ^ 2 * Q ^ 2 + 8 * p * q * P ^ 2 * Q + 2 * p * q * P * Q ^ 2 - 2 * p * q * P - 2 * p * P ^ 3 * Q ^ 3 + 4 * p * P ^ 3 * Q ^ 2 - 2 * p * P ^ 3 * Q + 4 * p * P ^ 2 * Q ^ 3 - 8 * p * P ^ 2 * Q ^ 2 + 4 * p * P ^ 2 * Q - 2 * p * P * Q ^ 3 + 4 * p * P * Q ^ 2 - 2 * p * P * Q - 1 * q ^ 3 * P ^ 3 * Q + 3 * q ^ 3 * P ^ 2 * Q - 3 * q ^ 3 * P * Q + 1 * q ^ 3 * Q + 4 * q ^ 2 * P ^ 3 * Q ^ 2 - 3 * q ^ 2 * P ^ 3 * Q + 1 * q ^ 2 * P ^ 3 - 8 * q ^ 2 * P ^ 2 * Q ^ 2 + 5 * q ^ 2 * P ^ 2 * Q - 3 * q ^ 2 * P ^ 2 + 4 * q ^ 2 * P * Q ^ 2 - 1 * q ^ 2 * P * Q + 3 * q ^ 2 * P - 1 * q ^ 2 * Q - 1 * q ^ 2 - 2 * q * P ^ 3 * Q ^ 3 + 2 * q * P ^ 3 * Q + 4 * q * P ^ 2 * Q ^ 3 - 4 * q * P ^ 2 - 2 * q * P * Q ^ 3 - 6 * q * P * Q + 8 * q * P + 4 * q * Q - 4 * q + 2 * P ^ 3 * Q ^ 3 - 4 * P ^ 3 * Q ^ 2 + 2 * P ^ 3 * Q - 4 * P ^ 2 * Q ^ 3 + 6 * P ^ 2 * Q ^ 2 - 2 * P ^ 2 + 2 * P * Q ^ 3 - 6 * P * Q + 4 * P - 2 * Q ^ 2 + 4 * Q - 2) / (2 * P * Q * (P - 1) ^ 2 * (Q - 1) ^ 2) := by
  field_simp
  ring

lemma mix_f_sign {p q : ℝ} (hp : 0 < p) (hq : 0 < q) : 0 ≤ ((1 + (1 / exp p)) / 2 * ((p * exp p / (exp p - 1)) - (q / (exp q - 1))) ^ 2 * ((1 / exp q) - 1 + q) - ((q / (exp q - 1)) - 1) ^ 2 * ((1 / exp p) * (1 / exp q) - 1 - -p + q)) := by
  have h := mix_f hp.le hq.le
  rw [mix_f_form (exp_ne_zero p) (exp_ne_zero q) (em_pos hp).ne' (em_pos hq).ne' (by rw [← exp_add]; exact (em_pos (add_pos hp hq)).ne')]
  exact div_nonneg h (by positivity)

/-- The sign of the difference of `(1 + e^y) (G(y) - G(y₀))² φ(-y₀) / 2` and `(G(y₀) - 1)² φ(y - y₀)`, `φ(w) = e^w - 1 - w`, is that of `-y`. -/
lemma mixed (y y₀ : ℝ) (h0 : y₀ ≠ 0) :
    (y < 0 → 0 ≤ (1 + exp y) / 2 * (G y - G y₀) ^ 2 * phi (-y₀) - (G y₀ - 1) ^ 2 * phi (y - y₀)) ∧ (0 < y → 0 ≤ -((1 + exp y) / 2 * (G y - G y₀) ^ 2 * phi (-y₀) - (G y₀ - 1) ^ 2 * phi (y - y₀))) := by
  have ph1 : phi (-y₀) = 1 / exp y₀ - 1 + y₀ := by unfold phi; rw [exp_neg, one_div]; ring
  have ph2 : phi (y - y₀) = exp y * (1 / exp y₀) - 1 - y + y₀ := by unfold phi; rw [exp_sub]; ring
  have en : ∀ p : ℝ, exp (-p) = 1 / exp p := fun p => by rw [exp_neg, one_div]
  have id2 : ∀ p : ℝ, 1 / (1 / exp p) = exp p := fun p => one_div_one_div _
  have gr : ∀ {p : ℝ}, 0 < p → G p = p / (exp p - 1) := fun h => (closed h.ne').1
  have gl : ∀ {p : ℝ}, 0 < p → G (-p) = p * exp p / (exp p - 1) := fun h => (closed_left h).1
  rcases eq_or_ne y y₀ with e | ne
  · subst e; rw [sub_self, sub_self, phi_zero]; simp
  rw [ph1, ph2]
  constructor
  · intro hy
    rcases lt_or_gt_of_ne h0 with n | n
    · rcases lt_or_gt_of_ne ne with l | l
      · -- y < y₀ < 0
        obtain ⟨p, hp, rfl⟩ : ∃ p, 0 < p ∧ y₀ = -p := ⟨-y₀, by linarith, by ring⟩
        obtain ⟨q, hq, rfl⟩ : ∃ q, 0 < q ∧ y = -(p + q) := ⟨-p - y, by linarith, by ring⟩
        have := mix_b_sign hp hq
        rw [gl hp, gl (add_pos hp hq), en, en, id2, exp_add]; exact this
      · obtain ⟨p, hp, rfl⟩ : ∃ p, 0 < p ∧ y = -p := ⟨-y, by linarith, by ring⟩
        obtain ⟨q, hq, rfl⟩ : ∃ q, 0 < q ∧ y₀ = -(p + q) := ⟨-p - y₀, by linarith, by ring⟩
        have := mix_a_sign hp hq
        rw [gl hp, gl (add_pos hp hq), en, en, id2, exp_add]; exact this
    · obtain ⟨p, hp, rfl⟩ : ∃ p, 0 < p ∧ y = -p := ⟨-y, by linarith, by ring⟩
      have := mix_f_sign hp n
      rw [gl hp, gr n, en]; exact this
  · intro hy
    rcases lt_or_gt_of_ne h0 with n | n
    · obtain ⟨q, hq, rfl⟩ : ∃ q, 0 < q ∧ y₀ = -q := ⟨-y₀, by linarith, by ring⟩
      have := mix_c_sign hy hq
      rw [gr hy, gl hq, en, id2]; exact this
    · rcases lt_or_gt_of_ne ne with l | l
      · obtain ⟨q, hq, rfl⟩ : ∃ q, 0 < q ∧ y₀ = y + q := ⟨y₀ - y, by linarith, by ring⟩
        have := mix_e_sign hy hq
        rw [gr hy, gr n, exp_add]; exact this
      · obtain ⟨q, hq, rfl⟩ : ∃ q, 0 < q ∧ y = y₀ + q := ⟨y - y₀, by linarith, by ring⟩
        have := mix_d_sign n hq
        rw [gr hy, gr n, exp_add]; exact this

/-! ## The page's `a` -/

/-- `a = (G(y₀) - 1)² / φ(-y₀)`, and `1/2` at `y₀ = 0`. -/
noncomputable def share (y₀ : ℝ) : ℝ := if y₀ = 0 then 1 / 2 else (G y₀ - 1) ^ 2 / phi (-y₀)

lemma share_phi (y₀ : ℝ) : share y₀ * phi (-y₀) = (G y₀ - 1) ^ 2 := by
  unfold share
  split_ifs with h
  · subst h; rw [neg_zero, phi_zero, at_zero.1]; norm_num
  · have := (phi_pos (neg_ne_zero.2 h)).ne'; field_simp

lemma share_nonneg (y₀ : ℝ) : 0 ≤ share y₀ := by
  unfold share
  split_ifs with h
  · norm_num
  · exact div_nonneg (sq_nonneg _) (phi_nonneg _)

lemma share_le_half (y₀ : ℝ) : share y₀ ≤ 1 / 2 := by
  unfold share
  split_ifs with h
  · exact le_rfl
  · have ph := phi_pos (neg_ne_zero.2 h)
    rw [div_le_iff₀ ph, ← sub_nonneg]
    rcases lt_or_gt_of_ne h with n | n
    · obtain ⟨p, hp, rfl⟩ : ∃ p, 0 < p ∧ y₀ = -p := ⟨-y₀, by linarith, by ring⟩
      have e := em_pos hp
      have ne := e.ne'
      rw [(closed_left hp).1, neg_neg]
      have : 1 / 2 * phi p - (p * exp p / (exp p - 1) - 1) ^ 2 = (-2 * p ^ 2 * exp p ^ 2 + 3 * p * exp p ^ 2 - 2 * p * exp p - 1 * p + 1 * exp p ^ 3 - 5 * exp p ^ 2 + 7 * exp p - 3) / (2 * (exp p - 1) ^ 2) := by unfold phi; field_simp; ring
      rw [this]; exact div_nonneg (share_le hp.le) (by positivity)
    · have e := em_pos n
      have ne := e.ne'
      rw [(closed n.ne').1]
      have : 1 / 2 * phi (-y₀) - (y₀ / (exp y₀ - 1) - 1) ^ 2 = (-2 * y₀ ^ 2 * exp y₀ + 1 * y₀ * exp y₀ ^ 3 + 2 * y₀ * exp y₀ ^ 2 - 3 * y₀ * exp y₀ - 3 * exp y₀ ^ 3 + 7 * exp y₀ ^ 2 - 5 * exp y₀ + 1) / (2 * exp y₀ * (exp y₀ - 1) ^ 2) := by
        unfold phi; rw [exp_neg]; field_simp; ring
      rw [this]; exact div_nonneg (share_le_right n.le) (by positivity)

/-! ## What is left beside the square -/

/-- `(e^y (G(y) - G(y₀))² - a φ(y - y₀)) / (1 - e^y)`, without the quotient. -/
noncomputable def Ch (y y₀ : ℝ) : ℝ := (G y + G1 y) * (G y + 1 - 2 * G y₀) - (G y - G y₀) ^ 2 + share y₀ * (exp (-y₀) - G y)

lemma Ch_mul (y y₀ : ℝ) : (1 - exp y) * Ch y y₀ = exp y * (G y - G y₀) ^ 2 - share y₀ * phi (y - y₀) := by
  have a := y_G y
  have b := one_G y
  have s := share_phi y₀
  have p1 : phi (y - y₀) = exp y * exp (-y₀) - 1 - y + y₀ := by
    have : exp (y - y₀) = exp y * exp (-y₀) := by rw [← exp_add]; congr 1
    unfold phi; rw [this]; ring
  have p2 : phi (-y₀) = exp (-y₀) - 1 + y₀ := by unfold phi; ring
  have k : (1 - exp y) * (G y + G1 y) = G y - 1 := by linarith
  rw [p2] at s
  rw [p1]; unfold Ch
  linear_combination (G y + 1 - 2 * G y₀) * k + s - share y₀ * a

/-- It is at least minus half the square of `G(y) - G(y₀)`. -/
theorem half_square (y y₀ : ℝ) : -((G y - G y₀) ^ 2 / 2) ≤ Ch y y₀ := by
  -- away from `y = 0`
  have off : ∀ y : ℝ, y ≠ 0 → -((G y - G y₀) ^ 2 / 2) ≤ Ch y y₀ := fun y hy => by
    have m := Ch_mul y y₀
    have key : (1 - exp y) * (Ch y y₀ + (G y - G y₀) ^ 2 / 2) = (1 + exp y) / 2 * (G y - G y₀) ^ 2 - share y₀ * phi (y - y₀) := by linear_combination m
    -- the sign of the right side
    have sg : (y < 0 → 0 ≤ (1 + exp y) / 2 * (G y - G y₀) ^ 2 - share y₀ * phi (y - y₀)) ∧ (0 < y → 0 ≤ -((1 + exp y) / 2 * (G y - G y₀) ^ 2 - share y₀ * phi (y - y₀))) := by
      rcases eq_or_ne y₀ 0 with h0 | h0
      · subst h0
        have s : share 0 = 1 / 2 := by simp [share]
        rw [s, at_zero.1, sub_zero]
        constructor
        · intro n
          obtain ⟨p, hp, rfl⟩ : ∃ p, 0 < p ∧ y = -p := ⟨-y, by linarith, by ring⟩
          have e := em_pos hp
          have ne := e.ne'
          rw [(closed_left hp).1]
          have : (1 + exp (-p)) / 2 * (p * exp p / (exp p - 1) - 1) ^ 2 - 1 / 2 * phi (-p) = (1 * p ^ 2 * exp p ^ 3 + 1 * p ^ 2 * exp p ^ 2 - 3 * p * exp p ^ 3 + 2 * p * exp p ^ 2 + 1 * p * exp p + 2 * exp p ^ 3 - 4 * exp p ^ 2 + 2 * exp p) / (2 * exp p * (exp p - 1) ^ 2) := by
            unfold phi; rw [exp_neg]; field_simp; ring
          rw [this]; exact div_nonneg (flat_left hp.le) (by positivity)
        · intro n
          have e := em_pos n
          have ne := e.ne'
          rw [(closed hy).1]
          have : -((1 + exp y) / 2 * (y / (exp y - 1) - 1) ^ 2 - 1 / 2 * phi y) = (-1 * y ^ 2 * exp y - 1 * y ^ 2 + 1 * y * exp y ^ 2 + 2 * y * exp y - 3 * y - 2 * exp y ^ 2 + 4 * exp y - 2) / (2 * (exp y - 1) ^ 2) := by
            unfold phi; field_simp; ring
          rw [this]; exact div_nonneg (flat_right n.le) (by positivity)
      · have ph := phi_pos (neg_ne_zero.2 h0)
        have s := share_phi y₀
        have e : ((1 + exp y) / 2 * (G y - G y₀) ^ 2 - share y₀ * phi (y - y₀)) * phi (-y₀) = (1 + exp y) / 2 * (G y - G y₀) ^ 2 * phi (-y₀) - (G y₀ - 1) ^ 2 * phi (y - y₀) := by rw [← s]; ring
        obtain ⟨m1, m2⟩ := mixed y y₀ h0
        rw [← e] at m1 m2
        exact ⟨fun n => nonneg_of_mul_nonneg_left (m1 n) ph, fun n => nonneg_of_mul_nonneg_left (by have := m2 n; rwa [← neg_mul] at this) ph⟩
    rw [← key] at sg
    rcases lt_or_gt_of_ne hy with n | n
    · have : 0 < 1 - exp y := by linarith [exp_lt_one_iff.2 n]
      linarith [nonneg_of_mul_nonneg_right (sg.1 n) this]
    · have : 0 < exp y - 1 := em_pos n
      have h := sg.2 n
      rw [show -((1 - exp y) * (Ch y y₀ + (G y - G y₀) ^ 2 / 2)) = (exp y - 1) * (Ch y y₀ + (G y - G y₀) ^ 2 / 2) by ring] at h
      linarith [nonneg_of_mul_nonneg_right h this]
  rcases eq_or_ne y 0 with h | h
  · -- at 0 by continuity
    subst h
    have cG := continuous_G; have cG1 := continuous_G1
    have c : Continuous fun y => Ch y y₀ + (G y - G y₀) ^ 2 / 2 := by unfold Ch; fun_prop
    have l : Tendsto (fun y => Ch y y₀ + (G y - G y₀) ^ 2 / 2) (𝓝[≠] 0) (𝓝 (Ch 0 y₀ + (G 0 - G y₀) ^ 2 / 2)) := c.continuousAt.tendsto.mono_left nhdsWithin_le_nhds
    have := ge_of_tendsto l (Filter.eventually_of_mem self_mem_nhdsWithin fun y hy => by have := off y hy; show (0 : ℝ) ≤ _; linarith)
    linarith
  · exact off y h

end Surpyval.GammaRunningShare
