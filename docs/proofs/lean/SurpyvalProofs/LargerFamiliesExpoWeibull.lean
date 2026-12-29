import Mathlib

/-!
The ExpoWeibull of larger_families.rst on the log age `z`, `v = e^z`: its log density is
`log μ + (μ - 1) l + z - v`, `l = log (1 - e^{-v})`. The inequalities that Theorems 8 and 9 rest on.
-/

open Real Set

namespace Surpyval.LargerFamiliesExpoWeibull

/-- `κ`, the slope of `l = log (1 - e^{-v})` in `z = log v`. -/
noncomputable def kap (v : ℝ) : ℝ := v / (exp v - 1)

/-- `c = v - 1 + κ`. -/
noncomputable def cee (v : ℝ) : ℝ := v - 1 + kap v

/-- `V`, minus the second derivative in `z` of the log density. -/
noncomputable def bend (m v : ℝ) : ℝ := (m - 1) * kap v * cee v + v

/-- The slope in `z` of the log density. -/
noncomputable def rise (m v : ℝ) : ℝ := (m - 1) * kap v + 1 - v

variable {v m : ℝ}

lemma exp_gap (hv : 0 < v) : 0 < exp v - 1 := by linarith [add_one_lt_exp hv.ne']

lemma kap_pos (hv : 0 < v) : 0 < kap v := div_pos hv (exp_gap hv)

lemma kap_lt_one (hv : 0 < v) : kap v < 1 := by
  rw [kap, div_lt_one (exp_gap hv)]; linarith [add_one_lt_exp hv.ne']

/-- `c > 0`. -/
lemma cee_pos (hv : 0 < v) : 0 < cee v := by
  have hg := exp_gap hv
  -- `v - 1 + v / (e^v - 1) > 0` is `(1 - v) e^v < 1`
  have h1 : (1 - v) * exp v < 1 := by
    have h := add_one_lt_exp (neg_ne_zero.2 hv.ne')
    have : exp (-v) * exp v = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos v]
  have e : cee v = (1 - (1 - v) * exp v) / (exp v - 1) := by
    rw [cee, kap]; field_simp; ring
  rw [e]; exact div_pos (by linarith) hg

/-- `κ c ≤ 1 - κ`, which is `v² e^v ≤ (e^v - 1)²`. -/
lemma kap_cee_le (hv : 0 < v) : kap v * cee v ≤ 1 - kap v := by
  have hg := exp_gap hv
  have hs : v ≤ 2 * sinh (v / 2) := by linarith [self_le_sinh_iff.2 (show 0 ≤ v / 2 by linarith)]
  have h1 : 2 * sinh (v / 2) * exp (v / 2) = exp v - 1 := by
    rw [sinh_eq]
    have a : exp (v / 2) * exp (v / 2) = exp v := by rw [← exp_add]; ring_nf
    have b : exp (-(v / 2)) * exp (v / 2) = 1 := by rw [← exp_add]; simp
    linear_combination a - b
  have h2 : v ^ 2 * exp v ≤ (exp v - 1) ^ 2 := by
    have a : exp (v / 2) ^ 2 = exp v := by rw [← exp_nat_mul]; ring_nf
    rw [← h1, mul_pow, a]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hv.le hs 2) (exp_pos v).le
  have e : 1 - kap v - kap v * cee v = ((exp v - 1) ^ 2 - v ^ 2 * exp v) / (exp v - 1) ^ 2 := by
    rw [cee, kap]; field_simp; ring
  have : 0 ≤ 1 - kap v - kap v * cee v := by
    rw [e]; exact div_nonneg (by linarith) (by positivity)
  linarith

/-- `κ c ≤ v / 2`, which is `2 v ≤ e^v - e^{-v}`. -/
lemma kap_cee_le_half (hv : 0 < v) : kap v * cee v ≤ v / 2 := by
  have hg := exp_gap hv
  have hs : 2 * v ≤ exp v - exp (-v) := by
    have := self_le_sinh_iff.2 hv.le
    rw [sinh_eq] at this; linarith
  have h1 : exp (-v) * exp v = 1 := by rw [← exp_add]; simp
  have h2 : 2 * v * exp v ≤ exp v ^ 2 - 1 := by nlinarith [exp_pos v]
  have e : v / 2 - kap v * cee v = v * (exp v ^ 2 - 1 - 2 * v * exp v) / (2 * (exp v - 1) ^ 2) := by
    rw [cee, kap]; field_simp; ring
  have : 0 ≤ v / 2 - kap v * cee v := by
    rw [e]; exact div_nonneg (mul_nonneg hv.le (by linarith)) (by positivity)
  linarith

/-- Of larger_families.rst, the ExpoWeibull: `V ≥ (1 + min(μ, 1)) v / 2 > 0`, so its density of the log age is strictly
log-concave. -/
theorem expoweibull_bend_ge (hv : 0 < v) (hm : 0 < m) : (1 + min m 1) * v / 2 ≤ bend m v ∧ 0 < (1 + min m 1) * v / 2 := by
  have h1 := kap_cee_le_half hv
  have h2 := mul_pos (kap_pos hv) (cee_pos hv)
  have hmin : 0 < min m 1 := lt_min hm one_pos
  refine ⟨?_, by positivity⟩
  rw [bend, mul_assoc]
  rcases le_total m 1 with h | h
  · rw [min_eq_left h]; nlinarith
  · rw [min_eq_right h]; nlinarith

/-- What **Theorem 8** of larger_families.rst comes down to: `c² ≤ V (μ - f')`. -/
theorem expoweibull_core (hv : 0 < v) (hm : 0 < m) : cee v ^ 2 ≤ bend m v * (m - rise m v) := by
  have hk := kap_pos hv
  have hc := cee_pos hv
  have h1 := kap_cee_le hv
  have hs : 1 - kap v = v - cee v := by rw [cee]; ring
  have hk1 := kap_lt_one hv
  have e : m - rise m v = (m - 1) * (1 - kap v) + v := by rw [rise]; ring
  rw [e, bend]
  set k := kap v
  set c := cee v
  have hkc : 0 < k * c := mul_pos hk hc
  have hv' : v = c + (1 - k) := by linarith
  -- a quadratic in `μ` with nonnegative coefficients
  have : (m - 1) * k * c + v = m * (k * c) + (v - k * c) := by ring
  rw [this]
  have : (m - 1) * (1 - k) + v = m * (1 - k) + c := by rw [hv']; ring
  rw [this]
  have hvk : c ≤ v - k * c := by linarith
  have a : 0 ≤ m * (k * c) * (m * (1 - k)) := by
    have : 0 ≤ 1 - k := by linarith
    positivity
  have b : 0 ≤ m * (k * c) * c := by positivity
  have d : 0 ≤ (v - k * c) * (m * (1 - k)) :=
    mul_nonneg (by linarith) (mul_nonneg hm.le (by linarith))
  nlinarith

end Surpyval.LargerFamiliesExpoWeibull

#print axioms Surpyval.LargerFamiliesExpoWeibull.expoweibull_bend_ge
#print axioms Surpyval.LargerFamiliesExpoWeibull.expoweibull_core
