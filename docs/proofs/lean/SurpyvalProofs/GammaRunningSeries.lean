import SurpyvalProofs.GammaRunningSigns
import SurpyvalProofs.GammaDirectDigamma

/-!
# `β` and `k² ψ' - k` between their first terms

For Theorem 19 of `docs/proofs/gamma_beta_gompertz.rst`: `1/2 + 1/(12 k) - 1/(120 k³) ≤ β ≤ 1/2 + 1/(12 k)` and `1/2 + 1/(6 k) - 1/(30 k³) ≤ k² ψ' - k ≤ 1/2 + 1/(6 k)` for `β = k (log k - ψ)`, from the kernel `η`.
-/

open Real Set Filter MeasureTheory

namespace Surpyval.GammaRunningSeries

open GammaRunningSigns GammaDirectKernel GammaDirectDigamma

/-- `η(t) ≥ 1/2 + t/12 - t³/720`, times `720 t (e^t - 1)`. -/
lemma eta_low {p : ℝ} (hp : 0 ≤ p) : 0 ≤ 1 * p ^ 4 * exp p - 1 * p ^ 4 - 60 * p ^ 2 * exp p + 60 * p ^ 2 + 360 * p * exp p + 360 * p - 720 * exp p + 720 := by
  have h := sign_of_ok (.byP .all (.byP .all (.byP .all (.byP .all (.byP .all .all)))))
    [⟨720, 0, 0, 0, 0⟩, ⟨-720, 0, 0, 1, 0⟩, ⟨360, 1, 0, 0, 0⟩, ⟨360, 1, 0, 1, 0⟩, ⟨60, 2, 0, 0, 0⟩, ⟨-60, 2, 0, 1, 0⟩, ⟨-1, 4, 0, 0, 0⟩, ⟨1, 4, 0, 1, 0⟩] (by decide +kernel) hp (le_refl 0)
  refine h.trans_eq ?_
  simp only [val, Term.val, List.map, List.sum_cons, List.sum_nil, exp_zero]; push_cast; ring

/-- `1/2 + t/12 - t³/720 ≤ η(t) ≤ 1/2 + t/12` for `t > 0`. -/
lemma eta_low' {t : ℝ} (ht : 0 < t) : 1 / 2 + t / 12 - t ^ 3 / 720 ≤ eta t := by
  have e1 : 0 < exp t - 1 := by have := one_lt_exp_iff.2 ht; linarith
  have ne := e1.ne'
  have h := eta_low ht.le
  have i : 1 - exp (-t) = (exp t - 1) / exp t := by rw [exp_neg]; field_simp
  unfold eta; rw [i, ← sub_nonneg]
  have : 1 / ((exp t - 1) / exp t) - 1 / t - (1 / 2 + t / 12 - t ^ 3 / 720) = (1 * t ^ 4 * exp t - 1 * t ^ 4 - 60 * t ^ 2 * exp t + 60 * t ^ 2 + 360 * t * exp t + 360 * t - 720 * exp t + 720) / (720 * t * (exp t - 1)) := by field_simp; ring
  rw [this]; exact div_nonneg h (by positivity)

/-- A mean of `η` from below: `n!/2 + (n+1)!/(12 k) - (n+3)!/(720 k³)`. -/
lemma mean_low (n : ℕ) {k : ℝ} (hk : 0 < k) : (n.factorial : ℝ) / 2 + ((n + 1).factorial : ℝ) / (12 * k) - ((n + 3).factorial : ℝ) / (720 * k ^ 3) ≤ ∫ v in Ioi 0, eta (v / k) * (v ^ n * exp (-v)) := by
  have j0 := (integrable_pow_exp_one n).const_mul (1 / 2)
  have j1 := (integrable_pow_exp_one (n + 1)).const_mul (1 / (12 * k))
  have j3 := (integrable_pow_exp_one (n + 3)).const_mul (1 / (720 * k ^ 3))
  have s : ∫ v in Ioi 0, (1 / 2 * (v ^ n * exp (-v)) + 1 / (12 * k) * (v ^ (n + 1) * exp (-v)) - 1 / (720 * k ^ 3) * (v ^ (n + 3) * exp (-v))) = (n.factorial : ℝ) / 2 + ((n + 1).factorial : ℝ) / (12 * k) - ((n + 3).factorial : ℝ) / (720 * k ^ 3) := by
    have a := integral_sub (j0.add j1) j3
    have b := integral_add j0 j1
    simp only [Pi.add_apply] at a
    rw [a, b, integral_const_mul, integral_const_mul, integral_const_mul, integral_pow_exp_one, integral_pow_exp_one, integral_pow_exp_one]; ring
  rw [← s]
  refine setIntegral_mono_on ((j0.add j1).sub j3) (integrable_eta_scaled n hk) measurableSet_Ioi fun v hv => ?_
  have h := mul_le_mul_of_nonneg_right (eta_low' (div_pos (mem_Ioi.1 hv) hk)) (mul_pos (pow_pos (mem_Ioi.1 hv) n) (exp_pos (-v))).le
  refine le_trans (le_of_eq ?_) h
  rw [pow_add, pow_add]; field_simp

/-- `β ≥ 1/2 + 1/(12 k) - 1/(120 k³)`. -/
lemma beta_low {k : ℝ} (hk : 0 < k) : 1 / 2 + 1 / (12 * k) - 1 / (120 * k ^ 3) ≤ beta k := by
  rw [beta_eq hk]
  refine le_trans (le_of_eq ?_) (mean_low 0 hk)
  norm_num [Nat.factorial]; field_simp; ring

/-- `k² ψ' - k ≥ 1/2 + 1/(6 k) - 1/(30 k³)`. -/
lemma spread_low {k : ℝ} (hk : 0 < k) : 1 / 2 + 1 / (6 * k) - 1 / (30 * k ^ 3) ≤ spread k := by
  rw [spread_eq hk]
  refine le_trans (le_of_eq ?_) (mean_low 1 hk)
  norm_num [Nat.factorial]; field_simp; ring

/-- `β ≤ 1/2 + 1/(12 k)`. -/
lemma beta_le_half_add {k : ℝ} (hk : 0 < k) : beta k ≤ 1 / 2 + 1 / (12 * k) := by
  rw [beta_eq hk]
  have j0 := (integrable_pow_exp_one 0).const_mul (1 / 2)
  have j1 := (integrable_pow_exp_one 1).const_mul (1 / (12 * k))
  have s := integral_add j0 j1
  rw [integral_const_mul, integral_const_mul, integral_pow_exp_one, integral_pow_exp_one] at s
  have e : 1 / 2 + 1 / (12 * k) = 1 / 2 * ((Nat.factorial 0 : ℕ) : ℝ) + 1 / (12 * k) * ((Nat.factorial 1 : ℕ) : ℝ) := by norm_num
  rw [e, ← s]
  refine setIntegral_mono_on (integrable_eta_scaled 0 hk) (j0.add j1) measurableSet_Ioi fun v hv => ?_
  have h := mul_le_mul_of_nonneg_right (eta_le_half_add (div_pos (mem_Ioi.1 hv) hk)) (mul_pos (pow_pos (mem_Ioi.1 hv) 0) (exp_pos (-v))).le
  refine h.trans (le_of_eq ?_)
  field_simp

end Surpyval.GammaRunningSeries
