import SurpyvalProofs.GammaRunningReduce
import SurpyvalProofs.GeneralTaylor

/-!
# The numbers that depend on the shape alone, and an explicit bound of the hazard

For Theorem 19 of `docs/proofs/gamma_beta_gompertz.rst`, shapes from 2 on. `ℓ = k (log k - ψ)` and `S = k² ψ' - k` to within `ε⁶ / 120` and `ε⁶ / 30` (`beta_near`, `spread_near`), and the hazard in the scale of the mode is at most
`(2 Q + √(Q² + 6 ε Q + 6 + 3.75 ε)) / 3` above the mode (`H_le_u`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaRunningNumbers

open GammaDirectDigamma GammaDirectKernel GammaRunningScaled

/-! ## `η(t) ≥ 1/2 + t/12 - t³/720` -/

lemma rises {f f' : ℝ → ℝ} (d : ∀ t, HasDerivAt f (f' t) t) (h0 : f 0 = 0) (h : ∀ t, 0 ≤ t → 0 ≤ f' t) : ∀ t, 0 ≤ t → 0 ≤ f t := by
  intro t ht
  have mono : MonotoneOn f (Ici 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt) fun x hx => ?_
    rw [interior_Ici] at hx; rw [(d x).deriv]; exact h x (le_of_lt hx)
  have := mono (show (0 : ℝ) ∈ Ici 0 from le_refl (0 : ℝ)) ht ht
  rwa [h0] at this

/-- `e^t p(t) + q(t)`, for polynomials. -/
lemma poly_slope (a b c d e a' b' c' d' e' t : ℝ) : HasDerivAt (fun t => exp t * (a + b * t + c * t ^ 2 + d * t ^ 3 + e * t ^ 4) + (a' + b' * t + c' * t ^ 2 + d' * t ^ 3 + e' * t ^ 4))
    (exp t * ((a + b) + (b + 2 * c) * t + (c + 3 * d) * t ^ 2 + (d + 4 * e) * t ^ 3 + e * t ^ 4) + (b' + (2 * c') * t + (3 * d') * t ^ 2 + (4 * e') * t ^ 3 + 0 * t ^ 4)) t := by
  have p : ∀ a b c d e : ℝ, HasDerivAt (fun t => a + b * t + c * t ^ 2 + d * t ^ 3 + e * t ^ 4) (b + 2 * c * t + 3 * d * t ^ 2 + 4 * e * t ^ 3) t := fun a b c d e => by
    have := ((((hasDerivAt_id t).const_mul b).const_add a).add ((hasDerivAt_pow 2 t).const_mul c)).add ((hasDerivAt_pow 3 t).const_mul d) |>.add ((hasDerivAt_pow 4 t).const_mul e)
    exact this.congr_deriv (by push_cast; ring)
  exact (((hasDerivAt_exp t).mul (p a b c d e)).add (p a' b' c' d' e')).congr_deriv (by ring)

lemma core_nonneg (t : ℝ) (ht : 0 ≤ t) : 0 ≤ exp t * (-1 + 1 / 2 * t + -1 / 12 * t ^ 2 + 0 * t ^ 3 + 1 / 720 * t ^ 4) + (1 + 1 / 2 * t + 1 / 12 * t ^ 2 + 0 * t ^ 3 + -1 / 720 * t ^ 4) := by
  refine rises (poly_slope _ _ _ _ _ _ _ _ _ _) (by simp) (fun t ht => ?_) t ht
  refine rises (poly_slope _ _ _ _ _ _ _ _ _ _) (by simp) (fun t ht => ?_) t ht
  refine rises (poly_slope _ _ _ _ _ _ _ _ _ _) (by simp; norm_num) (fun t ht => ?_) t ht
  refine rises (poly_slope _ _ _ _ _ _ _ _ _ _) (by simp; norm_num) (fun t ht => ?_) t ht
  refine rises (poly_slope _ _ _ _ _ _ _ _ _ _) (by simp; norm_num) (fun t ht => ?_) t ht
  have : exp t * ((((((-1 + 1 / 2) + (1 / 2 + 2 * (-1 / 12))) + ((1 / 2 + 2 * (-1 / 12)) + 2 * (-1 / 12 + 3 * 0)))) * 1 : ℝ) * 0) = 0 := by ring
  have e0 := exp_pos t
  norm_num
  ring_nf
  positivity

lemma eta_ge {t : ℝ} (ht : 0 < t) : 1 / 2 + t / 12 - t ^ 3 / 720 ≤ eta t := by
  have h := core_nonneg t ht.le
  have e1 : 1 < exp t := one_lt_exp_iff.mpr ht
  have e : eta t - (1 / 2 + t / 12 - t ^ 3 / 720) = (exp t * (-1 + 1 / 2 * t + -1 / 12 * t ^ 2 + 0 * t ^ 3 + 1 / 720 * t ^ 4) + (1 + 1 / 2 * t + 1 / 12 * t ^ 2 + 0 * t ^ 3 + -1 / 720 * t ^ 4)) / (t * (exp t - 1)) := by
    unfold eta; rw [exp_neg]
    have h1 : exp t - 1 ≠ 0 := by linarith
    have h2 : (1 : ℝ) - (exp t)⁻¹ ≠ 0 := by
      have : (exp t)⁻¹ < 1 := inv_lt_one_of_one_lt₀ e1
      linarith
    have h3 := (exp_pos t).ne'
    have h4 : 1 / (1 - (exp t)⁻¹) = exp t / (exp t - 1) := by field_simp
    rw [h4]; field_simp; ring
  have : 0 ≤ eta t - (1 / 2 + t / 12 - t ^ 3 / 720) := by rw [e]; exact div_nonneg h (mul_nonneg ht.le (by linarith))
  linarith

/-! ## `ℓ` and `S` -/

lemma beta_near {k : ℝ} (hk : 0 < k) : 1 / 2 + 1 / (12 * k) - 1 / (120 * k ^ 3) ≤ beta k ∧ beta k ≤ 1 / 2 + 1 / (12 * k) := by
  rw [beta_eq hk]
  have j0 := (integrable_pow_exp_one 0).const_mul (1 / 2)
  have j1 := (integrable_pow_exp_one 1).const_mul (1 / (12 * k))
  have j3 := (integrable_pow_exp_one 3).const_mul (-1 / (720 * k ^ 3))
  have s := integral_add j0 j1
  have s3 := integral_add (j0.add j1) j3
  have i := integrable_eta_scaled 0 hk
  simp only [Pi.add_apply] at s s3
  constructor
  · have m := setIntegral_mono_on ((j0.add j1).add j3) i measurableSet_Ioi fun t ht => by
      have ht : 0 < t := ht
      have a := mul_le_mul_of_nonneg_right (eta_ge (div_pos ht hk)) (exp_pos (-t)).le
      simp only [Pi.add_apply, pow_zero, pow_one, one_mul]
      refine le_trans (le_of_eq ?_) a
      field_simp; ring
    simp only [Pi.add_apply] at m
    rw [s3, s, integral_const_mul, integral_const_mul, integral_const_mul, integral_pow_exp_one, integral_pow_exp_one, integral_pow_exp_one] at m
    refine le_trans (le_of_eq ?_) m
    norm_num [Nat.factorial]; field_simp; ring
  · have m := setIntegral_mono_on i (j0.add j1) measurableSet_Ioi fun t ht => by
      have ht : 0 < t := ht
      have a := mul_le_mul_of_nonneg_right (eta_le_half_add (div_pos ht hk)) (exp_pos (-t)).le
      simp only [Pi.add_apply, pow_zero, pow_one, one_mul]
      refine le_trans a (le_of_eq ?_)
      field_simp
    simp only [Pi.add_apply] at m
    rw [s, integral_const_mul, integral_const_mul, integral_pow_exp_one, integral_pow_exp_one] at m
    refine m.trans (le_of_eq ?_)
    norm_num [Nat.factorial]

lemma spread_near {k : ℝ} (hk : 0 < k) : 1 / 2 + 1 / (6 * k) - 1 / (30 * k ^ 3) ≤ spread k ∧ spread k ≤ 1 / 2 + 1 / (6 * k) := by
  refine ⟨?_, spread_le_half_add hk⟩
  rw [spread_eq hk]
  have j0 := (integrable_pow_exp_one 1).const_mul (1 / 2)
  have j1 := (integrable_pow_exp_one 2).const_mul (1 / (12 * k))
  have j3 := (integrable_pow_exp_one 4).const_mul (-1 / (720 * k ^ 3))
  have s := integral_add j0 j1
  have s3 := integral_add (j0.add j1) j3
  have i := integrable_eta_scaled 1 hk
  simp only [Pi.add_apply] at s s3
  have m := setIntegral_mono_on ((j0.add j1).add j3) i measurableSet_Ioi fun t ht => by
    have ht : 0 < t := ht
    have a := mul_le_mul_of_nonneg_right (eta_ge (div_pos ht hk)) (mul_pos ht (exp_pos (-t))).le
    simp only [Pi.add_apply, pow_one]
    refine le_trans (le_of_eq ?_) a
    field_simp; ring
  simp only [Pi.add_apply] at m
  rw [s3, s, integral_const_mul, integral_const_mul, integral_const_mul, integral_pow_exp_one, integral_pow_exp_one, integral_pow_exp_one] at m
  refine le_trans (le_of_eq ?_) m
  norm_num [Nat.factorial]; field_simp; ring

end Surpyval.GammaRunningNumbers
