import SurpyvalProofs.FrailtyRule
import SurpyvalProofs.FrailtyTilt

/-!
# The trapezoid rule for a lognormal frailty, failures and running units

Lemma 4 of `docs/proofs/frailty.rst`.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyTrapezoid Surpyval.FrailtyRule Surpyval.FrailtyTilt

namespace Surpyval.FrailtyRuleExact

/-- The integrand of a group with `D` failures and the hazard `H`, in `w = log u`, but for a constant. -/
noncomputable def f (D : ℕ) (H ν w : ℝ) : ℝ := exp (D * w - H * exp w - ν / 2 * w ^ 2)

/-- The same at a complex number. -/
noncomputable def F (D : ℕ) (H ν : ℝ) (z : ℂ) : ℂ := Complex.exp (D * z - H * Complex.exp z - ν / 2 * z ^ 2)

variable {D : ℕ} {H ν : ℝ}

lemma F_real (x : ℝ) : F D H ν x = (f D H ν x : ℝ) := by simp [F, f]

lemma F_differentiable : Differentiable ℂ (F D H ν) := by unfold F; fun_prop

lemma F_norm (z : ℂ) : ‖F D H ν z‖ =
    exp (D * z.re - H * (exp z.re * cos z.im) - ν / 2 * (z.re ^ 2 - z.im ^ 2)) := by
  rw [F, Complex.norm_exp, Complex.sub_re, Complex.sub_re]
  congr 1
  rw [show (ν : ℂ) / 2 = ((ν / 2 : ℝ) : ℂ) by push_cast; ring, show (D : ℂ) = ((D : ℝ) : ℂ) by simp,
    Complex.re_ofReal_mul, Complex.re_ofReal_mul, Complex.re_ofReal_mul, Complex.exp_re, sq z, Complex.mul_re]
  ring

lemma cos_strip {b d : ℝ} (hd : d ≤ 1) (hb : |b| ≤ d) : cos d ≤ cos b ∧ 0 < cos d := by
  have hp := pi_gt_three
  have h0 := abs_nonneg b
  refine ⟨?_, cos_pos_of_mem_Ioo ⟨by linarith, by linarith⟩⟩
  rw [← cos_abs b]
  exact cos_le_cos_of_nonneg_of_le_pi h0 (by linarith) hb

lemma F_falls (hH : 0 < H) (hν : 0 < ν) {d : ℝ} (hd : d ≤ 1) : FallsOff (F D H ν) d := by
  refine ⟨exp (((D : ℝ) + 1) ^ 2 / (2 * ν) + ν / 2), 1, one_pos, fun z hz => ?_⟩
  obtain ⟨h1, h2⟩ := cos_strip hd hz
  rw [F_norm, ← exp_add]
  refine exp_le_exp.mpr ?_
  have h3 : z.im ^ 2 ≤ 1 := by rw [← sq_abs]; nlinarith [abs_nonneg z.im]
  have h4 : 0 ≤ H * (exp z.re * cos z.im) := by have := h2.trans_le h1; positivity
  have h5 : (D : ℝ) * z.re ≤ D * |z.re| := by gcongr; exact le_abs_self _
  have h6 : ((D : ℝ) + 1) * |z.re| ≤ ((D : ℝ) + 1) ^ 2 / (2 * ν) + ν / 2 * z.re ^ 2 := by
    rw [← sq_abs z.re]
    have e : ((D : ℝ) + 1) ^ 2 / (2 * ν) + ν / 2 * |z.re| ^ 2 - ((D : ℝ) + 1) * |z.re| =
        (((D : ℝ) + 1) - ν * |z.re|) ^ 2 / (2 * ν) := by field_simp; ring
    have : 0 ≤ (((D : ℝ) + 1) - ν * |z.re|) ^ 2 / (2 * ν) := by positivity
    linarith
  nlinarith

lemma f_integrable (hH : 0 < H) (hν : 0 < ν) : Integrable (f D H ν) := by
  have := (line_integrable (F_differentiable (D := D) (H := H) (ν := ν)).differentiableOn
    (F_falls hH hν (le_refl (1 : ℝ))) (b := 0) (by simp)).re
  refine this.congr (ae_of_all _ fun x => ?_)
  simp only [Complex.ofReal_zero, zero_mul, add_zero]
  rw [F_real]; simp

/-- Along an edge of the strip, where `w₀` is the point with the slope 0. -/
lemma F_edge (hH : 0 < H) (hν : 0 < ν) {b d w₀ : ℝ} (hd : d ≤ 1) (hd0 : 0 < d) (hb : |b| = d)
    (hw : D - H * exp w₀ = ν * w₀) : ∫ x : ℝ, ‖F D H ν (x + b * Complex.I)‖ ≤
      exp (0.62 * d ^ 2 * (ν + H * exp w₀ + √(ν + H * exp w₀))) * ∫ w, f D H ν w := by
  obtain ⟨-, hc⟩ := cos_strip (b := 0) hd (by simpa using hd0.le)
  have cb : cos b = cos d := by rw [← hb, cos_abs]
  set δ := -log (cos d) with hδ
  have eδ : exp δ = (cos d)⁻¹ := by rw [hδ, exp_neg, exp_log hc]
  have bδ : δ ≤ 0.62 * d ^ 2 := by
    have := log_le_log (exp_pos _) (cos_ge_exp hd0.le hd)
    rw [log_exp] at this; linarith
  have δ0 : 0 ≤ δ := by
    have := log_nonpos hc.le (cos_le_one d); linarith
  set p : ℝ → ℝ := fun w => D * w - H * exp w with hp
  have pc : ConcaveOn ℝ univ p :=
    ((concaveOn_id convex_univ).smul (Nat.cast_nonneg D)).sub (convexOn_exp.smul hH.le)
  have top : ∀ w, p w - ν / 2 * w ^ 2 ≤ p w₀ - ν / 2 * w₀ ^ 2 := by
    intro w
    have h1 := add_one_le_exp (w - w₀)
    have h2 : exp w = exp w₀ * exp (w - w₀) := by rw [← exp_add]; ring_nf
    have h3 := mul_le_mul_of_nonneg_left h1 (mul_pos hH (exp_pos w₀)).le
    have h4 : (D : ℝ) = ν * w₀ + H * exp w₀ := by linarith
    simp only [hp]
    rw [h2, h4]
    nlinarith [mul_nonneg hν.le (sq_nonneg (w - w₀))]
  have tilt := gauss_shift_le pc (by fun_prop) hν top δ0
  have i2 : Integrable fun x => exp (p x - ν / 2 * (x + δ) ^ 2) := by
    refine ((gauss_tilt_integrable hν (D - ν * δ)).const_mul (exp (-(ν / 2 * δ ^ 2)))).mono'
      (by fun_prop) (ae_of_all _ fun x => ?_)
    rw [Real.norm_of_nonneg (exp_pos _).le, ← exp_add]
    refine exp_le_exp.mpr ?_
    have : 0 < H * exp x := by positivity
    simp only [hp]
    nlinarith
  have pt (x : ℝ) : ‖F D H ν (x + b * Complex.I)‖ =
      exp (D * δ + ν / 2 * d ^ 2) * exp (p (x - δ) - ν / 2 * ((x - δ) + δ) ^ 2) := by
    rw [F_norm, ← exp_add]
    have r : (x + b * Complex.I : ℂ).re = x := by simp
    have i : (x + b * Complex.I : ℂ).im = b := by simp
    have e1 : exp x * cos b = exp (x - δ) := by rw [exp_sub, eδ, cb, div_inv_eq_mul]
    rw [r, i, e1, ← hb, sq_abs]
    simp only [hp]; congr 1; ring
  simp only [pt]
  rw [integral_const_mul, integral_sub_right_eq_self (fun x => exp (p x - ν / 2 * (x + δ) ^ 2)) δ]
  have eI : ∫ w, f D H ν w = ∫ w, exp (p w - ν / 2 * w ^ 2) := rfl
  rw [eI]
  have : 0 ≤ ∫ w, exp (p w - ν / 2 * w ^ 2) := integral_nonneg fun w => (exp_pos _).le
  refine (mul_le_mul_of_nonneg_left tilt (exp_pos _).le).trans ?_
  rw [← mul_assoc, ← exp_add]
  refine mul_le_mul_of_nonneg_right (exp_le_exp.mpr ?_) this
  have hω : 0 < H * exp w₀ := by positivity
  have h1 : √ν ≤ √(ν + H * exp w₀) := sqrt_le_sqrt (by linarith)
  have h2 : D * δ + δ * (√ν - ν * w₀) = δ * (H * exp w₀ + √ν) := by linear_combination δ * hw
  have h3 : δ * (H * exp w₀ + √ν) ≤ 0.62 * d ^ 2 * (H * exp w₀ + √(ν + H * exp w₀)) := by gcongr
  have h5 : ν / 2 * d ^ 2 ≤ 0.62 * d ^ 2 * ν := by nlinarith [mul_pos hν (pow_pos hd0 2)]
  linarith

lemma flat_at_top {w₀ : ℝ} (hw : ∀ w, f D H ν w ≤ f D H ν w₀) : D - H * exp w₀ = ν * w₀ := by
  have hd : HasDerivAt (fun w => D * w - H * exp w - ν / 2 * w ^ 2) (D - H * exp w₀ - ν * w₀) w₀ := by
    refine ((((hasDerivAt_id' w₀).const_mul (D : ℝ)).fun_sub ((hasDerivAt_exp w₀).const_mul H)).fun_sub
      ((hasDerivAt_pow 2 w₀).const_mul (ν / 2))).congr_deriv ?_
    push_cast; ring
  have : IsLocalMax (fun w => D * w - H * exp w - ν / 2 * w ^ 2) w₀ :=
    Eventually.of_forall fun w => exp_le_exp.mp (hw w)
  have := this.hasDerivAt_eq_zero hd
  linarith

/-- The point with the slope 0 for `j` failures more, and its hazard. -/
lemma next_top (hH : 0 < H) (hν : 0 < ν) {w₀ : ℝ} (hw : D - H * exp w₀ = ν * w₀) (j : ℕ) :
    ∃ w₁, ((D + j : ℕ) : ℝ) - H * exp w₁ = ν * w₁ ∧ H * exp w₁ ≤ H * exp w₀ + j := by
  have hj : 0 ≤ (j : ℝ) / ν := by positivity
  have hc : ContinuousOn (fun w => H * exp w + ν * w) (Icc w₀ (w₀ + j / ν)) := by fun_prop
  have m := intermediate_value_Icc (by linarith) hc
  have h1 : ((D + j : ℕ) : ℝ) ∈ Icc (H * exp w₀ + ν * w₀) (H * exp (w₀ + j / ν) + ν * (w₀ + j / ν)) := by
    have h2 : exp w₀ ≤ exp (w₀ + j / ν) := exp_le_exp.mpr (by linarith)
    have h3 := mul_le_mul_of_nonneg_left h2 hH.le
    have h4 : ν * (w₀ + j / ν) = ν * w₀ + j := by field_simp
    push_cast
    exact ⟨by linarith [Nat.cast_nonneg (α := ℝ) j], by rw [h4]; linarith⟩
  obtain ⟨w₁, hw1, e⟩ := m h1
  simp only at e
  refine ⟨w₁, by linarith, ?_⟩
  have := mul_le_mul_of_nonneg_left hw1.1 hν.le
  push_cast at e
  linarith

lemma rule_of_edge (hH : 0 < H) (hν : 0 < ν) {d h X a : ℝ} (ha : 40 ≤ a) (hh : 0 < h) (hd : d ≤ 1) (hd0 : 0 < d)
    {w₁ : ℝ} (hw : D - H * exp w₁ = ν * w₁) (hX : ν + H * exp w₁ ≤ X)
    (n : a ≤ 2 * π * d / h - 0.62 * d ^ 2 * (X + √X)) (c : ℝ) :
    (Summable fun k : ℤ => f D H ν (c + k * h)) ∧
    |h * ∑' k : ℤ, f D H ν (c + k * h) - ∫ w, f D H ν w| < 3 * exp (-a) * ∫ w, f D H ν w := by
  have pos : 0 < ∫ w, f D H ν w := integral_exp_pos (f_integrable hH hν)
  have X0 : 0 < X := lt_of_lt_of_le (by positivity) hX
  have edge (b : ℝ) (hb : |b| = d) : ∫ x : ℝ, ‖F D H ν (x + b * Complex.I)‖ ≤
      exp (0.62 * d ^ 2 * (X + √X)) * ∫ w, f D H ν w := by
    refine (F_edge hH hν hd hd0 hb hw).trans ?_
    gcongr
  obtain ⟨s, r⟩ := real_rule hd0 hh F_real F_differentiable (F_falls (D := D) hH hν hd) (edge d (abs_of_pos hd0))
    (by simpa [sub_eq_add_neg] using edge (-d) (by rw [abs_neg, abs_of_pos hd0])) c
  refine ⟨s, r.trans_lt ?_⟩
  rw [← mul_assoc]
  exact mul_lt_mul_of_pos_right (leave ha (by positivity) n) pos

/-- **Lemma 4** of `frailty.rst`. *(The integral of a lognormal frailty.)* Let `w₀` be the highest point of the
integrand, `ω = H exp w₀`, `K = ν + ω` and `h ≤ min (0.33 / √K) 0.12`. The trapezoid rule with the step `h` over
the whole line, wherever its points begin, is off by less than `3 exp (-45)` of the integral; and for `D`,
`D + 1` and `D + 2` failures alike, with the same `h`, by less than `10 ^ (-18)` of it. -/
theorem lognormal_rule_exact (hH : 0 < H) (hν : 0 < ν) {w₀ h : ℝ} (hw : ∀ w, f D H ν w ≤ f D H ν w₀) (hh : 0 < h)
    (h1 : h ≤ 0.33 / √(ν + H * exp w₀)) (h2 : h ≤ 0.12) (c : ℝ) :
    |h * ∑' k : ℤ, f D H ν (c + k * h) - ∫ w, f D H ν w| < 3 * exp (-45) * ∫ w, f D H ν w ∧
    ∀ j ≤ 2, (Summable fun k : ℤ => f (D + j) H ν (c + k * h)) ∧
      |h * ∑' k : ℤ, f (D + j) H ν (c + k * h) - ∫ w, f (D + j) H ν w| <
        10 ^ (-18 : ℤ) * ∫ w, f (D + j) H ν w := by
  have hK : 0 < ν + H * exp w₀ := by positivity
  obtain ⟨d, d0, d1, n1, n2⟩ := step_number hK hh h1 h2
  have flat := flat_at_top hw
  refine ⟨(rule_of_edge hH hν (by norm_num) hh d1 d0 flat le_rfl n1 c).2, fun j hj => ?_⟩
  obtain ⟨w₁, e1, e2⟩ := next_top hH hν flat j
  have hj' : (j : ℝ) ≤ 2 := by exact_mod_cast hj
  obtain ⟨s, r⟩ := rule_of_edge (D := D + j) hH hν (by norm_num) hh d1 d0 e1
    (X := ν + H * exp w₀ + 2) (by linarith) n2 c
  refine ⟨s, r.trans ?_⟩
  refine mul_lt_mul_of_pos_right ?_ (integral_exp_pos (f_integrable hH hν))
  have e : (3 * 10 ^ 18 : ℝ) < exp 43 := by
    have := exp_one_gt_d9
    have h3 : exp 43 = exp 1 ^ 43 := by rw [← exp_natCast_mul]; norm_num
    rw [h3]
    calc (3 * 10 ^ 18 : ℝ) < 2.7182818283 ^ 43 := by norm_num
      _ < _ := by gcongr
  rw [exp_neg, zpow_neg, ← div_eq_mul_inv, div_lt_iff₀ (exp_pos _)]
  have : ((10 : ℝ) ^ (18 : ℤ)) = 10 ^ 18 := by norm_num
  rw [this, inv_mul_eq_div, lt_div_iff₀ (by positivity)]
  exact e

#print axioms lognormal_rule_exact

end Surpyval.FrailtyRuleExact
