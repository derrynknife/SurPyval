import Mathlib
import SurpyvalProofs.DirectMomentsOne

/-!
# One member for each mean and variance: the other lives, the Uniform and the Beta

`docs/proofs/direct_moments_and_spacings.rst`, Theorem 7, for the Gamma, InverseGaussian, BirnbaumSaunders, Uniform, Beta, Exponential and Rayleigh, from the densities (or the distribution functions) that the
package has.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.DirectMomentsOthers

open Surpyval.DirectMomentsLaws Surpyval.DirectMomentsOne Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit

/-- The law with the density `f` on `s`. -/
noncomputable def dens (s : Set ℝ) (f : ℝ → ℝ) : Measure ℝ := (volume.restrict s).withDensity fun x => ENNReal.ofReal (f x)

lemma moments_dens {s : Set ℝ} {f : ℝ → ℝ} (hs : MeasurableSet s) (hf : Measurable f) (h0 : ∀ x ∈ s, 0 ≤ f x) {m e : ℝ}
    (i0 : IntegrableOn f s) (v0 : ∫ x in s, f x = 1) (v1 : ∫ x in s, x * f x = m)
    (i2 : IntegrableOn (fun x => x ^ 2 * f x) s) (v2 : ∫ x in s, x ^ 2 * f x = e) : Moments (dens s f) m (e - m ^ 2) := by
  have hm : Measurable fun x => ENNReal.ofReal (f x) := hf.ennreal_ofReal
  have hn : 0 ≤ᵐ[volume.restrict s] f := (ae_restrict_iff' hs).2 (ae_of_all _ h0)
  have hint : ∀ g : ℝ → ℝ, ∫ x, g x ∂dens s f = ∫ x in s, g x * f x := fun g => by
    rw [dens, integral_withDensity_eq_integral_toReal_smul hm (ae_of_all _ fun w => ENNReal.ofReal_lt_top)]
    refine setIntegral_congr_fun hs fun x hx => ?_
    simp only [ENNReal.toReal_ofReal (h0 x hx), smul_eq_mul]; ring
  have hi : ∀ g : ℝ → ℝ, Integrable g (dens s f) ↔ IntegrableOn (fun x => g x * f x) s := fun g => by
    rw [dens, integrable_withDensity_iff_integrable_smul' hm (ae_of_all _ fun w => ENNReal.ofReal_lt_top)]
    refine integrableOn_congr_fun (fun x hx => ?_) hs
    simp only [ENNReal.toReal_ofReal (h0 x hx), smul_eq_mul]; ring
  have hp : IsProbabilityMeasure (dens s f) := ⟨by
    rw [dens, withDensity_apply _ MeasurableSet.univ, setLIntegral_univ, ← ofReal_integral_eq_lintegral_ofReal i0 hn, v0,
      ENNReal.ofReal_one]⟩
  have hL : MemLp id 2 (dens s f) := by
    rw [memLp_two_iff_integrable_sq aestronglyMeasurable_id]
    exact (hi fun x => x ^ 2).2 i2
  have hmean : ∫ x, x ∂dens s f = m := by rw [hint fun x => x]; exact v1
  refine ⟨hp, hL, hmean, ?_⟩
  rw [variance_eq_sub hL]
  simp only [id, Pi.pow_apply]
  rw [hint fun x => x ^ 2, hmean, v2]

/-! ## The Gamma and the Exponential -/

lemma gamma_int {a r : ℝ} (ha : 0 < a) (hr : 0 < r) :
    IntegrableOn (fun x => x ^ (a - 1) * exp (-(r * x))) (Ioi 0) ∧ ∫ x in Ioi (0 : ℝ), x ^ (a - 1) * exp (-(r * x)) = (1 / r) ^ a * Gamma a := by
  refine ⟨?_, integral_rpow_mul_exp_neg_mul_Ioi ha hr⟩
  have := integrableOn_rpow_mul_exp_neg_mul_rpow (p := 1) (s := a - 1) (by linarith) one_pos hr
  refine this.congr_fun (fun x _ => ?_) measurableSet_Ioi
  simp [neg_mul]

/-- The density of a Gamma of the shape `a` and the rate `b`. -/
noncomputable def gammaDf (a b x : ℝ) : ℝ := b ^ a * x ^ (a - 1) * exp (-(b * x)) / Gamma a

lemma gamma_moments {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : Moments (dens (Ioi 0) (gammaDf a b)) (a / b) (a / b ^ 2) := by
  have g0 := Gamma_pos_of_pos ha
  have hbp : 0 < b ^ a := rpow_pos_of_pos hb a
  have e0 : ∀ x, gammaDf a b x = b ^ a / Gamma a * (x ^ (a - 1) * exp (-(b * x))) := fun x => by unfold gammaDf; ring
  have e1 : ∀ x ∈ Ioi (0 : ℝ), x * gammaDf a b x = b ^ a / Gamma a * (x ^ (a + 1 - 1) * exp (-(b * x))) := fun x hx => by
    rw [e0, show a + 1 - 1 = (a - 1) + 1 by ring, rpow_add_one (ne_of_gt hx)]; ring
  have e2 : ∀ x ∈ Ioi (0 : ℝ), x ^ 2 * gammaDf a b x = b ^ a / Gamma a * (x ^ (a + 1 + 1 - 1) * exp (-(b * x))) := fun x hx => by
    rw [e0, show a + 1 + 1 - 1 = (a - 1) + 1 + 1 by ring, rpow_add_one (ne_of_gt hx), rpow_add_one (ne_of_gt hx)]; ring
  have i0 := gamma_int ha hb
  have i1 := gamma_int (by linarith : 0 < a + 1) hb
  have i2 := gamma_int (by linarith : 0 < a + 1 + 1) hb
  have p : ∀ k : ℝ, b ^ a * (1 / b) ^ (a + k) = (1 / b) ^ k := fun k => by
    rw [rpow_add (by positivity), ← mul_assoc, ← mul_rpow hb.le (by positivity), mul_one_div_cancel hb.ne', one_rpow, one_mul]
  have := moments_dens (s := Ioi 0) (f := gammaDf a b) measurableSet_Ioi (by unfold gammaDf; fun_prop)
    (fun x (hx : 0 < x) => by unfold gammaDf; positivity)
    (by rw [show gammaDf a b = _ from funext e0]; exact i0.1.const_mul _)
    (by
      simp only [e0]; rw [integral_const_mul, i0.2]
      have := p 0
      rw [add_zero, rpow_zero] at this
      calc _ = (b ^ a * (1 / b) ^ a) * (Gamma a / Gamma a) := by ring
        _ = 1 := by rw [this, div_self g0.ne', one_mul])
    (m := a / b)
    (by
      rw [setIntegral_congr_fun measurableSet_Ioi e1, integral_const_mul, i1.2, Gamma_add_one ha.ne']
      have := p 1
      rw [rpow_one] at this
      calc _ = (b ^ a * (1 / b) ^ (a + 1)) * a * (Gamma a / Gamma a) := by ring
        _ = a / b := by rw [this, div_self g0.ne']; ring)
    ((integrableOn_congr_fun e2 measurableSet_Ioi).2 (i2.1.const_mul _))
    (e := (a + 1) * a / b ^ 2)
    (by
      rw [setIntegral_congr_fun measurableSet_Ioi e2, integral_const_mul, i2.2, Gamma_add_one (by linarith), Gamma_add_one ha.ne']
      have := p 2
      rw [show (1 / b) ^ (2 : ℝ) = 1 / b ^ 2 by rw [rpow_two, one_div_pow]] at this
      calc _ = (b ^ a * (1 / b) ^ (a + 1 + 1)) * ((a + 1) * a) * (Gamma a / Gamma a) := by ring
        _ = _ := by rw [show a + 1 + 1 = a + 2 by ring, this, div_self g0.ne']; ring)
  rwa [show (a + 1) * a / b ^ 2 - (a / b) ^ 2 = a / b ^ 2 by field_simp; ring] at this

/-- **Theorem 7** of direct_moments_and_spacings.rst for the Gamma. -/
theorem gamma_one_member : OneMember (fun t : ℝ × ℝ => dens (Ioi 0) (gammaDf t.1 t.2)) (fun t => 0 < t.1 ∧ 0 < t.2) (fun m _ => 0 < m)
    (fun m v => (1 / (v / m ^ 2), 1 / (v / m ^ 2) / m)) := by
  refine one_member (fun t => t.1 / t.2) (fun t => t.1 / t.2 ^ 2) (fun t ht => gamma_moments ht.1 ht.2) ?_ ?_
  · rintro ⟨a, b⟩ ⟨ha, hb⟩ -
    simp only at ha hb ⊢
    refine ⟨by positivity, ?_⟩
    ext <;> · simp only; field_simp
  · intro m v hv hm
    exact ⟨⟨by positivity, by positivity⟩, by simp only; field_simp, by simp only; field_simp⟩

/-- The density of an Exponential of the rate `b`. -/
noncomputable def exponentialDf (b x : ℝ) : ℝ := b * exp (-b * x)

/-- **Theorem 7** of direct_moments_and_spacings.rst for the Exponential: the variance is the square of the mean, and no other has a member. -/
theorem exponential_one_member : OneMember (fun b : ℝ => dens (Ioi 0) (exponentialDf b)) (fun b => 0 < b) (fun m v => 0 < m ∧ v = m ^ 2)
    (fun m _ => 1 / m) := by
  have e : ∀ b, exponentialDf b = gammaDf 1 b := fun b => by
    funext x; simp [exponentialDf, gammaDf]
  refine one_member (fun b => 1 / b) (fun b => 1 / b ^ 2) (fun b hb => by rw [e]; exact gamma_moments one_pos hb) ?_ ?_
  · intro b hb _
    exact ⟨⟨by positivity, by rw [one_div_pow]⟩, by rw [one_div_one_div]⟩
  · rintro m v - ⟨hm, rfl⟩
    exact ⟨by positivity, one_div_one_div m, by rw [one_div_pow, one_div_one_div]⟩

/-! ## The Rayleigh -/

/-- A Rayleigh is a Weibull of the shape 2 and the scale `√2 sigma`. -/
noncomputable def rayleigh (sigma : ℝ) : Measure ℝ := law Weibull (log (√2 * sigma)) (1 / 2)

/-- Its distribution function is that of the package. -/
lemma rayleigh_ff {sigma x : ℝ} (hs : 0 < sigma) (hx : 0 < x) : (rayleigh sigma).real (Iic x) = 1 - exp (-(x ^ 2 / (2 * sigma ^ 2))) := by
  rw [rayleigh, law_ff _ _ (by norm_num) (fun _ => hx), weibull_ff (by positivity) hx, rpow_two, div_pow, mul_pow, sq_sqrt two_pos.le]

/-- **Theorem 7** of direct_moments_and_spacings.rst for the Rayleigh: the variance is `4 / π - 1` times the square of the mean, and no other has a member. -/
theorem rayleigh_one_member : OneMember rayleigh (fun s => 0 < s) (fun m v => 0 < m ∧ v = (4 / π - 1) * m ^ 2) (fun m _ => √(2 / π) * m) := by
  have hp := pi_pos
  have hr : √(π / 2) * √(2 / π) = 1 := by
    rw [← sqrt_mul (by positivity), show π / 2 * (2 / π) = 1 by field_simp, sqrt_one]
  have h1 : ∀ s, 0 < s → Moments (rayleigh s) (s * √(π / 2)) ((4 / π - 1) * (s * √(π / 2)) ^ 2) := fun s hs => by
    have h := weibull_moments (alpha := √2 * s) (beta := 2) (by positivity) two_pos
    have g1 : Gamma (1 + 1 / 2) = √π / 2 := by
      rw [add_comm, Gamma_add_one (by norm_num), Gamma_one_half_eq]; ring
    have g2 : Gamma (1 + 2 * (1 / 2)) = 1 := by norm_num
    rw [g1, g2] at h
    have e1 : √2 * s * (√π / 2) = s * √(π / 2) := by
      have : √(π / 2) = √2 * √π / 2 := by
        rw [sqrt_div hp.le, div_eq_div_iff (by positivity) two_ne_zero]
        linear_combination (-√π) * (sq_sqrt (show (0 : ℝ) ≤ 2 by norm_num))
      rw [this]; ring
    have e2 : (√2 * s) ^ 2 * (1 - (√π / 2) ^ 2) = (4 / π - 1) * (s * √(π / 2)) ^ 2 := by
      rw [mul_pow, mul_pow, div_pow, sq_sqrt two_pos.le, sq_sqrt hp.le, sq_sqrt (by positivity)]; field_simp; ring
    rwa [e1, e2] at h
  refine one_member (fun s => s * √(π / 2)) (fun s => (4 / π - 1) * (s * √(π / 2)) ^ 2) h1 ?_ ?_
  · intro s hs _
    refine ⟨⟨by positivity, rfl⟩, ?_⟩
    calc s = s * (√(π / 2) * √(2 / π)) := by rw [hr, mul_one]
      _ = _ := by ring
  · rintro m v - ⟨hm, rfl⟩
    have e : √(2 / π) * m * √(π / 2) = m := by
      calc _ = m * (√(π / 2) * √(2 / π)) := by ring
        _ = m := by rw [hr, mul_one]
    exact ⟨by positivity, e, by simp only [e]⟩

/-! ## The Uniform -/

/-- **Theorem 7** of direct_moments_and_spacings.rst for the Uniform. -/
theorem uniform_one_member : OneMember (fun t : ℝ × ℝ => dens (Ioc t.1 t.2) fun _ => 1 / (t.2 - t.1)) (fun t => t.1 < t.2) (fun _ _ => True)
    (fun m v => (m - √(3 * v), m + √(3 * v))) := by
  refine one_member (fun t => (t.1 + t.2) / 2) (fun t => (t.2 - t.1) ^ 2 / 12) ?_ ?_ ?_
  · rintro ⟨a, b⟩ hab
    simp only at hab ⊢
    have h0 : 0 < b - a := sub_pos.2 hab
    have := moments_dens (s := Ioc a b) (f := fun _ => 1 / (b - a)) measurableSet_Ioc measurable_const (fun _ _ => by positivity)
      (integrableOn_const (by simp)) (by rw [← intervalIntegral.integral_of_le hab.le, intervalIntegral.integral_const, smul_eq_mul]; field_simp)
      (m := (a + b) / 2)
      (by rw [← intervalIntegral.integral_of_le hab.le, intervalIntegral.integral_mul_const, integral_id]; field_simp; ring)
      ((by fun_prop : Continuous fun x : ℝ => x ^ 2 * (1 / (b - a))).integrableOn_Ioc)
      (e := (a ^ 2 + a * b + b ^ 2) / 3)
      (by rw [← intervalIntegral.integral_of_le hab.le, intervalIntegral.integral_mul_const, integral_pow]; field_simp; push_cast; ring)
    rwa [show (a ^ 2 + a * b + b ^ 2) / 3 - ((a + b) / 2) ^ 2 = (b - a) ^ 2 / 12 by ring] at this
  · rintro ⟨a, b⟩ hab -
    simp only at hab ⊢
    have : √(3 * ((b - a) ^ 2 / 12)) = (b - a) / 2 := by
      rw [show 3 * ((b - a) ^ 2 / 12) = ((b - a) / 2) ^ 2 by ring, sqrt_sq (by linarith)]
    rw [this]
    refine ⟨trivial, ?_⟩
    ext <;> · simp only; ring
  · intro m v hv _
    have h := sqrt_pos.2 (by positivity : 0 < 3 * v)
    refine ⟨by simp only; linarith, by simp only; ring, ?_⟩
    simp only
    rw [show (m + √(3 * v) - (m - √(3 * v))) ^ 2 = 4 * √(3 * v) ^ 2 by ring, sq_sqrt (by positivity)]; ring

/-! ## The Beta -/

lemma beta_int {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    IntegrableOn (fun x : ℝ => x ^ (a - 1) * (1 - x) ^ (b - 1)) (Ioo 0 1) ∧
      ∫ x in Ioo (0 : ℝ) 1, x ^ (a - 1) * (1 - x) ^ (b - 1) = beta a b := by
  have hc := Complex.betaIntegral_convergent (u := (a : ℂ)) (v := (b : ℂ)) (by simpa using ha) (by simpa using hb)
  have ec : ∀ x ∈ Ioo (0 : ℝ) 1, (x : ℂ) ^ ((a : ℂ) - 1) * (1 - (x : ℂ)) ^ ((b : ℂ) - 1) =
      ((x ^ (a - 1) * (1 - x) ^ (b - 1) : ℝ) : ℂ) := fun x hx => by
    rw [Complex.ofReal_mul, Complex.ofReal_cpow hx.1.le, Complex.ofReal_cpow (by linarith [hx.2])]
    push_cast; rfl
  constructor
  · rw [intervalIntegrable_iff_integrableOn_Ioo_of_le zero_le_one] at hc
    exact ((integrableOn_congr_fun ec measurableSet_Ioo).1 hc).re
  · rw [beta_eq_betaIntegralReal a b ha hb, Complex.betaIntegral, intervalIntegral.integral_of_le zero_le_one, integral_Ioc_eq_integral_Ioo,
      setIntegral_congr_fun measurableSet_Ioo ec, integral_complex_ofReal, Complex.ofReal_re]

lemma beta_up {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : beta (a + 1) b = a / (a + b) * beta a b := by
  have := Gamma_pos_of_pos (add_pos ha hb)
  rw [beta, beta, Gamma_add_one ha.ne', show a + 1 + b = (a + b) + 1 by ring, Gamma_add_one (by positivity)]
  field_simp

/-- The density of a Beta. -/
noncomputable def betaDf (a b x : ℝ) : ℝ := x ^ (a - 1) * (1 - x) ^ (b - 1) / beta a b

lemma beta_moments {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    Moments (dens (Ioo 0 1) (betaDf a b)) (a / (a + b)) (a / (a + b) * (1 - a / (a + b)) / (a + b + 1)) := by
  have hB := beta_pos ha hb
  have e0 : ∀ x, betaDf a b x = 1 / beta a b * (x ^ (a - 1) * (1 - x) ^ (b - 1)) := fun x => by unfold betaDf; ring
  have e1 : ∀ x ∈ Ioo (0 : ℝ) 1, x * betaDf a b x = 1 / beta a b * (x ^ (a + 1 - 1) * (1 - x) ^ (b - 1)) := fun x hx => by
    rw [e0, show a + 1 - 1 = (a - 1) + 1 by ring, rpow_add_one hx.1.ne']; ring
  have e2 : ∀ x ∈ Ioo (0 : ℝ) 1, x ^ 2 * betaDf a b x = 1 / beta a b * (x ^ (a + 1 + 1 - 1) * (1 - x) ^ (b - 1)) := fun x hx => by
    rw [e0, show a + 1 + 1 - 1 = (a - 1) + 1 + 1 by ring, rpow_add_one hx.1.ne', rpow_add_one hx.1.ne']; ring
  have i0 := beta_int ha hb
  have i1 := beta_int (by linarith : 0 < a + 1) hb
  have i2 := beta_int (by linarith : 0 < a + 1 + 1) hb
  have := moments_dens (s := Ioo 0 1) (f := betaDf a b) measurableSet_Ioo (by unfold betaDf; fun_prop)
    (fun x hx => by
      have := hx.1; have : 0 < 1 - x := by linarith [hx.2]
      unfold betaDf; positivity)
    (by rw [show betaDf a b = _ from funext e0]; exact i0.1.const_mul _) (by simp only [e0]; rw [integral_const_mul, i0.2]; field_simp)
    (m := a / (a + b))
    (by rw [setIntegral_congr_fun measurableSet_Ioo e1, integral_const_mul, i1.2, beta_up ha hb]; field_simp)
    ((integrableOn_congr_fun e2 measurableSet_Ioo).2 (i2.1.const_mul _))
    (e := (a + 1) / (a + 1 + b) * (a / (a + b)))
    (by rw [setIntegral_congr_fun measurableSet_Ioo e2, integral_const_mul, i2.2, beta_up (by linarith) hb, beta_up ha hb]; field_simp)
  have h1 : a + b ≠ 0 := by positivity
  have h2 : a + 1 + b ≠ 0 := by positivity
  have h3 : a + b + 1 ≠ 0 := by positivity
  rwa [show (a + 1) / (a + 1 + b) * (a / (a + b)) - (a / (a + b)) ^ 2 = a / (a + b) * (1 - a / (a + b)) / (a + b + 1) by
    rw [show a + 1 + b = a + b + 1 by ring]; field_simp; ring] at this

/-- **Theorem 7** of direct_moments_and_spacings.rst for the Beta. -/
theorem beta_one_member : OneMember (fun t : ℝ × ℝ => dens (Ioo 0 1) (betaDf t.1 t.2)) (fun t => 0 < t.1 ∧ 0 < t.2)
    (fun m v => 0 < m ∧ m < 1 ∧ v < m * (1 - m)) (fun m v => (m * (m * (1 - m) / v - 1), (1 - m) * (m * (1 - m) / v - 1))) := by
  refine one_member (fun t => t.1 / (t.1 + t.2)) (fun t => t.1 / (t.1 + t.2) * (1 - t.1 / (t.1 + t.2)) / (t.1 + t.2 + 1))
    (fun t ht => beta_moments ht.1 ht.2) ?_ ?_
  · rintro ⟨a, b⟩ ⟨ha, hb⟩ -
    simp only at ha hb ⊢
    have hT : 0 < a + b := by positivity
    have m0 : 0 < a / (a + b) := by positivity
    have m1 : a / (a + b) < 1 := (div_lt_one hT).2 (by linarith)
    have hM : 0 < a / (a + b) * (1 - a / (a + b)) := mul_pos m0 (sub_pos.2 m1)
    refine ⟨⟨m0, m1, div_lt_self hM (by linarith)⟩, ?_⟩
    rw [div_div_cancel₀ hM.ne', add_sub_cancel_right]
    ext
    · simp only; field_simp
    · simp only; field_simp; ring
  · rintro m v hv ⟨m0, m1, h⟩
    have hT : 0 < m * (1 - m) / v - 1 := by rw [sub_pos, one_lt_div hv]; exact h
    have h1 : 0 < 1 - m := by linarith
    have e : m * (m * (1 - m) / v - 1) + (1 - m) * (m * (1 - m) / v - 1) = m * (1 - m) / v - 1 := by ring
    simp only [e]
    have e2 : m * (m * (1 - m) / v - 1) / (m * (1 - m) / v - 1) = m := by field_simp
    refine ⟨⟨by positivity, by positivity⟩, e2, ?_⟩
    rw [e2, sub_add_cancel]; field_simp

end Surpyval.DirectMomentsOthers

#print axioms Surpyval.DirectMomentsOthers.gamma_one_member
#print axioms Surpyval.DirectMomentsOthers.exponential_one_member
#print axioms Surpyval.DirectMomentsOthers.rayleigh_one_member
#print axioms Surpyval.DirectMomentsOthers.uniform_one_member
#print axioms Surpyval.DirectMomentsOthers.beta_one_member
