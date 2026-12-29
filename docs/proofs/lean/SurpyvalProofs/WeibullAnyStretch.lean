import SurpyvalProofs.WeibullAnyNumbers
import SurpyvalProofs.SmallShapes

/-!
# The mean, the variance and the third central moment of a stretch: Lemma 1

`docs/proofs/weibull_direct_any.rst`, Lemma 1. A stretch goes from the age `p ≥ 0` to the age `q > p`; `t` is the log of the age, with the weight `e^(b t)`. `hazSize`, `ageMean` and `ageVar` are those of `CeilingRows.lean`, and
`ageThird` is the third central moment.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.WeibullAnyStretch

/-- `K_S`. -/
noncomputable def ageThird (p q b : ℝ) : ℝ :=
  -(2 / b ^ 3) + q ^ b * p ^ b * (log q - log p) ^ 3 * (q ^ b + p ^ b) / (q ^ b - p ^ b) ^ 3

open Classical in
/-- The stretch in log ages; from minus infinity on for `p = 0`. -/
noncomputable def logs (p q : ℝ) : Set ℝ := if 0 < p then Ioc (log p) (log q) else Iic (log q)

variable {p q b : ℝ}

lemma hasDeriv_ageVar (hp : 0 ≤ p) (hpq : p < q) (hb : 0 < b) : HasDerivAt (ageVar p q) (ageThird p q b) b := by
  have g := (power_gap hp hpq hb).ne'
  have hq := hasDeriv_power (hp.trans hpq.le) hb
  have hp' := hasDeriv_power hp hb
  have h := (((hasDerivAt_const b (1 : ℝ)).div (hasDerivAt_pow 2 b) (by positivity)).sub (((hq.mul hp').mul_const ((log q - log p) ^ 2)).div ((hq.sub hp').pow 2) (pow_ne_zero 2 g)))
  refine (h.congr_of_eventuallyEq (Eventually.of_forall fun x => rfl)).congr_deriv ?_
  unfold ageThird
  simp only [Pi.sub_apply, Pi.mul_apply, Pi.pow_apply]
  field_simp
  ring

/-! ## The integrals -/

/-- The integral of `t ^ j e^(b t)` over the stretch. -/
noncomputable def mo (p q : ℝ) (j : ℕ) (b : ℝ) : ℝ := ∫ t in logs p q, t ^ j * exp (b * t)

lemma logs_int (p q : ℝ) (hb : 0 < b) : IntegrableOn (fun t => exp (b * t)) (logs p q) := by
  unfold logs; split
  · exact ((by fun_prop : Continuous fun t => exp (b * t)).integrableOn_Icc).mono_set Ioc_subset_Icc_self
  · exact integrableOn_exp_mul_Iic hb _

lemma inside (p q : ℝ) (hb : 0 < b) : b ∈ interior (integrableExpSet (id : ℝ → ℝ) (volume.restrict (logs p q))) :=
  mem_interior.mpr ⟨Ioi 0, fun t ht => by have := logs_int p q (show 0 < t from ht); simpa [integrableExpSet, IntegrableOn] using this, isOpen_Ioi, hb⟩

lemma mo_int (p q : ℝ) (hb : 0 < b) (j : ℕ) : IntegrableOn (fun t => t ^ j * exp (b * t)) (logs p q) := by
  have := integrable_pow_mul_exp_of_mem_interior_integrableExpSet (inside p q hb) j
  simpa [IntegrableOn] using this

lemma mo_deriv (p q : ℝ) (hb : 0 < b) (j : ℕ) : HasDerivAt (mo p q j) (mo p q (j + 1) b) b := by
  have := hasDerivAt_integral_pow_mul_exp_real (inside p q hb) j
  exact this

lemma mo_zero (hp : 0 ≤ p) (hpq : p < q) (hb : 0 < b) : mo p q 0 b = hazSize p q b := by
  have hq := hp.trans_lt hpq
  have pw : ∀ x : ℝ, 0 < x → exp (b * log x) = x ^ b := fun x hx => by rw [rpow_def_of_pos hx, mul_comm]
  simp only [mo, pow_zero, one_mul]
  unfold logs hazSize; split
  · rename_i h0
    have d : ∀ t ∈ uIcc (log p) (log q), HasDerivAt (fun t => exp (b * t) / b) (exp (b * t)) t := fun t _ => by
      refine ((((hasDerivAt_id t).const_mul b).exp).div_const b).congr_deriv ?_
      simp only [id]; field_simp
    rw [← intervalIntegral.integral_of_le (log_le_log h0 hpq.le), intervalIntegral.integral_eq_sub_of_hasDerivAt d ((by fun_prop : Continuous fun t => exp (b * t)).intervalIntegrable _ _), pw q hq, pw p h0]
    ring
  · rename_i h0
    have : p = 0 := le_antisymm (not_lt.mp h0) hp
    rw [integral_exp_mul_Iic hb, pw q hq, this, zero_rpow hb.ne', sub_zero]

/-- The first three, by the mean, the variance and `ageThird`. -/
lemma mo_three (hp : 0 ≤ p) (hpq : p < q) (hb : 0 < b) : mo p q 1 b = hazSize p q b * ageMean p q b ∧ mo p q 2 b = hazSize p q b * (ageMean p q b ^ 2 + ageVar p q b) ∧
    mo p q 3 b = hazSize p q b * (ageMean p q b ^ 3 + 3 * ageMean p q b * ageVar p q b + ageThird p q b) := by
  have ev : ∀ {b : ℝ}, 0 < b → ∀ᶠ x in 𝓝 b, 0 < x := fun h => lt_mem_nhds h
  have m1 : ∀ {b : ℝ}, 0 < b → mo p q 1 b = hazSize p q b * ageMean p q b := fun {b} hb =>
    (mo_deriv p q hb 0).unique ((hasDeriv_hazSize hp hpq hb).congr_of_eventuallyEq ((ev hb).mono fun x hx => mo_zero hp hpq hx))
  have m2 : ∀ {b : ℝ}, 0 < b → mo p q 2 b = hazSize p q b * (ageMean p q b ^ 2 + ageVar p q b) := fun {b} hb =>
    (mo_deriv p q hb 1).unique ((((hasDeriv_hazSize hp hpq hb).mul (hasDeriv_ageMean hp hpq hb)).congr_of_eventuallyEq ((ev hb).mono fun x hx => m1 hx)).congr_deriv (by ring))
  have m3 := (mo_deriv p q hb 2).unique (((hasDeriv_hazSize hp hpq hb).mul (((hasDeriv_ageMean hp hpq hb).pow 2).add (hasDeriv_ageVar hp hpq hb))).congr_of_eventuallyEq ((ev hb).mono fun x hx => m2 hx))
  refine ⟨m1 hb, m2 hb, m3.trans ?_⟩
  simp only [Pi.add_apply, Pi.pow_apply]; push_cast; ring

/-- The central moments. -/
lemma central (hp : 0 ≤ p) (hpq : p < q) (hb : 0 < b) : ∫ t in logs p q, (t - ageMean p q b) ^ 2 * exp (b * t) = hazSize p q b * ageVar p q b ∧
    ∫ t in logs p q, (t - ageMean p q b) ^ 3 * exp (b * t) = hazSize p q b * ageThird p q b := by
  obtain ⟨m1, m2, m3⟩ := mo_three hp hpq hb
  have m0 := mo_zero hp hpq hb
  set m := ageMean p q b
  have i := mo_int p q hb
  constructor
  · have e : ∀ t, (t - m) ^ 2 * exp (b * t) = t ^ 2 * exp (b * t) - 2 * m * (t ^ 1 * exp (b * t)) + m ^ 2 * (t ^ 0 * exp (b * t)) := fun t => by ring
    have := integral_add (((i 2).sub ((i 1).const_mul (2 * m)))) ((i 0).const_mul (m ^ 2))
    simp only [e]
    refine this.trans ?_
    have s := integral_sub (i 2) ((i 1).const_mul (2 * m))
    simp only [Pi.sub_apply] at s ⊢
    rw [s, integral_const_mul, integral_const_mul]
    change mo p q 2 b - 2 * m * mo p q 1 b + m ^ 2 * mo p q 0 b = _
    rw [m0, m1, m2]; ring
  · have e : ∀ t, (t - m) ^ 3 * exp (b * t) = (t ^ 3 * exp (b * t) - 3 * m * (t ^ 2 * exp (b * t))) + (3 * m ^ 2 * (t ^ 1 * exp (b * t)) - m ^ 3 * (t ^ 0 * exp (b * t))) := fun t => by ring
    have := integral_add (((i 3).sub ((i 2).const_mul (3 * m)))) (((i 1).const_mul (3 * m ^ 2)).sub ((i 0).const_mul (m ^ 3)))
    simp only [e]
    refine this.trans ?_
    have s := integral_sub (i 3) ((i 2).const_mul (3 * m))
    have s' := integral_sub ((i 1).const_mul (3 * m ^ 2)) ((i 0).const_mul (m ^ 3))
    simp only [Pi.sub_apply] at s s' ⊢
    rw [s, s', integral_const_mul, integral_const_mul, integral_const_mul]
    change mo p q 3 b - 3 * m * mo p q 2 b + (3 * m ^ 2 * mo p q 1 b - m ^ 3 * mo p q 0 b) = _
    rw [m0, m1, m2, m3]; ring

/-! ## The bounds -/

lemma third_nonpos (hp : 0 ≤ p) (hpq : p < q) (hb : 0 < b) : ageThird p q b ≤ 0 := by
  have anti : AntitoneOn (ageVar p q) (Ioi 0) := fun x hx y _ h => ageVar_anti hp hpq hx h
  have := anti.derivWithin_nonpos (x := b)
  rwa [((hasDeriv_ageVar hp hpq hb).hasDerivWithinAt).derivWithin (isOpen_Ioi.uniqueDiffWithinAt (show b ∈ Ioi (0 : ℝ) from hb))] at this

lemma third_by_shape (hp : 0 ≤ p) (hpq : p < q) (hb : 0 < b) : |ageThird p q b| ≤ 2 / b * ageVar p q b := by
  rw [abs_of_nonpos (third_nonpos hp hpq hb)]
  -- `b ^ 2 V` rises
  have mono : MonotoneOn (fun x => x ^ 2 * ageVar p q x) (Ioi 0) := fun x hx y hy h => by
    have hx : 0 < x := hx
    have hy : 0 < y := hy
    rcases hp.eq_or_lt with rfl | h0
    · simp only [ageVar_start hx, ageVar_start hy]; rw [mul_one_div_cancel (by positivity), mul_one_div_cancel (by positivity)]
    · have w : 0 < log q - log p := sub_pos.mpr (log_lt_log h0 hpq)
      have e : ∀ {x : ℝ}, 0 < x → x ^ 2 * ageVar p q x = chiOf (x * (log q - log p)) := fun {x} hx => by rw [ageVar_eq h0 hpq hx]; field_simp
      simp only [e hx, e hy]
      exact chiOf_mono (mul_pos hx w) (mul_le_mul_of_nonneg_right h w.le)
  have d := ((hasDerivAt_pow 2 b).mul (hasDeriv_ageVar hp hpq hb))
  have := mono.derivWithin_nonneg (x := b)
  rw [show derivWithin (fun x => x ^ 2 * ageVar p q x) (Ioi 0) b = _ from (d.hasDerivWithinAt).derivWithin (isOpen_Ioi.uniqueDiffWithinAt (show b ∈ Ioi (0 : ℝ) from hb))] at this
  have e : ((2 : ℕ) : ℝ) * b ^ (2 - 1) * ageVar p q b + b ^ 2 * ageThird p q b = b ^ 2 * (2 / b * ageVar p q b + ageThird p q b) := by field_simp; norm_num; ring
  rw [e] at this
  have := (mul_nonneg_iff_of_pos_left (pow_pos hb 2)).mp this
  linarith

lemma third_by_length (hp : 0 < p) (hpq : p < q) (hb : 0 < b) : |ageThird p q b| ≤ (log q - log p) * ageVar p q b := by
  obtain ⟨c2, c3⟩ := central hp.le hpq hb
  have H := hazSize_pos hp.le hpq hb
  obtain ⟨m1, -, m2⟩ := ageMean_in (b := b) hb hp.le hpq
  set m := ageMean p q b
  have key : |hazSize p q b * ageThird p q b| ≤ (log q - log p) * (hazSize p q b * ageVar p q b) := by
    rw [← c2, ← c3, ← integral_const_mul]
    have meas : MeasurableSet (logs p q) := by unfold logs; rw [ite_eq_left hp]; exact measurableSet_Ioc
    have i2 : IntegrableOn (fun t => (t - m) ^ 2 * exp (b * t)) (logs p q) := by
      have e : ∀ t, (t - m) ^ 2 * exp (b * t) = t ^ 2 * exp (b * t) - 2 * m * (t ^ 1 * exp (b * t)) + m ^ 2 * (t ^ 0 * exp (b * t)) := fun t => by ring
      simp only [e]
      exact ((mo_int p q hb 2).sub ((mo_int p q hb 1).const_mul (2 * m))).add ((mo_int p q hb 0).const_mul (m ^ 2))
    rw [← norm_eq_abs]
    refine norm_integral_le_of_norm_le (i2.const_mul (log q - log p)) (ae_restrict_of_forall_mem meas fun t ht => ?_)
    have ht' : t ∈ Ioc (log p) (log q) := by unfold logs at ht; rwa [ite_eq_left hp] at ht
    have m2 := m2 hp
    have far : |t - m| ≤ log q - log p := abs_le.mpr ⟨by linarith [ht'.1], by linarith [ht'.2]⟩
    have : ‖(t - m) ^ 3 * exp (b * t)‖ = |t - m| * ((t - m) ^ 2 * exp (b * t)) := by
      rw [norm_mul, norm_eq_abs, norm_eq_abs, abs_of_pos (exp_pos _), abs_pow, pow_succ, sq_abs]; ring
    rw [this]
    exact mul_le_mul_of_nonneg_right far (by positivity)
  rw [abs_mul, abs_of_pos H] at key
  exact le_of_mul_le_mul_left (key.trans (le_of_eq (by ring))) H

/-- **Lemma 1** of weibull_direct_any.rst. `m`, `V` and `K` are the mean, the variance and the third central moment of the log age in the stretch under the weight `e^(b t)`, `hazSize` its whole weight. `V` falls as `b > 0` rises, its slope is `K`, and
`|K| ≤ (2 / b) V`, and `|K| ≤ τ V` for a stretch of the length `τ`. -/
theorem weibullAny_stretch (hp : 0 ≤ p) (hpq : p < q) (hb : 0 < b) :
    (∫ t in logs p q, exp (b * t) = hazSize p q b ∧ ∫ t in logs p q, t * exp (b * t) = hazSize p q b * ageMean p q b ∧ ∫ t in logs p q, (t - ageMean p q b) ^ 2 * exp (b * t) = hazSize p q b * ageVar p q b ∧
      ∫ t in logs p q, (t - ageMean p q b) ^ 3 * exp (b * t) = hazSize p q b * ageThird p q b) ∧
    AntitoneOn (ageVar p q) (Ioi 0) ∧ HasDerivAt (ageVar p q) (ageThird p q b) b ∧ |ageThird p q b| ≤ 2 / b * ageVar p q b ∧ (0 < p → |ageThird p q b| ≤ (log q - log p) * ageVar p q b) := by
  refine ⟨⟨by simpa [mo] using mo_zero hp hpq hb, by simpa [mo] using (mo_three hp hpq hb).1, central hp hpq hb⟩, fun x hx y _ h => ageVar_anti hp hpq hx h, hasDeriv_ageVar hp hpq hb, third_by_shape hp hpq hb,
    fun h0 => third_by_length h0 hpq hb⟩

end Surpyval.WeibullAnyStretch

#print axioms Surpyval.WeibullAnyStretch.weibullAny_stretch
