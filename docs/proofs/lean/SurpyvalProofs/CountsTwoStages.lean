import SurpyvalProofs.CountsStagesExist

/-!
# One stage, and two

The formulas of `docs/proofs/counts.rst` before Theorem 11, from the definitions of `CountsStages.lean`

* `failBy_cons`: the chance to have failed, by the time that the first stage takes.
* `one_failBy`, `one_density`: one stage is an Exponential.
* `two_failBy`, `two_density`: two stages with the rates `u (1 + c)` and `u (1 - c)`, `-1 < c < 1`. `swell c z` is `sinh (c z) / c`, and `z` at `c = 0`. Any two rates are of this form.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CountsTwoStages

open CountsStages CountsStagesExist

variable {k : ℕ}

/-- The chance to have failed by `x`, by the time that the first stage takes. -/
lemma failBy_cons (a : ℝ) (m : Fin k → ℝ) {x : ℝ} (hx : 0 < x) : failBy (Fin.cons a m : Fin (k + 1) → ℝ) x = ∫ t in Ioi (0:ℝ), exp (-t) * ∫ e in {e | life m e ≤ x - a * t}, exp (-total e) ∂standard k := by
  rw [failBy, ite_eq_left hx]
  have hp := measurePreserving_piFinSuccAbove (fun _ : Fin (k + 1) => (volume.restrict (Ioi (0:ℝ)))) 0
  have hi : Integrable (fun q : ℝ × (Fin k → ℝ) => {q : ℝ × (Fin k → ℝ) | a * q.1 + life m q.2 ≤ x}.indicator (fun q => exp (-q.1) * exp (-total q.2)) q) ((volume.restrict (Ioi 0)).prod (standard k)) := by
    refine Integrable.indicator ?_ ((isClosed_le (by fun_prop) continuous_const).measurableSet)
    have h1 := one_integrable one_pos
    simp only [one_mul] at h1
    exact h1.mul_prod plain_integrable
  rw [← integral_indicator (measurable_by _ x)]
  have h1 : ∫ e, {e | life (Fin.cons a m : Fin (k + 1) → ℝ) e ≤ x}.indicator (fun e => exp (-total e)) e ∂standard (k + 1) =
      ∫ q : ℝ × (Fin k → ℝ), {q : ℝ × (Fin k → ℝ) | a * q.1 + life m q.2 ≤ x}.indicator (fun q => exp (-q.1) * exp (-total q.2)) q ∂((volume.restrict (Ioi 0)).prod (standard k)) := by
    rw [standard, standard, ← hp.integral_comp' (g := fun q : ℝ × (Fin k → ℝ) => {q : ℝ × (Fin k → ℝ) | a * q.1 + life m q.2 ≤ x}.indicator (fun q => exp (-q.1) * exp (-total q.2)) q)]
    refine integral_congr_ae (ae_of_all _ fun e => ?_)
    have e1 : life (Fin.cons a m : Fin (k + 1) → ℝ) e = a * e 0 + life m (Fin.removeNth 0 e) := by unfold life; rw [Fin.sum_univ_succ]; simp [Fin.removeNth]
    have e2 : total e = e 0 + total (Fin.removeNth 0 e) := by unfold total; rw [Fin.sum_univ_succ]; simp [Fin.removeNth]
    show _ = {q : ℝ × (Fin k → ℝ) | a * q.1 + life m q.2 ≤ x}.indicator (fun q => exp (-q.1) * exp (-total q.2)) (e 0, Fin.removeNth 0 e)
    simp only [indicator, mem_ofPred_eq, e1, e2, neg_add, exp_add]
  rw [h1, integral_prod _ hi]
  refine integral_congr_ae (ae_of_all _ fun t => ?_)
  simp only
  rw [← integral_const_mul, ← integral_indicator (measurable_by _ _)]
  congr 1; ext e
  simp only [indicator, mem_ofPred_eq, le_sub_iff_add_le']

lemma none_chance (m : Fin 0 → ℝ) (y : ℝ) : ∫ e in {e | life m e ≤ y}, exp (-total e) ∂standard 0 = if 0 ≤ y then 1 else 0 := by
  have h : ∀ e, life m e = 0 := fun e => by simp [life]
  simp only [h]
  split_ifs with hy
  · simp only [hy]; simpa using standard_one (k := 0)
  · simp [hy]

/-- One stage: the Exponential. -/
theorem one_failBy {r : ℝ} (hr : 0 < r) {m : Fin 0 → ℝ} {x : ℝ} (hx : 0 < x) : failBy (Fin.cons r⁻¹ m : Fin 1 → ℝ) x = 1 - exp (-(r * x)) := by
  rw [failBy_cons _ _ hx]
  have hrx : 0 ≤ r * x := by positivity
  have e : ∀ t : ℝ, exp (-t) * ∫ e in {e | life m e ≤ x - r⁻¹ * t}, exp (-total e) ∂standard 0 = (Iic (r * x)).indicator (fun t => exp (-t)) t := fun t => by
    rw [none_chance]
    have : 0 ≤ x - r⁻¹ * t ↔ t ≤ r * x := by rw [sub_nonneg, inv_mul_le_iff₀ hr]
    simp only [indicator, mem_Iic, this]; split_ifs <;> simp
  simp only [e]
  rw [setIntegral_indicator measurableSet_Iic, Ioi_inter_Iic, ← intervalIntegral.integral_of_le hrx, intervalIntegral.integral_comp_neg (fun t => exp t), integral_exp]
  simp

/-- `sinh (c z) / c`, and `z` at `c = 0`. -/
noncomputable def swell (c z : ℝ) : ℝ := if c = 0 then z else sinh (c * z) / c

lemma mul_swell (c z : ℝ) : c * swell c z = sinh (c * z) := by
  unfold swell; split_ifs with h
  · simp [h]
  · field_simp

lemma swell_deriv (c z : ℝ) : HasDerivAt (swell c) (cosh (c * z)) z := by
  unfold swell; split_ifs with h
  · have := hasDerivAt_id z
    rw [h, zero_mul, cosh_zero]; exact this
  · have := ((hasDerivAt_id z).const_mul c).sinh.div_const c
    exact this.congr_deriv (by simp only [id]; field_simp)

lemma swell_pos (c : ℝ) {z : ℝ} (hz : 0 < z) : 0 < swell c z := by
  have hd : ∀ z, HasDerivAt (swell c) (cosh (c * z)) z := swell_deriv c
  have h := strictMono_of_deriv_pos (f := swell c) fun z => by rw [(hd z).deriv]; exact cosh_pos _
  have h0 : swell c 0 = 0 := by unfold swell; split_ifs <;> simp
  rw [← h0]; exact h hz

/-- The rates `u (1 + c)` and `u (1 - c)`. -/
def pair (u c : ℝ) : Fin 2 → ℝ := ![u * (1 + c), u * (1 - c)]

lemma pair_mem {u c : ℝ} (hu : 0 < u) (h0 : -1 < c) (h1 : c < 1) : pair u c ∈ Rates 2 := by
  intro i; fin_cases i
  · exact mul_pos hu (by linarith)
  · exact mul_pos hu (by linarith)

/-- The page's `S(x)`: the chance that two stages outlive `x`, with `z = u x`. -/
noncomputable def outlive (c z : ℝ) : ℝ := exp (-z) * (cosh (c * z) + swell c z)

/-- The slope of the page's `S(x)`. -/
lemma outlive_deriv (c z : ℝ) : HasDerivAt (outlive c) (-((1 - c ^ 2) * exp (-z) * swell c z)) z := by
  have h := ((hasDerivAt_neg z).exp).mul ((((hasDerivAt_id z).const_mul c).cosh).add (swell_deriv c z))
  refine h.congr_deriv ?_
  simp only [id, Pi.add_apply, mul_one]
  have := mul_swell c z
  linear_combination (-(c * exp (-z))) * this

/-- Two stages: the chance to have failed is `1 - S(x)`. -/
theorem two_failBy {u c : ℝ} (hu : 0 < u) (h0 : -1 < c) (h1 : c < 1) {x : ℝ} (hx : 0 < x) : failBy (fun i => (pair u c i)⁻¹) x = 1 - outlive c (u * x) := by
  set a := u * (1 + c) with ha
  set b := u * (1 - c) with hb
  have a0 : 0 < a := mul_pos hu (by linarith)
  have b0 : 0 < b := mul_pos hu (by linarith)
  have e0 : (fun i => (pair u c i)⁻¹) = (Fin.cons a⁻¹ (Fin.cons b⁻¹ Fin.elim0) : Fin 2 → ℝ) := by
    ext i; fin_cases i <;> rfl
  rw [e0, failBy_cons _ _ hx]
  have hax : 0 ≤ a * x := by positivity
  have e : ∀ t : ℝ, exp (-t) * ∫ e in {e | life (Fin.cons b⁻¹ Fin.elim0 : Fin 1 → ℝ) e ≤ x - a⁻¹ * t}, exp (-total e) ∂standard 1 = (Iio (a * x)).indicator (fun t => exp (-t) * (1 - exp (-(b * (x - a⁻¹ * t))))) t := fun t => by
    have ht : 0 < x - a⁻¹ * t ↔ t < a * x := by rw [sub_pos, inv_mul_lt_iff₀ a0]
    by_cases h : t < a * x
    · have := one_failBy b0 (m := Fin.elim0) (ht.2 h)
      rw [failBy, ite_eq_left (ht.2 h)] at this
      rw [indicator_of_mem (show t ∈ Iio (a * x) from h), ← this]
    · rw [indicator_of_notMem (show t ∉ Iio (a * x) from h)]
      have hle : x - a⁻¹ * t ≤ 0 := not_lt.1 fun h' => h (ht.1 h')
      have : ∫ e in {e | life (Fin.cons b⁻¹ Fin.elim0 : Fin 1 → ℝ) e ≤ x - a⁻¹ * t}, exp (-total e) ∂standard 1 = 0 := by
        refine setIntegral_measure_zero _ (measure_mono_null (fun e he => ?_) (ae_iff.1 (ae_pos (k := 1))))
        have he : life (Fin.cons b⁻¹ Fin.elim0 : Fin 1 → ℝ) e ≤ x - a⁻¹ * t := he
        have e3 : life (Fin.cons b⁻¹ Fin.elim0 : Fin 1 → ℝ) e = b⁻¹ * e 0 := by simp [life]
        rw [e3] at he
        intro hall
        have := mul_pos (inv_pos.2 b0) (hall 0)
        linarith
      rw [this, mul_zero]
  simp only [e]
  rw [setIntegral_indicator measurableSet_Iio, Ioi_inter_Iio, ← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le hax]
  -- the slope of this in `t` is the function under the integral
  have hd : ∀ t : ℝ, HasDerivAt (fun t => -exp (-t) - (1 + c) * exp (-(b * x)) * (exp (-(c * (u * (a⁻¹ * t)))) * swell c (u * (a⁻¹ * t)))) (exp (-t) * (1 - exp (-(b * (x - a⁻¹ * t))))) t := by
    intro t
    have d0 : HasDerivAt (fun t : ℝ => u * (a⁻¹ * t)) (u * a⁻¹) t := by simpa using ((hasDerivAt_id t).const_mul a⁻¹).const_mul u
    have d1 := (d0.const_mul c).neg.exp
    have d2 := (swell_deriv c (u * (a⁻¹ * t))).comp t d0
    have d3 := (((hasDerivAt_neg t).exp).neg).sub ((d1.mul d2).const_mul ((1 + c) * exp (-(b * x))))
    refine d3.congr_deriv ?_
    set w := u * (a⁻¹ * t) with hw
    have m := mul_swell c w
    have g : exp (-t) * exp (-(b * (x - a⁻¹ * t))) = exp (-(b * x)) * (exp (-(c * w)) * exp (-(c * w))) := by
      rw [← exp_add, ← exp_add, ← exp_add]; congr 1
      rw [hw, ha, hb]; have : 1 + c ≠ 0 := by linarith
      field_simp; ring
    have g2 : cosh (c * w) - sinh (c * w) = exp (-(c * w)) := cosh_sub_sinh _
    have g3 : (1 + c) * (u * a⁻¹) = 1 := by rw [ha]; have : 1 + c ≠ 0 := by linarith
                                            field_simp
    simp only [Function.comp, Pi.neg_apply]
    rw [mul_sub, g, mul_one, ← g2]
    linear_combination (-(exp (-(b * x)) * (cosh (c * w) - sinh (c * w)) ^ 2)) * g3 + (exp (-(b * x)) * (cosh (c * w) - sinh (c * w)) * ((1 + c) * (u * a⁻¹))) * m
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hd t) ((by fun_prop : Continuous _).intervalIntegrable _ _)]
  have s0 : swell c 0 = 0 := by unfold swell; split_ifs <;> simp
  rw [mul_zero, mul_zero, s0, inv_mul_cancel_left₀ a0.ne', outlive]
  have m := mul_swell c (u * x)
  have g1 : exp (-(a * x)) = exp (-(u * x)) * exp (-(c * (u * x))) := by rw [← exp_add]; congr 1; rw [ha]; ring
  have g2 : exp (-(b * x)) * exp (-(c * (u * x))) = exp (-(u * x)) := by rw [← exp_add]; congr 1; rw [hb]; ring
  have g3 : cosh (c * (u * x)) - sinh (c * (u * x)) = exp (-(c * (u * x))) := cosh_sub_sinh _
  rw [g1, ← g3]
  simp only [neg_zero, exp_zero]
  linear_combination (-(1 + c) * swell c (u * x)) * g2 - exp (-(u * x)) * m - (1 + c) * exp (-(b * x)) * swell c (u * x) * g3

/-- Two stages: the page's density. -/
theorem two_density {u c : ℝ} (hu : 0 < u) (h0 : -1 < c) (h1 : c < 1) {x : ℝ} (hx : 0 < x) : density (fun i => (pair u c i)⁻¹) x = u * (1 - c ^ 2) * exp (-(u * x)) * swell c (u * x) := by
  have d := failBy_deriv (fun i => (pair u c i)⁻¹) hx
  have d2 := ((outlive_deriv c (u * x)).comp x ((hasDerivAt_id x).const_mul u)).const_sub 1
  refine (d.congr_of_eventuallyEq ?_).unique (d2.congr_deriv (by ring))
  filter_upwards [lt_mem_nhds hx] with y hy
  exact (two_failBy hu h0 h1 hy).symm

theorem one_density {r : ℝ} (hr : 0 < r) {m : Fin 0 → ℝ} {x : ℝ} (hx : 0 < x) : density (Fin.cons r⁻¹ m : Fin 1 → ℝ) x = r * exp (-(r * x)) := by
  have d := failBy_deriv (Fin.cons r⁻¹ m : Fin 1 → ℝ) hx
  have d2 := (((hasDerivAt_id x).const_mul r).neg.exp).const_sub 1
  refine (d.congr_of_eventuallyEq ?_).unique (d2.congr_deriv (by simp only [id, Pi.neg_apply]; ring))
  filter_upwards [lt_mem_nhds hx] with y hy
  exact (one_failBy hr hy).symm

end Surpyval.CountsTwoStages

#print axioms Surpyval.CountsTwoStages.two_failBy
#print axioms Surpyval.CountsTwoStages.two_density
