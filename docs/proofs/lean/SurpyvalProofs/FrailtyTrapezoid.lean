import Mathlib

/-!
# The trapezoid rule on the line

For a function that is analytic in a strip about the line, the trapezoid rule with the step `h` is off by at
most `2 / (exp (2 π a / h) - 1)` times its integral along the edges of the strip (Trefethen and Weideman 2014,
Theorem 5.1). `docs/proofs/frailty.rst` uses it in Lemmas 4 and 5. By Poisson's summation formula the error is
the sum of the Fourier transform at the multiples of `1 / h`, and moving the line of each integral to an edge of
the strip bounds it.
-/

open MeasureTheory Real Set Filter Topology Complex
open scoped FourierTransform

namespace Surpyval.FrailtyTrapezoid

/-- `f` falls off exponentially along the strip `|Im z| ≤ a`. -/
def FallsOff (f : ℂ → ℂ) (a : ℝ) : Prop :=
  ∃ C c, 0 < c ∧ ∀ z : ℂ, |z.im| ≤ a → ‖f z‖ ≤ C * rexp (-(c * |z.re|))

lemma integrable_exp_abs {c : ℝ} (hc : 0 < c) : Integrable fun x : ℝ => rexp (-(c * |x|)) := by
  have h : ∫ x : ℝ, rexp (-|x|) = 2 := by
    rw [integral_comp_abs (f := fun x : ℝ => rexp (-x)), integral_exp_neg_Ioi_zero, mul_one]
  have h1 : Integrable fun x : ℝ => rexp (-|x|) := by
    by_contra hn
    rw [integral_undef hn] at h
    norm_num at h
  refine (h1.comp_mul_left' hc.ne').congr (ae_of_all _ fun x => ?_)
  simp only [abs_mul, abs_of_pos hc]

lemma line_integrable {f : ℂ → ℂ} {a b : ℝ} (hf : DifferentiableOn ℂ f {z | |z.im| ≤ a})
    (hd : FallsOff f a) (hb : |b| ≤ a) : Integrable fun x : ℝ => f (x + b * I) := by
  obtain ⟨C, c, hc, h⟩ := hd
  have hcont : Continuous fun x : ℝ => f (x + b * I) := by
    refine hf.continuousOn.comp_continuous (by fun_prop) fun x => ?_
    simpa using hb
  refine ((integrable_exp_abs hc).const_mul C).mono' hcont.aestronglyMeasurable (ae_of_all _ fun x => ?_)
  simpa using h (x + b * I) (by simpa using hb)

/-- The line of integration can be moved within the strip. -/
lemma shift {f : ℂ → ℂ} {a b : ℝ} (hf : DifferentiableOn ℂ f {z | |z.im| ≤ a})
    (hd : FallsOff f a) (hb : |b| ≤ a) : ∫ x : ℝ, f x = ∫ x : ℝ, f (x + b * I) := by
  have ha : 0 ≤ a := (abs_nonneg b).trans hb
  have i0 : Integrable fun x : ℝ => f (x + (0 : ℝ) * I) := line_integrable hf hd (by simpa using ha)
  have ib := line_integrable hf hd hb
  have t0 := intervalIntegral_tendsto_integral i0 tendsto_neg_atTop_atBot tendsto_id
  have tb := intervalIntegral_tendsto_integral ib tendsto_neg_atTop_atBot tendsto_id
  obtain ⟨C, c, hc, h⟩ := hd
  have hy : ∀ y ∈ uIcc 0 b, |y| ≤ a := by
    intro y hy
    refine le_trans ?_ hb
    have := abs_sub_left_of_mem_uIcc hy
    simpa using this
  -- the two short sides
  have side (s : ℝ → ℝ) (hs : ∀ T, |s T| = |T|) :
      Tendsto (fun T => ∫ y : ℝ in (0 : ℝ)..b, f (s T + y * I)) atTop (𝓝 0) := by
    have e0 : Tendsto (fun T : ℝ => C * rexp (-(c * |T|)) * |b - 0|) atTop (𝓝 0) := by
      have : Tendsto (fun T : ℝ => -(c * |T|)) atTop atBot :=
        tendsto_neg_atTop_atBot.comp ((tendsto_abs_atTop_atTop).const_mul_atTop hc)
      simpa using ((Real.tendsto_exp_atBot.comp this).const_mul C).mul_const |b - 0|
    refine squeeze_zero_norm (fun T => ?_) e0
    refine intervalIntegral.norm_integral_le_of_norm_le_const fun y hy' => ?_
    have := h (s T + y * I) (by simpa using hy y (uIoc_subset_uIcc hy'))
    simpa [hs] using this
  have rect (T : ℝ) : (∫ x : ℝ in (-T)..T, f (x + (0 : ℝ) * I)) - (∫ x : ℝ in (-T)..T, f (x + b * I)) =
      I • (∫ y : ℝ in (0 : ℝ)..b, f ((-T : ℝ) + y * I)) - I • (∫ y : ℝ in (0 : ℝ)..b, f ((T : ℝ) + y * I)) := by
    have := integral_boundary_rect_eq_zero_of_differentiableOn f ⟨-T, 0⟩ ⟨T, b⟩ (hf.mono fun z hz => ?_)
    · simp only at this
      linear_combination this
    · exact hy _ hz.2
  have l1 := t0.sub tb
  have l2 := ((side (fun T => -T) fun T => abs_neg T).const_smul I).sub ((side id fun T => rfl).const_smul I)
  have := tendsto_nhds_unique l1 (l2.congr fun T => (rect T).symm)
  simp only [smul_zero, sub_zero, sub_eq_zero] at this
  simpa using this

/-- The rule with the step 1. -/
lemma trapezoid_unit {f : ℂ → ℂ} {a M : ℝ} (ha : 0 < a) (hf : DifferentiableOn ℂ f {z | |z.im| ≤ a})
    (hd : FallsOff f a) (h1 : ∫ x : ℝ, ‖f (x + a * I)‖ ≤ M) (h2 : ∫ x : ℝ, ‖f (x - a * I)‖ ≤ M) :
    (Summable fun n : ℤ => f n) ∧
    ‖∑' n : ℤ, f n - ∫ x : ℝ, f x‖ ≤ 2 / (rexp (2 * π * a) - 1) * M := by
  have hM : 0 ≤ M := (integral_nonneg fun _ => norm_nonneg _).trans h1
  have hcont : Continuous fun x : ℝ => f x :=
    hf.continuousOn.comp_continuous (by fun_prop) fun x => by simp [ha.le]
  obtain ⟨C, c, hc, h⟩ := id hd
  -- the transform at a whole number
  have four (n : ℤ) : ‖𝓕 (fun x : ℝ => f x) n‖ ≤ M * rexp (-(2 * π * a)) ^ n.natAbs := by
    have move (b : ℝ) (hb : |b| = a) (hbn : b * n = -(a * |(n : ℝ)|)) (hm : ∫ x : ℝ, ‖f (x + b * I)‖ ≤ M) :
        ‖𝓕 (fun x : ℝ => f x) n‖ ≤ M * rexp (-(2 * π * a)) ^ n.natAbs := by
      set g : ℂ → ℂ := fun z => cexp (-(2 * π * n * I) * z) * f z
      have gn (z : ℂ) : ‖g z‖ = rexp (2 * π * (n * z.im)) * ‖f z‖ := by
        simp only [g, norm_mul, Complex.norm_exp]
        congr 2
        simp
        ring
      have gd : DifferentiableOn ℂ g {z | |z.im| ≤ a} := by
        refine DifferentiableOn.mul (Differentiable.differentiableOn ?_) hf
        fun_prop
      have gf : FallsOff g a := by
        refine ⟨rexp (2 * π * (|(n : ℝ)| * a)) * C, c, hc, fun z hz => ?_⟩
        rw [gn]
        have e3 : (n : ℝ) * z.im ≤ |(n : ℝ)| * a := (le_abs_self _).trans (by rw [abs_mul]; gcongr)
        have e4 := h z hz
        calc _ ≤ rexp (2 * π * (|(n : ℝ)| * a)) * (C * rexp (-(c * |z.re|))) := by gcongr
          _ = _ := by ring
      have e1 : 𝓕 (fun x : ℝ => f x) n = ∫ x : ℝ, g x := by
        rw [Real.fourier_real_eq_integral_exp_smul]
        refine integral_congr_ae (ae_of_all _ fun x => ?_)
        simp only [g, smul_eq_mul]
        congr 2
        push_cast
        ring
      rw [e1, shift gd gf hb.le]
      refine (norm_integral_le_integral_norm _).trans ?_
      have e2 : ∀ x : ℝ, ‖g (x + b * I)‖ = rexp (-(2 * π * a)) ^ n.natAbs * ‖f (x + b * I)‖ := by
        intro x
        rw [gn, ← Real.exp_nat_mul]
        congr 2
        have : ((n.natAbs : ℕ) : ℝ) = |(n : ℝ)| := by rw [← Int.cast_abs, Int.abs_eq_natAbs]; simp
        rw [this]
        have : (x + b * I : ℂ).im = b := by simp
        rw [this]
        linear_combination 2 * π * hbn
      simp only [e2]
      rw [integral_const_mul, mul_comm M]
      gcongr
    rcases le_total 0 (n : ℝ) with hn | hn
    · refine move (-a) (by rw [abs_neg, abs_of_pos ha]) (by rw [abs_of_nonneg hn]; ring) ?_
      simpa [sub_eq_add_neg] using h2
    · exact move a (abs_of_pos ha) (by rw [abs_of_nonpos hn]; ring) h1
  set r := rexp (-(2 * π * a))
  have hr0 : 0 < r := Real.exp_pos _
  have hr1 : r < 1 := Real.exp_lt_one_iff.mpr (by have := mul_pos pi_pos ha; linarith)
  -- what the transform adds up to, but for its value at 0
  have geo : HasSum (fun n : ℤ => if n = 0 then 0 else M * r ^ n.natAbs) (M * r / (1 - r) + M * r / (1 - r)) := by
    have g1 : HasSum (fun n : ℕ => M * r * r ^ n) (M * r / (1 - r)) := by
      simpa [div_eq_mul_inv] using (hasSum_geometric_of_lt_one hr0.le hr1).mul_left (M * r)
    refine HasSum.of_nat_of_neg_add_one ?_ ?_
    · rw [← hasSum_nat_add_iff' 1]
      simp only [Finset.range_one, Finset.sum_singleton, Nat.cast_zero, ite_true, sub_zero]
      refine g1.congr_fun fun n => ?_
      rw [ite_eq_right (by positivity), show (((n + 1 : ℕ) : ℤ)).natAbs = n + 1 from Int.natAbs_natCast _]
      ring
    · refine g1.congr_fun fun n => ?_
      rw [ite_eq_right (by omega), show (-((n : ℤ) + 1)).natAbs = n + 1 by omega]
      ring
  have sF : Summable fun n : ℤ => 𝓕 (fun x : ℝ => f x) n := by
    have s1 : Summable fun n : ℤ => (if n = 0 then 0 else M * r ^ n.natAbs) + if n = 0 then M else 0 :=
      geo.summable.add (summable_of_ne_finset_zero (s := {0}) fun n hn => by simp at hn; simp [hn])
    refine Summable.of_norm_bounded s1 fun n => (four n).trans ?_
    by_cases hn : n = 0
    · simp [hn]
    · simp [hn, r]
  have hO : (fun x : ℝ => f x) =O[cocompact ℝ] fun x : ℝ => |x| ^ (-(2 : ℝ)) := by
    refine Asymptotics.IsBigO.of_bound (|C| * (2 / c ^ 2)) ?_
    have : ∀ᶠ x : ℝ in cocompact ℝ, x ≠ 0 := (finite_singleton (0 : ℝ)).isCompact.compl_mem_cocompact
    filter_upwards [this] with x hx
    have hx : 0 < |x| := abs_pos.mpr hx
    have e1 := h x (by simp [ha.le])
    have e2 := Real.quadratic_le_exp_of_nonneg (x := c * |x|) (by positivity)
    rw [Real.norm_of_nonneg (by positivity), Real.rpow_neg hx.le, Real.rpow_two]
    refine e1.trans ?_
    rw [ofReal_re, Real.exp_neg, mul_assoc]
    refine (mul_le_mul_of_nonneg_right (le_abs_self C) (by positivity)).trans ?_
    gcongr
    have e3 : 0 < (c * |x|) ^ 2 / 2 := by positivity
    calc (rexp (c * |x|))⁻¹ ≤ ((c * |x|) ^ 2 / 2)⁻¹ := by
          gcongr; nlinarith [mul_pos hc hx]
      _ = _ := by field_simp
  have sf : Summable fun n : ℤ => f n := by
    have := summable_of_isBigO (Real.summable_abs_int_rpow one_lt_two) (hO.comp_tendsto Int.tendsto_coe_cofinite)
    simpa [Function.comp_def] using this
  refine ⟨sf, ?_⟩
  have poisson := Real.tsum_eq_tsum_fourier_of_rpow_decay_of_summable hcont one_lt_two hO sF 0
  have p1 : ∑' n : ℤ, f n = ∑' n : ℤ, 𝓕 (fun x : ℝ => f x) n := by
    simpa using poisson
  have p0 : 𝓕 (fun x : ℝ => f x) 0 = ∫ x : ℝ, f x := by
    rw [Real.fourier_real_eq_integral_exp_smul]; simp
  have p2 : ∑' n : ℤ, (if n = 0 then 𝓕 (fun x : ℝ => f x) 0 else 0) = ∫ x : ℝ, f x := by
    rw [tsum_ite_eq, p0]
  have s2 : Summable fun n : ℤ => if n = 0 then 𝓕 (fun x : ℝ => f x) 0 else 0 :=
    summable_of_ne_finset_zero (s := {0}) fun n hn => by simp at hn; simp [hn]
  rw [p1, ← p2, ← sF.tsum_sub s2]
  refine (tsum_of_norm_bounded geo fun n => ?_).trans_eq ?_
  · by_cases hn : n = 0
    · subst hn; simp
    · simpa [hn] using four n
  · have e1 : rexp (2 * π * a) = r⁻¹ := by rw [← Real.exp_neg, neg_neg]
    have e2 : 0 < 1 - r := by linarith
    rw [e1]
    have e3 : r⁻¹ - 1 ≠ 0 := by
      have := (one_lt_inv₀ hr0).mpr hr1; linarith
    have e4 : r⁻¹ - 1 = (1 - r) / r := by field_simp
    rw [e4]
    field_simp
    ring

/-- **The trapezoid rule on the line** (Trefethen and Weideman 2014), as `frailty.rst` uses it in Lemmas 4
and 5. Let `f` be analytic in the strip `|Im z| ≤ a`, fall off exponentially along it, and let its size have an
integral of at most `M` along both edges. Then the sum `h ∑ f (k h)` over all whole `k` is within
`2 / (exp (2 π a / h) - 1) * M` of the integral of `f`. -/
theorem trapezoid_error {f : ℂ → ℂ} {a h M : ℝ} (ha : 0 < a) (hh : 0 < h)
    (hf : DifferentiableOn ℂ f {z | |z.im| ≤ a}) (hd : FallsOff f a)
    (h1 : ∫ x : ℝ, ‖f (x + a * I)‖ ≤ M) (h2 : ∫ x : ℝ, ‖f (x - a * I)‖ ≤ M) :
    (Summable fun k : ℤ => f (k * h)) ∧
    ‖h * ∑' k : ℤ, f (k * h) - ∫ x : ℝ, f x‖ ≤ 2 / (rexp (2 * π * a / h) - 1) * M := by
  have hstrip (z : ℂ) (hz : |z.im| ≤ a / h) : |(h * z : ℂ).im| ≤ a := by
    have : (h * z : ℂ).im = h * z.im := by simp
    rw [this, abs_mul, abs_of_pos hh]
    rw [le_div_iff₀ hh] at hz; linarith
  have u := trapezoid_unit (f := fun z => f (h * z)) (a := a / h) (M := M / h) (by positivity)
    (hf.comp (by fun_prop) hstrip) ?_ ?_ ?_
  · obtain ⟨s, u⟩ := u
    refine ⟨s.congr fun k => by rw [mul_comm], ?_⟩
    have e1 : ∫ x : ℝ, f (h * x) = h⁻¹ • ∫ x : ℝ, f x := by
      have := Measure.integral_comp_mul_left (fun x : ℝ => f x) h
      rw [abs_of_pos (by positivity)] at this
      simpa using this
    have e2 : ∑' k : ℤ, f (k * h) = ∑' n : ℤ, f (h * n) := tsum_congr fun k => by rw [mul_comm]
    have e3 : (h : ℂ) * ∑' k : ℤ, f (k * h) - ∫ x : ℝ, f x =
        h * (∑' n : ℤ, f (h * (n : ℂ)) - ∫ x : ℝ, f (h * x)) := by
      rw [e1, e2, mul_sub, real_smul, ← mul_assoc, ← ofReal_mul, mul_inv_cancel₀ hh.ne', ofReal_one, one_mul]
    rw [e3, norm_mul, norm_real, Real.norm_of_nonneg hh.le]
    calc _ ≤ h * (2 / (rexp (2 * π * (a / h)) - 1) * (M / h)) := by gcongr
      _ = _ := by rw [mul_div_assoc]; field_simp
  · obtain ⟨C, c, hc, H⟩ := hd
    refine ⟨C, c * h, by positivity, fun z hz => (H _ (hstrip z hz)).trans_eq ?_⟩
    have : (h * z : ℂ).re = h * z.re := by simp
    rw [this, abs_mul, abs_of_pos hh]; ring_nf
  · have := Measure.integral_comp_mul_left (fun x : ℝ => ‖f (x + a * I)‖) h
    rw [abs_of_pos (by positivity), smul_eq_mul] at this
    refine (le_of_eq ?_).trans ((div_eq_inv_mul M h).symm ▸ mul_le_mul_of_nonneg_left h1 (by positivity))
    rw [← this]
    refine integral_congr_ae (ae_of_all _ fun x => ?_)
    simp only
    congr 2
    push_cast; field_simp
  · have := Measure.integral_comp_mul_left (fun x : ℝ => ‖f (x - a * I)‖) h
    rw [abs_of_pos (by positivity), smul_eq_mul] at this
    refine (le_of_eq ?_).trans ((div_eq_inv_mul M h).symm ▸ mul_le_mul_of_nonneg_left h2 (by positivity))
    rw [← this]
    refine integral_congr_ae (ae_of_all _ fun x => ?_)
    simp only
    congr 2
    push_cast; field_simp


#print axioms trapezoid_error

end Surpyval.FrailtyTrapezoid
