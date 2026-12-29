import Mathlib

/-!
# The moments of a LogLogistic

For Theorem 1 of `docs/proofs/regressions_by_moments_two_laws.rst`: the moment `k` of a LogLogistic with the
scale `alpha` and the shape `beta` is `alpha^k w / sin w`, `w = k π / beta`, if `k < beta`, and there is none
otherwise.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TwoLawsMoments

/-! ## An integral -/

lemma exp_moment {a r : ℝ} (ha : 0 < a) (hr : 0 < r) :
    IntegrableOn (fun t : ℝ => t ^ (a - 1) * exp (-(r * t))) (Ioi 0) ∧
      ∫ t in Ioi 0, t ^ (a - 1) * exp (-(r * t)) = (1 / r) ^ a * Gamma a := by
  refine ⟨?_, integral_rpow_mul_exp_neg_mul_Ioi ha hr⟩
  have h := integrableOn_rpow_mul_exp_neg_mul_rpow (s := a - 1) (p := 1) (b := r) (by linarith) one_pos hr
  simpa [rpow_one, neg_mul] using h

/-- `∫ y^s / (1 + y)² = Γ(1 + s) Γ(1 - s)` over the numbers above 0, for `-1 < s < 1`. -/
lemma share_moment {s : ℝ} (h1 : -1 < s) (h2 : s < 1) :
    IntegrableOn (fun y : ℝ => y ^ s / (1 + y) ^ 2) (Ioi 0) ∧
      ∫ y in Ioi 0, y ^ s / (1 + y) ^ 2 = Gamma (1 + s) * Gamma (1 - s) := by
  set mu := (volume : Measure ℝ).restrict (Ioi 0) with hmu
  let f : ℝ × ℝ → ℝ := fun q => q.1 ^ s * (q.2 * exp (-((1 + q.1) * q.2)))
  -- over `t` first
  have ht : ∀ y ∈ Ioi (0 : ℝ), Integrable (fun t => f (y, t)) mu ∧ ∫ t, f (y, t) ∂mu = y ^ s / (1 + y) ^ 2 := by
    intro y hy
    have hy : (0 : ℝ) < y := hy
    obtain ⟨i, e⟩ := exp_moment (a := 2) (r := 1 + y) (by norm_num) (by positivity)
    have hpow : ∀ t : ℝ, t ^ ((2 : ℝ) - 1) = t := fun t => by norm_num
    simp only [hpow] at i e
    refine ⟨i.const_mul (y ^ s), ?_⟩
    show ∫ t in Ioi 0, y ^ s * (t * exp (-((1 + y) * t))) = _
    rw [integral_const_mul, e, Gamma_two]
    norm_num
    field_simp
  -- over `y` first
  have hy : ∀ t ∈ Ioi (0 : ℝ), Integrable (fun y => f (y, t)) mu ∧
      ∫ y, f (y, t) ∂mu = Gamma (1 + s) * (t ^ ((1 - s) - 1) * exp (-(1 * t))) := by
    intro t ht
    have ht : (0 : ℝ) < t := ht
    obtain ⟨i, e⟩ := exp_moment (a := 1 + s) (r := t) (by linarith) ht
    have hf : (fun y => f (y, t)) = fun y => (t * exp (-t)) * (y ^ (1 + s - 1) * exp (-(t * y))) := by
      funext y
      have : exp (-((1 + y) * t)) = exp (-t) * exp (-(t * y)) := by rw [← exp_add]; ring_nf
      simp only [f, this, add_sub_cancel_left]; ring
    rw [hf]
    refine ⟨i.const_mul _, ?_⟩
    rw [integral_const_mul]
    show _ * ∫ y in Ioi 0, _ = _
    rw [e, one_div, inv_rpow ht.le, rpow_add ht, rpow_one, show 1 - s - 1 = -s by ring,
      rpow_neg ht.le, one_mul]
    field_simp
  have hpos : ∀ᵐ q ∂(mu.prod mu), 0 ≤ f q := by
    have : ∀ᵐ q ∂(mu.prod mu), q ∈ Ioi (0 : ℝ) ×ˢ Ioi (0 : ℝ) := by
      rw [hmu, Measure.prod_restrict]
      exact ae_restrict_mem (measurableSet_Ioi.prod measurableSet_Ioi)
    filter_upwards [this] with q hq
    have h3 : (0 : ℝ) < q.1 := hq.1
    have h4 : (0 : ℝ) < q.2 := hq.2
    positivity
  have hmeas : AEStronglyMeasurable f (mu.prod mu) := by
    refine Measurable.aestronglyMeasurable ?_
    fun_prop
  obtain ⟨i2, e2⟩ := exp_moment (a := 1 - s) (r := 1) (by linarith) one_pos
  have hint : Integrable f (mu.prod mu) := by
    rw [integrable_prod_iff' hmeas]
    refine ⟨?_, ?_⟩
    · filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht using (hy t ht).1
    · refine (i2.const_mul (Gamma (1 + s))).congr ?_
      filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
      have ht' : (0 : ℝ) < t := ht
      rw [← (hy t ht).2]
      refine integral_congr_ae ?_
      filter_upwards [ae_restrict_mem measurableSet_Ioi] with y hy'
      have hy' : (0 : ℝ) < y := hy'
      rw [norm_of_nonneg]
      show 0 ≤ y ^ s * (t * exp (-((1 + y) * t)))
      positivity
  have hcong : (fun y => ∫ t, f (y, t) ∂mu) =ᵐ[mu] fun y => y ^ s / (1 + y) ^ 2 := by
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with y hy using (ht y hy).2
  refine ⟨hint.integral_prod_left.congr hcong, ?_⟩
  calc ∫ y in Ioi 0, y ^ s / (1 + y) ^ 2 = ∫ y, ∫ t, f (y, t) ∂mu ∂mu := (integral_congr_ae hcong).symm
    _ = ∫ t, ∫ y, f (y, t) ∂mu ∂mu := integral_integral_swap (f := fun y t => f (y, t)) hint
    _ = ∫ t in Ioi 0, Gamma (1 + s) * (t ^ ((1 - s) - 1) * exp (-(1 * t))) := by
        refine integral_congr_ae ?_
        filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht using (hy t ht).2
    _ = _ := by rw [integral_const_mul, e2]; norm_num

lemma share_no_moment {s : ℝ} (h : 1 ≤ s) :
    ¬IntegrableOn (fun y : ℝ => y ^ s / (1 + y) ^ 2) (Ioi 0) := by
  intro hi
  have h1 := (hi.mono_set (Ioi_subset_Ioi zero_le_one)).const_mul 4
  refine not_integrableOn_Ioi_inv (a := 1) (h1.mono' ?_ ?_)
  · exact measurable_inv.aestronglyMeasurable
  · filter_upwards [ae_restrict_mem measurableSet_Ioi] with y hy
    have hy : (1 : ℝ) < y := hy
    have hy0 : 0 < y := by linarith
    rw [norm_of_nonneg (by positivity)]
    have h2 : y ≤ y ^ s := by
      calc y = y ^ (1 : ℝ) := (rpow_one y).symm
        _ ≤ y ^ s := rpow_le_rpow_of_exponent_le hy.le h
    have h3 : y / (1 + y) ^ 2 ≤ y ^ s / (1 + y) ^ 2 := by gcongr
    have h4 : y⁻¹ ≤ 4 * (y / (1 + y) ^ 2) := by
      rw [inv_eq_one_div, mul_div_assoc', div_le_div_iff₀ hy0 (by positivity)]; nlinarith
    linarith

/-! ## The LogLogistic -/

/-- The density of a LogLogistic (`LogLogistic.df`). -/
noncomputable def logLogisDens (alpha beta x : ℝ) : ℝ :=
  beta / alpha * (x / alpha) ^ (beta - 1) / (1 + (x / alpha) ^ beta) ^ 2

lemma moment_form {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (k : ℕ) {x : ℝ} (hx : 0 < x) :
    x ^ k * logLogisDens alpha beta x = alpha ^ k * alpha⁻¹ *
      ((beta * (alpha⁻¹ * x) ^ (beta - 1)) • (((alpha⁻¹ * x) ^ beta) ^ (k / beta) /
        (1 + (alpha⁻¹ * x) ^ beta) ^ 2)) := by
  have h1 : 0 < alpha⁻¹ * x := by positivity
  have h2 : beta * (k / beta) = k := by field_simp
  rw [← rpow_mul h1.le, h2, rpow_natCast, logLogisDens, smul_eq_mul, div_eq_inv_mul x alpha, mul_pow, inv_pow]
  field_simp

lemma moment_integrable_iff {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (k : ℕ) :
    IntegrableOn (fun x => x ^ k * logLogisDens alpha beta x) (Ioi 0) ↔ (k : ℝ) < beta := by
  have h1 : IntegrableOn (fun x => x ^ k * logLogisDens alpha beta x) (Ioi 0) ↔
      IntegrableOn (fun y : ℝ => y ^ ((k : ℝ) / beta) / (1 + y) ^ 2) (Ioi 0) := by
    rw [integrableOn_congr_fun (fun x hx => moment_form ha hb k hx) measurableSet_Ioi]
    have h2 := integrableOn_Ioi_comp_rpow_iff (fun y : ℝ => y ^ ((k : ℝ) / beta) / (1 + y) ^ 2) hb.ne'
    rw [abs_of_pos hb] at h2
    rw [← h2]
    have h3 := integrableOn_Ioi_comp_mul_left_iff (fun v : ℝ => (beta * v ^ (beta - 1)) •
      ((v ^ beta) ^ ((k : ℝ) / beta) / (1 + v ^ beta) ^ 2)) 0 (inv_pos.mpr ha)
    rw [mul_zero] at h3
    rw [← h3]
    exact integrable_const_mul_iff (IsUnit.mk0 _ (by positivity)) _
  rw [h1]
  constructor
  · intro h; by_contra hcon
    exact share_no_moment (by rw [le_div_iff₀ hb]; linarith) h
  · intro h
    exact (share_moment (by have : (0 : ℝ) ≤ k / beta := by positivity
                            linarith) (by rw [div_lt_iff₀ hb]; linarith)).1

lemma moment_gamma {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) {k : ℕ} (hk : (k : ℝ) < beta) :
    ∫ x in Ioi 0, x ^ k * logLogisDens alpha beta x =
      alpha ^ k * (Gamma (1 + k / beta) * Gamma (1 - k / beta)) := by
  have h0 : (0 : ℝ) ≤ k / beta := by positivity
  rw [setIntegral_congr_fun measurableSet_Ioi fun x hx => moment_form ha hb k hx, integral_const_mul,
    integral_comp_mul_left_Ioi (fun v : ℝ => (beta * v ^ (beta - 1)) •
      ((v ^ beta) ^ ((k : ℝ) / beta) / (1 + v ^ beta) ^ 2)) 0 (inv_pos.mpr ha), mul_zero,
    integral_comp_rpow_Ioi_of_pos (g := fun y : ℝ => y ^ ((k : ℝ) / beta) / (1 + y) ^ 2) hb,
    (share_moment (by linarith) (by rw [div_lt_iff₀ hb]; linarith)).2, inv_inv, smul_eq_mul]
  field_simp

/-- The moment `k ≥ 1` of a LogLogistic is `alpha^k w / sin w`, `w = k π / beta`, if `k < beta`. -/
theorem loglogistic_moment {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) {k : ℕ} (hk0 : k ≠ 0)
    (hk : (k : ℝ) < beta) :
    ∫ x in Ioi 0, x ^ k * logLogisDens alpha beta x =
      alpha ^ k * ((k * (π / beta)) / sin (k * (π / beta))) := by
  have h0 : (0 : ℝ) < k / beta := by positivity
  rw [moment_gamma ha hb hk, add_comm (1 : ℝ), Gamma_add_one h0.ne', mul_assoc, Gamma_mul_Gamma_one_sub]
  rw [show π * (k / beta) = k * (π / beta) by ring]
  ring

lemma total_one {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) :
    ∫ x in Ioi 0, logLogisDens alpha beta x = 1 := by
  have h := moment_gamma ha hb (k := 0) (by simpa using hb)
  simpa using h

end Surpyval.TwoLawsMoments

#print axioms Surpyval.TwoLawsMoments.loglogistic_moment
