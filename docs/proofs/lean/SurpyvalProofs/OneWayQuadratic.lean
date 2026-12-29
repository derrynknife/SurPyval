import SurpyvalProofs.OneWayWeibull

/-!
# The steps to the Weibull shape are quadratic in the end

What Theorem 2 of `docs/proofs/weibull_one_way.rst` says besides `one_way`: "in the end quadratically". From any shape between the best one and `B` a step leaves at most `C` times the square of the distance, with one
number `C` for all of them (`one_way_quadratic`). So it is along the steps from any start (`one_way_quadratic_steps`).

And two things that Theorem 1 says: what is left of the log-likelihood is strictly concave, with the slope of the page (`ridge_concave`, `ridge_slope`), and the upper bound with all units of the greatest age counted
together (`running_bounds_ties`).
-/

open Real Set Filter Topology Finset

namespace Surpyval.OneWayQuadratic

variable {ι : Type*}

section Ridge

variable {S : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i) (hS : S.Nonempty)

include hn hS

lemma sum_exp_pos (b : ℝ) : 0 < expSum S n u b := Finset.sum_pos (fun i hi => mul_pos (hn i hi) (exp_pos _)) hS

/-- **Theorem 1 (a)** of weibull_one_way.rst: the slope of `r (log b - log Z(b))` is `-r P(b) / (b Z(b))`. -/
theorem ridge_slope (r : ℝ) {b : ℝ} (hb : 0 < b) : HasDerivAt (fun b => r * (log b - log (expSum S n u b))) (-(r * shapeP S n u b / (b * expSum S n u b))) b := by
  have hZ := sum_exp_pos (u := u) hn hS b
  refine (((hasDerivAt_log hb.ne').sub ((hasDeriv_expSum b).log hZ.ne')).const_mul r).congr_deriv ?_
  rw [shapeP_eq]; field_simp; ring

/-- **Theorem 1 (a)** of weibull_one_way.rst: with its best scale the log-likelihood is `r (log b - log Z(b))` but for a constant (`running_logLik`), and that is strictly concave in the shape. -/
theorem ridge_concave {r : ℝ} (hr : 0 < r) : StrictConcaveOn ℝ (Ioi 0) fun b => r * (log b - log (expSum S n u b)) := by
  refine StrictAntiOn.strictConcaveOn_of_deriv (convex_Ioi 0) (fun b hb => (ridge_slope hn hS r hb).continuousAt.continuousWithinAt) ?_
  rw [interior_Ioi]
  have e : ∀ b ∈ Ioi (0:ℝ), deriv (fun b => r * (log b - log (expSum S n u b))) b = r * (1 / b - meanU S n u b) := fun b hb => by
    have hb' : 0 < b := hb
    have hZ := sum_exp_pos (u := u) hn hS b
    rw [(ridge_slope hn hS r hb).deriv, shapeP_eq]; unfold meanU; field_simp; ring
  intro b hb c hc hbc
  rw [e b hb, e c hc]
  have h1 := one_div_lt_one_div_of_lt (show 0 < b from hb) hbc
  have h2 := meanU_mono (u := u) hn hS hbc.le
  exact mul_lt_mul_of_pos_left (by linarith) hr

omit hS in
/-- **Theorem 1 (c)** of weibull_one_way.rst with all units of the greatest age counted together, `n_M` of them. -/
theorem running_bounds_ties {j : ι} (hj : j ∈ S) (hu : 0 < u j) {bs : ℝ} (hroot : shapeP S n u bs = 0) : bs ≤ (1 + log ((∑ i ∈ S, n i) / ∑ i ∈ S with u i = u j, n i)) / u j := by
  obtain ⟨m, hm⟩ : ∃ m, m = ∑ i ∈ S with u i = u j, n i := ⟨_, rfl⟩
  obtain ⟨N, hN⟩ : ∃ N, N = ∑ i ∈ S, n i := ⟨_, rfl⟩
  have m0 : 0 < m := by rw [hm]; exact Finset.sum_pos (fun i hi => hn i (Finset.mem_filter.mp hi).1) ⟨j, Finset.mem_filter.mpr ⟨hj, rfl⟩⟩
  have mN : m ≤ N := by rw [hm, hN]; exact sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun i hi _ => (hn i hi).le
  rw [← hm, ← hN, le_div_iff₀ hu]
  obtain ⟨w, hw⟩ : ∃ w, w = bs * u j := ⟨_, rfl⟩
  rw [← hw]
  have k1 : m * (exp w * (w - 1)) + m ≤ N := by
    have e : ∑ i ∈ S, (n i * (exp (bs * u i) * (bs * u i - 1)) + n i) = shapeP S n u bs + ∑ i ∈ S, n i := sum_add_distrib
    rw [hroot, zero_add, ← hN] at e
    rw [← e, hm, Finset.sum_mul, ← sum_add_distrib]
    calc _ = ∑ i ∈ S with u i = u j, (n i * (exp (bs * u i) * (bs * u i - 1)) + n i) := sum_congr rfl fun i hi => by rw [(Finset.mem_filter.mp hi).2, ← hw]
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun i hi _ => by linarith [term_low (u := u) hn hi bs]
  obtain ⟨R, hR⟩ : ∃ R, R = N / m := ⟨_, rfl⟩
  have hNR : N = R * m := by rw [hR]; field_simp
  have R1 : 1 ≤ R := by rw [hR, one_le_div m0]; exact mN
  have k2 : exp w * (w - 1) ≤ R - 1 := by
    rw [hNR] at k1
    have : m * (exp w * (w - 1)) ≤ m * (R - 1) := by linarith
    exact le_of_mul_le_mul_left this m0
  rw [← hR]
  by_contra hc
  rw [not_le] at hc
  have l0 := log_nonneg R1
  have h1 : R < exp w := by
    calc R = exp (log R) := (exp_log (by linarith)).symm
      _ < exp w := exp_lt_exp.mpr (by linarith)
  have h2 : 1 - R⁻¹ ≤ log R := one_sub_inv_le_log_of_pos (by linarith)
  have h3 : R * (1 - R⁻¹) = R - 1 := by field_simp
  have h4 : R * (1 - R⁻¹) ≤ R * log R := mul_le_mul_of_nonneg_left h2 (by linarith)
  have h5 : R * log R < exp w * (w - 1) := by nlinarith
  linarith

end Ridge

section General

variable {S : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i) (hM : ∃ i ∈ S, 0 < u i) {bs : ℝ} (hbs : 0 < bs) (hroot : shapeP S n u bs = 0)

include hn hM hbs hroot

/-- For steps of Newton's method on `exp (A c) * shapeP c`, `A` another number for each step, but bounded. -/
lemma step_quadratic {A : ℝ → ℝ} {B a1 : ℝ} (hB : bs ≤ B) (hA0 : ∀ b ∈ Set.Icc bs B, 0 ≤ A b) (hA1 : ∀ b ∈ Set.Icc bs B, A b ≤ a1) :
    ∃ C, 0 ≤ C ∧ ∀ b ∈ Set.Icc bs B, stepWith S n u A b - bs ≤ C * (b - bs) ^ 2 := by
  have hne := u_ne hM
  have a10 : 0 ≤ a1 := (hA0 bs ⟨le_rfl, hB⟩).trans (hA1 bs ⟨le_rfl, hB⟩)
  have c1 : Continuous (shapeP' S n u) := continuous_iff_continuousAt.mpr fun b => (hasDeriv_shapeP' b).continuousAt
  have c2 : Continuous (shapeP'' S n u) := by unfold shapeP''; fun_prop
  have hp : ∀ b ∈ Set.Icc bs B, 0 < shapeP' S n u b := fun b hb => mul_pos (hbs.trans_le hb.1) (expSum2_pos hn hne b)
  obtain ⟨b0, hb0, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hB) c1.continuousOn
  obtain ⟨K1, hK1⟩ := isCompact_Icc.exists_bound_of_continuousOn (f := shapeP' S n u) (s := Set.Icc bs B) c1.continuousOn
  obtain ⟨K2, hK2⟩ := isCompact_Icc.exists_bound_of_continuousOn (f := shapeP'' S n u) (s := Set.Icc bs B) c2.continuousOn
  have K10 : 0 ≤ K1 := (norm_nonneg _).trans (hK1 bs ⟨le_rfl, hB⟩)
  have K20 : 0 ≤ K2 := (norm_nonneg _).trans (hK2 bs ⟨le_rfl, hB⟩)
  have m0 := hp b0 hb0
  refine ⟨(K2 + a1 * K1) / shapeP' S n u b0, by positivity, fun b hb => ?_⟩
  rcases hb.1.eq_or_lt with rfl | hlt
  · unfold stepWith; rw [hroot]; simp
  -- the slope between the root and `b`
  obtain ⟨ξ, hξ, eξ⟩ := exists_hasDerivAt_eq_slope (shapeP S n u) (shapeP' S n u) hlt (fun c _ => (hasDeriv_shapeP c).continuousAt.continuousWithinAt) fun c _ => hasDeriv_shapeP c
  rw [hroot, sub_zero, eq_div_iff (by linarith)] at eξ
  have ξm : ξ ∈ Set.Icc bs B := ⟨hξ.1.le, hξ.2.le.trans hb.2⟩
  obtain ⟨ζ, hζ, eζ⟩ := exists_hasDerivAt_eq_slope (shapeP' S n u) (shapeP'' S n u) hξ.2 (fun c _ => (hasDeriv_shapeP' c).continuousAt.continuousWithinAt) fun c _ => hasDeriv_shapeP' c
  rw [eq_div_iff (by linarith [hξ.2])] at eζ
  have ζm : ζ ∈ Set.Icc bs B := ⟨hξ.1.le.trans hζ.1.le, hζ.2.le.trans hb.2⟩
  have d0 : 0 < b - bs := by linarith
  have q1 : shapeP' S n u b - shapeP' S n u ξ ≤ K2 * (b - bs) := by
    rw [← eζ]
    have := (le_abs_self _).trans (hK2 ζ ζm)
    exact (mul_le_mul_of_nonneg_right this (by linarith [hξ.2])).trans (mul_le_mul_of_nonneg_left (by linarith [hξ.1]) K20)
  have q2 : shapeP S n u b ≤ K1 * (b - bs) := by
    rw [← eξ]; exact mul_le_mul_of_nonneg_right ((le_abs_self _).trans (hK1 ξ ξm)) d0.le
  have p0 := shapeP_nonneg hn hne hbs hroot hb.1
  have A0 := hA0 b hb
  have den : shapeP' S n u b0 ≤ shapeP' S n u b + A b * shapeP S n u b := by
    have : shapeP' S n u b0 ≤ shapeP' S n u b := hmin hb
    have := mul_nonneg A0 p0
    linarith
  have den0 : 0 < shapeP' S n u b + A b * shapeP S n u b := m0.trans_le den
  have q3 : A b * shapeP S n u b ≤ a1 * (K1 * (b - bs)) := mul_le_mul (hA1 b hb) q2 p0 a10
  have e : stepWith S n u A b - bs = ((b - bs) * (shapeP' S n u b - shapeP' S n u ξ + A b * shapeP S n u b)) / (shapeP' S n u b + A b * shapeP S n u b) := by
    unfold stepWith
    rw [eq_div_iff den0.ne', sub_mul, sub_mul, div_mul_cancel₀ _ den0.ne']
    linear_combination eξ
  rw [e, div_le_iff₀ den0]
  calc _ ≤ (b - bs) * ((K2 + a1 * K1) * (b - bs)) := mul_le_mul_of_nonneg_left (by linarith) d0.le
    _ = (K2 + a1 * K1) / shapeP' S n u b0 * (b - bs) ^ 2 * shapeP' S n u b0 := by field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left den (by positivity)

end General

section Way

variable [DecidableEq ι] {S D : Finset ι} {n u : ι → ℝ} (hDS : D ⊆ S) (hD : D.Nonempty) (hn : ∀ i ∈ S, 0 < n i) (h0 : ∑ i ∈ D, n i * u i = 0) (hM : ∃ i ∈ S, 0 < u i)
  (hm : ∑ i ∈ S \ D, n i ≤ 10 * exp 16 * ∑ i ∈ D, n i) {bs : ℝ} (hbs : 0 < bs) (hroot : shapeP S n u bs = 0)

include hDS hD hn hM hbs hroot

/-- **Theorem 2** of weibull_one_way.rst, "in the end quadratically". There is one number `C` with which a step from any shape `b` between the best one and `B` leaves at most `C (b - b*)²`. -/
theorem one_way_quadratic {B : ℝ} (hB : bs ≤ B) : ∃ C, 0 ≤ C ∧ ∀ b ∈ Set.Icc bs B, oneWayStep S D n u b - bs ≤ C * (b - bs) ^ 2 :=
  step_quadratic hn hM hbs hroot (A := fun b => shorter S D n * meanU S n u b) (a1 := shorter S D n * meanU S n u B) hB
    (fun b hb => way_nonneg hDS hD hn hM hbs hroot b hb.1)
    (fun b hb => mul_le_mul_of_nonneg_left (meanU_mono hn (hD.mono hDS) hb.2) shorter_nonneg)

include h0 hm

/-- So it is along the steps from any start `b`, none of which is below the best shape. -/
theorem one_way_quadratic_steps {b : ℝ} (hb : bs ≤ b) :
    ∃ C, 0 ≤ C ∧ ∀ k, 0 ≤ (oneWayStep S D n u)^[k + 1] b - bs ∧ (oneWayStep S D n u)^[k + 1] b - bs ≤ C * ((oneWayStep S D n u)^[k] b - bs) ^ 2 := by
  obtain ⟨C, hC, h⟩ := one_way_quadratic hDS hD hn hM hbs hroot hb
  obtain ⟨w1, w2, -⟩ := one_way hDS hD hn h0 hM hm hbs hroot hb
  refine ⟨C, hC, fun k => ⟨sub_nonneg.mpr (w1 (k + 1)), ?_⟩⟩
  rw [Function.iterate_succ_apply']
  exact h _ ⟨w1 k, w2 (Nat.zero_le k)⟩

end Way

end Surpyval.OneWayQuadratic

#print axioms Surpyval.OneWayQuadratic.one_way_quadratic
#print axioms Surpyval.OneWayQuadratic.one_way_quadratic_steps
#print axioms Surpyval.OneWayQuadratic.ridge_slope
#print axioms Surpyval.OneWayQuadratic.ridge_concave
#print axioms Surpyval.OneWayQuadratic.running_bounds_ties
