import SurpyvalProofs.TwoLawsLikelyLaw

/-!
# Theorem 5, row by row

`docs/proofs/regressions_by_moments_two_laws.rst`, Theorem 5: `√N` times the error of the coefficients of the
covariates goes in law to a normal one with the variance matrix `kappa C⁻¹`, for each way of fitting and each law, with
the `kappa` of the page's table. The estimates are any that solve what they are to solve, for every `N` from some on.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory Matrix
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.TwoLawsSample Surpyval.TwoLawsMeans
open Surpyval.TwoLawsInfinite Surpyval.TwoLawsKappa Surpyval.TwoLawsMeansNormal Surpyval.TwoLawsLogsNormal
open Surpyval.TwoLawsLeast Surpyval.TwoLawsMostLikely Surpyval.TwoLawsLikelyLaw

namespace Surpyval.TwoLawsTable

variable {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] {Pr : Measure Ω} [IsProbabilityMeasure Pr]
  {P' : Measure Ω'} [IsProbabilityMeasure P'] {p : ℕ} {T : ℕ → Ω → ℝ} {Z : ℕ → Ω → Fin p → ℝ}

/-- `√N` times the error of the coefficients goes in law to a normal one with the mean 0 and the variance matrix
`kappa C⁻¹`. -/
def ErrorNormal (Pr : Measure Ω) [IsProbabilityMeasure Pr] (Z : ℕ → Ω → Fin p → ℝ) (gam : Fin p → ℝ)
    (hat : ℕ → Ω → Fin (p + 1) → ℝ) (kappa : ℝ) : Prop :=
  TendstoInDistribution (fun (N : ℕ) ω => √N • (WithLp.toLp 2 fun j => hat N ω (Fin.succ j) - gam j)) atTop
    (id : EuclideanSpace ℝ (Fin p) → EuclideanSpace ℝ (Fin p)) (fun _ => Pr)
    (multivariateGaussian 0 (kappa • (spreadOf Pr Z)⁻¹))

lemma law_id (S : Matrix (Fin p) (Fin p) ℝ) :
    HasLaw (id : EuclideanSpace ℝ (Fin p) → EuclideanSpace ℝ (Fin p)) (multivariateGaussian 0 S)
      (multivariateGaussian 0 S) := ⟨aemeasurable_id, Measure.map_id⟩

variable (h : RandomSample Pr T Z) (gam : Fin p → ℝ) {hat : ℕ → Ω → Fin (p + 1) → ℝ}
  (hmeas : ∀ N, AEMeasurable (hat N) Pr)
include h hmeas

/-! ## A LogNormal: `log T` is normal with the variance `v = sigma²` -/

section lognormal
variable {mu : ℝ} {v : NNReal} (hl : HasLaw (fun ω => log (T 0 ω)) (gaussianReal mu v) Pr)
include hl

/-- **Theorem 5** of regressions_by_moments_two_laws.rst, a LogNormal from the means: `kappa = e^(sigma²) - 1`. -/
theorem two_laws_lognormal_means (hs : ∀ᵐ ω ∂Pr, ∀ᶠ N in atTop,
    SolvesFirst (fun k => ageAt gam T Z k ω) (fun k => Z k ω) N (hat N ω)) :
    ErrorNormal Pr Z gam hat (exp v - 1) := by
  obtain ⟨h2, hk⟩ := two_laws_kappa_means_lognormal (T_meas h) h.pos hl
  exact two_laws_means_normal h gam h2 hmeas hs (by rw [hk]; exact law_id _)

/-- **Theorem 5** of regressions_by_moments_two_laws.rst, a LogNormal from the logs: `kappa = sigma²`. -/
theorem two_laws_lognormal_logs (hs : ∀ᵐ ω ∂Pr, ∀ᶠ N in atTop,
    LeastFirst (fun k => ageAt gam T Z k ω) (fun k => Z k ω) N (hat N ω)) :
    ErrorNormal Pr Z gam hat v := by
  obtain ⟨h2, hk⟩ := two_laws_kappa_logs_lognormal hl
  exact two_laws_logs_normal h gam h2 hmeas hs (by rw [hk]; exact law_id _)

omit h hmeas hl in
/-- The log of the density of a LogNormal at the age `x`. -/
lemma lognormal_dens {m s x : ℝ} (hs : 0 < s) (hx : 0 < x) :
    log (1 / (x * s * √(2 * π)) * exp (-((log x - m) / s) ^ 2 / 2)) =
      -log x - log s - log √(2 * π) - (log x - m) ^ 2 / (2 * s ^ 2) := by
  rw [log_mul (by positivity) (exp_pos _).ne', log_exp, one_div, log_inv,
    log_mul (by positivity) (by positivity), log_mul hx.ne' hs.ne']
  field_simp; ring

omit h hmeas hl [MeasurableSpace Ω] in
/-- The coefficients of a most likely LogNormal regression are those of least squares on the logs. -/
theorem two_laws_lognormal_likely_least {x : ℕ → ℝ} {z : ℕ → Fin p → ℝ} (hx : ∀ k, 0 < x k) {N : ℕ}
    {theta : Fin (p + 1) → ℝ} {s : ℝ} (hs : 0 < s)
    (hbest : ∀ (v : Fin (p + 1) → ℝ) (s' : ℝ), 0 < s' →
      ∑ k ∈ Finset.range N, log (1 / (x k * s' * √(2 * π)) *
          exp (-((log (x k) - withOne (z k) ⬝ᵥ v) / s') ^ 2 / 2)) ≤
        ∑ k ∈ Finset.range N, log (1 / (x k * s * √(2 * π)) *
          exp (-((log (x k) - withOne (z k) ⬝ᵥ theta) / s) ^ 2 / 2))) :
    LeastFirst x z N theta := by
  intro v
  have h1 := hbest v s hs
  have h2 : ∀ u : Fin (p + 1) → ℝ, ∑ k ∈ Finset.range N, log (1 / (x k * s * √(2 * π)) *
      exp (-((log (x k) - withOne (z k) ⬝ᵥ u) / s) ^ 2 / 2)) =
      ∑ k ∈ Finset.range N, (-log (x k) - log s - log √(2 * π)) -
        squares (fun _ : Fin N => (1 : ℝ)) (fun k : Fin N => x k) (fun k : Fin N => z k) u / (2 * s ^ 2) := by
    intro u
    rw [Finset.sum_congr rfl fun k _ => lognormal_dens (m := withOne (z k) ⬝ᵥ u) hs (hx k),
      Finset.sum_sub_distrib, ← Finset.sum_div]
    congr 2
    simp only [squares, eta, one_mul]
    rw [Fin.sum_univ_eq_sum_range (fun k => (log (x k) - withOne (z k) ⬝ᵥ u) ^ 2) N]
  rw [h2, h2, sub_le_sub_iff_left, div_le_div_iff_of_pos_right (by positivity)] at h1
  exact h1

/-- **Theorem 5** of regressions_by_moments_two_laws.rst, a LogNormal by maximum likelihood: `kappa = sigma²`. -/
theorem two_laws_lognormal_likely {spread : ℕ → Ω → ℝ} (hs : ∀ᵐ ω ∂Pr, ∀ᶠ N in atTop, 0 < spread N ω ∧
      ∀ (v : Fin (p + 1) → ℝ) (s' : ℝ), 0 < s' →
        ∑ k ∈ Finset.range N, log (1 / (ageAt gam T Z k ω * s' * √(2 * π)) *
            exp (-((log (ageAt gam T Z k ω) - withOne (Z k ω) ⬝ᵥ v) / s') ^ 2 / 2)) ≤
          ∑ k ∈ Finset.range N, log (1 / (ageAt gam T Z k ω * spread N ω * √(2 * π)) *
            exp (-((log (ageAt gam T Z k ω) - withOne (Z k ω) ⬝ᵥ hat N ω) / spread N ω) ^ 2 / 2))) :
    ErrorNormal Pr Z gam hat v := by
  refine two_laws_lognormal_logs h gam hmeas hl ?_
  have hpos := all_units h (q := fun y => 0 < y.2) (measurableSet_lt measurable_const measurable_snd) h.pos
  filter_upwards [hs, hpos] with ω hω hT
  filter_upwards [hω] with N hN
  exact two_laws_lognormal_likely_least (fun k => mul_pos (exp_pos _) (hT k)) hN.1 hN.2

end lognormal

/-! ## A LogLogistic with the scale `alpha` and the shape `beta` -/

section loglogistic
variable {alpha beta : ℝ} (ha : 0 < alpha) (hl : IsLogLogistic Pr (T 0) alpha beta)
include ha hl

/-- **Theorem 5** of regressions_by_moments_two_laws.rst, a LogLogistic from the means, for a shape above 2:
`kappa = tan w / w - 1`, `w = π / beta`. -/
theorem two_laws_loglogistic_means (hb : 2 < beta) (hs : ∀ᵐ ω ∂Pr, ∀ᶠ N in atTop,
    SolvesFirst (fun k => ageAt gam T Z k ω) (fun k => Z k ω) N (hat N ω)) :
    ErrorNormal Pr Z gam hat (tan (π / beta) / (π / beta) - 1) := by
  obtain ⟨h2, hk⟩ := two_laws_kappa_means_loglogistic ha hb (T_meas h) hl
  exact two_laws_means_normal h gam h2 hmeas hs (by rw [hk]; exact law_id _)

/-- **Theorem 5** of regressions_by_moments_two_laws.rst, a LogLogistic from the logs, at every shape:
`kappa = π² / (3 beta²)`. -/
theorem two_laws_loglogistic_logs (hb : 0 < beta) (hs : ∀ᵐ ω ∂Pr, ∀ᶠ N in atTop,
    LeastFirst (fun k => ageAt gam T Z k ω) (fun k => Z k ω) N (hat N ω)) :
    ErrorNormal Pr Z gam hat (π ^ 2 / (3 * beta ^ 2)) := by
  obtain ⟨h2, hk⟩ := logloglog ha hb (T_meas h) h.pos hl
  exact two_laws_logs_normal h gam h2 hmeas hs (by rw [hk]; exact law_id _)

/-- **Theorem 5** of regressions_by_moments_two_laws.rst, a LogLogistic by maximum likelihood, at every shape:
`kappa = 3 / beta²`. -/
theorem two_laws_loglogistic_likely (hb : 0 < beta) {shape : ℕ → Ω → ℝ} (hmeas' : ∀ N, AEMeasurable (shape N) Pr)
    (hpos : ∀ N, ∀ᵐ ω ∂Pr, 0 < shape N ω) (hs : ∀ᵐ ω ∂Pr, ∀ᶠ N in atTop,
      MostLikely (fun k => ageAt gam T Z k ω) (fun k => Z k ω) N (hat N ω) (shape N ω)) :
    ErrorNormal Pr Z gam hat (3 / beta ^ 2) :=
  two_laws_likely_loglogistic h ha hb hl gam hmeas hmeas' hpos hs (law_id _)

end loglogistic

end Surpyval.TwoLawsTable

#print axioms Surpyval.TwoLawsTable.two_laws_lognormal_means
#print axioms Surpyval.TwoLawsTable.two_laws_lognormal_logs
#print axioms Surpyval.TwoLawsTable.two_laws_lognormal_likely
#print axioms Surpyval.TwoLawsTable.two_laws_loglogistic_means
#print axioms Surpyval.TwoLawsTable.two_laws_loglogistic_logs
#print axioms Surpyval.TwoLawsTable.two_laws_loglogistic_likely
