import SurpyvalProofs.TwoLawsLeast
import SurpyvalProofs.TwoLawsShape

/-!
# The LogNormal regression by moments

`docs/proofs/regressions_by_moments_two_laws.rst`, "By moments", the LogNormal: the coefficients of least squares on
the logs with the mean of the squares for `sigma²` are the one answer of maximum likelihood; and the spread that the
mean and the variance of the ages would give is below `√(log N)`.
-/

open Real Set Filter Topology Matrix
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.RegressionsByMomentsShape Surpyval.TwoLawsLeast Surpyval.TwoLawsShape

namespace Surpyval.TwoLawsNormalFit

variable {ι : Type*} [Fintype ι] [Nonempty ι] {p : ℕ} {n x : ι → ℝ} {z : ι → Fin p → ℝ}

/-- The log of the likelihood of a LogNormal regression: at each age the log of the density of an age whose log is
normal with the mean `θ0 + γ z` and the spread `s`. -/
noncomputable def logLik (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) (s : ℝ) : ℝ :=
  ∑ i, n i * log (1 / (x i * s * √(2 * π)) * exp (-((log (x i) - eta z theta i) / s) ^ 2 / 2))

lemma logLik_eq (hx : ∀ i, 0 < x i) (theta : Fin (p + 1) → ℝ) {s : ℝ} (hs : 0 < s) :
    logLik n x z theta s = ∑ i, n i * (-log (x i) - log √(2 * π)) - (∑ i, n i) * log s -
      squares n x z theta / (2 * s ^ 2) := by
  rw [logLik, squares, Finset.sum_div, Finset.sum_mul, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have := hx i
  rw [log_mul (by positivity) (exp_pos _).ne', log_exp, one_div, log_inv, log_mul (by positivity) (by positivity),
    log_mul (hx i).ne' hs.ne']
  field_simp; ring

/-- "By moments, the LogNormal" of regressions_by_moments_two_laws.rst: if the covariates do not explain every age,
a LogNormal regression is most likely exactly when its coefficients are those of least squares on the logs and its
`sigma²` is the mean of the squares that are left. -/
theorem two_laws_lognormal_moments_likely (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i)
    (hexp : ¬Explained x z) {theta : Fin (p + 1) → ℝ} {s : ℝ} (hs : 0 < s) :
    (∀ v s', 0 < s' → logLik n x z v s' ≤ logLik n x z theta s) ↔
      IsLeast n x z theta ∧ s ^ 2 = squares n x z theta / ∑ i, n i := by
  set N := ∑ i, n i with hN
  have hN0 : 0 < N := Finset.sum_pos (fun i _ => hn i) Finset.univ_nonempty
  have hQ : ∀ v, 0 < squares n x z v := fun v => by
    refine lt_of_le_of_ne (Finset.sum_nonneg fun i _ => by have := hn i; positivity) fun h => hexp ⟨v, fun i => ?_⟩
    have h2 := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => by have := hn i; positivity).mp h.symm i (Finset.mem_univ i)
    rw [mul_eq_zero, or_iff_right (hn i).ne', sq_eq_zero_iff] at h2
    linarith
  -- at the same coefficients the best spread is the mean of the squares, and no other
  have key : ∀ v s', 0 < s' → s' ^ 2 ≠ squares n x z v / N →
      logLik n x z v s' < logLik n x z v (√(squares n x z v / N)) := by
    intro v s' hs' hne
    have hq := hQ v
    have h0 : 0 < squares n x z v / N := div_pos hq hN0
    rw [logLik_eq hx v hs', logLik_eq hx v (sqrt_pos.mpr h0), sq_sqrt h0.le, log_sqrt h0.le]
    have h1 : squares n x z v / N / s' ^ 2 ≠ 1 := fun h => hne ((div_eq_one_iff_eq (by positivity)).mp h).symm
    have h2 := log_lt_sub_one_of_pos (by positivity) h1
    rw [log_div h0.ne' (by positivity), log_pow] at h2
    have h3 : squares n x z v / (2 * (squares n x z v / N)) = N / 2 := by field_simp
    have h4 : squares n x z v / (2 * s' ^ 2) = N / 2 * (squares n x z v / N / s' ^ 2) := by field_simp
    rw [h3, h4]
    push_cast at h2
    have h5 := mul_lt_mul_of_pos_left h2 (half_pos hN0)
    linarith
  constructor
  · intro h
    have hsq : s ^ 2 = squares n x z theta / N := by
      by_contra hne
      exact absurd (h theta _ (sqrt_pos.mpr (div_pos (hQ theta) hN0))) (not_le.mpr (key theta s hs hne))
    refine ⟨fun v => ?_, hsq⟩
    have h1 := h v s hs
    rw [logLik_eq hx v hs, logLik_eq hx theta hs, sub_le_sub_iff_left, div_le_div_iff_of_pos_right (by positivity)] at h1
    exact h1
  · rintro ⟨hl, hsq⟩ v s' hs'
    have h1 : logLik n x z v s' ≤ logLik n x z theta s' := by
      rw [logLik_eq hx v hs', logLik_eq hx theta hs']
      exact sub_le_sub_left (div_le_div_of_nonneg_right (hl v) (by positivity)) _
    refine h1.trans ?_
    have h2 : s = √(squares n x z theta / N) := by rw [← hsq, sqrt_sq hs.le]
    by_cases hne : s' ^ 2 = squares n x z theta / N
    · have : s' = s := by rw [h2, ← hne, sqrt_sq hs'.le]
      rw [this]
    · rw [h2]; exact (key theta s' hs' hne).le

/-- "By moments, the LogNormal" of regressions_by_moments_two_laws.rst: there is exactly one most likely LogNormal
regression if the covariates do not explain every age. -/
theorem two_laws_lognormal_moments_one (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (hexp : ¬Explained x z) :
    ∃! best : (Fin (p + 1) → ℝ) × ℝ, 0 < best.2 ∧
      ∀ v s', 0 < s' → logLik n x z v s' ≤ logLik n x z best.1 best.2 := by
  have hN0 : 0 < ∑ i, n i := Finset.sum_pos (fun i _ => hn i) Finset.univ_nonempty
  obtain ⟨theta, hl, hu⟩ := two_laws_one_least (x := x) hn hR
  have hq : 0 < squares n x z theta := by
    refine lt_of_le_of_ne (Finset.sum_nonneg fun i _ => by have := hn i; positivity) fun h => hexp ⟨theta, fun i => ?_⟩
    have h2 := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => by have := hn i; positivity).mp h.symm i (Finset.mem_univ i)
    rw [mul_eq_zero, or_iff_right (hn i).ne', sq_eq_zero_iff] at h2
    linarith
  have h0 := div_pos hq hN0
  refine ⟨(theta, √(squares n x z theta / ∑ i, n i)), ⟨sqrt_pos.mpr h0,
    (two_laws_lognormal_moments_likely hn hx hexp (sqrt_pos.mpr h0)).mpr ⟨hl, sq_sqrt h0.le⟩⟩, ?_⟩
  rintro ⟨v, s⟩ ⟨hs, hb⟩
  obtain ⟨h1, h2⟩ := (two_laws_lognormal_moments_likely hn hx hexp hs).mp hb
  obtain rfl := hu v h1
  exact Prod.ext rfl (by rw [← h2, sqrt_sq hs.le])

/-- "By moments, the LogNormal" of regressions_by_moments_two_laws.rst, the remark in brackets: the spread
`√(log (1 + V))` that the mean and the variance of the ages would give is below `√(log N)`. -/
theorem two_laws_lognormal_spread_bound (hn : ∀ i, 1 ≤ n i) (hN : 2 ≤ ∑ i, n i) (hx : ∀ i, 0 < x i)
    {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) :
    √(log (1 + ratioVariance n x z best)) < √(log (∑ i, n i)) := by
  have h1 := two_laws_variance_bound hn hN hx hb
  have h2 : 0 ≤ ratioVariance n x z best :=
    div_nonneg (Finset.sum_nonneg fun i _ => mul_nonneg (zero_le_one.trans (hn i)) (sq_nonneg _)) (by linarith)
  exact sqrt_lt_sqrt (log_nonneg (by linarith)) (log_lt_log (by linarith) (by linarith))

end Surpyval.TwoLawsNormalFit

#print axioms Surpyval.TwoLawsNormalFit.two_laws_lognormal_moments_likely
#print axioms Surpyval.TwoLawsNormalFit.two_laws_lognormal_moments_one
#print axioms Surpyval.TwoLawsNormalFit.two_laws_lognormal_spread_bound
