import SurpyvalProofs.TwoLawsScore

/-!
# Maximum likelihood for a LogLogistic regression, in large samples: one sample

For the row "maximum likelihood" of Theorem 5 of `docs/proofs/regressions_by_moments_two_laws.rst`. The unit `k` has the
standard Logistic `w k = beta (log x k - u k θ)` at the true parameters. A place `(b, theta)` is written as
`b = beta + q` and `g = b (theta - truth)`, so that its own standard ages are `w k + q w k / beta - u k g`.
-/

open Real Set Filter Topology Matrix
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.TwoLawsSample Surpyval.TwoLawsScore

namespace Surpyval.TwoLawsMostLikely

/-- The log-likelihood of the first `N` units of a LogLogistic regression with the scale `e^(u θ)` and the shape
`b`: the sum of the logs of the densities. -/
noncomputable def logLikLL {p : ℕ} (x : ℕ → ℝ) (z : ℕ → Fin p → ℝ) (N : ℕ) (theta : Fin (p + 1) → ℝ) (b : ℝ) : ℝ :=
  ∑ k ∈ Finset.range N, log (TwoLawsMoments.logLogisDens (exp (withOne (z k) ⬝ᵥ theta)) b (x k))

/-- No LogLogistic regression is more likely. -/
def MostLikely {p : ℕ} (x : ℕ → ℝ) (z : ℕ → Fin p → ℝ) (N : ℕ) (theta : Fin (p + 1) → ℝ) (b : ℝ) : Prop :=
  0 < b ∧ ∀ v c, 0 < c → logLikLL x z N v c ≤ logLikLL x z N theta b

variable {p : ℕ} {w : ℕ → ℝ} {z : ℕ → Fin p → ℝ} {truth : Fin (p + 1) → ℝ} {beta : ℝ}

/-- the age that goes with a standard one -/
noncomputable def ageFrom (truth : Fin (p + 1) → ℝ) (beta : ℝ) (w : ℕ → ℝ) (z : ℕ → Fin p → ℝ) (k : ℕ) : ℝ :=
  exp (withOne (z k) ⬝ᵥ truth + w k / beta)

/-- the standard age at the place `(q, g)`, less the true one -/
noncomputable def move (beta : ℝ) (w : ℕ → ℝ) (z : ℕ → Fin p → ℝ) (q : ℝ) (g : Fin (p + 1) → ℝ) (k : ℕ) : ℝ :=
  q * (w k / beta) - withOne (z k) ⬝ᵥ g

lemma dens_form {a b x : ℝ} (ha : 0 < a) (hb : 0 < b) (hx : 0 < x) :
    log (TwoLawsMoments.logLogisDens a b x) = log b - log x + logDens (b * (log x - log a)) := by
  have h1 : (x / a) ^ b = exp (b * (log x - log a)) := by
    rw [rpow_def_of_pos (by positivity), log_div hx.ne' ha.ne']; ring_nf
  have h2 : TwoLawsMoments.logLogisDens a b x =
      b / x * (exp (b * (log x - log a)) / (1 + exp (b * (log x - log a))) ^ 2) := by
    rw [TwoLawsMoments.logLogisDens, h1, rpow_sub_one (by positivity), h1]; field_simp
  rw [h2, log_mul (by positivity) (by positivity), log_div hb.ne' hx.ne',
    log_div (exp_pos _).ne' (by positivity), log_exp, log_pow, logDens]
  push_cast; ring

/-- The log-likelihood at the place `(q, g)`. -/
lemma lik_at (hb : 0 < beta) {q : ℝ} (hq : 0 < beta + q) (g : Fin (p + 1) → ℝ) (N : ℕ) :
    logLikLL (ageFrom truth beta w z) z N (truth + (beta + q)⁻¹ • g) (beta + q) =
      ∑ k ∈ Finset.range N, (log (beta + q) + logDens (w k + move beta w z q g k)) -
        ∑ k ∈ Finset.range N, log (ageFrom truth beta w z k) := by
  rw [logLikLL, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  have h0 : 0 < ageFrom truth beta w z k := exp_pos _
  rw [dens_form (exp_pos _) hq h0]
  have h1 : (beta + q) * (log (ageFrom truth beta w z k) -
      log (exp (withOne (z k) ⬝ᵥ (truth + (beta + q)⁻¹ • g)))) = w k + move beta w z q g k := by
    rw [ageFrom, log_exp, log_exp, dotProduct_add, dotProduct_smul, smul_eq_mul, move]
    field_simp; ring
  rw [h1]; ring

/-- A slope along one line. -/
lemma sum_slope (N : ℕ) {A : ℝ → ℝ} {A' s : ℝ} (hA : HasDerivAt A A' s) (m u : ℕ → ℝ) :
    HasDerivAt (fun t => ∑ k ∈ Finset.range N, (A t + logDens (m k + u k * t)))
      (∑ k ∈ Finset.range N, (A' + psi (m k + u k * s) * u k)) s := by
  refine HasDerivAt.fun_sum fun k _ => ?_
  have h1 : HasDerivAt (fun t : ℝ => m k + u k * t) (u k) s :=
    (((hasDerivAt_id s).const_mul (u k)).const_add (m k)).congr_deriv (by ring)
  exact hA.add ((hasDerivAt_logDens _).comp s h1)

/-- the log-likelihood as a function of `(q, g)`, but for a number that is the same everywhere -/
noncomputable def hill (beta : ℝ) (w : ℕ → ℝ) (z : ℕ → Fin p → ℝ) (N : ℕ) (q : ℝ) (g : Fin (p + 1) → ℝ) : ℝ :=
  ∑ k ∈ Finset.range N, (log (beta + q) + logDens (w k + move beta w z q g k))

/-- The most likely place is the highest of `(q, g)`. -/
lemma hill_top (hb : 0 < beta) {N : ℕ} {theta : Fin (p + 1) → ℝ} {b : ℝ}
    (h : MostLikely (ageFrom truth beta w z) z N theta b) {q' : ℝ} (g' : Fin (p + 1) → ℝ)
    (hq' : 0 < beta + q') :
    hill beta w z N q' g' ≤ hill beta w z N (b - beta) (b • (theta - truth)) := by
  obtain ⟨hb0, hbest⟩ := h
  have hbq : beta + (b - beta) = b := by ring
  have hth : truth + (beta + (b - beta))⁻¹ • (b • (theta - truth)) = theta := by
    rw [hbq, smul_smul, inv_mul_cancel₀ hb0.ne', one_smul]; abel
  have h1 := hbest (truth + (beta + q')⁻¹ • g') (beta + q') hq'
  have h2 := lik_at (truth := truth) (w := w) (z := z) hb (q := b - beta) (by rw [hbq]; exact hb0)
    (b • (theta - truth)) N
  rw [hth, hbq] at h2
  rw [h2, lik_at hb hq'] at h1
  have h3 : hill beta w z N (b - beta) (b • (theta - truth)) = ∑ k ∈ Finset.range N,
      (log b + logDens (w k + move beta w z (b - beta) (b • (theta - truth)) k)) := by rw [hill, hbq]
  rw [h3, hill]; linarith

/-- At the highest place both slopes are 0. -/
lemma slopes_at_top {N : ℕ} {q : ℝ} {g : Fin (p + 1) → ℝ} (hq : 0 < beta + q)
    (h : ∀ q' g', 0 < beta + q' → hill beta w z N q' g' ≤ hill beta w z N q g) :
    (∀ i, ∑ k ∈ Finset.range N, psi (w k + move beta w z q g k) * withOne (z k) i = 0) ∧
    ∑ k ∈ Finset.range N, (1 / (beta + q) + psi (w k + move beta w z q g k) * (w k / beta)) = 0 := by
  constructor
  · intro i
    have h1 : ∀ t : ℝ, hill beta w z N q (g + Pi.single i t) = ∑ k ∈ Finset.range N,
        (log (beta + q) + logDens ((w k + move beta w z q g k) + -withOne (z k) i * t)) := by
      intro t; rw [hill]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [move, move, dotProduct_add, dotProduct_single]; ring_nf
    have h2 := sum_slope N (hasDerivAt_const (0 : ℝ) (log (beta + q)))
      (fun k => w k + move beta w z q g k) fun k => -withOne (z k) i
    simp only [← h1] at h2
    have h5 : ∀ t : ℝ, hill beta w z N q (g + Pi.single i t) ≤ hill beta w z N q (g + Pi.single i 0) := by
      intro t; rw [Pi.single_zero, add_zero]; exact h q _ hq
    have h6 : IsLocalMax (fun t : ℝ => hill beta w z N q (g + Pi.single i t)) 0 := Eventually.of_forall h5
    have h7 := h6.hasDerivAt_eq_zero h2
    simp only [mul_zero, add_zero, zero_add, mul_neg, Finset.sum_neg_distrib, neg_eq_zero] at h7
    exact h7
  · have h1 : ∀ t : ℝ, hill beta w z N t g = ∑ k ∈ Finset.range N,
        (log (beta + t) + logDens ((w k - withOne (z k) ⬝ᵥ g) + w k / beta * t)) := by
      intro t; rw [hill]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [move]; ring_nf
    have h3 : HasDerivAt (fun t : ℝ => log (beta + t)) (1 / (beta + q)) q :=
      ((hasDerivAt_id q).const_add beta).log hq.ne'
    have h2 := sum_slope N h3 (fun k => w k - withOne (z k) ⬝ᵥ g) fun k => w k / beta
    simp only [← h1] at h2
    have h6 : IsLocalMax (fun t : ℝ => hill beta w z N t g) q := by
      have h8 : ∀ᶠ t in 𝓝 q, 0 < beta + t :=
        ((continuous_const.add continuous_id).tendsto q).eventually (lt_mem_nhds hq)
      filter_upwards [h8] with t ht using h t g ht
    rw [← h6.hasDerivAt_eq_zero h2]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [move]; ring_nf

/-- At the most likely place both slopes are 0. -/
lemma slopes_zero (hb : 0 < beta) {N : ℕ} {theta : Fin (p + 1) → ℝ} {b : ℝ}
    (h : MostLikely (ageFrom truth beta w z) z N theta b) :
    (∀ i, ∑ k ∈ Finset.range N,
      psi (w k + move beta w z (b - beta) (b • (theta - truth)) k) * withOne (z k) i = 0) ∧
    ∑ k ∈ Finset.range N, (1 / (beta + (b - beta)) +
      psi (w k + move beta w z (b - beta) (b • (theta - truth)) k) * (w k / beta)) = 0 :=
  slopes_at_top (by have := h.1; linarith) fun _ g' hq' => hill_top hb h g' hq'

end Surpyval.TwoLawsMostLikely

#print axioms Surpyval.TwoLawsMostLikely.slopes_zero
