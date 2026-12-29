import Mathlib

/-!
# Failures alone: a Normal, a LogNormal, and the variance of a Beta

Failures at known ages `x i`, each with a count or a weight `n i` above 0, and nothing else.

* `normal_failures_best`: the best Normal has the mean of the ages, and the root of their mean square distance from it for its spread. No other is as good. It asks for two different ages: `spread_pos_iff`.
* `lognormal_failures_best`: the same for the logs of the ages and a LogNormal.
* `failures_one_age_no_limit`: at one age alone the log-likelihood of a Normal has no upper limit.
* `beta_variance_room`: ages between 0 and 1 that are not all alike have a variance above 0 and below `m (1 - m)`, `m` their mean. So there is a Beta with that mean and that variance.
-/

open Real Finset

namespace Surpyval.FailuresAlone

variable {ι : Type*} {S : Finset ι} {n x : ι → ℝ}

/-- The mean of the ages. -/
noncomputable def meanAge (S : Finset ι) (n x : ι → ℝ) : ℝ := (∑ i ∈ S, n i * x i) / ∑ i ∈ S, n i

/-- Their mean square distance from it. -/
noncomputable def varAge (S : Finset ι) (n x : ι → ℝ) : ℝ := (∑ i ∈ S, n i * (x i - meanAge S n x) ^ 2) / ∑ i ∈ S, n i

/-- `Normal.df` -/
noncomputable def normalDens (mu sigma x : ℝ) : ℝ := exp (-((x - mu) / sigma) ^ 2 / 2) / (sigma * √(2 * π))

/-- `LogNormal.df` -/
noncomputable def lognormalDens (mu sigma x : ℝ) : ℝ := exp (-((log x - mu) / sigma) ^ 2 / 2) / (x * sigma * √(2 * π))

/-- The log-likelihood of failures alone. -/
noncomputable def failLik (S : Finset ι) (n x : ι → ℝ) (f : ℝ → ℝ) : ℝ := ∑ i ∈ S, n i * log (f (x i))

variable (hn : ∀ i ∈ S, 0 < n i)

include hn

lemma total_pos (hS : S.Nonempty) : 0 < ∑ i ∈ S, n i := sum_pos hn hS

omit hn in
lemma about_mean (hN : ∑ i ∈ S, n i ≠ 0) (mu : ℝ) :
    ∑ i ∈ S, n i * (x i - mu) ^ 2 = (∑ i ∈ S, n i) * (varAge S n x + (meanAge S n x - mu) ^ 2) := by
  have h0 : ∑ i ∈ S, n i * (x i - meanAge S n x) = 0 := by
    simp only [mul_sub, sum_sub_distrib, ← sum_mul]
    unfold meanAge; field_simp; ring
  have e : ∀ i ∈ S, n i * (x i - mu) ^ 2 =
      n i * (x i - meanAge S n x) ^ 2 + 2 * (meanAge S n x - mu) * (n i * (x i - meanAge S n x)) + n i * (meanAge S n x - mu) ^ 2 := fun i _ => by ring
  rw [sum_congr rfl e, sum_add_distrib, sum_add_distrib, ← mul_sum, h0, ← sum_mul]
  unfold varAge; field_simp; ring

/-- The spread is above 0 exactly if there are two different ages. -/
theorem spread_pos_iff : 0 < varAge S n x ↔ ∃ i ∈ S, ∃ j ∈ S, x i ≠ x j := by
  constructor
  · intro h
    by_contra hc
    push Not at hc
    rcases S.eq_empty_or_nonempty with rfl | ⟨j, hj⟩
    · simp [varAge] at h
    · have hN := total_pos hn ⟨j, hj⟩
      have hm : meanAge S n x = x j := by
        unfold meanAge
        rw [sum_congr rfl fun i hi => by rw [hc i hi j hj], ← sum_mul]; field_simp
      have : varAge S n x = 0 := by
        unfold varAge
        rw [sum_eq_zero fun i hi => by rw [hm, hc i hi j hj]; ring, zero_div]
      linarith
  · rintro ⟨i, hi, j, hj, hij⟩
    have hN := total_pos hn ⟨i, hi⟩
    refine div_pos ?_ hN
    have nn : ∀ k ∈ S, 0 ≤ n k * (x k - meanAge S n x) ^ 2 := fun k hk => mul_nonneg (hn k hk).le (sq_nonneg _)
    by_cases h : x i = meanAge S n x
    · exact sum_pos' nn ⟨j, hj, mul_pos (hn j hj) (pow_pos_of_ne (sub_ne_zero.mpr fun e => hij (h.trans e.symm)))⟩
    · exact sum_pos' nn ⟨i, hi, mul_pos (hn i hi) (pow_pos_of_ne (sub_ne_zero.mpr h))⟩
where
  pow_pos_of_ne {y : ℝ} (h : y ≠ 0) : 0 < y ^ 2 := by positivity

omit hn in
/-- The log-likelihood by the mean and the spread alone. -/
lemma normal_value (hN : ∑ i ∈ S, n i ≠ 0) (mu : ℝ) {sigma : ℝ} (hs : 0 < sigma) :
    failLik S n x (normalDens mu sigma) =
      -(∑ i ∈ S, n i) * ((varAge S n x + (meanAge S n x - mu) ^ 2) / (2 * sigma ^ 2) + log sigma + log √(2 * π)) := by
  have hp : 0 < √(2 * π) := sqrt_pos.mpr (by positivity)
  have e : ∀ i ∈ S, n i * log (normalDens mu sigma (x i)) =
      -(1 / (2 * sigma ^ 2)) * (n i * (x i - mu) ^ 2) - n i * (log sigma + log √(2 * π)) := fun i _ => by
    unfold normalDens
    rw [log_div (exp_pos _).ne' (by positivity), log_exp, log_mul hs.ne' hp.ne']
    field_simp
  rw [failLik, sum_congr rfl e, sum_sub_distrib, ← mul_sum, about_mean hN, ← sum_mul]
  field_simp; ring

/-- **The best Normal of failures alone.** Failures at known ages, at two different ages or more. The mean of the ages and the root of their mean square distance from it are the best mean and spread,
and any other Normal is less likely. -/
theorem normal_failures_best (h2 : ∃ i ∈ S, ∃ j ∈ S, x i ≠ x j) :
    0 < √(varAge S n x) ∧ ∀ mu sigma, 0 < sigma → (mu, sigma) ≠ (meanAge S n x, √(varAge S n x)) →
      failLik S n x (normalDens mu sigma) < failLik S n x (normalDens (meanAge S n x) √(varAge S n x)) := by
  have hv := (spread_pos_iff hn).mpr h2
  obtain ⟨i, hi, -⟩ := h2
  have hN := total_pos hn ⟨i, hi⟩
  have hr := sqrt_pos.mpr hv
  refine ⟨hr, fun mu sigma hs hne => ?_⟩
  rw [normal_value hN.ne' mu hs, normal_value hN.ne' _ hr, neg_mul, neg_mul, neg_lt_neg_iff]
  refine mul_lt_mul_of_pos_left ?_ hN
  set v := varAge S n x with hvdef
  set d := (meanAge S n x - mu) ^ 2 with hd
  have hd0 : 0 ≤ d := sq_nonneg _
  have e1 : (√v) ^ 2 = v := sq_sqrt hv.le
  have e2 : log √v = log v / 2 := log_sqrt hv.le
  have e3 : log sigma = log (sigma ^ 2) / 2 := by rw [log_pow]; push_cast; ring
  have hs2 : 0 < sigma ^ 2 := by positivity
  have e4 : log v = log (sigma ^ 2) + log (v / sigma ^ 2) := by rw [log_div hv.ne' hs2.ne']; ring
  have k : (v + d) / (2 * sigma ^ 2) = v / sigma ^ 2 / 2 + d / (2 * sigma ^ 2) := by field_simp
  rw [e1, e2, e3, e4, sub_self, zero_pow two_ne_zero, add_zero, k, show v / (2 * v) = 1 / 2 by field_simp]
  have hq : 0 < v / sigma ^ 2 := by positivity
  have hd1 : 0 ≤ d / (2 * sigma ^ 2) := by positivity
  by_cases hone : v / sigma ^ 2 = 1
  · have hvs : v = sigma ^ 2 := by rwa [div_eq_one_iff_eq hs2.ne'] at hone
    have hd' : 0 < d := by
      refine lt_of_le_of_ne hd0 fun e => hne ?_
      have : meanAge S n x - mu = 0 := by rw [hd] at e; exact pow_eq_zero_iff two_ne_zero |>.mp e.symm
      rw [hvs, sqrt_sq hs.le]; ext
      · simp only; linarith
      · rfl
    have : 0 < d / (2 * sigma ^ 2) := by positivity
    rw [hone, log_one]; linarith
  · linarith [log_lt_sub_one_of_pos hq hone]

/-- **The best LogNormal of failures alone**: the same with the logs of the ages. -/
theorem lognormal_failures_best (hx : ∀ i ∈ S, 0 < x i) (h2 : ∃ i ∈ S, ∃ j ∈ S, x i ≠ x j) :
    0 < √(varAge S n fun i => log (x i)) ∧ ∀ mu sigma, 0 < sigma →
      (mu, sigma) ≠ (meanAge S n fun i => log (x i), √(varAge S n fun i => log (x i))) →
      failLik S n x (lognormalDens mu sigma) <
        failLik S n x (lognormalDens (meanAge S n fun i => log (x i)) √(varAge S n fun i => log (x i))) := by
  have h2' : ∃ i ∈ S, ∃ j ∈ S, log (x i) ≠ log (x j) := by
    obtain ⟨i, hi, j, hj, h⟩ := h2
    exact ⟨i, hi, j, hj, fun e => h (log_injOn_pos (hx i hi) (hx j hj) e)⟩
  obtain ⟨hr, best⟩ := normal_failures_best (x := fun i => log (x i)) hn h2'
  have e : ∀ mu sigma, 0 < sigma → failLik S n x (lognormalDens mu sigma) =
      failLik S n (fun i => log (x i)) (normalDens mu sigma) - ∑ i ∈ S, n i * log (x i) := fun mu sigma hs => by
    have hp : 0 < √(2 * π) := sqrt_pos.mpr (by positivity)
    unfold failLik
    rw [← sum_sub_distrib]
    refine sum_congr rfl fun i hi => ?_
    have := hx i hi
    rw [show lognormalDens mu sigma (x i) = normalDens mu sigma (log (x i)) / x i by unfold lognormalDens normalDens; field_simp,
      log_div (by unfold normalDens; positivity) this.ne']
    ring
  refine ⟨hr, fun mu sigma hs hne => ?_⟩
  rw [e mu sigma hs, e _ _ hr]
  linarith [best mu sigma hs hne]

/-- All failures at one age: the log-likelihood of a Normal has no upper limit. -/
theorem failures_one_age_no_limit (hS : S.Nonempty) {t : ℝ} (ht : ∀ i ∈ S, x i = t) (M : ℝ) :
    ∃ sigma, 0 < sigma ∧ M < failLik S n x (normalDens t sigma) := by
  have hN := total_pos hn hS
  have hm : meanAge S n x = t := by
    unfold meanAge; rw [sum_congr rfl fun i hi => by rw [ht i hi], ← sum_mul]; field_simp
  have hv : varAge S n x = 0 := by
    unfold varAge; rw [sum_eq_zero fun i hi => by rw [hm, ht i hi]; ring, zero_div]
  set N := ∑ i ∈ S, n i
  refine ⟨exp (-(M + 1) / N - log √(2 * π)), exp_pos _, ?_⟩
  rw [normal_value hN.ne' _ (exp_pos _), hm, hv, log_exp]
  have : -N * ((0 + (t - t) ^ 2) / (2 * exp (-(M + 1) / N - log √(2 * π)) ^ 2) + (-(M + 1) / N - log √(2 * π)) + log √(2 * π)) = M + 1 := by
    field_simp; ring
  rw [this]; linarith

/-- **Ages between 0 and 1**, two of them different: their variance is above 0 and below `m (1 - m)`, `m` their mean, which is between 0 and 1. So one Beta has that mean and variance
(`DirectMomentsOthers.beta_one_member`). -/
theorem beta_variance_room (hx : ∀ i ∈ S, 0 < x i ∧ x i < 1) (h2 : ∃ i ∈ S, ∃ j ∈ S, x i ≠ x j) :
    0 < varAge S n x ∧ 0 < meanAge S n x ∧ meanAge S n x < 1 ∧ varAge S n x < meanAge S n x * (1 - meanAge S n x) := by
  refine ⟨(spread_pos_iff hn).mpr h2, ?_⟩
  obtain ⟨i, hi, -⟩ := h2
  have hN := total_pos hn ⟨i, hi⟩
  set m := meanAge S n x with hm
  have em : ∑ i ∈ S, n i * x i = (∑ i ∈ S, n i) * m := by rw [hm]; unfold meanAge; field_simp
  have a := about_mean (S := S) (n := n) (x := x) hN.ne' 0
  rw [← hm, sub_zero] at a
  have p1 : 0 < ∑ i ∈ S, n i * x i := sum_pos (fun i hi => mul_pos (hn i hi) (hx i hi).1) ⟨i, hi⟩
  have p2 : ∑ i ∈ S, n i * x i < ∑ i ∈ S, n i := sum_lt_sum_of_nonempty ⟨i, hi⟩ fun i hi => by
    have := mul_lt_mul_of_pos_left (hx i hi).2 (hn i hi); linarith
  have p3 : ∑ i ∈ S, n i * (x i - 0) ^ 2 < ∑ i ∈ S, n i * x i := sum_lt_sum_of_nonempty ⟨i, hi⟩ fun i hi =>
    mul_lt_mul_of_pos_left (by nlinarith [(hx i hi).1, (hx i hi).2]) (hn i hi)
  rw [em] at p1 p2 p3
  rw [a] at p3
  have q := lt_of_mul_lt_mul_left p3 hN.le
  refine ⟨pos_of_mul_pos_right p1 hN.le, ?_, by linarith [sq m]⟩
  by_contra hc
  nlinarith [mul_le_mul_of_nonneg_left (not_lt.mp hc) hN.le]

end Surpyval.FailuresAlone

#print axioms Surpyval.FailuresAlone.spread_pos_iff
#print axioms Surpyval.FailuresAlone.normal_failures_best
#print axioms Surpyval.FailuresAlone.lognormal_failures_best
#print axioms Surpyval.FailuresAlone.failures_one_age_no_limit
#print axioms Surpyval.FailuresAlone.beta_variance_room
