import SurpyvalProofs.OneWayWeibull
import SurpyvalProofs.LateGumbel

/-!
# When to stop, for a Gumbel and a GumbelLEV

Theorem 4 of `docs/proofs/weibull_one_way.rst` for the two families whose `exp (age)`, or `exp (-age)`, has a Weibull's law. `S` holds all units and `D` those that failed at the known age `x i`.
For a Gumbel the others were still running at `x i`; for a GumbelLEV they were found failed at it. No unit came late. `n i` is a count or a weight.

* `gumbel_is_weibull`: with `a = exp mu` and `b = 1 / sigma` the log-likelihood is that of the Weibull for the ages `exp (x i)`, and a number that does not hang on the law.
* `gumbel_stop_bound`: what any Gumbel can have more than the best one of the spread in hand. `lev_stop_bound`: the same for a GumbelLEV, with the ages turned round.
-/

open Real Set Finset

namespace Surpyval.GumbelStop

open LateGumbel

variable {ι : Type*} [DecidableEq ι] {S D : Finset ι} {n x : ι → ℝ}

/-- The log-likelihood of a Gumbel on failures at known ages and units still running. -/
noncomputable def gumbelSum (S D : Finset ι) (n x : ι → ℝ) (mu sigma : ℝ) : ℝ :=
  ∑ i ∈ S, n i * if i ∈ D then log (gumbelDens mu sigma (x i)) else log (gumbelSurv mu sigma (x i))

/-- The log-likelihood of a GumbelLEV on failures at known ages and units found failed. -/
noncomputable def levSum (S D : Finset ι) (n x : ι → ℝ) (mu sigma : ℝ) : ℝ :=
  ∑ i ∈ S, n i * if i ∈ D then log (levDens mu sigma (x i)) else log (levFail mu sigma (x i))

/-- A GumbelLEV is a Gumbel of the ages turned round. -/
theorem lev_sum_is_gumbel (mu sigma : ℝ) : levSum S D n x mu sigma = gumbelSum S D n (fun i => -x i) (-mu) sigma := by
  unfold levSum gumbelSum levDens gumbelDens levFail gumbelSurv
  refine sum_congr rfl fun i _ => ?_
  simp only [show -x i - -mu = -(x i - mu) by ring]

/-- The look at the shape `b = 1 / sigma` in the ages of a Gumbel: `q`, with `u i` the age less the mean age of the failures. The sum over all units of `n e ^ (u / sigma) (u / sigma - 1)`, over that of
`n e ^ (u / sigma)`. -/
noncomputable def look (S D : Finset ι) (n x : ι → ℝ) (sigma : ℝ) : ℝ :=
  (∑ i ∈ S, n i * exp ((x i - (∑ j ∈ D, n j * x j) / ∑ j ∈ D, n j) / sigma) * ((x i - (∑ j ∈ D, n j * x j) / ∑ j ∈ D, n j) / sigma - 1)) /
    ∑ i ∈ S, n i * exp ((x i - (∑ j ∈ D, n j * x j) / ∑ j ∈ D, n j) / sigma)

omit [DecidableEq ι] in
lemma centred_exp (i : ι) : centred D n (fun i => exp (x i)) i = x i - (∑ j ∈ D, n j * x j) / ∑ j ∈ D, n j := by
  unfold centred meanLogX; simp only [log_exp]

omit [DecidableEq ι] in
lemma look_eq (sigma : ℝ) : look S D n x sigma = shapeP S n (centred D n fun i => exp (x i)) (1 / sigma) / expSum S n (centred D n fun i => exp (x i)) (1 / sigma) := by
  have e : ∀ y : ℝ, 1 / sigma * y = y / sigma := fun y => by ring
  unfold look shapeP expSum
  simp only [centred_exp, e, mul_assoc]

omit [DecidableEq ι] in
lemma power (mu sigma y : ℝ) : (exp y / exp mu) ^ (1 / sigma) = exp ((y - mu) / sigma) := by
  rw [← exp_sub, ← exp_mul]; congr 1; ring

variable (hDS : D ⊆ S) (hD : D.Nonempty) (hn : ∀ i ∈ S, 0 < n i)

include hDS

/-- A Gumbel's log-likelihood by the ages. -/
lemma gumbelSum_eq (mu : ℝ) {sigma : ℝ} (hs : 0 < sigma) :
    gumbelSum S D n x mu sigma = ∑ i ∈ D, n i * (log (1 / sigma) + (x i - mu) / sigma) - ∑ i ∈ S, n i * exp ((x i - mu) / sigma) := by
  have e : ∀ i ∈ S, (n i * if i ∈ D then log (gumbelDens mu sigma (x i)) else log (gumbelSurv mu sigma (x i))) =
      (if i ∈ D then n i * (log (1 / sigma) + (x i - mu) / sigma) else 0) - n i * exp ((x i - mu) / sigma) := fun i _ => by
    split_ifs
    · rw [gumbelDens, log_mul (by positivity) (exp_pos _).ne', log_exp]; ring
    · rw [gumbelSurv, log_exp]; ring
  rw [gumbelSum, sum_congr rfl e, sum_sub_distrib, ← sum_filter, filter_mem_eq_inter, Finset.inter_eq_right.mpr hDS]

include hD hn

/-- **A Gumbel is a Weibull of `exp (age)`**: with the scale `exp mu` and the shape `1 / sigma`, but for the sum of the ages of the failures. -/
theorem gumbel_is_weibull (mu : ℝ) {sigma : ℝ} (hs : 0 < sigma) :
    gumbelSum S D n x mu sigma = logLik (runningRows S D n fun i => exp (x i)) (exp mu) (1 / sigma) + ∑ i ∈ D, n i * x i := by
  have hr : 0 < ∑ i ∈ D, n i := sum_pos (fun i hi => hn i (hDS hi)) hD
  have E0 : 0 < expSum S n (centred D n fun i => exp (x i)) (1 / sigma) := sum_pos (fun i hi => mul_pos (hn i hi) (exp_pos _)) (hD.mono hDS)
  rw [gumbelSum_eq hDS mu hs, running_logLik hDS hD hn (fun i _ => exp_pos _) (exp_pos mu) (by positivity)]
  simp only [power]
  set m := (∑ j ∈ D, n j * x j) / ∑ j ∈ D, n j with hm
  have e1 : meanLogX D n (fun i => exp (x i)) = m := by unfold meanLogX; simp only [log_exp, hm]
  have e2 : ∑ i ∈ S, n i * exp ((x i - mu) / sigma) = exp ((m - mu) / sigma) * expSum S n (centred D n fun i => exp (x i)) (1 / sigma) := by
    unfold expSum; rw [mul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [centred_exp, ← hm, show (x i - mu) / sigma = (m - mu) / sigma + 1 / sigma * (x i - m) by ring, exp_add]; ring
  have e3 : ∑ i ∈ D, n i * x i = (∑ i ∈ D, n i) * m := by rw [hm]; field_simp
  have e4 : ∑ i ∈ D, n i * (log (1 / sigma) + (x i - mu) / sigma) = (∑ i ∈ D, n i) * (log (1 / sigma) + (m - mu) / sigma) := by
    have : ∀ i ∈ D, n i * (log (1 / sigma) + (x i - mu) / sigma) = n i * (log (1 / sigma) - mu / sigma) + n i * x i * (1 / sigma) := fun i _ => by ring
    rw [sum_congr rfl this, sum_add_distrib, ← sum_mul, ← sum_mul, e3]; ring
  rw [e4, e1, e3, e2, log_mul (exp_pos _).ne' E0.ne', log_exp]; ring

/-- **When to stop, for a Gumbel.** Failures at known ages and units still running, watched from the start, some unit older than the mean age of the failures. Let `mu` be the best one for the spread
`sigma` in hand (`hsum`), and `q` the look at it, above -1. No Gumbel has a log-likelihood higher than this by more than `r q ^ 2 / (1 + q)`, `r` the number of failures. -/
theorem gumbel_stop_bound (hM : ∃ i ∈ S, (∑ j ∈ D, n j * x j) / ∑ j ∈ D, n j < x i) {mu sigma : ℝ} (hs : 0 < sigma)
    (hsum : ∑ i ∈ S, n i * exp ((x i - mu) / sigma) = ∑ i ∈ D, n i) (hq : -1 < look S D n x sigma) {mu' sigma' : ℝ} (hs' : 0 < sigma') :
    gumbelSum S D n x mu' sigma' ≤ gumbelSum S D n x mu sigma + (∑ i ∈ D, n i) * (look S D n x sigma ^ 2 / (1 + look S D n x sigma)) := by
  rw [gumbel_is_weibull hDS hD hn mu' hs', gumbel_is_weibull hDS hD hn mu hs]
  have := stop_bound hDS hD hn (x := fun i => exp (x i)) (fun i _ => exp_pos _)
    (by obtain ⟨i, hi, h⟩ := hM; exact ⟨i, hi, by rw [centred_exp]; linarith⟩)
    (exp_pos mu) (b := 1 / sigma) (by positivity) (by simp only [power]; exact hsum) (look_eq sigma) hq (exp_pos mu') (b' := 1 / sigma') (by positivity)
  linarith

/-- **When to stop, for a GumbelLEV.** Failures at known ages and units found failed, some unit younger than the mean age of the failures. `mu` is the best one for the spread `sigma`, and `q` the look at the ages
turned round. -/
theorem lev_stop_bound (hM : ∃ i ∈ S, x i < (∑ j ∈ D, n j * x j) / ∑ j ∈ D, n j) {mu sigma : ℝ} (hs : 0 < sigma)
    (hsum : ∑ i ∈ S, n i * exp (-(x i - mu) / sigma) = ∑ i ∈ D, n i) (hq : -1 < look S D n (fun i => -x i) sigma) {mu' sigma' : ℝ} (hs' : 0 < sigma') :
    levSum S D n x mu' sigma' ≤
      levSum S D n x mu sigma + (∑ i ∈ D, n i) * (look S D n (fun i => -x i) sigma ^ 2 / (1 + look S D n (fun i => -x i) sigma)) := by
  rw [lev_sum_is_gumbel, lev_sum_is_gumbel]
  refine gumbel_stop_bound hDS hD hn ?_ hs ?_ hq hs'
  · obtain ⟨i, hi, h⟩ := hM
    exact ⟨i, hi, by simp only [mul_neg, sum_neg_distrib, neg_div]; linarith⟩
  · rw [← hsum]
    exact sum_congr rfl fun i _ => by rw [show -x i - -mu = -(x i - mu) by ring]

end Surpyval.GumbelStop

#print axioms Surpyval.GumbelStop.lev_sum_is_gumbel
#print axioms Surpyval.GumbelStop.gumbel_is_weibull
#print axioms Surpyval.GumbelStop.gumbel_stop_bound
#print axioms Surpyval.GumbelStop.lev_stop_bound
