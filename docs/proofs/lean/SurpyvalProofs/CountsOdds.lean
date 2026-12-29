import Mathlib

/-!
# Proportional odds of a DiscreteWeibull

Theorem 30 of `docs/proofs/counts.rst`. The baseline survival is `e^(-H(k))`, `H(k) = e^a k^b`, and covariates `z` multiply the odds of a failure by `k` by `e^(β · z)`.
-/

open Real Set Filter Topology

namespace Surpyval.CountsOdds

/-- `e^(H(k)) - 1`, the odds of a failure by the count `k` under the baseline: 0 at `k = 0`. -/
noncomputable def baseOdds (a b : ℝ) (k : ℕ) : ℝ := exp (exp a * (k : ℝ) ^ b) - 1

/-- The chance to live longer than `k` with the odds multiplied by `e^t`; 0 at `k = ∞`. -/
noncomputable def oddsSurv (a b t : ℝ) : ℕ∞ → ℝ
  | ⊤ => 0
  | (k : ℕ) => 1 / (1 + exp t * baseOdds a b k)

variable {p : ℕ}

/-- A row: the count is after `k0` and by `k1` (`⊤` for a unit still running), with the covariates `z` and the weight `n`. A failure on trial `k` is `(k - 1, k]`. -/
structure OddsRow (p : ℕ) where
  k0 : ℕ
  k1 : ℕ∞
  z : Fin p → ℝ
  n : ℝ

def OddsRow.Legal (r : OddsRow p) : Prop := (r.k0 : ℕ∞) < r.k1 ∧ 0 < r.n

/-- It says something. -/
def OddsRow.Says (r : OddsRow p) : Prop := 0 < r.k0 ∨ r.k1 ≠ ⊤

/-- `β · z`. -/
def lin (β z : Fin p → ℝ) : ℝ := ∑ i, β i * z i

/-- The log-likelihood. -/
noncomputable def oddsLik (rows : List (OddsRow p)) (a b : ℝ) (β : Fin p → ℝ) : ℝ :=
  (rows.map fun r => r.n * log (oddsSurv a b (lin β r.z) r.k0 - oddsSurv a b (lin β r.z) r.k1)).sum

variable {a b : ℝ}

lemma base_zero (hb : 0 < b) : baseOdds a b 0 = 0 := by unfold baseOdds; rw [Nat.cast_zero, zero_rpow hb.ne', mul_zero, exp_zero, sub_self]

lemma base_mono (hb : 0 < b) {j k : ℕ} (h : j < k) : baseOdds a b j < baseOdds a b k := by
  unfold baseOdds
  have : (j : ℝ) ^ b < (k : ℝ) ^ b := rpow_lt_rpow (Nat.cast_nonneg j) (by exact_mod_cast h) hb
  linarith [exp_lt_exp.mpr (mul_lt_mul_of_pos_left this (exp_pos a))]

lemma base_nonneg (hb : 0 < b) (k : ℕ) : 0 ≤ baseOdds a b k := by
  rcases Nat.eq_zero_or_pos k with rfl | h
  · rw [base_zero hb]
  · rw [← base_zero (a := a) hb]; exact (base_mono hb h).le

/-- `log (1 + D e^t)` is strictly convex, for `D > 0`. -/
lemma soft_strict {D : ℝ} (hD : 0 < D) : StrictConvexOn ℝ univ fun t : ℝ => log (1 + exp t * D) := by
  have pos : ∀ t : ℝ, 0 < 1 + exp t * D := fun t => by have := exp_pos t; positivity
  have d : ∀ t : ℝ, HasDerivAt (fun t : ℝ => log (1 + exp t * D)) (1 - 1 / (1 + exp t * D)) t := fun t => by
    refine ((((hasDerivAt_exp t).mul_const D).const_add 1).log (pos t).ne').congr_deriv ?_
    have := (pos t).ne'; field_simp; ring
  refine StrictMonoOn.strictConvexOn_of_deriv convex_univ (fun t _ => (d t).continuousAt.continuousWithinAt) fun x _ y _ hxy => ?_
  rw [(d x).deriv, (d y).deriv]
  have h1 : 1 + exp x * D < 1 + exp y * D := by linarith [mul_lt_mul_of_pos_right (exp_lt_exp.mpr hxy) hD]
  linarith [one_div_lt_one_div_of_lt (pos x) h1]

lemma soft_convex {D : ℝ} (hD : 0 ≤ D) : ConvexOn ℝ univ fun t : ℝ => log (1 + exp t * D) := by
  rcases hD.eq_or_lt with rfl | hD
  · simpa using convexOn_const (0 : ℝ) convex_univ
  · exact (soft_strict hD).convexOn

/-- What a row adds, as a function of `t = β · z`. -/
noncomputable def oddsTerm (a b : ℝ) (r : OddsRow p) (t : ℝ) : ℝ := log (oddsSurv a b t r.k0 - oddsSurv a b t r.k1)

/-- The page's form: a linear function of `t` less one or two of the form `log (1 + e^(t + c))`. -/
lemma oddsTerm_eq (hb : 0 < b) (r : OddsRow p) (h : (r.k0 : ℕ∞) < r.k1) (t : ℝ) :
    oddsTerm a b r t = if r.k1 = ⊤ then -log (1 + exp t * baseOdds a b r.k0) else
      t + log (baseOdds a b r.k1.toNat - baseOdds a b r.k0) - log (1 + exp t * baseOdds a b r.k1.toNat) - log (1 + exp t * baseOdds a b r.k0) := by
  have pos : ∀ k : ℕ, 0 < 1 + exp t * baseOdds a b k := fun k => by have := exp_pos t; have := base_nonneg (a := a) hb k; positivity
  unfold oddsTerm
  split_ifs with h1
  · rw [h1]; change log (1 / (1 + exp t * baseOdds a b r.k0) - 0) = _
    rw [sub_zero, one_div, log_inv]
  · obtain ⟨k, hk⟩ : ∃ k : ℕ, r.k1 = k := ⟨_, (ENat.natCast_toNat h1).symm⟩
    rw [hk] at h ⊢
    have hlt : r.k0 < k := by exact_mod_cast h
    have d := sub_pos.mpr (base_mono (a := a) hb hlt)
    change log (1 / (1 + exp t * baseOdds a b r.k0) - 1 / (1 + exp t * baseOdds a b k)) = _
    have e : 1 / (1 + exp t * baseOdds a b r.k0) - 1 / (1 + exp t * baseOdds a b k) = exp t * (baseOdds a b k - baseOdds a b r.k0) / ((1 + exp t * baseOdds a b k) * (1 + exp t * baseOdds a b r.k0)) := by
      have := (pos r.k0).ne'; have := (pos k).ne'; field_simp; ring
    rw [e, log_div (mul_pos (exp_pos _) d).ne' (mul_pos (pos _) (pos _)).ne', log_mul (exp_pos _).ne' d.ne', log_mul (pos _).ne' (pos _).ne', log_exp, ENat.toNat_natCast]; ring

lemma oddsTerm_concave (hb : 0 < b) (r : OddsRow p) (h : (r.k0 : ℕ∞) < r.k1) : ConcaveOn ℝ univ (oddsTerm a b r) := by
  rw [show oddsTerm a b r = _ from funext fun t => oddsTerm_eq hb r h t]
  split_ifs with h1
  · exact (soft_convex (base_nonneg hb _)).neg
  · exact (((concaveOn_id convex_univ).add (concaveOn_const _ convex_univ)).sub (soft_convex (base_nonneg hb _))).sub (soft_convex (base_nonneg hb _))

lemma oddsTerm_strict (hb : 0 < b) (r : OddsRow p) (h : (r.k0 : ℕ∞) < r.k1) (hs : r.Says) : StrictConcaveOn ℝ univ (oddsTerm a b r) := by
  rw [show oddsTerm a b r = _ from funext fun t => oddsTerm_eq hb r h t]
  split_ifs with h1
  · have h0 : 0 < r.k0 := hs.resolve_right (not_not.mpr h1)
    exact (soft_strict (by have := base_mono (a := a) hb h0; rwa [base_zero hb] at this)).neg
  · have h0 : 0 < r.k1.toNat := by
      obtain ⟨k, hk⟩ : ∃ k : ℕ, r.k1 = k := ⟨_, (ENat.natCast_toNat h1).symm⟩
      rw [hk] at h ⊢
      have hlt : r.k0 < k := by exact_mod_cast h
      rw [ENat.toNat_natCast]; omega
    have s := soft_strict (by have := base_mono (a := a) hb h0; rwa [base_zero hb] at this : 0 < baseOdds a b r.k1.toNat)
    exact (((concaveOn_id convex_univ).add (concaveOn_const _ convex_univ)).sub_strictConvexOn s).sub_convexOn (soft_convex (base_nonneg hb _))

lemma lin_mix (β β' z : Fin p → ℝ) (s t : ℝ) : lin (s • β + t • β') z = s * lin β z + t * lin β' z := by
  unfold lin; rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring

/-- **Theorem 30** of counts.rst. At a given baseline `(a, b)` the log-likelihood is concave in the coefficients, for rows of any censoring without windows; and strictly if the covariates of the rows that say something span the space: no direction is at right angles to all of them. -/
theorem odds_one_peak (hb : 0 < b) {rows : List (OddsRow p)} (h : ∀ r ∈ rows, r.Legal) :
    ConcaveOn ℝ univ (oddsLik rows a b) ∧ ((∀ δ : Fin p → ℝ, (∀ r ∈ rows, r.Says → lin δ r.z = 0) → δ = 0) → StrictConcaveOn ℝ univ (oddsLik rows a b)) := by
  have val : ∀ β, oddsLik rows a b β = (rows.map fun r => r.n * oddsTerm a b r (lin β r.z)).sum := fun β => rfl
  have each : ∀ r ∈ rows, ∀ β β' : Fin p → ℝ, ∀ s t : ℝ, 0 ≤ s → 0 ≤ t → s + t = 1 → s * (r.n * oddsTerm a b r (lin β r.z)) + t * (r.n * oddsTerm a b r (lin β' r.z)) ≤ r.n * oddsTerm a b r (lin (s • β + t • β') r.z) := fun r hr β β' s t hs ht hst => by
    have := (oddsTerm_concave (a := a) hb r (h r hr).1).2 (mem_univ (lin β r.z)) (mem_univ (lin β' r.z)) hs ht hst
    rw [lin_mix]
    simp only [smul_eq_mul] at this
    nlinarith [mul_le_mul_of_nonneg_left this (h r hr).2.le]
  have mix : ∀ β β' : Fin p → ℝ, ∀ s t : ℝ, s * (rows.map fun r => r.n * oddsTerm a b r (lin β r.z)).sum + t * (rows.map fun r => r.n * oddsTerm a b r (lin β' r.z)).sum = (rows.map fun r => s * (r.n * oddsTerm a b r (lin β r.z)) + t * (r.n * oddsTerm a b r (lin β' r.z))).sum := fun β β' s t => by
    clear h val each
    induction rows with
    | nil => simp
    | cons r rows ih => simp only [List.map_cons, List.sum_cons]; rw [← ih]; ring
  refine ⟨⟨convex_univ, fun β _ β' _ s t hs ht hst => ?_⟩, fun span => ⟨convex_univ, fun β _ β' _ hne s t hs ht hst => ?_⟩⟩
  · rw [smul_eq_mul, smul_eq_mul, val, val, val, mix]
    exact List.sum_le_sum fun r hr => each r hr β β' s t hs ht hst
  · rw [smul_eq_mul, smul_eq_mul, val, val, val, mix]
    obtain ⟨r, hr, hsay, hz⟩ : ∃ r ∈ rows, r.Says ∧ lin (β - β') r.z ≠ 0 := by
      by_contra hn
      push Not at hn
      exact sub_ne_zero.mpr hne (span _ hn)
    refine List.sum_lt_sum _ _ (fun r hr => each r hr β β' s t hs.le ht.le hst) ⟨r, hr, ?_⟩
    have ne : lin β r.z ≠ lin β' r.z := fun e => hz (by
      have : β - β' = (1 : ℝ) • β + (-1 : ℝ) • β' := by rw [one_smul, neg_smul, one_smul, sub_eq_add_neg]
      rw [this, lin_mix, e]; ring)
    have := (oddsTerm_strict (a := a) hb r (h r hr).1 hsay).2 (mem_univ (lin β r.z)) (mem_univ (lin β' r.z)) ne hs ht hst
    rw [lin_mix]
    simp only [smul_eq_mul] at this
    nlinarith [mul_lt_mul_of_pos_left this (h r hr).2]

end Surpyval.CountsOdds

#print axioms Surpyval.CountsOdds.odds_one_peak
