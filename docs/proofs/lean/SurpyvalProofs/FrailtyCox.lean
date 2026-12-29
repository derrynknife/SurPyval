import SurpyvalProofs.FrailtyCeiling
import SurpyvalProofs.FrailtyExists

/-!
# Shared frailty: the partial likelihood of Cox

The definitions and the first facts behind Theorems 11, 12, 13 and 13a of `docs/proofs/frailty.rst`:
the log partial likelihood with Breslow's or Efron's ties, that it is concave and at most 0, and what
it does where a combination of the covariates separates.
-/

open Real Set Filter Topology
open Surpyval.FrailtyExists

namespace Surpyval.FrailtyCox

set_option linter.unusedSectionVars false

/-- How tied failures are taken. -/
inductive Ties where
  | breslow
  | efron

/-- The data of a Cox fit. At each failure time `t` the units at risk are `risk t` and those that fail
`failed t`. Strata, and late entry, are in the risk sets. -/
structure Cox (υ τ γ χ : Type*) where
  risk : τ → Finset υ
  failed : τ → Finset υ
  sub : ∀ t, failed t ⊆ risk t
  some_failed : ∀ t, (failed t).Nonempty
  z : υ → χ → ℝ
  group : υ → γ
  ties : Ties

variable {υ τ γ χ : Type*} [DecidableEq υ] [Fintype τ] [Fintype γ] [DecidableEq γ] [Fintype χ]

namespace Cox
variable (d : Cox υ τ γ χ)

/-- The share of the tied failures that is left out of the `j`-th denominator: none with Breslow's ties,
`j / d` with Efron's. -/
noncomputable def left (t : τ) (j : ℕ) : ℝ :=
  match d.ties with
  | .breslow => 0
  | .efron => j / (d.failed t).card

/-- The weight of a unit in the `j`-th denominator at the time `t`. -/
noncomputable def weight (t : τ) (j : ℕ) (i : υ) : ℝ := 1 - if i ∈ d.failed t then d.left t j else 0

/-- The denominator `j` at the time `t`, at the linear predictors `x` of the units. -/
noncomputable def denom (x : υ → ℝ) (t : τ) (j : ℕ) : ℝ := ∑ i ∈ d.risk t, d.weight t j i * exp (x i)

/-- The part of a failure time. -/
noncomputable def term (x : υ → ℝ) (t : τ) : ℝ :=
  ∑ i ∈ d.failed t, x i - ∑ j ∈ Finset.range (d.failed t).card, log (d.denom x t j)

/-- The log partial likelihood at the linear predictors `x`. -/
noncomputable def partialLik (x : υ → ℝ) : ℝ := ∑ t, d.term x t

/-- The linear predictor `z ⬝ᵥ β + ω_g`. -/
def pred (β : χ → ℝ) (ω : γ → ℝ) (i : υ) : ℝ := d.z i ⬝ᵥ β + ω (d.group i)

/-- `PL(β, ω)`. -/
noncomputable def PL (β : χ → ℝ) (ω : γ → ℝ) : ℝ := d.partialLik (d.pred β ω)

/-- The failures of a group. -/
def count (g : γ) : ℕ := ∑ t, ((d.failed t).filter fun i => d.group i = g).card

/-- The combination `v` of the covariates *separates*: at every failure time it is the same for those
that fail and nowhere larger among those at risk, and somewhere smaller. -/
def Separates (v : χ → ℝ) : Prop :=
  (∀ t, ∀ f ∈ d.failed t, ∀ i ∈ d.risk t, d.z i ⬝ᵥ v ≤ d.z f ⬝ᵥ v) ∧
    ∃ t, ∃ f ∈ d.failed t, ∃ i ∈ d.risk t, d.z i ⬝ᵥ v < d.z f ⬝ᵥ v

/-- No coefficient is aliased: a combination that is one number in every risk set is empty. -/
def NoAlias : Prop := ∀ v : χ → ℝ, (∀ t, ∀ f ∈ d.failed t, ∀ i ∈ d.risk t, d.z i ⬝ᵥ v = d.z f ⬝ᵥ v) → v = 0

end Cox

variable (d : Cox υ τ γ χ)

/-! ## The weights -/

lemma card_pos (t : τ) : 0 < (d.failed t).card := Finset.card_pos.mpr (d.some_failed t)

lemma left_bounds (t : τ) {j : ℕ} (hj : j < (d.failed t).card) :
    0 ≤ d.left t j ∧ d.left t j ≤ 1 - 1 / (d.failed t).card := by
  have hc : (0 : ℝ) < (d.failed t).card := by exact_mod_cast card_pos d t
  have hj' : (j : ℝ) + 1 ≤ (d.failed t).card := by exact_mod_cast hj
  have h1 : 1 / ((d.failed t).card : ℝ) ≤ 1 := by
    rw [div_le_one hc]; linarith [(Nat.cast_nonneg j : (0 : ℝ) ≤ j)]
  unfold Cox.left
  cases d.ties with
  | breslow => exact ⟨le_rfl, by linarith⟩
  | efron =>
    refine ⟨by positivity, ?_⟩
    rw [le_sub_iff_add_le, ← add_div, div_le_one hc]; exact hj'

lemma weight_ge (t : τ) {j : ℕ} (hj : j < (d.failed t).card) (i : υ) :
    1 / (d.failed t).card ≤ d.weight t j i := by
  have hc : (0 : ℝ) < (d.failed t).card := by exact_mod_cast card_pos d t
  have h := left_bounds d t hj
  have h1 : 1 / ((d.failed t).card : ℝ) ≤ 1 := by linarith
  unfold Cox.weight; split_ifs <;> linarith

lemma weight_pos (t : τ) {j : ℕ} (hj : j < (d.failed t).card) (i : υ) : 0 < d.weight t j i :=
  lt_of_lt_of_le (by have := card_pos d t; positivity) (weight_ge d t hj i)

lemma risk_nonempty (t : τ) : (d.risk t).Nonempty := (d.some_failed t).mono (d.sub t)

lemma denom_pos (x : υ → ℝ) (t : τ) {j : ℕ} (hj : j < (d.failed t).card) : 0 < d.denom x t j :=
  Finset.sum_pos (fun i _ => mul_pos (weight_pos d t hj i) (exp_pos _)) (risk_nonempty d t)

/-- A denominator is at least any unit at risk, over the number of tied failures. -/
lemma denom_ge (x : υ → ℝ) (t : τ) {j : ℕ} (hj : j < (d.failed t).card) {i : υ} (hi : i ∈ d.risk t) :
    x i - log (d.failed t).card ≤ log (d.denom x t j) := by
  have hc : (0 : ℝ) < (d.failed t).card := by exact_mod_cast card_pos d t
  have h : 1 / (d.failed t).card * exp (x i) ≤ d.denom x t j :=
    (mul_le_mul_of_nonneg_right (weight_ge d t hj i) (exp_pos _).le).trans
      (Finset.single_le_sum (f := fun i => d.weight t j i * exp (x i))
        (fun i _ => (mul_pos (weight_pos d t hj i) (exp_pos _)).le) hi)
  have := log_le_log (by positivity) h
  rwa [log_mul (by positivity) (exp_pos _).ne', log_exp, one_div, log_inv, neg_add_eq_sub] at this

/-! ## At most 0 -/

lemma prod_range_sub (n : ℕ) : ∏ j ∈ Finset.range n, ((n : ℝ) - j) = n.factorial := by
  have h := Finset.prod_range_reflect (fun j => (j : ℝ) + 1) n
  have e : ∀ j ∈ Finset.range n, ((n - 1 - j : ℕ) : ℝ) + 1 = (n : ℝ) - j := by
    intro j hj
    have hj : j < n := by simpa using hj
    have : n - 1 - j + 1 + j = n := by omega
    have : ((n - 1 - j : ℕ) : ℝ) + 1 + j = n := by exact_mod_cast this
    linarith
  rw [Finset.prod_congr rfl e] at h
  rw [h, ← Finset.prod_range_add_one_eq_factorial]; push_cast; rfl

/-- A term of the partial likelihood is at most 0: the denominators together are at least the failures'
hazards, by the inequality of the means. -/
theorem term_nonpos (x : υ → ℝ) (t : τ) : d.term x t ≤ 0 := by
  set n := (d.failed t).card with hn
  have hn0 : 0 < n := card_pos d t
  have hc : (0 : ℝ) < n := by exact_mod_cast hn0
  set A := ∑ i ∈ d.failed t, exp (x i) with hA
  have hA0 : 0 < A := Finset.sum_pos (fun i _ => exp_pos _) (d.some_failed t)
  -- each denominator
  have h1 (j : ℕ) (hj : j ∈ Finset.range n) : log ((n - j) / n * A) ≤ log (d.denom x t j) := by
    have hj' : j < n := by simpa using hj
    have hj2 : (j : ℝ) + 1 ≤ n := by exact_mod_cast hj'
    have hl : d.left t j ≤ j / n := by
      unfold Cox.left; cases d.ties with
      | breslow => positivity
      | efron => exact le_rfl
    refine log_le_log (by have : 0 < (n : ℝ) - j := by linarith
                          positivity) ?_
    calc (n - j) / n * A = ∑ i ∈ d.failed t, (n - j) / n * exp (x i) := by rw [hA, Finset.mul_sum]
      _ ≤ ∑ i ∈ d.failed t, d.weight t j i * exp (x i) := by
          refine Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_right ?_ (exp_pos _).le
          have e : ((n : ℝ) - j) / n = 1 - j / n := by field_simp
          rw [Cox.weight, ite_eq_left hi, e]; linarith
      _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (d.sub t) fun i _ _ =>
          (mul_pos (weight_pos d t hj' i) (exp_pos _)).le
  have h2 : ∑ j ∈ Finset.range n, log ((n - j) / n * A) = log n.factorial - n * log n + n * log A := by
    have e : ∀ j ∈ Finset.range n, log (((n : ℝ) - j) / n * A) = log ((n : ℝ) - j) - log n + log A := by
      intro j hj
      have hj' : (j : ℝ) + 1 ≤ n := by exact_mod_cast (by simpa using hj : j < n)
      have : 0 < (n : ℝ) - j := by linarith
      rw [log_mul (by positivity) hA0.ne', log_div this.ne' hc.ne']
    rw [Finset.sum_congr rfl e, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← log_prod, prod_range_sub]
    · simp
    · intro j hj
      have hj' : (j : ℝ) + 1 ≤ n := by exact_mod_cast (by simpa using hj : j < n)
      have : 0 < (n : ℝ) - j := by linarith
      exact this.ne'
  have h3 : 0 ≤ log (n.factorial : ℝ) := log_nonneg (by exact_mod_cast Nat.one_le_iff_ne_zero.mpr n.factorial_ne_zero)
  -- the inequality of the means, by the concavity of the log
  have h4 : ∑ i ∈ d.failed t, x i ≤ n * log A - n * log n := by
    have h : ∀ i ∈ d.failed t, x i ≤ log (A / n) + (exp (x i) * (n / A) - 1) := by
      intro i _
      have := log_le_sub_one_of_pos (show 0 < exp (x i) * (n / A) by positivity)
      rw [log_mul (exp_pos _).ne' (by positivity), log_exp, log_div hc.ne' hA0.ne'] at this
      rw [log_div hA0.ne' hc.ne']; linarith
    refine (Finset.sum_le_sum h).trans (le_of_eq ?_)
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← hA, Finset.sum_const,
      Finset.sum_const, ← hn, log_div hA0.ne' hc.ne']
    simp only [nsmul_eq_mul]; field_simp; ring
  have h5 := Finset.sum_le_sum h1
  unfold Cox.term
  linarith

theorem PL_nonpos (β : χ → ℝ) (ω : γ → ℝ) : d.PL β ω ≤ 0 := Finset.sum_nonpos fun t _ => term_nonpos d _ t

/-! ## Concave -/

lemma log_sum_exp_mean {ι : Type*} (s : Finset ι) (hs : s.Nonempty) {w x y : ι → ℝ} (hw : ∀ i ∈ s, 0 < w i)
    {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) :
    log (∑ i ∈ s, w i * exp (a * x i + b * y i)) ≤
      a * log (∑ i ∈ s, w i * exp (x i)) + b * log (∑ i ∈ s, w i * exp (y i)) := by
  set X := ∑ i ∈ s, w i * exp (x i)
  set Y := ∑ i ∈ s, w i * exp (y i)
  have hX : 0 < X := Finset.sum_pos (fun i hi => mul_pos (hw i hi) (exp_pos _)) hs
  have hY : 0 < Y := Finset.sum_pos (fun i hi => mul_pos (hw i hi) (exp_pos _)) hs
  have hZ : 0 < ∑ i ∈ s, w i * exp (a * x i + b * y i) :=
    Finset.sum_pos (fun i hi => mul_pos (hw i hi) (exp_pos _)) hs
  rw [← exp_le_exp, exp_log hZ, exp_add]
  have key : ∑ i ∈ s, w i * exp (a * x i + b * y i) ≤ ∑ i ∈ s, exp (a * log X) * exp (b * log Y) *
      (a * (w i * exp (x i) / X) + b * (w i * exp (y i) / Y)) := by
    refine Finset.sum_le_sum fun i hi => ?_
    have h := convexOn_exp.2 (mem_univ (x i - log X)) (mem_univ (y i - log Y)) ha hb hab
    simp only [smul_eq_mul, exp_sub, exp_log hX, exp_log hY] at h
    have e : exp (a * x i + b * y i) = exp (a * log X) * exp (b * log Y) *
        exp (a * (x i - log X) + b * (y i - log Y)) := by rw [← exp_add, ← exp_add]; ring_nf
    rw [e]
    have hp := hw i hi
    calc _ = exp (a * log X) * exp (b * log Y) * (w i * exp (a * (x i - log X) + b * (y i - log Y))) := by ring
      _ ≤ exp (a * log X) * exp (b * log Y) * (w i * (a * (exp (x i) / X) + b * (exp (y i) / Y))) := by gcongr
      _ = _ := by ring
  refine key.trans (le_of_eq ?_)
  rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.sum_div,
    ← Finset.sum_div, div_self hX.ne', div_self hY.ne', mul_one, mul_one, hab, mul_one]

theorem partialLik_mean (x y : υ → ℝ) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) :
    a * d.partialLik x + b * d.partialLik y ≤ d.partialLik fun i => a * x i + b * y i := by
  unfold Cox.partialLik
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun t _ => ?_
  have h := Finset.sum_le_sum fun j (hj : j ∈ Finset.range (d.failed t).card) =>
    log_sum_exp_mean (d.risk t) (risk_nonempty d t) (x := x) (y := y)
      (fun i _ => weight_pos d t (by simpa using hj) i) ha hb hab
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at h
  unfold Cox.term
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  unfold Cox.denom
  linarith

/-- The log partial likelihood is concave in the coefficients and the groups' effects together. -/
theorem PL_mean (β β' : χ → ℝ) (ω ω' : γ → ℝ) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) :
    a * d.PL β ω + b * d.PL β' ω' ≤ d.PL (a • β + b • β') (a • ω + b • ω') := by
  refine (partialLik_mean d _ _ ha hb hab).trans (le_of_eq ?_)
  unfold Cox.PL
  congr 1; ext i
  simp only [Cox.pred, dotProduct_add, dotProduct_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring

/-! ## Where a combination of the covariates separates -/

/-- **Theorem 13a** of `frailty.rst`, and the last claim of Theorem 11. If `v` separates, `PL` rises
strictly along it from any coefficients at any effects, by which any penalty on the effects alone does
not change: no `(β, b)` is the best, at any variances. -/
theorem cox_none_if_separated {v : χ → ℝ} (hv : d.Separates v) (β : χ → ℝ) (ω : γ → ℝ) :
    d.PL β ω < d.PL (β + v) ω := by
  obtain ⟨h1, t₀, f₀, hf₀, i₀, hi₀, hlt⟩ := hv
  have key (t : τ) (f : υ) (hf : f ∈ d.failed t) :
      d.term (d.pred β ω) t ≤ d.term (d.pred (β + v) ω) t ∧
        ((∃ i ∈ d.risk t, d.z i ⬝ᵥ v < d.z f ⬝ᵥ v) → d.term (d.pred β ω) t < d.term (d.pred (β + v) ω) t) := by
    set c := d.z f ⬝ᵥ v
    have hc : ∀ i ∈ d.failed t, d.z i ⬝ᵥ v = c := fun i hi =>
      le_antisymm (h1 t f hf i (d.sub t hi)) (h1 t i hi f (d.sub t hf))
    have e : ∑ i ∈ d.failed t, d.pred (β + v) ω i = ∑ i ∈ d.failed t, d.pred β ω i + (d.failed t).card * c := by
      have : ∀ i ∈ d.failed t, d.pred (β + v) ω i = d.pred β ω i + c := fun i hi => by
        rw [Cox.pred, Cox.pred, dotProduct_add, hc i hi]; ring
      rw [Finset.sum_congr rfl this, Finset.sum_add_distrib]; simp
    have p (i : υ) (hi : i ∈ d.risk t) : exp (d.pred (β + v) ω i) ≤ exp c * exp (d.pred β ω i) := by
      rw [← exp_add]; refine exp_le_exp.mpr ?_
      have := h1 t f hf i hi
      rw [Cox.pred, Cox.pred, dotProduct_add]; linarith
    have s (j : ℕ) (hj : j ∈ Finset.range (d.failed t).card) :
        log (d.denom (d.pred (β + v) ω) t j) ≤ c + log (d.denom (d.pred β ω) t j) := by
      have hj : j < (d.failed t).card := by simpa using hj
      have := denom_pos d (d.pred β ω) t hj
      rw [← log_exp c, ← log_mul (exp_pos _).ne' this.ne']
      refine log_le_log (denom_pos d _ t hj) ?_
      unfold Cox.denom
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun i hi => ?_
      have := mul_le_mul_of_nonneg_left (p i hi) (weight_pos d t hj i).le
      linarith
    have s' (hs : ∃ i ∈ d.risk t, d.z i ⬝ᵥ v < c) (j : ℕ) (hj : j ∈ Finset.range (d.failed t).card) :
        log (d.denom (d.pred (β + v) ω) t j) < c + log (d.denom (d.pred β ω) t j) := by
      obtain ⟨i₁, hi₁, h₁⟩ := hs
      have hj : j < (d.failed t).card := by simpa using hj
      have := denom_pos d (d.pred β ω) t hj
      rw [← log_exp c, ← log_mul (exp_pos _).ne' this.ne']
      refine log_lt_log (denom_pos d _ t hj) ?_
      unfold Cox.denom
      rw [Finset.mul_sum]
      refine Finset.sum_lt_sum (fun i hi => ?_) ⟨i₁, hi₁, ?_⟩
      · have := mul_le_mul_of_nonneg_left (p i hi) (weight_pos d t hj i).le
        linarith
      · have : exp (d.pred (β + v) ω i₁) < exp c * exp (d.pred β ω i₁) := by
          rw [← exp_add]; refine exp_lt_exp.mpr ?_
          rw [Cox.pred, Cox.pred, dotProduct_add]; linarith
        have := mul_lt_mul_of_pos_left this (weight_pos d t hj i₁)
        linarith
    unfold Cox.term
    rw [e]
    constructor
    · have := Finset.sum_le_sum s
      rw [Finset.sum_add_distrib] at this
      simp at this; linarith
    · intro hs
      have := Finset.sum_lt_sum_of_nonempty (Finset.nonempty_range_iff.mpr (card_pos d t).ne') (s' hs)
      rw [Finset.sum_add_distrib] at this
      simp at this; linarith
  refine Finset.sum_lt_sum (fun t _ => ?_) ⟨t₀, Finset.mem_univ _, (key t₀ f₀ hf₀).2 ⟨i₀, hi₀, hlt⟩⟩
  obtain ⟨f, hf⟩ := d.some_failed t
  exact (key t f hf).1

/-- The same with the penalty: for any function `pen` of the effects, no `(β, b)` is the best. -/
theorem cox_no_fit_if_separated {v : χ → ℝ} (hv : d.Separates v) (pen : (γ → ℝ) → ℝ) :
    ¬ ∃ β ω, ∀ β' ω', d.PL β' ω' - pen ω' ≤ d.PL β ω - pen ω := by
  rintro ⟨β, ω, h⟩
  have h1 := h (β + v) ω
  have h2 := cox_none_if_separated d hv β ω
  linarith

/-! ## Where none does: the coefficients stay bounded -/

/-- From a bound on a term: a failure's predictor is at least any other's at risk, less a number. -/
lemma pred_ge (x : υ → ℝ) (t : τ) {f i : υ} (hf : f ∈ d.failed t) (hi : i ∈ d.risk t) :
    d.term x t - (d.failed t).card * log (d.failed t).card ≤ x f - x i := by
  set n := (d.failed t).card
  -- one denominator for `i`, the others for the other failures
  obtain ⟨e⟩ : Nonempty (Fin n ≃ d.failed t) := ⟨(d.failed t).equivFin.symm⟩
  have h : ∑ k ∈ d.failed t, (if k = f then x i else x k) - n * log n ≤ ∑ j ∈ Finset.range n, log (d.denom x t j) := by
    have e1 : ∑ k ∈ d.failed t, (if k = f then x i else x k) =
        ∑ j : Fin n, (if (e j : υ) = f then x i else x (e j)) := by
      rw [← Finset.sum_coe_sort (d.failed t), ← Equiv.sum_comp e]
    have e2 : ∑ j ∈ Finset.range n, log (d.denom x t j) = ∑ j : Fin n, log (d.denom x t j) :=
      Finset.sum_range fun j => log (d.denom x t j)
    rw [e1, e2]
    have : ∀ j ∈ (Finset.univ : Finset (Fin n)), (if (e j : υ) = f then x i else x (e j)) - log n ≤
        log (d.denom x t j) := by
      intro j _
      split_ifs
      · exact denom_ge d x t j.2 hi
      · exact denom_ge d x t j.2 (d.sub t (e j).2)
    have := Finset.sum_le_sum this
    rw [Finset.sum_sub_distrib] at this
    simpa using this
  have e3 : ∑ k ∈ d.failed t, (if k = f then x i else x k) = ∑ k ∈ d.failed t, x k - x f + x i := by
    rw [← Finset.add_sum_erase _ _ hf, ← Finset.add_sum_erase _ x hf]
    rw [Finset.sum_congr rfl (g := x) fun k hk => by rw [ite_eq_right (Finset.ne_of_mem_erase hk)]]
    simp; ring
  rw [e3] at h
  unfold Cox.term
  linarith

/-- If no combination separates, and none is aliased, the coefficients at which `PL` is at least `-M`,
with effects of at most `W`, are bounded. -/
theorem coef_bounded (hn : ∀ v, ¬ d.Separates v) (ha : d.NoAlias) (M W : ℝ) :
    ∃ R, ∀ β ω, (∀ g, |ω g| ≤ W) → -M ≤ d.PL β ω → ‖β‖ ≤ R := by
  classical
  by_contra hcon
  push Not at hcon
  choose β ω hω hM hR using fun n : ℕ => hcon n
  have hr : Tendsto (fun n => ‖β n‖) atTop atTop :=
    tendsto_atTop_mono (fun n => (hR n).le) tendsto_natCast_atTop_atTop
  have hpos (n) : 0 < ‖β n‖ := (Nat.cast_nonneg n).trans_lt (hR n)
  obtain ⟨v, hv, s, hs1, hlim⟩ := (isCompact_sphere (0 : χ → ℝ) 1).tendsto_subseq
    (x := fun n => ‖β n‖⁻¹ • β n) (fun n => by simp [norm_smul, (hpos n).ne'])
  have hv0 : v ≠ 0 := by rintro rfl; simp at hv
  have key : ∀ t, ∀ f ∈ d.failed t, ∀ i ∈ d.risk t, d.z i ⬝ᵥ v ≤ d.z f ⬝ᵥ v := by
    intro t f hf i hi
    set L := -M - (d.failed t).card * log (d.failed t).card - 2 * W
    have low (n) : L ≤ (d.z f - d.z i) ⬝ᵥ β n := by
      have h1 : -M ≤ d.term (d.pred (β n) (ω n)) t := by
        refine (hM n).trans ?_
        unfold Cox.PL Cox.partialLik
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ t)]
        have := Finset.sum_nonpos fun t' (_ : t' ∈ Finset.univ.erase t) => term_nonpos d (d.pred (β n) (ω n)) t'
        linarith
      have h2 := pred_ge d (d.pred (β n) (ω n)) t hf hi
      have p1 : d.pred (β n) (ω n) f = d.z f ⬝ᵥ β n + ω n (d.group f) := rfl
      have p2 : d.pred (β n) (ω n) i = d.z i ⬝ᵥ β n + ω n (d.group i) := rfl
      rw [p1, p2] at h2
      have h3 := abs_le.mp (hω n (d.group f))
      have h4 := abs_le.mp (hω n (d.group i))
      rw [sub_dotProduct]; simp only [L]; linarith [h3.2, h4.1]
    have l1 : Tendsto (fun n => L / ‖β (s n)‖) atTop (𝓝 0) := (hr.comp hs1.tendsto_atTop).const_div_atTop L
    have l2 : Tendsto (fun n => ((d.z f - d.z i) ⬝ᵥ β (s n)) / ‖β (s n)‖) atTop (𝓝 ((d.z f - d.z i) ⬝ᵥ v)) := by
      refine (((continuous_dot (d.z f - d.z i)).tendsto v).comp hlim).congr fun n => ?_
      simp [dotProduct_smul, div_eq_inv_mul]; ring
    have := le_of_tendsto_of_tendsto' l1 l2 fun n => div_le_div_of_nonneg_right (low (s n)) (hpos _).le
    rw [sub_dotProduct] at this; linarith
  refine hn v ⟨key, ?_⟩
  by_contra h
  push Not at h
  exact hv0 (ha v fun t f hf i hi => le_antisymm (key t f hf i hi) (h t f hf i hi))

lemma PL_continuous : Continuous fun q : (χ → ℝ) × (γ → ℝ) => d.PL q.1 q.2 := by
  have p (i : υ) : Continuous fun q : (χ → ℝ) × (γ → ℝ) => d.pred q.1 q.2 i := by
    unfold Cox.pred
    exact ((continuous_dot _).comp continuous_fst).add ((continuous_apply _).comp continuous_snd)
  unfold Cox.PL Cox.partialLik Cox.term
  refine continuous_finsetSum _ fun t _ => (continuous_finsetSum _ fun i _ => p i).sub
    (continuous_finsetSum _ fun j hj => ?_)
  refine Continuous.log ?_ fun q => (denom_pos d _ t (by simpa using hj)).ne'
  unfold Cox.denom
  exact continuous_finsetSum _ fun i _ => continuous_const.mul (p i).rexp

#print axioms cox_none_if_separated
#print axioms cox_no_fit_if_separated
#print axioms PL_nonpos
#print axioms PL_mean
#print axioms coef_bounded

end Surpyval.FrailtyCox
