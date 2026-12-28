import Mathlib

/-!
# What the Nelson-Aalen and Fleming-Harrington steps are on average

**Theorem 37** of `docs/proofs/nonparametric.rst`. At each of finitely many times `R` units are at risk and `D` of them fail. Given how many are at risk, the number that fail is binomial, each with the chance `p`
(`BinomialGiven`). Nothing is asked of how `R` comes about: late entry, running units, earlier failures.

* `nelson_aalen_mean`: `D / R` is on average `p`, times the chance that somebody is at risk. So where failures can happen at set times only, Nelson and Aalen's sum is right on average, but for
  the chance that nobody is left.
* `fleming_harrington_mean`: if the units fail at the rate 1 in the cumulative hazard and `a` of it goes by in the interval, `p = 1 - exp (-a)`, and `1 / R + ... + 1 / (R - D + 1)` is on
  average the integral over the interval of the chance that somebody is still left. So where lives are continuous and only rounding makes the ties, it is Fleming and Harrington's sum that is right on average, but for the
  same chance.
* `rounded_nelson_aalen_low`: there Nelson and Aalen's step is too low on average, even if somebody is always at risk.
-/

open MeasureTheory Set

namespace Surpyval.NP

/-- The chance that `l` of `k` units fail, each with the chance `p`. -/
noncomputable def binom (k : ℕ) (p : ℝ) (l : ℕ) : ℝ := (k.choose l : ℝ) * p ^ l * (1 - p) ^ (k - l)

/-- Fleming and Harrington's step for `l` failures among `k` at risk. -/
noncomputable def fhStep (k l : ℕ) : ℝ := ∑ j ∈ Finset.range l, 1 / ((k : ℝ) - j)

/-! ## Averages over a binomial number -/

/-- One unit more. -/
lemma binom_succ (k : ℕ) (p : ℝ) (g : ℕ → ℝ) :
    ∑ l ∈ Finset.range (k + 2), binom (k + 1) p l * g l = ∑ l ∈ Finset.range (k + 1), binom k p l * (p * g (l + 1) + (1 - p) * g l) := by
  have e : ∀ l ∈ Finset.range (k + 1), binom (k + 1) p (l + 1) * g (l + 1) =
      binom k p l * p * g (l + 1) + (k.choose (l + 1) : ℝ) * p ^ (l + 1) * (1 - p) ^ (k - l) * g (l + 1) := fun l _ => by
    simp only [binom, Nat.choose_succ_succ, Nat.add_sub_add_right]; push_cast; ring
  rw [Finset.sum_range_succ', Finset.sum_congr rfl e, Finset.sum_add_distrib]
  have e2 : ∑ l ∈ Finset.range (k + 1), (k.choose (l + 1) : ℝ) * p ^ (l + 1) * (1 - p) ^ (k - l) * g (l + 1) + binom (k + 1) p 0 * g 0 =
      ∑ l ∈ Finset.range (k + 1), binom k p l * (1 - p) * g l := by
    rw [Finset.sum_range_succ, Finset.sum_range_succ' (fun l => binom k p l * (1 - p) * g l)]
    simp only [Nat.choose_succ_self, Nat.cast_zero, zero_mul, add_zero]
    congr 1
    · refine Finset.sum_congr rfl fun l hl => ?_
      have : k - l = k - (l + 1) + 1 := by have := Finset.mem_range.1 hl; omega
      rw [binom, this, pow_succ]; ring
    · simp [binom, pow_succ]
  rw [add_assoc, e2, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun l _ => by ring

lemma binom_sum (k : ℕ) (p : ℝ) : ∑ l ∈ Finset.range (k + 1), binom k p l = 1 := by
  induction k with
  | zero => simp [binom]
  | succ k ih => have := binom_succ k p fun _ => 1
                 simp only [mul_one] at this
                 rw [this]
                 simpa only [show p + (1 - p) = 1 by ring, mul_one] using ih

lemma binom_mean (k : ℕ) (p : ℝ) : ∑ l ∈ Finset.range (k + 1), binom k p l * l = k * p := by
  induction k with
  | zero => simp [binom]
  | succ k ih =>
    have := binom_succ k p fun l => (l : ℝ)
    rw [this]
    have e : ∀ l ∈ Finset.range (k + 1), binom k p l * (p * ((l + 1 : ℕ) : ℝ) + (1 - p) * l) = binom k p l * l + p * binom k p l := fun l _ => by push_cast; ring
    rw [Finset.sum_congr rfl e, Finset.sum_add_distrib, ih, ← Finset.mul_sum, binom_sum]; push_cast; ring

/-- The mean of Fleming and Harrington's step. -/
lemma fh_mean (k : ℕ) (p : ℝ) : ∑ l ∈ Finset.range (k + 1), binom k p l * fhStep k l = ∑ i ∈ Finset.range k, p ^ (i + 1) / (i + 1) := by
  induction k with
  | zero => simp [binom, fhStep]
  | succ k ih =>
    rw [binom_succ, Finset.sum_range_succ (fun i : ℕ => p ^ (i + 1) / ((i : ℝ) + 1)), ← ih]
    have h1 : ∀ l, fhStep (k + 1) (l + 1) = fhStep k l + 1 / (k + 1) := fun l => by
      rw [fhStep, Finset.sum_range_succ', fhStep]
      congr 1
      · exact Finset.sum_congr rfl fun j _ => by push_cast; congr 1; ring
      · push_cast; simp
    have h2 : ∀ l, fhStep (k + 1) l = fhStep k l + 1 / (k + 1) - 1 / (k + 1 - l) := fun l => by
      have a := h1 l
      rw [fhStep, Finset.sum_range_succ, ← fhStep] at a
      push_cast at a; linarith
    have e : ∀ l ∈ Finset.range (k + 1), binom k p l * (p * fhStep (k + 1) (l + 1) + (1 - p) * fhStep (k + 1) l) =
        binom k p l * fhStep k l + 1 / (k + 1) * binom k p l - 1 / (k + 1) * binom (k + 1) p l := fun l hl => by
      have hl' : l ≤ k := Nat.lt_succ_iff.1 (Finset.mem_range.1 hl)
      rw [h1, h2]
      have c : ((k + 1).choose l : ℝ) * (k + 1 - l) = (k.choose l : ℝ) * (k + 1) := by
        have := Nat.choose_mul_succ_eq k l
        have h3 : ((k + 1 - l : ℕ) : ℝ) = k + 1 - l := by rw [Nat.cast_sub (by omega)]; push_cast; ring
        rw [← h3]; exact_mod_cast this.symm
      have q : ((k : ℝ) + 1 - l) ≠ 0 := by have : (l : ℝ) ≤ k := Nat.cast_le.2 hl'; linarith
      have k1 : ((k : ℝ) + 1) ≠ 0 := by positivity
      have s : k + 1 - l = (k - l) + 1 := by omega
      have b : binom (k + 1) p l * (1 / (k + 1)) = binom k p l * (1 - p) * (1 / (k + 1 - l)) := by
        rw [binom, binom, s, pow_succ]
        field_simp
        linear_combination (1 - p) ^ (k - l) * (1 - p) * p ^ l * c
      linear_combination b
    rw [Finset.sum_congr rfl e, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, binom_sum]
    have t := binom_sum (k + 1) p
    rw [Finset.sum_range_succ] at t
    have : binom (k + 1) p (k + 1) = p ^ (k + 1) := by simp [binom]
    rw [this] at t
    have : ∑ l ∈ Finset.range (k + 1), binom (k + 1) p l = 1 - p ^ (k + 1) := by linarith
    rw [this]; ring

/-- That mean is the integral, over an interval in which the cumulative hazard gains `a`, of the chance that one of the `k` units is still left. -/
lemma left_integral (k : ℕ) (a : ℝ) :
    ∫ u in (0 : ℝ)..a, (1 - (1 - Real.exp (-u)) ^ k) = ∑ i ∈ Finset.range k, (1 - Real.exp (-a)) ^ (i + 1) / (i + 1) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Finset.sum_range_succ, ← ih]
    have h : ∫ u in (0 : ℝ)..a, (1 - Real.exp (-u)) ^ k * Real.exp (-u) = (1 - Real.exp (-a)) ^ (k + 1) / (k + 1) := by
      have hd : ∀ u ∈ uIcc (0 : ℝ) a, HasDerivAt (fun u : ℝ => (1 - Real.exp (-u)) ^ (k + 1) / (k + 1)) ((1 - Real.exp (-u)) ^ k * Real.exp (-u)) u := fun u _ => by
        have a1 : HasDerivAt (fun u : ℝ => 1 - Real.exp (-u)) (Real.exp (-u)) u := by
          simpa using ((hasDerivAt_id u).neg.exp).const_sub 1
        have := (a1.pow (k + 1)).div_const ((k : ℝ) + 1)
        refine this.congr_deriv ?_
        have : ((k : ℝ) + 1) ≠ 0 := by positivity
        rw [Nat.add_sub_cancel]; push_cast; field_simp
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd (Continuous.intervalIntegrable (by fun_prop) _ _)]
      simp
    rw [← h, ← intervalIntegral.integral_add (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _)]
    congr 1; ext u; ring

/-! ## Theorem 37 -/

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {R D : Ω → ℕ} {p a : ℝ} {M : ℕ}

/-- Given that `k` are at risk, the number that fails is binomial, each with the chance `p`. -/
structure BinomialGiven (μ : Measure Ω) (R D : Ω → ℕ) (p : ℝ) (M : ℕ) : Prop where
  measurable_R : Measurable R
  measurable_D : Measurable D
  /-- there are finitely many units -/
  R_le : ∀ ω, R ω ≤ M
  D_le : ∀ ω, D ω ≤ R ω
  binomial : ∀ k l, l ≤ k → μ.real {ω | R ω = k ∧ D ω = l} = μ.real {ω | R ω = k} * binom k p l

lemma mean_of_binomial [IsProbabilityMeasure μ] (h : BinomialGiven μ R D p M) (g : ℕ → ℕ → ℝ) :
    ∫ ω, g (R ω) (D ω) ∂μ = ∑ k ∈ Finset.range (M + 1), μ.real {ω | R ω = k} * ∑ l ∈ Finset.range (k + 1), binom k p l * g k l := by
  have hm : ∀ k l, MeasurableSet {ω | R ω = k ∧ D ω = l} := fun k l =>
    (h.measurable_R (measurableSet_singleton k)).inter (h.measurable_D (measurableSet_singleton l))
  have e : ∀ ω, g (R ω) (D ω) = ∑ k ∈ Finset.range (M + 1), ∑ l ∈ Finset.range (k + 1), {ω | R ω = k ∧ D ω = l}.indicator (fun _ => g k l) ω := fun ω => by
    rw [Finset.sum_eq_single_of_mem (R ω) (Finset.mem_range.2 (Nat.lt_succ_of_le (h.R_le ω))),
      Finset.sum_eq_single_of_mem (D ω) (Finset.mem_range.2 (Nat.lt_succ_of_le (h.D_le ω)))]
    · simp [indicator]
    · intro l _ hl; simp [indicator, hl.symm]
    · intro k _ hk; exact Finset.sum_eq_zero fun l _ => by simp [indicator, hk.symm]
  simp_rw [e]
  have hi : ∀ k l, Integrable ({ω | R ω = k ∧ D ω = l}.indicator fun _ => g k l) μ := fun k l => (integrable_const _).indicator (hm k l)
  rw [integral_finsetSum _ fun k _ => integrable_finsetSum _ fun l _ => hi k l]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [integral_finsetSum _ fun l _ => hi k l, Finset.mul_sum]
  refine Finset.sum_congr rfl fun l hl => ?_
  rw [integral_indicator_const _ (hm k l), smul_eq_mul, h.binomial k l (Nat.lt_succ_iff.1 (Finset.mem_range.1 hl))]; ring

/-- The mean of anything that depends on the number at risk alone. -/
lemma mean_of_risk [IsProbabilityMeasure μ] (h : BinomialGiven μ R D p M) (g : ℕ → ℝ) :
    ∫ ω, g (R ω) ∂μ = ∑ k ∈ Finset.range (M + 1), μ.real {ω | R ω = k} * g k := by
  rw [mean_of_binomial h fun k _ => g k]
  exact Finset.sum_congr rfl fun k _ => by rw [← Finset.sum_mul, binom_sum, one_mul]

/-- **Theorem 37 (a).** Nelson and Aalen's step is on average the chance to fail, times the chance that somebody is at risk. -/
theorem nelson_aalen_mean [IsProbabilityMeasure μ] (h : BinomialGiven μ R D p M) :
    ∫ ω, (D ω : ℝ) / R ω ∂μ = p * μ.real {ω | 0 < R ω} := by
  have e : μ.real {ω | 0 < R ω} = ∫ ω, (if 0 < R ω then (1 : ℝ) else 0) ∂μ := by
    have : MeasurableSet {ω | 0 < R ω} := h.measurable_R (measurableSet_Ioi (a := 0))
    rw [show (fun ω => if 0 < R ω then (1 : ℝ) else 0) = {ω | 0 < R ω}.indicator fun _ => 1 from by ext ω; simp [indicator], integral_indicator_const _ this]; simp
  rw [e, mean_of_binomial h fun k l => (l : ℝ) / k, mean_of_risk h fun k => if 0 < k then (1 : ℝ) else 0, Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  have : ∑ l ∈ Finset.range (k + 1), binom k p l * ((l : ℝ) / k) = (k * p) / k := by
    rw [← binom_mean, Finset.sum_div]; exact Finset.sum_congr rfl fun l _ => by ring
  rw [this]
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp
  · have : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hk.ne'
    simp only [hk, ite_true]; field_simp

/-- **Theorem 37 (b).** Lives are continuous, `a` of the cumulative hazard goes by in the interval, and the ages are rounded to its end. Fleming and Harrington's step is on average the integral over the
interval of the chance that somebody is still left: when `u` has gone by, `1 - (1 - e⁻ᵘ) ^ R` given `R`. -/
theorem fleming_harrington_mean [IsProbabilityMeasure μ] (h : BinomialGiven μ R D (1 - Real.exp (-a)) M) :
    ∫ ω, fhStep (R ω) (D ω) ∂μ = ∫ ω, (∫ u in (0 : ℝ)..a, (1 - (1 - Real.exp (-u)) ^ R ω)) ∂μ := by
  rw [mean_of_binomial h fhStep, mean_of_risk h fun k => ∫ u in (0 : ℝ)..a, (1 - (1 - Real.exp (-u)) ^ k)]
  exact Finset.sum_congr rfl fun k _ => by rw [fh_mean, left_integral]

/-- So it is `a` less the integral of the chance that nobody is left. -/
theorem fleming_harrington_mean_less [IsProbabilityMeasure μ] (h : BinomialGiven μ R D (1 - Real.exp (-a)) M) :
    ∫ ω, fhStep (R ω) (D ω) ∂μ = a - ∫ ω, (∫ u in (0 : ℝ)..a, (1 - Real.exp (-u)) ^ R ω) ∂μ := by
  rw [fleming_harrington_mean h, mean_of_risk h fun k => ∫ u in (0 : ℝ)..a, (1 - (1 - Real.exp (-u)) ^ k),
    mean_of_risk h fun k => ∫ u in (0 : ℝ)..a, (1 - Real.exp (-u)) ^ k]
  have one : ∑ k ∈ Finset.range (M + 1), μ.real {ω | R ω = k} = 1 := by
    have := mean_of_risk h fun _ => 1
    simp only [mul_one] at this
    rw [← this]; simp
  have e : ∀ k, ∫ u in (0 : ℝ)..a, (1 - (1 - Real.exp (-u)) ^ k) = a - ∫ u in (0 : ℝ)..a, (1 - Real.exp (-u)) ^ k := fun k => by
    rw [intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _)]; simp
  simp only [e, mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, one, one_mul]

/-- **Theorem 37 (b), last claim.** In that world Nelson and Aalen's step is on average at most `1 - exp (-a)`, which is below `a`, even if somebody is always at risk. -/
theorem rounded_nelson_aalen_low [IsProbabilityMeasure μ] (ha : 0 < a) (h : BinomialGiven μ R D (1 - Real.exp (-a)) M) :
    ∫ ω, (D ω : ℝ) / R ω ∂μ ≤ 1 - Real.exp (-a) ∧ 1 - Real.exp (-a) < a := by
  have e := Real.add_one_lt_exp (neg_ne_zero.2 ha.ne')
  have p0 : 0 ≤ 1 - Real.exp (-a) := sub_nonneg.2 (Real.exp_le_one_iff.2 (by linarith))
  refine ⟨?_, by linarith⟩
  rw [nelson_aalen_mean h]
  exact mul_le_of_le_one_right p0 measureReal_le_one

lemma measurable_two {R D : Ω → ℕ} (hR : Measurable R) (hD : Measurable D) (g : ℕ → ℕ → ℝ) : Measurable fun ω => g (R ω) (D ω) := by
  have h : Measurable fun q : ℕ × ℕ => g q.1 q.2 := Measurable.of_discrete
  exact h.comp (hR.prodMk hD)

/-- Over finitely many times the means add. -/
theorem nelson_aalen_mean_sum [IsProbabilityMeasure μ] {κ : Type*} (S : Finset κ) {R D : κ → Ω → ℕ} {p : κ → ℝ} (h : ∀ j ∈ S, BinomialGiven μ (R j) (D j) (p j) M) :
    ∫ ω, ∑ j ∈ S, (D j ω : ℝ) / R j ω ∂μ = ∑ j ∈ S, p j * μ.real {ω | 0 < R j ω} := by
  rw [integral_finsetSum]
  · exact Finset.sum_congr rfl fun j hj => nelson_aalen_mean (h j hj)
  · intro j hj
    have hj := h j hj
    have hm : Measurable fun ω => (D j ω : ℝ) / R j ω :=
      ((measurable_from_nat (f := fun k : ℕ => (k : ℝ))).comp hj.measurable_D).div ((measurable_from_nat (f := fun k : ℕ => (k : ℝ))).comp hj.measurable_R)
    refine Integrable.of_bound (C := 1) hm.aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => ?_)
    rw [Real.norm_of_nonneg (by positivity)]
    exact div_le_one_of_le₀ (Nat.cast_le.2 (hj.D_le ω)) (Nat.cast_nonneg _)

/-- The same for Fleming and Harrington's steps. -/
theorem fleming_harrington_mean_sum [IsProbabilityMeasure μ] {κ : Type*} (S : Finset κ) {R D : κ → Ω → ℕ} {a : κ → ℝ}
    (h : ∀ j ∈ S, BinomialGiven μ (R j) (D j) (1 - Real.exp (-a j)) M) :
    ∫ ω, ∑ j ∈ S, fhStep (R j ω) (D j ω) ∂μ = ∑ j ∈ S, (a j - ∫ ω, (∫ u in (0 : ℝ)..a j, (1 - Real.exp (-u)) ^ R j ω) ∂μ) := by
  rw [integral_finsetSum]
  · exact Finset.sum_congr rfl fun j hj => fleming_harrington_mean_less (h j hj)
  · intro j hj
    have hj := h j hj
    have hm := measurable_two hj.measurable_R hj.measurable_D fhStep
    refine Integrable.of_bound (C := M) hm.aestronglyMeasurable (Filter.Eventually.of_forall fun ω => ?_)
    have h1 : ∀ i ∈ Finset.range (D j ω), ‖1 / ((R j ω : ℝ) - i)‖ ≤ 1 := fun i hi => by
      have a : ((i + 1 : ℕ) : ℝ) ≤ R j ω := Nat.cast_le.2 ((Nat.succ_le_of_lt (Finset.mem_range.1 hi)).trans (hj.D_le ω))
      push_cast at a
      rw [Real.norm_of_nonneg (one_div_nonneg.2 (by linarith)), div_le_one (by linarith)]; linarith
    refine (norm_sum_le _ _).trans ((Finset.sum_le_card_nsmul _ _ _ h1).trans ?_)
    rw [Finset.card_range, nsmul_eq_mul, mul_one]
    exact Nat.cast_le.2 ((hj.D_le ω).trans (hj.R_le ω))

end Surpyval.NP

#print axioms Surpyval.NP.nelson_aalen_mean
#print axioms Surpyval.NP.nelson_aalen_mean_sum
#print axioms Surpyval.NP.fleming_harrington_mean
#print axioms Surpyval.NP.fleming_harrington_mean_less
#print axioms Surpyval.NP.fleming_harrington_mean_sum
#print axioms Surpyval.NP.rounded_nelson_aalen_low
