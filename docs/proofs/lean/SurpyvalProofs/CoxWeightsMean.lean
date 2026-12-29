import SurpyvalProofs.AalenWeightsMean

/-!
# Whose mean the variance of a weighted Cox model's baseline has

`docs/proofs/cox_weights.rst`, Theorem 3, and what is said by it of the failures that are set aside. The failures are counting
processes with intensities given the past, `Failures` of `AalenWeightsCounting.lean`, no two at one time; the rate of unit `i` is
`Y_i e^(β' Z_i) λ`, with one `λ` and the true `β`, which is known here. Who is at risk, the covariates and the weights are known just
before each time.
-/

open MeasureTheory Set Matrix ProbabilityTheory
open Surpyval.AalenWeightsCounting

namespace Surpyval.CoxWeightsMean

variable {Ω : Type*} {m : MeasurableSpace Ω} {𝓕 : Filtration ℝ m} {P : Measure Ω} {ι : Type*} [Fintype ι] [DecidableEq ι] {p : ℕ}

/-- Units watched while they fail, with the intensities of Cox's model. -/
structure Cohort (𝓕 : Filtration ℝ m) (P : Measure Ω) (ι : Type*) (p : ℕ) where
  /-- the failures -/
  N : Failures 𝓕 P ι
  /-- who is at risk -/
  R : ℝ → Ω → Finset ι
  /-- the covariates -/
  Z : ι → ℝ → Ω → Fin p → ℝ
  /-- the weights -/
  w : ι → ℝ → Ω → ℝ
  /-- the true coefficients -/
  beta : Fin p → ℝ
  /-- the baseline rate -/
  lam : ℝ → Ω → ℝ
  R_known : ∀ i, MeasurableSet[predictable 𝓕] {x : ℝ × Ω | i ∈ R x.1 x.2}
  Z_known : ∀ i c, KnownBefore 𝓕 fun s ω => Z i s ω c
  w_known : ∀ i, KnownBefore 𝓕 (w i)
  w_pos : ∀ i s ω, i ∈ R s ω → 0 < w i s ω
  /-- the rate of a unit at risk is `e^(β' Z) λ` -/
  rate_at_risk : ∀ i s ω, i ∈ R s ω → N.rate i s ω = Real.exp (Z i s ω ⬝ᵥ beta) * lam s ω
  /-- and that of the others 0 -/
  rate_else : ∀ i s ω, i ∉ R s ω → N.rate i s ω = 0

namespace Cohort

variable (D : Cohort 𝓕 P ι p)

/-- `e_i = w_i e^(β' Z_i)` of a unit at risk, and 0 for the others -/
noncomputable def risk (i : ι) (s : ℝ) (ω : Ω) : ℝ := if i ∈ D.R s ω then D.w i s ω * Real.exp (D.Z i s ω ⬝ᵥ D.beta) else 0

/-- `S_0` -/
noncomputable def S0 (s : ℝ) (ω : Ω) : ℝ := ∑ i, D.risk i s ω

/-- `E = S_1 / S_0` -/
noncomputable def E (c : Fin p) (s : ℝ) (ω : Ω) : ℝ := (∑ i, D.risk i s ω * D.Z i s ω c) / D.S0 s ω

/-- `w_i / S_0` for a unit at risk -/
noncomputable def gain (i : ι) (s : ℝ) (ω : Ω) : ℝ := if i ∈ D.R s ω then D.w i s ω / D.S0 s ω else 0

/-- `w_i (Z_i - E)` for a unit at risk -/
noncomputable def pull (c : Fin p) (i : ι) (s : ℝ) (ω : Ω) : ℝ := if i ∈ D.R s ω then D.w i s ω * (D.Z i s ω c - D.E c s ω) else 0

/-- `Λ(t)`: at each failure up to `t` the weight over `S_0`. -/
noncomputable def Lam (t : ℝ) (ω : Ω) : ℝ := ∑ i, D.N.value i (D.gain i) t ω

/-- what it is about, `∫ 1(S_0 > 0) λ ds` -/
noncomputable def target (t : ℝ) (ω : Ω) : ℝ := ∫ s in Ioc 0 t, if 0 < D.S0 s ω then D.lam s ω else 0

/-- the score up to `u`, `∑ ∫ w_i (Z_i - E) dM_i` -/
noncomputable def score (c : Fin p) (u : ℝ) (ω : Ω) : ℝ := ∑ i, D.N.excess i (D.pull c i) u ω

/-! ### What is known just before each time -/

lemma risk_known (i : ι) : KnownBefore 𝓕 (D.risk i) := by
  refine KnownBefore.ite ((D.w_known i).times ?_) (known_const 0) (D.R_known i)
  have h : KnownBefore 𝓕 fun s ω => D.Z i s ω ⬝ᵥ D.beta := KnownBefore.sum fun c _ => (D.Z_known i c).times (known_const _)
  exact h.map Real.measurable_exp

lemma S0_known : KnownBefore 𝓕 D.S0 := KnownBefore.sum fun i _ => D.risk_known i

lemma known_over {H K : ℝ → Ω → ℝ} (h : KnownBefore 𝓕 H) (k : KnownBefore 𝓕 K) : KnownBefore 𝓕 fun s ω => H s ω / K s ω :=
  (h.pair k).map (f := fun x : ℝ × ℝ => x.1 / x.2) (measurable_fst.div measurable_snd)

lemma E_known (c : Fin p) : KnownBefore 𝓕 (D.E c) := known_over (KnownBefore.sum fun i _ => (D.risk_known i).times (D.Z_known i c)) D.S0_known

lemma gain_known (i : ι) : KnownBefore 𝓕 (D.gain i) := KnownBefore.ite (known_over (D.w_known i) D.S0_known) (known_const 0) (D.R_known i)

lemma pull_known (c : Fin p) (i : ι) : KnownBefore 𝓕 (D.pull c i) := by
  refine KnownBefore.ite ((D.w_known i).times ?_) (known_const 0) (D.R_known i)
  exact ((D.Z_known i c).pair (D.E_known c)).map (f := fun x : ℝ × ℝ => x.1 - x.2) (measurable_fst.sub measurable_snd)

/-! ### At one time -/

omit [DecidableEq ι] in
lemma risk_nonneg [DecidableEq ι] (i : ι) (s : ℝ) (ω : Ω) : 0 ≤ D.risk i s ω := by
  unfold risk; split_ifs with h
  · exact mul_nonneg (D.w_pos i s ω h).le (Real.exp_pos _).le
  · exact le_rfl

/-- `∑ (w_i / S_0) Y_i e^(β' Z_i) λ = 1(S_0 > 0) λ` -/
lemma gain_rate (s : ℝ) (ω : Ω) : ∑ i, D.gain i s ω * D.N.rate i s ω = if 0 < D.S0 s ω then D.lam s ω else 0 := by
  have h1 : ∀ i, D.gain i s ω * D.N.rate i s ω = D.risk i s ω * (D.lam s ω / D.S0 s ω) := fun i => by
    unfold gain risk; split_ifs with h
    · rw [D.rate_at_risk i s ω h]; ring
    · ring
  simp only [h1]
  rw [← Finset.sum_mul]
  change D.S0 s ω * _ = _
  split_ifs with h
  · field_simp
  · have h2 : D.S0 s ω = 0 := le_antisymm (not_lt.mp h) (Finset.sum_nonneg fun i _ => D.risk_nonneg i s ω)
    rw [h2, zero_mul]

/-- "With one weight `w` it is `w² ∑ Y_i e^(β' Z_i) (Z_i - E) = w (S_1 - E S_0) = 0`." -/
lemma one_weight (c : Fin p) (s : ℝ) (ω : Ω) (h : ∀ i ∈ D.R s ω, ∀ j ∈ D.R s ω, D.w i s ω = D.w j s ω) :
    ∑ i, (if i ∈ D.R s ω then D.w i s ω ^ 2 * Real.exp (D.Z i s ω ⬝ᵥ D.beta) * (D.Z i s ω c - D.E c s ω) else 0) = 0 := by
  rcases (D.R s ω).eq_empty_or_nonempty with h0 | ⟨j, hj⟩
  · simp [h0]
  · have h1 : ∀ i, (if i ∈ D.R s ω then D.w i s ω ^ 2 * Real.exp (D.Z i s ω ⬝ᵥ D.beta) * (D.Z i s ω c - D.E c s ω) else 0) =
        D.w j s ω * (D.risk i s ω * D.Z i s ω c - D.E c s ω * D.risk i s ω) := fun i => by
      unfold risk; split_ifs with hi
      · rw [h i hi j hj]; ring
      · ring
    have h2 : D.S0 s ω ≠ 0 := by
      refine (Finset.sum_pos' (fun i _ => D.risk_nonneg i s ω) ⟨j, Finset.mem_univ j, ?_⟩).ne'
      unfold risk; rw [ite_eq_left hj]; exact mul_pos (D.w_pos j s ω hj) (Real.exp_pos _)
    simp only [h1]
    rw [← Finset.mul_sum, Finset.sum_sub_distrib, ← Finset.mul_sum]
    change _ * (_ - D.E c s ω * D.S0 s ω) = 0
    rw [E, div_mul_cancel₀ _ h2, sub_self, mul_zero]

/-! ### Two sums over the failures -/

variable [IsProbabilityMeasure P]

/-- For what is known just before each time and bounded: the sums `∑ ∫ H_i dM_i` and `∑ ∫ K_i dM_i` have the mean 0, and their covariance is
the mean of the sum of `H_i K_i` over the failures. -/
lemma two_sums {N : Failures 𝓕 P ι} {H K : ι → ℝ → Ω → ℝ} (hH : ∀ i, KnownBefore 𝓕 (H i)) (hK : ∀ i, KnownBefore 𝓕 (K i)) {c u : ℝ}
    (hu : 0 ≤ u) (cH : ∀ i, ∀ s ∈ Ioc 0 u, ∀ ω, |H i s ω| ≤ c) (cK : ∀ i, ∀ s ∈ Ioc 0 u, ∀ ω, |K i s ω| ≤ c) :
    ∫ ω, ∑ i, N.excess i (H i) u ω ∂P = 0 ∧
    cov[fun ω => ∑ i, N.excess i (H i) u ω, fun ω => ∑ i, N.excess i (K i) u ω; P] =
      ∫ ω, ∑ i, N.value i (fun s ω => H i s ω * K i s ω) u ω ∂P := by
  have mean0 : ∀ {H : ι → ℝ → Ω → ℝ}, (∀ i, KnownBefore 𝓕 (H i)) → (∀ i, ∀ s ∈ Ioc 0 u, ∀ ω, |H i s ω| ≤ c) →
      ∫ ω, ∑ i, N.excess i (H i) u ω ∂P = 0 := fun {H} hH cH => by
    have h1 := fun i => N.value_integrable i (hH i) (cH i) hu
    have h2 := fun i => N.mean_excess i (hH i) hu (h1 i)
    have h3 : ∀ i, Integrable (fun ω => N.excess i (H i) u ω) P := fun i => (h1 i).sub (h2 i).2.1
    rw [integral_finsetSum _ fun i _ => h3 i]
    refine Finset.sum_eq_zero fun i _ => ?_
    change ∫ ω, N.value i (H i) u ω - N.drift i (H i) u ω ∂P = 0
    rw [integral_sub (h1 i) (h2 i).2.1, (h2 i).2.2, sub_self]
  refine ⟨mean0 hH cH, ?_⟩
  rw [covariance, mean0 hH cH, mean0 hK cK]
  simp only [sub_zero]
  rw [(N.mean_square hH hK cH cK hu).2, integral_finsetSum]
  intro i _
  refine N.value_integrable i ((hH i).times (hK i)) (c := c * c) (fun s hs ω => ?_) hu
  rw [abs_mul]; exact mul_le_mul (cH i s hs ω) (cK i s hs ω) (abs_nonneg _) ((abs_nonneg _).trans (cH i s hs ω))

/-- `Λ(t) - ∫ 1(S_0 > 0) λ ds = ∑ ∫ (w_i / S_0) dM_i` -/
lemma error_eq {c t : ℝ} (ht : 0 ≤ t) (hg : ∀ i, ∀ s ∈ Ioc 0 t, ∀ ω, |D.gain i s ω| ≤ c) :
    (fun ω => D.Lam t ω - D.target t ω) =ᵐ[P] fun ω => ∑ i, D.N.excess i (D.gain i) t ω := by
  have h : ∀ᵐ ω ∂P, ∀ i, IntegrableOn (fun s => D.gain i s ω * D.N.rate i s ω) (Ioc 0 t) :=
    ae_all_iff.2 fun i => D.N.ae_integrable i (D.gain_known i) (hg i) ht
  filter_upwards [h] with ω hω
  simp only [Failures.excess, Finset.sum_sub_distrib]
  rw [Lam, target]
  congr 1
  simp only [Failures.drift]
  rw [← integral_finsetSum _ fun i _ => hω i]
  exact integral_congr_ae (Filter.Eventually.of_forall fun s => (D.gain_rate s ω).symm)

/-! ### Theorem 3 -/

/-- **Theorem 3** of cox_weights.rst, the variance. With the true coefficients known, `Λ(t)` has the mean of `∫ 1(S_0 > 0) λ ds`, and the
variance of the difference is the mean of the sum of `(w_i / S_0)²` over the failures: with the square of the weight. -/
theorem weights_mean_variance {c t : ℝ} (ht : 0 ≤ t) (hg : ∀ i, ∀ s ∈ Ioc 0 t, ∀ ω, |D.gain i s ω| ≤ c) :
    ∫ ω, (D.Lam t ω - D.target t ω) ∂P = 0 ∧
    Var[fun ω => D.Lam t ω - D.target t ω; P] = ∫ ω, ∑ i, D.N.value i (fun s ω => D.gain i s ω ^ 2) t ω ∂P := by
  obtain ⟨h1, h2⟩ := two_sums (N := D.N) D.gain_known D.gain_known ht hg hg
  have he := D.error_eq ht hg
  have hae : AEMeasurable (fun ω => ∑ i, D.N.excess i (D.gain i) t ω) P := by
    refine Finset.aemeasurable_fun_sum _ fun i _ => ?_
    have h3 := D.N.value_integrable i (D.gain_known i) (hg i) ht
    exact (h3.sub (D.N.mean_excess i (D.gain_known i) ht h3).2.1).aemeasurable
  refine ⟨by rw [integral_congr_ae he, h1], ?_⟩
  rw [variance_congr he, ← covariance_self hae, h2]
  simp only [sq]

/-- a quantity that is taken up to `t` only -/
lemma excess_upto (N : Failures 𝓕 P ι) (i : ι) (H : ℝ → Ω → ℝ) {t u : ℝ} (htu : t ≤ u) (ω : Ω) :
    N.excess i (fun s ω => if s ≤ t then H s ω else 0) u ω = N.excess i H t ω := by
  classical
  have h1 : N.value i (fun s ω => if s ≤ t then H s ω else 0) u ω = N.value i H t ω := by
    unfold Failures.value
    by_cases h : ω ∈ N.fails i <;> by_cases h' : N.T i ω ≤ t
    · simp [h, h', h'.trans htu]
    · simp [h, h']
    · simp [h]
    · simp [h]
  have h2 : N.drift i (fun s ω => if s ≤ t then H s ω else 0) u ω = N.drift i H t ω := by
    unfold Failures.drift
    have h3 : ∀ s, (if s ≤ t then H s ω else 0) * N.rate i s ω = (Iic t).indicator (fun s => H s ω * N.rate i s ω) s := fun s => by
      by_cases h : s ≤ t <;> simp [indicator, h]
    simp only [h3]
    rw [setIntegral_indicator measurableSet_Iic, Ioc_inter_Iic, min_eq_right htu]
  rw [Failures.excess, Failures.excess, h1, h2]

/-- **Theorem 3** of cox_weights.rst, the covariance with the score up to any `u ≥ t`: it is
`E ∫_0^t ∑ Y_i w_i² e^(β' Z_i) (Z_i - E) λ / S_0 ds`. -/
theorem weights_mean_covariance {c t u : ℝ} (ht : 0 ≤ t) (htu : t ≤ u) (hg : ∀ i, ∀ s ∈ Ioc 0 u, ∀ ω, |D.gain i s ω| ≤ c)
    (j : Fin p) (hp : ∀ i, ∀ s ∈ Ioc 0 u, ∀ ω, |D.pull j i s ω| ≤ c) :
    cov[fun ω => D.Lam t ω - D.target t ω, D.score j u; P] = ∫ ω, (∫ s in Ioc 0 t,
      (∑ i, if i ∈ D.R s ω then D.w i s ω ^ 2 * Real.exp (D.Z i s ω ⬝ᵥ D.beta) * (D.Z i s ω j - D.E j s ω) else 0) *
        D.lam s ω / D.S0 s ω) ∂P := by
  have hu := ht.trans htu
  have hg' : ∀ i, ∀ s ∈ Ioc 0 t, ∀ ω, |D.gain i s ω| ≤ c := fun i s hs ω => hg i s ⟨hs.1, hs.2.trans htu⟩ ω
  let H : ι → ℝ → Ω → ℝ := fun i s ω => if s ≤ t then D.gain i s ω else 0
  have hH : ∀ i, KnownBefore 𝓕 (H i) := fun i => KnownBefore.ite (D.gain_known i) (known_const 0) (measurableSet_upto ht)
  have cH : ∀ i, ∀ s ∈ Ioc 0 u, ∀ ω, |H i s ω| ≤ c := fun i s hs ω => by
    show |if s ≤ t then D.gain i s ω else 0| ≤ c
    split_ifs
    · exact hg i s hs ω
    · rw [abs_zero]; exact (abs_nonneg _).trans (hg i s hs ω)
  obtain ⟨-, h2⟩ := two_sums (N := D.N) hH (D.pull_known j) hu cH hp
  have he : (fun ω => D.Lam t ω - D.target t ω) =ᵐ[P] fun ω => ∑ i, D.N.excess i (H i) u ω := by
    filter_upwards [D.error_eq ht hg'] with ω hω
    rw [hω]; exact Finset.sum_congr rfl fun i _ => (excess_upto D.N i (D.gain i) htu ω).symm
  have hcov : cov[fun ω => D.Lam t ω - D.target t ω, D.score j u; P] =
      cov[fun ω => ∑ i, D.N.excess i (H i) u ω, fun ω => ∑ i, D.N.excess i (D.pull j i) u ω; P] := by
    rw [covariance, covariance, integral_congr_ae he]
    refine integral_congr_ae ?_
    filter_upwards [he] with ω hω
    rw [hω]; rfl
  rw [hcov, h2]
  -- from the failures to the rates
  have kn : ∀ i, KnownBefore 𝓕 fun s ω => H i s ω * D.pull j i s ω := fun i => (hH i).times (D.pull_known j i)
  have bd : ∀ i, ∀ s ∈ Ioc 0 u, ∀ ω, |H i s ω * D.pull j i s ω| ≤ c * c := fun i s hs ω => by
    rw [abs_mul]; exact mul_le_mul (cH i s hs ω) (hp i s hs ω) (abs_nonneg _) ((abs_nonneg _).trans (cH i s hs ω))
  have iv := fun i => D.N.value_integrable i (kn i) (bd i) hu
  have me := fun i => D.N.mean_excess i (kn i) hu (iv i)
  rw [integral_finsetSum _ fun i _ => iv i, Finset.sum_congr rfl fun i _ => (me i).2.2, ← integral_finsetSum _ fun i _ => (me i).2.1]
  have hint : ∀ᵐ ω ∂P, ∀ i, IntegrableOn (fun s => H i s ω * D.pull j i s ω * D.N.rate i s ω) (Ioc 0 u) :=
    ae_all_iff.2 fun i => D.N.ae_integrable i (kn i) (bd i) hu
  refine integral_congr_ae ?_
  filter_upwards [hint] with ω hω
  simp only [Failures.drift]
  rw [← integral_finsetSum _ fun i _ => hω i]
  have h3 : ∀ s, ∑ i, H i s ω * D.pull j i s ω * D.N.rate i s ω = (Iic t).indicator (fun s =>
      (∑ i, if i ∈ D.R s ω then D.w i s ω ^ 2 * Real.exp (D.Z i s ω ⬝ᵥ D.beta) * (D.Z i s ω j - D.E j s ω) else 0) *
        D.lam s ω / D.S0 s ω) s := fun s => by
    by_cases h : s ≤ t
    · rw [indicator_of_mem (mem_Iic.mpr h), Finset.sum_mul, Finset.sum_div]
      refine Finset.sum_congr rfl fun i _ => ?_
      show (if s ≤ t then D.gain i s ω else 0) * _ * _ = _
      rw [ite_eq_left h, gain, pull]
      split_ifs with hi
      · rw [D.rate_at_risk i s ω hi]; ring
      · simp
    · rw [indicator_of_notMem (by simpa using h)]
      refine Finset.sum_eq_zero fun i _ => ?_
      show (if s ≤ t then D.gain i s ω else 0) * _ * _ = _
      rw [ite_eq_right h]; ring
  simp only [h3]
  rw [setIntegral_indicator measurableSet_Iic, Ioc_inter_Iic, min_eq_right htu]

/-- **Theorem 3** of cox_weights.rst, the last words: the covariance is 0 if all weights are the same. -/
theorem weights_mean_one_weight {c t u : ℝ} (ht : 0 ≤ t) (htu : t ≤ u) (hg : ∀ i, ∀ s ∈ Ioc 0 u, ∀ ω, |D.gain i s ω| ≤ c)
    (j : Fin p) (hp : ∀ i, ∀ s ∈ Ioc 0 u, ∀ ω, |D.pull j i s ω| ≤ c)
    (hw : ∀ s ω, ∀ i ∈ D.R s ω, ∀ l ∈ D.R s ω, D.w i s ω = D.w l s ω) :
    cov[fun ω => D.Lam t ω - D.target t ω, D.score j u; P] = 0 := by
  rw [D.weights_mean_covariance ht htu hg j hp]
  simp [D.one_weight j _ _ (hw _ _)]

/-! ### The failures that are set aside -/

/-- the unit's share of the risk, `h = e_i / S_0` -/
noncomputable def share (i : ι) (s : ℝ) (ω : Ω) : ℝ := D.risk i s ω / D.S0 s ω

lemma heavy_known (i : ι) : MeasurableSet[predictable 𝓕] {x : ℝ × Ω | 1 / 2 < D.share i x.1 x.2} :=
  (known_over (D.risk_known i) D.S0_known) (measurableSet_Ioi (a := (1 / 2 : ℝ)))

open Classical in
/-- `w_i / S_0` where the unit's share is above 1/2 -/
noncomputable def heavy (i : ι) (s : ℝ) (ω : Ω) : ℝ := if 1 / 2 < D.share i s ω then D.gain i s ω else 0

open Classical in
/-- and where it is not -/
noncomputable def light (i : ι) (s : ℝ) (ω : Ω) : ℝ := if 1 / 2 < D.share i s ω then 0 else D.gain i s ω

/-- "The mean of these squares is the variance of that part, and the two parts are uncorrelated": the error of `Λ(t)` is the sum of the
part of the units with a share above 1/2 and of the others; each has the mean 0; the variance of the first is the mean of the sum of
`(w_i / S_0)²` over the failures with a share above 1/2, which are set aside; and the covariance of the two is 0. -/
theorem weights_set_aside {c t : ℝ} (ht : 0 ≤ t) (hg : ∀ i, ∀ s ∈ Ioc 0 t, ∀ ω, |D.gain i s ω| ≤ c) :
    ((fun ω => D.Lam t ω - D.target t ω) =ᵐ[P] fun ω => ∑ i, D.N.excess i (D.heavy i) t ω + ∑ i, D.N.excess i (D.light i) t ω) ∧
    ∫ ω, ∑ i, D.N.excess i (D.heavy i) t ω ∂P = 0 ∧ ∫ ω, ∑ i, D.N.excess i (D.light i) t ω ∂P = 0 ∧
    Var[fun ω => ∑ i, D.N.excess i (D.heavy i) t ω; P] = ∫ ω, ∑ i, D.N.value i (fun s ω => D.heavy i s ω ^ 2) t ω ∂P ∧
    cov[fun ω => ∑ i, D.N.excess i (D.heavy i) t ω, fun ω => ∑ i, D.N.excess i (D.light i) t ω; P] = 0 := by
  classical
  have kh : ∀ i, KnownBefore 𝓕 (D.heavy i) := fun i => KnownBefore.ite (D.gain_known i) (known_const 0) (D.heavy_known i)
  have kl : ∀ i, KnownBefore 𝓕 (D.light i) := fun i => KnownBefore.ite (known_const 0) (D.gain_known i) (D.heavy_known i)
  have bh : ∀ i, ∀ s ∈ Ioc 0 t, ∀ ω, |D.heavy i s ω| ≤ c := fun i s hs ω => by
    unfold heavy; split_ifs
    · exact hg i s hs ω
    · rw [abs_zero]; exact (abs_nonneg _).trans (hg i s hs ω)
  have bl : ∀ i, ∀ s ∈ Ioc 0 t, ∀ ω, |D.light i s ω| ≤ c := fun i s hs ω => by
    unfold light; split_ifs
    · rw [abs_zero]; exact (abs_nonneg _).trans (hg i s hs ω)
    · exact hg i s hs ω
  obtain ⟨m1, c1⟩ := two_sums (N := D.N) kh kh ht bh bh
  obtain ⟨-, c2⟩ := two_sums (N := D.N) kh kl ht bh bl
  obtain ⟨m2, -⟩ := two_sums (N := D.N) kl kl ht bl bl
  refine ⟨?_, m1, m2, ?_, ?_⟩
  · have hi : ∀ᵐ ω ∂P, ∀ i, IntegrableOn (fun s => D.heavy i s ω * D.N.rate i s ω) (Ioc 0 t) ∧
        IntegrableOn (fun s => D.light i s ω * D.N.rate i s ω) (Ioc 0 t) := ae_all_iff.2 fun i =>
      (D.N.ae_integrable i (kh i) (bh i) ht).and (D.N.ae_integrable i (kl i) (bl i) ht)
    filter_upwards [D.error_eq ht hg, hi] with ω h1 h2
    rw [h1, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hs : ∀ s ω, D.gain i s ω = D.heavy i s ω + D.light i s ω := fun s ω => by unfold heavy light; split_ifs <;> simp
    have v : D.N.value i (D.gain i) t ω = D.N.value i (D.heavy i) t ω + D.N.value i (D.light i) t ω := by
      unfold Failures.value; split_ifs
      · exact hs _ _
      · simp
    have d : D.N.drift i (D.gain i) t ω = D.N.drift i (D.heavy i) t ω + D.N.drift i (D.light i) t ω := by
      unfold Failures.drift
      rw [← integral_add (h2 i).1 (h2 i).2]
      exact integral_congr_ae (Filter.Eventually.of_forall fun s => by simp only [hs]; ring)
    rw [Failures.excess, Failures.excess, Failures.excess, v, d]; ring
  · have hae : AEMeasurable (fun ω => ∑ i, D.N.excess i (D.heavy i) t ω) P := by
      refine Finset.aemeasurable_fun_sum _ fun i _ => ?_
      have h3 := D.N.value_integrable i (kh i) (bh i) ht
      exact (h3.sub (D.N.mean_excess i (kh i) ht h3).2.1).aemeasurable
    rw [← covariance_self hae, c1]; simp only [sq]
  · rw [c2]
    have : ∀ i s ω, D.heavy i s ω * D.light i s ω = 0 := fun i s ω => by unfold heavy light; split_ifs <;> simp
    simp [this, Failures.value]

end Cohort

end Surpyval.CoxWeightsMean

#print axioms Surpyval.CoxWeightsMean.Cohort.weights_mean_variance
#print axioms Surpyval.CoxWeightsMean.Cohort.weights_mean_covariance
#print axioms Surpyval.CoxWeightsMean.Cohort.weights_mean_one_weight
#print axioms Surpyval.CoxWeightsMean.Cohort.weights_set_aside
