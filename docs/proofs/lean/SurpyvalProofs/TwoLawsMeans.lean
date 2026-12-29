import SurpyvalProofs.TwoLawsSample

/-!
# The coefficients from the means go to the true ones

Theorem 4 (a) of `docs/proofs/regressions_by_moments_two_laws.rst`. The units are drawn at random: the covariates
`Z k` and the age `T k` that the unit would have at the covariates 0 are independent of each other and of those of
the other units, and `x k = e^(γ Z k) T k`.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory Matrix
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.TwoLawsSample

namespace Surpyval.TwoLawsMeans

variable {Ω : Type*} [MeasurableSpace Ω] {Pr : Measure Ω} [IsProbabilityMeasure Pr] {p : ℕ}
  {T : ℕ → Ω → ℝ} {Z : ℕ → Ω → Fin p → ℝ}

/-- The variance matrix of the covariates. -/
noncomputable def spreadOf (Pr : Measure Ω) (Z : ℕ → Ω → Fin p → ℝ) : Matrix (Fin p) (Fin p) ℝ :=
  fun i j => cov[fun ω => Z 0 ω i, fun ω => Z 0 ω j; Pr]

/-- A random sample: units that are independent and alike, with bounded covariates whose variance matrix has an
inverse, and a `T` above 0 that is independent of them. -/
structure RandomSample (Pr : Measure Ω) (T : ℕ → Ω → ℝ) (Z : ℕ → Ω → Fin p → ℝ) : Prop where
  /-- the units are independent -/
  units : iIndepFun (fun k ω => (Z k ω, T k ω)) Pr
  /-- and alike -/
  alike : ∀ k, IdentDistrib (fun ω => (Z k ω, T k ω)) (fun ω => (Z 0 ω, T 0 ω)) Pr Pr
  /-- `T` is independent of the covariates -/
  apart : IndepFun (Z 0) (T 0) Pr
  pos : ∀ᵐ ω ∂Pr, 0 < T 0 ω
  bounded : ∃ M : ℝ, ∀ᵐ ω ∂Pr, ∀ i, |Z 0 ω i| ≤ M
  spread : IsUnit (spreadOf Pr Z)

/-- The age of the unit `k`. -/
noncomputable def ageAt (gam : Fin p → ℝ) (T : ℕ → Ω → ℝ) (Z : ℕ → Ω → Fin p → ℝ) (k : ℕ) (ω : Ω) : ℝ :=
  exp (gam ⬝ᵥ Z k ω) * T k ω

section sample
variable (h : RandomSample Pr T Z)
include h

lemma pair_meas : AEMeasurable (fun ω => (Z 0 ω, T 0 ω)) Pr := (h.alike 0).aemeasurable_fst

lemma T_meas : AEMeasurable (T 0) Pr := measurable_snd.comp_aemeasurable (pair_meas h)

lemma Z_meas : AEMeasurable (Z 0) Pr := measurable_fst.comp_aemeasurable (pair_meas h)

omit [IsProbabilityMeasure Pr] in
/-- The law of large numbers for any number that is worked out from one unit. -/
lemma large_numbers {f : (Fin p → ℝ) × ℝ → ℝ} (hf : Measurable f)
    (hi : Integrable (fun ω => f (Z 0 ω, T 0 ω)) Pr) :
    ∀ᵐ ω ∂Pr, Tendsto (meanOf fun k => f (Z k ω, T k ω)) atTop (𝓝 (∫ ω, f (Z 0 ω, T 0 ω) ∂Pr)) :=
  strong_law_ae_real (fun k ω => f (Z k ω, T k ω)) hi
    (fun _ _ hij => (h.units.indepFun hij).comp hf hf) fun k => (h.alike k).comp hf

omit [IsProbabilityMeasure Pr] in
/-- What is so for the first unit is so for all. -/
lemma all_units {q : (Fin p → ℝ) × ℝ → Prop} (hq : MeasurableSet {y | q y})
    (h0 : ∀ᵐ ω ∂Pr, q (Z 0 ω, T 0 ω)) : ∀ᵐ ω ∂Pr, ∀ k, q (Z k ω, T k ω) :=
  ae_all_iff.mpr fun k => (h.alike k).symm.ae_snd hq h0

end sample

lemma measurable_one (i : Fin (p + 1)) : Measurable fun z : Fin p → ℝ => withOne z i := by
  refine Fin.cases ?_ (fun j => ?_) i
  · simp only [withOne, Fin.cons_zero]; exact measurable_const
  · simp only [withOne, Fin.cons_succ]; exact measurable_pi_apply j

section means
variable (h : RandomSample Pr T Z)
include h

lemma one_bounded : ∃ M : ℝ, ∀ᵐ ω ∂Pr, ∀ i, ‖withOne (Z 0 ω) i‖ ≤ M := by
  obtain ⟨M, hM⟩ := h.bounded
  refine ⟨max 1 M, ?_⟩
  filter_upwards [hM] with ω hω i
  refine Fin.cases ?_ (fun j => ?_) i
  · simp [withOne]
  · simpa [withOne] using (hω j).trans (le_max_right 1 M)

lemma one_meas (i : Fin (p + 1)) : AEMeasurable (fun ω => withOne (Z 0 ω) i) Pr :=
  (measurable_one i).comp_aemeasurable (Z_meas h)

lemma prod_int (i j : Fin (p + 1)) : Integrable (fun ω => withOne (Z 0 ω) i * withOne (Z 0 ω) j) Pr := by
  obtain ⟨M, hM⟩ := one_bounded h
  refine Integrable.of_bound ((one_meas h i).mul (one_meas h j)).aestronglyMeasurable (M * M) ?_
  filter_upwards [hM] with ω hω
  rw [norm_mul]
  exact mul_le_mul (hω i) (hω j) (norm_nonneg _) ((norm_nonneg _).trans (hω i))

/-- `E[u u']` -/
noncomputable def second (Pr : Measure Ω) (Z : ℕ → Ω → Fin p → ℝ) :
    Matrix (Fin (p + 1)) (Fin (p + 1)) ℝ :=
  fun i j => ∫ ω, withOne (Z 0 ω) i * withOne (Z 0 ω) j ∂Pr

lemma Z_Lp (i : Fin p) : MemLp (fun ω => Z 0 ω i) 2 Pr := by
  obtain ⟨M, hM⟩ := h.bounded
  refine MemLp.of_bound ((measurable_pi_apply i).comp_aemeasurable (Z_meas h)).aestronglyMeasurable M ?_
  filter_upwards [hM] with ω hω using hω i

lemma spread_posDef : (spreadOf Pr Z).PosDef := by
  have h1 : (spreadOf Pr Z).PosSemidef := posSemidef_covariance fun i => Z_Lp h i
  exact h1.posDef_iff_isUnit.mpr h.spread

/-- `v' E[u u'] v = (v0 + v z̄)² + v' C v`. -/
lemma second_form (v : Fin (p + 1) → ℝ) :
    v ⬝ᵥ second Pr Z *ᵥ v = (v 0 + ∑ i, v i.succ * ∫ ω, Z 0 ω i ∂Pr) ^ 2 +
      (fun i => v (Fin.succ i)) ⬝ᵥ spreadOf Pr Z *ᵥ fun i => v (Fin.succ i) := by
  have h00 : second Pr Z 0 0 = 1 := by simp [second, withOne]
  have h0 : ∀ j : Fin p, second Pr Z 0 j.succ = ∫ ω, Z 0 ω j ∂Pr := fun j => by simp [second, withOne]
  have h0' : ∀ j : Fin p, second Pr Z j.succ 0 = ∫ ω, Z 0 ω j ∂Pr := fun j => by simp [second, withOne]
  have hs : ∀ i j : Fin p, second Pr Z i.succ j.succ =
      spreadOf Pr Z i j + (∫ ω, Z 0 ω i ∂Pr) * ∫ ω, Z 0 ω j ∂Pr := fun i j => by
    rw [spreadOf, covariance_eq_sub (Z_Lp h i) (Z_Lp h j)]
    simp [second, withOne]
  simp only [dotProduct, mulVec, Fin.sum_univ_succ, h00, h0, h0', hs]
  set m := fun i => ∫ ω, Z 0 ω i ∂Pr
  have e1 : ∀ i : Fin p, v i.succ * (m i * v 0 + ∑ j : Fin p, (spreadOf Pr Z i j + m i * m j) * v j.succ) =
      v 0 * (v i.succ * m i) + (v i.succ * ∑ j, spreadOf Pr Z i j * v j.succ +
        v i.succ * m i * ∑ j, v j.succ * m j) := by
    intro i
    have : ∑ j : Fin p, (spreadOf Pr Z i j + m i * m j) * v j.succ =
        ∑ j, spreadOf Pr Z i j * v j.succ + m i * ∑ j, v j.succ * m j := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [this]; ring
  have e2 : ∑ j : Fin p, m j * v j.succ = ∑ j, v j.succ * m j := Finset.sum_congr rfl fun j _ => mul_comm _ _
  show v 0 * (1 * v 0 + ∑ j : Fin p, m j * v j.succ) + ∑ i : Fin p, v i.succ * (m i * v 0 + ∑ j : Fin p,
    (spreadOf Pr Z i j + m i * m j) * v j.succ) = _
  rw [Finset.sum_congr rfl fun i _ => e1 i, Finset.sum_add_distrib, Finset.sum_add_distrib, e2,
    ← Finset.mul_sum, ← Finset.sum_mul]
  ring

lemma second_posDef : (second Pr Z).PosDef := by
  refine PosDef.of_dotProduct_mulVec_pos ?_ fun v hv => ?_
  · ext i j; simp [second, mul_comm]
  · rw [star_trivial, second_form h]
    have hC := spread_posDef h
    by_cases hv' : (fun i : Fin p => v i.succ) = 0
    · have h0 : v 0 ≠ 0 := fun h0 => hv (by
        funext i; refine Fin.cases h0 (fun j => congrFun hv' j) i)
      have h1 : ∀ i : Fin p, v i.succ = 0 := fun i => congrFun hv' i
      have h2 : 0 < v 0 ^ 2 := by positivity
      rw [hv', zero_dotProduct, add_zero, Finset.sum_eq_zero fun i _ => by rw [h1, zero_mul], add_zero]
      exact h2
    · have h1 := hC.dotProduct_mulVec_pos hv'
      rw [star_trivial] at h1
      positivity

variable {t0 : ℝ}

/-- The law of large numbers for the two means of `TwoLawsSample.lean`. -/
lemma means_arrive (hi : Integrable (T 0) Pr) (hm : ∫ ω, T 0 ω ∂Pr = exp t0) :
    ∀ᵐ ω ∂Pr, (∀ i j, Tendsto (fun N => bendOf (fun k => T k ω * exp (-t0)) (fun k => Z k ω) N i j) atTop
        (𝓝 (second Pr Z i j))) ∧
      ∀ i, Tendsto (meanOf fun k => (T k ω * exp (-t0) - 1) * withOne (Z k ω) i) atTop (𝓝 0) := by
  obtain ⟨M, hM⟩ := one_bounded h
  have hE : ∫ ω, T 0 ω * exp (-t0) ∂Pr = 1 := by
    rw [integral_mul_const, hm, ← exp_add, add_neg_cancel, exp_zero]
  have hiT : Integrable (fun ω => T 0 ω * exp (-t0)) Pr := hi.mul_const _
  -- a mean of `T` times something of the covariates
  have key : ∀ g : (Fin p → ℝ) → ℝ, Measurable g → (Integrable (fun ω => g (Z 0 ω)) Pr) →
      Integrable (fun ω => T 0 ω * exp (-t0) * g (Z 0 ω)) Pr ∧
        ∫ ω, T 0 ω * exp (-t0) * g (Z 0 ω) ∂Pr = ∫ ω, g (Z 0 ω) ∂Pr := by
    intro g hg hgi
    have hind : IndepFun (fun ω => T 0 ω * exp (-t0)) (fun ω => g (Z 0 ω)) Pr :=
      (h.apart.symm).comp (measurable_id.mul_const (exp (-t0))) hg
    refine ⟨hind.integrable_mul hiT hgi, ?_⟩
    rw [hind.integral_fun_mul_eq_mul_integral hiT.aestronglyMeasurable hgi.aestronglyMeasurable, hE, one_mul]
  have h1 : ∀ i j, ∀ᵐ ω ∂Pr, Tendsto (fun N => bendOf (fun k => T k ω * exp (-t0)) (fun k => Z k ω) N i j)
      atTop (𝓝 (second Pr Z i j)) := by
    intro i j
    have hg : Measurable fun z : Fin p → ℝ => withOne z i * withOne z j :=
      (measurable_one i).mul (measurable_one j)
    obtain ⟨k1, k2⟩ := key _ hg (prod_int h i j)
    have h2 := large_numbers h (f := fun y => y.2 * exp (-t0) * (withOne y.1 i * withOne y.1 j))
      ((measurable_snd.mul_const _).mul (hg.comp measurable_fst)) k1
    filter_upwards [h2] with ω hω
    rw [k2] at hω
    have h3 : (fun N => bendOf (fun k => T k ω * exp (-t0)) (fun k => Z k ω) N i j) =
        meanOf fun k => T k ω * exp (-t0) * (withOne (Z k ω) i * withOne (Z k ω) j) := by
      funext N; simp only [bendOf, mul_assoc]
    rw [h3]; exact hω
  have h4 : ∀ i, ∀ᵐ ω ∂Pr, Tendsto (meanOf fun k => (T k ω * exp (-t0) - 1) * withOne (Z k ω) i) atTop
      (𝓝 0) := by
    intro i
    have hu : Integrable (fun ω => withOne (Z 0 ω) i) Pr := by
      have := prod_int h i 0
      simpa [withOne] using this
    obtain ⟨k1, k2⟩ := key _ (measurable_one i) hu
    have h2 := large_numbers h (f := fun y => (y.2 * exp (-t0) - 1) * withOne y.1 i)
      (((measurable_snd.mul_const _).sub_const 1).mul ((measurable_one i).comp measurable_fst))
      (by simp only [sub_mul, one_mul]; exact k1.sub hu)
    have h5 : ∫ ω, (T 0 ω * exp (-t0) - 1) * withOne (Z 0 ω) i ∂Pr = 0 := by
      simp only [sub_mul, one_mul]
      rw [integral_sub k1 hu, k2, sub_self]
    rwa [h5] at h2
  filter_upwards [ae_all_iff.mpr fun i => ae_all_iff.mpr (h1 i), ae_all_iff.mpr h4] with ω a b
  exact ⟨a, b⟩

lemma ageAt_eq (gam : Fin p → ℝ) (t0 : ℝ) (k : ℕ) (ω : Ω) : ageAt gam T Z k ω =
    ageOf (Fin.cons t0 gam) (fun k => T k ω * exp (-t0)) (fun k => Z k ω) k := by
  have h1 : withOne (Z k ω) ⬝ᵥ (Fin.cons t0 gam : Fin (p + 1) → ℝ) = t0 + gam ⬝ᵥ Z k ω := by
    simp [withOne, dotProduct, Fin.sum_univ_succ, mul_comm]
  rw [ageAt, ageOf, h1, exp_add, exp_neg]; field_simp

/-- **Theorem 4 (a)** of regressions_by_moments_two_laws.rst: if `T` has the mean `e^θ0`, then with probability
1 the first `N` units have exactly one answer from the means for every `N` from some on, and whatever answers
are taken go to `(θ0, γ)` as `N` grows. -/
theorem two_laws_means_arrive (gam : Fin p → ℝ) (hi : Integrable (T 0) Pr)
    (hm : ∫ ω, T 0 ω ∂Pr = exp t0) :
    ∀ᵐ ω ∂Pr, (∀ᶠ N in atTop, ∃! theta, SolvesFirst (fun k => ageAt gam T Z k ω) (fun k => Z k ω) N theta) ∧
      ∀ theta : ℕ → Fin (p + 1) → ℝ,
        (∀ᶠ N in atTop, SolvesFirst (fun k => ageAt gam T Z k ω) (fun k => Z k ω) N (theta N)) →
          Tendsto theta atTop (𝓝 (Fin.cons t0 gam)) := by
  obtain ⟨M, hM⟩ := h.bounded
  have h1 := all_units h (q := fun y => 0 < y.2) (measurableSet_lt measurable_const measurable_snd) h.pos
  have h2 := all_units h (q := fun y => ∀ i, |y.1 i| ≤ M) (by
    have : {y : (Fin p → ℝ) × ℝ | ∀ i, |y.1 i| ≤ M} = ⋂ i, {y | |y.1 i| ≤ M} := by ext; simp
    rw [this]
    exact MeasurableSet.iInter fun i => measurableSet_le
      (((measurable_pi_apply i).comp measurable_fst).abs) measurable_const) hM
  filter_upwards [h1, h2, means_arrive h hi hm] with ω hT hZ hmeans
  have hr : ∀ k, 0 < T k ω * exp (-t0) := fun k => mul_pos (hT k) (exp_pos _)
  have hage : (fun k => ageAt gam T Z k ω) =
      ageOf (Fin.cons t0 gam) (fun k => T k ω * exp (-t0)) fun k => Z k ω :=
    funext fun k => ageAt_eq h gam t0 k ω
  refine ⟨?_, fun theta hs => ?_⟩
  · filter_upwards [fullRank_at_last (second_posDef h) hmeans.1] with N hN
    exact moments_one_answer (fun _ => one_pos) (fun k => mul_pos (exp_pos _) (hT k)) hN
  · rw [hage] at hs
    exact solutions_arrive hr hZ (second_posDef h) hmeans.1 hmeans.2 hs

end means

end Surpyval.TwoLawsMeans

#print axioms Surpyval.TwoLawsMeans.two_laws_means_arrive
