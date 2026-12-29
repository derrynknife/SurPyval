import SurpyvalProofs.FrailtyDefinitions

/-!
# Shared frailty: the incidence where the hazards at some covariates grow without end

Theorem 24 of `docs/proofs/frailty.rst`. The cumulative hazard of the cause `j` at the covariates `z` and the age
`x`, at a frailty of 1, is `c j * exp (s * r j) * x ^ b j`: `c j` is its rate at `φ`, `r j` the one at which its log
grows on the way, and `b j` its shape (1 for an Exponential).
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions

namespace Surpyval.FrailtyIncidence

set_option linter.unusedSectionVars false

variable {K : Type*} [Fintype K]

/-- The cumulative hazard of all causes at the age `x`. -/
noncomputable def total (c b : K → ℝ) (x : ℝ) : ℝ := ∑ j, c j * x ^ b j

/-- The density of a failure from the cause `k` at the age `x`, given the frailty `u`. -/
noncomputable def dens (c b : K → ℝ) (u : ℝ) (k : K) (x : ℝ) : ℝ :=
  u * (c k * (b k * x ^ (b k - 1))) * exp (-(u * total c b x))

/-- The incidence of the cause `k` at the age `t`: the chance to have failed from it by then. -/
noncomputable def incidence (μ : Measure ℝ) (c b : K → ℝ) (k : K) (t : ℝ) : ℝ :=
  ∫ u, (∫ x in Ioc 0 t, dens c b u k x) ∂μ

/-- The chance to have failed by the age `t`. -/
noncomputable def failed (μ : Measure ℝ) (c b : K → ℝ) (t : ℝ) : ℝ := ∫ u, (1 - exp (-(u * total c b t))) ∂μ

/-- The rates of the hazards at the step `s` of the way. -/
noncomputable def moved (c r : K → ℝ) (s : ℝ) (j : K) : ℝ := c j * exp (s * r j)

variable {c b r : K → ℝ} {u t : ℝ}

lemma dens_nonneg (hc : ∀ j, 0 ≤ c j) (hb : ∀ j, 0 < b j) (hu : 0 < u) (k : K) {x : ℝ} (hx : 0 < x) :
    0 ≤ dens c b u k x := by
  have := hc k; have := hb k; unfold dens; positivity

/-- The densities over all ages, of causes one of which has a hazard: each can be integrated, and together they make 1. -/
lemma dens_total (hc : ∀ j, 0 ≤ c j) (hb : ∀ j, 0 < b j) (h1 : ∃ j, 0 < c j) (hu : 0 < u) :
    (∀ k, IntegrableOn (dens c b u k) (Ioi 0)) ∧ ∑ k, ∫ x in Ioi 0, dens c b u k x = 1 := by
  obtain ⟨j₀, h₀⟩ := h1
  have d (x : ℝ) (hx : x ∈ Ioi (0 : ℝ)) : HasDerivAt (fun x => -exp (-(u * total c b x))) (∑ k, dens c b u k x) x := by
    have hx : 0 < x := hx
    have h2 : HasDerivAt (total c b) (∑ j, c j * (b j * x ^ (b j - 1))) x := by
      unfold total
      exact HasDerivAt.fun_sum fun j _ => ((hasDerivAt_rpow_const (Or.inl hx.ne')).const_mul (c j))
    refine ((h2.const_mul u).fun_neg.exp.fun_neg).congr_deriv ?_
    unfold dens; rw [← Finset.sum_mul, ← Finset.mul_sum]; ring
  have cont : ContinuousWithinAt (fun x => -exp (-(u * total c b x))) (Ici 0) 0 := by
    have : Continuous (total c b) := by
      unfold total
      exact continuous_finsetSum _ fun j _ => continuous_const.mul (continuous_id.rpow_const fun _ => Or.inr (hb j).le)
    exact (by fun_prop : Continuous fun x => -exp (-(u * total c b x))).continuousWithinAt
  have lim : Tendsto (fun x => -exp (-(u * total c b x))) atTop (𝓝 0) := by
    have up : Tendsto (fun x => u * total c b x) atTop atTop := by
      refine tendsto_atTop_mono' _ ?_ ((tendsto_rpow_atTop (hb j₀)).const_mul_atTop (mul_pos hu h₀))
      filter_upwards [eventually_ge_atTop 0] with x hx
      rw [mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ hu.le
      exact Finset.single_le_sum (f := fun j => c j * x ^ b j) (fun j _ => mul_nonneg (hc j) (rpow_nonneg hx _))
        (Finset.mem_univ j₀)
    simpa using (tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp up)).neg
  have nn (x : ℝ) (hx : x ∈ Ioi (0 : ℝ)) : 0 ≤ ∑ k, dens c b u k x := Finset.sum_nonneg fun k _ => dens_nonneg hc hb hu k hx
  have i := integrableOn_Ioi_deriv_of_nonneg cont d nn lim
  have e := integral_Ioi_of_hasDerivAt_of_nonneg cont d nn lim
  have each (k : K) : IntegrableOn (dens c b u k) (Ioi 0) := by
    refine Integrable.mono' i ?_ ((ae_restrict_iff' measurableSet_Ioi).mpr (ae_of_all _ fun x hx => ?_))
    · refine Measurable.aestronglyMeasurable ?_
      unfold dens total; fun_prop
    · rw [Real.norm_of_nonneg (dens_nonneg hc hb hu k hx)]
      exact Finset.single_le_sum (fun k _ => dens_nonneg hc hb hu k hx) (Finset.mem_univ k)
  refine ⟨each, ?_⟩
  rw [← integral_finsetSum _ fun k _ => each k, e]
  have : total c b 0 = 0 := by unfold total; exact Finset.sum_eq_zero fun j _ => by rw [zero_rpow (hb j).ne', mul_zero]
  rw [this]; simp

/-- Up to an age the densities make at most 1 together, and each integral is between 0 and 1. -/
lemma dens_upto (hc : ∀ j, 0 ≤ c j) (hb : ∀ j, 0 < b j) (h1 : ∃ j, 0 < c j) (hu : 0 < u) (t : ℝ) :
    (∀ k, 0 ≤ ∫ x in Ioc 0 t, dens c b u k x) ∧ ∑ k, ∫ x in Ioc 0 t, dens c b u k x ≤ 1 := by
  obtain ⟨i, e⟩ := dens_total hc hb h1 hu
  refine ⟨fun k => setIntegral_nonneg measurableSet_Ioc fun x hx => dens_nonneg hc hb hu k hx.1, ?_⟩
  rw [← e]
  exact Finset.sum_le_sum fun k _ => setIntegral_mono_set (i k)
    ((ae_restrict_iff' measurableSet_Ioi).mpr (ae_of_all _ fun x hx => dens_nonneg hc hb hu k hx))
    (Eventually.of_forall fun x (hx : x ∈ Ioc 0 t) => hx.1)

variable {v : ℝ}

open Classical in
/-- The causes of `J` alone. -/
noncomputable def lead (c b r : K → ℝ) (v : ℝ) (j : K) : ℝ := if r j = b j * v then c j else 0

/-- On the scale `y = exp (s v) x` of the age. -/
lemma rescaled (hb : ∀ j, 0 < b j) (k : K) (s : ℝ) (ht : 0 < t) : ∫ x in Ioc 0 t, dens (moved c r s) b u k x =
    ∫ y in Ioi 0, (Iic (exp (s * v) * t)).indicator (dens (fun j => c j * exp (s * (r j - b j * v))) b u k) y := by
  set a := exp (-(s * v)) with ha
  have a0 : 0 < a := exp_pos _
  have h := integral_comp_mul_left_Ioi (fun x => (Iic t).indicator (dens (moved c r s) b u k) x) 0 a0
  rw [mul_zero, smul_eq_mul, eq_inv_mul_iff_mul_eq₀ a0.ne', ← integral_const_mul] at h
  have e : ∫ x in Ioc 0 t, dens (moved c r s) b u k x = ∫ x in Ioi 0, (Iic t).indicator (dens (moved c r s) b u k) x := by
    rw [setIntegral_indicator measurableSet_Iic]; rfl
  rw [e, ← h]
  refine setIntegral_congr_fun measurableSet_Ioi fun y hy => ?_
  have hy : 0 < y := hy
  have mem : a * y ∈ Iic t ↔ y ∈ Iic (exp (s * v) * t) := by
    simp only [mem_Iic]
    rw [ha, exp_neg, inv_mul_le_iff₀ (exp_pos _)]
  have pw (p : ℝ) : (a * y) ^ p = exp (-(s * v * p)) * y ^ p := by
    rw [mul_rpow a0.le hy.le, ha, ← exp_mul]; ring_nf
  have tot : total (moved c r s) b (a * y) = total (fun j => c j * exp (s * (r j - b j * v))) b y := by
    unfold total moved
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only
    rw [pw, show s * (r j - b j * v) = s * r j + -(s * v * b j) by ring, exp_add]; ring
  by_cases hm : a * y ∈ Iic t
  · rw [indicator_of_mem hm, indicator_of_mem (mem.mp hm)]
    unfold dens
    rw [tot, pw]
    unfold moved
    have : exp (s * (r k - b k * v)) = exp (s * r k) * (a * exp (-(s * v * (b k - 1)))) := by
      rw [ha, ← exp_add, ← exp_add]; ring_nf
    dsimp only
    rw [this]; ring
  · rw [indicator_of_notMem hm, indicator_of_notMem fun h => hm (mem.mpr h), mul_zero]

/-- Given the frailty: for a cause of `J` the chance tends to that of the causes of `J` alone, over all ages. -/
lemma lead_limit (hc : ∀ j, 0 < c j) (hb : ∀ j, 0 < b j) (hv : 0 < v) (hr : ∀ j, r j ≤ b j * v) {k : K}
    (hk : r k = b k * v) (hu : 0 < u) (ht : 0 < t) :
    Tendsto (fun s => ∫ x in Ioc 0 t, dens (moved c r s) b u k x) atTop
      (𝓝 (∫ y in Ioi 0, dens (lead c b r v) b u k y)) := by
  classical
  simp only [rescaled (c := c) (r := r) (u := u) (v := v) hb k _ ht]
  -- the density of the cause `k` alone is above them all
  let only : K → ℝ := fun j => if j = k then c k else 0
  have o0 : ∀ j, 0 ≤ only j := fun j => by simp only [only]; split_ifs; exacts [(hc k).le, le_rfl]
  have tot1 (y : ℝ) : total only b y = c k * y ^ b k := by simp [total, only]
  have bound : IntegrableOn (dens only b u k) (Ioi 0) := (dens_total o0 hb ⟨k, by simp [only, hc k]⟩ hu).1 k
  refine tendsto_integral_filter_of_dominated_convergence (dens only b u k) ?_ ?_ bound ?_
  · refine Eventually.of_forall fun s => ?_
    refine Measurable.aestronglyMeasurable (Measurable.indicator ?_ measurableSet_Iic)
    unfold dens total; fun_prop
  · refine Eventually.of_forall fun s => (ae_restrict_iff' measurableSet_Ioi).mpr (ae_of_all _ fun y hy => ?_)
    have hy : 0 < y := hy
    have c' : ∀ j, 0 ≤ c j * exp (s * (r j - b j * v)) := fun j => mul_nonneg (hc j).le (exp_pos _).le
    have low : dens (fun j => c j * exp (s * (r j - b j * v))) b u k y ≤ dens only b u k y := by
      unfold dens
      have e : c k * exp (s * (r k - b k * v)) = c k := by rw [hk]; simp
      have h1 : total only b y ≤ total (fun j => c j * exp (s * (r j - b j * v))) b y := by
        rw [tot1]
        have := Finset.single_le_sum (f := fun j => c j * exp (s * (r j - b j * v)) * y ^ b j)
          (fun j _ => mul_nonneg (c' j) (rpow_nonneg hy.le _)) (Finset.mem_univ k)
        simp only [e] at this; exact this
      simp only [e, only, ite_true]
      have := hc k; have := hb k
      gcongr
    by_cases hm : y ∈ Iic (exp (s * v) * t)
    · rw [indicator_of_mem hm, Real.norm_of_nonneg (dens_nonneg c' hb hu k hy)]; exact low
    · rw [indicator_of_notMem hm, norm_zero]; exact dens_nonneg o0 hb hu k hy
  · refine (ae_restrict_iff' measurableSet_Ioi).mpr (ae_of_all _ fun y hy => ?_)
    have co (j : K) : Tendsto (fun s : ℝ => c j * exp (s * (r j - b j * v))) atTop (𝓝 (lead c b r v j)) := by
      unfold lead
      split_ifs with h
      · simp [h]
      · have : r j - b j * v < 0 := sub_neg.mpr (lt_of_le_of_ne (hr j) h)
        simpa using (tendsto_exp_atBot.comp (tendsto_id.atTop_mul_const_of_neg this)).const_mul (c j)
    have lim : Tendsto (fun s => dens (fun j => c j * exp (s * (r j - b j * v))) b u k y) atTop
        (𝓝 (dens (lead c b r v) b u k y)) := by
      unfold dens total
      exact (((co k).mul_const _).const_mul u).mul
        (((tendsto_finsetSum _ fun j _ => (co j).mul_const (y ^ b j)).const_mul u).neg.rexp)
    refine lim.congr' ?_
    have big : Tendsto (fun s : ℝ => exp (s * v) * t) atTop atTop :=
      (tendsto_exp_atTop.comp (tendsto_id.atTop_mul_const hv)).atTop_mul_const ht
    filter_upwards [big.eventually_ge_atTop y] with s hs
    rw [indicator_of_mem (show y ∈ Iic (exp (s * v) * t) from hs)]

lemma moved_pos (hc : ∀ j, 0 < c j) (s : ℝ) (j : K) : 0 < moved c r s j := mul_pos (hc j) (exp_pos _)

lemma inner_measurable (c : K → ℝ) (k : K) (t : ℝ) (μ : Measure ℝ) :
    AEStronglyMeasurable (fun u => ∫ x in Ioc 0 t, dens c b u k x) μ := by
  have : StronglyMeasurable (Function.uncurry fun u x => dens c b u k x) := by
    refine Measurable.stronglyMeasurable ?_
    unfold Function.uncurry dens total; fun_prop
  exact (this.integral_prod_right (ν := volume.restrict (Ioc 0 t))).aestronglyMeasurable

/-- From limits given the frailty to that of their mean, for chances. -/
lemma mean_limit {μ : Measure ℝ} (hμ : IsFrailty μ) {f : ℝ → ℝ → ℝ} {x : ℝ → ℝ} (hf : ∀ s, AEStronglyMeasurable (f s) μ)
    (h1 : ∀ s u, 0 < u → 0 ≤ f s u ∧ f s u ≤ 1) (h : ∀ u, 0 < u → Tendsto (fun s => f s u) atTop (𝓝 (x u))) :
    Tendsto (fun s => ∫ u, f s u ∂μ) atTop (𝓝 (∫ u, x u ∂μ)) := by
  have := hμ.prob
  refine tendsto_integral_filter_of_dominated_convergence (fun _ => (1 : ℝ)) (Eventually.of_forall hf) ?_
    (integrable_const _) ?_
  · refine Eventually.of_forall fun s => ?_
    filter_upwards [hμ.pos] with u hu
    rw [Real.norm_of_nonneg (h1 s u hu).1]; exact (h1 s u hu).2
  · filter_upwards [hμ.pos] with u hu using h u hu

/-- **Theorem 24** of `frailty.rst`. *(The incidence there.)* Let `v`, above 0, be the largest `r j / b j`, and `J` the
causes that have it. For any law of the frailty, as `s` grows: the chance to have failed by any age `t > 0` tends to
1; the incidence at `t` of a cause outside `J` to 0; that of a cause of `J` to 1 if it is alone there, and to its
hazard over the sum of those of `J` if these have one shape. -/
theorem incidence_limit {μ : Measure ℝ} (hμ : IsFrailty μ) (hc : ∀ j, 0 < c j) (hb : ∀ j, 0 < b j) (hv : 0 < v)
    (hr : ∀ j, r j / b j ≤ v) {j₀ : K} (h₀ : r j₀ / b j₀ = v) (ht : 0 < t) :
    Tendsto (fun s => failed μ (moved c r s) b t) atTop (𝓝 1) ∧
    (∀ k, r k / b k ≠ v → Tendsto (fun s => incidence μ (moved c r s) b k t) atTop (𝓝 0)) ∧
    (∀ k, r k / b k = v → (∀ j, r j / b j = v → j = k) → Tendsto (fun s => incidence μ (moved c r s) b k t) atTop (𝓝 1)) ∧
    ∀ k, r k / b k = v → (∀ j, r j / b j = v → b j = b k) →
      Tendsto (fun s => incidence μ (moved c r s) b k t) atTop (𝓝 (c k / ∑ j with r j / b j = v, c j)) := by
  classical
  have := hμ.prob
  have eqv (j : K) : r j / b j = v ↔ r j = b j * v := by rw [div_eq_iff (hb j).ne', mul_comm]
  have hr' (j : K) : r j ≤ b j * v := by have := hr j; rwa [div_le_iff₀ (hb j), mul_comm] at this
  have l0 : ∀ j, 0 ≤ lead c b r v j := fun j => by unfold lead; split_ifs; exacts [(hc j).le, le_rfl]
  have lj : 0 < lead c b r v j₀ := by unfold lead; rw [ite_eq_left ((eqv j₀).mp h₀)]; exact hc j₀
  have mp := fun s j => (moved_pos (r := r) hc s j).le
  have m1 := fun s => (⟨j₀, moved_pos hc s j₀⟩ : ∃ j, 0 < moved c r s j)
  -- from the limit given the frailty to that over it
  have mean (k : K) (x : ℝ → ℝ) (h : ∀ u, 0 < u → Tendsto (fun s => ∫ x in Ioc 0 t, dens (moved c r s) b u k x) atTop (𝓝 (x u))) :
      Tendsto (fun s => incidence μ (moved c r s) b k t) atTop (𝓝 (∫ u, x u ∂μ)) := by
    refine mean_limit hμ (fun s => inner_measurable _ k t μ) (fun s u hu => ?_) h
    obtain ⟨n1, n2⟩ := dens_upto (mp s) hb (m1 s) hu t
    exact ⟨n1 k, (Finset.single_le_sum (fun k _ => n1 k) (Finset.mem_univ k)).trans n2⟩
  -- the causes of `J` take all of it
  have all (u : ℝ) (hu : 0 < u) : ∑ k with r k / b k = v, ∫ y in Ioi 0, dens (lead c b r v) b u k y = 1 := by
    rw [← (dens_total l0 hb ⟨j₀, lj⟩ hu).2, Finset.sum_filter]
    refine Finset.sum_congr rfl fun k _ => ?_
    split_ifs with h
    · rfl
    · have : dens (lead c b r v) b u k = fun _ => 0 := by
        ext y; unfold dens lead; rw [ite_eq_right (fun h' => h ((eqv k).mpr h'))]; simp
      rw [this]; simp
  refine ⟨?_, fun k hk => ?_, fun k hk h1 => ?_, fun k hk h1 => ?_⟩
  · -- one hazard of `J` alone grows without end
    have lim : Tendsto (fun s => failed μ (moved c r s) b t) atTop (𝓝 (∫ _, (1 : ℝ) ∂μ)) := by
      refine mean_limit hμ (fun s => (by fun_prop :
        Continuous fun u => 1 - exp (-(u * total (moved c r s) b t))).aestronglyMeasurable) (fun s u hu => ?_) fun u hu => ?_
      · have : 0 ≤ total (moved c r s) b t := Finset.sum_nonneg fun j _ => mul_nonneg (mp s j) (rpow_nonneg ht.le _)
        have h2 : exp (-(u * total (moved c r s) b t)) ≤ 1 := exp_le_one_iff.mpr (by have := mul_nonneg hu.le this; linarith)
        have := exp_pos (-(u * total (moved c r s) b t))
        exact ⟨by linarith, by linarith⟩
      have rp : 0 < r j₀ := by rw [(eqv j₀).mp h₀]; exact mul_pos (hb j₀) hv
      have up : Tendsto (fun s => u * total (moved c r s) b t) atTop atTop := by
        have g : Tendsto (fun s : ℝ => u * (c j₀ * exp (s * r j₀) * t ^ b j₀)) atTop atTop :=
          (((tendsto_exp_atTop.comp (tendsto_id.atTop_mul_const rp)).const_mul_atTop (hc j₀)).atTop_mul_const
            (rpow_pos_of_pos ht _)).const_mul_atTop hu
        refine tendsto_atTop_mono (fun s => mul_le_mul_of_nonneg_left ?_ hu.le) g
        exact Finset.single_le_sum (f := fun j => moved c r s j * t ^ b j)
          (fun j _ => mul_nonneg (mp s j) (rpow_nonneg ht.le _)) (Finset.mem_univ j₀)
      simpa using (tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp up)).const_sub 1
    simpa using lim
  · have := mean k (fun _ => 0) fun u hu => by
      have lim : Tendsto (fun s => 1 - ∑ j with r j / b j = v, ∫ x in Ioc 0 t, dens (moved c r s) b u j x) atTop (𝓝 0) := by
        have := (tendsto_finsetSum (Finset.univ.filter fun j => r j / b j = v) fun j hj =>
          lead_limit hc hb hv hr' ((eqv j).mp (Finset.mem_filter.mp hj).2) hu ht).const_sub 1
        rwa [all u hu, sub_self] at this
      refine squeeze_zero (fun s => (dens_upto (mp s) hb (m1 s) hu t).1 k) (fun s => ?_) lim
      obtain ⟨n1, n2⟩ := dens_upto (mp s) hb (m1 s) hu t
      have h3 : (∑ j with r j / b j = v, ∫ x in Ioc 0 t, dens (moved c r s) b u j x) + ∫ x in Ioc 0 t, dens (moved c r s) b u k x ≤ 1 := by
        refine le_trans ?_ n2
        rw [add_comm, ← Finset.sum_insert (f := fun j => ∫ x in Ioc 0 t, dens (moved c r s) b u j x) (by simp [hk])]
        exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun j _ _ => n1 j
      linarith
    simpa using this
  · have := mean k (fun _ => 1) fun u hu => by
      have h2 := all u hu
      have h3 : (Finset.univ.filter fun j => r j / b j = v) = {k} := by
        ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
        exact ⟨h1 j, fun h => h ▸ hk⟩
      rw [h3, Finset.sum_singleton] at h2
      rw [← h2]; exact lead_limit hc hb hv hr' ((eqv k).mp hk) hu ht
    simpa using this
  · set C := ∑ j with r j / b j = v, c j
    have C0 : 0 < C := Finset.sum_pos (fun j _ => hc j) ⟨j₀, by simp [h₀]⟩
    have := mean k (fun _ => c k / C) fun u hu => by
      have h2 := all u hu
      have h3 (j : K) (hj : j ∈ Finset.univ.filter fun j => r j / b j = v) :
          ∫ y in Ioi 0, dens (lead c b r v) b u j y = c j / c k * ∫ y in Ioi 0, dens (lead c b r v) b u k y := by
        have hj := (Finset.mem_filter.mp hj).2
        rw [← integral_const_mul]
        refine integral_congr_ae (ae_of_all _ fun y => ?_)
        simp only [dens, lead]
        rw [ite_eq_left ((eqv j).mp hj), ite_eq_left ((eqv k).mp hk), h1 j hj]
        have := (hc k).ne'
        field_simp
      rw [Finset.sum_congr rfl h3, ← Finset.sum_mul, ← Finset.sum_div] at h2
      have h4 : ∫ y in Ioi 0, dens (lead c b r v) b u k y = c k / C := by
        have := (hc k).ne'
        rw [eq_div_iff C0.ne']
        have h5 : C / c k * (∫ y in Ioi 0, dens (lead c b r v) b u k y) = 1 := h2
        field_simp at h5; linarith
      rw [← h4]; exact lead_limit hc hb hv hr' ((eqv k).mp hk) hu ht
    simpa using this

#print axioms incidence_limit

end Surpyval.FrailtyIncidence
