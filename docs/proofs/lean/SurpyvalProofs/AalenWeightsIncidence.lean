import SurpyvalProofs.AalenWeightsKaplanMeier

/-!
# The mean square error of the weighted incidences of competing risks

**Theorem 6** of `docs/proofs/aalen_weights.rst`. The failures are pairs of a unit and a cause.
-/

open MeasureTheory Set

namespace Surpyval.AalenWeightsCurves

open Surpyval.AalenWeightsCounting

set_option linter.unusedSectionVars false

variable {Ω : Type*} {m : MeasurableSpace Ω} {𝓕 : Filtration ℝ m} {P : Measure Ω} {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [DecidableEq κ]

lemma measurable_of_above {β : Type*} (mβ : MeasurableSpace β) {f : β → ℝ} (h : ∀ c, MeasurableSet (f ⁻¹' Ioi c)) : Measurable f := measurable_of_Ioi h

/-- A number that depends on the time alone is known just before each time. -/
lemma known_time {q : ℝ → ℝ} (hq : Measurable q) : KnownBefore 𝓕 fun s (_ : Ω) => q (max s 0) := by
  have h : KnownBefore 𝓕 fun s (_ : Ω) => max s 0 := by
    refine measurable_of_above (predictable 𝓕) fun c => ?_
    rcases le_or_gt 0 c with hc | hc
    · convert measurableSet_from (𝓕 := 𝓕) hc (A := univ) MeasurableSet.univ using 1
      ext x; simp [hc.not_gt]
    · convert @MeasurableSet.univ _ (predictable 𝓕) using 1
      ext x; simp [hc]
  exact h.map hq

lemma sum_split (f : ι → ℝ) (g : κ → ℝ) : ∑ a : ι × κ, f a.1 * g a.2 = (∑ i, f i) * ∑ c, g c := by
  rw [Fintype.sum_prod_type, Finset.sum_mul_sum]

/-- `Q` is continuous, and so the same on the times up to `t` as a continuous bounded function. -/
lemma chance_extends {l k : ℝ → ℝ} {t : ℝ} (ht : 0 ≤ t) (hl : IntegrableOn l (Ioc 0 t)) (hk : IntegrableOn k (Ioc 0 t)) :
    ∃ q : ℝ → ℝ, Measurable q ∧ (∃ B, ∀ s, |q s| ≤ B) ∧ ∀ s ∈ Icc 0 t, q s = chance l k t s := by
  obtain ⟨a, -⟩ := cum_ac ht hl
  obtain ⟨b, -⟩ := cum_ac ht (surv_integrable ht hl hk)
  have ca := a.continuousOn
  have cb := b.continuousOn
  rw [uIcc_of_le ht] at ca cb
  have cc : ContinuousOn (chance l k t) (Icc 0 t) := by
    have : ContinuousOn (fun s => (incidence l k t - ∫ u in (0 : ℝ)..s, Real.exp (-cum l u) * k u) / Real.exp (-∫ u in (0 : ℝ)..s, l u)) (Icc 0 t) :=
      (continuousOn_const.sub cb).div (Real.continuous_exp.comp_continuousOn ca.neg) fun s _ => (Real.exp_pos _).ne'
    refine this.congr fun s hs => ?_
    simp only [chance, cum_eq hs.1, incidence, intervalIntegral.integral_of_le hs.1]
  obtain ⟨B, hB⟩ := isCompact_Icc.exists_bound_of_continuousOn cc
  refine ⟨IccExtend ht ((Icc 0 t).restrict (chance l k t)), (continuousOn_iff_continuous_restrict.1 cc).Icc_extend'.measurable, ⟨B, fun s => ?_⟩, fun s hs => ?_⟩
  · exact hB _ (projIcc 0 t ht s).2
  · rw [IccExtend_of_mem _ _ hs]; rfl

namespace Cohort

variable (D : Cohort 𝓕 P (ι × κ) ι)

/-- The weighted Aalen-Johansen estimate: `∑ Ŝ(s-) d_k / r` over the event times up to `t`. -/
noncomputable def incidenceOf (k : κ) (t : ℝ) (ω : Ω) : ℝ :=
  ∑ s ∈ (D.times ω).filter (· ≤ t), D.kmBefore s ω * ∑ a ∈ (D.failing s ω).filter (fun a => a.2 = k), D.share a s ω

variable [IsProbabilityMeasure P]

/-- **Theorem 6** of aalen_weights.rst. Let every unit at risk have the hazards `rate k` of the causes, and let there always be somebody at risk up to `t`. Then the mean
square error of the weighted incidence of cause `k` at `t` is the mean of the sum over the failures of `Ŝ(s-)² (wⱼ / r)² (1{eⱼ = k} - Q(s))²`. -/
theorem incidence_mean_square (hu : ∀ a, D.unit a = a.1) {rate : κ → ℝ → ℝ} {t : ℝ} (ht : 0 ≤ t) (hr : ∀ k, IntegrableOn (rate k) (Ioc 0 t))
    (hD : ∀ a, ∀ s ∈ Ioc 0 t, ∀ ω, a.1 ∈ D.R s ω → D.N.rate a s ω = rate a.2 s) (hR : ∀ᵐ ω ∂P, ∀ s ∈ Ioc 0 t, (D.R s ω).Nonempty) (k : κ) :
    let l := fun s => ∑ k, rate k s
    Integrable (fun ω => (D.incidenceOf k t ω - incidence l (rate k) t) ^ 2) P ∧
      ∫ ω, (D.incidenceOf k t ω - incidence l (rate k) t) ^ 2 ∂P =
        ∫ ω, ∑ s ∈ (D.times ω).filter (· ≤ t), ∑ a ∈ D.failing s ω,
          D.kmBefore s ω ^ 2 * D.share a s ω ^ 2 * ((if a.2 = k then 1 else 0) - chance l (rate k) t s) ^ 2 ∂P := by
  classical
  intro l
  have hl : IntegrableOn l (Ioc 0 t) := integrable_finsetSum _ fun k _ => hr k
  obtain ⟨q, mq, ⟨B, hB⟩, eq⟩ := chance_extends ht hl (hr k)
  have eq' : ∀ s ∈ Ioc 0 t, q (max s 0) = chance l (rate k) t s := fun s hs => by rw [max_eq_left hs.1.le, eq s (Ioc_subset_Icc_self hs)]
  let H : ι × κ → ℝ → Ω → ℝ := fun a s ω => D.alive s ω * D.share a s ω * ((if a.2 = k then 1 else 0) - q (max s 0))
  have kH : ∀ a, KnownBefore 𝓕 (H a) := fun a =>
    (D.alive_known.times (D.share_known a)).times ((known_time mq).map (f := fun x => (if a.2 = k then 1 else 0) - x) (measurable_const.sub measurable_id))
  have bH : ∀ a, ∀ s ∈ Ioc 0 t, ∀ ω, |H a s ω| ≤ 1 + B := fun a s _ ω => by
    have h1 := D.alive_mem s ω
    have h2 := D.share_mem a s ω
    have h3 : |(if a.2 = k then (1 : ℝ) else 0) - q (max s 0)| ≤ 1 + B := by
      refine (abs_sub _ _).trans (add_le_add ?_ (hB _))
      split_ifs <;> simp
    rw [abs_mul, abs_of_nonneg (mul_nonneg h1.1 h2.1)]
    exact (mul_le_of_le_one_left (abs_nonneg _) (mul_le_one₀ h1.2 h2.1 h2.2)).trans h3
  have iH : ∀ᵐ ω ∂P, ∀ a, IntegrableOn (fun s => H a s ω * D.N.rate a s ω) (Ioc 0 t) := ae_all_iff.2 fun a => D.N.ae_integrable a (kH a) (bH a) ht
  obtain ⟨h1, h2⟩ := D.N.mean_square kH kH bH bH ht
  have qi : IntegrableOn (fun s => rate k s - chance l (rate k) t s * l s) (Ioc 0 t) := by
    refine (hr k).sub ?_
    refine ((hl.bdd_mul (c := B) mq.aestronglyMeasurable (Filter.Eventually.of_forall fun s => hB s))).congr ?_
    refine (ae_restrict_iff' measurableSet_Ioc).2 (Filter.Eventually.of_forall fun s hs => ?_)
    simp only [eq s (Ioc_subset_Icc_self hs)]
  have key : ∀ᵐ ω ∂P, D.incidenceOf k t ω - incidence l (rate k) t = ∑ a, D.N.excess a (H a) t ω := by
    filter_upwards [D.ae_noTies, iH, hR] with ω hω hi hn
    have τ : ∀ a ∈ D.failed t ω, D.N.T a ω ∈ Ioc 0 t := fun a ha => ⟨D.N.T_pos a ω ((mem_failed hω).1 ha).1, ((mem_failed hω).1 ha).2⟩
    have dr : ∑ a, D.N.drift a (H a) t ω = ∫ s in Ioc 0 t, D.alive s ω * (rate k s - chance l (rate k) t s * l s) := by
      simp only [Failures.drift]
      rw [← integral_finsetSum _ fun a _ => hi a]
      refine setIntegral_congr_fun measurableSet_Ioc fun s hs => ?_
      have r0 : D.risk s ω ≠ 0 := by obtain ⟨i, hi⟩ := hn s hs; exact (D.risk_pos hi).ne'
      have sh : ∑ i, (if i ∈ D.R s ω then D.w i s ω / D.risk s ω else 0) = 1 := by
        rw [← Finset.sum_filter, ← Finset.sum_div]
        have : (Finset.univ.filter fun i => i ∈ D.R s ω) = D.R s ω := by ext i; simp
        rw [this]; exact div_self r0
      have each : ∀ a, H a s ω * D.N.rate a s ω = D.alive s ω * ((if a.1 ∈ D.R s ω then D.w a.1 s ω / D.risk s ω else 0) *
          (((if a.2 = k then 1 else 0) - chance l (rate k) t s) * rate a.2 s)) := fun a => by
        simp only [H, share, hu, eq' s hs]
        by_cases h : a.1 ∈ D.R s ω
        · rw [hD a s hs ω h]; ring
        · simp [h]
      simp only [each]
      rw [← Finset.mul_sum, sum_split (fun i => if i ∈ D.R s ω then D.w i s ω / D.risk s ω else 0)
        (fun c => ((if c = k then 1 else 0) - chance l (rate k) t s) * rate c s), sh, one_mul]
      congr 1
      simp only [sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, if_true]
      rfl
    have inc : D.incidenceOf k t ω = ∑ a ∈ D.failed t ω, D.share a (D.N.T a ω) ω * D.alive (D.N.T a ω) ω * (if a.2 = k then 1 else 0) := by
      have := sum_times hω (fun a s => D.kmBefore s ω * if a.2 = k then D.share a s ω else 0) t
      rw [incidenceOf]
      refine Eq.trans (Finset.sum_congr rfl fun s _ => ?_) (this.trans (Finset.sum_congr rfl fun a _ => ?_))
      · rw [Finset.mul_sum, Finset.sum_filter]
        exact Finset.sum_congr rfl fun a _ => by split_ifs <;> simp
      · rw [kmBefore_eq hω]; split_ifs <;> ring
    have e : ∑ a ∈ D.failed t ω, D.share a (D.N.T a ω) ω * D.alive (D.N.T a ω) ω * ∫ s in Ioc (D.N.T a ω) t, (rate k s - chance l (rate k) t s * l s) =
        ∑ a ∈ D.failed t ω, D.share a (D.N.T a ω) ω * D.alive (D.N.T a ω) ω * chance l (rate k) t (D.N.T a ω) :=
      Finset.sum_congr rfl fun a ha => by rw [integral_chance hl (hr k) (τ a ha).1.le (τ a ha).2]
    have c0 : chance l (rate k) t 0 = incidence l (rate k) t := by simp [chance, incidence, cum]
    simp only [Failures.excess, Finset.sum_sub_distrib]
    rw [sum_value, dr, integral_alive D hω qi, integral_chance hl (hr k) le_rfl ht, e, c0, inc]
    have v : ∑ a ∈ D.failed t ω, H a (D.N.T a ω) ω = ∑ a ∈ D.failed t ω, D.share a (D.N.T a ω) ω * D.alive (D.N.T a ω) ω * (if a.2 = k then 1 else 0) -
        ∑ a ∈ D.failed t ω, D.share a (D.N.T a ω) ω * D.alive (D.N.T a ω) ω * chance l (rate k) t (D.N.T a ω) := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun a ha => by simp only [H, eq' _ (τ a ha)]; ring
    rw [v]; ring
  have key2 : ∀ᵐ ω ∂P, (D.incidenceOf k t ω - incidence l (rate k) t) ^ 2 = (∑ a, D.N.excess a (H a) t ω) * ∑ a, D.N.excess a (H a) t ω := by
    filter_upwards [key] with ω h; rw [h, sq]
  refine ⟨h1.congr (by filter_upwards [key2] with ω h using h.symm), ?_⟩
  rw [integral_congr_ae key2, h2, ← integral_finsetSum _ fun a _ => D.N.value_integrable a ((kH a).times (kH a)) (c := (1 + B) * (1 + B))
    (fun s hs ω => by rw [abs_mul]; exact mul_le_mul (bH a s hs ω) (bH a s hs ω) (abs_nonneg _) ((abs_nonneg _).trans (bH a s hs ω))) ht]
  refine integral_congr_ae ?_
  filter_upwards [D.ae_noTies] with ω hω
  rw [sum_value, sum_times hω (fun a s => D.kmBefore s ω ^ 2 * D.share a s ω ^ 2 * ((if a.2 = k then 1 else 0) - chance l (rate k) t s) ^ 2)]
  refine Finset.sum_congr rfl fun a ha => ?_
  simp only [H, kmBefore_eq hω, eq' _ ⟨D.N.T_pos a ω ((mem_failed hω).1 ha).1, ((mem_failed hω).1 ha).2⟩]
  ring

end Cohort

end Surpyval.AalenWeightsCurves

#print axioms Surpyval.AalenWeightsCurves.Cohort.incidence_mean_square
