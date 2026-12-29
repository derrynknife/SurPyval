import SurpyvalProofs.HazardAverages

/-!
# Independent lives with the same continuous distribution

What Theorems 38 and 42 of `docs/proofs/nonparametric.rst` rest on. `X j` is the life of the unit `j`, of `n`. The number of lives in
any set of ages is binomial (`mean_count`), and the reliability at the age of a failure is uniform between 0 and 1
(`rel_uniform`).
-/

open MeasureTheory ProbabilityTheory Set Filter Topology

namespace Surpyval.NonparametricSample

set_option linter.unusedSectionVars false

open Surpyval.NP

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {μ : Measure ℝ} {n : ℕ} {X : Fin n → Ω → ℝ}

/-- `n` independent lives, each with the distribution `μ`, which has no age with a chance of its own. -/
structure Lives (P : Measure Ω) (μ : Measure ℝ) (X : Fin n → Ω → ℝ) : Prop where
  prob : IsProbabilityMeasure P
  law_prob : IsProbabilityMeasure μ
  measurable : ∀ j, Measurable (X j)
  indep : iIndepFun X P
  law : ∀ j, P.map (X j) = μ
  smooth : ∀ x, μ {x} = 0

/-- The reliability: the chance to live longer than `t`. -/
noncomputable def rel (μ : Measure ℝ) (t : ℝ) : ℝ := μ.real (Ioi t)

/-! ## How many lives lie in a set -/

open Classical in
/-- The units whose ages lie in `A`. -/
noncomputable def within (A : Set ℝ) (x : Fin n → ℝ) : Finset (Fin n) := Finset.univ.filter fun j => x j ∈ A

open Classical in
lemma within_eq (A : Set ℝ) (s : Finset (Fin n)) : {ω | within A (fun j => X j ω) = s} = ⋂ j ∈ Finset.univ, X j ⁻¹' (if j ∈ s then A else Aᶜ) := by
  ext ω
  simp only [mem_ofPred_eq, mem_iInter, mem_preimage, Finset.ext_iff, within, Finset.mem_filter, Finset.mem_univ, true_and, true_imp_iff]
  refine forall_congr' fun j => ?_
  by_cases h : j ∈ s <;> simp [h]

lemma measurableSet_within (hX : ∀ j, Measurable (X j)) {A : Set ℝ} (hA : MeasurableSet A) (s : Finset (Fin n)) : MeasurableSet {ω | within A (fun j => X j ω) = s} := by
  classical
  rw [within_eq]
  exact Finset.measurableSet_biInter _ fun j _ => hX j (by split_ifs; exacts [hA, hA.compl])

/-- The chance that just the units `s` have their ages in `A`. -/
lemma prob_within (h : Lives P μ X) {A : Set ℝ} (hA : MeasurableSet A) (s : Finset (Fin n)) :
    P.real {ω | within A (fun j => X j ω) = s} = μ.real A ^ s.card * (1 - μ.real A) ^ (n - s.card) := by
  classical
  have := h.prob; have := h.law_prob
  have one : ∀ j, ∀ B : Set ℝ, MeasurableSet B → P.real (X j ⁻¹' B) = μ.real B := fun j B hB => by
    rw [← h.law j, measureReal_def, measureReal_def, Measure.map_apply (h.measurable j) hB]
  rw [within_eq, measureReal_def, h.indep.measure_inter_preimage_eq_mul Finset.univ (fun j _ => by split_ifs; exacts [hA, hA.compl]), ENNReal.toReal_prod]
  have e : ∀ j, (P (X j ⁻¹' (if j ∈ s then A else Aᶜ))).toReal = if j ∈ s then μ.real A else 1 - μ.real A := fun j => by
    split_ifs
    · exact one j A hA
    · exact (one j Aᶜ hA.compl).trans (probReal_compl_eq_one_sub hA)
  rw [Finset.prod_congr rfl fun j _ => e j, Finset.prod_ite, Finset.prod_const, Finset.prod_const]
  congr 2
  · congr 1; ext j; simp
  · have : (Finset.univ.filter fun j => j ∉ s) = sᶜ := by ext j; simp
    rw [this, Finset.card_compl, Fintype.card_fin]

/-- **The number of lives in a set is binomial**: the mean of any function of it. -/
lemma mean_count (h : Lives P μ X) {A : Set ℝ} (hA : MeasurableSet A) (g : ℕ → ℝ) :
    Integrable (fun ω => g (within A fun j => X j ω).card) P ∧
      ∫ ω, g (within A fun j => X j ω).card ∂P = ∑ k ∈ Finset.range (n + 1), binom n (μ.real A) k * g k := by
  classical
  have := h.prob
  have e : (fun ω => g (within A fun j => X j ω).card) = fun ω => ∑ s : Finset (Fin n), {ω | within A (fun j => X j ω) = s}.indicator (fun _ => g s.card) ω := by
    funext ω
    rw [Finset.sum_eq_single (within A fun j => X j ω)]
    · rw [indicator_of_mem (show ω ∈ {ω' | within A (fun j => X j ω') = within A fun j => X j ω} from rfl)]
    · intro s _ hs; exact indicator_of_notMem (fun h' => hs (Eq.symm h')) _
    · intro h'; exact absurd (Finset.mem_univ _) h'
  have int : ∀ s : Finset (Fin n), Integrable ({ω | within A (fun j => X j ω) = s}.indicator fun _ => g s.card) P := fun s =>
    (integrable_const _).indicator (measurableSet_within h.measurable hA s)
  rw [e]
  refine ⟨integrable_finsetSum _ fun s _ => int s, ?_⟩
  rw [integral_finsetSum _ fun s _ => int s]
  have f : ∀ s : Finset (Fin n), ∫ ω, {ω | within A (fun j => X j ω) = s}.indicator (fun _ => g s.card) ω ∂P = μ.real A ^ s.card * (1 - μ.real A) ^ (n - s.card) * g s.card := fun s => by
    rw [integral_indicator (measurableSet_within h.measurable hA s), setIntegral_const, smul_eq_mul, prob_within h hA]
  rw [Finset.sum_congr rfl fun s _ => f s, ← Finset.powerset_univ, Finset.sum_powerset_apply_card (fun k => μ.real A ^ k * (1 - μ.real A) ^ (n - k) * g k), Finset.card_univ, Fintype.card_fin]
  exact Finset.sum_congr rfl fun k _ => by rw [nsmul_eq_mul, binom]; ring

/-! ## The reliability at a random age -/

section Uniform

variable (hμ : IsProbabilityMeasure μ) (smooth : ∀ x, μ {x} = 0)

include hμ

lemma rel_mem (t : ℝ) : 0 ≤ rel μ t ∧ rel μ t ≤ 1 := ⟨measureReal_nonneg, measureReal_le_one⟩

lemma rel_antitone : Antitone (rel μ) := fun _ _ h => measureReal_mono (Ioi_subset_Ioi h)

lemma rel_eq (t : ℝ) : rel μ t = 1 - cdf μ t := by
  rw [cdf_eq_real, rel, ← compl_Iic, probReal_compl_eq_one_sub measurableSet_Iic]

lemma rel_low : Tendsto (rel μ) atBot (𝓝 1) := by
  have := (tendsto_cdf_atBot μ).const_sub 1
  rw [sub_zero] at this; exact this.congr fun t => (rel_eq hμ t).symm

lemma rel_high : Tendsto (rel μ) atTop (𝓝 0) := by
  have := (tendsto_cdf_atTop μ).const_sub 1
  rw [sub_self] at this; exact this.congr fun t => (rel_eq hμ t).symm

include smooth

lemma rel_continuous : Continuous (rel μ) := by
  have : Continuous (cdf μ) := by
    rw [continuous_iff_continuousAt]
    intro x
    have hr : ContinuousWithinAt (cdf μ) (Ici x) x := (cdf μ).right_continuous x
    have hl : Function.leftLim (cdf μ) x = cdf μ x := by
      have h1 := (cdf μ).measure_singleton x
      rw [measure_cdf, smooth x] at h1
      have h2 := ENNReal.ofReal_eq_zero.1 h1.symm
      exact le_antisymm ((monotone_cdf μ).leftLim_le le_rfl) (by linarith)
    exact (monotone_cdf μ).continuousAt_iff_leftLim_eq_rightLim.2 (by rw [hl]; exact ((cdf μ).rightLim_eq x).symm)
  have e : rel μ = fun t => 1 - cdf μ t := funext (rel_eq hμ)
  rw [e]; exact continuous_const.sub this

/-- **The reliability at the age of a failure is uniform** between 0 and 1. -/
theorem rel_uniform : μ.map (rel μ) = volume.restrict (Icc 0 1) := by
  have c := rel_continuous hμ smooth
  have : IsProbabilityMeasure (μ.map (rel μ)) := (Measure.isProbabilityMeasure_map_iff c.aemeasurable).2 hμ
  refine Measure.ext_of_Ici _ _ fun a => ?_
  rw [Measure.map_apply c.measurable measurableSet_Ici, Measure.restrict_apply measurableSet_Ici]
  rcases le_or_gt a 0 with h0 | h0
  · have e1 : rel μ ⁻¹' Ici a = univ := eq_univ_of_forall fun t => h0.trans (rel_mem hμ t).1
    have e2 : Ici a ∩ Icc (0 : ℝ) 1 = Icc 0 1 := inter_eq_right.2 fun s hs => h0.trans hs.1
    rw [e1, e2, measure_univ, Real.volume_Icc]; simp
  have e2 : Ici a ∩ Icc (0 : ℝ) 1 = Icc a 1 := by ext s; simp only [mem_inter_iff, mem_Ici, mem_Icc]; constructor <;> intro h <;> refine ⟨?_, ?_⟩ <;> first | exact h.1 | exact h.2.2 | exact h.2 | exact ⟨h0.le.trans h.1, h.2⟩
  rw [e2, Real.volume_Icc]
  rcases lt_or_ge 1 a with h1 | h1
  · have e1 : rel μ ⁻¹' Ici a = ∅ := eq_empty_of_forall_notMem fun t ht => absurd ((rel_mem hμ t).2) (not_le.2 (h1.trans_le ht))
    rw [e1, measure_empty, ENNReal.ofReal_of_nonpos (by linarith)]
  -- the ages at which the reliability is still `a`
  rcases (rel μ ⁻¹' Ici a).eq_empty_or_nonempty with he | hne
  · -- none: then `a = 1`
    have : a = 1 := by
      by_contra hne
      have hlt : a < 1 := lt_of_le_of_ne h1 hne
      obtain ⟨t, ht⟩ := ((rel_low hμ).eventually (lt_mem_nhds hlt)).exists
      have : t ∈ rel μ ⁻¹' Ici a := le_of_lt ht
      rw [he] at this; exact this
    rw [he, measure_empty, this]; simp
  · have bdd : BddAbove (rel μ ⁻¹' Ici a) := by
      obtain ⟨t, ht⟩ := ((rel_high hμ).eventually (gt_mem_nhds h0)).exists
      exact ⟨t, fun s hs => not_lt.1 fun hts => absurd (show a ≤ rel μ s from hs) (not_le.2 ((rel_antitone hμ hts.le).trans_lt ht))⟩
    have closed : IsClosed (rel μ ⁻¹' Ici a) := isClosed_Ici.preimage c
    set q := sSup (rel μ ⁻¹' Ici a)
    have hq : a ≤ rel μ q := closed.csSup_mem hne bdd
    have e1 : rel μ ⁻¹' Ici a = Iic q := by
      ext s; exact ⟨fun hs => le_csSup bdd hs, fun hs => hq.trans (rel_antitone hμ hs)⟩
    have eq : rel μ q = a := by
      refine le_antisymm (le_of_tendsto ((c.tendsto q).mono_left nhdsWithin_le_nhds : Tendsto (rel μ) (𝓝[>] q) (𝓝 (rel μ q))) ?_) hq
      filter_upwards [self_mem_nhdsWithin] with s hs
      exact le_of_lt (not_le.1 fun h => absurd (le_csSup bdd h) (not_le.2 hs))
    have : μ (Iic q) = ENNReal.ofReal (1 - a) := by
      rw [← ofReal_cdf, ← eq, rel_eq hμ]; congr 1; ring
    rw [e1, this]

end Uniform

end Surpyval.NonparametricSample
