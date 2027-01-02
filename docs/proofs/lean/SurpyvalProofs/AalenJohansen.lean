import SurpyvalProofs.KaplanMeier

/-!
# The Aalen-Johansen estimate is the best of all distributions

**Theorem 7** of `docs/proofs/nonparametric.rst`: the rows of `KaplanMeier.lean`, each failure with its cause, and as a rival any probability measure on the pairs of an age and a cause.

The likelihood is that of the ages alone, whose best is Theorem 6, times that of the causes given the ages (`causeLik_eq`).

* `aalen_johansen_best`: if the Kaplan-Meier estimate is above 0 at every entry, every distribution with the Aalen-Johansen incidences is a best answer; `exists_aalen_johansen`: there is one.
* `aalen_johansen_iff`: there is a best answer exactly if the Kaplan-Meier estimate is above 0 at every entry.
* `best_cause_shares`: at every best answer the share of those left that fails of the cause `k` at a failure age is `d_jk / r_j`.
-/

set_option linter.unusedSectionVars false

open MeasureTheory Set

namespace Surpyval.NP

variable {ι : Type*} [Fintype ι] {κ : Type*} [Fintype κ] [MeasurableSpace κ] [MeasurableSingletonClass κ]
  {D : ι → Watched} {c : ι → κ} {P : Measure (ℝ × κ)}

lemma fst_real (P : Measure (ℝ × κ)) {A : Set ℝ} (hA : MeasurableSet A) : P.fst.real A = P.real (A ×ˢ univ) := by
  rw [measureReal_def, Measure.fst_apply hA, measureReal_def]; congr 2; ext x; simp

lemma sum_causes (P : Measure (ℝ × κ)) [IsFiniteMeasure P] {A : Set ℝ} (hA : MeasurableSet A) : ∑ k, P.real (A ×ˢ {k}) = P.fst.real A := by
  rw [fst_real P hA, ← measureReal_iUnion_fintype]
  · congr 1; ext x; simp
  · exact fun j k hjk => disjoint_left.2 fun x h1 h2 => hjk ((mem_singleton_iff.1 h1.2).symm.trans (mem_singleton_iff.1 h2.2))
  · exact fun k => hA.prod (measurableSet_singleton k)

lemma pair_eq (t : ℝ) (k : κ) : ({(t, k)} : Set (ℝ × κ)) = {t} ×ˢ {k} := singleton_prod_singleton.symm

/-- The part of the likelihood that says which causes. -/
noncomputable def whichLik (D : ι → Watched) (c : ι → κ) (P : Measure (ℝ × κ)) : ℝ :=
  ∏ i, (if (D i).failed then P.real {((D i).age, c i)} / P.fst.real {(D i).age} else 1) ^ (D i).n

/-- The likelihood is that of the ages, times that of the causes given the ages. -/
lemma causeLik_eq (D : ι → Watched) (c : ι → κ) (P : Measure (ℝ × κ)) [IsFiniteMeasure P] :
    causeLik D c P = lik D P.fst * whichLik D c P := by
  rw [causeLik, lik, whichLik, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [← Real.mul_rpow (chance_nonneg _ _) (by split_ifs <;> positivity)]
  congr 1
  rw [Watched.chance, ← fst_real P (measurableSet_after _)]
  split_ifs with hf
  · rcases eq_or_ne (P.fst.real {(D i).age}) 0 with h0 | h0
    · have : P.real {((D i).age, c i)} = 0 := by
        refine le_antisymm ?_ measureReal_nonneg
        rw [← h0, fst_real P (measurableSet_singleton _), pair_eq]
        exact measureReal_mono (prod_mono_right (subset_univ _))
      rw [this, h0]; simp
    · field_simp
  · rw [fst_real P measurableSet_Ioi, mul_one]

open Classical in
/-- The causes' part, collected by the failure age and the cause. -/
lemma which_collected (hD : ∀ i, (D i).Legal) {q : ℝ → κ → ℝ} (h0 : ∀ t k, 0 ≤ q t k) :
    ∏ i, (if (D i).failed then q (D i).age (c i) else 1) ^ (D i).n = ∏ t ∈ failTimes D, ∏ k, q t k ^ deathsBy D c t k := by
  have n0 : ∀ i, 0 ≤ (D i).n := fun i => (hD i).n_pos.le
  have e : ∀ t k, q t k ^ deathsBy D c t k = ∏ i, q t k ^ (if (D i).failed = true ∧ (D i).age = t ∧ c i = k then (D i).n else 0) := fun t k => by
    rw [deathsBy, Real.rpow_sum_of_nonneg (h0 t k)]; intro i _; split_ifs <;> [exact n0 i; exact le_rfl]
  simp only [e]
  rw [Finset.prod_congr rfl fun t _ => Finset.prod_comm, Finset.prod_comm]
  refine Finset.prod_congr rfl fun i _ => ?_
  by_cases hf : (D i).failed = true
  · rw [Finset.prod_eq_single_of_mem (D i).age (age_mem hf), Finset.prod_eq_single_of_mem (c i) (Finset.mem_univ _)]
    · simp [hf]
    · intro k _ hk; simp [hk.symm]
    · intro t _ ht; exact Finset.prod_eq_one fun k _ => by simp [ht.symm]
  · simp [hf]

open Classical in
lemma sum_deathsBy (D : ι → Watched) (c : ι → κ) (t : ℝ) : ∑ k, deathsBy D c t k = deaths D t := by
  simp only [deathsBy, deaths]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases h : (D i).failed = true ∧ (D i).age = t
  · rw [Finset.sum_eq_single_of_mem (c i) (Finset.mem_univ _)]
    · simp [h]
    · intro k _ hk; simp [hk.symm]
  · rw [Finset.sum_eq_zero]
    · simp [h]
    · intro k _; rw [ite_eq_right]; exact fun ⟨a, b, _⟩ => h ⟨a, b⟩

lemma deathsBy_nonneg (hD : ∀ i, (D i).Legal) (t : ℝ) (k : κ) : 0 ≤ deathsBy D c t k :=
  Finset.sum_nonneg fun i _ => by split_ifs <;> [exact (hD i).n_pos.le; exact le_rfl]

omit [MeasurableSpace κ] [MeasurableSingletonClass κ] in
/-- `∏ q_k ^ d_k` for shares that add to 1 at most is highest at `d_k / d`, and only there. -/
lemma shares_best {d q : κ → ℝ} (hd : ∀ k, 0 ≤ d k) (hs : 0 < ∑ k, d k) (h0 : ∀ k, 0 ≤ q k) (h1 : ∑ k, q k ≤ 1) :
    ∏ k, q k ^ d k ≤ ∏ k, (d k / ∑ j, d j) ^ d k ∧ (∏ k, (d k / ∑ j, d j) ^ d k ≤ ∏ k, q k ^ d k → ∀ k, q k = d k / ∑ j, d j) := by
  set s := ∑ j, d j with hsdef
  have pos : 0 < ∏ k, (d k / s) ^ d k := Finset.prod_pos fun k _ => by
    rcases (hd k).eq_or_lt with e | h
    · rw [← e]; simp
    · positivity
  by_cases hz : ∃ k, 0 < d k ∧ q k = 0
  · obtain ⟨k, hk, hq⟩ := hz
    have : ∏ k, q k ^ d k = 0 := Finset.prod_eq_zero (Finset.mem_univ k) (by rw [hq, Real.zero_rpow hk.ne'])
    rw [this]; exact ⟨pos.le, fun h => absurd h pos.not_ge⟩
  push Not at hz
  have hq : ∀ k, 0 < d k → 0 < q k := fun k hk => lt_of_le_of_ne (h0 k) (Ne.symm (hz k hk))
  have qpos : 0 < ∏ k, q k ^ d k := Finset.prod_pos fun k _ => by
    rcases (hd k).eq_or_lt with e | h
    · rw [← e]; simp
    · exact Real.rpow_pos_of_pos (hq k h) _
  have lg : ∀ (r : κ → ℝ), (∀ k, 0 < d k → 0 < r k) → Real.log (∏ k, r k ^ d k) = ∑ k, d k * Real.log (r k) := fun r hr => by
    rw [Real.log_prod fun k _ => ?_]
    · refine Finset.sum_congr rfl fun k _ => ?_
      rcases (hd k).eq_or_lt with e | h
      · rw [← e]; simp
      · exact Real.log_rpow (hr k h) _
    · rcases (hd k).eq_or_lt with e | h
      · rw [← e]; simp
      · exact (Real.rpow_pos_of_pos (hr k h) _).ne'
  have term : ∀ k, d k * Real.log (q k) - d k * Real.log (d k / s) ≤ s * q k - d k ∧
      (q k ≠ d k / s → d k * Real.log (q k) - d k * Real.log (d k / s) < s * q k - d k) := fun k => by
    rcases (hd k).eq_or_lt with e | h
    · rw [← e]
      refine ⟨by simpa using mul_nonneg hs.le (h0 k), fun hne => ?_⟩
      have : 0 < q k := lt_of_le_of_ne (h0 k) fun e' => hne (by rw [← e']; simp)
      simpa using mul_pos hs this
    · have q0 := hq k h
      have p0 : 0 < d k / s := div_pos h hs
      have e : d k * (q k / (d k / s) - 1) = s * q k - d k := by field_simp
      rw [← mul_sub, ← Real.log_div q0.ne' p0.ne', ← e]
      exact ⟨mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (div_pos q0 p0)) h.le, fun hne =>
        mul_lt_mul_of_pos_left (Real.log_lt_sub_one_of_pos (div_pos q0 p0) fun e => hne ((div_eq_one_iff_eq p0.ne').1 e)) h⟩
  have tot : ∑ k, (s * q k - d k) ≤ 0 := by
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← hsdef]; nlinarith
  have pp : ∀ k, 0 < d k → 0 < d k / s := fun k hk => div_pos hk hs
  constructor
  · rw [← Real.log_le_log_iff qpos pos, lg q hq, lg _ pp, ← sub_nonpos, ← Finset.sum_sub_distrib]
    exact (Finset.sum_le_sum fun k _ => (term k).1).trans tot
  · intro h
    by_contra hc
    push Not at hc
    obtain ⟨k, hk⟩ := hc
    rw [← Real.log_le_log_iff pos qpos, lg q hq, lg _ pp, ← sub_nonneg, ← Finset.sum_sub_distrib] at h
    exact (h.trans_lt (Finset.sum_lt_sum (fun k _ => (term k).1) ⟨k, Finset.mem_univ _, (term k).2 hk⟩)).not_ge tot

/-- The highest that the causes' part can be. -/
noncomputable def whichBest (D : ι → Watched) (c : ι → κ) : ℝ := ∏ t ∈ failTimes D, ∏ k, (deathsBy D c t k / deaths D t) ^ deathsBy D c t k

lemma which_factor_pos (hD : ∀ i, (D i).Legal) {t : ℝ} (ht : t ∈ failTimes D) :
    0 < ∏ k, (deathsBy D c t k / deaths D t) ^ deathsBy D c t k := Finset.prod_pos fun k _ => by
  rcases (deathsBy_nonneg hD t k).eq_or_lt with e | h
  · rw [← e]; simp
  · exact Real.rpow_pos_of_pos (div_pos h (deaths_pos hD ht)) _

lemma whichBest_pos (hD : ∀ i, (D i).Legal) : 0 < whichBest D c := Finset.prod_pos fun _ ht => which_factor_pos hD ht

lemma which_share_sum (P : Measure (ℝ × κ)) [IsFiniteMeasure P] (t : ℝ) : ∑ k, P.real {(t, k)} / P.fst.real {t} ≤ 1 := by
  rw [← Finset.sum_div]
  simp only [pair_eq]
  rw [sum_causes P (measurableSet_singleton t)]
  exact div_self_le_one _

lemma whichLik_le (hD : ∀ i, (D i).Legal) [IsFiniteMeasure P] : whichLik D c P ≤ whichBest D c := by
  rw [whichLik, which_collected hD (q := fun t k => P.real {(t, k)} / P.fst.real {t}) fun t k => by positivity]
  refine Finset.prod_le_prod₀ (fun t _ => Finset.prod_nonneg fun k _ => Real.rpow_nonneg (by positivity) _) fun t ht => ?_
  have := (shares_best (d := deathsBy D c t) (fun k => deathsBy_nonneg hD t k) (by rw [sum_deathsBy]; exact deaths_pos hD ht)
    (fun k => by positivity) (which_share_sum P t)).1
  rwa [sum_deathsBy] at this

/-- For every distribution of the ages there is one of the pairs with the same ages, and with the causes at each failure age in the shares that were seen. -/
lemma exists_split (hD : ∀ i, (D i).Legal) (c : ι → κ) [Nonempty κ] (Q : Measure ℝ) [IsProbabilityMeasure Q] :
    ∃ P : Measure (ℝ × κ), IsProbabilityMeasure P ∧ P.fst = Q ∧ ∀ t ∈ failTimes D, ∀ k, P.real {(t, k)} = Q.real {t} * (deathsBy D c t k / deaths D t) := by
  classical
  let k0 : κ := Classical.arbitrary κ
  let T : Set ℝ := (failTimes D : Set ℝ)
  have hT : MeasurableSet T := (failTimes D).measurableSet
  let w : ℝ → κ → ℝ := fun t k => Q.real {t} * (deathsBy D c t k / deaths D t)
  have w0 : ∀ t ∈ failTimes D, ∀ k, 0 ≤ w t k := fun t ht k =>
    mul_nonneg measureReal_nonneg (div_nonneg (deathsBy_nonneg hD t k) (deaths_pos hD ht).le)
  let P : Measure (ℝ × κ) := (∑ t ∈ failTimes D, ∑ k, ENNReal.ofReal (w t k) • Measure.dirac (t, k)) + (Q.restrict Tᶜ).map fun x => (x, k0)
  have hm : Measurable fun x : ℝ => (x, k0) := by fun_prop
  have hfst : P.fst = Q := by
    refine Measure.ext fun A hA => ?_
    have h1 : P.fst A = (∑ t ∈ failTimes D, ∑ k, ENNReal.ofReal (w t k) * Measure.dirac (t, k) (Prod.fst ⁻¹' A)) + Q (A ∩ Tᶜ) := by
      rw [Measure.fst_apply hA, add_apply, Measure.map_apply hm (measurable_fst hA), Measure.restrict_apply (hm (measurable_fst hA)), sum_apply]
      congr 1
      exact Finset.sum_congr rfl fun t _ => by rw [sum_apply]; rfl
    have h2 : ∀ t ∈ failTimes D, ∑ k, ENNReal.ofReal (w t k) * Measure.dirac (t, k) (Prod.fst ⁻¹' A) = Q (A ∩ {t}) := fun t ht => by
      have hs : ∑ k, w t k = Q.real {t} := by
        rw [← Finset.mul_sum, ← Finset.sum_div, sum_deathsBy, div_self (deaths_pos hD ht).ne', mul_one]
      by_cases h : t ∈ A
      · have : A ∩ {t} = {t} := inter_eq_right.2 (singleton_subset_iff.2 h)
        rw [this, ← ofReal_measureReal (measure_ne_top Q _), ← hs, ENNReal.ofReal_sum_of_nonneg fun k _ => w0 t ht k]
        exact Finset.sum_congr rfl fun k _ => by rw [Measure.dirac_apply' _ (measurable_fst hA)]; simp [h]
      · have : A ∩ {t} = ∅ := by ext x; simp only [mem_inter_iff, mem_singleton_iff, mem_empty_iff_false, iff_false]; rintro ⟨a, rfl⟩; exact h a
        rw [this, measure_empty]
        exact Finset.sum_eq_zero fun k _ => by rw [Measure.dirac_apply' _ (measurable_fst hA)]; simp [h]
    rw [h1, Finset.sum_congr rfl h2, ← measure_biUnion_finset, ← measure_union]
    · congr 1; ext x; by_cases hx : x ∈ T <;> simp_all [T]
    · refine disjoint_left.2 fun x hx hx' => hx'.2 ?_
      obtain ⟨t, ht, h⟩ := mem_iUnion₂.1 hx
      rw [mem_singleton_iff.1 h.2]; exact ht
    · exact hA.inter hT.compl
    · exact fun s _ t _ hst => disjoint_left.2 fun x h1 h2 => hst ((mem_singleton_iff.1 h1.2).symm.trans (mem_singleton_iff.1 h2.2))
    · exact fun t _ => hA.inter (measurableSet_singleton t)
  have hP : IsProbabilityMeasure P := ⟨by
    have := Measure.fst_univ (ρ := P); rw [← this, hfst]; exact measure_univ⟩
  refine ⟨P, hP, hfst, fun t ht k => ?_⟩
  have e : P {(t, k)} = ENNReal.ofReal (w t k) := by
    have hs : MeasurableSet ({(t, k)} : Set (ℝ × κ)) := measurableSet_singleton _
    rw [add_apply, Measure.map_apply hm hs, Measure.restrict_apply (hm hs), sum_apply]
    have z : Q ((fun x : ℝ => (x, k0)) ⁻¹' {(t, k)} ∩ Tᶜ) = 0 := by
      have : (fun x : ℝ => (x, k0)) ⁻¹' {(t, k)} ∩ Tᶜ = ∅ := by
        ext x; simp only [mem_inter_iff, mem_preimage, mem_singleton_iff, Prod.mk.injEq, mem_empty_iff_false, iff_false]
        rintro ⟨⟨rfl, _⟩, h⟩; exact h ht
      rw [this, measure_empty]
    rw [z, add_zero, Finset.sum_eq_single_of_mem t ht, sum_apply, Finset.sum_eq_single_of_mem k (Finset.mem_univ _)]
    · simp
    · intro j _ hj; simp [Measure.dirac_apply' _ hs, hj]
    · intro s _ hs'
      rw [sum_apply]
      exact Finset.sum_eq_zero fun j _ => by simp [Measure.dirac_apply' _ hs, hs']
  rw [measureReal_def, e, ENNReal.toReal_ofReal (w0 t ht k)]

/-- With the causes in the shares seen, their part of the likelihood is as high as it can be. -/
lemma whichLik_of_shares (hD : ∀ i, (D i).Legal) (h : ∀ t ∈ failTimes D, ∀ k, P.real {(t, k)} = P.fst.real {t} * (deathsBy D c t k / deaths D t))
    (h0 : ∀ t ∈ failTimes D, P.fst.real {t} ≠ 0) : whichLik D c P = whichBest D c := by
  rw [whichLik, which_collected hD (q := fun t k => P.real {(t, k)} / P.fst.real {t}) fun t k => by positivity]
  refine Finset.prod_congr rfl fun t ht => Finset.prod_congr rfl fun k _ => ?_
  rw [h t ht k, mul_div_cancel_left₀ _ (h0 t ht)]

lemma causeLik_split (hD : ∀ i, (D i).Legal) [IsFiniteMeasure P] (h : ∀ t ∈ failTimes D, ∀ k, P.real {(t, k)} = P.fst.real {t} * (deathsBy D c t k / deaths D t)) :
    causeLik D c P = lik D P.fst * whichBest D c := by
  rw [causeLik_eq D c P]
  by_cases h0 : ∀ t ∈ failTimes D, P.fst.real {t} ≠ 0
  · rw [whichLik_of_shares hD h h0]
  · push Not at h0
    obtain ⟨t, ht, e⟩ := h0
    obtain ⟨i, hi, rfl⟩ := Finset.mem_image.1 ht
    have hf := (Finset.mem_filter.1 hi).2
    have : lik D P.fst = 0 := Finset.prod_eq_zero (Finset.mem_univ i) (by
      rw [Watched.chance]; simp only [hf, ite_true]; rw [e, zero_div, Real.zero_rpow (hD i).n_pos.ne'])
    rw [this]; simp

/-- The ages of a best answer are a best answer for the ages, and the causes have the shares seen. -/
lemma best_parts (hD : ∀ i, (D i).Legal) [Nonempty κ] (hB : CauseBest D c P) :
    Best D P.fst ∧ ∀ t ∈ failTimes D, ∀ k, P.real {(t, k)} / P.fst.real {t} = deathsBy D c t k / deaths D t := by
  obtain ⟨hP, ha, hb⟩ := hB
  have hC := whichBest_pos (c := c) hD
  have allow : ∀ (R : Measure (ℝ × κ)) (i : ι), R.real (after (D i).entry ×ˢ univ) = R.fst.real (after (D i).entry) := fun R i =>
    (fst_real R (measurableSet_after _)).symm
  have hA : Allowed D P.fst := fun i => by rw [← allow]; exact ha i
  have ub : causeLik D c P ≤ lik D P.fst * whichBest D c := by
    rw [causeLik_eq D c P]
    exact mul_le_mul_of_nonneg_left (whichLik_le hD) (Finset.prod_nonneg fun i _ => Real.rpow_nonneg (chance_nonneg _ _) _)
  have hF : Best D P.fst := by
    refine ⟨inferInstance, hA, fun Q hQ hQa => ?_⟩
    obtain ⟨R, hR, e, hs⟩ := exists_split hD c Q
    have h1 := hb R hR fun i => by rw [allow, e]; exact hQa i
    rw [causeLik_split hD (P := R) (by rw [e]; exact hs), e] at h1
    exact le_of_mul_le_mul_right (h1.trans ub) hC
  refine ⟨hF, ?_⟩
  have pos : 0 < lik D P.fst := by
    by_contra hc
    obtain ⟨Q, hQ, hQa, hlt⟩ := lik_near hD (sharesLik_km_pos hD)
    exact hc (hlt.trans_le (hF.2.2 Q hQ hQa))
  -- the causes' part is as high as it can be
  obtain ⟨R, hR, e, hs⟩ := exists_split hD c P.fst
  have h1 := hb R hR fun i => by rw [allow, e]; exact hA i
  rw [causeLik_split hD (P := R) (by rw [e]; exact hs), e, causeLik_eq D c P] at h1
  have h2 : whichBest D c ≤ whichLik D c P := le_of_mul_le_mul_left h1 pos
  rw [whichLik, which_collected hD (q := fun t k => P.real {(t, k)} / P.fst.real {t}) fun t k => by positivity] at h2
  intro t ht
  have each : ∀ s ∈ failTimes D, ∏ k, (P.real {(s, k)} / P.fst.real {s}) ^ deathsBy D c s k ≤ ∏ k, (deathsBy D c s k / deaths D s) ^ deathsBy D c s k := fun s hs => by
    have := (shares_best (d := deathsBy D c s) (fun k => deathsBy_nonneg hD s k) (by rw [sum_deathsBy]; exact deaths_pos hD hs)
      (fun k => by positivity) (which_share_sum P s)).1
    rwa [sum_deathsBy] at this
  have eq : ∏ k, (deathsBy D c t k / deaths D t) ^ deathsBy D c t k ≤ ∏ k, (P.real {(t, k)} / P.fst.real {t}) ^ deathsBy D c t k := by
    by_contra hc
    have hall : 0 < ∏ s ∈ failTimes D, ∏ k, (P.real {(s, k)} / P.fst.real {s}) ^ deathsBy D c s k := hC.trans_le h2
    refine (Finset.prod_lt_prod₀ (fun s hs => lt_of_le_of_ne (Finset.prod_nonneg fun k _ => Real.rpow_nonneg (by positivity) _) fun e => ?_) each
      ⟨t, ht, not_le.1 hc⟩).not_ge h2
    exact hall.ne' (Finset.prod_eq_zero hs e.symm)
  have := (shares_best (d := deathsBy D c t) (fun k => deathsBy_nonneg hD t k) (by rw [sum_deathsBy]; exact deaths_pos hD ht)
      (fun k => by positivity) (which_share_sum P t)).2
  simp only [sum_deathsBy] at this
  exact this eq

/-- **Theorem 7.** There is a best answer exactly under the condition of Theorem 6. -/
theorem aalen_johansen_iff (hD : ∀ i, (D i).Legal) (c : ι → κ) [Nonempty κ] :
    (∃ P : Measure (ℝ × κ), CauseBest D c P) ↔ ∀ i, 0 < atEntry (kaplanMeier D) (D i).entry := by
  constructor
  · rintro ⟨P, hB⟩; exact (kaplan_meier_iff hD).1 ⟨_, (best_parts hD hB).1⟩
  · intro h
    obtain ⟨Q, hQ⟩ := (kaplan_meier_iff hD).2 h
    have := hQ.1
    obtain ⟨R, hR, e, hs⟩ := exists_split hD c Q
    refine ⟨R, hR, fun i => ?_, fun S hS hSa => ?_⟩
    · rw [← fst_real R (measurableSet_after _), e]; exact hQ.2.1 i
    · rw [causeLik_split hD (P := R) (by rw [e]; exact hs), e, causeLik_eq D c S]
      refine mul_le_mul (hQ.2.2 _ inferInstance fun i => ?_) (whichLik_le hD)
        (Finset.prod_nonneg fun i _ => Real.rpow_nonneg (by split_ifs <;> positivity) _)
        (Finset.prod_nonneg fun i _ => Real.rpow_nonneg (chance_nonneg _ _) _)
      rw [fst_real S (measurableSet_after _)]; exact hSa i

/-- **At every best answer the share of those left that fails of the cause `k` at a failure age is `d_jk / r_j`.** -/
theorem best_cause_shares (hD : ∀ i, (D i).Legal) [Nonempty κ] (hB : CauseBest D c P) : ∀ t ∈ failTimes D, ∀ k,
    P.real {(t, k)} / P.real (Ici t ×ˢ univ) = deathsBy D c t k / atRisk D t := by
  intro t ht k
  obtain ⟨h1, h2⟩ := best_parts hD hB
  have := hB.1
  have a := best_shares hD h1 t ht
  have b := h2 t ht k
  have d0 := (deaths_pos hD ht).ne'
  have r0 : atRisk D t ≠ 0 := ((deaths_pos hD ht).trans_le (deaths_le_atRisk hD t)).ne'
  rw [← fst_real P measurableSet_Ici]
  rw [share, kmShare] at a
  have hne : P.fst.real {t} ≠ 0 := fun h => by rw [h, zero_div, eq_comm, div_eq_zero_iff] at a; exact a.elim d0 r0
  calc P.real {(t, k)} / P.fst.real (Ici t) = P.real {(t, k)} / P.fst.real {t} * (P.fst.real {t} / P.fst.real (Ici t)) := by field_simp
    _ = _ := by rw [a, b]; field_simp

/-! ## The estimate itself -/

/-- What fails at each age and what is left at the end add to 1. -/
lemma telescope (S : Finset ℝ) (h : ℝ → ℝ) : ∑ s ∈ S, (∏ u ∈ S.filter (· < s), (1 - h u)) * h s = 1 - ∏ s ∈ S, (1 - h s) := by
  induction S using Finset.induction_on_max with
  | empty => simp
  | insert a S hlt ih =>
    have ha : a ∉ S := fun h => (hlt a h).false
    rw [Finset.sum_insert ha, Finset.prod_insert ha]
    have e1 : (insert a S).filter (· < a) = S := by
      ext x; simp only [Finset.mem_filter, Finset.mem_insert]
      exact ⟨fun ⟨h1, h2⟩ => h1.resolve_left h2.ne, fun h1 => ⟨Or.inr h1, hlt x h1⟩⟩
    have e2 : ∀ s ∈ S, (insert a S).filter (· < s) = S.filter (· < s) := fun s hs => by
      rw [Finset.filter_insert, ite_eq_right (hlt s hs).not_gt]
    rw [e1, Finset.sum_congr rfl fun s hs => by rw [e2 s hs], ih]; ring

/-- The incidences of all causes add to what the Kaplan-Meier estimate has lost. -/
lemma sum_aalenJohansen (D : ι → Watched) (c : ι → κ) (t : ℝ) : ∑ k, aalenJohansen D c k t = 1 - kaplanMeier D t := by
  classical
  simp only [aalenJohansen]
  rw [Finset.sum_comm, kaplanMeier, curve, ← telescope]
  refine Finset.sum_congr rfl fun s hs => ?_
  rw [← Finset.mul_sum, ← Finset.sum_div, sum_deathsBy, Finset.filter_filter]
  congr 2
  ext u; simp only [Finset.mem_filter, and_congr_right_iff]
  exact fun _ => ⟨fun h => ⟨h.le.trans (Finset.mem_filter.1 hs).2, h⟩, fun h => h.2⟩

/-- A distribution with the Aalen-Johansen incidences has the Kaplan-Meier curve, and the causes in the shares seen. -/
lemma parts_of_incidences (hD : ∀ i, (D i).Legal) [IsProbabilityMeasure P] (hI : HasIncidences D P (aalenJohansen D c)) :
    HasCurve D P.fst (kaplanMeier D) ∧ ∀ t ∈ failTimes D, ∀ k, P.real {(t, k)} = P.fst.real {t} * (deathsBy D c t k / deaths D t) := by
  classical
  have hcurve : HasCurve D P.fst (kaplanMeier D) := fun t ht => by
    have e1 : P.fst.real (Iic t) + P.fst.real (Ioi t) = 1 := by
      rw [← measureReal_union (Iic_disjoint_Ioi le_rfl) measurableSet_Ioi, Iic_union_Ioi]; simp
    have e2 : P.fst.real (Iic t) = 1 - kaplanMeier D t := by
      rw [← sum_causes P measurableSet_Iic, Finset.sum_congr rfl fun k _ => hI k t ht, sum_aalenJohansen]
    linarith
  refine ⟨hcurve, fun t ht => ?_⟩
  have hx : ∃ i, t ≤ (D i).age := by obtain ⟨i, _, rfl⟩ := Finset.mem_image.1 ht; exact ⟨i, le_rfl⟩
  -- an age before `t` with no failure age between
  obtain ⟨a, hat, ha⟩ : ∃ a < t, ∀ s ∈ failTimes D, s < t → s ≤ a := by
    by_cases hne : ((failTimes D).filter (· < t)).Nonempty
    · exact ⟨_, (Finset.mem_filter.1 (Finset.max'_mem _ hne)).2, fun s hs hsx => Finset.le_max' _ _ (Finset.mem_filter.2 ⟨hs, hsx⟩)⟩
    · exact ⟨t - 1, by linarith, fun s hs hsx => absurd ⟨s, Finset.mem_filter.2 ⟨hs, hsx⟩⟩ hne⟩
  obtain ⟨i, hi⟩ := hx
  set S0 := ∏ u ∈ (failTimes D).filter (· < t), (1 - kmShare D u) with hS0
  -- the jump of each incidence at `t` bounds the mass there
  have up : ∀ k, P.real {(t, k)} ≤ S0 * (deathsBy D c t k / atRisk D t) := fun k => by
    have e1 : P.real (Iic t ×ˢ {k}) = P.real (Iic a ×ˢ {k}) + P.real (Ioc a t ×ˢ {k}) := by
      have dj : Disjoint (Iic a ×ˢ ({k} : Set κ)) (Ioc a t ×ˢ {k}) := disjoint_left.2 fun x h1 h2 => (mem_Ioc.1 h2.1).1.not_ge (mem_Iic.1 h1.1)
      rw [← measureReal_union dj (measurableSet_Ioc.prod (measurableSet_singleton k)), ← union_prod, Iic_union_Ioc_eq_Iic hat.le]
    have e2 : aalenJohansen D c k t = aalenJohansen D c k a + S0 * (deathsBy D c t k / atRisk D t) := by
      have : (failTimes D).filter (· ≤ t) = insert t ((failTimes D).filter (· ≤ a)) := by
        ext s; simp only [Finset.mem_filter, Finset.mem_insert]
        constructor
        · rintro ⟨h1, h2⟩; rcases h2.eq_or_lt with h | h <;> [exact Or.inl h; exact Or.inr ⟨h1, ha s h1 h⟩]
        · rintro (h | h) <;> [exact ⟨h ▸ ht, h.le⟩; exact ⟨h.1, h.2.trans hat.le⟩]
      rw [aalenJohansen, this, Finset.sum_insert (by simp [hat.not_ge]), aalenJohansen, add_comm]
    rw [hI k t ⟨i, hi⟩, hI k a ⟨i, hat.le.trans hi⟩, e2] at e1
    have : P.real {(t, k)} ≤ P.real (Ioc a t ×ˢ {k}) := by
      rw [pair_eq]; exact measureReal_mono (prod_mono_left (singleton_subset_iff.2 ⟨hat, le_rfl⟩))
    linarith
  have tot : P.fst.real {t} = S0 * kmShare D t := by rw [mass_of_curve hcurve ht, mul_comm]
  have sum1 : ∑ k, P.real {(t, k)} = P.fst.real {t} := by simp only [pair_eq]; exact sum_causes P (measurableSet_singleton t)
  have sum2 : ∑ k, S0 * (deathsBy D c t k / atRisk D t) = P.fst.real {t} := by rw [← Finset.mul_sum, ← Finset.sum_div, sum_deathsBy, tot, kmShare]
  have all := (Finset.sum_eq_sum_iff_of_le fun k _ => up k).1 (sum1.trans sum2.symm)
  intro k
  have d0 := (deaths_pos hD ht).ne'
  rw [all k (Finset.mem_univ k), tot, kmShare]; field_simp

/-- **Theorem 7: the Aalen-Johansen incidences are a best answer**, if the Kaplan-Meier estimate is above 0 at every entry. -/
theorem aalen_johansen_best (hD : ∀ i, (D i).Legal) (hpos : ∀ i, 0 < atEntry (kaplanMeier D) (D i).entry) [hP : IsProbabilityMeasure P]
    (hI : HasIncidences D P (aalenJohansen D c)) : CauseBest D c P := by
  obtain ⟨h1, h2⟩ := parts_of_incidences hD hI
  have hB := kaplan_meier_best hD hpos h1
  refine ⟨hP, fun i => ?_, fun S hS hSa => ?_⟩
  · rw [← fst_real P (measurableSet_after _)]; exact hB.2.1 i
  · rw [causeLik_split hD h2, causeLik_eq D c S]
    refine mul_le_mul (hB.2.2 _ inferInstance fun i => ?_) (whichLik_le hD)
      (Finset.prod_nonneg fun i _ => Real.rpow_nonneg (by split_ifs <;> positivity) _)
      (Finset.prod_nonneg fun i _ => Real.rpow_nonneg (chance_nonneg _ _) _)
    rw [fst_real S (measurableSet_after _)]; exact hSa i

/-- There is a distribution with the Aalen-Johansen incidences. -/
theorem exists_aalen_johansen (hD : ∀ i, (D i).Legal) (c : ι → κ) [Nonempty κ] :
    ∃ P : Measure (ℝ × κ), IsProbabilityMeasure P ∧ HasIncidences D P (aalenJohansen D c) := by
  classical
  obtain ⟨Q, hQ, hc⟩ := exists_kaplan_meier hD
  obtain ⟨P, hP, e, hs⟩ := exists_split hD c Q
  refine ⟨P, hP, fun k t ht => ?_⟩
  -- each incidence is at least that of the failure ages alone
  have low : ∀ k, aalenJohansen D c k t ≤ P.real (Iic t ×ˢ {k}) := fun k => by
    have e1 : ∀ s ∈ (failTimes D).filter (· ≤ t), (∏ u ∈ (failTimes D).filter (· < s), (1 - kmShare D u)) * (deathsBy D c s k / atRisk D s) = P.real {(s, k)} := fun s hs' => by
      have hsT := (Finset.mem_filter.1 hs').1
      have d0 := (deaths_pos hD hsT).ne'
      rw [hs s hsT k, mass_of_curve hc hsT, kmShare]; field_simp
    rw [aalenJohansen, Finset.sum_congr rfl e1, ← measureReal_biUnion_finset]
    · refine measureReal_mono fun x hx => ?_
      obtain ⟨s, hs', h⟩ := mem_iUnion₂.1 hx
      rw [mem_singleton_iff.1 h]
      exact ⟨(Finset.mem_filter.1 hs').2, rfl⟩
    · exact fun s _ u _ hsu => disjoint_left.2 fun x h1 h2 => hsu (Prod.mk.inj ((mem_singleton_iff.1 h1).symm.trans (mem_singleton_iff.1 h2))).1
    · exact fun s _ => measurableSet_singleton _
  have tot1 : ∑ k, P.real (Iic t ×ˢ {k}) = 1 - kaplanMeier D t := by
    rw [sum_causes P measurableSet_Iic, e]
    have : Q.real (Iic t) + Q.real (Ioi t) = 1 := by
      rw [← measureReal_union (Iic_disjoint_Ioi le_rfl) measurableSet_Ioi, Iic_union_Ioi]; simp
    rw [hc t ht] at this; linarith
  have tot2 : ∑ k, aalenJohansen D c k t = 1 - kaplanMeier D t := sum_aalenJohansen D c t
  exact ((Finset.sum_eq_sum_iff_of_le fun k _ => low k).1 (tot2.trans tot1.symm) k (Finset.mem_univ k)).symm

end Surpyval.NP

#print axioms Surpyval.NP.causeLik_eq
#print axioms Surpyval.NP.aalen_johansen_iff
#print axioms Surpyval.NP.aalen_johansen_best
#print axioms Surpyval.NP.best_cause_shares
#print axioms Surpyval.NP.exists_aalen_johansen
