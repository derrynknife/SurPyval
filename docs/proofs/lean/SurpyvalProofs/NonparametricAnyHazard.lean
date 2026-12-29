import SurpyvalProofs.NelsonAalen

/-!
# Nelson and Aalen's hazard beside any hazard

Theorem 34 of `docs/proofs/nonparametric.rst` for *any* cumulative hazard: any measure on the ages, one without an end included.
`NelsonAalen.lean` has it for finite measures. A hazard that is infinite over the time that some unit was under watch gives that
unit the chance `e^{-∞} = 0`.
-/

open MeasureTheory Set

namespace Surpyval.NonparametricAnyHazard

open Surpyval.NP

variable {ι : Type*} [Fintype ι] {D : ι → Watched}

/-- The time under watch: after the entry, until the age. -/
def watch (u : Watched) : Set ℝ := after u.entry ∩ Iic u.age

open Classical in
/-- The Poisson form of the likelihood for any measure `H`: `hazardLik`, with `e^{-∞} = 0`. -/
noncomputable def anyHazardLik (D : ι → Watched) (H : Measure ℝ) : ℝ :=
  ∏ i, (if H (watch (D i)) = ⊤ then 0 else (if (D i).failed then H.real {(D i).age} else 1) * Real.exp (-H.real (watch (D i)))) ^ (D i).n

/-- For a finite measure it is the one of `NelsonAalen.lean`. -/
lemma anyHazardLik_finite (H : Measure ℝ) [IsFiniteMeasure H] : anyHazardLik D H = hazardLik D H :=
  Finset.prod_congr rfl fun i _ => by rw [ite_eq_right (measure_ne_top H _)]; rfl

/-- Either some unit has the chance 0, or a finite measure does the same for the rows. -/
lemma cut (hD : ∀ i, (D i).Legal) (H : Measure ℝ) : anyHazardLik D H = 0 ∨ ∃ H' : Measure ℝ, IsFiniteMeasure H' ∧ anyHazardLik D H = hazardLik D H' ∧
    ∀ t ∈ failTimes D, H'.real {t} = H.real {t} := by
  classical
  by_cases h : ∃ i, H (watch (D i)) = ⊤
  · obtain ⟨i, hi⟩ := h
    exact .inl (Finset.prod_eq_zero (Finset.mem_univ i) (by rw [ite_eq_left hi, Real.zero_rpow (hD i).n_pos.ne']))
  · push Not at h
    set U : Set ℝ := ⋃ i, watch (D i) with hU
    have mU : ∀ i, watch (D i) ⊆ U := fun i => subset_iUnion (fun i => watch (D i)) i
    have fin : H U ≠ ⊤ := ((measure_iUnion_le _).trans_lt (by
      rw [tsum_fintype]; exact ENNReal.sum_lt_top.2 fun i _ => lt_top_iff_ne_top.2 (h i))).ne
    have real : ∀ {A : Set ℝ}, A ⊆ U → (H.restrict U).real A = H.real A := fun hA => by
      rw [measureReal_def, measureReal_def, Measure.restrict_eq_self _ hA]
    have at_ : ∀ i, (D i).failed = true → {(D i).age} ⊆ U := fun i hi => (singleton_subset_iff.2 (show (D i).age ∈ after (D i).entry ∩ Iic (D i).age from ⟨(hD i).entry_lt hi, mem_Iic.2 le_rfl⟩)).trans (mU i)
    refine .inr ⟨H.restrict U, ⟨by rw [Measure.restrict_apply_univ]; exact lt_top_iff_ne_top.2 fin⟩, Finset.prod_congr rfl fun i _ => ?_, fun t ht => ?_⟩
    · rw [ite_eq_right (h i)]
      have e := real (mU i)
      by_cases hf : (D i).failed = true
      · rw [ite_eq_left hf, ite_eq_left hf, real (at_ i hf)]; unfold watch at e ⊢; rw [e]
      · rw [ite_eq_right hf, ite_eq_right hf]; unfold watch at e ⊢; rw [e]
    · obtain ⟨i, hi, rfl⟩ : ∃ i, (D i).failed = true ∧ (D i).age = t := by simpa [failTimes] using ht
      exact real (at_ i hi)

/-- **Theorem 34** of nonparametric.rst: of all cumulative hazards, any measures at all, Nelson and Aalen's makes the Poisson form of
the likelihood highest; and any other that is as high has the same steps at the failure ages. -/
theorem nelson_aalen_poisson_any (hD : ∀ i, (D i).Legal) (H : Measure ℝ) :
    anyHazardLik D H ≤ anyHazardLik D (nelsonAalenMeasure D) ∧
      (anyHazardLik D (nelsonAalenMeasure D) ≤ anyHazardLik D H → ∀ t ∈ failTimes D, H.real {t} = deaths D t / atRisk D t) := by
  rw [anyHazardLik_finite (nelsonAalenMeasure D)]
  have pos : 0 < hazardLik D (nelsonAalenMeasure D) := by
    rw [hazardLik_nelsonAalen hD]
    exact Finset.prod_pos fun s hs => mul_pos (Real.rpow_pos_of_pos (div_pos (deaths_pos hD hs) (atRisk_pos hD hs)) _) (Real.exp_pos _)
  rcases cut hD H with h | ⟨H', hf, h, hs⟩
  · rw [h]; exact ⟨pos.le, fun h' => absurd h' (not_le.2 pos)⟩
  · rw [h]
    exact ⟨nelson_aalen_poisson hD H', fun h' t ht => by rw [← hs t ht]; exact poisson_shares hD H' h' t ht⟩

#print axioms nelson_aalen_poisson_any

end Surpyval.NonparametricAnyHazard
