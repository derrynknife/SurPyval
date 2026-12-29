import SurpyvalProofs.CountingPeaksTable
import SurpyvalProofs.SolvedManyPeaksGumbel
import SurpyvalProofs.OneNumber

/-!
# When there is a best value, for the Gompertz, the Gumbel and the GumbelLEV

*When there is a best value*, after Theorem 3 of `docs/proofs/counting_peaks.rst`: with the first number held there is a best value of the other exactly if some range starts after the start of its window, and the slope at the rate 0 is above 0: a unit is known to have failed in a window
without an end, or the sum of the page is above 0. For the Weibull that is `one_scale_iff` (`OneNumber.lean`), and the others are Weibulls on other ages.

* `gompertz_rate_iff`: the Gompertz with any shape held, below 0 too, on the cumulative hazards that each unit saw (`flat`);
* `gumbel_place_iff`, `lev_place_iff`: the Gumbel and the GumbelLEV with the spread held, on `e ^ y`, and on `e ^ (-y)` with starts and ends exchanged.
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksBestValue

open CountingPeaksTable SolvedGompertzCurve SolvedManyPeaksGumbel TruncatedPackage TruncatedDefinitions TruncatedLimits

/-- What the page's paragraph asks for, at the shape `b`: some range starts after its window does, and a unit is known to have failed in a window without an end or the sum of the page is above 0. -/
def BestThere (rows : List Row) (b : ℝ) : Prop := (∃ row ∈ rows, row.l < row.aliveAt) ∧ ((∃ row ∈ rows, row.FailedOpen) ∨ 0 < sumRows rows (Row.balance b))

variable {rows : List Row}

/-- **When there is a best value**, for a Gompertz with any shape held. -/
theorem gompertz_rate_iff (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) (b : ℝ) :
    (∃ k, 0 < k ∧ ∀ k', 0 < k' → gompLogLik rows b k' ≤ gompLogLik rows b k) ↔ BestThere (rows.map (flat b)) 1 := by
  have h' := flat_rows_legal h b
  have hs' : ∃ row ∈ rows.map (flat b), row.Says := by
    obtain ⟨row, hr, hsay⟩ := hs
    exact ⟨_, List.mem_map_of_mem hr, flat_says (h row hr) hsay b⟩
  have e : ∀ k, 0 < k → gompLogLik rows b k = logLik (rows.map (flat b)) (1 / k) 1 + sumRows rows fun row => row.n * (row.exact * (b * row.aliveAt)) := fun k hk => by
    have := logLik_sumRows h' one_pos hk
    rw [gTwo_eq h b hk, gTwo_flat h, ← SolvedManyPeaksBest.inTwo_eq h' one_pos hk]
    congr 1
    rw [show (1:ℝ) / k = scaleAt 1 (k / 1) by simp [scaleAt, rpow_neg_one]]
  unfold BestThere
  rw [← one_scale_iff h' one_pos hs']
  constructor
  · rintro ⟨k, hk, top⟩
    refine ⟨1 / k, one_div_pos.mpr hk, fun a ha => ?_⟩
    have := top (1 / a) (one_div_pos.mpr ha)
    rw [e _ (one_div_pos.mpr ha), e _ hk, one_div_one_div] at this; linarith
  · rintro ⟨a, ha, top⟩
    refine ⟨1 / a, one_div_pos.mpr ha, fun k hk => ?_⟩
    rw [e _ hk, e _ (one_div_pos.mpr ha), one_div_one_div]
    linarith [top (1 / k) (one_div_pos.mpr hk)]

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

lemma ageRows_says (h : ∀ i, (D i).Legal) (hs : ∃ i, (D i).Says) : ∃ row ∈ ageRows D, row.Says := by
  obtain ⟨i, hi⟩ := hs
  refine ⟨_, mem_ageRows.mpr ⟨i, rfl⟩, ?_⟩
  obtain ⟨leg, on⟩ := expRow_spec (h i)
  exact (Row.onLog_says leg).mp (by rw [on]; exact hi)

/-- **When there is a best value**, for a Gumbel with the spread held: on the ages `e ^ y`, at the shape `1 / sigma`. -/
theorem gumbel_place_iff (h : ∀ i, (D i).Legal) (hs : ∃ i, (D i).Says) {sigma : ℝ} (h0 : 0 < sigma) :
    (∃ mu, ∀ mu', gumbelLik D mu' sigma ≤ gumbelLik D mu sigma) ↔ BestThere (ageRows D) (1 / sigma) := by
  unfold BestThere
  rw [← one_scale_iff (ageRows_legal h) (one_div_pos.mpr h0) (ageRows_says h hs)]
  constructor
  · rintro ⟨mu, top⟩
    refine ⟨exp mu, exp_pos _, fun a ha => ?_⟩
    have := top (log a)
    rw [gumbel_eq h h0, gumbel_eq h h0, exp_log ha] at this; linarith
  · rintro ⟨a, ha, top⟩
    refine ⟨log a, fun mu => ?_⟩
    rw [gumbel_eq h h0, gumbel_eq h h0, exp_log ha]
    linarith [top _ (exp_pos mu)]

/-- **When there is a best value**, for a GumbelLEV with the spread held: on the mirror image of the rows. (No failure may be at the end of its window: it would be one at the start there.) -/
theorem lev_place_iff (h : ∀ i, (D i).flip.Legal) (hs : ∃ i, (D i).flip.Says) {sigma : ℝ} (h0 : 0 < sigma) :
    (∃ mu, ∀ mu', gumbelLevLik D mu' sigma ≤ gumbelLevLik D mu sigma) ↔ BestThere (ageRows (mirror D)) (1 / sigma) := by
  rw [← gumbel_place_iff (D := mirror D) h hs h0]
  constructor
  · rintro ⟨mu, top⟩
    refine ⟨-mu, fun mu' => ?_⟩
    have := top (-mu')
    rwa [lev_eq h0, lev_eq h0, neg_neg] at this
  · rintro ⟨mu, top⟩
    refine ⟨-mu, fun mu' => ?_⟩
    rw [lev_eq h0, lev_eq h0, neg_neg]; exact top _

end Surpyval.CountingPeaksBestValue

#print axioms Surpyval.CountingPeaksBestValue.gompertz_rate_iff
#print axioms Surpyval.CountingPeaksBestValue.gumbel_place_iff
#print axioms Surpyval.CountingPeaksBestValue.lev_place_iff
