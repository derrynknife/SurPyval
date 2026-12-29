import SurpyvalProofs.NonparametricSlopesData
import SurpyvalProofs.PanelCounts

/-!
# The rows of both panel likelihoods, at once

What Theorems 22 to 25 of `docs/proofs/nonparametric.rst` use of the likelihood and of the pseudo-likelihood: a unit's rows add up to its means at its `ends`.
-/

set_option linter.unusedSectionVars false

open Set

namespace Surpyval.NonparametricSlopes

open NP

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι] {how : Bool} {U : ι → Inspected E} {β : E} {L : ℝ → ℝ}

/-! ## The inspection before -/

lemma before_nonneg (u : Inspected E) (t : ℝ) : 0 ≤ u.before t := by
  unfold Inspected.before
  split_ifs with h
  · exact (u.visits_pos _ (Finset.mem_filter.1 (Finset.max'_mem _ h)).1).le
  · exact le_rfl

lemma before_lt (u : Inspected E) {t : ℝ} (ht : t ∈ u.visits) : u.before t < t := by
  unfold Inspected.before
  split_ifs with h
  · exact (Finset.mem_filter.1 (Finset.max'_mem _ h)).2
  · exact u.visits_pos t ht

lemma before_mem (u : Inspected E) (t : ℝ) : u.before t = 0 ∨ u.before t ∈ u.visits := by
  unfold Inspected.before
  split_ifs with h
  · exact .inr (Finset.mem_filter.1 (Finset.max'_mem _ h)).1
  · exact .inl rfl

/-- What is gained from inspection to inspection adds up to the value at the last. -/
lemma sum_before (u : Inspected E) (h0 : L 0 = 0) : ∑ t ∈ u.visits, (L t - L (u.before t)) = L (u.visits.max' u.some_visit) := by
  classical
  have key : ∀ V : Finset ℝ, ∀ hV : V.Nonempty,
      ∑ t ∈ V, (L t - L (if h : (V.filter (· < t)).Nonempty then (V.filter (· < t)).max' h else 0)) = L (V.max' hV) := by
    intro V
    induction V using Finset.induction_on_max with
    | empty => intro h; exact absurd h Finset.not_nonempty_empty
    | insert m V hlt ih =>
      intro hV
      have hm : m ∉ V := fun h => (hlt m h).false
      have emax : (insert m V).max' hV = m :=
        le_antisymm (Finset.max'_le _ _ _ fun y hy => (Finset.mem_insert.1 hy).elim (fun e => e.le) fun hy => (hlt y hy).le) (Finset.le_max' _ _ (Finset.mem_insert_self _ _))
      have e1 : (insert m V).filter (· < m) = V := by
        ext y; simp only [Finset.mem_filter, Finset.mem_insert]
        exact ⟨fun h => h.1.resolve_left h.2.ne, fun h => ⟨.inr h, hlt y h⟩⟩
      have e2 : ∀ t ∈ V, (insert m V).filter (· < t) = V.filter (· < t) := fun t ht => by
        rw [Finset.filter_insert, ite_eq_right (hlt t ht).not_gt]
      rw [Finset.sum_insert hm, emax]
      have e3 : ∑ t ∈ V, (L t - L (if h : ((insert m V).filter (· < t)).Nonempty then ((insert m V).filter (· < t)).max' h else 0)) =
          ∑ t ∈ V, (L t - L (if h : (V.filter (· < t)).Nonempty then (V.filter (· < t)).max' h else 0)) :=
        Finset.sum_congr rfl fun t ht => by simp only [e2 t ht]
      rw [e3]
      by_cases hne : V.Nonempty
      · rw [ih hne]; simp only [e1, dite_eq_left hne]; ring
      · rw [Finset.not_nonempty_iff_eq_empty] at hne
        subst hne
        simp only [Finset.sum_empty, e1, Finset.not_nonempty_empty, dite_false, h0, sub_zero, add_zero]
  exact key u.visits u.some_visit

/-! ## The ends -/

lemma ends_sub (u : Inspected E) : u.ends how ⊆ u.visits := by
  unfold Inspected.ends
  split_ifs
  · exact Finset.Subset.refl _
  · exact Finset.singleton_subset_iff.2 (Finset.max'_mem _ _)

lemma last_mem_ends (u : Inspected E) : u.visits.max' u.some_visit ∈ u.ends how := by
  unfold Inspected.ends
  split_ifs
  · exact Finset.max'_mem _ _
  · exact Finset.mem_singleton_self _

lemma ends_pos (u : Inspected E) {t : ℝ} (ht : t ∈ u.ends how) : 0 < t := u.visits_pos t (ends_sub u ht)

/-! ## The rows -/

lemma row_legal (β : E) (r : Look U) : (rowOf how U β r).Legal where
  since_nonneg := by unfold rowOf; dsimp only; split_ifs; exacts [le_rfl, before_nonneg _ _]
  since_lt := by unfold rowOf; dsimp only; split_ifs; exacts [(U r.1).visits_pos _ r.2.2, before_lt _ r.2.2]
  weight_pos := Real.exp_pos _

/-- What a row gains, for a mean function. -/
noncomputable def gain (how : Bool) (U : ι → Inspected E) (L : ℝ → ℝ) (r : Look U) : ℝ := (rowOf how U 0 r).rise L

/-- The events of a row. -/
noncomputable def hits (how : Bool) (U : ι → Inspected E) (r : Look U) : ℕ := (rowOf how U 0 r).events

lemma rise_eq (β : E) (r : Look U) : (rowOf how U β r).rise L = gain how U L r := rfl

lemma gain_nonneg (hL : IsMean L) (r : Look U) : 0 ≤ gain how U L r := rise_nonneg (row_legal 0 r) hL

lemma gain_eq (r : Look U) : gain how U L r = L r.2 - L (if how then 0 else (U r.1).before r.2) := rfl

/-- The gains of a unit's rows add up to the mean function at its ends. -/
lemma sum_gain (h0 : L 0 = 0) (i : ι) : ∑ t : {t // t ∈ (U i).visits}, gain how U L ⟨i, t⟩ = ∑ t ∈ (U i).ends how, L t := by
  cases how
  · simp only [gain_eq, Inspected.ends, Bool.false_eq_true, if_false, Finset.sum_singleton]
    rw [← sum_before (U i) h0, ← Finset.sum_coe_sort (U i).visits]
  · simp only [gain_eq, Inspected.ends, if_true, h0, sub_zero]
    exact Finset.sum_coe_sort (U i).visits _

/-- All events of the unit's rows are those counted at its ends. -/
lemma sum_hits (i : ι) : ∑ t : {t // t ∈ (U i).visits}, hits how U ⟨i, t⟩ = ∑ t ∈ (U i).ends how, (U i).until t := by
  cases how
  · simp only [hits, rowOf, Inspected.ends, Bool.false_eq_true, if_false, Finset.sum_singleton, Inspected.until]
    rw [Finset.sum_coe_sort (U i).visits, Finset.filter_true_of_mem fun t ht => Finset.le_max' _ _ ht]
  · simp only [hits, rowOf, Inspected.ends, if_true]
    exact Finset.sum_coe_sort (U i).visits _

lemma upto_visit (r : Look U) : (r.2 : ℝ) ∈ (U r.1).visits := r.2.2

/-- A row with an event ends when the unit had counted one. -/
lemma counted_of_hit {r : Look U} (h : hits how U r ≠ 0) : (U r.1).Counted r.2 := by
  cases how
  · exact ⟨r.2, r.2.2, le_rfl, Nat.pos_of_ne_zero (by simpa [hits, rowOf] using h)⟩
  · have h' : (U r.1).until r.2 ≠ 0 := by simpa [hits, rowOf] using h
    obtain ⟨s, hs, h0⟩ := Finset.exists_ne_zero_of_sum_ne_zero h'
    exact ⟨s, (Finset.mem_filter.1 hs).1, (Finset.mem_filter.1 hs).2, Nat.pos_of_ne_zero h0⟩

/-- A unit that had counted an event by `t` has a row with an event that ends by `t`. -/
lemma hit_of_counted {i : ι} {t : ℝ} (h : (U i).Counted t) : ∃ s : {s // s ∈ (U i).visits}, (s : ℝ) ≤ t ∧ hits how U ⟨i, s⟩ ≠ 0 := by
  obtain ⟨s, hs, hst, h0⟩ := h
  refine ⟨⟨s, hs⟩, hst, ?_⟩
  cases how
  · simpa [hits, rowOf] using h0.ne'
  · have : (U i).found s ≤ (U i).until s := Finset.single_le_sum (f := (U i).found) (fun _ _ => Nat.zero_le _) (Finset.mem_filter.2 ⟨hs, le_rfl⟩)
    have h1 : 0 < (U i).until s := h0.trans_le this
    simpa [hits, rowOf] using h1.ne'

/-! ## The likelihood -/

/-- What the means at the ends cost. -/
noncomputable def cost (how : Bool) (U : ι → Inspected E) (β : E) (L : ℝ → ℝ) : ℝ := ∑ i, ∑ t ∈ (U i).ends how, Real.exp (inner ℝ β (U i).z) * L t

/-- What the events add. -/
noncomputable def reward (how : Bool) (U : ι → Inspected E) (β : E) (L : ℝ → ℝ) : ℝ :=
  ∏ r : Look U, (Real.exp (inner ℝ β (U r.1).z) * gain how U L r) ^ hits how U r / (hits how U r).factorial

lemma cost_eq (h0 : L 0 = 0) : cost how U β L = ∑ r : Look U, Real.exp (inner ℝ β (U r.1).z) * gain how U L r := by
  rw [Fintype.sum_sigma]
  exact Finset.sum_congr rfl fun i _ => by rw [← Finset.mul_sum, ← sum_gain h0, Finset.mul_sum]

lemma slopeLik_eq (h0 : L 0 = 0) : slopeLik how U β L = Real.exp (-cost how U β L) * reward how U β L := by
  rw [cost_eq h0, ← Finset.sum_neg_distrib, Real.exp_sum, reward, ← Finset.prod_mul_distrib]
  exact Finset.prod_congr rfl fun r _ => mul_div_assoc _ _ _

lemma slopeLik_nonneg (hL : IsMean L) : 0 ≤ slopeLik how U β L := Finset.prod_nonneg fun r _ => chance_nonneg' (row_legal β r) hL

lemma slopeLik_le_one (hL : IsMean L) : slopeLik how U β L ≤ 1 :=
  Finset.prod_le_one₀ (fun r _ => chance_nonneg' (row_legal β r) hL) fun r _ => chance_le_one (row_legal β r) hL

lemma slopeLik_le_row (hL : IsMean L) (r : Look U) : slopeLik how U β L ≤ (rowOf how U β r).chance L := by
  classical
  rw [slopeLik, panelLik, ← Finset.mul_prod_erase _ _ (Finset.mem_univ r)]
  exact mul_le_of_le_one_right (chance_nonneg' (row_legal β r) hL)
    (Finset.prod_le_one₀ (fun r _ => chance_nonneg' (row_legal β r) hL) fun r _ => chance_le_one (row_legal β r) hL)

/-- The data can have happened exactly when each row with an event gains. -/
lemma slopeLik_pos_iff (hL : IsMean L) : 0 < slopeLik how U β L ↔ ∀ r, hits how U r ≠ 0 → 0 < gain how U L r := by
  constructor
  · intro h r hr
    exact (events_or_rise (row_legal β r) hL (h.trans_le (slopeLik_le_row hL r))).resolve_left hr
  · intro h
    refine Finset.prod_pos fun r _ => chance_pos' (row_legal β r) ?_
    by_cases hr : hits how U r = 0
    exacts [.inl hr, .inr (h r hr)]

/-- The mean function `t`. -/
lemma isMean_id : IsMean fun t => t := ⟨rfl, fun _ _ _ _ h => h⟩

lemma lik_id_pos : 0 < slopeLik how U β fun t => t :=
  (slopeLik_pos_iff isMean_id).2 fun r _ => sub_pos.2 (row_legal 0 r).since_lt

lemma reward_nonneg (hL : IsMean L) : 0 ≤ reward how U β L :=
  Finset.prod_nonneg fun r _ => div_nonneg (pow_nonneg (mul_nonneg (Real.exp_pos _).le (gain_nonneg hL r)) _) (Nat.cast_nonneg _)

/-- With coefficients moved to where no end costs more and no row with an event gains less, the likelihood is no lower. -/
lemma slopeLik_mono {β' : E} {L' : ℝ → ℝ} (hL : IsMean L) (hL' : IsMean L')
    (hc : ∀ i, ∀ t ∈ (U i).ends how, Real.exp (inner ℝ β' (U i).z) * L' t ≤ Real.exp (inner ℝ β (U i).z) * L t)
    (hr : ∀ r, hits how U r ≠ 0 → Real.exp (inner ℝ β (U r.1).z) * gain how U L r ≤ Real.exp (inner ℝ β' (U r.1).z) * gain how U L' r) :
    cost how U β' L' ≤ cost how U β L ∧ reward how U β L ≤ reward how U β' L' := by
  refine ⟨Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun t ht => hc i t ht, Finset.prod_le_prod₀ (fun r _ => ?_) fun r _ => ?_⟩
  · exact div_nonneg (pow_nonneg (mul_nonneg (Real.exp_pos _).le (gain_nonneg hL r)) _) (Nat.cast_nonneg _)
  · by_cases h : hits how U r = 0
    · simp [h]
    · exact div_le_div_of_nonneg_right (pow_le_pow_left₀ (mul_nonneg (Real.exp_pos _).le (gain_nonneg hL r)) (hr r h) _) (Nat.cast_nonneg _)

end Surpyval.NonparametricSlopes
