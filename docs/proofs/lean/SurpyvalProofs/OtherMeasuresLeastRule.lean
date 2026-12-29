import Mathlib

/-!
# Of several best answers, that with the least spread

`docs/proofs/other_measures.rst`, the proof of Theorem 32: the best answers for given ages are a closed and bounded set, so one of them has the least spread, and of those with that spread one the least place. As the ages change
this answer is a measurable function of them, which the page takes for granted. That is shown here for any sum `S z θ` of the ages `z` and the members `θ = (place, spread)`.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.OtherMeasuresLeastRule

variable {k : ℕ}

/-- A member with a rational place and spread. -/
def Rational (θ : ℝ × ℝ) : Prop := ∃ q : ℚ × ℚ, θ = ((q.1 : ℝ), (q.2 : ℝ))

/-- What is asked of the sum `S`, the members `A` and the ages `D`. -/
structure Chooses (S : (Fin k → ℝ) → ℝ × ℝ → ℝ) (A : Set (ℝ × ℝ)) (D : Set (Fin k → ℝ)) : Prop where
  some : A.Nonempty
  low : ∀ z θ, 0 ≤ S z θ
  cont : ∀ z ∈ D, ContinuousOn (S z) A
  meas : ∀ θ ∈ A, Measurable fun z => S z θ
  /-- every member has rational ones near it, with a place and a spread that are not larger -/
  dense : ∀ θ ∈ A, ∀ ε > 0, ∃ θ' ∈ A, Rational θ' ∧ θ'.1 ≤ θ.1 ∧ θ'.2 ≤ θ.2 ∧ dist θ' θ < ε
  /-- members whose sum goes to the lowest it can be go to a member, on a part of the sequence -/
  attain : ∀ z ∈ D, ∀ θ : ℕ → ℝ × ℝ, (∀ n, θ n ∈ A) → ∀ l, (∀ θ' ∈ A, l ≤ S z θ') → Tendsto (fun n => S z (θ n)) atTop (𝓝 l) → ∃ θ₀ ∈ A, ∃ φ : ℕ → ℕ, StrictMono φ ∧ Tendsto (θ ∘ φ) atTop (𝓝 θ₀)

variable {S : (Fin k → ℝ) → ℝ × ℝ → ℝ} {A : Set (ℝ × ℝ)} {D : Set (Fin k → ℝ)}

/-- A best answer for the ages `z`. -/
def BestAt (S : (Fin k → ℝ) → ℝ × ℝ → ℝ) (A : Set (ℝ × ℝ)) (z : Fin k → ℝ) (θ : ℝ × ℝ) : Prop := θ ∈ A ∧ ∀ θ' ∈ A, S z θ ≤ S z θ'

/-- The best answer with the least spread, and of those with that spread the one with the least place. -/
def LeastBest (S : (Fin k → ℝ) → ℝ × ℝ → ℝ) (A : Set (ℝ × ℝ)) (z : Fin k → ℝ) (θ : ℝ × ℝ) : Prop :=
  BestAt S A z θ ∧ ∀ θ', BestAt S A z θ' → θ.2 < θ'.2 ∨ θ.2 = θ'.2 ∧ θ.1 ≤ θ'.1

lemma LeastBest.only {z : Fin k → ℝ} {θ θ' : ℝ × ℝ} (h : LeastBest S A z θ) (h' : LeastBest S A z θ') : θ = θ' := by
  rcases h.2 _ h'.1 with a | a <;> rcases h'.2 _ h.1 with b | b
  · exact absurd a b.not_gt
  · exact absurd b.1.symm a.ne
  · exact absurd a.1.symm b.ne
  · exact Prod.ext (le_antisymm a.2 b.2) a.1

section
variable (h : Chooses S A D) {z : Fin k → ℝ}
include h

/-- **There is a best answer.** -/
theorem best_exists (hz : z ∈ D) : ∃ θ, BestAt S A z θ := by
  set l := sInf (S z '' A) with hl
  have bd : BddBelow (S z '' A) := ⟨0, by rintro _ ⟨θ, -, rfl⟩; exact h.low z θ⟩
  have ne : (S z '' A).Nonempty := h.some.image _
  have lo : ∀ θ' ∈ A, l ≤ S z θ' := fun θ' hθ => csInf_le bd ⟨θ', hθ, rfl⟩
  obtain ⟨v, -, lim, mem⟩ := exists_seq_tendsto_sInf ne bd
  choose θ hθ e using mem
  obtain ⟨θ₀, h0, φ, hφ, t⟩ := h.attain z hz θ hθ l lo (by simpa only [e] using lim)
  have t' : Tendsto (fun n => S z (θ (φ n))) atTop (𝓝 (S z θ₀)) :=
    ((h.cont z hz) θ₀ h0).tendsto.comp (tendsto_nhdsWithin_iff.2 ⟨t, .of_forall fun n => hθ _⟩)
  have eq := tendsto_nhds_unique t' ((by simpa only [e] using lim : Tendsto (fun n => S z (θ n)) atTop (𝓝 l)).comp hφ.tendsto_atTop)
  exact ⟨θ₀, h0, fun θ' hθ' => eq ▸ lo θ' hθ'⟩

/-- **The best answers are a closed and bounded set.** -/
theorem best_compact (hz : z ∈ D) : IsCompact {θ | BestAt S A z θ} := by
  obtain ⟨b, hb⟩ := best_exists h hz
  refine isCompact_iff_isSeqCompact.2 fun θ hθ => ?_
  have e : ∀ n, S z (θ n) = S z b := fun n => le_antisymm ((hθ n).2 b hb.1) (hb.2 _ (hθ n).1)
  obtain ⟨θ₀, h0, φ, hφ, t⟩ := h.attain z hz θ (fun n => (hθ n).1) (S z b) hb.2 (by simp only [e]; exact tendsto_const_nhds)
  have t' : Tendsto (fun n => S z (θ (φ n))) atTop (𝓝 (S z θ₀)) :=
    ((h.cont z hz) θ₀ h0).tendsto.comp (tendsto_nhdsWithin_iff.2 ⟨t, .of_forall fun n => (hθ _).1⟩)
  simp only [e] at t'
  have eq := tendsto_nhds_unique t' tendsto_const_nhds
  exact ⟨θ₀, ⟨h0, fun θ' hθ' => eq ▸ hb.2 θ' hθ'⟩, φ, hφ, t⟩

/-- **The rule picks one.** -/
theorem least_exists (hz : z ∈ D) : ∃ θ, LeastBest S A z θ := by
  have c := best_compact h hz
  obtain ⟨a, ha, la⟩ := c.exists_isMinOn (best_exists h hz) continuous_snd.continuousOn
  have c' : IsCompact ({θ | BestAt S A z θ} ∩ {θ | θ.2 = a.2}) := c.inter_right (isClosed_eq continuous_snd continuous_const)
  obtain ⟨b, hb, lb⟩ := c'.exists_isMinOn ⟨a, ha, rfl⟩ continuous_fst.continuousOn
  refine ⟨b, hb.1, fun θ' hθ' => ?_⟩
  have e : b.2 = a.2 := hb.2
  have le : a.2 ≤ θ'.2 := la hθ'
  rcases le.eq_or_lt with k | k
  · exact Or.inr ⟨e.trans k, lb ⟨hθ', k.symm⟩⟩
  · exact Or.inl (e ▸ k)

/-- A best answer in the corner `spread ≤ β` (and `place ≤ α`, if `a`) is seen from the rational members alone. -/
lemma corner_iff (hz : z ∈ D) (a : Prop) (α β : ℝ) : (∃ θ, BestAt S A z θ ∧ θ.2 ≤ β ∧ (a → θ.1 ≤ α)) ↔
    ∀ θ' ∈ {θ | θ ∈ A ∧ Rational θ}, ∀ N : ℕ, ∃ θ ∈ {θ | (θ ∈ A ∧ Rational θ) ∧ θ.2 ≤ β ∧ (a → θ.1 ≤ α)}, S z θ < S z θ' + 1 / ((N : ℝ) + 1) := by
  have near : ∀ θ ∈ A, ∀ ε > 0, ∃ θ' ∈ A, Rational θ' ∧ θ'.1 ≤ θ.1 ∧ θ'.2 ≤ θ.2 ∧ S z θ' < S z θ + ε := fun θ hθ ε hε => by
    obtain ⟨δ, hδ, c⟩ := Metric.continuousWithinAt_iff.1 (h.cont z hz θ hθ) ε hε
    obtain ⟨θ', h1, h2, h3, h4, h5⟩ := h.dense θ hθ δ hδ
    have := c h1 h5
    rw [Real.dist_eq, abs_lt] at this
    exact ⟨θ', h1, h2, h3, h4, by linarith [this.2]⟩
  constructor
  · rintro ⟨θ, hθ, hβ, hα⟩ θ' hθ' N
    obtain ⟨r, h1, h2, h3, h4, h5⟩ := near θ hθ.1 (1 / ((N:ℝ) + 1)) (by positivity)
    exact ⟨r, ⟨⟨h1, h2⟩, h4.trans hβ, fun k => h3.trans (hα k)⟩, h5.trans_le (by linarith [hθ.2 θ' hθ'.1])⟩
  · intro H
    obtain ⟨b, hb⟩ := best_exists h hz
    have : ∀ N : ℕ, ∃ θ, (θ ∈ A ∧ θ.2 ≤ β ∧ (a → θ.1 ≤ α)) ∧ S z θ < S z b + 2 * (1 / ((N:ℝ) + 1)) := fun N => by
      obtain ⟨r, h1, h2, -, -, h5⟩ := near b hb.1 (1 / ((N:ℝ) + 1)) (by positivity)
      obtain ⟨θ, hθ, lt⟩ := H r ⟨h1, h2⟩ N
      exact ⟨θ, ⟨hθ.1.1, hθ.2⟩, by linarith⟩
    choose θ hθ lt using this
    have lim : Tendsto (fun N => S z (θ N)) atTop (𝓝 (S z b)) := by
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds ?_ (fun N => hb.2 _ (hθ N).1) fun N => (lt N).le
      simpa using (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).const_mul 2 |>.const_add (S z b)
    obtain ⟨θ₀, h0, φ, hφ, t⟩ := h.attain z hz θ (fun n => (hθ n).1) _ hb.2 lim
    have t' : Tendsto (fun n => S z (θ (φ n))) atTop (𝓝 (S z θ₀)) :=
      ((h.cont z hz) θ₀ h0).tendsto.comp (tendsto_nhdsWithin_iff.2 ⟨t, .of_forall fun n => (hθ _).1⟩)
    have eq := tendsto_nhds_unique t' (lim.comp hφ.tendsto_atTop)
    exact ⟨θ₀, ⟨h0, fun θ' hθ' => eq ▸ hb.2 θ' hθ'⟩, le_of_tendsto' (continuous_snd.continuousAt.tendsto.comp t) fun n => (hθ _).2.1,
      fun k => le_of_tendsto' (continuous_fst.continuousAt.tendsto.comp t) fun n => (hθ _).2.2 k⟩

omit h in
lemma rational_countable (P : ℝ × ℝ → Prop) : {θ | Rational θ ∧ P θ}.Countable :=
  (countable_range fun q : ℚ × ℚ => ((q.1 : ℝ), (q.2 : ℝ))).mono fun θ (hθ : Rational θ ∧ P θ) => by obtain ⟨q, e⟩ := hθ.1; exact ⟨q, e.symm⟩

lemma corner_meas (hD : MeasurableSet D) (a : Prop) (α β : ℝ) : MeasurableSet {z ∈ D | ∃ θ, BestAt S A z θ ∧ θ.2 ≤ β ∧ (a → θ.1 ≤ α)} := by
  have c1 : {θ | θ ∈ A ∧ Rational θ}.Countable := (rational_countable fun θ => θ ∈ A).mono fun θ (hθ : θ ∈ A ∧ Rational θ) => (⟨hθ.2, hθ.1⟩ : Rational θ ∧ θ ∈ A)
  have c2 : {θ | (θ ∈ A ∧ Rational θ) ∧ θ.2 ≤ β ∧ (a → θ.1 ≤ α)}.Countable := c1.mono fun θ hθ => hθ.1
  have e : {z ∈ D | ∃ θ, BestAt S A z θ ∧ θ.2 ≤ β ∧ (a → θ.1 ≤ α)} = D ∩ ⋂ θ' ∈ {θ | θ ∈ A ∧ Rational θ}, ⋂ N : ℕ, ⋃ θ ∈ {θ | (θ ∈ A ∧ Rational θ) ∧ θ.2 ≤ β ∧ (a → θ.1 ≤ α)}, {z | S z θ < S z θ' + 1 / ((N : ℝ) + 1)} := by
    ext z
    simp only [mem_inter_iff, mem_iInter, mem_iUnion, mem_ofPred_eq]
    refine and_congr_right fun hz => (corner_iff h hz a α β).trans ?_
    simp only [mem_ofPred_eq, exists_prop]
  rw [e]
  exact hD.inter (.biInter c1 fun θ' h' => .iInter fun N => .biUnion c2 fun θ hθ => measurableSet_lt (h.meas θ hθ.1.1) ((h.meas θ' h'.1).add_const _))

end

/-! ## The answer as a function of the ages -/

open Classical in
/-- The answer that the rule picks, as (place, spread). -/
noncomputable def pick (S : (Fin k → ℝ) → ℝ × ℝ → ℝ) (A : Set (ℝ × ℝ)) (z : Fin k → ℝ) : ℝ × ℝ := if h : ∃ θ, LeastBest S A z θ then h.choose else (0, 1)

lemma pick_spec (h : Chooses S A D) {z : Fin k → ℝ} (hz : z ∈ D) : LeastBest S A z (pick S A z) := by
  have e := least_exists h hz
  unfold pick; rw [dite_eq_left e]; exact e.choose_spec

lemma pick_eq {z : Fin k → ℝ} {θ : ℝ × ℝ} (h : LeastBest S A z θ) : pick S A z = θ := by
  have e : ∃ θ, LeastBest S A z θ := ⟨θ, h⟩
  unfold pick; rw [dite_eq_left e]; exact e.choose_spec.only h

lemma meas_of_levels (hD : MeasurableSet D) {f : (Fin k → ℝ) → ℝ} (h : ∀ β, MeasurableSet {z ∈ D | f z ≤ β}) : Measurable (D.indicator f) := by
  refine measurable_of_Iic fun β => ?_
  have : D.indicator f ⁻¹' Iic β = {z ∈ D | f z ≤ β} ∪ (Dᶜ ∩ {_z | 0 ≤ β}) := by
    ext z; by_cases k : z ∈ D <;> simp [k]
  rw [this]; exact (h β).union (hD.compl.inter (MeasurableSet.const _))

/-- **The spread and the place of the answer are measurable functions of the ages.** -/
theorem pick_meas (h : Chooses S A D) (hD : MeasurableSet D) : (Measurable (D.indicator fun z => (pick S A z).2)) ∧ Measurable (D.indicator fun z => (pick S A z).1) := by
  have spread : ∀ z ∈ D, ∀ β, (pick S A z).2 ≤ β ↔ ∃ θ, BestAt S A z θ ∧ θ.2 ≤ β ∧ (False → θ.1 ≤ 0) := fun z hz β => by
    have p := pick_spec h hz
    refine ⟨fun k => ⟨_, p.1, k, False.elim⟩, ?_⟩
    rintro ⟨θ, hθ, le, -⟩
    rcases p.2 θ hθ with k | k
    · exact k.le.trans le
    · exact k.1.le.trans le
  have m1 : ∀ β, MeasurableSet {z ∈ D | (pick S A z).2 ≤ β} := fun β => by
    have : {z ∈ D | (pick S A z).2 ≤ β} = {z ∈ D | ∃ θ, BestAt S A z θ ∧ θ.2 ≤ β ∧ (False → θ.1 ≤ 0)} := by
      ext z; exact and_congr_right fun hz => spread z hz β
    rw [this]; exact corner_meas h hD _ _ _
  refine ⟨meas_of_levels hD m1, meas_of_levels hD fun α => ?_⟩
  have : {z ∈ D | (pick S A z).1 ≤ α} = D ∩ ⋂ β : ℚ, {z ∈ D | (pick S A z).2 ≤ β}ᶜ ∪ {z ∈ D | ∃ θ, BestAt S A z θ ∧ θ.2 ≤ β ∧ (True → θ.1 ≤ α)} := by
    ext z
    simp only [mem_inter_iff, mem_iInter, mem_union, mem_compl_iff, mem_ofPred_eq, true_imp_iff]
    refine and_congr_right fun hz => ?_
    have p := pick_spec h hz
    constructor
    · intro le β
      by_cases k : (pick S A z).2 ≤ β
      · exact Or.inr ⟨hz, _, p.1, k, le⟩
      · exact Or.inl fun e => k e.2
    · intro H
      -- best answers with a place of at most `α`, and spreads that go down to the least
      have : ∀ N : ℕ, ∃ θ, BestAt S A z θ ∧ θ.2 ≤ (pick S A z).2 + 1 / ((N:ℝ) + 1) ∧ θ.1 ≤ α := fun N => by
        obtain ⟨β, h1, h2⟩ := exists_rat_btwn (show (pick S A z).2 < (pick S A z).2 + 1 / ((N:ℝ) + 1) by linarith [show (0:ℝ) < 1 / ((N:ℝ) + 1) by positivity])
        rcases H β with k | ⟨-, θ, a, b, c⟩
        · exact absurd ⟨hz, h1.le⟩ k
        · exact ⟨θ, a, b.trans h2.le, c⟩
      choose θ a b c using this
      obtain ⟨θ₀, h0, φ, hφ, t⟩ := (best_compact h hz).isSeqCompact a
      have s1 : θ₀.2 ≤ (pick S A z).2 := by
        have r := ((tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).const_add (pick S A z).2).comp hφ.tendsto_atTop
        rw [add_zero] at r
        exact le_of_tendsto_of_tendsto' (continuous_snd.continuousAt.tendsto.comp t) r fun n => b _
      have s2 : θ₀.1 ≤ α := le_of_tendsto' (continuous_fst.continuousAt.tendsto.comp t) fun n => c _
      rcases p.2 _ h0 with k | k
      · exact absurd k s1.not_gt
      · exact k.2.trans s2
  rw [this]
  exact hD.inter (.iInter fun β => (m1 β).compl.union (corner_meas h hD _ _ _))

end Surpyval.OtherMeasuresLeastRule

#print axioms Surpyval.OtherMeasuresLeastRule.best_compact
#print axioms Surpyval.OtherMeasuresLeastRule.least_exists
#print axioms Surpyval.OtherMeasuresLeastRule.pick_meas
