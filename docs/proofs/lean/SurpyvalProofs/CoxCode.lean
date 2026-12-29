import SurpyvalProofs.CoxRows

/-!
# What the code asks

`docs/proofs/cox.rst`, "What the code asks, line by line": that the conditions of the code are those of Theorem 2, that it is
enough to ask them of the columns that are kept, and that the information at any place tells the level directions.
-/

open Real Set Filter Topology Matrix
open Surpyval.CoxHill Surpyval.CoxLogSum Surpyval.CoxEvents Surpyval.CoxExact Surpyval.CoxRows

namespace Surpyval.CoxCode

variable {ι κ : Type*} [DecidableEq ι] {p : ℕ}

/-- The code's "strict" at an event: some survivor is below the highest death, which is below some death. -/
def StrictAt (e : Event ι) (v : ι → ℝ) : Prop := ∃ i ∈ e.S, ∃ j ∈ e.D, v i < v j

/-- "Where the conditions hold that is `not level`", for every way of ties. -/
theorem code_strict (ties : Ties) {e : Event ι} {v : ι → ℝ} (h : NeverFallsAt ties e v) : StrictAt e v ↔ ¬LevelAt ties e v := by
  have one : ∀ hle : ∀ i ∈ e.D, ∀ j ∈ e.S, v j ≤ v i, StrictAt e v → ¬∀ i ∈ e.R, ∀ j ∈ e.R, v i = v j := by
    rintro - ⟨i, hi, j, hj, hlt⟩ hl
    exact absurd (hl i (e.S_sub hi) j (e.D_sub hj)) hlt.ne
  obtain ⟨a, ha⟩ := e.some
  -- if no survivor is below a death, all have the number of any death, once the deaths have one number
  have two : (∀ i ∈ e.D, ∀ j ∈ e.D, v i = v j) → (∀ i ∈ e.D, ∀ j ∈ e.S, v j ≤ v i) → ¬StrictAt e v →
      ∀ i ∈ e.R, ∀ j ∈ e.R, v i = v j := by
    intro hD hle hs
    have h1 : ∀ k ∈ e.R, v k = v a := fun k hk => by
      rcases Finset.mem_union.mp hk with hk | hk
      · exact hD k hk a ha
      · exact le_antisymm (hle a ha k hk) (not_lt.mp fun h2 => hs ⟨k, hk, a, ha, h2⟩)
    exact fun i hi j hj => (h1 i hi).trans (h1 j hj).symm
  have three : (∀ i ∈ e.D, ∀ j ∈ e.S, v j ≤ v i) → (StrictAt e v ↔ ¬(e.S = ∅ ∨ ∀ i ∈ e.R, ∀ j ∈ e.R, v i = v j)) := by
    intro hle
    constructor
    · intro hs
      rintro (h1 | h1)
      · obtain ⟨i, hi, -⟩ := hs; rw [h1] at hi; simp at hi
      · exact one hle hs h1
    · intro hn
      by_contra hs
      refine hn (or_iff_not_imp_left.mpr fun h1 => ?_)
      obtain ⟨b, hb⟩ := Finset.nonempty_of_ne_empty h1
      refine two (fun i hi j hj => ?_) hle hs
      have h2 : ∀ k ∈ e.D, v k = v b := fun k hk => le_antisymm (not_lt.mp fun h3 => hs ⟨b, hb, k, hk, h3⟩) (hle k hk b hb)
      exact (h2 i hi).trans (h2 j hj).symm
  cases ties
  · exact ⟨one h.2, fun hn => by by_contra hs; exact hn (two h.1 h.2 hs)⟩
  · exact ⟨one h.2, fun hn => by by_contra hs; exact hn (two h.1 h.2 hs)⟩
  · exact three h
  · exact three h

/-- "With no survivor at all, no run-off is found, and there is none." -/
theorem code_no_survivor (ties : Ties) {e : κ → Event ι} (h : ∀ k, (e k).S = ∅) (z : ι → Fin p → ℝ) {d : Fin p → ℝ}
    (hd : NeverFalls ties e z d) : Level ties e z d := fun k => by
  by_contra hn
  obtain ⟨i, hi, -⟩ := (code_strict ties (hd k)).mpr hn
  rw [h k] at hi; simp at hi

/-- "`N + L = N`" -/
lemma never_add {ties : Ties} {e : κ → Event ι} {z : ι → Fin p → ℝ} {d l : Fin p → ℝ} (hd : NeverFalls ties e z d)
    (hl : Level ties e z l) : NeverFalls ties e z (d + l) := fun k => by
  have h1 := hd k
  have h2 := hl k
  have key : (∀ i ∈ (e k).R, ∀ j ∈ (e k).R, z i ⬝ᵥ l = z j ⬝ᵥ l) → ∀ i ∈ (e k).R, ∀ j ∈ (e k).R,
      (z i ⬝ᵥ d ≤ z j ⬝ᵥ d → z i ⬝ᵥ (d + l) ≤ z j ⬝ᵥ (d + l)) := fun h i hi j hj hle => by
    rw [dotProduct_add, dotProduct_add, h i hi j hj]; linarith
  have a1 : (∀ i ∈ (e k).D, ∀ j ∈ (e k).S, z j ⬝ᵥ d ≤ z i ⬝ᵥ d) →
      ((e k).S = ∅ ∨ ∀ i ∈ (e k).R, ∀ j ∈ (e k).R, z i ⬝ᵥ l = z j ⬝ᵥ l) →
      ∀ i ∈ (e k).D, ∀ j ∈ (e k).S, z j ⬝ᵥ (d + l) ≤ z i ⬝ᵥ (d + l) := by
    rintro h3 (h4 | h4) i hi j hj
    · rw [h4] at hj; simp at hj
    · exact key h4 j ((e k).S_sub hj) i ((e k).D_sub hi) (h3 i hi j hj)
  cases ties
  · exact ⟨fun i hi j hj => le_antisymm (key h2 i ((e k).D_sub hi) j ((e k).D_sub hj) (h1.1 i hi j hj).le)
      (key h2 j ((e k).D_sub hj) i ((e k).D_sub hi) (h1.1 i hi j hj).ge), a1 h1.2 (Or.inr h2)⟩
  · exact ⟨fun i hi j hj => le_antisymm (key h2 i ((e k).D_sub hi) j ((e k).D_sub hj) (h1.1 i hi j hj).le)
      (key h2 j ((e k).D_sub hj) i ((e k).D_sub hi) (h1.1 i hi j hj).ge), a1 h1.2 (Or.inr h2)⟩
  · exact a1 h1 h2
  · exact a1 h1 h2

/-- "The columns kept and `L` together span the space ... So asking `N = L` of the kept columns alone ... is asking it of all."
`W` holds the directions that move kept columns only. -/
theorem code_columns_kept (ties : Ties) (e : κ → Event ι) (z : ι → Fin p → ℝ) {W : Submodule ℝ (Fin p → ℝ)}
    (hW : ∀ d, ∃ w ∈ W, Level ties e z (d - w)) :
    (∀ d ∈ W, NeverFalls ties e z d → Level ties e z d) ↔ ∀ d, NeverFalls ties e z d → Level ties e z d := by
  refine ⟨fun h d hd => ?_, fun h d _ => h d⟩
  obtain ⟨⟨L, hL⟩, -⟩ := cox_level_space ties e z
  obtain ⟨w, hw, hl⟩ := hW d
  have h1 : NeverFalls ties e z w := by
    have h2 : Level ties e z (w - d) := by
      rw [← hL] at hl ⊢; rw [← neg_sub]; exact L.neg_mem hl
    have := never_add hd h2
    rwa [add_sub_cancel] at this
  have h3 := h w hw h1
  rw [← hL] at hl h3 ⊢
  have := L.add_mem hl h3
  rwa [sub_add_cancel] at this

/-- "The information at 0, which by Theorem 1 is level in the same directions as at any other `β`": at every place the second
derivative of the log partial likelihood along `d` is 0 exactly if `d` is level, and is below 0 if not. -/
theorem code_information {σ : Type*} [Fintype ι] {r : Rows ι σ p} (ties : Ties) {w : ι → ℝ} (hw : ∀ i, 0 < w i) (b d : Fin p → ℝ) :
    ∃ f1 : ℝ → ℝ, ∃ s ≤ 0, (∀ t : ℝ, HasDerivAt (fun t : ℝ => r.logLik ties w (b + t • d)) (f1 t) t) ∧ HasDerivAt f1 s 0 ∧
      (s = 0 ↔ Level ties r.event r.z d) := by
  have h := Rows.is_term (r := r) ties hw
  by_cases hd : d ∈ ⨅ g, levelSpace ties r.z (r.event g)
  · refine ⟨fun _ => 0, 0, le_rfl, fun t => ?_, hasDerivAt_const _ _, iff_of_true rfl (level_iff.mp hd)⟩
    simp only [h.stays_line hd]; exact hasDerivAt_const _ _
  · obtain ⟨f1, f2, hf⟩ := h.bends d hd b
    exact ⟨f1, f2 0, (hf 0).2.2.le, fun t => (hf t).1, (hf 0).2.1,
      iff_of_false (hf 0).2.2.ne fun h1 => hd (level_iff.mpr h1)⟩

end Surpyval.CoxCode

#print axioms Surpyval.CoxCode.code_strict
#print axioms Surpyval.CoxCode.code_no_survivor
#print axioms Surpyval.CoxCode.code_columns_kept
#print axioms Surpyval.CoxCode.code_information
