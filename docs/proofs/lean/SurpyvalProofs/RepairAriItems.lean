import SurpyvalProofs.RepairAriBest

/-!
# Imperfect repair: ARI, of items (`docs/proofs/repair.rst`, Theorem 12)

`ariRows m I` are the rows of the items `I` (as in `RepairRows`) for the memory `m` (`none` for all failures): the ages are the sums of the
gaps, and the failures before a row are the ends of the rows before it.
-/

open Finset Real

namespace Surpyval.RepairAriItems

open RepairRows RepairAges RepairAri RepairAriBest

variable {κ : Type*} {p : ℕ}

/-- The age at the start of row `j`: the time of the `j`-th failure. -/
def startAge (g : List ℝ) (j : ℕ) : ℝ := (g.take j).sum

lemma startAge_succ {g : List ℝ} {j : ℕ} (hj : j < g.length) : startAge g (j + 1) = startAge g j + g[j] := by
  rw [startAge, startAge, List.take_add_one, List.getElem?_eq_getElem hj, List.sum_append]; simp

lemma startAge_mono {g : List ℝ} (hg : ∀ x ∈ g, 0 ≤ x) : Monotone (startAge g) := by
  refine monotone_nat_of_le_succ fun j => ?_
  rcases lt_or_ge j g.length with h | h
  · rw [startAge_succ h]; exact le_add_of_nonneg_right (hg _ (List.getElem_mem _))
  · rw [startAge, startAge, List.take_of_length_le h, List.take_of_length_le (by omega)]

lemma startAge_one {g : List ℝ} (hne : g ≠ []) : startAge g 1 = g.head hne := by
  cases g with
  | nil => exact absurd rfl hne
  | cons x g => simp [startAge]

/-- An item has a last row of a length above 0, and it ends at the item's last age. -/
lemma exists_last {I : Item p} (hI : I.Legal) : ∃ j : Fin I.gaps.length, 0 < I.gaps[j] ∧ startAge I.gaps (j + 1) = startAge I.gaps I.gaps.length := by
  classical
  have hl := List.length_pos_iff.2 hI.nonempty
  have hne : ({j : Fin I.gaps.length | 0 < I.gaps[j]} : Finset (Fin I.gaps.length)).Nonempty := ⟨⟨0, hl⟩, by
    have := hI.first
    rw [List.head_eq_getElem] at this
    simpa using this⟩
  obtain ⟨j, hj, hmax⟩ := exists_max_image _ (fun j : Fin I.gaps.length => (j : ℕ)) hne
  refine ⟨j, (mem_filter.1 hj).2, ?_⟩
  -- nothing is added after it
  have key : ∀ k, (j : ℕ) + 1 + k ≤ I.gaps.length → startAge I.gaps (j + 1 + k) = startAge I.gaps (j + 1) := fun k => by
    induction k with
    | zero => intro _; rfl
    | succ k ih =>
      intro hk
      have hlt : (j : ℕ) + 1 + k < I.gaps.length := by omega
      have h0 : I.gaps[(j : ℕ) + 1 + k] = 0 := by
        by_contra h1
        have h2 := lt_of_le_of_ne (hI.nonneg _ (List.getElem_mem hlt)) (Ne.symm h1)
        have := hmax ⟨(j : ℕ) + 1 + k, hlt⟩ (mem_filter.2 ⟨mem_univ _, h2⟩)
        simp only at this
        omega
      rw [← add_assoc, startAge_succ hlt, h0, add_zero, ih (by omega)]
  have := key (I.gaps.length - (j + 1)) (by have := j.2; omega)
  rw [show (j : ℕ) + 1 + (I.gaps.length - (j + 1)) = I.gaps.length by have := j.2; omega] at this
  exact this.symm

open Classical in
/-- The rows of the items for ARI with the memory `m`. -/
noncomputable def ariRows (m : Option ℕ) (I : κ → Item p) : RepairAri.Rows (Σ i, Fin (I i).gaps.length) p where
  lo r := startAge (I r.1).gaps r.2
  hi r := startAge (I r.1).gaps (r.2 + 1)
  hist r := (List.range (reach m r.2)).map fun k => startAge (I r.1).gaps (r.2 - k)
  fail r := !((I r.1).running && r.2.1 + 1 == (I r.1).gaps.length)
  z r := (I r.1).z
  first r := ⟨r.1, 0, (Nat.zero_le _).trans_lt r.2.2⟩
  last r := ⟨r.1, if h : (I r.1).Legal then (exists_last h).choose else r.2⟩

lemma ariRows_legal {m : Option ℕ} {I : κ → Item p} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length)
    (hz : ∀ θ : ℝ × (Fin p → ℝ), (∀ i, θ.1 + (I i).z ⬝ᵥ θ.2 = 0) → θ = 0) : (ariRows m I).Legal := by
  have len : ∀ i, 0 < (I i).gaps.length := fun i => List.length_pos_iff.2 (hI i).nonempty
  have mono : ∀ i, Monotone (startAge (I i).gaps) := fun i => startAge_mono (hI i).nonneg
  have zero : ∀ i, startAge (I i).gaps 0 = 0 := fun i => by simp [startAge]
  have pos : ∀ i j, 0 < j → 0 < startAge (I i).gaps j := fun i j hj => by
    have h1 := mono i (show 1 ≤ j from hj)
    rw [startAge_one (hI i).nonempty] at h1
    exact (hI i).first.trans_le h1
  have last : ∀ r : Σ i, Fin (I i).gaps.length, 0 < (I r.1).gaps[(exists_last (hI r.1)).choose] ∧
      startAge (I r.1).gaps ((exists_last (hI r.1)).choose + 1) = startAge (I r.1).gaps (I r.1).gaps.length := fun r =>
    (exists_last (hI r.1)).choose_spec
  refine ⟨fun r => ?_, fun r => mono _ (Nat.le_succ _), fun r => ⟨zero r.1, pos r.1 _ one_pos, ?_⟩, fun r => ?_, fun r t ht => ?_, fun r => ?_,
    fun r => ?_, fun r => ⟨rfl, rfl⟩, ?_, fun θ hθ => hz θ fun i => hθ ⟨i, 0, len i⟩⟩
  · show 0 ≤ startAge _ _
    rw [← zero r.1]; exact mono _ (Nat.zero_le _)
  · show (List.range (reach m 0)).map _ = []
    have : reach m 0 = 0 := by cases m <;> simp [reach]
    rw [this]; rfl
  · rcases Nat.eq_zero_or_pos (r.2 : ℕ) with e | e
    · left
      obtain ⟨i, j⟩ := r
      simp only [ariRows]
      congr 1
      exact Fin.ext e.symm
    · exact Or.inr (pos _ _ e)
  · simp only [ariRows, List.mem_map, List.mem_range] at ht
    obtain ⟨k, hk, rfl⟩ := ht
    have h1 : reach m r.2 ≤ r.2 := by cases m <;> simp [reach]
    exact ⟨pos _ _ (by omega), mono _ (Nat.sub_le _ _)⟩
  · have h1 := (last r).1
    simp only [ariRows, dite_eq_left (hI r.1)]
    rw [startAge_succ (exists_last (hI r.1)).choose.2]
    exact lt_add_of_pos_right _ h1
  · simp only [ariRows, dite_eq_left (hI r.1)]
    rw [(last r).2]
    exact mono _ r.2.2
  · obtain ⟨i, hi⟩ := hf
    refine ⟨⟨i, 0, len i⟩, ?_⟩
    simp only [ariRows, Bool.not_eq_true', Bool.and_eq_false_iff, beq_eq_false_iff_ne]
    rcases hi with hi | hi
    · exact Or.inl hi
    · right; omega

variable [Fintype κ]

/-- **Theorem 12** of repair.rst: of items under ARI with any memory and any covariates, for a power law and for Cox-Lewis. -/
theorem repair_ari {B : Base} {m : Option ℕ} {I : κ → Item p} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length)
    (hz : ∀ θ : ℝ × (Fin p → ℝ), (∀ i, θ.1 + (I i).z ⬝ᵥ θ.2 = 0) → θ = 0) :
    (ariRows m I).HasBest B B.shapes ↔ ¬(ariRows m I).Separates ∧ ¬(ariRows m I).AllLast B :=
  repair_ari_best (ariRows_legal hI hf hz)

/-- **Theorem 12** of repair.rst, "without covariates 2 says: not every failure is at the last age that anyone was watched to". -/
theorem repair_ari_plain {B : Base} {m : Option ℕ} {I : κ → Item 0} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length) :
    (ariRows m I).HasBest B B.shapes ↔ ¬∀ r, (ariRows m I).fail r = true → ∀ r', (ariRows m I).hi r' ≤ (ariRows m I).hi r := by
  have hz : ∀ θ : ℝ × (Fin 0 → ℝ), (∀ i, θ.1 + (I i).z ⬝ᵥ θ.2 = 0) → θ = 0 := fun θ h => by
    obtain ⟨i, -⟩ := hf
    have := h i
    simp only [Matrix.dotProduct_of_isEmpty, add_zero] at this
    exact Prod.ext this (Subsingleton.elim _ _)
  have L := ariRows_legal (m := m) hI hf hz
  set S := ariRows m I
  have η : ∀ θ r, S.eta θ r = θ.1 := fun θ r => by simp [RepairAri.Rows.eta]
  have scale_iff : ∀ s t : ℝ, 0 < s → 0 < t → (B.scale s ≤ B.scale t ↔ s ≤ t) := fun s t hs ht => by
    cases B
    · exact log_le_log_iff hs ht
    · exact Iff.rfl
  rw [repair_ari hI hf hz]
  have nosep : ¬S.Separates := fun ⟨θ, h0, _, r, hr⟩ => by
    obtain ⟨r₀, hr₀⟩ := L.some_fail
    have := h0 r₀ hr₀
    rw [η] at this hr
    exact absurd hr (by rw [this]; exact lt_irrefl _)
  rw [and_iff_right nosep, not_iff_not]
  constructor
  · rintro ⟨h1, θ, h2, h3⟩ r hr r'
    have h4 := h2 r hr
    have h5 := h3 r'
    rw [η] at h4 h5
    rw [← h4, scale_iff _ _ (L.hi_pos _) (L.hi_pos _), ← h1 r hr] at h5
    exact (L.last_hi r').trans h5
  · intro h1
    obtain ⟨r₀, hr₀⟩ := L.some_fail
    have h2 : ∀ r, S.fail r = true → S.hi r = S.hi (S.last r) := fun r hr => le_antisymm (L.last_hi r) (h1 r hr _)
    refine ⟨h2, (B.scale (S.hi r₀), 0), fun r hr => ?_, fun r => ?_⟩
    · rw [η, ← h2 r hr, le_antisymm (h1 r₀ hr₀ r) (h1 r hr r₀)]
    · rw [η, scale_iff _ _ (L.hi_pos _) (L.hi_pos _)]; exact h1 r₀ hr₀ _

#print axioms repair_ari
#print axioms repair_ari_plain

end Surpyval.RepairAriItems
