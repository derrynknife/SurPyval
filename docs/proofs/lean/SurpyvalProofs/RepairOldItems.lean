import SurpyvalProofs.RepairOld

/-!
# Imperfect repair: a very old item, of items (`docs/proofs/repair.rst`, Theorem 17)
-/

open Finset Real Filter Topology

namespace Surpyval.RepairOldItems

open RepairAges RepairRows Rows RepairKijima RepairPeaks RepairLives RepairOld

variable {κ : Type*} [Fintype κ]

/-- `d` of the page at row `j`: 1 for Kijima I and `j` for Kijima II, `j ≥ 1`. -/
lemma power_kijima (n : ℕ) : Repair.kijimaI.power (n + 1) = 1 ∧ Repair.kijimaII.power (n + 1) = n + 1 := by simp [Repair.power]

/-- **Theorem 17 (a)** of repair.rst, a LogNormal life: of items under Kijima I or II, without covariates: every first gap that ended in a failure is
`x₁`, no first gap is longer, and half the number of these failures is above the sum of `d - 1` over the later ones: the likelihood has no upper limit. -/
theorem repair_old_logNormal {R : Repair} (hR : R = .kijimaI ∨ R = .kijimaII) {I : κ → Item 0} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length) {x₁ : ℝ} (hx : 0 < x₁)
    (h1 : ∀ r, (ofItems R I).d r = 0 → (ofItems R I).fail r = true → (ofItems R I).x r = x₁) (h2 : ∀ r, (ofItems R I).d r = 0 → (ofItems R I).x r ≤ x₁)
    (hg : ∑ r with (ofItems R I).fail r = true ∧ 0 < (ofItems R I).d r, (((ofItems R I).d r : ℝ) - 1) <
      1 / 2 * #{r | (ofItems R I).fail r = true ∧ (ofItems R I).d r = 0}) :
    Tendsto (fun q => lifeLik (ofItems R I) (logDens phi (log x₁) (sig q)) (logPass Phi (log x₁) (sig q)) q) atTop atTop :=
  old_no_ceiling (ofItems_legal (by rcases hR with rfl | rfl <;> trivial) hI hf (rank_plain hf)) h1 h2 hg (way_logNormal hx)

/-- **Theorem 17 (a)** of repair.rst, a LogLogistic life: the same where the number of these failures is above the sum. -/
theorem repair_old_logLogistic {R : Repair} (hR : R = .kijimaI ∨ R = .kijimaII) {I : κ → Item 0} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length) {x₁ : ℝ} (hx : 0 < x₁)
    (h1 : ∀ r, (ofItems R I).d r = 0 → (ofItems R I).fail r = true → (ofItems R I).x r = x₁) (h2 : ∀ r, (ofItems R I).d r = 0 → (ofItems R I).x r ≤ x₁)
    (hg : ∑ r with (ofItems R I).fail r = true ∧ 0 < (ofItems R I).d r, (((ofItems R I).d r : ℝ) - 1) <
      1 * #{r | (ofItems R I).fail r = true ∧ (ofItems R I).d r = 0}) :
    Tendsto (fun q => lifeLik (ofItems R I) (logDens lam (log x₁) (1 / q)) (logPass Lam (log x₁) (1 / q)) q) atTop atTop :=
  old_no_ceiling (ofItems_legal (by rcases hR with rfl | rfl <;> trivial) hI hf (rank_plain hf)) h1 h2 hg (way_logLogistic hx)

/-- **Theorem 17 (a)** of repair.rst, "with one item, that failed at least once, there is never a best answer, whatever the data": Kijima I. -/
theorem repair_old_one_item {I : Unit → Item 0} (hI : ∀ i, (I i).Legal) (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length) :
    ∃ x₁ > 0, Tendsto (fun q => lifeLik (ofItems .kijimaI I) (logDens phi (log x₁) (sig q)) (logPass Phi (log x₁) (sig q)) q) atTop atTop ∧
      Tendsto (fun q => lifeLik (ofItems .kijimaI I) (logDens lam (log x₁) (1 / q)) (logPass Lam (log x₁) (1 / q)) q) atTop atTop := by
  have L := ofItems_legal (R := .kijimaI) trivial hI hf (rank_plain hf)
  obtain ⟨s, hs⟩ := L.some_fail
  set r₀ := (ofItems .kijimaI I).first s
  have only : ∀ r, (ofItems .kijimaI I).d r = 0 → r = r₀ := fun r hr => by rw [← (L.start r hr).1]; rfl
  have h1 : ∀ r, (ofItems .kijimaI I).d r = 0 → (ofItems .kijimaI I).x r = (ofItems .kijimaI I).x r₀ := fun r hr => by rw [only r hr]
  have h0 : ∑ r with (ofItems .kijimaI I).fail r = true ∧ 0 < (ofItems .kijimaI I).d r, (((ofItems .kijimaI I).d r : ℝ) - 1) = 0 :=
    sum_eq_zero fun r hr => by
      have h2 := (mem_filter.1 hr).2.2
      have h3 : (ofItems .kijimaI I).d r ≤ 1 := power_le_one (Or.inl rfl) _
      rw [show (ofItems .kijimaI I).d r = 1 by omega]; simp
  have hn : (0 : ℝ) < #{r | (ofItems .kijimaI I).fail r = true ∧ (ofItems .kijimaI I).d r = 0} := by
    exact_mod_cast card_pos.2 ⟨r₀, by simp only [mem_filter, mem_univ, true_and]; exact ⟨L.fails s hs, L.first_new s⟩⟩
  exact ⟨_, L.first_pos s, repair_old_logNormal (Or.inl rfl) hI hf (L.first_pos s) (fun r hr _ => h1 r hr) (fun r hr => (h1 r hr).le)
    (by rw [h0]; positivity), repair_old_logLogistic (Or.inl rfl) hI hf (L.first_pos s) (fun r hr _ => h1 r hr) (fun r hr => (h1 r hr).le)
    (by rw [h0]; positivity)⟩

/-- **Theorem 17 (b)** of repair.rst: of items under Kijima I or II, without covariates, none of which failed twice: with a LogNormal or a LogLogistic
life no parameters are the best. -/
theorem repair_old_none {R : Repair} (hR : R = .kijimaI ∨ R = .kijimaII) {I : κ → Item 0} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length) (h2 : ¬Twice (ofItems R I)) (h3 : ∃ i, 1 < (I i).gaps.length)
    {q μ σ : ℝ} (hq : 0 ≤ q) (hσ : 0 < σ) :
    (∃ q', q ≤ q' ∧ lifeLik (ofItems R I) (logDens phi μ σ) (logPass Phi μ σ) q < lifeLik (ofItems R I) (logDens phi μ σ) (logPass Phi μ σ) q') ∧
      ∃ q', q ≤ q' ∧ lifeLik (ofItems R I) (logDens lam μ σ) (logPass Lam μ σ) q < lifeLik (ofItems R I) (logDens lam μ σ) (logPass Lam μ σ) q' := by
  have hL : R.Legal := by rcases hR with rfl | rfl <;> trivial
  have L := ofItems_legal hL hI hf (rank_plain hf)
  obtain ⟨i, hi⟩ := h3
  have h4 : ∃ r, 0 < (ofItems R I).d r := ⟨⟨i, 1, hi⟩, R.power_pos hL one_pos⟩
  exact ⟨older_is_likelier (f := logDens phi μ σ) (s := logPass Phi μ σ) L h2 h4 (ite_eq_left le_rfl) (fun t ht => logPass_facts law_normal μ hσ ht) (logPass_continuous law_normal μ hσ)
      (logNormal_tires μ hσ) hq,
    older_is_likelier (f := logDens lam μ σ) (s := logPass Lam μ σ) L h2 h4 (ite_eq_left le_rfl) (fun t ht => logPass_facts law_logistic μ hσ ht) (logPass_continuous law_logistic μ hσ)
      (logLogistic_tires μ hσ) hq⟩

#print axioms repair_old_logNormal
#print axioms repair_old_logLogistic
#print axioms repair_old_one_item
#print axioms repair_old_none

end Surpyval.RepairOldItems
