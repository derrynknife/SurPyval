import Mathlib

/-!
# Failures and trials by stage

What Theorems 20 to 22 of `docs/proofs/growth.rst` share: the stage `i` has `F i` failures and `S i` successes, and a chance of failure `q i`. `stageProb` is the likelihood, a product of powers with `0 ^ 0 = 1`, so that chances of 0 and 1 have a value, and `stageLik` is its log where it is not 0 (`Fit`).
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology

namespace Surpyval.GrowthStageBinomial

variable {ι : Type*} [Fintype ι] {F S q : ι → ℝ}

/-- The likelihood, but for the binomial coefficients. -/
noncomputable def stageProb (F S q : ι → ℝ) : ℝ := ∏ i, q i ^ F i * (1 - q i) ^ S i

/-- Its log. -/
noncomputable def stageLik (F S q : ι → ℝ) : ℝ := ∑ i, (F i * log (q i) + S i * log (1 - q i))

/-- There are no counts below 0, and every stage has a trial. -/
structure Counts (F S : ι → ℝ) : Prop where
  f : ∀ i, 0 ≤ F i
  s : ∀ i, 0 ≤ S i
  some : ∀ i, 0 < F i + S i

/-- Every chance is one. -/
def Chances (q : ι → ℝ) : Prop := ∀ i, 0 ≤ q i ∧ q i ≤ 1

/-- The data are possible with the chances. -/
def Fit (F S q : ι → ℝ) : Prop := ∀ i, 0 ≤ q i ∧ q i ≤ 1 ∧ (0 < F i → 0 < q i) ∧ (0 < S i → q i < 1)

lemma Fit.chances (h : Fit F S q) : Chances q := fun i => ⟨(h i).1, (h i).2.1⟩

lemma fit_of_inside (h : ∀ i, 0 < q i ∧ q i < 1) : Fit F S q := fun i => ⟨(h i).1.le, (h i).2.le, fun _ => (h i).1, fun _ => (h i).2⟩

lemma term_nonneg (h : Chances q) (i : ι) : 0 ≤ q i ^ F i * (1 - q i) ^ S i := mul_nonneg (rpow_nonneg (h i).1 _) (rpow_nonneg (by linarith [(h i).2]) _)

lemma term_le_one (hc : Counts F S) (h : Chances q) (i : ι) : q i ^ F i * (1 - q i) ^ S i ≤ 1 :=
  (mul_le_of_le_one_right (rpow_nonneg (h i).1 _) (rpow_le_one (by linarith [(h i).2]) (by linarith [(h i).1]) (hc.s i))).trans (rpow_le_one (h i).1 (h i).2 (hc.f i))

lemma prob_nonneg (h : Chances q) : 0 ≤ stageProb F S q := Finset.prod_nonneg fun i _ => term_nonneg h i

/-- The likelihood is at most the part of any one stage's failures. -/
lemma prob_le_failures (hc : Counts F S) (h : Chances q) (i : ι) : stageProb F S q ≤ q i ^ F i := by
  classical
  unfold stageProb
  rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ i)]
  have h1 : ∏ j ∈ Finset.univ.erase i, q j ^ F j * (1 - q j) ^ S j ≤ 1 := by
    calc _ ≤ ∏ j ∈ Finset.univ.erase i, (1:ℝ) := Finset.prod_le_prod₀ (fun j _ => term_nonneg h j) fun j _ => term_le_one hc h j
      _ = 1 := Finset.prod_const_one
  have h2 : (1 - q i) ^ S i ≤ 1 := rpow_le_one (by linarith [(h i).2]) (by linarith [(h i).1]) (hc.s i)
  calc _ ≤ q i ^ F i * (1 - q i) ^ S i * 1 := mul_le_mul_of_nonneg_left h1 (term_nonneg h i)
    _ ≤ q i ^ F i := by rw [mul_one]; exact mul_le_of_le_one_right (rpow_nonneg (h i).1 _) h2

lemma term_pos_iff (hc : Counts F S) (h : Chances q) (i : ι) : 0 < q i ^ F i * (1 - q i) ^ S i ↔ (0 < F i → 0 < q i) ∧ (0 < S i → q i < 1) := by
  have a := (h i).1
  have b : 0 ≤ 1 - q i := by linarith [(h i).2]
  constructor
  · intro hp
    constructor
    · intro hF
      by_contra hn
      rw [le_antisymm (not_lt.1 hn) a, zero_rpow hF.ne', zero_mul] at hp
      exact lt_irrefl _ hp
    · intro hS
      by_contra hn
      rw [show 1 - q i = 0 by linarith [(h i).2, not_lt.1 hn], zero_rpow hS.ne', mul_zero] at hp
      exact lt_irrefl _ hp
  · rintro ⟨h1, h2⟩
    refine mul_pos ?_ ?_
    · rcases (hc.f i).eq_or_lt with e | l
      · rw [← e, rpow_zero]; exact one_pos
      · exact rpow_pos_of_pos (h1 l) _
    · rcases (hc.s i).eq_or_lt with e | l
      · rw [← e, rpow_zero]; exact one_pos
      · exact rpow_pos_of_pos (by linarith [h2 l]) _

/-- The likelihood is above 0 exactly where the data are possible. -/
lemma prob_pos_iff (hc : Counts F S) (h : Chances q) : 0 < stageProb F S q ↔ Fit F S q := by
  constructor
  · intro hp i
    refine ⟨(h i).1, (h i).2, (term_pos_iff hc h i).1 ?_⟩
    refine (term_nonneg h i).lt_of_ne' fun e => ?_
    exact hp.ne' (Finset.prod_eq_zero (Finset.mem_univ i) e)
  · intro hf
    exact Finset.prod_pos fun i _ => (term_pos_iff hc h i).2 (hf i).2.2

lemma log_prob (hc : Counts F S) (h : Fit F S q) : log (stageProb F S q) = stageLik F S q := by
  unfold stageProb stageLik
  rw [log_prod fun i _ => ((term_pos_iff hc h.chances i).2 (h i).2.2).ne']
  refine Finset.sum_congr rfl fun i _ => ?_
  have e1 : q i ^ F i ≠ 0 := by
    rcases (hc.f i).eq_or_lt with e | l
    · rw [← e, rpow_zero]; exact one_ne_zero
    · exact (rpow_pos_of_pos ((h i).2.2.1 l) _).ne'
  have e2 : (1 - q i) ^ S i ≠ 0 := by
    rcases (hc.s i).eq_or_lt with e | l
    · rw [← e, rpow_zero]; exact one_ne_zero
    · exact (rpow_pos_of_pos (by linarith [(h i).2.2.2 l]) _).ne'
  rw [log_mul e1 e2]
  congr 1
  · rcases (hc.f i).eq_or_lt with e | l
    · rw [← e, rpow_zero, log_one, zero_mul]
    · exact log_rpow ((h i).2.2.1 l) _
  · rcases (hc.s i).eq_or_lt with e | l
    · rw [← e, rpow_zero, log_one, zero_mul]
    · exact log_rpow (by linarith [(h i).2.2.2 l]) _

lemma prob_continuous (hc : Counts F S) : Continuous (stageProb F S) :=
  continuous_finsetProd _ fun i _ => ((continuous_apply i).rpow_const fun _ => Or.inr (hc.f i)).mul ((continuous_const.sub (continuous_apply i)).rpow_const fun _ => Or.inr (hc.s i))

end Surpyval.GrowthStageBinomial
