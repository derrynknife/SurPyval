import SurpyvalProofs.AalenWeightsAlgebra
open Matrix Finset
namespace Surpyval.AalenWeightsAlgebra
variable {ι p : Type*} [Fintype ι] [DecidableEq ι] [Fintype p] [DecidableEq p]

/-- The variance with any choice `A s` of the failures that are set aside at the time `s`: for units that fail together SurPyval sets aside more than those above a half. -/
noncomputable def varianceOf (A : ℝ → Finset ι) (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) : Matrix p p ℝ :=
  ∑ i, vecMulVec (∑ s ∈ S.filter (· ≤ t), influence (D s) P ((D s).F \ A s) i) (∑ s ∈ S.filter (· ≤ t), influence (D s) P ((D s).F \ A s) i) +
    ∑ s ∈ S.filter (· ≤ t), ∑ i ∈ A s, vecMulVec (gain (D s) P i) (gain (D s) P i)

/-- With those above a half it is `variance`. -/
theorem aalen_variance_of (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) :
    varianceOf (fun s => aside (D s) P) D P S t = variance D P S t := by
  have k : ∀ s, (D s).F \ aside (D s) P = kept (D s) P := fun s => by
    ext i; simp only [aside, kept, Finset.mem_sdiff, Finset.mem_filter]; tauto
  simp only [varianceOf, variance, psiKept, k]

/-- **Theorem 4 (a)** for any choice. -/
theorem aalen_variance_nonneg_of (A : ℝ → Finset ι) (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) (v : p → ℝ) :
    0 ≤ v ⬝ᵥ (varianceOf A D P S t *ᵥ v) := by
  rw [varianceOf, add_mulVec, dotProduct_add, Matrix.sum_mulVec, Matrix.sum_mulVec, dotProduct_sum, dotProduct_sum]
  refine add_nonneg (Finset.sum_nonneg fun i _ => form_nonneg _ _) (Finset.sum_nonneg fun s _ => ?_)
  rw [Matrix.sum_mulVec, dotProduct_sum]
  exact Finset.sum_nonneg fun i _ => form_nonneg _ _

/-- **Theorem 4 (b)** for any choice. -/
theorem aalen_variance_eq_robust_of (A : ℝ → Finset ι) (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ)
    (h : ∀ s ∈ S, s ≤ t → A s = ∅) : varianceOf A D P S t = robust D P S t := by
  have e : ∀ s ∈ S.filter (· ≤ t), A s = ∅ := fun s hs => h s (Finset.mem_filter.1 hs).1 (Finset.mem_filter.1 hs).2
  rw [varianceOf, robust, Finset.sum_eq_zero (s := S.filter (· ≤ t)) (fun s hs => by rw [e s hs, Finset.sum_empty]), add_zero]
  refine Finset.sum_congr rfl fun i _ => ?_
  have : ∑ s ∈ S.filter (· ≤ t), influence (D s) P ((D s).F \ A s) i = psi D P S t i :=
    Finset.sum_congr rfl fun s hs => by rw [e s hs, Finset.sdiff_empty]
  rw [this]

/-- **Theorem 4 (c)** for any choice that is the same with the weights scaled. -/
theorem aalen_variance_scaled_of {c : ℝ} (hc : c ≠ 0) (A : ℝ → Finset ι) (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) :
    varianceOf A (fun s => scaled c (D s)) (c • P) S t = varianceOf A D P S t := by
  have g := fun s => gain_scaled hc (D s) P
  have f : ∀ s i, influence (scaled c (D s)) (c • P) ((scaled c (D s)).F \ A s) i = influence (D s) P ((D s).F \ A s) i := fun s i => by
    rw [influence, influence, residual, residual, stepOf, stepOf, g]; rfl
  simp only [varianceOf, f, g]
end Surpyval.AalenWeightsAlgebra
#print axioms Surpyval.AalenWeightsAlgebra.aalen_variance_of
#print axioms Surpyval.AalenWeightsAlgebra.aalen_variance_nonneg_of
#print axioms Surpyval.AalenWeightsAlgebra.aalen_variance_eq_robust_of
#print axioms Surpyval.AalenWeightsAlgebra.aalen_variance_scaled_of
