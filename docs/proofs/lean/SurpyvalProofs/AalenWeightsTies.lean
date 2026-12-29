import SurpyvalProofs.AalenWeightsAlgebra

/-!
# The variance of SurPyval where several units fail at one time

`variance` of `AalenWeightsAlgebra.lean` is that of the page: the failures of a leverage above a half are set aside. Where several units fail together the package sets aside more
(`_seen_by_nobody_else`): also those that make up more than half of their fitted hazard together, where no survivor tells of their covariates. `packageVariance` is that. With one
failure at each time the two are the same (`aalen_package_variance`). **Theorem 4** of `docs/proofs/aalen_weights.rst` holds for any choice of who is set aside, and so for the
package's.
-/

open Matrix Finset

namespace Surpyval.AalenWeightsAlgebra

set_option linter.unusedSectionVars false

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
    rw [influence, influence, AalenWeightsAlgebra.residual, AalenWeightsAlgebra.residual, stepOf, stepOf, g]; rfl
  simp only [varianceOf, f, g]

/-! ### The package's choice -/

open Classical in
/-- **Who SurPyval sets aside** at one time: the failures with a leverage above a half; and of the others those whose fitted hazard `Xᵢ' dB` is above a half and whose covariates are no
mix of those of the survivors. -/
noncomputable def asideTies (D : Moment ι p) (P : Matrix p p ℝ) : Finset ι :=
  aside D P ∪ (kept D P).filter fun i => 1 / 2 < D.X i ⬝ᵥ stepOf D P D.F ∧ D.X i ∉ Submodule.span ℝ (D.X '' (D.R \ D.F : Finset ι))

/-- **The variance of SurPyval**, with any ties. -/
noncomputable def packageVariance (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) : Matrix p p ℝ :=
  varianceOf (fun s => asideTies (D s) P) D P S t

/-- Where one unit fails alone it is set aside if its leverage is above a half, and only then. -/
lemma asideTies_alone {D : Moment ι p} {P : Matrix p p ℝ} {j : ι} (h : D.F = {j}) : asideTies D P = aside D P := by
  classical
  refine Finset.union_eq_left.2 fun i hi => ?_
  obtain ⟨h1, h2, -⟩ := Finset.mem_filter.1 hi
  obtain ⟨h3, h4⟩ := Finset.mem_filter.1 h1
  rw [h, Finset.mem_singleton] at h3
  subst h3
  refine absurd ?_ h4
  simpa [stepOf, h, leverage] using h2

/-- With one failure at each time the package's variance is that of the page. -/
theorem aalen_package_variance (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) (h : ∀ s ∈ S, s ≤ t → ∃ j, (D s).F = {j}) :
    packageVariance D P S t = variance D P S t := by
  have e : ∀ s ∈ S.filter (· ≤ t), asideTies (D s) P = aside (D s) P := fun s hs => by
    obtain ⟨a, b⟩ := Finset.mem_filter.1 hs
    obtain ⟨j, hj⟩ := h s a b
    exact asideTies_alone hj
  rw [← aalen_variance_of, packageVariance, varianceOf, varianceOf]
  congr 1
  · refine Finset.sum_congr rfl fun i _ => ?_
    have : ∑ s ∈ S.filter (· ≤ t), influence (D s) P ((D s).F \ asideTies (D s) P) i = ∑ s ∈ S.filter (· ≤ t), influence (D s) P ((D s).F \ aside (D s) P) i :=
      Finset.sum_congr rfl fun s hs => by rw [e s hs]
    rw [this]
  · exact Finset.sum_congr rfl fun s hs => by rw [e s hs]

/-- **Theorem 4 (a)** of aalen_weights.rst for the package's variance, with any ties. -/
theorem aalen_package_nonneg (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) (v : p → ℝ) : 0 ≤ v ⬝ᵥ (packageVariance D P S t *ᵥ v) :=
  aalen_variance_nonneg_of _ D P S t v

/-- **Theorem 4 (b)** for the package's variance, with any ties. -/
theorem aalen_package_eq_robust (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) (h : ∀ s ∈ S, s ≤ t → asideTies (D s) P = ∅) :
    packageVariance D P S t = robust D P S t := aalen_variance_eq_robust_of _ D P S t h

/-- **Theorem 4 (c)** for the package's variance, with any ties: whom it sets aside does not change with the scale of the weights either. -/
theorem aalen_package_scaled {c : ℝ} (hc : c ≠ 0) (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) :
    packageVariance (fun s => scaled c (D s)) (c • P) S t = packageVariance D P S t := by
  classical
  have a : ∀ s, asideTies (scaled c (D s)) (c • P) = asideTies (D s) P := fun s => by
    have g := gain_scaled hc (D s) P
    have l : leverage (scaled c (D s)) (c • P) = leverage (D s) P := by funext i; rw [leverage, leverage, g]; rfl
    simp only [asideTies, aside, kept, l, stepOf, g]; rfl
  rw [packageVariance, packageVariance]
  simp only [a]
  exact aalen_variance_scaled_of hc _ D P S t

end Surpyval.AalenWeightsAlgebra

#print axioms Surpyval.AalenWeightsAlgebra.aalen_variance_of
#print axioms Surpyval.AalenWeightsAlgebra.aalen_variance_nonneg_of
#print axioms Surpyval.AalenWeightsAlgebra.aalen_variance_eq_robust_of
#print axioms Surpyval.AalenWeightsAlgebra.aalen_variance_scaled_of
#print axioms Surpyval.AalenWeightsAlgebra.aalen_package_variance
#print axioms Surpyval.AalenWeightsAlgebra.aalen_package_nonneg
#print axioms Surpyval.AalenWeightsAlgebra.aalen_package_eq_robust
#print axioms Surpyval.AalenWeightsAlgebra.aalen_package_scaled
