import SurpyvalProofs.OtherMeasuresSquaresFamilies
import SurpyvalProofs.OtherMeasuresGammaLaw

/-!
# Least squares: the points, and two ages

`docs/proofs/other_measures.rst`, before Theorem 16 and before Theorem 18. Points at one age count as one at their mean; a point at the age 0 of a life adds a constant; and with two ages, both with a chance inside (0, 1), one member passes through both points.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresSquaresPoints

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.OtherMeasuresSquares Surpyval.OtherMeasuresSquaresFamilies

/-- Points at one age taken together: whatever the chance `F` there, their squares are those of one point at their mean, with their whole weight, and a rest that does not depend on `F`. -/
theorem points_at_one_age {ι : Type*} (s : Finset ι) (w p : ι → ℝ) (hw : 0 < ∑ i ∈ s, w i) (F : ℝ) :
    ∑ i ∈ s, w i * (F - p i) ^ 2 = (∑ i ∈ s, w i) * (F - (∑ i ∈ s, w i * p i) / ∑ i ∈ s, w i) ^ 2 + ∑ i ∈ s, w i * (p i - (∑ j ∈ s, w j * p j) / ∑ j ∈ s, w j) ^ 2 := by
  set W := ∑ i ∈ s, w i
  set M := (∑ i ∈ s, w i * p i) / W with hM
  have z : ∑ i ∈ s, w i * (p i - M) = 0 := by
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
    rw [hM]; field_simp; ring
  have e : ∀ i, w i * (F - p i) ^ 2 = w i * (F - M) ^ 2 + w i * (p i - M) ^ 2 - 2 * (F - M) * (w i * (p i - M)) := fun i => by ring
  simp only [e, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, z]; ring

/-- A point at an age at which every member has the chance 0, as at the age 0 of a life, adds its own square and nothing else: the best answers are those for the other points. -/
theorem points_without_chance {ι Θ : Type*} (s : Finset ι) (none : ι → Prop) [DecidablePred none] (w p : ι → ℝ) (F : Θ → ι → ℝ) (h : ∀ θ, ∀ i ∈ s, none i → F θ i = 0) (θ θ' : Θ) :
    (∑ i ∈ s, w i * (F θ i - p i) ^ 2 = ∑ i ∈ s with ¬none i, w i * (F θ i - p i) ^ 2 + ∑ i ∈ s with none i, w i * p i ^ 2) ∧
      (∑ i ∈ s, w i * (F θ i - p i) ^ 2 ≤ ∑ i ∈ s, w i * (F θ' i - p i) ^ 2 ↔ ∑ i ∈ s with ¬none i, w i * (F θ i - p i) ^ 2 ≤ ∑ i ∈ s with ¬none i, w i * (F θ' i - p i) ^ 2) := by
  have e : ∀ θ, ∑ i ∈ s, w i * (F θ i - p i) ^ 2 = ∑ i ∈ s with ¬none i, w i * (F θ i - p i) ^ 2 + ∑ i ∈ s with none i, w i * p i ^ 2 := fun θ => by
    rw [← Finset.sum_filter_add_sum_filter_not s none, add_comm]
    congr 1
    refine Finset.sum_congr rfl fun i hi => ?_
    obtain ⟨a, b⟩ := Finset.mem_filter.1 hi
    rw [h θ i a b]; ring
  exact ⟨e θ, by rw [e θ, e θ']; exact add_le_add_iff_right _⟩

/-- **Two ages**, before Theorem 18 of other_measures.rst. If both plotted chances are inside (0, 1) and the second is the higher, exactly one member passes through both points. It has the sum of squares 0, and every other member has one above 0. -/
theorem through_both {D : Family} {x w p : Fin 2 → ℝ} (hx : Ages D x) (hw : ∀ i, 0 < w i) (h0 : 0 < p 0) (h1 : p 0 < p 1) (h2 : p 1 < 1) :
    ∃ θ : ℝ × ℝ, 0 < θ.2 ∧ (∀ i, D.ff θ.1 θ.2 (x i) = p i) ∧ loss D x w p θ.1 θ.2 = 0 ∧ ∀ θ' : ℝ × ℝ, 0 < θ'.2 → θ' ≠ θ → 0 < loss D x w p θ'.1 θ'.2 := by
  obtain ⟨z₀, e0⟩ := reach D.law ⟨h0, h1.trans h2⟩
  obtain ⟨z₁, e1⟩ := reach D.law ⟨h0.trans h1, h2⟩
  have hz : z₀ < z₁ := D.law.F_strictMono.lt_iff_lt.1 (by rw [e0, e1]; exact h1)
  set y₀ := D.line (x 0)
  set y₁ := D.line (x 1)
  have hy : y₀ < y₁ := hx.line (show (0 : Fin 2) < 1 by decide)
  have dz := sub_pos.2 hz
  have dy := sub_pos.2 hy
  set σ := (y₁ - y₀) / (z₁ - z₀) with hσ
  have s0 : 0 < σ := div_pos dy dz
  have f : ∀ mu sigma i, D.ff mu sigma (x i) = D.law.F ((D.line (x i) - mu) / sigma) := fun _ _ _ => rfl
  have at0 : (y₀ - (y₀ - z₀ * σ)) / σ = z₀ := by field_simp; ring
  have at1 : (y₁ - (y₀ - z₀ * σ)) / σ = z₁ := by rw [div_eq_iff s0.ne', hσ]; field_simp; ring
  have through : ∀ i, D.ff (y₀ - z₀ * σ) σ (x i) = p i := fun i => by
    fin_cases i
    · show D.law.F ((y₀ - (y₀ - z₀ * σ)) / σ) = p 0; rw [at0, e0]
    · show D.law.F ((y₁ - (y₀ - z₀ * σ)) / σ) = p 1; rw [at1, e1]
  refine ⟨(y₀ - z₀ * σ, σ), s0, through, Finset.sum_eq_zero fun i _ => by rw [through]; ring, fun θ' hs hne => ?_⟩
  have nn : ∀ i, 0 ≤ w i * (D.ff θ'.1 θ'.2 (x i) - p i) ^ 2 := fun i => mul_nonneg (hw i).le (sq_nonneg _)
  refine (Finset.sum_nonneg fun i _ => nn i).lt_of_ne fun h => hne ?_
  have all := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => nn i).1 h.symm
  have hit : ∀ i, D.ff θ'.1 θ'.2 (x i) = p i := fun i => by
    have := (mul_eq_zero.1 (all i (Finset.mem_univ i))).resolve_left (hw i).ne'
    exact sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 this)
  have a := D.law.F_strictMono.injective ((hit 0).trans e0.symm : D.law.F ((y₀ - θ'.1) / θ'.2) = D.law.F z₀)
  have b := D.law.F_strictMono.injective ((hit 1).trans e1.symm : D.law.F ((y₁ - θ'.1) / θ'.2) = D.law.F z₁)
  rw [div_eq_iff hs.ne'] at a b
  have c : θ'.2 = σ := by rw [hσ, eq_div_iff dz.ne']; linarith
  exact Prod.ext (by simp only; rw [c] at a; linarith) c

end Surpyval.OtherMeasuresSquaresPoints

#print axioms Surpyval.OtherMeasuresSquaresPoints.points_at_one_age
#print axioms Surpyval.OtherMeasuresSquaresPoints.points_without_chance
#print axioms Surpyval.OtherMeasuresSquaresPoints.through_both
