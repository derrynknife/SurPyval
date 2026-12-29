import SurpyvalProofs.DirectMomentsWeibull
import SurpyvalProofs.RegressionsByMomentsShape

/-!
# The five steps to the shape

The last part of Theorem 4 of `docs/proofs/regressions_by_moments.rst`, by Theorem 1 of
`direct_moments_and_spacings.rst` (`weibull_moment_steps`).
-/

open Real Surpyval.RegressionsByMomentsShape

namespace Surpyval.RegressionsByMomentsFilled

lemma five_steps : FiveSteps := by
  intro c t hc ht htc
  obtain ⟨ts, ⟨-, -, honly⟩, -, -, hle, -, -, -, -, -, -, h5⟩ :=
    DirectMomentsWeibull.weibull_moment_steps hc
  have h1 : t = ts := honly t ht htc
  have h2 : (shapeStep c)^[5] (shapeStart c) = DirectMomentsWeibull.after c 5 := rfl
  subst h1
  exact ⟨by rw [h2, sub_nonneg, div_le_one ht]; exact hle 5, by rw [h2]; exact h5⟩

/-- **Theorem 4** of regressions_by_moments.rst: five steps give the shape. The fifth is below one over the
shape by at most `2.3e-17` of it. -/
theorem moments_shape_in_five {beta V : ℝ} (hb : 0 < beta) (hV : 0 < V) (hbV : modelVariance beta = V) :
    0 ≤ 1 - (shapeStep (log (1 + V)))^[5] (shapeStart (log (1 + V))) * beta ∧
      1 - (shapeStep (log (1 + V)))^[5] (shapeStart (log (1 + V))) * beta ≤ 2.3e-17 :=
  moments_shape_five_steps five_steps hb hV hbV

end Surpyval.RegressionsByMomentsFilled

#print axioms Surpyval.RegressionsByMomentsFilled.moments_shape_in_five
