import Mathlib

/-!
# One peak next to the fit, from ranges of the slopes

Theorem A10 of `docs/proofs/additive_distributional.rst` (`additive_one_peak_in_box`), for any function that is twice differentiable on a closed box around the fit `p₀`; here the box can be any convex set. `T` stands for the matrix that makes the information
next to the unit matrix: `p = p₀ + T q`. The slope at the fit is `γ` in `q`, and the second derivatives in `q` are within `e < 1` of minus the unit matrix, in the norm.
-/

open Set Filter Topology

namespace Surpyval.AdditiveEnclosure

/-- A function on `[0, 1]` whose second derivative is at most `-c` is at most its tangent at 0, less `c / 2`, at 1. -/
lemma below_parabola {φ φ' φ'' : ℝ → ℝ} {c : ℝ} (h1 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt φ (φ' t) t) (h2 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt φ' (φ'' t) t) (h3 : ∀ t ∈ Icc (0 : ℝ) 1, φ'' t ≤ -c) :
    φ 1 ≤ φ 0 + φ' 0 - c / 2 := by
  have d1 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t => φ' t + c * t) (φ'' t + c) t := fun t ht => ((h2 t ht).add ((hasDerivAt_id t).const_mul c)).congr_deriv (by ring)
  have a1 : AntitoneOn (fun t => φ' t + c * t) (Icc 0 1) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc 0 1) (fun t ht => (d1 t ht).continuousAt.continuousWithinAt) (fun t ht => ?_) fun t ht => ?_
    · exact (d1 t (interior_subset ht)).differentiableAt.differentiableWithinAt
    · rw [(d1 t (interior_subset ht)).deriv]; linarith [h3 t (interior_subset ht)]
  have d2 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t => φ t - φ' 0 * t + c * t ^ 2 / 2) (φ' t - φ' 0 + c * t) t := fun t ht =>
    (((h1 t ht).sub ((hasDerivAt_id t).const_mul (φ' 0))).add (((hasDerivAt_pow 2 t).const_mul c).div_const 2)).congr_deriv (by push_cast; ring)
  have a2 : AntitoneOn (fun t => φ t - φ' 0 * t + c * t ^ 2 / 2) (Icc 0 1) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc 0 1) (fun t ht => (d2 t ht).continuousAt.continuousWithinAt) (fun t ht => ?_) fun t ht => ?_
    · exact (d2 t (interior_subset ht)).differentiableAt.differentiableWithinAt
    · have ht' := interior_subset ht
      rw [(d2 t ht').deriv]
      have := a1 (left_mem_Icc.2 zero_le_one) ht' ht'.1
      simp only [mul_zero, add_zero] at this
      linarith
  have := a2 (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) zero_le_one
  simp only at this
  linarith

variable {P Q : Type*} [NormedAddCommGroup P] [NormedSpace ℝ P] [NormedAddCommGroup Q] [InnerProductSpace ℝ Q] [FiniteDimensional ℝ Q]

/-- **Theorem A10** of additive_distributional.rst. Let `L` be twice differentiable on a convex set `B` around the fit `p₀`, with the slopes `L'` and the second derivatives `L''`. In the coordinates `q`, with `p = p₀ + T q`, let the slope at the fit be `γ`, and at
every point of `B` the matrix of second derivatives within `e < 1` of minus the unit matrix. Let the ball `|q| ≤ 2 |γ| / (1 - e)` be in `B`. Then exactly one point of `B` has the slope 0. It is in that ball, every other point of `B` is lower, and if `B` is a
neighbourhood of the fit it is a peak. -/
theorem additive_one_peak_in_box {L : P → ℝ} {L' : P → P →L[ℝ] ℝ} {L'' : P → P →L[ℝ] P →L[ℝ] ℝ} {B : Set P} (hB : Convex ℝ B) (h1 : ∀ p ∈ B, HasFDerivAt L (L' p) p) (h2 : ∀ p ∈ B, HasFDerivAt L' (L'' p) p)
    {p₀ : P} (T : Q ≃L[ℝ] P) {γ : Q} (hγ : ∀ v, L' p₀ (T v) = inner ℝ γ v) {e : ℝ} (he : e < 1)
    (hnear : ∀ p ∈ B, ∀ v w, |L'' p (T v) (T w) + inner ℝ v w| ≤ e * ‖v‖ * ‖w‖) (hball : ∀ q : Q, ‖q‖ ≤ 2 * ‖γ‖ / (1 - e) → p₀ + T q ∈ B) :
    ∃ q : Q, ‖q‖ ≤ 2 * ‖γ‖ / (1 - e) ∧ L' (p₀ + T q) = 0 ∧ (∀ p ∈ B, L' p = 0 → p = p₀ + T q) ∧ (∀ p ∈ B, p ≠ p₀ + T q → L p < L (p₀ + T q)) ∧
      (B ∈ 𝓝 p₀ → ∀ᶠ p in 𝓝 (p₀ + T q), p ≠ p₀ + T q → L p < L (p₀ + T q)) := by
  have he' : 0 < 1 - e := by linarith
  have hg0 : 0 ≤ 2 * ‖γ‖ / (1 - e) := by positivity
  have h0 : p₀ ∈ B := by have := hball 0 (by rw [norm_zero]; exact hg0); rwa [map_zero, add_zero] at this
  -- between two points of the box
  have key : ∀ a ∈ B, ∀ b ∈ B, L b ≤ L a + L' a (b - a) - (1 - e) * ‖T.symm (b - a)‖ ^ 2 / 2 := by
    intro a ha b hb
    set v := b - a with hv
    have hline : ∀ t ∈ Icc (0 : ℝ) 1, a + t • v ∈ B := fun t ht => by
      have := hB ha hb (sub_nonneg.2 ht.2) ht.1 (by ring)
      have e1 : (1 - t) • a + t • b = a + t • v := by rw [hv, sub_smul, one_smul, smul_sub]; abel
      rwa [e1] at this
    have dl : ∀ t : ℝ, HasDerivAt (fun t : ℝ => a + t • v) v t := fun t => by
      have := ((hasDerivAt_id t).smul_const v).const_add a
      rwa [one_smul] at this
    have := below_parabola (φ := fun t => L (a + t • v)) (φ' := fun t => L' (a + t • v) v) (φ'' := fun t => L'' (a + t • v) v v) (c := (1 - e) * ‖T.symm v‖ ^ 2)
      (fun t ht => (h1 _ (hline t ht)).comp_hasDerivAt t (dl t))
      (fun t ht => by
        have h3 := (h2 _ (hline t ht)).comp_hasDerivAt t (dl t)
        exact h3.clm_apply (hasDerivAt_const t v) |>.congr_deriv (by simp))
      (fun t ht => by
        have h3 := hnear _ (hline t ht) (T.symm v) (T.symm v)
        rw [T.apply_symm_apply, real_inner_self_eq_norm_sq] at h3
        have := (abs_le.1 h3).2
        nlinarith)
    simp only [one_smul, zero_smul, add_zero] at this
    rwa [hv, add_sub_cancel, ← hv] at this
  -- a point of slope 0 is above all others
  have hflat : ∀ a ∈ B, L' a = 0 → ∀ b ∈ B, b ≠ a → L b < L a := by
    intro a ha hs b hb hne
    have h3 := key a ha b hb
    rw [hs, zero_apply, add_zero] at h3
    have : 0 < ‖T.symm (b - a)‖ := norm_pos_iff.2 fun h => hne (sub_eq_zero.1 (T.symm.map_eq_zero_iff.1 h))
    have : 0 < (1 - e) * ‖T.symm (b - a)‖ ^ 2 := by positivity
    linarith
  -- there is one in the ball
  obtain ⟨q, hq, hflatq, hnbhd⟩ : ∃ q : Q, ‖q‖ ≤ 2 * ‖γ‖ / (1 - e) ∧ L' (p₀ + T q) = 0 ∧ (B ∈ 𝓝 p₀ → B ∈ 𝓝 (p₀ + T q)) := by
    have hcont : ContinuousOn (fun q => L (p₀ + T q)) (Metric.closedBall 0 (2 * ‖γ‖ / (1 - e))) := fun q hq =>
      ((h1 _ (hball q (mem_closedBall_zero_iff.1 hq))).continuousAt.comp (f := fun q => p₀ + T q) (by fun_prop)).continuousWithinAt
    -- inside the ball a highest point has the slope 0
    have hin : ∀ q : Q, ‖q‖ < 2 * ‖γ‖ / (1 - e) → (∀ q' : Q, ‖q'‖ ≤ 2 * ‖γ‖ / (1 - e) → L (p₀ + T q') ≤ L (p₀ + T q)) → L' (p₀ + T q) = 0 ∧ B ∈ 𝓝 (p₀ + T q) := by
      intro q hq hmax
      have hloc : ∀ᶠ q' in 𝓝 q, ‖q'‖ < 2 * ‖γ‖ / (1 - e) := (continuous_norm.tendsto q).eventually_lt_const hq
      have hdq : HasFDerivAt (fun q => L (p₀ + T q)) ((L' (p₀ + T q)).comp (T : Q →L[ℝ] P)) q := by
        have h3 : HasFDerivAt (fun q => p₀ + T q) (T : Q →L[ℝ] P) q := T.hasFDerivAt.const_add p₀
        exact (h1 _ (hball q hq.le)).comp q h3
      have h4 := IsLocalMax.hasFDerivAt_eq_zero (hloc.mono fun q' h => hmax q' h.le) hdq
      constructor
      · ext v
        have := congrArg (fun φ : Q →L[ℝ] ℝ => φ (T.symm v)) h4
        simpa using this
      · have h5 : Tendsto (fun p => T.symm (p - p₀)) (𝓝 (p₀ + T q)) (𝓝 q) := by
          have : Continuous fun p => T.symm (p - p₀) := by fun_prop
          have h6 := this.tendsto (p₀ + T q)
          simpa using h6
        filter_upwards [h5.eventually hloc] with p hp
        have := hball _ hp.le
        simpa using this
    by_cases hγ0 : γ = 0
    · refine ⟨0, by rw [norm_zero]; exact hg0, ?_, fun h => by simpa using h⟩
      rw [map_zero, add_zero]
      ext v
      have := hγ (T.symm v)
      rw [T.apply_symm_apply, hγ0, inner_zero_left] at this
      simpa using this
    · have hγp : 0 < ‖γ‖ := norm_pos_iff.2 hγ0
      have hr : 0 < 2 * ‖γ‖ / (1 - e) := by positivity
      obtain ⟨q, hqb, hmax⟩ := (isCompact_closedBall (0 : Q) (2 * ‖γ‖ / (1 - e))).exists_isMaxOn ⟨0, by simp [hr.le]⟩ hcont
      have hmax' : ∀ q' : Q, ‖q'‖ ≤ 2 * ‖γ‖ / (1 - e) → L (p₀ + T q') ≤ L (p₀ + T q) := fun q' hq' => isMaxOn_iff.1 hmax q' (mem_closedBall_zero_iff.2 hq')
      have hqn := mem_closedBall_zero_iff.1 hqb
      rcases hqn.lt_or_eq with hlt | heq
      · obtain ⟨a1, a2⟩ := hin q hlt hmax'
        exact ⟨q, hqn, a1, fun _ => a2⟩
      · -- on the edge nothing is above the fit, so the fit is a highest point itself
        have h3 := key p₀ h0 _ (hball q hqn)
        rw [add_sub_cancel_left, T.symm_apply_apply, hγ, heq] at h3
        have h4 : inner ℝ γ q ≤ ‖γ‖ * (2 * ‖γ‖ / (1 - e)) := by rw [← heq]; exact real_inner_le_norm γ q
        have h5 : ‖γ‖ * (2 * ‖γ‖ / (1 - e)) = (1 - e) * (2 * ‖γ‖ / (1 - e)) ^ 2 / 2 := by field_simp
        have h6 : L (p₀ + T q) ≤ L (p₀ + T 0) := by rw [map_zero, add_zero]; linarith
        obtain ⟨a1, a2⟩ := hin 0 (by rw [norm_zero]; exact hr) fun q' hq' => (hmax' q' hq').trans h6
        exact ⟨0, by rw [norm_zero]; exact hr.le, a1, fun _ => a2⟩
  have hqB := hball q hq
  refine ⟨q, hq, hflatq, fun p hp hs => ?_, hflat _ hqB hflatq, fun hN => ?_⟩
  · by_contra hne
    exact absurd (hflat _ hqB hflatq p hp hne) (not_lt.2 (hflat p hp hs _ hqB (Ne.symm hne)).le)
  · filter_upwards [hnbhd hN] with p hp hne using hflat _ hqB hflatq p hp hne

end Surpyval.AdditiveEnclosure

#print axioms Surpyval.AdditiveEnclosure.additive_one_peak_in_box
