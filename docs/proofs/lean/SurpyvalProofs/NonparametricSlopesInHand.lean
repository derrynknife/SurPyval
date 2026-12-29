import SurpyvalProofs.NonparametricSlopesError

/-!
# The fit in hand

**Theorem 25** of `docs/proofs/nonparametric.rst`, `slopes_fit_in_hand`: from slopes at the fit and at points around it, each with an error, a best answer exists, no answer is much above the fit, and the
best coefficients are near it.
-/

set_option linter.unusedSectionVars false

open Set Filter Topology

namespace Surpyval.NonparametricSlopes

open NP

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι] {how : Bool} {U : ι → Inspected E} {β : E} {L : ℝ → ℝ}

/-- `g` is a slope of the log of the highest likelihood at `β`, but for an error of at most `η` along every direction of length 1. -/
def NearSlope (how : Bool) (U : ι → Inspected E) (β g : E) (η : ℝ) : Prop :=
  ∃ g' : E, (∀ β', Real.log (highest how U β') ≤ Real.log (highest how U β) + inner ℝ g' (β' - β)) ∧ ∀ v, |inner ℝ g v - inner ℝ g' v| ≤ η * ‖v‖

/-- Where the hull of finitely many vectors holds the ball of radius `r` about 0, one of them leans against `x` by `r ‖x‖` or more. -/
lemma exists_against {J : Type*} [Finite J] {g : J → E} {r : ℝ} (hr : 0 < r) (hball : Metric.closedBall 0 r ⊆ convexHull ℝ (range g)) (x : E) : ∃ j, inner ℝ (g j) x ≤ -(r * ‖x‖) := by
  by_contra hc
  push Not at hc
  have hsub : convexHull ℝ (range g) ⊆ {y | -(r * ‖x‖) < inner ℝ y x} := by
    refine convexHull_min (by rintro _ ⟨j, rfl⟩; exact hc j) ?_
    intro a ha b hb s t hs ht hst
    simp only [mem_ofPred_eq, inner_add_left, inner_smul_left, RCLike.conj_to_real] at *
    rcases hs.eq_or_lt with rfl | hs
    · rw [zero_add] at hst; subst hst; simpa using hb
    · have := mul_lt_mul_of_pos_left ha hs
      have := mul_le_mul_of_nonneg_left hb.le ht
      have e : -(r * ‖x‖) = s * -(r * ‖x‖) + t * -(r * ‖x‖) := by rw [← add_mul, hst, one_mul]
      linarith
  by_cases hx : x = 0
  · have := hsub (hball (Metric.mem_closedBall_self hr.le))
    simp [hx] at this
  · have hn : 0 < ‖x‖ := norm_pos_iff.2 hx
    have hm : -(r / ‖x‖) • x ∈ Metric.closedBall (0 : E) r := by
      rw [mem_closedBall_zero_iff, norm_smul, norm_neg, Real.norm_of_nonneg (div_pos hr hn).le, div_mul_cancel₀ _ hn.ne']
    have := hsub (hball hm)
    simp only [mem_ofPred_eq, inner_smul_left, RCLike.conj_to_real, real_inner_self_eq_norm_sq] at this
    have e : -(r / ‖x‖) * ‖x‖ ^ 2 = -(r * ‖x‖) := by field_simp
    rw [e] at this
    exact lt_irrefl _ this

/-- **Theorem 25** of nonparametric.rst, the fit in hand. `β` and `L` are the fit, its mean function at most `ε` short of the best one there. `g` is a slope at `β`, and `s j` one at `β + ρ • c j`,
for finitely many directions `c j` of length 1, each wrong by at most `η`. If the simplex with the corners `s j` holds the ball of radius `r > η` about 0, and `H` is at least each
`ρ ⟪g - s j, c j⟫ + 2 ρ η`, then there is a best answer, no answer is more than `ε + H` above the fit in the log of the likelihood, and the coefficients of every best answer are within
`H / (r - η)` of the fit's. -/
theorem slopes_fit_in_hand [FiniteDimensional ℝ E] {J : Type*} [Finite J] {ε ρ η r H : ℝ} {g : E} {c s : J → E} (hL : IsMean L)
    (hε : highest how U β ≤ Real.exp ε * slopeLik how U β L) (hρ : 0 < ρ) (hη : 0 ≤ η) (hr : η < r) (hc : ∀ j, ‖c j‖ = 1) (hg : NearSlope how U β g η)
    (hs : ∀ j, NearSlope how U (β + ρ • c j) (s j) η) (hball : Metric.closedBall 0 r ⊆ convexHull ℝ (range s)) (hH : ∀ j, ρ * inner ℝ (g - s j) (c j) + 2 * ρ * η ≤ H) :
    (∃ β' L', SlopeBest how U β' L') ∧
      (∀ β' L', IsMean L' → 0 < slopeLik how U β' L' → Real.log (slopeLik how U β' L') ≤ Real.log (slopeLik how U β L) + ε + H) ∧
      ∀ β' L', SlopeBest how U β' L' → ‖β' - β‖ ≤ H / (r - η) := by
  obtain ⟨g', hg1, hg2⟩ := hg
  choose s' hs1 hs2 using hs
  have hr0 : 0 < r := hη.trans_lt hr
  have fall : ∀ β', Real.log (highest how U β') ≤ Real.log (highest how U β) + H - (r - η) * ‖β' - β‖ := fun β' => by
    obtain ⟨j, hj⟩ := exists_against hr0 hball (β' - β)
    have h1 := hs1 j β'
    have h2 := hg1 (β + ρ • c j)
    have h3 := (abs_le.1 (hs2 j (β' - β))).1
    have h4 := (abs_le.1 (hg2 (c j))).1
    have h5 := (abs_le.1 (hs2 j (c j))).2
    rw [hc j, mul_one] at h4 h5
    have e : β' - (β + ρ • c j) = (β' - β) - ρ • c j := by abel
    rw [add_sub_cancel_left, inner_smul_right] at h2
    rw [e, inner_sub_right, inner_smul_right] at h1
    have h6 := hH j
    rw [inner_sub_left] at h6
    have h7 : ρ * (inner ℝ g' (c j) - inner ℝ (s' j) (c j)) ≤ ρ * (inner ℝ g (c j) - inner ℝ (s j) (c j) + 2 * η) := mul_le_mul_of_nonneg_left (by linarith) hρ.le
    nlinarith
  have hp : 0 < slopeLik how U β L := pos_of_mul_pos_right (highest_pos.trans_le hε) (Real.exp_pos _).le
  have hlog := Real.log_le_log highest_pos hε
  rw [Real.log_mul (Real.exp_pos _).ne' hp.ne', Real.log_exp] at hlog
  have h0 : 0 ≤ H := by have := fall β; simp at this; linarith
  refine ⟨?_, fun β' L' hL' h => ?_, fun β' L' hb => ?_⟩
  · have hcont : ContinuousOn (fun β => Real.log (highest how U β)) univ := (slopes_highest_concave how U).continuousOn isOpen_univ
    obtain ⟨b, -, hb⟩ := (isCompact_closedBall β (H / (r - η))).exists_isMaxOn ⟨β, Metric.mem_closedBall_self (div_nonneg h0 (sub_pos.2 hr).le)⟩ (hcont.mono (subset_univ _))
    have hall : ∀ β', Real.log (highest how U β') ≤ Real.log (highest how U b) := fun β' => by
      by_cases hm : β' ∈ Metric.closedBall β (H / (r - η))
      · exact hb hm
      · have h1 : H / (r - η) < ‖β' - β‖ := by rw [← dist_eq_norm]; exact not_le.1 fun h => hm (Metric.mem_closedBall.2 h)
        rw [div_lt_iff₀ (sub_pos.2 hr)] at h1
        have h2 : Real.log (highest how U β) ≤ Real.log (highest how U b) := hb (Metric.mem_closedBall_self (div_nonneg h0 (sub_pos.2 hr).le))
        have := fall β'
        linarith
    obtain ⟨M, hM, e⟩ := exists_highest how U b
    refine ⟨b, M, hM, fun β' L' hL' => ?_⟩
    rw [e]
    exact (le_highest hL').trans ((Real.log_le_log_iff highest_pos highest_pos).1 (hall β'))
  · have h1 := Real.log_le_log h (le_highest hL')
    have h2 := fall β'
    have := mul_nonneg (sub_pos.2 hr).le (norm_nonneg (β' - β))
    linarith
  · obtain ⟨M, hM, e⟩ := exists_highest how U β
    have h1 : highest how U β ≤ highest how U β' := by
      rw [← e]; exact (hb.2 β M hM).trans (le_highest hb.1)
    have h2 := Real.log_le_log highest_pos h1
    have h3 := fall β'
    rw [le_div_iff₀ (sub_pos.2 hr)]
    linarith

end Surpyval.NonparametricSlopes

#print axioms Surpyval.NonparametricSlopes.slopes_fit_in_hand
