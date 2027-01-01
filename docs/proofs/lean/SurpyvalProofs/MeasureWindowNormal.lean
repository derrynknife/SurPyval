import SurpyvalProofs.MeasureWindowLaws

/-!
# When there is a best answer by least squares for a Normal or a LogNormal seen through windows

Theorem 35, part 3, of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MSE"`), for the Normal with any location `m` and any spread `s > 0`, and
for the LogNormal, which is the Normal at the log of the age. The points are those of `MeasureWindowTilts.lean` (`Points`) and for the LogNormal those of
`MeasureWindowLaws.lean` (`AgePoints`), and so are the limit laws: the steps, and the tilts, for the LogNormal on the scale of the logs. The sum of squares is
`squares normalF w p a x b (m, s)`.

* `normal_closure`, `logNormal_closure`: the laws that members come as near to as one likes, at the points, are the members themselves and the limit laws, and no others.
* `normal_least_iff`, `logNormal_least_iff` (Theorem 35, part 3): there is a best answer if and only if some member is no worse than every limit law.
* `normal_lowest`, `logNormal_lowest`: of the members and the limit laws together one is always the lowest.
* `normal_none`, `logNormal_none`: a limit law that is better than every member leaves no best answer.
* `normal_least_of_ranges`, `logNormal_least_of_ranges` (the paragraph "For the laws of part 3" after Theorem 36): how that there is a best answer is shown, by ranges of the
  tilts and the best step at each age.

**Taken as known** in the last: that the numbers that it compares are worked out right. A bound on the rounding is not proven, and not that the member is itself the best.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureWindowNormal

open FirstPageFamilies FirstPageMembers FirstPageLaw WindowedLaw MeasureWindowTilts MeasureWindowLaws
open MeasureWindowSquares (off step)

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-- The Normal's chance of failure by the age `x`, with the location `θ.1` and the spread `θ.2`: the distribution function of Mathlib's normal law. -/
noncomputable def normalF (θ : ℝ × ℝ) (x : ℝ) : ℝ := ProbabilityTheory.cdf (ProbabilityTheory.gaussianReal θ.1 (θ.2 ^ 2).toNNReal) x

/-- The LogNormal's: the Normal's at the log of the age, and 0 up to the age 0. -/
noncomputable def logNormalF (θ : ℝ × ℝ) (x : ℝ) : ℝ := if x ≤ 0 then 0 else normalF θ (log x)

lemma normalF_eq {θ : ℝ × ℝ} (h : θ ∈ spreads) (x : ℝ) : normalF θ x = normalChance θ.1 θ.2 ⊥ x := by
  have hs : 0 < θ.2 := h
  have v0 : (θ.2 ^ 2).toNNReal ≠ 0 := by rw [Ne, toNNReal_eq_zero, not_le]; positivity
  have i0 : Integrable (normalDens θ.1 θ.2) := by
    rw [show normalDens θ.1 θ.2 = ProbabilityTheory.gaussianPDFReal θ.1 (θ.2 ^ 2).toNNReal from funext (normalDens_eq hs)]
    exact ProbabilityTheory.integrable_gaussianPDFReal _ _
  have low : Tendsto (fun x : ℝ => normalChance θ.1 θ.2 ⊥ x) atBot (𝓝 0) := by
    have t : Tendsto (fun x : ℝ => (turn θ).2 * x - (turn θ).1) atBot atBot := by
      simpa [sub_eq_add_neg] using tendsto_atBot_add_const_right _ (-(turn θ).1) (tendsto_id.const_mul_atBot (show 0 < (turn θ).2 from one_div_pos.mpr hs))
    exact (normal.bot.comp t).congr fun x => (normal_member.dist θ h x trivial).symm
  have e := integral_Iic_of_hasDerivAt_of_tendsto (a := x) (hasDeriv_normalChance hs x).continuousAt.continuousWithinAt (fun y _ => hasDeriv_normalChance hs y)
    i0.integrableOn low
  rw [sub_zero] at e
  rw [← e, normalF, ProbabilityTheory.cdf_eq_real, measureReal_def, ProbabilityTheory.gaussianReal_apply_eq_integral _ v0, ENNReal.toReal_ofReal]
  · exact setIntegral_congr_fun measurableSet_Iic fun y _ => (normalDens_eq hs y).symm
  · exact setIntegral_nonneg measurableSet_Iic fun y _ => ProbabilityTheory.gaussianPDFReal_nonneg _ _ _

lemma spreads_nonempty : spreads.Nonempty := ⟨(0, 1), show (0 : ℝ) < 1 from one_pos⟩

lemma normal_family : Family normal .age spreads turn turn normalF fun θ x => normalDens θ.1 θ.2 x :=
  { normal_member with
    dist := fun θ hθ x hx => (normalF_eq hθ x).trans (normal_member.dist θ hθ x hx)
    dist_zero := fun e => by cases e }

lemma logNormal_family : Family normal .log spreads turn turn logNormalF fun θ x => normalDens θ.1 θ.2 (log x) / x :=
  { lognormal_member with
    dist := fun θ hθ x hx => by
      have hx : 0 < x := hx
      rw [← lognormal_member.dist θ hθ x hx, logNormalF, lognormalF, ite_eq_right (not_le.mpr hx), ite_eq_right (not_le.mpr hx), normalF_eq hθ]
    dist_zero := fun _ θ _ => by simp [logNormalF] }

variable {ι : Type*} [Fintype ι] {w p x : ι → ℝ} {a b : ι → EReal}

/-! ## The Normal -/

/-- **What the limits are, for the Normal.** The laws that Normals come as near to as one likes, by their chances at the points, are the Normals and the limit laws (the steps
and the tilts), all of these and no others. -/
theorem normal_closure (hs : Points w p a x b) : closure (members spreads normalF a x b) = members spreads normalF a x b ∪ {L | IsLimitLaw a x b L} :=
  closure_age normal_tame normal_family hs

/-- **Theorem 35, part 3, for the Normal.** There is a best answer if and only if some Normal is no worse than every limit law. -/
theorem normal_least_iff (hs : Points w p a x b) :
    (∃ θ, IsLeast spreads normalF w p a x b θ) ↔ ∃ θ ∈ spreads, ∀ L, IsLimitLaw a x b L → squares normalF w p a x b θ ≤ off w p L :=
  least_iff_of_closure (normal_closure hs) (range_age normal_family hs)

/-- Of the Normals and the limit laws together one is always the lowest. -/
theorem normal_lowest (hs : Points w p a x b) : ∃ L, (L ∈ members spreads normalF a x b ∨ IsLimitLaw a x b L) ∧
    ∀ L', (L' ∈ members spreads normalF a x b ∨ IsLimitLaw a x b L') → off w p L ≤ off w p L' :=
  lowest_of_closure (normal_closure hs) (range_age normal_family hs) spreads_nonempty

/-- One limit law that is better than every Normal leaves no best answer. -/
theorem normal_none (hs : Points w p a x b) {L : ι → ℝ} (hL : IsLimitLaw a x b L) (h : ∀ θ ∈ spreads, off w p L < squares normalF w p a x b θ) :
    ¬∃ θ, IsLeast spreads normalF w p a x b θ :=
  none_of_closure (normal_closure hs) (range_age normal_family hs) hL h

/-- **That there is a best answer, by ranges of the tilts.** Some Normal is no worse than the step at each age with the mean of the plotted chances there, and ranges of `k`
cover the line, over each of which the sum of squares is, by the ends of the range, no less than that of the Normal. Then there is a best answer. -/
theorem normal_least_of_ranges (hs : Points w p a x b) {θ : ℝ × ℝ} (hθ : θ ∈ spreads) {κ : Type*} {k0 k1 : κ → EReal}
    (cover : ∀ k : ℝ, ∃ j, k0 j ≤ k ∧ (k : EReal) ≤ k1 j) (far : ∀ j, squares normalF w p a x b θ ≤ tiltBound w p a x b (k0 j) (k1 j))
    (steps : ∀ j, squares normalF w p a x b θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) : ∃ θ, IsLeast spreads normalF w p a x b θ :=
  least_of_ranges (normal_closure hs) (range_age normal_family hs) hs hθ cover far steps

/-! ## The LogNormal -/

/-- **What the limits are, for the LogNormal**: the steps, and the tilts on the scale of the logs. -/
theorem logNormal_closure (hs : AgePoints w p a x b) :
    closure (members spreads logNormalF a x b) = members spreads logNormalF a x b ∪ {L | IsAgeLimit a x b L} :=
  closure_log normal_tame logNormal_family hs

/-- **Theorem 35, part 3, for the LogNormal.** There is a best answer if and only if some LogNormal is no worse than every limit law. -/
theorem logNormal_least_iff (hs : AgePoints w p a x b) :
    (∃ θ, IsLeast spreads logNormalF w p a x b θ) ↔ ∃ θ ∈ spreads, ∀ L, IsAgeLimit a x b L → squares logNormalF w p a x b θ ≤ off w p L :=
  least_iff_of_closure (logNormal_closure hs) (range_log logNormal_family hs)

/-- Of the LogNormals and the limit laws together one is always the lowest. -/
theorem logNormal_lowest (hs : AgePoints w p a x b) : ∃ L, (L ∈ members spreads logNormalF a x b ∨ IsAgeLimit a x b L) ∧
    ∀ L', (L' ∈ members spreads logNormalF a x b ∨ IsAgeLimit a x b L') → off w p L ≤ off w p L' :=
  lowest_of_closure (logNormal_closure hs) (range_log logNormal_family hs) spreads_nonempty

/-- One limit law that is better than every LogNormal leaves no best answer. -/
theorem logNormal_none (hs : AgePoints w p a x b) {L : ι → ℝ} (hL : IsAgeLimit a x b L) (h : ∀ θ ∈ spreads, off w p L < squares logNormalF w p a x b θ) :
    ¬∃ θ, IsLeast spreads logNormalF w p a x b θ :=
  none_of_closure (logNormal_closure hs) (range_log logNormal_family hs) hL h

/-- That there is a best answer, by ranges of the tilts: as for the Normal. -/
theorem logNormal_least_of_ranges (hs : AgePoints w p a x b) {θ : ℝ × ℝ} (hθ : θ ∈ spreads) {κ : Type*} {k0 k1 : κ → EReal}
    (cover : ∀ k : ℝ, ∃ j, k0 j ≤ k ∧ (k : EReal) ≤ k1 j) (far : ∀ j, squares logNormalF w p a x b θ ≤ ageBound w p a x b (k0 j) (k1 j))
    (steps : ∀ j, squares logNormalF w p a x b θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) : ∃ θ, IsLeast spreads logNormalF w p a x b θ :=
  least_of_ranges_log normal_tame logNormal_family hs hθ cover far steps

end Surpyval.MeasureWindowNormal

#print axioms Surpyval.MeasureWindowNormal.normal_closure
#print axioms Surpyval.MeasureWindowNormal.normal_least_iff
#print axioms Surpyval.MeasureWindowNormal.normal_lowest
#print axioms Surpyval.MeasureWindowNormal.normal_none
#print axioms Surpyval.MeasureWindowNormal.normal_least_of_ranges
#print axioms Surpyval.MeasureWindowNormal.logNormal_closure
#print axioms Surpyval.MeasureWindowNormal.logNormal_least_iff
#print axioms Surpyval.MeasureWindowNormal.logNormal_lowest
#print axioms Surpyval.MeasureWindowNormal.logNormal_none
#print axioms Surpyval.MeasureWindowNormal.logNormal_least_of_ranges
