import SurpyvalProofs.MeasureWindowLaws

/-!
# When there is a best answer by least squares for a Logistic or a LogLogistic seen through windows

Theorem 35, part 3, of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MSE"`), for the Logistic with any location `m` and any spread `s > 0`,
and for the LogLogistic with `α > 0` and `β > 0`, which is the Logistic with `m = log α` and `s = 1 / β` at the log of the age (`logLogisticF_log`). The points are those
of `MeasureWindowTilts.lean` (`Points`) and for the LogLogistic those of `MeasureWindowLaws.lean` (`AgePoints`), and so are the limit laws: the steps, and the tilts, for the
LogLogistic on the scale of the logs. The sum of squares is `squares logisticF w p a x b (m, s)`.

* `logistic_closure`, `logLogistic_closure`: the laws that members come as near to as one likes, at the points, are the members themselves and the limit laws, and no others.
* `logistic_least_iff`, `logLogistic_least_iff` (Theorem 35, part 3): there is a best answer if and only if some member is no worse than every limit law.
* `logistic_lowest`, `logLogistic_lowest`: of the members and the limit laws together one is always the lowest.
* `logistic_none`, `logLogistic_none`: a limit law that is better than every member leaves no best answer.
* `logistic_least_of_ranges`, `logLogistic_least_of_ranges` (the paragraph "For the laws of part 3" after Theorem 36): how that there is a best answer is shown, by ranges of
  the tilts and the best step at each age.

**Taken as known** in the last: that the numbers that it compares are worked out right. A bound on the rounding is not proven, and not that the member is itself the best.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowLogistic

open FirstPageFamilies FirstPageMembers FirstPageLaw WindowedLaw MeasureWindowTilts MeasureWindowLaws
open MeasureWindowSquares (off step)

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-- The Logistic's chance of failure by the age `x`, with the location `θ.1` and the spread `θ.2`. -/
noncomputable def logisticF (θ : ℝ × ℝ) (x : ℝ) : ℝ := 1 / (1 + exp (-((x - θ.1) / θ.2)))

/-- The LogLogistic's, with the scale `α = θ.1` and the shape `β = θ.2`. -/
noncomputable def logLogisticF (θ : ℝ × ℝ) (x : ℝ) : ℝ := 1 - 1 / (1 + (x / θ.1) ^ θ.2)

lemma spreads_nonempty : spreads.Nonempty := ⟨(0, 1), show (0 : ℝ) < 1 from one_pos⟩
lemma scales_nonempty : scales.Nonempty := ⟨(1, 1), show (0 : ℝ) < 1 ∧ (0 : ℝ) < 1 from ⟨one_pos, one_pos⟩⟩

/-- The LogLogistic is the Logistic at the log of the age. -/
theorem logLogisticF_log {θ : ℝ × ℝ} (h : θ ∈ scales) {x : ℝ} (hx : 0 < x) : logLogisticF θ x = logisticF (log θ.1, 1 / θ.2) (log x) := by
  obtain ⟨h1, h2⟩ := h
  have e : (x / θ.1) ^ θ.2 = (exp (-((log x - log θ.1) / (1 / θ.2))))⁻¹ := by
    rw [← exp_neg, neg_neg, rpow_def_of_pos (div_pos hx h1), log_div hx.ne' h1.ne', div_div_eq_mul_div, div_one]
  have := exp_pos (-((log x - log θ.1) / (1 / θ.2)))
  rw [logLogisticF, logisticF, e]
  field_simp
  ring

lemma logistic_family : Family logistic .age spreads turn turn logisticF fun θ x => LS.logisDens θ.1 θ.2 x := logistic_member

lemma logLogistic_family : Family logistic .log scales ofScale toScale logLogisticF fun θ x => llDens θ.1 θ.2 x := loglogistic_member

variable {ι : Type*} [Fintype ι] {w p x : ι → ℝ} {a b : ι → EReal}

/-! ## The Logistic -/

/-- **What the limits are, for the Logistic.** The laws that Logistics come as near to as one likes, by their chances at the points, are the Logistics and the limit laws (the steps
and the tilts), all of these and no others. -/
theorem logistic_closure (hs : Points w p a x b) : closure (members spreads logisticF a x b) = members spreads logisticF a x b ∪ {L | IsLimitLaw a x b L} :=
  closure_age logistic_tame logistic_family hs

/-- **Theorem 35, part 3, for the Logistic.** There is a best answer if and only if some Logistic is no worse than every limit law. -/
theorem logistic_least_iff (hs : Points w p a x b) :
    (∃ θ, IsLeast spreads logisticF w p a x b θ) ↔ ∃ θ ∈ spreads, ∀ L, IsLimitLaw a x b L → squares logisticF w p a x b θ ≤ off w p L :=
  least_iff_of_closure (logistic_closure hs) (range_age logistic_family hs)

/-- Of the Logistics and the limit laws together one is always the lowest. -/
theorem logistic_lowest (hs : Points w p a x b) : ∃ L, (L ∈ members spreads logisticF a x b ∨ IsLimitLaw a x b L) ∧
    ∀ L', (L' ∈ members spreads logisticF a x b ∨ IsLimitLaw a x b L') → off w p L ≤ off w p L' :=
  lowest_of_closure (logistic_closure hs) (range_age logistic_family hs) spreads_nonempty

/-- One limit law that is better than every Logistic leaves no best answer. -/
theorem logistic_none (hs : Points w p a x b) {L : ι → ℝ} (hL : IsLimitLaw a x b L) (h : ∀ θ ∈ spreads, off w p L < squares logisticF w p a x b θ) :
    ¬∃ θ, IsLeast spreads logisticF w p a x b θ :=
  none_of_closure (logistic_closure hs) (range_age logistic_family hs) hL h

/-- **That there is a best answer, by ranges of the tilts.** Some Logistic is no worse than the step at each age with the mean of the plotted chances there, and ranges of `k`
cover the line, over each of which the sum of squares is, by the ends of the range, no less than that of the Logistic. Then there is a best answer. -/
theorem logistic_least_of_ranges (hs : Points w p a x b) {θ : ℝ × ℝ} (hθ : θ ∈ spreads) {κ : Type*} {k0 k1 : κ → EReal}
    (cover : ∀ k : ℝ, ∃ j, k0 j ≤ k ∧ (k : EReal) ≤ k1 j) (far : ∀ j, squares logisticF w p a x b θ ≤ tiltBound w p a x b (k0 j) (k1 j))
    (steps : ∀ j, squares logisticF w p a x b θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) : ∃ θ, IsLeast spreads logisticF w p a x b θ :=
  least_of_ranges (logistic_closure hs) (range_age logistic_family hs) hs hθ cover far steps

/-! ## The LogLogistic -/

/-- **What the limits are, for the LogLogistic**: the steps, and the tilts on the scale of the logs. -/
theorem logLogistic_closure (hs : AgePoints w p a x b) :
    closure (members scales logLogisticF a x b) = members scales logLogisticF a x b ∪ {L | IsAgeLimit a x b L} :=
  closure_log logistic_tame logLogistic_family hs

/-- **Theorem 35, part 3, for the LogLogistic.** There is a best answer if and only if some LogLogistic is no worse than every limit law. -/
theorem logLogistic_least_iff (hs : AgePoints w p a x b) :
    (∃ θ, IsLeast scales logLogisticF w p a x b θ) ↔ ∃ θ ∈ scales, ∀ L, IsAgeLimit a x b L → squares logLogisticF w p a x b θ ≤ off w p L :=
  least_iff_of_closure (logLogistic_closure hs) (range_log logLogistic_family hs)

/-- Of the LogLogistics and the limit laws together one is always the lowest. -/
theorem logLogistic_lowest (hs : AgePoints w p a x b) : ∃ L, (L ∈ members scales logLogisticF a x b ∨ IsAgeLimit a x b L) ∧
    ∀ L', (L' ∈ members scales logLogisticF a x b ∨ IsAgeLimit a x b L') → off w p L ≤ off w p L' :=
  lowest_of_closure (logLogistic_closure hs) (range_log logLogistic_family hs) scales_nonempty

/-- One limit law that is better than every LogLogistic leaves no best answer. -/
theorem logLogistic_none (hs : AgePoints w p a x b) {L : ι → ℝ} (hL : IsAgeLimit a x b L) (h : ∀ θ ∈ scales, off w p L < squares logLogisticF w p a x b θ) :
    ¬∃ θ, IsLeast scales logLogisticF w p a x b θ :=
  none_of_closure (logLogistic_closure hs) (range_log logLogistic_family hs) hL h

/-- That there is a best answer, by ranges of the tilts: as for the Logistic. -/
theorem logLogistic_least_of_ranges (hs : AgePoints w p a x b) {θ : ℝ × ℝ} (hθ : θ ∈ scales) {κ : Type*} {k0 k1 : κ → EReal}
    (cover : ∀ k : ℝ, ∃ j, k0 j ≤ k ∧ (k : EReal) ≤ k1 j) (far : ∀ j, squares logLogisticF w p a x b θ ≤ ageBound w p a x b (k0 j) (k1 j))
    (steps : ∀ j, squares logLogisticF w p a x b θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) : ∃ θ, IsLeast scales logLogisticF w p a x b θ :=
  least_of_ranges_log logistic_tame logLogistic_family hs hθ cover far steps

end Surpyval.MeasureWindowLogistic

#print axioms Surpyval.MeasureWindowLogistic.logistic_closure
#print axioms Surpyval.MeasureWindowLogistic.logistic_least_iff
#print axioms Surpyval.MeasureWindowLogistic.logistic_lowest
#print axioms Surpyval.MeasureWindowLogistic.logistic_none
#print axioms Surpyval.MeasureWindowLogistic.logistic_least_of_ranges
#print axioms Surpyval.MeasureWindowLogistic.logLogistic_closure
#print axioms Surpyval.MeasureWindowLogistic.logLogistic_least_iff
#print axioms Surpyval.MeasureWindowLogistic.logLogistic_lowest
#print axioms Surpyval.MeasureWindowLogistic.logLogistic_none
#print axioms Surpyval.MeasureWindowLogistic.logLogistic_least_of_ranges
