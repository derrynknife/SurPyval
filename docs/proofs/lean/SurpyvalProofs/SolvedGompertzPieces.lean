import SurpyvalProofs.SolvedGompertzNumbers
import SurpyvalProofs.SolvedManyPeaksZero

/-!
# The mean and the variance over a piece of shapes

`docs/proofs/solved_gompertz.rst`, after Lemma 1, "What the pieces of the package ask for": for a stretch of ages from `p` to `q` under the weight `exp (b y)` the mean rises with `b` on the whole line (`mean_rises`), and the variance falls with the size of `b` (`var_falls`). So over a piece both lie between their values at its ends, the second for a piece on one side of 0 (`piece_ranges`). The variance at 0 is `(q - p) ^ 2 / 12`, its highest (`var_at_most`).
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzPieces

open SolvedGompertzRows SolvedGompertzCeiling SolvedGompertzNumbers SolvedManyPeaksBest SolvedManyPeaksRows SolvedManyPeaksZero

variable {o p q b : ℝ}

/-- The log of the integral. -/
lemma log_mom (o : ℝ) (h : p < q) (b : ℝ) : log (mom o 0 p q b) = b * (q - o) + log (q - p) + logShare (b * (q - p)) := by
  have hw : 0 < q - p := sub_pos.mpr h
  rw [mom_zero, span_share, ← mul_assoc, ← mul_assoc, ← exp_add, log_mul (mul_pos (exp_pos _) hw).ne' (share_pos _).ne', log_mul (exp_pos _).ne' hw.ne', log_exp]
  unfold logShare; ring

lemma mean_is (o : ℝ) (h : p < q) (b : ℝ) : meanOf o p q b = (q - o) + shareSlope (b * (q - p)) * (q - p) := by
  have d₁ : HasDerivAt (fun b => log (mom o 0 p q b)) (meanOf o p q b) b := (mom_deriv o 0 p q b).log (mom_pos o h b).ne'
  have d₃ : HasDerivAt (fun b => logShare (b * (q - p))) (shareSlope (b * (q - p)) * (1 * (q - p))) b := HasDerivAt.comp (h₂ := logShare) b (hasDeriv_logShare _) ((hasDerivAt_id' b).mul_const (q - p))
  have d₂ : HasDerivAt (fun b => b * (q - o) + log (q - p) + logShare (b * (q - p))) (1 * (q - o) + shareSlope (b * (q - p)) * (1 * (q - p))) b :=
    (((hasDerivAt_id' b).mul_const _).add_const _).add d₃
  have := (d₁.congr_of_eventuallyEq (Eventually.of_forall fun b => (log_mom o h b).symm)).unique d₂
  rw [this]; ring

lemma var_is (o : ℝ) (h : p < q) (b : ℝ) : varOf o p q b = (q - p) ^ 2 * shareBend (b * (q - p)) := by
  have d₃ : HasDerivAt (fun b => shareSlope (b * (q - p))) (shareBend (b * (q - p)) * (1 * (q - p))) b := HasDerivAt.comp (h₂ := shareSlope) b (hasDeriv_shareSlope _) ((hasDerivAt_id' b).mul_const (q - p))
  have d₂ : HasDerivAt (fun b => (q - o) + shareSlope (b * (q - p)) * (q - p)) (shareBend (b * (q - p)) * (1 * (q - p)) * (q - p)) b :=
    (d₃.mul_const _).const_add _
  have := ((mean_deriv o h b).congr_of_eventuallyEq (Eventually.of_forall fun b => (mean_is o h b).symm)).unique d₂
  rw [this]; ring

/-- `shareBend` is the same at `z` and at `-z`. -/
lemma shareBend_even (z : ℝ) : shareBend (-z) = shareBend z := by
  have e : ∀ z, logShare (-z) = z + logShare z := fun z => by
    by_cases hz : z = 0
    · simp [hz]
    · have : share (-z) = exp z * share z := by
        rw [share_eq (neg_ne_zero.mpr hz), share_eq hz, neg_neg]
        have : exp z * exp (-z) = 1 := by rw [← exp_add]; simp
        field_simp; linear_combination this
      unfold logShare; rw [this, log_mul (exp_pos _).ne' (share_pos z).ne', log_exp]
  have e₁ : ∀ z, shareSlope (-z) = -(1 + shareSlope z) := fun z => by
    have d₁ := HasDerivAt.comp z (hasDeriv_logShare (-z)) (hasDerivAt_neg z)
    have d₂ : HasDerivAt (fun z => z + logShare z) (1 + shareSlope z) z := (hasDerivAt_id' z).add (hasDeriv_logShare z)
    have := (d₁.congr_of_eventuallyEq (Eventually.of_forall fun z => (e z).symm)).unique d₂
    linarith
  have d₁ := HasDerivAt.comp z (hasDeriv_shareSlope (-z)) (hasDerivAt_neg z)
  have d₂ : HasDerivAt (fun z => -(1 + shareSlope z)) (-shareBend z) z := ((hasDeriv_shareSlope z).const_add 1).neg
  have := (d₁.congr_of_eventuallyEq (Eventually.of_forall fun z => (e₁ z).symm)).unique d₂
  linarith

lemma shareBend_size (z : ℝ) : shareBend z = shareBend |z| := by
  rcases abs_choice z with h | h
  · rw [h]
  · rw [h, shareBend_even]

/-- The variance falls with the size of the shape. -/
theorem var_falls (o : ℝ) (h : p < q) {b b' : ℝ} (hb : |b| ≤ |b'|) : varOf o p q b' ≤ varOf o p q b := by
  have hw : 0 < q - p := sub_pos.mpr h
  rw [var_is o h, var_is o h, shareBend_size (b * _), shareBend_size (b' * _), abs_mul, abs_mul, abs_of_pos hw]
  exact mul_le_mul_of_nonneg_left (shareBend_anti (by positivity) (mul_le_mul_of_nonneg_right hb hw.le)) (sq_nonneg _)

theorem var_at_most (o : ℝ) (h : p < q) (b : ℝ) : 0 ≤ varOf o p q b ∧ varOf o p q b ≤ (q - p) ^ 2 / 12 := by
  rw [var_is o h, shareBend_size]
  have := shareBend_le (abs_nonneg (b * (q - p)))
  have := shareBend_nonneg (abs_nonneg (b * (q - p)))
  constructor
  · positivity
  · nlinarith [sq_nonneg (q - p)]

/-- The mean rises with the shape, on the whole line. -/
theorem mean_rises (o : ℝ) (h : p < q) : Monotone (meanOf o p q) :=
  monotone_of_deriv_nonneg (fun b => (mean_deriv o h b).differentiableAt) fun b => by rw [(mean_deriv o h b).deriv]; exact (var_at_most o h b).1

/-- **What the pieces of the package ask for** (solved_gompertz.rst, after Lemma 1): over a piece of shapes the mean is between those at its ends, and the variance too if the piece is on one side of 0. -/
theorem piece_ranges (o : ℝ) (h : p < q) {x y : ℝ} (hb : b ∈ Icc x y) : meanOf o p q b ∈ Icc (meanOf o p q x) (meanOf o p q y) ∧
    (0 ≤ x → varOf o p q b ∈ Icc (varOf o p q y) (varOf o p q x)) ∧ (y ≤ 0 → varOf o p q b ∈ Icc (varOf o p q x) (varOf o p q y)) := by
  refine ⟨⟨mean_rises o h hb.1, mean_rises o h hb.2⟩, fun hx => ?_, fun hy => ?_⟩
  · have := hx.trans hb.1; have := this.trans hb.2
    exact ⟨var_falls o h (by rw [abs_of_nonneg, abs_of_nonneg] <;> linarith [hb.2]), var_falls o h (by rw [abs_of_nonneg, abs_of_nonneg] <;> linarith [hb.1])⟩
  · have := hb.2.trans hy; have := hb.1.trans this
    exact ⟨var_falls o h (by rw [abs_of_nonpos, abs_of_nonpos] <;> linarith [hb.1]), var_falls o h (by rw [abs_of_nonpos, abs_of_nonpos] <;> linarith [hb.2])⟩

end Surpyval.SolvedGompertzPieces

#print axioms Surpyval.SolvedGompertzPieces.var_falls
#print axioms Surpyval.SolvedGompertzPieces.var_at_most
#print axioms Surpyval.SolvedGompertzPieces.mean_rises
#print axioms Surpyval.SolvedGompertzPieces.piece_ranges
