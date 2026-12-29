import SurpyvalProofs.DegradationWienerPeaks
import SurpyvalProofs.DegradationWienerExists

/-!
# A Wiener process with increments of 0: both happen

What stands under Theorem 8 of `degradation_joint.rst`: in its case (c), where some increments that are not 0 are in `G` and some are
not, there can be a best answer and there can be none.
-/

open Set Filter Topology Real

namespace Surpyval.DegradationWienerBoth

open Surpyval.DegradationWiener Surpyval.DegradationWienerExists Surpyval.DegradationWienerPeaks Surpyval.DegradationDirections

variable {ι : Type*} [Fintype ι]

/-- With an increment of 0 no clock leaves nothing over. -/
lemma left_pos_of_zero [Nonempty ι] {y t : ι → ℝ} {q : ℕ} {s : ι → Fin q → ℝ} (ht : ∀ j, 0 < t j) (hY : 0 < total y)
    (h0 : ∃ j, y j = 0) (g : Fin q → ℝ) : 0 < left y t s g := by
  refine lt_of_le_of_ne (left_nonneg ht g) fun h => ?_
  rw [left_eq ht] at h
  have h5 := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => div_nonneg (sq_nonneg _) (onClock_pos ht g j).le).mp h.symm
  obtain ⟨j, hj⟩ := h0
  have h6 := (div_eq_zero_iff.mp (h5 j (Finset.mem_univ j))).resolve_right (onClock_pos ht g j).ne'
  rw [hj, zero_sub] at h6
  have : 0 < total y / allTime t s g * onClock t s g j := mul_pos (div_pos hY (allTime_pos ht g)) (onClock_pos ht g j)
  nlinarith [pow_eq_zero_iff two_ne_zero |>.mp h6]

/-- Where the first increment, at the stress 0, is the only one in `G`, the comparison of Theorem 8 (c) is with its square. -/
lemma both_iff {n : ℕ} {y : Fin (n + 1) → ℝ} {z : Fin (n + 1) → Fin 1 → ℝ} (hz : Spans z) (hz0 : ∑ i, z i = 0)
    (h0 : z 0 = 0) (hy0 : y 0 ≠ 0) (hY : 0 < total y) (hzero : ∃ j, y j = 0) (hpos : ∀ j, j ≠ 0 → y j ≠ 0 → 0 < z j 0) :
    (∃ mu v g, IsWienerBest y (fun _ => 1) z mu v g) ↔ ∃ g, left y (fun _ => 1) z g ≤ y 0 ^ 2 := by
  have hc : centred z = z := by funext j; simp [centred, hz0]
  have hb0 : Balanced y z 0 := by
    refine ⟨mem_moved.2 hy0, Pi.single 0 1, fun i _ => ?_, ?_, by simp⟩
    · by_cases h : i = 0
      · subst h; simp
      · simp [h]
    · refine Finset.sum_eq_zero fun i _ => ?_
      by_cases h : i = 0
      · subst h; rw [h0, smul_zero]
      · simp [h]
  have hset : balanced y z = {0} := by
    ext j
    rw [mem_balanced, Finset.mem_singleton]
    refine ⟨fun ⟨hj, l, hl, hs, hlj⟩ => ?_, fun h => h ▸ hb0⟩
    by_contra hne
    have h1 : ∑ i ∈ moved y, l i * z i 0 = 0 := by
      have := congrFun hs 0
      simpa [Finset.sum_apply] using this
    have h2 := (Finset.sum_eq_zero_iff_of_nonneg fun i hi => ?_).1 h1 j hj
    · exact (mul_pos hlj (hpos j hne (mem_moved.1 hj))).ne' h2
    · by_cases h : i = 0
      · rw [h, h0]; simp
      · exact mul_nonneg (hl i hi) (hpos i h (mem_moved.1 hi)).le
  obtain ⟨a, ⟨⟨g, hg⟩, -⟩, h⟩ := wiener_best_iff (y := y) (t := fun _ => 1) (z := z) (fun _ => one_pos) hz
    (left_pos_of_zero (fun _ => one_pos) hY hzero) (by rw [hc]; exact ⟨0, hb0⟩)
  rw [hc] at h hg
  rw [hset] at hg
  have ha : a = y 0 ^ 2 := by
    rw [← hg]; simp [squares, expSum, h0]
  rw [h, ha]

/-- **Under Theorem 8 (both happen in (c))** of degradation_joint.rst. The increments 1/10, 1, 0 at the stresses 0, 1, -1 have a best
answer; 1/10, 1, 1, 0 at the stresses 0, 1, 2, -3 have none. -/
theorem wiener_both_happen :
    (∃ mu v g, IsWienerBest ![1 / 10, 1, 0] (fun _ => 1) ![one 0, one 1, one (-1)] mu v g) ∧
      ¬∃ mu v g, IsWienerBest ![1 / 10, 1, 1, 0] (fun _ => 1) ![one 0, one 1, one 2, one (-3)] mu v g := by
  constructor
  · rw [both_iff (n := 2)]
    · refine ⟨one (log 100), ?_⟩
      show left (ι := Fin 3) _ _ _ _ ≤ _
      have h1 : exp (log 100) = 100 := exp_log (by norm_num)
      simp only [left, squares, expSum, allTime, onClock, total, Fin.sum_univ_three, one_dot]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, one]
      simp only [mul_zero, mul_one, mul_neg, neg_neg, neg_zero, exp_zero, Real.exp_neg, h1]
      norm_num
    · intro c d h
      have a := h 0
      have b := h 1
      simp [one, dotProduct] at a b
      refine ⟨a, ?_⟩
      ext i; rw [Subsingleton.elim i 0]; simpa [a] using b
    · show ∑ i : Fin 3, _ = _
      ext i; simp [Fin.sum_univ_three, one]
    · ext i; simp [one]
    · simp
    · show 0 < total (ι := Fin 3) _
      simp only [total, Fin.sum_univ_three]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]; norm_num
    · exact ⟨2, by simp⟩
    · intro j; fin_cases j <;> simp [one]
  · rw [both_iff (n := 3)]
    · rintro ⟨g, hg⟩
      change left (ι := Fin 4) _ _ _ _ ≤ _ at hg
      have hx := exp_pos (g 0)
      set x := exp (g 0) with hxd
      have h2 : exp (g 0 * 2) = x ^ 2 := by rw [hxd, ← exp_natCast_mul]; congr 1; push_cast; ring
      have h3 : exp (g 0 * 3) = x ^ 3 := by rw [hxd, ← exp_natCast_mul]; congr 1; push_cast; ring
      rw [← one_eta g] at hg
      simp only [left, squares, expSum, allTime, onClock, total, Fin.sum_univ_four, one_dot] at hg
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, one] at hg
      simp only [mul_zero, mul_one, mul_neg, neg_neg, neg_zero, exp_zero, Real.exp_neg, h2, h3, ← hxd] at hg
      -- `(1 / x + 1 / x ^ 2) (1 + x + x ^ 2 + 1 / x ^ 3)` is at least `2 + 2 sqrt 2`
      have hT : 0 < 1 + x + x ^ 2 + (x ^ 3)⁻¹ := by positivity
      have h4 : (x⁻¹ + (x ^ 2)⁻¹) * (1 + x + x ^ 2 + (x ^ 3)⁻¹) ≤ (21 / 10) ^ 2 := by
        have h5 : x⁻¹ + (x ^ 2)⁻¹ ≤ (21 / 10) ^ 2 / (1 + x + x ^ 2 + (x ^ 3)⁻¹) := by
          norm_num at hg ⊢
          linarith
        exact (le_div_iff₀ hT).1 h5
      have h6 : (x⁻¹ + (x ^ 2)⁻¹) * (1 + x + x ^ 2) = 2 + x + 2 * x⁻¹ + (x ^ 2)⁻¹ := by field_simp; ring
      have h7 : 0 ≤ (x⁻¹ + (x ^ 2)⁻¹) * (x ^ 3)⁻¹ := by positivity
      have h8 : (14 / 5 : ℝ) ≤ x + 2 * x⁻¹ := by
        rw [← sub_nonneg]
        have : x + 2 * x⁻¹ - 14 / 5 = ((x - 7 / 5) ^ 2 + 1 / 25) / x := by field_simp; ring
        rw [this]; positivity
      have h9 : 0 < (x ^ 2)⁻¹ := by positivity
      rw [mul_add, h6] at h4
      linarith
    · intro c d h
      have a := h 0
      have b := h 1
      simp [one, dotProduct] at a b
      refine ⟨a, ?_⟩
      ext i; rw [Subsingleton.elim i 0]; simpa [a] using b
    · show ∑ i : Fin 4, _ = _
      ext i; simp [Fin.sum_univ_four, one]; norm_num
    · ext i; simp [one]
    · simp
    · show 0 < total (ι := Fin 4) _
      simp only [total, Fin.sum_univ_four]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]; norm_num
    · exact ⟨3, by simp⟩
    · intro j; fin_cases j <;> simp [one]

end Surpyval.DegradationWienerBoth

#print axioms Surpyval.DegradationWienerBoth.wiener_both_happen
